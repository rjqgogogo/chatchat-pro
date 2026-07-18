"""OpenAI-compatible remote clients and deterministic local-lite fallbacks."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections.abc import AsyncIterator

import httpx


def _endpoint(base_url: str, resource: str) -> str:
    return f"{base_url.rstrip('/')}/{resource.lstrip('/')}"


class OpenAIEmbeddingClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        default_model: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url
        self._api_key = api_key
        self.default_model = default_model
        self.client = client or httpx.AsyncClient(timeout=60)

    def __repr__(self) -> str:
        return (
            f"OpenAIEmbeddingClient(base_url={self.base_url!r}, "
            f"default_model={self.default_model!r})"
        )

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        response = await self.client.post(
            _endpoint(self.base_url, "embeddings"),
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": model or self.default_model, "input": texts},
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: int(item["index"]))
        return [[float(value) for value in item["embedding"]] for item in data]


class OpenAIChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        model: str,
        client: httpx.AsyncClient | None = None,
        retries: int = 2,
    ) -> None:
        if retries < 0:
            raise ValueError("retries must be non-negative")
        self.base_url = base_url
        self._api_key = api_key
        self.model = model
        self.client = client or httpx.AsyncClient(timeout=120)
        self.retries = retries

    def __repr__(self) -> str:
        return f"OpenAIChatClient(base_url={self.base_url!r}, model={self.model!r})"

    async def complete(self, messages: list[dict[str, str]]) -> str:
        for attempt in range(self.retries + 1):
            try:
                response = await self.client.post(
                    _endpoint(self.base_url, "chat/completions"),
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={"model": self.model, "messages": messages, "stream": False},
                )
                response.raise_for_status()
                return str(response.json()["choices"][0]["message"]["content"])
            except httpx.TransportError:
                if attempt >= self.retries:
                    raise
                await asyncio.sleep(0.5 * (2**attempt))
        raise RuntimeError("unreachable")

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        for attempt in range(self.retries + 1):
            yielded = False
            try:
                async with self.client.stream(
                    "POST",
                    _endpoint(self.base_url, "chat/completions"),
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={"model": self.model, "messages": messages, "stream": True},
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line.removeprefix("data:").strip()
                        if data == "[DONE]":
                            return
                        payload = json.loads(data)
                        delta = payload["choices"][0].get("delta", {}).get(
                            "content", ""
                        )
                        if delta:
                            yielded = True
                            yield str(delta)
                    return
            except httpx.TransportError:
                if yielded or attempt >= self.retries:
                    raise
                await asyncio.sleep(0.5 * (2**attempt))


class HashEmbeddingClient:
    """Small deterministic CPU embedding for offline smoke tests."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        del model
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        normalized = text.casefold()
        tokens = re.findall(r"[a-z0-9_\-.]+|[\u4e00-\u9fff]", normalized)
        tokens.extend(
            "".join(tokens[index : index + 2]) for index in range(len(tokens) - 1)
        )
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


class LocalEvidenceChatClient:
    """Offline demo model that quotes the first supplied evidence block."""

    @staticmethod
    def _answer(messages: list[dict[str, str]]) -> str:
        content = messages[-1]["content"]
        match = re.search(
            r'<evidence id="([^"]+)"[^>]*>\n(.*?)\n</evidence>',
            content,
            re.DOTALL,
        )
        if not match:
            if "answer_status" in messages[0]["content"]:
                return json.dumps(
                    {
                        "answer_status": "insufficient_evidence",
                        "claims": [],
                        "final_answer": "",
                        "uncertainty": "当前知识库证据不足，暂不作答。",
                        "missing_evidence": ["no_context"],
                    },
                    ensure_ascii=False,
                )
            return "当前知识库证据不足，暂不作答。"
        citation_id, evidence = match.groups()
        if "answer_status" in messages[0]["content"]:
            return json.dumps(
                {
                    "answer_status": "answered",
                    "claims": [
                        {
                            "text": evidence.strip(),
                            "citation_ids": [citation_id],
                            "claim_type": "fact",
                        }
                    ],
                    "final_answer": evidence.strip(),
                    "uncertainty": None,
                    "missing_evidence": [],
                },
                ensure_ascii=False,
            )
        return f"{evidence.strip()} [{citation_id}]"

    async def complete(self, messages: list[dict[str, str]]) -> str:
        return self._answer(messages)

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        answer = self._answer(messages)
        for index in range(0, len(answer), 12):
            yield answer[index : index + 12]
