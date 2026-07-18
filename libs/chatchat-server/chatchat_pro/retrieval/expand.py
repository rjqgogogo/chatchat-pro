"""Leakage-safe multilingual, multi-query and lightweight HyDE expansion."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

from json_repair import loads as repair_json


class ExpansionModel(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...


class RuleBasedQueryExpander:
    async def expand(self, query: str, include_hyde: bool) -> list[str]:
        expanded = [f"{query} 关键事实", f"{query} 操作步骤与条件"]
        if include_hyde:
            expanded.append(f"关于“{query}”的文档答案可能包含前置条件、步骤和结果。")
        return expanded


class MultilingualQueryExpander:
    """Translate/expand from the user query alone and persist resumable results."""

    prompt_version = "multilingual-query-expansion-v1"

    def __init__(
        self,
        model: ExpansionModel,
        *,
        model_id: str,
        cache_path: Path,
        timeout_seconds: float = 60.0,
        max_variants: int = 4,
        fallback: RuleBasedQueryExpander | None = None,
    ) -> None:
        if timeout_seconds <= 0 or max_variants <= 0:
            raise ValueError("Expansion timeout and max_variants must be positive")
        self.model = model
        self.model_id = model_id
        self.cache_path = cache_path
        self.timeout_seconds = timeout_seconds
        self.max_variants = max_variants
        self.fallback = fallback or RuleBasedQueryExpander()
        self.cache_hits = 0
        self.model_calls = 0
        self.failures = 0
        self._cache_lock = asyncio.Lock()

    def _key(self, query: str, include_hyde: bool) -> str:
        payload = "\x1f".join(
            (self.prompt_version, self.model_id, str(include_hyde), query)
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, list[str]]:
        if not self.cache_path.is_file():
            return {}
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return {
                str(key): [str(item) for item in value]
                for key, value in payload.items()
                if isinstance(value, list)
            }
        except (OSError, TypeError, ValueError):
            return {}

    def _store_cache(self, cache: dict[str, list[str]]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(self.cache_path)

    def _messages(self, query: str, include_hyde: bool) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You expand multilingual retrieval queries. Return strict JSON "
                    'with keys "english", "keywords", "subqueries", and "hyde". '
                    "Translate Chinese into concise English; preserve standards, "
                    "names, numbers and technical terms. Add Portuguese keywords "
                    "only for Portuguese OCR, and split multi-hop intent. "
                    "Never invent a source, citation, answer, or evidence. "
                    f"HyDE enabled: {str(include_hyde).lower()}."
                ),
            },
            {"role": "user", "content": query},
        ]

    def _parse(self, response: str, original: str) -> list[str]:
        payload: Any = repair_json(response)
        if not isinstance(payload, dict):
            raise ValueError("Expansion response is not an object")
        candidates: list[str] = []
        english = payload.get("english")
        if isinstance(english, str):
            candidates.append(english)
        for field in ("keywords", "subqueries"):
            values = payload.get(field, [])
            if isinstance(values, str):
                values = [values]
            if isinstance(values, list):
                candidates.extend(str(value) for value in values)
        hyde = payload.get("hyde")
        if isinstance(hyde, str):
            candidates.append(hyde)
        return list(
            dict.fromkeys(
                item.strip()
                for item in candidates
                if item.strip() and item.strip() != original and len(item) <= 500
            )
        )[: self.max_variants]

    async def expand(self, query: str, include_hyde: bool) -> list[str]:
        key = self._key(query, include_hyde)
        async with self._cache_lock:
            cache = self._load_cache()
            if key in cache:
                self.cache_hits += 1
                return cache[key]
        try:
            self.model_calls += 1
            response = await asyncio.wait_for(
                self.model.complete(self._messages(query, include_hyde)),
                timeout=self.timeout_seconds,
            )
            expanded = self._parse(response, query)
            if not expanded:
                raise ValueError("Expansion response contains no usable variants")
        except Exception:
            self.failures += 1
            expanded = await self.fallback.expand(query, include_hyde)
            expanded = expanded[: self.max_variants]
        async with self._cache_lock:
            cache = self._load_cache()
            cache[key] = expanded
            self._store_cache(cache)
        return expanded
