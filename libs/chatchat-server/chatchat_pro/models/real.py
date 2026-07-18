"""Real embedding and reranking adapters with lazy optional dependencies."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx


def _endpoint(base_url: str, resource: str) -> str:
    return f"{base_url.rstrip('/')}/{resource.lstrip('/')}"


class ModelAdapterError(RuntimeError):
    """Operational model error with a stable, credential-free error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class OpenAICompatibleEmbedding:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        model: str = "",
        default_model: str | None = None,
        client: httpx.AsyncClient | None = None,
        batch_size: int = 32,
        retries: int = 2,
        timeout: float = 60.0,
    ) -> None:
        if batch_size <= 0 or retries < 0:
            raise ValueError("batch_size must be positive and retries non-negative")
        self.base_url = base_url
        self._api_key = api_key
        self.model_id = model or default_model or ""
        self.client = client
        self.batch_size = batch_size
        self.retries = retries
        self.timeout = timeout

    async def embed(self, texts: list[str], model: str = "") -> list[list[float]]:
        if not texts:
            return []
        selected_model = model or self.model_id
        client = self.client or httpx.AsyncClient(timeout=self.timeout)
        close_client = self.client is None
        output: list[list[float]] = []
        try:
            for start in range(0, len(texts), self.batch_size):
                output.extend(
                    await self._embed_batch(
                        client,
                        texts[start : start + self.batch_size],
                        selected_model,
                    )
                )
        finally:
            if close_client:
                await client.aclose()
        if len(output) != len(texts):
            raise ModelAdapterError(
                "embedding_shape",
                f"Expected {len(texts)} vectors, received {len(output)}.",
            )
        return output

    async def _embed_batch(
        self,
        client: httpx.AsyncClient,
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        last_code = "embedding_request_failed"
        for attempt in range(self.retries + 1):
            try:
                response = await client.post(
                    _endpoint(self.base_url, "embeddings"),
                    headers=headers,
                    json={"model": model, "input": texts},
                )
                response.raise_for_status()
                data = sorted(
                    response.json()["data"], key=lambda item: int(item["index"])
                )
                return [[float(value) for value in item["embedding"]] for item in data]
            except httpx.TimeoutException:
                last_code = "embedding_timeout"
            except httpx.HTTPStatusError as exc:
                last_code = f"embedding_http_{exc.response.status_code}"
                if exc.response.status_code < 500 and exc.response.status_code != 429:
                    break
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                last_code = "embedding_response_invalid"
                break
            if attempt < self.retries:
                await asyncio.sleep(0.2 * (2**attempt))
        raise ModelAdapterError(last_code, "Embedding service request did not succeed.")


class OpenAICompatibleReranker:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        client: httpx.AsyncClient | None = None,
        batch_size: int = 32,
        retries: int = 2,
        timeout: float = 60.0,
    ) -> None:
        if batch_size <= 0 or retries < 0:
            raise ValueError("batch_size must be positive and retries non-negative")
        self.base_url = base_url
        self._api_key = api_key
        self.model_id = model
        self.client = client
        self.batch_size = batch_size
        self.retries = retries
        self.timeout = timeout

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        client = self.client or httpx.AsyncClient(timeout=self.timeout)
        close_client = self.client is None
        scores: list[float] = []
        try:
            for start in range(0, len(passages), self.batch_size):
                scores.extend(
                    await self._rerank_batch(
                        client,
                        query,
                        passages[start : start + self.batch_size],
                    )
                )
        finally:
            if close_client:
                await client.aclose()
        if len(scores) != len(passages):
            raise ModelAdapterError(
                "rerank_shape",
                f"Expected {len(passages)} scores, received {len(scores)}.",
            )
        return scores

    async def _rerank_batch(
        self,
        client: httpx.AsyncClient,
        query: str,
        passages: list[str],
    ) -> list[float]:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        last_code = "rerank_request_failed"
        for attempt in range(self.retries + 1):
            try:
                response = await client.post(
                    _endpoint(self.base_url, "rerank"),
                    headers=headers,
                    json={
                        "model": self.model_id,
                        "query": query,
                        "documents": passages,
                    },
                )
                response.raise_for_status()
                payload = response.json()
                if "results" in payload:
                    by_index = {
                        int(item["index"]): float(item["relevance_score"])
                        for item in payload["results"]
                    }
                    return [by_index.get(index, 0.0) for index in range(len(passages))]
                return [float(score) for score in payload["scores"]]
            except httpx.TimeoutException:
                last_code = "rerank_timeout"
            except httpx.HTTPStatusError as exc:
                last_code = f"rerank_http_{exc.response.status_code}"
                if exc.response.status_code < 500 and exc.response.status_code != 429:
                    break
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                last_code = "rerank_response_invalid"
                break
            if attempt < self.retries:
                await asyncio.sleep(0.2 * (2**attempt))
        raise ModelAdapterError(last_code, "Reranker service request did not succeed.")


class LocalSentenceTransformerEmbedding:
    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        cache_dir: Path | None = None,
        encoder: Callable[..., Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.cache_dir = cache_dir
        self._encoder = encoder
        self._model: Any | None = None

    async def embed(self, texts: list[str], model: str = "") -> list[list[float]]:
        del model
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, texts)

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ModelAdapterError(
                "embedding_dependency_missing",
                "Install sentence-transformers to load the configured local model.",
            ) from exc
        self._model = SentenceTransformer(
            self.model_id,
            device=self.device,
            cache_folder=str(self.cache_dir) if self.cache_dir else None,
        )
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self._encoder is not None:
            result = self._encoder(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
            )
        else:
            result = self._load_model().encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )
        return [[float(value) for value in row] for row in result]


class LocalCrossEncoderReranker:
    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        cache_dir: Path | None = None,
        scorer: Callable[..., Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._scorer = scorer
        self._model: Any | None = None

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(
            self._score,
            [(query, passage) for passage in passages],
        )

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ModelAdapterError(
                "rerank_dependency_missing",
                "Install sentence-transformers to load the configured local reranker.",
            ) from exc
        self._model = CrossEncoder(
            self.model_id,
            device=self.device,
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
        )
        return self._model

    def _score(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._scorer is not None:
            result = self._scorer(pairs, batch_size=self.batch_size)
        else:
            result = self._load_model().predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        values = result.tolist() if hasattr(result, "tolist") else result
        return [float(value) for value in values]


# Explicit names are useful in safe configuration projections and benchmark metadata.
OpenAIEmbeddingClient = OpenAICompatibleEmbedding
APIReranker = OpenAICompatibleReranker
