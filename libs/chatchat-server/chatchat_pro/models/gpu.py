"""Lazy CUDA model adapters with pinned revisions and bounded OOM fallback."""

from __future__ import annotations

import asyncio
import gc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from chatchat_pro.models.real import ModelAdapterError

DTypeName = Literal["float32", "float16", "bfloat16"]


@dataclass(frozen=True)
class GPUModelSpec:
    model_id: str
    revision: str
    device: str = "cuda"
    dtype: DTypeName = "bfloat16"
    batch_size: int = 64
    min_batch_size: int = 1
    max_length: int = 512
    normalize: bool = True
    query_prefix: str = ""
    passage_prefix: str = ""
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if not self.revision:
            raise ValueError("A pinned model revision is required")
        if self.batch_size <= 0 or self.min_batch_size <= 0:
            raise ValueError("Model batch sizes must be positive")
        if self.min_batch_size > self.batch_size:
            raise ValueError("min_batch_size cannot exceed batch_size")
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")

    @property
    def cache_namespace(self) -> str:
        return "|".join(
            (
                self.model_id,
                self.revision,
                self.device,
                self.dtype,
                str(self.max_length),
                str(self.normalize),
                self.query_prefix,
                self.passage_prefix,
            )
        )


def _torch_dtype(name: DTypeName) -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - GPU profile only
        raise ModelAdapterError("torch_missing", "Install the GPU profile.") from exc
    return getattr(torch, name)


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).casefold()


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover - handled by model load
        return


def _model_source(spec: GPUModelSpec, cache_dir: Path) -> tuple[str, str | None]:
    repository = f"models--{spec.model_id.replace('/', '--')}"
    candidates = (
        cache_dir / "hub" / repository / "snapshots" / spec.revision,
        cache_dir / repository / "snapshots" / spec.revision,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate), None
    return spec.model_id, spec.revision


def adaptive_batch_call(
    items: Sequence[Any],
    call: Callable[[Sequence[Any], int], Sequence[Any]],
    *,
    initial_batch_size: int,
    min_batch_size: int,
) -> tuple[list[Any], int, int]:
    """Call a model in batches, halving only after a classified CUDA OOM."""

    if not items:
        return [], initial_batch_size, 0
    batch_size = initial_batch_size
    position = 0
    output: list[Any] = []
    oom_retries = 0
    while position < len(items):
        batch = items[position : position + batch_size]
        try:
            values = list(call(batch, batch_size))
        except Exception as exc:
            if not _is_oom(exc) or batch_size <= min_batch_size:
                raise
            batch_size = max(min_batch_size, batch_size // 2)
            oom_retries += 1
            _clear_cuda()
            continue
        if len(values) != len(batch):
            raise ModelAdapterError(
                "gpu_model_shape",
                f"Expected {len(batch)} model outputs, received {len(values)}.",
            )
        output.extend(values)
        position += len(batch)
    return output, batch_size, oom_retries


class GPUSentenceTransformerEmbedding:
    def __init__(
        self,
        spec: GPUModelSpec,
        *,
        cache_dir: Path,
        encoder: Callable[..., Any] | None = None,
    ) -> None:
        self.spec = spec
        self.model_id = spec.model_id
        self.revision = spec.revision
        self.device = spec.device
        self.cache_dir = cache_dir
        self._encoder = encoder
        self._model: Any | None = None
        self.last_safe_batch_size = spec.batch_size
        self.oom_retries = 0

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - GPU profile only
            raise ModelAdapterError(
                "sentence_transformers_missing", "Install the GPU profile."
            ) from exc
        source, revision = _model_source(self.spec, self.cache_dir)
        self._model = SentenceTransformer(
            source,
            revision=revision,
            device=self.spec.device,
            cache_folder=str(self.cache_dir),
            trust_remote_code=self.spec.trust_remote_code,
            model_kwargs={"torch_dtype": _torch_dtype(self.spec.dtype)},
        )
        self._model.max_seq_length = self.spec.max_length
        return self._model

    def _encode(self, texts: Sequence[str], *, kind: Literal["query", "passage"]):
        prefix = self.spec.query_prefix if kind == "query" else self.spec.passage_prefix
        prepared = [f"{prefix}{text}" for text in texts]
        encoder = self._encoder or self._load_model().encode

        def call(batch: Sequence[str], batch_size: int) -> Sequence[Any]:
            result = encoder(
                list(batch),
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=self.spec.normalize,
                show_progress_bar=False,
            )
            return result.tolist() if hasattr(result, "tolist") else result

        values, safe_batch, retries = adaptive_batch_call(
            prepared,
            call,
            initial_batch_size=self.spec.batch_size,
            min_batch_size=self.spec.min_batch_size,
        )
        self.last_safe_batch_size = safe_batch
        self.oom_retries += retries
        return [[float(value) for value in row] for row in values]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts, kind="passage")

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts, kind="query")

    async def embed(self, texts: list[str], model: str = "") -> list[list[float]]:
        del model
        return await self.embed_documents(texts)


class GPUCrossEncoderReranker:
    def __init__(
        self,
        spec: GPUModelSpec,
        *,
        cache_dir: Path,
        scorer: Callable[..., Any] | None = None,
    ) -> None:
        self.spec = spec
        self.model_id = spec.model_id
        self.revision = spec.revision
        self.device = spec.device
        self.cache_dir = cache_dir
        self._scorer = scorer
        self._model: Any | None = None
        self.last_safe_batch_size = spec.batch_size
        self.oom_retries = 0

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - GPU profile only
            raise ModelAdapterError(
                "sentence_transformers_missing", "Install the GPU profile."
            ) from exc
        source, revision = _model_source(self.spec, self.cache_dir)
        self._model = CrossEncoder(
            source,
            revision=revision,
            device=self.spec.device,
            cache_dir=str(self.cache_dir),
            max_length=self.spec.max_length,
            trust_remote_code=self.spec.trust_remote_code,
            automodel_args={"torch_dtype": _torch_dtype(self.spec.dtype)},
        )
        return self._model

    def _score(self, query: str, passages: Sequence[str]) -> list[float]:
        pairs = [(query, passage) for passage in passages]
        scorer = self._scorer or self._load_model().predict

        def call(batch: Sequence[tuple[str, str]], batch_size: int) -> Sequence[Any]:
            result = scorer(
                list(batch), batch_size=batch_size, show_progress_bar=False
            )
            values = result.tolist() if hasattr(result, "tolist") else result
            return values

        values, safe_batch, retries = adaptive_batch_call(
            pairs,
            call,
            initial_batch_size=self.spec.batch_size,
            min_batch_size=self.spec.min_batch_size,
        )
        self.last_safe_batch_size = safe_batch
        self.oom_retries += retries
        return [float(value) for value in values]

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(self._score, query, passages)
