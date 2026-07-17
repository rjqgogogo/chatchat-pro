"""Dependency inversion ports for optional infrastructure adapters."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Parser(Protocol):
    """Turn one source into a canonical document."""

    async def parse(self, source: Path, **options: Any) -> Any: ...


@runtime_checkable
class MetadataStore(Protocol):
    """Transactional metadata persistence boundary."""

    async def get_document(self, namespace: str, document_id: str) -> Any | None: ...

    async def apply(self, namespace: str, operations: Sequence[Any]) -> None: ...


@runtime_checkable
class VectorStore(Protocol):
    """Namespace-filtered vector persistence and search boundary."""

    async def upsert(self, namespace: str, records: Sequence[Any]) -> None: ...

    async def delete(self, namespace: str, ids: Sequence[str]) -> None: ...

    async def search(
        self, namespace: str, vector: Sequence[float], limit: int
    ) -> Sequence[Any]: ...


@runtime_checkable
class Reranker(Protocol):
    """Score candidate passages for a query."""

    async def rerank(self, query: str, passages: Sequence[str]) -> Sequence[float]: ...


@runtime_checkable
class Tracer(Protocol):
    """Record structured events without coupling to one vendor."""

    async def emit(self, event: dict[str, Any]) -> None: ...


@runtime_checkable
class ModelClient(Protocol):
    """OpenAI-compatible text generation boundary."""

    async def complete(self, messages: Sequence[dict[str, str]]) -> str: ...

    def stream(self, messages: Sequence[dict[str, str]]) -> AsyncIterator[str]: ...
