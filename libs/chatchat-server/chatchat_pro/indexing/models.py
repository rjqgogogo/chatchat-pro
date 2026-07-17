"""Typed incremental-index plans, records and reports."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from chatchat_pro.domain.documents import CanonicalDocument, DocumentChunk


class IndexAction(str, Enum):
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    UNCHANGED = "unchanged"


class StoredChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk: DocumentChunk
    fingerprint: str
    vector: list[float]


class StoredDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: CanonicalDocument
    fingerprint: str
    chunks: dict[str, StoredChunk] = Field(default_factory=dict)


class IndexOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: IndexAction
    document_id: str
    changed_chunk_ids: list[str] = Field(default_factory=list)
    deleted_chunk_ids: list[str] = Field(default_factory=list)


class IndexPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operations: list[IndexOperation]

    @property
    def counts(self) -> dict[str, int]:
        return {
            action.value: sum(
                operation.action == action for operation in self.operations
            )
            for action in IndexAction
        }


class ChunkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk: DocumentChunk
    fingerprint: str
    vector: list[float]


class SyncReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: IndexPlan
    embedded_chunks: int
    cache_hits: int

    @property
    def counts(self) -> dict[str, int]:
        return self.plan.counts
