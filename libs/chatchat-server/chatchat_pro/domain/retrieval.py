"""Tenant-scoped retrieval, citation and context models."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryType(str, Enum):
    FACTUAL = "factual"
    EXACT_KEYWORD = "exact-keyword"
    SEMANTIC = "semantic"
    MULTI_HOP = "multi-hop"
    NUMERIC_TABLE = "numeric-table"
    CROSS_SECTION = "cross-section"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE = "unanswerable"


class RetrievalScope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    knowledge_base_id: str = Field(min_length=1)

    @field_validator("tenant_id", "knowledge_base_id")
    @classmethod
    def safe_namespace_part(cls, value: str) -> str:
        if any(character in value for character in ("/", "\\", "..")):
            raise ValueError("Namespace identifiers must not contain path separators.")
        return value

    @property
    def namespace(self) -> str:
        return f"{self.tenant_id}/{self.knowledge_base_id}"


class QueryStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_type: QueryType
    bm25_weight: float = Field(ge=0)
    vector_weight: float = Field(ge=0)
    expand: bool = False


class RetrievalCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    text: str
    source: str
    page: int = Field(ge=1)
    citation_id: str
    score: float
    retrievers: list[str]
    namespace: str
    title: str = ""
    section: str = ""
    kind: str = "paragraph"
    role: str = "child"
    parent_id: str | None = None


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: str
    document_id: str
    chunk_id: str
    source: str
    page: int = Field(ge=1)


class RetrievalContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    score: float
    namespace: str
    citation: Citation
    title: str = ""
    section: str = ""
    kind: str = "paragraph"
    role: str = "child"
    parent_id: str | None = None


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    strategy: QueryStrategy
    expanded_queries: list[str]
    contexts: list[RetrievalContext]
    reranker_fallback: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)
