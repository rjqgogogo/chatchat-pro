"""Stable public schemas for the versioned API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class StrictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(StrictResponse):
    service: Literal["ChatChat Pro"] = "ChatChat Pro"
    status: Literal["ok", "degraded"]
    api_version: Literal["v1"] = "v1"
    profile: str
    components: dict[str, str]


class SafeConfigResponse(StrictResponse):
    env: str
    profile: str
    chat_model: str
    embedding_model: str
    rerank_model: str
    citation_alignment_mode: str
    database_backend: str
    vector_backend: str
    trace_backend: str
    credentials: dict[str, bool]
    optional_services: dict[str, bool]
    request_controls: dict[str, float | int]
    generation: dict[str, float | int | bool | str]


class ChatStreamRequest(StrictResponse):
    query: str
    tenant_id: str
    knowledge_base_id: str
    top_k: int = 5


class RetrievalRequest(ChatStreamRequest):
    pass


class UploadDocumentResponse(StrictResponse):
    document_id: str
    source: str
    chunks: int
    operation_counts: dict[str, int]
    embedded_chunks: int
