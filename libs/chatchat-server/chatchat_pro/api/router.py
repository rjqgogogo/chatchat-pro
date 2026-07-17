"""Versioned ChatChat Pro API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from chatchat_pro.api.schemas import (
    ChatStreamRequest,
    HealthResponse,
    SafeConfigResponse,
)
from chatchat_pro.config.settings import ChatProSettings, get_settings
from chatchat_pro.domain.retrieval import RetrievalScope
from chatchat_pro.generation.service import EvidenceBoundGenerator

router = APIRouter(prefix="/api/chatpro/v1", tags=["ChatChat Pro"])


def get_chat_service(request: Request) -> EvidenceBoundGenerator:
    service = getattr(request.app.state, "chatpro_chat_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Chat service is not configured.")
    return service


@router.get("/health", response_model=HealthResponse)
async def health(
    settings: ChatProSettings = Depends(get_settings),
) -> HealthResponse:
    """Report local process readiness without calling remote model services."""

    return HealthResponse(
        status="ok",
        profile=settings.profile,
        components={
            "api": "ready",
            "metadata": settings.database_url.split(":", maxsplit=1)[0],
            "vector": settings.vector_backend,
            "tracing": settings.trace_backend,
        },
    )


@router.get("/config/safe", response_model=SafeConfigResponse)
async def safe_config(
    settings: ChatProSettings = Depends(get_settings),
) -> SafeConfigResponse:
    """Expose only non-secret diagnostics."""

    return SafeConfigResponse.model_validate(settings.safe_dump())


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatStreamRequest,
    service: EvidenceBoundGenerator = Depends(get_chat_service),
) -> EventSourceResponse:
    scope = RetrievalScope(
        tenant_id=payload.tenant_id,
        knowledge_base_id=payload.knowledge_base_id,
    )
    return EventSourceResponse(
        service.chat_stream(payload.query, scope, top_k=payload.top_k)
    )
