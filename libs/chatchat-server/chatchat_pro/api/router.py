"""Versioned ChatChat Pro API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from chatchat_pro.api.schemas import HealthResponse, SafeConfigResponse
from chatchat_pro.config.settings import ChatProSettings, get_settings

router = APIRouter(prefix="/api/chatpro/v1", tags=["ChatChat Pro"])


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
