"""Versioned ChatChat Pro API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from chatchat_pro.api.schemas import (
    ChatStreamRequest,
    HealthResponse,
    SafeConfigResponse,
)
from chatchat_pro.config.settings import ChatProSettings, get_settings
from chatchat_pro.domain.retrieval import RetrievalScope
from chatchat_pro.domain.tenancy import AuditOutcome, Identity
from chatchat_pro.generation.service import EvidenceBoundGenerator
from chatchat_pro.tenancy.audit import AuditLogger
from chatchat_pro.tenancy.auth import AuthenticationError, CompositeAuthenticator
from chatchat_pro.tenancy.permissions import AuthorizationError, Authorizer

router = APIRouter(prefix="/api/chatpro/v1", tags=["ChatChat Pro"])


def get_chat_service(request: Request) -> EvidenceBoundGenerator:
    service = getattr(request.app.state, "chatpro_chat_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Chat service is not configured.")
    return service


def get_identity(
    request: Request,
    authorization: str = Header(default=""),
    x_api_key: str = Header(default="", alias="X-API-Key"),
) -> Identity:
    authenticator: CompositeAuthenticator | None = getattr(
        request.app.state, "chatpro_authenticator", None
    )
    if authenticator is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    try:
        return authenticator.authenticate(
            authorization=authorization, api_key=x_api_key
        )
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail="Authentication failed.") from exc


def get_authorizer(request: Request) -> Authorizer:
    authorizer = getattr(request.app.state, "chatpro_authorizer", None)
    if authorizer is None:
        raise HTTPException(status_code=503, detail="Authorization is not configured.")
    return authorizer


def get_audit_logger(request: Request) -> AuditLogger:
    logger = getattr(request.app.state, "chatpro_audit_logger", None)
    if logger is None:
        raise HTTPException(status_code=503, detail="Audit logging is not configured.")
    return logger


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
    identity: Identity = Depends(get_identity),
    authorizer: Authorizer = Depends(get_authorizer),
    audit: AuditLogger = Depends(get_audit_logger),
) -> EventSourceResponse:
    resource = f"kb:{payload.knowledge_base_id}"
    try:
        if identity.tenant_id != payload.tenant_id:
            raise AuthorizationError(
                "Request tenant differs from authenticated tenant."
            )
        authorizer.require(identity, payload.knowledge_base_id, "query")
    except AuthorizationError as exc:
        await audit.record(
            identity=identity,
            action="query",
            resource=resource,
            outcome=AuditOutcome.DENIED,
            metadata={"reason": type(exc).__name__},
        )
        raise HTTPException(
            status_code=403, detail="Knowledge-base access denied."
        ) from exc
    await audit.record(
        identity=identity,
        action="query",
        resource=resource,
        outcome=AuditOutcome.ALLOWED,
    )
    scope = RetrievalScope(
        tenant_id=payload.tenant_id,
        knowledge_base_id=payload.knowledge_base_id,
    )
    return EventSourceResponse(
        service.chat_stream(payload.query, scope, top_k=payload.top_k)
    )
