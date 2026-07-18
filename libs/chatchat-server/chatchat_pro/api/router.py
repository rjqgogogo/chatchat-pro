"""Versioned ChatChat Pro API routes."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from sse_starlette.sse import EventSourceResponse

from chatchat_pro.api.schemas import (
    ChatStreamRequest,
    HealthResponse,
    RetrievalRequest,
    SafeConfigResponse,
    UploadDocumentResponse,
)
from chatchat_pro.config.settings import ChatProSettings, get_settings
from chatchat_pro.domain.retrieval import RetrievalScope
from chatchat_pro.domain.tenancy import AuditOutcome, Identity
from chatchat_pro.generation.service import EvidenceBoundGenerator
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore
from chatchat_pro.indexing.sync import IncrementalIndexer
from chatchat_pro.ingestion.chunker import StructureAwareChunker
from chatchat_pro.ingestion.errors import ParserError
from chatchat_pro.ingestion.parsers import ParserRegistry
from chatchat_pro.retrieval.pipeline import HybridRetrievalPipeline
from chatchat_pro.tenancy.audit import AuditLogger
from chatchat_pro.tenancy.auth import AuthenticationError, CompositeAuthenticator
from chatchat_pro.tenancy.permissions import AuthorizationError, Authorizer

router = APIRouter(prefix="/api/chatpro/v1", tags=["ChatChat Pro"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
ALLOWED_UPLOAD_TYPES = {
    ".pdf": {"application/pdf"},
    ".md": {"text/markdown", "text/plain"},
    ".markdown": {"text/markdown", "text/plain"},
    ".txt": {"text/plain"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    },
}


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


def _state_dependency(request: Request, name: str):
    value = getattr(request.app.state, name, None)
    if value is None:
        raise HTTPException(
            status_code=503, detail=f"Runtime component {name} is absent."
        )
    return value


def get_indexer(request: Request) -> IncrementalIndexer:
    return _state_dependency(request, "chatpro_indexer")


def get_store(request: Request) -> SQLiteIndexStore:
    return _state_dependency(request, "chatpro_store")


def get_parser_registry(request: Request) -> ParserRegistry:
    return _state_dependency(request, "chatpro_parser_registry")


def get_retriever(request: Request) -> HybridRetrievalPipeline:
    return _state_dependency(request, "chatpro_retriever")


def _safe_upload_filename(filename: str | None) -> str:
    # Treat both separators as hostile even when a Windows path reaches Linux.
    normalized = (filename or "upload.txt").replace("\\", "/")
    return Path(normalized).name or "upload.txt"


async def _read_upload_limited(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while block := await file.read(1024 * 1024):
        size += len(block)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Document exceeds 25 MiB.")
        chunks.append(block)
    return b"".join(chunks)


def _validate_upload_content(filename: str, content_type: str, content: bytes) -> None:
    suffix = Path(filename).suffix.casefold()
    allowed_types = ALLOWED_UPLOAD_TYPES.get(suffix)
    if allowed_types is None:
        raise HTTPException(status_code=415, detail="Document type is not supported.")
    if content_type not in allowed_types and content_type != "application/octet-stream":
        raise HTTPException(
            status_code=415, detail="Document MIME type is inconsistent."
        )
    if suffix == ".pdf" and not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="PDF signature is invalid.")
    if suffix != ".docx":
        return
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            entries = archive.infolist()
            total = sum(entry.file_size for entry in entries)
            compressed = sum(max(entry.compress_size, 1) for entry in entries)
            if len(entries) > 2000 or total > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise HTTPException(
                    status_code=413, detail="DOCX archive is too large."
                )
            if total / max(compressed, 1) > 200:
                raise HTTPException(
                    status_code=422, detail="DOCX compression ratio is unsafe."
                )
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=422, detail="DOCX archive is invalid.") from exc


async def _authorize(
    *,
    identity: Identity,
    tenant_id: str,
    knowledge_base_id: str,
    action: str,
    authorizer: Authorizer,
    audit: AuditLogger,
) -> None:
    resource = f"kb:{knowledge_base_id}"
    try:
        if identity.tenant_id != tenant_id:
            raise AuthorizationError(
                "Request tenant differs from authenticated tenant."
            )
        authorizer.require(identity, knowledge_base_id, action)
    except AuthorizationError as exc:
        await audit.record(
            identity=identity,
            action=action,
            resource=resource,
            outcome=AuditOutcome.DENIED,
            metadata={"reason": type(exc).__name__},
        )
        raise HTTPException(
            status_code=403, detail="Knowledge-base access denied."
        ) from exc
    await audit.record(
        identity=identity,
        action=action,
        resource=resource,
        outcome=AuditOutcome.ALLOWED,
    )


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
    await _authorize(
        identity=identity,
        tenant_id=payload.tenant_id,
        knowledge_base_id=payload.knowledge_base_id,
        action="query",
        authorizer=authorizer,
        audit=audit,
    )
    scope = RetrievalScope(
        tenant_id=payload.tenant_id,
        knowledge_base_id=payload.knowledge_base_id,
    )
    return EventSourceResponse(
        service.chat_stream(payload.query, scope, top_k=payload.top_k)
    )


@router.post("/retrieve")
async def retrieve(
    payload: RetrievalRequest,
    retriever: HybridRetrievalPipeline = Depends(get_retriever),
    identity: Identity = Depends(get_identity),
    authorizer: Authorizer = Depends(get_authorizer),
    audit: AuditLogger = Depends(get_audit_logger),
):
    await _authorize(
        identity=identity,
        tenant_id=payload.tenant_id,
        knowledge_base_id=payload.knowledge_base_id,
        action="query",
        authorizer=authorizer,
        audit=audit,
    )
    scope = RetrievalScope(
        tenant_id=payload.tenant_id,
        knowledge_base_id=payload.knowledge_base_id,
    )
    return await retriever.retrieve(payload.query, scope, top_k=payload.top_k)


@router.post(
    "/knowledge-bases/{knowledge_base_id}/documents",
    response_model=UploadDocumentResponse,
)
async def upload_document(
    request: Request,
    knowledge_base_id: str,
    file: UploadFile = File(...),
    indexer: IncrementalIndexer = Depends(get_indexer),
    store: SQLiteIndexStore = Depends(get_store),
    parsers: ParserRegistry = Depends(get_parser_registry),
    identity: Identity = Depends(get_identity),
    authorizer: Authorizer = Depends(get_authorizer),
    audit: AuditLogger = Depends(get_audit_logger),
) -> UploadDocumentResponse:
    scope = RetrievalScope(
        tenant_id=identity.tenant_id,
        knowledge_base_id=knowledge_base_id,
    )
    await _authorize(
        identity=identity,
        tenant_id=identity.tenant_id,
        knowledge_base_id=knowledge_base_id,
        action="ingest",
        authorizer=authorizer,
        audit=audit,
    )
    filename = _safe_upload_filename(file.filename)
    content_type = (file.content_type or "application/octet-stream").casefold()
    content = await _read_upload_limited(file)
    await file.close()
    _validate_upload_content(filename, content_type, content)
    data_dir = Path(_state_dependency(request, "chatpro_data_dir"))
    destination = data_dir / "uploads" / scope.tenant_id / scope.knowledge_base_id
    destination.mkdir(parents=True, exist_ok=True)
    source = destination / filename
    source.write_bytes(content)
    try:
        document = await parsers.parse(source)
    except ParserError as exc:
        source.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=exc.as_dict()) from exc
    chunks = StructureAwareChunker().chunk(document)
    current = store.load_inventory(scope.namespace)
    incoming = {
        item.document.document_id: (
            item.document,
            [stored.chunk for stored in item.chunks.values()],
        )
        for item in current.values()
    }
    incoming[document.document_id] = (document, chunks)
    report = await indexer.sync(scope.namespace, incoming)
    return UploadDocumentResponse(
        document_id=document.document_id,
        source=document.source,
        chunks=len(chunks),
        operation_counts=report.counts,
        embedded_chunks=report.embedded_chunks,
    )
