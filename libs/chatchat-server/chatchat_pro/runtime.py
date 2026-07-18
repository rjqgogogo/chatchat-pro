"""Windows local-lite application assembly and initialization."""

from __future__ import annotations

import secrets
from pathlib import Path

from fastapi import FastAPI

from chatchat_pro.api.limits import LocalControlMiddleware, LocalRateLimiter
from chatchat_pro.api.router import router
from chatchat_pro.api.ui import router as ui_router
from chatchat_pro.config.settings import ChatProSettings, get_settings
from chatchat_pro.domain.tenancy import KnowledgeBaseMembership, Role
from chatchat_pro.generation.alignment import AlignmentPolicy, CitationAlignmentService
from chatchat_pro.generation.context_packing import (
    ContextPackingPolicy,
    ContextPackingService,
)
from chatchat_pro.generation.service import EvidenceBoundGenerator
from chatchat_pro.generation.sufficiency import EvidenceSufficiencyPolicy
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore
from chatchat_pro.indexing.sync import IncrementalIndexer
from chatchat_pro.ingestion.parsers import ParserRegistry
from chatchat_pro.models.openai import (
    HashEmbeddingClient,
    LocalEvidenceChatClient,
    OpenAIChatClient,
)
from chatchat_pro.models.real import (
    LocalCrossEncoderReranker,
    LocalSentenceTransformerEmbedding,
    OpenAICompatibleEmbedding,
    OpenAICompatibleReranker,
)
from chatchat_pro.observability.tracing import JSONLTracer
from chatchat_pro.retrieval.faiss import FaissVectorRetriever
from chatchat_pro.retrieval.pipeline import HybridRetrievalPipeline
from chatchat_pro.tenancy.audit import JSONLAuditLogger
from chatchat_pro.tenancy.auth import (
    APIKeyAuthenticator,
    CompositeAuthenticator,
    JWTAuthenticator,
)
from chatchat_pro.tenancy.permissions import Authorizer
from chatchat_pro.tenancy.sqlite import SQLiteTenancyStore


def _runtime_paths(settings: ChatProSettings) -> dict[str, Path]:
    data_dir = settings.data_dir.resolve()
    return {
        "data": data_dir,
        "database": data_dir / "chatpro.db",
        "uploads": data_dir / "uploads",
        "traces": data_dir / "traces",
        "sample": data_dir / "demo" / "employee_handbook.md",
        "jwt_secret": data_dir / ".jwt_secret",
    }


def _jwt_secret(settings: ChatProSettings) -> str:
    configured = settings.jwt_secret.get_secret_value()
    if configured and not configured.startswith("replace_with"):
        return configured
    path = _runtime_paths(settings)["jwt_secret"]
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def initialize_local_data(settings: ChatProSettings | None = None) -> dict[str, str]:
    settings = settings or get_settings()
    paths = _runtime_paths(settings)
    for key in ("data", "uploads", "traces"):
        paths[key].mkdir(parents=True, exist_ok=True)
    paths["sample"].parent.mkdir(parents=True, exist_ok=True)
    if not paths["sample"].exists():
        paths["sample"].write_text(
            "# 员工账号安全\n\n"
            "员工可在门户安全设置中重置密码，验证码有效期为十分钟。\n\n"
            "# 差旅报销\n\n差旅结束后十五个自然日内提交报销。\n",
            encoding="utf-8",
        )
    SQLiteIndexStore(paths["database"])
    _jwt_secret(settings)
    return {
        "data_dir": str(paths["data"]),
        "database": str(paths["database"]),
        "sample_document": str(paths["sample"]),
    }


def _model_adapters(settings: ChatProSettings):
    embedding_key = settings.embedding_api_key.get_secret_value()
    if (
        not settings.force_local_embedding
        and settings.embedding_base_url
        and embedding_key
        and "YOUR_" not in settings.embedding_base_url
    ):
        embedder = OpenAICompatibleEmbedding(
            settings.embedding_base_url,
            embedding_key,
            model=settings.embedding_model,
        )
        embedding_model = settings.embedding_model
    elif settings.force_local_embedding:
        embedder = HashEmbeddingClient()
        embedding_model = settings.embedding_model or "deterministic-hash-embedding-v1"
    else:
        embedder = LocalSentenceTransformerEmbedding(
            settings.local_embedding_model,
            device="cpu",
            cache_dir=settings.local_model_cache_dir,
        )
        embedding_model = settings.local_embedding_model
    rerank_key = settings.rerank_api_key.get_secret_value()
    if (
        not settings.force_local_rerank
        and settings.rerank_base_url
        and rerank_key
        and "YOUR_" not in settings.rerank_base_url
    ):
        reranker = OpenAICompatibleReranker(
            settings.rerank_base_url,
            settings.rerank_model,
            api_key=rerank_key,
        )
    elif settings.force_local_embedding or settings.force_local_rerank:
        reranker = None
    else:
        reranker = LocalCrossEncoderReranker(
            settings.local_rerank_model,
            device="cpu",
            cache_dir=settings.local_model_cache_dir,
        )
    llm_key = settings.llm_api_key.get_secret_value()
    if not settings.force_local_chat and settings.llm_base_url and llm_key:
        chat_model = OpenAIChatClient(
            settings.llm_base_url,
            llm_key,
            model=settings.chat_model,
            connect_timeout_seconds=settings.model_connect_timeout_seconds,
            read_timeout_seconds=settings.model_read_timeout_seconds,
            max_tokens=settings.generation_max_tokens,
            response_format=(
                {"type": "json_object"} if settings.generation_json_mode else None
            ),
            thinking=(
                {"type": settings.generation_thinking_mode}
                if settings.generation_thinking_mode != "default"
                else None
            ),
        )
    else:
        chat_model = LocalEvidenceChatClient()
    return embedder, chat_model, reranker, embedding_model


def create_local_app(settings: ChatProSettings | None = None) -> FastAPI:
    settings = settings or get_settings()
    paths = initialize_local_data(settings)
    store = SQLiteIndexStore(Path(paths["database"]))
    embedder, chat_model, reranker, embedding_model = _model_adapters(settings)
    indexer = IncrementalIndexer(store, embedder, embedding_model=embedding_model)
    vector_retriever = (
        FaissVectorRetriever(
            store,
            embedder,
            embedding_model=embedding_model,
        )
        if settings.vector_backend == "faiss"
        else None
    )
    retriever = HybridRetrievalPipeline(
        store,
        embedder,
        embedding_model=embedding_model,
        vector_retriever=vector_retriever,
        reranker=reranker,
        context_budget_chars=4000,
    )
    alignment_service = None
    if settings.citation_alignment_mode != "prompt-only":
        alignment_service = CitationAlignmentService(
            policy=AlignmentPolicy(
                lexical_threshold=settings.alignment_lexical_threshold,
                reranker_threshold=settings.alignment_reranker_threshold,
            ),
            reranker=(
                reranker if settings.citation_alignment_mode == "reranker" else None
            ),
        )
    chat_service = EvidenceBoundGenerator(
        chat_model,
        retriever=retriever,
        alignment_service=alignment_service,
        context_packer=ContextPackingService(
            ContextPackingPolicy(max_chars=settings.generation_context_budget_chars)
        ),
        sufficiency_policy=EvidenceSufficiencyPolicy(
            threshold=settings.evidence_sufficiency_threshold
        ),
        total_deadline_seconds=settings.generation_total_deadline_seconds,
    )
    jwt_auth = JWTAuthenticator(_jwt_secret(settings))
    tenancy = SQLiteTenancyStore(Path(paths["database"]))
    if tenancy.find(
        settings.demo_tenant_id,
        settings.demo_user_id,
        settings.demo_knowledge_base_id,
    ) is None:
        tenancy.upsert_membership(
            KnowledgeBaseMembership(
                tenant_id=settings.demo_tenant_id,
                user_id=settings.demo_user_id,
                knowledge_base_id=settings.demo_knowledge_base_id,
                role=Role.OWNER,
            )
        )
    authenticator = CompositeAuthenticator(
        jwt_auth,
        APIKeyAuthenticator([], loader=tenancy.api_key_records),
    )
    memberships = tenancy
    app = FastAPI(title="ChatChat Pro Local", version="0.1.0")
    app.add_middleware(
        LocalControlMiddleware,
        limiter=LocalRateLimiter(
            settings.rate_limit_requests,
            settings.rate_limit_window_seconds,
        ),
        timeout_seconds=settings.request_timeout_seconds,
    )
    app.include_router(router)
    app.include_router(ui_router)
    app.dependency_overrides[get_settings] = lambda: settings
    app.state.chatpro_settings = settings
    app.state.chatpro_data_dir = settings.data_dir.resolve()
    app.state.chatpro_store = store
    app.state.chatpro_indexer = indexer
    app.state.chatpro_parser_registry = ParserRegistry.local_default()
    app.state.chatpro_retriever = retriever
    app.state.chatpro_chat_service = chat_service
    app.state.chatpro_alignment_service = alignment_service
    app.state.chatpro_context_packer = chat_service.context_packer
    app.state.chatpro_sufficiency_policy = chat_service.sufficiency_policy
    app.state.chatpro_authenticator = authenticator
    app.state.chatpro_authorizer = Authorizer(memberships)
    app.state.chatpro_audit_logger = JSONLAuditLogger(
        settings.data_dir.resolve() / "traces" / "audit.jsonl"
    )
    app.state.chatpro_tracer = JSONLTracer(
        settings.data_dir.resolve() / "traces" / "traces.jsonl"
    )
    return app


def create_app() -> FastAPI:
    """Uvicorn factory entry point."""

    return create_local_app()
