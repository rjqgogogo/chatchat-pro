"""Local-first settings with an explicit secret-free public projection."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChatProSettings(BaseSettings):
    """Settings read from ``CHATPRO_*`` variables and the local env file."""

    model_config = SettingsConfigDict(
        env_prefix="CHATPRO_",
        env_file=".env.chatpro",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    env: str = "development"
    profile: Literal["local-lite", "full"] = "local-lite"

    llm_base_url: str = Field(
        default="",
        validation_alias=AliasChoices("CHATPRO_LLM_BASE_URL", "DEEPSEEK_BASE_URL"),
    )
    llm_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("CHATPRO_LLM_API_KEY", "DEEPSEEK_API_KEY"),
    )
    chat_model: str = Field(
        default="",
        validation_alias=AliasChoices("CHATPRO_CHAT_MODEL", "DEEPSEEK_MODEL"),
    )
    embedding_base_url: str = ""
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = ""
    rerank_base_url: str = ""
    rerank_api_key: SecretStr = SecretStr("")
    rerank_model: str = ""
    local_embedding_model: str = "BAAI/bge-small-zh-v1.5"
    local_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    local_model_cache_dir: Path = Path("./data/chatpro/models")
    force_local_rerank: bool = False
    citation_alignment_mode: Literal[
        "prompt-only", "deterministic", "reranker"
    ] = "prompt-only"
    alignment_lexical_threshold: float = Field(default=0.08, ge=0, le=1)
    alignment_reranker_threshold: float = 0.0
    evidence_sufficiency_threshold: float = 0.0
    generation_context_budget_chars: int = Field(default=6_000, ge=256)
    generation_max_tokens: int = Field(default=900, ge=64, le=4_096)
    generation_json_mode: bool = False
    generation_thinking_mode: Literal["default", "enabled", "disabled"] = "default"
    model_connect_timeout_seconds: float = Field(default=15.0, gt=0)
    model_read_timeout_seconds: float = Field(default=90.0, gt=0)
    generation_total_deadline_seconds: float = Field(default=100.0, gt=0)

    database_url: str = "sqlite:///./data/chatpro.db"
    vector_backend: Literal["faiss", "chroma", "milvus", "memory"] = "faiss"
    data_dir: Path = Path("./data/chatpro")
    trace_backend: Literal["jsonl", "langfuse", "none"] = "jsonl"

    redis_url: str = ""
    milvus_uri: str = ""
    mineru_endpoint: str = ""
    jwt_secret: SecretStr = SecretStr("")
    access_token_minutes: int = 60
    force_local_embedding: bool = False
    force_local_chat: bool = False
    server_host: str = "127.0.0.1"
    server_port: int = 7861
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    rate_limit_requests: int = Field(default=120, gt=0)
    rate_limit_window_seconds: float = Field(default=60.0, gt=0)
    demo_tenant_id: str = "local"
    demo_user_id: str = "demo"
    demo_knowledge_base_id: str = "demo"

    def safe_dump(self) -> dict[str, object]:
        """Return operational settings with credentials reduced to booleans."""

        return {
            "env": self.env,
            "profile": self.profile,
            "chat_model": self.chat_model,
            "embedding_model": self.embedding_model,
            "rerank_model": self.rerank_model,
            "citation_alignment_mode": self.citation_alignment_mode,
            "database_backend": self.database_url.split(":", maxsplit=1)[0],
            "vector_backend": self.vector_backend,
            "trace_backend": self.trace_backend,
            "credentials": {
                "llm": bool(self.llm_api_key.get_secret_value()),
                "embedding": bool(self.embedding_api_key.get_secret_value()),
                "rerank": bool(self.rerank_api_key.get_secret_value()),
                "jwt": bool(self.jwt_secret.get_secret_value()),
            },
            "optional_services": {
                "redis": bool(self.redis_url),
                "milvus": bool(self.milvus_uri),
                "mineru": bool(self.mineru_endpoint),
            },
            "request_controls": {
                "timeout_seconds": self.request_timeout_seconds,
                "rate_limit_requests": self.rate_limit_requests,
                "rate_limit_window_seconds": self.rate_limit_window_seconds,
            },
            "generation": {
                "alignment_lexical_threshold": self.alignment_lexical_threshold,
                "alignment_reranker_threshold": self.alignment_reranker_threshold,
                "evidence_sufficiency_threshold": self.evidence_sufficiency_threshold,
                "context_budget_chars": self.generation_context_budget_chars,
                "max_tokens": self.generation_max_tokens,
                "json_mode": self.generation_json_mode,
                "thinking_mode": self.generation_thinking_mode,
                "total_deadline_seconds": self.generation_total_deadline_seconds,
            },
        }


@lru_cache(maxsize=1)
def get_settings() -> ChatProSettings:
    """Load settings once per process."""

    return ChatProSettings()
