from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from chatchat_pro.config.settings import ChatProSettings
from chatchat_pro.domain.tenancy import Identity
from chatchat_pro.models.openai import HashEmbeddingClient, OpenAIEmbeddingClient
from chatchat_pro.models.real import (
    LocalCrossEncoderReranker,
    LocalSentenceTransformerEmbedding,
    OpenAICompatibleEmbedding,
    OpenAICompatibleReranker,
)
from chatchat_pro.runtime import create_local_app, initialize_local_data

REPO_ROOT = Path(__file__).resolve().parents[4]


def _settings(tmp_path: Path) -> ChatProSettings:
    return ChatProSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        jwt_secret="local-test-secret-with-at-least-24-characters",
        force_local_embedding=True,
        chat_model="test-chat",
        embedding_model="test-embedding",
    )


def test_local_initialization_is_idempotent_and_creates_public_sample(tmp_path):
    settings = _settings(tmp_path)

    first = initialize_local_data(settings)
    second = initialize_local_data(settings)

    assert first["database"].endswith("chatpro.db")
    assert Path(first["sample_document"]).is_file()
    assert first == second
    assert "密码" in Path(first["sample_document"]).read_text(encoding="utf-8")


def test_local_app_upload_retrieve_health_and_safe_config_end_to_end(tmp_path):
    settings = _settings(tmp_path)
    app = create_local_app(settings)
    client = TestClient(app)
    identity = Identity(
        tenant_id="local",
        user_id="demo",
        auth_method="jwt",
    )
    token = app.state.chatpro_authenticator.jwt.issue_token(identity)
    headers = {"Authorization": f"Bearer {token}"}

    health = client.get("/api/chatpro/v1/health")
    uploaded = client.post(
        "/api/chatpro/v1/knowledge-bases/demo/documents",
        headers=headers,
        files={
            "file": (
                "employee-guide.md",
                "# 账号安全\n\n密码重置验证码有效期为十分钟。".encode(),
                "text/markdown",
            )
        },
    )
    retrieved = client.post(
        "/api/chatpro/v1/retrieve",
        headers=headers,
        json={
            "query": "密码重置验证码有效期多久",
            "tenant_id": "local",
            "knowledge_base_id": "demo",
            "top_k": 3,
        },
    )
    safe = client.get("/api/chatpro/v1/config/safe")

    assert health.status_code == 200
    assert uploaded.status_code == 200
    assert uploaded.json()["operation_counts"]["create"] == 1
    assert retrieved.status_code == 200
    assert retrieved.json()["contexts"]
    assert "十分钟" in str(retrieved.json()["contexts"])
    assert settings.jwt_secret.get_secret_value() not in safe.text
    assert safe.json()["citation_alignment_mode"] == "prompt-only"
    assert (
        app.state.chatpro_chat_service.alignment_service
        is app.state.chatpro_alignment_service
    )
    assert app.state.chatpro_alignment_service is None
    assert app.state.chatpro_chat_service.context_packer is not None
    assert app.state.chatpro_chat_service.sufficiency_policy is not None


def test_remote_embedding_adapter_uses_openai_shape_without_exposing_key():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    async def exercise():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        adapter = OpenAIEmbeddingClient(
            "https://models.example/v1",
            "embedding-secret",
            default_model="bge-m3",
            client=client,
        )
        vectors = await adapter.embed(["甲", "乙"], "")
        await client.aclose()
        return adapter, vectors

    import asyncio

    adapter, vectors = asyncio.run(exercise())

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert requests[0].url.path == "/v1/embeddings"
    assert requests[0].headers["authorization"] == "Bearer embedding-secret"
    assert "embedding-secret" not in repr(adapter)


def test_hash_embedding_is_deterministic_cpu_fallback():
    import asyncio

    embedder = HashEmbeddingClient(dimensions=64)
    first = asyncio.run(embedder.embed(["本机向量"], "hash-v1"))
    second = asyncio.run(embedder.embed(["本机向量"], "hash-v1"))

    assert first == second
    assert len(first[0]) == 64


def test_windows_local_scripts_and_portfolio_docs_exist():
    required = [
        "scripts/init_chatpro_local.ps1",
        "scripts/start_chatpro_local.ps1",
        "scripts/check_chatpro_health.ps1",
        "scripts/smoke_chatpro_local.ps1",
        "scripts/demo_chatpro_local.ps1",
        "scripts/run_chatpro_benchmark_v2.ps1",
        "scripts/run_chatpro_generation_benchmark.ps1",
        "scripts/run_chatpro_load_smoke.ps1",
        "docs/chatchat_pro/ARCHITECTURE.md",
        "docs/chatchat_pro/API_EXAMPLES.md",
        "docs/chatchat_pro/INTERVIEW_NOTES.md",
        "docs/chatchat_pro/PERFORMANCE.md",
        "docs/chatchat_pro/SECURITY.md",
    ]

    assert all((REPO_ROOT / item).is_file() for item in required)


def test_runtime_selects_real_models_for_configured_profile(tmp_path):
    from chatchat_pro.runtime import _model_adapters

    settings = ChatProSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        embedding_base_url="https://embedding.example/v1",
        embedding_api_key="embedding-secret",
        embedding_model="BAAI/bge-m3",
        rerank_base_url="https://rerank.example/v1",
        rerank_api_key="rerank-secret",
        rerank_model="BAAI/bge-reranker-v2-m3",
        chat_model="test-chat",
    )
    embedder, _, reranker, embedding_model = _model_adapters(settings)

    assert isinstance(embedder, OpenAICompatibleEmbedding)
    assert isinstance(reranker, OpenAICompatibleReranker)
    assert embedding_model == "BAAI/bge-m3"


def test_runtime_local_default_adapters_are_real_and_cpu_bound(tmp_path):
    from chatchat_pro.runtime import _model_adapters

    settings = ChatProSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        chat_model="test-chat",
    )
    embedder, _, reranker, embedding_model = _model_adapters(settings)

    assert isinstance(embedder, LocalSentenceTransformerEmbedding)
    assert isinstance(reranker, LocalCrossEncoderReranker)
    assert embedder.device == "cpu"
    assert reranker.device == "cpu"
    assert embedding_model == settings.local_embedding_model
