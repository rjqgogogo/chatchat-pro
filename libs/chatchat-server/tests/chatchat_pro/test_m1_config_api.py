from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from chatchat_pro.api.router import router
from chatchat_pro.config.settings import ChatProSettings, get_settings


def test_settings_use_chatpro_prefix_and_safe_dump_hides_secrets(monkeypatch, tmp_path):
    secret_values = {
        "CHATPRO_LLM_API_KEY": "llm-secret-value",
        "CHATPRO_EMBEDDING_API_KEY": "embedding-secret-value",
        "CHATPRO_RERANK_API_KEY": "rerank-secret-value",
        "CHATPRO_JWT_SECRET": "jwt-secret-value",
    }
    for name, value in secret_values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CHATPRO_DATA_DIR", str(tmp_path))

    settings = ChatProSettings(_env_file=None)
    serialized = json.dumps(settings.safe_dump(), ensure_ascii=False)

    assert settings.llm_api_key == SecretStr("llm-secret-value")
    assert settings.profile == "local-lite"
    assert settings.vector_backend == "faiss"
    assert not any(value in serialized for value in secret_values.values())
    assert settings.safe_dump()["credentials"]["llm"] is True


def test_health_and_safe_config_are_typed_and_secret_free(monkeypatch, tmp_path):
    secret = "api-secret-must-not-appear"
    settings = ChatProSettings(
        _env_file=None,
        llm_api_key=secret,
        data_dir=tmp_path,
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)

    health = client.get("/api/chatpro/v1/health")
    safe_config = client.get("/api/chatpro/v1/config/safe")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["api_version"] == "v1"
    assert safe_config.status_code == 200
    assert safe_config.json()["profile"] == "local-lite"
    assert secret not in safe_config.text


def test_router_contract_uses_versioned_prefix():
    paths = {route.path for route in router.routes}

    assert {
        "/api/chatpro/v1/health",
        "/api/chatpro/v1/config/safe",
    } <= paths
    assert all(path.startswith("/api/chatpro/v1/") for path in paths)
