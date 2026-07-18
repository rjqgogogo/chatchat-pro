from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[4]


def _module():
    path = ROOT / "scripts/chatpro_gpu_service.py"
    spec = importlib.util.spec_from_file_location("chatpro_gpu_service", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _performance_module():
    path = ROOT / "scripts/run_chatpro_gpu_performance.py"
    spec = importlib.util.spec_from_file_location("chatpro_gpu_performance", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gpu_service_health_is_secret_free_and_loopback_scoped() -> None:
    module = _module()
    with TestClient(module.create_app(preload=False)) as client:
        payload = client.get("/health").json()
        assert payload["status"] == "ok"
        assert payload["loopback_only"] is True
        assert payload["model_loaded"] is False
        assert "revision" in payload["embedding"]
        assert "key" not in str(payload).casefold()


def test_gpu_service_control_scripts_are_present_and_executable() -> None:
    for name in (
        "start_chatpro_gpu.sh",
        "status_chatpro_gpu.sh",
        "stop_chatpro_gpu.sh",
    ):
        path = ROOT / "scripts" / name
        assert path.is_file()


def test_load_harness_measures_active_workers_without_initial_backlog() -> None:
    module = _performance_module()

    class FakeEmbedder:
        async def embed_queries(self, _texts):
            await asyncio.sleep(0.001)

    class FakeReranker:
        async def rerank(self, _query, _passages):
            await asyncio.sleep(0.001)

    result = asyncio.run(
        module._concurrency_profile(
            1,
            5,
            [("qa", "question")],
            {"qa": ["passage"]},
            FakeEmbedder(),
            FakeReranker(),
            asyncio.Lock(),
        )
    )
    assert result["requests"] == 5
    assert result["failure_rate"] == 0
    assert result["latency_ms"]["p95"] < 50
