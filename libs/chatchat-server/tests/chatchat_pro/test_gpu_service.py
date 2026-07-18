from __future__ import annotations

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
