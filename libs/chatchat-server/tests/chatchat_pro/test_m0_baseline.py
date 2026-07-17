from __future__ import annotations

import importlib
import json

from click.testing import CliRunner

from chatchat_pro.cli import main
from chatchat_pro.doctor import run_doctor


def test_upstream_knowledge_base_and_chat_packages_import_without_api_key(
    monkeypatch,
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CHATPRO_LLM_API_KEY", raising=False)

    assert importlib.import_module("chatchat.server.knowledge_base")
    assert importlib.import_module("chatchat.server.chat")


def test_doctor_reports_python_and_editable_install_without_secrets(monkeypatch):
    secret = "test-secret-that-must-not-leak"
    monkeypatch.setenv("CHATPRO_LLM_API_KEY", secret)

    report = run_doctor()

    assert report["ok"] is True
    assert secret not in json.dumps(report)
    assert {check["name"] for check in report["checks"]} >= {
        "python",
        "editable-install",
        "chatchat.server.knowledge_base",
        "chatchat.server.chat",
    }


def test_chatpro_doctor_command_is_machine_readable():
    result = CliRunner().invoke(main, ["doctor"])

    assert result.exit_code == 0
    assert json.loads(result.output)["ok"] is True
