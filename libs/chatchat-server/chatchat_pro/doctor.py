"""Import-only diagnostics for the ChatChat Pro development environment."""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Check:
    """One diagnostic result safe to print in logs or a terminal."""

    name: str
    ok: bool
    detail: str
    required: bool = True


def _module_check(name: str) -> Check:
    try:
        importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - exercised with monkeypatch
        return Check(name=name, ok=False, detail=type(exc).__name__)
    return Check(name=name, ok=True, detail="imported")


def run_doctor() -> dict[str, object]:
    """Return diagnostics without loading dotenv files or exposing secrets."""

    version = sys.version_info
    python_ok = version.major == 3 and version.minor == 11
    checks = [
        Check("python", python_ok, platform.python_version()),
        _module_check("chatchat.server.knowledge_base"),
        _module_check("chatchat.server.chat"),
        _module_check("fastapi"),
        _module_check("pydantic"),
        _module_check("fitz"),
        _module_check("faiss"),
    ]
    try:
        upstream_version = importlib.metadata.version("langchain-chatchat")
    except importlib.metadata.PackageNotFoundError:
        upstream_version = "not-installed"
        checks.append(Check("editable-install", False, upstream_version))
    else:
        checks.append(Check("editable-install", True, upstream_version))

    from chatchat_pro.config.settings import ChatProSettings

    settings = ChatProSettings()
    return {
        "service": "ChatChat Pro",
        "profile": settings.profile,
        "ok": all(check.ok for check in checks if check.required),
        "checks": [asdict(check) for check in checks],
        "config": settings.safe_dump(),
    }
