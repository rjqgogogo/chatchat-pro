"""Append-only JSONL audit logging with credential redaction."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol

from chatchat_pro.domain.tenancy import AuditEvent, AuditOutcome, Identity

SENSITIVE_KEYS = ("authorization", "token", "api_key", "secret", "password")


class AuditLogger(Protocol):
    async def record(
        self,
        *,
        identity: Identity,
        action: str,
        resource: str,
        outcome: AuditOutcome,
        metadata: dict[str, object] | None = None,
    ) -> None: ...


def _redact(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if any(marker in key.casefold() for marker in SENSITIVE_KEYS)
            else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


class JSONLAuditLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def record(
        self,
        *,
        identity: Identity,
        action: str,
        resource: str,
        outcome: AuditOutcome,
        metadata: dict[str, object] | None = None,
    ) -> None:
        event = AuditEvent(
            tenant_id=identity.tenant_id,
            actor_id=identity.user_id,
            auth_method=identity.auth_method,
            action=action,
            resource=resource,
            outcome=outcome,
            metadata=_redact(metadata or {}),
        )
        line = json.dumps(event.model_dump(mode="json"), ensure_ascii=False) + "\n"
        async with self._lock:
            await asyncio.to_thread(self._append, line)

    def _append(self, line: str) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)
