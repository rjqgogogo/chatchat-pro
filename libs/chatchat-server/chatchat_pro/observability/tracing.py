"""Vendor-neutral spans and append-only JSONL tracing."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SENSITIVE_KEYS = ("authorization", "token", "api_key", "secret", "password")


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if any(marker in key.casefold() for marker in SENSITIVE_KEYS)
            else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


class TraceContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tenant_id: str
    user_id: str
    knowledge_base_id: str


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    tenant_id: str
    user_id: str
    knowledge_base_id: str
    name: str
    status: str
    started_at: datetime
    duration_ms: float
    attributes: dict[str, Any] = Field(default_factory=dict)


class MutableSpan:
    def __init__(
        self,
        context: TraceContext,
        name: str,
        attributes: dict[str, Any] | None,
        parent_span_id: str | None,
    ) -> None:
        self.context = context
        self.name = name
        self.span_id = uuid.uuid4().hex
        self.parent_span_id = parent_span_id
        self.attributes = redact(attributes or {})
        self.started_at = datetime.now(UTC)
        self._started = time.perf_counter()

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes.update(redact({key: value}))

    def finish(self, status: str) -> TraceEvent:
        return TraceEvent(
            trace_id=self.context.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            tenant_id=self.context.tenant_id,
            user_id=self.context.user_id,
            knowledge_base_id=self.context.knowledge_base_id,
            name=self.name,
            status=status,
            started_at=self.started_at,
            duration_ms=(time.perf_counter() - self._started) * 1000,
            attributes=self.attributes,
        )


class JSONLTracer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def emit(self, event: TraceEvent) -> None:
        line = json.dumps(event.model_dump(mode="json"), ensure_ascii=False) + "\n"
        async with self._lock:
            await asyncio.to_thread(self._append, line)

    def _append(self, line: str) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)

    @asynccontextmanager
    async def span(
        self,
        context: TraceContext,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
        parent_span_id: str | None = None,
    ):
        span = MutableSpan(context, name, attributes, parent_span_id)
        try:
            yield span
        except Exception as exc:
            span.set_attribute("error_type", type(exc).__name__)
            await self.emit(span.finish("error"))
            raise
        else:
            await self.emit(span.finish("ok"))
