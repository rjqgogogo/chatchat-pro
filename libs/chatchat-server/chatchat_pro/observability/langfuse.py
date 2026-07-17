"""Langfuse adapter using an injected or lazily imported SDK client."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from chatchat_pro.observability.tracing import MutableSpan, TraceContext, redact


class LangfuseTracer:
    def __init__(self, client) -> None:
        self.client = client

    @classmethod
    def from_credentials(cls, **credentials) -> "LangfuseTracer":
        from langfuse import Langfuse

        return cls(Langfuse(**credentials))

    @asynccontextmanager
    async def span(
        self,
        context: TraceContext,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
        parent_span_id: str | None = None,
    ):
        local = MutableSpan(context, name, attributes, parent_span_id)
        trace = self.client.trace(
            id=context.trace_id,
            user_id=context.user_id,
            metadata={
                "tenant_id": context.tenant_id,
                "knowledge_base_id": context.knowledge_base_id,
            },
        )
        remote = trace.span(
            id=local.span_id,
            name=name,
            metadata=redact(attributes or {}),
        )
        try:
            yield local
        except Exception as exc:
            local.set_attribute("error_type", type(exc).__name__)
            remote.end(level="ERROR", metadata=local.attributes)
            raise
        else:
            remote.end(level="DEFAULT", metadata=local.attributes)
