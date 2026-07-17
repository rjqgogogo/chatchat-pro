"""Evidence policy, validated generation and SSE stream orchestration."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from chatchat_pro.domain.generation import FinalEvent, GeneratedAnswer, TokenEvent
from chatchat_pro.domain.retrieval import RetrievalResult, RetrievalScope
from chatchat_pro.generation.citations import (
    CitationValidationError,
    CitationValidator,
)
from chatchat_pro.generation.prompt import build_evidence_prompt


class GenerationModel(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...

    def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]: ...


class Retriever(Protocol):
    async def retrieve(
        self, query: str, scope: RetrievalScope, *, top_k: int = 5
    ) -> RetrievalResult: ...


@dataclass(frozen=True)
class EvidencePolicy:
    min_contexts: int = 1
    min_score: float = 0.0
    uncertainty_message: str = "当前知识库证据不足，暂不作答。"
    validation_message: str = "回答引用校验未通过，暂不返回该回答。"


class EvidenceBoundGenerator:
    def __init__(
        self,
        model: GenerationModel,
        policy: EvidencePolicy | None = None,
        *,
        validator: CitationValidator | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self.model = model
        self.policy = policy or EvidencePolicy()
        self.validator = validator or CitationValidator(strict=False)
        self.retriever = retriever

    def _evidence_score(self, retrieval: RetrievalResult) -> float:
        return max((context.score for context in retrieval.contexts), default=0.0)

    def _has_evidence(self, retrieval: RetrievalResult) -> bool:
        return (
            len(retrieval.contexts) >= self.policy.min_contexts
            and self._evidence_score(retrieval) >= self.policy.min_score
        )

    def _insufficient(self, retrieval: RetrievalResult) -> GeneratedAnswer:
        return GeneratedAnswer(
            status="insufficient_evidence",
            text=self.policy.uncertainty_message,
            evidence_score=self._evidence_score(retrieval),
        )

    def _validate(self, text: str, retrieval: RetrievalResult) -> GeneratedAnswer:
        try:
            validated = self.validator.validate(text, retrieval.contexts)
        except CitationValidationError:
            return GeneratedAnswer(
                status="validation_failed",
                text=self.policy.validation_message,
                evidence_score=self._evidence_score(retrieval),
            )
        return GeneratedAnswer(
            status="answered",
            text=validated.text,
            citations=validated.citations,
            evidence_score=self._evidence_score(retrieval),
        )

    async def generate(self, query: str, retrieval: RetrievalResult) -> GeneratedAnswer:
        if not self._has_evidence(retrieval):
            return self._insufficient(retrieval)
        messages = build_evidence_prompt(query, retrieval.contexts)
        text = await self.model.complete(messages)
        return self._validate(text, retrieval)

    async def chat_stream(
        self, query: str, scope: RetrievalScope, *, top_k: int = 5
    ) -> AsyncIterator[dict[str, str]]:
        if self.retriever is None:
            raise RuntimeError("A retriever is required for chat streaming.")
        retrieval = await self.retriever.retrieve(query, scope, top_k=top_k)
        if not self._has_evidence(retrieval):
            answer = self._insufficient(retrieval)
            yield {
                "event": "final",
                "data": FinalEvent(answer=answer).model_dump_json(),
            }
            return
        messages = build_evidence_prompt(query, retrieval.contexts)
        tokens: list[str] = []
        async for token in self.model.stream(messages):
            tokens.append(token)
            yield {
                "event": "token",
                "data": TokenEvent(delta=token).model_dump_json(),
            }
        answer = self._validate("".join(tokens), retrieval)
        yield {
            "event": "final",
            "data": json.dumps(
                FinalEvent(answer=answer).model_dump(mode="json"),
                ensure_ascii=False,
            ),
        }
