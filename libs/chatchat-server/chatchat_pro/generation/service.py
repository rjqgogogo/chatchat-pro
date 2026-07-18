"""Evidence policy, validated generation and SSE stream orchestration."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from chatchat_pro.domain.generation import FinalEvent, GeneratedAnswer, TokenEvent
from chatchat_pro.domain.retrieval import RetrievalResult, RetrievalScope
from chatchat_pro.generation.alignment import CitationAlignmentService
from chatchat_pro.generation.citations import (
    CitationValidationError,
    CitationValidator,
)
from chatchat_pro.generation.prompt import (
    PROMPT_V3,
    PROMPT_VERSION,
    build_evidence_prompt,
)
from chatchat_pro.generation.structured import (
    StructuredGenerationError,
    parse_with_one_repair,
    render_claims,
    validate_structured_allowlist,
)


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
        prompt_version: str = PROMPT_VERSION,
        alignment_service: CitationAlignmentService | None = None,
    ) -> None:
        self.model = model
        self.policy = policy or EvidencePolicy()
        self.validator = validator or CitationValidator(strict=False)
        self.retriever = retriever
        self.prompt_version = prompt_version
        self.alignment_service = alignment_service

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
            prompt_version=self.prompt_version,
        )

    def _validate(self, text: str, retrieval: RetrievalResult) -> GeneratedAnswer:
        try:
            validated = self.validator.validate(text, retrieval.contexts)
        except CitationValidationError:
            return GeneratedAnswer(
                status="validation_failed",
                text=self.policy.validation_message,
                evidence_score=self._evidence_score(retrieval),
                prompt_version=self.prompt_version,
            )
        return GeneratedAnswer(
            status="answered",
            text=validated.text,
            citations=validated.citations,
            evidence_score=self._evidence_score(retrieval),
            prompt_version=self.prompt_version,
        )

    def _structured_failure(self, retrieval: RetrievalResult) -> GeneratedAnswer:
        return GeneratedAnswer(
            status="validation_failed",
            text=self.policy.validation_message,
            evidence_score=self._evidence_score(retrieval),
            validator_errors=["structured_output_repair_failed"],
            prompt_version=self.prompt_version,
        )

    async def _structured_answer(
        self,
        raw_text: str,
        retrieval: RetrievalResult,
    ) -> GeneratedAnswer:
        allowed = [context.citation.citation_id for context in retrieval.contexts]
        try:
            parsed = await parse_with_one_repair(raw_text, self.model, allowed)
        except StructuredGenerationError:
            return self._structured_failure(retrieval)
        answer = validate_structured_allowlist(
            parsed.draft,
            retrieval.contexts,
            evidence_score=self._evidence_score(retrieval),
            repair_attempted=parsed.repair_attempted,
            uncertainty_message=self.policy.uncertainty_message,
            citation_aliases=(
                self.alignment_service.citation_aliases
                if self.alignment_service is not None
                else None
            ),
        )
        if self.alignment_service is None or not answer.claims:
            return answer
        aligned = await self.alignment_service.align(answer.claims, retrieval.contexts)
        errors = [*answer.validator_errors, *aligned.errors]
        for record in aligned.records:
            if not record.supported:
                errors.append(f"claim_{record.claim_index}:citation_alignment_removed")
        errors = list(dict.fromkeys(errors))
        if not aligned.claims:
            return GeneratedAnswer(
                status="insufficient_evidence",
                text=self.policy.uncertainty_message,
                evidence_score=answer.evidence_score,
                uncertainty=self.policy.uncertainty_message,
                missing_evidence=answer.missing_evidence,
                validator_errors=errors,
                prompt_version=self.prompt_version,
                validator_version=self.alignment_service.version,
                alignment_score=aligned.score,
                alignment=aligned.records,
            )
        allowed = {
            context.citation.citation_id: context.citation
            for context in retrieval.contexts
        }
        citation_ids = list(
            dict.fromkeys(
                citation_id
                for claim in aligned.claims
                for citation_id in claim.citation_ids
            )
        )
        status = (
            "partial"
            if answer.status == "partial" or aligned.removed_claim_indexes
            else "answered"
        )
        return answer.model_copy(
            update={
                "status": status,
                "text": render_claims(aligned.claims),
                "citations": [allowed[item] for item in citation_ids],
                "claims": aligned.claims,
                "validator_errors": errors,
                "validator_version": self.alignment_service.version,
                "alignment_score": aligned.score,
                "alignment": aligned.records,
            }
        )

    async def generate(self, query: str, retrieval: RetrievalResult) -> GeneratedAnswer:
        if not self._has_evidence(retrieval):
            return self._insufficient(retrieval)
        messages = build_evidence_prompt(
            query, retrieval.contexts, version=self.prompt_version
        )
        text = await self.model.complete(messages)
        if self.prompt_version == PROMPT_V3:
            return await self._structured_answer(text, retrieval)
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
        messages = build_evidence_prompt(
            query, retrieval.contexts, version=self.prompt_version
        )
        tokens: list[str] = []
        async for token in self.model.stream(messages):
            tokens.append(token)
            if self.prompt_version != PROMPT_V3:
                yield {
                    "event": "token",
                    "data": TokenEvent(delta=token).model_dump_json(),
                }
        if self.prompt_version == PROMPT_V3:
            answer = await self._structured_answer("".join(tokens), retrieval)
            if answer.status in {"answered", "partial"}:
                for index in range(0, len(answer.text), 24):
                    yield {
                        "event": "token",
                        "data": TokenEvent(
                            delta=answer.text[index : index + 24]
                        ).model_dump_json(),
                    }
        else:
            answer = self._validate("".join(tokens), retrieval)
        yield {
            "event": "final",
            "data": json.dumps(
                FinalEvent(answer=answer).model_dump(mode="json"),
                ensure_ascii=False,
            ),
        }
