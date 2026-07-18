"""Evidence policy, validated generation and SSE stream orchestration."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from chatchat_pro.domain.generation import (
    ContextPackingAuditRecord,
    FinalEvent,
    GeneratedAnswer,
    TokenEvent,
)
from chatchat_pro.domain.retrieval import RetrievalResult, RetrievalScope
from chatchat_pro.generation.alignment import CitationAlignmentService
from chatchat_pro.generation.citations import (
    CitationValidationError,
    CitationValidator,
)
from chatchat_pro.generation.context_packing import (
    ContextPackingResult,
    ContextPackingService,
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
from chatchat_pro.generation.sufficiency import (
    EvidenceSufficiencyPolicy,
    SufficiencyDecision,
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
        context_packer: ContextPackingService | None = None,
        sufficiency_policy: EvidenceSufficiencyPolicy | None = None,
    ) -> None:
        self.model = model
        self.policy = policy or EvidencePolicy()
        self.validator = validator or CitationValidator(strict=False)
        self.retriever = retriever
        self.prompt_version = prompt_version
        self.alignment_service = alignment_service
        self.context_packer = context_packer
        self.sufficiency_policy = sufficiency_policy

    def _evidence_score(self, retrieval: RetrievalResult) -> float:
        return max((context.score for context in retrieval.contexts), default=0.0)

    def _sufficiency(
        self, retrieval: RetrievalResult
    ) -> SufficiencyDecision | None:
        if self.sufficiency_policy is None:
            return None
        return self.sufficiency_policy.evaluate(retrieval)

    def _has_evidence(
        self,
        retrieval: RetrievalResult,
        decision: SufficiencyDecision | None = None,
    ) -> bool:
        if decision is not None:
            return decision.sufficient
        return (
            len(retrieval.contexts) >= self.policy.min_contexts
            and self._evidence_score(retrieval) >= self.policy.min_score
        )

    def _insufficient(
        self,
        retrieval: RetrievalResult,
        decision: SufficiencyDecision | None = None,
        packing: ContextPackingResult | None = None,
    ) -> GeneratedAnswer:
        return GeneratedAnswer(
            status="insufficient_evidence",
            text=self.policy.uncertainty_message,
            evidence_score=self._evidence_score(retrieval),
            prompt_version=self.prompt_version,
            sufficiency_score=decision.score if decision else None,
            sufficiency_reasons=decision.reasons if decision else [],
            sufficiency_version=decision.version if decision else None,
            context_packing_version=packing.version if packing else None,
            context_count_before=packing.input_count if packing else None,
            context_count_after=len(packing.contexts) if packing else None,
            context_chars_before=packing.input_chars if packing else None,
            context_chars_after=packing.output_chars if packing else None,
            context_packing_records=(
                [
                    ContextPackingAuditRecord(
                        citation_id=record.citation_id,
                        action=record.action,
                        reason=record.reason,
                        target_citation_id=record.target_citation_id,
                    )
                    for record in packing.records
                ]
                if packing
                else []
            ),
        )

    def _pack(
        self, retrieval: RetrievalResult
    ) -> tuple[RetrievalResult, ContextPackingResult | None]:
        if self.context_packer is None:
            return retrieval, None
        packed = self.context_packer.pack(retrieval)
        return retrieval.model_copy(update={"contexts": packed.contexts}), packed

    @staticmethod
    def _diagnostics(
        answer: GeneratedAnswer,
        decision: SufficiencyDecision | None,
        packing: ContextPackingResult | None,
    ) -> GeneratedAnswer:
        return answer.model_copy(
            update={
                "sufficiency_score": decision.score if decision else None,
                "sufficiency_reasons": decision.reasons if decision else [],
                "sufficiency_version": decision.version if decision else None,
                "context_packing_version": packing.version if packing else None,
                "context_count_before": packing.input_count if packing else None,
                "context_count_after": len(packing.contexts) if packing else None,
                "context_chars_before": packing.input_chars if packing else None,
                "context_chars_after": packing.output_chars if packing else None,
                "context_packing_records": (
                    [
                        ContextPackingAuditRecord(
                            citation_id=record.citation_id,
                            action=record.action,
                            reason=record.reason,
                            target_citation_id=record.target_citation_id,
                        )
                        for record in packing.records
                    ]
                    if packing
                    else []
                ),
            }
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
        citation_aliases: dict[str, str] | None = None,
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
                {
                    **(
                        self.alignment_service.citation_aliases
                        if self.alignment_service is not None
                        else {}
                    ),
                    **(citation_aliases or {}),
                }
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
        retrieval, packing = self._pack(retrieval)
        decision = self._sufficiency(retrieval)
        if not self._has_evidence(retrieval, decision):
            return self._insufficient(retrieval, decision, packing)
        messages = build_evidence_prompt(
            query, retrieval.contexts, version=self.prompt_version
        )
        text = await self.model.complete(messages)
        if self.prompt_version == PROMPT_V3:
            answer = await self._structured_answer(
                text,
                retrieval,
                packing.citation_aliases if packing else None,
            )
        else:
            answer = self._validate(text, retrieval)
        return self._diagnostics(answer, decision, packing)

    async def chat_stream(
        self, query: str, scope: RetrievalScope, *, top_k: int = 5
    ) -> AsyncIterator[dict[str, str]]:
        if self.retriever is None:
            raise RuntimeError("A retriever is required for chat streaming.")
        retrieval = await self.retriever.retrieve(query, scope, top_k=top_k)
        retrieval, packing = self._pack(retrieval)
        decision = self._sufficiency(retrieval)
        if not self._has_evidence(retrieval, decision):
            answer = self._insufficient(retrieval, decision, packing)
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
            answer = await self._structured_answer(
                "".join(tokens),
                retrieval,
                packing.citation_aliases if packing else None,
            )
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
        answer = self._diagnostics(answer, decision, packing)
        yield {
            "event": "final",
            "data": json.dumps(
                FinalEvent(answer=answer).model_dump(mode="json"),
                ensure_ascii=False,
            ),
        }
