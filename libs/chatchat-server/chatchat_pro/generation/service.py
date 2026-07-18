"""Evidence policy, validated generation and SSE stream orchestration."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from chatchat_pro.domain.generation import (
    ClaimAudit,
    ContextPackingAuditRecord,
    FinalEvent,
    GeneratedAnswer,
    GenerationTiming,
    RetrievalEvent,
    StartedEvent,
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
    PROMPT_VERSION,
    build_evidence_prompt,
    is_structured_prompt,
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
from chatchat_pro.models.openai import ModelServiceError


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
        total_deadline_seconds: float = 100.0,
    ) -> None:
        if total_deadline_seconds <= 0:
            raise ValueError("total_deadline_seconds must be positive")
        self.model = model
        self.policy = policy or EvidencePolicy()
        self.validator = validator or CitationValidator(strict=False)
        self.retriever = retriever
        self.prompt_version = prompt_version
        self.alignment_service = alignment_service
        self.context_packer = context_packer
        self.sufficiency_policy = sufficiency_policy
        self.total_deadline_seconds = total_deadline_seconds

    def _remaining(self, request_started: float) -> float:
        elapsed = time.perf_counter() - request_started
        return max(self.total_deadline_seconds - elapsed, 0.001)

    def _runtime_failure(
        self,
        retrieval: RetrievalResult,
        code: str,
    ) -> GeneratedAnswer:
        return GeneratedAnswer(
            status="validation_failed",
            text=self.policy.validation_message,
            evidence_score=self._evidence_score(retrieval),
            validator_errors=[code],
            prompt_version=self.prompt_version,
        )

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
            context_packing_cache_hit=packing.cache_hit if packing else False,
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
        retrieval: RetrievalResult,
        timings: dict[str, float],
        request_started: float,
    ) -> GeneratedAnswer:
        retrieval_timings = retrieval.timings_ms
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
                "context_packing_cache_hit": (
                    packing.cache_hit if packing else False
                ),
                "timings_ms": GenerationTiming(
                    query_preprocess_ms=retrieval_timings.get(
                        "query_preprocess_ms", 0.0
                    ),
                    retrieval_ms=retrieval_timings.get(
                        "retrieval_ms", timings.get("retrieval_ms", 0.0)
                    ),
                    rerank_ms=retrieval_timings.get("rerank_ms", 0.0),
                    context_packing_ms=timings.get("context_packing_ms", 0.0),
                    model_connection_ms=timings.get("model_connection_ms", 0.0),
                    generation_ms=timings.get("generation_ms", 0.0),
                    structured_parse_ms=timings.get("structured_parse_ms", 0.0),
                    citation_validation_ms=timings.get(
                        "citation_validation_ms", 0.0
                    ),
                    total_ms=(time.perf_counter() - request_started) * 1000,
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
        timings: dict[str, float] | None = None,
    ) -> GeneratedAnswer:
        timing_data = timings if timings is not None else {}
        allowed = [context.citation.citation_id for context in retrieval.contexts]
        parse_started = time.perf_counter()
        try:
            parsed = await parse_with_one_repair(raw_text, self.model, allowed)
        except StructuredGenerationError:
            timing_data["structured_parse_ms"] = (
                time.perf_counter() - parse_started
            ) * 1000
            return self._structured_failure(retrieval)
        timing_data["structured_parse_ms"] = (
            time.perf_counter() - parse_started
        ) * 1000
        validation_started = time.perf_counter()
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
            prompt_version=self.prompt_version,
        )
        if self.alignment_service is None or not answer.claims:
            timing_data["citation_validation_ms"] = (
                time.perf_counter() - validation_started
            ) * 1000
            return answer
        aligned = await self.alignment_service.align(answer.claims, retrieval.contexts)
        errors = [*answer.validator_errors, *aligned.errors]
        for record in aligned.records:
            if not record.supported:
                errors.append(f"claim_{record.claim_index}:citation_alignment_removed")
        errors = list(dict.fromkeys(errors))
        if not aligned.claims:
            result = GeneratedAnswer(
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
                alignment_cache_hit=aligned.cache_hit,
                citation_audit=answer.citation_audit,
                claim_audit=ClaimAudit(
                    raw_count=answer.claim_audit.raw_count,
                    supported_count=0,
                    cited_count=0,
                    removed_count=answer.claim_audit.raw_count,
                ),
            )
            timing_data["citation_validation_ms"] = (
                time.perf_counter() - validation_started
            ) * 1000
            return result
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
        result = answer.model_copy(
            update={
                "status": status,
                "text": render_claims(aligned.claims),
                "citations": [allowed[item] for item in citation_ids],
                "claims": aligned.claims,
                "validator_errors": errors,
                "validator_version": self.alignment_service.version,
                "alignment_score": aligned.score,
                "alignment": aligned.records,
                "alignment_cache_hit": aligned.cache_hit,
                "claim_audit": ClaimAudit(
                    raw_count=answer.claim_audit.raw_count,
                    supported_count=len(aligned.claims),
                    cited_count=sum(
                        bool(claim.citation_ids) for claim in aligned.claims
                    ),
                    removed_count=(
                        answer.claim_audit.raw_count - len(aligned.claims)
                    ),
                ),
            }
        )
        timing_data["citation_validation_ms"] = (
            time.perf_counter() - validation_started
        ) * 1000
        return result

    async def generate(self, query: str, retrieval: RetrievalResult) -> GeneratedAnswer:
        request_started = time.perf_counter()
        timings: dict[str, float] = {}
        packing_started = time.perf_counter()
        retrieval, packing = self._pack(retrieval)
        timings["context_packing_ms"] = (
            time.perf_counter() - packing_started
        ) * 1000
        decision = self._sufficiency(retrieval)
        if not self._has_evidence(retrieval, decision):
            answer = self._insufficient(retrieval, decision, packing)
            return self._diagnostics(
                answer, decision, packing, retrieval, timings, request_started
            )
        messages = build_evidence_prompt(
            query,
            retrieval.contexts,
            version=self.prompt_version,
            query_type=retrieval.strategy.query_type.value,
        )
        model_started = time.perf_counter()
        try:
            async with asyncio.timeout(self._remaining(request_started)):
                text = await self.model.complete(messages)
                timings["model_connection_ms"] = (
                    time.perf_counter() - model_started
                ) * 1000
                timings["generation_ms"] = timings["model_connection_ms"]
                if is_structured_prompt(self.prompt_version):
                    answer = await self._structured_answer(
                        text,
                        retrieval,
                        packing.citation_aliases if packing else None,
                        timings,
                    )
                else:
                    validation_started = time.perf_counter()
                    answer = self._validate(text, retrieval)
                    timings["citation_validation_ms"] = (
                        time.perf_counter() - validation_started
                    ) * 1000
        except TimeoutError:
            answer = self._runtime_failure(retrieval, "total_deadline_exceeded")
        except ModelServiceError as exc:
            answer = self._runtime_failure(retrieval, f"model_{exc.code}")
        return self._diagnostics(
            answer, decision, packing, retrieval, timings, request_started
        )

    async def chat_stream(
        self, query: str, scope: RetrievalScope, *, top_k: int = 5
    ) -> AsyncIterator[dict[str, str]]:
        if self.retriever is None:
            raise RuntimeError("A retriever is required for chat streaming.")
        request_started = time.perf_counter()
        timings: dict[str, float] = {}
        yield {"event": "started", "data": StartedEvent().model_dump_json()}
        retrieval_started = time.perf_counter()
        try:
            retrieval = await asyncio.wait_for(
                self.retriever.retrieve(query, scope, top_k=top_k),
                timeout=self._remaining(request_started),
            )
        except TimeoutError:
            answer = GeneratedAnswer(
                status="validation_failed",
                text=self.policy.validation_message,
                validator_errors=["total_deadline_exceeded"],
                prompt_version=self.prompt_version,
                timings_ms=GenerationTiming(
                    retrieval_ms=(time.perf_counter() - retrieval_started) * 1000,
                    total_ms=(time.perf_counter() - request_started) * 1000,
                ),
            )
            yield {
                "event": "final",
                "data": FinalEvent(answer=answer).model_dump_json(),
            }
            return
        retrieval_elapsed_ms = (time.perf_counter() - retrieval_started) * 1000
        timings["retrieval_ms"] = retrieval_elapsed_ms
        packing_started = time.perf_counter()
        retrieval, packing = self._pack(retrieval)
        timings["context_packing_ms"] = (
            time.perf_counter() - packing_started
        ) * 1000
        yield {
            "event": "retrieval",
            "data": RetrievalEvent(
                context_count=len(retrieval.contexts),
                elapsed_ms=retrieval_elapsed_ms,
            ).model_dump_json(),
        }
        decision = self._sufficiency(retrieval)
        if not self._has_evidence(retrieval, decision):
            answer = self._insufficient(retrieval, decision, packing)
            answer = self._diagnostics(
                answer, decision, packing, retrieval, timings, request_started
            )
            yield {
                "event": "final",
                "data": FinalEvent(answer=answer).model_dump_json(),
            }
            return
        messages = build_evidence_prompt(
            query,
            retrieval.contexts,
            version=self.prompt_version,
            query_type=retrieval.strategy.query_type.value,
        )
        tokens: list[str] = []
        model_started = time.perf_counter()
        first_model_token: float | None = None
        try:
            async with asyncio.timeout(self._remaining(request_started)):
                async for token in self.model.stream(messages):
                    if first_model_token is None:
                        first_model_token = time.perf_counter()
                    tokens.append(token)
                    if not is_structured_prompt(self.prompt_version):
                        yield {
                            "event": "token",
                            "data": TokenEvent(delta=token).model_dump_json(),
                        }
                generation_finished = time.perf_counter()
                timings["model_connection_ms"] = (
                    (first_model_token or generation_finished) - model_started
                ) * 1000
                timings["generation_ms"] = (
                    generation_finished - model_started
                ) * 1000
                if is_structured_prompt(self.prompt_version):
                    answer = await self._structured_answer(
                        "".join(tokens),
                        retrieval,
                        packing.citation_aliases if packing else None,
                        timings,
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
                    validation_started = time.perf_counter()
                    answer = self._validate("".join(tokens), retrieval)
                    timings["citation_validation_ms"] = (
                        time.perf_counter() - validation_started
                    ) * 1000
        except TimeoutError:
            answer = self._runtime_failure(retrieval, "total_deadline_exceeded")
        except ModelServiceError as exc:
            answer = self._runtime_failure(retrieval, f"model_{exc.code}")
        answer = self._diagnostics(
            answer, decision, packing, retrieval, timings, request_started
        )
        yield {
            "event": "final",
            "data": json.dumps(
                FinalEvent(answer=answer).model_dump(mode="json"),
                ensure_ascii=False,
            ),
        }
