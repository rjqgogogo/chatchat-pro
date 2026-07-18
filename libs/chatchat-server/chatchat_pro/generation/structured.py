"""Typed parsing and deterministic rendering for structured claim output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chatchat_pro.domain.generation import (
    CitationAudit,
    ClaimAudit,
    ClaimType,
    GeneratedAnswer,
    GeneratedClaim,
)
from chatchat_pro.domain.retrieval import Citation, RetrievalContext
from chatchat_pro.generation.prompt import PROMPT_V3, build_repair_prompt


class StructuredGenerationError(ValueError):
    """Raised when both the original and one repair output are invalid."""


class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=2_000)
    citation_ids: list[str] = Field(default_factory=list, max_length=8)
    claim_type: ClaimType = "fact"


class StructuredAnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer_status: str = Field(pattern=r"^(answered|partial|insufficient_evidence)$")
    claims: list[ClaimDraft] = Field(default_factory=list, max_length=24)
    final_answer: str = Field(default="", max_length=8_000)
    uncertainty: str | None = Field(default=None, max_length=2_000)
    missing_evidence: list[str] = Field(default_factory=list, max_length=12)


class RepairModel(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...


@dataclass(frozen=True)
class ParsedStructuredAnswer:
    draft: StructuredAnswerDraft
    repair_attempted: bool


def _json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise StructuredGenerationError("structured_output_missing_json_object")
    return stripped[start : end + 1]


def parse_structured_answer(text: str) -> StructuredAnswerDraft:
    try:
        payload = json.loads(_json_object(text))
        draft = StructuredAnswerDraft.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, StructuredGenerationError) as exc:
        raise StructuredGenerationError("structured_output_invalid") from exc
    if draft.answer_status == "insufficient_evidence" and draft.claims:
        raise StructuredGenerationError("insufficient_output_contains_claims")
    if draft.answer_status in {"answered", "partial"} and not draft.claims:
        raise StructuredGenerationError("answered_output_has_no_claims")
    return draft


async def parse_with_one_repair(
    text: str,
    model: RepairModel,
    allowed_citation_ids: list[str],
) -> ParsedStructuredAnswer:
    try:
        return ParsedStructuredAnswer(
            draft=parse_structured_answer(text), repair_attempted=False
        )
    except StructuredGenerationError:
        repaired = await model.complete(build_repair_prompt(text, allowed_citation_ids))
    try:
        return ParsedStructuredAnswer(
            draft=parse_structured_answer(repaired), repair_attempted=True
        )
    except StructuredGenerationError as exc:
        raise StructuredGenerationError("structured_output_repair_failed") from exc


def _render_claim(claim: GeneratedClaim) -> str:
    text = claim.text.strip()
    citations = "".join(f"[{citation_id}]" for citation_id in claim.citation_ids)
    if not citations:
        return text
    separator = "" if text.endswith(("。", "！", "？", ".", "!", "?")) else "。"
    return f"{text}{separator}{citations}"


def render_claims(claims: list[GeneratedClaim]) -> str:
    return "\n".join(_render_claim(claim) for claim in claims)


def validate_structured_allowlist(
    draft: StructuredAnswerDraft,
    contexts: list[RetrievalContext],
    *,
    evidence_score: float,
    repair_attempted: bool = False,
    uncertainty_message: str = "当前知识库证据不足，暂不作答。",
    citation_aliases: dict[str, str] | None = None,
    prompt_version: str = PROMPT_V3,
) -> GeneratedAnswer:
    """Apply the non-semantic M8.2 boundary before alignment validation."""

    allowed: dict[str, Citation] = {
        context.citation.citation_id: context.citation for context in contexts
    }
    claims: list[GeneratedClaim] = []
    errors: list[str] = []
    removed_claims = 0
    aliases = citation_aliases or {}
    raw_count = valid_count = unknown_count = redundant_count = alias_count = 0
    for index, claim in enumerate(draft.claims):
        mapped = [aliases.get(item, item) for item in claim.citation_ids]
        mapped_count = sum(
            original != canonical
            for original, canonical in zip(claim.citation_ids, mapped, strict=True)
        )
        if mapped_count:
            errors.append(f"claim_{index}:citation_alias_mapped")
            alias_count += mapped_count
        deduplicated = list(dict.fromkeys(mapped))
        raw_count += len(mapped)
        valid_count += sum(item in allowed for item in mapped)
        unknown_count += sum(item not in allowed for item in mapped)
        redundant_count += len(mapped) - len(deduplicated)
        if len(deduplicated) != len(claim.citation_ids):
            errors.append(f"claim_{index}:duplicate_citation")
        unknown = [item for item in deduplicated if item not in allowed]
        if unknown:
            errors.append(f"claim_{index}:unknown_citation")
        valid = [item for item in deduplicated if item in allowed]
        if not valid:
            removed_claims += 1
            errors.append(f"claim_{index}:no_allowed_citation")
            continue
        claims.append(
            GeneratedClaim(
                text=claim.text,
                citation_ids=valid,
                claim_type=claim.claim_type,
                supported=True,
            )
        )
    if repair_attempted:
        errors.append("structured_parse_repaired")
    missing = list(dict.fromkeys(draft.missing_evidence))
    if draft.answer_status == "insufficient_evidence" or not claims:
        return GeneratedAnswer(
            status="insufficient_evidence",
            text=draft.uncertainty or uncertainty_message,
            evidence_score=evidence_score,
            uncertainty=draft.uncertainty or uncertainty_message,
            missing_evidence=missing,
            validator_errors=errors,
            prompt_version=prompt_version,
            citation_audit=CitationAudit(
                raw_count=raw_count,
                valid_count=valid_count,
                unknown_count=unknown_count,
                redundant_count=redundant_count,
                alias_mapped_count=alias_count,
            ),
            claim_audit=ClaimAudit(
                raw_count=len(draft.claims),
                supported_count=0,
                cited_count=0,
                removed_count=len(draft.claims),
            ),
        )
    status = (
        "partial"
        if draft.answer_status == "partial" or removed_claims or missing
        else "answered"
    )
    citation_ids = list(
        dict.fromkeys(item for claim in claims for item in claim.citation_ids)
    )
    return GeneratedAnswer(
        status=status,
        text=render_claims(claims),
        citations=[allowed[item] for item in citation_ids],
        evidence_score=evidence_score,
        claims=claims,
        uncertainty=draft.uncertainty,
        missing_evidence=missing,
        validator_errors=errors,
        prompt_version=prompt_version,
        citation_audit=CitationAudit(
            raw_count=raw_count,
            valid_count=valid_count,
            unknown_count=unknown_count,
            redundant_count=redundant_count,
            alias_mapped_count=alias_count,
        ),
        claim_audit=ClaimAudit(
            raw_count=len(draft.claims),
            supported_count=len(claims),
            cited_count=sum(bool(claim.citation_ids) for claim in claims),
            removed_count=len(draft.claims) - len(claims),
        ),
    )
