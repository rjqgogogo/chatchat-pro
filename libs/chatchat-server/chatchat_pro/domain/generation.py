"""Evidence-bound answer and SSE event models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chatchat_pro.domain.retrieval import Citation

ClaimType = Literal[
    "fact",
    "numeric",
    "date",
    "comparison",
    "condition",
    "negation",
    "multi_hop",
]


class GeneratedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)
    claim_type: ClaimType = "fact"
    supported: bool = True


class CitationAlignmentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_index: int = Field(ge=0)
    citation_id: str
    supported: bool
    deterministic_score: float = Field(ge=0, le=1)
    reranker_score: float | None = None
    nli_score: float | None = None
    reasons: list[str] = Field(default_factory=list)


class CitationAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_count: int = Field(default=0, ge=0)
    valid_count: int = Field(default=0, ge=0)
    unknown_count: int = Field(default=0, ge=0)
    redundant_count: int = Field(default=0, ge=0)
    alias_mapped_count: int = Field(default=0, ge=0)


class ContextPackingAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: str
    action: str
    reason: str
    target_citation_id: str | None = None


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "answered", "partial", "insufficient_evidence", "validation_failed"
    ]
    text: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_score: float = 0.0
    claims: list[GeneratedClaim] = Field(default_factory=list)
    uncertainty: str | None = None
    missing_evidence: list[str] = Field(default_factory=list)
    validator_errors: list[str] = Field(default_factory=list)
    prompt_version: str | None = None
    validator_version: str | None = None
    alignment_score: float | None = None
    alignment: list[CitationAlignmentRecord] = Field(default_factory=list)
    citation_audit: CitationAudit = Field(default_factory=CitationAudit)
    sufficiency_score: float | None = None
    sufficiency_reasons: list[str] = Field(default_factory=list)
    sufficiency_version: str | None = None
    context_packing_version: str | None = None
    context_count_before: int | None = Field(default=None, ge=0)
    context_count_after: int | None = Field(default=None, ge=0)
    context_chars_before: int | None = Field(default=None, ge=0)
    context_chars_after: int | None = Field(default=None, ge=0)
    context_packing_records: list[ContextPackingAuditRecord] = Field(
        default_factory=list
    )


class TokenEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["token"] = "token"
    delta: str


class FinalEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["final"] = "final"
    answer: GeneratedAnswer
