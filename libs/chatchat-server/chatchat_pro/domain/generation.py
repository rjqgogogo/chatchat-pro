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


class TokenEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["token"] = "token"
    delta: str


class FinalEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["final"] = "final"
    answer: GeneratedAnswer
