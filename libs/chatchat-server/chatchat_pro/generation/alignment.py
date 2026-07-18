"""Independent claim-to-citation alignment with deterministic and model layers."""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Protocol

from chatchat_pro.domain.generation import (
    CitationAlignmentRecord,
    GeneratedClaim,
)
from chatchat_pro.domain.retrieval import RetrievalContext
from chatchat_pro.retrieval.calibration import ThresholdResult, calibrate_threshold
from chatchat_pro.retrieval.search import tokenize

ALIGNMENT_VERSION = "citation-alignment-v1"

NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?%?")
ENTITY_PATTERN = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][A-Za-z]+(?:[-.][A-Za-z0-9]+)*)\b")
NEGATION_ZH = ("不", "无", "未", "并非", "不能", "禁止", "无需", "没有")
NEGATION_EN = (" not ", " no ", " never ", "without", "cannot", "doesn't", "isn't")
CONDITION_ZH = ("如果", "当", "仅在", "条件", "前提", "除非", "只要")
CONDITION_EN = (" if ", " when ", " only ", "provided", "unless", "condition")
COMPARISON_ZH = ("相比", "不同", "高于", "低于", "更多", "更少", "分别", "而")
COMPARISON_EN = (
    " compared",
    " different",
    " higher",
    " lower",
    " more ",
    " less ",
    " respectively",
    " whereas",
    " while ",
    " than ",
)
MONTHS = {
    "january": "month:1",
    "february": "month:2",
    "march": "month:3",
    "april": "month:4",
    "may": "month:5",
    "june": "month:6",
    "july": "month:7",
    "august": "month:8",
    "september": "month:9",
    "october": "month:10",
    "november": "month:11",
    "december": "month:12",
}


class AlignmentReranker(Protocol):
    async def rerank(self, query: str, passages: list[str]) -> Sequence[float]: ...


class AlignmentNLI(Protocol):
    async def score_pairs(
        self, pairs: list[tuple[str, str]]
    ) -> Sequence[float]: ...


@dataclass(frozen=True)
class AlignmentPolicy:
    lexical_threshold: float = 0.08
    reranker_threshold: float = 0.0
    nli_threshold: float = 0.5
    strict_numbers: bool = True
    strict_entities: bool = True
    strict_negation: bool = True
    strict_conditions: bool = True
    strict_comparisons: bool = True
    fallback_on_model_error: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.lexical_threshold <= 1:
            raise ValueError("lexical_threshold must be between zero and one")
        if not 0 <= self.nli_threshold <= 1:
            raise ValueError("nli_threshold must be between zero and one")


@dataclass(frozen=True)
class CitationAlignmentResult:
    claims: list[GeneratedClaim]
    records: list[CitationAlignmentRecord]
    removed_claim_indexes: list[int]
    score: float
    errors: list[str]
    cache_hit: bool = False


def _contains_any(text: str, markers: Sequence[str]) -> bool:
    normalized = f" {text.casefold()} "
    return any(marker in normalized for marker in markers)


def _numbers(text: str) -> set[str]:
    values = {
        match.group(0).replace(",", "").casefold()
        for match in NUMBER_PATTERN.finditer(text)
    }
    normalized = text.casefold()
    for month, value in MONTHS.items():
        if month in normalized:
            values.add(value)
    for month in range(1, 13):
        if re.search(rf"(?<!\d)0?{month}\s*月", normalized):
            values.add(f"month:{month}")
            values.discard(str(month))
    return values


def _entities(text: str) -> set[str]:
    return {item.casefold() for item in ENTITY_PATTERN.findall(text)}


def _lexical_score(claim: str, evidence: str) -> float:
    claim_terms = set(tokenize(claim))
    evidence_terms = set(tokenize(evidence))
    if not claim_terms:
        return 0.0
    return len(claim_terms & evidence_terms) / len(claim_terms)


def _strict_reasons(claim: GeneratedClaim, combined_evidence: str) -> list[str]:
    reasons: list[str] = []
    claim_numbers = _numbers(claim.text)
    evidence_numbers = _numbers(combined_evidence)
    if claim_numbers and not claim_numbers.issubset(evidence_numbers):
        reasons.append("number_or_date_mismatch")
    claim_entities = _entities(claim.text)
    evidence_entities = _entities(combined_evidence)
    if claim_entities and not claim_entities.issubset(evidence_entities):
        reasons.append("entity_mismatch")
    claim_negated = claim.claim_type == "negation" or _contains_any(
        claim.text, (*NEGATION_ZH, *NEGATION_EN)
    )
    evidence_negated = _contains_any(
        combined_evidence, (*NEGATION_ZH, *NEGATION_EN)
    )
    if claim_negated and not evidence_negated:
        reasons.append("negation_mismatch")
    claim_condition = claim.claim_type == "condition" or _contains_any(
        claim.text, (*CONDITION_ZH, *CONDITION_EN)
    )
    evidence_condition = _contains_any(
        combined_evidence, (*CONDITION_ZH, *CONDITION_EN)
    )
    if claim_condition and not evidence_condition:
        reasons.append("condition_mismatch")
    claim_comparison = claim.claim_type in {"comparison", "multi_hop"} or _contains_any(
        claim.text, (*COMPARISON_ZH, *COMPARISON_EN)
    )
    evidence_comparison = _contains_any(
        combined_evidence, (*COMPARISON_ZH, *COMPARISON_EN)
    )
    if claim_comparison and not evidence_comparison and len(claim.citation_ids) < 2:
        reasons.append("comparison_evidence_incomplete")
    return reasons


def _active_strict_reasons(
    reasons: Sequence[str], policy: AlignmentPolicy
) -> list[str]:
    enabled = {
        "number_or_date_mismatch": policy.strict_numbers,
        "entity_mismatch": policy.strict_entities,
        "negation_mismatch": policy.strict_negation,
        "condition_mismatch": policy.strict_conditions,
        "comparison_evidence_incomplete": policy.strict_comparisons,
    }
    return [reason for reason in reasons if enabled[reason]]


class CitationAlignmentService:
    """Validate claim evidence without access to expected benchmark answers."""

    def __init__(
        self,
        *,
        policy: AlignmentPolicy | None = None,
        reranker: AlignmentReranker | None = None,
        nli: AlignmentNLI | None = None,
        citation_aliases: Mapping[str, str] | None = None,
        cache_size: int = 2_048,
    ) -> None:
        self.policy = policy or AlignmentPolicy()
        self.reranker = reranker
        self.nli = nli
        self.citation_aliases = dict(citation_aliases or {})
        self.version = ALIGNMENT_VERSION
        self.cache_size = max(cache_size, 0)
        self._cache: OrderedDict[str, CitationAlignmentResult] = OrderedDict()

    def _cache_key(
        self,
        claims: Sequence[GeneratedClaim],
        contexts: Sequence[RetrievalContext],
    ) -> str:
        verifier_identity = [
            {
                "type": type(verifier).__name__ if verifier is not None else None,
                "model_id": getattr(verifier, "model_id", None),
                "revision": getattr(verifier, "revision", None),
            }
            for verifier in (self.reranker, self.nli)
        ]
        payload = {
            "version": self.version,
            "policy": asdict(self.policy),
            "verifier": verifier_identity,
            "claims": [claim.model_dump(mode="json") for claim in claims],
            "contexts": [
                {
                    "citation_id": context.citation.citation_id,
                    "text_sha256": hashlib.sha256(
                        context.text.encode("utf-8")
                    ).hexdigest(),
                }
                for context in contexts
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _remember(self, key: str, result: CitationAlignmentResult) -> None:
        if not self.cache_size:
            return
        self._cache[key] = result
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def align(
        self,
        claims: Sequence[GeneratedClaim],
        contexts: Sequence[RetrievalContext],
    ) -> CitationAlignmentResult:
        cache_key = self._cache_key(claims, contexts)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return replace(cached, cache_hit=True)
        context_by_id = {
            context.citation.citation_id: context for context in contexts
        }
        output_claims: list[GeneratedClaim] = []
        records: list[CitationAlignmentRecord] = []
        removed: list[int] = []
        errors: list[str] = []
        for claim_index, claim in enumerate(claims):
            ids = list(dict.fromkeys(claim.citation_ids))
            valid_ids = [
                citation_id for citation_id in ids if citation_id in context_by_id
            ]
            if len(valid_ids) != len(ids):
                errors.append(f"claim_{claim_index}:citation_not_in_context")
            if not valid_ids:
                removed.append(claim_index)
                continue
            passages = [context_by_id[item].text for item in valid_ids]
            combined = "\n".join(passages)
            strict_reasons = _active_strict_reasons(
                _strict_reasons(claim, combined), self.policy
            )
            lexical_scores = [
                _lexical_score(claim.text, passage) for passage in passages
            ]
            reranker_scores: list[float | None] = [None] * len(passages)
            nli_scores: list[float | None] = [None] * len(passages)
            model_error = False
            if self.reranker is not None:
                try:
                    values = list(await self.reranker.rerank(claim.text, passages))
                    if len(values) != len(passages):
                        raise ValueError("reranker_score_count_mismatch")
                    reranker_scores = [float(value) for value in values]
                except Exception:
                    if not self.policy.fallback_on_model_error:
                        raise
                    model_error = True
                    errors.append(f"claim_{claim_index}:reranker_error_fallback")
            if self.nli is not None:
                try:
                    values = list(
                        await self.nli.score_pairs(
                            list(
                                zip(
                                    [claim.text] * len(passages),
                                    passages,
                                    strict=True,
                                )
                            )
                        )
                    )
                    if len(values) != len(passages):
                        raise ValueError("nli_score_count_mismatch")
                    nli_scores = [float(value) for value in values]
                except Exception:
                    if not self.policy.fallback_on_model_error:
                        raise
                    model_error = True
                    errors.append(f"claim_{claim_index}:nli_error_fallback")
            supported_ids: list[str] = []
            for item_index, citation_id in enumerate(valid_ids):
                reasons = list(strict_reasons)
                lexical_pass = (
                    lexical_scores[item_index] >= self.policy.lexical_threshold
                )
                reranker_score = reranker_scores[item_index]
                nli_score = nli_scores[item_index]
                reranker_pass = (
                    reranker_score is not None
                    and reranker_score >= self.policy.reranker_threshold
                )
                nli_pass = (
                    nli_score is not None and nli_score >= self.policy.nli_threshold
                )
                semantic_pass = lexical_pass or reranker_pass or nli_pass
                if not semantic_pass:
                    reasons.append("semantic_alignment_below_threshold")
                if model_error:
                    reasons.append("model_verifier_fallback")
                supported = not strict_reasons and semantic_pass
                if supported:
                    supported_ids.append(citation_id)
                records.append(
                    CitationAlignmentRecord(
                        claim_index=claim_index,
                        citation_id=citation_id,
                        supported=supported,
                        deterministic_score=lexical_scores[item_index],
                        reranker_score=reranker_score,
                        nli_score=nli_score,
                        reasons=list(dict.fromkeys(reasons)),
                    )
                )
            needs_multiple = claim.claim_type in {"comparison", "multi_hop"} and len(
                valid_ids
            ) > 1
            if needs_multiple and len(supported_ids) < 2:
                supported_ids = []
                errors.append(f"claim_{claim_index}:multi_source_incomplete")
            if not supported_ids:
                removed.append(claim_index)
                continue
            output_claims.append(
                claim.model_copy(
                    update={"citation_ids": supported_ids, "supported": True}
                )
            )
        score = sum(record.supported for record in records) / max(len(records), 1)
        result = CitationAlignmentResult(
            claims=output_claims,
            records=records,
            removed_claim_indexes=removed,
            score=score,
            errors=errors,
        )
        self._remember(cache_key, result)
        return result


def calibrate_alignment_threshold(
    samples: list[tuple[float, bool]],
    *,
    max_false_accept_rate: float = 0.05,
) -> ThresholdResult:
    """Calibrate only on labelled dev pairs; callers persist the split metadata."""

    return calibrate_threshold(
        samples,
        max_false_accept_rate=max_false_accept_rate,
    )
