"""Explainable online evidence sufficiency and dev-only calibration."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from chatchat_pro.domain.retrieval import QueryType, RetrievalResult
from chatchat_pro.retrieval.calibration import ThresholdResult, calibrate_threshold

SUFFICIENCY_VERSION = "evidence-sufficiency-v1"
NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?%?")
ENTITY_PATTERN = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][A-Za-z]+)\b")


@dataclass(frozen=True)
class EvidenceFeatures:
    top_score: float
    score_margin: float
    context_count: int
    source_count: int
    candidate_coverage: float
    number_match: float
    entity_match: float
    query_type: str
    reranker_available: bool


@dataclass(frozen=True)
class SufficiencyDecision:
    sufficient: bool
    score: float
    threshold: float
    features: EvidenceFeatures
    reasons: list[str]
    version: str = SUFFICIENCY_VERSION


@dataclass(frozen=True)
class SufficiencyCalibration:
    threshold: float
    false_accept_rate: float
    false_refusal_rate: float
    confusion: dict[str, int]
    pr_curve: list[dict[str, float]]
    error_curve: list[dict[str, float]]


@dataclass(frozen=True)
class SufficiencyWeights:
    top_score: float = 1.0
    coverage: float = 0.5
    source_diversity: float = 0.25
    exact_features: float = 0.25
    score_margin: float = 0.05


def _coverage(query_type: QueryType, context_count: int, source_count: int) -> float:
    if query_type == QueryType.MULTI_HOP:
        return min(context_count / 2, source_count / 2, 1.0)
    if query_type in {QueryType.CROSS_SECTION, QueryType.NUMERIC_TABLE}:
        return min(context_count / 2, 1.0)
    return min(context_count, 1)


def _match_ratio(expected: set[str], text: str) -> float:
    if not expected:
        return 1.0
    normalized = text.casefold()
    return sum(item.casefold() in normalized for item in expected) / len(expected)


def extract_evidence_features(retrieval: RetrievalResult) -> EvidenceFeatures:
    scores = sorted(
        (float(context.score) for context in retrieval.contexts), reverse=True
    )
    combined = "\n".join(context.text for context in retrieval.contexts)
    query_numbers = set(NUMBER_PATTERN.findall(retrieval.query))
    query_entities = set(ENTITY_PATTERN.findall(retrieval.query))
    sources = {context.citation.document_id for context in retrieval.contexts}
    return EvidenceFeatures(
        top_score=scores[0] if scores else 0.0,
        score_margin=(scores[0] - scores[1]) if len(scores) > 1 else 0.0,
        context_count=len(retrieval.contexts),
        source_count=len(sources),
        candidate_coverage=_coverage(
            retrieval.strategy.query_type,
            len(retrieval.contexts),
            len(sources),
        ),
        number_match=_match_ratio(query_numbers, combined),
        entity_match=_match_ratio(query_entities, combined),
        query_type=retrieval.strategy.query_type.value,
        reranker_available=not retrieval.reranker_fallback,
    )


class EvidenceSufficiencyPolicy:
    def __init__(
        self,
        *,
        threshold: float = 0.0,
        weights: SufficiencyWeights | None = None,
        require_exact_query_features: bool = True,
    ) -> None:
        self.threshold = threshold
        self.weights = weights or SufficiencyWeights()
        self.require_exact_query_features = require_exact_query_features
        self.version = SUFFICIENCY_VERSION

    def score(self, features: EvidenceFeatures) -> float:
        source_diversity = min(features.source_count / 2, 1.0)
        exact = (features.number_match + features.entity_match) / 2
        margin = math.tanh(max(features.score_margin, 0.0))
        return (
            self.weights.top_score * features.top_score
            + self.weights.coverage * features.candidate_coverage
            + self.weights.source_diversity * source_diversity
            + self.weights.exact_features * exact
            + self.weights.score_margin * margin
        )

    def evaluate(self, retrieval: RetrievalResult) -> SufficiencyDecision:
        features = extract_evidence_features(retrieval)
        score = self.score(features)
        reasons: list[str] = []
        if not features.context_count:
            reasons.append("no_context")
        if features.candidate_coverage < 1:
            reasons.append("candidate_coverage_incomplete")
        if self.require_exact_query_features and features.number_match < 1:
            reasons.append("query_number_missing")
        if self.require_exact_query_features and features.entity_match < 1:
            reasons.append("query_entity_missing")
        if score < self.threshold:
            reasons.append("score_below_threshold")
        hard_failure = any(
            reason in {"no_context", "query_number_missing", "query_entity_missing"}
            for reason in reasons
        )
        return SufficiencyDecision(
            sufficient=not hard_failure and score >= self.threshold,
            score=score,
            threshold=self.threshold,
            features=features,
            reasons=reasons,
        )


def calibrate_evidence_sufficiency(
    samples: list[tuple[float, bool]],
    *,
    max_false_accept_rate: float = 0.05,
) -> SufficiencyCalibration:
    result: ThresholdResult = calibrate_threshold(
        samples,
        max_false_accept_rate=max_false_accept_rate,
    )
    thresholds = sorted({score for score, _label in samples})
    pr_curve: list[dict[str, float]] = []
    for threshold in thresholds:
        true_positive = false_positive = false_negative = 0
        for score, answerable in samples:
            accepted = score >= threshold
            if accepted and answerable:
                true_positive += 1
            elif accepted:
                false_positive += 1
            elif answerable:
                false_negative += 1
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        pr_curve.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
            }
        )
    return SufficiencyCalibration(
        threshold=result.threshold,
        false_accept_rate=result.false_accept_rate,
        false_refusal_rate=result.false_refusal_rate,
        confusion=result.confusion,
        pr_curve=pr_curve,
        error_curve=result.curve,
    )
