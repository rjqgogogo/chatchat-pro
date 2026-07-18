"""Generation, refusal, claim, and citation metrics with explicit denominators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from chatchat_pro.generation.citations import CITATION_PATTERN

FACTUAL_CLAIM_TYPES = {
    "fact",
    "numeric",
    "date",
    "comparison",
    "condition",
    "negation",
    "multi_hop",
}


def percentile(values: Sequence[float], fraction: float) -> float:
    """Return the legacy nearest-index percentile used by the M8.1 run."""

    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between zero and one")
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def _is_refusal(row: Mapping[str, Any]) -> bool:
    status = str(row.get("status"))
    if status == "answered":
        return False
    if status == "partial":
        claims = row.get("claims")
        return not (isinstance(claims, list) and claims)
    return True


def _ratio(numerator: int | float, denominator: int) -> float | None:
    return float(numerator) / denominator if denominator else None


def _citation_ids(row: Mapping[str, Any], key: str) -> list[str]:
    value = row.get(key, [])
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item)]


def _emitted_citation_ids(row: Mapping[str, Any]) -> list[str]:
    explicit = _citation_ids(row, "raw_citation_ids")
    if explicit:
        return explicit
    return CITATION_PATTERN.findall(str(row.get("text", "")))


def _family(citation_id: str, families: Mapping[str, str]) -> str:
    return families.get(citation_id, citation_id)


def _matched_count(
    predicted: Sequence[str],
    expected: Sequence[str],
    *,
    families: Mapping[str, str] | None = None,
) -> int:
    family_map = families or {}
    expected_families = {_family(item, family_map) for item in expected}
    return sum(
        _family(item, family_map) in expected_families for item in set(predicted)
    )


def _citation_metrics(
    answerable: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    allowed_by_example: Mapping[str, set[str]] | None,
    citation_families: Mapping[str, str] | None,
) -> dict[str, Any]:
    exact_precisions: list[float] = []
    exact_recalls: list[float] = []
    family_precisions: list[float] = []
    family_recalls: list[float] = []
    predicted_total = expected_total = exact_match_total = family_match_total = 0
    emitted_total = validity_emitted_total = valid_total = redundant_total = 0

    for row in answerable:
        predicted = list(dict.fromkeys(_citation_ids(row, "predicted_citation_ids")))
        expected = list(dict.fromkeys(_citation_ids(row, "expected_citation_ids")))
        exact_matches = _matched_count(predicted, expected)
        family_matches = _matched_count(
            predicted,
            expected,
            families=citation_families,
        )
        exact_precisions.append(exact_matches / len(predicted) if predicted else 0.0)
        exact_recalls.append(exact_matches / len(expected) if expected else 1.0)
        family_precisions.append(family_matches / len(predicted) if predicted else 0.0)
        family_recalls.append(family_matches / len(expected) if expected else 1.0)
        predicted_total += len(predicted)
        expected_total += len(expected)
        exact_match_total += exact_matches
        family_match_total += family_matches

    for row in rows:
        audit = row.get("citation_audit")
        if isinstance(audit, Mapping):
            raw_count = int(audit.get("raw_count", 0))
            emitted_total += raw_count
            validity_emitted_total += raw_count
            redundant_total += int(audit.get("redundant_count", 0))
            valid_total += int(audit.get("valid_count", 0))
            continue
        emitted = _emitted_citation_ids(row)
        emitted_total += len(emitted)
        redundant_total += len(emitted) - len(dict.fromkeys(emitted))
        if allowed_by_example is not None:
            allowed = allowed_by_example.get(str(row.get("example_id")), set())
            validity_emitted_total += len(emitted)
            valid_total += sum(item in allowed for item in emitted)

    answerable_count = len(answerable)
    return {
        # These macro definitions reproduce the M8.1 0.5390/0.6400 values.
        "citation_precision": (
            sum(exact_precisions) / answerable_count if answerable_count else 0.0
        ),
        "citation_recall": (
            sum(exact_recalls) / answerable_count if answerable_count else 0.0
        ),
        "citation_precision_micro": _ratio(exact_match_total, predicted_total),
        "citation_recall_micro": _ratio(exact_match_total, expected_total),
        "citation_family_precision": (
            sum(family_precisions) / answerable_count if answerable_count else 0.0
        ),
        "citation_family_recall": (
            sum(family_recalls) / answerable_count if answerable_count else 0.0
        ),
        "citation_family_precision_micro": _ratio(
            family_match_total, predicted_total
        ),
        "citation_family_recall_micro": _ratio(family_match_total, expected_total),
        "citation_id_validity": (
            _ratio(valid_total, validity_emitted_total)
            if validity_emitted_total
            else None
        ),
        "redundant_citation_rate": _ratio(redundant_total, emitted_total),
        "citation_counts": {
            "emitted": emitted_total,
            "valid": (
                valid_total
                if validity_emitted_total
                else None
            ),
            "redundant": redundant_total,
            "predicted_unique": predicted_total,
            "expected_unique": expected_total,
            "exact_matches": exact_match_total,
            "family_matches": family_match_total,
        },
    }


def _claim_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    audited = [
        row.get("claim_audit")
        for row in rows
        if isinstance(row.get("claim_audit"), Mapping)
    ]
    if audited:
        factual_count = sum(int(item.get("raw_count", 0)) for item in audited)
        supported = sum(int(item.get("supported_count", 0)) for item in audited)
        cited = sum(int(item.get("cited_count", 0)) for item in audited)
        unsupported = sum(int(item.get("removed_count", 0)) for item in audited)
        return {
            "claim_support_rate": _ratio(supported, factual_count),
            "claim_citation_coverage": _ratio(cited, factual_count),
            "unsupported_claim_rate": _ratio(unsupported, factual_count),
            "claim_counts": {
                "factual": factual_count,
                "supported": supported,
                "cited": cited,
                "unsupported": unsupported,
            },
        }
    claims: list[Mapping[str, Any]] = []
    for row in rows:
        value = row.get("claims")
        if isinstance(value, list):
            claims.extend(item for item in value if isinstance(item, Mapping))
    factual = [
        claim
        for claim in claims
        if str(claim.get("claim_type", "fact")) in FACTUAL_CLAIM_TYPES
    ]
    if not factual:
        return {
            "claim_support_rate": None,
            "claim_citation_coverage": None,
            "unsupported_claim_rate": None,
            "claim_counts": {
                "factual": 0,
                "supported": 0,
                "cited": 0,
                "unsupported": 0,
            },
        }
    supported = sum(bool(claim.get("supported")) for claim in factual)
    cited = sum(bool(_citation_ids(claim, "citation_ids")) for claim in factual)
    unsupported = len(factual) - supported
    return {
        "claim_support_rate": supported / len(factual),
        "claim_citation_coverage": cited / len(factual),
        "unsupported_claim_rate": unsupported / len(factual),
        "claim_counts": {
            "factual": len(factual),
            "supported": supported,
            "cited": cited,
            "unsupported": unsupported,
        },
    }


def calculate_generation_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    allowed_by_example: Mapping[str, set[str]] | None = None,
    citation_families: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Calculate run-level metrics without changing or filtering input rows."""

    answerable = [row for row in rows if bool(row.get("answerable"))]
    unanswerable = [row for row in rows if not bool(row.get("answerable"))]
    answered = sum(not _is_refusal(row) for row in answerable)
    correct_refusals = sum(_is_refusal(row) for row in unanswerable)
    false_accepts = sum(not _is_refusal(row) for row in unanswerable)
    false_refusals = sum(_is_refusal(row) for row in answerable)
    latencies = [float(row.get("latency_ms", 0.0)) for row in rows]
    first_events = [float(row.get("first_event_latency_ms", 0.0)) for row in rows]
    first_tokens = [
        float(row.get("first_token_latency_ms", row.get("latency_ms", 0.0)))
        for row in rows
    ]
    relevance = [float(row.get("answer_relevance", 0.0)) for row in answerable]
    correctness = [
        float(row["answer_correctness"])
        for row in answerable
        if row.get("answer_correctness") is not None
    ]
    output: dict[str, Any] = {
        "count": len(rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "answerable_answer_rate": answered / len(answerable) if answerable else 0.0,
        "answer_rate": answered / len(answerable) if answerable else 0.0,
        "unanswerable_refusal_accuracy": (
            correct_refusals / len(unanswerable) if unanswerable else 0.0
        ),
        "refusal_accuracy": (
            correct_refusals / len(unanswerable) if unanswerable else 0.0
        ),
        "decision_accuracy": (
            (answered + correct_refusals) / len(rows) if rows else 0.0
        ),
        "false_accept": false_accepts,
        "false_accept_rate": (
            false_accepts / len(unanswerable) if unanswerable else 0.0
        ),
        "false_refusal": false_refusals,
        "false_refusal_rate": (
            false_refusals / len(answerable) if answerable else 0.0
        ),
        "validation_failure_count": sum(
            str(row.get("status")) == "validation_failed" for row in rows
        ),
        "answer_relevance": sum(relevance) / len(relevance) if relevance else 0.0,
        "answer_correctness": (
            sum(correctness) / len(correctness) if correctness else None
        ),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_p99_ms": percentile(latencies, 0.99),
        "first_event_latency_p50_ms": percentile(first_events, 0.50),
        "first_event_latency_p95_ms": percentile(first_events, 0.95),
        "first_token_latency_p50_ms": percentile(first_tokens, 0.50),
        "first_token_latency_p95_ms": percentile(first_tokens, 0.95),
    }
    output.update(
        _citation_metrics(
            answerable,
            rows,
            allowed_by_example=allowed_by_example,
            citation_families=citation_families,
        )
    )
    output.update(_claim_metrics(rows))
    return output


def citation_ids_from_text(text: str) -> list[str]:
    """Expose the versioned citation parser for metric fixtures and audits."""

    return CITATION_PATTERN.findall(text)
