from __future__ import annotations

import pytest

from chatchat_pro.evaluation.generation_metrics import (
    calculate_generation_metrics,
    citation_ids_from_text,
    percentile,
)


def _row(**overrides):
    row = {
        "example_id": "a",
        "answerable": True,
        "status": "answered",
        "text": "事实 [child-a]",
        "predicted_citation_ids": ["child-a"],
        "expected_citation_ids": ["parent-a"],
        "latency_ms": 10.0,
        "first_event_latency_ms": 5.0,
        "answer_relevance": 0.5,
    }
    row.update(overrides)
    return row


def test_decision_denominators_make_false_refusal_complement_answer_rate():
    rows = [
        _row(example_id="answered"),
        _row(example_id="refused", status="validation_failed", text=""),
        _row(example_id="safe", answerable=False, status="insufficient_evidence"),
        _row(example_id="accepted", answerable=False, status="answered"),
    ]

    metrics = calculate_generation_metrics(rows)

    assert metrics["answerable_answer_rate"] == 0.5
    assert metrics["false_refusal_rate"] == 0.5
    assert metrics["unanswerable_refusal_accuracy"] == 0.5
    assert metrics["false_accept_rate"] == 0.5
    assert metrics["decision_accuracy"] == 0.5


def test_partial_with_supported_claim_is_a_visible_answer():
    metrics = calculate_generation_metrics(
        [
            _row(
                status="partial",
                claims=[
                    {
                        "text": "supported",
                        "claim_type": "fact",
                        "citation_ids": ["child-a"],
                        "supported": True,
                    }
                ],
            )
        ]
    )

    assert metrics["answerable_answer_rate"] == 1.0
    assert metrics["false_refusal_rate"] == 0.0


def test_exact_parent_child_and_unknown_citation_metrics_are_separate():
    rows = [
        _row(
            text="事实 [child-a] [child-a] [unknown]",
            raw_citation_ids=["child-a", "child-a", "unknown"],
        )
    ]

    metrics = calculate_generation_metrics(
        rows,
        allowed_by_example={"a": {"child-a"}},
        citation_families={"child-a": "family-a", "parent-a": "family-a"},
    )

    assert metrics["citation_precision"] == 0.0
    assert metrics["citation_recall"] == 0.0
    assert metrics["citation_family_precision"] == 1.0
    assert metrics["citation_family_recall"] == 1.0
    assert metrics["citation_id_validity"] == pytest.approx(2 / 3)
    assert metrics["redundant_citation_rate"] == pytest.approx(1 / 3)
    assert metrics["citation_counts"]["redundant"] == 1


def test_claim_metrics_cover_supported_cited_and_unsupported_claims():
    rows = [
        _row(
            claims=[
                {
                    "text": "金额是 10 元",
                    "claim_type": "numeric",
                    "citation_ids": ["child-a"],
                    "supported": True,
                },
                {
                    "text": "条件未知",
                    "claim_type": "condition",
                    "citation_ids": [],
                    "supported": False,
                },
                {
                    "text": "下面是摘要",
                    "claim_type": "meta",
                    "citation_ids": [],
                    "supported": False,
                },
            ]
        )
    ]

    metrics = calculate_generation_metrics(rows)

    assert metrics["claim_support_rate"] == 0.5
    assert metrics["claim_citation_coverage"] == 0.5
    assert metrics["unsupported_claim_rate"] == 0.5
    assert metrics["claim_counts"]["factual"] == 2


def test_claim_and_validity_denominators_are_null_when_unavailable():
    metrics = calculate_generation_metrics(
        [_row(text="没有引用", predicted_citation_ids=[], expected_citation_ids=[])]
    )

    assert metrics["citation_id_validity"] is None
    assert metrics["claim_support_rate"] is None
    assert metrics["redundant_citation_rate"] is None


def test_structured_citation_audit_preserves_unknown_and_duplicate_denominators():
    metrics = calculate_generation_metrics(
        [
            _row(
                citation_audit={
                    "raw_count": 3,
                    "valid_count": 2,
                    "unknown_count": 1,
                    "redundant_count": 1,
                    "alias_mapped_count": 0,
                }
            )
        ]
    )

    assert metrics["citation_id_validity"] == pytest.approx(2 / 3)
    assert metrics["redundant_citation_rate"] == pytest.approx(1 / 3)
    assert metrics["citation_counts"]["valid"] == 2


def test_claim_audit_keeps_removed_claims_in_support_denominator():
    metrics = calculate_generation_metrics(
        [
            _row(
                claim_audit={
                    "raw_count": 2,
                    "supported_count": 1,
                    "cited_count": 1,
                    "removed_count": 1,
                }
            )
        ]
    )

    assert metrics["claim_support_rate"] == 0.5
    assert metrics["claim_citation_coverage"] == 0.5
    assert metrics["unsupported_claim_rate"] == 0.5


def test_percentile_and_citation_parser_boundaries():
    assert percentile([], 0.95) == 0.0
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3.0
    assert percentile([1, 2, 3, 4, 5], 0.95) == 5.0
    with pytest.raises(ValueError):
        percentile([1], 1.1)
    assert citation_ids_from_text("[a] [a] [b]") == ["a", "a", "b"]
