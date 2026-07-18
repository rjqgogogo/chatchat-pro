from __future__ import annotations

import pytest

from chatchat_pro.evaluation.gpu_metrics import (
    evidence_span_hit,
    paired_bootstrap,
    summarize_retrieval,
)


def _row(example_id: str, expected: str, retrieved: list[str]) -> dict[str, object]:
    return {
        "example_id": example_id,
        "answerable": True,
        "category": "single_fact",
        "language": "en",
        "expected_chunk_ids": [expected],
        "expected_document_ids": ["doc"],
        "candidate_chunk_ids": retrieved,
        "retrieved_chunk_ids": retrieved,
        "retrieved_document_ids": ["doc" for _ in retrieved],
        "retrieved_texts": ["Evidence has a line-\nbreak."],
        "evidence_quotes": ["Evidence has a linebreak."],
        "refused": False,
        "retrieval_latency_ms": 10.0,
    }


def test_gpu_metrics_have_explicit_levels_denominators_and_span_match() -> None:
    hit = _row("a", "chunk-a", ["chunk-a", "other"])
    miss = _row("b", "chunk-b", ["other"])
    refused = {
        **_row("c", "unused", []),
        "answerable": False,
        "expected_chunk_ids": [],
        "expected_document_ids": [],
        "refused": True,
        "category": "unanswerable",
    }
    metrics = summarize_retrieval([hit, miss, refused])
    assert metrics["chunk_hit_at_1"] == pytest.approx(0.5)
    assert metrics["document_hit_at_1"] == pytest.approx(1.0)
    assert metrics["candidate_recall"] == pytest.approx(0.5)
    assert metrics["refusal_accuracy"] == 1.0
    assert evidence_span_hit(hit)


def test_paired_bootstrap_is_deterministic_and_positive() -> None:
    baseline = [_row("a", "a", ["x"]), _row("b", "b", ["x"])]
    candidate = [_row("a", "a", ["a"]), _row("b", "b", ["b"])]
    first = paired_bootstrap(baseline, candidate, samples=200)
    second = paired_bootstrap(baseline, candidate, samples=200)
    assert first == second
    assert first["mean_delta"] == 1.0
    assert first["ci95_low"] == 1.0
