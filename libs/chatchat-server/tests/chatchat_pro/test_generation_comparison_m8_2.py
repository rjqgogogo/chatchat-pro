from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "scripts/compare_chatpro_generation_runs.py"
)
SPEC = importlib.util.spec_from_file_location("generation_comparison", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _row(example_id: str, precision: float, latency: float) -> dict:
    return {
        "example_id": example_id,
        "answerable": True,
        "status": "answered",
        "citation_precision": precision,
        "citation_recall": precision,
        "answer_correctness": precision,
        "answer_relevance": precision,
        "claim_audit": {"raw_count": 1, "supported_count": 1},
        "latency_ms": latency,
    }


def test_paired_bootstrap_is_deterministic_and_uses_exact_id_set():
    baseline = [_row("a", 0.0, 10), _row("b", 0.0, 20)]
    candidate = [_row("a", 1.0, 5), _row("b", 1.0, 10)]

    first = MODULE.paired_bootstrap(baseline, candidate, "citation_precision")
    second = MODULE.paired_bootstrap(baseline, candidate, "citation_precision")
    latency = MODULE.paired_bootstrap(
        baseline, candidate, "latency_ms", statistic="p95"
    )

    assert first == second
    assert first["mean_delta"] == 1.0
    assert latency["mean_delta"] == -10.0
    with pytest.raises(ValueError, match="same example IDs"):
        MODULE.paired_bootstrap(baseline, candidate[:1], "citation_precision")
