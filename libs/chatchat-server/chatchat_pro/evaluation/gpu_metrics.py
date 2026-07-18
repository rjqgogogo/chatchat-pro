"""Strict split-aware retrieval metrics and paired bootstrap confidence."""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from statistics import mean
from typing import Any


def _normalized(text: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", text.casefold())
    return re.sub(r"\s+", " ", text).strip()


def evidence_span_hit(row: dict[str, Any], top_k: int = 5) -> bool:
    retrieved = "\n".join(row.get("retrieved_texts", [])[:top_k])
    normalized_retrieved = _normalized(retrieved)
    return any(
        _normalized(quote) in normalized_retrieved
        for quote in row.get("evidence_quotes", [])
        if _normalized(quote)
    )


def _hit(row: dict[str, Any], k: int) -> float:
    return float(
        bool(
            set(row.get("retrieved_chunk_ids", [])[:k])
            & set(row.get("expected_chunk_ids", []))
        )
    )


def _recall(row: dict[str, Any], field: str, k: int) -> float:
    expected = set(row.get(field, []))
    if not expected:
        return 0.0
    retrieved_field = (
        "retrieved_document_ids"
        if field == "expected_document_ids"
        else "retrieved_chunk_ids"
    )
    return len(expected & set(row.get(retrieved_field, [])[:k])) / len(expected)


def _ndcg(row: dict[str, Any], k: int) -> float:
    expected = set(row.get("expected_chunk_ids", []))
    gains = [
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(row.get("retrieved_chunk_ids", [])[:k], 1)
        if chunk_id in expected
    ]
    ideal = [
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(len(expected), k) + 1)
    ]
    return sum(gains) / sum(ideal) if ideal else 0.0


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return float(ordered[index])


def summarize_retrieval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    reciprocal_ranks: list[float] = []
    candidate_recalls: list[float] = []
    for row in answerable:
        expected = set(row["expected_chunk_ids"])
        first = next(
            (
                rank
                for rank, item in enumerate(row["retrieved_chunk_ids"], 1)
                if item in expected
            ),
            0,
        )
        reciprocal_ranks.append(1.0 / first if first else 0.0)
        candidate = set(row.get("candidate_chunk_ids", []))
        candidate_recalls.append(len(candidate & expected) / len(expected))
    false_accept = sum(not row.get("refused", False) for row in unanswerable)
    false_refusal = sum(row.get("refused", False) for row in answerable)
    metrics: dict[str, Any] = {
        "count": len(rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "candidate_recall": mean(candidate_recalls) if candidate_recalls else 0.0,
        "mrr": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "refusal_accuracy": sum(row.get("refused", False) for row in unanswerable)
        / max(len(unanswerable), 1),
        "false_accept": false_accept,
        "false_accept_rate": false_accept / max(len(unanswerable), 1),
        "false_refusal": false_refusal,
        "false_refusal_rate": false_refusal / max(len(answerable), 1),
        "evidence_span_hit_at_5": mean(
            evidence_span_hit(row, 5) for row in answerable
        )
        if answerable
        else 0.0,
        "retrieval_latency_p50_ms": _percentile(
            [float(row.get("retrieval_latency_ms", 0.0)) for row in rows], 0.5
        ),
        "retrieval_latency_p95_ms": _percentile(
            [float(row.get("retrieval_latency_ms", 0.0)) for row in rows], 0.95
        ),
    }
    for k in (1, 3, 5, 10):
        metrics[f"chunk_hit_at_{k}"] = mean(_hit(row, k) for row in answerable)
        metrics[f"document_hit_at_{k}"] = mean(
            float(_recall(row, "expected_document_ids", k) > 0)
            for row in answerable
        )
    for k in (5, 10):
        metrics[f"recall_at_{k}"] = mean(
            _recall(row, "expected_chunk_ids", k) for row in answerable
        )
        metrics[f"ndcg_at_{k}"] = mean(_ndcg(row, k) for row in answerable)
    metrics["hit_at_5"] = metrics["chunk_hit_at_5"]
    metrics["final_reranked_recall_at_5"] = metrics["recall_at_5"]
    metrics["by_category"] = _groups(rows, "category")
    metrics["by_language"] = _groups(rows, "language")
    return metrics


def _groups(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field, "unknown"))].append(row)
    output: dict[str, Any] = {}
    for name, items in sorted(groups.items()):
        answerable = [item for item in items if item["answerable"]]
        unanswerable = [item for item in items if not item["answerable"]]
        output[name] = {
            "count": len(items),
            "answerable_count": len(answerable),
            "hit_at_5": mean(_hit(item, 5) for item in answerable)
            if answerable
            else 0.0,
            "recall_at_5": mean(
                _recall(item, "expected_chunk_ids", 5) for item in answerable
            )
            if answerable
            else 0.0,
            "refusal_accuracy": sum(
                item.get("refused", False) for item in unanswerable
            )
            / max(len(unanswerable), 1),
        }
    return output


def paired_bootstrap(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    samples: int = 2000,
    seed: int = 20260755,
) -> dict[str, float]:
    before = {row["example_id"]: row for row in baseline if row["answerable"]}
    after = {row["example_id"]: row for row in candidate if row["answerable"]}
    ids = sorted(before.keys() & after.keys())
    if not ids:
        return {"mean_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    deltas = [_hit(after[item], 5) - _hit(before[item], 5) for item in ids]
    generator = random.Random(seed)
    distribution = [
        mean(deltas[generator.randrange(len(deltas))] for _ in deltas)
        for _ in range(samples)
    ]
    return {
        "mean_delta": mean(deltas),
        "ci95_low": _percentile(distribution, 0.025),
        "ci95_high": _percentile(distribution, 0.975),
    }
