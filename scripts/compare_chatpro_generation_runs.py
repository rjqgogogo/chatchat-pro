"""Create strict paired M8.2 generation comparisons and bootstrap intervals."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any


Row = dict[str, Any]


def _load(path: Path) -> list[Row]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def _decision(row: Row) -> float:
    refused = row.get("status") not in {"answered", "partial"}
    return float((row["answerable"] and not refused) or (not row["answerable"] and refused))


def _claim_support(row: Row) -> float:
    audit = row.get("claim_audit") or {}
    total = int(audit.get("raw_count", 0))
    return float(audit.get("supported_count", 0)) / total if total else 0.0


ROW_METRICS: dict[str, Callable[[Row], float]] = {
    "decision_accuracy": _decision,
    "citation_precision": lambda row: float(row.get("citation_precision", 0.0)),
    "citation_recall": lambda row: float(row.get("citation_recall", 0.0)),
    "answer_correctness": lambda row: float(row.get("answer_correctness", 0.0)),
    "answer_relevance": lambda row: float(row.get("answer_relevance", 0.0)),
    "claim_support_rate": _claim_support,
    "latency_ms": lambda row: float(row.get("latency_ms", 0.0)),
}


def paired_bootstrap(
    baseline: list[Row],
    candidate: list[Row],
    metric: str,
    *,
    samples: int = 2_000,
    seed: int = 20260755,
    statistic: str = "mean",
) -> dict[str, float | int | str]:
    before = {str(row["example_id"]): row for row in baseline}
    after = {str(row["example_id"]): row for row in candidate}
    if set(before) != set(after):
        raise ValueError("Paired runs must contain exactly the same example IDs")
    ids = sorted(before)
    if not ids:
        raise ValueError("Paired runs cannot be empty")
    value = ROW_METRICS[metric]

    def delta(selected: list[str]) -> float:
        before_values = [value(before[item]) for item in selected]
        after_values = [value(after[item]) for item in selected]
        if statistic == "p95":
            return _percentile(after_values, 0.95) - _percentile(before_values, 0.95)
        return statistics.mean(after_values) - statistics.mean(before_values)

    observed = delta(ids)
    generator = random.Random(seed)
    distribution = [
        delta([ids[generator.randrange(len(ids))] for _ in ids])
        for _ in range(samples)
    ]
    return {
        "metric": metric,
        "statistic": statistic,
        "count": len(ids),
        "mean_delta": observed,
        "ci95_low": _percentile(distribution, 0.025),
        "ci95_high": _percentile(distribution, 0.975),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="label=path/to/raw.jsonl; repeat for the matrix",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _candidate(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label or not path:
        raise ValueError("Candidates must use label=path syntax")
    return label, Path(path)


def main() -> int:
    args = parse_args()
    baseline = _load(args.baseline)
    candidates = [_candidate(value) for value in args.candidate]
    comparisons: dict[str, Any] = {}
    for label, path in candidates:
        rows = _load(path)
        comparisons[label] = {
            metric: paired_bootstrap(baseline, rows, metric)
            for metric in ROW_METRICS
        }
        comparisons[label]["latency_p95"] = paired_bootstrap(
            baseline,
            rows,
            "latency_ms",
            statistic="p95",
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "paired_bootstrap.json").write_text(
        json.dumps(comparisons, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Strict paired generation comparison",
        "",
        f"Baseline: `{args.baseline.as_posix()}` ({len(baseline)} rows).",
        "",
        "| Candidate | Citation precision delta | Citation recall delta | "
        "Decision delta | p95 latency delta ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, _path in candidates:
        result = comparisons[label]
        lines.append(
            f"| {label} | {result['citation_precision']['mean_delta']:.4f} | "
            f"{result['citation_recall']['mean_delta']:.4f} | "
            f"{result['decision_accuracy']['mean_delta']:.4f} | "
            f"{result['latency_p95']['mean_delta']:.1f} |"
        )
    lines.extend(
        [
            "",
            "Every interval is paired on the exact ID set. Rule-based proxies, "
            "alignment scores and reviewed exact citations remain separate metrics.",
            "",
        ]
    )
    (args.output / "comparison.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"baseline_rows={len(baseline)} candidates={len(candidates)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
