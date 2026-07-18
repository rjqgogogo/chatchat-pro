"""Recompute a generation summary from immutable raw JSONL rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.evaluation.generation_metrics import (  # noqa: E402
    calculate_generation_metrics,
)


CORE_LEGACY_KEYS = (
    "count",
    "answerable_count",
    "unanswerable_count",
    "answerable_answer_rate",
    "unanswerable_refusal_accuracy",
    "false_accept",
    "false_accept_rate",
    "false_refusal",
    "false_refusal_rate",
    "citation_precision",
    "citation_recall",
    "answer_relevance",
    "latency_p50_ms",
    "latency_p95_ms",
    "first_event_latency_p50_ms",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _differences(
    original: dict[str, Any], recomputed: dict[str, Any]
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    for key in CORE_LEGACY_KEYS:
        old = original.get(key)
        new = recomputed.get(key)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            equal = abs(float(old) - float(new)) <= 1e-9
        else:
            equal = old == new
        if not equal:
            differences.append({"metric": key, "original": old, "recomputed": new})
    return differences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.resolve() == args.summary.resolve():
        raise ValueError("Refusing to overwrite the original summary")
    rows = _jsonl(args.raw)
    original = json.loads(args.summary.read_text(encoding="utf-8"))
    corpus = _jsonl(args.corpus)
    citation_by_chunk = {
        str(item["chunk_id"]): str(item["citation_id"]) for item in corpus
    }
    parent_by_chunk = {
        str(item["chunk_id"]): str(item.get("parent_id") or item["chunk_id"])
        for item in corpus
    }
    family_by_citation: dict[str, str] = {}
    for item in corpus:
        chunk_id = str(item["chunk_id"])
        parent_id = parent_by_chunk[chunk_id]
        family_by_citation[str(item["citation_id"])] = parent_id
    allowed = {
        str(row["example_id"]): {
            citation_by_chunk[chunk_id]
            for chunk_id in row.get("retrieved_chunk_ids", [])
            if chunk_id in citation_by_chunk
        }
        for row in rows
    }
    metrics = calculate_generation_metrics(
        rows,
        allowed_by_example=allowed,
        citation_families=family_by_citation,
    )
    differences = _differences(original.get("metrics", {}), metrics)
    output = {
        "generated_at": datetime.now(UTC).isoformat(),
        "metric_version": "generation-metrics-v2-claim-aware",
        "source": {
            "raw_path": args.raw.as_posix(),
            "raw_sha256": _sha256(args.raw),
            "original_summary_path": args.summary.as_posix(),
            "original_summary_sha256": _sha256(args.summary),
            "corpus_path": args.corpus.as_posix(),
            "corpus_sha256": _sha256(args.corpus),
        },
        "dataset": original.get("dataset"),
        "model": original.get("model"),
        "prompt": original.get("prompt"),
        "metrics": metrics,
        "legacy_reproduction": {
            "compared_keys": list(CORE_LEGACY_KEYS),
            "difference_count": len(differences),
            "differences": differences,
        },
        "limitations": [
            "Baseline rows predate structured claims, so claim metrics are null.",
            "Answer correctness was not judged in M8.1 and remains null.",
            "Citation precision/recall are exact-ID metrics, not an LLM Judge.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"rows={len(rows)} differences={len(differences)} "
        f"output={args.output.as_posix()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
