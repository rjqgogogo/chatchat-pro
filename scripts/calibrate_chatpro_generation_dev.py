"""Calibrate alignment and sufficiency thresholds from a dev-only raw run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.generation.alignment import (  # noqa: E402
    calibrate_alignment_threshold,
)
from chatchat_pro.generation.sufficiency import (  # noqa: E402
    calibrate_evidence_sufficiency,
)


def _load(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-false-accept-rate", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = _load(args.raw)
    split_path = REPOSITORY_ROOT / "benchmarks/datasets/qa_v2_split.jsonl"
    split = {
        item["example_id"]: item["split"]
        for item in _load(split_path)
    }
    if not rows or any(split.get(row["example_id"]) != "dev" for row in rows):
        raise ValueError("Calibration raw must contain dev rows only")
    alignment_samples: list[tuple[float, bool]] = []
    for row in rows:
        expected = set(row.get("expected_citation_ids", []))
        for record in row.get("alignment", []):
            score = record.get("reranker_score")
            if score is not None:
                alignment_samples.append(
                    (float(score), str(record["citation_id"]) in expected)
                )
    sufficiency_samples = [
        (float(row["sufficiency_score"]), bool(row["answerable"]))
        for row in rows
        if row.get("sufficiency_score") is not None
    ]
    output: dict[str, Any] = {
        "selected_on": "dev",
        "split_path": split_path.as_posix(),
        "row_count": len(rows),
        "alignment_pair_count": len(alignment_samples),
        "sufficiency_sample_count": len(sufficiency_samples),
    }
    if alignment_samples:
        output["alignment"] = calibrate_alignment_threshold(
            alignment_samples,
            max_false_accept_rate=args.max_false_accept_rate,
        ).__dict__
    if sufficiency_samples:
        output["sufficiency"] = calibrate_evidence_sufficiency(
            sufficiency_samples,
            max_false_accept_rate=args.max_false_accept_rate,
        ).__dict__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"rows={len(rows)} alignment_pairs={len(alignment_samples)} "
        f"sufficiency={len(sufficiency_samples)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
