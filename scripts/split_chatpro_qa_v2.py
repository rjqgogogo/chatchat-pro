"""Create the fixed stratified qa_v2 development and held-out test split."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = 20260755


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_split(rows: list[dict[str, Any]], seed: int) -> list[dict[str, str]]:
    strata: dict[tuple[str, str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[(row["category"], row["difficulty"], row["answerable"])].append(
            row
        )
    assignments: list[dict[str, str]] = []
    for key, items in sorted(strata.items()):
        ranked = sorted(
            items,
            key=lambda item: hashlib.sha256(
                f"{seed}:{item['id']}".encode()
            ).hexdigest(),
        )
        dev_count = round(len(ranked) * 0.4)
        for index, item in enumerate(ranked):
            assignments.append(
                {
                    "example_id": item["id"],
                    "split": "dev" if index < dev_count else "test",
                    "stratum": "|".join(map(str, key)),
                }
            )
    return sorted(assignments, key=lambda item: item["example_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/qa_v2.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/qa_v2_split.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPOSITORY_ROOT
        / "benchmarks/datasets/qa_v2_split_manifest.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assignments = create_split(rows, args.seed)
    by_id = {item["example_id"]: item["split"] for item in assignments}
    source_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for source in row["source_document_ids"]:
            source_splits[source].add(by_id[row["id"]])
    missing_coverage = sorted(
        source for source, splits in source_splits.items() if len(splits) != 2
    )
    if missing_coverage:
        raise ValueError(f"Sources missing from one split: {missing_coverage}")
    args.output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in assignments),
        encoding="utf-8",
    )
    counts = Counter(item["split"] for item in assignments)
    strata = Counter((item["split"], item["stratum"]) for item in assignments)
    manifest = {
        "dataset_version": "qa_v2",
        "dataset_sha256": _sha256(args.dataset),
        "split_sha256": _sha256(args.output),
        "seed": args.seed,
        "algorithm": "sha256-stratified-40-dev-60-test-v1",
        "counts": dict(sorted(counts.items())),
        "strata": {
            f"{split}|{stratum}": count
            for (split, stratum), count in sorted(strata.items())
        },
        "source_coverage": {
            "dev": len(source_splits),
            "test": len(source_splits),
        },
        "leakage_policy": (
            "Only example_id, category, difficulty and answerable are used; "
            "answers, expected sources, chunks and evidence spans are never read "
            "by retrieval or query expansion."
        ),
    }
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"qa_v2 split dev={counts['dev']} test={counts['test']} "
        f"sources_each={len(source_splits)} sha256={manifest['split_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
