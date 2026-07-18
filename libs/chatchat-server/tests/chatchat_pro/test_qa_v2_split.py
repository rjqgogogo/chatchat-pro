from __future__ import annotations

import json
from pathlib import Path

from scripts.split_chatpro_qa_v2 import DEFAULT_SEED, create_split

ROOT = Path(__file__).resolve().parents[4]


def test_qa_v2_split_is_fixed_stratified_and_source_complete() -> None:
    dataset = [
        json.loads(line)
        for line in (ROOT / "benchmarks/datasets/qa_v2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    expected = [
        json.loads(line)
        for line in (ROOT / "benchmarks/datasets/qa_v2_split.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert create_split(dataset, DEFAULT_SEED) == expected
    assert sum(item["split"] == "dev" for item in expected) == 60
    assert sum(item["split"] == "test" for item in expected) == 90
    split_by_id = {item["example_id"]: item["split"] for item in expected}
    source_splits: dict[str, set[str]] = {}
    for row in dataset:
        for source in row["source_document_ids"]:
            source_splits.setdefault(source, set()).add(split_by_id[row["id"]])
    assert len(source_splits) == 23
    assert all(splits == {"dev", "test"} for splits in source_splits.values())
