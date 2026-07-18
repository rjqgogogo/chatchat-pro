from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_m8_1_datasets_split_retrieval_and_generation_evidence_are_frozen():
    manifest = json.loads(
        (
            REPOSITORY_ROOT / "benchmarks/manifests/m8_2_frozen_baseline.json"
        ).read_text(encoding="utf-8")
    )
    for item in manifest["datasets"].values():
        assert _sha256(REPOSITORY_ROOT / item["path"]) == item["sha256"]

    retrieval = manifest["retrieval"]
    summary_path = REPOSITORY_ROOT / retrieval["run"] / "summary.json"
    assert _sha256(summary_path) == retrieval["summary_sha256"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual = summary["systems"]["final_full"]["test"]
    frozen = retrieval["held_out"]
    assert actual["hit_at_5"] == frozen["hit_at_5"]
    assert actual["recall_at_5"] == frozen["recall_at_5"]
    assert actual["mrr"] == frozen["mrr"]
    assert actual["ndcg_at_5"] == frozen["ndcg_at_5"]

    generation = manifest["generation_prompt_v1"]
    generation_dir = REPOSITORY_ROOT / generation["run"]
    assert _sha256(generation_dir / "raw.jsonl") == generation["raw_sha256"]
    assert _sha256(generation_dir / "summary.json") == generation["summary_sha256"]
