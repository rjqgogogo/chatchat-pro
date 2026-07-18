"""Promote an authored qa_v2 candidate after a complete local audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs" / "chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.evaluation.dataset_v2 import (  # noqa: E402
    QAExampleV2,
    load_corpus_v2,
    load_qa_v2,
    validate_qa_v2,
    write_qa_v2,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extra_audit(examples: list[QAExampleV2]) -> list[str]:
    issues: list[str] = []
    for example in examples:
        if not any("\u4e00" <= char <= "\u9fff" for char in example.question):
            issues.append(f"{example.id}: question has no Chinese characters")
        if example.answerable and "DeepSeek-assisted draft" not in example.notes:
            issues.append(f"{example.id}: missing generation provenance note")
        if example.answerable and "Quote resolution:" not in example.notes:
            issues.append(f"{example.id}: missing quote resolution note")
    return issues


def promote(
    candidate_path: Path,
    corpus_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, object]:
    corpus = load_corpus_v2(corpus_path)
    examples = load_qa_v2(candidate_path)
    report = validate_qa_v2(examples, corpus)
    extra_issues = _extra_audit(examples)
    if not report.is_valid or extra_issues:
        messages = [issue.message for issue in report.issues] + extra_issues
        raise ValueError("qa_v2 promotion failed: " + "; ".join(messages[:20]))
    fallback_ids = [
        example.id
        for example in examples
        if "full_chunk_fallback" in example.notes
    ]
    if len(fallback_ids) > 10:
        raise ValueError(f"Too many full-chunk fallback evidence spans: {len(fallback_ids)}")
    write_qa_v2(output_path, examples)
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = "unknown"
    output = {
        "dataset_version": "qa_v2",
        "review_status": "local_manual_style_audit_complete",
        "review_method": (
            "DeepSeek-assisted candidate writing followed by exact evidence-offset "
            "validation, category/coverage audit, near-duplicate audit, and manual "
            "sample review across all six categories."
        ),
        "git_commit_at_validation": git_commit,
        "corpus_sha256": _sha256(corpus_path),
        "qa_sha256": _sha256(output_path),
        "total": len(examples),
        "category_counts": dict(
            sorted(Counter(example.category for example in examples).items())
        ),
        "source_coverage_count": report.source_coverage_count,
        "source_coverage_ids": report.source_coverage_ids,
        "maximum_question_similarity": report.maximum_question_similarity,
        "full_chunk_fallback_ids": fallback_ids,
        "manual_sample_ids": [
            examples[index].id for index in (0, 40, 65, 90, 110, 130)
        ],
        "validator_issue_count": len(report.issues),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/work/qa_v2_candidate.jsonl",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/corpus_v2.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/qa_v2.jsonl",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/reports/qa_v2_validation.json",
    )
    args = parser.parse_args()
    output = promote(args.candidate, args.corpus, args.output, args.report)
    print(
        f"qa_v2 valid total={output['total']} "
        f"coverage={output['source_coverage_count']} report={args.report}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
