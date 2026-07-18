"""Materialize the versioned human-style audit of the frozen M8.1 SSE run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


AUDIT_VERSION = "m8.2-baseline-audit-v1"

# These notes were assigned after reading the question, expected answer/evidence,
# retrieved evidence, validated output, and exact-ID metrics for all 60 rows.
MANUAL_REVIEWS: dict[str, dict[str, Any]] = {
    "qa_v2_004": {
        "primary": "retrieval evidence missing",
        "secondary": ["unsupported model claim", "table or multi-hop evidence incomplete"],
        "root_cause": "The cover citation was absent; a conflicting revision-history date was selected and returned as the publication date.",
        "fix": "Preserve cover metadata and prefer question-specific publication evidence over revision history.",
    },
    "qa_v2_009": {
        "primary": "evidence present but generation refused",
        "secondary": ["citation ID formatting/mapping failure", "Prompt over-refusal"],
        "root_cause": "The exact evidence was rank one, but the only persisted result is validation_failed. M8.1 did not retain pre-validation model text, so formatting versus omission cannot be separated.",
        "fix": "Use typed claims and retain redacted parse/validator reasons.",
    },
    "qa_v2_041": {
        "primary": "unsupported model claim",
        "secondary": ["valid citation but not aligned to the nearby Claim"],
        "root_cause": "The answer states both 41.0 and the expected 41.8, creating a contradictory extra numeric claim despite exact evidence being available.",
        "fix": "Apply strict numeric claim-to-evidence validation and remove conflicting claims.",
    },
    "qa_v2_048": {
        "primary": "evidence present but generation refused",
        "secondary": ["citation ID formatting/mapping failure", "Prompt over-refusal"],
        "root_cause": "The exact HTTP/2 citation was rank one, but validation suppressed the answer; raw pre-validation text was not recorded.",
        "fix": "Generate typed status and claims, then repair structured output once before conservative fallback.",
    },
    "qa_v2_049": {
        "primary": "judge/metric misclassification",
        "secondary": ["unsupported model claim", "valid citation but not aligned to the nearby Claim"],
        "root_cause": "The output answers 10.6028 instead of NIST.AI.100-1, while exact-ID recall remains 1.0 because the cited chunk contains both strings.",
        "fix": "Validate the numeric/identifier claim itself and report answer correctness separately from citation recall.",
    },
    "qa_v2_066": {
        "primary": "redundant citation",
        "secondary": ["correct answer with wrong citation"],
        "root_cause": "The answer is substantively correct, but repeats one citation and uses an extra citation outside the exact expected set.",
        "fix": "Deduplicate per claim and keep only direct supporting evidence.",
    },
    "qa_v2_067": {
        "primary": "redundant citation",
        "secondary": ["valid citation but not aligned to the nearby Claim"],
        "root_cause": "The answer covers the requested results/history but emits three citations for two expected evidence items, only one exact match.",
        "fix": "Split the response into claims and align each claim to its minimal evidence.",
    },
    "qa_v2_068": {
        "primary": "retrieval evidence missing",
        "secondary": ["table or multi-hop evidence incomplete"],
        "root_cause": "Related RAG passages were retrieved, but neither the author-affiliation evidence nor the requested preloaded-memory comparison evidence was present.",
        "fix": "Do not mask this retrieval miss; allow only a partial answer if a supported sub-claim remains.",
    },
    "qa_v2_069": {
        "primary": "retrieval evidence missing",
        "secondary": ["table or multi-hop evidence incomplete"],
        "root_cause": "Section-four body text was present, but the TOC section-number evidence and emergency-directive footnote were absent.",
        "fix": "Context packing must preserve TOC/footnote evidence when retrieved; otherwise return a partial answer.",
    },
    "qa_v2_070": {
        "primary": "none",
        "secondary": [],
        "root_cause": "Clean representative success: both claims are directly supported and both exact citations are used once.",
        "fix": "Use as a positive structured-generation fixture.",
    },
    "qa_v2_071": {
        "primary": "unsupported model claim",
        "secondary": ["redundant citation"],
        "root_cause": "The requested Swagger and testimonial claims are supported, but the answer adds development-efficiency percentages not required by the question.",
        "fix": "Delete unrequested embellishments during claim validation.",
    },
    "qa_v2_072": {
        "primary": "evidence present but generation refused",
        "secondary": ["citation ID formatting/mapping failure", "Prompt over-refusal"],
        "root_cause": "Both exact feature and dependency evidence blocks were retrieved; M8.1 validation nevertheless suppressed the answer and lost the raw reason.",
        "fix": "Use typed claim citations and expose a non-sensitive validator reason in benchmark raw rows.",
    },
    "qa_v2_073": {
        "primary": "table or multi-hop evidence incomplete",
        "secondary": ["evidence present but generation refused"],
        "root_cause": "The commercial-entity disclaimer was present but the requested contents-page evidence was not; the entire answer was suppressed instead of returning a supported partial claim.",
        "fix": "Support partial status and retain the disclaimer claim while identifying missing structure evidence.",
    },
    "qa_v2_074": {
        "primary": "table or multi-hop evidence incomplete",
        "secondary": [],
        "root_cause": "Only the ITL responsibility sub-question was answered; the draft-feedback sub-question was explicitly left unanswered.",
        "fix": "Represent partial answers as typed claims and measure missing sub-claims.",
    },
    "qa_v2_075": {
        "primary": "table or multi-hop evidence incomplete",
        "secondary": [],
        "root_cause": "The first sub-question is answered, while the SP 800-series description is missing.",
        "fix": "Pack evidence for both sub-questions or return an explicit partial status.",
    },
    "qa_v2_091": {
        "primary": "table or multi-hop evidence incomplete",
        "secondary": ["valid citation but not aligned to the nearby Claim"],
        "root_cause": "The cross-document synthesis cites CISA evidence but does not directly cite the required NIST discrete-authorization source.",
        "fix": "Require source diversity for multi-document claims and validate each comparison side.",
    },
    "qa_v2_092": {
        "primary": "unsupported model claim",
        "secondary": ["table or multi-hop evidence incomplete"],
        "root_cause": "The answer recasts ASVS architecture assessment as the security-design method and does not substantiate the requested early-versus-late lifecycle distinction.",
        "fix": "Require both documents and reject synthesized lifecycle claims without direct evidence.",
    },
    "qa_v2_093": {
        "primary": "correct answer with wrong citation",
        "secondary": ["valid citation but not aligned to the nearby Claim"],
        "root_cause": "The synthesis is broadly relevant, but only one of two exact evidence IDs is cited and extra mechanism detail dilutes alignment.",
        "fix": "Use one direct citation for each side of the comparison.",
    },
    "qa_v2_094": {
        "primary": "retrieval evidence missing",
        "secondary": ["table or multi-hop evidence incomplete"],
        "root_cause": "Retrieval returned AI RMF passages only and missed the required SP 800-53 evidence, so the comparison could not be grounded.",
        "fix": "Preserve this as a retrieval failure; generation must not invent the absent comparison side.",
    },
    "qa_v2_095": {
        "primary": "retrieval evidence missing",
        "secondary": ["table or multi-hop evidence incomplete"],
        "root_cause": "All five contexts came from the RAG paper; the required FAISS source and both exact evidence spans were absent.",
        "fix": "Use source-diverse context packing only when the candidate pool contains both sources.",
    },
    "qa_v2_096": {
        "primary": "unsupported model claim",
        "secondary": ["correct answer with wrong citation", "valid citation but not aligned to the nearby Claim"],
        "root_cause": "The answer incorrectly describes BERT as the DPR cross-encoder and cites only RAG-paper passages; the expected BERT pretraining evidence is not used.",
        "fix": "Drop the unsupported BERT claim or return partial; require separate evidence for each compared model.",
    },
    "qa_v2_097": {
        "primary": "redundant citation",
        "secondary": [],
        "root_cause": "The core explanation is correct, but multiple nearby Transformer citations are used where one direct formula citation is sufficient.",
        "fix": "Deduplicate semantically overlapping evidence per claim.",
    },
    "qa_v2_098": {
        "primary": "redundant citation",
        "secondary": ["valid citation but not aligned to the nearby Claim"],
        "root_cause": "The framework/server distinction is mostly correct, but five citations are emitted for two expected pieces of evidence and extra server details are added.",
        "fix": "Use one FastAPI and one Uvicorn citation and remove nonessential details.",
    },
    "qa_v2_099": {
        "primary": "judge/metric misclassification",
        "secondary": ["table or multi-hop evidence incomplete"],
        "root_cause": "The HTTPX positioning is answered, but the Requests side differs from the reviewed expected positioning; exact citation metrics only expose a partial evidence match.",
        "fix": "Add answer-correctness evaluation independent of exact citation scoring.",
    },
    "qa_v2_100": {
        "primary": "evidence present but generation refused",
        "secondary": ["table or multi-hop evidence incomplete", "citation ID formatting/mapping failure"],
        "root_cause": "Pydantic evidence and relevant FastAPI contexts were present, but validation suppressed the response; the pre-validation output was not retained.",
        "fix": "Use typed two-claim output and retain redacted parse diagnostics.",
    },
    "qa_v2_111": {
        "primary": "redundant citation",
        "secondary": [],
        "root_cause": "The answer is correct but repeats support from two sibling chunks for one long-distance-dependency claim.",
        "fix": "Prefer the most direct evidence block.",
    },
    "qa_v2_113": {
        "primary": "redundant citation",
        "secondary": [],
        "root_cause": "The answer is correct, but a single anatomical claim receives two citations where one direct citation is sufficient.",
        "fix": "Keep the minimum direct citation set.",
    },
    "qa_v2_114": {
        "primary": "evidence present but generation refused",
        "secondary": ["citation ID formatting/mapping failure", "Prompt over-refusal"],
        "root_cause": "The exact TOC evidence was rank one, but the answer was suppressed and the M8.1 raw row lacks the pre-validation model response.",
        "fix": "Use typed numeric claims with one bounded repair attempt.",
    },
    "qa_v2_118": {
        "primary": "correct answer with wrong citation",
        "secondary": ["redundant citation", "unsupported model claim"],
        "root_cause": "The core description is supported by sibling chunks but misses the expected exact ID, adds unrelated installation details, and gives an incorrect HTTP/2 install command.",
        "fix": "Answer only the requested identity claim and align it to the direct project-description citation.",
    },
    "qa_v2_120": {
        "primary": "evidence present but generation refused",
        "secondary": ["citation ID formatting/mapping failure", "Prompt over-refusal"],
        "root_cause": "The exact disclaimer was rank two and several equivalent NIST disclaimers were present, yet validation suppressed the answer.",
        "fix": "Generate a typed negation claim and validate negation plus citation before rendering.",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw = _load(args.raw)
    qa = {str(item["id"]): item for item in _load(args.qa)}
    corpus = {str(item["chunk_id"]): item for item in _load(args.corpus)}
    if len(raw) != 60 or len({row["example_id"] for row in raw}) != 60:
        raise ValueError("The frozen baseline audit requires 60 unique raw rows")
    if not set(MANUAL_REVIEWS).issubset({str(row["example_id"]) for row in raw}):
        raise ValueError("A manually reviewed representative ID is absent from raw")

    audited: list[dict[str, Any]] = []
    for row in raw:
        example_id = str(row["example_id"])
        item = qa[example_id]
        retrieved = [
            corpus[chunk_id]
            for chunk_id in row.get("retrieved_chunk_ids", [])
            if chunk_id in corpus
        ]
        retrieved_ids = [str(context["citation_id"]) for context in retrieved]
        expected = [str(value) for value in row.get("expected_citation_ids", [])]
        evidence_match_count = len(set(retrieved_ids) & set(expected))
        manual = MANUAL_REVIEWS.get(example_id)
        if manual is None:
            if not bool(row["answerable"]):
                primary = "none"
                root_cause = "Correct safe refusal with no retrieved context."
                fix = "Retain as a negative control."
            elif str(row["status"]) == "answered":
                primary = "none"
                root_cause = "No baseline failure flag; exact citation and answer proxy are retained for aggregate analysis."
                fix = "Retain as an audited non-representative row."
            else:
                primary = "evidence present but generation refused"
                root_cause = "Validated output is a refusal; no pre-validation text exists in the M8.1 raw schema."
                fix = "Retain parse and validator reasons in M8.2 rows."
            manual = {
                "primary": primary,
                "secondary": [],
                "root_cause": root_cause,
                "fix": fix,
            }
        audited.append(
            {
                "audit_version": AUDIT_VERSION,
                "example_id": example_id,
                "category": row["category"],
                "answerable": row["answerable"],
                "review_status": "human-style-reviewed",
                "representative_manual_review": example_id in MANUAL_REVIEWS,
                "status": row["status"],
                "baseline_failure_type": row["failure_type"],
                "audit_primary_category": manual["primary"],
                "audit_secondary_categories": manual["secondary"],
                "question": item["question"],
                "expected_answer": item["answer"],
                "model_output": row["text"],
                "expected_citation_ids": expected,
                "predicted_citation_ids": row.get("predicted_citation_ids", []),
                "retrieved_evidence": [
                    {
                        "citation_id": context["citation_id"],
                        "role": context["role"],
                        "parent_id": context.get("parent_id"),
                        "text_excerpt": str(context["text"])[:280],
                    }
                    for context in retrieved
                ],
                "expected_evidence_present": evidence_match_count == len(expected)
                if expected
                else not retrieved,
                "expected_evidence_match_count": evidence_match_count,
                "expected_evidence_count": len(expected),
                "root_cause": manual["root_cause"],
                "fix_direction": manual["fix"],
                "raw_latency_ms": row["latency_ms"],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in audited),
        encoding="utf-8",
    )
    counts = Counter(item["audit_primary_category"] for item in audited)
    summary = {
        "audit_version": AUDIT_VERSION,
        "source": {
            "raw_path": args.raw.as_posix(),
            "raw_sha256": _sha256(args.raw),
            "qa_path": args.qa.as_posix(),
            "qa_sha256": _sha256(args.qa),
            "corpus_path": args.corpus.as_posix(),
            "corpus_sha256": _sha256(args.corpus),
        },
        "row_count": len(audited),
        "representative_manual_review_count": len(MANUAL_REVIEWS),
        "answerable_failure_count": sum(
            item["answerable"] and item["baseline_failure_type"] != "none"
            for item in audited
        ),
        "primary_category_counts": dict(sorted(counts.items())),
        "instrumentation_limit": "M8.1 raw rows persist only post-validation text, so validation failures cannot be split reliably into malformed JSON, missing citation, or unknown citation.",
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"rows={len(audited)} representative={len(MANUAL_REVIEWS)} "
        f"output={args.output.as_posix()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
