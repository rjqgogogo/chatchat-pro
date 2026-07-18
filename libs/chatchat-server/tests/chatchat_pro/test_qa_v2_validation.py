from __future__ import annotations

import runpy
from collections import Counter
from pathlib import Path

from chatchat_pro.evaluation.dataset_v2 import (
    CorpusV2Item,
    EvidenceSpan,
    QAExampleV2,
    ValidationPolicy,
    load_corpus_v2,
    load_qa_v2,
    validate_qa_v2,
)


def _corpus() -> list[CorpusV2Item]:
    return [
        CorpusV2Item(
            document_id="nist-sp-800-218",
            chunk_id="chk_ssdf_prepare",
            citation_id="nist-sp-800-218:p4:ssdf",
            title="Secure Software Development Framework",
            text=(
                "Organizations should define security requirements for software "
                "development."
            ),
            source="https://example.test/ssdf.pdf",
            page=4,
            section="Prepare the Organization",
            kind="paragraph",
            role="child",
        ),
        CorpusV2Item(
            document_id="owasp-asvs-4.0.3",
            chunk_id="chk_asvs_auth",
            citation_id="owasp-asvs-4.0.3:p28:auth",
            title="OWASP ASVS",
            text="Verify that user set passwords are at least 12 characters in length.",
            source="https://example.test/asvs.pdf",
            page=28,
            section="Authentication",
            kind="table",
            role="child",
        ),
    ]


def _span(item: CorpusV2Item, quote: str) -> EvidenceSpan:
    start = item.text.index(quote)
    return EvidenceSpan(
        document_id=item.document_id,
        chunk_id=item.chunk_id,
        citation_id=item.citation_id,
        page=item.page,
        section=item.section,
        quote=quote,
        start_char=start,
        end_char=start + len(quote),
    )


def _qa(**overrides: object) -> QAExampleV2:
    item = _corpus()[0]
    payload: dict[str, object] = {
        "id": "qa_v2_001",
        "question": "SSDF 对软件开发安全需求提出了什么要求？",
        "answer": "组织应定义软件开发的安全需求。",
        "answerable": True,
        "category": "single_fact",
        "difficulty": "easy",
        "source_document_ids": [item.document_id],
        "expected_chunk_ids": [item.chunk_id],
        "expected_citation_ids": [item.citation_id],
        "evidence_spans": [_span(item, "define security requirements")],
        "notes": "人工复核：问题和答案均由证据直接支持。",
        "review_status": "reviewed",
    }
    payload.update(overrides)
    return QAExampleV2.model_validate(payload)


def test_validator_accepts_exact_evidence_offsets_and_reports_coverage() -> None:
    report = validate_qa_v2(
        [_qa()],
        _corpus(),
        policy=ValidationPolicy(
            minimum_total=1,
            category_minimums={"single_fact": 1},
            minimum_source_coverage=1,
        ),
    )

    assert report.is_valid
    assert report.source_coverage_count == 1
    assert report.category_counts == {"single_fact": 1}


def test_validator_rejects_bad_offsets_and_citation_mismatch() -> None:
    item = _corpus()[0]
    bad_span = _span(item, "define security requirements").model_copy(
        update={"start_char": 0}
    )
    example = _qa(
        expected_citation_ids=["invented:p1:citation"],
        evidence_spans=[bad_span],
    )

    report = validate_qa_v2(
        [example],
        _corpus(),
        policy=ValidationPolicy(minimum_total=1, minimum_source_coverage=1),
    )

    assert not report.is_valid
    assert {issue.code for issue in report.issues} >= {
        "citation_mismatch",
        "evidence_offset_mismatch",
    }


def test_unanswerable_question_must_not_have_evidence_or_expected_citations() -> None:
    item = _corpus()[0]
    example = _qa(
        id="qa_v2_unanswerable_001",
        question="这些文档规定的火星基地氧气配额是多少？",
        answer="当前语料没有相关证据。",
        answerable=False,
        category="unanswerable",
        difficulty="easy",
        source_document_ids=[],
        expected_chunk_ids=[item.chunk_id],
        expected_citation_ids=[item.citation_id],
        evidence_spans=[_span(item, "security requirements")],
        notes="语料范围外问题。",
    )

    report = validate_qa_v2(
        [example],
        _corpus(),
        policy=ValidationPolicy(minimum_total=1, minimum_source_coverage=0),
    )

    assert not report.is_valid
    assert "unanswerable_has_evidence" in {issue.code for issue in report.issues}


def test_multi_document_requires_two_distinct_sources() -> None:
    example = _qa(category="multi_document", difficulty="hard")
    report = validate_qa_v2(
        [example],
        _corpus(),
        policy=ValidationPolicy(minimum_total=1, minimum_source_coverage=1),
    )

    assert "multi_document_source_count" in {
        issue.code for issue in report.issues
    }


def test_validator_detects_category_shortfall_and_near_duplicate_questions() -> None:
    first = _qa(id="qa_v2_001")
    second = _qa(
        id="qa_v2_002",
        question="请问 SSDF 对软件开发安全需求提出了什么要求？",
    )
    report = validate_qa_v2(
        [first, second],
        _corpus(),
        policy=ValidationPolicy(
            minimum_total=2,
            category_minimums={"single_fact": 2, "unanswerable": 1},
            minimum_source_coverage=1,
            near_duplicate_threshold=0.75,
        ),
    )

    codes = {issue.code for issue in report.issues}
    assert "category_shortfall" in codes
    assert "near_duplicate_question" in codes
    assert report.maximum_question_similarity >= 0.75


def test_committed_corpus_v2_has_stable_bounded_references() -> None:
    repository_root = Path(__file__).resolve().parents[4]
    corpus = load_corpus_v2(
        repository_root / "benchmarks/datasets/corpus_v2.jsonl"
    )
    chunk_ids = {item.chunk_id for item in corpus}

    assert 3000 <= len(corpus) <= 10000
    assert len({item.document_id for item in corpus}) == 24
    assert len(chunk_ids) == len(corpus)
    assert len({item.citation_id for item in corpus}) == len(corpus)
    assert max(len(item.text) for item in corpus) <= 800
    assert all(
        item.citation_id.startswith(f"{item.document_id}:p{item.page}:")
        for item in corpus
    )
    assert all(
        item.parent_id is None or item.parent_id in chunk_ids for item in corpus
    )


def test_authoring_plan_meets_quotas_and_excludes_failed_ocr() -> None:
    repository_root = Path(__file__).resolve().parents[4]
    namespace = runpy.run_path(
        str(repository_root / "scripts/author_chatpro_qa_v2.py")
    )
    corpus = load_corpus_v2(
        repository_root / "benchmarks/datasets/corpus_v2.jsonl"
    )
    slots = namespace["build_slots"](corpus)
    counts = Counter(slot.category for slot in slots)

    assert counts == {
        "single_fact": 40,
        "table_numeric_condition": 25,
        "cross_section": 25,
        "multi_document": 20,
        "paraphrase": 20,
    }
    assert len({item.document_id for slot in slots for item in slot.evidence}) == 23
    assert all(
        item.document_id != "commons-apae-thanks"
        for slot in slots
        for item in slot.evidence
    )
    resolve_quote = namespace["_resolve_quote"]
    quote, start, method = resolve_quote(
        "First line.\nSecond security requirement line.",
        "Second security  requirement line.",
    )
    assert quote == "Second security requirement line."
    assert start == 12
    assert method in {"whitespace", "fuzzy_sentence"}


def test_formal_qa_v2_dataset_passes_default_policy() -> None:
    repository_root = Path(__file__).resolve().parents[4]
    corpus = load_corpus_v2(
        repository_root / "benchmarks/datasets/corpus_v2.jsonl"
    )
    examples = load_qa_v2(repository_root / "benchmarks/datasets/qa_v2.jsonl")
    report = validate_qa_v2(examples, corpus)

    assert report.is_valid
    assert len(examples) == 150
    assert all(example.review_status == "reviewed" for example in examples)
