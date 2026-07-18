"""Strict corpus_v2 and manually reviewed qa_v2 schemas and validation."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QuestionCategory = Literal[
    "single_fact",
    "table_numeric_condition",
    "cross_section",
    "multi_document",
    "paraphrase",
    "unanswerable",
]


class CorpusV2Item(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: str
    chunk_id: str
    citation_id: str
    title: str
    text: str = Field(min_length=1)
    source: str
    page: int = Field(ge=1)
    section: str = ""
    kind: Literal["heading", "paragraph", "table", "image", "caption", "code"]
    role: Literal["parent", "child"]
    parent_id: str | None = None


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: str
    chunk_id: str
    citation_id: str
    page: int = Field(ge=1)
    section: str = ""
    quote: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)


class QAExampleV2(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^qa_v2_[a-z0-9_]+$")
    question: str = Field(min_length=6)
    answer: str = Field(min_length=2)
    answerable: bool
    category: QuestionCategory
    difficulty: Literal["easy", "medium", "hard"]
    source_document_ids: list[str]
    expected_chunk_ids: list[str]
    expected_citation_ids: list[str]
    evidence_spans: list[EvidenceSpan]
    notes: str = Field(min_length=4)
    review_status: Literal["reviewed"]


DEFAULT_CATEGORY_MINIMUMS = {
    "single_fact": 40,
    "table_numeric_condition": 25,
    "cross_section": 25,
    "multi_document": 20,
    "paraphrase": 20,
    "unanswerable": 20,
}


class ValidationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minimum_total: int = Field(default=150, ge=1, le=200)
    maximum_total: int = Field(default=200, ge=1)
    category_minimums: dict[str, int] = Field(
        default_factory=lambda: dict(DEFAULT_CATEGORY_MINIMUMS)
    )
    minimum_source_coverage: int = Field(default=20, ge=0)
    near_duplicate_threshold: float = Field(default=0.82, gt=0, le=1)


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    example_id: str | None = None
    message: str


class QAValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    category_counts: dict[str, int]
    source_coverage_count: int
    source_coverage_ids: list[str]
    maximum_question_similarity: float
    issues: list[ValidationIssue]

    @property
    def is_valid(self) -> bool:
        return not self.issues

    def raise_for_errors(self) -> None:
        if self.issues:
            summary = ", ".join(issue.code for issue in self.issues[:10])
            raise ValueError(f"qa_v2 validation failed: {summary}")


def _load_jsonl(path: Path, model: type[BaseModel]) -> list[BaseModel]:
    items: list[BaseModel] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                items.append(model.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return items


def load_corpus_v2(path: Path) -> list[CorpusV2Item]:
    return [
        CorpusV2Item.model_validate(item)
        for item in _load_jsonl(path, CorpusV2Item)
    ]


def load_qa_v2(path: Path) -> list[QAExampleV2]:
    return [QAExampleV2.model_validate(item) for item in _load_jsonl(path, QAExampleV2)]


def write_corpus_v2(path: Path, items: list[CorpusV2Item]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in items:
            stream.write(item.model_dump_json() + "\n")


def write_qa_v2(path: Path, items: list[QAExampleV2]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in items:
            stream.write(item.model_dump_json() + "\n")


def _question_features(question: str) -> set[str]:
    normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", question.casefold())
    if len(normalized) < 3:
        return {normalized}
    return {normalized[index : index + 3] for index in range(len(normalized) - 2)}


def _similarity(left: str, right: str) -> float:
    left_features = _question_features(left)
    right_features = _question_features(right)
    union = left_features | right_features
    return len(left_features & right_features) / len(union) if union else 1.0


def _issue(
    issues: list[ValidationIssue],
    code: str,
    message: str,
    example_id: str | None = None,
) -> None:
    issues.append(
        ValidationIssue(code=code, example_id=example_id, message=message)
    )


def validate_qa_v2(
    examples: list[QAExampleV2],
    corpus: list[CorpusV2Item],
    *,
    policy: ValidationPolicy | None = None,
) -> QAValidationReport:
    policy = policy or ValidationPolicy()
    issues: list[ValidationIssue] = []
    corpus_by_chunk = {item.chunk_id: item for item in corpus}
    corpus_citations = {item.citation_id for item in corpus}
    category_counts = Counter(example.category for example in examples)

    if len(examples) < policy.minimum_total or len(examples) > policy.maximum_total:
        _issue(
            issues,
            "total_count",
            (
                f"Expected {policy.minimum_total}-{policy.maximum_total}, "
                f"got {len(examples)}."
            ),
        )
    ids = [example.id for example in examples]
    if len(set(ids)) != len(ids):
        _issue(issues, "duplicate_id", "Question IDs must be unique.")

    covered_sources: set[str] = set()
    for example in examples:
        example_id = example.id
        if example.answerable:
            if example.category == "unanswerable":
                _issue(
                    issues,
                    "answerable_category_mismatch",
                    "Answerable questions cannot use the unanswerable category.",
                    example_id,
                )
            if not example.evidence_spans:
                _issue(
                    issues,
                    "answerable_without_evidence",
                    "Answerable questions require evidence spans.",
                    example_id,
                )
            covered_sources.update(example.source_document_ids)
        else:
            if example.category != "unanswerable":
                _issue(
                    issues,
                    "unanswerable_category_mismatch",
                    "Unanswerable questions must use the unanswerable category.",
                    example_id,
                )
            if any(
                (
                    example.source_document_ids,
                    example.expected_chunk_ids,
                    example.expected_citation_ids,
                    example.evidence_spans,
                )
            ):
                _issue(
                    issues,
                    "unanswerable_has_evidence",
                    "Unanswerable questions cannot carry expected evidence.",
                    example_id,
                )

        if example.category == "multi_document" and len(
            set(example.source_document_ids)
        ) < 2:
            _issue(
                issues,
                "multi_document_source_count",
                "Multi-document questions require at least two source documents.",
                example_id,
            )

        span_chunks = {span.chunk_id for span in example.evidence_spans}
        span_citations = {span.citation_id for span in example.evidence_spans}
        span_documents = {span.document_id for span in example.evidence_spans}
        if set(example.expected_chunk_ids) != span_chunks:
            _issue(
                issues,
                "chunk_mismatch",
                "Expected chunk IDs must exactly match evidence spans.",
                example_id,
            )
        if set(example.expected_citation_ids) != span_citations:
            _issue(
                issues,
                "citation_mismatch",
                "Expected citation IDs must exactly match evidence spans.",
                example_id,
            )
        if set(example.source_document_ids) != span_documents:
            _issue(
                issues,
                "document_mismatch",
                "Source document IDs must exactly match evidence spans.",
                example_id,
            )
        for citation in example.expected_citation_ids:
            if citation not in corpus_citations:
                _issue(
                    issues,
                    "citation_not_found",
                    f"Citation does not exist in corpus_v2: {citation}",
                    example_id,
                )
        for span in example.evidence_spans:
            item = corpus_by_chunk.get(span.chunk_id)
            if item is None:
                _issue(
                    issues,
                    "chunk_not_found",
                    f"Chunk does not exist in corpus_v2: {span.chunk_id}",
                    example_id,
                )
                continue
            if (
                item.document_id != span.document_id
                or item.citation_id != span.citation_id
                or item.page != span.page
            ):
                _issue(
                    issues,
                    "evidence_metadata_mismatch",
                    "Evidence document, page or citation differs from corpus_v2.",
                    example_id,
                )
            if (
                span.end_char > len(item.text)
                or span.start_char >= span.end_char
                or item.text[span.start_char : span.end_char] != span.quote
            ):
                _issue(
                    issues,
                    "evidence_offset_mismatch",
                    "Evidence quote does not match its exact chunk character offsets.",
                    example_id,
                )

    for category, minimum in policy.category_minimums.items():
        if category_counts[category] < minimum:
            _issue(
                issues,
                "category_shortfall",
                f"{category} requires {minimum}, got {category_counts[category]}.",
            )
    if len(covered_sources) < policy.minimum_source_coverage:
        _issue(
            issues,
            "source_coverage_shortfall",
            (
                f"Expected {policy.minimum_source_coverage} sources, "
                f"got {len(covered_sources)}."
            ),
        )

    maximum_similarity = 0.0
    for left_index, left in enumerate(examples):
        for right in examples[left_index + 1 :]:
            similarity = _similarity(left.question, right.question)
            maximum_similarity = max(maximum_similarity, similarity)
            if similarity >= policy.near_duplicate_threshold:
                _issue(
                    issues,
                    "near_duplicate_question",
                    f"{left.id} and {right.id} similarity is {similarity:.4f}.",
                )

    return QAValidationReport(
        total=len(examples),
        category_counts=dict(sorted(category_counts.items())),
        source_coverage_count=len(covered_sources),
        source_coverage_ids=sorted(covered_sources),
        maximum_question_similarity=maximum_similarity,
        issues=issues,
    )


def write_validation_report(path: Path, report: QAValidationReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
