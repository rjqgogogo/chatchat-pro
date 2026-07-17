"""Retrieval, citation and refusal metrics computed from per-example rows."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class EvaluationRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example_id: str
    answerable: bool
    expected_ids: list[str] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    expected_citation_ids: list[str] = Field(default_factory=list)
    predicted_citation_ids: list[str] = Field(default_factory=list)
    refused: bool = False


class MetricsSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    top_k: int
    hit_at_k: float
    recall_at_k: float
    mrr: float
    citation_precision: float
    refusal_accuracy: float


def aggregate_metrics(rows: list[EvaluationRow], *, top_k: int) -> MetricsSummary:
    if not rows:
        raise ValueError("At least one evaluation row is required.")
    hits: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    citation_precisions: list[float] = []
    refusal_correct: list[float] = []
    for row in rows:
        retrieved = row.retrieved_ids[:top_k]
        expected = set(row.expected_ids)
        if row.answerable:
            overlap = expected.intersection(retrieved)
            hits.append(float(bool(overlap)))
            recalls.append(len(overlap) / len(expected) if expected else 0.0)
            rank = next(
                (
                    index
                    for index, item in enumerate(retrieved, start=1)
                    if item in expected
                ),
                None,
            )
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            predicted = set(row.predicted_citation_ids)
            citation_precisions.append(
                len(predicted.intersection(row.expected_citation_ids)) / len(predicted)
                if predicted
                else 0.0
            )
            refusal_correct.append(float(not row.refused))
        else:
            hits.append(0.0)
            recalls.append(float(row.refused))
            reciprocal_ranks.append(float(row.refused))
            refusal_correct.append(float(row.refused))
    return MetricsSummary(
        count=len(rows),
        top_k=top_k,
        hit_at_k=sum(hits) / len(hits),
        recall_at_k=sum(recalls) / len(recalls),
        mrr=sum(reciprocal_ranks) / len(reciprocal_ranks),
        citation_precision=(
            sum(citation_precisions) / len(citation_precisions)
            if citation_precisions
            else 1.0
        ),
        refusal_accuracy=sum(refusal_correct) / len(refusal_correct),
    )
