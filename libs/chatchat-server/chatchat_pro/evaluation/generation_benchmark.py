"""Reproducible streaming generation evaluation for a reviewed QA subset."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chatchat_pro.domain.retrieval import (
    Citation,
    QueryStrategy,
    QueryType,
    RetrievalContext,
    RetrievalResult,
    RetrievalScope,
)
from chatchat_pro.evaluation.dataset_v2 import CorpusV2Item, QAExampleV2
from chatchat_pro.generation.service import EvidenceBoundGenerator


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_subset(
    examples: list[QAExampleV2], per_category: int = 3
) -> list[QAExampleV2]:
    selected: list[QAExampleV2] = []
    categories = sorted({example.category for example in examples})
    for category in categories:
        selected.extend(
            [example for example in examples if example.category == category][
                :per_category
            ]
        )
    return selected


def _retrieval(
    example: QAExampleV2, corpus: dict[str, CorpusV2Item]
) -> RetrievalResult:
    contexts = [
        RetrievalContext(
            text=corpus[span.chunk_id].text,
            score=1.0,
            namespace="eval/qa_v2",
            citation=Citation(
                citation_id=span.citation_id,
                document_id=span.document_id,
                chunk_id=span.chunk_id,
                source=corpus[span.chunk_id].source,
                page=span.page,
            ),
        )
        for span in example.evidence_spans
        if span.chunk_id in corpus
    ]
    return RetrievalResult(
        query=example.question,
        strategy=QueryStrategy(
            query_type=QueryType.FACTUAL,
            bm25_weight=0.5,
            vector_weight=0.5,
        ),
        expanded_queries=[],
        contexts=contexts,
    )


class _StaticRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result

    async def retrieve(
        self, query: str, scope: RetrievalScope, *, top_k: int = 5
    ) -> RetrievalResult:
        del query, scope, top_k
        return self.result


async def evaluate_generation(
    examples: list[QAExampleV2],
    corpus: list[CorpusV2Item],
    model: Any,
    *,
    output_dir: Path,
    model_id: str,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    by_chunk = {item.chunk_id: item for item in corpus}
    rows: list[dict[str, Any]] = []
    for example in examples:
        retrieval = _retrieval(example, by_chunk)
        generator = EvidenceBoundGenerator(
            model,
            retriever=_StaticRetriever(retrieval),
        )
        started = time.perf_counter()
        events = [
            event
            async for event in generator.chat_stream(
                example.question,
                RetrievalScope(tenant_id="eval", knowledge_base_id="qa_v2"),
            )
        ]
        latency_ms = (time.perf_counter() - started) * 1000
        final = json.loads(events[-1]["data"])["answer"]
        text = str(final["text"])
        predicted = {citation["citation_id"] for citation in final["citations"]}
        expected = set(example.expected_citation_ids)
        reference_terms = set(example.answer.casefold().split())
        answer_terms = set(text.casefold().split())
        rows.append(
            {
                "example_id": example.id,
                "category": example.category,
                "answerable": example.answerable,
                "status": final["status"],
                "text": text,
                "predicted_citation_ids": sorted(predicted),
                "expected_citation_ids": sorted(expected),
                "citation_precision": (
                    len(predicted & expected) / len(predicted) if predicted else 0.0
                ),
                "citation_recall": (
                    len(predicted & expected) / len(expected) if expected else 1.0
                ),
                "answer_relevance": (
                    len(reference_terms & answer_terms) / len(reference_terms)
                    if reference_terms
                    else 0.0
                ),
                "token_count": len(text),
                "stream_event_count": len(events),
                "latency_ms": latency_ms,
                "refused": final["status"] == "insufficient_evidence",
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "raw.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    answerable = [row for row in rows if row["answerable"]]
    refusal_accuracy = sum(
        float((not row["answerable"]) == row["refused"]) for row in rows
    ) / max(len(rows), 1)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": {"id": model_id, "device": "remote-or-cpu"},
        "dataset": {
            "count": len(rows),
            "sha256": _sha256(dataset_path) if dataset_path else "fixture",
        },
        "metrics": {
            "count": len(rows),
            "answerable_count": len(answerable),
            "answer_rate": sum(row["status"] == "answered" for row in answerable)
            / max(len(answerable), 1),
            "refusal_accuracy": refusal_accuracy,
            "citation_precision": sum(row["citation_precision"] for row in answerable)
            / max(len(answerable), 1),
            "citation_recall": sum(row["citation_recall"] for row in answerable)
            / max(len(answerable), 1),
            "faithfulness": sum(
                row["citation_precision"] for row in answerable
            )
            / max(len(answerable), 1),
            "answer_relevance": sum(row["answer_relevance"] for row in answerable)
            / max(len(answerable), 1),
            "latency_p50_ms": sorted(row["latency_ms"] for row in rows)[len(rows) // 2]
            if rows
            else 0.0,
            "streaming_rows": sum(row["stream_event_count"] > 1 for row in rows),
        },
        "by_category": dict(
            Counter(row["category"] for row in rows)
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
