from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

from chatchat_pro.evaluation.benchmark_v2 import (
    BenchmarkV2Config,
    run_benchmark_v2,
)
from chatchat_pro.evaluation.dataset_v2 import CorpusV2Item, EvidenceSpan, QAExampleV2


class FakeEmbedder:
    model_id = "fake-embedding-v2"
    device = "cpu"

    async def embed(self, texts: list[str], model: str = "") -> list[list[float]]:
        del model
        return [[1.0, 0.0] if "password" in text else [0.0, 1.0] for text in texts]


class FakeReranker:
    model_id = "fake-reranker-v2"
    device = "cpu"

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        return [1.0 if "password" in passage else 0.0 for passage in passages]


def _fixtures(tmp_path: Path) -> tuple[Path, Path]:
    first = CorpusV2Item(
        document_id="doc-a",
        chunk_id="chunk-a",
        citation_id="doc-a:p1:chunk-a",
        title="Password",
        text="Password reset code is valid for ten minutes.",
        source="public/a.md",
        page=1,
        section="Security",
        kind="paragraph",
        role="child",
    )
    second = CorpusV2Item(
        document_id="doc-b",
        chunk_id="chunk-b",
        citation_id="doc-b:p1:chunk-b",
        title="Vector",
        text="FAISS provides vector similarity search.",
        source="public/b.md",
        page=1,
        section="Search",
        kind="paragraph",
        role="child",
    )
    answerable = QAExampleV2(
        id="qa_v2_001",
        question="What is the password reset validity period?",
        answer="Ten minutes.",
        answerable=True,
        category="single_fact",
        difficulty="easy",
        source_document_ids=[first.document_id],
        expected_chunk_ids=[first.chunk_id],
        expected_citation_ids=[first.citation_id],
        evidence_spans=[
            EvidenceSpan(
                document_id=first.document_id,
                chunk_id=first.chunk_id,
                citation_id=first.citation_id,
                page=1,
                section=first.section,
                quote="Password reset code is valid for ten minutes.",
                start_char=0,
                end_char=len(first.text),
            )
        ],
        notes="fixture",
        review_status="reviewed",
    )
    refused = QAExampleV2(
        id="qa_v2_002",
        question="What is the Mars oxygen allocation?",
        answer="No evidence.",
        answerable=False,
        category="unanswerable",
        difficulty="easy",
        source_document_ids=[],
        expected_chunk_ids=[],
        expected_citation_ids=[],
        evidence_spans=[],
        notes="fixture",
        review_status="reviewed",
    )
    corpus_path = tmp_path / "corpus.jsonl"
    qa_path = tmp_path / "qa.jsonl"
    corpus_path.write_text(
        first.model_dump_json() + "\n" + second.model_dump_json() + "\n",
        encoding="utf-8",
    )
    qa_path.write_text(
        answerable.model_dump_json() + "\n" + refused.model_dump_json() + "\n",
        encoding="utf-8",
    )
    return corpus_path, qa_path


def test_four_way_benchmark_writes_raw_summary_and_real_model_metadata(
    tmp_path: Path,
) -> None:
    corpus_path, qa_path = _fixtures(tmp_path)
    output = tmp_path / "run"
    config = BenchmarkV2Config(
        corpus_path=corpus_path,
        dataset_path=qa_path,
        output_dir=output,
        dataset_version="qa_v2-fixture",
        top_k=1,
        candidate_limit=2,
        embedding_batch_size=2,
    )
    summary = asyncio.run(run_benchmark_v2(config, FakeEmbedder(), FakeReranker()))

    assert set(summary["systems"]) == {
        "bm25_only",
        "vector_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
    }
    assert summary["models"]["embedding"] == "fake-embedding-v2"
    assert summary["models"]["reranker"] == "fake-reranker-v2"
    assert summary["dataset"]["count"] == 2
    assert (output / "raw.jsonl").is_file()
    assert (output / "summary.json").is_file()
    assert (output / "error_analysis.md").is_file()
    rows = [
        json.loads(line) for line in (output / "raw.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 8
    assert {row["system"] for row in rows} == set(summary["systems"])
    assert all("retrieval_latency_ms" in row for row in rows)
    assert summary["systems"]["bm25_only"]["refusal_accuracy"] == 0.0
    assert summary["systems"]["bm25_only"]["decision_accuracy"] == 0.5
    assert summary["systems"]["bm25_only"]["false_accept_rate"] == 1.0

    cached_output = tmp_path / "cached-run"
    cached = asyncio.run(
        run_benchmark_v2(
            replace(config, output_dir=cached_output),
            FakeEmbedder(),
            FakeReranker(),
        )
    )
    assert cached["performance"]["embedding_cache"] == "hit"
    assert cached["performance"]["embedding_calls"] == 1
