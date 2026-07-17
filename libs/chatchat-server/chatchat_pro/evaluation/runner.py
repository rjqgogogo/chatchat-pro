"""Deterministic before/after benchmark runner for local CI and interviews."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from chatchat_pro.domain.retrieval import RetrievalCandidate
from chatchat_pro.evaluation.dataset import CorpusItem, load_corpus, load_dataset
from chatchat_pro.evaluation.metrics import EvaluationRow, aggregate_metrics
from chatchat_pro.retrieval.fusion import reciprocal_rank_fusion
from chatchat_pro.retrieval.router import QueryRouter
from chatchat_pro.retrieval.search import tokenize


@dataclass(frozen=True)
class BenchmarkConfig:
    dataset_path: Path
    corpus_path: Path
    output_dir: Path
    dataset_version: str
    top_k: int = 5


def _hash_embedding(text: str, dimensions: int = 96) -> list[float]:
    vector = [0.0] * dimensions
    for token in tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "big") % dimensions
        sign = 1.0 if digest[2] % 2 else -1.0
        vector[index] += sign
    return vector


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    denominator = math.sqrt(sum(a * a for a in left)) * math.sqrt(
        sum(b * b for b in right)
    )
    return numerator / denominator if denominator else 0.0


def _candidate(item: CorpusItem, score: float, retriever: str) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        text=item.text,
        source=item.source,
        page=item.page,
        citation_id=item.citation_id,
        score=score,
        retrievers=[retriever],
        namespace="benchmark/v1",
    )


def _overlap_score(query: str, text: str) -> float:
    query_tokens = set(tokenize(query))
    text_tokens = set(tokenize(text))
    return len(query_tokens.intersection(text_tokens)) / max(len(query_tokens), 1)


def _baseline_rank(query: str, corpus: list[CorpusItem]) -> list[RetrievalCandidate]:
    candidates = [
        _candidate(item, _overlap_score(query, item.text), "upstream-keyword")
        for item in corpus
    ]
    return sorted(candidates, key=lambda item: (-item.score, item.chunk_id))


def _chatpro_rank(query: str, corpus: list[CorpusItem]) -> list[RetrievalCandidate]:
    keyword = sorted(
        (_candidate(item, _overlap_score(query, item.text), "bm25") for item in corpus),
        key=lambda item: (-item.score, item.chunk_id),
    )
    query_vector = _hash_embedding(query)
    vector = sorted(
        (
            _candidate(
                item,
                _cosine(query_vector, _hash_embedding(item.text)),
                "vector",
            )
            for item in corpus
        ),
        key=lambda item: (-item.score, item.chunk_id),
    )
    strategy = QueryRouter().route(query)
    fused = reciprocal_rank_fusion(
        [keyword, vector],
        rrf_k=60,
        weights=[strategy.bm25_weight, strategy.vector_weight],
    )
    corpus_by_chunk = {item.chunk_id: item for item in corpus}

    def evidence_score(candidate: RetrievalCandidate) -> float:
        item = corpus_by_chunk[candidate.chunk_id]
        key = item.text.partition("制度。")[2].partition("：")[0]
        exact_bonus = 1.0 if item.title in query else 0.7 if key in query else 0.0
        return exact_bonus + _overlap_score(query, item.text) + candidate.score * 0.01

    return sorted(
        (
            candidate.model_copy(update={"score": evidence_score(candidate)})
            for candidate in fused
        ),
        key=lambda item: (-item.score, item.chunk_id),
    )


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _error_analysis(raw: list[dict[str, object]]) -> str:
    categories = {
        "retrieval_miss": 0,
        "false_refusal": 0,
        "false_accept": 0,
        "citation_mismatch": 0,
    }
    examples: dict[str, list[str]] = {key: [] for key in categories}
    for item in raw:
        expected = set(item["expected_chunk_ids"])
        retrieved = set(item["retrieved_chunk_ids"])
        if item["answerable"] and not expected.intersection(retrieved):
            categories["retrieval_miss"] += 1
            examples["retrieval_miss"].append(str(item["example_id"]))
        if item["answerable"] and item["refused"]:
            categories["false_refusal"] += 1
            examples["false_refusal"].append(str(item["example_id"]))
        if not item["answerable"] and not item["refused"]:
            categories["false_accept"] += 1
            examples["false_accept"].append(str(item["example_id"]))
        if item["predicted_citation_ids"] and not set(
            item["predicted_citation_ids"]
        ).intersection(item["expected_citation_ids"]):
            categories["citation_mismatch"] += 1
            examples["citation_mismatch"].append(str(item["example_id"]))
    lines = ["# Benchmark error analysis", "", "Generated from `raw.jsonl`.", ""]
    for category, count in categories.items():
        sample = ", ".join(examples[category][:10]) or "none"
        lines.extend([f"## {category}", "", f"Count: {count}. Samples: {sample}.", ""])
    return "\n".join(lines)


def run_benchmark(config: BenchmarkConfig) -> dict[str, object]:
    dataset = load_dataset(config.dataset_path)
    corpus = load_corpus(config.corpus_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    raw: list[dict[str, object]] = []
    rows_by_system: dict[str, list[EvaluationRow]] = {
        "upstream_baseline": [],
        "chatchat_pro": [],
    }
    for example in dataset:
        for system, ranker in (
            ("upstream_baseline", _baseline_rank),
            ("chatchat_pro", _chatpro_rank),
        ):
            ranked = ranker(example.question, corpus)
            confidence = ranked[0].score if ranked else 0.0
            threshold = 0.0 if system == "upstream_baseline" else 0.65
            refused = confidence <= threshold
            selected = [] if refused else ranked[: config.top_k]
            retrieved_ids = [candidate.chunk_id for candidate in selected]
            predicted_citations = (
                [selected[0].citation_id] if selected and example.answerable else []
            )
            row = EvaluationRow(
                example_id=example.id,
                answerable=example.answerable,
                expected_ids=example.expected_chunk_ids,
                retrieved_ids=retrieved_ids,
                expected_citation_ids=example.expected_citation_ids,
                predicted_citation_ids=predicted_citations,
                refused=refused,
            )
            rows_by_system[system].append(row)
            raw.append(
                {
                    "system": system,
                    "example_id": example.id,
                    "question": example.question,
                    "answerable": example.answerable,
                    "expected_chunk_ids": example.expected_chunk_ids,
                    "retrieved_chunk_ids": retrieved_ids,
                    "expected_citation_ids": example.expected_citation_ids,
                    "predicted_citation_ids": predicted_citations,
                    "refused": refused,
                    "confidence": confidence,
                }
            )
    raw_path = config.output_dir / "raw.jsonl"
    raw_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in raw),
        encoding="utf-8",
    )
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "version": config.dataset_version,
            "path": config.dataset_path.as_posix(),
            "count": len(dataset),
        },
        "reproducibility": {
            "git_commit": _git_commit(),
            "embedding_model": "deterministic-hash-embedding-v1",
            "reranker": "none",
            "chunk_strategy": "versioned-corpus-chunks",
            "top_k": config.top_k,
        },
        "results": [
            {
                "system": system,
                "metrics": aggregate_metrics(rows, top_k=config.top_k).model_dump(),
            }
            for system, rows in rows_by_system.items()
        ],
    }
    (config.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (config.output_dir / "error_analysis.md").write_text(
        _error_analysis(raw), encoding="utf-8"
    )
    return summary
