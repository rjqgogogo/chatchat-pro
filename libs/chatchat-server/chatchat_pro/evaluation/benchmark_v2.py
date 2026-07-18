"""Four-way retrieval benchmark over the real corpus_v2 and qa_v2 datasets."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

import numpy as np

from chatchat_pro.evaluation.dataset_v2 import (
    CorpusV2Item,
    load_corpus_v2,
    load_qa_v2,
)
from chatchat_pro.retrieval.search import tokenize

SYSTEMS = ("bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank")


class BenchmarkEmbedder(Protocol):
    model_id: str
    device: str

    async def embed(self, texts: list[str], model: str = "") -> list[list[float]]: ...


class BenchmarkReranker(Protocol):
    model_id: str
    device: str

    async def rerank(self, query: str, passages: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class BenchmarkV2Config:
    corpus_path: Path
    dataset_path: Path
    output_dir: Path
    dataset_version: str
    top_k: int = 5
    candidate_limit: int = 30
    rrf_k: int = 60
    embedding_batch_size: int = 64
    embedding_model: str = ""
    reranker_model: str = ""
    embedding_cache_path: Path | None = None
    chunk_strategy: str = "structure-aware-800-overlap-100"
    parser_version: str = "corpus-v2-pymupdf-markdown-ocr"
    refusal_thresholds: tuple[tuple[str, float], ...] = (
        ("bm25_only", 0.0),
        ("vector_only", 0.30),
        ("hybrid_rrf", 0.01),
        ("hybrid_rrf_rerank", -10.0),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class _BM25:
    def __init__(self, corpus: list[CorpusV2Item]) -> None:
        self.corpus = corpus
        self.tokens = [tokenize(item.text) for item in corpus]
        self.lengths = np.asarray(
            [len(tokens) for tokens in self.tokens], dtype="float32"
        )
        self.average_length = float(self.lengths.mean()) if len(self.tokens) else 1.0
        self.document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            self.document_frequency.update(set(tokens))

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_terms = set(query_tokens)
        scores = np.zeros(len(self.corpus), dtype="float32")
        for index, tokens in enumerate(self.tokens):
            frequencies = Counter(tokens)
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                document_frequency = self.document_frequency[term]
                inverse_frequency = math.log(
                    1.0
                    + (len(self.tokens) - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + 1.5 * (
                    1.0 - 0.75 + 0.75 * self.lengths[index] / self.average_length
                )
                scores[index] += inverse_frequency * frequency * 2.5 / denominator
        positions = np.argsort(-scores, kind="stable")[:limit]
        return [(int(position), float(scores[position])) for position in positions]


def _rrf(
    ranked_lists: list[list[tuple[int, float]]],
    *,
    rrf_k: int,
    limit: int,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (position, _score) in enumerate(ranked, start=1):
            scores[position] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype="float64"), percentile))


def _ndcg(retrieved: list[int], expected: set[int], top_k: int) -> float:
    if not expected:
        return 0.0
    score = sum(
        1.0 / math.log2(rank + 1)
        for rank, position in enumerate(retrieved[:top_k], start=1)
        if position in expected
    )
    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(len(expected), top_k) + 1)
    )
    return score / ideal if ideal else 0.0


def _load_embedding_cache(
    path: Path,
    *,
    corpus_hash: str,
    model_id: str,
    chunk_ids: list[str],
) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        payload = np.load(path, allow_pickle=False)
        if (
            str(payload["corpus_sha256"]) != corpus_hash
            or str(payload["model_id"]) != model_id
            or list(payload["chunk_ids"].astype(str)) != chunk_ids
        ):
            return None
        vectors = np.asarray(payload["vectors"], dtype="float32")
        return vectors if vectors.shape[0] == len(chunk_ids) else None
    except (OSError, KeyError, ValueError):
        return None


def _save_embedding_cache(
    path: Path,
    *,
    corpus_hash: str,
    model_id: str,
    chunk_ids: list[str],
    vectors: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    np.savez_compressed(
        temporary,
        corpus_sha256=corpus_hash,
        model_id=model_id,
        chunk_ids=np.asarray(chunk_ids),
        vectors=vectors,
    )
    generated = temporary.with_suffix(temporary.suffix + ".npz")
    generated.replace(path)


async def _embed_all(
    embedder: BenchmarkEmbedder,
    texts: list[str],
    *,
    batch_size: int,
    model: str,
) -> tuple[np.ndarray, int]:
    vectors: list[list[float]] = []
    calls = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors.extend(await embedder.embed(batch, model))
        calls += 1
    if len(vectors) != len(texts):
        raise ValueError("Embedding adapter returned an unexpected row count")
    matrix = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    return matrix, calls


def _metrics(rows: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    hits: list[float] = []
    recalls: list[float] = []
    mrr: list[float] = []
    ndcg: list[float] = []
    citation_precision: list[float] = []
    citation_recall: list[float] = []
    for row in answerable:
        expected = set(row["expected_chunk_ids"])
        retrieved = row["retrieved_chunk_ids"][:top_k]
        overlap = expected.intersection(retrieved)
        hits.append(float(bool(overlap)))
        recalls.append(len(overlap) / len(expected) if expected else 0.0)
        first = next(
            (rank for rank, item in enumerate(retrieved, start=1) if item in expected),
            None,
        )
        mrr.append(1.0 / first if first else 0.0)
        ndcg.append(
            _ndcg(row["retrieved_positions"], set(row["expected_positions"]), top_k)
        )
        predicted = set(row["predicted_citation_ids"])
        expected_citations = set(row["expected_citation_ids"])
        citation_precision.append(
            len(predicted & expected_citations) / len(predicted) if predicted else 0.0
        )
        citation_recall.append(
            len(predicted & expected_citations) / len(expected_citations)
            if expected_citations
            else 0.0
        )
    unanswerable = [row for row in rows if not row["answerable"]]
    false_accept = sum(
        1 for row in rows if not row["answerable"] and not row["refused"]
    )
    false_refusal = sum(1 for row in rows if row["answerable"] and row["refused"])
    return {
        "count": len(rows),
        "answerable_count": len(answerable),
        "hit_at_1": _hit_at(answerable, 1),
        "hit_at_3": _hit_at(answerable, 3),
        "hit_at_5": _hit_at(answerable, 5),
        "recall_at_5": mean(recalls) if recalls else 0.0,
        "mrr": mean(mrr) if mrr else 0.0,
        "ndcg_at_5": mean(ndcg) if ndcg else 0.0,
        "citation_precision": mean(citation_precision) if citation_precision else 0.0,
        "citation_recall": mean(citation_recall) if citation_recall else 0.0,
        "unanswerable_count": len(unanswerable),
        "refusal_accuracy": sum(row["refused"] for row in unanswerable)
        / max(len(unanswerable), 1),
        "decision_accuracy": (
            sum(not row["refused"] for row in answerable)
            + sum(row["refused"] for row in unanswerable)
        )
        / max(len(rows), 1),
        "false_accept": false_accept,
        "false_accept_rate": false_accept / max(len(unanswerable), 1),
        "false_refusal": false_refusal,
        "false_refusal_rate": false_refusal / max(len(answerable), 1),
        "retrieval_latency_p50_ms": _percentile(
            [float(row["retrieval_latency_ms"]) for row in rows], 50
        ),
        "retrieval_latency_p95_ms": _percentile(
            [float(row["retrieval_latency_ms"]) for row in rows], 95
        ),
        "rerank_latency_p50_ms": _percentile(
            [float(row["rerank_latency_ms"]) for row in rows], 50
        ),
        "rerank_latency_p95_ms": _percentile(
            [float(row["rerank_latency_ms"]) for row in rows], 95
        ),
        "by_category": _category_metrics(rows, top_k),
}


def _hit_at(rows: list[dict[str, Any]], k: int) -> float:
    if not rows:
        return 0.0
    hits = sum(
        float(
            bool(
                set(row["retrieved_chunk_ids"][:k])
                & set(row["expected_chunk_ids"])
            )
        )
        for row in rows
    )
    return hits / len(rows)


def _category_metrics(rows: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    output: dict[str, Any] = {}
    for category, items in sorted(groups.items()):
        output[category] = {
            "count": len(items),
            "hit_at_k": sum(
                float(
                    bool(
                        set(item["retrieved_chunk_ids"][:top_k])
                        & set(item["expected_chunk_ids"])
                    )
                )
                for item in items
                if item["answerable"]
            )
            / max(sum(item["answerable"] for item in items), 1),
            "refusal_accuracy": sum(
                item["refused"] for item in items if not item["answerable"]
            )
            / max(sum(not item["answerable"] for item in items), 1),
            "decision_accuracy": sum(
                item["refused"] if not item["answerable"] else not item["refused"]
                for item in items
            )
            / len(items),
        }
    return output


def _error_analysis(rows_by_system: dict[str, list[dict[str, Any]]]) -> str:
    categories = (
        "retrieval_miss",
        "wrong_rank",
        "citation_mismatch",
        "false_accept",
        "false_refusal",
        "ocr_parser_failure",
        "multi_hop_failure",
    )
    lines = ["# qa_v2 four-way benchmark error analysis", ""]
    for system, rows in rows_by_system.items():
        lines.extend([f"## {system}", ""])
        counts = {category: 0 for category in categories}
        samples: dict[str, list[str]] = {category: [] for category in categories}
        for row in rows:
            expected = set(row["expected_chunk_ids"])
            retrieved = set(row["retrieved_chunk_ids"])
            if row["answerable"] and not expected & retrieved:
                category = (
                    "multi_hop_failure"
                    if row["category"] in {"cross_section", "multi_document"}
                    else "retrieval_miss"
                )
                counts[category] += 1
                samples[category].append(row["example_id"])
            elif row["answerable"] and row["retrieved_chunk_ids"]:
                overlap = expected.intersection(row["retrieved_chunk_ids"])
                if overlap and list(row["retrieved_chunk_ids"]).index(
                    next(iter(overlap))
                ) >= 3:
                    counts["wrong_rank"] += 1
                    samples["wrong_rank"].append(row["example_id"])
            if row["answerable"] and row["predicted_citation_ids"]:
                if not set(row["predicted_citation_ids"]) & set(
                    row["expected_citation_ids"]
                ):
                    counts["citation_mismatch"] += 1
                    samples["citation_mismatch"].append(row["example_id"])
            if not row["answerable"] and not row["refused"]:
                counts["false_accept"] += 1
                samples["false_accept"].append(row["example_id"])
            if row["answerable"] and row["refused"]:
                counts["false_refusal"] += 1
                samples["false_refusal"].append(row["example_id"])
        for category in categories:
            sample = ", ".join(samples[category][:5]) or "none"
            lines.extend([f"- `{category}`: {counts[category]} (samples: {sample})"])
        lines.append("")
    return "\n".join(lines)


async def run_benchmark_v2(
    config: BenchmarkV2Config,
    embedder: BenchmarkEmbedder,
    reranker: BenchmarkReranker,
) -> dict[str, Any]:
    if config.top_k <= 0 or config.candidate_limit < config.top_k:
        raise ValueError("candidate_limit must be at least top_k")
    corpus = load_corpus_v2(config.corpus_path)
    dataset = load_qa_v2(config.dataset_path)
    corpus_hash = _sha256(config.corpus_path)
    dataset_hash = _sha256(config.dataset_path)
    chunk_ids = [item.chunk_id for item in corpus]
    cache_path = config.embedding_cache_path or (
        config.output_dir.parent / "chatpro_benchmark_v2_embeddings.npz"
    )
    embedding_model = config.embedding_model or embedder.model_id
    cache_hit = _load_embedding_cache(
        cache_path,
        corpus_hash=corpus_hash,
        model_id=embedding_model,
        chunk_ids=chunk_ids,
    )
    embedding_calls = 0
    index_started = time.perf_counter()
    if cache_hit is None:
        matrix, embedding_calls = await _embed_all(
            embedder,
            [item.text for item in corpus],
            batch_size=config.embedding_batch_size,
            model=embedding_model,
        )
        _save_embedding_cache(
            cache_path,
            corpus_hash=corpus_hash,
            model_id=embedding_model,
            chunk_ids=chunk_ids,
            vectors=matrix,
        )
        cache_status = "miss"
    else:
        matrix = cache_hit
        cache_status = "hit"
    query_vectors, query_embedding_calls = await _embed_all(
        embedder,
        [item.question for item in dataset],
        batch_size=config.embedding_batch_size,
        model=embedding_model,
    )
    embedding_calls += query_embedding_calls
    bm25 = _BM25(corpus)
    index_time_ms = (time.perf_counter() - index_started) * 1000
    thresholds = dict(config.refusal_thresholds)
    rows_by_system: dict[str, list[dict[str, Any]]] = {system: [] for system in SYSTEMS}
    rerank_calls = 0
    rerank_latencies: list[float] = []
    for query_index, example in enumerate(dataset):
        bm25_rank = bm25.search(example.question, config.candidate_limit)
        vector_scores = matrix @ query_vectors[query_index]
        vector_positions = np.argsort(-vector_scores, kind="stable")[
            : config.candidate_limit
        ]
        vector_rank = [
            (int(position), float(vector_scores[position]))
            for position in vector_positions
        ]
        fused_rank = _rrf(
            [bm25_rank, vector_rank],
            rrf_k=config.rrf_k,
            limit=config.candidate_limit,
        )
        for system in SYSTEMS:
            started = time.perf_counter()
            rerank_latency = 0.0
            if system == "bm25_only":
                ranked = bm25_rank
            elif system == "vector_only":
                ranked = vector_rank
            else:
                ranked = fused_rank
            if system == "hybrid_rrf_rerank" and ranked:
                rerank_started = time.perf_counter()
                scores = await reranker.rerank(
                    example.question,
                    [corpus[position].text for position, _score in ranked],
                )
                rerank_calls += 1
                rerank_latency = (time.perf_counter() - rerank_started) * 1000
                rerank_latencies.append(rerank_latency)
                if len(scores) != len(ranked):
                    raise ValueError("Reranker score count differs from candidates")
                ranked = sorted(
                    [
                        (position, float(score))
                        for (position, _old_score), score in zip(
                            ranked, scores, strict=True
                        )
                    ],
                    key=lambda item: (-item[1], item[0]),
                )
            score = ranked[0][1] if ranked else float("-inf")
            refused = score < thresholds[system]
            selected = [] if refused else ranked[: config.top_k]
            retrieved_positions = [position for position, _score in selected]
            retrieved_ids = [
                corpus[position].chunk_id for position in retrieved_positions
            ]
            predicted_citations = [
                corpus[position].citation_id for position in retrieved_positions
            ]
            rows_by_system[system].append(
                {
                    "system": system,
                    "example_id": example.id,
                    "question": example.question,
                    "category": example.category,
                    "answerable": example.answerable,
                    "expected_chunk_ids": example.expected_chunk_ids,
                    "expected_citation_ids": example.expected_citation_ids,
                    "expected_positions": [
                        index
                        for index, item in enumerate(corpus)
                        if item.chunk_id in example.expected_chunk_ids
                    ],
                    "retrieved_chunk_ids": retrieved_ids,
                    "retrieved_citation_ids": predicted_citations,
                    "predicted_citation_ids": predicted_citations,
                    "retrieved_positions": retrieved_positions,
                    "scores": [score for _position, score in selected],
                    "refused": refused,
                    "retrieval_latency_ms": (time.perf_counter() - started) * 1000,
                    "rerank_latency_ms": rerank_latency,
                }
            )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = [row for system in SYSTEMS for row in rows_by_system[system]]
    (config.output_dir / "raw.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in raw_rows),
        encoding="utf-8",
    )
    system_metrics = {
        system: _metrics(rows_by_system[system], config.top_k) for system in SYSTEMS
    }
    summary: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "version": config.dataset_version,
            "count": len(dataset),
            "path": config.dataset_path.as_posix(),
            "sha256": dataset_hash,
        },
        "corpus": {
            "count": len(corpus),
            "path": config.corpus_path.as_posix(),
            "sha256": corpus_hash,
        },
        "git_commit": _git_commit(),
        "models": {
            "embedding": embedding_model,
            "embedding_device": embedder.device,
            "reranker": reranker.model_id,
            "reranker_device": reranker.device,
        },
        "configuration": {
            "systems": list(SYSTEMS),
            "top_k": config.top_k,
            "candidate_limit": config.candidate_limit,
            "rrf_k": config.rrf_k,
            "chunk_strategy": config.chunk_strategy,
            "parser_version": config.parser_version,
            "refusal_thresholds": thresholds,
        },
        "performance": {
            "index_time_ms": index_time_ms,
            "embedding_calls": embedding_calls,
            "embedding_cache": cache_status,
            "embedding_cache_hit_rate": 1.0 if cache_hit is not None else 0.0,
            "rerank_calls": rerank_calls,
            "rerank_latency_p50_ms": _percentile(rerank_latencies, 50),
            "rerank_latency_p95_ms": _percentile(rerank_latencies, 95),
        },
        "systems": system_metrics,
    }
    (config.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (config.output_dir / "error_analysis.md").write_text(
        _error_analysis(rows_by_system), encoding="utf-8"
    )
    comparison_lines = [
        "# qa_v2 four-way comparison",
        "",
        "| System | Hit@5 | Recall@5 | MRR | nDCG@5 | Citation P | Refusal Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system in SYSTEMS:
        metrics = system_metrics[system]
        comparison_lines.append(
            f"| {system} | {metrics['hit_at_5']:.4f} | "
            f"{metrics['recall_at_5']:.4f} | {metrics['mrr']:.4f} | "
            f"{metrics['ndcg_at_5']:.4f} | {metrics['citation_precision']:.4f} | "
            f"{metrics['refusal_accuracy']:.4f} |"
        )
    (config.output_dir / "comparison.md").write_text(
        "\n".join(comparison_lines) + "\n", encoding="utf-8"
    )
    return summary
