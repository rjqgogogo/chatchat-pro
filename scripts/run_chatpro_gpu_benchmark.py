"""Run the reproducible M8.1 GPU retrieval ablation on qa_v2."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.config.settings import get_settings  # noqa: E402
from chatchat_pro.evaluation.benchmark_v2 import _BM25  # noqa: E402
from chatchat_pro.evaluation.dataset_v2 import load_corpus_v2  # noqa: E402
from chatchat_pro.evaluation.gpu_metrics import (  # noqa: E402
    paired_bootstrap,
    summarize_retrieval,
)
from chatchat_pro.models.gpu import (  # noqa: E402
    GPUCrossEncoderReranker,
    GPULLMReranker,
    GPUModelSpec,
    GPUSentenceTransformerEmbedding,
)
from chatchat_pro.retrieval.calibration import calibrate_threshold  # noqa: E402
from chatchat_pro.retrieval.expand import MultilingualQueryExpander  # noqa: E402
from chatchat_pro.domain.retrieval import QueryType  # noqa: E402
from chatchat_pro.retrieval.router import QueryRouter  # noqa: E402


BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_RERANKER_M3_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
SYSTEMS = (
    "bm25_only",
    "bge_small_vector_only",
    "original_hybrid_rrf",
    "original_hybrid_english_minilm",
    "bge_m3_vector_only",
    "multilingual_hybrid_rrf",
    "multilingual_hybrid_rrf_bge_reranker",
    "bilingual_query_expansion",
    "hierarchical_retrieval",
    "bge_reranker_v2_gemma",
    "final_full",
)


class _UnusedExpansionModel:
    async def complete(self, messages: list[dict[str, str]]) -> str:
        del messages
        raise RuntimeError("Expansion cache is required for an offline benchmark")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _rrf(ranks: list[tuple[np.ndarray, float]], limit: int = 200) -> np.ndarray:
    scores: dict[int, float] = defaultdict(float)
    for ranked, weight in ranks:
        for rank, position in enumerate(ranked[:limit], 1):
            scores[int(position)] += weight / (60 + rank)
    return np.asarray(
        [position for position, _score in sorted(scores.items(), key=lambda x: (-x[1], x[0]))],
        dtype="int32",
    )


def _baseline_rows(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    mapping = {
        "bm25_only": "bm25_only",
        "vector_only": "bge_small_vector_only",
        "hybrid_rrf": "original_hybrid_rrf",
        "hybrid_rrf_rerank": "original_hybrid_english_minilm",
    }
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["system"] in mapping:
            output[mapping[row["system"]]][row["example_id"]] = row
    return output


def _enriched(item: dict[str, Any]) -> str:
    return (
        f"Document: {item['title']}\nSection: {item['section']}\n"
        f"Type: {item['kind']}\n{item['text']}"
    )


async def _matrices(
    embedder: GPUSentenceTransformerEmbedding,
    corpus: list[dict[str, Any]],
    qa: list[dict[str, Any]],
    cache_path: Path,
    corpus_hash: str,
    dataset_hash: str,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    key = hashlib.sha256(
        f"{embedder.spec.cache_namespace}|enriched-v1|{corpus_hash}|{dataset_hash}".encode()
    ).hexdigest()
    if cache_path.is_file():
        payload = np.load(cache_path, allow_pickle=False)
        if str(payload["key"]) == key:
            return payload["corpus"], payload["queries"], True, 0.0
    started = time.perf_counter()
    corpus_matrix = np.asarray(
        await embedder.embed_documents([_enriched(item) for item in corpus]),
        dtype="float32",
    )
    query_matrix = np.asarray(
        await embedder.embed_queries([item["question"] for item in qa]),
        dtype="float32",
    )
    elapsed = (time.perf_counter() - started) * 1000
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, key=key, corpus=corpus_matrix, queries=query_matrix
    )
    return corpus_matrix, query_matrix, False, elapsed


async def _rerank_all(
    reranker: Any,
    qa: list[dict[str, Any]],
    enriched: list[str],
    candidates: np.ndarray,
    cache_path: Path,
    *,
    refresh: bool,
) -> tuple[np.ndarray, list[float], bool]:
    candidate_hash = hashlib.sha256(candidates.tobytes()).hexdigest()
    key = hashlib.sha256(
        f"{reranker.spec.cache_namespace}|{candidate_hash}".encode()
    ).hexdigest()
    if cache_path.is_file() and not refresh:
        payload = np.load(cache_path, allow_pickle=False)
        if str(payload["key"]) == key:
            return payload["scores"], payload["latencies"].tolist(), True
    scores: list[list[float]] = []
    latencies: list[float] = []
    for query, positions in zip(qa, candidates, strict=True):
        started = time.perf_counter()
        scores.append(
            await reranker.rerank(
                query["question"], [enriched[int(index)] for index in positions]
            )
        )
        latencies.append((time.perf_counter() - started) * 1000)
    matrix = np.asarray(scores, dtype="float32")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        key=key,
        scores=matrix,
        latencies=np.asarray(latencies),
    )
    return matrix, latencies, False


def _source_diverse(positions: list[int], document_ids: list[str], top_k: int) -> list[int]:
    selected: list[int] = []
    counts: dict[str, int] = defaultdict(int)
    for position in positions:
        document_id = document_ids[position]
        if counts[document_id] >= 3:
            continue
        selected.append(position)
        counts[document_id] += 1
        if len(selected) == top_k:
            break
    if len(selected) < top_k:
        selected.extend(position for position in positions if position not in selected)
    return selected[:top_k]


def _language(item: dict[str, Any]) -> str:
    if not item["answerable"]:
        return "unanswerable"
    return (
        "pt-ocr"
        if any(source.startswith("commons-") for source in item["source_document_ids"])
        else "en"
    )


def _make_row(
    system: str,
    example: dict[str, Any],
    corpus: list[dict[str, Any]],
    candidate_positions: list[int],
    ranked_positions: list[int],
    scores: list[float],
    *,
    split: str,
    threshold: float,
    latency_ms: float,
) -> dict[str, Any]:
    refused = bool(scores and scores[0] < threshold)
    final_positions = [] if refused else ranked_positions[:10]
    return {
        "system": system,
        "example_id": example["id"],
        "split": split,
        "question": example["question"],
        "category": example["category"],
        "difficulty": example["difficulty"],
        "language": _language(example),
        "answerable": example["answerable"],
        "expected_document_ids": example["source_document_ids"],
        "expected_chunk_ids": example["expected_chunk_ids"],
        "expected_citation_ids": example["expected_citation_ids"],
        "evidence_quotes": [span["quote"] for span in example["evidence_spans"]],
        "candidate_chunk_ids": [corpus[index]["chunk_id"] for index in candidate_positions],
        "candidate_document_ids": [corpus[index]["document_id"] for index in candidate_positions],
        "retrieved_chunk_ids": [corpus[index]["chunk_id"] for index in final_positions],
        "retrieved_document_ids": [corpus[index]["document_id"] for index in final_positions],
        "retrieved_citation_ids": [corpus[index]["citation_id"] for index in final_positions],
        "retrieved_texts": [corpus[index]["text"] for index in final_positions],
        "scores": scores[: len(final_positions)],
        "threshold": threshold,
        "refused": refused,
        "retrieval_latency_ms": latency_ms,
    }


def _error_analysis(rows: list[dict[str, Any]]) -> str:
    lines = ["# M8.1 retrieval error analysis", ""]
    for system in SYSTEMS:
        items = [row for row in rows if row["system"] == system]
        misses = [
            row["example_id"]
            for row in items
            if row["answerable"]
            and not set(row["expected_chunk_ids"]) & set(row["retrieved_chunk_ids"][:5])
        ]
        candidate_misses = [
            row["example_id"]
            for row in items
            if row["answerable"]
            and not set(row["expected_chunk_ids"]) & set(row["candidate_chunk_ids"])
        ]
        lines.extend(
            [
                f"## {system}",
                "",
                f"- exact top-5 misses: {len(misses)} ({', '.join(misses[:10]) or 'none'})",
                f"- candidate misses: {len(candidate_misses)} ({', '.join(candidate_misses[:10]) or 'none'})",
                f"- false accepts: {sum(not row['answerable'] and not row['refused'] for row in items)}",
                f"- false refusals: {sum(row['answerable'] and row['refused'] for row in items)}",
                "",
            ]
        )
    return "\n".join(lines)


def _chart(summary: dict[str, Any]) -> str:
    systems = list(SYSTEMS)
    bars = []
    for index, system in enumerate(systems):
        value = summary["systems"][system]["test"]["hit_at_5"]
        height = 240 * value
        x = 30 + index * 80
        bars.append(
            f'<rect x="{x}" y="{280-height:.1f}" width="50" height="{height:.1f}" fill="#2563eb"/>'
            f'<text x="{x+25}" y="295" text-anchor="middle" font-size="8">{index+1}</text>'
            f'<text x="{x+25}" y="{270-height:.1f}" text-anchor="middle" font-size="9">{value:.3f}</text>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="850" height="320">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="20" y="20" font-size="14">Held-out exact chunk Hit@5</text>'
        '<line x1="20" y1="280" x2="830" y2="280" stroke="black"/>'
        + "".join(bars)
        + "</svg>\n"
    )


async def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    corpus_path = REPOSITORY_ROOT / "benchmarks/datasets/corpus_v2.jsonl"
    dataset_path = REPOSITORY_ROOT / "benchmarks/datasets/qa_v2.jsonl"
    split_path = REPOSITORY_ROOT / "benchmarks/datasets/qa_v2_split.jsonl"
    corpus = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines()]
    qa = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines()]
    split = {
        item["example_id"]: item["split"]
        for item in (
            json.loads(line) for line in split_path.read_text(encoding="utf-8").splitlines()
        )
    }
    by_chunk = {item["chunk_id"]: index for index, item in enumerate(corpus)}
    model_cache = Path(os.environ.get("HF_HOME", "/root/autodl-tmp/model-cache/huggingface"))
    runtime = args.runtime_root
    embedder = GPUSentenceTransformerEmbedding(
        GPUModelSpec(
            model_id="BAAI/bge-m3",
            revision=BGE_M3_REVISION,
            dtype="bfloat16",
            batch_size=args.embedding_batch_size,
            max_length=512,
        ),
        cache_dir=model_cache,
    )
    reranker = GPUCrossEncoderReranker(
        GPUModelSpec(
            model_id="BAAI/bge-reranker-v2-m3",
            revision=BGE_RERANKER_M3_REVISION,
            dtype="bfloat16",
            batch_size=args.rerank_batch_size,
            max_length=512,
        ),
        cache_dir=model_cache,
    )
    gemma_reranker = GPULLMReranker(
        GPUModelSpec(
            model_id="BAAI/bge-reranker-v2-gemma",
            revision="1787044f8b6fb740a9de4557c3a12377f84d9e17",
            dtype="bfloat16",
            batch_size=args.gemma_batch_size,
            max_length=512,
            trust_remote_code=True,
        ),
        cache_dir=model_cache,
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    corpus_matrix, query_matrix, embedding_cache_hit, embedding_time = await _matrices(
        embedder,
        corpus,
        qa,
        runtime / "bge-m3-enriched-v1.npz",
        _sha256(corpus_path),
        _sha256(dataset_path),
    )
    raw_matrix_path = runtime.parent / "gpu-bge-m3-original-corpus.npz"
    raw_matrix = np.load(raw_matrix_path, allow_pickle=False)["vectors"]
    bm25 = _BM25(load_corpus_v2(corpus_path))
    bm25_ranks = [
        np.asarray([position for position, _score in bm25.search(item["question"], 200)])
        for item in qa
    ]
    vector_ranks = [
        np.argsort(-(corpus_matrix @ query_matrix[index]), kind="stable")[:200]
        for index in range(len(qa))
    ]
    raw_vector_ranks = [
        np.argsort(-(raw_matrix @ query_matrix[index]), kind="stable")[:200]
        for index in range(len(qa))
    ]
    hybrid_ranks = [
        _rrf([(vector_ranks[index], 1.0), (bm25_ranks[index], 0.02)])
        for index in range(len(qa))
    ]
    settings = get_settings()
    expansion_cache = json.loads(args.expansion_cache.read_text(encoding="utf-8"))
    expander = MultilingualQueryExpander(
        _UnusedExpansionModel(),
        model_id=settings.chat_model,
        cache_path=args.expansion_cache,
    )
    variants = [
        expansion_cache.get(expander._key(item["question"], False), []) for item in qa
    ]
    flat_variants = [variant for group in variants for variant in group]
    variant_matrix = np.asarray(await embedder.embed_queries(flat_variants), dtype="float32")
    expansion_ranks: list[np.ndarray] = []
    offset = 0
    for index, group in enumerate(variants):
        ranks: list[tuple[np.ndarray, float]] = [(vector_ranks[index], 1.0)]
        for variant_index in range(len(group)):
            ranking = np.argsort(
                -(corpus_matrix @ variant_matrix[offset + variant_index]), kind="stable"
            )[:200]
            ranks.append((ranking, 0.8 if variant_index == 0 else 0.45))
        offset += len(group)
        expansion_ranks.append(_rrf(ranks))
    documents = sorted({item["document_id"] for item in corpus})
    titles = {item["document_id"]: item["title"] for item in corpus}
    document_indices = {
        document: np.asarray(
            [index for index, item in enumerate(corpus) if item["document_id"] == document]
        )
        for document in documents
    }
    document_matrix = np.asarray(
        await embedder.embed_documents(
            [f"Document title: {titles[item]}\nDocument identifier: {item}" for item in documents]
        ),
        dtype="float32",
    )
    hierarchical_ranks: list[np.ndarray] = []
    for index in range(len(qa)):
        document_rank = np.argsort(-(document_matrix @ query_matrix[index]), kind="stable")
        selected = list(expansion_ranks[index][:80])
        scores = corpus_matrix @ query_matrix[index]
        for document_position in document_rank[:2]:
            local = document_indices[documents[int(document_position)]]
            local = local[np.argsort(-scores[local], kind="stable")]
            selected.extend(local[:10].tolist())
        selected = list(dict.fromkeys(selected))
        selected.extend(
            int(position)
            for position in expansion_ranks[index]
            if int(position) not in set(selected)
        )
        hierarchical_ranks.append(np.asarray(selected[:200], dtype="int32"))
    candidate_sets = {
        "multilingual_hybrid_rrf_bge_reranker": np.stack(
            [rank[: args.candidate_limit] for rank in hybrid_ranks]
        ),
        "bilingual_query_expansion": np.stack(
            [rank[: args.candidate_limit] for rank in expansion_ranks]
        ),
        "hierarchical_retrieval": np.stack(
            [rank[: args.candidate_limit] for rank in hierarchical_ranks]
        ),
    }
    rerank_data: dict[str, tuple[np.ndarray, list[float], bool]] = {}
    enriched = [_enriched(item) for item in corpus]
    for system, candidates in candidate_sets.items():
        rerank_data[system] = await _rerank_all(
            reranker,
            qa,
            enriched,
            candidates,
            runtime / f"{system}-rerank.npz",
            refresh=args.refresh_rerank,
        )
    gemma_candidates = candidate_sets["hierarchical_retrieval"]
    gemma_data = await _rerank_all(
        gemma_reranker,
        qa,
        enriched,
        gemma_candidates,
        runtime / "hierarchical-retrieval-gemma-rerank.npz",
        refresh=args.refresh_gemma,
    )
    final_scores, final_latencies, _cache = gemma_data
    dev_samples = [
        (float(final_scores[index].max()), bool(item["answerable"]))
        for index, item in enumerate(qa)
        if split[item["id"]] == "dev"
    ]
    calibration = calibrate_threshold(dev_samples, max_false_accept_rate=0.15)
    baseline = _baseline_rows(args.baseline_raw)
    rows: list[dict[str, Any]] = []
    for index, example in enumerate(qa):
        for system in SYSTEMS[:4]:
            old = baseline[system][example["id"]]
            positions = [by_chunk[item] for item in old["retrieved_chunk_ids"]]
            rows.append(
                _make_row(
                    system,
                    example,
                    corpus,
                    positions,
                    positions,
                    [float(score) for score in old["scores"]],
                    split=split[example["id"]],
                    threshold=float("-inf"),
                    latency_ms=float(old["retrieval_latency_ms"]),
                )
            )
        raw_rank = raw_vector_ranks[index]
        rows.append(
            _make_row(
                "bge_m3_vector_only",
                example,
                corpus,
                raw_rank[: args.candidate_limit].tolist(),
                raw_rank[:10].tolist(),
                (raw_matrix[raw_rank[:10]] @ query_matrix[index]).tolist(),
                split=split[example["id"]],
                threshold=float("-inf"),
                latency_ms=0.0,
            )
        )
        hybrid_rank = hybrid_ranks[index]
        rows.append(
            _make_row(
                "multilingual_hybrid_rrf",
                example,
                corpus,
                hybrid_rank[: args.candidate_limit].tolist(),
                hybrid_rank[:10].tolist(),
                (corpus_matrix[hybrid_rank[:10]] @ query_matrix[index]).tolist(),
                split=split[example["id"]],
                threshold=float("-inf"),
                latency_ms=0.0,
            )
        )
        for system in (
            "multilingual_hybrid_rrf_bge_reranker",
            "bilingual_query_expansion",
            "hierarchical_retrieval",
        ):
            candidates = candidate_sets[system][index]
            score_matrix, latencies, _hit_cache = rerank_data[system]
            order = np.argsort(-score_matrix[index], kind="stable")
            ranked = candidates[order].tolist()
            ordered_scores = score_matrix[index][order].tolist()
            rows.append(
                _make_row(
                    system,
                    example,
                    corpus,
                    candidates.tolist(),
                    ranked,
                    ordered_scores,
                    split=split[example["id"]],
                    threshold=float("-inf"),
                    latency_ms=latencies[index],
                )
            )
        gemma_order = np.argsort(-final_scores[index], kind="stable")
        gemma_ranked = gemma_candidates[index][gemma_order].tolist()
        gemma_ordered_scores = final_scores[index][gemma_order].tolist()
        rows.append(
            _make_row(
                "bge_reranker_v2_gemma",
                example,
                corpus,
                gemma_candidates[index].tolist(),
                gemma_ranked,
                gemma_ordered_scores,
                split=split[example["id"]],
                threshold=float("-inf"),
                latency_ms=final_latencies[index],
            )
        )
        candidates = gemma_candidates[index]
        order = np.argsort(-final_scores[index], kind="stable")
        ranked = candidates[order].tolist()
        route = QueryRouter().route(example["question"])
        if route.query_type == QueryType.MULTI_HOP:
            ranked = _source_diverse(
                ranked, [item["document_id"] for item in corpus], 10
            )
        score_by_position = {
            int(position): float(score)
            for position, score in zip(candidates, final_scores[index], strict=True)
        }
        rows.append(
            _make_row(
                "final_full",
                example,
                corpus,
                candidates.tolist(),
                ranked,
                [score_by_position[position] for position in ranked],
                split=split[example["id"]],
                threshold=calibration.threshold,
                latency_ms=final_latencies[index],
            )
        )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "raw.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    summaries: dict[str, Any] = {}
    for system in SYSTEMS:
        summaries[system] = {}
        for part in ("dev", "test", "all"):
            selected = [
                row
                for row in rows
                if row["system"] == system and (part == "all" or row["split"] == part)
            ]
            summaries[system][part] = summarize_retrieval(selected)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "dataset": {
            "id": "qa_v2",
            "count": len(qa),
            "sha256": _sha256(dataset_path),
            "split_sha256": _sha256(split_path),
        },
        "corpus": {
            "id": "corpus_v2",
            "count": len(corpus),
            "sha256": _sha256(corpus_path),
        },
        "models": {
            "embedding": {
                "id": embedder.model_id,
                "revision": embedder.revision,
                "dtype": embedder.spec.dtype,
                "max_length": embedder.spec.max_length,
                "batch_size": embedder.last_safe_batch_size,
                "normalization": embedder.spec.normalize,
            },
            "reranker": {
                "id": reranker.model_id,
                "revision": reranker.revision,
                "dtype": reranker.spec.dtype,
                "max_length": reranker.spec.max_length,
                "batch_size": reranker.last_safe_batch_size,
            },
            "final_reranker": {
                "id": gemma_reranker.model_id,
                "revision": gemma_reranker.revision,
                "dtype": gemma_reranker.spec.dtype,
                "max_length": gemma_reranker.spec.max_length,
                "batch_size": gemma_reranker.last_safe_batch_size,
                "scoring": "official-yes-logit",
            },
            "negative_reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        },
        "configuration": {
            "candidate_limit": args.candidate_limit,
            "top_k": 5,
            "chunk_text": "title-section-kind-raw-v1",
            "expansion_prompt": expander.prompt_version,
            "expansion_cache_sha256": _sha256(args.expansion_cache),
            "hierarchical": "top80-global-plus-top10-in-top2-docs-with-global-fill",
            "source_diversity": "max3-per-document-for-expanded-routes",
        },
        "threshold_calibration": {
            "selected_on": "dev",
            "threshold": calibration.threshold,
            "false_accept_rate": calibration.false_accept_rate,
            "false_refusal_rate": calibration.false_refusal_rate,
            "confusion": calibration.confusion,
            "curve": calibration.curve,
        },
        "performance": {
            "wall_time_ms": (time.perf_counter() - started) * 1000,
            "embedding_time_ms": embedding_time,
            "embedding_cache_hit": embedding_cache_hit,
            "rerank_cache_hits": {
                system: data[2] for system, data in rerank_data.items()
            },
            "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(),
            "embedding_oom_retries": embedder.oom_retries,
            "reranker_oom_retries": reranker.oom_retries,
            "gemma_reranker_cache_hit": gemma_data[2],
            "gemma_reranker_oom_retries": gemma_reranker.oom_retries,
        },
        "systems": summaries,
        "significance": {
            "original_hybrid_to_final_test_hit_at_5": paired_bootstrap(
                [
                    row
                    for row in rows
                    if row["system"] == "original_hybrid_rrf" and row["split"] == "test"
                ],
                [
                    row
                    for row in rows
                    if row["system"] == "final_full" and row["split"] == "test"
                ],
            )
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# M8.1 fair ablation",
        "",
        "| System | Test Hit@5 | Recall@5 | MRR | nDCG@5 | Candidate recall | Refusal acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system in SYSTEMS:
        metrics = summaries[system]["test"]
        lines.append(
            f"| {system} | {metrics['hit_at_5']:.4f} | {metrics['recall_at_5']:.4f} | "
            f"{metrics['mrr']:.4f} | {metrics['ndcg_at_5']:.4f} | "
            f"{metrics['candidate_recall']:.4f} | {metrics['refusal_accuracy']:.4f} |"
        )
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.output / "error_analysis.md").write_text(
        _error_analysis(rows), encoding="utf-8"
    )
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "driver": subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "effective_cpu_quota": 25,
        "effective_memory_bytes": 96636764160,
    }
    (args.output / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "hit_at_5.svg").write_text(_chart(summary), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=Path("/root/autodl-tmp/chatpro-runtime/gpu-benchmark-cache"),
    )
    parser.add_argument(
        "--baseline-raw",
        type=Path,
        default=REPOSITORY_ROOT
        / "benchmarks/runs/gpu-baseline-20260718-132645/raw.jsonl",
    )
    parser.add_argument(
        "--expansion-cache",
        type=Path,
        default=Path("/root/autodl-tmp/chatpro-runtime/query-expansion-v1.json"),
    )
    parser.add_argument("--candidate-limit", type=int, default=100)
    parser.add_argument("--embedding-batch-size", type=int, default=128)
    parser.add_argument("--rerank-batch-size", type=int, default=64)
    parser.add_argument("--gemma-batch-size", type=int, default=8)
    parser.add_argument("--refresh-rerank", action="store_true")
    parser.add_argument("--refresh-gemma", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = asyncio.run(run(args))
    final = summary["systems"]["final_full"]["test"]
    print(f"artifacts={args.output}")
    print(
        f"held_out hit@5={final['hit_at_5']:.4f} "
        f"recall@5={final['recall_at_5']:.4f} mrr={final['mrr']:.4f} "
        f"ndcg@5={final['ndcg_at_5']:.4f} refusal={final['refusal_accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
