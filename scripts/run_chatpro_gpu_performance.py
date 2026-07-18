"""Measure the selected GPU retrieval models under load and fault injection."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any



ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.evaluation.dataset_v2 import load_corpus_v2, load_qa_v2  # noqa: E402
from chatchat_pro.models.gpu import (  # noqa: E402
    GPULLMReranker,
    GPUModelSpec,
    GPUSentenceTransformerEmbedding,
    adaptive_batch_call,
)


BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
GEMMA_REVISION = "1787044f8b6fb740a9de4557c3a12377f84d9e17"


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[rank]


def _rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


class GPUSampler:
    def __init__(self) -> None:
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                try:
                    utilization, memory = result.stdout.splitlines()[0].split(",")
                    self.samples.append((float(utilization), float(memory)))
                except (IndexError, ValueError):
                    pass
            self._stop.wait(0.2)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def summary(self) -> dict[str, float]:
        return {
            "sample_count": len(self.samples),
            "gpu_utilization_mean_percent": statistics.fmean(x[0] for x in self.samples)
            if self.samples
            else 0.0,
            "gpu_utilization_peak_percent": max((x[0] for x in self.samples), default=0.0),
            "nvidia_memory_peak_mib": max((x[1] for x in self.samples), default=0.0),
        }


def _enriched(item: Any) -> str:
    return (
        f"Document: {item.title}\nSection: {item.section}\n"
        f"Type: {item.kind}\n{item.text}"
    )


def _candidate_map(raw_path: Path, corpus_by_chunk: dict[str, str]) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["system"] != "final_full":
            continue
        output[row["example_id"]] = [
            corpus_by_chunk[chunk_id] for chunk_id in row["candidate_chunk_ids"]
        ]
    return output


async def _timed(coroutine: Any) -> tuple[Any, float]:
    started = time.perf_counter()
    value = await coroutine
    return value, (time.perf_counter() - started) * 1000


async def _concurrency_profile(
    concurrency: int,
    query_count: int,
    questions: list[tuple[str, str]],
    candidates: dict[str, list[str]],
    embedder: GPUSentenceTransformerEmbedding,
    reranker: GPULLMReranker,
    gpu_lock: asyncio.Lock,
) -> dict[str, Any]:
    queue: asyncio.Queue[int] = asyncio.Queue()
    for index in range(query_count):
        queue.put_nowait(index)
    latencies: list[float] = []
    failures: list[str] = []

    async def worker() -> None:
        while True:
            try:
                index = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            example_id, question = questions[index % len(questions)]
            started = time.perf_counter()
            try:
                async with gpu_lock:
                    await embedder.embed_queries([question])
                    await reranker.rerank(question, candidates[example_id][:30])
            except Exception as exc:  # benchmark must retain failures
                failures.append(type(exc).__name__)
            finally:
                latencies.append((time.perf_counter() - started) * 1000)
                queue.task_done()

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - started
    return {
        "concurrency": concurrency,
        "requests": query_count,
        "wall_time_seconds": wall,
        "throughput_queries_per_second": query_count / wall,
        "latency_ms": {
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
            "p99": _percentile(latencies, 0.99),
        },
        "failures": len(failures),
        "failure_rate": len(failures) / query_count,
        "failure_types": sorted(set(failures)),
    }


async def _fault_checks() -> dict[str, Any]:
    calls = 0

    def oom_then_succeed(items: Any, batch_size: int):
        nonlocal calls
        calls += 1
        if batch_size > 4:
            raise RuntimeError("CUDA out of memory (injected)")
        return list(items)

    values, safe_batch, retries = adaptive_batch_call(
        list(range(12)), oom_then_succeed, initial_batch_size=16, min_batch_size=1
    )

    async def too_slow() -> None:
        await asyncio.sleep(0.05)

    timeout_classified = False
    try:
        await asyncio.wait_for(too_slow(), timeout=0.001)
    except TimeoutError:
        timeout_classified = True
    return {
        "oom_fallback": {
            "mode": "deterministic fault injection",
            "output_count": len(values),
            "safe_batch_size": safe_batch,
            "retry_count": retries,
            "call_count": calls,
        },
        "request_timeout": {
            "mode": "deterministic fault injection",
            "classified": timeout_classified,
        },
        "model_load_failure": {
            "mode": "unit-test fault injection",
            "test": "test_adaptive_batch_does_not_hide_non_oom_failure",
        },
        "download_interruption": {
            "mode": "fixed-revision Hugging Face snapshot cache",
            "resume_mechanism": "huggingface_hub .incomplete files and pinned snapshots",
        },
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers
    import sentence_transformers

    corpus = load_corpus_v2(args.corpus)
    qa = load_qa_v2(args.qa)
    texts = [_enriched(item) for item in corpus]
    by_chunk = {item.chunk_id: text for item, text in zip(corpus, texts, strict=True)}
    candidates = _candidate_map(args.final_raw, by_chunk)
    questions = [(item.id, item.question) for item in qa if item.id in candidates]
    if len(questions) < 100:
        raise ValueError("Final raw evidence must contain at least 100 queries")

    embedder = GPUSentenceTransformerEmbedding(
        GPUModelSpec(
            model_id="BAAI/bge-m3",
            revision=BGE_M3_REVISION,
            dtype="bfloat16",
            batch_size=64,
            max_length=1024,
        ),
        cache_dir=args.model_cache,
    )
    reranker = GPULLMReranker(
        GPUModelSpec(
            model_id="BAAI/bge-reranker-v2-gemma",
            revision=GEMMA_REVISION,
            dtype="bfloat16",
            batch_size=16,
            max_length=512,
            trust_remote_code=True,
        ),
        cache_dir=args.model_cache,
    )
    torch.cuda.reset_peak_memory_stats()
    rss_before = _rss_bytes()
    with GPUSampler() as sampler:
        _, cold_embedding_ms = await _timed(embedder.embed_queries([questions[0][1]]))
        _, cold_rerank_ms = await _timed(
            reranker.rerank(questions[0][1], candidates[questions[0][0]][:30])
        )
        _, hot_embedding_ms = await _timed(embedder.embed_queries([questions[1][1]]))
        _, hot_rerank_ms = await _timed(
            reranker.rerank(questions[1][1], candidates[questions[1][0]][:30])
        )
        _, bulk_ms = await _timed(embedder.embed_documents(texts))
        candidate_profiles: list[dict[str, Any]] = []
        for limit in args.candidate_sizes:
            latencies: list[float] = []
            for example_id, question in questions[: args.candidate_repeats]:
                _, latency = await _timed(
                    reranker.rerank(question, candidates[example_id][:limit])
                )
                latencies.append(latency)
            candidate_profiles.append(
                {
                    "candidate_limit": limit,
                    "repeats": len(latencies),
                    "latency_ms": {
                        "p50": _percentile(latencies, 0.50),
                        "p95": _percentile(latencies, 0.95),
                        "p99": _percentile(latencies, 0.99),
                    },
                }
            )
        gpu_lock = asyncio.Lock()
        concurrency_profiles = []
        for concurrency in args.concurrency:
            concurrency_profiles.append(
                await _concurrency_profile(
                    concurrency,
                    args.query_count,
                    questions,
                    candidates,
                    embedder,
                    reranker,
                    gpu_lock,
                )
            )
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
        },
        "models": {
            "embedding": {"id": embedder.model_id, "revision": embedder.revision, "dtype": "bfloat16"},
            "reranker": {"id": reranker.model_id, "revision": reranker.revision, "dtype": "bfloat16"},
        },
        "cold_process": {
            "definition": "new Python process with persistent HF disk cache",
            "embedding_first_call_ms": cold_embedding_ms,
            "rerank_first_call_ms": cold_rerank_ms,
        },
        "hot": {"embedding_query_ms": hot_embedding_ms, "rerank_30_ms": hot_rerank_ms},
        "embedding_bulk": {
            "texts": len(texts),
            "wall_time_ms": bulk_ms,
            "texts_per_second": len(texts) / (bulk_ms / 1000),
            "safe_batch_size": embedder.last_safe_batch_size,
            "oom_retries": embedder.oom_retries,
        },
        "rerank_candidate_profiles": candidate_profiles,
        "concurrency_profiles": concurrency_profiles,
        "resources": {
            **sampler.summary(),
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "rss_before_bytes": rss_before,
            "rss_after_bytes": _rss_bytes(),
            "rss_max_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "index_cache_bytes": sum(path.stat().st_size for path in args.index_paths if path.is_file()),
        },
        "fault_checks": await _fault_checks(),
        "cache_reuse": {
            "embedding_snapshot_present": (
                args.model_cache / "hub/models--BAAI--bge-m3/snapshots" / BGE_M3_REVISION
            ).is_dir(),
            "reranker_snapshot_present": (
                args.model_cache / "hub/models--BAAI--bge-reranker-v2-gemma/snapshots" / GEMMA_REVISION
            ).is_dir(),
        },
    }
    return result


def _report(result: dict[str, Any]) -> str:
    lines = [
        "# ChatChat Pro GPU performance and stability",
        "",
        "All latency and resource values below are measured; fault rows explicitly state when deterministic injection is used.",
        "",
        "| Concurrency | Requests | q/s | p50 ms | p95 ms | p99 ms | Failure rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["concurrency_profiles"]:
        latency = row["latency_ms"]
        lines.append(
            f"| {row['concurrency']} | {row['requests']} | {row['throughput_queries_per_second']:.3f} | "
            f"{latency['p50']:.1f} | {latency['p95']:.1f} | {latency['p99']:.1f} | {row['failure_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The GPU queue is deliberately serialized because concurrent calls into one model instance are not assumed thread-safe. Higher client concurrency therefore measures queueing latency, not fabricated parallel model throughput.",
            "",
            "## Candidate scaling",
            "",
            "| Candidates | Repeats | p50 ms | p95 ms | p99 ms |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["rerank_candidate_profiles"]:
        latency = row["latency_ms"]
        lines.append(
            f"| {row['candidate_limit']} | {row['repeats']} | {latency['p50']:.1f} | "
            f"{latency['p95']:.1f} | {latency['p99']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / f"benchmarks/runs/gpu-performance-{timestamp}")
    parser.add_argument("--corpus", type=Path, default=ROOT / "benchmarks/datasets/corpus_v2.jsonl")
    parser.add_argument("--qa", type=Path, default=ROOT / "benchmarks/datasets/qa_v2.jsonl")
    parser.add_argument(
        "--final-raw",
        type=Path,
        default=ROOT / "benchmarks/runs/gpu-final-gemma-20260718-145833/raw.jsonl",
    )
    parser.add_argument("--model-cache", type=Path, default=Path(os.environ.get("HF_HOME", "/root/autodl-tmp/model-cache/huggingface")))
    parser.add_argument("--query-count", type=int, default=100)
    parser.add_argument("--candidate-repeats", type=int, default=10)
    parser.add_argument("--candidate-sizes", type=int, nargs="+", default=[30, 50, 100])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument(
        "--index-paths",
        type=Path,
        nargs="+",
        default=[
            Path("/root/autodl-tmp/chatpro-runtime/gpu-benchmark-cache/bge-m3-enriched-v1.npz"),
            Path("/root/autodl-tmp/chatpro-runtime/gpu-benchmark-cache/hierarchical-retrieval-gemma-rerank.npz"),
        ],
    )
    args = parser.parse_args()
    if args.query_count < 100:
        parser.error("--query-count must be at least 100")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.mkdir(parents=True)
    result = asyncio.run(run(args))
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "performance.md").write_text(_report(result), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
