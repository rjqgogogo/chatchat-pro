"""Run resumable real-SSE M8.2 generation and alignment experiments."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.config.settings import get_settings  # noqa: E402
from chatchat_pro.evaluation.dataset_v2 import (  # noqa: E402
    QAExampleV2,
    load_corpus_v2,
    load_qa_v2,
)
from chatchat_pro.evaluation.generation_benchmark import (  # noqa: E402
    evaluate_generation,
)
from chatchat_pro.generation.alignment import (  # noqa: E402
    AlignmentPolicy,
    CitationAlignmentService,
)
from chatchat_pro.generation.context_packing import (  # noqa: E402
    ContextPackingPolicy,
    ContextPackingService,
)
from chatchat_pro.generation.prompt import (  # noqa: E402
    PROMPT_V1,
    PROMPT_V2,
    PROMPT_V3,
    PROMPT_V3_CONCISE,
    PROMPT_V3_MINIMAL,
    PROMPT_V3_SOURCE_BOUND,
    is_structured_prompt,
)
from chatchat_pro.generation.sufficiency import (  # noqa: E402
    EvidenceSufficiencyPolicy,
)
from chatchat_pro.models.gpu import (  # noqa: E402
    GPULLMReranker,
    GPUModelSpec,
)
from chatchat_pro.models.openai import OpenAIChatClient  # noqa: E402


GEMMA_MODEL_ID = "BAAI/bge-reranker-v2-gemma"
GEMMA_REVISION = "1787044f8b6fb740a9de4557c3a12377f84d9e17"
PROMPTS = (
    PROMPT_V1,
    PROMPT_V2,
    PROMPT_V3,
    PROMPT_V3_MINIMAL,
    PROMPT_V3_CONCISE,
    PROMPT_V3_SOURCE_BOUND,
)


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--selection",
        choices=("fixed60", "dev", "test", "first100", "all"),
        default="fixed60",
    )
    parser.add_argument("--fixed60-raw", type=Path, default=(
        REPOSITORY_ROOT
        / "benchmarks/runs/generation-gpu-final-20260718-150147/raw.jsonl"
    ))
    parser.add_argument(
        "--prompt-version", choices=PROMPTS, default=PROMPT_V3_MINIMAL
    )
    parser.add_argument(
        "--validator-mode",
        choices=("prompt-only", "deterministic", "reranker"),
        default="prompt-only",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-packing", action="store_true")
    parser.add_argument("--pack-factual-top-k", type=int, default=3)
    parser.add_argument("--pack-default-top-k", type=int, default=5)
    parser.add_argument("--pack-complex-top-k", type=int, default=8)
    parser.add_argument("--context-budget-chars", type=int, default=6000)
    parser.add_argument("--dedup-threshold", type=float, default=0.88)
    parser.add_argument("--max-per-document", type=int, default=3)
    parser.add_argument("--no-parent-merge", action="store_true")
    parser.add_argument("--alignment-lexical-threshold", type=float, default=0.08)
    parser.add_argument("--alignment-reranker-threshold", type=float, default=0.0)
    parser.add_argument("--gemma-batch-size", type=int, default=8)
    parser.add_argument("--sufficiency", action="store_true")
    parser.add_argument("--sufficiency-threshold", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--response-cache", type=Path)
    parser.add_argument("--use-response-cache", action="store_true")
    parser.add_argument("--max-cost-usd", type=float, default=5.0)
    parser.add_argument("--cost-per-1k-tokens", type=float, default=0.002)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument(
        "--json-mode",
        action="store_true",
        help="Request the provider's JSON object response mode for Prompt v3.",
    )
    parser.add_argument(
        "--thinking-mode",
        choices=("default", "enabled", "disabled"),
        default="default",
        help="DeepSeek thinking toggle; default leaves provider behavior unchanged.",
    )
    parser.add_argument("--deadline-seconds", type=float, default=100.0)
    return parser.parse_args()


def _load_split() -> dict[str, str]:
    path = REPOSITORY_ROOT / "benchmarks/datasets/qa_v2_split.jsonl"
    return {
        item["example_id"]: item["split"]
        for item in (
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        )
    }


def _select(examples: list[QAExampleV2], args: argparse.Namespace) -> list[QAExampleV2]:
    by_id = {example.id: example for example in examples}
    split = _load_split()
    if args.selection == "fixed60":
        ids = [
            json.loads(line)["example_id"]
            for line in args.fixed60_raw.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(ids) != 60 or len(set(ids)) != 60:
            raise ValueError("fixed60 source must contain 60 unique IDs")
        return [by_id[example_id] for example_id in ids]
    if args.selection in {"dev", "test"}:
        return [example for example in examples if split[example.id] == args.selection]
    if args.selection == "first100":
        fixed = _select(
            examples,
            argparse.Namespace(selection="fixed60", fixed60_raw=args.fixed60_raw),
        )
        fixed_ids = {example.id for example in fixed}
        return [*fixed, *[item for item in examples if item.id not in fixed_ids][:40]]
    return examples


def _retrieval_rows(path: Path, top_k: int) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("system") != "final_full":
                continue
            copied = dict(row)
            copied["retrieved_chunk_ids"] = copied["retrieved_chunk_ids"][:top_k]
            copied["scores"] = copied["scores"][:top_k]
            output[str(copied["example_id"])] = copied
    if len(output) != 150:
        raise ValueError("retrieval raw must contain 150 final_full rows")
    return output


def _alignment(args: argparse.Namespace) -> CitationAlignmentService | None:
    if args.validator_mode == "prompt-only":
        return None
    reranker = None
    if args.validator_mode == "reranker":
        cache_dir = Path(
            os.environ.get("HF_HOME", "/root/autodl-tmp/model-cache/huggingface")
        )
        reranker = GPULLMReranker(
            GPUModelSpec(
                model_id=GEMMA_MODEL_ID,
                revision=GEMMA_REVISION,
                dtype="bfloat16",
                batch_size=args.gemma_batch_size,
                max_length=512,
                trust_remote_code=True,
            ),
            cache_dir=cache_dir,
        )
    return CitationAlignmentService(
        policy=AlignmentPolicy(
            lexical_threshold=args.alignment_lexical_threshold,
            reranker_threshold=args.alignment_reranker_threshold,
        ),
        reranker=reranker,
    )


def _context_packer(args: argparse.Namespace) -> ContextPackingService | None:
    if not args.context_packing:
        return None
    return ContextPackingService(
        ContextPackingPolicy(
            factual_top_k=args.pack_factual_top_k,
            default_top_k=args.pack_default_top_k,
            complex_top_k=args.pack_complex_top_k,
            max_chars=args.context_budget_chars,
            dedup_threshold=args.dedup_threshold,
            max_per_document=args.max_per_document,
            merge_same_parent=not args.no_parent_merge,
        )
    )


def _safe_environment(args: argparse.Namespace) -> dict[str, Any]:
    gpu: dict[str, Any] = {"available": False}
    try:
        import torch

        if torch.cuda.is_available():
            gpu = {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
    except ImportError:
        pass
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu,
        "proxy_enabled": any(
            os.getenv(name)
            for name in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")
        ),
        "selection": args.selection,
    }


def _error_analysis(raw_path: Path) -> str:
    rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failures = Counter(row["failure_type"] for row in rows)
    validator_ids: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for reason in row.get("validator_errors", []):
            validator_ids[str(reason)].append(str(row["example_id"]))
    lines = ["# M8.2 generation error analysis", "", "## Failure types", ""]
    lines.extend(f"- {name}: {count}" for name, count in sorted(failures.items()))
    lines.extend(["", "## Validator reasons", ""])
    lines.extend(
        f"- {reason}: {len(ids)} ({', '.join(ids[:12])})"
        for reason, ids in sorted(validator_ids.items())
    )
    return "\n".join(lines) + "\n"


async def run(args: argparse.Namespace) -> dict[str, Any]:
    if not is_structured_prompt(args.prompt_version) and args.validator_mode != "prompt-only":
        raise ValueError("Claim validators require Prompt v3")
    if not is_structured_prompt(args.prompt_version) and args.json_mode:
        raise ValueError("JSON mode is only valid with Prompt v3")
    settings = get_settings()
    if not (
        settings.llm_base_url
        and settings.llm_api_key.get_secret_value()
        and settings.chat_model
    ):
        raise RuntimeError("Configured DeepSeek-compatible chat settings are required")
    dataset_path = REPOSITORY_ROOT / "benchmarks/datasets/qa_v2.jsonl"
    corpus_path = REPOSITORY_ROOT / "benchmarks/datasets/corpus_v2.jsonl"
    split_path = REPOSITORY_ROOT / "benchmarks/datasets/qa_v2_split.jsonl"
    examples = _select(load_qa_v2(dataset_path), args)
    retrieval_rows = _retrieval_rows(args.retrieval_raw, args.top_k)
    parameters = {
        "selection": args.selection,
        "top_k": args.top_k,
        "validator_mode": args.validator_mode,
        "context_packing": args.context_packing,
        "pack_factual_top_k": args.pack_factual_top_k,
        "pack_default_top_k": args.pack_default_top_k,
        "pack_complex_top_k": args.pack_complex_top_k,
        "context_budget_chars": args.context_budget_chars,
        "dedup_threshold": args.dedup_threshold,
        "max_per_document": args.max_per_document,
        "parent_merge": not args.no_parent_merge,
        "alignment_lexical_threshold": args.alignment_lexical_threshold,
        "alignment_reranker_threshold": args.alignment_reranker_threshold,
        "sufficiency": args.sufficiency,
        "sufficiency_threshold": args.sufficiency_threshold,
        "max_tokens": args.max_tokens,
        "json_mode": args.json_mode,
        "thinking_mode": args.thinking_mode,
        "temperature": 0.0,
        "deadline_seconds": args.deadline_seconds,
        "retrieval_raw_sha256": _sha256(args.retrieval_raw),
    }
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15, read=90, write=30, pool=15),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        trust_env=True,
    )
    model = OpenAIChatClient(
        settings.llm_base_url,
        settings.llm_api_key.get_secret_value(),
        model=settings.chat_model,
        client=client,
        max_tokens=args.max_tokens,
        temperature=0.0,
        response_format={"type": "json_object"} if args.json_mode else None,
        thinking=(
            {"type": args.thinking_mode}
            if args.thinking_mode != "default"
            else None
        ),
    )
    try:
        summary = await evaluate_generation(
            examples,
            load_corpus_v2(corpus_path),
            model,
            output_dir=args.output,
            model_id=settings.chat_model,
            dataset_path=dataset_path,
            retrieval_rows=retrieval_rows,
            retrieval_system="final_full-gemma-frozen-m8.1",
            prompt_version=args.prompt_version,
            alignment_service=_alignment(args),
            context_packer=_context_packer(args),
            sufficiency_policy=(
                EvidenceSufficiencyPolicy(threshold=args.sufficiency_threshold)
                if args.sufficiency
                else None
            ),
            benchmark_parameters=parameters,
            response_cache_path=args.response_cache,
            use_response_cache=args.use_response_cache,
            total_deadline_seconds=args.deadline_seconds,
            resume=args.resume,
            max_cost_usd=args.max_cost_usd,
            cost_per_1k_tokens=args.cost_per_1k_tokens,
        )
    finally:
        await client.aclose()
    environment = _safe_environment(args)
    summary["git_commit"] = environment["git_commit"]
    summary["dataset"].update(
        {
            "selection": args.selection,
            "selected_id_sha256": hashlib.sha256(
                "\n".join(example.id for example in examples).encode()
            ).hexdigest(),
            "split_sha256": _sha256(split_path),
        }
    )
    summary["retrieval"] = {
        "raw_path": args.retrieval_raw.as_posix(),
        "raw_sha256": _sha256(args.retrieval_raw),
        "row_count": len(retrieval_rows),
        "top_k": args.top_k,
        "frozen_algorithm": True,
    }
    summary["models"] = {
        "chat": settings.chat_model,
        "alignment": (
            {
                "id": GEMMA_MODEL_ID,
                "revision": GEMMA_REVISION,
                "scoring": "official-yes-logit",
            }
            if args.validator_mode == "reranker"
            else None
        ),
    }
    summary["run"] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "transport": "real-openai-compatible-sse",
        "response_cache_used": args.use_response_cache,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "latency_breakdown.json").write_text(
        json.dumps(
            {
                "latency_p50_ms": summary["metrics"]["latency_p50_ms"],
                "latency_p95_ms": summary["metrics"]["latency_p95_ms"],
                "latency_p99_ms": summary["metrics"]["latency_p99_ms"],
                "stages_ms": summary["metrics"]["latency_stages_ms"],
                "slow_requests": summary["metrics"]["slow_requests"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output / "error_analysis.md").write_text(
        _error_analysis(args.output / "raw.jsonl"), encoding="utf-8"
    )
    return summary


def main() -> int:
    args = parse_args()
    summary = asyncio.run(run(args))
    metrics = summary["metrics"]
    print(f"artifacts={args.output}")
    print(
        f"count={metrics['count']} answer_rate={metrics['answerable_answer_rate']:.4f} "
        f"citation_precision={metrics['citation_precision']:.4f} "
        f"citation_recall={metrics['citation_recall']:.4f} "
        f"refusal_accuracy={metrics['refusal_accuracy']:.4f} "
        f"p95_ms={metrics['latency_p95_ms']:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
