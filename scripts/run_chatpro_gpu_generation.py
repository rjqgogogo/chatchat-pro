"""Evaluate at least 60 real SSE answers using final GPU retrieval contexts."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.config.settings import get_settings  # noqa: E402
from chatchat_pro.evaluation.dataset_v2 import (  # noqa: E402
    load_corpus_v2,
    load_qa_v2,
)
from chatchat_pro.evaluation.generation_benchmark import (  # noqa: E402
    evaluate_generation,
    select_subset,
)
from chatchat_pro.models.openai import OpenAIChatClient  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-cost-usd", type=float, default=5.0)
    parser.add_argument("--cost-per-1k-tokens", type=float, default=0.002)
    return parser.parse_args()


async def run(args: argparse.Namespace) -> dict[str, object]:
    settings = get_settings()
    if not (
        settings.llm_base_url
        and settings.llm_api_key.get_secret_value()
        and settings.chat_model
    ):
        raise RuntimeError("Configured DeepSeek-compatible chat settings are required")
    retrieval_rows: dict[str, dict[str, object]] = {}
    with args.retrieval_raw.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("system") != "final_full":
                continue
            row["retrieved_chunk_ids"] = row["retrieved_chunk_ids"][: args.top_k]
            row["scores"] = row["scores"][: args.top_k]
            retrieval_rows[row["example_id"]] = row
    dataset_path = REPOSITORY_ROOT / "benchmarks/datasets/qa_v2.jsonl"
    corpus_path = REPOSITORY_ROOT / "benchmarks/datasets/corpus_v2.jsonl"
    examples = select_subset(load_qa_v2(dataset_path), args.per_category)
    client = httpx.AsyncClient(timeout=180, trust_env=True)
    model = OpenAIChatClient(
        settings.llm_base_url,
        settings.llm_api_key.get_secret_value(),
        model=settings.chat_model,
        client=client,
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
            retrieval_system="final_full-gemma",
            resume=args.resume,
            max_cost_usd=args.max_cost_usd,
            cost_per_1k_tokens=args.cost_per_1k_tokens,
        )
    finally:
        await client.aclose()
    summary["retrieval"] = {
        "raw_path": args.retrieval_raw.as_posix(),
        "raw_sha256": hashlib.sha256(args.retrieval_raw.read_bytes()).hexdigest(),
        "row_count": len(retrieval_rows),
        "top_k": args.top_k,
    }
    summary["run"] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "transport": "real-openai-compatible-sse",
        "proxy_enabled": any(
            os.getenv(name)
            for name in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
        f"refusal_accuracy={metrics['refusal_accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
