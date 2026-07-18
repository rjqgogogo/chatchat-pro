"""Compare structure-aware chunk sizes on dev without consulting held-out test."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.evaluation.dataset_v2 import load_corpus_v2, load_qa_v2  # noqa: E402
from chatchat_pro.models.gpu import (  # noqa: E402
    GPUModelSpec,
    GPUSentenceTransformerEmbedding,
)


BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def _normalized(value: str) -> str:
    return "".join(value.casefold().split())


def evidence_metrics(example: Any, retrieved: list[Any]) -> tuple[bool, float, bool]:
    if not example.answerable:
        return False, 0.0, False
    matched = 0
    for span in example.evidence_spans:
        quote = _normalized(span.quote)
        if any(
            item.document_id == span.document_id
            and (quote in _normalized(item.text) or _normalized(item.text) in quote)
            for item in retrieved
        ):
            matched += 1
    document_hit = bool(
        set(example.source_document_ids) & {item.document_id for item in retrieved}
    )
    return matched > 0, matched / len(example.evidence_spans), document_hit


async def run(args: argparse.Namespace) -> dict[str, Any]:
    split = {
        row["example_id"]: row["split"]
        for row in map(json.loads, args.split.read_text(encoding="utf-8").splitlines())
    }
    dev = [item for item in load_qa_v2(args.qa) if split[item.id] == "dev" and item.answerable]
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
    query_matrix = np.asarray(
        await embedder.embed_queries([item.question for item in dev]), dtype="float32"
    )
    configurations = []
    for max_chars, overlap in args.config:
        corpus_path = args.runtime / f"corpus-v2-{max_chars}-{overlap}.jsonl"
        if not corpus_path.is_file():
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/build_chatpro_corpus_v2.py"),
                    "--output",
                    str(corpus_path),
                    "--max-chars",
                    str(max_chars),
                    "--overlap-chars",
                    str(overlap),
                ],
                cwd=ROOT,
                check=True,
            )
        corpus = load_corpus_v2(corpus_path)
        texts = [
            f"Document: {item.title}\nSection: {item.section}\nType: {item.kind}\n{item.text}"
            for item in corpus
        ]
        started = time.perf_counter()
        matrix = np.asarray(await embedder.embed_documents(texts), dtype="float32")
        embedding_ms = (time.perf_counter() - started) * 1000
        hits = recalls = document_hits = 0.0
        rows = []
        for index, example in enumerate(dev):
            positions = np.argsort(-(matrix @ query_matrix[index]), kind="stable")[:5]
            retrieved = [corpus[int(position)] for position in positions]
            hit, recall, document_hit = evidence_metrics(example, retrieved)
            hits += float(hit)
            recalls += recall
            document_hits += float(document_hit)
            rows.append(
                {
                    "example_id": example.id,
                    "evidence_hit_at_5": hit,
                    "evidence_recall_at_5": recall,
                    "document_hit_at_5": document_hit,
                    "retrieved_chunk_ids": [item.chunk_id for item in retrieved],
                }
            )
        configurations.append(
            {
                "max_chars": max_chars,
                "overlap_chars": overlap,
                "chunk_count": len(corpus),
                "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
                "dev_answerable_count": len(dev),
                "evidence_hit_at_5": hits / len(dev),
                "evidence_recall_at_5": recalls / len(dev),
                "document_hit_at_5": document_hits / len(dev),
                "embedding_time_ms": embedding_ms,
                "rows": rows,
            }
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "selection_scope": "dev-only",
        "metric": "source-scoped normalized evidence-span containment",
        "model": {"id": embedder.model_id, "revision": embedder.revision, "dtype": "bfloat16"},
        "configurations": configurations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa", type=Path, default=ROOT / "benchmarks/datasets/qa_v2.jsonl")
    parser.add_argument("--split", type=Path, default=ROOT / "benchmarks/datasets/qa_v2_split.jsonl")
    parser.add_argument("--runtime", type=Path, default=Path("/root/autodl-tmp/chatpro-runtime/chunk-ablation"))
    parser.add_argument("--model-cache", type=Path, default=Path("/root/autodl-tmp/model-cache/huggingface"))
    parser.add_argument("--config", type=int, nargs=2, action="append", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.config = args.config or [(400, 80), (600, 100), (800, 100)]
    args.runtime.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(run(args))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Dev-only chunk configuration ablation",
        "",
        "| max/overlap | Chunks | Evidence Hit@5 | Evidence Recall@5 | Document Hit@5 | Embed ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["configurations"]:
        lines.append(
            f"| {row['max_chars']}/{row['overlap_chars']} | {row['chunk_count']} | "
            f"{row['evidence_hit_at_5']:.4f} | {row['evidence_recall_at_5']:.4f} | "
            f"{row['document_hit_at_5']:.4f} | {row['embedding_time_ms']:.1f} |"
        )
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
