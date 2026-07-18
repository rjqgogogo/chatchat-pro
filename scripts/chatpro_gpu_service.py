"""Loopback-only GPU inference service for the opt-in AutoDL profile."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs/chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.models.gpu import (  # noqa: E402
    GPULLMReranker,
    GPUModelSpec,
    GPUSentenceTransformerEmbedding,
)


BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
GEMMA_REVISION = "1787044f8b6fb740a9de4557c3a12377f84d9e17"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=128)
    kind: str = Field(default="query", pattern="^(query|passage)$")


class RerankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4096)
    passages: list[str] = Field(min_length=1, max_length=100)


def _cache_dir() -> Path:
    return Path(
        os.environ.get(
            "HF_HOME", "/root/autodl-tmp/model-cache/huggingface"
        )
    ).resolve()


def _models() -> tuple[GPUSentenceTransformerEmbedding, GPULLMReranker]:
    cache = _cache_dir()
    embedder = GPUSentenceTransformerEmbedding(
        GPUModelSpec(
            model_id="BAAI/bge-m3",
            revision=BGE_M3_REVISION,
            dtype="bfloat16",
            batch_size=64,
            max_length=1024,
        ),
        cache_dir=cache,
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
        cache_dir=cache,
    )
    return embedder, reranker


def create_app(*, preload: bool = True) -> FastAPI:
    """Create a typed service; model imports and loads remain GPU-profile only."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if preload:
            embedder, reranker = _models()
            await embedder.embed_queries(["ChatChat Pro GPU readiness probe"])
            app.state.embedder = embedder
            app.state.reranker = reranker
            app.state.model_loaded = True
        yield

    app = FastAPI(title="ChatChat Pro GPU Loopback", version="0.1.0", lifespan=lifespan)
    app.state.model_loaded = False
    app.state.embedder = None
    app.state.reranker = None
    app.state.gpu_lock = asyncio.Lock()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "profile": "autodl-gpu",
            "loopback_only": True,
            "model_loaded": bool(app.state.model_loaded),
            "embedding": {"id": "BAAI/bge-m3", "revision": BGE_M3_REVISION},
            "reranker": {
                "id": "BAAI/bge-reranker-v2-gemma",
                "revision": GEMMA_REVISION,
                "load_policy": "lazy",
            },
        }

    @app.post("/v1/embed")
    async def embed(request: EmbedRequest) -> dict[str, Any]:
        if app.state.embedder is None:
            raise HTTPException(status_code=503, detail="GPU model is not loaded")
        async with app.state.gpu_lock:
            if request.kind == "query":
                vectors = await app.state.embedder.embed_queries(request.texts)
            else:
                vectors = await app.state.embedder.embed_documents(request.texts)
        return {"count": len(vectors), "dimension": len(vectors[0]), "vectors": vectors}

    @app.post("/v1/rerank")
    async def rerank(request: RerankRequest) -> dict[str, Any]:
        if app.state.reranker is None:
            raise HTTPException(status_code=503, detail="GPU model is not configured")
        async with app.state.gpu_lock:
            scores = await app.state.reranker.rerank(request.query, request.passages)
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        return {"scores": scores, "order": order}

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8811)
    parser.add_argument("--no-preload", action="store_true")
    args = parser.parse_args()
    if args.host not in LOOPBACK_HOSTS:
        parser.error("M8.1 GPU service is loopback-only; public deployment belongs to M9")
    import uvicorn

    uvicorn.run(create_app(preload=not args.no_preload), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
