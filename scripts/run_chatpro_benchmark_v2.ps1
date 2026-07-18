param(
    [int]$TopK = 5,
    [int]$CandidateLimit = 30,
    [string]$OutputRoot = "",
    [string]$EmbeddingModel = "",
    [string]$RerankerModel = "",
    [string]$Proxy = "",
    [int]$EmbeddingBatchSize = 512
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Run scripts/bootstrap_chatpro_windows.ps1 first."
}
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $RepoRoot "benchmarks\runs"
}
$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$RunDir = Join-Path $OutputRoot ("v2-" + $Timestamp)
$CachePath = Join-Path $RepoRoot "data\chatpro\benchmark_v2_embeddings.npz"

# Proxy is an optional process setting; its value is never echoed.
if ($Proxy) {
    $env:HTTP_PROXY = $Proxy
    $env:HTTPS_PROXY = $Proxy
}
$env:CHATPRO_BENCHMARK_RUN_DIR = $RunDir
$env:CHATPRO_BENCHMARK_CACHE_PATH = $CachePath
$env:CHATPRO_BENCHMARK_TOP_K = "$TopK"
$env:CHATPRO_BENCHMARK_CANDIDATE_LIMIT = "$CandidateLimit"
$env:CHATPRO_BENCHMARK_EMBEDDING_BATCH_SIZE = "$EmbeddingBatchSize"
if ($EmbeddingModel) {
    $env:CHATPRO_BENCHMARK_EMBEDDING_MODEL = $EmbeddingModel
}
if ($RerankerModel) {
    $env:CHATPRO_BENCHMARK_RERANKER_MODEL = $RerankerModel
}

Push-Location $RepoRoot
try {
    @'
import asyncio
import json
import os
from pathlib import Path

from chatchat_pro.config.settings import get_settings
from chatchat_pro.evaluation.benchmark_v2 import BenchmarkV2Config, run_benchmark_v2
from chatchat_pro.models.real import LocalCrossEncoderReranker, LocalSentenceTransformerEmbedding

root = Path.cwd()
settings = get_settings()
embedding_model = os.getenv("CHATPRO_BENCHMARK_EMBEDDING_MODEL") or settings.local_embedding_model
reranker_model = os.getenv("CHATPRO_BENCHMARK_RERANKER_MODEL") or settings.local_rerank_model
embedder = LocalSentenceTransformerEmbedding(
    embedding_model,
    device="cpu",
    batch_size=64,
    cache_dir=settings.local_model_cache_dir,
)
reranker = LocalCrossEncoderReranker(
    reranker_model,
    device="cpu",
    batch_size=32,
    cache_dir=settings.local_model_cache_dir,
)
config = BenchmarkV2Config(
    corpus_path=root / "benchmarks/datasets/corpus_v2.jsonl",
    dataset_path=root / "benchmarks/datasets/qa_v2.jsonl",
    output_dir=Path(os.environ["CHATPRO_BENCHMARK_RUN_DIR"]),
    dataset_version="qa_v2",
    top_k=int(os.environ["CHATPRO_BENCHMARK_TOP_K"]),
    candidate_limit=int(os.environ["CHATPRO_BENCHMARK_CANDIDATE_LIMIT"]),
    embedding_batch_size=int(os.environ["CHATPRO_BENCHMARK_EMBEDDING_BATCH_SIZE"]),
    embedding_model=embedding_model,
    reranker_model=reranker_model,
    embedding_cache_path=Path(os.environ["CHATPRO_BENCHMARK_CACHE_PATH"]),
)
summary = asyncio.run(run_benchmark_v2(config, embedder, reranker))
print(json.dumps(summary, ensure_ascii=False, indent=2))
'@ | & $Python -
    if ($LASTEXITCODE -ne 0) {
        throw "ChatChat Pro v2 benchmark failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Output "Benchmark artifacts: $RunDir"
