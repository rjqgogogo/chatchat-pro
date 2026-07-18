param(
    [int]$PerCategory = 3,
    [string]$OutputRoot = "",
    [string]$Proxy = "",
    [string]$RetrievalRaw = "",
    [double]$MaxCostUsd = 0,
    [double]$CostPer1KToken = 0,
    [string]$ResumeRun = "",
    [switch]$LocalOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run scripts/bootstrap_chatpro_windows.ps1 first." }
if (-not $OutputRoot) { $OutputRoot = Join-Path $RepoRoot "benchmarks\runs" }
if ($ResumeRun) {
    $RunDir = (Resolve-Path $ResumeRun).Path
    $Resume = $true
}
else {
    $RunDir = Join-Path $OutputRoot ("generation-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
    $Resume = $false
}
if (-not $RetrievalRaw) {
    $latestRetrievalRun = Get-ChildItem (Join-Path $RepoRoot "benchmarks\runs") `
        -Directory -Filter "v2-*" | Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $latestRetrievalRun) {
        throw "Run scripts/run_chatpro_benchmark_v2.ps1 before generation evaluation."
    }
    $RetrievalRaw = Join-Path $latestRetrievalRun.FullName "raw.jsonl"
}
$env:CHATPRO_GENERATION_RUN_DIR = $RunDir
$env:CHATPRO_GENERATION_PER_CATEGORY = "$PerCategory"
$env:CHATPRO_GENERATION_RETRIEVAL_RAW = $RetrievalRaw
$env:CHATPRO_GENERATION_RESUME = if ($Resume) { "true" } else { "false" }
$env:CHATPRO_GENERATION_MAX_COST_USD = "$MaxCostUsd"
$env:CHATPRO_GENERATION_COST_PER_1K = "$CostPer1KToken"
$env:CHATPRO_GENERATION_LOCAL_ONLY = if ($LocalOnly) { "true" } else { "false" }
if ($Proxy) {
    $env:HTTP_PROXY = $Proxy
    $env:HTTPS_PROXY = $Proxy
    $env:CHATPRO_GENERATION_PROXY = "true"
}
else {
    $env:CHATPRO_GENERATION_PROXY = "false"
}
Push-Location $RepoRoot
try {
    @'
import asyncio
import json
import os
import hashlib
from pathlib import Path

import httpx

from chatchat_pro.config.settings import get_settings
from chatchat_pro.evaluation.dataset_v2 import load_corpus_v2, load_qa_v2
from chatchat_pro.evaluation.generation_benchmark import evaluate_generation, select_subset
from chatchat_pro.models.openai import LocalEvidenceChatClient, OpenAIChatClient

root = Path.cwd()
settings = get_settings()
key = settings.llm_api_key.get_secret_value()
local_only = os.environ["CHATPRO_GENERATION_LOCAL_ONLY"] == "true"
if not local_only and settings.llm_base_url and key and settings.chat_model:
    client = httpx.AsyncClient(
        timeout=120,
        trust_env=os.environ["CHATPRO_GENERATION_PROXY"] == "true",
    )
    model = OpenAIChatClient(
        settings.llm_base_url,
        key,
        model=settings.chat_model,
        client=client,
    )
    model_id = settings.chat_model
else:
    model = LocalEvidenceChatClient()
    model_id = "local-evidence-demo"
examples = select_subset(
    load_qa_v2(root / "benchmarks/datasets/qa_v2.jsonl"),
    int(os.environ["CHATPRO_GENERATION_PER_CATEGORY"]),
)
retrieval_raw = Path(os.environ["CHATPRO_GENERATION_RETRIEVAL_RAW"])
retrieval_rows = {}
with retrieval_raw.open("r", encoding="utf-8") as stream:
    for line in stream:
        row = json.loads(line)
        if row.get("system") == "hybrid_rrf":
            retrieval_rows[row["example_id"]] = row
summary = asyncio.run(evaluate_generation(
    examples,
    load_corpus_v2(root / "benchmarks/datasets/corpus_v2.jsonl"),
    model,
    output_dir=Path(os.environ["CHATPRO_GENERATION_RUN_DIR"]),
    model_id=model_id,
    dataset_path=root / "benchmarks/datasets/qa_v2.jsonl",
    retrieval_rows=retrieval_rows,
    retrieval_system="hybrid_rrf",
    resume=os.environ["CHATPRO_GENERATION_RESUME"] == "true",
    max_cost_usd=float(os.environ["CHATPRO_GENERATION_MAX_COST_USD"]),
    cost_per_1k_tokens=float(os.environ["CHATPRO_GENERATION_COST_PER_1K"]),
))
summary["retrieval"] = {
    "raw_path": retrieval_raw.as_posix(),
    "raw_sha256": hashlib.sha256(retrieval_raw.read_bytes()).hexdigest(),
    "row_count": len(retrieval_rows),
}
Path(os.environ["CHATPRO_GENERATION_RUN_DIR"]).joinpath("summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
'@ | & $Python -
    if ($LASTEXITCODE -ne 0) { throw "Generation benchmark failed with exit code $LASTEXITCODE" }
}
finally { Pop-Location }
Write-Output "Generation artifacts: $RunDir"
