param(
    [int]$PerCategory = 3,
    [string]$OutputRoot = "",
    [string]$Proxy = "",
    [switch]$LocalOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run scripts/bootstrap_chatpro_windows.ps1 first." }
if (-not $OutputRoot) { $OutputRoot = Join-Path $RepoRoot "benchmarks\runs" }
$RunDir = Join-Path $OutputRoot ("generation-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
$env:CHATPRO_GENERATION_RUN_DIR = $RunDir
$env:CHATPRO_GENERATION_PER_CATEGORY = "$PerCategory"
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
summary = asyncio.run(evaluate_generation(
    examples,
    load_corpus_v2(root / "benchmarks/datasets/corpus_v2.jsonl"),
    model,
    output_dir=Path(os.environ["CHATPRO_GENERATION_RUN_DIR"]),
    model_id=model_id,
    dataset_path=root / "benchmarks/datasets/qa_v2.jsonl",
))
print(json.dumps(summary, ensure_ascii=False, indent=2))
'@ | & $Python -
    if ($LASTEXITCODE -ne 0) { throw "Generation benchmark failed with exit code $LASTEXITCODE" }
}
finally { Pop-Location }
Write-Output "Generation artifacts: $RunDir"
