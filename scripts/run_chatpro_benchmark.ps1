param(
    [int]$TopK = 5,
    [string]$OutputRoot = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Run scripts\bootstrap_chatpro_windows.ps1 first."
}
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $RepoRoot "benchmarks\runs"
}
$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$RunDir = Join-Path $OutputRoot $Timestamp

$env:CHATPRO_BENCHMARK_RUN_DIR = $RunDir
$env:CHATPRO_BENCHMARK_TOP_K = "$TopK"
@'
import json
import os
from pathlib import Path

from chatchat_pro.evaluation.runner import BenchmarkConfig, run_benchmark

root = Path.cwd()
summary = run_benchmark(BenchmarkConfig(
    dataset_path=root / "benchmarks/datasets/qa_v1.jsonl",
    corpus_path=root / "benchmarks/datasets/corpus_v1.jsonl",
    output_dir=Path(os.environ["CHATPRO_BENCHMARK_RUN_DIR"]),
    dataset_version="qa_v1",
    top_k=int(os.environ["CHATPRO_BENCHMARK_TOP_K"]),
))
print(json.dumps(summary, ensure_ascii=False, indent=2))
'@ | & $Python -

if ($LASTEXITCODE -ne 0) {
    throw "ChatChat Pro benchmark failed with exit code $LASTEXITCODE"
}
$ReportDir = Join-Path $RepoRoot "benchmarks\reports"
New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $RunDir "error_analysis.md") `
    -Destination (Join-Path $ReportDir "error_analysis.md") -Force
Write-Output "Benchmark artifacts: $RunDir"
