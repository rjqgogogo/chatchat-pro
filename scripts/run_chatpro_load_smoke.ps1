param(
    [string]$BaseUrl = "http://127.0.0.1:7861",
    [int]$Uploads = 4,
    [int]$Queries = 16,
    [int]$Concurrency = 8,
    [int]$ServerPid = 0,
    [string]$OutputRoot = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run scripts/bootstrap_chatpro_windows.ps1 first." }
if (-not $ServerPid) {
    $connection = Get-NetTCPConnection -LocalPort ([uri]$BaseUrl).Port -State Listen |
        Select-Object -First 1
    if (-not $connection) { throw "No local server is listening at $BaseUrl." }
    $ServerPid = $connection.OwningProcess
}
if (-not $OutputRoot) { $OutputRoot = Join-Path $RepoRoot "benchmarks\runs" }
$RunDir = Join-Path $OutputRoot ("load-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
$Output = Join-Path $RunDir "summary.json"
$env:CHATPRO_LOAD_TOKEN = (& $Python -m chatchat_pro issue-demo-token).Trim()
Push-Location $RepoRoot
try {
    & $Python scripts/chatpro_load_smoke.py `
        --base-url $BaseUrl `
        --server-pid $ServerPid `
        --uploads $Uploads `
        --queries $Queries `
        --concurrency $Concurrency `
        --output $Output
    if ($LASTEXITCODE -ne 0) { throw "Local load smoke failed with exit code $LASTEXITCODE" }
}
finally {
    Remove-Item Env:CHATPRO_LOAD_TOKEN -ErrorAction SilentlyContinue
    Pop-Location
}
Write-Output "Load artifacts: $RunDir"
