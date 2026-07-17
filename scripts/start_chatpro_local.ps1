param(
    [string]$HostName = "127.0.0.1",
    [int]$Port = 7861,
    [switch]$OfflineModels
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Run scripts\init_chatpro_local.ps1 first."
}
if ($OfflineModels) {
    $env:CHATPRO_FORCE_LOCAL_EMBEDDING = "true"
    $env:CHATPRO_FORCE_LOCAL_CHAT = "true"
}
Push-Location $RepoRoot
try {
    & $Python -m chatchat_pro serve --host $HostName --port $Port
}
finally {
    Pop-Location
}
