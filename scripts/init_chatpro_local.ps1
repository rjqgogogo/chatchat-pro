param(
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Bootstrap = Join-Path $PSScriptRoot "bootstrap_chatpro_windows.ps1"
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not $SkipInstall) {
    & $Bootstrap -InstallProject
}
if (-not (Test-Path $Python)) {
    throw "Python 3.11 virtual environment is missing."
}
Push-Location $RepoRoot
try {
    & $Python -m chatchat_pro init-local
    if ($LASTEXITCODE -ne 0) {
        throw "Local initialization failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
