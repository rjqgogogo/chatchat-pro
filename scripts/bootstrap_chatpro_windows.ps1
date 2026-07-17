param(
    [switch]$InstallProject
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    py -3.11 -m venv (Join-Path $RepoRoot ".venv")
}

& $VenvPython -m pip install --upgrade pip setuptools wheel

if ($InstallProject) {
    & $VenvPython -m pip install -e (Join-Path $RepoRoot "libs\chatchat-server")
    & $VenvPython -m pip install pytest pytest-asyncio ruff
}

& $VenvPython --version
Write-Output "ChatChat Pro environment: $VenvPython"

