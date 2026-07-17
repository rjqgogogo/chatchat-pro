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
    # Upstream pins pandas 1.3.x, for which PyPI has no CPython 3.11 wheel.
    # The local-lite profile installs the editable source without legacy/GUI
    # extras; milestone-specific runtime dependencies are installed explicitly.
    & $VenvPython -m pip install --no-deps -e (Join-Path $RepoRoot "libs\chatchat-server")
    & $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements-chatpro-local-lite.txt")
}

& $VenvPython --version
Write-Output "ChatChat Pro environment: $VenvPython"
