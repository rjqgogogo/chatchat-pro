param(
    [int]$Port = 17861
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$BaseUrl = "http://127.0.0.1:$Port"
& (Join-Path $PSScriptRoot "init_chatpro_local.ps1") -SkipInstall

$env:CHATPRO_FORCE_LOCAL_EMBEDDING = "true"
$env:CHATPRO_FORCE_LOCAL_CHAT = "true"
$LogDir = Join-Path $RepoRoot "data\chatpro\smoke"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$server = Start-Process -FilePath $Python `
    -ArgumentList @("-m", "chatchat_pro", "serve", "--host", "127.0.0.1", "--port", "$Port") `
    -WorkingDirectory $RepoRoot -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $LogDir "server.stdout.log") `
    -RedirectStandardError (Join-Path $LogDir "server.stderr.log")

try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try {
            & (Join-Path $PSScriptRoot "check_chatpro_health.ps1") -BaseUrl $BaseUrl | Out-Null
            $ready = $true
            break
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) {
        throw "Local server did not become ready within 15 seconds."
    }
    $env:CHATPRO_SMOKE_TOKEN = (& $Python -m chatchat_pro issue-demo-token).Trim()
    $env:CHATPRO_SMOKE_BASE_URL = $BaseUrl
    @'
import json
import os
from pathlib import Path

import httpx

base = os.environ["CHATPRO_SMOKE_BASE_URL"]
headers = {"Authorization": f"Bearer {os.environ['CHATPRO_SMOKE_TOKEN']}"}
sample = Path("data/chatpro/demo/employee_handbook.md")
with httpx.Client(timeout=30, trust_env=False) as client:
    with sample.open("rb") as stream:
        upload = client.post(
            f"{base}/api/chatpro/v1/knowledge-bases/demo/documents",
            headers=headers,
            files={"file": (sample.name, stream, "text/markdown")},
        )
    upload.raise_for_status()
    retrieval = client.post(
        f"{base}/api/chatpro/v1/retrieve",
        headers=headers,
        json={
            "query": "密码验证码有效期多久",
            "tenant_id": "local",
            "knowledge_base_id": "demo",
            "top_k": 3,
        },
    )
    retrieval.raise_for_status()
    payload = retrieval.json()
    if not payload["contexts"]:
        raise RuntimeError("Smoke retrieval returned no contexts")
    print(json.dumps({
        "status": "ok",
        "document_id": upload.json()["document_id"],
        "citation_id": payload["contexts"][0]["citation"]["citation_id"],
    }, ensure_ascii=False))
'@ | & $Python -
    if ($LASTEXITCODE -ne 0) {
        throw "Local smoke request failed with exit code $LASTEXITCODE"
    }
}
finally {
    Remove-Item Env:CHATPRO_SMOKE_TOKEN -ErrorAction SilentlyContinue
    if ($null -ne $server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id
        $server.WaitForExit()
    }
}
