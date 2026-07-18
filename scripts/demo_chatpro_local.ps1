param(
    [string]$BaseUrl = "http://127.0.0.1:7861"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$env:CHATPRO_DEMO_TOKEN = (& $Python -m chatchat_pro issue-demo-token).Trim()
$env:CHATPRO_DEMO_BASE_URL = $BaseUrl
Push-Location $RepoRoot
try {
    @'
import os
from pathlib import Path

import httpx

base = os.environ["CHATPRO_DEMO_BASE_URL"]
headers = {"Authorization": f"Bearer {os.environ['CHATPRO_DEMO_TOKEN']}"}
sample = Path("data/chatpro/demo/employee_handbook.md")
with httpx.Client(timeout=120, trust_env=False) as client:
    with sample.open("rb") as stream:
        upload = client.post(
            f"{base}/api/chatpro/v1/knowledge-bases/demo/documents",
            headers=headers,
            files={"file": (sample.name, stream, "text/markdown")},
        )
    upload.raise_for_status()
    with client.stream(
        "POST",
        f"{base}/api/chatpro/v1/chat/stream",
        headers=headers,
        json={
            "query": "\u5bc6\u7801\u91cd\u7f6e\u9a8c\u8bc1\u7801\u6709\u6548\u671f\u591a\u4e45\uff1f",
            "tenant_id": "local",
            "knowledge_base_id": "demo",
            "top_k": 3,
        },
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                print(line)
'@ | & $Python -
}
finally {
    Remove-Item Env:CHATPRO_DEMO_TOKEN -ErrorAction SilentlyContinue
    Pop-Location
}
