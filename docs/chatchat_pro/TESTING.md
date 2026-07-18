# Local test matrix

The deterministic Windows local-lite gate is:

```powershell
.\.venv\Scripts\python.exe -m pytest libs/chatchat-server/tests -q
.\.venv\Scripts\python.exe -m ruff check libs/chatchat-server/chatchat_pro libs/chatchat-server/tests/chatchat_pro
.\scripts\run_chatpro_benchmark.ps1
.\scripts\run_chatpro_benchmark_v2.ps1
```

The first command includes upstream import/MCP unit tests and all ChatChat Pro
unit plus local API integration tests. Upstream also stores live API, remote
model, transformer-weight, Milvus and PostgreSQL scripts inside the same test
tree without dependency markers. Local-lite excludes those external profiles at
collection time. After provisioning their services, opt in with:

```powershell
$env:CHATPRO_RUN_UPSTREAM_EXTERNAL = "1"
.\.venv\Scripts\python.exe -m pytest libs/chatchat-server/tests -q
```

This split keeps the required local gate independent of model downloads and
external infrastructure while retaining an explicit full-profile path.

The v2 benchmark uses the real CPU embedding and reranker adapters and writes
four-way retrieval evidence. The first run downloads no model when the cache
configured by `.env.chatpro` already contains the pinned model IDs.
