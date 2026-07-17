# Baseline audit

Date: 2026-07-18

## Upstream

- Repository: `chatchat-space/Langchain-Chatchat`
- Local branch: `feat/chatchat-pro`
- Remote: `upstream`
- License file: Apache License 2.0
- Server package: `libs/chatchat-server`
- Server version: `0.3.1.3`
- Declared Python range: `>=3.10,<3.12`

## Development machine

- CPU: Intel Core i5-9300H, 4 cores / 8 threads
- RAM: 15.9 GB
- GPU: NVIDIA GTX 1650, 4 GB VRAM
- Free disk: C 61 GB, D 194 GB
- Python: 3.11.9 virtual environment created at `.venv`
- Docker: not installed
- WSL: Windows component exists; no usable distribution was detected
- Proxy: `127.0.0.1:7897` reachable during bootstrap

## Suitability

The machine is suitable for the local-lite profile: remote LLM APIs, SQLite,
FAISS/Chroma, BM25, unit tests and API development. It is not the target for
running a large LLM, BGE-M3, a large reranker, MinerU, Milvus and a full
observability stack simultaneously.

Use a VPS or hosted services for the full profile and public demo.

## Baseline limitations

1. Upstream pins an older LangChain/FastAPI stack. ChatChat Pro keeps adapters
   at extension boundaries instead of performing a framework-wide migration.
2. The upstream `pandas ~1.3.0` constraint has no Python 3.11 wheel. The
   local-lite bootstrap installs the server editable package first and installs
   Python 3.11-compatible runtime/test dependencies explicitly; spreadsheet
   loaders are outside the import-only baseline.
3. Upstream configuration and vector-store adapters should be wrapped rather
   than replaced wholesale.
4. MinerU, Milvus and Langfuse remain optional so imports and local tests do not
   require external services.

## Reproduction

```powershell
.\scripts\bootstrap_chatpro_windows.ps1 -InstallProject
.\.venv\Scripts\python.exe -m chatchat_pro doctor
.\.venv\Scripts\python.exe -m pytest libs/chatchat-server/tests/chatchat_pro/test_m0_baseline.py -q
```

The doctor command performs import-only checks and does not load
`.env.chatpro`; no model key is needed.
