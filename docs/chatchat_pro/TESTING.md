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

## AutoDL opt-in matrix

```bash
source scripts/activate_chatpro_autodl.sh
python -m pytest libs/chatchat-server/tests/chatchat_pro -q
python -m pytest libs/chatchat-server/tests -q
python -m ruff check libs/chatchat-server/chatchat_pro libs/chatchat-server/tests/chatchat_pro
python scripts/validate_chatpro_qa_v2.py
python scripts/smoke_chatpro_gpu.py
python scripts/run_chatpro_chunk_ablation.py --output benchmarks/runs/gpu-chunk-ablation-NEW
python scripts/run_chatpro_gpu_benchmark.py --output benchmarks/runs/gpu-final-NEW
python scripts/run_chatpro_gpu_performance.py
```

CUDA/model tests remain opt-in; deterministic units inject OOM, timeout,
non-OOM model failure, cache behavior, multilingual fallback and worker-load
timing. A real run additionally validates pinned snapshot reuse, BF16 inference,
GPU memory, 100 requests at each concurrency and service restart. Warnings from
pydantic-settings, HTTPX TestClient and FAISS dependencies are reported, not
suppressed.

## M8.2 final matrix

M8.2 added typed-claim parsing/repair, allowlist denominators, claim audit,
alignment strict rules, context packing, sufficiency calibration, retry/deadline,
paired bootstrap and frozen-M8.1 regression tests. The final AutoDL gate is
134 ChatChat Pro tests and 143 full server tests, with Ruff passing.

Real evidence is intentionally outside unit assertions:

```bash
python scripts/run_chatpro_gpu_generation.py --selection dev ...
python scripts/run_chatpro_gpu_generation.py --selection fixed60 ...
python scripts/run_chatpro_gpu_generation.py --selection all ...
python scripts/compare_chatpro_generation_runs.py ...
```

The authoritative run does not read the response cache. Tests verify formulas
and invariants; no target metric is hard-coded as a passing assertion.
