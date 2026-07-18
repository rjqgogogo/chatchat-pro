# Windows local verification record

Date: 2026-07-18. Runtime: repository `.venv`, CPython 3.11.9, Windows.

Final evidence commit: `7f99a4d` (source, scripts, tests and referenced
benchmark artifacts).

| Gate | Result |
| --- | --- |
| `pytest libs/chatchat-server/tests/chatchat_pro -q` | 76 passed |
| `pytest libs/chatchat-server/tests -q` | 85 passed |
| ChatChat Pro Ruff gate | passed |
| `scripts/smoke_chatpro_local.ps1` | init, hidden launch, health, upload and FAISS retrieval passed |
| configured remote chat demo | SSE completed with `answered` final event and validated citation |
| `scripts/run_chatpro_benchmark.ps1` | 240 raw rows and summary generated |
| `scripts/run_chatpro_benchmark_v2.ps1` | 600 raw rows across four real-model systems |
| `scripts/run_chatpro_generation_benchmark.ps1 -PerCategory 2` | 12 DeepSeek-compatible SSE rows using Hybrid RRF contexts |
| `scripts/run_chatpro_load_smoke.ps1` | 4 uploads + 16 queries, zero failures, p50/p95 and RSS recorded |

The qa_v1 run at
[`benchmarks/runs/20260718-173211`](../../benchmarks/runs/20260718-173211/)
is retained as deterministic regression evidence. It records commit `0021ef5`,
while the real-model qa_v2 run records model IDs and the four-way configuration.
The repository scan found no tracked `.env`, database, runtime index, model
weight or credential value. External upstream model/database suites are
documented separately in [`TESTING.md`](TESTING.md).

The latest v2 retrieval evidence is
[`benchmarks/runs/v2-20260718-180107`](../../benchmarks/runs/v2-20260718-180107/),
and the generation evidence is
[`benchmarks/runs/generation-20260718-181607`](../../benchmarks/runs/generation-20260718-181607/).
Upload security tests cover bounded reads, MIME/signature checks and DOCX
archive limits. The local UI is served at `/chatpro` and covered by
`test_local_ui.py`.
The request-control tests cover local timeout and rate-limit responses; the
load summary is under `benchmarks/runs/load-20260718-180753/`.

The remaining deployment boundary is explicit: PostgreSQL, Redis, Milvus,
MinerU service deployment, Langfuse service, Nginx, TLS, backups and public
exposure remain M9 work.

## AutoDL M8.1 GPU final verification

Date: 2026-07-18 UTC. Branch: `feat/chatchat-pro-gpu-retrieval`. Verified source
commit: `22991c74327f515af77d28532a47cd06001d53f5` (this verification record is the
following documentation commit).

Environment evidence: Ubuntu 22.04 allocation, 25 CPU, 90 GiB cgroup memory,
RTX 5090 32 GiB, driver 580.76.05, compute capability 12.0, Python 3.11.15,
Torch 2.7.1+cu128/CUDA 12.8. `.env.chatpro` was mode 600 and only variable names
were inspected. FP16/BF16 4096-square matmul was finite; final GPU smoke left
8,519,680 allocated bytes after release.

| Gate/command | Direct result |
| --- | --- |
| source downloader | downloaded 0, checksum-verified 24, failed 0 |
| formal qa_v2 validator | valid 150, 23 QA-bearing sources |
| ChatChat Pro pytest | 98 passed, 10 dependency/upstream warnings |
| full local server pytest | 107 passed, 11 dependency/upstream warnings |
| Ruff including all M8.1 scripts | passed |
| shell syntax (`bash -n scripts/*.sh`) | passed |
| qa_v1 deterministic regression | 240 rows; Pro Recall/MRR 0.9583 (regression only, not quality claim) |
| CPU real-model smoke | pinned BGE-small revision, 2×512 finite CPU vectors offline |
| GPU smoke | RTX 5090 FP16/BF16 finite, no retained test tensor |
| final hot-cache retrieval reproduction | held-out Hit@5 0.9103, Recall@5 0.8269, MRR 0.7701, nDCG@5 0.7468, refusal 1.0000 |
| loopback service lifecycle | start/status/repeated start/stop/repeated stop/restart/stop passed |

The full-test gate initially failed collection because the isolated GPU profile
did not include upstream `langchain_core`/`langchain_openai` imports. Their
repository-pinned versions were added to `requirements-chatpro-gpu.txt`; the
server gate then passed repeatedly, including the final 107-test run with exact
`langchain-community==0.0.36`.

### Quality and statistical evidence

The frozen corpus/QA/split SHA-256 values are `08f285e6...a5a97`,
`9aff6390...7608` and `3a38fbc2...503b`. The server baseline reproduced full
150-row Hybrid RRF Hit@5/Recall@5/MRR/nDCG@5
`0.3538/0.3154/0.2273/0.2404`; English MiniLM lowered Hit@5 to 0.2615.
On the 90-row held-out test, original Hybrid was
`0.3974/0.3526/0.2438/0.2625` and final was
`0.9103/0.8269/0.7701/0.7468`. Hit@5 delta was +0.5128 with paired-bootstrap
95% CI `[0.3974, 0.6282]`. Final full-150 Hit@5/Recall@5/MRR/nDCG@5 were
`0.9000/0.8192/0.7713/0.7484`; false accept was zero and false refusal was one.

The selected 60-row real SSE run measured answerable answer rate 0.7800,
unanswerable refusal accuracy 1.0000, false accept/refusal rates 0.0000/0.2200,
citation precision/recall 0.5390/0.6400 and total p50/p95 3.342/14.885 seconds.
Citation precision missed the 0.70 objective. The top-three prompt-v2 run was
worse and remains committed as failed evidence. No LLM Judge was used; the
rule proxy is separately labelled.

### Performance, artifacts and boundaries

The selected performance run measured 7,311 embeddings in 9.039 s (808.8/s),
Gemma 30/50/100 candidate p50 311.7/511.0/1013.9 ms, and four 100-request
concurrency profiles with zero failures. Concurrency 1 p50/p95/p99 was
314/389/393 ms; concurrency 16 was 5048/5266/5306 ms. GPU utilization peaked
at 100%, `nvidia-smi` memory at 24,611 MiB, Torch allocation at 10.88 GB and
process max RSS at 12.21 GB. Real inference had no OOM; deterministic injection
verified two halvings to safe batch four and timeout classification.

Selected evidence directories:

- `benchmarks/runs/gpu-baseline-20260718-132645`;
- `benchmarks/runs/gpu-chunk-ablation-20260718-154100`;
- `benchmarks/runs/gpu-final-gemma-20260718-145833`;
- `benchmarks/runs/generation-gpu-final-20260718-150147`;
- `benchmarks/runs/gpu-performance-20260718-153341`;
- `/root/autodl-tmp/chatpro-runtime/gpu-final-repro-20260718` (final hot rerun).

The final tracked scan found zero credential-shaped values. No new `.env`,
database, index or model-weight file and no new file over 10 MiB was added;
the repository's pre-existing upstream `docker/data.tar.gz` is 29.6 MB. The
local private `.env.chatpro`, weights, caches, full 14 MB regenerable retrieval
raw files, indexes and service logs remain untracked. The GPU service was
stopped and no loopback listener remained.

Known limits: document-title leakage affects this QA set; exact IDs can
underestimate equivalent evidence; Portuguese OCR, cover/TOC/table and
multi-source questions still fail; four held-out candidates miss expected
evidence; citation precision remains below target. Public deployment,
PostgreSQL/Redis/Milvus/MinerU/Langfuse services, Nginx, TLS and backups remain
M9 and were not performed.

## AutoDL M8.2 final verification

Date: 2026-07-19 UTC. Main evidence commit: `95ae0b00`; final rejected
source-bound ablation: `76d8b7c2`. Source/defaults commit: `f424b6b5`.

| Gate | Result |
| --- | --- |
| ChatChat Pro tests | 134 passed |
| full server tests | 143 passed |
| Ruff and `git diff --check` | passed |
| Bash syntax | passed |
| PowerShell parser | unavailable on AutoDL; prior Windows evidence retained |
| formal qa_v2 validation | valid 150, all category counts passed |
| qa_v1 deterministic regression | 120 examples completed in a fresh runtime run |
| GPU smoke | RTX 5090 FP16/BF16 finite |
| frozen retrieval rerun | Hit@5 0.9103, MRR 0.7701 |
| generation scale | 60 paired plus 150 uncached real SSE rows |
| retrieval concurrency | 1/4/8/16 x 100, zero failures in every profile |
| staged evidence secret scan | passed |

Fixed60 exact citation precision/recall was `0.6257/0.6600`, answerable answer
rate `0.9400`, false refusal `0.0600`, refusal accuracy `1.0000` and p95
`7.138 s`. Full150 was `0.6699/0.6769`, `0.9385`, `0.0615`, `1.0000` and
`5.532 s`. Citation precision remained below 0.70; all other stated M8.2
quality/latency/retrieval targets passed. See
[`GENERATION_QUALITY_M8_2.md`](GENERATION_QUALITY_M8_2.md).
