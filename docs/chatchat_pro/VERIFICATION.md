# Windows local verification record

Date: 2026-07-18. Runtime: repository `.venv`, CPython 3.11.9, Windows.

Final evidence commit: `638aeb0` (source, scripts, tests and referenced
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
is retained as deterministic regression evidence. It records commit `c0487e0`,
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
