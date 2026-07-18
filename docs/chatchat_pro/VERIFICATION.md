# Windows local verification record

Date: 2026-07-18. Runtime: repository `.venv`, CPython 3.11.9, Windows.

| Gate | Result |
| --- | --- |
| `pytest libs/chatchat-server/tests/chatchat_pro -q` | 70 passed |
| `pytest libs/chatchat-server/tests -q` | 79 passed |
| ChatChat Pro Ruff gate | passed |
| `scripts/smoke_chatpro_local.ps1` | init, hidden launch, health, upload and FAISS retrieval passed |
| configured remote chat demo | SSE completed with `answered` final event and validated citation |
| `scripts/run_chatpro_benchmark.ps1` | 240 raw rows and summary generated |
| `scripts/run_chatpro_benchmark_v2.ps1` | 600 raw rows across four real-model systems |
| `scripts/run_chatpro_generation_benchmark.ps1 -PerCategory 2` | 12 DeepSeek-compatible SSE rows |

The final benchmark run is
[`benchmarks/runs/20260718-030147`](../../benchmarks/runs/20260718-030147/)
and records Git commit `b82be4e`, dataset `qa_v1`, deterministic embedding model,
chunk strategy and top-k. The repository scan found no tracked `.env`, database,
runtime index or credential value. External upstream model/database suites are
documented separately in [`TESTING.md`](TESTING.md).

The latest v2 retrieval evidence is
[`benchmarks/runs/v2-20260718-172453`](../../benchmarks/runs/v2-20260718-172453/),
and the generation evidence is
[`benchmarks/runs/generation-20260718-172139`](../../benchmarks/runs/generation-20260718-172139/).
Upload security tests cover bounded reads, MIME/signature checks and DOCX
archive limits. The local UI is served at `/chatpro` and covered by
`test_local_ui.py`.
