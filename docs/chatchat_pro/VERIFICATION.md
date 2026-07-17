# Windows local verification record

Date: 2026-07-18. Runtime: repository `.venv`, CPython 3.11.9, Windows.

| Gate | Result |
| --- | --- |
| `pytest libs/chatchat-server/tests/chatchat_pro -q` | 40 passed |
| `pytest libs/chatchat-server/tests -q` | 49 passed |
| ChatChat Pro Ruff gate | passed |
| `scripts/smoke_chatpro_local.ps1` | init, hidden launch, health, upload and FAISS retrieval passed |
| configured remote chat demo | SSE completed with `answered` final event and validated citation |
| `scripts/run_chatpro_benchmark.ps1` | 240 raw rows and summary generated |

The final benchmark run is
[`benchmarks/runs/20260718-030147`](../../benchmarks/runs/20260718-030147/)
and records Git commit `b82be4e`, dataset `qa_v1`, deterministic embedding model,
chunk strategy and top-k. The repository scan found no tracked `.env`, database,
runtime index or credential value. External upstream model/database suites are
documented separately in [`TESTING.md`](TESTING.md).
