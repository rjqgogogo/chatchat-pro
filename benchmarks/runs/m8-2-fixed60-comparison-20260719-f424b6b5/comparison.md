# Strict paired generation comparison

Baseline: `benchmarks/runs/generation-gpu-final-20260718-150147/raw.jsonl` (60 rows).

| Candidate | Citation precision delta | Citation recall delta | Decision delta | p95 latency delta ms |
| --- | ---: | ---: | ---: | ---: |
| prompt-v2 | -0.0297 | -0.0583 | -0.0833 | -5524.7 |
| v3minimal-cap3 | 0.0356 | -0.0417 | 0.1167 | -7902.2 |
| v3minimal-cap8-final | 0.0722 | 0.0167 | 0.1333 | -7747.6 |

Every interval is paired on the exact ID set. Rule-based proxies, alignment scores and reviewed exact citations remain separate metrics.
