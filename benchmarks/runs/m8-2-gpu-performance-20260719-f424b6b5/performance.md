# ChatChat Pro GPU performance and stability

All latency and resource values below are measured; fault rows explicitly state when deterministic injection is used.

| Concurrency | Requests | q/s | p50 ms | p95 ms | p99 ms | Failure rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100 | 3.417 | 289.0 | 365.7 | 372.0 | 0.0000 |
| 4 | 100 | 3.422 | 1167.5 | 1300.9 | 1337.7 | 0.0000 |
| 8 | 100 | 3.419 | 2322.6 | 2500.0 | 2544.2 | 0.0000 |
| 16 | 100 | 3.412 | 4624.0 | 4886.1 | 4922.5 | 0.0000 |

The GPU queue is deliberately serialized because concurrent calls into one model instance are not assumed thread-safe. Higher client concurrency therefore measures queueing latency, not fabricated parallel model throughput.

## Candidate scaling

| Candidates | Repeats | p50 ms | p95 ms | p99 ms |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 10 | 309.5 | 343.1 | 343.1 |
| 50 | 10 | 509.1 | 648.1 | 648.1 |
| 100 | 10 | 1012.6 | 1252.1 | 1252.1 |
