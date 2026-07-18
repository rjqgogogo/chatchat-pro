# ChatChat Pro GPU performance and stability

All latency and resource values below are measured; fault rows explicitly state when deterministic injection is used.

| Concurrency | Requests | q/s | p50 ms | p95 ms | p99 ms | Failure rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100 | 3.411 | 15024.3 | 27800.5 | 29019.3 | 0.0000 |
| 4 | 100 | 3.404 | 15005.8 | 27851.1 | 29073.6 | 0.0000 |
| 8 | 100 | 3.401 | 15045.8 | 27887.0 | 29106.5 | 0.0000 |
| 16 | 100 | 3.409 | 15019.6 | 27810.6 | 29029.8 | 0.0000 |

The GPU queue is deliberately serialized because concurrent calls into one model instance are not assumed thread-safe. Higher client concurrency therefore measures queueing latency, not fabricated parallel model throughput.

## Candidate scaling

| Candidates | Repeats | p50 ms | p95 ms | p99 ms |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 10 | 311.3 | 344.1 | 344.1 |
| 50 | 10 | 509.9 | 648.5 | 648.5 |
| 100 | 10 | 1019.3 | 1257.1 | 1257.1 |
