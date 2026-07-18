# ChatChat Pro GPU performance and stability

All latency and resource values below are measured; fault rows explicitly state when deterministic injection is used.

| Concurrency | Requests | q/s | p50 ms | p95 ms | p99 ms | Failure rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100 | 3.184 | 313.9 | 389.0 | 393.1 | 0.0000 |
| 4 | 100 | 3.142 | 1260.7 | 1395.3 | 1460.6 | 0.0000 |
| 8 | 100 | 3.142 | 2516.3 | 2707.6 | 2761.6 | 0.0000 |
| 16 | 100 | 3.132 | 5048.1 | 5266.4 | 5305.6 | 0.0000 |

The GPU queue is deliberately serialized because concurrent calls into one model instance are not assumed thread-safe. Higher client concurrency therefore measures queueing latency, not fabricated parallel model throughput.

## Candidate scaling

| Candidates | Repeats | p50 ms | p95 ms | p99 ms |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 10 | 311.7 | 345.9 | 345.9 |
| 50 | 10 | 511.0 | 650.6 | 650.6 |
| 100 | 10 | 1013.9 | 1249.4 | 1249.4 |
