# Local Performance Evidence

The reproducible retrieval comparison uses the pinned `corpus_v2` and reviewed
`qa_v2` JSONL files. It evaluates BM25-only, vector-only, RRF hybrid and RRF
with CrossEncoder reranking using one candidate pool and one top-k value.

```powershell
.\scripts\run_chatpro_benchmark_v2.ps1 -TopK 5 -CandidateLimit 30
```

Each timestamped run records dataset and corpus SHA-256 values, Git commit,
model IDs/devices, embedding-cache hit status, call counts, p50/p95 retrieval
and rerank latency, per-category metrics, refusal outcomes and an error
analysis. Generated `raw.jsonl`, `summary.json`, `comparison.md` and
`error_analysis.md` remain runtime evidence and are ignored unless explicitly
selected for a release record.

The 2026-07-18 run (`v2-20260718-180107`) measured Hybrid RRF Hit@5 0.3538, Recall@5 0.3154 and
MRR 0.2273. The configured English MiniLM CrossEncoder reduced Hit@5 to 0.2615,
so it is unsuitable as the default Chinese reranker without replacement or
fine-tuning. Cached index preparation took 21.10 seconds; reranking p50/p95 was
1.68/2.33 seconds per query on CPU.

The generation evaluation profile is remote-model dependent. It must record
the configured OpenAI-compatible model, stream latency and token counts without
persisting prompts that contain credentials or private documents.
`run_chatpro_generation_benchmark.ps1` also accepts `-MaxCostUsd`,
`-CostPer1KToken` and `-ResumeRun`; completed rows are the checkpoint/cache and
are skipped on resume. Cost values are explicitly estimates because the stream
adapter does not persist provider billing headers.

The real `deepseek-v4-pro` 12-question subset produced citation
precision/recall `0.1500/0.2000`, answerable answer rate `0.4000` and median SSE
latency 3.97 seconds (p95 8.07 seconds) when driven by the actual Hybrid RRF
contexts. A raw-row audit found that the original summary's `0.8333` refusal
accuracy mixed answerable and unanswerable denominators and treated
`validation_failed` as a non-refusal. Under the corrected definitions, the
immutable raw rows yield unanswerable refusal accuracy `1.0000`, false accept
rate `0.0000`, false refusal rate `0.6000` and decision accuracy `0.5000`.
The calculation and affected row IDs are recorded in
[`benchmarks/reports/generation_metric_correction.md`](../../benchmarks/reports/generation_metric_correction.md).
The rule-based faithfulness/answer-relevance proxy is versioned as
`rule-based-proxy-v1`; it is deliberately reported alongside, rather than
replacing, citation and refusal metrics. Raw rows are stored under
`benchmarks/runs/generation-20260718-181607/`.

The local concurrent load smoke (`scripts/run_chatpro_load_smoke.ps1`, 4
uploads, 16 queries, concurrency 8) completed with zero failures: query
p50/p95 `118/130 ms`, throughput `14.40 req/s`, and server RSS peak `79.0 MB`.
Its raw summary is `benchmarks/runs/load-20260718-180753/summary.json`.

## AutoDL RTX 5090 measurements

`gpu-performance-20260718-153341` measured the selected BGE-M3 + Gemma path.
The first process calls with persistent disk cache took 1.888 s for embedding
and 2.695 s for 30-candidate reranking; hot calls took 10.9 ms and 318.7 ms.
Embedding all 7,311 chunks took 9.039 s (808.8 texts/s). Gemma candidate p50
for 30/50/100 was 311.7/511.0/1013.9 ms.

Each concurrency used 100 requests and a serialized, thread-safe GPU queue:
concurrency 1 p50/p95/p99 was 314/389/393 ms and concurrency 16 was
5048/5266/5306 ms; all four profiles had zero failures. Peak measured values
were 100% GPU utilization, 24,611 MiB device memory by `nvidia-smi`, 10.88 GB
Torch allocated, and 12.21 GB process max RSS. Deterministic fault injection
verified OOM batch halving to four and timeout classification; the real run had
zero OOM. `gpu-performance-20260718-152852` is retained as a rejected harness
run because it incorrectly included an initial 100-task backlog in latency.

## M8.2 generation and refreshed GPU load

The selected fixed60 generation run reduced p50/p95 from `3.342/14.885 s` to
`2.172/7.138 s`. The paired p95 delta was `-7,747.6 ms` (95% CI
`[-10,989.7, -5,143.1]`). The final uncached 150-row run measured
p50/p95/p99 `2.160/5.532/7.813 s`; generation dominated p95 at `5.524 s`,
while context packing, parsing and citation validation were about `6.4 ms`,
`0.21 ms` and `0.29 ms` at p95.

The refreshed GPU run completed 100 requests at each concurrency 1/4/8/16 with
zero failures. Throughput remained about `3.41 q/s`; p95 queue latency was
`366/1,301/2,500/4,886 ms`. GPU utilization peaked at 100%, device memory at
27,878 MiB, Torch allocation at 10.88 GB and process max RSS at 12.21 GB.
Artifacts are `m8-2-all150-final-20260719-f424b6b5` and
`m8-2-gpu-performance-20260719-f424b6b5`.
