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

The real `deepseek-v4-pro` 12-question subset produced citation precision and
recall of 0.2000, refusal accuracy 0.8333, answer rate 0.4000 and median SSE
latency 3.97 seconds (p95 8.07 seconds) when driven by the actual Hybrid RRF contexts. The
rule-based faithfulness/answer-relevance proxy is versioned as
`rule-based-proxy-v1`; it is deliberately reported alongside, rather than
replacing, citation and refusal metrics. Raw rows are stored under
`benchmarks/runs/generation-20260718-181607/`.

The local concurrent load smoke (`scripts/run_chatpro_load_smoke.ps1`, 4
uploads, 16 queries, concurrency 8) completed with zero failures: query
p50/p95 `118/130 ms`, throughput `14.40 req/s`, and server RSS peak `79.0 MB`.
Its raw summary is `benchmarks/runs/load-20260718-180753/summary.json`.
