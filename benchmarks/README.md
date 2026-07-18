# ChatChat Pro benchmark evidence

The current retrieval evidence is `qa_v2` (150 reviewed Chinese questions)
over `corpus_v2` (24 public documents). It is generated with real local
SentenceTransformer and CrossEncoder adapters:

```powershell
.\scripts\run_chatpro_benchmark_v2.ps1 -TopK 5 -CandidateLimit 30
```

The output directory contains `raw.jsonl`, `summary.json`, `comparison.md` and
`error_analysis.md`. The summary includes corpus/dataset hashes, model IDs,
cache status and measured latency. The older `qa_v1` deterministic run remains
available for regression comparison below.

Latest real-model retrieval run:
[`v2-20260718-180107`](runs/v2-20260718-180107/).

| System | Hit@5 | Recall@5 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 only | 0.3308 | 0.2885 | 0.2072 | 0.2147 |
| Vector only | 0.3231 | 0.2846 | 0.2206 | 0.2257 |
| Hybrid RRF | 0.3538 | 0.3154 | 0.2273 | 0.2404 |
| Hybrid RRF + CrossEncoder | 0.2615 | 0.2231 | 0.1341 | 0.1490 |

The measured English MiniLM reranker reduced Chinese retrieval quality. This
negative result is retained as model-selection evidence rather than presented
as an improvement. The end-to-end generation subset run
[`generation-20260718-181607`](runs/generation-20260718-181607/) used actual
Hybrid RRF contexts for 12 questions across all six categories and recorded
refusal accuracy 0.8333 and citation precision/recall 0.1500/0.2000. It also
records the versioned cost/checkpoint controls. The
earlier `generation-20260718-172139` run remains an expected-evidence model
regression only.

The public `qa_v1` dataset contains 120 Chinese questions: 108 answerable items
grounded in 27 synthetic policy chunks and 12 out-of-scope questions. No private
documents or remote model credentials are used.

Reproduce the latest comparison on Windows:

```powershell
.\scripts\run_chatpro_benchmark.ps1
```

Latest committed run: [`20260718-030147`](runs/20260718-030147/).

At `top_k=5`, the measured upstream keyword baseline produced Hit@K 0.9000,
Recall@K 0.9000, MRR 0.9000, citation precision 1.0000 and refusal accuracy
0.9000. ChatChat Pro produced Hit@K 0.9000, Recall@K 0.9583, MRR 0.9583,
citation precision 1.0000 and refusal accuracy 0.9583. These values come from
the committed [`summary.json`](runs/20260718-030147/summary.json), not constants
inside the runner.

The raw per-question output is in
[`raw.jsonl`](runs/20260718-030147/raw.jsonl), and categorized failures are in
[`reports/error_analysis.md`](reports/error_analysis.md).
