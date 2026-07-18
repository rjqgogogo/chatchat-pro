# M8.1 retrieval optimization

The baseline problem was model/language/structure fit, not merely CPU speed.
An RTX 5090 makes BGE-M3 and Gemma practical, but the same model and algorithm
do not become more accurate solely by moving from CPU to GPU.

The selected pipeline uses title/section-enriched child text for recall while
preserving raw citation text, BGE-M3 normalized embeddings, BM25/vector weighted
RRF, query-only cached multilingual expansion, top-document plus global
fallback candidates, Gemma Yes-logit reranking, parent/section context and
multi-hop source diversity. A score threshold of 5.09375 was selected only on
the 60-row dev set; its dev confusion was 52 true accepts, eight true refusals,
zero false accepts and zero false refusals. Held-out test was not used for
selection.

Chinese queries target predominantly English sources plus Portuguese OCR.
BGE-small-zh and the English MS MARCO MiniLM therefore underfit the task;
MiniLM moved held-out Hit@5 from 0.3974 to 0.2692 on the same original candidate
pool. BGE-M3 and query expansion improve language alignment. Expansion sees
only the user question—never expected sources/chunks/answers—and cached 135
successful responses with 15 bounded fallbacks.

Dev-only 400/80, 600/100 and 800/100 structure chunk comparisons yielded
evidence Hit@5 0.6538, 0.6538 and 0.7308. The final 800/100 corpus has 7,311
stable child/parent chunks. Evidence-span metrics remain source-scoped so
alternative chunk IDs cannot manufacture a hit.

Limitations are explicit: document names in many QA questions help title
retrieval; Portuguese OCR, cover/TOC metadata, tables, and multi-source coverage
still fail; four held-out candidates miss expected evidence; exact chunk IDs
can undercount equivalent context. The 50-row audit records each decision and
does not change the dataset.

Reproduce after activation:

```bash
python scripts/run_chatpro_chunk_ablation.py --output benchmarks/runs/gpu-chunk-ablation-NEW
python scripts/run_chatpro_gpu_benchmark.py --output benchmarks/runs/gpu-final-NEW
python scripts/run_chatpro_gpu_generation.py --retrieval-raw benchmarks/runs/gpu-final-NEW/raw.jsonl --per-category 10
python scripts/run_chatpro_gpu_performance.py
```
