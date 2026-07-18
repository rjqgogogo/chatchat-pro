# M8.1 ablation results

Primary evidence is the frozen 90-row held-out test in
`gpu-final-gemma-20260718-145833`; full raw contains 11 systems × 150 questions.

| Stage | Hit@5 | Recall@5 | MRR | nDCG@5 | Candidate recall | Refusal accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.3718 | 0.3333 | 0.2128 | 0.2312 | 0.3333 | 0.0000 |
| BGE-small vector | 0.3462 | 0.3077 | 0.2327 | 0.2440 | 0.3077 | 0.0000 |
| original hybrid | 0.3974 | 0.3526 | 0.2438 | 0.2625 | 0.3526 | 0.0000 |
| original + English MiniLM | 0.2692 | 0.2308 | 0.1355 | 0.1534 | 0.2308 | 0.0000 |
| BGE-M3 vector | 0.6410 | 0.5641 | 0.4243 | 0.4340 | 0.8782 | 0.0000 |
| multilingual hybrid | 0.6923 | 0.6026 | 0.5288 | 0.5082 | 0.9167 | 0.0000 |
| + BGE reranker v2 M3 | 0.8205 | 0.7436 | 0.6994 | 0.6693 | 0.9167 | 0.0000 |
| + bilingual expansion | 0.8205 | 0.7500 | 0.7048 | 0.6771 | 0.9295 | 0.0000 |
| + hierarchy | 0.8205 | 0.7500 | 0.7048 | 0.6771 | 0.9295 | 0.0000 |
| + Gemma reranker | 0.9103 | 0.8269 | 0.7701 | 0.7468 | 0.9295 | 0.0000 |
| + dev-calibrated refusal | 0.9103 | 0.8269 | 0.7701 | 0.7468 | 0.9295 | 1.0000 |

Expansion and hierarchy improved candidate recall rather than top-five Hit in
this run; they are not claimed as independent Hit gains. Gemma improved over
the same 100-candidate pool. Original hybrid to final held-out Hit@5 delta was
+0.5128 with paired-bootstrap 95% CI [0.3974, 0.6282]. Full 150 final Hit@5 is
0.9000 (Recall@5 about 0.8192, MRR 0.7713); dev Hit@5 is 0.8846.

The selected 60-row SSE result meets answer rate, citation recall and refusal
targets but misses citation precision: 0.7800 answer rate, 0.5390/0.6400
citation precision/recall and 1.0000 refusal accuracy. The failed prompt-v2
ablation is preserved and reported rather than suppressed.
