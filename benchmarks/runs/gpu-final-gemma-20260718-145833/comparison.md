# M8.1 fair ablation

| System | Test Hit@5 | Recall@5 | MRR | nDCG@5 | Candidate recall | Refusal acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25_only | 0.3718 | 0.3333 | 0.2128 | 0.2312 | 0.3333 | 0.0000 |
| bge_small_vector_only | 0.3462 | 0.3077 | 0.2327 | 0.2440 | 0.3077 | 0.0000 |
| original_hybrid_rrf | 0.3974 | 0.3526 | 0.2438 | 0.2625 | 0.3526 | 0.0000 |
| original_hybrid_english_minilm | 0.2692 | 0.2308 | 0.1355 | 0.1534 | 0.2308 | 0.0000 |
| bge_m3_vector_only | 0.6410 | 0.5641 | 0.4243 | 0.4340 | 0.8782 | 0.0000 |
| multilingual_hybrid_rrf | 0.6923 | 0.6026 | 0.5288 | 0.5082 | 0.9167 | 0.0000 |
| multilingual_hybrid_rrf_bge_reranker | 0.8205 | 0.7436 | 0.6994 | 0.6693 | 0.9167 | 0.0000 |
| bilingual_query_expansion | 0.8205 | 0.7500 | 0.7048 | 0.6771 | 0.9295 | 0.0000 |
| hierarchical_retrieval | 0.8205 | 0.7500 | 0.7048 | 0.6771 | 0.9295 | 0.0000 |
| bge_reranker_v2_gemma | 0.9103 | 0.8269 | 0.7701 | 0.7468 | 0.9295 | 0.0000 |
| final_full | 0.9103 | 0.8269 | 0.7701 | 0.7468 | 0.9295 | 1.0000 |
