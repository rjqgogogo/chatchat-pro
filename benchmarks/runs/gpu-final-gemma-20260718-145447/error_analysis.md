# M8.1 retrieval error analysis

## bm25_only

- exact top-5 misses: 87 (qa_v2_002, qa_v2_003, qa_v2_006, qa_v2_007, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016, qa_v2_017)
- candidate misses: 87 (qa_v2_002, qa_v2_003, qa_v2_006, qa_v2_007, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016, qa_v2_017)
- false accepts: 20
- false refusals: 0

## bge_small_vector_only

- exact top-5 misses: 88 (qa_v2_001, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_010, qa_v2_011, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015)
- candidate misses: 88 (qa_v2_001, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_010, qa_v2_011, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015)
- false accepts: 20
- false refusals: 0

## original_hybrid_rrf

- exact top-5 misses: 84 (qa_v2_002, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016, qa_v2_017)
- candidate misses: 84 (qa_v2_002, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016, qa_v2_017)
- false accepts: 20
- false refusals: 0

## original_hybrid_english_minilm

- exact top-5 misses: 96 (qa_v2_002, qa_v2_004, qa_v2_006, qa_v2_007, qa_v2_009, qa_v2_011, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015)
- candidate misses: 96 (qa_v2_002, qa_v2_004, qa_v2_006, qa_v2_007, qa_v2_009, qa_v2_011, qa_v2_012, qa_v2_013, qa_v2_014, qa_v2_015)
- false accepts: 20
- false refusals: 0

## bge_m3_vector_only

- exact top-5 misses: 52 (qa_v2_004, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016, qa_v2_017, qa_v2_019, qa_v2_025, qa_v2_026, qa_v2_027)
- candidate misses: 12 (qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_030, qa_v2_052, qa_v2_077, qa_v2_079, qa_v2_091, qa_v2_094, qa_v2_108)
- false accepts: 20
- false refusals: 0

## multilingual_hybrid_rrf

- exact top-5 misses: 39 (qa_v2_004, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016, qa_v2_017, qa_v2_025, qa_v2_026, qa_v2_030, qa_v2_038)
- candidate misses: 4 (qa_v2_052, qa_v2_077, qa_v2_108, qa_v2_129)
- false accepts: 20
- false refusals: 0

## multilingual_hybrid_rrf_bge_reranker

- exact top-5 misses: 20 (qa_v2_004, qa_v2_016, qa_v2_025, qa_v2_052, qa_v2_053, qa_v2_055, qa_v2_064, qa_v2_068, qa_v2_077, qa_v2_079)
- candidate misses: 4 (qa_v2_052, qa_v2_077, qa_v2_108, qa_v2_129)
- false accepts: 20
- false refusals: 0

## bilingual_query_expansion

- exact top-5 misses: 20 (qa_v2_004, qa_v2_016, qa_v2_025, qa_v2_052, qa_v2_053, qa_v2_055, qa_v2_064, qa_v2_068, qa_v2_079, qa_v2_085)
- candidate misses: 4 (qa_v2_052, qa_v2_108, qa_v2_124, qa_v2_129)
- false accepts: 20
- false refusals: 0

## hierarchical_retrieval

- exact top-5 misses: 20 (qa_v2_004, qa_v2_016, qa_v2_025, qa_v2_052, qa_v2_053, qa_v2_055, qa_v2_064, qa_v2_068, qa_v2_079, qa_v2_085)
- candidate misses: 4 (qa_v2_052, qa_v2_108, qa_v2_124, qa_v2_129)
- false accepts: 20
- false refusals: 0

## bge_reranker_v2_gemma

- exact top-5 misses: 13 (qa_v2_004, qa_v2_015, qa_v2_025, qa_v2_026, qa_v2_052, qa_v2_068, qa_v2_069, qa_v2_085, qa_v2_094, qa_v2_095)
- candidate misses: 4 (qa_v2_052, qa_v2_108, qa_v2_124, qa_v2_129)
- false accepts: 20
- false refusals: 0

## final_full

- exact top-5 misses: 13 (qa_v2_004, qa_v2_015, qa_v2_025, qa_v2_026, qa_v2_052, qa_v2_068, qa_v2_069, qa_v2_085, qa_v2_094, qa_v2_095)
- candidate misses: 4 (qa_v2_052, qa_v2_108, qa_v2_124, qa_v2_129)
- false accepts: 0
- false refusals: 1
