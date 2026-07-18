# qa_v2 four-way benchmark error analysis

## bm25_only

- `retrieval_miss`: 55 (samples: qa_v2_002, qa_v2_003, qa_v2_006, qa_v2_007, qa_v2_012)
- `wrong_rank`: 11 (samples: qa_v2_004, qa_v2_009, qa_v2_010, qa_v2_011, qa_v2_022)
- `citation_mismatch`: 87 (samples: qa_v2_002, qa_v2_003, qa_v2_006, qa_v2_007, qa_v2_012)
- `false_accept`: 20 (samples: qa_v2_131, qa_v2_132, qa_v2_133, qa_v2_134, qa_v2_135)
- `false_refusal`: 0 (samples: none)
- `ocr_parser_failure`: 0 (samples: none)
- `multi_hop_failure`: 32 (samples: qa_v2_066, qa_v2_067, qa_v2_068, qa_v2_069, qa_v2_070)

## vector_only

- `retrieval_miss`: 56 (samples: qa_v2_001, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_010)
- `wrong_rank`: 10 (samples: qa_v2_022, qa_v2_023, qa_v2_024, qa_v2_027, qa_v2_059)
- `citation_mismatch`: 88 (samples: qa_v2_001, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_010)
- `false_accept`: 20 (samples: qa_v2_131, qa_v2_132, qa_v2_133, qa_v2_134, qa_v2_135)
- `false_refusal`: 0 (samples: none)
- `ocr_parser_failure`: 0 (samples: none)
- `multi_hop_failure`: 32 (samples: qa_v2_066, qa_v2_068, qa_v2_069, qa_v2_071, qa_v2_073)

## hybrid_rrf

- `retrieval_miss`: 55 (samples: qa_v2_002, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_012)
- `wrong_rank`: 11 (samples: qa_v2_001, qa_v2_010, qa_v2_011, qa_v2_022, qa_v2_023)
- `citation_mismatch`: 84 (samples: qa_v2_002, qa_v2_003, qa_v2_007, qa_v2_009, qa_v2_012)
- `false_accept`: 20 (samples: qa_v2_131, qa_v2_132, qa_v2_133, qa_v2_134, qa_v2_135)
- `false_refusal`: 0 (samples: none)
- `ocr_parser_failure`: 0 (samples: none)
- `multi_hop_failure`: 29 (samples: qa_v2_066, qa_v2_067, qa_v2_068, qa_v2_069, qa_v2_071)

## hybrid_rrf_rerank

- `retrieval_miss`: 62 (samples: qa_v2_002, qa_v2_004, qa_v2_006, qa_v2_007, qa_v2_009)
- `wrong_rank`: 11 (samples: qa_v2_001, qa_v2_010, qa_v2_034, qa_v2_041, qa_v2_051)
- `citation_mismatch`: 96 (samples: qa_v2_002, qa_v2_004, qa_v2_006, qa_v2_007, qa_v2_009)
- `false_accept`: 20 (samples: qa_v2_131, qa_v2_132, qa_v2_133, qa_v2_134, qa_v2_135)
- `false_refusal`: 0 (samples: none)
- `ocr_parser_failure`: 0 (samples: none)
- `multi_hop_failure`: 34 (samples: qa_v2_067, qa_v2_068, qa_v2_069, qa_v2_071, qa_v2_073)
