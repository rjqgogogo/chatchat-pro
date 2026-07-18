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

- `retrieval_miss`: 30 (samples: qa_v2_004, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016)
- `wrong_rank`: 12 (samples: qa_v2_011, qa_v2_018, qa_v2_020, qa_v2_037, qa_v2_038)
- `citation_mismatch`: 52 (samples: qa_v2_004, qa_v2_013, qa_v2_014, qa_v2_015, qa_v2_016)
- `false_accept`: 20 (samples: qa_v2_131, qa_v2_132, qa_v2_133, qa_v2_134, qa_v2_135)
- `false_refusal`: 0 (samples: none)
- `ocr_parser_failure`: 0 (samples: none)
- `multi_hop_failure`: 22 (samples: qa_v2_068, qa_v2_069, qa_v2_071, qa_v2_073, qa_v2_075)

## hybrid_rrf

- `retrieval_miss`: 44 (samples: qa_v2_002, qa_v2_004, qa_v2_012, qa_v2_013, qa_v2_014)
- `wrong_rank`: 6 (samples: qa_v2_023, qa_v2_074, qa_v2_097, qa_v2_099, qa_v2_101)
- `citation_mismatch`: 71 (samples: qa_v2_002, qa_v2_004, qa_v2_012, qa_v2_013, qa_v2_014)
- `false_accept`: 20 (samples: qa_v2_131, qa_v2_132, qa_v2_133, qa_v2_134, qa_v2_135)
- `false_refusal`: 0 (samples: none)
- `ocr_parser_failure`: 0 (samples: none)
- `multi_hop_failure`: 27 (samples: qa_v2_067, qa_v2_068, qa_v2_069, qa_v2_070, qa_v2_071)

## hybrid_rrf_rerank

- `retrieval_miss`: 59 (samples: qa_v2_002, qa_v2_004, qa_v2_006, qa_v2_007, qa_v2_009)
- `wrong_rank`: 15 (samples: qa_v2_001, qa_v2_010, qa_v2_034, qa_v2_041, qa_v2_046)
- `citation_mismatch`: 91 (samples: qa_v2_002, qa_v2_004, qa_v2_006, qa_v2_007, qa_v2_009)
- `false_accept`: 20 (samples: qa_v2_131, qa_v2_132, qa_v2_133, qa_v2_134, qa_v2_135)
- `false_refusal`: 0 (samples: none)
- `ocr_parser_failure`: 0 (samples: none)
- `multi_hop_failure`: 32 (samples: qa_v2_068, qa_v2_069, qa_v2_071, qa_v2_073, qa_v2_074)
