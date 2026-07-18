# M8.2 generation quality and latency closure

M8.2 freezes the M8.1 retrieval ranking and changes only generation, context
packaging, citation validation and model-call controls. The immutable manifest
is `benchmarks/manifests/m8_2_frozen_baseline.json`; qa_v2, corpus_v2, the
dev/test split and the M8.1 retrieval raw SHA-256 values did not change.

## Selected configuration

- Prompt `evidence-bound-v3-structured-minimal-citations` returns typed answer
  status, claims, adjacent citation IDs, uncertainty and missing evidence.
- Generation sees frozen Top8 candidates, while the packer exposes Top5 for
  factual/default questions and up to Top8 for complex questions. The selected
  9,000-character budget, 0.95 dedup threshold, document cap 8 and disabled
  parent merge were chosen on dev only.
- The request uses DeepSeek JSON object mode, 900 completion tokens,
  temperature zero and `thinking.type=disabled`.
- The selected validator mode is `prompt-only`: citation ID allowlisting and
  typed parsing remain mandatory, while deterministic/Gemma semantic removal
  is disabled because dev calibration showed severe false removal.
- Final-answer caching is forbidden. Every authoritative fixed60/all150 row has
  `response_cache_hit=false`.

## Dev-only selection evidence

| Dev variant (60 rows) | Exact citation precision | Recall | Answer rate | p95 ms | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| v3, thinking, 900 tokens | 0.4904 | 0.5385 | 0.6346 | 25,085 | budget exhausted on complex rows |
| v3, thinking, 1,800 tokens | 0.6474 | 0.6827 | 0.8654 | 51,242 | repair tail unacceptable |
| v3 + JSON, thinking | 0.6154 | 0.6538 | 0.7885 | 36,329 | rejected |
| v3 + JSON, non-thinking, Top5 | 0.6160 | 0.6250 | 0.9231 | 4,752 | incomplete complex coverage |
| v3 + deterministic/Gemma validator | 0.4247 | 0.4231 | 0.6346 | 7,668 | false removal |
| v3 + pack8, document cap 3 | 0.6385 | 0.6635 | 0.9423 | 6,135 | cap deleted useful chunks |
| v3-minimal + pack8, cap 3 | 0.6554 | 0.6635 | 0.9615 | 5,200 | cap still too small |
| v3-minimal + pack8, cap 8 | **0.6856** | **0.7019** | **0.9808** | 6,307 | selected |
| v3-concise + pack8, cap 8 | 0.6779 | 0.6635 | 1.0000 | 3,892 | faster, lower quality |
| v3-source-bound + pack8, cap 8 | 0.6731 | 0.6731 | 1.0000 | 4,400 | rejected; no exact-ID gain |

Gemma calibration used 104 dev claim/citation pairs. Enforcing a 5% false
accept ceiling selected score 16.25 but produced a 93.44% false-refusal rate.
This negative result is retained in
`benchmarks/runs/m8-2-dev-v3-reranker-20260719-1007122b`.

## Fixed 60 paired result

The exact ID set matches the M8.1 v1 baseline. Results are real uncached SSE
calls under the same frozen retrieval raw file.

| Metric | M8.1 v1 | M8.2 selected | Delta / result |
| --- | ---: | ---: | ---: |
| answerable answer rate | 0.7800 | **0.9400** | +0.1600 |
| false-refusal rate | 0.2200 | **0.0600** | -0.1600 |
| unanswerable refusal accuracy | 1.0000 | **1.0000** | unchanged |
| false-accept rate | 0.0000 | **0.0000** | unchanged |
| exact citation precision | 0.5390 | **0.6257** | +0.0867; target missed |
| exact citation recall | 0.6400 | **0.6600** | +0.0200 |
| p50 / p95 | 3.342 / 14.885 s | **2.172 / 7.138 s** | p95 -52.1% |

The exact paired bootstrap reports citation-precision delta `+0.0722` with 95%
CI `[0.0000, 0.1514]`, citation-recall delta `+0.0167` with CI
`[-0.0833, 0.1167]`, decision-accuracy delta `+0.1333` with CI
`[0.0500, 0.2333]`, and p95 latency delta `-7,747.6 ms` with CI
`[-10,989.7, -5,143.1]`.

Evidence:

- `benchmarks/runs/m8-2-fixed60-v3minimal-cap8-20260719-5da4a04b`;
- `benchmarks/runs/m8-2-fixed60-comparison-20260719-f424b6b5`.

## Full 150 real-SSE result

The final uncached run covers all 150 qa_v2 rows (130 answerable, 20
unanswerable):

- answerable answer rate `0.9385`, false-refusal rate `0.0615`;
- unanswerable refusal accuracy `1.0000`, false-accept rate `0.0000`;
- exact citation precision/recall `0.6699/0.6769`;
- citation-ID validity `1.0000`, redundant citation rate `0.0000`;
- p50/p95/p99 `2.160/5.532/7.813` seconds;
- one structured validation failure (`qa_v2_072`), retained with a 16.713 s
  slow-request record.

The exact citation-precision objective of 0.70 was not achieved. The remaining
gap is concentrated in cross-section and multi-document questions, including
rows where Top8 lacks one or more reviewed exact evidence IDs and rows with
plausible alternate chunks. Expected citations and retrieval ranking were not
changed to hide this miss.

A final source-bound Prompt attempted to prevent same-source substitution when
one requested document was missing. It improved neither precision nor recall
on dev and was stopped before held-out/fixed60 use, avoiding dev overfitting.

Evidence: `benchmarks/runs/m8-2-all150-final-20260719-f424b6b5`.

## Retrieval and load regression

The M8.2 rerun exactly reproduced M8.1 held-out Hit@5/Recall@5/MRR/nDCG@5 as
`0.9103/0.8269/0.7701/0.7468`; retrieval did not regress. The 1/4/8/16
concurrency profiles each completed 100 requests with zero failures. Throughput
was about 3.41 q/s; p95 was 366/1,301/2,500/4,886 ms. GPU utilization peaked at
100%, device memory at 27,878 MiB and process max RSS at 12.21 GB.

Evidence:

- `benchmarks/runs/m8-2-retrieval-regression-20260719-f424b6b5`;
- `benchmarks/runs/m8-2-gpu-performance-20260719-f424b6b5`.

## Acceptance summary

| Requirement | Result |
| --- | --- |
| exact citation precision at least 0.70 | **missed**: 0.6257 fixed60, 0.6699 all150 |
| citation recall at least 0.65 | passed: 0.6600 / 0.6769 |
| false refusal at most 0.15 | passed: 0.0600 / 0.0615 |
| answerable answer rate at least 0.85 | passed: 0.9400 / 0.9385 |
| refusal accuracy at least 0.95; false accept at most 0.05 | passed: 1.0000 / 0.0000 |
| held-out Hit@5 at least 0.89; MRR at least 0.75 | passed: 0.9103 / 0.7701 |
| p95 below 10 s or at least 25% paired reduction | passed: 7.138 s and 52.1% reduction |
| paired fixed60 and at least 100 real SSE rows | passed: 60 paired and 150 final |

M8.2 therefore closes refusal, recall, retrieval-protection, latency and scale
goals while retaining exact citation precision as a measured limitation.
