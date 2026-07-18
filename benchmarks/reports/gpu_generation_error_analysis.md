# M8.1 60-query SSE generation analysis

Selected run: `generation-gpu-final-20260718-150147`. It uses only the top-five
contexts from `gpu-final-gemma-20260718-145833` and the real
OpenAI-compatible SSE transport. The 60 rows contain ten examples from each
category: 50 answerable and ten unanswerable.

Measured results are answerable answer rate 0.7800, unanswerable refusal
accuracy 1.0000, false accept rate 0.0000, false refusal rate 0.2200, decision
accuracy 0.8167, citation precision/recall 0.5390/0.6400 and p50/p95 total
latency 3.342/14.885 seconds. Input/output token estimates are 33,493/2,104;
estimated cost is $0.0712 under the explicitly configured estimate.

| Failure class | Rows | Interpretation |
| --- | ---: | --- |
| no context | 10 | all calibrated unanswerable rows; correct refusals, not generation defects |
| expected evidence missing | 5 | retrieval candidate/rank loss propagated to generation |
| generation or validation refusal | 7 | evidence existed but prompt/model/strict citation validation refused |
| citation mapping mismatch | 2 | answered without an expected citation ID |
| none | 36 | answered with at least one expected citation |

The citation-precision goal of 0.70 was **not met**. The strict exact-citation
metric penalizes extra citations and same-document non-expected chunks, but it
is retained unchanged. A second honest ablation
(`generation-gpu-final-v2-20260718-151335`) reduced context to top three and
asked for minimal citations; it worsened answer rate to 0.6800, precision to
0.5033 and recall to 0.5700, so it was rejected rather than hidden. No
LLM-as-a-Judge score is reported; `rule-based-proxy-v1` remains separately
labelled and never substitutes for citation/refusal metrics.
