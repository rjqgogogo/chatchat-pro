# Generation metric correction for `generation-20260718-181607`

This audit recomputes the committed 12-row `raw.jsonl` without changing that
timestamped run. The original summary reported `refusal_accuracy=0.8333`
because it divided a mixed-class correctness test by all 12 rows while marking
`validation_failed` as `refused=false`. That made six answerable validation
failures look correct and made two safely suppressed unanswerable answers look
incorrect.

The corrected definitions are:

- answerable answer rate: `answered / answerable`;
- unanswerable refusal accuracy: any non-`answered` final state / unanswerable;
- false accept rate: `answered / unanswerable`;
- false refusal rate: non-`answered` / answerable;
- decision accuracy: answered answerable plus refused unanswerable / all rows.

Direct counts from the immutable raw rows:

| Quantity | Count / denominator | Value |
| --- | ---: | ---: |
| Answered answerable | 4 / 10 | 0.4000 |
| Refused unanswerable | 2 / 2 | 1.0000 |
| False accepts | 0 / 2 | 0.0000 |
| False refusals | 6 / 10 | 0.6000 |
| Correct decisions | 6 / 12 | 0.5000 |
| Citation precision (answerable macro) | raw-row mean | 0.1500 |
| Citation recall (answerable macro) | raw-row mean | 0.2000 |

The false-refusal IDs are `qa_v2_091`, `qa_v2_092`, `qa_v2_111`,
`qa_v2_112`, `qa_v2_002` and `qa_v2_042`. The two corrected unanswerable
refusals are `qa_v2_131` and `qa_v2_132`. New summaries include all denominators,
rates and validation-failure counts explicitly; `answer_rate` remains only as a
compatibility alias of `answerable_answer_rate`.
