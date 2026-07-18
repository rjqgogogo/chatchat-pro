# M8.2 generation metric definitions

This document freezes the generation metric contract used after M8.1. It keeps
the original 60-row values reproducible while adding claim-level and
citation-alignment metrics. Metric code must validate formulas and invariants;
tests must not contain target quality numbers.

## Decision metrics

Let `A` be answerable rows, `U` unanswerable rows, and let an answer be visible
only when the typed final status is `answered`. `validation_failed`,
`partial` without a visible supported claim, and `insufficient_evidence` are
refusals. Matching a Chinese refusal phrase is not the primary classifier.

| Metric | Formula | Meaning |
| --- | --- | --- |
| `answerable_answer_rate` | answered rows in `A` / `|A|` | How often answerable questions receive a visible answer |
| `answer_rate` | compatibility alias of `answerable_answer_rate` | It is not answered rows divided by all rows |
| `false_refusal_rate` | refused rows in `A` / `|A|` | Complement of answerable answer rate on a complete run |
| `unanswerable_refusal_accuracy` | refused rows in `U` / `|U|` | How often unsupported questions are safely refused |
| `false_accept_rate` | answered rows in `U` / `|U|` | Complement of unanswerable refusal accuracy |
| `decision_accuracy` | (answered in `A` + refused in `U`) / all rows | Overall binary decision result |

Empty class denominators are reported as `0.0` for backward-compatible JSON;
the associated count must always be read with the rate. Reports must not mix a
60-row denominator with a 100-, 150-, dev-, or held-out denominator.

On the frozen M8.1 60 rows, `|A|=50`, 39 rows are answered and 11 are refused.
Therefore answerable answer rate is `39/50=0.78` and false refusal is
`11/50=0.22`. All 10 unanswerable rows are refused, so refusal accuracy is
`10/10=1.0` and false accept is `0/10=0.0`.

## Citation sets and ID validity

For row `i`, `P_i` is the deduplicated set of citation IDs in the validated
answer, `E_i` is the reviewed expected citation-ID set, and `L_i` is the
allowlist packaged into that request. Raw emitted IDs are retained before
cleanup so unknown and duplicate IDs remain observable.

- `citation_id_validity = valid raw emitted IDs / all raw emitted IDs`.
  Valid means exact membership in `L_i`; relevance is not sufficient. A run
  with zero emitted IDs reports `null`, not a perfect score.
- Unknown IDs are recorded as validator errors and removed. They cannot appear
  in the final citation payload.
- Repeating the same ID counts once in `P_i` for precision, but every extra raw
  occurrence contributes to `redundant_citation_rate`.
- `redundant_citation_rate = (raw occurrences - first occurrence of each ID per
  row) / raw occurrences`. With zero raw occurrences it is `null`.
- Multiple distinct citations each count once. A citation that is valid but
  does not support its nearby claim is not a true positive.

The final SSE payload uses validated IDs only; benchmark raw rows also retain
the raw ID list and reason codes. This separation prevents a cleanup step from
making ID validity look perfect.

## Exact citation precision and recall

The frozen legacy metrics are exact-ID, answerable-row macro averages:

```text
precision_i = |P_i intersection E_i| / |P_i|, or 0 when P_i is empty
recall_i    = |P_i intersection E_i| / |E_i|, or 1 when E_i is empty
citation_precision = sum(precision_i for i in A) / |A|
citation_recall    = sum(recall_i for i in A) / |A|
```

Refused answerable rows therefore contribute zero rather than disappearing
from the denominator. The M8.1 values `0.5390/0.6400` are reproduced exactly
from raw. Micro diagnostics additionally pool true references and denominators
across rows; they must be labelled `*_micro` and not substituted silently for
the macro acceptance metrics.

Exact citation IDs remain the primary benchmark rule. Parent and child chunks
can share a stable `parent_id`; `citation_family_precision/recall` report that
lenient equivalence separately. A sibling citation can contain equivalent
evidence, but the family score may also over-credit a nearby unsupported span,
so it never replaces exact precision/recall. The validator records whether a
match is exact, parent, child, or sibling.

## Claim metrics

A factual claim is a structured item with type `fact`, `numeric`, `date`,
`comparison`, `condition`, `negation`, or `multi_hop`. Formatting and discourse
items with type `meta` are excluded. Each factual claim retains its raw IDs,
validated IDs, support decision, score, and validator reasons.

| Metric | Formula |
| --- | --- |
| `claim_citation_coverage` | factual claims with at least one validated citation / factual claims |
| `claim_support_rate` | factual claims passing alignment validation / factual claims |
| `unsupported_claim_rate` | factual claims not passing alignment validation / factual claims |

If a legacy row contains no structured claims, all three values are `null` and
claim count is zero. A removed unsupported claim remains in benchmark audit
metadata but not in the user-visible answer. If removal leaves no supported
claim, the typed result becomes `insufficient_evidence`; if supported claims
remain, it becomes `partial`.

Claim-to-citation precision evaluates support for the nearby claim, not merely
whether the citation appears somewhere in the answer. Numeric values, dates,
negation, comparisons, and conditions use stricter checks. A comparison must
support each compared side; a multi-hop conclusion must cover each necessary
source. The allowlist check always runs before semantic alignment.

## Correctness, relevance, and judge boundaries

`answer_relevance` in M8.1 is `rule-based-proxy-v1` token overlap. It is not
RAGAS and not an LLM Judge. M8.1 did not measure answer correctness, so the
corrected baseline reports `answer_correctness=null`. M8.2 reports deterministic
rules, reranker/NLI alignment, optional LLM Judge, and human-style audit as
separate layers. Judge output is never treated as reviewed ground truth.

The baseline audit demonstrates why citation recall is insufficient: row
`qa_v2_049` cites a chunk containing the expected identifier but answers with a
different DOI component. Numeric/identifier claim validation must catch that
error independently.

## Latency statistics

All latency percentiles use the M8.1 nearest-index implementation: sort `n`
values and select index `round((n-1)*p)`, bounded to the last element. M8.2
adds p99 and stage spans for preprocess, retrieval, rerank, context packing,
model connection, first event, generation, structured parse, citation
validation, and total. Cold and warm-cache runs are reported separately.

## Frozen baseline reproduction

Run in the AutoDL Python 3.11 environment:

```bash
source scripts/activate_chatpro_autodl.sh
python scripts/recompute_chatpro_generation_metrics.py \
  --raw benchmarks/runs/generation-gpu-final-20260718-150147/raw.jsonl \
  --summary benchmarks/runs/generation-gpu-final-20260718-150147/summary.json \
  --corpus benchmarks/datasets/corpus_v2.jsonl \
  --output benchmarks/runs/generation-gpu-final-20260718-150147/corrected_summary.json
```

The corrected file records source hashes and currently reports zero differences
across the original 15 core fields. It adds p99, micro, ID-validity, duplicate,
family, and explicitly unavailable claim/correctness fields without overwriting
the M8.1 summary.
