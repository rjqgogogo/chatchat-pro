# Claim-citation alignment

`CitationAlignmentService` is an independent generation boundary. It receives
typed claims, the request-local citation allowlist, and evidence text. It has no
access to qa_v2 answers or expected citations. Its output contains kept claims,
per-pair scores and reason codes, removed claim indexes, and a safe aggregate
score.

## Validation order

1. The structured-output boundary maps explicitly configured parent/child
   aliases, rejects IDs outside the request context, and deduplicates IDs.
2. Deterministic checks calculate lexical overlap and require claim numbers,
   dates and ASCII entities to occur in the combined cited evidence.
3. Negation, condition, comparison and multi-hop claims apply stricter rules.
   Multi-source comparison/multi-hop claims keep at least two supported sources
   when the model supplied multiple sources.
4. An optional multilingual reranker scores all evidence passages cited by one
   claim in a single call. An optional NLI adapter is a separate layer; neither
   score is labelled ground truth.
5. A citation passes only when strict checks pass and at least one configured
   semantic layer passes. Unsupported citations are removed. A claim that loses
   all evidence is removed; the response becomes `partial` when other supported
   claims remain and `insufficient_evidence` otherwise.

The local-lite runtime enables the deterministic service by default. Setting
`CHATPRO_CITATION_ALIGNMENT_MODE=reranker` reuses the configured lazy reranker;
its threshold is model-specific. AutoDL experiments inject the pinned
multilingual BGE reranker explicitly. Windows import and offline smoke paths do
not load GPU or NLI dependencies.

## Strict rules

- Numbers include signed decimals and percentages. English month names and
  Chinese numeric months share a normalized month marker, so `April 2023` can
  support `2023 年 4 月` without weakening the year check.
- A numeric or date mismatch cannot be rescued by a high reranker score.
- A negated claim requires negation evidence. A conditional claim requires an
  `if/when/only/unless` or Chinese equivalent. A one-source comparison requires
  comparison wording in that evidence.
- ASCII entities such as `NIST`, `HTTPX`, `BERT` and product names must occur in
  the combined evidence. This catches entity substitution before semantic
  scoring.
- Alias mapping is explicit and one-way to an ID already in the current
  allowlist. It cannot make an arbitrary ID valid. Exact-ID metrics remain the
  primary benchmark; parent-family metrics are diagnostic only.

## Threshold calibration and fallbacks

`alignment_lexical_threshold`, reranker threshold and NLI threshold are
configuration, not test constants. `calibrate_alignment_threshold` consumes
labelled claim/evidence pairs and returns the threshold, confusion matrix and
full error curve. Benchmark scripts must select thresholds only from the frozen
dev assignment and persist the split hash. Held-out rows are evaluated once
after selection.

The GPU reranker already halves classified OOM batches. The alignment service
catches a verifier failure, stores only a redacted `*_error_fallback` reason,
and falls back to deterministic validation when configured. It never records
exception bodies, authorization headers, API keys, proxy values or prompts.

## Experiment layers

The M8.2 paired matrix names the layers precisely:

- `prompt-only`: Prompt v3 plus mandatory citation allowlist; no semantic
  alignment score.
- `prompt+deterministic`: all strict deterministic checks and lexical score.
- `prompt+validator+reranker`: deterministic rules plus the pinned multilingual
  reranker and dev-calibrated threshold.
- optional NLI/LLM verification is reported as its own ablation. An LLM Judge
  never becomes the reviewed answer or expected citation set.

Every raw M8.2 row stores safe validator version, per-pair deterministic/model
scores and reason codes. The SSE final event exposes validated claims and IDs;
it never exposes internal system prompts or sensitive runtime configuration.

## Measured calibration outcome

The permissive Gemma dev run recorded 104 claim/citation pairs. A 5% false
accept ceiling selected threshold 16.25 but caused 93.44% false refusal; the
uncalibrated strict layer reduced answer rate to 0.6346 and exact citation
precision/recall to 0.4247/0.4231. Full-candidate Gemma and lexical reassignment
also underperformed offline dev checks. Therefore final runs use `prompt-only`
with mandatory ID allowlisting; the independent validator remains available as
an opt-in layer and the negative evidence is retained rather than hidden.
