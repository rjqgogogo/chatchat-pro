# M8.2 generation latency optimization

M8.2 measures user-visible end-to-end latency and does not substitute retrieval
microbenchmarks for SSE latency. Baseline and final comparisons use the same
remote model, frozen 60 questions, final M8.1 retrieval raw file and network
profile. Cold and warm deterministic caches are reported separately.

## Stage contract

Each final SSE answer contains non-negative milliseconds for:

- query preprocess, including routing and permitted expansion;
- retrieval and rerank;
- generation-only context packing;
- model connection to the first provider token;
- complete provider generation;
- structured parse, including at most one bounded repair;
- citation/alignment validation;
- end-to-end total.

The benchmark stores p50/p95/p99 per stage and the ten slowest request IDs.
`started` is emitted before retrieval and `retrieval` immediately after context
packing. Consequently `first_event_latency` measures SSE responsiveness, while
`first_token_latency` measures the first validated answer token. It is not
compared directly with the M8.1 provider-first-token field without an explicit
label.

## Implemented controls

- One long-lived `httpx.AsyncClient` per model adapter, with bounded connection
  and keep-alive pools, separate connect/read/write/pool timeouts, and redacted
  URL representation.
- Deterministic temperature zero and a configurable output-token ceiling.
- Retry only transport failures before the first token, HTTP 429 and 5xx. A
  stream interruption after output starts is classified and never replayed.
- A generation total deadline produces a typed final error rather than an
  orphaned stream. The outer local request control remains a second boundary.
- Factual/exact routes already bypass multi-query expansion. Complex routes keep
  the retrieval behavior frozen.
- Context packing dynamically uses Top3/5/8, a character budget, table priority,
  multi-source diversity, duplicate removal and same-parent merge.
- Bounded LRU caches cover only deterministic context packs and claim/evidence
  alignment. Keys include versions, policy, model/revision where applicable,
  citation IDs and evidence hashes. Final generated answers are never
  precomputed or cached.
- Alignment reranking batches all passages for one claim. The existing GPU
  adapter halves classified OOM batches; the service falls back to deterministic
  checks with a redacted reason.

These controls do not disable citation validation. Provider connection and
generation long tails remain an external boundary and are reported from raw
runs rather than hidden through sample removal.

## Measured evidence

Fixed60 p50/p95 moved from `3.342/14.885 s` to `2.172/7.138 s`; paired p95
delta was `-7,747.6 ms` with 95% CI `[-10,989.7, -5,143.1]`. Full150
p50/p95/p99 was `2.160/5.532/7.813 s`. DeepSeek thinking mode was the main
tail source: dev p95 was 25.085 s at 900 tokens and 51.242 s at 1,800 tokens,
whereas explicit non-thinking JSON mode reduced dev p95 to 4.752 s. The one
remaining full-run validation failure (`qa_v2_072`) took 16.713 s and remains
in the slow list.

Evidence is in the fixed60 comparison and `m8-2-all150-final-20260719-f424b6b5`
summary/latency artifacts.
