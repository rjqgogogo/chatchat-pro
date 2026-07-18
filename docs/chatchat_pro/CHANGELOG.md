# ChatChat Pro changelog

## Unreleased

### Added

- M8.2 generation metric definitions, an immutable-baseline recomputation CLI,
  strict/micro/parent-family citation diagnostics, and a versioned 60-row
  human-style error audit without changing qa_v2 or its fixed split.
- Versioned Prompt v1/v2/v3 assembly, typed claim drafts, one bounded structured
  repair, allowlist-first claim cleanup, partial answers, and validated claim
  token/final SSE rendering.
- A runtime-integrated `CitationAlignmentService` with strict numeric/date/
  entity/negation/condition/comparison checks, parent-child aliasing,
  multilingual reranker/NLI ports, dev calibration, redacted fallback reasons,
  and unsupported-claim removal.
- Explainable evidence-sufficiency features/calibration and generation-only
  context packing with dynamic Top3/5/8, table/source diversity, duplicate and
  same-parent merging, stable citation aliases, budgets, and before/after audit.
- End-to-end generation stage timings, immediate started/retrieval SSE events,
  provider versus validated-token latency, pooled HTTP clients, bounded output,
  classified 429/5xx/transport retry, total deadlines, and deterministic
  context/alignment LRU caches.
- A strict M8.2 real-SSE matrix runner with fixed60/dev/test/100/all selection,
  content-addressed response checkpoints, prompt/validator/packing controls,
  safe environment and latency artifacts, dev-only threshold calibration, and
  exact-ID paired bootstrap comparisons.
- DeepSeek-compatible JSON/thinking controls, dev-selected minimal-claim prompt
  variants, explicit context document caps, and runtime `prompt-only` alignment
  defaults after deterministic/Gemma validators showed excessive dev removal.
- Committed M8.2 dev/fixed60/all150 real-SSE evidence, paired bootstrap, frozen
  retrieval regression, 4x100 GPU load/resource evidence, and an honest final
  report retaining the exact citation-precision target miss.
- A source-bound multi-document Prompt ablation is retained as a final dev
  negative result; it was not promoted to fixed60 after exact-ID quality fell.

- AutoDL RTX 5090 bootstrap/activation/doctor scripts, an isolated CUDA 12.8
  Python 3.11 profile, and an opt-in FP16/BF16 GPU smoke test.
- A fixed, source-complete 60/90 qa_v2 development/held-out split with versioned
  assignments, hashes and leakage policy.
- Lazy pinned BGE-M3, multilingual E5, BGE reranker v2 M3/Gemma GPU adapters,
  official prefix/prompt handling, classified OOM batch fallback and caches.
- Query-only multilingual expansion, hierarchical/global candidate fallback,
  multi-hop source diversity, dev-only refusal calibration, layered metrics and
  paired bootstrap significance.
- AutoDL loopback GPU service controls, real 7,311-text throughput and
  4×100-request concurrency evidence, restart/cache verification and fault
  injection tests.
- A 50-row baseline failure audit, three-way structure chunk ablation,
  11-system held-out/full retrieval evidence and two disclosed 60-row SSE
  generation ablations.

### Changed

- Generation refusal/answer denominators now distinguish answerable answers,
  unanswerable refusals, false accepts/refusals and decision accuracy.
- OpenAI-compatible SSE retries transport failures only before the first token;
  benchmark cost estimates now include input and output tokens.

- Persistent SQLite tenancy records for memberships and API keys, including
  expiry/revocation checks, a local demo UI at `/chatpro`, and a Windows CI
  workflow for the ChatChat Pro test, Ruff and QA validation gates.
- Four-way real-model `qa_v2` retrieval evidence and a real
  OpenAI-compatible streaming generation subset, including measured negative
  reranker results, latency, citation, refusal and categorized failure data.
- Upload hardening for bounded streaming reads, extension/MIME/signature
  validation, DOCX archive limits and cleanup after parser failures.
- OCR page timeouts, prompt-injection boundary wording/tests, in-process local
  request timeout/rate limiting, and concurrent Windows load evidence.

- Stable `corpus_v2` chunks with source-id-derived citations and bounded
  structure-aware references, plus a 150-item manually reviewed `qa_v2` dataset
  covering factual, numeric/conditional, cross-section, multi-document,
  paraphrase and refusal cases. The report records measured category counts,
  source coverage, question similarity and corpus/QA SHA-256 values.
- Lazy local SentenceTransformer/CrossEncoder adapters with CPU model caching,
  batched OpenAI-compatible embedding/rerank clients, bounded retries and
  credential-free model errors. The local measured models are
  `BAAI/bge-small-zh-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2`; hash
  embeddings remain restricted to explicit smoke tests.
- A 24-document public `corpus_v2` source catalog with strict manifest schema,
  idempotent checksum downloader, bounded retry/curl fallback, source/license
  metadata, and Git-ignored raw acquisition directory.
- Four real RapidOCR scanned-document records with line boxes, confidence,
  engine/version/latency metadata and explicit visual-review pass/fail notes.
- The `qa_v2` corpus and question-authoring methodology, including the boundary
  between downloader-managed public files and committed reproducibility data.
- ChatChat Pro roadmap, environment template and Windows bootstrap script.
- Local-lite and VPS-full runtime profile definitions.
- Baseline hardware and dependency audit.
- M0 import-only `chatpro doctor` command and upstream knowledge-base/chat smoke
  tests for Python 3.11.
- M1 typed `CHATPRO_*` settings, secret-free configuration projection,
  dependency ports, and versioned `/api/chatpro/v1` health/config routes mounted
  into the upstream FastAPI application.
- M2 canonical document model, PyMuPDF/Markdown/TXT/DOCX parsers, MinerU and OCR
  adapters, structured parser errors, and deterministic structure-aware
  parent/child chunks with page citations.
- M3 SHA-256 document/chunk fingerprints, create/update/delete/unchanged planner,
  tenant-scoped SQLite metadata/keyword/vector store, transactional rollback,
  and model-aware persistent embedding cache.
- M4 factual/exact/semantic/multi-hop query routing, tenant-scoped BM25 and
  cosine-vector retrieval, Multi-Query/HyDE expansion, weighted RRF, API
  reranking with failure fallback, deduplication and citation-aware budgets.
- M5 evidence-only prompt, retrieved-context citation validator, low-evidence
  response policy and `/api/chatpro/v1/chat/stream` SSE token/final events with
  a typed final citation payload.
- M6 tenant/user/knowledge-base membership models, owner/editor/viewer RBAC,
  signed JWT and hashed API-key adapters, authenticated chat namespace checks,
  and credential-redacting JSONL audit events.
- M7 versioned 120-question Chinese QA dataset, measured retrieval/citation/
  refusal metrics, deterministic before/after runner, optional generation judge
  interface, JSONL spans and a lazy Langfuse adapter.
- M8 Windows local-lite runtime factory, OpenAI-compatible chat/embedding clients,
  FAISS retrieval, deterministic smoke fallbacks, authenticated upload/retrieve
  APIs, one-command scripts, architecture/API/interview docs and demo screenshot.
- The default Windows test collection now runs deterministic upstream MCP/import
  units plus every ChatChat Pro local integration; external model/database suites
  remain explicitly opt-in with `CHATPRO_RUN_UPSTREAM_EXTERNAL=1`.
