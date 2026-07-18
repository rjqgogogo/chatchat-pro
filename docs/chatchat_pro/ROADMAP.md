# ChatChat Pro implementation roadmap

## 1. Product goal

Build an enterprise-grade Chinese RAG application on top of
Langchain-Chatchat 0.3.x. The finished system must demonstrate source-level
secondary development rather than a configuration-only deployment.

The product supports:

1. PDF, Markdown, TXT and Office document ingestion.
2. MinerU/OCR complex-document parsing with a lightweight fallback parser.
3. Document fingerprinting and incremental create/update/delete synchronization.
4. Adaptive BM25/vector/Multi-Query/HyDE retrieval, RRF fusion and reranking.
5. Source/page/chunk citations and evidence-bound answers.
6. Tenant, role and knowledge-base isolation.
7. Offline retrieval/generation evaluation and Langfuse-compatible tracing.
8. A complete Windows local profile; VPS deployment is a deferred follow-up.

## 2. Target architecture

Add the following package under `libs/chatchat-server/chatchat_pro/`:

```text
chatchat_pro/
├── api/                 # FastAPI routes and dependencies
├── config/              # typed settings and profile loading
├── domain/              # tenant, document, chunk, citation, retrieval models
├── ingestion/           # parsers, normalizers, chunkers, fingerprinting
├── indexing/            # incremental planner, embedding cache, vector adapters
├── retrieval/           # query router, BM25/vector search, RRF, reranker
├── generation/          # evidence prompt, answer/citation validation
├── tenancy/             # identity, role checks and namespace filters
├── evaluation/          # datasets, metrics and benchmark runner
└── observability/       # trace/span interface and Langfuse adapter
```

Upstream integration should use adapters around existing knowledge-base services,
chat routes and configuration. Avoid a broad rewrite of upstream code.

## 3. Runtime profiles

### local-lite (this computer)

- Python 3.11 virtual environment
- Remote OpenAI-compatible LLM
- Remote embedding/rerank API, or a small CPU model
- SQLite metadata store
- FAISS or Chroma vector store
- In-process BM25
- File-based cache and JSONL traces

### Deferred VPS profile (outside the current goal)

The interfaces for PostgreSQL, Redis, Milvus, MinerU and Langfuse remain part of
the implementation, but live VPS provisioning, Nginx, TLS and public exposure
start only after the Windows local goal passes all acceptance criteria.

## 4. Milestones and acceptance criteria

Implementation status: **M0-M8 complete; Windows local Definition of Done
verified**. M9 remains deferred to a later deployment goal. Each completed
milestone was verified and committed before work started on the next milestone.

Local production hardening status (2026-07-18): **complete**. `corpus_v2` has
24 pinned public sources, `qa_v2` has 150 reviewed questions, real CPU
embedding/reranking and DeepSeek-compatible generation runs are recorded,
SQLite tenancy is persistent, upload/OCR/prompt-injection security tests pass,
local request controls and concurrent load evidence are recorded, and the
Windows CI workflow plus final evidence documents are present. M9 remains
outside this goal.

M8.1 GPU retrieval optimization status (2026-07-18): **complete with one
documented quality miss**. The AutoDL opt-in profile, fixed dev/test split,
three chunk configurations, multilingual embedding/reranker matrix, 11-system
ablation, 60-row real SSE run, GPU load/stability evidence and loopback service
are reproducible. Held-out retrieval targets passed; generation citation
precision remained 0.5390 versus the 0.70 goal and is retained as a limitation.

M8.2 generation-quality status (2026-07-19): **complete with exact citation
precision below target**. Claim-level structured generation, citation
allowlisting/alignment ablations, dev-selected context packing, false-refusal
reduction and DeepSeek tail controls are implemented. Fixed60 answer rate/false
refusal/p95 improved to 0.940/0.060/7.138 s and full150 to
0.938/0.062/5.532 s. Exact citation precision was 0.626 fixed60 and 0.670
full150 versus the 0.70 goal; the miss and all negative ablations are retained.

### M0 - Reproducible upstream baseline

Deliverables:

- Python 3.11 `.venv` and editable upstream install.
- `chatpro doctor` command showing Python, configuration and dependency health.
- A smoke test that imports upstream knowledge-base and chat modules.
- Documentation of upstream version and baseline limitations.

Acceptance:

- Unit smoke tests pass on Windows.
- No API key is required for import-only tests.

### M1 - ChatChat Pro skeleton and typed configuration

Deliverables:

- Package layout from section 2.
- Pydantic settings loaded from environment variables.
- Dependency interfaces for parser, metadata store, vector store, reranker,
  tracer and model client.
- FastAPI router mounted under `/api/chatpro/v1`.

Acceptance:

- `/health` and `/config/safe` return valid typed responses.
- Secret values never appear in logs or safe configuration output.

### M2 - Complex-document ingestion

Deliverables:

- Parser protocol plus PyMuPDF/Markdown/TXT implementations.
- MinerU service adapter and OCR fallback adapter.
- Canonical document model retaining title hierarchy, tables, images/captions,
  page number and source path.
- Structure-aware chunking with parent/child relationships.

Acceptance:

- Fixtures cover native PDF, scanned PDF, table PDF, Markdown and TXT.
- Each output chunk contains source, page and stable chunk identifiers.
- Parser failures return actionable structured errors.

### M3 - Incremental index and embedding cache

Deliverables:

- SHA-256 document fingerprint and chunk fingerprint.
- Index plan with `create`, `update`, `delete`, `unchanged` operations.
- Idempotent synchronization and rollback on partial failure.
- Embedding cache keyed by model + normalized chunk hash.

Acceptance:

- Re-importing unchanged documents performs zero embedding calls.
- Editing one section only re-embeds affected chunks.
- Deleting a source removes metadata, keyword entries and vectors.

### M4 - Adaptive hybrid retrieval

Deliverables:

- Query classifier/router for factual, exact-keyword, semantic and multi-hop
  questions.
- BM25 and vector retrievers with tenant/knowledge-base metadata filters.
- Multi-Query and optional HyDE expansion.
- Configurable RRF fusion and BGE/API reranking.
- Deduplication, context budget selection and citation assembly.

Acceptance:

- Retrieval always enforces namespace filters.
- Every returned context has a stable citation.
- Unit tests cover fusion, deduplication, filters and reranker failure fallback.

### M5 - Evidence-bound generation

Deliverables:

- Prompt requiring evidence-only answers.
- Citation validator that rejects references outside retrieved contexts.
- Low-evidence policy returning a clear uncertainty result.
- SSE streaming response with final structured citation payload.

Acceptance:

- Unsupported citations are removed or cause a validation failure.
- No-evidence fixtures return the configured uncertainty response.

### M6 - Multi-tenancy and permissions

Deliverables:

- Tenant, user, role and knowledge-base membership models.
- JWT/API-key authentication adapter.
- Owner/editor/viewer authorization checks.
- Tenant namespace carried through ingestion, retrieval, cache and tracing.

Acceptance:

- Cross-tenant document retrieval tests return zero results.
- Viewer accounts cannot mutate knowledge bases.
- Audit events record actor, action, resource and outcome.

### M7 - Evaluation and observability

Deliverables:

- Versioned JSONL evaluation dataset with at least 120 Chinese QA examples.
- Hit@K, Recall@K, MRR, citation precision and refusal accuracy.
- Optional RAGAS/LLM-as-a-Judge generation evaluation.
- JSONL tracer plus Langfuse adapter.
- Before/after benchmark comparing upstream baseline and ChatChat Pro.

Acceptance:

- `scripts/run_chatpro_benchmark.ps1` produces timestamped raw and summary files.
- README claims link to reproducible benchmark artifacts.
- Failure cases are categorized and included in an error-analysis report.

### M8 - Windows local demo and portfolio packaging

Deliverables:

- One-command Windows local initialization, health check and launch scripts.
- Local database initialization, readiness checks and reproducible sample data.
- A local demo using the configured remote model API and FAISS/Chroma.
- Architecture diagram, API examples, demo screenshots and interview notes.

Acceptance:

- A fresh Windows Python 3.11 environment can start from documented commands.
- Health checks pass and a sample document can be uploaded and queried.
- Repository contains no secret or private test data.

### M9 - VPS deployment (deferred follow-up goal)

After M0-M8 are complete, a separate goal may add Docker Compose, PostgreSQL,
Redis, Milvus, MinerU service deployment, Nginx, TLS, backup and a public demo.
M9 is not part of the current local implementation goal.

## 5. Benchmark policy

The resume currently contains target metrics. The repository must replace them
with measured evidence. Store benchmark data as:

```text
benchmarks/
├── datasets/<version>.jsonl
├── runs/<timestamp>/raw.jsonl
├── runs/<timestamp>/summary.json
└── reports/error_analysis.md
```

Record model IDs, embedding model, reranker, chunk strategy, top-k, dataset
version and git commit in every run.

## 6. Definition of done

The current project goal is complete when M0-M8 acceptance criteria pass, the
local profile runs end-to-end on Windows, tests and benchmark commands are
reproducible, and the README explains both upstream capabilities and personal
modifications. M9 begins only under a later deployment goal.
