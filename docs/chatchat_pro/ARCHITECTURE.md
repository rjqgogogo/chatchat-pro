# ChatChat Pro architecture

ChatChat Pro is an extension package under
`libs/chatchat-server/chatchat_pro/`. It keeps upstream routes and services
available while mounting a separate `/api/chatpro/v1` boundary.

```mermaid
flowchart LR
    Client["Windows demo / API client"] --> Auth["JWT or API-key adapter"]
    Auth --> API["FastAPI /api/chatpro/v1"]
    API --> Ingest["Parser registry and structure chunker"]
    Ingest --> Plan["SHA-256 incremental planner"]
    Plan --> Cache["Tenant-scoped embedding cache"]
    Plan --> SQLite["SQLite metadata and keyword rows"]
    Plan --> Vector["Vector adapter: local cosine / FAISS profile"]
    API --> Router["Query router and Multi-Query / HyDE"]
    Router --> BM25["BM25"]
    Router --> Vector
    BM25 --> RRF["Weighted RRF and rerank"]
    Vector --> RRF
    RRF --> Budget["Dedup and context budget"]
    Budget --> Generate["Evidence-only generation"]
    Generate --> Validate["Citation validator"]
    Validate --> SSE["Token events and typed final payload"]
    API --> Audit["JSONL audit"]
    API --> Trace["JSONL spans / Langfuse adapter"]
```

## Local-lite defaults

| Concern | Default | Optional adapter |
| --- | --- | --- |
| Chat | remote OpenAI-compatible API | deterministic evidence model for smoke |
| Embedding | remote OpenAI-compatible API | `BAAI/bge-small-zh-v1.5` CPU adapter |
| Metadata | SQLite | PostgreSQL port |
| Vector | local cosine rows, FAISS profile | Chroma or Milvus port |
| Parsing | PyMuPDF, Markdown, TXT, DOCX | MinerU and OCR service |
| Rerank | RRF, remote rerank API | local CrossEncoder/BGE-compatible service |
| Trace | JSONL | Langfuse |

PostgreSQL, Redis, Milvus, MinerU and Langfuse are represented by typed ports or
lazy adapters. Their service provisioning belongs to the later M9 goal.

The local demo UI is a dependency-free page at `/chatpro`; it calls the same
authenticated upload, retrieve and SSE endpoints as API clients. Real-model
benchmark evidence is kept under `benchmarks/runs/` and never uses the hash
embedding fallback.

## Local API screenshot

![Local Swagger routes](images/local_swagger.png)

## Isolation boundary

The authenticated identity supplies `tenant_id`; knowledge-base membership
supplies the allowed role. Index rows, embedding-cache keys, BM25/vector search,
citations, audit events and trace spans all carry the exact
`tenant_id/knowledge_base_id` namespace.

## AutoDL GPU retrieval extension

```mermaid
flowchart LR
    Q["Chinese user query"] --> X["query-only multilingual expansion"]
    Q --> B["BM25"]
    Q --> V["BGE-M3 vector"]
    X --> V
    B --> F["weighted RRF"]
    V --> F
    F --> D["document/section candidates plus global fallback"]
    D --> G["BGE Gemma Yes-logit rerank"]
    G --> C["multi-hop diversity and parent context"]
    C --> T["dev-calibrated evidence threshold"]
    T --> A["SSE answer or insufficient_evidence"]
```

Child chunks carry enriched title/section text only for retrieval; generation
receives raw citation text. Model imports are lazy and isolated in the GPU
profile. Every hierarchical filter has a global fallback and never reads QA
expected source IDs.

## M8.2 claim-generation boundary

```mermaid
flowchart LR
    R["Frozen ranked contexts"] --> P["Generation-only packer"]
    P --> V3["Prompt v3 typed claims"]
    V3 --> J["JSON parse + one bounded repair"]
    J --> W["Request-local citation allowlist"]
    W --> A["Optional deterministic / Gemma alignment"]
    A --> S["Adjacent claim citations"]
    S --> E["Validated token events + typed final SSE"]
```

The default is the dev-selected `prompt-only` alignment layer: typed parsing and
the citation allowlist are mandatory, while semantic removal is opt-in because
the M8.2 Gemma calibration over-deleted valid dev citations. JSON mode and the
DeepSeek thinking toggle are typed settings; non-DeepSeek compatible profiles
leave them disabled/default unless explicitly configured.
