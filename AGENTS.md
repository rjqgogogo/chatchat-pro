# ChatChat Pro repository guidance

## Objective

Turn the upstream Langchain-Chatchat 0.3.x codebase into **ChatChat Pro**, an
interview-ready enterprise RAG system with complex-document ingestion,
incremental indexing, adaptive hybrid retrieval, tenant isolation, evaluation,
and observability.

Read `docs/chatchat_pro/ROADMAP.md` before changing code. Work milestone by
milestone and keep the repository runnable after every milestone.

## Development constraints

- Use Python 3.11 from `.venv`; do not use the machine-wide Python 3.14.
- Preserve the upstream license and attribution. Keep the remote named
  `upstream`; a future personal GitHub remote should be named `origin`.
- Keep ChatChat Pro additions under clear extension points such as
  `chatchat_pro/` and narrowly patch upstream modules only when integration
  requires it.
- The default local profile must run without a local LLM or large GPU:
  OpenAI-compatible remote chat/embedding/rerank APIs + SQLite/FAISS are the
  baseline. PostgreSQL, Redis, Milvus, MinerU and Langfuse are opt-in profiles.
- The current goal is local-first. Complete the Windows implementation,
  automated tests, benchmark and local demo before doing any VPS, Nginx, TLS or
  public deployment work. VPS deployment belongs to a later goal.
- Never commit API keys, passwords, tokens, private documents, model weights,
  generated indexes, `.env`, `.venv`, or runtime data.
- Every feature needs unit tests. Retrieval or quality claims need a reproducible
  dataset, command, raw result file, and summary under `benchmarks/`.
- Do not hard-code benchmark numbers from the resume. Measure them and update the
  documentation with actual results.
- Prefer typed Pydantic models, dependency injection, async I/O at API boundaries,
  structured logging, explicit exceptions, and small testable modules.
- Keep public API schemas stable where practical. Document any upstream behavior
  change in `docs/chatchat_pro/CHANGELOG.md`.

## Required verification

Run the narrowest relevant checks after each edit, then before a milestone commit:

```powershell
.\.venv\Scripts\python.exe -m pytest libs/chatchat-server/tests/chatchat_pro -q
.\.venv\Scripts\python.exe -m ruff check libs/chatchat-server/chatchat_pro libs/chatchat-server/tests/chatchat_pro
```

Before declaring the project complete, also run:

```powershell
.\.venv\Scripts\python.exe -m pytest libs/chatchat-server/tests -q
.\scripts\run_chatpro_benchmark.ps1
```

## Commit discipline

Use small phase commits, for example:

- `chore: bootstrap chatpro development environment`
- `feat: add tenant-aware document ingestion`
- `feat: add adaptive hybrid retrieval pipeline`
- `feat: add incremental indexing and embedding cache`
- `feat: add evaluation and tracing`
- `docs: add deployment and benchmark evidence`
