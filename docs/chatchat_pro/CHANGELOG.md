# ChatChat Pro changelog

## Unreleased

### Added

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
