# qa_v2 methodology

## Public source corpus

`corpus_v2` starts from the 24 pinned public sources in
`benchmarks/datasets/source_manifest_v2.jsonl`. The source mix is deliberately
heterogeneous:

| Source kind | Count | Acquisition path |
| --- | ---: | --- |
| Markdown | 8 | pinned open-source release tags |
| RST text | 1 | pinned open-source release tag |
| native PDF | 11 | NIST/CISA/OWASP/arXiv public URLs |
| scanned image | 4 | Wikimedia Commons public files |

The manifest records the source organization, original URL, license or use
statement, acquisition date, SHA-256, local relative path, OCR requirement,
page count and extracted character count. Raw source files are downloader
managed under the Git-ignored `benchmarks/sources/qa_v2/` directory. This keeps
large publications and author-retained arXiv papers out of Git while retaining
a byte-for-byte reproducible acquisition path.

Run the acquisition and strict checksum verification on Windows with:

```powershell
$env:CHATPRO_EVAL_PROXY = "http://PROXY_HOST:PROXY_PORT" # only when needed
.\.venv\Scripts\python.exe scripts\download_chatpro_eval_sources.py
```

To rebuild the manifest after an intentional source-catalog review:

```powershell
.\.venv\Scripts\python.exe scripts\download_chatpro_eval_sources.py `
  --refresh-manifest --run-ocr
```

The downloader uses bounded timeouts, exponential retries, a descriptive user
agent, temporary-file replacement, SHA-256 verification and a JSONL failure
list. Windows `curl.exe` is a controlled fallback for public hosts whose edge
policy rejects Python HTTP clients. Proxy values and URL query parameters are
excluded from persisted reports.

## OCR quality evidence

The four scanned samples run through `rapidocr-onnxruntime` on CPU. The committed
`benchmarks/datasets/ocr_results_v2.jsonl` contains the engine version, image
SHA-256, latency, bounding boxes, recognized text, line confidence and quality
statistics. A visual sample review checks issuer, date, subject, body and
recipient coverage. Three samples pass with minor accent or line-break errors;
one low-contrast sample is marked `reviewed_fail` because a full body line is
missing. That failed sample is excluded from answer-bearing QA until corrected.

## qa_v2 construction status

Question authoring follows source extraction and stable chunk generation. The
target is 150-200 Chinese questions with evidence spans and stable citation
identifiers. The validator will enforce category distribution, evidence
existence, citation/page validity, unanswerable-question invariants, near
duplicate limits and source coverage. Candidate generation may use an LLM, but
every accepted item must pass evidence-location validation and a manual style
review. No `qa_v1` template item or deterministic-hash metric is reused as final
quality evidence.

The completed `qa_v2` dataset contains 150 items with this measured distribution:

| Category | Count |
| --- | ---: |
| `single_fact` | 40 |
| `table_numeric_condition` | 25 |
| `cross_section` | 25 |
| `multi_document` | 20 |
| `paraphrase` | 20 |
| `unanswerable` | 20 |

The committed validation report records 23 covered source documents, a maximum
question trigram similarity of `0.60`, zero validator issues and SHA-256 values
for both corpus and QA files. Re-run the local audit with:

```powershell
.\.venv\Scripts\python.exe scripts\validate_chatpro_qa_v2.py `
  --candidate benchmarks\datasets\qa_v2.jsonl `
  --corpus benchmarks\datasets\corpus_v2.jsonl `
  --output benchmarks\work\qa_v2_validated.jsonl `
  --report benchmarks\work\qa_v2_validation.json
.\.venv\Scripts\python.exe -m pytest libs\chatchat-server\tests\chatchat_pro\test_qa_v2_validation.py -q
```

## Fixed development and held-out test split

M8.1 uses a versioned 60-item development / 90-item held-out test split. Seed
`20260755` stratifies by category, difficulty and answerability; it was selected
before model tuning because it also puts every one of the 23 QA-bearing sources
in both partitions. Retrieval and query-expansion code sees only the question.
It never receives the answer, expected source/chunk/citation or evidence span.

```powershell
.\.venv\Scripts\python.exe scripts\split_chatpro_qa_v2.py
```

The assignments are in
[`qa_v2_split.jsonl`](../../benchmarks/datasets/qa_v2_split.jsonl), and the
dataset/split SHA-256 values, strata and source coverage are in
[`qa_v2_split_manifest.json`](../../benchmarks/datasets/qa_v2_split_manifest.json).

All model/chunk/weight/threshold choices use dev. Held-out test is read only for
stage/final reporting, and final reports also include all 150 rows. The M8.1
manual audit stratified 50 baseline failures; 36/40 answerable failures found
the named document but not sufficient evidence, illustrating both wrong-chunk
ranking and document-title leakage. Ten unanswerable false accepts confirmed
the need for dev-only threshold calibration. No row was deleted or changed;
`qa_v2_061` remains explicitly flagged for a second annotation review.

Alternative chunk configurations are compared with source-scoped normalized
evidence-span containment because chunk IDs legitimately change. Expected
sources, chunks, answers and spans are never passed to query expansion or
online retrieval. The frozen split SHA-256 is
`3a38fbc271189da6f2fb190fa35ee893d62afb32441fc785b79266b7f82bf503`.
Development selects models, chunking, fusion, candidate limits and thresholds;
the held-out partition is evaluated only at phase boundaries and for final
selection.

To reproduce the LLM-assisted authoring from the downloader-managed corpus, use
the configured model without printing its credential. The Windows system curl
transport is useful when a Python/OpenSSL connection is unstable:

```powershell
.\.venv\Scripts\python.exe scripts\author_chatpro_qa_v2.py `
  --transport curl --proxy $env:CHATPRO_LLM_PROXY --batch-size 3
```

Authoring is resumable through the ignored checkpoint under `benchmarks/work/`.
The final checked-in QA file is produced only after the validator promotion
command succeeds.
