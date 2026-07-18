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
