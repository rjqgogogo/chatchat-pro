from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from chatchat_pro.evaluation.sources import (
    DownloadStatus,
    OcrLine,
    OcrPageResult,
    SourceDownloader,
    SourceManifestEntry,
    load_source_manifest,
    normalize_html_to_markdown,
    sha256_file,
    write_failure_report,
)


def _entry(**overrides: object) -> SourceManifestEntry:
    payload: dict[str, object] = {
        "source_id": "fastapi-readme",
        "title": "FastAPI README",
        "original_url": "https://example.test/fastapi.md",
        "organization": "FastAPI",
        "document_type": "markdown",
        "acquired_at": "2026-07-18",
        "license": "MIT",
        "license_url": "https://example.test/license",
        "usage_notes": "Pinned public project documentation.",
        "sha256": "a" * 64,
        "local_path": "markdown/fastapi.md",
        "requires_ocr": False,
        "page_count": 1,
        "character_count": 120,
    }
    payload.update(overrides)
    return SourceManifestEntry.model_validate(payload)


def test_source_manifest_is_strict_and_rejects_unsafe_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="relative path"):
        _entry(local_path="../private.txt")
    with pytest.raises(ValueError):
        _entry(sha256="not-a-digest")

    manifest = tmp_path / "manifest.jsonl"
    item = _entry()
    manifest.write_text(
        "\n".join([item.model_dump_json(), item.model_dump_json()]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate source_id"):
        load_source_manifest(manifest)


def test_downloader_skips_valid_existing_file_without_network(tmp_path: Path) -> None:
    content = b"# FastAPI\n\nPinned documentation.\n"
    import hashlib

    entry = _entry(sha256=hashlib.sha256(content).hexdigest())
    target = tmp_path / entry.local_path
    target.parent.mkdir(parents=True)
    target.write_bytes(content)

    def unexpected_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"network request was made for {request.url}")

    with httpx.Client(transport=httpx.MockTransport(unexpected_request)) as client:
        result = SourceDownloader(client=client).download(entry, tmp_path)

    assert result.status == DownloadStatus.SKIPPED
    assert result.attempts == 0
    assert result.bytes_written == len(content)


def test_downloader_retries_transient_failure_and_checks_sha(tmp_path: Path) -> None:
    content = b"public source"
    import hashlib

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, content=content, request=request)

    entry = _entry(
        sha256=hashlib.sha256(content).hexdigest(), local_path="pdf/source.pdf"
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = SourceDownloader(client=client, retries=2, backoff_seconds=0).download(
            entry, tmp_path
        )

    assert result.status == DownloadStatus.DOWNLOADED
    assert result.attempts == 2
    assert (tmp_path / entry.local_path).read_bytes() == content


def test_downloader_reports_checksum_failure_without_partial_file(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"changed", request=request)

    entry = _entry(
        local_path="markdown/source.md",
        original_url="https://user:password@example.test/source?token=secret#private",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = SourceDownloader(client=client, retries=0).download(entry, tmp_path)

    assert result.status == DownloadStatus.FAILED
    assert result.error_code == "sha256_mismatch"
    assert not (tmp_path / entry.local_path).exists()

    report = tmp_path / "failures.jsonl"
    write_failure_report(report, [result])
    record = json.loads(report.read_text(encoding="utf-8"))
    assert record["source_id"] == entry.source_id
    assert record["error_code"] == "sha256_mismatch"
    serialized = json.dumps(record).lower()
    assert "authorization" not in serialized
    assert "password" not in serialized
    assert "secret" not in serialized


def test_html_normalization_preserves_headings_tables_and_code() -> None:
    html = """
    <html><head><title>Guide</title></head><body>
      <nav>menu</nav><main><h1>Install</h1><p>Use the command.</p>
      <table><tr><th>Option</th><th>Value</th></tr>
      <tr><td>timeout</td><td>30</td></tr></table>
      <pre><code>chatpro doctor</code></pre></main><footer>copyright</footer>
    </body></html>
    """
    markdown = normalize_html_to_markdown(html, source_url="https://example.test")

    assert "# Install" in markdown
    assert "| Option | Value |" in markdown
    assert "chatpro doctor" in markdown
    assert "menu" not in markdown
    assert "Source: https://example.test" in markdown


def test_ocr_result_records_engine_confidence_and_quality() -> None:
    result = OcrPageResult.from_lines(
        source_id="scan-1",
        page=1,
        engine="rapidocr-onnxruntime",
        engine_version="1.3.8",
        image_sha256="b" * 64,
        duration_ms=42.5,
        lines=[
            OcrLine(text="Public meeting notice", confidence=0.96),
            OcrLine(text="18 July 2026", confidence=0.84),
        ],
    )

    assert result.text == "Public meeting notice\n18 July 2026"
    assert result.line_count == 2
    assert result.character_count == 34
    assert result.mean_confidence == pytest.approx(0.9)
    assert result.quality.sample_status == "pending_manual_review"
    assert 0 < result.quality.alphanumeric_ratio <= 1


def test_committed_public_source_and_ocr_evidence_is_complete() -> None:
    repository_root = Path(__file__).resolve().parents[4]
    manifest_path = repository_root / "benchmarks/datasets/source_manifest_v2.jsonl"
    ocr_path = repository_root / "benchmarks/datasets/ocr_results_v2.jsonl"
    sources_root = repository_root / "benchmarks/sources/qa_v2"

    entries = load_source_manifest(manifest_path)
    type_counts = {
        kind: sum(entry.document_type == kind for entry in entries)
        for kind in {entry.document_type for entry in entries}
    }
    assert len(entries) == 24
    assert type_counts["markdown"] >= 8
    assert type_counts["pdf"] >= 8
    assert type_counts["image"] >= 4
    assert sum(entry.requires_ocr for entry in entries) >= 4
    assert len({entry.sha256 for entry in entries}) == len(entries)

    ocr_results = [
        OcrPageResult.model_validate_json(line)
        for line in ocr_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_by_id = {entry.source_id: entry for entry in entries}
    assert len(ocr_results) == 4
    assert all(result.engine == "rapidocr-onnxruntime" for result in ocr_results)
    assert all(result.line_count >= 20 for result in ocr_results)
    assert all(result.quality.review_notes for result in ocr_results)
    statuses = [result.quality.sample_status for result in ocr_results]
    assert statuses.count("reviewed_pass") == 3
    assert statuses.count("reviewed_fail") == 1
    for result in ocr_results:
        entry = manifest_by_id[result.source_id]
        assert result.image_sha256 == entry.sha256
        assert sha256_file(sources_root / entry.local_path) == entry.sha256
