"""Public evaluation source manifests, acquisition and OCR evidence models."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import date
from enum import StrEnum
from pathlib import Path, PurePosixPath
from statistics import fmean
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SOURCE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{2,79}$")


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def redact_url(url: str) -> str:
    """Remove credentials and request parameters before persisting a URL."""

    return str(
        httpx.URL(url).copy_with(
            username=None,
            password=None,
            query=None,
            fragment=None,
        )
    )


class SourceManifestEntry(BaseModel):
    """One pinned, publicly redistributable or downloader-managed source."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_id: str
    title: str = Field(min_length=2)
    original_url: HttpUrl
    organization: str = Field(min_length=2)
    document_type: Literal["markdown", "text", "html", "pdf", "image"]
    acquired_at: date
    license: str = Field(min_length=2)
    license_url: HttpUrl
    usage_notes: str = Field(min_length=4)
    sha256: str
    local_path: str
    normalized_path: str | None = None
    requires_ocr: bool
    page_count: int = Field(ge=1)
    character_count: int = Field(ge=0)

    @field_validator("source_id")
    @classmethod
    def validate_source_id(cls, value: str) -> str:
        if not SOURCE_ID_PATTERN.fullmatch(value):
            raise ValueError("source_id must be a stable lowercase identifier")
        return value

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        normalized = value.casefold()
        if not SHA256_PATTERN.fullmatch(normalized):
            raise ValueError("sha256 must contain exactly 64 lowercase hex characters")
        return normalized

    @field_validator("local_path", "normalized_path")
    @classmethod
    def validate_relative_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\\" in value:
            raise ValueError("local paths must use POSIX separators")
        path = PurePosixPath(value)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError("local path must be a safe relative path")
        if path.parts[0] in {".", ""}:
            raise ValueError("local path must be a normalized relative path")
        return str(path)


def load_source_manifest(path: Path) -> list[SourceManifestEntry]:
    entries: list[SourceManifestEntry] = []
    source_ids: set[str] = set()
    local_paths: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                entry = SourceManifestEntry.model_validate_json(line)
            except Exception as exc:
                location = f"{path}:{line_number}"
                raise ValueError(f"Invalid source manifest at {location}") from exc
            if entry.source_id in source_ids:
                raise ValueError(f"Duplicate source_id: {entry.source_id}")
            if entry.local_path in local_paths:
                raise ValueError(f"Duplicate local_path: {entry.local_path}")
            source_ids.add(entry.source_id)
            local_paths.add(entry.local_path)
            entries.append(entry)
    if not entries:
        raise ValueError(f"Source manifest is empty: {path}")
    return entries


class DownloadStatus(StrEnum):
    DOWNLOADED = "downloaded"
    SKIPPED = "skipped"
    FAILED = "failed"


class DownloadResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    url: str
    local_path: str
    status: DownloadStatus
    attempts: int = Field(ge=0)
    bytes_written: int = Field(ge=0)
    sha256: str | None = None
    error_code: str | None = None
    error_message: str | None = None


class SourceDownloader:
    """Idempotent downloader with bounded retry and checksum verification."""

    def __init__(
        self,
        *,
        client: httpx.Client,
        retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        if retries < 0:
            raise ValueError("retries must be non-negative")
        self.client = client
        self.retries = retries
        self.backoff_seconds = backoff_seconds

    def download(self, entry: SourceManifestEntry, root: Path) -> DownloadResult:
        target = root.joinpath(*PurePosixPath(entry.local_path).parts)
        if target.is_file() and sha256_file(target) == entry.sha256:
            return DownloadResult(
                source_id=entry.source_id,
                url=redact_url(str(entry.original_url)),
                local_path=entry.local_path,
                status=DownloadStatus.SKIPPED,
                attempts=0,
                bytes_written=target.stat().st_size,
                sha256=entry.sha256,
            )

        attempts = 0
        last_code = "download_failed"
        last_message = "Source acquisition failed."
        for attempt in range(self.retries + 1):
            attempts = attempt + 1
            try:
                response = self.client.get(str(entry.original_url))
                if response.status_code == 429 or response.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"transient HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                content = response.content
                actual_sha = sha256_bytes(content)
                if actual_sha != entry.sha256:
                    return self._failed(
                        entry,
                        attempts,
                        "sha256_mismatch",
                        f"Expected {entry.sha256}, received {actual_sha}.",
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(f".{target.name}.chatpro-download")
                try:
                    temporary.write_bytes(content)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
                return DownloadResult(
                    source_id=entry.source_id,
                    url=redact_url(str(entry.original_url)),
                    local_path=entry.local_path,
                    status=DownloadStatus.DOWNLOADED,
                    attempts=attempts,
                    bytes_written=len(content),
                    sha256=actual_sha,
                )
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                last_code = f"http_{status}"
                last_message = f"Source server returned HTTP {status}."
                retryable = status == 429 or status >= 500
                if not retryable:
                    break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_code = type(exc).__name__.casefold()
                last_message = f"Source request failed with {type(exc).__name__}."
            if attempt < self.retries and self.backoff_seconds:
                time.sleep(self.backoff_seconds * (2**attempt))
        return self._failed(entry, attempts, last_code, last_message)

    @staticmethod
    def _failed(
        entry: SourceManifestEntry,
        attempts: int,
        error_code: str,
        error_message: str,
    ) -> DownloadResult:
        return DownloadResult(
            source_id=entry.source_id,
            url=redact_url(str(entry.original_url)),
            local_path=entry.local_path,
            status=DownloadStatus.FAILED,
            attempts=attempts,
            bytes_written=0,
            error_code=error_code,
            error_message=error_message,
        )


def write_failure_report(path: Path, results: list[DownloadResult]) -> None:
    failures = [result for result in results if result.status == DownloadStatus.FAILED]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for result in failures:
            stream.write(result.model_dump_json(exclude_none=True) + "\n")


def normalize_html_to_markdown(html: str, *, source_url: str) -> str:
    """Convert the primary HTML document body while retaining useful structure."""

    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(html, "html.parser")
    for element in soup.select("script, style, nav, footer, aside, noscript"):
        element.decompose()
    content = soup.find("main") or soup.find("article") or soup.body or soup
    markdown = markdownify(str(content), heading_style="ATX", bullets="-")
    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()
    return f"<!-- Source: {source_url} -->\n\n{markdown}\n"


class OcrLine(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    bounding_box: list[list[float]] | None = None


class OcrQualityRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_count: int = Field(ge=0)
    alphanumeric_ratio: float = Field(ge=0, le=1)
    mean_confidence: float = Field(ge=0, le=1)
    sample_status: Literal["pending_manual_review", "reviewed_pass", "reviewed_fail"]
    review_notes: str = ""


class OcrPageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    page: int = Field(ge=1)
    engine: str
    engine_version: str
    image_sha256: str
    duration_ms: float = Field(ge=0)
    lines: list[OcrLine]
    text: str
    line_count: int = Field(ge=0)
    character_count: int = Field(ge=0)
    mean_confidence: float = Field(ge=0, le=1)
    quality: OcrQualityRecord

    @classmethod
    def from_lines(
        cls,
        *,
        source_id: str,
        page: int,
        engine: str,
        engine_version: str,
        image_sha256: str,
        duration_ms: float,
        lines: list[OcrLine],
    ) -> "OcrPageResult":
        text = "\n".join(line.text for line in lines)
        mean_confidence = fmean(line.confidence for line in lines) if lines else 0.0
        alphanumeric = sum(character.isalnum() for character in text)
        visible = sum(not character.isspace() for character in text)
        ratio = alphanumeric / visible if visible else 0.0
        quality = OcrQualityRecord(
            character_count=len(text),
            alphanumeric_ratio=ratio,
            mean_confidence=mean_confidence,
            sample_status="pending_manual_review",
        )
        return cls(
            source_id=source_id,
            page=page,
            engine=engine,
            engine_version=engine_version,
            image_sha256=image_sha256,
            duration_ms=duration_ms,
            lines=lines,
            text=text,
            line_count=len(lines),
            character_count=len(text),
            mean_confidence=mean_confidence,
            quality=quality,
        )


def write_ocr_results(path: Path, results: list[OcrPageResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for result in results:
            stream.write(result.model_dump_json() + "\n")


def write_manifest(path: Path, entries: list[SourceManifestEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for entry in entries:
            stream.write(
                json.dumps(entry.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )
