"""Acquire the pinned public corpus_v2 sources and produce OCR evidence."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPOSITORY_ROOT / "libs" / "chatchat-server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from chatchat_pro.evaluation.sources import (  # noqa: E402
    DownloadStatus,
    OcrLine,
    OcrPageResult,
    SourceDownloader,
    SourceManifestEntry,
    load_source_manifest,
    sha256_bytes,
    sha256_file,
    write_failure_report,
    write_manifest,
    write_ocr_results,
)


ACQUIRED_AT = "2026-07-18"
USER_AGENT = "ChatChat-Pro-Evaluation/2.0 (+public-corpus-manifest)"


@dataclass(frozen=True)
class CatalogSource:
    source_id: str
    title: str
    original_url: str
    organization: str
    document_type: str
    license: str
    license_url: str
    usage_notes: str
    local_path: str
    requires_ocr: bool = False


def _github(
    source_id: str,
    title: str,
    repository: str,
    tag: str,
    filename: str,
    license_name: str,
    license_file: str = "LICENSE",
) -> CatalogSource:
    return CatalogSource(
        source_id=source_id,
        title=title,
        original_url=(
            f"https://raw.githubusercontent.com/{repository}/{tag}/{filename}"
        ),
        organization=repository.split("/")[0],
        document_type="text" if filename.endswith(".rst") else "markdown",
        license=license_name,
        license_url=(
            f"https://github.com/{repository}/blob/{tag}/{license_file}"
        ),
        usage_notes=f"Public project documentation pinned to tag {tag}.",
        local_path=f"markup/{source_id}{Path(filename).suffix}",
    )


CATALOG: tuple[CatalogSource, ...] = (
    _github(
        "fastapi-readme-0.115.0",
        "FastAPI README 0.115.0",
        "fastapi/fastapi",
        "0.115.0",
        "README.md",
        "MIT",
    ),
    _github(
        "pydantic-readme-2.11.1",
        "Pydantic README 2.11.1",
        "pydantic/pydantic",
        "v2.11.1",
        "README.md",
        "MIT",
    ),
    _github(
        "requests-readme-2.32.3",
        "Requests README 2.32.3",
        "psf/requests",
        "v2.32.3",
        "README.md",
        "Apache-2.0",
        "LICENSE",
    ),
    _github(
        "flask-readme-3.1.0",
        "Flask README 3.1.0",
        "pallets/flask",
        "3.1.0",
        "README.md",
        "BSD-3-Clause",
        "LICENSE.txt",
    ),
    _github(
        "sqlalchemy-readme-2.0.36",
        "SQLAlchemy README 2.0.36",
        "sqlalchemy/sqlalchemy",
        "rel_2_0_36",
        "README.rst",
        "MIT",
    ),
    _github(
        "faiss-readme-1.9.0",
        "FAISS README 1.9.0",
        "facebookresearch/faiss",
        "v1.9.0",
        "README.md",
        "MIT",
    ),
    _github(
        "pymupdf-readme-1.24.10",
        "PyMuPDF README 1.24.10",
        "pymupdf/PyMuPDF",
        "1.24.10",
        "README.md",
        "AGPL-3.0",
        "COPYING",
    ),
    _github(
        "httpx-readme-0.27.2",
        "HTTPX README 0.27.2",
        "encode/httpx",
        "0.27.2",
        "README.md",
        "BSD-3-Clause",
    ),
    _github(
        "uvicorn-readme-0.30.6",
        "Uvicorn README 0.30.6",
        "encode/uvicorn",
        "0.30.6",
        "README.md",
        "BSD-3-Clause",
    ),
    CatalogSource(
        "nist-sp-800-53r5",
        "Security and Privacy Controls for Information Systems and Organizations",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf",
        "NIST",
        "pdf",
        "United States Government Work",
        "https://www.nist.gov/open/copyrights",
        "Official public NIST Special Publication 800-53 Revision 5.",
        "pdf/nist-sp-800-53r5.pdf",
    ),
    CatalogSource(
        "nist-sp-800-63b",
        "Digital Identity Guidelines: Authentication and Lifecycle Management",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf",
        "NIST",
        "pdf",
        "United States Government Work",
        "https://www.nist.gov/open/copyrights",
        "Official public NIST Special Publication 800-63B.",
        "pdf/nist-sp-800-63b.pdf",
    ),
    CatalogSource(
        "nist-sp-800-218",
        "Secure Software Development Framework Version 1.1",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-218.pdf",
        "NIST",
        "pdf",
        "United States Government Work",
        "https://www.nist.gov/open/copyrights",
        "Official public NIST Special Publication 800-218.",
        "pdf/nist-sp-800-218.pdf",
    ),
    CatalogSource(
        "nist-sp-800-160v1r1",
        "Engineering Trustworthy Secure Systems",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-160v1r1.pdf",
        "NIST",
        "pdf",
        "United States Government Work",
        "https://www.nist.gov/open/copyrights",
        "Official public NIST Special Publication 800-160 Volume 1 Revision 1.",
        "pdf/nist-sp-800-160v1r1.pdf",
    ),
    CatalogSource(
        "nist-sp-800-207",
        "Zero Trust Architecture",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf",
        "NIST",
        "pdf",
        "United States Government Work",
        "https://www.nist.gov/open/copyrights",
        "Official public NIST Special Publication 800-207.",
        "pdf/nist-sp-800-207.pdf",
    ),
    CatalogSource(
        "nist-ai-rmf-1.0",
        "Artificial Intelligence Risk Management Framework 1.0",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
        "NIST",
        "pdf",
        "United States Government Work",
        "https://www.nist.gov/open/copyrights",
        "Official public NIST AI Risk Management Framework 1.0.",
        "pdf/nist-ai-rmf-1.0.pdf",
    ),
    CatalogSource(
        "cisa-zero-trust-maturity-model-v2",
        "Zero Trust Maturity Model Version 2.0",
        "https://www.cisa.gov/sites/default/files/2023-04/zero_trust_maturity_model_v2_508.pdf",
        "CISA",
        "pdf",
        "United States Government Work",
        "https://www.cisa.gov/about/website-policies",
        "Official public CISA publication.",
        "pdf/cisa-zero-trust-maturity-model-v2.pdf",
    ),
    CatalogSource(
        "owasp-asvs-4.0.3",
        "OWASP Application Security Verification Standard 4.0.3",
        "https://github.com/OWASP/ASVS/releases/download/v4.0.3_release/OWASP.Application.Security.Verification.Standard.4.0.3-en.pdf",
        "OWASP Foundation",
        "pdf",
        "CC BY-SA 4.0",
        "https://github.com/OWASP/ASVS/blob/v4.0.3_release/LICENSE.md",
        "Public release asset from the pinned OWASP ASVS 4.0.3 release.",
        "pdf/owasp-asvs-4.0.3.pdf",
    ),
    CatalogSource(
        "arxiv-attention-is-all-you-need",
        "Attention Is All You Need",
        "https://arxiv.org/pdf/1706.03762.pdf",
        "arXiv",
        "pdf",
        "arXiv distribution license; author rights retained",
        "https://arxiv.org/licenses/nonexclusive-distrib/1.0/",
        "Downloader-managed public research paper; redistribution rights retained by authors.",
        "pdf/arxiv-1706.03762.pdf",
    ),
    CatalogSource(
        "arxiv-bert",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "https://arxiv.org/pdf/1810.04805.pdf",
        "arXiv",
        "pdf",
        "arXiv distribution license; author rights retained",
        "https://arxiv.org/licenses/nonexclusive-distrib/1.0/",
        "Downloader-managed public research paper; redistribution rights retained by authors.",
        "pdf/arxiv-1810.04805.pdf",
    ),
    CatalogSource(
        "arxiv-rag",
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "https://arxiv.org/pdf/2005.11401.pdf",
        "arXiv",
        "pdf",
        "arXiv distribution license; author rights retained",
        "https://arxiv.org/licenses/nonexclusive-distrib/1.0/",
        "Downloader-managed public research paper; redistribution rights retained by authors.",
        "pdf/arxiv-2005.11401.pdf",
    ),
    CatalogSource(
        "commons-sao-roque-letter",
        "1996 Sao Roque Association Thank-you Letter",
        "https://upload.wikimedia.org/wikipedia/commons/0/0e/1996-Oficio-Agradecimento-Associacao-Sao-Roque_01.jpg",
        "Wikimedia Commons",
        "image",
        "CC BY 4.0",
        "https://commons.wikimedia.org/wiki/File:1996-Oficio-Agradecimento-Associacao-Sao-Roque_01.jpg",
        "Public scanned Portuguese document; attribution metadata is on the file page.",
        "scans/commons-sao-roque-letter.jpg",
        True,
    ),
    CatalogSource(
        "commons-tibagi-chamber-letter",
        "1996 Tibagi Municipal Chamber Letter",
        "https://upload.wikimedia.org/wikipedia/commons/d/d0/1996-Oficio-Camara-Municipal-de-Tibagi-Convoca-Presidente-para-homenagem.jpg",
        "Wikimedia Commons",
        "image",
        "CC BY 4.0",
        "https://commons.wikimedia.org/wiki/File:1996-Oficio-Camara-Municipal-de-Tibagi-Convoca-Presidente-para-homenagem.jpg",
        "Public scanned Portuguese document; attribution metadata is on the file page.",
        "scans/commons-tibagi-chamber-letter.jpg",
        True,
    ),
    CatalogSource(
        "commons-apae-invitation",
        "APAE Sol Nascente School Invitation",
        "https://upload.wikimedia.org/wikipedia/commons/d/d0/APAE_-_Escola_Sol_Nascente_convida_Banda_Municipal_para_abrilhantar_festividade.jpg",
        "Wikimedia Commons",
        "image",
        "Public domain",
        "https://commons.wikimedia.org/wiki/File:APAE_-_Escola_Sol_Nascente_convida_Banda_Municipal_para_abrilhantar_festividade.jpg",
        "Public-domain scanned Portuguese document.",
        "scans/commons-apae-invitation.jpg",
        True,
    ),
    CatalogSource(
        "commons-apae-thanks",
        "APAE Tibagi Participation Thank-you Letter",
        "https://upload.wikimedia.org/wikipedia/commons/3/31/APAE_Tibagi_Agradece_Participa%C3%A7%C3%A3o_da_Banda_Municipal_de_Tibagi.jpg",
        "Wikimedia Commons",
        "image",
        "Public domain",
        "https://commons.wikimedia.org/wiki/File:APAE_Tibagi_Agradece_Participa%C3%A7%C3%A3o_da_Banda_Municipal_de_Tibagi.jpg",
        "Public-domain scanned Portuguese document.",
        "scans/commons-apae-thanks.jpg",
        True,
    ),
)


OCR_MANUAL_REVIEWS = {
    "commons-sao-roque-letter": (
        "reviewed_pass",
        "Visual check: issuer, date, subject, body and addressee were captured; "
        "minor accent and line-break errors remain.",
    ),
    "commons-tibagi-chamber-letter": (
        "reviewed_pass",
        "Visual check: issuer, event date/time, award purpose and recipient were "
        "captured; minor spacing errors remain.",
    ),
    "commons-apae-invitation": (
        "reviewed_pass",
        "Visual check: issuer, event schedule, request and recipient were captured; "
        "minor accent and digit errors remain.",
    ),
    "commons-apae-thanks": (
        "reviewed_fail",
        "Visual check: low-contrast body text lost a full line containing the event "
        "description; exclude this scan from answer-bearing QA until corrected.",
    ),
}


def _download_catalog_source(
    client: httpx.Client,
    source: CatalogSource,
    target: Path,
    *,
    retries: int,
    proxy: str | None,
    timeout_seconds: float,
) -> bytes:
    if target.is_file():
        return target.read_bytes()
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = client.get(source.original_url)
            response.raise_for_status()
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.chatpro-download")
            temporary.write_bytes(response.content)
            temporary.replace(target)
            return response.content
        except (httpx.HTTPError, OSError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 * (2**attempt))
    curl_path = shutil.which("curl.exe") or shutil.which("curl")
    if curl_path:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.chatpro-download")
        command = [
            curl_path,
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            str(retries),
            "--connect-timeout",
            str(min(timeout_seconds, 30.0)),
            "--max-time",
            str(timeout_seconds),
            "--user-agent",
            USER_AGENT,
            "--output",
            str(temporary),
        ]
        if proxy:
            command.extend(["--proxy", proxy])
        command.append(source.original_url)
        try:
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                timeout=timeout_seconds + 10,
            )
            temporary.replace(target)
            return target.read_bytes()
        except (subprocess.SubprocessError, OSError) as exc:
            last_error = exc
        finally:
            temporary.unlink(missing_ok=True)
    detail = type(last_error).__name__ if last_error else "unknown_error"
    raise RuntimeError(
        f"{source.source_id} failed after HTTP and curl attempts: {detail}"
    ) from last_error


def _source_stats(path: Path, document_type: str) -> tuple[int, int]:
    if document_type == "pdf":
        import fitz

        document = fitz.open(path)
        try:
            return len(document), sum(len(page.get_text()) for page in document)
        finally:
            document.close()
    if document_type == "image":
        return 1, 0
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    return 1, len(content)


def refresh_manifest(
    client: httpx.Client,
    manifest_path: Path,
    sources_root: Path,
    *,
    retries: int,
    proxy: str | None,
    timeout_seconds: float,
) -> list[SourceManifestEntry]:
    entries: list[SourceManifestEntry] = []
    failures: list[str] = []
    for source in CATALOG:
        target = sources_root / source.local_path
        try:
            content = _download_catalog_source(
                client,
                source,
                target,
                retries=retries,
                proxy=proxy,
                timeout_seconds=timeout_seconds,
            )
            page_count, character_count = _source_stats(
                target, source.document_type
            )
            entries.append(
                SourceManifestEntry(
                    **source.__dict__,
                    acquired_at=ACQUIRED_AT,
                    sha256=sha256_bytes(content),
                    page_count=page_count,
                    character_count=character_count,
                )
            )
        except Exception as exc:
            failures.append(f"{source.source_id}: {type(exc).__name__}")
    if failures:
        raise RuntimeError("Source refresh failures: " + ", ".join(failures))
    write_manifest(manifest_path, entries)
    return entries


def verify_downloads(
    client: httpx.Client,
    entries: list[SourceManifestEntry],
    sources_root: Path,
    failure_path: Path,
    *,
    retries: int,
) -> bool:
    downloader = SourceDownloader(client=client, retries=retries)
    results = [downloader.download(entry, sources_root) for entry in entries]
    write_failure_report(failure_path, results)
    downloaded = sum(result.status == DownloadStatus.DOWNLOADED for result in results)
    skipped = sum(result.status == DownloadStatus.SKIPPED for result in results)
    failed = sum(result.status == DownloadStatus.FAILED for result in results)
    print(f"sources downloaded={downloaded} verified={skipped} failed={failed}")
    return failed == 0


def run_ocr(
    entries: list[SourceManifestEntry],
    sources_root: Path,
    ocr_output: Path,
) -> None:
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    engine_version = importlib.metadata.version("rapidocr_onnxruntime")
    results: list[OcrPageResult] = []
    for entry in entries:
        if not entry.requires_ocr:
            continue
        source_path = sources_root / entry.local_path
        started = time.perf_counter()
        raw_lines, _ = engine(str(source_path))
        duration_ms = (time.perf_counter() - started) * 1000
        lines = [
            OcrLine(
                bounding_box=[[float(value) for value in point] for point in item[0]],
                text=str(item[1]),
                confidence=float(item[2]),
            )
            for item in (raw_lines or [])
            if str(item[1]).strip()
        ]
        result = OcrPageResult.from_lines(
            source_id=entry.source_id,
            page=1,
            engine="rapidocr-onnxruntime",
            engine_version=engine_version,
            image_sha256=sha256_file(source_path),
            duration_ms=duration_ms,
            lines=lines,
        )
        status, notes = OCR_MANUAL_REVIEWS[entry.source_id]
        result.quality.sample_status = status
        result.quality.review_notes = notes
        results.append(result)
    write_ocr_results(ocr_output, results)
    print(f"ocr pages={len(results)} output={ocr_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/source_manifest_v2.jsonl",
    )
    parser.add_argument(
        "--sources-root",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/sources/qa_v2",
    )
    parser.add_argument(
        "--failure-report",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/work/source_failures_v2.jsonl",
    )
    parser.add_argument(
        "--ocr-output",
        type=Path,
        default=REPOSITORY_ROOT / "benchmarks/datasets/ocr_results_v2.jsonl",
    )
    parser.add_argument(
        "--proxy",
        default=os.environ.get("CHATPRO_EVAL_PROXY"),
        help="Optional HTTP(S) proxy. Values are never persisted.",
    )
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--refresh-manifest", action="store_true")
    parser.add_argument("--run-ocr", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    headers = {"User-Agent": USER_AGENT}
    timeout = httpx.Timeout(args.timeout, connect=min(args.timeout, 30.0))
    with httpx.Client(
        proxy=args.proxy,
        follow_redirects=True,
        headers=headers,
        timeout=timeout,
    ) as client:
        if args.refresh_manifest:
            entries = refresh_manifest(
                client,
                args.manifest,
                args.sources_root,
                retries=args.retries,
                proxy=args.proxy,
                timeout_seconds=args.timeout,
            )
        else:
            entries = load_source_manifest(args.manifest)
        if not verify_downloads(
            client,
            entries,
            args.sources_root,
            args.failure_report,
            retries=args.retries,
        ):
            return 1
    if args.run_ocr:
        run_ocr(entries, args.sources_root, args.ocr_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
