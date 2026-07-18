"""Lightweight local parsers plus optional MinerU and OCR adapters."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from chatchat_pro.domain.documents import (
    CanonicalDocument,
    DocumentElement,
    ElementKind,
    document_id_for,
    make_element,
    normalize_text,
)
from chatchat_pro.ingestion.errors import ParserError


def _ensure_source(source: Path, parser: str) -> None:
    if not source.is_file():
        raise ParserError(
            code="source_not_found",
            source=source,
            parser=parser,
            message="Document source does not exist or is not a file.",
            action="Check the source path and retry the ingestion request.",
        )


def _document(
    source: Path,
    parser: str,
    media_type: str,
    elements: list[DocumentElement],
    *,
    metadata: dict[str, object] | None = None,
) -> CanonicalDocument:
    title = next(
        (item.text for item in elements if item.kind == ElementKind.HEADING),
        source.stem,
    )
    return CanonicalDocument(
        document_id=document_id_for(source),
        source=str(source),
        title=title,
        media_type=media_type,
        parser=parser,
        elements=elements,
        metadata=metadata or {},
    )


class TextParser:
    name = "text"

    async def parse(self, source: Path, **options: Any) -> CanonicalDocument:
        del options
        _ensure_source(source, self.name)

        def read() -> str:
            try:
                return source.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                return source.read_text(encoding="gb18030")

        content = await asyncio.to_thread(read)
        document_id = document_id_for(source)
        paragraphs = [part for part in re.split(r"\n\s*\n", content) if part.strip()]
        elements = [
            make_element(
                document_id=document_id,
                kind=ElementKind.PARAGRAPH,
                text=paragraph,
                source=source,
                page=1,
                ordinal=index,
            )
            for index, paragraph in enumerate(paragraphs)
        ]
        return _document(source, self.name, "text/plain", elements)


class MarkdownParser:
    name = "markdown"

    async def parse(self, source: Path, **options: Any) -> CanonicalDocument:
        del options
        _ensure_source(source, self.name)
        content = await asyncio.to_thread(source.read_text, encoding="utf-8-sig")
        document_id = document_id_for(source)
        elements: list[DocumentElement] = []
        heading_levels: dict[int, str] = {}
        lines = content.splitlines()
        index = 0
        ordinal = 0
        while index < len(lines):
            line = lines[index].strip()
            if not line:
                index += 1
                continue
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if heading_match:
                level = len(heading_match.group(1))
                heading_levels = {
                    key: value for key, value in heading_levels.items() if key < level
                }
                heading_levels[level] = heading_match.group(2).strip()
                path = tuple(heading_levels[key] for key in sorted(heading_levels))
                elements.append(
                    make_element(
                        document_id=document_id,
                        kind=ElementKind.HEADING,
                        text=heading_match.group(2),
                        source=source,
                        page=1,
                        heading_path=path,
                        ordinal=ordinal,
                    )
                )
                ordinal += 1
                index += 1
                continue
            if line.startswith("|") and line.count("|") >= 2:
                table_lines: list[str] = []
                while index < len(lines) and lines[index].strip().startswith("|"):
                    table_lines.append(lines[index].strip())
                    index += 1
                elements.append(
                    make_element(
                        document_id=document_id,
                        kind=ElementKind.TABLE,
                        text="\n".join(table_lines),
                        source=source,
                        page=1,
                        heading_path=tuple(
                            heading_levels[key] for key in sorted(heading_levels)
                        ),
                        ordinal=ordinal,
                    )
                )
                ordinal += 1
                continue
            paragraph: list[str] = []
            while index < len(lines) and lines[index].strip():
                if re.match(r"^#{1,6}\s+", lines[index]) or (
                    lines[index].strip().startswith("|")
                    and lines[index].count("|") >= 2
                ):
                    break
                paragraph.append(lines[index].strip())
                index += 1
            if paragraph:
                elements.append(
                    make_element(
                        document_id=document_id,
                        kind=ElementKind.PARAGRAPH,
                        text="\n".join(paragraph),
                        source=source,
                        page=1,
                        heading_path=tuple(
                            heading_levels[key] for key in sorted(heading_levels)
                        ),
                        ordinal=ordinal,
                    )
                )
                ordinal += 1
            else:
                index += 1
        return _document(source, self.name, "text/markdown", elements)


OCRCallable = Callable[[int, bytes], str | Awaitable[str]]


class OCRTimeoutError(TimeoutError):
    """Raised when an OCR page exceeds the configured local timeout."""


class OCRFallbackAdapter:
    """Vendor-neutral OCR page adapter; RapidOCR can be injected by callers."""

    def __init__(self, recognize: OCRCallable, *, timeout: float = 30.0) -> None:
        if timeout <= 0:
            raise ValueError("OCR timeout must be positive.")
        self._recognize = recognize
        self.timeout = timeout

    async def recognize_page(self, page_number: int, image: bytes) -> str:
        try:
            if inspect.iscoroutinefunction(self._recognize):
                result = await asyncio.wait_for(
                    self._recognize(page_number, image), timeout=self.timeout
                )
            else:
                result = await asyncio.wait_for(
                    asyncio.to_thread(self._recognize, page_number, image),
                    timeout=self.timeout,
                )
            if inspect.isawaitable(result):
                result = await asyncio.wait_for(result, timeout=self.timeout)
            return normalize_text(result)
        except TimeoutError as exc:
            raise OCRTimeoutError(
                f"OCR page {page_number} exceeded {self.timeout:.1f}s."
            ) from exc


class PyMuPDFParser:
    name = "pymupdf"

    def __init__(self, ocr: OCRFallbackAdapter | None = None) -> None:
        self.ocr = ocr

    @staticmethod
    def _extract(source: Path) -> list[dict[str, object]]:
        import fitz

        document = fitz.open(source)
        pages: list[dict[str, object]] = []
        try:
            for page_number, page in enumerate(document, start=1):
                blocks: list[dict[str, object]] = []
                page_dict = page.get_text("dict")
                for block in page_dict.get("blocks", []):
                    if "lines" not in block:
                        continue
                    spans = [
                        span
                        for line in block["lines"]
                        for span in line.get("spans", [])
                    ]
                    text = "\n".join(str(span.get("text", "")) for span in spans)
                    text = normalize_text(text)
                    if not text:
                        continue
                    blocks.append(
                        {
                            "text": text,
                            "max_size": max(
                                (float(span.get("size", 0)) for span in spans),
                                default=0,
                            ),
                        }
                    )
                pages.append(
                    {
                        "page": page_number,
                        "blocks": blocks,
                        "image": page.get_pixmap(matrix=fitz.Matrix(1, 1)).tobytes(
                            "png"
                        )
                        if not blocks
                        else b"",
                        "image_count": len(page.get_images(full=True)),
                    }
                )
        finally:
            document.close()
        return pages

    async def parse(self, source: Path, **options: Any) -> CanonicalDocument:
        del options
        _ensure_source(source, self.name)
        try:
            pages = await asyncio.to_thread(self._extract, source)
        except Exception as exc:
            raise ParserError(
                code="pdf_parse_failed",
                source=source,
                parser=self.name,
                message=f"PyMuPDF failed with {type(exc).__name__}.",
                action="Verify the PDF, then enable MinerU or OCR for complex files.",
            ) from exc

        document_id = document_id_for(source)
        elements: list[DocumentElement] = []
        heading_path: tuple[str, ...] = ()
        ordinal = 0
        for page_data in pages:
            page_number = int(page_data["page"])
            blocks = list(page_data["blocks"])
            if not blocks and self.ocr is not None:
                try:
                    text = await self.ocr.recognize_page(
                        page_number, bytes(page_data["image"])
                    )
                except OCRTimeoutError as exc:
                    raise ParserError(
                        code="ocr_timeout",
                        source=source,
                        parser=self.name,
                        message="OCR did not finish within the configured timeout.",
                        action="Reduce page complexity or increase the OCR timeout.",
                    ) from exc
                if text:
                    elements.append(
                        make_element(
                            document_id=document_id,
                            kind=ElementKind.PARAGRAPH,
                            text=text,
                            source=source,
                            page=page_number,
                            heading_path=heading_path,
                            metadata={"parser": "ocr"},
                            ordinal=ordinal,
                        )
                    )
                    ordinal += 1
            for block in blocks:
                text = str(block["text"])
                if text.count("|") >= 2:
                    kind = ElementKind.TABLE
                elif float(block["max_size"]) >= 14 and len(text) <= 120:
                    kind = ElementKind.HEADING
                    heading_path = (text,)
                elif text.startswith(("图", "表")) and len(text) <= 120:
                    kind = ElementKind.CAPTION
                else:
                    kind = ElementKind.PARAGRAPH
                elements.append(
                    make_element(
                        document_id=document_id,
                        kind=kind,
                        text=text,
                        source=source,
                        page=page_number,
                        heading_path=heading_path,
                        metadata={"parser": self.name},
                        ordinal=ordinal,
                    )
                )
                ordinal += 1
        return _document(
            source,
            self.name,
            "application/pdf",
            elements,
            metadata={"pages": len(pages)},
        )


class DocxParser:
    name = "python-docx"

    @staticmethod
    def _extract(source: Path) -> tuple[list[tuple[str, str]], list[str]]:
        from docx import Document

        document = Document(source)
        paragraphs = [
            (paragraph.style.name, paragraph.text)
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        tables = [
            "\n".join(" | ".join(cell.text for cell in row.cells) for row in table.rows)
            for table in document.tables
        ]
        return paragraphs, tables

    async def parse(self, source: Path, **options: Any) -> CanonicalDocument:
        del options
        _ensure_source(source, self.name)
        try:
            paragraphs, tables = await asyncio.to_thread(self._extract, source)
        except Exception as exc:
            raise ParserError(
                code="docx_parse_failed",
                source=source,
                parser=self.name,
                message=f"python-docx failed with {type(exc).__name__}.",
                action="Verify the DOCX file or convert it to PDF.",
            ) from exc
        document_id = document_id_for(source)
        elements: list[DocumentElement] = []
        heading_path: tuple[str, ...] = ()
        ordinal = 0
        for style, text in paragraphs:
            kind = (
                ElementKind.HEADING
                if style.lower().startswith("heading")
                else ElementKind.PARAGRAPH
            )
            if kind == ElementKind.HEADING:
                heading_path = (text,)
            elements.append(
                make_element(
                    document_id=document_id,
                    kind=kind,
                    text=text,
                    source=source,
                    page=1,
                    heading_path=heading_path,
                    ordinal=ordinal,
                )
            )
            ordinal += 1
        for table in tables:
            elements.append(
                make_element(
                    document_id=document_id,
                    kind=ElementKind.TABLE,
                    text=table,
                    source=source,
                    page=1,
                    heading_path=heading_path,
                    ordinal=ordinal,
                )
            )
            ordinal += 1
        return _document(
            source,
            self.name,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            elements,
        )


class MinerUParser:
    name = "mineru"

    def __init__(
        self,
        endpoint: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.client = client
        self.timeout = timeout

    async def parse(self, source: Path, **options: Any) -> CanonicalDocument:
        _ensure_source(source, self.name)
        client = self.client or httpx.AsyncClient(timeout=self.timeout)
        close_client = self.client is None
        try:
            response = await client.post(
                f"{self.endpoint}/parse",
                files={
                    "file": (source.name, await asyncio.to_thread(source.read_bytes))
                },
                data={key: str(value) for key, value in options.items()},
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise ParserError(
                code="mineru_service_failed",
                source=source,
                parser=self.name,
                message=f"MinerU request failed with {type(exc).__name__}.",
                action="Check the MinerU endpoint or use the PyMuPDF/OCR fallback.",
            ) from exc
        finally:
            if close_client:
                await client.aclose()

        document_id = document_id_for(source)
        elements: list[DocumentElement] = []
        heading_path: tuple[str, ...] = ()
        ordinal = 0
        for page in payload.get("pages", []):
            page_number = int(page.get("page", 1))
            for block in page.get("blocks", []):
                block_type = str(block.get("type", "paragraph"))
                try:
                    kind = ElementKind(block_type)
                except ValueError:
                    kind = ElementKind.PARAGRAPH
                text = str(block.get("text", ""))
                if kind == ElementKind.HEADING:
                    heading_path = tuple(block.get("heading_path") or [text])
                elements.append(
                    make_element(
                        document_id=document_id,
                        kind=kind,
                        text=text,
                        source=source,
                        page=page_number,
                        heading_path=tuple(block.get("heading_path") or heading_path),
                        metadata={"parser": self.name},
                        ordinal=ordinal,
                    )
                )
                ordinal += 1
        return _document(source, self.name, "application/pdf", elements)


class ParserRegistry:
    def __init__(self, parsers: dict[str, object]) -> None:
        self.parsers = {suffix.casefold(): parser for suffix, parser in parsers.items()}

    @classmethod
    def local_default(
        cls, *, ocr: OCRFallbackAdapter | None = None
    ) -> "ParserRegistry":
        return cls(
            {
                ".pdf": PyMuPDFParser(ocr=ocr),
                ".md": MarkdownParser(),
                ".markdown": MarkdownParser(),
                ".txt": TextParser(),
                ".docx": DocxParser(),
            }
        )

    async def parse(self, source: Path, **options: Any) -> CanonicalDocument:
        if not source.is_file():
            _ensure_source(source, "registry")
        parser = self.parsers.get(source.suffix.casefold())
        if parser is None:
            source_type = source.suffix or "this source"
            raise ParserError(
                code="unsupported_format",
                source=source,
                parser="registry",
                message=f"No parser is registered for {source_type}.",
                action="Use PDF, Markdown, TXT or DOCX, or register an adapter.",
            )
        return await parser.parse(source, **options)
