from __future__ import annotations

import base64
from pathlib import Path

import fitz
import httpx
import pytest
from docx import Document as WordDocument

from chatchat_pro.domain.documents import ElementKind
from chatchat_pro.ingestion.chunker import StructureAwareChunker
from chatchat_pro.ingestion.errors import ParserError
from chatchat_pro.ingestion.parsers import (
    DocxParser,
    MarkdownParser,
    MinerUParser,
    OCRFallbackAdapter,
    ParserRegistry,
    PyMuPDFParser,
    TextParser,
)


def _make_pdf(path: Path, pages: list[str]) -> Path:
    document = fitz.open()
    for content in pages:
        page = document.new_page()
        page.insert_text(
            (72, 72), content, fontsize=16 if content.startswith("标题") else 11
        )
    document.save(path)
    document.close()
    return path


@pytest.mark.asyncio
async def test_markdown_and_txt_keep_structure_source_and_page(tmp_path):
    markdown = tmp_path / "guide.md"
    markdown.write_text(
        "# 总则\n\n第一段。\n\n## 参数\n\n| 名称 | 值 |\n|---|---|\n| timeout | 30 |",
        encoding="utf-8",
    )
    text = tmp_path / "notes.txt"
    text.write_text("第一段。\n\n第二段。", encoding="utf-8")

    md_doc = await MarkdownParser().parse(markdown)
    txt_doc = await TextParser().parse(text)

    assert [
        item.text for item in md_doc.elements if item.kind == ElementKind.HEADING
    ] == [
        "总则",
        "参数",
    ]
    assert any(item.kind == ElementKind.TABLE for item in md_doc.elements)
    assert all(
        item.page == 1 and item.source == str(markdown) for item in md_doc.elements
    )
    assert len(txt_doc.elements) == 2


@pytest.mark.asyncio
async def test_native_table_and_scanned_pdf_fixtures(tmp_path):
    native = _make_pdf(tmp_path / "native.pdf", ["标题一\n原生 PDF 正文", "第二页内容"])
    table = _make_pdf(
        tmp_path / "table.pdf", ["字段 | 类型 | 说明\nid | string | 标识"]
    )
    scanned = tmp_path / "scanned.pdf"
    document = fitz.open()
    page = document.new_page()
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    page.insert_image(page.rect, stream=png)
    document.save(scanned)
    document.close()

    calls: list[int] = []

    async def fake_ocr(page_number: int, image: bytes) -> str:
        calls.append(page_number)
        assert image.startswith(b"\x89PNG")
        return "扫描页 OCR 文本"

    parser = PyMuPDFParser(ocr=OCRFallbackAdapter(fake_ocr))
    native_doc = await parser.parse(native)
    table_doc = await parser.parse(table)
    scanned_doc = await parser.parse(scanned)

    assert {item.page for item in native_doc.elements} == {1, 2}
    assert any(item.kind == ElementKind.TABLE for item in table_doc.elements)
    assert scanned_doc.elements[0].text == "扫描页 OCR 文本"
    assert scanned_doc.elements[0].metadata["parser"] == "ocr"
    assert calls == [1]


@pytest.mark.asyncio
async def test_docx_and_mineru_adapters_return_canonical_documents(tmp_path):
    word_path = tmp_path / "office.docx"
    word = WordDocument()
    word.add_heading("制度", level=1)
    word.add_paragraph("适用于全部员工。")
    word.add_table(rows=2, cols=2).cell(0, 0).text = "字段"
    word.save(word_path)

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/parse"
        return httpx.Response(
            200,
            json={
                "pages": [
                    {
                        "page": 3,
                        "blocks": [
                            {"type": "heading", "text": "复杂文档"},
                            {"type": "table", "text": "A | B"},
                        ],
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    mineru = MinerUParser("http://mineru.test", client=client)
    dummy_pdf = tmp_path / "complex.pdf"
    dummy_pdf.write_bytes(b"synthetic-pdf")

    docx_result = await DocxParser().parse(word_path)
    mineru_result = await mineru.parse(dummy_pdf)
    await client.aclose()

    assert any(item.kind == ElementKind.HEADING for item in docx_result.elements)
    assert any(item.kind == ElementKind.TABLE for item in docx_result.elements)
    assert mineru_result.elements[0].page == 3
    assert mineru_result.elements[1].kind == ElementKind.TABLE


@pytest.mark.asyncio
async def test_structure_aware_chunks_have_stable_citations_and_parent_links(tmp_path):
    source = tmp_path / "stable.md"
    source.write_text("# A\n\n内容一。\n\n## B\n\n内容二。", encoding="utf-8")
    document = await MarkdownParser().parse(source)
    chunker = StructureAwareChunker(max_chars=20, overlap_chars=4)

    first = chunker.chunk(document)
    second = chunker.chunk(document)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    parents = {chunk.chunk_id: chunk for chunk in first if chunk.role == "parent"}
    children = [chunk for chunk in first if chunk.role == "child"]
    assert children
    assert all(chunk.parent_id in parents for chunk in children)
    assert all(chunk.source == str(source) and chunk.page >= 1 for chunk in first)
    assert all(chunk.citation_id for chunk in first)
    assert all(
        chunk.chunk_id in parents[chunk.parent_id].child_ids for chunk in children
    )


@pytest.mark.asyncio
async def test_registry_failures_are_structured_and_actionable(tmp_path):
    missing = tmp_path / "missing.pdf"
    unknown = tmp_path / "unknown.bin"
    unknown.write_bytes(b"data")
    registry = ParserRegistry.local_default()

    with pytest.raises(ParserError) as missing_error:
        await registry.parse(missing)
    with pytest.raises(ParserError) as suffix_error:
        await registry.parse(unknown)

    assert missing_error.value.code == "source_not_found"
    assert missing_error.value.action
    assert suffix_error.value.code == "unsupported_format"
    assert suffix_error.value.as_dict()["source"].endswith("unknown.bin")
