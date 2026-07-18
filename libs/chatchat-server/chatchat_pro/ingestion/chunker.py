"""Structure-aware parent/child chunking with deterministic references."""

from __future__ import annotations

from chatchat_pro.domain.documents import (
    CanonicalDocument,
    DocumentChunk,
    DocumentElement,
    ElementKind,
    normalize_text,
    stable_digest,
)


class StructureAwareChunker:
    def __init__(self, *, max_chars: int = 800, overlap_chars: int = 100) -> None:
        if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("Require max_chars > overlap_chars >= 0.")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def split_text(self, text: str) -> list[str]:
        text = normalize_text(text)
        if len(text) <= self.max_chars:
            return [text] if text else []
        parts: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.max_chars, len(text))
            if end < len(text):
                boundary = max(
                    text.rfind(mark, start, end)
                    for mark in ("。", "！", "？", "\n", ";", "；")
                )
                if boundary > start + self.max_chars // 2:
                    end = boundary + 1
            parts.append(text[start:end].strip())
            if end == len(text):
                break
            start = max(end - self.overlap_chars, start + 1)
        return [part for part in parts if part]

    @staticmethod
    def _parent(document: CanonicalDocument, element: DocumentElement) -> DocumentChunk:
        heading = (
            element.text if element.kind == ElementKind.HEADING else document.title
        )
        heading_path = element.heading_path or (heading,)
        chunk_id = stable_digest(
            document.document_id,
            element.page,
            heading_path,
            "parent",
            prefix="chk_",
        )
        return DocumentChunk(
            chunk_id=chunk_id,
            document_id=document.document_id,
            text=heading,
            source=document.source,
            page=element.page,
            kind=ElementKind.HEADING,
            heading_path=heading_path,
            role="parent",
        )

    def chunk(self, document: CanonicalDocument) -> list[DocumentChunk]:
        if not document.elements:
            return []
        output: list[DocumentChunk] = []
        parents: dict[str, DocumentChunk] = {}
        current_parent: DocumentChunk | None = None
        for element in document.elements:
            if element.kind == ElementKind.HEADING or current_parent is None:
                current_parent = self._parent(document, element)
                if current_parent.chunk_id not in parents:
                    parents[current_parent.chunk_id] = current_parent
                    output.append(current_parent)
                if element.kind == ElementKind.HEADING:
                    continue
            for part_index, part in enumerate(self.split_text(element.text)):
                chunk_id = stable_digest(
                    document.document_id,
                    element.element_id,
                    part_index,
                    part,
                    prefix="chk_",
                )
                child = DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    text=part,
                    source=document.source,
                    page=element.page,
                    kind=element.kind,
                    heading_path=element.heading_path,
                    role="child",
                    parent_id=current_parent.chunk_id,
                    metadata={"element_id": element.element_id},
                )
                current_parent.child_ids.append(child.chunk_id)
                output.append(child)
        return output
