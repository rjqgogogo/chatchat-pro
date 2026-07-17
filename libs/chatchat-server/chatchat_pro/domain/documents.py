"""Canonical document and chunk models used across ingestion and retrieval."""

from __future__ import annotations

import hashlib
import re
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def normalize_text(text: str) -> str:
    """Normalize layout whitespace while preserving paragraph boundaries."""

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def stable_digest(*parts: object, prefix: str = "") -> str:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return prefix + hashlib.sha256(payload).hexdigest()[:24]


class ElementKind(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    IMAGE = "image"
    CAPTION = "caption"
    CODE = "code"


class DocumentElement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    element_id: str
    kind: ElementKind
    text: str
    source: str
    page: int = Field(ge=1)
    heading_path: tuple[str, ...] = ()
    metadata: dict[str, object] = Field(default_factory=dict)


class CanonicalDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    source: str
    title: str
    media_type: str
    parser: str
    elements: list[DocumentElement]
    metadata: dict[str, object] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    text: str
    source: str
    page: int = Field(ge=1)
    kind: ElementKind
    heading_path: tuple[str, ...] = ()
    role: Literal["parent", "child"]
    parent_id: str | None = None
    child_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)

    @property
    def citation_id(self) -> str:
        return f"{self.document_id}:p{self.page}:{self.chunk_id[-10:]}"


def make_element(
    *,
    document_id: str,
    kind: ElementKind,
    text: str,
    source: Path,
    page: int,
    heading_path: tuple[str, ...] = (),
    metadata: dict[str, object] | None = None,
    ordinal: int = 0,
) -> DocumentElement:
    clean = normalize_text(text)
    element_id = stable_digest(
        document_id,
        page,
        kind.value,
        heading_path,
        clean,
        ordinal,
        prefix="el_",
    )
    return DocumentElement(
        element_id=element_id,
        kind=kind,
        text=clean,
        source=str(source),
        page=page,
        heading_path=heading_path,
        metadata=metadata or {},
    )


def document_id_for(source: Path) -> str:
    normalized_source = source.resolve().as_posix().casefold()
    return stable_digest(normalized_source, prefix="doc_")
