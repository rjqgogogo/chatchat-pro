"""Versioned JSONL evaluation dataset schemas and loaders."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class QAExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    answer: str
    answerable: bool = True
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_document_ids: list[str] = Field(default_factory=list)
    expected_citation_ids: list[str] = Field(default_factory=list)
    category: str


class CorpusItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_id: str
    citation_id: str
    title: str
    text: str
    source: str
    page: int = Field(ge=1)


def _load_jsonl(path: Path, model):
    items = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                items.append(model.model_validate(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return items


def load_dataset(path: Path) -> list[QAExample]:
    return _load_jsonl(path, QAExample)


def load_corpus(path: Path) -> list[CorpusItem]:
    return _load_jsonl(path, CorpusItem)
