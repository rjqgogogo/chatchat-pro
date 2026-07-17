"""SHA-256 fingerprints for canonical documents and chunks."""

from __future__ import annotations

import hashlib
import json

from chatchat_pro.domain.documents import (
    CanonicalDocument,
    DocumentChunk,
    normalize_text,
)


def _sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def document_fingerprint(document: CanonicalDocument) -> str:
    """Hash canonical content, excluding machine-specific runtime metadata."""

    return _sha256(
        [
            {
                "kind": element.kind.value,
                "page": element.page,
                "heading_path": element.heading_path,
                "text": normalize_text(element.text),
            }
            for element in document.elements
        ]
    )


def chunk_fingerprint(chunk: DocumentChunk) -> str:
    """Hash embedding-relevant content and structural citation fields."""

    return _sha256(
        {
            "kind": chunk.kind.value,
            "page": chunk.page,
            "heading_path": chunk.heading_path,
            "role": chunk.role,
            "text": normalize_text(chunk.text),
        }
    )
