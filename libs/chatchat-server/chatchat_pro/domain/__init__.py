"""Domain models shared by ChatChat Pro components."""

from chatchat_pro.domain.documents import (
    CanonicalDocument,
    DocumentChunk,
    DocumentElement,
    ElementKind,
)
from chatchat_pro.domain.retrieval import RetrievalResult, RetrievalScope

__all__ = [
    "CanonicalDocument",
    "DocumentChunk",
    "DocumentElement",
    "ElementKind",
    "RetrievalResult",
    "RetrievalScope",
]
