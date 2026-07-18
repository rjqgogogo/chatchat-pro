"""In-process BM25 and cosine vector retrieval over the local-lite store."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from chatchat_pro.domain.retrieval import RetrievalCandidate, RetrievalScope
from chatchat_pro.indexing.models import StoredChunk
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore


def tokenize(text: str) -> list[str]:
    normalized = text.casefold()
    ascii_terms = re.findall(r"[a-z0-9_\-.]+", normalized)
    chinese = re.findall(r"[\u4e00-\u9fff]", normalized)
    bigrams = ["".join(chinese[index : index + 2]) for index in range(len(chinese) - 1)]
    return ascii_terms + chinese + bigrams


def _candidate(
    stored: StoredChunk,
    namespace: str,
    score: float,
    retriever: str,
) -> RetrievalCandidate:
    chunk = stored.chunk
    return RetrievalCandidate(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        text=chunk.text,
        source=chunk.source,
        page=chunk.page,
        citation_id=chunk.citation_id,
        score=score,
        retrievers=[retriever],
        namespace=namespace,
        section=" > ".join(stored.chunk.heading_path),
        kind=stored.chunk.kind.value,
        role=stored.chunk.role,
        parent_id=stored.chunk.parent_id,
    )


class BM25Retriever:
    def __init__(self, store: SQLiteIndexStore, *, k1: float = 1.5, b: float = 0.75):
        self.store = store
        self.k1 = k1
        self.b = b

    def search(
        self, query: str, scope: RetrievalScope, *, limit: int
    ) -> list[RetrievalCandidate]:
        records = self.store.search_chunks(scope.namespace)
        if not records:
            return []
        documents = [tokenize(record.chunk.text) for record in records]
        query_terms = tokenize(query)
        average_length = sum(map(len, documents)) / max(len(documents), 1)
        document_frequency = {
            term: sum(term in document for document in documents)
            for term in set(query_terms)
        }
        scored: list[RetrievalCandidate] = []
        for record, terms in zip(records, documents, strict=True):
            frequencies = Counter(terms)
            score = 0.0
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                count = document_frequency[term]
                inverse_frequency = math.log(
                    1 + (len(documents) - count + 0.5) / (count + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * len(terms) / max(average_length, 1)
                )
                score += inverse_frequency * frequency * (self.k1 + 1) / denominator
            if score > 0:
                scored.append(_candidate(record, scope.namespace, score, "bm25"))
        return sorted(scored, key=lambda item: (-item.score, item.chunk_id))[:limit]


class QueryEmbedder(Protocol):
    async def embed(
        self, texts: list[str], model: str
    ) -> Sequence[Sequence[float]]: ...


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


class VectorRetriever:
    def __init__(
        self,
        store: SQLiteIndexStore,
        embedder: QueryEmbedder,
        *,
        embedding_model: str,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.embedding_model = embedding_model

    async def search(
        self, query: str, scope: RetrievalScope, *, limit: int
    ) -> list[RetrievalCandidate]:
        vectors = await self.embedder.embed([query], self.embedding_model)
        if len(vectors) != 1:
            raise ValueError("Query embedder must return exactly one vector.")
        query_vector = vectors[0]
        scored = [
            _candidate(
                record,
                scope.namespace,
                _cosine(query_vector, record.vector),
                "vector",
            )
            for record in self.store.search_chunks(scope.namespace)
            if record.vector
        ]
        return sorted(scored, key=lambda item: (-item.score, item.chunk_id))[:limit]
