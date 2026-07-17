"""Ephemeral FAISS search over tenant-filtered local-lite vector rows."""

from __future__ import annotations

from chatchat_pro.domain.retrieval import RetrievalCandidate, RetrievalScope
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore
from chatchat_pro.retrieval.search import QueryEmbedder, _candidate


class FaissVectorRetriever:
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
        import faiss
        import numpy as np

        records = [
            record
            for record in self.store.search_chunks(scope.namespace)
            if record.vector
        ]
        if not records:
            return []
        vectors = await self.embedder.embed([query], self.embedding_model)
        if len(vectors) != 1:
            raise ValueError("Query embedder must return exactly one vector.")
        dimension = len(vectors[0])
        records = [record for record in records if len(record.vector) == dimension]
        if not records:
            return []
        matrix = np.asarray([record.vector for record in records], dtype="float32")
        query_vector = np.asarray([vectors[0]], dtype="float32")
        faiss.normalize_L2(matrix)
        faiss.normalize_L2(query_vector)
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)
        scores, positions = index.search(query_vector, min(limit, len(records)))
        return [
            _candidate(records[position], scope.namespace, float(score), "faiss")
            for score, position in zip(scores[0], positions[0], strict=True)
            if position >= 0
        ]
