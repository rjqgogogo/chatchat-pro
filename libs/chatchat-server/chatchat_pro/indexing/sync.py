"""Idempotent incremental synchronization orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from chatchat_pro.domain.documents import DocumentChunk
from chatchat_pro.indexing.fingerprints import chunk_fingerprint, document_fingerprint
from chatchat_pro.indexing.models import (
    ChunkRecord,
    IndexAction,
    SyncReport,
)
from chatchat_pro.indexing.planner import IncomingDocuments, build_plan
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore


class EmbeddingClient(Protocol):
    async def embed(
        self, texts: list[str], model: str
    ) -> Sequence[Sequence[float]]: ...


class IncrementalIndexer:
    def __init__(
        self,
        store: SQLiteIndexStore,
        embedder: EmbeddingClient,
        *,
        embedding_model: str,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.embedding_model = embedding_model

    async def sync(self, namespace: str, incoming: IncomingDocuments) -> SyncReport:
        stored = self.store.load_inventory(namespace)
        plan = build_plan(stored, incoming)
        changed_document_ids = {
            operation.document_id
            for operation in plan.operations
            if operation.action in {IndexAction.CREATE, IndexAction.UPDATE}
        }

        fingerprints: dict[str, str] = {}
        current_chunks: dict[str, DocumentChunk] = {}
        for document_id in changed_document_ids:
            for chunk in incoming[document_id][1]:
                fingerprints[chunk.chunk_id] = chunk_fingerprint(chunk)
                current_chunks[chunk.chunk_id] = chunk

        vectors_by_chunk: dict[str, list[float]] = {}
        needed_by_hash: dict[str, DocumentChunk] = {}
        for document_id in changed_document_ids:
            previous = stored.get(document_id)
            for chunk in incoming[document_id][1]:
                fingerprint = fingerprints[chunk.chunk_id]
                old = previous.chunks.get(chunk.chunk_id) if previous else None
                if old is not None and old.fingerprint == fingerprint:
                    vectors_by_chunk[chunk.chunk_id] = old.vector
                else:
                    needed_by_hash.setdefault(fingerprint, chunk)

        cached = self.store.cache_lookup(
            namespace, self.embedding_model, list(needed_by_hash)
        )
        for chunk_hash, vector in cached.items():
            chunk = needed_by_hash[chunk_hash]
            vectors_by_chunk[chunk.chunk_id] = vector

        missing_hashes = [
            chunk_hash for chunk_hash in needed_by_hash if chunk_hash not in cached
        ]
        new_cache: dict[str, list[float]] = {}
        if missing_hashes:
            texts = [needed_by_hash[chunk_hash].text for chunk_hash in missing_hashes]
            embedded = await self.embedder.embed(texts, self.embedding_model)
            if len(embedded) != len(texts):
                raise ValueError(
                    "Embedding client returned an unexpected vector count."
                )
            for chunk_hash, vector in zip(missing_hashes, embedded, strict=True):
                normalized_vector = [float(value) for value in vector]
                new_cache[chunk_hash] = normalized_vector
                vectors_by_chunk[needed_by_hash[chunk_hash].chunk_id] = (
                    normalized_vector
                )

        records_by_document: dict[str, list[ChunkRecord]] = {}
        for document_id in changed_document_ids:
            records_by_document[document_id] = [
                ChunkRecord(
                    chunk=chunk,
                    fingerprint=fingerprints[chunk.chunk_id],
                    vector=vectors_by_chunk.get(chunk.chunk_id, []),
                )
                for chunk in incoming[document_id][1]
            ]

        with self.store.transaction() as connection:
            self.store.put_cache(
                connection,
                namespace,
                self.embedding_model,
                new_cache,
            )
            for operation in plan.operations:
                if operation.action == IndexAction.DELETE:
                    self.store.delete_document(
                        connection, namespace, operation.document_id
                    )
                elif operation.action in {IndexAction.CREATE, IndexAction.UPDATE}:
                    document = incoming[operation.document_id][0]
                    self.store.upsert_document(
                        connection,
                        namespace,
                        document,
                        document_fingerprint(document),
                    )
                    self.store.replace_chunks(
                        connection,
                        namespace,
                        operation.document_id,
                        records_by_document[operation.document_id],
                    )

        return SyncReport(
            plan=plan,
            embedded_chunks=len(missing_hashes),
            cache_hits=len(cached),
        )
