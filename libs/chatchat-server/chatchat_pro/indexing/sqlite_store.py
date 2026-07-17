"""SQLite local-lite metadata, keyword, vector and embedding-cache store."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from chatchat_pro.domain.documents import CanonicalDocument, DocumentChunk
from chatchat_pro.indexing.models import ChunkRecord, StoredChunk, StoredDocument


class SQLiteIndexStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    namespace TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (namespace, document_id)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    namespace TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    text TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (namespace, chunk_id),
                    FOREIGN KEY (namespace, document_id)
                        REFERENCES documents(namespace, document_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document
                    ON chunks(namespace, document_id);
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    namespace TEXT NOT NULL,
                    model TEXT NOT NULL,
                    chunk_hash TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    PRIMARY KEY (namespace, model, chunk_hash)
                );
                """
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def load_inventory(self, namespace: str) -> dict[str, StoredDocument]:
        with self._connect() as connection:
            documents = connection.execute(
                "SELECT document_id, fingerprint, payload "
                "FROM documents WHERE namespace = ?",
                (namespace,),
            ).fetchall()
            chunks = connection.execute(
                "SELECT document_id, fingerprint, vector, payload "
                "FROM chunks WHERE namespace = ?",
                (namespace,),
            ).fetchall()
        output = {
            row["document_id"]: StoredDocument(
                document=CanonicalDocument.model_validate_json(row["payload"]),
                fingerprint=row["fingerprint"],
            )
            for row in documents
        }
        for row in chunks:
            chunk = DocumentChunk.model_validate_json(row["payload"])
            output[row["document_id"]].chunks[chunk.chunk_id] = StoredChunk(
                chunk=chunk,
                fingerprint=row["fingerprint"],
                vector=json.loads(row["vector"]),
            )
        return output

    def cache_lookup(
        self, namespace: str, model: str, chunk_hashes: Sequence[str]
    ) -> dict[str, list[float]]:
        if not chunk_hashes:
            return {}
        placeholders = ",".join("?" for _ in chunk_hashes)
        query = (
            "SELECT chunk_hash, vector FROM embedding_cache "
            f"WHERE namespace = ? AND model = ? AND chunk_hash IN ({placeholders})"
        )
        with self._connect() as connection:
            rows = connection.execute(
                query, (namespace, model, *chunk_hashes)
            ).fetchall()
        return {row["chunk_hash"]: json.loads(row["vector"]) for row in rows}

    def put_cache(
        self,
        connection: sqlite3.Connection,
        namespace: str,
        model: str,
        vectors: dict[str, list[float]],
    ) -> None:
        connection.executemany(
            "INSERT OR REPLACE INTO embedding_cache "
            "(namespace, model, chunk_hash, vector) VALUES (?, ?, ?, ?)",
            [
                (namespace, model, chunk_hash, json.dumps(vector))
                for chunk_hash, vector in vectors.items()
            ],
        )

    def upsert_document(
        self,
        connection: sqlite3.Connection,
        namespace: str,
        document: CanonicalDocument,
        fingerprint: str,
    ) -> None:
        connection.execute(
            "INSERT OR REPLACE INTO documents "
            "(namespace, document_id, fingerprint, payload) VALUES (?, ?, ?, ?)",
            (
                namespace,
                document.document_id,
                fingerprint,
                document.model_dump_json(),
            ),
        )

    def replace_chunks(
        self,
        connection: sqlite3.Connection,
        namespace: str,
        document_id: str,
        chunks: Sequence[ChunkRecord],
    ) -> None:
        connection.execute(
            "DELETE FROM chunks WHERE namespace = ? AND document_id = ?",
            (namespace, document_id),
        )
        connection.executemany(
            "INSERT INTO chunks "
            "(namespace, chunk_id, document_id, fingerprint, text, vector, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    namespace,
                    record.chunk.chunk_id,
                    document_id,
                    record.fingerprint,
                    record.chunk.text,
                    json.dumps(record.vector),
                    record.chunk.model_dump_json(),
                )
                for record in chunks
            ],
        )

    def delete_document(
        self,
        connection: sqlite3.Connection,
        namespace: str,
        document_id: str,
    ) -> None:
        connection.execute(
            "DELETE FROM documents WHERE namespace = ? AND document_id = ?",
            (namespace, document_id),
        )

    def keyword_texts(self, namespace: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT text FROM chunks WHERE namespace = ? ORDER BY chunk_id",
                (namespace,),
            ).fetchall()
        return [row["text"] for row in rows]

    def vector_ids(self, namespace: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT chunk_id FROM chunks "
                "WHERE namespace = ? AND vector <> '[]' ORDER BY chunk_id",
                (namespace,),
            ).fetchall()
        return [row["chunk_id"] for row in rows]

    def search_chunks(self, namespace: str) -> list[StoredChunk]:
        """Load only one exact namespace for keyword/vector retrieval."""

        with self._connect() as connection:
            rows = connection.execute(
                "SELECT fingerprint, vector, payload FROM chunks "
                "WHERE namespace = ? ORDER BY chunk_id",
                (namespace,),
            ).fetchall()
        return [
            StoredChunk(
                chunk=DocumentChunk.model_validate_json(row["payload"]),
                fingerprint=row["fingerprint"],
                vector=json.loads(row["vector"]),
            )
            for row in rows
        ]

    def embedding_cache_size(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM embedding_cache"
            ).fetchone()
        return int(row["count"])
