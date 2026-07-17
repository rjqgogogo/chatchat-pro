from __future__ import annotations

from pathlib import Path

import pytest

from chatchat_pro.indexing.fingerprints import chunk_fingerprint, document_fingerprint
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore
from chatchat_pro.indexing.sync import IncrementalIndexer
from chatchat_pro.ingestion.chunker import StructureAwareChunker
from chatchat_pro.ingestion.parsers import MarkdownParser


class RecordingEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        self.calls.append(list(texts))
        return [
            [float(len(text)), float(sum(ord(char) for char in text) % 997)]
            for text in texts
        ]


async def _parse(path: Path):
    document = await MarkdownParser().parse(path)
    chunks = StructureAwareChunker(max_chars=100, overlap_chars=10).chunk(document)
    return document, chunks


@pytest.mark.asyncio
async def test_fingerprints_are_sha256_and_normalize_chunk_whitespace(tmp_path):
    path = tmp_path / "fingerprint.md"
    path.write_text("# 标题\n\n正文。", encoding="utf-8")
    document, chunks = await _parse(path)
    first_child = next(chunk for chunk in chunks if chunk.role == "child")
    equivalent = first_child.model_copy(update={"text": " 正文。  "})

    assert len(document_fingerprint(document)) == 64
    assert len(chunk_fingerprint(first_child)) == 64
    assert chunk_fingerprint(first_child) == chunk_fingerprint(equivalent)


@pytest.mark.asyncio
async def test_unchanged_reimport_uses_zero_embedding_calls(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# A\n\n内容一。\n\n## B\n\n内容二。", encoding="utf-8")
    document, chunks = await _parse(path)
    store = SQLiteIndexStore(tmp_path / "index.db")
    embedder = RecordingEmbedder()
    indexer = IncrementalIndexer(store, embedder, embedding_model="test-embed")

    first = await indexer.sync(
        "tenant-a/kb-a", {document.document_id: (document, chunks)}
    )
    calls_after_first = len(embedder.calls)
    second = await indexer.sync(
        "tenant-a/kb-a", {document.document_id: (document, chunks)}
    )

    assert first.counts == {"create": 1, "update": 0, "delete": 0, "unchanged": 0}
    assert second.counts == {"create": 0, "update": 0, "delete": 0, "unchanged": 1}
    assert len(embedder.calls) == calls_after_first


@pytest.mark.asyncio
async def test_editing_one_section_only_embeds_affected_chunk(tmp_path):
    path = tmp_path / "incremental.md"
    path.write_text("# A\n\n保持不变。\n\n## B\n\n旧内容。", encoding="utf-8")
    before, before_chunks = await _parse(path)
    store = SQLiteIndexStore(tmp_path / "index.db")
    embedder = RecordingEmbedder()
    indexer = IncrementalIndexer(store, embedder, embedding_model="test-embed")
    await indexer.sync("tenant-a/kb-a", {before.document_id: (before, before_chunks)})

    path.write_text("# A\n\n保持不变。\n\n## B\n\n新内容。", encoding="utf-8")
    after, after_chunks = await _parse(path)
    report = await indexer.sync(
        "tenant-a/kb-a", {after.document_id: (after, after_chunks)}
    )

    assert report.counts["update"] == 1
    assert report.embedded_chunks == 1
    assert embedder.calls[-1] == ["新内容。"]


@pytest.mark.asyncio
async def test_deleting_source_removes_metadata_keywords_and_vectors(tmp_path):
    path = tmp_path / "delete.md"
    path.write_text("# 删除测试\n\n需要删除的正文。", encoding="utf-8")
    document, chunks = await _parse(path)
    store = SQLiteIndexStore(tmp_path / "index.db")
    indexer = IncrementalIndexer(store, RecordingEmbedder(), embedding_model="m")
    namespace = "tenant-a/kb-a"
    await indexer.sync(namespace, {document.document_id: (document, chunks)})

    report = await indexer.sync(namespace, {})

    assert report.counts["delete"] == 1
    assert store.load_inventory(namespace) == {}
    assert store.keyword_texts(namespace) == []
    assert store.vector_ids(namespace) == []


class FailingStore(SQLiteIndexStore):
    def replace_chunks(self, connection, namespace, document_id, chunks):
        super().replace_chunks(connection, namespace, document_id, chunks)
        raise RuntimeError("synthetic partial failure")


@pytest.mark.asyncio
async def test_partial_failure_rolls_back_document_cache_and_vectors(tmp_path):
    path = tmp_path / "rollback.md"
    path.write_text("# 回滚\n\n事务内容。", encoding="utf-8")
    document, chunks = await _parse(path)
    store = FailingStore(tmp_path / "index.db")
    indexer = IncrementalIndexer(store, RecordingEmbedder(), embedding_model="m")

    with pytest.raises(RuntimeError, match="synthetic partial failure"):
        await indexer.sync("tenant-a/kb-a", {document.document_id: (document, chunks)})

    assert store.load_inventory("tenant-a/kb-a") == {}
    assert store.embedding_cache_size() == 0
