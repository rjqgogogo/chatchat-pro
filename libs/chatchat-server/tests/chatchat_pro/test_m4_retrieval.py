from __future__ import annotations

from pathlib import Path

import pytest

from chatchat_pro.domain.retrieval import QueryType, RetrievalCandidate, RetrievalScope
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore
from chatchat_pro.indexing.sync import IncrementalIndexer
from chatchat_pro.ingestion.chunker import StructureAwareChunker
from chatchat_pro.ingestion.parsers import MarkdownParser
from chatchat_pro.retrieval.fusion import reciprocal_rank_fusion
from chatchat_pro.retrieval.pipeline import HybridRetrievalPipeline
from chatchat_pro.retrieval.router import QueryRouter


class SemanticEmbedder:
    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        del model
        return [
            [
                float(text.count("密码")),
                float(text.count("报销")),
                float(text.count("部署")),
                max(len(text), 1) / 100.0,
            ]
            for text in texts
        ]


async def _index_markdown(
    store: SQLiteIndexStore,
    embedder: SemanticEmbedder,
    namespace: str,
    path: Path,
    content: str,
) -> None:
    path.write_text(content, encoding="utf-8")
    document = await MarkdownParser().parse(path)
    chunks = StructureAwareChunker(max_chars=120, overlap_chars=10).chunk(document)
    indexer = IncrementalIndexer(store, embedder, embedding_model="semantic-test")
    current = store.load_inventory(namespace)
    incoming = {
        item.document.document_id: (
            item.document,
            [stored.chunk for stored in item.chunks.values()],
        )
        for item in current.values()
    }
    incoming[document.document_id] = (document, chunks)
    await indexer.sync(namespace, incoming)


def test_query_router_covers_exact_semantic_factual_and_multi_hop():
    router = QueryRouter()

    assert router.route('错误码 "E1001"').query_type == QueryType.EXACT_KEYWORD
    assert router.route("如何理解知识图谱语义").query_type == QueryType.SEMANTIC
    assert router.route("员工报销规则是什么").query_type == QueryType.FACTUAL
    assert router.route("表中状态码是多少？").query_type == QueryType.NUMERIC_TABLE
    assert (
        router.route("作者分别贡献什么以及创新是什么？").query_type
        == QueryType.CROSS_SECTION
    )
    assert (
        router.route("先部署再升级时需要比较哪些步骤").query_type == QueryType.MULTI_HOP
    )


def test_rrf_fuses_ranked_lists_without_score_scale_dependency():
    scope = RetrievalScope(tenant_id="t", knowledge_base_id="kb")

    def candidate(chunk_id: str, score: float) -> RetrievalCandidate:
        return RetrievalCandidate(
            chunk_id=chunk_id,
            document_id="doc",
            text=chunk_id,
            source="fixture.md",
            page=1,
            citation_id=f"doc:p1:{chunk_id}",
            score=score,
            retrievers=["fixture"],
            namespace=scope.namespace,
        )

    fused = reciprocal_rank_fusion(
        [
            [candidate("a", 1000), candidate("b", 1)],
            [candidate("b", 0.9), candidate("a", 0.8)],
            [candidate("b", 3)],
        ],
        rrf_k=10,
    )

    assert fused[0].chunk_id == "b"
    assert set(fused[0].retrievers) == {"fixture"}


@pytest.mark.asyncio
async def test_hybrid_retrieval_always_enforces_tenant_and_kb_namespace(tmp_path):
    store = SQLiteIndexStore(tmp_path / "retrieval.db")
    embedder = SemanticEmbedder()
    await _index_markdown(
        store,
        embedder,
        "tenant-a/kb-hr",
        tmp_path / "a.md",
        "# 账号\n\n密码可以在员工门户重置。",
    )
    await _index_markdown(
        store,
        embedder,
        "tenant-b/kb-hr",
        tmp_path / "b.md",
        "# 账号\n\n密码需要联系租户 B 的管理员。",
    )
    pipeline = HybridRetrievalPipeline(
        store,
        embedder,
        embedding_model="semantic-test",
        context_budget_chars=500,
    )

    result = await pipeline.retrieve(
        "密码怎么重置",
        RetrievalScope(tenant_id="tenant-a", knowledge_base_id="kb-hr"),
        top_k=5,
    )

    assert result.contexts
    assert all(context.namespace == "tenant-a/kb-hr" for context in result.contexts)
    assert all("租户 B" not in context.text for context in result.contexts)
    assert all(context.citation.citation_id for context in result.contexts)


class FailingReranker:
    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        del query, passages
        raise TimeoutError("reranker timeout")


class RecordingExpander:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    async def expand(self, query: str, include_hyde: bool) -> list[str]:
        self.calls.append((query, include_hyde))
        return [f"{query} 第一步", f"{query} 第二步", "部署升级的假设答案"]


@pytest.mark.asyncio
async def test_multi_query_hyde_dedup_budget_and_reranker_failure_fallback(tmp_path):
    store = SQLiteIndexStore(tmp_path / "pipeline.db")
    embedder = SemanticEmbedder()
    namespace = "tenant-a/kb-ops"
    duplicate = "部署前先备份，升级后执行健康检查。"
    await _index_markdown(
        store,
        embedder,
        namespace,
        tmp_path / "first.md",
        f"# 部署\n\n{duplicate}",
    )
    await _index_markdown(
        store,
        embedder,
        namespace,
        tmp_path / "second.md",
        f"# 升级\n\n{duplicate}\n\n回滚时恢复备份。",
    )
    expander = RecordingExpander()
    pipeline = HybridRetrievalPipeline(
        store,
        embedder,
        embedding_model="semantic-test",
        reranker=FailingReranker(),
        expander=expander,
        enable_multi_query=True,
        enable_hyde=True,
        context_budget_chars=35,
    )

    result = await pipeline.retrieve(
        "先部署再升级时需要比较哪些步骤",
        RetrievalScope(tenant_id="tenant-a", knowledge_base_id="kb-ops"),
        top_k=5,
    )

    assert expander.calls == [("先部署再升级时需要比较哪些步骤", True)]
    assert result.reranker_fallback is True
    assert sum(len(context.text) for context in result.contexts) <= 35
    assert len({context.text for context in result.contexts}) == len(result.contexts)
    assert all(context.citation.source.endswith(".md") for context in result.contexts)
