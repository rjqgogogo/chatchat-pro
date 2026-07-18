"""Adaptive hybrid retrieval, fusion, reranking, dedup and context budgeting."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol

from chatchat_pro.domain.documents import normalize_text
from chatchat_pro.domain.retrieval import (
    Citation,
    RetrievalCandidate,
    RetrievalContext,
    RetrievalResult,
    RetrievalScope,
)
from chatchat_pro.indexing.sqlite_store import SQLiteIndexStore
from chatchat_pro.retrieval.expand import RuleBasedQueryExpander
from chatchat_pro.retrieval.fusion import reciprocal_rank_fusion
from chatchat_pro.retrieval.router import QueryRouter
from chatchat_pro.retrieval.search import BM25Retriever, QueryEmbedder, VectorRetriever


class Reranker(Protocol):
    async def rerank(self, query: str, passages: list[str]) -> Sequence[float]: ...


class QueryExpander(Protocol):
    async def expand(self, query: str, include_hyde: bool) -> list[str]: ...


class VectorSearch(Protocol):
    async def search(
        self, query: str, scope: RetrievalScope, *, limit: int
    ) -> list[RetrievalCandidate]: ...


class HybridRetrievalPipeline:
    def __init__(
        self,
        store: SQLiteIndexStore,
        embedder: QueryEmbedder,
        *,
        embedding_model: str,
        vector_retriever: VectorSearch | None = None,
        router: QueryRouter | None = None,
        reranker: Reranker | None = None,
        expander: QueryExpander | None = None,
        enable_multi_query: bool = True,
        enable_hyde: bool = False,
        rrf_k: int = 60,
        candidate_limit: int = 20,
        context_budget_chars: int = 4000,
    ) -> None:
        self.router = router or QueryRouter()
        self.bm25 = BM25Retriever(store)
        self.vector = vector_retriever or VectorRetriever(
            store, embedder, embedding_model=embedding_model
        )
        self.reranker = reranker
        self.expander = expander or RuleBasedQueryExpander()
        self.enable_multi_query = enable_multi_query
        self.enable_hyde = enable_hyde
        self.rrf_k = rrf_k
        self.candidate_limit = candidate_limit
        self.context_budget_chars = context_budget_chars

    async def retrieve(
        self, query: str, scope: RetrievalScope, *, top_k: int = 5
    ) -> RetrievalResult:
        started = time.perf_counter()
        strategy = self.router.route(query)
        queries = [query]
        if strategy.expand and self.enable_multi_query:
            queries.extend(await self.expander.expand(query, self.enable_hyde))
        queries = list(dict.fromkeys(item.strip() for item in queries if item.strip()))
        preprocess_ms = (time.perf_counter() - started) * 1000

        retrieval_started = time.perf_counter()
        ranked_lists: list[list[RetrievalCandidate]] = []
        weights: list[float] = []
        for expanded_query in queries:
            keyword_results = self.bm25.search(
                expanded_query, scope, limit=self.candidate_limit
            )
            if keyword_results:
                ranked_lists.append(keyword_results)
                weights.append(strategy.bm25_weight)
            vector_results = await self.vector.search(
                expanded_query, scope, limit=self.candidate_limit
            )
            if vector_results:
                ranked_lists.append(vector_results)
                weights.append(strategy.vector_weight)
        fused = reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, weights=weights)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        reranker_fallback = False
        rerank_started = time.perf_counter()
        if self.reranker is not None and fused:
            try:
                scores = await self.reranker.rerank(
                    query, [candidate.text for candidate in fused]
                )
                if len(scores) != len(fused):
                    raise ValueError("Reranker returned an unexpected score count.")
                fused = sorted(
                    (
                        candidate.model_copy(update={"score": float(score)})
                        for candidate, score in zip(fused, scores, strict=True)
                    ),
                    key=lambda item: (-item.score, item.chunk_id),
                )
            except Exception:
                reranker_fallback = True
        rerank_ms = (time.perf_counter() - rerank_started) * 1000

        packing_started = time.perf_counter()
        contexts: list[RetrievalContext] = []
        seen_text: set[str] = set()
        used_chars = 0
        for candidate in fused:
            normalized = normalize_text(candidate.text).casefold()
            if not normalized or normalized in seen_text:
                continue
            remaining = self.context_budget_chars - used_chars
            if remaining <= 0:
                break
            if len(candidate.text) > remaining:
                continue
            seen_text.add(normalized)
            contexts.append(
                RetrievalContext(
                    text=candidate.text,
                    score=candidate.score,
                    namespace=candidate.namespace,
                    citation=Citation(
                        citation_id=candidate.citation_id,
                        document_id=candidate.document_id,
                        chunk_id=candidate.chunk_id,
                        source=candidate.source,
                        page=candidate.page,
                    ),
                    title=candidate.title,
                    section=candidate.section,
                    kind=candidate.kind,
                    role=candidate.role,
                    parent_id=candidate.parent_id,
                )
            )
            used_chars += len(candidate.text)
            if len(contexts) >= top_k:
                break
        packing_ms = (time.perf_counter() - packing_started) * 1000
        return RetrievalResult(
            query=query,
            strategy=strategy,
            expanded_queries=queries[1:],
            contexts=contexts,
            reranker_fallback=reranker_fallback,
            timings_ms={
                "query_preprocess_ms": preprocess_ms,
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "retrieval_context_assembly_ms": packing_ms,
            },
        )
