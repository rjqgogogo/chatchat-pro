"""Generation-only context packing without changing retrieval rankings."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace

from chatchat_pro.domain.retrieval import QueryType, RetrievalContext, RetrievalResult
from chatchat_pro.retrieval.search import tokenize

PACKING_VERSION = "context-packing-v1"


@dataclass(frozen=True)
class ContextPackingPolicy:
    factual_top_k: int = 3
    default_top_k: int = 5
    complex_top_k: int = 8
    max_chars: int = 6_000
    dedup_threshold: float = 0.88
    max_per_document: int = 3
    merge_same_parent: bool = True

    def __post_init__(self) -> None:
        if min(self.factual_top_k, self.default_top_k, self.complex_top_k) < 1:
            raise ValueError("packing top-k values must be positive")
        if self.max_chars < 256:
            raise ValueError("max_chars must be at least 256")
        if not 0 <= self.dedup_threshold <= 1:
            raise ValueError("dedup_threshold must be between zero and one")


@dataclass(frozen=True)
class ContextPackingRecord:
    citation_id: str
    action: str
    reason: str
    target_citation_id: str | None = None


@dataclass(frozen=True)
class ContextPackingResult:
    contexts: list[RetrievalContext]
    citation_aliases: dict[str, str]
    records: list[ContextPackingRecord]
    input_count: int
    input_chars: int
    output_chars: int
    top_k: int
    version: str = PACKING_VERSION
    cache_hit: bool = False


def _similarity(left: str, right: str) -> float:
    left_terms = set(tokenize(left))
    right_terms = set(tokenize(right))
    union = left_terms | right_terms
    return len(left_terms & right_terms) / len(union) if union else 1.0


def _dynamic_top_k(query_type: QueryType, policy: ContextPackingPolicy) -> int:
    if query_type in {QueryType.FACTUAL, QueryType.EXACT_KEYWORD}:
        return policy.factual_top_k
    if query_type in {
        QueryType.MULTI_HOP,
        QueryType.CROSS_SECTION,
        QueryType.NUMERIC_TABLE,
    }:
        return policy.complex_top_k
    return policy.default_top_k


class ContextPackingService:
    def __init__(
        self,
        policy: ContextPackingPolicy | None = None,
        *,
        cache_size: int = 512,
    ) -> None:
        self.policy = policy or ContextPackingPolicy()
        self.version = PACKING_VERSION
        self.cache_size = max(cache_size, 0)
        self._cache: OrderedDict[str, ContextPackingResult] = OrderedDict()

    def _cache_key(
        self,
        retrieval: RetrievalResult,
        top_k: int,
        max_chars: int,
    ) -> str:
        payload = {
            "version": self.version,
            "policy": asdict(self.policy),
            "query": retrieval.query,
            "query_type": retrieval.strategy.query_type.value,
            "top_k": top_k,
            "max_chars": max_chars,
            "contexts": [
                {
                    "citation_id": context.citation.citation_id,
                    "document_id": context.citation.document_id,
                    "score": context.score,
                    "text_sha256": hashlib.sha256(
                        context.text.encode("utf-8")
                    ).hexdigest(),
                    "kind": context.kind,
                    "parent_id": context.parent_id,
                }
                for context in retrieval.contexts
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _remember(self, key: str, result: ContextPackingResult) -> None:
        if not self.cache_size:
            return
        self._cache[key] = result
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def pack(
        self,
        retrieval: RetrievalResult,
        *,
        top_k: int | None = None,
        max_chars: int | None = None,
    ) -> ContextPackingResult:
        limit = top_k or _dynamic_top_k(retrieval.strategy.query_type, self.policy)
        budget = max_chars or self.policy.max_chars
        cache_key = self._cache_key(retrieval, limit, budget)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return replace(cached, cache_hit=True)
        contexts = list(retrieval.contexts)
        if retrieval.strategy.query_type == QueryType.NUMERIC_TABLE:
            contexts = sorted(
                enumerate(contexts),
                key=lambda item: (item[1].kind != "table", item[0]),
            )
            contexts = [context for _index, context in contexts]
        if retrieval.strategy.query_type == QueryType.MULTI_HOP:
            unique_sources: list[RetrievalContext] = []
            remaining: list[RetrievalContext] = []
            seen_sources: set[str] = set()
            for context in contexts:
                if context.citation.document_id not in seen_sources:
                    unique_sources.append(context)
                    seen_sources.add(context.citation.document_id)
                else:
                    remaining.append(context)
            contexts = [*unique_sources, *remaining]

        output: list[RetrievalContext] = []
        aliases: dict[str, str] = {}
        records: list[ContextPackingRecord] = []
        per_document: dict[str, int] = {}
        used_chars = 0
        for context in contexts:
            citation_id = context.citation.citation_id
            document_id = context.citation.document_id
            if per_document.get(document_id, 0) >= self.policy.max_per_document:
                records.append(
                    ContextPackingRecord(
                        citation_id=citation_id,
                        action="drop",
                        reason="document_cap",
                    )
                )
                continue
            duplicate = next(
                (
                    existing
                    for existing in output
                    if _similarity(context.text, existing.text)
                    >= self.policy.dedup_threshold
                ),
                None,
            )
            if duplicate is not None:
                target = duplicate.citation.citation_id
                aliases[citation_id] = target
                records.append(
                    ContextPackingRecord(
                        citation_id=citation_id,
                        action="alias",
                        reason="semantic_duplicate",
                        target_citation_id=target,
                    )
                )
                continue
            parent_match = next(
                (
                    (index, existing)
                    for index, existing in enumerate(output)
                    if self.policy.merge_same_parent
                    and context.parent_id
                    and context.parent_id == existing.parent_id
                    and context.citation.document_id
                    == existing.citation.document_id
                ),
                None,
            )
            if parent_match is not None:
                index, existing = parent_match
                separator = f"\n\n[相邻证据 {citation_id}]\n"
                merged_text = f"{existing.text}{separator}{context.text}"
                growth = len(merged_text) - len(existing.text)
                if used_chars + growth <= budget:
                    output[index] = existing.model_copy(update={"text": merged_text})
                    used_chars += growth
                    aliases[citation_id] = existing.citation.citation_id
                    records.append(
                        ContextPackingRecord(
                            citation_id=citation_id,
                            action="merge",
                            reason="same_parent",
                            target_citation_id=existing.citation.citation_id,
                        )
                    )
                    continue
            if len(output) >= limit:
                records.append(
                    ContextPackingRecord(
                        citation_id=citation_id,
                        action="drop",
                        reason="top_k_limit",
                    )
                )
                continue
            if used_chars + len(context.text) > budget:
                records.append(
                    ContextPackingRecord(
                        citation_id=citation_id,
                        action="drop",
                        reason="character_budget",
                    )
                )
                continue
            output.append(context)
            used_chars += len(context.text)
            per_document[document_id] = per_document.get(document_id, 0) + 1
            records.append(
                ContextPackingRecord(
                    citation_id=citation_id,
                    action="keep",
                    reason="ranked_evidence",
                )
            )
        result = ContextPackingResult(
            contexts=output,
            citation_aliases=aliases,
            records=records,
            input_count=len(retrieval.contexts),
            input_chars=sum(len(context.text) for context in retrieval.contexts),
            output_chars=used_chars,
            top_k=limit,
        )
        self._remember(cache_key, result)
        return result
