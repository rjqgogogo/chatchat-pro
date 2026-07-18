from __future__ import annotations

import asyncio
import json

import pytest

from chatchat_pro.domain.retrieval import (
    Citation,
    QueryStrategy,
    QueryType,
    RetrievalContext,
    RetrievalResult,
    RetrievalScope,
)
from chatchat_pro.generation.context_packing import (
    ContextPackingPolicy,
    ContextPackingService,
)
from chatchat_pro.generation.service import EvidenceBoundGenerator
from chatchat_pro.generation.sufficiency import (
    EvidenceSufficiencyPolicy,
    calibrate_evidence_sufficiency,
    extract_evidence_features,
)


def _context(
    citation_id: str,
    text: str,
    *,
    document_id: str = "doc-a",
    parent_id: str | None = None,
    kind: str = "paragraph",
    score: float = 1.0,
) -> RetrievalContext:
    return RetrievalContext(
        text=text,
        score=score,
        namespace="tenant/kb",
        citation=Citation(
            citation_id=citation_id,
            document_id=document_id,
            chunk_id=f"chunk-{citation_id}",
            source=f"{document_id}.md",
            page=1,
        ),
        title=document_id,
        section="Section",
        kind=kind,
        parent_id=parent_id,
    )


def _retrieval(
    contexts: list[RetrievalContext],
    *,
    query: str = "question",
    query_type: QueryType = QueryType.FACTUAL,
) -> RetrievalResult:
    return RetrievalResult(
        query=query,
        strategy=QueryStrategy(
            query_type=query_type,
            bm25_weight=0.5,
            vector_weight=0.5,
        ),
        expanded_queries=[],
        contexts=contexts,
    )


def test_context_packing_deduplicates_and_merges_parent_with_stable_aliases():
    contexts = [
        _context("a", "alpha beta gamma", parent_id="parent"),
        _context("dup", "alpha beta gamma", parent_id="other"),
        _context("sibling", "delta epsilon zeta", parent_id="parent"),
    ]
    packer = ContextPackingService(
        ContextPackingPolicy(max_chars=1_000, dedup_threshold=0.9)
    )

    result = packer.pack(_retrieval(contexts), top_k=3)

    assert len(result.contexts) == 1
    assert result.contexts[0].citation.citation_id == "a"
    assert "[相邻证据 sibling]" in result.contexts[0].text
    assert result.citation_aliases == {"dup": "a", "sibling": "a"}
    assert [record.action for record in result.records] == ["keep", "alias", "merge"]

    cached = packer.pack(_retrieval(contexts), top_k=3)
    assert cached.cache_hit is True
    assert cached.contexts == result.contexts


def test_numeric_table_is_promoted_and_multi_hop_preserves_source_diversity():
    contexts = [
        _context("p1", "paragraph one", document_id="doc-a"),
        _context("p2", "paragraph two", document_id="doc-a"),
        _context("table", "Header | Value\nA | 10", document_id="doc-b", kind="table"),
    ]
    packer = ContextPackingService(
        ContextPackingPolicy(max_chars=1_000, max_per_document=3)
    )

    numeric = packer.pack(
        _retrieval(contexts, query_type=QueryType.NUMERIC_TABLE), top_k=2
    )
    multi_hop = packer.pack(
        _retrieval(contexts, query_type=QueryType.MULTI_HOP), top_k=2
    )

    assert numeric.contexts[0].kind == "table"
    assert [item.citation.document_id for item in multi_hop.contexts] == [
        "doc-a",
        "doc-b",
    ]


def test_context_packing_dynamic_top_k_and_budget_record_drops():
    contexts = [
        _context(str(index), str(index) * 100, document_id=f"doc-{index}")
        for index in range(8)
    ]
    packer = ContextPackingService(
        ContextPackingPolicy(
            factual_top_k=3,
            default_top_k=5,
            complex_top_k=8,
            max_chars=350,
        )
    )

    result = packer.pack(_retrieval(contexts, query_type=QueryType.FACTUAL))
    budgeted = packer.pack(
        _retrieval(contexts, query_type=QueryType.FACTUAL), top_k=8
    )

    assert result.top_k == 3
    assert len(result.contexts) == 3
    assert result.output_chars == 300
    assert any(record.reason == "top_k_limit" for record in result.records)
    assert any(record.reason == "character_budget" for record in budgeted.records)


def test_online_sufficiency_features_cover_score_sources_numbers_and_entities():
    retrieval = _retrieval(
        [
            _context(
                "a",
                "HTTPX 2.0 supports async requests.",
                document_id="doc-a",
                score=4.0,
            ),
            _context("b", "Other evidence", document_id="doc-b", score=2.0),
        ],
        query="HTTPX 2.0 支持什么？",
        query_type=QueryType.MULTI_HOP,
    )

    features = extract_evidence_features(retrieval)
    decision = EvidenceSufficiencyPolicy(threshold=4.0).evaluate(retrieval)

    assert features.top_score == 4.0
    assert features.score_margin == 2.0
    assert features.source_count == 2
    assert features.candidate_coverage == 1.0
    assert features.number_match == 1.0
    assert features.entity_match == 1.0
    assert decision.sufficient is True


def test_missing_query_number_is_an_explainable_hard_refusal():
    retrieval = _retrieval(
        [_context("a", "Version information is unavailable", score=10.0)],
        query="Version 2.0 的日期？",
    )

    decision = EvidenceSufficiencyPolicy(threshold=0.0).evaluate(retrieval)

    assert decision.sufficient is False
    assert "query_number_missing" in decision.reasons


def test_dev_calibration_returns_confusion_pr_and_error_curves():
    result = calibrate_evidence_sufficiency(
        [(0.9, True), (0.8, True), (0.2, False), (0.1, False)],
        max_false_accept_rate=0.05,
    )

    assert result.threshold == 0.8
    assert result.confusion["false_accept"] == 0
    assert result.confusion["false_refusal"] == 0
    assert result.pr_curve[-1]["precision"] == 1.0
    assert result.error_curve


class NeverCalledModel:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        return json.dumps({})

    async def stream(self, messages: list[dict[str, str]]):
        self.calls += 1
        yield json.dumps({})


@pytest.mark.asyncio
async def test_generator_uses_typed_sufficiency_not_refusal_phrase_matching():
    model = NeverCalledModel()
    generator = EvidenceBoundGenerator(
        model,
        sufficiency_policy=EvidenceSufficiencyPolicy(threshold=0.0),
    )

    answer = await generator.generate("question", _retrieval([]))

    assert answer.status == "insufficient_evidence"
    assert answer.sufficiency_version == "evidence-sufficiency-v1"
    assert answer.sufficiency_reasons == ["no_context", "candidate_coverage_incomplete"]
    assert model.calls == 0


@pytest.mark.asyncio
async def test_generator_persists_context_packing_before_after_audit():
    model = NeverCalledModel()
    generator = EvidenceBoundGenerator(
        model,
        context_packer=ContextPackingService(
            ContextPackingPolicy(max_chars=1_000, dedup_threshold=0.9)
        ),
        sufficiency_policy=EvidenceSufficiencyPolicy(threshold=100.0),
    )
    retrieval = _retrieval(
        [
            _context("a", "same evidence"),
            _context("b", "same evidence", document_id="doc-b"),
        ]
    )

    answer = await generator.generate("question", retrieval)

    assert answer.context_packing_version == "context-packing-v1"
    assert answer.context_count_before == 2
    assert answer.context_count_after == 1
    assert answer.context_chars_before == 26
    assert answer.context_chars_after == 13
    assert [record.action for record in answer.context_packing_records] == [
        "keep",
        "alias",
    ]


class SlowRetriever:
    async def retrieve(self, query, scope, *, top_k=5):
        del query, scope, top_k
        await asyncio.sleep(0.02)
        return _retrieval([])


@pytest.mark.asyncio
async def test_total_deadline_returns_typed_final_error_without_model_call():
    model = NeverCalledModel()
    generator = EvidenceBoundGenerator(
        model,
        retriever=SlowRetriever(),
        total_deadline_seconds=0.001,
    )

    events = [
        event
        async for event in generator.chat_stream(
            "question",
            RetrievalScope(tenant_id="tenant", knowledge_base_id="kb"),
        )
    ]
    final = json.loads(events[-1]["data"])["answer"]

    assert [event["event"] for event in events] == ["started", "final"]
    assert final["status"] == "validation_failed"
    assert final["validator_errors"] == ["total_deadline_exceeded"]
    assert final["timings_ms"]["total_ms"] > 0
    assert model.calls == 0
