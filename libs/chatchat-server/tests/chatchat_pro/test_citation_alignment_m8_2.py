from __future__ import annotations

import pytest

from chatchat_pro.domain.generation import GeneratedClaim
from chatchat_pro.domain.retrieval import (
    Citation,
    QueryStrategy,
    QueryType,
    RetrievalContext,
    RetrievalResult,
)
from chatchat_pro.generation.alignment import (
    AlignmentPolicy,
    CitationAlignmentService,
    calibrate_alignment_threshold,
)
from chatchat_pro.generation.service import EvidenceBoundGenerator
from chatchat_pro.generation.structured import (
    ClaimDraft,
    StructuredAnswerDraft,
    validate_structured_allowlist,
)


def _context(citation_id: str, text: str) -> RetrievalContext:
    return RetrievalContext(
        text=text,
        score=0.9,
        namespace="tenant/kb",
        citation=Citation(
            citation_id=citation_id,
            document_id="doc",
            chunk_id=f"chunk-{citation_id}",
            source="policy.md",
            page=1,
        ),
    )


def _claim(
    text: str,
    citation_ids: list[str],
    claim_type: str = "fact",
) -> GeneratedClaim:
    return GeneratedClaim(
        text=text,
        citation_ids=citation_ids,
        claim_type=claim_type,
    )


@pytest.mark.asyncio
async def test_numeric_and_month_alignment_accepts_equivalent_date_not_wrong_date():
    contexts = [_context("date", "Version 2.0 was published in April 2023.")]
    service = CitationAlignmentService(
        policy=AlignmentPolicy(lexical_threshold=0.0)
    )

    accepted = await service.align(
        [_claim("版本 2.0 于 2023 年 4 月发布", ["date"], "date")],
        contexts,
    )
    rejected = await service.align(
        [_claim("版本 2.0 于 2022 年 4 月发布", ["date"], "date")],
        contexts,
    )

    assert len(accepted.claims) == 1
    assert rejected.claims == []
    assert "number_or_date_mismatch" in rejected.records[0].reasons


@pytest.mark.asyncio
async def test_negation_and_condition_require_matching_evidence_language():
    service = CitationAlignmentService(
        policy=AlignmentPolicy(lexical_threshold=0.0)
    )
    contexts = [
        _context("neg", "Mention does not imply endorsement by NIST."),
        _context("plain", "The system supports access to the service."),
        _context("cond", "Access is allowed only when MFA is enabled."),
    ]

    result = await service.align(
        [
            _claim("NIST 并非为其背书", ["neg"], "negation"),
            _claim("NIST 并非为其背书", ["plain"], "negation"),
            _claim("仅在启用 MFA 时允许访问", ["cond"], "condition"),
        ],
        contexts,
    )

    assert [claim.citation_ids for claim in result.claims] == [["neg"], ["cond"]]
    assert result.removed_claim_indexes == [1]
    assert "negation_mismatch" in result.records[1].reasons


class FakeReranker:
    def __init__(self, scores: list[float] | None = None, *, fail: bool = False):
        self.scores = scores or []
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(self, query: str, passages: list[str]):
        self.calls.append((query, passages))
        if self.fail:
            raise RuntimeError("sensitive model failure")
        return self.scores[: len(passages)]


@pytest.mark.asyncio
async def test_multilingual_reranker_can_align_cross_language_claim_in_one_batch():
    reranker = FakeReranker([4.2, -1.0])
    service = CitationAlignmentService(
        policy=AlignmentPolicy(lexical_threshold=0.8, reranker_threshold=1.0),
        reranker=reranker,
    )
    contexts = [
        _context("direct", "The framework provides an asynchronous HTTP client."),
        _context("other", "The document license is BSD."),
    ]

    result = await service.align(
        [_claim("该框架提供异步 HTTP 客户端", ["direct", "other"])], contexts
    )

    assert result.claims[0].citation_ids == ["direct"]
    assert len(reranker.calls) == 1
    assert len(reranker.calls[0][1]) == 2
    assert result.records[0].reranker_score == 4.2
    assert result.records[1].supported is False

    cached = await service.align(
        [_claim("该框架提供异步 HTTP 客户端", ["direct", "other"])], contexts
    )
    assert cached.cache_hit is True
    assert len(reranker.calls) == 1


@pytest.mark.asyncio
async def test_reranker_failure_is_redacted_and_falls_back_to_deterministic():
    service = CitationAlignmentService(
        policy=AlignmentPolicy(lexical_threshold=0.2),
        reranker=FakeReranker(fail=True),
    )
    context = _context("a", "HTTPX supports async HTTP requests.")

    result = await service.align(
        [_claim("HTTPX supports async HTTP requests", ["a"])], [context]
    )

    assert len(result.claims) == 1
    assert result.errors == ["claim_0:reranker_error_fallback"]
    assert "sensitive model failure" not in repr(result)
    assert "model_verifier_fallback" in result.records[0].reasons


@pytest.mark.asyncio
async def test_multi_hop_claim_requires_two_supported_sources():
    service = CitationAlignmentService(
        policy=AlignmentPolicy(lexical_threshold=0.8, reranker_threshold=1.0),
        reranker=FakeReranker([2.0, -2.0]),
    )
    contexts = [_context("a", "Source A"), _context("b", "Source B")]

    result = await service.align(
        [_claim("A 与 B 的结论需要组合", ["a", "b"], "multi_hop")],
        contexts,
    )

    assert result.claims == []
    assert result.removed_claim_indexes == [0]
    assert result.errors == ["claim_0:multi_source_incomplete"]


def test_parent_child_alias_maps_only_to_an_allowed_context():
    draft = StructuredAnswerDraft(
        answer_status="answered",
        claims=[
            ClaimDraft(
                text="父子证据一致",
                citation_ids=["child-id"],
                claim_type="fact",
            )
        ],
        final_answer="父子证据一致",
    )

    answer = validate_structured_allowlist(
        draft,
        [_context("parent-id", "父子证据一致")],
        evidence_score=0.9,
        citation_aliases={"child-id": "parent-id", "hostile": "not-allowed"},
    )

    assert answer.claims[0].citation_ids == ["parent-id"]
    assert answer.validator_errors == ["claim_0:citation_alias_mapped"]
    assert answer.citation_audit.alias_mapped_count == 1


def test_alignment_threshold_calibration_exposes_confusion_and_curve():
    result = calibrate_alignment_threshold(
        [(0.9, True), (0.8, True), (0.2, False), (0.1, False)],
        max_false_accept_rate=0.05,
    )

    assert result.threshold == 0.8
    assert result.confusion == {
        "true_accept": 2,
        "true_refusal": 2,
        "false_accept": 0,
        "false_refusal": 0,
    }
    assert result.curve


class StructuredModel:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    async def complete(self, messages: list[dict[str, str]]) -> str:
        assert messages
        import json

        return json.dumps(self.payload, ensure_ascii=False)

    async def stream(self, messages: list[dict[str, str]]):
        yield await self.complete(messages)


def _retrieval(contexts: list[RetrievalContext]) -> RetrievalResult:
    return RetrievalResult(
        query="q",
        strategy=QueryStrategy(
            query_type=QueryType.FACTUAL,
            bm25_weight=0.5,
            vector_weight=0.5,
        ),
        expanded_queries=[],
        contexts=contexts,
    )


@pytest.mark.asyncio
async def test_alignment_service_is_applied_to_generator_and_returns_partial():
    payload = {
        "answer_status": "answered",
        "claims": [
            {
                "text": "HTTPX supports async requests",
                "citation_ids": ["good"],
                "claim_type": "fact",
            },
            {
                "text": "The moon quota is 99",
                "citation_ids": ["bad"],
                "claim_type": "numeric",
            },
        ],
        "final_answer": "ignored",
        "uncertainty": None,
        "missing_evidence": [],
    }
    contexts = [
        _context("good", "HTTPX supports async requests."),
        _context("bad", "This passage contains no quota or number."),
    ]
    service = EvidenceBoundGenerator(
        StructuredModel(payload),
        alignment_service=CitationAlignmentService(
            policy=AlignmentPolicy(lexical_threshold=0.4)
        ),
    )

    answer = await service.generate("q", _retrieval(contexts))

    assert answer.status == "partial"
    assert [claim.citation_ids for claim in answer.claims] == [["good"]]
    assert answer.validator_version == "citation-alignment-v1"
    assert len(answer.alignment) == 2
    assert "99" not in answer.text
