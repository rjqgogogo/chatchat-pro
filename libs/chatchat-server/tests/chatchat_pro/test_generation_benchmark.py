import asyncio
from pathlib import Path

import httpx

from chatchat_pro.evaluation.dataset_v2 import CorpusV2Item, EvidenceSpan, QAExampleV2
from chatchat_pro.evaluation.generation_benchmark import evaluate_generation
from chatchat_pro.models.openai import LocalEvidenceChatClient, OpenAIChatClient


def test_generation_benchmark_records_stream_and_refusal_metrics(
    tmp_path: Path,
) -> None:
    item = CorpusV2Item(
        document_id="doc-a",
        chunk_id="chunk-a",
        citation_id="doc-a:p1:chunk-a",
        title="Policy",
        text="密码有效期十分钟。",
        source="a.md",
        page=1,
        section="Security",
        kind="paragraph",
        role="child",
    )
    answerable = QAExampleV2(
        id="qa_v2_a",
        question="密码有效期多久？",
        answer="十分钟。",
        answerable=True,
        category="single_fact",
        difficulty="easy",
        source_document_ids=["doc-a"],
        expected_chunk_ids=["chunk-a"],
        expected_citation_ids=[item.citation_id],
        evidence_spans=[
            EvidenceSpan(
                document_id="doc-a",
                chunk_id="chunk-a",
                citation_id=item.citation_id,
                page=1,
                section="Security",
                quote=item.text,
                start_char=0,
                end_char=len(item.text),
            )
        ],
        notes="fixture",
        review_status="reviewed",
    )
    refused = answerable.model_copy(update={
        "id": "qa_v2_b", "question": "火星氧气配额是多少？", "answer": "没有证据。",
        "answerable": False, "category": "unanswerable", "source_document_ids": [],
        "expected_chunk_ids": [], "expected_citation_ids": [], "evidence_spans": [],
    })
    summary = asyncio.run(evaluate_generation(
        [answerable, refused], [item], LocalEvidenceChatClient(),
        output_dir=tmp_path / "run", model_id="fixture",
    ))
    assert summary["metrics"]["streaming_rows"] == 1
    assert summary["metrics"]["refusal_accuracy"] == 1.0
    assert summary["metrics"]["answerable_answer_rate"] == 1.0
    assert summary["metrics"]["decision_accuracy"] == 1.0
    assert summary["metrics"]["false_accept_rate"] == 0.0
    assert summary["metrics"]["false_refusal_rate"] == 0.0
    assert (tmp_path / "run" / "raw.jsonl").is_file()

    resumed = asyncio.run(
        evaluate_generation(
            [answerable, refused],
            [item],
            LocalEvidenceChatClient(),
            output_dir=tmp_path / "run",
            model_id="fixture",
            resume=True,
            cost_per_1k_tokens=1.0,
        )
    )
    assert resumed["cost"]["resume"] is True
    assert resumed["dataset"]["count"] == 2

    capped = asyncio.run(
        evaluate_generation(
            [answerable, refused],
            [item],
            LocalEvidenceChatClient(),
            output_dir=tmp_path / "capped",
            model_id="fixture",
            max_cost_usd=0.0001,
            cost_per_1k_tokens=1.0,
        )
    )
    assert capped["cost"]["skipped_cost_limit"] == 2
    assert capped["dataset"]["count"] == 0


def test_validation_failure_is_a_safe_refusal_with_explicit_denominators() -> None:
    from chatchat_pro.evaluation.generation_benchmark import (
        _category_metrics,
        _decision_metrics,
    )

    rows = [
        {
            "category": "single_fact",
            "answerable": True,
            "status": "validation_failed",
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "answer_relevance": 0.0,
        },
        {
            "category": "unanswerable",
            "answerable": False,
            "status": "validation_failed",
            "citation_precision": 0.0,
            "citation_recall": 1.0,
            "answer_relevance": 0.0,
        },
    ]
    metrics = _decision_metrics(rows)
    assert metrics["answerable_answer_rate"] == 0.0
    assert metrics["unanswerable_refusal_accuracy"] == 1.0
    assert metrics["decision_accuracy"] == 0.5
    assert metrics["false_accept"] == 0
    assert metrics["false_refusal"] == 1
    by_category = _category_metrics(rows)
    assert by_category["unanswerable"]["answer_rate"] == 0.0
    assert by_category["unanswerable"]["refusal_accuracy"] == 1.0


def test_stream_retries_disconnect_before_first_token_only() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.RemoteProtocolError("disconnected")
        body = (
            'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, request=request, text=body)

    async def consume() -> list[str]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        model = OpenAIChatClient(
            "https://chat.example/v1", "secret", model="model", client=client
        )
        messages = [{"role": "user", "content": "q"}]
        output = [token async for token in model.stream(messages)]
        await client.aclose()
        return output

    assert asyncio.run(consume()) == ["ok"]
    assert calls == 2
