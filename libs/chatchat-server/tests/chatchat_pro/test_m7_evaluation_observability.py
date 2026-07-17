from __future__ import annotations

import json
from pathlib import Path

import pytest

from chatchat_pro.evaluation.dataset import load_dataset
from chatchat_pro.evaluation.metrics import EvaluationRow, aggregate_metrics
from chatchat_pro.evaluation.runner import BenchmarkConfig, run_benchmark
from chatchat_pro.observability.langfuse import LangfuseTracer
from chatchat_pro.observability.tracing import JSONLTracer, TraceContext

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_versioned_chinese_dataset_contains_at_least_120_examples():
    dataset = load_dataset(REPO_ROOT / "benchmarks/datasets/qa_v1.jsonl")

    assert len(dataset) >= 120
    assert len({example.id for example in dataset}) == len(dataset)
    assert all(
        any("\u4e00" <= char <= "\u9fff" for char in item.question) for item in dataset
    )
    assert any(not example.answerable for example in dataset)
    assert all(
        example.expected_chunk_ids or not example.answerable for example in dataset
    )


def test_retrieval_generation_metrics_are_computed_from_rows():
    rows = [
        EvaluationRow(
            example_id="q1",
            answerable=True,
            expected_ids=["a", "b"],
            retrieved_ids=["x", "a"],
            expected_citation_ids=["ca"],
            predicted_citation_ids=["ca"],
            refused=False,
        ),
        EvaluationRow(
            example_id="q2",
            answerable=True,
            expected_ids=["c"],
            retrieved_ids=["z"],
            expected_citation_ids=["cc"],
            predicted_citation_ids=["wrong"],
            refused=False,
        ),
        EvaluationRow(
            example_id="q3",
            answerable=False,
            expected_ids=[],
            retrieved_ids=[],
            expected_citation_ids=[],
            predicted_citation_ids=[],
            refused=True,
        ),
    ]

    metrics = aggregate_metrics(rows, top_k=2)

    assert metrics.hit_at_k == pytest.approx(1 / 3)
    assert metrics.recall_at_k == pytest.approx((0.5 + 0 + 1) / 3)
    assert metrics.mrr == pytest.approx((0.5 + 0 + 1) / 3)
    assert metrics.citation_precision == pytest.approx(0.5)
    assert metrics.refusal_accuracy == pytest.approx(1.0)


def test_benchmark_writes_raw_summary_and_error_analysis(tmp_path):
    run_dir = tmp_path / "run"
    summary = run_benchmark(
        BenchmarkConfig(
            dataset_path=REPO_ROOT / "benchmarks/datasets/qa_v1.jsonl",
            corpus_path=REPO_ROOT / "benchmarks/datasets/corpus_v1.jsonl",
            output_dir=run_dir,
            dataset_version="qa_v1",
            top_k=3,
        )
    )

    raw_lines = (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    persisted = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    assert len(raw_lines) >= 240  # upstream baseline + ChatChat Pro per question
    assert {result["system"] for result in summary["results"]} == {
        "upstream_baseline",
        "chatchat_pro",
    }
    assert persisted["dataset"]["version"] == "qa_v1"
    assert persisted["reproducibility"]["embedding_model"]
    assert (run_dir / "error_analysis.md").is_file()


@pytest.mark.asyncio
async def test_jsonl_tracer_keeps_namespace_and_redacts_credentials(tmp_path):
    path = tmp_path / "traces.jsonl"
    tracer = JSONLTracer(path)
    context = TraceContext(
        trace_id="trace-1",
        tenant_id="tenant-a",
        user_id="user-1",
        knowledge_base_id="kb-1",
    )

    async with tracer.span(
        context,
        "retrieval",
        attributes={"top_k": 5, "api_key": "trace-secret"},
    ) as span:
        span.set_attribute("hit_count", 3)

    event = json.loads(path.read_text(encoding="utf-8"))
    assert event["tenant_id"] == "tenant-a"
    assert event["knowledge_base_id"] == "kb-1"
    assert event["status"] == "ok"
    assert event["attributes"]["api_key"] == "[REDACTED]"
    assert "trace-secret" not in path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_langfuse_adapter_maps_span_without_importing_sdk():
    calls: list[tuple[str, dict]] = []

    class FakeSpan:
        def end(self, **payload):
            calls.append(("end", payload))

    class FakeTrace:
        def span(self, **payload):
            calls.append(("span", payload))
            return FakeSpan()

    class FakeLangfuse:
        def trace(self, **payload):
            calls.append(("trace", payload))
            return FakeTrace()

    tracer = LangfuseTracer(FakeLangfuse())
    context = TraceContext(
        trace_id="trace-2",
        tenant_id="tenant-a",
        user_id="user-1",
        knowledge_base_id="kb-1",
    )

    async with tracer.span(context, "generation", attributes={"model": "test"}):
        pass

    assert [name for name, _ in calls] == ["trace", "span", "end"]
    assert calls[0][1]["metadata"]["tenant_id"] == "tenant-a"
