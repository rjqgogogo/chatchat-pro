from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chatchat_pro.models.gpu import (
    GPUCrossEncoderReranker,
    GPULLMReranker,
    GPUModelSpec,
    GPUSentenceTransformerEmbedding,
    adaptive_batch_call,
)


def test_gpu_spec_requires_revision_and_builds_configuration_cache_key() -> None:
    with pytest.raises(ValueError, match="revision"):
        GPUModelSpec(model_id="model", revision="")
    spec = GPUModelSpec(
        model_id="intfloat/multilingual-e5-large-instruct",
        revision="abc123",
        query_prefix="query: ",
        passage_prefix="passage: ",
    )
    assert "abc123" in spec.cache_namespace
    assert "query: " in spec.cache_namespace


def test_pinned_local_snapshot_is_preferred_without_network(tmp_path: Path) -> None:
    from chatchat_pro.models.gpu import _model_source

    spec = GPUModelSpec(model_id="org/model", revision="abc123")
    snapshot = tmp_path / "hub/models--org--model/snapshots/abc123"
    snapshot.mkdir(parents=True)
    assert _model_source(spec, tmp_path) == (str(snapshot), None)


def test_incomplete_snapshot_is_not_treated_as_reusable_cache(tmp_path: Path) -> None:
    from chatchat_pro.models.gpu import _model_source

    spec = GPUModelSpec(model_id="org/model", revision="abc123")
    snapshots = tmp_path / "hub/models--org--model/snapshots"
    snapshots.mkdir(parents=True)
    (snapshots / "abc123.incomplete").write_bytes(b"partial")
    assert _model_source(spec, tmp_path) == ("org/model", "abc123")

    complete = snapshots / "abc123"
    complete.mkdir()
    assert _model_source(spec, tmp_path) == (str(complete), None)


def test_adaptive_batch_halves_on_oom_and_preserves_order() -> None:
    calls: list[int] = []

    def scorer(items: object, batch_size: int) -> list[int]:
        values = list(items)  # type: ignore[arg-type]
        calls.append(batch_size)
        if batch_size > 2:
            raise RuntimeError("CUDA out of memory")
        return [int(value) * 2 for value in values]

    values, safe_batch, retries = adaptive_batch_call(
        [1, 2, 3, 4, 5], scorer, initial_batch_size=8, min_batch_size=1
    )
    assert values == [2, 4, 6, 8, 10]
    assert safe_batch == 2
    assert retries == 2
    assert calls[:3] == [8, 4, 2]


def test_adaptive_batch_does_not_hide_non_oom_failure() -> None:
    with pytest.raises(RuntimeError, match="tokenizer"):
        adaptive_batch_call(
            ["x"],
            lambda items, batch: (_ for _ in ()).throw(RuntimeError("tokenizer")),
            initial_batch_size=4,
            min_batch_size=1,
        )


def test_embedding_applies_official_query_and_passage_prefixes(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def encoder(texts: list[str], **kwargs: object) -> list[list[float]]:
        del kwargs
        seen.append(texts)
        return [[float(len(text))] for text in texts]

    adapter = GPUSentenceTransformerEmbedding(
        GPUModelSpec(
            model_id="e5",
            revision="pinned",
            device="cpu",
            dtype="float32",
            batch_size=2,
            query_prefix="query: ",
            passage_prefix="passage: ",
        ),
        cache_dir=tmp_path,
        encoder=encoder,
    )
    asyncio.run(adapter.embed_queries(["问题"]))
    asyncio.run(adapter.embed_documents(["证据"]))
    assert seen == [["query: 问题"], ["passage: 证据"]]


def test_embedding_model_failure_propagates_without_oom_retry(tmp_path: Path) -> None:
    def failed_encoder(*_args: object, **_kwargs: object) -> list[list[float]]:
        raise RuntimeError("model load failed")

    adapter = GPUSentenceTransformerEmbedding(
        GPUModelSpec(model_id="model", revision="pinned", device="cpu"),
        cache_dir=tmp_path,
        encoder=failed_encoder,
    )
    with pytest.raises(RuntimeError, match="model load failed"):
        asyncio.run(adapter.embed_queries(["query"]))
    assert adapter.oom_retries == 0


def test_reranker_uses_safe_batch_after_mocked_oom(tmp_path: Path) -> None:
    def scorer(pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        if int(kwargs["batch_size"]) > 1:
            raise RuntimeError("CUDA out of memory")
        return [float(len(passage)) for _query, passage in pairs]

    adapter = GPUCrossEncoderReranker(
        GPUModelSpec(
            model_id="reranker",
            revision="pinned",
            device="cpu",
            dtype="float32",
            batch_size=4,
        ),
        cache_dir=tmp_path,
        scorer=scorer,
    )
    assert asyncio.run(adapter.rerank("q", ["a", "bb"])) == [1.0, 2.0]
    assert adapter.last_safe_batch_size == 1
    assert adapter.oom_retries == 2


def test_llm_reranker_uses_versioned_official_yes_no_prompt(tmp_path: Path) -> None:
    adapter = GPULLMReranker(
        GPUModelSpec(
            model_id="BAAI/bge-reranker-v2-gemma",
            revision="pinned",
            batch_size=1,
        ),
        cache_dir=tmp_path,
    )
    assert "passage contains an answer" in adapter.prompt
    assert adapter.revision == "pinned"
