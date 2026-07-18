from __future__ import annotations

import httpx
import pytest

from chatchat_pro.models.real import (
    LocalCrossEncoderReranker,
    LocalSentenceTransformerEmbedding,
    OpenAICompatibleEmbedding,
    OpenAICompatibleReranker,
)


@pytest.mark.asyncio
async def test_openai_embedding_is_batched_sorted_and_has_real_model_id() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = request.read()
        seen.append(__import__("json").loads(payload))
        return httpx.Response(
            200,
            request=request,
            json={
                "data": [
                    {"index": 1, "embedding": [2.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    embedder = OpenAICompatibleEmbedding(
        "https://embedding.example/v1",
        "embedding-secret",
        model="BAAI/bge-m3",
        client=client,
        batch_size=2,
    )
    vectors = await embedder.embed(["first", "second"], "")
    await client.aclose()

    assert embedder.model_id == "BAAI/bge-m3"
    assert vectors == [[1.0, 0.0], [2.0, 0.0]]
    assert seen[0]["model"] == "BAAI/bge-m3"
    assert seen[0]["input"] == ["first", "second"]


@pytest.mark.asyncio
async def test_openai_reranker_accepts_results_and_score_shapes() -> None:
    def result_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.2},
                    {"index": 0, "relevance_score": 0.9},
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(result_handler))
    reranker = OpenAICompatibleReranker(
        "https://rerank.example/v1",
        "BAAI/bge-reranker-v2-m3",
        api_key="rerank-secret",
        client=client,
    )
    assert reranker.model_id == "BAAI/bge-reranker-v2-m3"
    assert await reranker.rerank("q", ["a", "b"]) == [0.9, 0.2]
    await client.aclose()

    score_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, request=request, json={"scores": [0.4, 0.1]}
            )
        )
    )
    score_reranker = OpenAICompatibleReranker(
        "https://rerank.example/v1", "real-reranker", client=score_client
    )
    assert await score_reranker.rerank("q", ["a", "b"]) == [0.4, 0.1]
    await score_client.aclose()


@pytest.mark.asyncio
async def test_openai_reranker_respects_batch_size() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = __import__("json").loads(request.read())
        calls.append(len(payload["documents"]))
        return httpx.Response(
            200,
            request=request,
            json={"scores": [float(index) for index in range(len(calls[-1:]))]},
        )

    # The handler intentionally exercises the adapter's request partitioning.
    def stable_handler(request: httpx.Request) -> httpx.Response:
        payload = __import__("json").loads(request.read())
        calls.append(len(payload["documents"]))
        return httpx.Response(
            200,
            request=request,
            json={"scores": [0.5] * len(payload["documents"])},
        )

    del handler
    client = httpx.AsyncClient(transport=httpx.MockTransport(stable_handler))
    reranker = OpenAICompatibleReranker(
        "https://rerank.example/v1", "real-reranker", client=client, batch_size=2
    )
    assert await reranker.rerank("q", ["a", "b", "c", "d", "e"]) == [
        0.5,
        0.5,
        0.5,
        0.5,
        0.5,
    ]
    await client.aclose()
    assert calls == [2, 2, 1]


@pytest.mark.asyncio
async def test_local_sentence_transformer_adapter_uses_injected_encoder() -> None:
    calls: list[dict[str, object]] = []

    def encoder(texts: list[str], **kwargs: object) -> list[list[float]]:
        calls.append(kwargs)
        return [[float(len(text))] for text in texts]

    adapter = LocalSentenceTransformerEmbedding(
        "BAAI/bge-small-zh-v1.5",
        device="cpu",
        batch_size=3,
        encoder=encoder,
    )
    assert await adapter.embed([], "ignored") == []
    assert await adapter.embed(["a", "bb"], "ignored") == [[1.0], [2.0]]
    assert adapter.model_id == "BAAI/bge-small-zh-v1.5"
    assert calls == [{"batch_size": 3, "normalize_embeddings": True}]


@pytest.mark.asyncio
async def test_local_cross_encoder_adapter_uses_injected_scorer() -> None:
    calls: list[object] = []

    def scorer(pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        calls.append((pairs, kwargs))
        return [0.8, 0.3]

    adapter = LocalCrossEncoderReranker(
        "BAAI/bge-reranker-base", device="cpu", batch_size=2, scorer=scorer
    )
    assert await adapter.rerank("question", ["passage one", "passage two"]) == [
        0.8,
        0.3,
    ]
    assert adapter.model_id == "BAAI/bge-reranker-base"
    assert calls[0][1] == {"batch_size": 2}


@pytest.mark.asyncio
async def test_remote_error_is_classified_without_response_body_or_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, request=request, text="secret=should-not-leak")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    reranker = OpenAICompatibleReranker(
        "https://rerank.example/v1",
        "real-reranker",
        api_key="secret-key",
        client=client,
    )
    with pytest.raises(RuntimeError, match="http_500") as error:
        await reranker.rerank("q", ["passage"])
    await client.aclose()
    assert "should-not-leak" not in str(error.value)
    assert "secret-key" not in str(error.value)
