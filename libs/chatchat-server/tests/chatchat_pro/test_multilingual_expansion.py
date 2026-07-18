from __future__ import annotations

import asyncio
from pathlib import Path

from chatchat_pro.retrieval.expand import MultilingualQueryExpander


class FakeExpansionModel:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[list[dict[str, str]]] = []

    async def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages.append(messages)
        return self.response


def test_multilingual_expansion_only_exposes_user_query_and_is_cached(
    tmp_path: Path,
) -> None:
    model = FakeExpansionModel(
        '{"english":"When was NIST SP 800-207 published?",'
        '"keywords":["publication date"],"subqueries":[],"hyde":""}'
    )
    expander = MultilingualQueryExpander(
        model,
        model_id="test-model",
        cache_path=tmp_path / "expansion.json",
    )
    query = "NIST SP 800-207 是何时发布的？"
    first = asyncio.run(expander.expand(query, False))
    second = asyncio.run(expander.expand(query, False))
    assert first == second
    assert first[0] == "When was NIST SP 800-207 published?"
    assert expander.model_calls == 1
    assert expander.cache_hits == 1
    assert model.messages[0][-1] == {"role": "user", "content": query}
    serialized = str(model.messages[0])
    assert "expected_chunk" not in serialized
    assert "citation_id" not in serialized


def test_invalid_expansion_uses_bounded_fallback(tmp_path: Path) -> None:
    model = FakeExpansionModel("not-json")
    expander = MultilingualQueryExpander(
        model,
        model_id="test-model",
        cache_path=tmp_path / "expansion.json",
        max_variants=2,
    )
    expanded = asyncio.run(expander.expand("问题", True))
    assert len(expanded) == 2
    assert expander.failures == 1
