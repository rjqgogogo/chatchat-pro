"""Optional generation evaluation interfaces (RAGAS or LLM-as-a-Judge)."""

from __future__ import annotations

from typing import Protocol


class GenerationJudge(Protocol):
    async def score(
        self,
        *,
        question: str,
        answer: str,
        reference: str,
        contexts: list[str],
    ) -> dict[str, float]: ...


class RagasJudge:
    """Lazy wrapper so the local-lite baseline does not import RAGAS."""

    def __init__(self, evaluator) -> None:
        self.evaluator = evaluator

    async def score(
        self,
        *,
        question: str,
        answer: str,
        reference: str,
        contexts: list[str],
    ) -> dict[str, float]:
        return await self.evaluator(
            question=question,
            answer=answer,
            reference=reference,
            contexts=contexts,
        )
