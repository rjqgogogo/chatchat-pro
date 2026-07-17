"""Rank fusion independent of source score scales."""

from __future__ import annotations

from chatchat_pro.domain.retrieval import RetrievalCandidate


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalCandidate]],
    *,
    rrf_k: int = 60,
    weights: list[float] | None = None,
) -> list[RetrievalCandidate]:
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match ranked_lists.")
    scores: dict[str, float] = {}
    candidates: dict[str, RetrievalCandidate] = {}
    retrievers: dict[str, set[str]] = {}
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for rank, candidate in enumerate(ranked, start=1):
            scores[candidate.chunk_id] = scores.get(candidate.chunk_id, 0.0) + (
                weight / (rrf_k + rank)
            )
            candidates.setdefault(candidate.chunk_id, candidate)
            retrievers.setdefault(candidate.chunk_id, set()).update(
                candidate.retrievers
            )
    return sorted(
        (
            candidate.model_copy(
                update={
                    "score": scores[chunk_id],
                    "retrievers": sorted(retrievers[chunk_id]),
                }
            )
            for chunk_id, candidate in candidates.items()
        ),
        key=lambda item: (-item.score, item.chunk_id),
    )
