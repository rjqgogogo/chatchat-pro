"""Explainable refusal-threshold calibration using development data only."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    false_accept_rate: float
    false_refusal_rate: float
    confusion: dict[str, int]
    curve: list[dict[str, float]]


def calibrate_threshold(
    samples: list[tuple[float, bool]],
    *,
    max_false_accept_rate: float = 0.15,
) -> ThresholdResult:
    """Choose the lowest-error feasible score threshold on a development split."""

    if not samples:
        raise ValueError("Threshold calibration requires labeled development samples")
    if not 0 <= max_false_accept_rate <= 1:
        raise ValueError("max_false_accept_rate must be between zero and one")
    thresholds = sorted({score for score, _answerable in samples})
    thresholds = [thresholds[0] - 1e-9, *thresholds, thresholds[-1] + 1e-9]
    curve: list[dict[str, float]] = []
    candidates: list[tuple[float, float, float, dict[str, int]]] = []
    for threshold in thresholds:
        true_accept = true_refusal = false_accept = false_refusal = 0
        for score, answerable in samples:
            refused = score < threshold
            if answerable and refused:
                false_refusal += 1
            elif answerable:
                true_accept += 1
            elif refused:
                true_refusal += 1
            else:
                false_accept += 1
        answerable_count = true_accept + false_refusal
        unanswerable_count = true_refusal + false_accept
        far = false_accept / max(unanswerable_count, 1)
        frr = false_refusal / max(answerable_count, 1)
        confusion = {
            "true_accept": true_accept,
            "true_refusal": true_refusal,
            "false_accept": false_accept,
            "false_refusal": false_refusal,
        }
        curve.append(
            {
                "threshold": threshold,
                "false_accept_rate": far,
                "false_refusal_rate": frr,
            }
        )
        if far <= max_false_accept_rate:
            candidates.append((far + frr, frr, threshold, confusion))
    if not candidates:
        candidates = [
            (
                point["false_accept_rate"] + point["false_refusal_rate"],
                point["false_refusal_rate"],
                point["threshold"],
                {},
            )
            for point in curve
        ]
    _loss, false_refusal_rate, threshold, confusion = min(candidates)
    chosen = next(point for point in curve if point["threshold"] == threshold)
    return ThresholdResult(
        threshold=threshold,
        false_accept_rate=chosen["false_accept_rate"],
        false_refusal_rate=false_refusal_rate,
        confusion=confusion,
        curve=curve,
    )
