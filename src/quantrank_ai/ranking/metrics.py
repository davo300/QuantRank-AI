"""Cross-sectional ranking and return forecast metrics."""

from math import log2
from statistics import correlation, fmean

from .dataset import Candidate
from .models import Predictions


def _average_ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[ordered[start]] == values[ordered[stop]]:
            stop += 1
        rank = (start + 1 + stop) / 2
        for index in ordered[start:stop]:
            ranks[index] = rank
        start = stop
    return ranks


def _rank_ic(scores: list[float], returns: list[float]) -> float | None:
    if len(set(scores)) < 2 or len(set(returns)) < 2:
        return None
    result = correlation(_average_ranks(scores), _average_ranks(returns))
    return max(-1.0, min(1.0, result))


def _ndcg(ordered: list[float], k: int) -> float | None:
    levels = sorted(set(ordered))
    if len(levels) < 2:
        return None
    grades = {value: grade for grade, value in enumerate(levels)}
    observed = [grades[value] for value in ordered]
    ideal = sorted(observed, reverse=True)

    def dcg(items: list[int]) -> float:
        return sum(grade / log2(i + 2) for i, grade in enumerate(items[:k]))

    return dcg(observed) / dcg(ideal)


def evaluate_query(
    candidates: tuple[Candidate, ...],
    predictions: Predictions,
    k: int,
) -> dict[str, float | int | None]:
    """Evaluate observed outcomes while preserving the actual top-K selection."""
    ordered = sorted(
        zip(candidates, predictions.scores, strict=True),
        key=lambda item: (-item[1], item[0].instrument),
    )
    observed = [
        (score, item.outcome.value)
        for item, score in ordered
        if item.outcome is not None
    ]
    realized = [value for _, value in observed]
    top = [item.outcome for item, _ in ordered[:k]]
    top_return = None
    if len(top) == k and all(outcome is not None for outcome in top):
        top_return = fmean(outcome.value for outcome in top if outcome is not None)

    errors = []
    if predictions.return_forecasts is not None:
        errors = [
            forecast - item.outcome.value
            for item, forecast in zip(
                candidates, predictions.return_forecasts, strict=True
            )
            if item.outcome is not None
        ]
    return {
        "scored_assets": len(candidates),
        "observed_assets": len(observed),
        "top_k_observed_assets": sum(outcome is not None for outcome in top),
        "rank_ic": _rank_ic([score for score, _ in observed], realized),
        "ndcg_at_k": _ndcg(realized, k),
        "top_k_gross_return": top_return,
        "mse": fmean(error**2 for error in errors) if errors else None,
        "mae": fmean(abs(error) for error in errors) if errors else None,
    }
