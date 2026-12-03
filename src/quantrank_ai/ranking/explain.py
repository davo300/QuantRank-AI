"""Bounded permutation SHAP on the original fold's fitted scoring function."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isclose
from random import Random
from statistics import fmean
from typing import Literal

from .dataset import Query
from .models import BoostedTree, ModelInspection

BACKGROUND_LIMIT = 24
PERMUTATIONS = 4
MAX_ROWS = 100


@dataclass(frozen=True, slots=True)
class ExplanationSpec:
    """Select one learned model and one evaluation fold."""

    model: str
    fold: Literal["validation", "test"] = "test"
    max_rows: int = 30

    def validate(self, boosted_tree: BoostedTree) -> None:
        """Reject unsupported models or unbounded explanation requests."""
        boosted = "xgboost" if boosted_tree == "xgboost" else "gradient_boosting"
        if self.model not in (
            "linear",
            "ridge",
            "random_forest",
            "pairwise_rank",
            boosted,
        ):
            raise ValueError("choose a learned model enabled in this experiment")
        if (
            self.fold not in ("validation", "test")
            or not 1 <= self.max_rows <= MAX_ROWS
        ):
            raise ValueError("choose validation or test and 1–100 explanation rows")


def _digest(data: object) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def feature_digest(
    names: Iterable[str],
    raw: Iterable[float | None],
    transformed: Iterable[float],
) -> str:
    """Fingerprint the ordered raw and model-space inputs for one score."""
    return _digest([list(names), list(raw), list(transformed)])


def summarize_contributions(contributions: Iterable[tuple[str, float]]) -> str:
    """Describe the strongest signed attribution without inferring causality."""
    feature, change = max(contributions, key=lambda item: abs(item[1]))
    if not change:
        return "All measured contributions are zero."
    direction = "raised" if change > 0 else "lowered"
    return f"{feature} {direction} the score and had the largest absolute contribution."


class ExplanationRun:
    """Sample a fold once and collect explanations at its individual fit cutoffs."""

    def __init__(
        self,
        spec: ExplanationSpec,
        queries: list[Query],
        names: tuple[str, ...],
        seed: int,
    ) -> None:
        candidates = [
            (query.decision.at, asset.instrument)
            for query in queries
            for asset in query.candidates
        ]
        self.selected = set(
            Random(seed).sample(candidates, min(len(candidates), spec.max_rows))
        )
        self.spec = spec
        self.candidate_count = len(candidates)
        self.names = names
        self.seed = seed
        self.rows: list[dict] = []
        self.fits: dict[str, dict] = {}
        self.shap_version = None

    def observe(
        self, cutoff: datetime, queries: list[Query], fit: ModelInspection
    ) -> None:
        """Explain selected rows before the fitted model and preprocessing are discarded."""
        if fit.name != self.spec.model:
            return
        assets = [
            (query.decision.at, asset)
            for query in queries
            for asset in query.candidates
        ]
        indices = [
            index
            for index, (at, asset) in enumerate(assets)
            if (at, asset.instrument) in self.selected
        ]
        if not indices:
            return
        try:
            import shap
        except ImportError as error:
            raise ValueError(
                "install the explain extra to compute SHAP values"
            ) from error

        self.shap_version = shap.__version__
        sample = sorted(
            Random(self.seed).sample(
                range(len(fit.training)),
                min(len(fit.training), BACKGROUND_LIMIT),
            )
        )
        background = fit.training[sample]
        budget = PERMUTATIONS * (2 * len(self.names) + 1)
        explainer = shap.PermutationExplainer(
            fit.predict,
            shap.maskers.Independent(background),
            feature_names=list(self.names),
            seed=self.seed,
        )
        values = explainer(fit.evaluation[indices], max_evals=budget, silent=True)
        baseline = fmean(fit.predict(background).tolist())
        fit_key = cutoff.isoformat()
        self.fits[fit_key] = {
            "training_sha256": _digest(
                {
                    "features": self.names,
                    "matrix": fit.training.tolist(),
                    "targets": fit.targets,
                    "groups": fit.group_sizes,
                    "model": fit.name,
                    "seed": self.seed,
                }
            ),
            "background_rows": sample,
            "background_sha256": _digest(background.tolist()),
            "background_score": baseline,
        }
        for index, base, effects in zip(
            indices, values.base_values, values.values, strict=True
        ):
            at, asset = assets[index]
            contributions = [float(effect) for effect in effects]
            base = float(base)
            score = fit.scores[index]
            if not isclose(base, baseline, rel_tol=1e-7, abs_tol=1e-10) or not isclose(
                base + fsum(contributions), score, rel_tol=1e-7, abs_tol=1e-10
            ):
                raise ValueError("SHAP values did not reconstruct the fitted score")
            features = [
                {
                    "feature": name,
                    "value": value,
                    "transformed_value": float(transformed),
                    "contribution": contribution,
                }
                for name, value, transformed, contribution in zip(
                    self.names,
                    asset.features,
                    fit.evaluation[index],
                    contributions,
                    strict=True,
                )
            ]
            explanation = summarize_contributions(
                zip(self.names, contributions, strict=True)
            )
            self.rows.append(
                {
                    "instrument": asset.instrument,
                    "decision_at": at.isoformat(),
                    "fit_cutoff": fit_key,
                    "score": score,
                    "units": fit.units,
                    "base_value": base,
                    "features": features,
                    "summary": explanation,
                    "feature_sha256": feature_digest(
                        self.names,
                        asset.features,
                        fit.evaluation[index].tolist(),
                    ),
                }
            )

    def report(self) -> dict:
        """Summarize absolute and signed contributions over the explained cohort."""
        global_importance = []
        for index, name in enumerate(self.names):
            if self.rows:
                contributions = [
                    row["features"][index]["contribution"] for row in self.rows
                ]
                global_importance.append(
                    {
                        "feature": name,
                        "mean_absolute_shap": fmean(
                            abs(value) for value in contributions
                        ),
                        "mean_signed_shap": fmean(contributions),
                        "missing_count": sum(
                            row["features"][index]["value"] is None for row in self.rows
                        ),
                    }
                )
        global_importance.sort(
            key=lambda item: (-item["mean_absolute_shap"], item["feature"])
        )
        return {
            "method": "permutation_shap",
            "shap_version": self.shap_version,
            "model": self.spec.model,
            "fold": self.spec.fold,
            "seed": self.seed,
            "max_evals_per_row": PERMUTATIONS * (2 * len(self.names) + 1),
            "candidate_count": self.candidate_count,
            "explained_rows": len(self.rows),
            "fits": self.fits,
            "global_importance": global_importance,
            "rows": self.rows,
        }
