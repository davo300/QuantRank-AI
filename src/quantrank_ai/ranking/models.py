"""Return regressors and a within-date pairwise preference model."""

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from math import isnan
from random import Random
from typing import Literal

from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .dataset import Candidate

MAX_PAIRS_PER_QUERY = 2048
type BoostedTree = Literal["histogram", "xgboost"]


@dataclass(frozen=True, slots=True)
class Predictions:
    """Model scores and forecasts of the labeled return when applicable."""

    scores: list[float]
    return_forecasts: list[float] | None


@dataclass(frozen=True, slots=True)
class ModelInspection:
    """Transient view of the exact scoring function, fit inputs, and evaluated rows."""

    name: str
    predict: Callable[[NDArray], NDArray]
    training: NDArray
    evaluation: NDArray
    targets: list[float]
    group_sizes: tuple[int, ...]
    scores: list[float]
    units: Literal["simple_return", "ranking_margin"]


def _preprocessing() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )


def _features(candidates: list[Candidate]) -> list[list[float]]:
    return [
        [float("nan") if value is None else value for value in asset.features]
        for asset in candidates
    ]


def _pairs(size: int, rng: Random) -> list[tuple[int, int]]:
    starts = [i * (2 * size - i - 1) // 2 for i in range(size)]
    total = size * (size - 1) // 2
    chosen = (
        range(total)
        if total <= MAX_PAIRS_PER_QUERY
        else sorted(rng.sample(range(total), MAX_PAIRS_PER_QUERY))
    )
    pairs = []
    for offset in chosen:
        left = bisect_right(starts, offset) - 1
        pairs.append((left, left + 1 + offset - starts[left]))
    return pairs


def fit_predict(
    groups: list[tuple[Candidate, ...]],
    candidates: list[Candidate],
    seed: int,
    boosted_tree: BoostedTree = "histogram",
    *,
    inspect: Callable[[ModelInspection], None] | None = None,
) -> tuple[dict[str, Predictions], dict[str, object]]:
    """Fit each fixed model on matured labels and predict without reading evaluation labels."""
    train = [asset for group in groups for asset in group]
    if len(train) < 2:
        raise ValueError("each fit requires at least two matured training labels")
    outcomes = [asset.outcome for asset in train]
    if any(outcome is None for outcome in outcomes):
        raise ValueError("training groups require observed outcomes")
    targets = [outcome.value for outcome in outcomes if outcome is not None]
    x_train, x_eval = _features(train), _features(candidates)
    estimators = {
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        ),
    }
    if boosted_tree == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as error:
            raise ValueError(
                "install the xgboost extra to use the XGBoost model"
            ) from error
        estimators["xgboost"] = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=seed,
            n_jobs=1,
        )
    else:
        estimators["gradient_boosting"] = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=5,
            early_stopping=False,
            random_state=seed,
        )
    predictions: dict[str, Predictions] = {
        "momentum": Predictions([asset.momentum for asset in candidates], None)
    }
    pairwise = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1000)
    with threadpool_limits(limits=1):
        transforms = _preprocessing()
        train_matrix = transforms.fit_transform(x_train)
        eval_matrix = transforms.transform(x_eval)
        group_sizes = tuple(map(len, groups))
        for name, model in estimators.items():
            model.fit(train_matrix, targets)
            forecasts = model.predict(eval_matrix).tolist()
            predictions[name] = Predictions(forecasts, forecasts.copy())
            if inspect is not None:
                inspect(
                    ModelInspection(
                        name,
                        model.predict,
                        train_matrix,
                        eval_matrix,
                        targets,
                        group_sizes,
                        forecasts,
                        "simple_return",
                    )
                )

        rng = Random(seed)
        differences, directions, weights = [], [], []
        start = 0
        for group in groups:
            sampled = [
                (start + left, start + right)
                for left, right in _pairs(len(group), rng)
                if targets[start + left] != targets[start + right]
            ]
            for left, right in sampled:
                diff = train_matrix[left] - train_matrix[right]
                direction = int(targets[left] > targets[right])
                differences.extend((diff, -diff))
                directions.extend((direction, 1 - direction))
                weights.extend((0.5 / len(sampled), 0.5 / len(sampled)))
            start += len(group)
        if not directions:
            raise ValueError(
                "pairwise ranker requires unequal matured outcomes within a decision"
            )
        pairwise.fit(differences, directions, sample_weight=weights)
        # A linear pairwise margin shares the same per-asset utility across all comparisons.
        margins = pairwise.decision_function(eval_matrix).tolist()
        predictions["pairwise_rank"] = Predictions(margins, None)
        if inspect is not None:
            inspect(
                ModelInspection(
                    "pairwise_rank",
                    pairwise.decision_function,
                    train_matrix,
                    eval_matrix,
                    targets,
                    group_sizes,
                    margins,
                    "ranking_margin",
                )
            )
    return predictions, {
        "preprocessing": {
            "imputation": "training median, zero for empty columns",
            "scaling": "standard",
        },
        "estimators": {
            name: {
                key: "NaN" if isinstance(value, float) and isnan(value) else value
                for key, value in model.get_params().items()
            }
            for name, model in estimators.items()
        },
        "pairwise_rank": {
            "estimator": pairwise.get_params(),
            "max_pairs_per_query": MAX_PAIRS_PER_QUERY,
        },
    }
