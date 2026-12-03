"""Run fixed-model comparisons on purged chronological folds."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date, datetime
from functools import partial
from importlib.metadata import version
from platform import python_version
from statistics import fmean, stdev

from quantrank_ai.data.snapshot import Snapshot
from quantrank_ai.features.panel import Clock, FeatureConfig

from .dataset import Decision, Query, build_queries, training_groups
from .explain import ExplanationRun, ExplanationSpec
from .metrics import evaluate_query
from .models import BoostedTree, Predictions, fit_predict


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Predeclared experiment inputs from the research protocol."""

    venue: str
    benchmark: str
    sessions: tuple[date, ...]
    validation_from: datetime
    test_from: datetime
    features: FeatureConfig
    feature_names: tuple[str, ...]
    momentum_window: int
    horizon: int
    top_k: int
    seed: int = 42
    clock: Clock = "source"
    boosted_tree: BoostedTree = "histogram"
    refit_every: int | None = None

    def __post_init__(self) -> None:
        if self.refit_every is not None and (
            type(self.refit_every) is not int or self.refit_every < 1
        ):
            raise ValueError("refit_every must be a positive decision count")
        if self.boosted_tree not in ("histogram", "xgboost"):
            raise ValueError("boosted_tree must be histogram or xgboost")
        if (
            self.validation_from.utcoffset() is None
            or self.test_from.utcoffset() is None
            or self.validation_from >= self.test_from
        ):
            raise ValueError("split boundaries must be timezone-aware and increasing")
        if not self.sessions or tuple(sorted(set(self.sessions))) != self.sessions:
            raise ValueError("calendar sessions must be unique and strictly increasing")
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer")


def run_experiment(
    snapshot: Snapshot,
    decisions: tuple[Decision, ...],
    config: ExperimentConfig,
    *,
    explanation: ExplanationSpec | None = None,
) -> dict[str, object]:
    """Fit at the start of each fold and report scores and coverage by decision."""
    return evaluate_queries(
        snapshot,
        config,
        prepare_queries(snapshot, decisions, config),
        explanation=explanation,
    )


def prepare_queries(
    snapshot: Snapshot,
    decisions: tuple[Decision, ...],
    config: ExperimentConfig,
) -> list[Query]:
    """Validate the design and construct the candidate set and labels once."""
    if any(decision.at.utcoffset() is None for decision in decisions):
        raise ValueError("decisions must be timezone-aware")
    ordered = tuple(sorted(decisions, key=lambda item: item.at))
    if any(
        left.at == right.at or left.session >= right.session
        for left, right in zip(ordered, ordered[1:], strict=False)
    ):
        raise ValueError(
            "decisions need unique timestamps and strictly increasing sessions"
        )
    if not (
        any(item.at < config.validation_from for item in ordered)
        and any(
            config.validation_from <= item.at < config.test_from for item in ordered
        )
        and any(item.at >= config.test_from for item in ordered)
    ):
        raise ValueError(
            "train, validation, and test each require at least one decision"
        )

    return build_queries(
        snapshot,
        decisions=ordered,
        sessions=config.sessions,
        venue=config.venue,
        benchmark=config.benchmark,
        clock=config.clock,
        config=config.features,
        momentum_window=config.momentum_window,
        horizon=config.horizon,
        feature_names=config.feature_names,
    )


def evaluate_queries(
    snapshot: Snapshot,
    config: ExperimentConfig,
    queries: list[Query],
    *,
    explanation: ExplanationSpec | None = None,
) -> dict[str, object]:
    """Evaluate prepared observations using the declared chronological folds."""
    validation = [
        query
        for query in queries
        if config.validation_from <= query.decision.at < config.test_from
    ]
    test = [query for query in queries if query.decision.at >= config.test_from]
    observer = None
    if explanation is not None:
        explanation.validate(config.boosted_tree)
        cohort = validation if explanation.fold == "validation" else test
        observer = ExplanationRun(
            explanation, cohort, config.feature_names, config.seed
        )
    validation_report, models = _evaluate(
        queries,
        validation,
        config.validation_from,
        config,
        observer if explanation and explanation.fold == "validation" else None,
    )
    test_report, _ = _evaluate(
        queries,
        test,
        config.test_from,
        config,
        observer if explanation and explanation.fold == "test" else None,
    )
    return {
        **({"explanations": observer.report()} if observer is not None else {}),
        "schema_version": 1,
        "config": asdict(config),
        "python_version": python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "quantrank-ai",
                "scikit-learn",
                "numpy",
                "scipy",
                "joblib",
                "threadpoolctl",
                *(("xgboost",) if config.boosted_tree == "xgboost" else ()),
            )
        },
        "snapshot": {
            "source": snapshot.source,
            "sha256": snapshot.sha256,
            "available_through": snapshot.available_through,
            "ingested_through": snapshot.ingested_through,
        },
        "decisions": [asdict(query.decision) for query in queries],
        "models": models,
        "folds": {"validation": validation_report, "test": test_report},
    }


def _evaluate(
    queries: list[Query],
    evaluation: list[Query],
    cutoff: datetime,
    config: ExperimentConfig,
    observer: ExplanationRun | None = None,
) -> tuple[dict, dict]:
    if config.refit_every is None:
        return _fold(queries, evaluation, cutoff, config, observer)
    days, fits = [], []
    parameters = {}
    for start in range(0, len(evaluation), config.refit_every):
        chunk = evaluation[start : start + config.refit_every]
        boundary = chunk[0].decision.at if start else cutoff
        report, parameters = _fold(queries, chunk, boundary, config, observer)
        days.extend(report.pop("evaluation_dates"))
        report.pop("summary")
        fits.append(report)
    return {
        **fits[0],
        "fits": fits,
        "evaluation_dates": days,
        "summary": _summarize(days, days[0]["models"]),
    }, parameters


def _fold(
    queries: list[Query],
    evaluation: list[Query],
    cutoff: datetime,
    config: ExperimentConfig,
    observer: ExplanationRun | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    groups = training_groups(queries, cutoff)
    candidates = [asset for query in evaluation for asset in query.candidates]
    if not candidates:
        raise ValueError(
            f"no scoreable evaluation candidates in fold starting {cutoff.isoformat()}"
        )
    try:
        fitted, parameters = fit_predict(
            groups,
            candidates,
            config.seed,
            config.boosted_tree,
            inspect=partial(observer.observe, cutoff, evaluation) if observer else None,
        )
    except ValueError as error:
        raise ValueError(
            f"could not fit fold starting {cutoff.isoformat()}: {error}"
        ) from error

    days = []
    offset = 0
    for query in evaluation:
        stop = offset + len(query.candidates)
        model_reports = {}
        for name, prediction in fitted.items():
            daily = Predictions(
                prediction.scores[offset:stop],
                prediction.return_forecasts[offset:stop]
                if prediction.return_forecasts is not None
                else None,
            )
            model_reports[name] = {
                "metrics": evaluate_query(query.candidates, daily, config.top_k),
                "scores": dict(
                    zip(
                        (item.instrument for item in query.candidates),
                        daily.scores,
                        strict=True,
                    )
                ),
                "return_forecasts": (
                    dict(
                        zip(
                            (item.instrument for item in query.candidates),
                            daily.return_forecasts,
                            strict=True,
                        )
                    )
                    if daily.return_forecasts is not None
                    else None
                ),
            }
        days.append(
            {
                "decision_at": query.decision.at,
                "fit_cutoff": cutoff,
                "session": query.decision.session,
                "eligible_count": query.eligible_count,
                "entry_session": query.entry_session,
                "exit_session": query.exit_session,
                "outcomes": {
                    item.instrument: asdict(item.outcome)
                    if item.outcome is not None
                    else None
                    for item in query.candidates
                },
                "models": model_reports,
            }
        )
        offset = stop

    observed = [
        asset.outcome.ready_at
        for query in queries
        if query.decision.at < cutoff
        for asset in query.candidates
        if asset.outcome is not None
    ]
    matured = [ready for ready in observed if ready < cutoff]
    return {
        "fit_cutoff": cutoff,
        "training_dates": len(groups),
        "training_labels": len(matured),
        "purged_late_labels": len(observed) - len(matured),
        "latest_training_label_available_at": max(matured, default=None),
        "evaluation_dates": days,
        "summary": _summarize(days, fitted),
    }, parameters


def _summarize(days: list[dict], fitted: Iterable[str]) -> dict[str, object]:
    keys = ("rank_ic", "ndcg_at_k", "top_k_gross_return", "mse", "mae")
    summaries = {}
    # A top-K comparison needs the same dates even when selected outcomes are missing.
    common_top_k = [
        day
        for day in days
        if all(
            model["metrics"]["top_k_gross_return"] is not None
            for model in day["models"].values()
        )
    ]
    for name in fitted:
        metrics = {}
        for key in keys:
            values = [
                day["models"][name]["metrics"][key]
                for day in (common_top_k if key == "top_k_gross_return" else days)
                if day["models"][name]["metrics"][key] is not None
            ]
            metrics[key] = {
                "mean": fmean(values) if values else None,
                "sample_std": stdev(values) if len(values) > 1 else None,
                "dates": len(values),
            }
        summaries[name] = metrics
    return summaries
