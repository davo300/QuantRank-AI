"""Test fixed-horizon labels, chronological fitting, and ranking metrics."""

import json
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from math import log2
from pathlib import Path

import pytest

from quantrank_ai.data.csv_bars import read_bars
from quantrank_ai.data.snapshot import Revision, Snapshot
from quantrank_ai.ranking.cli import decode_config
from quantrank_ai.ranking.dataset import (
    Candidate,
    Decision,
    Query,
    build_queries,
    training_groups,
)
from quantrank_ai.ranking.experiment import ExperimentConfig, run_experiment
from quantrank_ai.ranking.metrics import evaluate_query
from quantrank_ai.ranking.models import Predictions

type Sample = tuple[Snapshot, tuple[Decision, ...], ExperimentConfig]

DEMO = Path(__file__).parents[1] / "examples" / "ranking_demo.py"


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> Sample:
    output = tmp_path_factory.mktemp("ranking") / "demo"
    subprocess.run([sys.executable, str(DEMO), str(output)], check=True)
    config, decisions = decode_config(
        json.loads((output / "experiment.json").read_text())
    )
    bars = read_bars(output / "bars.csv")
    end = max(bar.available_at for bar in bars) + timedelta(days=1)
    snapshot = Snapshot(
        "synthetic",
        end,
        end,
        "fixture-digest",
        tuple(Revision(bar, bar.available_at) for bar in bars),
    )
    return snapshot, decisions, config


def _queries(
    snapshot: Snapshot, decisions: tuple[Decision, ...], config: ExperimentConfig
) -> list[Query]:
    return build_queries(
        snapshot,
        decisions=decisions,
        sessions=config.sessions,
        venue=config.venue,
        benchmark=config.benchmark,
        clock=config.clock,
        config=config.features,
        momentum_window=config.momentum_window,
        horizon=config.horizon,
        feature_names=config.feature_names,
    )


def test_label_uses_first_closes_and_fixed_calendar(sample: Sample) -> None:
    snapshot, decisions, config = sample
    query = _queries(snapshot, decisions[:1], config)[0]
    assert query.entry_session == config.sessions[4]
    assert query.exit_session == config.sessions[6]
    alpha = query.candidates[0]
    assert alpha.instrument == "ALPHA"
    assert alpha.outcome is not None
    assert alpha.outcome.value == pytest.approx(107 / 114 - 1)
    assert (
        query.decision.at
        < alpha.outcome.entry_at
        < alpha.outcome.exit_at
        < alpha.outcome.ready_at
    )

    original = next(
        row
        for row in snapshot.revisions
        if row.bar.instrument_id == "ALPHA"
        and row.bar.session_date == query.exit_session
    )
    correction_at = original.bar.available_at + timedelta(hours=1)
    correction = Revision(
        replace(original.bar, available_at=correction_at, close=Decimal("999")),
        correction_at,
    )
    revised = replace(snapshot, revisions=(*snapshot.revisions, correction))
    assert _queries(revised, decisions[:1], config)[0] == query

    missing_market = replace(
        snapshot,
        revisions=tuple(
            row
            for row in snapshot.revisions
            if not (
                row.bar.instrument_id == "MARKET"
                and row.bar.session_date == config.sessions[5]
            )
        ),
    )
    missing_query = _queries(missing_market, decisions[:1], config)[0]
    assert missing_query.exit_session == query.exit_session
    assert all(asset.outcome is None for asset in missing_query.candidates)


def test_training_purges_outcomes_available_at_the_cutoff(sample: Sample) -> None:
    snapshot, decisions, config = sample
    queries = _queries(snapshot, decisions[:2], config)
    outcome = queries[1].candidates[0].outcome
    assert outcome is not None
    cutoff = outcome.ready_at
    groups = training_groups(queries, cutoff)
    assert groups == [queries[0].candidates]


def test_metrics_keep_unobserved_top_candidate_and_distinguish_forecast(
    sample: Sample,
) -> None:
    snapshot, decisions, config = sample
    query = _queries(snapshot, decisions[:1], config)[0]
    clock = query.candidates[0].outcome
    assert clock is not None
    candidates = (
        Candidate("A", 0.0, (), replace(clock, value=0.2)),
        Candidate("B", 0.0, (), replace(clock, value=-0.1)),
        Candidate("C", 0.0, (), None),
    )
    result = evaluate_query(candidates, Predictions([1, 2, 3], [0.1, 0, 0]), 2)
    assert result["rank_ic"] == -1
    assert result["ndcg_at_k"] == pytest.approx(1 / log2(3))
    assert result["top_k_gross_return"] is None
    assert result["observed_assets"] == 2
    assert result["top_k_observed_assets"] == 1
    assert result["mse"] == pytest.approx(0.01)
    assert result["mae"] == pytest.approx(0.1)
    tied = evaluate_query(candidates, Predictions([1, 1, 0], None), 1)
    assert tied["rank_ic"] is None
    assert tied["top_k_gross_return"] == pytest.approx(0.2)
    assert tied["mse"] is None


def test_experiment_reports_all_models_and_never_fits_on_holdout(
    sample: Sample,
) -> None:
    snapshot, decisions, config = sample
    report = run_experiment(snapshot, decisions, config)
    assert report == run_experiment(snapshot, decisions, config)
    validation, test = (report["folds"][name] for name in ("validation", "test"))
    assert validation["purged_late_labels"] > 0
    assert test["latest_training_label_available_at"] < config.test_from
    assert test["training_labels"] > validation["training_labels"]
    first = test["evaluation_dates"][0]
    assert first["session"].isoformat() in first["decision_at"].isoformat()
    assert set(first["models"]) == {
        "momentum",
        "linear",
        "ridge",
        "random_forest",
        "gradient_boosting",
        "pairwise_rank",
    }
    assert first["models"]["momentum"]["return_forecasts"] is None
    assert first["models"]["pairwise_rank"]["return_forecasts"] is None
    assert first["models"]["ridge"]["return_forecasts"]
    assert test["summary"]["ridge"]["mae"]["dates"] > 0

    # Omit a strictly post-decision endpoint. The candidate must still be scored.
    target = next(item for item in decisions if item.at == first["decision_at"])
    session = first["exit_session"]
    revised = replace(
        snapshot,
        revisions=tuple(
            row
            for row in snapshot.revisions
            if not (
                row.bar.instrument_id == "ALPHA" and row.bar.session_date == session
            )
        ),
    )
    updated = run_experiment(revised, decisions, config)["folds"]["test"][
        "evaluation_dates"
    ][0]
    assert updated["session"] == target.session
    assert updated["outcomes"]["ALPHA"] is None
    for model in first["models"]:
        assert updated["models"][model]["scores"] == first["models"][model]["scores"]


def test_walk_forward_refits_only_use_matured_outcomes(sample: Sample) -> None:
    snapshot, decisions, config = sample
    report = run_experiment(snapshot, decisions, replace(config, refit_every=3))
    test = report["folds"]["test"]
    first, second = test["fits"]
    assert first["fit_cutoff"] == config.test_from
    assert second["fit_cutoff"] == test["evaluation_dates"][3]["decision_at"]
    assert second["training_labels"] > first["training_labels"]
    for fit in test["fits"]:
        assert fit["latest_training_label_available_at"] < fit["fit_cutoff"]
    assert [row["fit_cutoff"] for row in test["evaluation_dates"]] == (
        [first["fit_cutoff"]] * 3 + [second["fit_cutoff"]] * 3
    )


def test_sentiment_ablation_preserves_fold_and_candidate_membership(
    sample: Sample,
) -> None:
    from quantrank_ai.news.ablation import run_ablation
    from quantrank_ai.news.data import (
        Binding,
        Checkpoint,
        EntityMap,
        ScoredNews,
        ScoredStory,
        Sentiment,
    )

    snapshot, decisions, config = sample
    initial = decisions[0].at - timedelta(hours=2)
    stories = tuple(
        ScoredStory(
            source="fixture",
            article_id=str(index),
            entities=("ALPHA",),
            published_at=day.at,
            available_at=day.at,
            ingested_at=day.at,
            sentiment=Sentiment(
                positive=0.7 if index % 2 else 0.1,
                neutral=0.2,
                negative=0.1 if index % 2 else 0.7,
            ),
        )
        for index, day in enumerate(decisions)
    )
    news = ScoredNews(
        articles_sha256="b" * 64,
        stories=stories,
        checkpoint=Checkpoint(
            name="synthetic", available_at=initial, sha256="a" * 64, runtime={}
        ),
    )
    entity_map = EntityMap(
        schema_version=1,
        bindings=(
            Binding(
                entity="ALPHA",
                instrument_id="ALPHA",
                venue=config.venue,
                effective_from=initial,
                available_at=initial,
                ingested_at=initial,
            ),
        ),
    )
    result = run_ablation(snapshot, decisions, config, news, entity_map, 1)
    assert all(row["with_news"] == 1 for row in result["news_coverage"])
    for fold in ("validation", "test"):
        left, right = [result[name]["folds"][fold] for name in ("baseline", "enhanced")]
        for key in ("training_labels", "purged_late_labels", "fit_cutoff"):
            assert left[key] == right[key]
        for a, b in zip(
            left["evaluation_dates"], right["evaluation_dates"], strict=True
        ):
            assert a["outcomes"] == b["outcomes"]
            assert a["models"]["momentum"] == b["models"]["momentum"]
            assert (
                a["models"]["ridge"]["scores"].keys()
                == b["models"]["ridge"]["scores"].keys()
            )
        assert result["paired_metrics"][fold]["ridge"]["mae"]["matched_dates"] > 0


@pytest.mark.parametrize(
    ("name", "units"),
    [("random_forest", "simple_return"), ("pairwise_rank", "ranking_margin")],
)
def test_explained_predictions_match_each_original_refit(
    sample: Sample, name: str, units: str
) -> None:
    from quantrank_ai.ranking.explain import ExplanationSpec

    pytest.importorskip("shap")
    snapshot, decisions, config = sample
    report = run_experiment(
        snapshot,
        decisions,
        replace(config, refit_every=3),
        explanation=ExplanationSpec(name, max_rows=24),
    )
    explanations = report["explanations"]
    assert explanations["explained_rows"] == 24
    assert len(explanations["fits"]) == 2
    dates = {
        item["decision_at"].isoformat(): item
        for item in report["folds"]["test"]["evaluation_dates"]
    }
    for row in explanations["rows"]:
        day = dates[row["decision_at"]]
        assert row["score"] == day["models"][name]["scores"][row["instrument"]]
        assert row["fit_cutoff"] == day["fit_cutoff"].isoformat()
        assert row["units"] == units
        assert row["base_value"] + sum(
            item["contribution"] for item in row["features"]
        ) == pytest.approx(row["score"])
