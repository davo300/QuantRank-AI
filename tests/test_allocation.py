"""Check closed-form allocations, constraint boundaries, and forecast provenance."""

import json
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from quantrank_ai.portfolio.allocation import (
    FEASIBILITY_TOL,
    AllocationConfig,
    ExpectedReturns,
    RiskInput,
    allocate,
)
from quantrank_ai.portfolio.cli import main

DECISION = datetime(2024, 1, 4, 22, tzinfo=UTC)
RISK = RiskInput(("A", "B"), ((0.01, 0.0), (0.0, 0.04)), DECISION)
FORECAST = ExpectedReturns({"B": 0.03, "A": 0.01}, DECISION, 1, "synthetic")


def test_analytical_portfolios() -> None:
    equal = allocate(RISK, "equal_weight", expected_returns=FORECAST)
    minimum = allocate(RISK, "minimum_variance")
    mean = allocate(
        RISK,
        "mean_variance",
        expected_returns=FORECAST,
        config=AllocationConfig(risk_aversion=2),
    )
    assert equal.weights == {"A": 0.5, "B": 0.5}
    assert equal.variance == pytest.approx(0.0125)
    assert equal.expected_return == pytest.approx(0.02)
    assert minimum.weights == pytest.approx({"A": 0.8, "B": 0.2})
    assert minimum.variance == pytest.approx(0.008)
    assert minimum.expected_return is None
    assert mean.weights == pytest.approx({"A": 0.6, "B": 0.4})
    assert mean.expected_return == pytest.approx(0.018)
    assert all(item.status == "feasible" for item in (equal, minimum, mean))


def test_exposure_and_turnover_account_for_closed_positions_and_cash() -> None:
    prior = {"A": 0.4, "B": 0.3, "OUTSIDE": 0.2}
    config = AllocationConfig(max_weight=0.65, max_turnover=0.3)
    result = allocate(RISK, "minimum_variance", config=config, previous_weights=prior)
    assert result.weights == pytest.approx({"A": 0.65, "B": 0.35})
    assert result.turnover == pytest.approx(0.3)
    assert result.max_constraint_violation <= FEASIBILITY_TOL
    assert result.solver_status == "optimal"

    all_cash = allocate(RISK, "equal_weight", previous_weights={})
    assert all_cash.turnover == pytest.approx(1)
    from_previous = allocate(
        RISK,
        "minimum_variance",
        previous_weights=result.weights,
        config=AllocationConfig(max_turnover=0),
    )
    assert from_previous.weights == pytest.approx(result.weights)
    assert from_previous.turnover <= FEASIBILITY_TOL


def test_infeasibility_reports_solver_status_without_weights() -> None:
    equal = allocate(
        RISK,
        "equal_weight",
        previous_weights={"A": 1},
        config=AllocationConfig(max_turnover=0.2),
    )
    assert equal.status == "infeasible"
    assert equal.solver is None
    assert equal.weights is None

    minimum = allocate(
        RISK,
        "minimum_variance",
        previous_weights={"OUTSIDE": 1},
        config=AllocationConfig(max_turnover=0.99),
    )
    assert minimum.status == "infeasible"
    assert minimum.solver_status in ("infeasible", "infeasible_inaccurate")
    assert minimum.weights is None

    cap = allocate(RISK, "minimum_variance", config=AllocationConfig(max_weight=0.49))
    assert cap.status == "infeasible"
    assert cap.weights is None


def test_diagonal_shrinkage_changes_covariance_and_accepts_singular_input() -> None:
    singular = replace(RISK, covariance=((0.01, 0.02), (0.02, 0.04)))
    raw = allocate(singular, "equal_weight")
    diagonal = allocate(
        singular, "minimum_variance", config=AllocationConfig(shrinkage=1)
    )
    assert raw.variance == pytest.approx(0.0225)
    assert diagonal.weights == pytest.approx({"A": 0.8, "B": 0.2})
    assert diagonal.variance == pytest.approx(0.008)


@pytest.mark.parametrize(
    ("covariance", "message"),
    [
        (((0.01,), (0.01,)), "dimensions"),
        (((0.01, 0.0), (0.01, 0.01)), "symmetric"),
        (((0.01, 0.02), (0.02, 0.01)), "semidefinite"),
        (((0.01, float("nan")), (0.0, 0.01)), "finite"),
    ],
)
def test_rejects_invalid_covariance(covariance, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        allocate(replace(RISK, covariance=covariance), "minimum_variance")


def test_rejects_missing_invalid_or_future_forecasts() -> None:
    for forecast, message in [
        (None, "explicit expected returns"),
        (replace(FORECAST, horizon_sessions=2), "same horizon"),
        (replace(FORECAST, as_of=DECISION + timedelta(seconds=1)), "at or before"),
        (replace(FORECAST, values={"A": 0.1}), "match the allocation universe"),
    ]:
        with pytest.raises(ValueError, match=message):
            allocate(RISK, "mean_variance", expected_returns=forecast)


def test_cli_aligns_risk_and_uses_only_ranking_forecasts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    decision = DECISION.isoformat()
    feature_path = tmp_path / "features.json"
    feature_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "panels": [
                    {
                        "snapshot_sha256": "demo",
                        "source": "synthetic",
                        "venue": "XNYS",
                        "benchmark": "MARKET",
                        "clock": "source",
                        "session_date": "2024-01-04",
                        "decision_at": decision,
                        "risk": {
                            "instruments": ["B", "A"],
                            "covariance": [[0.04, 0], [0, 0.01]],
                            "return_count": 3,
                        },
                    }
                ],
            }
        )
    )
    ranking_path = tmp_path / "ranking.json"
    ranking_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "snapshot": {"sha256": "demo", "source": "synthetic"},
                "config": {
                    "venue": "XNYS",
                    "benchmark": "MARKET",
                    "clock": "source",
                    "horizon": 1,
                },
                "folds": {
                    "validation": {"evaluation_dates": []},
                    "test": {
                        "fit_cutoff": decision,
                        "evaluation_dates": [
                            {
                                "session": "2024-01-04",
                                "decision_at": decision,
                                "models": {
                                    "ridge": {
                                        "return_forecasts": {"B": 0.03, "A": 0.01}
                                    },
                                    "momentum": {
                                        "scores": {"B": 2, "A": 1},
                                        "return_forecasts": None,
                                    },
                                },
                            }
                        ],
                    },
                },
            }
        )
    )
    spec_path = tmp_path / "spec.json"
    spec = {
        "decision_at": decision,
        "instruments": ["A", "B"],
        "forecast_model": "ridge",
    }
    spec_path.write_text(json.dumps(spec))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quantrank-allocate",
            str(feature_path),
            str(spec_path),
            "--ranking-report",
            str(ranking_path),
        ],
    )
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["forecast_source"] == "ranking:ridge"
    assert report["covariance_horizon_sessions"] == 1
    assert report["allocations"][1]["weights"] == pytest.approx({"A": 0.8, "B": 0.2})
    spec["forecast_model"] = "momentum"
    spec_path.write_text(json.dumps(spec))
    assert main() == 1
    assert "ranking scores are ineligible" in capsys.readouterr().err
