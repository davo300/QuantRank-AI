"""Compare hypothetical allocations for a single dated feature panel."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from quantrank_ai.data.csv_bars import parse_timestamp

from .allocation import (
    COVARIANCE_TOL,
    FEASIBILITY_TOL,
    METHODS,
    SOLVER,
    SOLVER_OPTIONS,
    AllocationConfig,
    ExpectedReturns,
    RiskInput,
    allocate,
)


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _time(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("expected an ISO timestamp string")
    return parse_timestamp(value)


def _date_record(records: object, at: datetime, label: str) -> dict:
    if not isinstance(records, list):
        raise ValueError(f"{label} must be an array")
    matching = [
        row
        for row in (_object(value, label) for value in records)
        if _time(row.get("decision_at")) == at
    ]
    if len(matching) != 1:
        raise ValueError(f"expected exactly one {label} at the decision timestamp")
    return matching[0]


def _risk_input(
    panel: dict, decision: datetime, instruments: tuple[str, ...]
) -> RiskInput:
    risk = _object(panel.get("risk"), "panel risk")
    assets, covariance, observations = (
        risk.get("instruments"),
        risk.get("covariance"),
        risk.get("return_count"),
    )
    if (
        type(observations) is not int
        or observations < 2
        or not isinstance(assets, list)
        or not all(isinstance(name, str) for name in assets)
        or len(set(assets)) != len(assets)
        or not isinstance(covariance, list)
        or len(covariance) != len(assets)
        or any(
            not isinstance(row, list) or len(row) != len(assets) for row in covariance
        )
    ):
        raise ValueError("feature panel lacks a valid aligned covariance estimate")
    positions = {name: index for index, name in enumerate(assets)}
    missing = set(instruments) - positions.keys()
    if missing:
        raise ValueError(
            f"assets missing from aligned risk: {', '.join(sorted(missing))}"
        )
    order = [positions[name] for name in instruments]
    return RiskInput(
        instruments,
        tuple(tuple(covariance[i][j] for j in order) for i in order),
        decision,
    )


def _manual_forecast(value: object) -> ExpectedReturns:
    raw = _object(value, "expected returns")
    if set(raw) != {"values", "as_of", "horizon_sessions", "source"} or not isinstance(
        raw["source"], str
    ):
        raise ValueError(
            "expected returns require values, as_of, horizon_sessions, and source"
        )
    return ExpectedReturns(
        _object(raw["values"], "expected return values"),
        _time(raw["as_of"]),
        raw["horizon_sessions"],
        raw["source"],
    )


def _ranking_forecast(
    data: dict,
    panel: dict,
    risk: RiskInput,
    model_name: str,
) -> ExpectedReturns:
    config = _object(data.get("config"), "ranking config")
    snapshot = _object(data.get("snapshot"), "ranking snapshot")
    if (
        data.get("schema_version") != 1
        or snapshot.get("sha256") != panel.get("snapshot_sha256")
        or snapshot.get("source") != panel.get("source")
        or any(
            config.get(key) != panel.get(key) for key in ("venue", "benchmark", "clock")
        )
    ):
        raise ValueError(
            "ranking and feature reports must use the same snapshot, venue, benchmark, and clock"
        )
    folds = _object(data.get("folds"), "ranking folds")
    entries = []
    for name in ("validation", "test"):
        fold = _object(folds.get(name), "ranking fold")
        dates = fold.get("evaluation_dates")
        if not isinstance(dates, list):
            raise ValueError("ranking evaluation dates must be an array")
        entries.extend((fold, _object(row, "ranking date")) for row in dates)
    matches = [
        (fold, row)
        for fold, row in entries
        if _time(row.get("decision_at")) == risk.decision_at
    ]
    if len(matches) != 1 or matches[0][1].get("session") != panel.get("session_date"):
        raise ValueError("expected one matching ranking date and session")
    fold, row = matches[0]
    models = _object(row.get("models"), "ranking models")
    model = _object(models.get(model_name), "selected ranking model")
    values = model.get("return_forecasts")
    if not isinstance(values, dict):
        raise ValueError(
            "selected model must provide return forecasts; ranking scores are ineligible"
        )
    if not set(risk.instruments) <= values.keys():
        raise ValueError("ranking forecasts do not cover the allocation universe")
    return ExpectedReturns(
        {name: values[name] for name in risk.instruments},
        _time(row.get("fit_cutoff", fold.get("fit_cutoff"))),
        config.get("horizon"),
        f"ranking:{model_name}",
    )


def main() -> int:
    """Read dated risk and forecasts, then emit verified allocation candidates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_report", type=Path)
    parser.add_argument("specification", type=Path)
    parser.add_argument("--ranking-report", type=Path)
    args = parser.parse_args()
    try:
        feature_bytes = args.feature_report.read_bytes()
        spec_bytes = args.specification.read_bytes()
        features = _object(json.loads(feature_bytes), "feature report")
        if features.get("schema_version") != 1:
            raise ValueError("unsupported feature report schema")
        spec = _object(json.loads(spec_bytes), "allocation specification")
        unknown = spec.keys() - {
            "decision_at",
            "instruments",
            "methods",
            "settings",
            "previous_weights",
            "expected_returns",
            "forecast_model",
        }
        if unknown:
            raise ValueError(
                f"unexpected specification fields: {', '.join(sorted(unknown))}"
            )
        decision = _time(spec.get("decision_at"))
        assets = spec.get("instruments")
        if not isinstance(assets, list) or not all(
            isinstance(name, str) for name in assets
        ):
            raise ValueError("instruments must be an array of asset IDs")
        panel = _date_record(features.get("panels"), decision, "feature panel")
        if (
            not isinstance(panel.get("snapshot_sha256"), str)
            or not panel["snapshot_sha256"]
        ):
            raise ValueError("feature panel requires snapshot provenance")
        risk = _risk_input(panel, decision, tuple(assets))
        settings = _object(spec.get("settings", {}), "allocation settings")
        if settings.keys() - {
            "max_weight",
            "max_turnover",
            "shrinkage",
            "risk_aversion",
        }:
            raise ValueError("unexpected allocation settings")
        config = AllocationConfig(**settings)
        previous = (
            _object(spec["previous_weights"], "previous weights")
            if "previous_weights" in spec
            else None
        )

        forecast = None
        ranking_bytes = None
        if args.ranking_report is not None:
            if "expected_returns" in spec or not isinstance(
                spec.get("forecast_model"), str
            ):
                raise ValueError(
                    "provide forecast_model with the ranking report, or use explicit expected returns"
                )
            ranking_bytes = args.ranking_report.read_bytes()
            forecast = _ranking_forecast(
                _object(json.loads(ranking_bytes), "ranking report"),
                panel,
                risk,
                spec["forecast_model"],
            )
        elif "forecast_model" in spec:
            raise ValueError("forecast_model requires --ranking-report")
        elif "expected_returns" in spec:
            forecast = _manual_forecast(spec["expected_returns"])

        methods = spec.get("methods", list(METHODS if forecast else METHODS[:2]))
        if (
            not isinstance(methods, list)
            or not methods
            or any(method not in METHODS for method in methods)
            or len(set(methods)) != len(methods)
        ):
            raise ValueError(
                "methods must be a nonempty list of unique allocation methods"
            )
        results = [
            allocate(
                risk,
                method,
                config=config,
                expected_returns=forecast,
                previous_weights=previous,
            )
            for method in methods
        ]
        report = {
            "schema_version": 1,
            "decision_at": decision.astimezone(UTC).isoformat(),
            "session_date": panel.get("session_date"),
            "venue": panel.get("venue"),
            "currency": panel.get("currency"),
            "benchmark": panel.get("benchmark"),
            "clock": panel.get("clock"),
            "snapshot_sha256": panel.get("snapshot_sha256"),
            "feature_report_sha256": hashlib.sha256(feature_bytes).hexdigest(),
            "specification_sha256": hashlib.sha256(spec_bytes).hexdigest(),
            "ranking_report_sha256": hashlib.sha256(ranking_bytes).hexdigest()
            if ranking_bytes
            else None,
            "instruments": assets,
            "covariance_horizon_sessions": risk.horizon_sessions,
            "covariance_return_count": panel["risk"]["return_count"],
            "settings": asdict(config),
            "previous_weights": previous,
            "forecast_source": forecast.source if forecast else None,
            "forecast_horizon_sessions": forecast.horizon_sessions
            if forecast
            else None,
            "forecast_as_of": forecast.as_of.astimezone(UTC).isoformat()
            if forecast
            else None,
            "solver": SOLVER,
            "solver_options": SOLVER_OPTIONS,
            "dependencies": {
                name: version(name) for name in ("cvxpy", "clarabel", "numpy")
            },
            "feasibility_tolerance": FEASIBILITY_TOL,
            "covariance_relative_tolerance": COVARIANCE_TOL,
            "allocations": [asdict(result) for result in results],
        }
        content = json.dumps(report, sort_keys=True, allow_nan=False)
    except (ValueError, OSError) as error:
        print(json.dumps({"event": "allocation", "error": str(error)}), file=sys.stderr)
        return 1
    print(content)
    return 0 if all(result.status == "feasible" for result in results) else 2
