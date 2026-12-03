"""Shared ranking report adapter for historical replay."""

from datetime import date

from quantrank_ai.data.csv_bars import parse_timestamp
from quantrank_ai.portfolio.allocation import AllocationConfig

from .engine import BacktestConfig, Signal


def _record(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _session(value: str) -> date:
    result = date.fromisoformat(value)
    if value != result.isoformat():
        raise ValueError("session must use YYYY-MM-DD")
    return result


def replay_inputs(
    report: dict, settings: dict
) -> tuple[BacktestConfig, tuple[Signal, ...], str]:
    """Validate held-out signals and construct replay inputs."""
    if report.get("schema_version") != 1:
        raise ValueError("unsupported ranking report schema")
    config = _record(report["config"], "ranking config")
    model = settings["model"]
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a nonempty string")
    params = {
        key: value
        for key, value in settings.items()
        if key not in ("model", "start", "end", "allocation")
    }
    allowed = {
        "method",
        "top_k",
        "rebalance_every",
        "initial_cash",
        "fee_bps",
        "slippage_bps",
        "periods_per_year",
        "annual_risk_free",
        "risk_window",
        "cap_initial_entry",
    }
    if params.keys() - allowed:
        raise ValueError("unexpected backtest settings")
    allocation = AllocationConfig(
        **_record(settings.get("allocation", {}), "allocation settings")
    )
    simulation = BacktestConfig(
        venue=config["venue"],
        benchmark=config["benchmark"],
        calendar=tuple(_session(item) for item in config["sessions"]),
        start=_session(settings["start"]),
        end=_session(settings["end"]),
        clock=config["clock"],
        allocation=allocation,
        **params,
    )
    if simulation.method == "mean_variance" and config["horizon"] != 1:
        raise ValueError("mean-variance replay requires a one-session forecast")
    test = _record(report["folds"]["test"], "test fold")
    boundary = parse_timestamp(config["test_from"])
    fits = test.get("fits", [test])
    if not isinstance(fits, list) or not fits:
        raise ValueError("ranking report requires fit metadata")
    fit_times = set()
    for item in fits:
        fit = parse_timestamp(item["fit_cutoff"])
        latest = item["latest_training_label_available_at"]
        if latest is not None and parse_timestamp(latest) >= fit:
            raise ValueError("fit includes an outcome unavailable at its cutoff")
        fit_times.add(fit)
    rows = test["evaluation_dates"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("ranking report has no held-out evaluation dates")
    signals = []
    first, last = None, None
    for row in rows:
        session, at = _session(row["session"]), parse_timestamp(row["decision_at"])
        fit = parse_timestamp(row.get("fit_cutoff", test["fit_cutoff"]))
        if at < boundary or fit > at or fit not in fit_times:
            raise ValueError("invalid held-out fit or decision timestamp")
        first = min(first, session) if first is not None else session
        last = max(last, session) if last is not None else session
        if simulation.start <= session <= simulation.end:
            output = _record(row["models"][model], "ranking model output")
            scores = _record(output["scores"], "ranking scores")
            forecasts = output["return_forecasts"]
            if forecasts is not None:
                forecasts = _record(forecasts, "return forecasts")
            if simulation.method == "mean_variance" and forecasts is None:
                raise ValueError("mean-variance requires a model with return forecasts")
            signals.append(Signal(session, at, fit, scores, forecasts))
    if first is None or simulation.start < first or simulation.end > last:
        raise ValueError("replay window must lie within the held-out decision sessions")
    return simulation, tuple(signals), model
