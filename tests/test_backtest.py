"""Validate executable accounting and timestamp-safe backtest inputs."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from math import sqrt

import pytest

from quantrank_ai.backtest.engine import BacktestConfig, Signal, run_backtest
from quantrank_ai.backtest.metrics import performance
from quantrank_ai.data.csv_bars import Bar
from quantrank_ai.data.snapshot import Revision, Snapshot
from quantrank_ai.portfolio.allocation import AllocationConfig


def _fixture() -> tuple[Snapshot, BacktestConfig, tuple[Signal, ...]]:
    sessions = tuple(date(2024, 1, 8 + i) for i in range(6))
    revisions = []
    for name, prices in {
        "MARKET": [100] * 6,
        "A": [100, 100, 100, 110, 121, 121],
        "B": [100] * 6,
    }.items():
        for day, value in zip(sessions, prices, strict=True):
            close = datetime.combine(day, datetime.min.time(), UTC) + timedelta(
                hours=21
            )
            ready = close + timedelta(minutes=5)
            price = Decimal(value)
            revisions.append(
                Revision(
                    Bar(
                        name,
                        "XNYS",
                        "USD",
                        day,
                        close,
                        ready,
                        price,
                        price,
                        price,
                        price,
                        1000,
                    ),
                    ready,
                )
            )
    cutoff = datetime(2024, 1, 20, tzinfo=UTC)
    config = BacktestConfig(
        "XNYS",
        "MARKET",
        sessions,
        sessions[2],
        sessions[5],
        top_k=1,
        initial_cash=1000,
        fee_bps=100,
        slippage_bps=200,
        risk_window=2,
    )
    signals = []
    for day, name in [(sessions[2], "A"), (sessions[3], "B")]:
        decision = datetime.combine(day, datetime.min.time(), UTC) + timedelta(hours=22)
        signals.append(Signal(day, decision, decision, {name: 1}))
    return (
        Snapshot("fixture", cutoff, cutoff, "demo", tuple(revisions)),
        config,
        tuple(signals),
    )


def test_next_close_drifts_and_self_finances_each_rebalance() -> None:
    snapshot, config, signals = _fixture()
    report = run_backtest(snapshot, config, signals)
    days, orders = report["days"], report["orders"]
    bought_a = 1000 / 1.03
    before_switch = bought_a * 1.1
    bought_b = before_switch * 0.97 / 1.03
    assert days[0]["nav"] == 1000
    assert days[0]["shares"] == {}
    assert days[1]["shares"]["A"] == pytest.approx(bought_a / 110)
    assert days[1]["benchmark_nav"] == pytest.approx(bought_a)
    assert orders[0]["fills"][0]["price"] == 110
    assert orders[0]["fees"] == pytest.approx(bought_a * 0.01)
    assert orders[0]["slippage"] == pytest.approx(bought_a * 0.02)
    assert orders[1]["pre_trade_nav"] == pytest.approx(before_switch)
    assert orders[1]["post_trade_nav"] == pytest.approx(bought_b)
    assert orders[1]["target_turnover"] == pytest.approx(1)
    assert days[2]["shares"] == pytest.approx({"B": bought_b / 100})
    assert days[3]["nav"] == pytest.approx(bought_b)
    assert days[3]["shares"] == days[2]["shares"]
    assert report["strategy_metrics"]["cumulative_return"] == pytest.approx(
        bought_b / 1000 - 1
    )
    assert report["execution_summary"]["total_turnover"] == pytest.approx(2)
    assert report["benchmark_entry"]["fee"] == pytest.approx(bought_a * 0.01)
    assert report["execution_summary"]["skipped_rebalances"] == 1


def test_turnover_cap_initial_cash_and_rebalance_schedule() -> None:
    snapshot, config, signals = _fixture()
    capped = replace(config, allocation=AllocationConfig(max_turnover=0.5))
    report = run_backtest(snapshot, capped, signals)
    assert [order["status"] for order in report["orders"]] == [
        "filled",
        "skipped_target",
        "skipped_signal",
    ]
    blocked = run_backtest(snapshot, replace(capped, cap_initial_entry=True), signals)
    assert blocked["execution_summary"]["filled_rebalances"] == 0
    sparse = run_backtest(snapshot, replace(config, rebalance_every=2), signals)
    assert sparse["execution_summary"]["filled_rebalances"] == 1
    assert sparse["days"][-1]["shares"]["A"] == sparse["days"][1]["shares"]["A"]


def test_missing_prices_never_lead_to_future_or_stale_fills() -> None:
    snapshot, config, signals = _fixture()
    fill_date = config.calendar[3]
    no_entry = replace(
        snapshot,
        revisions=tuple(
            row
            for row in snapshot.revisions
            if not (row.bar.instrument_id == "A" and row.bar.session_date == fill_date)
        ),
    )
    assert (
        run_backtest(no_entry, config, signals)["orders"][0]["status"]
        == "skipped_execution"
    )
    no_mark = replace(
        snapshot,
        revisions=tuple(
            row
            for row in snapshot.revisions
            if not (
                row.bar.instrument_id == "A"
                and row.bar.session_date == config.calendar[4]
            )
        ),
    )
    with pytest.raises(ValueError, match="cannot mark held asset A"):
        run_backtest(no_mark, config, signals)
    too_late = replace(signals[0], at=signals[0].at + timedelta(days=1))
    with pytest.raises(ValueError, match="precede the next close"):
        run_backtest(snapshot, config, (too_late,))


def test_metrics_use_compounded_returns_and_peak_to_trough_drawdown() -> None:
    metrics = performance([0.1, -0.2, 0.1], [0, 0, 0], 3, 0)
    assert metrics["cumulative_return"] == pytest.approx(-0.032)
    assert metrics["annualized_return"] == pytest.approx(-0.032)
    assert metrics["max_drawdown"] == pytest.approx(0.2)
    assert metrics["annualized_volatility"] == pytest.approx(0.3)
    assert metrics["sharpe"] == pytest.approx(0)
    assert metrics["sortino"] == pytest.approx(0 / sqrt(0.04 / 3))
    assert metrics["information_ratio"] == pytest.approx(0)
    flat = performance([0, 0], [0, 0], 252, 0)
    assert flat["sharpe"] is None
    assert flat["sortino"] is None
    assert flat["information_ratio"] is None


def test_execution_time_drift_can_block_a_decision_feasible_rebalance() -> None:
    snapshot, config, signals = _fixture()
    config = replace(config, top_k=2, allocation=AllocationConfig(max_turnover=0.1))
    signals = tuple(replace(signal, scores={"A": 1, "B": 0}) for signal in signals)
    revisions = []
    for revision in snapshot.revisions:
        bar = revision.bar
        if bar.instrument_id == "A" and bar.session_date == config.calendar[4]:
            price = Decimal(220)
            revision = replace(
                revision,
                bar=replace(bar, open=price, high=price, low=price, close=price),
            )
        revisions.append(revision)
    report = run_backtest(
        replace(snapshot, revisions=tuple(revisions)), config, signals
    )
    second = report["orders"][1]
    assert second["status"] == "skipped_execution"
    assert second["reason"] == "execution-time turnover limit"
    assert second["target_turnover"] == pytest.approx(1 / 6)
    assert report["days"][2]["shares"] == report["days"][1]["shares"]
