"""Replay dated signals with next-close fills and self-financing accounting."""

from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from math import fsum, isfinite

from quantrank_ai.data.csv_bars import Bar
from quantrank_ai.data.snapshot import Snapshot
from quantrank_ai.features.panel import Clock, FeatureConfig, compute_panel
from quantrank_ai.portfolio.allocation import (
    FEASIBILITY_TOL,
    METHODS,
    AllocationConfig,
    ExpectedReturns,
    Method,
    RiskInput,
    allocate,
)

from .metrics import performance


@dataclass(frozen=True, slots=True)
class Signal:
    """Forecasts or order scores produced by a fit available at the decision."""

    session: date
    at: datetime
    fit_cutoff: datetime
    scores: dict[str, float]
    forecasts: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Simulation conventions and scheduled portfolio construction settings."""

    venue: str
    benchmark: str
    calendar: tuple[date, ...]
    start: date
    end: date
    method: Method = "equal_weight"
    top_k: int = 3
    rebalance_every: int = 1
    initial_cash: float = 100_000.0
    fee_bps: float = 0.0
    slippage_bps: float = 0.0
    periods_per_year: int = 252
    annual_risk_free: float = 0.0
    risk_window: int = 20
    clock: Clock = "source"
    allocation: AllocationConfig = AllocationConfig()
    cap_initial_entry: bool = False

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.calendar))) != self.calendar or not (
            self.start in self.calendar
            and self.end in self.calendar
            and self.start < self.end
        ):
            raise ValueError("calendar must be ordered and contain start and end")
        if type(self.cap_initial_entry) is not bool:
            raise ValueError("cap_initial_entry must be a boolean")
        if self.method not in METHODS or self.clock not in ("source", "ingested"):
            raise ValueError("unsupported allocation method or clock")
        for name in ("top_k", "rebalance_every", "periods_per_year", "risk_window"):
            value = getattr(self, name)
            if type(value) is not int or value < (2 if name == "risk_window" else 1):
                raise ValueError(f"invalid {name}")
        for name in ("initial_cash", "fee_bps", "slippage_bps", "annual_risk_free"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"invalid {name}")
        if self.initial_cash <= 0 or self.annual_risk_free <= -1:
            raise ValueError(
                "initial cash must be positive and risk-free return must exceed -1"
            )
        if (
            min(self.fee_bps, self.slippage_bps) < 0
            or self.fee_bps + self.slippage_bps >= 10_000
        ):
            raise ValueError("combined costs must be in [0, 10000) basis points")


def _tape(snapshot: Snapshot, venue: str) -> dict[tuple[date, str], Bar]:
    tape: dict[tuple[date, str], Bar] = {}
    for revision in snapshot.revisions:
        bar = revision.bar
        if bar.venue != venue:
            continue
        key = bar.session_date, bar.instrument_id
        if key not in tape or tape[key].available_at > bar.available_at:
            tape[key] = bar
    return tape


def _trade(
    holdings: dict[str, float],
    cash: float,
    target: dict[str, float],
    prices: dict[str, float],
    fee_rate: float,
    slippage_rate: float,
) -> tuple[dict[str, float], dict[str, float], float, list[dict]]:
    """Solve for investable post-cost NAV before creating fully invested positions."""
    names = sorted(holdings.keys() | target.keys())
    old = {name: holdings.get(name, 0.0) * prices[name] for name in names}
    nav = cash + fsum(old.values())
    cost_rate = fee_rate + slippage_rate

    def traded(value: float) -> float:
        return fsum(abs(target.get(name, 0.0) * value - old[name]) for name in names)

    low, high = (0.0, nav) if cost_rate else (nav, nav)
    for _ in range(55):
        mid = (low + high) / 2
        if mid + cost_rate * traded(mid) > nav:
            high = mid
        else:
            low = mid
    invested = (low + high) / 2
    new = {
        name: weight * invested / prices[name]
        for name, weight in target.items()
        if weight > 0
    }
    fills = []
    for name in names:
        notional = target.get(name, 0.0) * invested - old[name]
        if notional != 0:
            fills.append(
                {
                    "instrument": name,
                    "price": prices[name],
                    "shares": notional / prices[name],
                    "signed_notional": notional,
                    "fee": abs(notional) * fee_rate,
                    "slippage": abs(notional) * slippage_rate,
                }
            )
    costs = traded(invested) * cost_rate
    remainder = max(0.0, nav - costs - invested)
    actual = {name: old[name] / nav for name in names}
    turnover = (
        fsum(abs(target.get(name, 0.0) - weight) for name, weight in actual.items())
        + cash / nav
    ) / 2
    summary = {
        "pre_trade_nav": nav,
        "post_trade_nav": invested + remainder,
        "target_turnover": turnover,
        "half_traded_notional_fraction": traded(invested) / (2 * nav),
        "traded_notional": traded(invested),
        "fees": traded(invested) * fee_rate,
        "slippage": traded(invested) * slippage_rate,
    }
    return new, summary, remainder, fills


def _target(
    snapshot: Snapshot,
    cfg: BacktestConfig,
    signal: Signal,
    holdings: dict[str, float],
    cash: float,
    currency: str,
) -> dict[str, float] | None:
    names = tuple(
        sorted(signal.scores, key=lambda name: (-signal.scores[name], name))[
            : cfg.top_k
        ]
    )
    if len(names) < cfg.top_k:
        return None
    # Decision-time holdings are marked with their latest visible revision for this session.
    visible: dict[str, Bar] = {}
    for revision in snapshot.revisions:
        bar = revision.bar
        if (
            bar.venue == cfg.venue
            and bar.session_date == signal.session
            and bar.instrument_id in holdings
            and bar.available_at <= signal.at
            and (cfg.clock == "source" or revision.ingested_at <= signal.at)
            and (
                bar.instrument_id not in visible
                or visible[bar.instrument_id].available_at < bar.available_at
            )
        ):
            visible[bar.instrument_id] = bar
    if set(visible) != holdings.keys() or any(
        bar.currency != currency for bar in visible.values()
    ):
        return None
    values = {
        name: shares * float(visible[name].close) for name, shares in holdings.items()
    }
    nav = cash + fsum(values.values())
    previous = {name: value / nav for name, value in values.items()}
    panel = compute_panel(
        snapshot,
        decision_at=signal.at,
        session_date=signal.session,
        venue=cfg.venue,
        benchmark=cfg.benchmark,
        instruments=names,
        clock=cfg.clock,
        config=FeatureConfig(cfg.risk_window, (1,)),
        session_calendar=cfg.calendar,
    )
    if set(panel.risk.instruments) != set(names):
        return None
    order = panel.risk.instruments
    risk = RiskInput(tuple(order), tuple(map(tuple, panel.risk.covariance)), signal.at)
    returns = None
    if cfg.method == "mean_variance":
        if signal.forecasts is None or not set(names) <= signal.forecasts.keys():
            return None
        returns = ExpectedReturns(
            {name: signal.forecasts[name] for name in names},
            signal.fit_cutoff,
            1,
            "ranking forecast",
        )
    constraints = (
        cfg.allocation
        if holdings or cfg.cap_initial_entry
        else replace(cfg.allocation, max_turnover=None)
    )
    result = allocate(
        risk,
        cfg.method,
        config=constraints,
        previous_weights=previous,
        expected_returns=returns,
    )
    return result.weights


def run_backtest(
    snapshot: Snapshot, cfg: BacktestConfig, signals: tuple[Signal, ...]
) -> dict:
    """Mark daily NAV, apply scheduled signals, and compare with a matched benchmark."""
    if len({signal.session for signal in signals}) != len(signals):
        raise ValueError("at most one signal per session is supported")
    for signal in signals:
        if (
            signal.session not in cfg.calendar
            or signal.at.utcoffset() is None
            or signal.fit_cutoff.utcoffset() is None
            or signal.fit_cutoff > signal.at
            or signal.at > snapshot.available_through
            or (cfg.clock == "ingested" and signal.at > snapshot.ingested_through)
            or any(not isfinite(value) for value in signal.scores.values())
        ):
            raise ValueError("invalid or unavailable signal")
    by_session = {signal.session: signal for signal in signals}
    sessions = [day for day in cfg.calendar if cfg.start <= day <= cfg.end]
    tape = _tape(snapshot, cfg.venue)
    market = [tape.get((day, cfg.benchmark)) for day in sessions]
    if any(bar is None for bar in market):
        raise ValueError("benchmark bar is missing in the replay window")
    bars = [bar for bar in market if bar is not None]
    currency = bars[0].currency
    if any(bar.currency != currency for bar in bars) or any(
        first.event_at >= second.event_at
        for first, second in zip(bars, bars[1:], strict=False)
    ):
        raise ValueError(
            "benchmark must have consistent currency and increasing close times"
        )

    fee, slip = cfg.fee_bps / 10_000, cfg.slippage_bps / 10_000
    holdings: dict[str, float] = {}
    cash = cfg.initial_cash
    benchmark_cash, benchmark_shares = cash, 0.0
    previous_nav = previous_benchmark = cash
    pending = None
    days, orders = [], []
    benchmark_entry = {}
    for index, bar in enumerate(bars):
        day = bar.session_date
        prices = {}
        requested = holdings.keys() | (pending[1].keys() if pending else set())
        for name in requested:
            mark = tape.get((day, name))
            if (
                mark is not None
                and mark.event_at == bar.event_at
                and mark.currency == currency
            ):
                prices[name] = float(mark.close)
            elif name in holdings:
                raise ValueError(f"cannot mark held asset {name} on {day}")
        execution = None
        # The benchmark enters at the first scheduled execution, even when a strategy skips.
        if index == 1:
            notional = benchmark_cash / (1 + fee + slip)
            benchmark_shares = notional / float(bar.close)
            benchmark_entry = {
                "session": day.isoformat(),
                "price": float(bar.close),
                "shares": benchmark_shares,
                "fee": notional * fee,
                "slippage": notional * slip,
            }
            benchmark_cash = 0.0
        if pending:
            signal, target = pending
            if not target.keys() <= prices.keys() or bar.event_at <= signal.at:
                execution = {
                    "status": "skipped_execution",
                    "reason": "missing or nonfuture execution price",
                }
            else:
                new, accounting, remainder, fills = _trade(
                    holdings, cash, target, prices, fee, slip
                )
                cap = (
                    cfg.allocation.max_turnover
                    if holdings or cfg.cap_initial_entry
                    else None
                )
                if (
                    cap is not None
                    and accounting["target_turnover"] > cap + FEASIBILITY_TOL
                ):
                    execution = {
                        "status": "skipped_execution",
                        "reason": "execution-time turnover limit",
                        "target_turnover": accounting["target_turnover"],
                    }
                else:
                    holdings, cash = new, remainder
                    execution = {"status": "filled", **accounting, "fills": fills}
            orders.append(
                {
                    "decision_at": signal.at.isoformat(),
                    "execution_session": day.isoformat(),
                    "target": target,
                    **execution,
                }
            )
            pending = None
        nav = cash + fsum(shares * prices[name] for name, shares in holdings.items())
        benchmark_nav = benchmark_cash + benchmark_shares * float(bar.close)
        if not (
            isfinite(nav) and nav > 0 and isfinite(benchmark_nav) and benchmark_nav > 0
        ):
            raise ValueError("nonpositive or nonfinite NAV")
        days.append(
            {
                "session": day.isoformat(),
                "nav": nav,
                "cash": cash,
                "shares": dict(holdings),
                "return": nav / previous_nav - 1,
                "benchmark_nav": benchmark_nav,
                "benchmark_return": benchmark_nav / previous_benchmark - 1,
            }
        )
        previous_nav, previous_benchmark = nav, benchmark_nav

        if index % cfg.rebalance_every == 0 and index + 1 < len(bars):
            signal = by_session.get(day)
            if signal is None:
                orders.append(
                    {
                        "decision_session": day.isoformat(),
                        "status": "skipped_signal",
                        "reason": "missing scheduled held-out signal",
                    }
                )
                continue
            if not bar.event_at <= signal.at < bars[index + 1].event_at:
                raise ValueError(
                    "decision must follow its close and precede the next close"
                )
            target = _target(snapshot, cfg, signal, holdings, cash, currency)
            if target is None:
                orders.append(
                    {
                        "decision_at": signal.at.isoformat(),
                        "status": "skipped_target",
                        "reason": "incomplete inputs or infeasible allocation",
                    }
                )
            else:
                pending = (signal, target)

    # The first session is the starting mark and has no return interval.
    returns = [day["return"] for day in days[1:]]
    benchmarks = [day["benchmark_return"] for day in days[1:]]
    filled = [order for order in orders if order["status"] == "filled"]
    turnover = [order["target_turnover"] for order in filled]
    return {
        "schema_version": 1,
        "snapshot_sha256": snapshot.sha256,
        "source": snapshot.source,
        "currency": currency,
        "settings": asdict(cfg),
        "days": days,
        "orders": orders,
        "strategy_metrics": performance(
            returns, benchmarks, cfg.periods_per_year, cfg.annual_risk_free
        ),
        "benchmark_metrics": performance(
            benchmarks, benchmarks, cfg.periods_per_year, cfg.annual_risk_free
        ),
        "benchmark_entry": benchmark_entry,
        "execution_summary": {
            "filled_rebalances": len(filled),
            "skipped_rebalances": len(orders) - len(filled),
            "total_turnover": fsum(turnover),
            "mean_turnover": fsum(turnover) / len(turnover) if turnover else None,
            "fees": fsum(item["fees"] for item in filled),
            "slippage": fsum(item["slippage"] for item in filled),
            "traded_notional": fsum(item["traded_notional"] for item in filled),
        },
    }
