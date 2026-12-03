"""Compute a single feature cross section from the revisions visible at a decision."""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from math import log
from statistics import correlation, covariance, fmean, pstdev, stdev, variance
from typing import Literal

from quantrank_ai.data.csv_bars import Bar
from quantrank_ai.data.snapshot import Snapshot

type Values = dict[str, float | None]
type Clock = Literal["source", "ingested"]


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Observed benchmark-session windows for trailing features."""

    rolling_window: int = 20
    momentum_windows: tuple[int, ...] = (5, 20, 60)

    def __post_init__(self) -> None:
        if type(self.rolling_window) is not int or self.rolling_window < 2:
            raise ValueError("rolling window must be an integer of at least two")
        if (
            not self.momentum_windows
            or any(
                type(window) is not int or window < 1
                for window in self.momentum_windows
            )
            or len(set(self.momentum_windows)) != len(self.momentum_windows)
        ):
            raise ValueError("momentum windows must be distinct positive integers")


@dataclass(frozen=True, slots=True)
class AssetFeatures:
    """Raw values and same-decision z-scores for one eligible instrument."""

    instrument_id: str
    values: Values
    z_scores: Values


@dataclass(frozen=True, slots=True)
class FeatureSummary:
    """Cross-sectional coverage and distribution of one raw feature."""

    count: int
    missing: int
    mean: float | None
    std: float | None
    minimum: float | None
    maximum: float | None


@dataclass(frozen=True, slots=True)
class RiskEstimate:
    """Unannualized sample risk for assets with complete aligned returns."""

    instruments: list[str]
    return_count: int
    covariance: list[list[float]]
    correlation: list[list[float | None]]


@dataclass(frozen=True, slots=True)
class FeaturePanel:
    """A reproducible cross section with input provenance and exploratory diagnostics."""

    snapshot_sha256: str
    source: str
    venue: str
    currency: str
    benchmark: str
    decision_at: str
    session_date: str
    clock: Clock
    config: FeatureConfig
    assets: list[AssetFeatures]
    missing_session_bar: list[str]
    summary: dict[str, FeatureSummary]
    risk: RiskEstimate


def compute_panel(
    snapshot: Snapshot,
    *,
    decision_at: datetime,
    session_date: date,
    venue: str,
    benchmark: str,
    instruments: tuple[str, ...],
    clock: Clock = "source",
    config: FeatureConfig = FeatureConfig(),
    session_calendar: tuple[date, ...] | None = None,
) -> FeaturePanel:
    """Compute trailing features for an explicit, point-in-time eligible universe."""
    if decision_at.utcoffset() is None:
        raise ValueError("decision_at must include a UTC offset")
    if clock not in ("source", "ingested"):
        raise ValueError("clock must be source or ingested")
    if decision_at > snapshot.available_through or (
        clock == "ingested" and decision_at > snapshot.ingested_through
    ):
        raise ValueError("decision exceeds snapshot cutoff")
    if not re.fullmatch(r"[A-Z0-9]{4}", venue):
        raise ValueError("venue must be a four-character market identifier")
    if not instruments or len(set(instruments)) != len(instruments):
        raise ValueError("provide a nonempty universe with unique instrument IDs")
    for instrument in (*instruments, benchmark):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}", instrument):
            raise ValueError(f"invalid instrument ID: {instrument}")

    histories: dict[str, dict[date, Bar]] = {
        key: {} for key in (*instruments, benchmark)
    }
    for revision in snapshot.revisions:
        bar = revision.bar
        if (
            bar.venue != venue
            or bar.instrument_id not in histories
            or bar.session_date > session_date
            or bar.available_at > decision_at
            or (clock == "ingested" and revision.ingested_at > decision_at)
        ):
            continue
        history = histories[bar.instrument_id]
        previous = history.get(bar.session_date)
        if previous is None or previous.available_at < bar.available_at:
            history[bar.session_date] = bar

    benchmark_history = histories[benchmark]
    if session_date not in benchmark_history:
        raise ValueError("benchmark bar for the target session is unavailable")
    history_limit = max(config.rolling_window, *config.momentum_windows) + 1
    if session_calendar is None:
        sessions = sorted(benchmark_history)[-history_limit:]
    else:
        if (
            tuple(sorted(set(session_calendar))) != session_calendar
            or session_date not in session_calendar
        ):
            raise ValueError(
                "session calendar must be sorted, unique, and contain the target session"
            )
        sessions = [session for session in session_calendar if session <= session_date][
            -history_limit:
        ]
    aligned = {
        key: [history.get(session) for session in sessions]
        for key, history in histories.items()
    }
    currency = benchmark_history[session_date].currency
    if any(
        bar.currency != currency for bars in aligned.values() for bar in bars if bar
    ):
        raise ValueError("aligned bars must use a single currency")

    benchmark_returns = _rolling_returns(aligned[benchmark], config.rolling_window)
    raw = {}
    risk_returns = {}
    missing_session_bar = []
    for instrument in sorted(instruments):
        bars = aligned[instrument]
        returns = _rolling_returns(bars, config.rolling_window)
        raw[instrument] = _values(
            bars, aligned[benchmark], returns, benchmark_returns, config
        )
        if returns is not None:
            risk_returns[instrument] = returns
        if bars[-1] is None:
            missing_session_bar.append(instrument)

    assets, summary = _normalize(raw)
    return FeaturePanel(
        snapshot.sha256,
        snapshot.source,
        venue,
        currency,
        benchmark,
        decision_at.astimezone(UTC).isoformat(),
        session_date.isoformat(),
        clock,
        config,
        assets,
        missing_session_bar,
        summary,
        _risk(risk_returns),
    )


def _gross(closes: list[Bar | None], lag: int) -> Decimal | None:
    if len(closes) <= lag or any(bar is None for bar in closes[-lag - 1 :]):
        return None
    current, earlier = closes[-1], closes[-lag - 1]
    assert current is not None and earlier is not None
    return current.close / earlier.close


def _rolling_returns(bars: list[Bar | None], window: int) -> list[float] | None:
    trailing = bars[-window - 1 :]
    complete = [bar for bar in trailing if bar is not None]
    if len(complete) != window + 1:
        return None
    return [
        float((current.close - previous.close) / previous.close)
        for previous, current in zip(complete, complete[1:], strict=False)
    ]


def _values(
    bars: list[Bar | None],
    benchmark: list[Bar | None],
    returns: list[float] | None,
    market: list[float] | None,
    config: FeatureConfig,
) -> Values:
    gross = _gross(bars, 1)
    latest = bars[-1]
    values: Values = {
        "simple_return": float(gross - 1) if gross is not None else None,
        "log_return": log(gross) if gross is not None else None,
        "rolling_volatility": stdev(returns) if returns is not None else None,
        "volume": float(latest.volume) if latest else None,
        "close_times_volume": float(latest.close * latest.volume) if latest else None,
        "sma": None,
        "close_to_sma": None,
        "mean_volume": None,
        "volume_ratio": None,
        "mean_close_times_volume": None,
        "amihud_illiquidity": None,
        "market_beta": None,
    }
    for lag in sorted(config.momentum_windows):
        asset_gross, market_gross = _gross(bars, lag), _gross(benchmark, lag)
        values[f"momentum_{lag}"] = (
            float(asset_gross - 1) if asset_gross is not None else None
        )
        values[f"relative_strength_{lag}"] = (
            float(asset_gross / market_gross - 1)
            if asset_gross is not None and market_gross is not None
            else None
        )

    window = config.rolling_window
    trailing = [bar for bar in bars[-window:] if bar is not None]
    if len(trailing) == window:
        sma = fmean(float(bar.close) for bar in trailing)
        mean_volume = fmean(bar.volume for bar in trailing)
        turnover = [float(bar.close * bar.volume) for bar in trailing]
        values.update(
            sma=sma,
            close_to_sma=float(trailing[-1].close) / sma - 1,
            mean_volume=mean_volume,
            volume_ratio=trailing[-1].volume / mean_volume if mean_volume else None,
            mean_close_times_volume=fmean(turnover),
        )
        if returns is not None and all(turnover):
            values["amihud_illiquidity"] = fmean(
                abs(ret) / value for ret, value in zip(returns, turnover, strict=True)
            )
    if returns is not None and market is not None:
        market_variance = variance(market)
        if market_variance > 0:
            values["market_beta"] = covariance(returns, market) / market_variance
    return values


def _normalize(
    raw: dict[str, Values],
) -> tuple[list[AssetFeatures], dict[str, FeatureSummary]]:
    summaries = {}
    scores: dict[str, Values] = {key: {} for key in raw}
    for feature in next(iter(raw.values())):
        available = [row[feature] for row in raw.values() if row[feature] is not None]
        count = len(available)
        average = fmean(available) if available else None
        spread = pstdev(available) if available else None
        summaries[feature] = FeatureSummary(
            count,
            len(raw) - count,
            average,
            spread,
            min(available, default=None),
            max(available, default=None),
        )
        for key, row in raw.items():
            value = row[feature]
            score = None
            if value is not None and average is not None and count >= 2:
                score = (value - average) / spread if spread else 0.0
            scores[key][feature] = score
    return [
        AssetFeatures(key, values, scores[key]) for key, values in raw.items()
    ], summaries


def _risk(returns: dict[str, list[float]]) -> RiskEstimate:
    names = list(returns)
    series = list(returns.values())
    varying = [variance(values) > 0 for values in series]
    return RiskEstimate(
        names,
        len(series[0]) if series else 0,
        [[covariance(left, right) for right in series] for left in series],
        [
            [
                correlation(left, right) if varying[i] and varying[j] else None
                for j, right in enumerate(series)
            ]
            for i, left in enumerate(series)
        ],
    )
