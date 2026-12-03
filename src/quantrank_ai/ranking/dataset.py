"""Build ranking observations and separately timestamped forward outcomes."""

from dataclasses import dataclass
from datetime import date, datetime

from quantrank_ai.data.snapshot import Revision, Snapshot
from quantrank_ai.features.panel import Clock, FeatureConfig, compute_panel


@dataclass(frozen=True, slots=True)
class Decision:
    """A decision time and the instrument IDs eligible at that time."""

    at: datetime
    session: date
    instruments: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Outcome:
    """A fixed-horizon close-to-close return and its execution and availability times."""

    value: float
    entry_at: datetime
    exit_at: datetime
    ready_at: datetime


@dataclass(frozen=True, slots=True)
class Candidate:
    """Features known at decision time and an optional subsequently observed outcome."""

    instrument: str
    momentum: float
    features: tuple[float | None, ...]
    outcome: Outcome | None


@dataclass(frozen=True, slots=True)
class Query:
    """One entire decision-time universe of comparable candidates."""

    decision: Decision
    eligible_count: int
    entry_session: date | None
    exit_session: date | None
    candidates: tuple[Candidate, ...]


def _ready(revision: Revision, clock: Clock) -> datetime:
    if clock == "ingested":
        return max(revision.bar.available_at, revision.ingested_at)
    return revision.bar.available_at


def build_queries(
    snapshot: Snapshot,
    *,
    decisions: tuple[Decision, ...],
    sessions: tuple[date, ...],
    venue: str,
    benchmark: str,
    clock: Clock,
    config: FeatureConfig,
    momentum_window: int,
    horizon: int,
    feature_names: tuple[str, ...],
) -> list[Query]:
    """Use Phase 2 panels for features and first observable prices for labels."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("label horizon must be a positive integer")
    if (
        type(momentum_window) is not int
        or momentum_window not in config.momentum_windows
    ):
        raise ValueError("baseline window must be among the feature momentum windows")
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("feature names must be nonempty and unique")
    first: dict[tuple[str, date], Revision] = {}
    for revision in snapshot.revisions:
        bar = revision.bar
        if bar.venue != venue:
            continue
        key = bar.instrument_id, bar.session_date
        previous = first.get(key)
        if previous is None or (_ready(revision, clock), bar.available_at) < (
            _ready(previous, clock),
            previous.bar.available_at,
        ):
            first[key] = revision
    index = {session: i for i, session in enumerate(sessions)}

    queries = []
    for decision in decisions:
        panel = compute_panel(
            snapshot,
            decision_at=decision.at,
            session_date=decision.session,
            venue=venue,
            benchmark=benchmark,
            instruments=decision.instruments,
            clock=clock,
            config=config,
            session_calendar=sessions,
        )
        unknown = set(feature_names) - panel.summary.keys()
        if unknown:
            raise ValueError(f"unknown feature names: {', '.join(sorted(unknown))}")
        if decision.session not in index:
            raise ValueError(
                f"decision session {decision.session} is missing from the calendar"
            )
        entry_index = index[decision.session] + 1
        exit_index = entry_index + horizon
        entry = sessions[entry_index] if entry_index < len(sessions) else None
        exit_ = sessions[exit_index] if exit_index < len(sessions) else None
        market = [
            first.get((benchmark, session))
            for session in sessions[entry_index : exit_index + 1]
        ]
        complete_market = [item for item in market if item is not None]
        candidates = []
        for asset in panel.assets:
            momentum = asset.values[f"momentum_{momentum_window}"]
            if momentum is None:
                continue
            outcome = None
            if (
                entry is not None
                and exit_ is not None
                and len(complete_market) == horizon + 1
            ):
                outcome = _outcome(
                    decision.at,
                    panel.currency,
                    clock,
                    complete_market,
                    first.get((asset.instrument_id, entry)),
                    first.get((asset.instrument_id, exit_)),
                )
            candidates.append(
                Candidate(
                    asset.instrument_id,
                    momentum,
                    tuple(asset.values[name] for name in feature_names),
                    outcome,
                )
            )
        queries.append(
            Query(decision, len(panel.assets), entry, exit_, tuple(candidates))
        )
    return queries


def _outcome(
    decision_at: datetime,
    currency: str,
    clock: Clock,
    market: list[Revision],
    entry: Revision | None,
    exit_: Revision | None,
) -> Outcome | None:
    if entry is None or exit_ is None:
        return None
    start, end = entry.bar, exit_.bar
    market_times = [item.bar.event_at for item in market]
    if (
        not decision_at < start.event_at < end.event_at
        or market_times[0] <= decision_at
        or any(
            left >= right
            for left, right in zip(market_times, market_times[1:], strict=False)
        )
        or any(item.bar.currency != currency for item in (entry, exit_, *market))
    ):
        return None
    return Outcome(
        float((end.close - start.close) / start.close),
        start.event_at,
        end.event_at,
        max(_ready(item, clock) for item in (entry, exit_, *market)),
    )


def training_groups(
    queries: list[Query], cutoff: datetime
) -> list[tuple[Candidate, ...]]:
    """Form dated training groups using only labels that matured strictly before cutoff."""
    groups = []
    for query in queries:
        if query.decision.at >= cutoff:
            continue
        matured = tuple(
            asset
            for asset in query.candidates
            if asset.outcome is not None and asset.outcome.ready_at < cutoff
        )
        if matured:
            groups.append(matured)
    return groups
