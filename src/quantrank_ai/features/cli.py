"""Generate point-in-time feature panels and exploratory summaries from a snapshot."""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path

from quantrank_ai.data.csv_bars import parse_timestamp
from quantrank_ai.data.snapshot import read_snapshot

from .panel import FeatureConfig, compute_panel


def _parse_decision(value: str) -> tuple[date, datetime]:
    session, _, timestamp = value.partition("=")
    try:
        day = date.fromisoformat(session)
        if session != day.isoformat():
            raise ValueError("invalid session")
        return day, parse_timestamp(timestamp)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected YYYY-MM-DD=ISO_TIMESTAMP_WITH_OFFSET"
        ) from error


def main() -> int:
    """Emit a JSON feature report for one or more requested decisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--decision", action="append", type=_parse_decision, required=True
    )
    parser.add_argument("--venue", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--instrument", action="append", required=True)
    parser.add_argument("--clock", choices=("source", "ingested"), default="source")
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--momentum-window", type=int, action="append")
    args = parser.parse_args()
    try:
        if len(set(args.decision)) != len(args.decision):
            raise ValueError("decision entries must be unique")
        config = FeatureConfig(
            args.rolling_window,
            tuple(args.momentum_window) if args.momentum_window else (5, 20, 60),
        )
        snapshot = read_snapshot(args.snapshot)
        panels = [
            compute_panel(
                snapshot,
                decision_at=timestamp,
                session_date=session,
                venue=args.venue,
                benchmark=args.benchmark,
                instruments=tuple(args.instrument),
                clock=args.clock,
                config=config,
            )
            for session, timestamp in sorted(
                args.decision, key=lambda item: (item[1], item[0])
            )
        ]
        report = json.dumps(
            {"schema_version": 1, "panels": [asdict(panel) for panel in panels]},
            allow_nan=False,
            sort_keys=True,
        )
    except (ValueError, OSError) as error:
        print(json.dumps({"event": "features", "error": str(error)}), file=sys.stderr)
        return 1
    print(report)
    return 0
