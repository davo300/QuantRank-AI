"""Replay an out-of-sample ranking report on its original market snapshot."""

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

from quantrank_ai.data.snapshot import read_snapshot

from .engine import run_backtest
from .replay import _record, replay_inputs


def main() -> int:
    """Run the historical replay and write a reproducible JSON artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("ranking_report", type=Path)
    parser.add_argument("specification", type=Path)
    args = parser.parse_args()
    try:
        snapshot = read_snapshot(args.snapshot)
        ranking_bytes, spec_bytes = (
            args.ranking_report.read_bytes(),
            args.specification.read_bytes(),
        )
        report = _record(json.loads(ranking_bytes), "ranking report")
        if (
            report["snapshot"]["sha256"] != snapshot.sha256
            or report["snapshot"]["source"] != snapshot.source
        ):
            raise ValueError("ranking report and market snapshot must match")
        settings, signals, model = replay_inputs(
            report, _record(json.loads(spec_bytes), "settings")
        )
        result = run_backtest(snapshot, settings, signals)
        result.update(
            model=model,
            ranking_report_sha256=hashlib.sha256(ranking_bytes).hexdigest(),
            specification_sha256=hashlib.sha256(spec_bytes).hexdigest(),
        )
        encoded = json.dumps(
            result, sort_keys=True, allow_nan=False, default=date.isoformat
        )
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        ArithmeticError,
    ) as error:
        print(json.dumps({"event": "backtest", "error": str(error)}), file=sys.stderr)
        return 1
    print(encoded)
    return 0
