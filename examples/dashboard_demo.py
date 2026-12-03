"""Stage reproducible synthetic dashboard artifacts without a database."""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from quantrank_ai.data.csv_bars import read_bars
from quantrank_ai.data.snapshot import read_snapshot, write_snapshot
from quantrank_ai.ranking.cli import decode_config, implementation_sha256, json_date
from quantrank_ai.ranking.experiment import run_experiment
from quantrank_ai.ranking.explain import ExplanationSpec


def main() -> None:
    """Create a matched, explicitly synthetic market snapshot and prediction report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    snapshots = args.output / "snapshots"
    rankings = args.output / "rankings"
    snapshots.mkdir(parents=True, exist_ok=True)
    rankings.mkdir(parents=True, exist_ok=True)
    snapshot_file = snapshots / "demo.json"
    ranking_file = rankings / "demo.json"
    if snapshot_file.exists() or ranking_file.exists():
        parser.error("demo artifacts already exist; choose another output directory")

    with TemporaryDirectory(dir=args.output) as work:
        root = Path(work)
        data = root / "fixture"
        generator = Path(__file__).with_name("ranking_demo.py")
        subprocess.run([sys.executable, str(generator), str(data)], check=True)
        bars = read_bars(data / "bars.csv")
        cutoff = max(bar.available_at for bar in bars) + timedelta(hours=1)
        rows = [{**asdict(bar), "ingested_at": bar.available_at} for bar in bars]
        temporary_snapshot = root / "snapshot.json"
        write_snapshot(rows, "synthetic-dashboard", cutoff, cutoff, temporary_snapshot)
        config_data = json.loads((data / "experiment.json").read_bytes())
        config_data["horizon"] = 1
        specification = json.dumps(config_data, sort_keys=True).encode()
        config, decisions = decode_config(config_data)
        report = run_experiment(
            read_snapshot(temporary_snapshot),
            decisions,
            config,
            explanation=ExplanationSpec("ridge", max_rows=100),
        )
        report["implementation_sha256"] = implementation_sha256()
        report["specification_sha256"] = hashlib.sha256(specification).hexdigest()
        temporary_ranking = root / "ranking.json"
        temporary_ranking.write_text(
            json.dumps(report, default=json_date, allow_nan=False)
        )
        snapshot_file.hardlink_to(temporary_snapshot)
        ranking_file.hardlink_to(temporary_ranking)
    print("Staged synthetic demo snapshot and ranking report.")


if __name__ == "__main__":
    main()
