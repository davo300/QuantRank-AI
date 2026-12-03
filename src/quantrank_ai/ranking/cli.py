"""Run a declared chronological ranking experiment on an OHLCV snapshot."""

import argparse
import hashlib
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from quantrank_ai.data.csv_bars import parse_timestamp
from quantrank_ai.data.snapshot import read_snapshot
from quantrank_ai.features.panel import FeatureConfig

from .dataset import Decision
from .experiment import ExperimentConfig, run_experiment
from .explain import ExplanationSpec


def _session(value: str) -> date:
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("sessions must use YYYY-MM-DD")
    return result


def decode_config(data: object) -> tuple[ExperimentConfig, tuple[Decision, ...]]:
    if not isinstance(data, dict):
        raise ValueError("experiment specification must be a JSON object")
    required = {
        "venue",
        "benchmark",
        "sessions",
        "decisions",
        "validation_from",
        "test_from",
        "rolling_window",
        "momentum_windows",
        "feature_names",
        "momentum_window",
        "horizon",
        "top_k",
    }
    if not required <= data.keys() or data.keys() - required - {
        "clock",
        "seed",
        "boosted_tree",
        "refit_every",
    }:
        raise ValueError("unexpected or missing experiment fields")
    for key in ("venue", "benchmark", "validation_from", "test_from"):
        if not isinstance(data[key], str):
            raise ValueError(f"{key} must be a string")
    for key in ("sessions", "feature_names", "momentum_windows", "decisions"):
        if not isinstance(data[key], list):
            raise ValueError(f"{key} must be an array")
    if not all(
        isinstance(item, str) for item in data["sessions"] + data["feature_names"]
    ):
        raise ValueError("calendar sessions and feature names must be strings")

    clock = data.get("clock", "source")
    if clock not in ("source", "ingested"):
        raise ValueError("clock must be source or ingested")
    config = ExperimentConfig(
        venue=data["venue"],
        benchmark=data["benchmark"],
        sessions=tuple(map(_session, data["sessions"])),
        validation_from=parse_timestamp(data["validation_from"]),
        test_from=parse_timestamp(data["test_from"]),
        features=FeatureConfig(data["rolling_window"], tuple(data["momentum_windows"])),
        feature_names=tuple(data["feature_names"]),
        momentum_window=data["momentum_window"],
        horizon=data["horizon"],
        top_k=data["top_k"],
        seed=data.get("seed", 42),
        clock=clock,
        boosted_tree=data.get("boosted_tree", "histogram"),
        refit_every=data.get("refit_every"),
    )
    decisions = []
    for row in data["decisions"]:
        if (
            not isinstance(row, dict)
            or set(row) != {"at", "session", "instruments"}
            or not isinstance(row["at"], str)
            or not isinstance(row["session"], str)
            or not isinstance(row["instruments"], list)
            or not all(isinstance(item, str) for item in row["instruments"])
        ):
            raise ValueError(
                "each decision needs timestamp, session, and instrument IDs"
            )
        decisions.append(
            Decision(
                parse_timestamp(row["at"]),
                _session(row["session"]),
                tuple(row["instruments"]),
            )
        )
    return config, tuple(decisions)


def json_date(value: object) -> str:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def implementation_sha256(*extra: Path) -> str:
    root = Path(__file__).resolve().parents[1]
    paths = sorted(
        (
            *root.joinpath("ranking").glob("*.py"),
            *extra,
            root / "features/panel.py",
            root / "data/csv_bars.py",
            root / "data/snapshot.py",
        )
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def add_explanation_options(parser: argparse.ArgumentParser) -> None:
    """Add shared optional controls for ranking explanations."""
    parser.add_argument(
        "--explain", metavar="MODEL", help="compute SHAP for one learned model"
    )
    parser.add_argument(
        "--explain-fold", choices=("validation", "test"), default="test"
    )
    parser.add_argument("--explain-max-rows", type=int, default=30)


def explanation_option(args: argparse.Namespace) -> ExplanationSpec | None:
    """Construct optional explanation settings from CLI input."""
    if args.explain is None:
        return None
    return ExplanationSpec(args.explain, args.explain_fold, args.explain_max_rows)


def main() -> int:
    """Write the full comparison report to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("specification", type=Path)
    add_explanation_options(parser)
    args = parser.parse_args()
    try:
        specification = args.specification.read_bytes()
        config, decisions = decode_config(json.loads(specification))
        report = run_experiment(
            read_snapshot(args.snapshot),
            decisions,
            config,
            explanation=explanation_option(args),
        )
        report["specification_sha256"] = hashlib.sha256(specification).hexdigest()
        report["implementation_sha256"] = implementation_sha256()
        encoded = json.dumps(report, default=json_date, allow_nan=False, sort_keys=True)
    except (ValueError, OSError) as error:
        print(json.dumps({"event": "ranking", "error": str(error)}), file=sys.stderr)
        return 1
    print(encoded)
    return 0
