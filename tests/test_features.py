"""Check point-in-time features against a hand-calculated synthetic fixture."""

import json
import sys
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from math import sqrt
from pathlib import Path

import pytest

from quantrank_ai.data.csv_bars import parse_timestamp, read_bars
from quantrank_ai.data.snapshot import Revision, export_snapshot, read_snapshot
from quantrank_ai.features.cli import main
from quantrank_ai.features.panel import FeatureConfig, FeaturePanel, compute_panel

FIXTURE = Path(__file__).parent / "fixtures" / "feature_bars.csv"
EARLY = parse_timestamp("2024-01-04T22:00:00Z")
LATE = parse_timestamp("2024-01-05T22:00:00Z")
INGESTED = parse_timestamp("2024-01-06T12:00:00Z")
CONFIG = FeatureConfig(2, (1, 2))


@pytest.fixture
def snapshot_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the real exporter with normalized fixture rows in place of a database."""
    bars = read_bars(FIXTURE)
    rows = [
        {
            "instrument_id": bar.instrument_id,
            "venue": bar.venue,
            "currency": bar.currency,
            "session_date": bar.session_date,
            "event_at": bar.event_at,
            "available_at": bar.available_at,
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "volume": bar.volume,
            "ingested_at": INGESTED,
        }
        for bar in bars
    ]
    monkeypatch.setattr("quantrank_ai.data.snapshot.snapshot_rows", lambda *_: rows)
    path = tmp_path / "fixture.json"
    export_snapshot("unused", "fixture", LATE, INGESTED, path)
    return path


def _panel(path: Path) -> FeaturePanel:
    return compute_panel(
        read_snapshot(path),
        decision_at=EARLY,
        session_date=EARLY.date(),
        venue="XNYS",
        benchmark="MARKET",
        instruments=("GAP", "BETA", "ALPHA", "ABSENT"),
        config=CONFIG,
    )


def test_feature_values_and_coverage_match_hand_calculations(
    snapshot_file: Path,
) -> None:
    panel = _panel(snapshot_file)
    assets = {asset.instrument_id: asset for asset in panel.assets}
    alpha = assets["ALPHA"].values
    assert alpha == pytest.approx(
        {
            "simple_return": 0,
            "log_return": 0,
            "rolling_volatility": sqrt(0.02),
            "volume": 300,
            "close_times_volume": 36_000,
            "sma": 120,
            "close_to_sma": 0,
            "mean_volume": 200,
            "volume_ratio": 1.5,
            "mean_close_times_volume": 24_000,
            "amihud_illiquidity": 0.2 / 12_000 / 2,
            "market_beta": 2,
            "momentum_1": 0,
            "momentum_2": 0.2,
            "relative_strength_1": 0,
            "relative_strength_2": 1.2 / 1.1 - 1,
        }
    )
    assert assets["BETA"].values["market_beta"] == pytest.approx(-1)
    assert assets["GAP"].values["simple_return"] is None
    assert assets["GAP"].values["momentum_2"] is None
    assert assets["GAP"].values["close_times_volume"] == 0
    assert assets["ABSENT"].values["volume"] is None
    assert panel.missing_session_bar == ["ABSENT"]
    assert panel.summary["momentum_2"].count == 2
    assert panel.summary["momentum_2"].missing == 2
    assert panel.summary["momentum_2"].mean == pytest.approx(0.05)
    assert assets["ALPHA"].z_scores["momentum_2"] == pytest.approx(1)
    assert assets["BETA"].z_scores["momentum_2"] == pytest.approx(-1)
    assert assets["ALPHA"].z_scores["simple_return"] == 0
    assert assets["GAP"].z_scores["momentum_2"] is None
    assert panel.risk.instruments == ["ALPHA", "BETA"]
    assert panel.risk.return_count == 2
    assert panel.risk.covariance[0] == pytest.approx([0.02, -0.01])
    assert panel.risk.covariance[1] == pytest.approx([-0.01, 0.005])
    assert panel.risk.correlation[0] == pytest.approx([1, -1])


def test_future_bars_and_revisions_leave_earlier_panel_unchanged(
    snapshot_file: Path,
) -> None:
    full = read_snapshot(snapshot_file)
    before = replace(
        full,
        revisions=tuple(row for row in full.revisions if row.bar.available_at <= EARLY),
    )
    params = dict(
        session_date=EARLY.date(),
        venue="XNYS",
        benchmark="MARKET",
        instruments=("ALPHA",),
        config=CONFIG,
    )
    assert compute_panel(full, decision_at=EARLY, **params) == compute_panel(
        before, decision_at=EARLY, **params
    )
    revised = compute_panel(full, decision_at=LATE, **params)
    assert revised.assets[0].values["simple_return"] == pytest.approx(0.25)
    assert revised.assets[0].values["log_return"] == pytest.approx(0.22314355131420976)
    assert revised.assets[0].values["momentum_2"] == pytest.approx(0.5)
    assert revised.assets[0].z_scores["momentum_2"] is None


def test_ingested_clock_excludes_late_backfill(snapshot_file: Path) -> None:
    snapshot = read_snapshot(snapshot_file)
    revisions = tuple(
        Revision(
            row.bar,
            row.bar.available_at if row.bar.instrument_id == "MARKET" else INGESTED,
        )
        for row in snapshot.revisions
    )
    panel = compute_panel(
        replace(snapshot, revisions=revisions),
        decision_at=EARLY,
        session_date=EARLY.date(),
        venue="XNYS",
        benchmark="MARKET",
        instruments=("ALPHA",),
        clock="ingested",
        config=CONFIG,
    )
    assert panel.missing_session_bar == ["ALPHA"]
    assert panel.risk.return_count == 0


def test_zero_variance_and_zero_volume_are_explicitly_undefined(
    snapshot_file: Path,
) -> None:
    snapshot = read_snapshot(snapshot_file)
    bars = []
    for row in snapshot.revisions:
        bar = row.bar
        if bar.instrument_id == "MARKET":
            fixed = Decimal("100")
            bar = replace(bar, open=fixed, high=fixed, low=fixed, close=fixed)
        bars.append(Revision(replace(bar, volume=0), row.ingested_at))
    panel = compute_panel(
        replace(snapshot, revisions=tuple(bars)),
        decision_at=EARLY,
        session_date=EARLY.date(),
        venue="XNYS",
        benchmark="MARKET",
        instruments=("ALPHA", "MARKET"),
        config=CONFIG,
    )
    assert panel.assets[0].values["market_beta"] is None
    assert panel.assets[0].values["amihud_illiquidity"] is None
    assert panel.assets[0].values["volume_ratio"] is None
    assert panel.risk.correlation[1] == [None, None]
    assert panel.risk.covariance[1] == [0, 0]


@pytest.mark.parametrize(
    ("decision", "session", "message"),
    [
        (datetime(2024, 1, 4), date(2024, 1, 4), "UTC offset"),
        (datetime(2024, 1, 6, tzinfo=UTC), date(2024, 1, 4), "snapshot cutoff"),
        (EARLY, date(2024, 1, 5), "benchmark bar"),
    ],
)
def test_rejects_unverifiable_decisions(
    snapshot_file: Path, decision: datetime, session: date, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_panel(
            read_snapshot(snapshot_file),
            decision_at=decision,
            session_date=session,
            venue="XNYS",
            benchmark="MARKET",
            instruments=("ALPHA",),
            config=CONFIG,
        )


def test_detects_snapshot_corruption(snapshot_file: Path) -> None:
    document = json.loads(snapshot_file.read_bytes())
    document["rows"][0]["close"] = "1"
    snapshot_file.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_snapshot(snapshot_file)


def test_cli_reports_sorted_panels_and_provenance(
    snapshot_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quantrank-features",
            str(snapshot_file),
            "--venue",
            "XNYS",
            "--benchmark",
            "MARKET",
            "--instrument",
            "ALPHA",
            "--rolling-window",
            "2",
            "--momentum-window",
            "2",
            "--decision",
            "2024-01-05=2024-01-05T22:00:00Z",
            "--decision",
            "2024-01-04=2024-01-04T22:00:00Z",
        ],
    )
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 1
    early, late = report["panels"]
    assert early["snapshot_sha256"] == read_snapshot(snapshot_file).sha256
    assert early["assets"][0]["values"]["momentum_2"] == pytest.approx(0.2)
    assert late["assets"][0]["values"]["momentum_2"] == pytest.approx(0.25)
