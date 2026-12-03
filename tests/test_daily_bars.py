"""Validate the normalized historical CSV contract."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from quantrank_ai.data.csv_bars import parse_timestamp, read_bars

FIXTURE = Path(__file__).parent / "fixtures" / "daily_bars.csv"


def test_normalizes_timestamps_and_deduplicates_revisions(tmp_path: Path) -> None:
    source = tmp_path / "daily.csv"
    original = FIXTURE.read_text()
    source.write_text(original + original.splitlines()[1] + "\n")

    bars = read_bars(source)
    assert len(bars) == 3
    assert bars[0].available_at == datetime(2024, 1, 2, 21, 5, tzinfo=UTC)
    assert bars[1].close == Decimal("103")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (",104,99,102,", ",101,99,102,", "low/high bounds"),
        (",100,104,", ",0,104,", "prices must be positive"),
        (",1000", ",9223372036854775808", "64-bit integer"),
        ("16:05:00-05:00", "15:55:00-05:00", "available_at precedes"),
        ("16:05:00-05:00", "16:05:00", "explicit offset"),
        ("16:05:00-05:00", "16:05:00-04:60", "explicit offset"),
        (",1000\n", ",1000,extra\n", "number of fields"),
    ],
)
def test_reports_invalid_row(tmp_path: Path, old: str, new: str, message: str) -> None:
    source = tmp_path / "invalid.csv"
    source.write_text(FIXTURE.read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=f"CSV line 2: .*{message}"):
        read_bars(source)


def test_conflicting_duplicate_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "conflicting.csv"
    original = FIXTURE.read_text()
    source.write_text(
        original + original.splitlines()[1].replace(",102,", ",101,") + "\n"
    )
    with pytest.raises(ValueError, match="conflicting values"):
        read_bars(source)


def test_snapshot_cutoff_requires_timezone() -> None:
    with pytest.raises(ValueError, match="explicit offset"):
        parse_timestamp("2024-01-02T21:00:00")
