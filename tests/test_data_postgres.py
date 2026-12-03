"""Exercise transaction and snapshot behavior against PostgreSQL."""

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from quantrank_ai.data.csv_bars import parse_timestamp, read_bars
from quantrank_ai.data.postgres import ingest_bars, init_schema
from quantrank_ai.data.snapshot import export_snapshot

FIXTURE = Path(__file__).parent / "fixtures" / "daily_bars.csv"


@pytest.fixture
def database() -> Iterator[str]:
    dsn = os.environ.get("QUANTRANK_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("set QUANTRANK_TEST_DATABASE_URL for PostgreSQL integration tests")
    schema = f"test_quantrank_{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            yield make_conninfo(dsn, options=f"-c search_path={schema}")
        finally:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


def test_snapshot_is_reproducible_and_retains_visible_revisions(
    database: str, tmp_path: Path
) -> None:
    init_schema(database)
    init_schema(database)
    bars = read_bars(FIXTURE)
    assert ingest_bars(database, "fixture", bars[:1]) == 1
    before_backfill = datetime.now(UTC)
    assert ingest_bars(database, "fixture", bars) == 2
    assert ingest_bars(database, "fixture", list(reversed(bars))) == 0
    assert ingest_bars(database, "other-source", bars) == 3

    early = parse_timestamp("2024-01-02T22:00:00Z")
    late = parse_timestamp("2024-01-05T00:00:00Z")
    ingested = datetime.now(UTC)
    for name, available, ingestion, count in [
        ("early.json", early, ingested, 1),
        ("historical.json", late, before_backfill, 1),
        ("all.json", late, ingested, 3),
        ("repeat.json", late, ingested, 3),
    ]:
        path = tmp_path / name
        manifest = export_snapshot(database, "fixture", available, ingestion, path)
        payload = path.read_bytes()
        stored = json.loads(payload)
        row_bytes = json.dumps(
            stored["rows"], sort_keys=True, separators=(",", ":")
        ).encode()
        assert manifest["snapshot_sha256"] == hashlib.sha256(payload).hexdigest()
        assert (
            stored["manifest"]["rows_sha256"] == hashlib.sha256(row_bytes).hexdigest()
        )
        assert stored["manifest"]["revision_count"] == count
        assert stored["rows"][0]["close"] == "102.00000000"
    assert (tmp_path / "all.json").read_bytes() == (
        tmp_path / "repeat.json"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        export_snapshot(database, "fixture", late, ingested, tmp_path / "early.json")
    assert len(json.loads((tmp_path / "early.json").read_bytes())["rows"]) == 1


def test_conflicting_existing_revision_rolls_back_whole_batch(
    database: str, tmp_path: Path
) -> None:
    init_schema(database)
    first, revision, _ = read_bars(FIXTURE)
    assert ingest_bars(database, "fixture", [revision]) == 1
    conflict = replace(revision, close=Decimal("101"))
    with pytest.raises(ValueError, match="conflicting stored revision"):
        ingest_bars(database, "fixture", [first, conflict])

    result = export_snapshot(
        database,
        "fixture",
        parse_timestamp("2024-01-05T00:00:00Z"),
        datetime.now(UTC),
        tmp_path / "rollback.json",
    )
    assert result["revision_count"] == 1
    assert ingest_bars(database, "fixture", [first]) == 1
