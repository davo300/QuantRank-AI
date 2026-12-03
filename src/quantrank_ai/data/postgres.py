"""Persist append-only bar revisions and query point-in-time snapshots."""

from dataclasses import astuple
from datetime import datetime

import psycopg
from psycopg import Connection
from psycopg.rows import TupleRow

from .csv_bars import Bar, validate_source

_SCHEMA = """
CREATE TABLE IF NOT EXISTS quantrank_daily_bar_v1 (
    source text NOT NULL,
    instrument_id text NOT NULL,
    venue text NOT NULL,
    currency text NOT NULL,
    session_date date NOT NULL,
    event_at timestamptz NOT NULL,
    available_at timestamptz NOT NULL CHECK (available_at >= event_at),
    ingested_at timestamptz NOT NULL DEFAULT transaction_timestamp(),
    open numeric(20, 8) NOT NULL CHECK (open > 0),
    high numeric(20, 8) NOT NULL,
    low numeric(20, 8) NOT NULL CHECK (low > 0),
    close numeric(20, 8) NOT NULL CHECK (close > 0),
    volume bigint NOT NULL CHECK (volume >= 0),
    CHECK (low <= LEAST(open, close) AND high >= GREATEST(open, close)),
    PRIMARY KEY (source, instrument_id, venue, session_date, available_at)
)
"""


def init_schema(dsn: str) -> None:
    """Create the initial schema in the caller's PostgreSQL database."""
    with psycopg.connect(dsn) as connection:
        connection.execute(_SCHEMA)


def ingest_bars(dsn: str, source: str, bars: list[Bar]) -> int:
    """Insert one batch atomically and return the number of new revisions."""
    validate_source(source)
    inserted = 0
    with psycopg.connect(dsn) as connection:
        for bar in sorted(bars, key=lambda bar: bar.revision_key):
            inserted += _insert_bar(connection, source, bar)
    return inserted


def _insert_bar(connection: Connection[TupleRow], source: str, bar: Bar) -> int:
    result = connection.execute(
        """
        INSERT INTO quantrank_daily_bar_v1
            (source, instrument_id, venue, currency, session_date, event_at,
             available_at, open, high, low, close, volume)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (source, instrument_id, venue, session_date, available_at)
        DO NOTHING
        """,
        (source, *astuple(bar)),
    )
    if result.rowcount == 1:
        return 1
    existing = connection.execute(
        """
        SELECT currency, event_at, open, high, low, close, volume
        FROM quantrank_daily_bar_v1
        WHERE source = %s AND instrument_id = %s AND venue = %s
            AND session_date = %s AND available_at = %s
        """,
        (source, *bar.revision_key),
    ).fetchone()
    if existing != (
        bar.currency,
        bar.event_at,
        bar.open,
        bar.high,
        bar.low,
        bar.close,
        bar.volume,
    ):
        raise ValueError(f"conflicting stored revision for {bar.revision_key}")
    return 0


def snapshot_rows(
    dsn: str, source: str, available_through: datetime, ingested_through: datetime
) -> list[dict[str, object]]:
    """Return all visible revisions so consumers can reconstruct earlier as-of views."""
    validate_source(source)
    if any(t.utcoffset() is None for t in (available_through, ingested_through)):
        raise ValueError("snapshot cutoffs must have an explicit UTC offset")
    with psycopg.connect(dsn, row_factory=psycopg.rows.dict_row) as connection:
        return connection.execute(
            """
            SELECT instrument_id, venue, currency, session_date, event_at,
                   available_at, ingested_at, open, high, low, close, volume
            FROM quantrank_daily_bar_v1
            WHERE source = %s AND available_at <= %s AND ingested_at <= %s
            ORDER BY instrument_id COLLATE "C", venue COLLATE "C", session_date, available_at
            """,
            (source, available_through, ingested_through),
        ).fetchall()
