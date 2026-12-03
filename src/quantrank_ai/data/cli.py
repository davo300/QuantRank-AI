"""Command-line entry point for historical data operations."""

import argparse
import json
import os
import sys
from pathlib import Path

import psycopg

from .csv_bars import parse_timestamp, read_bars
from .postgres import ingest_bars, init_schema
from .snapshot import export_snapshot


def main() -> int:
    """Run one database operation and emit a structured status record."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="create the daily bar schema")
    ingest = commands.add_parser("ingest", help="import a normalized OHLCV CSV")
    ingest.add_argument("--source", required=True)
    ingest.add_argument("csv", type=Path)
    snapshot = commands.add_parser("snapshot", help="export visible bar revisions")
    snapshot.add_argument("--source", required=True)
    snapshot.add_argument("--available-through", required=True)
    snapshot.add_argument("--ingested-through", required=True)
    snapshot.add_argument("output", type=Path)
    args = parser.parse_args()

    dsn = os.environ.get("QUANTRANK_DATABASE_URL")
    if not dsn:
        parser.error("set QUANTRANK_DATABASE_URL to a PostgreSQL connection URL")
    try:
        if args.command == "init-db":
            init_schema(dsn)
            result = {"schema_version": 1}
        elif args.command == "ingest":
            bars = read_bars(args.csv)
            inserted = ingest_bars(dsn, args.source, bars)
            result = {
                "source": args.source,
                "inserted": inserted,
                "unchanged": len(bars) - inserted,
            }
        else:
            result = export_snapshot(
                dsn,
                args.source,
                parse_timestamp(args.available_through),
                parse_timestamp(args.ingested_through),
                args.output,
            )
    except psycopg.Error as error:
        # Database diagnostics can contain connection details.
        print(
            json.dumps(
                {
                    "event": args.command,
                    "error": type(error).__name__,
                    "sqlstate": error.sqlstate,
                }
            ),
            file=sys.stderr,
        )
        return 1
    except (ValueError, OSError) as error:
        print(json.dumps({"event": args.command, "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps({"event": args.command, **result}, default=str, sort_keys=True))
    return 0
