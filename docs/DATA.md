# Historical daily bars

Phase 1 loads normalized daily OHLCV CSV files into PostgreSQL. Supply an export you are allowed to use and retain the original dataset and its provenance. The bundled CSV contains invented bars for verifying the workflow.

## Run locally

Use a PostgreSQL database and a role with permission to create the bar table. The commands below assume a local server and a configured role. Install the project before running the CLI.

```sh
python -m pip install -e ".[dev]"
createdb quantrank
export QUANTRANK_DATABASE_URL='postgresql://localhost/quantrank'
quantrank-data init-db
quantrank-data ingest --source demo tests/fixtures/daily_bars.csv
mkdir -p artifacts
quantrank-data snapshot --source demo \
  --available-through 2024-01-04T00:00:00Z \
  --ingested-through "$(python -c 'from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())')" \
  artifacts/demo.json
```

Record the exact cutoffs when a snapshot becomes an experiment input. The CLI reads exported environment variables, and each operation emits a JSON status or an error with a nonzero exit code.

To run the database tests, set `QUANTRANK_TEST_DATABASE_URL` to a disposable PostgreSQL database with schema creation privileges before invoking `python -m pytest`. Tests create and drop isolated schemas. CI provisions PostgreSQL 14 and runs the suite against it.

## CSV contract

Use a UTF-8 file with these named columns. Column order is flexible.

| Fields | Contract |
| --- | --- |
| `instrument_id`, `venue`, `currency` | Stable source-scoped instrument identifier, four-character uppercase venue code, and three-letter uppercase currency code |
| `session_date` | Local exchange session in `YYYY-MM-DD` form, as supplied by the source |
| `event_at` | Timestamp of the completed bar |
| `available_at` | Earliest timestamp the source made this exact revision available |
| `open`, `high`, `low`, `close` | Positive unadjusted decimal prices with at most 12 integral and 8 fractional digits, with open and close within the low/high range |
| `volume` | Nonnegative whole units in the signed 64-bit integer range |

Both timestamps require an explicit UTC offset and seconds. The adapter normalizes them to UTC and checks that availability follows or equals the event time. Supply a new availability timestamp for a correction. Obtain availability from documented source evidence before using a dataset for point-in-time evaluation. Session calendars, source-reported availability, instrument identity, and currency consistency across a series require upstream verification.

The source identifier, instrument, venue, session date, and availability timestamp form the revision key. Identical repeats are ignored. Invalid CSV rows or conflicting values for an existing key reject the entire batch. Use a consistent source identifier for each feed across imports.

## Snapshot contract

The exporter writes one JSON file containing a manifest and all committed revisions visible to the query for the named source. Both timestamp cutoffs are inclusive. The database assigns an ingestion timestamp to the batch when its transaction starts. A transaction that was in flight at export can commit later with an ingestion timestamp before the cutoff. Keep the exact exported artifact as the experiment input and take exports after concurrent imports have finished when repeatability matters.

For a decision at time T, filter rows to `available_at <= T`, then choose the greatest availability timestamp per source, instrument, venue, and session. That rule reconstructs source availability. To replay what this installation had already loaded at T, also filter to `ingested_at <= T`. Retaining revisions makes earlier decisions replayable from later snapshots. The manifest includes the schema version, price policy, source, cutoffs, session bounds, revision count, and SHA-256 of the compact, key-sorted UTF-8 JSON encoding of the rows array. The CLI reports the hash of the complete file as well. Prices are serialized as decimal strings. The output directory must exist and support hard links for atomic publication. Existing output files are preserved.

Phase 1 is intended for bounded batches and exports that fit in memory. Vendor downloads, scheduled jobs, exchange calendars, delisting and membership coverage, and corporate-action adjustments remain future work. Raw close prices can jump at splits and omit dividends. Validate and adjust them as required by the research protocol before computing investment returns.
