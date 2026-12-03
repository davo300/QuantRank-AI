# Point-in-time features

`quantrank-features` reads a Phase 1 snapshot, verifies its row checksum and schema, and writes a JSON report to standard output. PostgreSQL is required to create the input snapshot. The feature command itself reads only the local file.

## Reproduce the exploratory example

Install the package and initialize PostgreSQL using the [data guide](DATA.md). The fixture contains invented bars and one late correction. Use fresh output paths for snapshots.

```sh
quantrank-data ingest --source feature-demo tests/fixtures/feature_bars.csv
mkdir -p artifacts
quantrank-data snapshot --source feature-demo \
  --available-through 2024-01-05T22:00:00Z \
  --ingested-through "$(python -c 'from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())')" \
  artifacts/feature-demo-snapshot.json

quantrank-features artifacts/feature-demo-snapshot.json \
  --venue XNYS --benchmark MARKET \
  --instrument ALPHA --instrument BETA --instrument GAP --instrument ABSENT \
  --rolling-window 2 --momentum-window 1 --momentum-window 2 \
  --decision 2024-01-04=2024-01-04T22:00:00Z \
  --decision 2024-01-05=2024-01-05T22:00:00Z \
  > artifacts/feature-demo-report.json
```

At the first decision, ALPHA and BETA have two-session momentum of 20% and −10%. GAP lacks the middle bar, and ABSENT lacks the target bar. The cross-sectional momentum is therefore available for two of the four instruments, with a mean of 5% and z-scores of +1 and −1. ALPHA and BETA make up the risk matrix, with a sample covariance of −0.01 in squared return units. By the second decision a correction to ALPHA's January 4 close is visible, and ALPHA's two-session momentum is 25%. These figures describe the fixture.

For a changing eligible universe, call `quantrank_ai.features.panel.compute_panel` with the eligible instruments for each decision. A CLI invocation uses one universe for all its decisions. The benchmark is used as a reference and joins the normalized universe and risk matrix only if explicitly included as an instrument.

## Timing and alignment

- Each decision has a timezone-aware timestamp and a target exchange session. The `source` clock selects the latest revision per asset and session with `available_at` at or before the decision. The `ingested` clock additionally requires `ingested_at` at or before the decision and an ingestion cutoff that covers it. Both modes require the snapshot's source cutoff to cover the decision.
- The visible benchmark bars define the provisional session grid for a single venue and currency. The benchmark must have a bar for the target session. Asset windows require complete coverage on that grid, so they never forward-fill or bridge a missing asset bar. A missing benchmark session cannot be detected without an independent calendar. Verify benchmark and universe coverage before using production data.
- Outputs include the snapshot SHA-256, source, venue, currency, benchmark, decision timestamp, session, clock, windows, instrument rows, and coverage summaries. Missing histories remain as rows with null values where appropriate.

## Calculations

| Feature | Definition |
| --- | --- |
| Simple and log return | Close divided by previous session close, minus one for simple return or logged for log return |
| Momentum and relative strength | Cumulative close return over each requested horizon. Relative strength divides the asset's gross return by the benchmark's gross return and subtracts one |
| Volatility | Sample standard deviation of trailing daily simple returns, without annualization |
| Moving average | Arithmetic mean of trailing closes and current close divided by that mean minus one |
| Volume | Current volume, trailing mean volume, and current volume divided by the trailing mean when positive |
| Liquidity | Current and mean close times volume as traded-value proxies. Amihud illiquidity is the trailing mean of absolute simple return divided by same-session close times volume, with positive traded value required throughout |
| Market beta | Sample covariance with the benchmark divided by benchmark sample variance over the same return intervals |
| Risk matrix | Sample covariance and Pearson correlation across eligible assets with a complete common return window. Correlations involving a constant series are null |
| Normalization and diagnostics | Per-feature z-scores using the same decision's available eligible values and population standard deviation. A constant cross section of at least two assets maps to zero. Fewer than two available values yields null z-scores. Summaries include available and missing counts, mean, standard deviation, and range |

The default rolling window is 20 observed sessions and momentum horizons are 5, 20, and 60. Return windows require a starting close in addition to their return intervals. All price features use unadjusted closes and exclude dividends. Splits and other corporate actions can distort their values. The feature command produces features and diagnostics. The [Phase 3 ranking command](RANKING.md) constructs forward labels separately.
