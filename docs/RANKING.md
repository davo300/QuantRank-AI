# Quantitative ranking experiments

`quantrank-rank SNAPSHOT SPECIFICATION` writes a JSON comparison report. It reuses Phase 2 features and scores an explicit point-in-time universe. Its outputs describe quantitative performance over the label horizon.

## Run the synthetic example

Install the project and initialize PostgreSQL using the [data guide](DATA.md). The generator writes invented price and volume series and a complete predeclared experiment configuration. Use a new demo directory and snapshot path for each run.

```sh
python examples/ranking_demo.py artifacts/ranking-demo
quantrank-data ingest --source ranking-demo artifacts/ranking-demo/bars.csv
quantrank-data snapshot --source ranking-demo \
  --available-through 2024-03-01T00:00:00Z \
  --ingested-through "$(python -c 'from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())')" \
  artifacts/ranking-demo/snapshot.json
quantrank-rank artifacts/ranking-demo/snapshot.json \
  artifacts/ranking-demo/experiment.json > artifacts/ranking-demo/report.json
```

The default comparison uses historical momentum, ordinary least squares, ridge, random forest, histogram gradient boosting, and a linear pairwise ranker. To use XGBoost as the boosted-tree estimator, install `python -m pip install -e ".[dev,xgboost]"` and set `"boosted_tree": "xgboost"` in the specification. The XGBoost wheel on macOS may require a separately installed OpenMP runtime.

The generated specification is a working template. Its `sessions` array must contain the exchange calendar in order, including lookback and outcome dates. Each decision supplies an ISO timestamp with offset, a target session, and instrument IDs eligible at that time. `validation_from` and `test_from` define inclusive chronological fold starts. Configure the benchmark, venue, source or ingestion clock, rolling and momentum windows, explicit feature names, momentum baseline window, outcome horizon, K, and seed. See the [feature guide](FEATURES.md) for feature names and missing-data handling.

## Label and fold semantics

- Features only see observations available at each decision. The experiment supplies its declared session calendar to Phase 2, so a missing reference bar cannot shorten the lookback. Every model scores the same candidates, defined by eligibility and an available momentum baseline at decision time.
- Enter at the close of the next declared session and exit at the close `horizon` sessions after entry. Both execution events must follow the decision in order. Prices use each endpoint's first observable revision under the configured clock. The entire entry-to-exit benchmark window must exist, with matching currency and increasing event times. Missing asset endpoints or incomplete benchmark windows leave the outcome absent. Training also waits for the first-observable source timestamps of those benchmark bars. The benchmark calendar must be verified by the operator.
- Fit preprocessing and models once per fold, using only decisions and outcome availability timestamps strictly before its start. Since availability follows exit, this purges overlapping or delayed outcomes. By default the test fit expands into matured validation data and consumes zero test outcomes. Set `refit_every` to refit on an expanding window every specified number of evaluation decisions. Each later fit can consume prior evaluation outcomes only after they mature. The report records each fit cutoff and its available training history. The comparison uses fixed hyperparameters and does not select a winner or tune on test results.
- The regression models estimate the labeled forward return. Momentum and the pairwise model output order scores only. Pairwise logistic regression uses within-decision feature differences, drops tied outcomes, samples at most 2,048 unordered pairs per decision with the recorded seed, and gives contributing decisions equal total training weight. Median imputation and standard scaling are fitted on training observations only. Completely missing training columns are imputed with zero before scaling.

Optional SHAP attributions are computed from the fitted scoring function with `--explain MODEL`. See the [explainability guide](EXPLAINABILITY.md) for sampling and provenance.

## Read the report

Per-decision output includes every candidate score, optional return forecasts, observed label intervals and availability, and coverage. The manifest includes the snapshot, specification, and implementation hashes, configurations, Python and dependency versions, and counts of matured and purged labels.

Rank IC is Spearman correlation with average ranks for ties. NDCG@K uses dense nonnegative relevance grades with linear gain and logarithmic discount. Score ties in ordered lists resolve by instrument ID. Rank IC and NDCG use observed outcomes and report undefined cases as null. MSE and MAE apply to numeric predictions on observed outcomes. Summaries give the per-date mean, sample standard deviation, and contributing date count.

The gross top-K diagnostic averages the labeled returns of the actual K selected candidates. It is null if the list is short or any selected outcome is missing. The summary uses only dates where every model has a complete top-K outcome. Each decision is a separate diagnostic. Positions can overlap, and the calculation omits transaction costs, slippage, cash, and compounding.

Prices are unadjusted closes, which are execution proxies. Historical eligibility, corporate actions, total returns, and vendor availability require independent evidence. The synthetic example verifies the workflow and supports no investment performance claims. The [Phase 5 replay](BACKTEST.md) simulates portfolio execution and costs.
