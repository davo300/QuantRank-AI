# Research protocol

## Questions and comparisons

1. Do learned asset rankings improve on historical momentum in rank IC and net top-K performance?
2. Does learning-to-rank improve on regression-based return forecasting when both use the same information and tradable universe?
3. Do minimum-variance or mean-variance portfolios improve risk-adjusted returns relative to equal weights for the same selected assets?
4. Does adding time-aligned news sentiment improve a matched quantitative-only baseline?
5. How sensitive are results to trading costs, slippage, and changing market conditions?
6. How reliably does the assistant select research tools, report their outputs accurately, and handle invalid inputs or unavailable results?

## Recommendation questions

1. Does a watchlist or explicit preference profile improve discovery over a diversified default on the same eligible catalog?
2. Do learned asset and user embeddings, two-tower retrieval, matrix factorization, or hybrid reranking improve relevance and coverage over exact content similarity?
3. How do models perform for new users, new assets, and sparse histories? What recall does HNSW retain relative to exact retrieval at a given latency and index cost?

## Recommendation evaluation

- Define relevance by the actual outcome being measured, such as a subsequent watchlist addition or an explicit relevance judgment. Document event definitions, impression exposure, and negative sampling. Treat unobserved items as unlabeled unless the protocol supports a stronger interpretation. Report exposure and popularity biases and the limitations of offline metrics.
- Split interactions chronologically. Build profiles, fit encoders and rerankers, and filter the eligible catalog using information available at each query time. Use common cutoffs, catalogs, and relevance definitions across models. Report results for warm users, zero-history users, and new assets separately, with cohort sizes and policies for queries without positives.
- Report Recall@K, Precision@K, and NDCG@K for the final recommendation list. Declare K, relevance grades, aggregation, and how short lists are handled. Measure intra-list diversity using a declared distance or asset taxonomy and catalog coverage as the fraction of eligible assets surfaced in the evaluation window.
- Evaluate candidate recall against relevance judgments and report HNSW neighbor recall against exact search as a separate metric. Measure retrieval latency at p50 and p95 under documented cache state, filters, catalog size, concurrency, and hardware. Report index build time and storage when evaluating HNSW.
- Use clearly labeled synthetic fixtures to verify behavior, test metric calculations, and benchmark retrieval under controlled loads. Any simulated relevance reflects the generator's assumptions. Report real-world personalization performance only when supported by authorized, observed user data or explicitly scoped genuine user evaluations.

## Quantitative experimental design

- Define the investable universe, asset eligibility, liquidity rules, benchmark, decision time, execution time, label horizon, and primary metrics before tuning. Use historical membership and delisted instruments where available. Describe any resulting survivorship bias if coverage is incomplete.
- Construct forward returns from the declared execution entry to a fixed horizon exit and record the full label interval. Use chronological train, validation, and test periods with walk-forward refits. At each boundary, exclude training labels whose outcomes are unavailable at the next prediction time or whose intervals overlap the evaluation period. Derive gaps from actual label intervals.
- Fit imputation, scaling, selection, and hyperparameters using training and validation data as appropriate. Compute per-date cross-sectional transformations using only the eligible observations available at that time. Keep the final holdout sealed until model choices are fixed.
- Use the same folds, data, universe, and execution assumptions for competing strategies. Record snapshot and code identifiers, configuration, seeds, dependency versions, costs, solver settings, metric definitions, and fold-level outputs. Report negative results, coverage limitations, and sensitivity across time periods. If estimating uncertainty, preserve time dependence with a suitable method such as a block bootstrap.

## Metrics and financial assumptions

- Calculate rank IC as per-date Spearman correlation between scores and realized forward returns, then summarize its distribution across dates. Report treatment of ties and undefined dates. Define nonnegative graded relevance and the tie policy before computing NDCG@K. Use MSE and MAE for numeric forecasts on a common return scale.
- Start with long-only, unlevered portfolios and a declared cash treatment. A ranking score orders assets. Mean-variance optimization requires a separately specified expected return estimate and covariance matrix on compatible horizons. Document exposure and turnover limits, covariance shrinkage, solver tolerances, and treatment of infeasible allocations.
- A strategy using a completed bar can trade at a subsequent eligible price under the declared fill model. Account for corporate actions and delistings, and document missing bars, liquidity limits, fees, and slippage. Track traded notional against pre-trade portfolio value and state the turnover convention. Compare against a benchmark with aligned dates, currency, and return treatment.
- Report cumulative and annualized compounded return, annualized volatility, Sharpe, Sortino, maximum drawdown, information ratio, and turnover. State annualization frequency, risk-free and downside targets, and how undefined ratios are handled. Calculate net performance after explicit execution costs and publish gross performance separately where helpful.

Phase 3 runs predeclared chronological ranking experiments with purged fold boundaries. Phase 4 applies a shared exposure cap and cash-inclusive turnover convention to hypothetical allocation targets. Phase 5 replays held-out signals and compares net strategy performance with a cost-matched benchmark. Phase 7 evaluates tool selection, exact evidence grounding, and controlled failure behavior with scripted planner outputs. Phase 8 compares sentiment-enhanced and baseline rankings on matched dates, labels, and candidates. Phase 9 checks how fitted models use inputs through signed SHAP attributions and cohort-level importance. The documented demonstrations use invented data to check the workflows. See the [sentiment guide](SENTIMENT.md) for aggregation and ablation timing. See the [backtest guide](BACKTEST.md) for execution and metric conventions. See the [allocation guide](ALLOCATION.md) for objectives, units, and solver tolerances. See the [ranking protocol](RANKING.md) for endpoint, eligibility, and metric definitions. Confirm source availability, session coverage, historical universe membership, and corporate-action treatment before evaluating strategies on market data. Report experimental results alongside reproducible run artifacts.
