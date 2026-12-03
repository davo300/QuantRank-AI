# Historical portfolio replay

`quantrank-backtest SNAPSHOT RANKING_REPORT SPECIFICATION` replays the test fold of a quantitative ranking experiment on the same snapshot. It checks the fit timestamp against the decision and the latest observed training label against the fit cutoff. It reads scores and optional forecasts from the ranking artifact. The simulator uses the recorded calendar, venue, benchmark, and visibility clock.

## Reproduce the synthetic comparison

Generate the synthetic snapshot following the [ranking guide](RANKING.md). To exercise expanding-window refits, add `"refit_every": 3` to the ranking experiment specification and rerun `quantrank-rank`. To compare mean-variance with the other allocations, also set `"horizon": 1` and select a return regressor such as `ridge`. Keep the model and comparison settings fixed before reading test results.

Save the following as `artifacts/ranking-demo/backtest.json`. The example uses synthetic data.

```json
{
  "model": "ridge",
  "start": "2024-02-07",
  "end": "2024-02-14",
  "method": "equal_weight",
  "top_k": 2,
  "rebalance_every": 2,
  "risk_window": 3,
  "initial_cash": 100000,
  "fee_bps": 2,
  "slippage_bps": 5,
  "allocation": {"max_weight": 0.75, "shrinkage": 0.2}
}
```

```sh
quantrank-backtest artifacts/ranking-demo/snapshot.json \
  artifacts/ranking-demo/report.json artifacts/ranking-demo/backtest.json \
  > artifacts/ranking-demo/backtest-report.json
```

Repeat with `minimum_variance` or `mean_variance` under the same settings to compare targets, or use the `momentum` model with equal weight or minimum variance for a ranking baseline. The benchmark enters on the first scheduled execution date under the same entry cost assumptions and holds through the end. The run starts in cash and ends at marked value without forced liquidation. Defaults include 252 periods per year, a zero risk-free rate, one session between scheduled decisions, and zero trading costs. Set costs explicitly for research.

## Timing and accounting

- The rebalance schedule starts on the first replay session. Each scheduled date selects the top K scored instruments using instrument ID to break ties. Targets use the decision-time covariance and holdings valuations. A scheduled date without a signal, sufficient aligned inputs, or a feasible target leaves positions unchanged. A decision made after its session's close can fill at the next declared session's close only.
- The execution tape uses the first source-published close, with synchronous venue timestamps and a common currency. Shares drift in value between rebalances. Missing fill prices cancel the target. A missing or inconsistent mark for a held asset or benchmark stops the replay. Changed or late revisions are used by point-in-time features when visible, while the execution tape retains the original close.
- Trades use fractional shares and mark at the reference close. Fees and slippage are separate proportional cash debits on absolute traded notional. The engine solves for post-cost investable NAV before sizing positions, so costs come from the portfolio. Cash earns zero. Orders do not model volume participation, bid–ask spread dynamics, or intraday fills.
- One-way target turnover includes cash and liquidation of assets outside the new universe, matching Phase 4. The engine checks an optional turnover cap using decision-time weights and again after price drift at execution. Initial deployment starts at 100% turnover and is exempt from the cap by default. Set `"cap_initial_entry": true` to enforce it on initial deployment as well. Actual traded notional and its half-notional fraction are reported separately because costs affect filled sizes.

## Reports and interpretation

Reports carry snapshot, ranking artifact, and specification hashes. They include daily strategy and benchmark NAV and returns, shares and cash, order status, targets, fills, fees, slippage, and turnover. The performance summary reports cumulative and compounded annualized return, annualized sample volatility, Sharpe, Sortino, maximum drawdown, and information ratio. The first session is the starting valuation. Sharpe uses the periodic equivalent of the declared annual risk-free rate. Sortino measures downside against that target across all return intervals. The information ratio uses the mean and sample standard deviation of strategy-minus-benchmark returns. Undefined ratios are null. Maximum drawdown is reported as a nonnegative peak-to-trough loss.

The engine uses unadjusted bars and a declared session calendar. Research with market data requires verified availability timestamps, historical eligibility and delisting coverage, and corporate-action handling. Synthetic results verify accounting and provide no evidence of investment performance.
