# Hypothetical portfolio allocation

`quantrank-allocate FEATURE_REPORT SPECIFICATION` compares portfolio targets at a single decision time. Its input is aligned covariance from `quantrank-features`. Each selected asset must be present in the covariance report, and the command reorders the matrix to match the explicit allocation universe.

## Example

Run the synthetic example in the [feature guide](FEATURES.md) to create `artifacts/feature-demo-report.json`. Save the following as `artifacts/allocation.json`. The expected returns are invented one-session estimates for demonstration.

```json
{
  "decision_at": "2024-01-04T22:00:00Z",
  "instruments": ["ALPHA", "BETA"],
  "settings": {
    "max_weight": 0.70,
    "max_turnover": 0.25,
    "shrinkage": 0.20,
    "risk_aversion": 4.0
  },
  "previous_weights": {"ALPHA": 0.55, "BETA": 0.35},
  "expected_returns": {
    "as_of": "2024-01-04T22:00:00Z",
    "horizon_sessions": 1,
    "source": "invented demonstration forecasts",
    "values": {"ALPHA": 0.005, "BETA": 0.003}
  }
}
```

```sh
quantrank-allocate artifacts/feature-demo-report.json artifacts/allocation.json
```

Without a forecast the default comparison contains equal weight and minimum variance. With a forecast it adds mean-variance. An explicit `methods` array can select any subset of `equal_weight`, `minimum_variance`, and `mean_variance`. Defaults are a maximum asset weight of 1, no turnover cap, no shrinkage, and risk aversion of 1.

To reuse a Phase 3 experiment, generate a [ranking report](RANKING.md) with `"horizon": 1` on the same snapshot, venue, benchmark, clock, and decision session. Supply `--ranking-report PATH` and replace `expected_returns` in the spec with `"forecast_model": "ridge"` or another model that provides return forecasts. The fold fit timestamp must be at or before the decision, and the model must cover every selected asset. Momentum and pairwise margins cannot be used as expected returns.

The Python interface is `quantrank_ai.portfolio.allocation.allocate`. It accepts a `RiskInput`, an allocation method, and optional constraints, expected returns, and previous weights.

## Formulation

For weights $w$, sample covariance $S$, and shrinkage strength $\lambda$, the optimizer uses (Sigma=(1-lambda)S+lambda\operatorname{diag}$S$). Shrinkage reduces off-diagonal covariances and keeps marginal variances. The CLI uses a one-session covariance in squared simple-return units. Expected returns use decimal simple returns over the same horizon. Risk and expected return outputs are per horizon and are unannualized.

| Method | Target or objective |
| --- | --- |
| Equal weight | $w_i=1/n$, provided the target satisfies the constraints |
| Minimum variance | Minimize $w^\top\Sigma w$ |
| Mean-variance | Minimize $(\gamma/2)w^\top\Sigma w-\mu^\top w$, with positive risk aversion $\gamma$ |

All methods enforce $\sum_i w_i=1$ and $0\le w_i\le w_{\max}$. Previous weights refer to holdings immediately before the rebalance. Starting cash is the remainder after summing previous asset weights. For target universe $U$, one-way turnover is

$$
\tfrac12\bigl(\sum_{i\in U}|w_i-w_i^{\mathrm{prev}}|
+\sum_{i\notin U}w_i^{\mathrm{prev}}+\mathrm{cash}^{\mathrm{prev}}\bigr).
$$

Previous positions outside the target universe are fully liquidated. A turnover limit requires explicit previous weights. Use `{}` for an all-cash starting portfolio. Moving from all cash to any fully invested target uses turnover of 1 under this convention.

## Solver behavior and limits

Minimum variance and mean-variance use CVXPY with CLARABEL. The report records solver options, dependency versions, status, and iterations. The implementation checks covariance symmetry and positive semidefiniteness to a relative tolerance of $10^{-10}$, clips tiny negative eigenvalues attributable to numerical error, and rejects materially indefinite inputs. It verifies returned weights independently against a $10^{-7}$ constraint tolerance. A numerical solver status of `optimal_inaccurate` can produce a feasible result if the weights pass those checks, with the raw status retained. [CVXPY solver documentation](https://www.cvxpy.org/tutorial/solvers/)

The CLI exits with status 0 if all requested targets are feasible, 2 if the report contains any unsuccessful target, and 1 for invalid input or unreadable artifacts. Infeasible or failed methods return no weights. The report includes input hashes, covariance observation count, forecast provenance, target variance and volatility, and turnover when previous holdings are provided.

The covariance window uses assets with complete aligned returns and inherits Phase 2's source and calendar limits. Phase 4 allocates hypothetical weights and exposes estimated risk. The [historical replay](BACKTEST.md) applies targets, books execution costs, and reports realized simulation performance.
