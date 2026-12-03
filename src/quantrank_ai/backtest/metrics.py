"""Performance metrics on equally spaced session returns."""

from math import expm1, log1p, sqrt
from statistics import fmean, stdev


def performance(
    returns: list[float],
    reference: list[float],
    periods: int,
    annual_risk_free: float,
) -> dict[str, float | None]:
    """Compute compounded returns, risk, drawdown, and active-return statistics."""
    if not returns:
        return dict.fromkeys(
            (
                "cumulative_return",
                "annualized_return",
                "annualized_volatility",
                "sharpe",
                "sortino",
                "max_drawdown",
                "information_ratio",
            )
        )
    rf = expm1(log1p(annual_risk_free) / periods)
    excess = [value - rf for value in returns]
    active = [
        value - benchmark for value, benchmark in zip(returns, reference, strict=True)
    ]
    vol = stdev(returns) if len(returns) >= 2 else None
    tracking = stdev(active) if len(active) >= 2 else None
    downside = sqrt(fmean(min(value, 0.0) ** 2 for value in excess))
    log_growth = peak = drawdown = 0.0
    for value in returns:
        log_growth += log1p(value)
        peak = max(peak, log_growth)
        drawdown = max(drawdown, -expm1(log_growth - peak))
    return {
        "cumulative_return": expm1(log_growth),
        "annualized_return": expm1(log_growth * periods / len(returns)),
        "annualized_volatility": vol * sqrt(periods) if vol is not None else None,
        "sharpe": fmean(excess) / vol * sqrt(periods) if vol else None,
        "sortino": fmean(excess) / downside * sqrt(periods) if downside else None,
        "max_drawdown": drawdown,
        "information_ratio": fmean(active) / tracking * sqrt(periods)
        if tracking
        else None,
    }
