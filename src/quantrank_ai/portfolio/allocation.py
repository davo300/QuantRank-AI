"""Construct long-only, fully invested portfolios for historical research."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite, sqrt
from typing import Literal

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray

type Method = Literal["equal_weight", "minimum_variance", "mean_variance"]
type Matrix = NDArray[np.float64]

METHODS = ("equal_weight", "minimum_variance", "mean_variance")
FEASIBILITY_TOL = 1e-7
COVARIANCE_TOL = 1e-10
SOLVER = "CLARABEL"
SOLVER_OPTIONS = {
    "max_iter": 200,
    "tol_feas": 1e-10,
    "tol_gap_abs": 1e-10,
    "tol_gap_rel": 1e-10,
}


@dataclass(frozen=True, slots=True)
class RiskInput:
    """Covariance in squared simple-return units, in the given asset order."""

    instruments: tuple[str, ...]
    covariance: tuple[tuple[float, ...], ...]
    decision_at: datetime
    horizon_sessions: int = 1


@dataclass(frozen=True, slots=True)
class ExpectedReturns:
    """Explicit simple-return estimates with availability and horizon metadata."""

    values: Mapping[str, float]
    as_of: datetime
    horizon_sessions: int
    source: str


@dataclass(frozen=True, slots=True)
class AllocationConfig:
    """Shared constraints and risk settings for an allocation comparison."""

    max_weight: float = 1.0
    max_turnover: float | None = None
    shrinkage: float = 0.0
    risk_aversion: float = 1.0

    def __post_init__(self) -> None:
        if not _number(self.max_weight) or not 0 < self.max_weight <= 1:
            raise ValueError("max_weight must be in (0, 1]")
        if self.max_turnover is not None and (
            not _number(self.max_turnover) or not 0 <= self.max_turnover <= 1
        ):
            raise ValueError("max_turnover must be in [0, 1]")
        if not _number(self.shrinkage) or not 0 <= self.shrinkage <= 1:
            raise ValueError("shrinkage must be in [0, 1]")
        if not _number(self.risk_aversion) or self.risk_aversion <= 0:
            raise ValueError("risk_aversion must be positive")


@dataclass(frozen=True, slots=True)
class AllocationResult:
    """A verified target allocation or an explicit failure with solver diagnostics."""

    method: Method
    status: str
    weights: dict[str, float] | None = None
    variance: float | None = None
    volatility: float | None = None
    expected_return: float | None = None
    turnover: float | None = None
    max_constraint_violation: float | None = None
    solver: str | None = None
    solver_status: str | None = None
    solver_iterations: int | None = None
    detail: str | None = None


def _number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _covariance(risk: RiskInput, shrinkage: float) -> Matrix:
    size = len(risk.instruments)
    if len(risk.covariance) != size or any(len(row) != size for row in risk.covariance):
        raise ValueError("covariance dimensions must match the asset order")
    if any(not _number(value) for row in risk.covariance for value in row):
        raise ValueError("covariance entries must be finite numbers")
    matrix = np.asarray(risk.covariance, dtype=float)
    scale = float(np.max(np.abs(matrix)))
    if not scale:
        return matrix
    matrix = matrix / scale
    if np.max(np.abs(matrix - matrix.T)) > COVARIANCE_TOL:
        raise ValueError("covariance must be symmetric")
    matrix = (matrix + matrix.T) * 0.5
    values, vectors = np.linalg.eigh(matrix)
    if values[0] < -COVARIANCE_TOL:
        raise ValueError("covariance must be positive semidefinite")
    if values[0] < 0:
        matrix = (vectors * np.maximum(values, 0)) @ vectors.T
    matrix = ((1 - shrinkage) * matrix + shrinkage * np.diag(np.diag(matrix))) * scale
    if not np.isfinite(matrix).all():
        raise ValueError("covariance exceeds the supported numerical range")
    return matrix


def _previous(
    names: tuple[str, ...],
    holdings: Mapping[str, float] | None,
) -> tuple[Matrix, float] | None:
    if holdings is None:
        return None
    if any(
        not isinstance(name, str)
        or not name.strip()
        or not _number(value)
        or not 0 <= value <= 1
        for name, value in holdings.items()
    ):
        raise ValueError("previous holdings require asset IDs and weights in [0, 1]")
    invested = fsum(holdings.values())
    if invested > 1.0 + 1e-12:
        raise ValueError("previous asset weights must sum to at most one")
    universe = set(names)
    liquidation = fsum(
        value for name, value in holdings.items() if name not in universe
    )
    cash = max(0.0, 1.0 - invested)
    return np.asarray(
        [holdings.get(name, 0.0) for name in names], dtype=float
    ), liquidation + cash


def _forecasts(risk: RiskInput, forecast: ExpectedReturns | None) -> Matrix | None:
    if forecast is None:
        return None
    if forecast.as_of.utcoffset() is None or forecast.as_of > risk.decision_at:
        raise ValueError(
            "expected returns must be timestamped at or before the decision"
        )
    if (
        type(forecast.horizon_sessions) is not int
        or forecast.horizon_sessions != risk.horizon_sessions
    ):
        raise ValueError("expected returns and covariance must have the same horizon")
    if not forecast.source.strip():
        raise ValueError("expected returns require a nonempty source")
    if set(forecast.values) != set(risk.instruments):
        raise ValueError("expected returns must match the allocation universe")
    values = [forecast.values[name] for name in risk.instruments]
    if any(not _number(value) or value < -1 for value in values):
        raise ValueError(
            "expected simple returns must be finite numbers of at least -1"
        )
    return np.asarray(values, dtype=float)


def _turnover(weights: Matrix, prior: tuple[Matrix, float] | None) -> float | None:
    if prior is None:
        return None
    previous, constant = prior
    return float((np.abs(weights - previous).sum() + constant) / 2)


def _violation(
    weights: Matrix, config: AllocationConfig, turnover: float | None
) -> float:
    excess_turnover = 0.0
    if config.max_turnover is not None and turnover is not None:
        excess_turnover = turnover - config.max_turnover
    return max(
        abs(float(weights.sum()) - 1),
        -float(weights.min()),
        float(weights.max()) - config.max_weight,
        excess_turnover,
        0.0,
    )


def allocate(
    risk: RiskInput,
    method: Method,
    *,
    config: AllocationConfig = AllocationConfig(),
    expected_returns: ExpectedReturns | None = None,
    previous_weights: Mapping[str, float] | None = None,
) -> AllocationResult:
    """Apply shared constraints and independently verify the returned weights."""
    if method not in METHODS:
        raise ValueError("unsupported allocation method")
    names = risk.instruments
    if not names or any(
        not isinstance(name, str) or not name.strip() for name in names
    ):
        raise ValueError("provide a nonempty universe of asset IDs")
    if len(names) != len(set(names)):
        raise ValueError("allocation asset IDs must be unique")
    if risk.decision_at.utcoffset() is None:
        raise ValueError("risk decision must have a UTC offset")
    if type(risk.horizon_sessions) is not int or risk.horizon_sessions < 1:
        raise ValueError("risk horizon must be a positive integer")
    matrix = _covariance(risk, config.shrinkage)
    means = _forecasts(risk, expected_returns)
    prior = _previous(names, previous_weights)
    if method == "mean_variance" and means is None:
        raise ValueError("mean-variance requires explicit expected returns")
    if config.max_turnover is not None and prior is None:
        raise ValueError("max_turnover requires previous weights (use {} for all cash)")

    if method == "equal_weight":
        weights = np.full(len(names), 1 / len(names))
        solver_info = {}
    else:
        weights, solver_info = _solve(matrix, method, config, means, prior)
        if weights is None:
            return AllocationResult(method, **solver_info)

    turnover = _turnover(weights, prior)
    violation = _violation(weights, config, turnover)
    if method != "equal_weight" and violation <= FEASIBILITY_TOL:
        # Remove numerical negatives so this result can become the next rebalance's holdings.
        weights = np.maximum(weights, 0)
        weights /= fsum(weights)
        turnover = _turnover(weights, prior)
        violation = _violation(weights, config, turnover)
    if violation > FEASIBILITY_TOL:
        return AllocationResult(
            method,
            "infeasible" if method == "equal_weight" else "invalid_solution",
            turnover=turnover,
            max_constraint_violation=violation,
            detail="candidate weights violate a portfolio constraint",
            **solver_info,
        )

    variance = max(0.0, float(weights @ matrix @ weights))
    forecast = float(weights @ means) if means is not None else None
    if not isfinite(variance) or (forecast is not None and not isfinite(forecast)):
        return AllocationResult(
            method,
            "invalid_solution",
            detail="portfolio statistics overflow",
            **solver_info,
        )
    return AllocationResult(
        method,
        "feasible",
        dict(zip(names, weights.tolist(), strict=True)),
        variance,
        sqrt(variance),
        forecast,
        turnover,
        violation,
        **solver_info,
    )


def _solve(
    matrix: Matrix,
    method: Method,
    config: AllocationConfig,
    means: Matrix | None,
    prior: tuple[Matrix, float] | None,
) -> tuple[Matrix | None, dict]:
    weights = cp.Variable(matrix.shape[0])
    constraints = [cp.sum(weights) == 1, weights >= 0, weights <= config.max_weight]
    if config.max_turnover is not None and prior is not None:
        previous, constant = prior
        constraints.append(
            cp.norm1(weights - previous) + constant <= 2 * config.max_turnover
        )

    # A positive scalar rescaling preserves the objective while improving solver accuracy.
    max_risk = float(np.max(np.abs(matrix)))
    risk_scale = max_risk or 1.0
    risk_weight, return_weight = 1.0, 0.0
    if method == "mean_variance" and means is not None:
        max_return = float(np.max(np.abs(means)))
        coefficient = config.risk_aversion * 0.5
        weighted_risk = coefficient * max_risk
        if not isfinite(weighted_risk):
            return None, {
                "status": "invalid_solution",
                "detail": "risk objective overflows",
            }
        objective_scale = max(weighted_risk, max_return) or 1.0
        risk_weight = weighted_risk / objective_scale
        return_weight = max_return / objective_scale
    objective = risk_weight * cp.quad_form(weights, cp.psd_wrap(matrix / risk_scale))
    if return_weight and means is not None:
        objective -= return_weight * ((means / max_return) @ weights)
    problem = cp.Problem(cp.Minimize(objective), constraints)
    info = {"solver": SOLVER}
    try:
        problem.solve(solver=SOLVER, **SOLVER_OPTIONS)
    except cp.SolverError as error:
        return None, {**info, "status": "solver_error", "detail": str(error)}
    info.update(
        solver_status=problem.status, solver_iterations=problem.solver_stats.num_iters
    )
    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return None, {**info, "status": "infeasible"}
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return None, {**info, "status": "solver_error"}
    if weights.value is None or not np.isfinite(weights.value).all():
        return None, {
            **info,
            "status": "invalid_solution",
            "detail": "solver returned invalid weights",
        }
    return np.asarray(weights.value, dtype=float), info
