"""Typed contracts for the local historical research API."""

from datetime import date
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    field_validator,
)

from quantrank_ai.backtest.engine import BacktestConfig
from quantrank_ai.features.panel import Clock
from quantrank_ai.portfolio.allocation import AllocationResult, Method

type ArtifactId = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
]
type Instrument = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
]
type Window = Annotated[int, Field(strict=True, ge=1, le=252)]
type Ratio = Annotated[FiniteFloat, Field(ge=0, le=1)]


class Request(BaseModel):
    """Reject unknown fields and nonfinite inputs at the HTTP boundary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PanelRequest(Request):
    snapshot_id: ArtifactId
    decision_at: AwareDatetime
    session_date: date
    venue: Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]{4}$")]
    benchmark: Instrument
    instruments: Annotated[list[Instrument], Field(min_length=1, max_length=100)]
    clock: Clock = "source"
    rolling_window: Annotated[int, Field(strict=True, ge=2, le=252)] = 20
    momentum_windows: Annotated[list[Window], Field(min_length=1, max_length=8)] = (
        Field(default_factory=lambda: [5, 20, 60])
    )

    @field_validator("instruments", "momentum_windows")
    @classmethod
    def reject_duplicates(cls, values: list) -> list:
        if len(set(values)) != len(values):
            raise ValueError("values must be unique")
        return values


class Settings(Request):
    max_weight: Annotated[FiniteFloat, Field(gt=0, le=1)] = 1
    max_turnover: Ratio | None = None
    shrinkage: Ratio = 0
    risk_aversion: Annotated[FiniteFloat, Field(gt=0)] = 1


class ModelReference(Request):
    ranking_id: ArtifactId
    model: ArtifactId


class RankingRequest(ModelReference):
    snapshot_id: ArtifactId
    decision_at: AwareDatetime
    fold: Literal["validation", "test"] = "test"


class AllocationRequest(PanelRequest):
    method: Method = "minimum_variance"
    settings: Settings = Field(default_factory=Settings)
    previous_weights: (
        Annotated[dict[Instrument, Ratio], Field(max_length=200)] | None
    ) = None
    forecast: ModelReference | None = None


class BacktestRequest(ModelReference):
    snapshot_id: ArtifactId
    start: date
    end: date
    method: Method = "equal_weight"
    top_k: Annotated[int, Field(strict=True, ge=1, le=100)] = 3
    rebalance_every: Window = 1
    initial_cash: Annotated[FiniteFloat, Field(gt=0)] = 100_000
    fee_bps: Annotated[FiniteFloat, Field(ge=0, lt=10_000)] = 0
    slippage_bps: Annotated[FiniteFloat, Field(ge=0, lt=10_000)] = 0
    periods_per_year: Window = 252
    annual_risk_free: Annotated[FiniteFloat, Field(gt=-1)] = 0
    risk_window: Annotated[int, Field(strict=True, ge=2, le=252)] = 20
    cap_initial_entry: bool = False
    allocation: Settings = Field(default_factory=Settings)


class RankingResponse(BaseModel):
    artifact_sha256: str
    snapshot_sha256: str
    model: str
    fold: Literal["validation", "test"]
    decision_at: AwareDatetime
    session: date
    fit_cutoff: AwareDatetime
    horizon_sessions: Annotated[int, Field(strict=True, gt=0)]
    scores: dict[Instrument, FiniteFloat]
    return_forecasts: dict[Instrument, FiniteFloat] | None


class AllocationResponse(BaseModel):
    snapshot_sha256: str
    decision_at: AwareDatetime
    forecast_artifact_sha256: str | None
    allocation: AllocationResult


class BacktestDay(BaseModel):
    session: date
    nav: FiniteFloat
    cash: FiniteFloat
    shares: dict[str, FiniteFloat]
    session_return: FiniteFloat = Field(alias="return")
    benchmark_nav: FiniteFloat
    benchmark_return: FiniteFloat


class BacktestResponse(BaseModel):
    schema_version: Literal[1]
    snapshot_sha256: str
    ranking_report_sha256: str
    model: str
    source: str
    currency: str
    settings: BacktestConfig
    days: list[BacktestDay]
    orders: list[dict[str, JsonValue]]
    strategy_metrics: dict[str, FiniteFloat | None]
    benchmark_metrics: dict[str, FiniteFloat | None]
    execution_summary: dict[str, FiniteFloat | None]
    benchmark_entry: dict[str, JsonValue]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ExplanationRequest(RankingRequest):
    instrument: Instrument


class FeatureAttribution(BaseModel):
    feature: str
    value: FiniteFloat | None
    transformed_value: FiniteFloat
    contribution: FiniteFloat


class ExplanationResponse(BaseModel):
    artifact_sha256: str
    snapshot_sha256: str
    training_sha256: str
    background_sha256: str
    feature_sha256: str
    method: Literal["permutation_shap"]
    model: str
    fold: Literal["validation", "test"]
    instrument: Instrument
    decision_at: AwareDatetime
    fit_cutoff: AwareDatetime
    score: FiniteFloat
    base_value: FiniteFloat
    units: Literal["simple_return", "ranking_margin"]
    features: Annotated[list[FeatureAttribution], Field(min_length=1)]
    summary: str


class AssistantRequest(Request):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]


class AssistantAvailability(BaseModel):
    enabled: bool
