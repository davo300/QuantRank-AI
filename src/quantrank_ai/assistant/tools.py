"""Allowlisted research tools and compact, validated evidence."""

from dataclasses import dataclass

from pydantic import BaseModel, JsonValue, TypeAdapter

from quantrank_ai.api.schemas import (
    AllocationRequest,
    AllocationResponse,
    BacktestRequest,
    BacktestResponse,
    ExplanationRequest,
    ExplanationResponse,
    PanelRequest,
    RankingRequest,
    RankingResponse,
    Request,
)
from quantrank_ai.features.panel import FeaturePanel


class DiscoveryRequest(Request):
    """Capability stub until the personalized discovery backend is available."""


@dataclass(frozen=True, slots=True)
class Tool:
    description: str
    request: type[BaseModel]
    response: TypeAdapter | None
    route: str | None


TOOLS = {
    "market_features": Tool(
        "Get dated historical features and covariance for explicit eligible instruments.",
        PanelRequest,
        TypeAdapter(FeaturePanel),
        "/v1/features",
    ),
    "rank_assets": Tool(
        "Read dated quantitative scores and optional service-produced return forecasts.",
        RankingRequest,
        TypeAdapter(RankingResponse),
        "/v1/rankings",
    ),
    "allocate_portfolio": Tool(
        "Calculate hypothetical weights and risk. Mean-variance requires a return forecast reference.",
        AllocationRequest,
        TypeAdapter(AllocationResponse),
        "/v1/allocations",
    ),
    "run_backtest": Tool(
        "Replay held-out signals for a specified date range and report performance against a benchmark.",
        BacktestRequest,
        TypeAdapter(BacktestResponse),
        "/v1/backtests",
    ),
    "explain_ranking": Tool(
        "Read a precomputed SHAP explanation for an exact dated instrument score.",
        ExplanationRequest,
        TypeAdapter(ExplanationResponse),
        "/v1/explanations",
    ),
    "discover_assets": Tool(
        "Check personalized discovery availability. The current backend is pending.",
        DiscoveryRequest,
        None,
        None,
    ),
}


def definitions() -> list[dict]:
    """Expose the research API request schemas to the planner."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": tool.description,
                "parameters": tool.request.model_json_schema(),
            },
        }
        for name, tool in TOOLS.items()
    ]


def evidence(name: str, response: object) -> dict[str, JsonValue]:
    """Select bounded fields from typed API results without model-written values."""
    adapter = TOOLS[name].response
    assert adapter is not None
    data = adapter.dump_python(
        adapter.validate_python(response), mode="json", by_alias=True
    )
    fields = {
        "market_features": (
            "snapshot_sha256",
            "decision_at",
            "session_date",
            "risk",
            "summary",
        ),
        "rank_assets": (
            "artifact_sha256",
            "snapshot_sha256",
            "model",
            "fold",
            "decision_at",
            "fit_cutoff",
            "horizon_sessions",
            "scores",
            "return_forecasts",
        ),
        "explain_ranking": (
            "artifact_sha256",
            "snapshot_sha256",
            "training_sha256",
            "background_sha256",
            "feature_sha256",
            "method",
            "model",
            "fold",
            "instrument",
            "decision_at",
            "fit_cutoff",
            "score",
            "base_value",
            "units",
            "features",
            "summary",
        ),
        "allocate_portfolio": (
            "snapshot_sha256",
            "decision_at",
            "forecast_artifact_sha256",
            "allocation",
        ),
        "run_backtest": (
            "snapshot_sha256",
            "ranking_report_sha256",
            "model",
            "strategy_metrics",
            "benchmark_metrics",
            "execution_summary",
            "settings",
        ),
    }[name]
    result = {field: data[field] for field in fields}
    if name == "market_features":
        result["assets"] = [
            {"instrument_id": row["instrument_id"], "values": row["values"]}
            for row in data["assets"]
        ]
    if name == "run_backtest":
        result["settings"] = {
            key: value for key, value in data["settings"].items() if key != "calendar"
        }
    return result
