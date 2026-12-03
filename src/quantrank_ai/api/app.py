"""FastAPI transport for deterministic historical research operations."""

import asyncio
import logging
import os
from math import fsum, isclose
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from quantrank_ai.assistant.engine import ResearchReport, local_research, run_assistant
from quantrank_ai.assistant.transport import OllamaPlanner
from quantrank_ai.backtest.engine import run_backtest
from quantrank_ai.backtest.replay import replay_inputs
from quantrank_ai.data.csv_bars import parse_timestamp
from quantrank_ai.data.snapshot import Snapshot
from quantrank_ai.features.panel import FeatureConfig, FeaturePanel, compute_panel
from quantrank_ai.portfolio.allocation import (
    AllocationConfig,
    ExpectedReturns,
    RiskInput,
    allocate,
)
from quantrank_ai.ranking.explain import feature_digest, summarize_contributions

from .artifacts import ArtifactInvalid, ArtifactMissing, load_ranking, load_snapshot
from .schemas import (
    AllocationRequest,
    AllocationResponse,
    AssistantAvailability,
    AssistantRequest,
    BacktestRequest,
    BacktestResponse,
    ExplanationRequest,
    ExplanationResponse,
    HealthResponse,
    PanelRequest,
    RankingRequest,
    RankingResponse,
)

logger = logging.getLogger(__name__)


def _panel(snapshot: Snapshot, request: PanelRequest) -> FeaturePanel:
    return compute_panel(
        snapshot,
        decision_at=request.decision_at,
        session_date=request.session_date,
        venue=request.venue,
        benchmark=request.benchmark,
        instruments=tuple(request.instruments),
        clock=request.clock,
        config=FeatureConfig(request.rolling_window, tuple(request.momentum_windows)),
    )


def _ranking(
    root: Path,
    snapshot: Snapshot,
    request: RankingRequest,
) -> tuple[RankingResponse, dict]:
    report, digest = load_ranking(root, request.ranking_id, snapshot)
    try:
        fold = report["folds"][request.fold]
        dates = [
            row
            for row in fold["evaluation_dates"]
            if parse_timestamp(row["decision_at"]) == request.decision_at
        ]
        if not dates:
            raise ArtifactMissing
        if len(dates) != 1:
            raise ArtifactInvalid
        row = dates[0]
        fit = parse_timestamp(row.get("fit_cutoff", fold["fit_cutoff"]))
        fits = [
            item
            for item in fold.get("fits", [fold])
            if parse_timestamp(item["fit_cutoff"]) == fit
        ]
        config = report["config"]
        latest = (
            fits[0]["latest_training_label_available_at"] if len(fits) == 1 else None
        )
        if (
            len(fits) != 1
            or fit > request.decision_at
            or (latest is not None and parse_timestamp(latest) >= fit)
            or not parse_timestamp(config[f"{request.fold}_from"])
            <= request.decision_at
            <= snapshot.available_through
            or (
                request.fold == "validation"
                and request.decision_at >= parse_timestamp(config["test_from"])
            )
            or (
                config["clock"] == "ingested"
                and request.decision_at > snapshot.ingested_through
            )
        ):
            raise ArtifactInvalid
        if request.model not in row["models"]:
            raise ArtifactMissing
        model = row["models"][request.model]
        response = RankingResponse(
            artifact_sha256=digest,
            snapshot_sha256=snapshot.sha256,
            model=request.model,
            fold=request.fold,
            decision_at=request.decision_at,
            session=row["session"],
            fit_cutoff=fit,
            horizon_sessions=config["horizon"],
            scores=model["scores"],
            return_forecasts=model["return_forecasts"],
        )
        if (
            response.return_forecasts is not None
            and response.return_forecasts.keys() != response.scores.keys()
        ):
            raise ArtifactInvalid
        return response, report
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ArtifactInvalid from error


def create_app(artifact_root: Path | None = None) -> FastAPI:
    """Create a local-only research app backed by an operator-managed artifact directory."""
    root = (
        artifact_root
        or Path(os.environ.get("QUANTRANK_ARTIFACT_ROOT", "artifacts/api"))
    ).resolve()
    app = FastAPI(title="QuantRank AI Research API", version="1.0.0")

    @app.exception_handler(RequestValidationError)
    async def validation(
        _request: Request, error: RequestValidationError
    ) -> JSONResponse:
        details = [
            {key: item[key] for key in ("loc", "msg", "type")}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(ArtifactMissing)
    async def missing(request: Request, _error: ArtifactMissing) -> JSONResponse:
        logger.info("research_artifact_missing", extra={"route": request.url.path})
        return JSONResponse(
            status_code=404,
            content={"detail": "Artifact, decision, or model unavailable"},
        )

    @app.exception_handler(ArtifactInvalid)
    async def invalid(request: Request, _error: ArtifactInvalid) -> JSONResponse:
        logger.warning("research_artifact_invalid", extra={"route": request.url.path})
        return JSONResponse(
            status_code=409, content={"detail": "Artifact is malformed or incompatible"}
        )

    @app.get("/health")
    def health() -> HealthResponse:
        """Report process liveness."""
        return HealthResponse()

    @app.post("/v1/features")
    def features(request: PanelRequest) -> FeaturePanel:
        """Build a point-in-time panel and aligned risk estimates."""
        snapshot = load_snapshot(root, request.snapshot_id)
        try:
            return _panel(snapshot, request)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/v1/rankings")
    def rankings(request: RankingRequest) -> RankingResponse:
        """Serve a dated ranking without exposing future outcomes or evaluation metrics."""
        snapshot = load_snapshot(root, request.snapshot_id)
        response, _ = _ranking(root, snapshot, request)
        return response

    @app.post("/v1/explanations")
    def explanations(request: ExplanationRequest) -> ExplanationResponse:
        """Serve a dated SHAP explanation bound to the exact recorded score."""
        snapshot = load_snapshot(root, request.snapshot_id)
        ranking, report = _ranking(root, snapshot, request)
        artifact = report.get("explanations")
        if artifact is None:
            raise ArtifactMissing
        try:
            if artifact["model"] != request.model or artifact["fold"] != request.fold:
                raise ArtifactMissing
            rows = [
                row
                for row in artifact["rows"]
                if row["instrument"] == request.instrument
                and parse_timestamp(row["decision_at"]) == request.decision_at
            ]
            if not rows or request.instrument not in ranking.scores:
                raise ArtifactMissing
            if len(rows) != 1:
                raise ArtifactInvalid
            row = rows[0]
            fit = artifact["fits"][row["fit_cutoff"]]
            response = ExplanationResponse.model_validate(
                {
                    **row,
                    "summary": "",
                    "method": artifact["method"],
                    "artifact_sha256": ranking.artifact_sha256,
                    "snapshot_sha256": snapshot.sha256,
                    "model": request.model,
                    "fold": request.fold,
                    "training_sha256": fit["training_sha256"],
                    "background_sha256": fit["background_sha256"],
                }
            )
            contributions = [
                (item.feature, item.contribution) for item in response.features
            ]
            expected_units = (
                "simple_return"
                if ranking.return_forecasts is not None
                else "ranking_margin"
            )
            digest = feature_digest(
                (item.feature for item in response.features),
                (item.value for item in response.features),
                (item.transformed_value for item in response.features),
            )
            if (
                response.feature_sha256 != digest
                or response.units != expected_units
                or response.fit_cutoff != ranking.fit_cutoff
                or [name for name, _ in contributions]
                != report["config"]["feature_names"]
                or not isclose(
                    response.score,
                    ranking.scores[request.instrument],
                    rel_tol=1e-7,
                    abs_tol=1e-10,
                )
                or not isclose(
                    response.base_value,
                    fit["background_score"],
                    rel_tol=1e-7,
                    abs_tol=1e-10,
                )
                or not isclose(
                    response.base_value + fsum(v for _, v in contributions),
                    response.score,
                    rel_tol=1e-7,
                    abs_tol=1e-10,
                )
            ):
                raise ArtifactInvalid
            return response.model_copy(
                update={"summary": summarize_contributions(contributions)}
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ArtifactInvalid from error

    @app.post("/v1/allocations")
    def allocations(request: AllocationRequest) -> AllocationResponse:
        """Construct a hypothetical portfolio using dated risk and optional return forecasts."""
        snapshot = load_snapshot(root, request.snapshot_id)
        try:
            panel = _panel(snapshot, request)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        risk = panel.risk
        if set(risk.instruments) != set(request.instruments):
            raise HTTPException(
                status_code=422, detail="Requested assets require complete aligned risk"
            )
        covariance = RiskInput(
            tuple(risk.instruments),
            tuple(map(tuple, risk.covariance)),
            request.decision_at,
        )
        forecast = None
        digest = None
        if request.forecast:
            ranking, ranking_report = _ranking(
                root,
                snapshot,
                RankingRequest(
                    snapshot_id=request.snapshot_id,
                    decision_at=request.decision_at,
                    **request.forecast.model_dump(),
                ),
            )
            config = ranking_report["config"]
            if ranking.session != request.session_date or any(
                config.get(key) != getattr(request, key)
                for key in ("venue", "benchmark", "clock")
            ):
                raise ArtifactInvalid
            values = ranking.return_forecasts
            if values is None or not set(risk.instruments) <= values.keys():
                raise HTTPException(
                    status_code=422,
                    detail="Model must forecast returns for the allocation universe",
                )
            forecast = ExpectedReturns(
                {name: values[name] for name in risk.instruments},
                ranking.fit_cutoff,
                ranking.horizon_sessions,
                f"ranking:{ranking.model}",
            )
            digest = ranking.artifact_sha256
        try:
            result = allocate(
                covariance,
                request.method,
                config=AllocationConfig(**request.settings.model_dump()),
                expected_returns=forecast,
                previous_weights=request.previous_weights,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return AllocationResponse(
            snapshot_sha256=snapshot.sha256,
            decision_at=request.decision_at,
            forecast_artifact_sha256=digest,
            allocation=result,
        )

    @app.post("/v1/backtests")
    def backtests(request: BacktestRequest) -> BacktestResponse:
        """Replay held-out ranks on their original snapshot over a bounded window."""
        snapshot = load_snapshot(root, request.snapshot_id)
        report, digest = load_ranking(root, request.ranking_id, snapshot)
        try:
            settings, signals, model = replay_inputs(
                report,
                request.model_dump(mode="json", exclude={"ranking_id", "snapshot_id"}),
            )
        except (AttributeError, KeyError, TypeError) as error:
            raise ArtifactInvalid from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if sum(
            settings.start <= day <= settings.end for day in settings.calendar
        ) > 252 or any(len(signal.scores) > 100 for signal in signals):
            raise HTTPException(
                status_code=422,
                detail="Replay exceeds 252 sessions or 100 scored assets per signal",
            )
        try:
            result = run_backtest(snapshot, settings, signals)
        except (ValueError, TypeError, ArithmeticError) as error:
            raise HTTPException(
                status_code=422, detail="Replay inputs cannot be simulated"
            ) from error
        return BacktestResponse.model_validate(
            {
                **result,
                "ranking_report_sha256": digest,
                "model": model,
            }
        )

    model = os.environ.get("QUANTRANK_OLLAMA_MODEL", "").strip()
    assistant_lock = asyncio.Lock()

    @app.get("/v1/assistant")
    def assistant_availability() -> AssistantAvailability:
        """Expose whether the operator configured a local planner."""
        return AssistantAvailability(enabled=bool(model))

    @app.post("/v1/assistant")
    async def assistant(request: AssistantRequest) -> ResearchReport:
        """Run the bounded assistant, dispatching research tools within this app."""
        if not model:
            raise HTTPException(
                status_code=503, detail="Local Ollama model is not configured"
            )
        if assistant_lock.locked():
            raise HTTPException(
                status_code=429, detail="Another assistant request is active"
            )
        async with assistant_lock:
            async with (
                httpx.AsyncClient(timeout=60, trust_env=False) as planner_client,
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app)
                ) as research_client,
            ):
                try:
                    planner = OllamaPlanner(
                        planner_client,
                        os.environ.get(
                            "QUANTRANK_OLLAMA_URL", "http://127.0.0.1:11434"
                        ),
                        model,
                    )
                    research = local_research(research_client, "http://127.0.0.1")
                    return await run_assistant(request.question, planner, research)
                except ValueError as error:
                    raise HTTPException(
                        status_code=503, detail="Local planner configuration is invalid"
                    ) from error

    dashboard_root = os.environ.get("QUANTRANK_DASHBOARD_ROOT")
    if dashboard_root:
        app.mount(
            "/", StaticFiles(directory=dashboard_root, html=True), name="dashboard"
        )

    return app


app = create_app()
