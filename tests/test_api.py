"""Exercise research endpoints against on-disk snapshot and ranking artifacts."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quantrank_ai.api.app import create_app
from quantrank_ai.data.csv_bars import parse_timestamp, read_bars
from quantrank_ai.data.snapshot import export_snapshot

EARLY = "2024-01-04T22:00:00Z"
LATE = "2024-01-05T22:00:00Z"
PANEL = {
    "snapshot_id": "fixture",
    "decision_at": EARLY,
    "session_date": "2024-01-04",
    "venue": "XNYS",
    "benchmark": "MARKET",
    "instruments": ["ALPHA", "BETA"],
    "rolling_window": 2,
    "momentum_windows": [2],
}
RANKING = {"snapshot_id": "fixture", "ranking_id": "fixture", "model": "ridge"}
REPLAY = {
    **RANKING,
    "start": "2024-01-04",
    "end": "2024-01-05",
    "top_k": 1,
    "risk_window": 2,
}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "rankings").mkdir()
    cutoff = parse_timestamp(LATE)
    bars = read_bars(Path(__file__).parent / "fixtures" / "feature_bars.csv")
    rows = [{**asdict(bar), "ingested_at": cutoff} for bar in bars]
    monkeypatch.setattr("quantrank_ai.data.snapshot.snapshot_rows", lambda *_: rows)
    metadata = export_snapshot(
        "unused", "fixture", cutoff, cutoff, tmp_path / "snapshots/fixture.json"
    )
    fold = {
        "fit_cutoff": EARLY,
        "latest_training_label_available_at": "2024-01-03T22:00:00Z",
        "evaluation_dates": [
            {
                "session": at[:10],
                "decision_at": at,
                "outcomes": {"ALPHA": {"value": 999}},
                "models": {
                    "ridge": {
                        "scores": {"ALPHA": 1, "BETA": 0},
                        "return_forecasts": {"ALPHA": 0.01, "BETA": 0.02},
                    },
                    "momentum": {
                        "scores": {"ALPHA": 1, "BETA": 0},
                        "return_forecasts": None,
                    },
                },
            }
            for at in (EARLY, LATE)
        ],
    }
    report = {
        "schema_version": 1,
        "snapshot": {"source": "fixture", "sha256": metadata["snapshot_sha256"]},
        "config": {
            "venue": "XNYS",
            "benchmark": "MARKET",
            "clock": "source",
            "test_from": EARLY,
            "horizon": 1,
            "sessions": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        },
        "folds": {"test": fold},
    }
    (tmp_path / "rankings/fixture.json").write_text(json.dumps(report))
    return tmp_path


def test_research_routes_and_openapi(store: Path) -> None:
    with TestClient(create_app(store)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert "/v1/backtests" in client.get("/openapi.json").json()["paths"]
        features = client.post("/v1/features", json=PANEL)
        assert features.status_code == 200
        assert features.json()["risk"]["instruments"] == ["ALPHA", "BETA"]
        rank = client.post("/v1/rankings", json={**RANKING, "decision_at": EARLY})
        assert rank.status_code == 200
        assert rank.json()["return_forecasts"]["ALPHA"] == 0.01
        assert "outcomes" not in rank.json()
        allocation = client.post(
            "/v1/allocations",
            json={
                **PANEL,
                "method": "mean_variance",
                "forecast": {"ranking_id": "fixture", "model": "ridge"},
            },
        )
        assert allocation.status_code == 200, allocation.text
        assert allocation.json()["allocation"]["status"] == "feasible"
        assert (
            allocation.json()["forecast_artifact_sha256"]
            == rank.json()["artifact_sha256"]
        )
        backtest = client.post("/v1/backtests", json=REPLAY)
        assert backtest.status_code == 200, backtest.text
        assert backtest.json()["execution_summary"]["filled_rebalances"] == 1


def test_bad_requests_and_artifacts_have_explicit_status(store: Path) -> None:
    with TestClient(create_app(store)) as client:
        assert (
            client.post(
                "/v1/features", json={**PANEL, "snapshot_id": "../fixture"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/features", json={**PANEL, "decision_at": EARLY[:-1]}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/features", json={**PANEL, "snapshot_id": "missing"}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/rankings",
                json={
                    **RANKING,
                    "model": "missing",
                    "decision_at": EARLY,
                },
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/allocations",
                json={
                    **PANEL,
                    "method": "mean_variance",
                    "forecast": {"ranking_id": "fixture", "model": "momentum"},
                },
            ).status_code
            == 422
        )
        raw = json.dumps(REPLAY)[:-1] + ', "fee_bps": NaN}'
        assert (
            client.post(
                "/v1/backtests",
                content=raw,
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )

        path = store / "rankings/fixture.json"
        report = json.loads(path.read_text())
        report["snapshot"]["sha256"] = "wrong"
        path.write_text(json.dumps(report))
        assert client.post("/v1/backtests", json=REPLAY).status_code == 409
        (store / "snapshots/fixture.json").write_text("{")
        assert client.post("/v1/features", json=PANEL).status_code == 409


def test_explanation_checks_score_and_regenerates_grounded_text(store: Path) -> None:
    from quantrank_ai.ranking.explain import feature_digest

    path = store / "rankings/fixture.json"
    report = json.loads(path.read_text())
    report["config"]["feature_names"] = ["momentum_2"]
    report["explanations"] = {
        "model": "ridge",
        "fold": "test",
        "method": "permutation_shap",
        "fits": {
            EARLY: {
                "training_sha256": "training",
                "background_sha256": "background",
                "background_score": 0.4,
            }
        },
        "rows": [
            {
                "instrument": "ALPHA",
                "decision_at": EARLY,
                "fit_cutoff": EARLY,
                "units": "simple_return",
                "score": 1,
                "base_value": 0.4,
                "feature_sha256": feature_digest(["momentum_2"], [0.2], [1.0]),
                "features": [
                    {
                        "feature": "momentum_2",
                        "value": 0.2,
                        "transformed_value": 1.0,
                        "contribution": 0.6,
                    }
                ],
                "summary": "Fabricated prose",
            }
        ],
    }
    path.write_text(json.dumps(report))
    request = {**RANKING, "decision_at": EARLY, "instrument": "ALPHA"}
    with TestClient(create_app(store)) as client:
        response = client.post("/v1/explanations", json=request)
        assert response.status_code == 200, response.text
        assert "momentum_2 raised" in response.json()["summary"]
        assert "Fabricated prose" not in response.text
        assert (
            client.post(
                "/v1/explanations", json={**request, "instrument": "BETA"}
            ).status_code
            == 404
        )
        report["explanations"]["rows"][0]["features"][0]["transformed_value"] = 0.0
        path.write_text(json.dumps(report))
        assert client.post("/v1/explanations", json=request).status_code == 409


def test_dashboard_assistant_routes_through_same_app(
    store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QUANTRANK_OLLAMA_MODEL", raising=False)
    with TestClient(create_app(store)) as client:
        assert client.get("/v1/assistant").json() == {"enabled": False}
        assert (
            client.post("/v1/assistant", json={"question": "Get ranks"}).status_code
            == 503
        )

    class Planner:
        def __init__(self, _client, _origin: str, _model: str) -> None:
            pass

        async def __call__(self, messages: list[dict], _tools: list[dict]) -> dict:
            if messages[-1]["role"] == "tool":
                return {"role": "assistant", "content": "Finished"}
            return {
                "tool_calls": [
                    {
                        "function": {
                            "name": "rank_assets",
                            "arguments": {**RANKING, "decision_at": EARLY},
                        }
                    }
                ]
            }

    monkeypatch.setenv("QUANTRANK_OLLAMA_MODEL", "fixture")
    monkeypatch.setattr("quantrank_ai.api.app.OllamaPlanner", Planner)
    with TestClient(create_app(store)) as client:
        assert client.get("/v1/assistant").json() == {"enabled": True}
        response = client.post("/v1/assistant", json={"question": "Get ranks"})
        assert response.status_code == 200, response.text
        assert (
            response.json()["tools"][0]["evidence"]["return_forecasts"]["ALPHA"] == 0.01
        )
