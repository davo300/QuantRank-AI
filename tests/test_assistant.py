"""Evaluate bounded tool selection and numerical grounding with scripted planners."""

import asyncio
import json

import httpx
import pytest

from quantrank_ai.assistant.engine import local_research, run_assistant
from quantrank_ai.assistant.transport import OllamaPlanner, TransportError, loopback_url

REQUEST = {
    "snapshot_id": "demo",
    "ranking_id": "demo",
    "model": "ridge",
    "decision_at": "2024-02-07T22:00:00Z",
}
RESULT = {
    "artifact_sha256": "rank-sha",
    "snapshot_sha256": "snapshot-sha",
    "model": "ridge",
    "fold": "test",
    "decision_at": REQUEST["decision_at"],
    "session": "2024-02-07",
    "fit_cutoff": REQUEST["decision_at"],
    "horizon_sessions": 1,
    "scores": {"ALPHA": 0.0125},
    "return_forecasts": {"ALPHA": 0.0125},
}


def _proposal(name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def test_native_model_protocol_and_grounded_report() -> None:
    paths = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        payload = json.loads(request.content)
        if request.url.path == "/v1/rankings":
            assert payload["model"] == "ridge"
            return httpx.Response(200, json=RESULT)
        assert request.url.path == "/api/chat" and payload["stream"] is False
        assert {item["function"]["name"] for item in payload["tools"]} == {
            "market_features",
            "rank_assets",
            "allocate_portfolio",
            "run_backtest",
            "discover_assets",
            "explain_ranking",
        }
        if payload["messages"][-1]["role"] == "user":
            return httpx.Response(
                200, json={"message": _proposal("rank_assets", REQUEST)}
            )
        assert payload["messages"][-1]["role"] == "tool"
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "I fabricated 909%."},
            },
        )

    async def evaluate() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            planner = OllamaPlanner(client, "http://127.0.0.1:11434", "fixture-model")
            report = await run_assistant(
                "Read the dated ranking for the demo.",
                planner,
                local_research(client, "http://127.0.0.1:8000"),
            )
        assert report.status == "completed"
        assert report.tools[0].evidence["return_forecasts"]["ALPHA"] == 0.0125
        assert report.tools[0].evidence["artifact_sha256"] == "rank-sha"
        assert "909%" not in report.model_dump_json()

    asyncio.run(evaluate())
    assert paths == ["/api/chat", "/v1/rankings", "/api/chat"]


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("trade", {}, "unknown_tool"),
        ("rank_assets", {"snapshot_id": "../private"}, "invalid_arguments"),
        ("discover_assets", {}, "discovery_unavailable"),
        ("rank_assets", REQUEST, "http_404"),
    ],
)
def test_tool_failures_produce_no_evidence(
    name: str, arguments: dict, expected: str
) -> None:
    async def planner(messages: list[dict], _tools: list[dict]) -> dict:
        return {} if messages[-1]["role"] == "tool" else _proposal(name, arguments)

    async def research(route: str, _payload: dict) -> dict:
        assert expected == "http_404" and route == "/v1/rankings"
        raise TransportError("http_404")

    report = asyncio.run(run_assistant("Run a historical check.", planner, research))
    assert report.status == "no_evidence"
    assert report.tools[0].error == expected
    assert report.tools[0].evidence is None


def test_call_budget_and_deadline() -> None:
    async def planner(_messages: list[dict], _tools: list[dict]) -> dict:
        return _proposal("rank_assets", REQUEST)

    async def success(_route: str, _payload: dict) -> dict:
        return RESULT

    limited = asyncio.run(run_assistant("Repeat.", planner, success))
    assert limited.termination == "budget"
    assert limited.status == "partial" and len(limited.tools) == 6

    async def slow(_route: str, _payload: dict) -> dict:
        await asyncio.sleep(10)
        return RESULT

    timed = asyncio.run(run_assistant("Wait.", planner, slow, deadline_seconds=0.02))
    assert timed.termination == "deadline"
    assert timed.status == "no_evidence" and timed.tools[0].error == "timeout"


def test_invalid_response_is_never_evidence() -> None:
    async def planner(messages: list[dict], _tools: list[dict]) -> dict:
        return (
            {} if messages[-1]["role"] == "tool" else _proposal("rank_assets", REQUEST)
        )

    async def invalid(_route: str, _payload: dict) -> dict:
        return {**RESULT, "scores": {"ALPHA": float("inf")}}

    report = asyncio.run(run_assistant("Read ranks.", planner, invalid))
    assert report.tools[0].error == "invalid_tool_response"
    assert report.status == "no_evidence"


@pytest.mark.parametrize(
    "value",
    [
        "https://example.com",
        "http://localhost",
        "http://127.0.0.1/a",
        "http://user@127.0.0.1",
    ],
)
def test_transport_rejects_nonlocal_or_nonorigin_urls(value: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        loopback_url(value)
