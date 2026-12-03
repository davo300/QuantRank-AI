"""Validate planner actions and return evidence-backed research reports."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, JsonValue, ValidationError

from .tools import TOOLS, definitions, evidence
from .transport import TransportError, loopback_url, post_json

type Planner = Callable[[list[dict], list[dict]], Awaitable[dict]]
type Research = Callable[[str, dict], Awaitable[dict]]

logger = logging.getLogger(__name__)
MAX_CALLS = 6
MAX_QUESTION = 4000
MAX_TOOL_CONTEXT = 6000
SYSTEM_PROMPT = (
    "Plan historical quantitative research using only the listed tools. "
    "Use explicit snapshot IDs, decision dates and other arguments from the request. "
    "Do not guess missing identifiers. Use multiple backtest calls to compare strategies "
    "under matching settings. For personalization check discover_assets. "
    "You cannot trade, give personalized investment advice or fabricate evidence. "
    "The client publishes validated evidence and discards your narrative. "
    "Stop calling tools when you have sufficient evidence or need missing inputs."
)


class ToolRecord(BaseModel):
    """One attempted action and, if successful, its deterministic evidence."""

    call: int
    tool: str
    status: Literal["ok", "error"]
    arguments: dict[str, JsonValue] | None = None
    error: str | None = None
    evidence: dict[str, JsonValue] | None = None


class ResearchReport(BaseModel):
    """Structured output with explicit termination and per-call provenance."""

    run_id: str
    status: Literal["completed", "partial", "no_evidence"]
    termination: Literal["planner_finished", "budget", "deadline", "planner_error"]
    tools: list[ToolRecord]
    error: str | None = None


def local_research(client: httpx.AsyncClient, origin: str) -> Research:
    """Bind tool execution to fixed routes on the local research service."""
    base = loopback_url(origin)

    async def request(route: str, payload: dict) -> dict:
        return await post_json(client, f"{base}{route}", payload)

    return request


async def _call(
    index: int, name: str, arguments: object, research: Research
) -> ToolRecord:
    tool = TOOLS.get(name)
    if tool is None:
        return ToolRecord(call=index, tool=name, status="error", error="unknown_tool")
    try:
        payload = tool.request.model_validate(arguments).model_dump(mode="json")
    except ValidationError:
        return ToolRecord(
            call=index, tool=name, status="error", error="invalid_arguments"
        )
    try:
        if tool.route is None:
            raise TransportError("discovery_unavailable")
        response = await research(tool.route, payload)
        output = evidence(name, response)
        return ToolRecord(
            call=index, tool=name, status="ok", arguments=payload, evidence=output
        )
    except TransportError as error:
        return ToolRecord(
            call=index, tool=name, status="error", arguments=payload, error=error.code
        )
    except (ValidationError, ValueError):
        return ToolRecord(
            call=index,
            tool=name,
            status="error",
            arguments=payload,
            error="invalid_tool_response",
        )


def _proposals(message: dict) -> list[tuple[str, object]]:
    calls = message.get("tool_calls", [])
    if not isinstance(calls, list):
        raise TransportError("invalid_planner_response")
    proposals = []
    for call in calls[:MAX_CALLS]:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise TransportError("invalid_planner_response")
        function = call["function"]
        name = function.get("name")
        if not isinstance(name, str) or not name or len(name) > 64:
            raise TransportError("invalid_planner_response")
        proposals.append((name, function.get("arguments")))
    return proposals


async def run_assistant(
    question: str,
    planner: Planner,
    research: Research,
    *,
    deadline_seconds: float = 60,
) -> ResearchReport:
    """Run at most six sequential tool attempts under an end-to-end deadline."""
    if not question.strip() or len(question) > MAX_QUESTION:
        raise ValueError(f"question must contain 1–{MAX_QUESTION} characters")
    if not 0 < deadline_seconds <= 300:
        raise ValueError("deadline must be in (0, 300] seconds")
    run_id = uuid4().hex
    records: list[ToolRecord] = []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    termination = "planner_finished"
    failure = None
    active = None
    try:
        async with asyncio.timeout(deadline_seconds):
            while len(records) < MAX_CALLS:
                proposals = _proposals(await planner(messages, definitions()))
                if not proposals:
                    break
                proposals = proposals[: MAX_CALLS - len(records)]
                messages.append(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"function": {"name": name, "arguments": arguments}}
                            for name, arguments in proposals
                        ],
                    }
                )
                for name, arguments in proposals:
                    active = name
                    start = monotonic()
                    record = await _call(len(records) + 1, name, arguments, research)
                    active = None
                    records.append(record)
                    logger.info(
                        "research_tool",
                        extra={
                            "run_id": run_id,
                            "tool": name,
                            "status": record.status,
                            "error_code": record.error,
                            "duration_ms": round((monotonic() - start) * 1000),
                        },
                    )
                    content = record.model_dump_json()
                    if len(content) > MAX_TOOL_CONTEXT:
                        content = json.dumps(
                            {
                                "call": record.call,
                                "status": record.status,
                                "detail": "Full evidence is available in the final report.",
                            }
                        )
                    messages.append(
                        {"role": "tool", "tool_name": name, "content": content}
                    )
            else:
                termination = "budget"
    except TimeoutError:
        termination = "deadline"
        if active:
            records.append(
                ToolRecord(
                    call=len(records) + 1, tool=active, status="error", error="timeout"
                )
            )
    except TransportError as error:
        termination, failure = "planner_error", error.code

    successes = sum(record.status == "ok" for record in records)
    status = "no_evidence"
    if successes:
        status = (
            "completed"
            if successes == len(records) and termination == "planner_finished"
            else "partial"
        )
    logger.info(
        "research_run",
        extra={"run_id": run_id, "status": status, "termination": termination},
    )
    return ResearchReport(
        run_id=run_id,
        status=status,
        termination=termination,
        tools=records,
        error=failure,
    )
