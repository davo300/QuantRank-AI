"""Ask a local tool-calling model to plan a historical research request."""

import argparse
import asyncio
import json
import logging
import os
import sys

import httpx

from .engine import ResearchReport, local_research, run_assistant
from .transport import OllamaPlanner


class EventFormatter(logging.Formatter):
    """Emit operational attributes without prompts or artifact contents."""

    def format(self, record: logging.LogRecord) -> str:
        fields = (
            "run_id",
            "tool",
            "status",
            "error_code",
            "duration_ms",
            "termination",
        )
        return json.dumps(
            {
                "event": record.getMessage(),
                **{
                    field: getattr(record, field)
                    for field in fields
                    if hasattr(record, field)
                },
            }
        )


async def _run(question: str, model: str, deadline: float) -> ResearchReport:
    async with httpx.AsyncClient(
        timeout=deadline, trust_env=False, follow_redirects=False
    ) as client:
        planner = OllamaPlanner(
            client,
            os.environ.get("QUANTRANK_OLLAMA_URL", "http://127.0.0.1:11434"),
            model,
        )
        research = local_research(
            client, os.environ.get("QUANTRANK_RESEARCH_URL", "http://127.0.0.1:8000")
        )
        return await run_assistant(
            question, planner, research, deadline_seconds=deadline
        )


def main() -> int:
    """Write a structured research report to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--model", default=os.environ.get("QUANTRANK_OLLAMA_MODEL"))
    parser.add_argument("--deadline", type=float, default=60)
    args = parser.parse_args()
    if not args.model or not args.model.strip() or len(args.model) > 128:
        parser.error(
            "provide a local tool-calling model via --model or QUANTRANK_OLLAMA_MODEL"
        )
    handler = logging.StreamHandler()
    handler.setFormatter(EventFormatter())
    logger = logging.getLogger("quantrank_ai.assistant")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        report = asyncio.run(_run(args.question, args.model, args.deadline))
    except ValueError as error:
        print(json.dumps({"event": "assistant", "error": str(error)}), file=sys.stderr)
        return 1
    finally:
        logger.removeHandler(handler)
    print(report.model_dump_json())
    return 0 if report.status == "completed" else 2
