"""Bounded JSON transport for local model and research servers."""

import json
from ipaddress import ip_address

import httpx

MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class TransportError(Exception):
    """A local server failed or supplied an invalid response."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def loopback_url(value: str) -> str:
    """Accept only a literal loopback HTTP origin with no credentials or path."""
    url = httpx.URL(value)
    try:
        local = ip_address(url.host).is_loopback
    except ValueError:
        local = False
    if (
        not local
        or url.scheme != "http"
        or url.username
        or url.password
        or url.path != "/"
        or url.query
        or url.fragment
    ):
        raise ValueError("server URL must be a literal loopback HTTP origin")
    return str(url).rstrip("/")


async def post_json(client: httpx.AsyncClient, url: str, payload: dict) -> dict:
    """Read one successful JSON object under a size cap."""
    try:
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code != 200:
                raise TransportError(f"http_{response.status_code}")
            raw = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                raw.extend(chunk)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise TransportError("response_too_large")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise TransportError("invalid_response")
        return result
    except httpx.TimeoutException as error:
        raise TransportError("timeout") from error
    except httpx.HTTPError as error:
        raise TransportError("server_unavailable") from error
    except (ValueError, RecursionError) as error:
        raise TransportError("invalid_response") from error


class OllamaPlanner:
    """Use a configured local tool-calling model to propose research actions."""

    def __init__(self, client: httpx.AsyncClient, origin: str, model: str) -> None:
        self.client = client
        self.origin = loopback_url(origin)
        self.model = model

    async def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        result = await post_json(
            self.client,
            f"{self.origin}/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "options": {"temperature": 0, "num_predict": 768, "num_ctx": 8192},
            },
        )
        message = result.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise TransportError("invalid_planner_response")
        return message
