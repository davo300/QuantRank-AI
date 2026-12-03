"""Verify the packaged dashboard and research API with staged demo artifacts."""

import argparse
import json
import re
from urllib.request import Request, urlopen


def main() -> None:
    """Check UI assets and a traceable ranking, explanation, allocation, and replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    origin = parser.parse_args().origin.rstrip("/")

    def read(path: str, payload: dict | None = None) -> bytes:
        request = Request(
            origin + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json"} if payload is not None else {},
        )
        with urlopen(request, timeout=30) as response:
            return response.read()

    page = read("/").decode()
    assert "QuantRank AI" in page
    scripts = re.findall(r'src="(/assets/[^"]+\.js)"', page)
    assert scripts and read(scripts[0])
    assert json.loads(read("/health")) == {"status": "ok"}
    rank_input = {
        "snapshot_id": "demo",
        "ranking_id": "demo",
        "model": "ridge",
        "decision_at": "2024-02-07T22:00:00Z",
    }
    ranking = json.loads(read("/v1/rankings", rank_input))
    asset = max(ranking["scores"], key=ranking["scores"].__getitem__)
    explanation = json.loads(
        read("/v1/explanations", {**rank_input, "instrument": asset})
    )
    assert explanation["score"] == ranking["scores"][asset]
    assert explanation["artifact_sha256"] == ranking["artifact_sha256"]
    panel = {
        "snapshot_id": "demo",
        "decision_at": rank_input["decision_at"],
        "session_date": "2024-02-07",
        "venue": "XNYS",
        "benchmark": "MARKET",
        "instruments": ["ALPHA", "BETA", "DELTA", "GAMMA"],
        "rolling_window": 3,
    }
    features = json.loads(read("/v1/features", panel))
    assert features["risk"]["return_count"] == 3
    allocation = json.loads(
        read("/v1/allocations", {**panel, "method": "minimum_variance"})
    )
    assert allocation["allocation"]["status"] == "feasible"
    assert abs(sum(allocation["allocation"]["weights"].values()) - 1) < 1e-7
    replay = json.loads(
        read(
            "/v1/backtests",
            {
                "snapshot_id": "demo",
                "ranking_id": "demo",
                "model": "ridge",
                "start": "2024-02-07",
                "end": "2024-02-14",
                "risk_window": 3,
                "top_k": 2,
            },
        )
    )
    assert replay["snapshot_sha256"] == ranking["snapshot_sha256"]
    assert (
        len(replay["days"]) == 6
        and replay["execution_summary"]["filled_rebalances"] > 0
    )
    print(
        "Dashboard bundle and traceable feature, ranking, explanation, allocation and replay workflow passed."
    )


if __name__ == "__main__":
    main()
