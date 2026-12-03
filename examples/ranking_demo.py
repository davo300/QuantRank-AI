"""Create a synthetic OHLCV fixture and its predeclared ranking experiment."""

import argparse
import csv
import json
from datetime import date, timedelta
from pathlib import Path


def main() -> None:
    """Write reproducible demo inputs to a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 1, 8))
    parser.add_argument("--with-news", action="store_true")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True)
    start = args.start
    holidays = {date(2024, 1, 15), date(2024, 2, 19)}
    sessions = [
        session.isoformat()
        for offset in range(50)
        if (session := start + timedelta(days=offset)).weekday() < 5
        and session not in holidays
    ][:30]
    instruments = ["ALPHA", "BETA", "GAMMA", "DELTA"]
    with (output / "bars.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            "instrument_id venue currency session_date event_at available_at open high low close volume".split()
        )
        for i, session in enumerate(sessions):
            for j, instrument in enumerate(["MARKET", *instruments]):
                close = 90 + 8 * j + i + ((i + 2 * j) * (j + 1) % 13)
                volume = 1000 + (i * (j + 3) % 17) * 100
                writer.writerow(
                    [
                        instrument,
                        "XNYS",
                        "USD",
                        session,
                        f"{session}T21:00:00Z",
                        f"{session}T21:05:00Z",
                        close,
                        close,
                        close,
                        close,
                        volume,
                    ]
                )
    specification = {
        "venue": "XNYS",
        "benchmark": "MARKET",
        "sessions": sessions,
        "decisions": [
            {
                "session": session,
                "at": f"{session}T22:00:00Z",
                "instruments": instruments,
            }
            for session in sessions[3:27]
        ],
        "validation_from": f"{sessions[13]}T22:00:00Z",
        "test_from": f"{sessions[21]}T22:00:00Z",
        "rolling_window": 3,
        "momentum_windows": [1, 3],
        "feature_names": [
            "momentum_1",
            "momentum_3",
            "rolling_volatility",
            "volume_ratio",
            "market_beta",
            "relative_strength_3",
        ],
        "momentum_window": 3,
        "horizon": 2,
        "top_k": 2,
        "seed": 42,
        "clock": "source",
    }
    (output / "experiment.json").write_text(
        json.dumps(specification, indent=2) + "\n", encoding="utf-8"
    )

    if args.with_news:
        _news(output, sessions, instruments)


def _news(output: Path, sessions: list[str], instruments: list[str]) -> None:
    headlines = (
        "The company reported stronger earnings and raised its full-year outlook.",
        "The company warned that operating losses had widened.",
        "The company announced the date of its annual general meeting.",
    )
    with (output / "news.jsonl").open("w", encoding="utf-8") as stream:
        for i, session in enumerate(sessions):
            for j, instrument in enumerate(instruments):
                if (i + j) % 3 == 0:
                    stream.write(
                        json.dumps(
                            {
                                "source": "synthetic",
                                "article_id": f"{session}-{instrument}",
                                "text": headlines[
                                    (i * 3 + j + i // 3) % len(headlines)
                                ],
                                "entities": [instrument],
                                "published_at": f"{session}T20:00:00Z",
                                "available_at": f"{session}T20:05:00Z",
                                "ingested_at": f"{session}T20:06:00Z",
                            }
                        )
                        + "\n"
                    )
    known = f"{sessions[0]}T00:00:00Z"
    (output / "entities.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bindings": [
                    {
                        "entity": instrument,
                        "instrument_id": instrument,
                        "venue": "XNYS",
                        "effective_from": known,
                        "available_at": known,
                        "ingested_at": known,
                    }
                    for instrument in instruments
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
