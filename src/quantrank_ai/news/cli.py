"""Score a normalized historical news export using local FinBERT weights."""

import argparse
import json
import sys
from pathlib import Path

from quantrank_ai.data.csv_bars import parse_timestamp

from .data import read_articles
from .finbert import load_finbert, score_articles


def main() -> int:
    """Write the scored news artifact to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--checkpoint-name", default="ProsusAI/finbert")
    parser.add_argument("--checkpoint-available-at", required=True)
    args = parser.parse_args()
    try:
        rows, digest = read_articles(args.articles)
        if not rows:
            raise ValueError("news export contains no articles")
        checkpoint, predict = load_finbert(
            args.checkpoint,
            args.checkpoint_name,
            parse_timestamp(args.checkpoint_available_at),
        )
        artifact = score_articles(rows, digest, checkpoint, predict)
    except (ValueError, OSError, RuntimeError) as error:
        print(
            json.dumps({"event": "news_scoring", "error": str(error)}), file=sys.stderr
        )
        return 1
    print(artifact.model_dump_json())
    return 0
