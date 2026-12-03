"""Exercise news availability, entity mapping, revision, and score contracts."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from quantrank_ai.data.csv_bars import parse_timestamp
from quantrank_ai.news.data import (
    Article,
    Binding,
    Checkpoint,
    EntityMap,
    Sentiment,
    read_articles,
)
from quantrank_ai.news.features import NewsFeatures
from quantrank_ai.news.finbert import score_articles


def _at(hour: int) -> datetime:
    return parse_timestamp(f"2024-01-02T{hour:02d}:00:00Z")


def test_news_revisions_entity_aliases_and_both_availability_clocks(
    tmp_path: Path,
) -> None:
    raw = {
        "source": "fixture",
        "article_id": "one",
        "published_at": _at(12),
        "available_at": _at(13),
        "ingested_at": _at(15),
        "entities": [" A Corp ", "A"],
        "text": "Positive fixture",
    }
    first = Article(**raw)
    corrected = Article(
        **{
            **raw,
            "available_at": _at(16),
            "ingested_at": _at(18),
            "entities": ["A"],
            "text": "Negative correction",
        }
    )
    path = tmp_path / "news.jsonl"
    path.write_text(
        "\n".join(row.model_dump_json() for row in (corrected, first, first))
    )
    rows, digest = read_articles(path)
    assert rows == (first, corrected)
    news = score_articles(
        rows,
        digest,
        Checkpoint(name="fixture", available_at=_at(0), sha256="a" * 64, runtime={}),
        lambda texts: [
            Sentiment(positive=0.8, neutral=0.1, negative=0.1)
            if value.startswith("Positive")
            else Sentiment(positive=0.1, neutral=0.1, negative=0.8)
            for value in texts
        ],
    )
    assert "Positive fixture" not in news.model_dump_json()
    binding = Binding(
        entity="A",
        instrument_id="ALPHA",
        venue="XNYS",
        effective_from=_at(0),
        available_at=_at(14),
        ingested_at=_at(15),
    )
    alias = binding.model_copy(update={"entity": "a corp"})
    features = NewsFeatures(
        news, EntityMap(schema_version=1, bindings=(binding, alias)), "XNYS", 8
    )
    assert features.at(_at(13), ("ALPHA",), "source")["ALPHA"] == (0, None, None)
    assert features.at(_at(14), ("ALPHA", "OTHER"), "source")["ALPHA"] == pytest.approx(
        (1, 0.7, 0.1)
    )
    assert features.at(_at(14), ("ALPHA",), "ingested")["ALPHA"] == (0, None, None)
    assert features.at(_at(16), ("ALPHA",), "source")["ALPHA"] == pytest.approx(
        (1, -0.7, 0.8)
    )
    assert features.at(_at(16), ("ALPHA",), "ingested")["ALPHA"] == pytest.approx(
        (1, 0.7, 0.1)
    )
    assert features.at(_at(20), ("ALPHA",), "source")["ALPHA"] == (0, None, None)
    conflict = corrected.model_copy(update={"text": "Conflict"})
    path.write_text("\n".join(row.model_dump_json() for row in (corrected, conflict)))
    with pytest.raises(ValueError, match="conflicting"):
        read_articles(path)


def test_validation_rejects_future_checkpoint_and_malformed_inputs(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"text": "Insufficient fields"}))
    with pytest.raises(ValueError, match="line 1"):
        read_articles(path)
    with pytest.raises(ValueError, match="sum"):
        Sentiment(positive=0.5, neutral=0.5, negative=0.5)
    checkpoint = Checkpoint(
        name="fixture", available_at=_at(17), sha256="a" * 64, runtime={}
    )
    news = score_articles((), "b" * 64, checkpoint, lambda _: [])
    features = NewsFeatures(news, EntityMap(schema_version=1, bindings=()), "XNYS", 24)
    with pytest.raises(ValueError, match="checkpoint was unavailable"):
        features.at(_at(16), ("ALPHA",), "source")
