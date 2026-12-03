"""Validate revision-aware news exports and timestamped entity bindings."""

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

from quantrank_ai.data.csv_bars import parse_timestamp

type Identifier = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
type Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
type Probability = Annotated[FiniteFloat, Field(ge=0, le=1)]


def _timestamp(value: object) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    if not isinstance(value, datetime):
        raise ValueError("timestamp must include an explicit UTC offset")
    return value


type Timestamp = Annotated[AwareDatetime, BeforeValidator(_timestamp)]
type Instrument = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Story(Record):
    source: Identifier
    article_id: Identifier
    published_at: Timestamp
    available_at: Timestamp
    ingested_at: Timestamp
    entities: Annotated[tuple[Identifier, ...], Field(max_length=30)]

    @model_validator(mode="after")
    def check_timing(self) -> Self:
        if not self.published_at <= self.available_at <= self.ingested_at:
            raise ValueError("publication, availability and ingestion must be in order")
        return self


class Article(Story):
    text: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)
    ]


class Sentiment(Record):
    positive: Probability
    neutral: Probability
    negative: Probability

    @model_validator(mode="after")
    def check_sum(self) -> Self:
        if abs(self.positive + self.neutral + self.negative - 1) > 1e-6:
            raise ValueError("sentiment probabilities must sum to one")
        return self


class ScoredStory(Story):
    sentiment: Sentiment


class Checkpoint(Record):
    name: Identifier
    available_at: Timestamp
    sha256: Digest
    runtime: dict[str, str]


class ScoredNews(Record):
    schema_version: Literal[1] = 1
    articles_sha256: Digest
    checkpoint: Checkpoint
    stories: tuple[ScoredStory, ...]


class Binding(Record):
    entity: Identifier
    instrument_id: Instrument
    venue: Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]{4}$")]
    effective_from: Timestamp
    effective_until: Timestamp | None = None
    available_at: Timestamp
    ingested_at: Timestamp

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        if self.ingested_at < self.available_at or (
            self.effective_until is not None
            and self.effective_until <= self.effective_from
        ):
            raise ValueError("invalid entity binding interval or ingestion time")
        return self


class EntityMap(Record):
    schema_version: Literal[1]
    bindings: tuple[Binding, ...]


def deduplicate[T: Story](rows: tuple[T, ...]) -> tuple[T, ...]:
    """Collapse identical revisions and reject conflicting rows or publication dates."""
    by_revision: dict[tuple[str, str, datetime], T] = {}
    publication = {}
    for row in rows:
        article = row.source, row.article_id
        key = (*article, row.available_at)
        if publication.setdefault(article, row.published_at) != row.published_at:
            raise ValueError("publication time changed across article revisions")
        if by_revision.setdefault(key, row) != row:
            raise ValueError("conflicting article revision")
    return tuple(by_revision[key] for key in sorted(by_revision))


def read_articles(path: Path) -> tuple[tuple[Article, ...], str]:
    """Read a normalized JSONL news export and retain its exact input hash."""
    payload = path.read_bytes()
    rows = []
    for number, line in enumerate(payload.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(Article.model_validate_json(line))
        except ValueError as error:
            raise ValueError(f"invalid news record on line {number}") from error
    return deduplicate(tuple(rows)), hashlib.sha256(payload).hexdigest()
