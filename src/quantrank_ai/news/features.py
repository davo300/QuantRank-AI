"""Aggregate visible article revisions over a trailing publication-time window."""

from collections import defaultdict
from datetime import datetime, timedelta
from statistics import fmean

from quantrank_ai.features.panel import Clock

from .data import Binding, EntityMap, ScoredNews, ScoredStory, deduplicate

NEWS_FEATURES = ("news_article_count", "news_sentiment_mean", "news_negative_mean")


def _visible(record: Binding | ScoredStory, at: datetime, clock: Clock) -> bool:
    return record.available_at <= at and (clock == "source" or record.ingested_at <= at)


def _key(value: str) -> str:
    return " ".join(value.casefold().split())


class NewsFeatures:
    """Immutable news inputs with a venue-specific, point-in-time entity resolver."""

    def __init__(
        self, news: ScoredNews, mappings: EntityMap, venue: str, hours: int
    ) -> None:
        if type(hours) is not int or not 1 <= hours <= 24 * 30:
            raise ValueError("news lookback must be an integer from 1 to 720 hours")
        self.checkpoint_available_at = news.checkpoint.available_at
        self.stories = deduplicate(news.stories)
        self.window = timedelta(hours=hours)
        self.bindings: dict[str, list[Binding]] = defaultdict(list)
        for binding in mappings.bindings:
            if binding.venue == venue:
                self.bindings[_key(binding.entity)].append(binding)

    def _resolve(
        self, entity: str, story: ScoredStory, at: datetime, clock: Clock
    ) -> str | None:
        matching = [
            binding
            for binding in self.bindings.get(_key(entity), [])
            if _visible(binding, at, clock)
            and binding.effective_from <= story.published_at
            and (
                binding.effective_until is None
                or story.published_at < binding.effective_until
            )
        ]
        if not matching:
            return None
        latest = max(binding.available_at for binding in matching)
        instruments = {
            binding.instrument_id
            for binding in matching
            if binding.available_at == latest
        }
        if len(instruments) != 1:
            raise ValueError("ambiguous point-in-time entity mapping")
        return instruments.pop()

    def at(
        self,
        when: datetime,
        instruments: tuple[str, ...],
        clock: Clock,
    ) -> dict[str, tuple[float | None, ...]]:
        """Produce counts and sentiment means without treating no news as neutral."""
        if when.utcoffset() is None or clock not in ("source", "ingested"):
            raise ValueError(
                "news features require a timezone-aware decision and valid clock"
            )
        if self.checkpoint_available_at > when:
            raise ValueError("sentiment checkpoint was unavailable at the decision")
        earliest = when - self.window
        visible: dict[tuple[str, str], ScoredStory] = {}
        for row in self.stories:
            if earliest < row.published_at <= when and _visible(row, when, clock):
                key = row.source, row.article_id
                if key not in visible or visible[key].available_at < row.available_at:
                    visible[key] = row
        scores = defaultdict(list)
        universe = set(instruments)
        for row in visible.values():
            related = {
                self._resolve(entity, row, when, clock) for entity in row.entities
            }
            for instrument in related & universe:
                scores[instrument].append(row.sentiment)
        result = {}
        for instrument in instruments:
            mentions = scores[instrument]
            result[instrument] = (
                float(len(mentions)),
                fmean(score.positive - score.negative for score in mentions)
                if mentions
                else None,
                fmean(score.negative for score in mentions) if mentions else None,
            )
        return result
