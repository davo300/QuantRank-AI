"""Parse and validate normalized, unadjusted daily equity bars."""

import csv
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

BAR_COLUMNS = (
    "instrument_id",
    "venue",
    "currency",
    "session_date",
    "event_at",
    "available_at",
    "open",
    "high",
    "low",
    "close",
    "volume",
)


@dataclass(frozen=True, slots=True)
class Bar:
    """A source revision of a daily bar, with prices in the declared currency."""

    instrument_id: str
    venue: str
    currency: str
    session_date: date
    event_at: datetime
    available_at: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int

    @property
    def revision_key(self) -> tuple[str, str, date, datetime]:
        """Identify the revision within a source."""
        return self.instrument_id, self.venue, self.session_date, self.available_at


def parse_timestamp(value: str) -> datetime:
    """Parse a timestamp with an explicit UTC offset and normalize it to UTC."""
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-5][0-9])",
        value,
    ):
        raise ValueError(
            "expected an ISO timestamp with seconds and an explicit offset"
        )
    try:
        return datetime.fromisoformat(value).astimezone(UTC)
    except OverflowError as error:
        raise ValueError("timestamp outside the supported UTC range") from error


def validate_source(source: str) -> None:
    """Require a stable source identifier for the imported dataset."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", source):
        raise ValueError("invalid source identifier")


def _price(value: str) -> Decimal:
    if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,8})?", value):
        raise ValueError("prices require up to 12 integral and 8 fractional digits")
    price = Decimal(value)
    if price <= 0:
        raise ValueError("prices must be positive")
    return price


def parse_bar(row: list[str]) -> Bar:
    """Validate fields in BAR_COLUMNS order and normalize timestamps."""
    instrument, venue, currency, session, event, available, op, hi, lo, cl, volume = row
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}", instrument):
        raise ValueError("invalid instrument_id")
    if not re.fullmatch(r"[A-Z0-9]{4}", venue):
        raise ValueError("venue must be a four-character market identifier")
    if not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError("currency must be a three-letter uppercase code")
    session_date = date.fromisoformat(session)
    if session != session_date.isoformat():
        raise ValueError("session_date must use YYYY-MM-DD")
    event_at, available_at = parse_timestamp(event), parse_timestamp(available)
    if available_at < event_at:
        raise ValueError("available_at precedes event_at")
    opening, high, low, close = map(_price, (op, hi, lo, cl))
    if low > min(opening, close) or high < max(opening, close):
        raise ValueError("OHLC prices fall outside the low/high bounds")
    if not re.fullmatch(r"[0-9]{1,19}", volume) or int(volume) > 2**63 - 1:
        raise ValueError("volume must be a nonnegative 64-bit integer")
    return Bar(
        instrument,
        venue,
        currency,
        session_date,
        event_at,
        available_at,
        opening,
        high,
        low,
        close,
        int(volume),
    )


def read_bars(path: Path) -> list[Bar]:
    """Reject malformed files and conflicting duplicates before writing anything."""
    bars: dict[tuple[str, str, date, datetime], Bar] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            if len(header) != len(BAR_COLUMNS) or set(header) != set(BAR_COLUMNS):
                raise ValueError("unexpected OHLCV header")
            indices = [header.index(column) for column in BAR_COLUMNS]
            for row in reader:
                if not row:
                    continue
                if len(row) != len(BAR_COLUMNS):
                    raise ValueError("unexpected number of fields")
                bar = parse_bar([row[index].strip() for index in indices])
                if bars.setdefault(bar.revision_key, bar) != bar:
                    raise ValueError("conflicting values for the same revision")
        except (ValueError, csv.Error) as error:
            raise ValueError(f"CSV line {reader.line_num}: {error}") from error
    if not bars:
        raise ValueError("CSV contains no bars")
    return [bars[key] for key in sorted(bars)]
