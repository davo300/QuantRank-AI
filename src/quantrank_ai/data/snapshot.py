"""Write deterministic, checksummed exports of stored OHLCV revisions."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from .csv_bars import BAR_COLUMNS, Bar, parse_bar, parse_timestamp, validate_source
from .postgres import snapshot_rows


def _encode(value: object) -> str:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return format(value, "f")
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value, default=_encode, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def export_snapshot(
    dsn: str,
    source: str,
    available_through: datetime,
    ingested_through: datetime,
    output: Path,
) -> dict[str, object]:
    """Export an ordered JSON snapshot and atomically publish it without overwriting."""
    rows = snapshot_rows(dsn, source, available_through, ingested_through)
    return write_snapshot(rows, source, available_through, ingested_through, output)


def write_snapshot(
    rows: list[dict[str, object]],
    source: str,
    available_through: datetime,
    ingested_through: datetime,
    output: Path,
) -> dict[str, object]:
    """Publish ordered, validated snapshot rows using the Phase 1 file format."""

    manifest = {
        "schema_version": 1,
        "price_policy": "unadjusted",
        "source": source,
        "available_through": available_through.astimezone(UTC).isoformat(),
        "ingested_through": ingested_through.astimezone(UTC).isoformat(),
        "revision_count": len(rows),
        "first_session_date": min((row["session_date"] for row in rows), default=None),
        "last_session_date": max((row["session_date"] for row in rows), default=None),
        "rows_sha256": hashlib.sha256(_json_bytes(rows)).hexdigest(),
    }
    payload = _json_bytes({"manifest": manifest, "rows": rows}) + b"\n"
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / "snapshot.json"
        temporary.write_bytes(payload)
        output.hardlink_to(temporary)
    return {
        **manifest,
        "snapshot_sha256": hashlib.sha256(payload).hexdigest(),
    }


@dataclass(frozen=True, slots=True)
class Revision:
    """A validated bar and the timestamp assigned by the database on import."""

    bar: Bar
    ingested_at: datetime


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Validated revision history with source cutoffs and artifact provenance."""

    source: str
    available_through: datetime
    ingested_through: datetime
    sha256: str
    revisions: tuple[Revision, ...]


def read_snapshot(path: Path) -> Snapshot:
    """Validate a Phase 1 export before using it as a research input."""
    return decode_snapshot(path.read_bytes())


def decode_snapshot(payload: bytes) -> Snapshot:
    """Validate the bytes of an exported historical snapshot."""
    document = json.loads(payload)
    if not isinstance(document, dict):
        raise ValueError("expected a snapshot object")
    manifest, rows = document.get("manifest"), document.get("rows")
    if not isinstance(manifest, dict) or not isinstance(rows, list):
        raise ValueError("snapshot requires a manifest object and a rows array")
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
    ):
        raise ValueError("unsupported snapshot schema")
    if manifest.get("price_policy") != "unadjusted":
        raise ValueError("expected an unadjusted Phase 1 snapshot")
    if type(manifest.get("revision_count")) is not int or manifest[
        "revision_count"
    ] != len(rows):
        raise ValueError("snapshot revision count mismatch")
    if manifest.get("rows_sha256") != hashlib.sha256(_json_bytes(rows)).hexdigest():
        raise ValueError("snapshot rows checksum mismatch")

    source = manifest.get("source")
    available = manifest.get("available_through")
    ingested = manifest.get("ingested_through")
    if not all(isinstance(value, str) for value in (source, available, ingested)):
        raise ValueError("snapshot requires a source and both cutoffs")
    validate_source(source)
    available_through, ingested_through = map(parse_timestamp, (available, ingested))
    revisions = []
    seen = set()
    for index, row in enumerate(rows, start=1):
        try:
            revision = _read_revision(row)
            bar = revision.bar
            if (
                bar.available_at > available_through
                or revision.ingested_at > ingested_through
            ):
                raise ValueError("revision exceeds snapshot cutoffs")
            if bar.revision_key in seen:
                raise ValueError("duplicate revision key")
        except ValueError as error:
            raise ValueError(f"snapshot row {index}: {error}") from error
        seen.add(bar.revision_key)
        revisions.append(revision)

    sessions = [revision.bar.session_date.isoformat() for revision in revisions]
    if (manifest.get("first_session_date"), manifest.get("last_session_date")) != (
        min(sessions, default=None),
        max(sessions, default=None),
    ):
        raise ValueError("snapshot session bounds mismatch")
    return Snapshot(
        source,
        available_through,
        ingested_through,
        hashlib.sha256(payload).hexdigest(),
        tuple(revisions),
    )


def _read_revision(row: object) -> Revision:
    if not isinstance(row, dict) or set(row) != {*BAR_COLUMNS, "ingested_at"}:
        raise ValueError("unexpected revision fields")
    volume = row["volume"]
    if type(volume) is not int:
        raise ValueError("snapshot volume must be an integer")
    fields = [row[column] for column in BAR_COLUMNS[:-1]]
    if not all(isinstance(value, str) for value in (*fields, row["ingested_at"])):
        raise ValueError("snapshot dates, prices, and identifiers must be strings")
    return Revision(
        parse_bar([*fields, str(volume)]), parse_timestamp(row["ingested_at"])
    )
