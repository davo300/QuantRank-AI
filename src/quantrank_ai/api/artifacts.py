"""Read bounded, operator-managed JSON artifacts by logical ID."""

from hashlib import sha256
from json import loads
from pathlib import Path
from typing import Literal

from quantrank_ai.data.snapshot import Snapshot, decode_snapshot

MAX_ARTIFACT_BYTES = 16 * 1024 * 1024


class ArtifactMissing(Exception):
    """The configured store has no file for this ID."""


class ArtifactInvalid(Exception):
    """An artifact is malformed or incompatible with the requested operation."""


def _read(root: Path, kind: Literal["snapshots", "rankings"], identifier: str) -> bytes:
    candidate = (root / kind / f"{identifier}.json").resolve()
    if candidate.parent != root / kind or not candidate.is_file():
        raise ArtifactMissing
    try:
        with candidate.open("rb") as stream:
            payload = stream.read(MAX_ARTIFACT_BYTES + 1)
    except FileNotFoundError as error:
        raise ArtifactMissing from error
    except OSError as error:
        raise ArtifactInvalid from error
    if len(payload) > MAX_ARTIFACT_BYTES:
        raise ArtifactInvalid
    return payload


def load_snapshot(root: Path, identifier: str) -> Snapshot:
    """Check the snapshot schema, row hash, revisions, and coverage cutoffs."""
    raw = _read(root, "snapshots", identifier)
    try:
        return decode_snapshot(raw)
    except (ValueError, RecursionError) as error:
        raise ArtifactInvalid from error


def load_ranking(root: Path, identifier: str, snapshot: Snapshot) -> tuple[dict, str]:
    """Bind versioned ranking outputs to the exact snapshot that produced them."""
    raw = _read(root, "rankings", identifier)
    try:
        data = loads(raw)
        provenance, config, folds = (
            data[key] for key in ("snapshot", "config", "folds")
        )
        if (
            type(data["schema_version"]) is not int
            or data["schema_version"] != 1
            or not all(isinstance(item, dict) for item in (provenance, config, folds))
            or provenance.get("sha256") != snapshot.sha256
            or provenance.get("source") != snapshot.source
        ):
            raise ValueError("incompatible ranking provenance")
    except (KeyError, TypeError, ValueError, RecursionError) as error:
        raise ArtifactInvalid from error
    return data, sha256(raw).hexdigest()
