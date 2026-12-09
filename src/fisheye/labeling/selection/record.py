"""The selection record: which rows were chosen, from what, by which rules.

A record is evidence of how rows were chosen. It is not an authority: it does
not approve a label, make a run selector-eligible, or admit anything to
training.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fisheye.shared.json_safety import strict_json_dumps
from fisheye.shared.system_metadata import get_git_info
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

SELECTION_RECORD_SCHEMA_ID = "palette.labeling.row_selection"
SELECTION_RECORD_SCHEMA_VERSION = 1

# Not part of the digest: two runs of the same selection differ only here.
_UNDIGESTED_KEYS = ("selection_digest", "provenance")


def selection_digest(record: Mapping[str, Any]) -> str:
    return canonical_json_sha256(
        {key: value for key, value in record.items() if key not in _UNDIGESTED_KEYS}
    )


def seal_selection_record(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Add the schema header, digest and producer provenance to ``payload``."""

    record = {
        "schema_id": SELECTION_RECORD_SCHEMA_ID,
        "schema_version": SELECTION_RECORD_SCHEMA_VERSION,
        **{key: value for key, value in payload.items() if key not in _UNDIGESTED_KEYS},
    }
    git = get_git_info()
    return {
        **record,
        "selection_digest": selection_digest(record),
        "provenance": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "producer_commit": git.get("commit_hash"),
            "producer_dirty": git.get("is_dirty"),
        },
    }


def validate_selection_record(record: object) -> dict[str, Any]:
    """Return ``record`` if it is a sealed, untampered selection record."""

    if not isinstance(record, Mapping):
        raise ValueError("A selection record must be a JSON object.")
    if record.get("schema_id") != SELECTION_RECORD_SCHEMA_ID:
        raise ValueError("Not a labeling row-selection record.")
    if record.get("schema_version") != SELECTION_RECORD_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported selection record version {record.get('schema_version')!r}."
        )
    if selection_digest(record) != record.get("selection_digest"):
        raise ValueError("Selection record digest mismatch.")
    rows = record.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("A selection record must list its rows.")
    picked = [row.get("source_row") for row in rows if isinstance(row, Mapping)]
    if len(picked) != len(rows) or any(type(row) is not int for row in picked):
        raise ValueError("Every selected row needs an integer source_row.")
    if picked != sorted(set(picked)):
        raise ValueError("Selected rows must be unique and ascending.")
    return dict(record)


def write_selection_record(record: Mapping[str, Any], path: str | Path) -> Path:
    """Write a validated record to ``path``; an existing file is never replaced."""

    validate_selection_record(record)
    output = Path(path).expanduser().resolve()
    # strict_json_dumps refuses NaN and non-JSON values; the reload only indents.
    text = json.dumps(json.loads(strict_json_dumps(record)), indent=1, sort_keys=True)
    # Exclusive create: a second writer fails instead of replacing the record.
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return output


def read_selection_record(path: str | Path) -> dict[str, Any]:
    return validate_selection_record(
        json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    )
