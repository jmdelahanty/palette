"""What each training run read: where it was recorded, where it is now, and its exact bytes.

One ``training_run_inputs`` row per input of a training run (migration 083).
``recorded_path`` is the path the run's own manifest or config named, kept
verbatim even when that store is gone (for example ``/nvme1`` on ws1).
``current_path`` is where the same input lives now, and ``tree_sha256`` is an
exact digest of it (``palette.tree_sha256.path_size_content.v1``: relative
path, size and bytes of every file). That digest is physical: it proves
identical bytes and does not survive rechunking or recompression.

An input that can no longer be found is recorded as ``absent``, with what was
searched, rather than left out: a run whose training data is gone says so.

``tree_sha256`` is the digest named by ``digest_schema_id``; not every schema
is a content digest. ``palette.locator_only_sha256.v1`` holds only the hash of
the resolved path (``file_count`` and ``byte_count`` 0) for a present input
whose training-time digest was never recorded. Queries for identical bytes,
including through ``idx_training_run_inputs_tree_sha256``, must filter on
``digest_schema_id``.

Rows are written once. A changed input is a different input, never an update
of this row, so :func:`insert` refuses an existing ``(run_id, role,
input_key)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import sqlite3
from typing import Any, Mapping, Optional

from fisheye.shared.training_selection_digest import TRAINING_SELECTION_DIGEST_SCHEMA_ID
from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID

TABLE = "training_run_inputs"
ROLE_MERGED_TRAINING_ZARR = "merged_training_zarr"
# Promptable mask models (fisheye.registry.promptable_mask_models): the
# checkpoint fine-tuning started from, one row per training-set dataset id,
# and any training data that is not a registered per-recording store.
ROLE_BASE_WEIGHTS = "base_weights"
ROLE_TRAINING_STORE = "training_store"
ROLE_TRAINING_DATA_EXPORT = "training_data_export"
ROLES = frozenset({
    ROLE_MERGED_TRAINING_ZARR, ROLE_BASE_WEIGHTS, ROLE_TRAINING_STORE, ROLE_TRAINING_DATA_EXPORT,
})
PRESENT = "present"
ABSENT = "absent"
# One file: tree_sha256 holds the SHA-256 of the file's bytes, file_count is 1
# and byte_count its size.
FILE_DIGEST_SCHEMA_ID = "palette.file_sha256.v1"
# No content identity: tree_sha256 is the registry's canonical locator hash of
# current_path (sha256 of the resolved path), file_count and byte_count are 0.
# It records that the input exists at that path and nothing about its bytes;
# used for an input whose training-time digest was never recorded.
LOCATOR_ONLY_DIGEST_SCHEMA_ID = "palette.locator_only_sha256.v1"
DIGEST_SCHEMA_IDS = frozenset({
    TREE_DIGEST_SCHEMA_ID, FILE_DIGEST_SCHEMA_ID, LOCATOR_ONLY_DIGEST_SCHEMA_ID,
    TRAINING_SELECTION_DIGEST_SCHEMA_ID,
})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    run_id TEXT NOT NULL REFERENCES training_runs(run_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    input_key TEXT NOT NULL,
    recorded_path TEXT,
    current_path TEXT,
    presence TEXT NOT NULL CHECK (presence IN ('{PRESENT}', '{ABSENT}')),
    digest_schema_id TEXT,
    tree_sha256 TEXT,
    file_count INTEGER,
    byte_count INTEGER,
    evidence_json TEXT,
    recorded_by TEXT NOT NULL,
    recorded_utc TEXT NOT NULL,
    PRIMARY KEY (run_id, role, input_key),
    CHECK (
        (presence = '{PRESENT}' AND current_path IS NOT NULL AND digest_schema_id IS NOT NULL
         AND tree_sha256 IS NOT NULL AND file_count IS NOT NULL AND byte_count IS NOT NULL)
        OR
        (presence = '{ABSENT}' AND current_path IS NULL AND tree_sha256 IS NULL)
    )
);
"""
# The index serves "which runs read these exact bytes?" lookups. Since the
# locator-only schema, tree_sha256 holds two kinds of value: content digests
# (tree, file, training-selection) and locator-only path hashes, which say
# nothing about bytes. Any same-bytes query must also filter on
# digest_schema_id (exclude palette.locator_only_sha256.v1, and compare only
# digests of one schema). The SQL text is unchanged so existing registries and
# new ones keep the same definition.
CREATE_INDEX_SQL = (
    f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_tree_sha256 ON {TABLE}(tree_sha256);"
)


class TrainingRunInputError(ValueError):
    """A training-run input record is malformed or already exists."""


@dataclass(frozen=True)
class TrainingRunInput:
    run_id: str
    role: str
    input_key: str
    recorded_path: Optional[str]
    current_path: Optional[str]
    presence: str
    digest_schema_id: Optional[str]
    tree_sha256: Optional[str]
    file_count: Optional[int]
    byte_count: Optional[int]
    recorded_by: str
    recorded_utc: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.run_id or not self.input_key or not self.recorded_by or not self.recorded_utc:
            raise TrainingRunInputError("run_id, input_key, recorded_by and recorded_utc are required")
        if self.role not in ROLES:
            raise TrainingRunInputError(f"unknown role {self.role!r}")
        if self.presence == PRESENT:
            if not self.current_path:
                raise TrainingRunInputError("a present input needs current_path")
            if self.digest_schema_id not in DIGEST_SCHEMA_IDS:
                raise TrainingRunInputError(f"unknown digest schema {self.digest_schema_id!r}")
            if not isinstance(self.tree_sha256, str) or not _SHA256.fullmatch(self.tree_sha256):
                raise TrainingRunInputError("tree_sha256 must be 64 lowercase hex characters")
            if self.file_count is None or self.byte_count is None:
                raise TrainingRunInputError("a present input needs file_count and byte_count")
            if self.digest_schema_id == FILE_DIGEST_SCHEMA_ID and self.file_count != 1:
                raise TrainingRunInputError(f"a {FILE_DIGEST_SCHEMA_ID} input is one file")
            if self.digest_schema_id == LOCATOR_ONLY_DIGEST_SCHEMA_ID and (self.file_count, self.byte_count) != (0, 0):
                raise TrainingRunInputError(f"a {LOCATOR_ONLY_DIGEST_SCHEMA_ID} input hashes no bytes")
        elif self.presence == ABSENT:
            if self.current_path is not None or self.tree_sha256 is not None:
                raise TrainingRunInputError("an absent input has no current_path or digest")
        else:
            raise TrainingRunInputError(f"presence must be {PRESENT!r} or {ABSENT!r}")

    def as_row(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "role": self.role,
            "input_key": self.input_key,
            "recorded_path": self.recorded_path,
            "current_path": self.current_path,
            "presence": self.presence,
            "digest_schema_id": self.digest_schema_id,
            "tree_sha256": self.tree_sha256,
            "file_count": self.file_count,
            "byte_count": self.byte_count,
            "evidence_json": json.dumps(dict(self.evidence), sort_keys=True),
            "recorded_by": self.recorded_by,
            "recorded_utc": self.recorded_utc,
        }


def table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (TABLE,)
    ).fetchone()
    return row is not None


def insert(conn: sqlite3.Connection, item: TrainingRunInput) -> None:
    """Record one input. Refuses an existing row; never updates one."""

    item.validate()
    existing = conn.execute(
        f"SELECT 1 FROM {TABLE} WHERE run_id = ? AND role = ? AND input_key = ?",
        (item.run_id, item.role, item.input_key),
    ).fetchone()
    if existing is not None:
        raise TrainingRunInputError(
            f"{TABLE} already records {item.role}/{item.input_key} for {item.run_id!r}"
        )
    row = item.as_row()
    columns = ", ".join(row)
    placeholders = ", ".join(f":{name}" for name in row)
    conn.execute(f"INSERT INTO {TABLE} ({columns}) VALUES ({placeholders})", row)


def recorded_keys(conn: sqlite3.Connection) -> set[tuple[str, str, str]]:
    if not table_exists(conn):
        return set()
    return {
        (str(run_id), str(role), str(key))
        for run_id, role, key in conn.execute(f"SELECT run_id, role, input_key FROM {TABLE}")
    }


__all__ = [
    "ABSENT",
    "CREATE_INDEX_SQL",
    "CREATE_TABLE_SQL",
    "DIGEST_SCHEMA_IDS",
    "FILE_DIGEST_SCHEMA_ID",
    "LOCATOR_ONLY_DIGEST_SCHEMA_ID",
    "PRESENT",
    "ROLES",
    "ROLE_BASE_WEIGHTS",
    "ROLE_MERGED_TRAINING_ZARR",
    "ROLE_TRAINING_DATA_EXPORT",
    "ROLE_TRAINING_STORE",
    "TABLE",
    "TrainingRunInput",
    "TrainingRunInputError",
    "insert",
    "recorded_keys",
    "table_exists",
]
