"""SQLite store for recording-level web labeling assignments and tasks."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import checkpoint_store as _checkpoint_store
from . import peer_review as _peer_review
from .task_assignee_sql import (
    TASK_ASSIGNEE_COLUMNS_SQL as _TASK_ASSIGNEE_COLUMNS_SQL,
    TASK_ASSIGNEE_SQL as _TASK_ASSIGNEE_SQL,
    TASK_ASSIGNMENT_STATUS_SQL as _TASK_ASSIGNMENT_STATUS_SQL,
)


STORE_ENV_VAR = "PALETTE_LABELING_STORE_PATH"
DEFAULT_STORE_PATH = "~/.palette/labeling_work.sqlite"
# v9: CHECK constraints on task, checkpoint, and Apply receipt state columns.
SCHEMA_VERSION = 9
LABELING_USER_ROLES = ("labeler", "operator", "admin")
LABELING_USER_STATUSES = ("active", "inactive")
ADMIN_REVIEW_STATES = (
    "pending",
    "accepted_as_is",
    "accepted_with_corrections",
    "needs_revision",
    "rejected",
)
LABELER_START_TASK_STATES = ("pending", "in_progress")
# A task whose run was replaced by a newer review version. It is read-only:
# no checkpoint may be staged or claimed for Apply, and labeler views hide it.
TASK_SUPERSEDED_STATE = "superseded"
# Session client label of carry_forward_tail_keypoints; its checkpoints are
# the rows carried forward from an earlier review version.
CARRY_FORWARD_SESSION_CLIENT_LABEL = "carry_forward_tail_keypoints"
# ``blocked`` is a non-startable task that is not finished.
TASK_STATES = (*LABELER_START_TASK_STATES, "blocked", "complete", TASK_SUPERSEDED_STATE)
# A task that still has work in it. Rules about who may hold a task, and about
# two tasks covering the same rows, apply to these states only.
OPEN_TASK_STATES = (*LABELER_START_TASK_STATES, "blocked")

# Who a task belongs to is defined once, in task_assignee_sql.
# upsert_task: leave a task's own assignee as it is.
KEEP_TASK_ASSIGNEE = object()


def _sql_in(column: str, values: Sequence[str]) -> str:
    quoted = ", ".join("'" + value.replace("'", "''") + "'" for value in values)
    return f"CHECK ({column} IN ({quoted}))"


def _state_checks() -> dict[str, tuple[str, ...]]:
    """The CHECK clause each state-bearing table must carry, by table.

    Built from the same constants the code validates against, so the
    database and the application cannot disagree about a state domain.
    """

    return {
        "labeling_tasks": (_sql_in("state", TASK_STATES),),
        "labeling_session_checkpoints": (
            _sql_in("state", _checkpoint_store.CHECKPOINT_STATES),
        ),
        "labeling_checkpoint_apply_receipts": (
            _sql_in("state", _checkpoint_store.APPLY_RECEIPT_STATES),
            _sql_in("secondary_effects_state", _checkpoint_store.APPLY_EFFECTS_STATES),
        ),
    }


def _enforce_state_checks(conn: sqlite3.Connection) -> list[str]:
    """Rebuild any state-bearing table that lacks its CHECK constraints.

    SQLite cannot add a constraint in place, so each table is rebuilt with
    its current definition plus the CHECK clauses (SQLite's documented
    rebuild procedure): copy rows, drop, rename, recreate its indexes, all in
    one transaction with a foreign-key check before commit. Refuses, changing
    nothing, if any existing row has an out-of-domain state. Returns the
    tables rebuilt.
    """

    domains = {
        "labeling_tasks": {"state": TASK_STATES},
        "labeling_session_checkpoints": {"state": _checkpoint_store.CHECKPOINT_STATES},
        "labeling_checkpoint_apply_receipts": {
            "state": _checkpoint_store.APPLY_RECEIPT_STATES,
            "secondary_effects_state": _checkpoint_store.APPLY_EFFECTS_STATES,
        },
    }
    pending = []
    for table, clauses in _state_checks().items():
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?;", (table,)
        ).fetchone()
        if sql is not None and not all(clause in str(sql[0]) for clause in clauses):
            pending.append((table, str(sql[0]), clauses))
    if not pending:
        return []
    violations = {}
    for table, _sql, _clauses in pending:
        for column, allowed in domains[table].items():
            placeholders = ", ".join("?" for _ in allowed)
            rows = conn.execute(
                f'SELECT {column}, COUNT(*) FROM "{table}" '
                f"WHERE {column} IS NULL OR {column} NOT IN ({placeholders}) GROUP BY {column};",
                tuple(allowed),
            ).fetchall()
            if rows:
                violations[f"{table}.{column}"] = {str(row[0]): int(row[1]) for row in rows}
    if violations:
        raise RuntimeError(
            "Labeling store has state values outside their allowed sets; fix them before "
            f"upgrading to schema {SCHEMA_VERSION}: {violations}"
        )
    # The rebuild recreates tables and indexes only. A trigger or view on a
    # rebuilt table would be dropped or left dangling, so refuse instead.
    names = [table for table, _sql, _clauses in pending]
    dependents = [
        f"{row[0]} {row[1]}"
        for row in conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE type IN ('trigger', 'view');"
        )
        if row[2] in names or any(re.search(rf"\b{name}\b", str(row[3] or "")) for name in names)
    ]
    if dependents:
        raise RuntimeError(
            f"Cannot upgrade to schema {SCHEMA_VERSION}: triggers or views depend on "
            f"tables being rebuilt ({', '.join(dependents)}); drop or migrate them first."
        )
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for table, sql, clauses in pending:
                columns = [
                    str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table}");')
                ]
                indexes = [
                    str(row[0])
                    for row in conn.execute(
                        "SELECT sql FROM sqlite_master WHERE type = 'index' "
                        "AND tbl_name = ? AND sql IS NOT NULL;",
                        (table,),
                    )
                ]
                body = sql[sql.index("(") + 1 : sql.rindex(")")].rstrip()
                rebuilt = f'CREATE TABLE "{table}__v9" ({body},\n    ' + ",\n    ".join(clauses) + "\n)"
                conn.execute(rebuilt)
                column_list = ", ".join(f'"{name}"' for name in columns)
                conn.execute(
                    f'INSERT INTO "{table}__v9" ({column_list}) SELECT {column_list} FROM "{table}";'
                )
                conn.execute(f'DROP TABLE "{table}";')
                conn.execute(f'ALTER TABLE "{table}__v9" RENAME TO "{table}";')
                for index_sql in indexes:
                    conn.execute(index_sql)
            broken = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if broken:
                raise RuntimeError(f"Foreign key check failed after rebuild: {len(broken)} rows")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")
    return [table for table, _sql, _clauses in pending]


def _require_task_state(value: str) -> str:
    if value not in TASK_STATES:
        raise ValueError(f"Unknown task state {value!r}; expected one of {', '.join(TASK_STATES)}.")
    return value
USER_SUMMARY_REDACT_ABSOLUTE_PATH_RE = re.compile(r"(?<![\w])(?:/[^\s,;:'\"<>]+)+")
USER_SUMMARY_REDACT_ZARR_TOKEN_RE = re.compile(r"(?<![\w./-])[\w./-]*\.zarr(?:[/\w.-]*)?")
USER_SUMMARY_SAFE_LOCAL_URL_PATHS = ("/work", "/datasets", "/identity")
USER_SUMMARY_SAFE_LOCAL_URL_PREFIXES = ("/api/sessions/",)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_store_path() -> Path:
    return Path(os.environ.get(STORE_ENV_VAR, DEFAULT_STORE_PATH)).expanduser()


def _json_dumps(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _json_loads(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _row_to_dict(row: sqlite3.Row | Mapping[str, object]) -> dict[str, object]:
    out = dict(row)
    for key in ("scope_json", "target_json", "before_json", "after_json", "payload_json", "metadata_json"):
        if key in out:
            decoded = _json_loads(out.get(key))
            out[key[:-5] if key.endswith("_json") else key] = decoded
            out.pop(key, None)
    return out


def session_checkpoint_snapshot_row_sha256(
    checkpoint: Mapping[str, object],
) -> str:
    """Return the store-owned digest for one immutable checkpoint snapshot row."""

    return _checkpoint_store.compatible_snapshot_row_sha256(checkpoint)


def _is_user_summary_sensitive_key(key: object) -> bool:
    text = str(key).strip().lower()
    return (
        text in {
            "scope",
            "scope_json",
            "zarr_path",
            "registry_path",
            "review_proxy_manifest",
            "analysis_zarr",
            "training_zarr",
            "promote_training_zarr",
        }
        or text.endswith("_path")
        or text.endswith("_zarr")
    )


def _is_user_summary_safe_local_url(value: str) -> bool:
    text = value.strip()
    if text != value:
        return False
    if ".zarr" in text:
        return False
    if any(ch.isspace() for ch in text):
        return False
    if text.startswith(USER_SUMMARY_SAFE_LOCAL_URL_PREFIXES):
        return True
    return any(
        text == path or text.startswith(f"{path}?") or text.startswith(f"{path}#") or text.startswith(f"{path}/")
        for path in USER_SUMMARY_SAFE_LOCAL_URL_PATHS
    )


def _redact_user_summary_value(value: object) -> object:
    if isinstance(value, Mapping):
        redacted_fields: list[str] = []
        out: dict[str, object] = {}
        for key, item in value.items():
            key_text = str(key)
            if _is_user_summary_sensitive_key(key):
                redacted_fields.append(key_text)
                continue
            out[key_text] = _redact_user_summary_value(item)
        if redacted_fields:
            out["redacted_fields"] = sorted(set(redacted_fields))
        return out
    if isinstance(value, list):
        return [_redact_user_summary_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_user_summary_value(item) for item in value]
    if isinstance(value, str):
        if _is_user_summary_safe_local_url(value):
            return value
        redacted = USER_SUMMARY_REDACT_ABSOLUTE_PATH_RE.sub("[redacted_path]", value)
        redacted = USER_SUMMARY_REDACT_ZARR_TOKEN_RE.sub("[redacted_zarr_path]", redacted)
        return redacted
    return value


def _redact_user_summary_row(row: Mapping[str, object]) -> dict[str, object]:
    redacted = _redact_user_summary_value(row)
    assert isinstance(redacted, dict)
    return redacted


def _no_open_task_summary(recording: Mapping[str, object]) -> tuple[str, str] | None:
    if int(recording.get("startable_task_count") or 0) > 0:
        return None
    total = int(recording.get("total_task_count") or 0)
    complete = int(recording.get("complete_task_count") or 0)
    incomplete = int(recording.get("incomplete_task_count") or 0)
    if total > 0 and complete >= total:
        return (
            "all_tasks_complete",
            "All tasks for this recording are complete. Ask the operator before reopening or continuing work.",
        )
    if incomplete > 0:
        return (
            "non_startable_task_state",
            "This recording has assigned tasks, but none are in a startable labeling state. Ask the operator to inspect task state before labeling.",
        )
    if total > 0:
        return (
            "no_open_tasks_in_current_summary",
            "This recording is assigned to you, but no open tasks are currently available. Ask the operator to inspect the batch if you expected work here.",
        )
    return (
        "tasks_not_generated",
        "This recording is assigned to you, but no browser-labeling tasks have been generated yet. If you expected work here, ask the operator to generate tasks or inspect the batch.",
    )


def _normalize_optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


@dataclass(frozen=True)
class SessionLease:
    session_id: str
    task_id: str
    recording_id: str
    user: str
    expires_at_utc: str
    superseded_session_ids: tuple[str, ...] = ()


class LabelingStore(AbstractContextManager["LabelingStore"]):
    """Small sidecar store for web labeling assignment state.

    This deliberately lives outside the main Palette registry schema for the
    first slice. It can be merged into registry migrations later once the task
    model stabilizes.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else default_store_path()
        self._conn: sqlite3.Connection | None = None
        self._local = threading.local()
        self._connection_lock = threading.RLock()
        self._connections: set[sqlite3.Connection] = set()
        self._initialize_lock = threading.RLock()
        self._initialized = False
        self._closed = False

    @property
    def conn(self) -> sqlite3.Connection:
        with self._connection_lock:
            if self._closed:
                raise RuntimeError("LabelingStore is closed.")
            if str(self.path) == ":memory:":
                if self._conn is None:
                    self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
                    self._conn.row_factory = sqlite3.Row
                    self._conn.execute("PRAGMA foreign_keys = ON;")
                    self._conn.execute("PRAGMA busy_timeout = 30000;")
                return self._conn
            conn = getattr(self._local, "conn", None)
            if conn is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute("PRAGMA busy_timeout = 30000;")
                self._connections.add(conn)
                self._local.conn = conn
            return conn

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[override]
        self.close()

    def close(self) -> None:
        with self._initialize_lock:
            with self._connection_lock:
                if self._closed:
                    return
                self._closed = True
                if self._conn is not None:
                    self._conn.close()
                    self._conn = None
                for conn in self._connections:
                    conn.close()
                self._connections.clear()
                if hasattr(self._local, "conn"):
                    delattr(self._local, "conn")

    def close_thread_connection(self) -> None:
        """Close only the current request/thread's file-backed connection."""

        if str(self.path) == ":memory:":
            return
        with self._connection_lock:
            conn = getattr(self._local, "conn", None)
            if conn is None:
                return
            delattr(self._local, "conn")
            self._connections.discard(conn)
            conn.close()

    def backup_to(self, destination: str | Path, *, overwrite: bool = False) -> dict[str, object]:
        """Write a SQLite-consistent backup of the sidecar store."""

        self.initialize()
        backup_path = Path(destination).expanduser()
        if backup_path.exists() and not overwrite:
            raise FileExistsError(f"Backup destination already exists: {backup_path}")
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        if backup_path.exists() and overwrite:
            backup_path.unlink()
        with self._connection_lock:
            with sqlite3.connect(str(backup_path)) as backup_conn:
                self.conn.backup(backup_conn)
        return {
            "source_path": str(self.path),
            "backup_path": str(backup_path),
            "overwrite": bool(overwrite),
        }

    def initialize(self) -> None:
        if self._closed:
            raise RuntimeError("LabelingStore is closed.")
        if self._initialized:
            return
        with self._initialize_lock:
            if self._initialized:
                return
            self._initialize_schema(self.conn)
            self._initialized = True

    def _initialize_schema(self, conn: sqlite3.Connection) -> None:
        meta_exists = conn.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = 'labeling_schema_meta';
            """
        ).fetchone()
        if meta_exists is not None:
            version_row = conn.execute(
                "SELECT value FROM labeling_schema_meta WHERE key = 'schema_version';"
            ).fetchone()
            if version_row is not None:
                try:
                    stored_version = int(version_row["value"])
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("Labeling store schema_version is invalid.") from exc
                if stored_version > SCHEMA_VERSION:
                    raise RuntimeError(
                        "Labeling store schema is newer than supported: "
                        f"database={stored_version}, supported={SCHEMA_VERSION}."
                    )
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS labeling_schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS recording_assignments (
                recording_id TEXT PRIMARY KEY,
                assignee_user TEXT NOT NULL,
                assigned_by TEXT,
                assigned_at_utc TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS labeling_tasks (
                task_id TEXT PRIMARY KEY,
                recording_id TEXT NOT NULL,
                workflow_kind TEXT NOT NULL,
                dataset_id TEXT,
                zarr_use TEXT,
                stage_group TEXT,
                run_name TEXT,
                component_name TEXT,
                title TEXT,
                scope_json TEXT,
                state TEXT NOT NULL DEFAULT 'pending',
                priority INTEGER NOT NULL DEFAULT 0,
                notes TEXT,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                task_assignee_user TEXT
            );

            CREATE TABLE IF NOT EXISTS labeling_sessions (
                session_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                recording_id TEXT NOT NULL,
                user TEXT NOT NULL,
                workflow_kind TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                last_seen_at_utc TEXT,
                closed_at_utc TEXT,
                client_label TEXT,
                FOREIGN KEY(task_id) REFERENCES labeling_tasks(task_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS labeling_task_events (
                event_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                recording_id TEXT NOT NULL,
                user TEXT NOT NULL,
                event_type TEXT NOT NULL,
                target_json TEXT,
                before_json TEXT,
                after_json TEXT,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES labeling_tasks(task_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS labeling_assignment_events (
                event_id TEXT PRIMARY KEY,
                recording_id TEXT NOT NULL,
                actor_user TEXT,
                event_type TEXT NOT NULL,
                before_json TEXT,
                after_json TEXT,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS labeling_users (
                user_id TEXT PRIMARY KEY,
                display_name TEXT,
                email TEXT,
                role TEXT NOT NULL DEFAULT 'labeler',
                status TEXT NOT NULL DEFAULT 'active',
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS labeling_user_events (
                event_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                actor_user TEXT,
                event_type TEXT NOT NULL,
                before_json TEXT,
                after_json TEXT,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS labeling_task_definition_events (
                event_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                recording_id TEXT NOT NULL,
                actor_user TEXT,
                event_type TEXT NOT NULL,
                before_json TEXT,
                after_json TEXT,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS labeling_session_checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                recording_id TEXT NOT NULL,
                user TEXT NOT NULL,
                workflow_kind TEXT NOT NULL,
                target_run_path TEXT NOT NULL,
                target_edit_revision INTEGER NOT NULL DEFAULT 0,
                source_rowset_path TEXT,
                roi_idx INTEGER NOT NULL,
                component_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                metadata_json TEXT,
                snapshot_row_sha256 TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'active',
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                applied_at_utc TEXT,
                apply_id TEXT,
                edit_revision_before INTEGER,
                edit_revision_after INTEGER,
                UNIQUE(task_id, roi_idx, component_name),
                FOREIGN KEY(task_id) REFERENCES labeling_tasks(task_id) ON DELETE CASCADE,
                FOREIGN KEY(session_id) REFERENCES labeling_sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS labeling_checkpoint_apply_receipts (
                apply_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                component_name TEXT NOT NULL,
                state TEXT NOT NULL,
                checkpoint_count INTEGER NOT NULL,
                checkpoints_json TEXT NOT NULL,
                claimed_at_utc TEXT NOT NULL,
                applied_at_utc TEXT,
                edit_revision_before INTEGER,
                edit_revision_after INTEGER,
                released_checkpoint_count INTEGER NOT NULL DEFAULT 0,
                checkpoint_snapshot_sha256 TEXT,
                secondary_effects_state TEXT NOT NULL DEFAULT 'complete',
                secondary_effects_completed_at_utc TEXT,
                FOREIGN KEY(task_id) REFERENCES labeling_tasks(task_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS labeling_admin_reviews (
                review_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL UNIQUE,
                recording_id TEXT NOT NULL,
                reviewer_user TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending',
                notes TEXT,
                correction_event_count INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES labeling_tasks(task_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_labeling_assignments_assignee
                ON recording_assignments(assignee_user, status);
            CREATE INDEX IF NOT EXISTS idx_labeling_tasks_recording
                ON labeling_tasks(recording_id, state, priority DESC);
            CREATE INDEX IF NOT EXISTS idx_labeling_sessions_task
                ON labeling_sessions(task_id, user, closed_at_utc, expires_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_events_task
                ON labeling_task_events(task_id, created_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_assignment_events_recording
                ON labeling_assignment_events(recording_id, created_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_users_status
                ON labeling_users(status, role, user_id);
            CREATE INDEX IF NOT EXISTS idx_labeling_user_events_user
                ON labeling_user_events(user_id, created_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_task_definition_events_task
                ON labeling_task_definition_events(task_id, created_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_session_checkpoints_task_state
                ON labeling_session_checkpoints(task_id, state, updated_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_session_checkpoints_apply
                ON labeling_session_checkpoints(task_id, apply_id, state);
            CREATE INDEX IF NOT EXISTS idx_labeling_checkpoint_apply_receipts_task
                ON labeling_checkpoint_apply_receipts(task_id, state, applied_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_admin_reviews_state
                ON labeling_admin_reviews(state, updated_at_utc);
            CREATE INDEX IF NOT EXISTS idx_labeling_admin_reviews_recording
                ON labeling_admin_reviews(recording_id, state);
            """
        )
        # Advisory peer-review flags. Additive: older code ignores the table,
        # so SCHEMA_VERSION is unchanged and servers on older commits can keep
        # sharing the store.
        cur.executescript(_peer_review.FRAME_FLAGS_SCHEMA_SQL)
        # Per-task assignee. Additive and nullable: SCHEMA_VERSION is unchanged.
        # Code from before this column never sees a task-assigned task as
        # someone else's, because such tasks are only allowed on recordings
        # with no active recording assignment (see upsert_task), and older
        # code shows a labeler only the tasks of recordings assigned to them.
        task_columns = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(labeling_tasks);").fetchall()
        }
        if "task_assignee_user" not in task_columns:
            conn.execute("ALTER TABLE labeling_tasks ADD COLUMN task_assignee_user TEXT;")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_labeling_tasks_task_assignee "
            "ON labeling_tasks(task_assignee_user, state);"
        )
        checkpoint_columns = {
            str(row["name"])
            for row in conn.execute(
                "PRAGMA table_info(labeling_session_checkpoints);"
            ).fetchall()
        }
        if "snapshot_row_sha256" not in checkpoint_columns:
            conn.execute(
                "ALTER TABLE labeling_session_checkpoints "
                "ADD COLUMN snapshot_row_sha256 TEXT;"
            )
        receipt_columns = {
            str(row["name"])
            for row in conn.execute(
                "PRAGMA table_info(labeling_checkpoint_apply_receipts);"
            ).fetchall()
        }
        if "secondary_effects_state" not in receipt_columns:
            conn.execute(
                "ALTER TABLE labeling_checkpoint_apply_receipts "
                "ADD COLUMN secondary_effects_state TEXT NOT NULL DEFAULT 'complete';"
            )
        if "checkpoint_snapshot_sha256" not in receipt_columns:
            conn.execute(
                "ALTER TABLE labeling_checkpoint_apply_receipts "
                "ADD COLUMN checkpoint_snapshot_sha256 TEXT;"
            )
        if "secondary_effects_completed_at_utc" not in receipt_columns:
            conn.execute(
                "ALTER TABLE labeling_checkpoint_apply_receipts "
                "ADD COLUMN secondary_effects_completed_at_utc TEXT;"
            )
        if "released_checkpoint_count" not in receipt_columns:
            # Older receipts released nothing; 0 is also the CREATE default.
            conn.execute(
                "ALTER TABLE labeling_checkpoint_apply_receipts "
                "ADD COLUMN released_checkpoint_count INTEGER NOT NULL DEFAULT 0;"
            )
        conn.execute(
            """
            UPDATE labeling_checkpoint_apply_receipts
            SET secondary_effects_state = 'not_ready',
                secondary_effects_completed_at_utc = NULL
            WHERE state = 'applying' AND secondary_effects_state = 'complete';
            """
        )
        _checkpoint_store.backfill_checkpoint_snapshot_digests(conn)
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_labeling_session_checkpoints_snapshot_order
            ON labeling_session_checkpoints(
                task_id, component_name, state, updated_at_utc, roi_idx,
                checkpoint_id, apply_id, snapshot_row_sha256
            );
            """
        )
        _checkpoint_store.backfill_legacy_apply_receipts(conn)
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_labeling_checkpoint_apply_effects_pending
            ON labeling_checkpoint_apply_receipts(
                task_id, component_name, state, secondary_effects_state,
                applied_at_utc, apply_id
            );
            """
        )
        _enforce_state_checks(conn)
        now = utc_now()
        cur.execute(
            """
            INSERT OR IGNORE INTO labeling_users (
                user_id, display_name, email, role, status, created_at_utc, updated_at_utc, notes
            )
            SELECT
                TRIM(assignee_user),
                NULL,
                NULL,
                'labeler',
                CASE
                    WHEN MAX(CASE WHEN status = 'active' THEN 1 ELSE 0 END) > 0
                    THEN 'active'
                    ELSE 'inactive'
                END,
                COALESCE(MIN(assigned_at_utc), ?),
                ?,
                'Auto-created from existing recording assignments.'
            FROM recording_assignments
            WHERE TRIM(assignee_user) != ''
            GROUP BY TRIM(assignee_user);
            """,
            (now, now),
        )
        cur.execute(
            """
            INSERT INTO labeling_schema_meta(key, value)
            VALUES ('schema_version', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value;
            """,
            (str(SCHEMA_VERSION),),
        )
        conn.commit()

    @staticmethod
    def _ensure_assignment_user(
        conn: sqlite3.Connection,
        *,
        assignee_user: str,
        assignment_status: str,
        assigned_at_utc: str,
    ) -> bool:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO labeling_users (
                user_id, display_name, email, role, status,
                created_at_utc, updated_at_utc, notes
            )
            VALUES (?, NULL, NULL, 'labeler', ?, ?, ?,
                    'Auto-created from existing recording assignments.');
            """,
            (
                str(assignee_user),
                "active" if str(assignment_status) == "active" else "inactive",
                str(assigned_at_utc),
                utc_now(),
            ),
        )
        return int(cur.rowcount or 0) == 1

    def get_admin_review(self, task_id: str) -> dict[str, object] | None:
        self.initialize()
        resolved_task_id = str(task_id or "").strip()
        if not resolved_task_id:
            return None
        row = self.conn.execute(
            "SELECT * FROM labeling_admin_reviews WHERE task_id = ?;",
            (resolved_task_id,),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def count_admin_correction_events(self, task_id: str) -> int:
        self.initialize()
        resolved_task_id = str(task_id or "").strip()
        if not resolved_task_id:
            return 0
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS correction_event_count
            FROM labeling_task_events
            WHERE task_id = ?
              AND event_type LIKE 'admin_save_%_correction';
            """,
            (resolved_task_id,),
        ).fetchone()
        if row is None:
            return 0
        return int(row["correction_event_count"] or 0)

    def upsert_admin_review(
        self,
        *,
        task_id: str,
        state: str,
        reviewer_user: str,
        notes: str | None = None,
        correction_event_count: int | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        self.initialize()
        resolved_task_id = str(task_id or "").strip()
        if not resolved_task_id:
            raise ValueError("task_id is required.")
        state_value = str(state or "").strip()
        if state_value not in ADMIN_REVIEW_STATES:
            raise ValueError(
                f"admin review state must be one of: {', '.join(ADMIN_REVIEW_STATES)}"
            )
        reviewer = str(reviewer_user or "").strip()
        if not reviewer:
            raise ValueError("reviewer_user is required.")
        task = self.get_task(resolved_task_id)
        if task is None:
            raise KeyError(f"Unknown labeling task: {resolved_task_id}")
        if str(task.get("state") or "") != "complete" and state_value != "pending":
            raise ValueError("Admin review decisions require a completed task.")
        existing = self.get_admin_review(resolved_task_id)
        existing_target = (
            {
                "review_id": existing.get("review_id"),
                "task_id": existing.get("task_id"),
                "recording_id": existing.get("recording_id"),
                "reviewer_user": existing.get("reviewer_user"),
                "state": existing.get("state"),
                "notes": existing.get("notes"),
                "correction_event_count": existing.get("correction_event_count"),
                "metadata": existing.get("metadata"),
            }
            if existing is not None
            else None
        )
        now = utc_now()
        review_id = str((existing or {}).get("review_id") or uuid.uuid4())
        normalized_notes = _normalize_optional_text(notes)
        live_correction_count = self.count_admin_correction_events(resolved_task_id)
        provided_correction_count = (
            int(correction_event_count) if correction_event_count is not None else 0
        )
        existing_correction_count = int((existing or {}).get("correction_event_count") or 0)
        correction_count = max(
            live_correction_count,
            provided_correction_count,
            existing_correction_count,
        )
        existing_metadata = (existing or {}).get("metadata")
        if isinstance(metadata, Mapping):
            metadata_value: Mapping[str, object] = dict(metadata)
        elif isinstance(existing_metadata, Mapping):
            metadata_value = dict(existing_metadata)
        else:
            metadata_value = {}
        self.conn.execute(
            """
            INSERT INTO labeling_admin_reviews (
                review_id, task_id, recording_id, reviewer_user, state, notes,
                correction_event_count, metadata_json, created_at_utc, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                reviewer_user = excluded.reviewer_user,
                state = excluded.state,
                notes = excluded.notes,
                correction_event_count = excluded.correction_event_count,
                metadata_json = excluded.metadata_json,
                updated_at_utc = excluded.updated_at_utc;
            """,
            (
                review_id,
                resolved_task_id,
                str(task.get("recording_id") or ""),
                reviewer,
                state_value,
                normalized_notes,
                correction_count,
                _json_dumps(metadata_value),
                now,
                now,
            ),
        )
        self.conn.commit()
        row = self.get_admin_review(resolved_task_id)
        assert row is not None
        should_record_review_change = (
            existing is None
            or str(existing.get("state") or "") != state_value
            or str(existing.get("reviewer_user") or "") != reviewer
            or _normalize_optional_text(existing.get("notes")) != normalized_notes
        )
        if should_record_review_change:
            self.record_event(
                task_id=resolved_task_id,
                recording_id=str(task.get("recording_id") or ""),
                user=reviewer,
                event_type="admin_review_state_changed",
                target={
                    "review_id": str(row.get("review_id") or review_id),
                    "task_id": resolved_task_id,
                    "admin_review_state": state_value,
                },
                before=existing_target,
                after={
                    "review_id": row.get("review_id"),
                    "task_id": row.get("task_id"),
                    "recording_id": row.get("recording_id"),
                    "reviewer_user": row.get("reviewer_user"),
                    "state": row.get("state"),
                    "notes": row.get("notes"),
                    "correction_event_count": row.get("correction_event_count"),
                    "metadata": row.get("metadata"),
                },
            )
        return row

    def assignment_schema_integrity(self) -> dict[str, object]:
        """Return structural evidence for recording assignment ownership rules."""

        self.initialize()
        rows = self.conn.execute("PRAGMA table_info(recording_assignments);").fetchall()
        columns = [_row_to_dict(row) for row in rows]
        primary_key_columns = [
            str(column.get("name") or "")
            for column in sorted(columns, key=lambda item: int(item.get("pk") or 0))
            if int(column.get("pk") or 0) > 0
        ]
        recording_id_column = next(
            (
                column
                for column in columns
                if str(column.get("name") or "") == "recording_id"
            ),
            {},
        )
        recording_id_primary_key = primary_key_columns == ["recording_id"]
        return {
            "schema": "palette.web_labeling_assignment_schema_integrity.v1",
            "assignment_table": "recording_assignments",
            "recording_id_primary_key": recording_id_primary_key,
            "schema_enforced_recording_primary_key": recording_id_primary_key,
            "primary_key_columns": primary_key_columns,
            "recording_id_column_present": bool(recording_id_column),
            "recording_id_column_type": str(recording_id_column.get("type") or ""),
            "recording_id_column_notnull": bool(recording_id_column.get("notnull")),
            "one_row_per_recording_enforced": recording_id_primary_key,
        }

    def single_owner_assignment_contract(
        self,
        *,
        recording_id: str | None = None,
    ) -> dict[str, object]:
        """Return read-only evidence for the recording-level single-owner contract.

        This is the stable assignment-store surface for wrappers and web routes that
        need to prove the labeling workflow is assignment-owned without performing
        an assignment mutation.  Browser writes are expected to resolve the writable
        training-Zarr target from the current active assignment on the server side.
        """

        self.initialize()
        recording_id_value = str(recording_id or "").strip()
        assignment = self.get_assignment(recording_id_value) if recording_id_value else None
        assignment_schema_integrity = self.assignment_schema_integrity()
        schema_enforced_recording_primary_key = bool(
            assignment_schema_integrity.get("schema_enforced_recording_primary_key")
        )
        one_row_per_recording_enforced = bool(
            assignment_schema_integrity.get("one_row_per_recording_enforced")
        )
        current_assignee_user = str((assignment or {}).get("assignee_user") or "")
        current_status = str((assignment or {}).get("status") or "")
        current_assignment_row_present = bool(assignment)
        recording_contract_met = (
            bool(recording_id_value)
            and current_assignment_row_present
            and str((assignment or {}).get("recording_id") or "") == recording_id_value
            and bool(current_assignee_user)
            and schema_enforced_recording_primary_key
            and one_row_per_recording_enforced
        )
        structural_contract_met = bool(
            schema_enforced_recording_primary_key and one_row_per_recording_enforced
        )
        single_owner_assignment_contract_met = (
            recording_contract_met if recording_id_value else structural_contract_met
        )
        return {
            "schema": "palette.web_labeling_assignment_single_owner_contract.v1",
            "assignment_table": "recording_assignments",
            "assignment_scope": "recording",
            "assignment_key": "recording_id",
            "recording_assignment_key": "recording_id",
            "recording_id": recording_id_value,
            "current_assignment_row_present": current_assignment_row_present,
            "current_assignee_user": current_assignee_user,
            "current_status": current_status,
            "current_assignment_is_active": current_status == "active",
            "active_owner_status_value": "active",
            "active_status_values": ["active"],
            "current_owner_source": "recording_assignments.assignee_user",
            "recording_id_primary_key": bool(
                assignment_schema_integrity.get("recording_id_primary_key")
            ),
            "schema_enforced_recording_primary_key": schema_enforced_recording_primary_key,
            "one_row_per_recording_enforced": one_row_per_recording_enforced,
            "one_current_assignment_row_per_recording": one_row_per_recording_enforced,
            "one_active_owner_per_recording_enforced": one_row_per_recording_enforced,
            "one_active_owner": True,
            "primary_key_columns": list(
                assignment_schema_integrity.get("primary_key_columns") or []
            ),
            "multiple_labelers_per_recording_allowed": False,
            "assignment_user_match_required_for_mutation": True,
            "browser_mutation_requires_current_assignment_owner": True,
            "browser_mutation_target_resolved_server_side": True,
            "browser_mutation_target_source": "recording_assignments.active_assignment",
            "labelers_mutate_assigned_training_zarrs": True,
            "labelers_mutate_intermediate_csvs": False,
            "assignment_manifests_are_control_plane": True,
            "duplicate_manifest_rows_do_not_create_multiple_owners": True,
            "reassignment_replaces_owner": True,
            "stale_sessions_closed_on_reassignment": True,
            "raw_assignment_change_blocks_open_sessions": True,
            "operator_reassignment_helper": "assign_recording_with_session_closure",
            "structural_contract_met": structural_contract_met,
            "recording_contract_met": recording_contract_met,
            "single_owner_assignment_contract_met": single_owner_assignment_contract_met,
            "ready": single_owner_assignment_contract_met,
        }

    def assign_recording(
        self,
        *,
        recording_id: str,
        assignee_user: str,
        assigned_by: str | None = None,
        status: str = "active",
        notes: str | None = None,
        allow_stale_open_sessions: bool = False,
    ) -> dict[str, object]:
        """Create or update a recording assignment.

        Use assign_recording_with_session_closure for operator-facing assignment
        changes. Direct owner/status changes fail closed while open browser
        sessions exist unless allow_stale_open_sessions is explicitly set for
        diagnostics or tests that intentionally create inconsistent stores.
        """

        self.initialize()
        recording_id = str(recording_id).strip()
        assignee_user = str(assignee_user).strip()
        if not recording_id:
            raise ValueError("recording_id is required.")
        if not assignee_user:
            raise ValueError("assignee_user is required.")
        assigned_by_value = _normalize_optional_text(assigned_by)
        status_value = str(status or "active")
        if status_value == "active":
            self._require_no_open_task_assignees(recording_id)
        notes_value = _normalize_optional_text(notes)
        existing = self.get_assignment(recording_id)
        if existing is not None:
            existing_target = {
                "recording_id": existing.get("recording_id"),
                "assignee_user": existing.get("assignee_user"),
                "assigned_by": existing.get("assigned_by"),
                "status": existing.get("status"),
                "notes": existing.get("notes"),
            }
            target = {
                "recording_id": recording_id,
                "assignee_user": assignee_user,
                "assigned_by": assigned_by_value,
                "status": status_value,
                "notes": notes_value,
            }
            if existing_target == target:
                self._ensure_assignment_user(
                    self.conn,
                    assignee_user=assignee_user,
                    assignment_status=status_value,
                    assigned_at_utc=str(existing.get("assigned_at_utc") or utc_now()),
                )
                self.conn.commit()
                return existing
        else:
            existing_target = None
        changed_owner_or_status = existing is not None and (
            str(existing.get("assignee_user") or "") != assignee_user
            or str(existing.get("status") or "") != status_value
        )
        if changed_owner_or_status and not allow_stale_open_sessions:
            row = self.conn.execute(
                """
                SELECT session_id
                FROM labeling_sessions
                WHERE recording_id = ?
                  AND closed_at_utc IS NULL
                LIMIT 1;
                """,
                (recording_id,),
            ).fetchone()
            if row is not None:
                raise RuntimeError(
                    "Recording assignment owner/status change would leave open browser sessions stale; "
                    "use assign_recording_with_session_closure or pass allow_stale_open_sessions=True "
                    "only for diagnostics."
                )
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO recording_assignments (
                recording_id, assignee_user, assigned_by, assigned_at_utc, status, notes
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(recording_id) DO UPDATE SET
                assignee_user = excluded.assignee_user,
                assigned_by = excluded.assigned_by,
                assigned_at_utc = excluded.assigned_at_utc,
                status = excluded.status,
                notes = excluded.notes;
            """,
            (
                recording_id,
                assignee_user,
                assigned_by_value,
                now,
                status_value,
                notes_value,
            ),
        )
        self._ensure_assignment_user(
            self.conn,
            assignee_user=assignee_user,
            assignment_status=status_value,
            assigned_at_utc=now,
        )
        self.conn.commit()
        row = self.get_assignment(recording_id)
        assert row is not None
        self.record_assignment_event(
            recording_id=recording_id,
            actor_user=assigned_by_value,
            event_type="assignment_created" if existing is None else "assignment_changed",
            before=existing_target,
            after={
                "recording_id": row.get("recording_id"),
                "assignee_user": row.get("assignee_user"),
                "assigned_by": row.get("assigned_by"),
                "assigned_at_utc": row.get("assigned_at_utc"),
                "status": row.get("status"),
                "notes": row.get("notes"),
            },
        )
        return row

    def assign_recording_with_session_closure(
        self,
        *,
        recording_id: str,
        assignee_user: str,
        assigned_by: str | None = None,
        status: str = "active",
        notes: str | None = None,
        session_event_type: str = "session_closed_by_assignment_change",
    ) -> dict[str, object]:
        """Assign a recording and close stale sessions when owner/status changes."""

        self.initialize()
        recording_id = str(recording_id).strip()
        assignee_user = str(assignee_user).strip()
        if not recording_id:
            raise ValueError("recording_id is required.")
        if not assignee_user:
            raise ValueError("assignee_user is required.")
        assigned_by_value = _normalize_optional_text(assigned_by)
        requested_status = str(status or "active")
        if requested_status == "active":
            self._require_no_open_task_assignees(recording_id)
        notes_value = _normalize_optional_text(notes)
        with self._connection_lock:
            conn = self.conn
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT * FROM recording_assignments WHERE recording_id = ?;",
                    (recording_id,),
                ).fetchone()
                before_assignment = _row_to_dict(row) if row is not None else None
                before_user = str((before_assignment or {}).get("assignee_user") or "")
                before_status = str((before_assignment or {}).get("status") or "")
                existing_target = (
                    {
                        "recording_id": before_assignment.get("recording_id"),
                        "assignee_user": before_assignment.get("assignee_user"),
                        "assigned_by": before_assignment.get("assigned_by"),
                        "status": before_assignment.get("status"),
                        "notes": before_assignment.get("notes"),
                    }
                    if before_assignment is not None
                    else None
                )
                target = {
                    "recording_id": recording_id,
                    "assignee_user": assignee_user,
                    "assigned_by": assigned_by_value,
                    "status": requested_status,
                    "notes": notes_value,
                }
                changed_owner_or_status = before_assignment is not None and (
                    before_user != assignee_user or before_status != requested_status
                )
                if existing_target == target:
                    user_created = self._ensure_assignment_user(
                        conn,
                        assignee_user=assignee_user,
                        assignment_status=requested_status,
                        assigned_at_utc=str(before_assignment.get("assigned_at_utc") or utc_now()),
                    )
                    if user_created:
                        conn.commit()
                    else:
                        conn.rollback()
                    assignment = before_assignment
                    closed_sessions: list[dict[str, object]] = []
                    assignment_event_required = False
                else:
                    closed_sessions = []
                    now = utc_now()
                    if changed_owner_or_status:
                        rows = conn.execute(
                            """
                            SELECT s.*, t.title, t.dataset_id, t.component_name, t.state AS task_state
                            FROM labeling_sessions s
                            JOIN labeling_tasks t ON t.task_id = s.task_id
                            WHERE s.recording_id = ?
                              AND s.closed_at_utc IS NULL;
                            """,
                            (recording_id,),
                        ).fetchall()
                        closed_sessions = [_row_to_dict(session_row) for session_row in rows]
                        conn.execute(
                            """
                            UPDATE labeling_sessions
                            SET closed_at_utc = ?
                            WHERE recording_id = ?
                              AND closed_at_utc IS NULL;
                            """,
                            (now, recording_id),
                        )
                    conn.execute(
                        """
                        INSERT INTO recording_assignments (
                            recording_id, assignee_user, assigned_by, assigned_at_utc, status, notes
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(recording_id) DO UPDATE SET
                            assignee_user = excluded.assignee_user,
                            assigned_by = excluded.assigned_by,
                            assigned_at_utc = excluded.assigned_at_utc,
                            status = excluded.status,
                            notes = excluded.notes;
                        """,
                        (
                            recording_id,
                            assignee_user,
                            assigned_by_value,
                            now,
                            requested_status,
                            notes_value,
                        ),
                    )
                    self._ensure_assignment_user(
                        conn,
                        assignee_user=assignee_user,
                        assignment_status=requested_status,
                        assigned_at_utc=now,
                    )
                    assignment_row = conn.execute(
                        "SELECT * FROM recording_assignments WHERE recording_id = ?;",
                        (recording_id,),
                    ).fetchone()
                    assignment = _row_to_dict(assignment_row)
                    conn.commit()
                    assignment_event_required = True
            except Exception:
                conn.rollback()
                raise
        if assignment_event_required:
            self.record_assignment_event(
                recording_id=recording_id,
                actor_user=assigned_by_value,
                event_type="assignment_created" if before_assignment is None else "assignment_changed",
                before=existing_target,
                after={
                    "recording_id": assignment.get("recording_id"),
                    "assignee_user": assignment.get("assignee_user"),
                    "assigned_by": assignment.get("assigned_by"),
                    "assigned_at_utc": assignment.get("assigned_at_utc"),
                    "status": assignment.get("status"),
                    "notes": assignment.get("notes"),
                },
            )
        closed_at_utc = (
            str(assignment.get("assigned_at_utc") or "")
            if changed_owner_or_status
            else ""
        )
        for session in closed_sessions:
            self.record_event(
                task_id=str(session["task_id"]),
                recording_id=str(session["recording_id"]),
                user=str(assigned_by_value or assignee_user),
                event_type=session_event_type,
                target={"session_id": str(session["session_id"])},
                after={"closed_at_utc": closed_at_utc},
            )
        new_user = str(assignment.get("assignee_user") or assignee_user)
        new_status = str(assignment.get("status") or status or "active")
        assignment_schema_integrity = self.assignment_schema_integrity()
        schema_enforced_recording_primary_key = bool(
            assignment_schema_integrity.get("schema_enforced_recording_primary_key")
        )
        one_row_per_recording_enforced = bool(
            assignment_schema_integrity.get("one_row_per_recording_enforced")
        )
        single_owner_assignment_contract_met = bool(
            assignment
            and str(assignment.get("recording_id") or "") == recording_id
            and str(assignment.get("assignee_user") or "") == new_user
            and schema_enforced_recording_primary_key
            and one_row_per_recording_enforced
        )
        assignment_single_owner_contract = self.single_owner_assignment_contract(
            recording_id=recording_id
        )
        assignment_single_owner_contract.update(
            {
            "schema": "palette.web_labeling_assignment_single_owner_transition.v1",
            "assignment_table": "recording_assignments",
            "assignment_scope": "recording",
            "assignment_key": "recording_id",
            "recording_id": recording_id,
            "current_assignment_row_present": bool(assignment),
            "current_assignee_user": new_user,
            "current_status": new_status,
            "current_assignment_is_active": new_status == "active",
            "active_owner_status_value": "active",
            "current_owner_source": "recording_assignments.assignee_user",
            "recording_id_primary_key": bool(
                assignment_schema_integrity.get("recording_id_primary_key")
            ),
            "schema_enforced_recording_primary_key": schema_enforced_recording_primary_key,
            "one_row_per_recording_enforced": one_row_per_recording_enforced,
            "one_active_owner_per_recording_enforced": one_row_per_recording_enforced,
            "primary_key_columns": list(
                assignment_schema_integrity.get("primary_key_columns") or []
            ),
            "single_owner_assignment_contract_met": single_owner_assignment_contract_met,
            "ready": single_owner_assignment_contract_met,
            }
        )
        return {
            "assignment": assignment,
            "previous_assignment": before_assignment,
            "assignment_transition": {
                "recording_id": str(recording_id),
                "previous_assignee_user": before_user or None,
                "previous_status": before_status or None,
                "new_assignee_user": new_user,
                "new_status": new_status,
                "owner_changed": before_user != new_user,
                "status_changed": before_status != new_status,
                "changed_owner_or_status": changed_owner_or_status,
                "stale_sessions_closed_before_assignment_update": changed_owner_or_status,
                "session_closure_and_assignment_update_atomic": changed_owner_or_status,
                "session_closure_order": (
                    "before_assignment_update"
                    if changed_owner_or_status
                    else "not_required"
                ),
                "single_owner_assignment_contract_met": single_owner_assignment_contract_met,
                "post_assignment_current_assignee_user": new_user,
                "post_assignment_current_status": new_status,
                "post_assignment_current_assignment_is_active": new_status == "active",
            },
            "assignment_single_owner_contract": assignment_single_owner_contract,
            "assignment_schema_integrity": assignment_schema_integrity,
            "closed_session_count": len(closed_sessions),
            "closed_session_ids": [str(session.get("session_id") or "") for session in closed_sessions],
            "closed_sessions": closed_sessions,
        }

    def get_assignment(self, recording_id: str) -> dict[str, object] | None:
        self.initialize()
        row = self.conn.execute(
            "SELECT * FROM recording_assignments WHERE recording_id = ?;",
            (str(recording_id),),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_assignments(
        self,
        *,
        assignee_user: str | None = None,
        status: str | None = "active",
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = ["SELECT * FROM recording_assignments WHERE 1=1"]
        params: list[object] = []
        if assignee_user:
            sql.append("AND assignee_user = ?")
            params.append(str(assignee_user))
        if status:
            sql.append("AND status = ?")
            params.append(str(status))
        sql.append("ORDER BY assignee_user, recording_id")
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_labeling_user(self, user_id: str) -> dict[str, object] | None:
        self.initialize()
        normalized_user = str(user_id or "").strip()
        if not normalized_user:
            return None
        row = self.conn.execute(
            "SELECT * FROM labeling_users WHERE user_id = ?;",
            (normalized_user,),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_labeling_users(
        self,
        *,
        status: str | None = None,
        role: str | None = None,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = ["SELECT * FROM labeling_users WHERE 1=1"]
        params: list[object] = []
        if status:
            sql.append("AND status = ?")
            params.append(str(status))
        if role:
            sql.append("AND role = ?")
            params.append(str(role))
        sql.append("ORDER BY status, role, user_id")
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def upsert_labeling_user(
        self,
        *,
        user_id: str,
        display_name: str | None = None,
        email: str | None = None,
        role: str = "labeler",
        status: str = "active",
        notes: str | None = None,
        actor_user: str | None = None,
    ) -> dict[str, object]:
        self.initialize()
        normalized_user = str(user_id or "").strip()
        if not normalized_user:
            raise ValueError("user_id is required.")
        role_value = str(role or "labeler").strip()
        status_value = str(status or "active").strip()
        if role_value not in LABELING_USER_ROLES:
            raise ValueError(f"role must be one of: {', '.join(LABELING_USER_ROLES)}")
        if status_value not in LABELING_USER_STATUSES:
            raise ValueError(f"status must be one of: {', '.join(LABELING_USER_STATUSES)}")
        target = {
            "user_id": normalized_user,
            "display_name": _normalize_optional_text(display_name),
            "email": _normalize_optional_text(email),
            "role": role_value,
            "status": status_value,
            "notes": _normalize_optional_text(notes),
        }
        existing = self.get_labeling_user(normalized_user)
        existing_target = (
            {
                "user_id": existing.get("user_id"),
                "display_name": existing.get("display_name"),
                "email": existing.get("email"),
                "role": existing.get("role"),
                "status": existing.get("status"),
                "notes": existing.get("notes"),
            }
            if existing is not None
            else None
        )
        if existing_target == target:
            return existing
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO labeling_users (
                user_id, display_name, email, role, status, created_at_utc, updated_at_utc, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                display_name = excluded.display_name,
                email = excluded.email,
                role = excluded.role,
                status = excluded.status,
                updated_at_utc = excluded.updated_at_utc,
                notes = excluded.notes;
            """,
            (
                normalized_user,
                target["display_name"],
                target["email"],
                role_value,
                status_value,
                now,
                now,
                target["notes"],
            ),
        )
        self.conn.commit()
        row = self.get_labeling_user(normalized_user)
        assert row is not None
        self.record_labeling_user_event(
            user_id=normalized_user,
            actor_user=actor_user,
            event_type="labeling_user_created" if existing is None else "labeling_user_changed",
            before=existing_target,
            after={
                "user_id": row.get("user_id"),
                "display_name": row.get("display_name"),
                "email": row.get("email"),
                "role": row.get("role"),
                "status": row.get("status"),
                "notes": row.get("notes"),
            },
        )
        return row

    def deactivate_labeling_user(
        self,
        user_id: str,
        *,
        actor_user: str | None = None,
        notes: str | None = None,
    ) -> dict[str, object]:
        existing = self.get_labeling_user(user_id)
        if existing is None:
            raise KeyError(f"Unknown labeling user: {user_id}")
        return self.upsert_labeling_user(
            user_id=str(existing["user_id"]),
            display_name=str(existing.get("display_name") or "") or None,
            email=str(existing.get("email") or "") or None,
            role=str(existing.get("role") or "labeler"),
            status="inactive",
            notes=notes if notes is not None else str(existing.get("notes") or "") or None,
            actor_user=actor_user,
        )

    def activate_labeling_user(
        self,
        user_id: str,
        *,
        actor_user: str | None = None,
        notes: str | None = None,
    ) -> dict[str, object]:
        existing = self.get_labeling_user(user_id)
        if existing is None:
            raise KeyError(f"Unknown labeling user: {user_id}")
        return self.upsert_labeling_user(
            user_id=str(existing["user_id"]),
            display_name=str(existing.get("display_name") or "") or None,
            email=str(existing.get("email") or "") or None,
            role=str(existing.get("role") or "labeler"),
            status="active",
            notes=notes if notes is not None else str(existing.get("notes") or "") or None,
            actor_user=actor_user,
        )

    def record_labeling_user_event(
        self,
        *,
        user_id: str,
        actor_user: str | None,
        event_type: str,
        before: Mapping[str, object] | None = None,
        after: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        self.initialize()
        event_id = str(uuid.uuid4())
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO labeling_user_events (
                event_id, user_id, actor_user, event_type, before_json, after_json, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                str(user_id),
                _normalize_optional_text(actor_user),
                str(event_type),
                _json_dumps(before) if before is not None else None,
                _json_dumps(after) if after is not None else None,
                now,
            ),
        )
        self.conn.commit()
        return {
            "event_id": event_id,
            "user_id": str(user_id),
            "actor_user": _normalize_optional_text(actor_user),
            "event_type": str(event_type),
            "created_at_utc": now,
        }

    def list_labeling_user_events(
        self,
        *,
        user_id: str | None = None,
        actor_user: str | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = ["SELECT * FROM labeling_user_events WHERE 1=1"]
        params: list[object] = []
        if user_id:
            sql.append("AND user_id = ?")
            params.append(str(user_id))
        if actor_user:
            sql.append("AND actor_user = ?")
            params.append(str(actor_user))
        if event_type:
            sql.append("AND event_type = ?")
            params.append(str(event_type))
        sql.append("ORDER BY created_at_utc DESC LIMIT ?")
        params.append(max(1, int(limit)))
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def labeling_user_status(self, user_id: str) -> dict[str, object]:
        normalized_user = str(user_id or "").strip()
        user_row = self.get_labeling_user(normalized_user) if normalized_user else None
        assignments = self.list_assignments(assignee_user=normalized_user, status=None) if normalized_user else []
        active_assignment_count = sum(1 for row in assignments if str(row.get("status") or "") == "active")
        return {
            "schema": "palette.web_labeling_user_status.v1",
            "user": normalized_user,
            "user_registry_table": "labeling_users",
            "registry_row_present": user_row is not None,
            "role": str((user_row or {}).get("role") or ""),
            "status": str((user_row or {}).get("status") or ""),
            "is_active_labeling_user": bool(user_row is not None and str(user_row.get("status") or "") == "active"),
            "is_known_labeler": bool(user_row is not None or assignments),
            "assignment_count": len(assignments),
            "active_assignment_count": active_assignment_count,
            "has_active_assignment": active_assignment_count > 0,
            "assignment_status_counts": {
                status: sum(1 for row in assignments if str(row.get("status") or "") == status)
                for status in sorted({str(row.get("status") or "unknown") for row in assignments})
            },
        }

    def record_assignment_event(
        self,
        *,
        recording_id: str,
        actor_user: str | None,
        event_type: str,
        before: Mapping[str, object] | None = None,
        after: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        self.initialize()
        event_id = str(uuid.uuid4())
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO labeling_assignment_events (
                event_id, recording_id, actor_user, event_type, before_json, after_json, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                str(recording_id),
                _normalize_optional_text(actor_user),
                str(event_type),
                _json_dumps(before) if before is not None else None,
                _json_dumps(after) if after is not None else None,
                now,
            ),
        )
        self.conn.commit()
        return {
            "event_id": event_id,
            "recording_id": str(recording_id),
            "actor_user": _normalize_optional_text(actor_user),
            "event_type": str(event_type),
            "created_at_utc": now,
        }

    def list_assignment_events(
        self,
        *,
        recording_id: str | None = None,
        actor_user: str | None = None,
        event_type: str | None = None,
        since_utc: str | None = None,
        until_utc: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = ["SELECT * FROM labeling_assignment_events WHERE 1=1"]
        params: list[object] = []
        if recording_id:
            sql.append("AND recording_id = ?")
            params.append(str(recording_id))
        if actor_user:
            sql.append("AND actor_user = ?")
            params.append(str(actor_user))
        if event_type:
            sql.append("AND event_type = ?")
            params.append(str(event_type))
        if since_utc:
            sql.append("AND created_at_utc >= ?")
            params.append(str(since_utc))
        if until_utc:
            sql.append("AND created_at_utc <= ?")
            params.append(str(until_utc))
        sql.append("ORDER BY created_at_utc DESC LIMIT ?")
        params.append(max(1, int(limit)))
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def upsert_task(
        self,
        *,
        recording_id: str,
        workflow_kind: str,
        task_id: str | None = None,
        dataset_id: str | None = None,
        zarr_use: str | None = None,
        stage_group: str | None = None,
        run_name: str | None = None,
        component_name: str | None = None,
        title: str | None = None,
        scope: Mapping[str, object] | Sequence[object] | None = None,
        state: str = "pending",
        priority: int = 0,
        notes: str | None = None,
        actor_user: str | None = None,
        task_assignee_user: object = KEEP_TASK_ASSIGNEE,
    ) -> dict[str, object]:
        """Create or update a task.

        ``task_assignee_user`` gives the task its own labeler, so several
        labelers can share one recording. Leave it out to keep what the task
        has; pass ``None`` to clear it, which returns the task to whoever the
        recording is assigned to.
        """

        self.initialize()
        recording_id = str(recording_id).strip()
        workflow_kind = str(workflow_kind).strip()
        if not recording_id:
            raise ValueError("recording_id is required.")
        if not workflow_kind:
            raise ValueError("workflow_kind is required.")
        resolved_task_id = str(task_id or uuid.uuid4()).strip()
        now = utc_now()
        state_value = _require_task_state(str(state or "pending").strip())
        completed_at = now if state_value == "complete" else None
        scope_payload = scope if scope is not None else {}
        scope_json = _json_dumps(scope_payload)
        decoded_scope = _json_loads(scope_json)
        scope_value = decoded_scope if decoded_scope is not None else {}
        target = {
            "task_id": resolved_task_id,
            "recording_id": recording_id,
            "workflow_kind": workflow_kind,
            "dataset_id": _normalize_optional_text(dataset_id),
            "zarr_use": _normalize_optional_text(zarr_use),
            "stage_group": _normalize_optional_text(stage_group),
            "run_name": _normalize_optional_text(run_name),
            "component_name": _normalize_optional_text(component_name),
            "title": _normalize_optional_text(title),
            "scope": scope_value,
            "state": state_value,
            "priority": int(priority),
            "notes": _normalize_optional_text(notes),
        }
        existing = self.get_task(resolved_task_id)
        target["task_assignee_user"] = (
            (existing or {}).get("task_assignee_user")
            if task_assignee_user is KEEP_TASK_ASSIGNEE
            else _normalize_optional_text(task_assignee_user)  # type: ignore[arg-type]
        )
        self._require_task_assignee_allowed(target, existing)
        if existing is not None:
            existing_target = {
                "task_id": existing.get("task_id"),
                "recording_id": existing.get("recording_id"),
                "workflow_kind": existing.get("workflow_kind"),
                "dataset_id": existing.get("dataset_id"),
                "zarr_use": existing.get("zarr_use"),
                "stage_group": existing.get("stage_group"),
                "run_name": existing.get("run_name"),
                "component_name": existing.get("component_name"),
                "title": existing.get("title"),
                "scope": existing.get("scope") or {},
                "state": existing.get("state"),
                "priority": int(existing.get("priority") or 0),
                "notes": existing.get("notes"),
                "task_assignee_user": existing.get("task_assignee_user"),
            }
            if existing_target == target:
                return existing
        else:
            existing_target = None
        self.conn.execute(
            """
            INSERT INTO labeling_tasks (
                task_id, recording_id, workflow_kind, dataset_id, zarr_use,
                stage_group, run_name, component_name, title, scope_json,
                state, priority, notes, created_at_utc, updated_at_utc, completed_at_utc,
                task_assignee_user
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                recording_id = excluded.recording_id,
                workflow_kind = excluded.workflow_kind,
                dataset_id = excluded.dataset_id,
                zarr_use = excluded.zarr_use,
                stage_group = excluded.stage_group,
                run_name = excluded.run_name,
                component_name = excluded.component_name,
                title = excluded.title,
                scope_json = excluded.scope_json,
                state = excluded.state,
                priority = excluded.priority,
                notes = excluded.notes,
                updated_at_utc = excluded.updated_at_utc,
                completed_at_utc = excluded.completed_at_utc,
                task_assignee_user = excluded.task_assignee_user;
            """,
            (
                resolved_task_id,
                recording_id,
                workflow_kind,
                _normalize_optional_text(dataset_id),
                _normalize_optional_text(zarr_use),
                _normalize_optional_text(stage_group),
                _normalize_optional_text(run_name),
                _normalize_optional_text(component_name),
                _normalize_optional_text(title),
                scope_json,
                state_value,
                int(priority),
                _normalize_optional_text(notes),
                now,
                now,
                completed_at,
                target["task_assignee_user"],
            ),
        )
        self.conn.commit()
        row = self.get_task(resolved_task_id)
        assert row is not None
        self.record_task_definition_event(
            task_id=resolved_task_id,
            recording_id=recording_id,
            actor_user=actor_user,
            event_type="task_definition_created" if existing is None else "task_definition_changed",
            before=existing_target,
            after={
                "task_id": row.get("task_id"),
                "recording_id": row.get("recording_id"),
                "workflow_kind": row.get("workflow_kind"),
                "dataset_id": row.get("dataset_id"),
                "zarr_use": row.get("zarr_use"),
                "stage_group": row.get("stage_group"),
                "run_name": row.get("run_name"),
                "component_name": row.get("component_name"),
                "title": row.get("title"),
                "scope": row.get("scope") if row.get("scope") is not None else {},
                "state": row.get("state"),
                "priority": row.get("priority"),
                "notes": row.get("notes"),
                "created_at_utc": row.get("created_at_utc"),
                "updated_at_utc": row.get("updated_at_utc"),
                "completed_at_utc": row.get("completed_at_utc"),
                "task_assignee_user": row.get("task_assignee_user"),
            },
        )
        return row

    def _require_task_assignee_allowed(
        self, target: Mapping[str, object], existing: Mapping[str, object] | None
    ) -> None:
        """Refuse a per-task assignee that would give a task two owners.

        A recording is either assigned whole to one labeler, or shared through
        per-task assignees; never both for open work. That keeps one answer to
        "whose task is this", including for servers running code from before
        per-task assignees, which only know the recording's assignee.
        """

        assignee = target.get("task_assignee_user")
        previous = (existing or {}).get("task_assignee_user")
        if assignee is not None and str(target.get("state")) in OPEN_TASK_STATES:
            owner = self.conn.execute(
                "SELECT assignee_user FROM recording_assignments "
                "WHERE recording_id = ? AND status = 'active';",
                (str(target.get("recording_id")),),
            ).fetchone()
            if owner is not None:
                raise ValueError(
                    f"Recording {target.get('recording_id')} is assigned whole to "
                    f"{owner['assignee_user']}, so task {target.get('task_id')} cannot have "
                    "its own assignee. End the recording assignment first."
                )
        if existing is not None and assignee != previous:
            session = self.conn.execute(
                "SELECT user FROM labeling_sessions "
                "WHERE task_id = ? AND closed_at_utc IS NULL AND user != ? LIMIT 1;",
                (str(target.get("task_id")), str(assignee or "")),
            ).fetchone()
            if session is not None:
                raise RuntimeError(
                    f"Task {target.get('task_id')} has an open session for "
                    f"{session['user']}; close it before changing the task's assignee."
                )

    def _require_no_open_task_assignees(self, recording_id: str) -> None:
        """Refuse to assign a recording whole while its open tasks have their own labelers."""

        placeholders = ", ".join("?" for _ in OPEN_TASK_STATES)
        row = self.conn.execute(
            "SELECT task_id, task_assignee_user FROM labeling_tasks "
            "WHERE recording_id = ? AND task_assignee_user IS NOT NULL "
            f"AND state IN ({placeholders}) LIMIT 1;",
            (str(recording_id), *OPEN_TASK_STATES),
        ).fetchone()
        if row is not None:
            raise ValueError(
                f"Recording {recording_id} is shared through per-task assignees "
                f"(task {row['task_id']} belongs to {row['task_assignee_user']}), so it "
                "cannot also be assigned whole to one labeler."
            )

    def record_task_definition_event(
        self,
        *,
        task_id: str,
        recording_id: str,
        actor_user: str | None,
        event_type: str,
        before: Mapping[str, object] | None = None,
        after: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        self.initialize()
        event_id = str(uuid.uuid4())
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO labeling_task_definition_events (
                event_id, task_id, recording_id, actor_user, event_type, before_json, after_json, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                str(task_id),
                str(recording_id),
                _normalize_optional_text(actor_user),
                str(event_type),
                _json_dumps(before) if before is not None else None,
                _json_dumps(after) if after is not None else None,
                now,
            ),
        )
        self.conn.commit()
        return {
            "event_id": event_id,
            "task_id": str(task_id),
            "recording_id": str(recording_id),
            "actor_user": _normalize_optional_text(actor_user),
            "event_type": str(event_type),
            "created_at_utc": now,
        }

    def list_task_definition_events(
        self,
        *,
        task_id: str | None = None,
        recording_id: str | None = None,
        actor_user: str | None = None,
        event_type: str | None = None,
        since_utc: str | None = None,
        until_utc: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = ["SELECT * FROM labeling_task_definition_events WHERE 1=1"]
        params: list[object] = []
        if task_id:
            sql.append("AND task_id = ?")
            params.append(str(task_id))
        if recording_id:
            sql.append("AND recording_id = ?")
            params.append(str(recording_id))
        if actor_user:
            sql.append("AND actor_user = ?")
            params.append(str(actor_user))
        if event_type:
            sql.append("AND event_type = ?")
            params.append(str(event_type))
        if since_utc:
            sql.append("AND created_at_utc >= ?")
            params.append(str(since_utc))
        if until_utc:
            sql.append("AND created_at_utc <= ?")
            params.append(str(until_utc))
        sql.append("ORDER BY created_at_utc DESC LIMIT ?")
        params.append(max(1, int(limit)))
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_task(self, task_id: str) -> dict[str, object] | None:
        self.initialize()
        row = self.conn.execute(
            """
            SELECT t.*, """
            + _TASK_ASSIGNEE_COLUMNS_SQL
            + """
            FROM labeling_tasks t
            LEFT JOIN recording_assignments a ON a.recording_id = t.recording_id
            WHERE t.task_id = ?;
            """,
            (str(task_id),),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_tasks_for_user(
        self,
        user: str,
        *,
        states: Iterable[str] | None = None,
        include_completed: bool = False,
        include_superseded: bool = False,
    ) -> list[dict[str, object]]:
        self.initialize()
        user = str(user).strip()
        if not user:
            raise ValueError("user is required.")
        sql = [
            """
            SELECT
                t.*,
                """
            + _TASK_ASSIGNEE_SQL
            + """ AS assignee_user,
                a.assigned_at_utc,
                a.notes AS assignment_notes,
                """
            + _TASK_ASSIGNMENT_STATUS_SQL
            + """ AS assignment_status
            FROM labeling_tasks t
            LEFT JOIN recording_assignments a ON a.recording_id = t.recording_id
            WHERE (
                t.task_assignee_user = ?
                OR (
                    t.task_assignee_user IS NULL
                    AND a.assignee_user = ?
                    AND a.status = 'active'
                )
            )
            """
        ]
        params: list[object] = [user, user]
        state_values = [str(item) for item in states or [] if str(item).strip()]
        if state_values:
            placeholders = ",".join("?" for _ in state_values)
            sql.append(f"AND t.state IN ({placeholders})")
            params.extend(state_values)
        else:
            if not include_superseded:
                sql.append("AND t.state != ?")
                params.append(TASK_SUPERSEDED_STATE)
            if not include_completed:
                sql.append("AND t.state != 'complete'")
        sql.append(
            """
            ORDER BY
                t.priority DESC,
                t.recording_id,
                CASE t.workflow_kind
                    WHEN 'detect_analysis' THEN 10
                    WHEN 'detect_training' THEN 20
                    WHEN 'keypoints' THEN 30
                    WHEN 'subject_mask_component' THEN 40
                    ELSE 100
                END,
                t.created_at_utc
            """
        )
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def list_tasks(
        self,
        *,
        recording_id: str | None = None,
        assignee_user: str | None = None,
        include_completed: bool = True,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = [
            """
            SELECT t.*, """
            + _TASK_ASSIGNEE_COLUMNS_SQL
            + """
            FROM labeling_tasks t
            LEFT JOIN recording_assignments a ON a.recording_id = t.recording_id
            WHERE 1=1
            """
        ]
        params: list[object] = []
        if recording_id:
            sql.append("AND t.recording_id = ?")
            params.append(str(recording_id))
        if assignee_user:
            sql.append(f"AND {_TASK_ASSIGNEE_SQL} = ?")
            params.append(str(assignee_user))
        if not include_completed:
            sql.append("AND t.state != 'complete'")
        sql.append("ORDER BY t.recording_id, t.priority DESC, t.workflow_kind, t.created_at_utc")
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def update_task_state(
        self,
        *,
        task_id: str,
        state: str,
        user: str | None = None,
        completion_details: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        self.initialize()
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"Unknown task_id: {task_id}")
        now = utc_now()
        state_value = str(state).strip()
        if not state_value:
            raise ValueError("state is required.")
        _require_task_state(state_value)
        if str(task.get("state") or "") == state_value:
            return task
        if str(task.get("state") or "") == TASK_SUPERSEDED_STATE and state_value in LABELER_START_TASK_STATES:
            raise ValueError(
                "This task's review version was replaced by a newer one; open the newest task instead."
            )
        completed_at = now if state_value == "complete" else None
        self.conn.execute(
            """
            UPDATE labeling_tasks
            SET state = ?, updated_at_utc = ?, completed_at_utc = ?
            WHERE task_id = ?;
            """,
            (state_value, now, completed_at, str(task_id)),
        )
        self.conn.commit()
        updated = self.get_task(task_id)
        assert updated is not None
        if state_value == "complete":
            self.close_sessions_for_task(
                task_id=str(task_id),
                user=user,
                event_type="session_closed_by_task_completion",
            )
        if user:
            self.record_event(
                task_id=str(task_id),
                recording_id=str(task["recording_id"]),
                user=str(user),
                event_type="task_state_changed",
                before={"state": task.get("state")},
                after={"state": state_value},
            )
            if state_value == "complete":
                self.record_event(
                    task_id=str(task_id),
                    recording_id=str(task["recording_id"]),
                    user=str(user),
                    event_type="task_completed",
                    before={"state": task.get("state")},
                    after={
                        "state": state_value,
                        "completed_at_utc": completed_at,
                        **dict(completion_details or {}),
                    },
                )
            if str(task.get("state") or "") == "complete" and state_value != "complete":
                self.record_event(
                    task_id=str(task_id),
                    recording_id=str(task["recording_id"]),
                    user=str(user),
                    event_type="task_reopened",
                    before={"state": task.get("state"), "completed_at_utc": task.get("completed_at_utc")},
                    after={"state": state_value, "completed_at_utc": None},
                )
        if state_value == "complete" and str(task.get("workflow_kind") or "") == "subject_mask_component":
            self.retire_untouched_review_successors(
                source_task_id=str(task_id), user=str(user or "system")
            )
        return updated

    def list_current_task_sessions(
        self,
        *,
        task_id: str,
        user: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = [
            """
            SELECT s.*, t.title, t.dataset_id, t.component_name, t.state AS task_state
            FROM labeling_sessions s
            JOIN labeling_tasks t ON t.task_id = s.task_id
            WHERE s.task_id = ?
              AND s.closed_at_utc IS NULL
              AND s.expires_at_utc >= ?
            """
        ]
        params: list[object] = [str(task_id), utc_now()]
        if user:
            sql.append("AND s.user = ?")
            params.append(str(user))
        sql.append("ORDER BY s.created_at_utc DESC LIMIT ?")
        params.append(max(1, int(limit)))
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_current_task_session(self, *, task_id: str) -> dict[str, object] | None:
        sessions = self.list_current_task_sessions(task_id=task_id, limit=1)
        return sessions[0] if sessions else None

    def _active_assignment_mismatched_sessions_for_recording(
        self,
        *,
        conn,
        recording_id: str,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        rows = conn.execute(
            """
            SELECT s.*, t.title, t.dataset_id, t.component_name, t.state AS task_state,
                   """
            + _TASK_ASSIGNEE_COLUMNS_SQL
            + """
            FROM labeling_sessions s
            JOIN labeling_tasks t ON t.task_id = s.task_id
            LEFT JOIN recording_assignments a ON a.recording_id = s.recording_id
            WHERE s.recording_id = ?
              AND s.closed_at_utc IS NULL
              AND (
                (t.task_assignee_user IS NOT NULL AND s.user != t.task_assignee_user)
                OR (
                    t.task_assignee_user IS NULL
                    AND (
                        a.recording_id IS NULL
                        OR a.status != 'active'
                        OR s.user != a.assignee_user
                    )
                )
              )
            ORDER BY s.created_at_utc DESC
            LIMIT ?;
            """,
            (str(recording_id), max(1, int(limit))),
        ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def active_assignment_mismatched_sessions_for_recording(
        self,
        recording_id: str,
        *,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        self.initialize()
        recording_id = str(recording_id).strip()
        if not recording_id:
            return []
        return self._active_assignment_mismatched_sessions_for_recording(
            conn=self.conn,
            recording_id=recording_id,
            limit=limit,
        )

    def create_session(
        self,
        *,
        task_id: str,
        user: str,
        ttl_seconds: int = 12 * 60 * 60,
        client_label: str | None = None,
    ) -> SessionLease:
        self.initialize()
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"Unknown task_id: {task_id}")
        assignment_user = str(task.get("assignee_user") or "")
        assignment_status = str(task.get("assignment_status") or "")
        if assignment_status != "active" or assignment_user != str(user):
            raise PermissionError("Task is not assigned to the current user.")
        if str(task.get("state") or "") == "complete":
            raise PermissionError("Task is complete and cannot be reopened for labeling.")
        if str(task.get("state") or "") not in LABELER_START_TASK_STATES:
            raise PermissionError("Task is not in a startable labeling state.")
        with self._connection_lock:
            conn = self.conn
            conn.execute("BEGIN IMMEDIATE;")
            try:
                now_dt = datetime.now(timezone.utc)
                now = now_dt.isoformat()
                requested_ttl_seconds = int(ttl_seconds)
                effective_ttl_seconds = (
                    requested_ttl_seconds
                    if requested_ttl_seconds < 0
                    else max(60, requested_ttl_seconds)
                )
                expires_at = now_dt + timedelta(seconds=effective_ttl_seconds)
                session_id = str(uuid.uuid4())
                mismatched_sessions = self._active_assignment_mismatched_sessions_for_recording(
                    conn=conn,
                    recording_id=str(task["recording_id"]),
                    limit=1,
                )
                if mismatched_sessions:
                    raise PermissionError(
                        "Stale previous-owner sessions are still open for this recording; "
                        "close them or re-run assignment with session closure before labeling."
                    )
                rows = conn.execute(
                    """
                    SELECT s.*, t.title, t.dataset_id, t.component_name, t.state AS task_state
                    FROM labeling_sessions s
                    JOIN labeling_tasks t ON t.task_id = s.task_id
                    WHERE s.task_id = ?
                      AND s.closed_at_utc IS NULL
                      AND s.expires_at_utc >= ?
                    ORDER BY s.created_at_utc DESC
                    LIMIT 100;
                    """,
                    (str(task_id), now),
                ).fetchall()
                superseded_sessions = [_row_to_dict(row) for row in rows]
                superseded_session_ids = tuple(str(session["session_id"]) for session in superseded_sessions)
                if superseded_session_ids:
                    conn.execute(
                        """
                        UPDATE labeling_sessions
                        SET closed_at_utc = ?
                        WHERE task_id = ?
                          AND closed_at_utc IS NULL
                          AND expires_at_utc >= ?;
                        """,
                        (now, str(task_id), now),
                    )
                conn.execute(
                    """
                    INSERT INTO labeling_sessions (
                        session_id, task_id, recording_id, user, workflow_kind,
                        created_at_utc, expires_at_utc, last_seen_at_utc, client_label
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        session_id,
                        str(task_id),
                        str(task["recording_id"]),
                        str(user),
                        str(task["workflow_kind"]),
                        now,
                        expires_at.isoformat(),
                        now,
                        _normalize_optional_text(client_label),
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        for session in superseded_sessions:
            self.record_event(
                task_id=str(session["task_id"]),
                recording_id=str(session["recording_id"]),
                user=str(user),
                event_type="session_superseded",
                target={"session_id": str(session["session_id"])},
                before={"expires_at_utc": session.get("expires_at_utc"), "closed_at_utc": session.get("closed_at_utc")},
                after={"closed_at_utc": now, "superseded_by_session_id": session_id},
            )
        self.record_event(
            task_id=str(task_id),
            recording_id=str(task["recording_id"]),
            user=str(user),
            event_type="session_opened",
            after={
                "session_id": session_id,
                "expires_at_utc": expires_at.isoformat(),
                "superseded_session_ids": list(superseded_session_ids),
            },
        )
        return SessionLease(
            session_id=session_id,
            task_id=str(task_id),
            recording_id=str(task["recording_id"]),
            user=str(user),
            expires_at_utc=expires_at.isoformat(),
            superseded_session_ids=superseded_session_ids,
        )

    def get_session(self, session_id: str) -> dict[str, object] | None:
        self.initialize()
        row = self.conn.execute(
            """
            SELECT s.*, t.title, t.dataset_id, t.zarr_use, t.stage_group, t.run_name,
                   t.component_name, t.scope_json, t.state AS task_state
            FROM labeling_sessions s
            JOIN labeling_tasks t ON t.task_id = s.task_id
            WHERE s.session_id = ?;
            """,
            (str(session_id),),
        ).fetchone()
        if row is None:
            return None
        out = _row_to_dict(row)
        self.conn.execute(
            "UPDATE labeling_sessions SET last_seen_at_utc = ? WHERE session_id = ?;",
            (utc_now(), str(session_id)),
        )
        self.conn.commit()
        return out

    def close_session(self, *, session_id: str, user: str | None = None) -> None:
        self.initialize()
        session = self.get_session(session_id)
        now = utc_now()
        self.conn.execute(
            "UPDATE labeling_sessions SET closed_at_utc = ? WHERE session_id = ?;",
            (now, str(session_id)),
        )
        self.conn.commit()
        if session is not None:
            self.record_event(
                task_id=str(session["task_id"]),
                recording_id=str(session["recording_id"]),
                user=str(user or session["user"]),
                event_type="session_closed",
                after={"session_id": str(session_id), "closed_at_utc": now},
            )

    def upsert_session_checkpoint(
        self,
        *,
        session_id: str,
        task_id: str,
        recording_id: str,
        user: str,
        workflow_kind: str,
        target_run_path: str,
        target_edit_revision: int,
        source_rowset_path: str | None,
        roi_idx: int,
        component_name: str,
        payload: Mapping[str, object],
        metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Persist the latest unapplied browser checkpoint for one task row/component."""

        self.initialize()
        return _checkpoint_store.upsert_checkpoint(
            self.conn,
            session_id=session_id,
            task_id=task_id,
            recording_id=recording_id,
            user=user,
            workflow_kind=workflow_kind,
            target_run_path=target_run_path,
            target_edit_revision=target_edit_revision,
            source_rowset_path=source_rowset_path,
            roi_idx=roi_idx,
            component_name=component_name,
            payload=payload,
            metadata=metadata,
        )

    def get_session_checkpoint(
        self,
        *,
        task_id: str,
        roi_idx: int,
        component_name: str,
        state: str | None = "active",
    ) -> dict[str, object] | None:
        self.initialize()
        sql = [
            """
            SELECT *
            FROM labeling_session_checkpoints
            WHERE task_id = ?
              AND roi_idx = ?
              AND component_name = ?
            """
        ]
        params: list[object] = [str(task_id), int(roi_idx), str(component_name)]
        if state is not None:
            sql.append("AND state = ?")
            params.append(str(state))
        sql.append("LIMIT 1;")
        row = self.conn.execute(" ".join(sql), params).fetchone()
        return _checkpoint_store.checkpoint_row(row) if row is not None else None

    def list_session_checkpoints(
        self,
        *,
        task_id: str,
        state: str | None = "active",
        component_name: str | None = None,
        apply_id: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = ["SELECT * FROM labeling_session_checkpoints WHERE task_id = ?"]
        params: list[object] = [str(task_id)]
        if state is not None:
            sql.append("AND state = ?")
            params.append(str(state))
        if component_name is not None:
            sql.append("AND component_name = ?")
            params.append(str(component_name))
        if apply_id is not None:
            sql.append("AND apply_id = ?")
            params.append(str(apply_id))
        sql.append("ORDER BY updated_at_utc ASC, roi_idx ASC, checkpoint_id ASC LIMIT ?")
        params.append(max(1, int(limit)))
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_checkpoint_store.checkpoint_row(row) for row in rows]

    def count_unapplied_session_checkpoints(
        self,
        *,
        task_id: str,
        component_name: str | None = None,
    ) -> int:
        self.initialize()
        sql = [
            "SELECT COUNT(*) AS n FROM labeling_session_checkpoints "
            "WHERE task_id = ? AND state IN ('active', 'applying')"
        ]
        params: list[object] = [str(task_id)]
        if component_name is not None:
            sql.append("AND component_name = ?")
            params.append(str(component_name))
        row = self.conn.execute(" ".join(sql), params).fetchone()
        return int(row["n"] if row is not None else 0)

    def list_session_checkpoint_snapshot_descriptors(
        self,
        *,
        task_id: str,
        state: str,
        component_name: str,
        limit: int = 1000,
    ) -> list[dict[str, object]]:
        """Read a bounded checkpoint window without parsing its JSON payloads."""

        self.initialize()
        return _checkpoint_store.list_checkpoint_snapshot_descriptors(
            self.conn,
            task_id=task_id,
            state=state,
            component_name=component_name,
            limit=limit,
        )

    def count_session_checkpoints(
        self,
        *,
        task_id: str,
        state: str,
        component_name: str,
    ) -> int:
        """Count checkpoints for one exact state/component binding."""

        self.initialize()
        return _checkpoint_store.count_checkpoints(
            self.conn,
            task_id=task_id,
            state=state,
            component_name=component_name,
        )

    def claim_session_checkpoints_for_apply(
        self,
        *,
        task_id: str,
        component_name: str,
        apply_id: str,
        limit: int = 1000,
        checkpoint_snapshot_sha256: str | None = None,
    ) -> list[dict[str, object]]:
        """Atomically claim or replay one canonical apply snapshot."""

        self.initialize()
        return _checkpoint_store.claim_checkpoints(
            self.conn,
            task_id=task_id,
            component_name=component_name,
            apply_id=apply_id,
            limit=limit,
            checkpoint_snapshot_sha256=checkpoint_snapshot_sha256,
        )

    def release_session_checkpoints_apply(
        self,
        *,
        task_id: str,
        apply_id: str,
    ) -> int:
        """Return an unapplied claimed snapshot to active state after a pre-write failure."""

        self.initialize()
        return _checkpoint_store.release_checkpoints(
            self.conn,
            task_id=task_id,
            apply_id=apply_id,
        )

    def get_applied_session_checkpoints_by_apply_id(
        self,
        *,
        task_id: str,
        apply_id: str,
    ) -> list[dict[str, object]]:
        self.initialize()
        return _checkpoint_store.get_applied_checkpoints(
            self.conn,
            task_id=task_id,
            apply_id=apply_id,
        )

    def list_pending_session_checkpoint_apply_effects(
        self,
        *,
        task_id: str,
        component_name: str,
        limit: int = 1000,
    ) -> list[dict[str, object]]:
        """List applied receipt summaries awaiting audit/registry effects."""

        self.initialize()
        return _checkpoint_store.list_pending_apply_effects(
            self.conn,
            task_id=task_id,
            component_name=component_name,
            limit=limit,
        )

    def count_pending_session_checkpoint_apply_effects(
        self,
        *,
        task_id: str,
        component_name: str | None = None,
    ) -> int:
        """Count applied receipts whose audit/registry effects remain pending."""

        self.initialize()
        return _checkpoint_store.count_pending_apply_effects(
            self.conn,
            task_id=task_id,
            component_name=component_name,
        )

    def list_pending_subject_mask_run_effects(
        self, *, zarr_path: str, refined_run: str, task_id: str
    ) -> list[dict[str, object]]:
        """Find pending receipts sharing a mutable mask run, across its tasks.

        Read receipt summaries and task bindings, never dense checkpoint payloads.
        The current task is included for older tasks without an explicit scope.
        Callers that authorize a write must query under the existing run lock.
        """
        archive = Path(zarr_path).expanduser().resolve()
        matches = []
        for row in self.list_all_pending_subject_mask_apply_effects():
            source_path = str(row["zarr_path"])
            if str(row["task_id"]) == str(task_id) or (
                source_path
                and row["refined_run"] == str(refined_run)
                and Path(source_path).expanduser().resolve() == archive
            ):
                matches.append({key: row[key] for key in (
                    "apply_id", "task_id", "component_name", "edit_revision_after"
                )})
        return matches

    def list_all_pending_subject_mask_apply_effects(self) -> list[dict[str, object]]:
        """All subject-mask receipts owing derived effects, in Apply order.

        Each row carries its task's mask-run binding (``zarr_path`` and
        ``refined_run`` from the task scope, falling back to ``run_name``).
        """
        self.initialize()
        rows = self.conn.execute(
            """
            SELECT r.apply_id, r.task_id, r.component_name, r.edit_revision_after,
                   r.applied_at_utc, t.recording_id, t.scope_json, t.run_name
            FROM labeling_checkpoint_apply_receipts r
            JOIN labeling_tasks t ON t.task_id = r.task_id
            WHERE r.state = 'applied' AND r.secondary_effects_state = 'pending'
              AND t.workflow_kind = 'subject_mask_component'
            ORDER BY r.applied_at_utc, r.apply_id;
            """
        ).fetchall()
        out = []
        for row in rows:
            scope = _json_loads(row["scope_json"])
            scope = scope if isinstance(scope, Mapping) else {}
            out.append({
                "apply_id": row["apply_id"],
                "task_id": row["task_id"],
                "recording_id": row["recording_id"],
                "component_name": row["component_name"],
                "edit_revision_after": row["edit_revision_after"],
                "applied_at_utc": row["applied_at_utc"],
                "zarr_path": str(scope.get("zarr_path") or ""),
                "refined_run": str(scope.get("refined_run") or row["run_name"] or ""),
            })
        return out

    def mark_session_checkpoint_apply_effects_complete(
        self,
        *,
        task_id: str,
        component_name: str,
        apply_id: str,
    ) -> bool:
        """Mark one applied receipt's audit/registry effects complete."""

        self.initialize()
        return _checkpoint_store.mark_apply_effects_complete(
            self.conn,
            task_id=task_id,
            component_name=component_name,
            apply_id=apply_id,
        )

    def mark_session_checkpoints_applied(
        self,
        *,
        checkpoint_ids: Sequence[str],
        apply_id: str,
        edit_revision_before: int,
        edit_revision_after: int,
        require_secondary_effects: bool = False,
    ) -> int:
        self.initialize()
        return _checkpoint_store.mark_checkpoints_applied(
            self.conn,
            checkpoint_ids=checkpoint_ids,
            apply_id=apply_id,
            edit_revision_before=edit_revision_before,
            edit_revision_after=edit_revision_after,
            require_secondary_effects=require_secondary_effects,
        )

    def list_sessions(
        self,
        *,
        assignee_user: str | None = None,
        include_closed: bool = False,
        expired_only: bool = False,
        limit: int = 200,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = [
            """
            SELECT s.*, t.title, t.dataset_id, t.component_name, t.state AS task_state,
                   """
            + _TASK_ASSIGNEE_COLUMNS_SQL
            + """
            FROM labeling_sessions s
            JOIN labeling_tasks t ON t.task_id = s.task_id
            LEFT JOIN recording_assignments a ON a.recording_id = s.recording_id
            WHERE 1=1
            """
        ]
        params: list[object] = []
        if assignee_user:
            sql.append(f"AND {_TASK_ASSIGNEE_SQL} = ?")
            params.append(str(assignee_user))
        if not include_closed:
            sql.append("AND s.closed_at_utc IS NULL")
        if expired_only:
            sql.append("AND s.expires_at_utc < ?")
            params.append(utc_now())
        sql.append("ORDER BY s.created_at_utc DESC LIMIT ?")
        params.append(max(1, int(limit)))
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def cleanup_stale_sessions(self, *, user: str | None = None) -> list[dict[str, object]]:
        self.initialize()
        sessions = self.list_sessions(include_closed=False, expired_only=True, limit=1000)
        now = utc_now()
        cleaned: list[dict[str, object]] = []
        for session in sessions:
            self.conn.execute(
                "UPDATE labeling_sessions SET closed_at_utc = ? WHERE session_id = ? AND closed_at_utc IS NULL;",
                (now, str(session["session_id"])),
            )
            cleaned.append(session)
        self.conn.commit()
        for session in cleaned:
            self.record_event(
                task_id=str(session["task_id"]),
                recording_id=str(session["recording_id"]),
                user=str(user or session["user"]),
                event_type="stale_session_closed",
                target={"session_id": str(session["session_id"])},
                after={"closed_at_utc": now, "expires_at_utc": session.get("expires_at_utc")},
            )
        return cleaned

    def supersede_tasks(
        self,
        *,
        task_ids: Sequence[str],
        user: str,
        reason: str,
        details: Mapping[str, object] | None = None,
    ) -> dict[str, str]:
        """Mark open tasks read-only because a newer review version replaced them.

        Returns each changed task's previous state so a failed publication can
        restore it. Completed and already superseded tasks are left unchanged.
        """

        self.initialize()
        previous: dict[str, str] = {}
        for task_id in dict.fromkeys(str(item) for item in task_ids):
            task = self.get_task(task_id)
            if task is None:
                raise KeyError(f"Unknown task_id: {task_id}")
            state = str(task.get("state") or "")
            if state in ("complete", TASK_SUPERSEDED_STATE):
                continue
            self.conn.execute(
                "UPDATE labeling_tasks SET state = ?, updated_at_utc = ? WHERE task_id = ?;",
                (TASK_SUPERSEDED_STATE, utc_now(), task_id),
            )
            self.conn.commit()
            previous[task_id] = state
            self.close_sessions_for_task(
                task_id=task_id, user=user, event_type="session_closed_by_task_superseded"
            )
            self.record_event(
                task_id=task_id,
                recording_id=str(task["recording_id"]),
                user=str(user),
                event_type="task_superseded",
                before={"state": state},
                after={
                    "state": TASK_SUPERSEDED_STATE,
                    "reason": str(reason),
                    **dict(details or {}),
                },
            )
        return previous

    def restore_superseded_tasks(
        self, *, previous_states: Mapping[str, str], user: str, reason: str
    ) -> None:
        """Undo :meth:`supersede_tasks` after the replacing version failed to publish."""

        self.initialize()
        for task_id, state in previous_states.items():
            task = self.get_task(task_id)
            if task is None or str(task.get("state") or "") != TASK_SUPERSEDED_STATE:
                continue
            self.conn.execute(
                "UPDATE labeling_tasks SET state = ?, updated_at_utc = ? WHERE task_id = ?;",
                (str(state), utc_now(), str(task_id)),
            )
            self.conn.commit()
            self.record_event(
                task_id=str(task_id),
                recording_id=str(task["recording_id"]),
                user=str(user),
                event_type="task_supersede_reverted",
                before={"state": TASK_SUPERSEDED_STATE},
                after={"state": str(state), "reason": str(reason)},
            )

    def retire_untouched_review_successors(
        self, *, source_task_id: str, user: str
    ) -> list[str]:
        """Supersede untouched mask successors created by Applies of a completed task.

        Each mask Apply offers a successor mask task for the new version. Once
        the source mask review is completed, an untouched successor holds the
        same masks and is not further work. It is superseded, not completed, so
        no review is claimed for it.
        """

        self.initialize()
        source = self.get_task(source_task_id)
        if source is None or str(source.get("state") or "") != "complete":
            return []
        apply_ids = {
            str(row["apply_id"])
            for row in self.conn.execute(
                "SELECT apply_id FROM labeling_checkpoint_apply_receipts WHERE task_id = ?;",
                (str(source_task_id),),
            ).fetchall()
        }
        if not apply_ids:
            return []
        retire = []
        for task in self.list_tasks(recording_id=str(source["recording_id"])):
            scope = task.get("scope") or {}
            if (
                str(task.get("workflow_kind") or "") != str(source.get("workflow_kind") or "")
                or str(task.get("state") or "") not in LABELER_START_TASK_STATES
                or not isinstance(scope, Mapping)
                or str(scope.get("source_mask_apply_id") or "") not in apply_ids
            ):
                continue
            touched = self.conn.execute(
                "SELECT COUNT(*) AS n FROM labeling_session_checkpoints WHERE task_id = ?;",
                (str(task["task_id"]),),
            ).fetchone()
            if int(touched["n"]) == 0:
                retire.append(str(task["task_id"]))
        self.supersede_tasks(
            task_ids=retire,
            user=user,
            reason="review_completed_in_source_task",
            details={"source_task_id": str(source_task_id)},
        )
        return retire

    def discard_session_checkpoints(
        self,
        *,
        task_id: str,
        checkpoint_ids: Sequence[str],
        user: str,
        reason: str,
    ) -> list[dict[str, object]]:
        """Mark unapplied checkpoints ``discarded`` (kept, not deleted) with an audit event.

        Only ``active`` checkpoints of ``task_id`` can be discarded; a claimed
        (``applying``) or applied checkpoint is refused. Discarded rows are
        ignored by Apply claims, unapplied counts, and carry-forward.
        """

        self.initialize()
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"Unknown task_id: {task_id}")
        ids = list(dict.fromkeys(str(item) for item in checkpoint_ids))
        if not ids or not str(reason).strip():
            raise ValueError("Checkpoint IDs and a reason are required.")
        placeholders = ", ".join("?" for _ in ids)
        self.conn.execute("BEGIN IMMEDIATE;")
        try:
            rows = self.conn.execute(
                f"SELECT * FROM labeling_session_checkpoints WHERE task_id = ? "
                f"AND checkpoint_id IN ({placeholders});",
                [str(task_id), *ids],
            ).fetchall()
            found = {str(row["checkpoint_id"]): row for row in rows}
            missing = [item for item in ids if item not in found]
            not_active = [item for item, row in found.items() if str(row["state"]) != "active"]
            if missing or not_active:
                raise RuntimeError(
                    f"Only this task's unapplied checkpoints can be discarded "
                    f"(missing: {missing}, not unapplied: {not_active})."
                )
            now = utc_now()
            self.conn.execute(
                f"UPDATE labeling_session_checkpoints SET state = 'discarded', updated_at_utc = ? "
                f"WHERE task_id = ? AND state = 'active' AND checkpoint_id IN ({placeholders});",
                [now, str(task_id), *ids],
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        discarded = [_checkpoint_store.checkpoint_row(found[item]) for item in ids]
        self.record_event(
            task_id=str(task_id),
            recording_id=str(task["recording_id"]),
            user=str(user),
            event_type="checkpoints_discarded",
            target={"checkpoint_ids": ids},
            before={"state": "active"},
            after={
                "state": "discarded",
                "reason": str(reason),
                "checkpoints": [
                    {
                        "checkpoint_id": str(row["checkpoint_id"]),
                        "roi_idx": int(row["roi_idx"]),
                        "updated_at_utc": row.get("updated_at_utc"),
                        "snapshot_row_sha256": row.get("snapshot_row_sha256"),
                    }
                    for row in discarded
                ],
            },
        )
        return discarded

    def list_recording_events(self, *, recording_id: str, event_type: str) -> list[dict[str, object]]:
        """Every event of one type for a recording, oldest first."""

        self.initialize()
        rows = self.conn.execute(
            "SELECT * FROM labeling_task_events WHERE recording_id = ? AND event_type = ? "
            "ORDER BY created_at_utc ASC;",
            (str(recording_id), str(event_type)),
        ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def list_recording_applied_checkpoints(
        self, *, recording_id: str, workflow_kind: str, states: Sequence[str] = ("applied",)
    ) -> list[dict[str, object]]:
        """Checkpoints of one workflow for a recording in ``states`` (applied by default)."""

        self.initialize()
        wanted = [str(item) for item in states]
        placeholders = ", ".join("?" for _ in wanted)
        rows = self.conn.execute(
            f"""
            SELECT * FROM labeling_session_checkpoints
            WHERE recording_id = ? AND workflow_kind = ? AND state IN ({placeholders})
            ORDER BY applied_at_utc ASC, updated_at_utc ASC, roi_idx ASC, checkpoint_id ASC;
            """,
            (str(recording_id), str(workflow_kind), *wanted),
        ).fetchall()
        return [_checkpoint_store.checkpoint_row(row) for row in rows]

    def task_row_progress(self, task_ids: Sequence[str]) -> dict[str, dict[str, object]]:
        """Per-task row counts from the store alone (no Zarr reads).

        ``row_total`` is the task's ``target_roi_indices`` length, or None when
        the task covers every row (``include_all``), whose count lives only in
        the Zarr. A row is saved when it has a non-discarded checkpoint,
        unapplied while any of its checkpoints is active or applying, applied
        otherwise, and carried when a checkpoint was written by the carry-forward
        session (checkpoint metadata can be ~100 KB, so it is not read here).
        Rows outside a task's targets are not counted.
        """

        self.initialize()
        wanted = sorted({str(task_id) for task_id in task_ids if str(task_id)})
        targets: dict[str, set[int] | None] = {}
        rows_by_task: dict[str, dict[int, dict[str, bool]]] = {}
        for start in range(0, len(wanted), 500):
            chunk = wanted[start : start + 500]
            placeholders = ", ".join("?" for _ in chunk)
            for row in self.conn.execute(
                f"SELECT task_id, scope_json FROM labeling_tasks WHERE task_id IN ({placeholders});",
                chunk,
            ):
                scope = _json_loads(row["scope_json"])
                indices = scope.get("target_roi_indices") if isinstance(scope, Mapping) else None
                targets[row["task_id"]] = (
                    {int(index) for index in indices} if isinstance(indices, list) and indices else None
                )
            for row in self.conn.execute(
                f"""
                SELECT k.task_id, k.roi_idx, k.state,
                       COALESCE(s.client_label = ?, 0) AS carried
                FROM labeling_session_checkpoints k
                LEFT JOIN labeling_sessions s ON s.session_id = k.session_id
                WHERE k.task_id IN ({placeholders}) AND k.state != 'discarded';
                """,
                (CARRY_FORWARD_SESSION_CLIENT_LABEL, *chunk),
            ):
                task_targets = targets.get(row["task_id"])
                roi_idx = int(row["roi_idx"])
                if task_targets is not None and roi_idx not in task_targets:
                    continue
                flags = rows_by_task.setdefault(row["task_id"], {}).setdefault(
                    roi_idx, {"unapplied": False, "carried": False}
                )
                flags["unapplied"] |= row["state"] in {"active", "applying"}
                flags["carried"] |= bool(row["carried"])
        progress: dict[str, dict[str, object]] = {}
        for task_id in wanted:
            if task_id not in targets:
                continue
            rows = rows_by_task.get(task_id, {})
            unapplied = sum(1 for flags in rows.values() if flags["unapplied"])
            task_targets = targets[task_id]
            progress[task_id] = {
                "row_total": len(task_targets) if task_targets is not None else None,
                "saved_row_count": len(rows),
                "applied_row_count": len(rows) - unapplied,
                "unapplied_row_count": unapplied,
                "carried_row_count": sum(1 for flags in rows.values() if flags["carried"]),
            }
        return progress

    def close_sessions_for_task(
        self,
        *,
        task_id: str,
        user: str | None = None,
        event_type: str = "session_closed_by_task_completion",
    ) -> list[dict[str, object]]:
        self.initialize()
        task_id = str(task_id).strip()
        if not task_id:
            raise ValueError("task_id is required.")
        rows = self.conn.execute(
            """
            SELECT s.*, t.title, t.dataset_id, t.component_name, t.state AS task_state
            FROM labeling_sessions s
            JOIN labeling_tasks t ON t.task_id = s.task_id
            WHERE s.task_id = ?
              AND s.closed_at_utc IS NULL;
            """,
            (task_id,),
        ).fetchall()
        sessions = [_row_to_dict(row) for row in rows]
        now = utc_now()
        self.conn.execute(
            """
            UPDATE labeling_sessions
            SET closed_at_utc = ?
            WHERE task_id = ?
              AND closed_at_utc IS NULL;
            """,
            (now, task_id),
        )
        self.conn.commit()
        for session in sessions:
            self.record_event(
                task_id=str(session["task_id"]),
                recording_id=str(session["recording_id"]),
                user=str(user or session["user"]),
                event_type=event_type,
                target={"session_id": str(session["session_id"])},
                after={"closed_at_utc": now},
            )
        return sessions

    def close_sessions_for_recording(
        self,
        *,
        recording_id: str,
        user: str | None = None,
        event_type: str = "session_closed_by_assignment_change",
    ) -> list[dict[str, object]]:
        self.initialize()
        recording_id = str(recording_id).strip()
        if not recording_id:
            raise ValueError("recording_id is required.")
        rows = self.conn.execute(
            """
            SELECT s.*, t.title, t.dataset_id, t.component_name, t.state AS task_state
            FROM labeling_sessions s
            JOIN labeling_tasks t ON t.task_id = s.task_id
            WHERE s.recording_id = ?
              AND s.closed_at_utc IS NULL;
            """,
            (recording_id,),
        ).fetchall()
        sessions = [_row_to_dict(row) for row in rows]
        now = utc_now()
        self.conn.execute(
            """
            UPDATE labeling_sessions
            SET closed_at_utc = ?
            WHERE recording_id = ?
              AND closed_at_utc IS NULL;
            """,
            (now, recording_id),
        )
        self.conn.commit()
        for session in sessions:
            self.record_event(
                task_id=str(session["task_id"]),
                recording_id=str(session["recording_id"]),
                user=str(user or session["user"]),
                event_type=event_type,
                target={"session_id": str(session["session_id"])},
                after={"closed_at_utc": now},
            )
        return sessions

    def close_assignment_mismatched_sessions_for_recording(
        self,
        *,
        recording_id: str,
        user: str | None = None,
        event_type: str = "session_closed_by_reassignment_safety_repair",
    ) -> list[dict[str, object]]:
        self.initialize()
        recording_id = str(recording_id).strip()
        if not recording_id:
            raise ValueError("recording_id is required.")
        with self._connection_lock:
            conn = self.conn
            conn.execute("BEGIN IMMEDIATE;")
            try:
                sessions = self._active_assignment_mismatched_sessions_for_recording(
                    conn=conn,
                    recording_id=recording_id,
                    limit=1000,
                )
                now = utc_now()
                session_ids = [
                    str(session.get("session_id") or "")
                    for session in sessions
                    if str(session.get("session_id") or "")
                ]
                if session_ids:
                    placeholders = ",".join("?" for _ in session_ids)
                    conn.execute(
                        f"""
                        UPDATE labeling_sessions
                        SET closed_at_utc = ?
                        WHERE session_id IN ({placeholders})
                          AND closed_at_utc IS NULL;
                        """,
                        (now, *session_ids),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        for session in sessions:
            self.record_event(
                task_id=str(session["task_id"]),
                recording_id=str(session["recording_id"]),
                user=str(user or session["user"]),
                event_type=event_type,
                target={
                    "session_id": str(session["session_id"]),
                    "repair_reason": "assignment_mismatched_session",
                },
                before={
                    "session_user": str(session.get("user") or ""),
                    "assignment_user": str(session.get("assignee_user") or ""),
                    "assignment_status": str(session.get("assignment_status") or ""),
                },
                after={"closed_at_utc": now},
            )
        return sessions

    def claim_promotion_retry(
        self,
        *,
        failed_event_id: str,
        task_id: str,
        recording_id: str,
        user: str,
    ) -> dict[str, object]:
        """Atomically claim retry execution for a failed promotion event."""

        self.initialize()
        failed_event_id = str(failed_event_id).strip()
        task_id = str(task_id).strip()
        recording_id = str(recording_id).strip()
        user = str(user).strip()
        if not failed_event_id:
            raise ValueError("failed_event_id is required.")
        if not task_id:
            raise ValueError("task_id is required.")
        if not recording_id:
            raise ValueError("recording_id is required.")
        if not user:
            raise ValueError("user is required.")

        with self._connection_lock:
            conn = self.conn
            conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM labeling_task_events
                    WHERE task_id = ?
                      AND event_type IN (
                          'promotion_retry_started',
                          'promotion_retry_abandoned',
                          'promotion_success',
                          'promotion_failed'
                      )
                    ORDER BY created_at_utc DESC;
                    """,
                    (task_id,),
                ).fetchall()
                events = [_row_to_dict(row) for row in rows]
                related_events: list[dict[str, object]] = []
                for event in events:
                    target = event.get("target")
                    if isinstance(target, Mapping) and str(target.get("retry_of_event_id") or "") == failed_event_id:
                        related_events.append(event)

                for event in related_events:
                    if str(event.get("event_type") or "") == "promotion_success":
                        conn.commit()
                        return {"status": "already_succeeded", "event": event}

                latest_start: dict[str, object] | None = None
                latest_outcome: dict[str, object] | None = None
                for event in related_events:
                    event_type = str(event.get("event_type") or "")
                    if event_type == "promotion_retry_started" and latest_start is None:
                        latest_start = event
                    elif event_type in {"promotion_retry_abandoned", "promotion_failed"} and latest_outcome is None:
                        latest_outcome = event

                if latest_start is not None:
                    start_time = str(latest_start.get("created_at_utc") or "")
                    outcome_time = str(latest_outcome.get("created_at_utc") or "") if latest_outcome is not None else ""
                    if not outcome_time or start_time > outcome_time:
                        conn.commit()
                        return {"status": "in_progress", "event": latest_start}

                now = utc_now()
                claim_event_id = str(uuid.uuid4())
                target = {"retry_of_event_id": failed_event_id}
                after = {"status": "claimed"}
                conn.execute(
                    """
                    INSERT INTO labeling_task_events (
                        event_id, task_id, recording_id, user, event_type,
                        target_json, before_json, after_json, created_at_utc
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        claim_event_id,
                        task_id,
                        recording_id,
                        user,
                        "promotion_retry_started",
                        _json_dumps(target),
                        None,
                        _json_dumps(after),
                        now,
                    ),
                )
                conn.commit()
                return {
                    "status": "claimed",
                    "event": {
                        "event_id": claim_event_id,
                        "task_id": task_id,
                        "recording_id": recording_id,
                        "user": user,
                        "event_type": "promotion_retry_started",
                        "target": target,
                        "before": None,
                        "after": after,
                        "created_at_utc": now,
                    },
                }
            except Exception:
                conn.rollback()
                raise

    def record_event(
        self,
        *,
        task_id: str,
        recording_id: str,
        user: str,
        event_type: str,
        target: Mapping[str, object] | Sequence[object] | None = None,
        before: Mapping[str, object] | Sequence[object] | None = None,
        after: Mapping[str, object] | Sequence[object] | None = None,
    ) -> dict[str, object]:
        self.initialize()
        event_id = str(uuid.uuid4())
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO labeling_task_events (
                event_id, task_id, recording_id, user, event_type,
                target_json, before_json, after_json, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                str(task_id),
                str(recording_id),
                str(user),
                str(event_type),
                _json_dumps(target or {}),
                _json_dumps(before or {}),
                _json_dumps(after or {}),
                now,
            ),
        )
        self.conn.commit()
        return {
            "event_id": event_id,
            "task_id": str(task_id),
            "recording_id": str(recording_id),
            "user": str(user),
            "event_type": str(event_type),
            "created_at_utc": now,
        }

    def list_events(
        self,
        *,
        task_id: str | None = None,
        event_type: str | None = None,
        recording_id: str | None = None,
        assignee_user: str | None = None,
        actor_user: str | None = None,
        since_utc: str | None = None,
        until_utc: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        self.initialize()
        sql = [
            """
            SELECT e.*, t.workflow_kind, t.dataset_id, t.title, t.component_name,
                   """
            + _TASK_ASSIGNEE_COLUMNS_SQL
            + """
            FROM labeling_task_events e
            JOIN labeling_tasks t ON t.task_id = e.task_id
            LEFT JOIN recording_assignments a ON a.recording_id = e.recording_id
            WHERE 1=1
            """
        ]
        params: list[object] = []
        if task_id:
            sql.append("AND e.task_id = ?")
            params.append(str(task_id))
        if event_type:
            sql.append("AND e.event_type = ?")
            params.append(str(event_type))
        if recording_id:
            sql.append("AND e.recording_id = ?")
            params.append(str(recording_id))
        if assignee_user:
            sql.append(
                f"AND {_TASK_ASSIGNEE_SQL} = ? AND {_TASK_ASSIGNMENT_STATUS_SQL} = 'active'"
            )
            params.append(str(assignee_user))
        if actor_user:
            sql.append("AND e.user = ?")
            params.append(str(actor_user))
        if since_utc:
            sql.append("AND e.created_at_utc >= ?")
            params.append(str(since_utc))
        if until_utc:
            sql.append("AND e.created_at_utc <= ?")
            params.append(str(until_utc))
        sql.append("ORDER BY e.created_at_utc DESC LIMIT ?")
        params.append(max(1, int(limit)))
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_event_for_target(
        self, *, task_id: str, event_type: str, target: Mapping[str, object]
    ) -> dict[str, object] | None:
        """Return the latest event for one exact canonical target object."""
        self.initialize()
        row = self.conn.execute(
            """
            SELECT * FROM labeling_task_events
            WHERE task_id = ? AND event_type = ? AND target_json = ?
            ORDER BY created_at_utc DESC, event_id DESC LIMIT 1;
            """,
            (str(task_id), str(event_type), _json_dumps(dict(target))),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def get_session_closure_event(self, session_id: str) -> dict[str, object] | None:
        """Return the latest audit event explaining why a browser session closed."""

        self.initialize()
        session_id = str(session_id).strip()
        if not session_id:
            return None
        closure_event_types = (
            "session_closed_by_assignment_change",
            "session_closed_by_task_completion",
            "session_superseded",
            "stale_session_closed",
            "session_closed",
        )
        placeholders = ", ".join("?" for _ in closure_event_types)
        rows = self.conn.execute(
            f"""
            SELECT e.*, t.workflow_kind, t.dataset_id, t.title, t.component_name,
                   {_TASK_ASSIGNEE_COLUMNS_SQL}
            FROM labeling_task_events e
            JOIN labeling_tasks t ON t.task_id = e.task_id
            LEFT JOIN recording_assignments a ON a.recording_id = e.recording_id
            WHERE e.event_type IN ({placeholders})
              AND e.target_json LIKE ?
            ORDER BY e.created_at_utc DESC
            LIMIT 50;
            """,
            (*closure_event_types, f"%{json.dumps(session_id, ensure_ascii=True)}%"),
        ).fetchall()
        for row in rows:
            event = _row_to_dict(row)
            target = event.get("target")
            if isinstance(target, Mapping) and str(target.get("session_id") or "") == session_id:
                return event
        return None

    def get_event(self, event_id: str) -> dict[str, object] | None:
        self.initialize()
        row = self.conn.execute(
            """
            SELECT e.*, t.workflow_kind, t.dataset_id, t.title, t.component_name,
                   t.scope_json, """
            + _TASK_ASSIGNEE_COLUMNS_SQL
            + """
            FROM labeling_task_events e
            JOIN labeling_tasks t ON t.task_id = e.task_id
            LEFT JOIN recording_assignments a ON a.recording_id = e.recording_id
            WHERE e.event_id = ?;
            """,
            (str(event_id),),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def task_summary_for_user(self, user: str, *, include_completed: bool = False) -> dict[str, object]:
        all_tasks = self.list_tasks_for_user(user, include_completed=True)
        tasks = all_tasks if include_completed else [task for task in all_tasks if str(task.get("state") or "") != "complete"]
        recordings: dict[str, dict[str, object]] = {}
        for assignment in self.list_assignments(assignee_user=str(user), status="active"):
            recording_id = str(assignment.get("recording_id") or "")
            if not recording_id:
                continue
            recordings.setdefault(
                recording_id,
                {
                    "recording_id": recording_id,
                    "assignee_user": assignment.get("assignee_user"),
                    "assignment_notes": assignment.get("notes"),
                    "tasks": [],
                    "counts": {},
                    "total_task_count": 0,
                    "incomplete_task_count": 0,
                    "startable_task_count": 0,
                    "non_startable_task_count": 0,
                    "complete_task_count": 0,
                    "workflow_counts": {},
                    "workflow_state_counts": {},
                    "component_counts": {},
                },
            )
        # A labeler's recordings are the ones assigned to them whole, plus
        # the ones where a task is theirs through its own assignee: those
        # recordings have no recording assignment at all.
        own_task_user = str(user).strip()
        visible_recording_ids = set(recordings) | {
            str(task["recording_id"])
            for task in all_tasks
            if str(task.get("task_assignee_user") or "") == own_task_user
        }
        for task in all_tasks:
            recording_id = str(task["recording_id"])
            if recording_id not in visible_recording_ids:
                continue
            entry = recordings.setdefault(
                recording_id,
                {
                    "recording_id": recording_id,
                    "assignee_user": task.get("assignee_user"),
                    "assignment_notes": task.get("assignment_notes"),
                    "tasks": [],
                    "counts": {},
                    "total_task_count": 0,
                    "incomplete_task_count": 0,
                    "startable_task_count": 0,
                    "non_startable_task_count": 0,
                    "complete_task_count": 0,
                    "workflow_counts": {},
                    "workflow_state_counts": {},
                    "component_counts": {},
                },
            )
            state = str(task.get("state") or "unknown")
            startable = state in LABELER_START_TASK_STATES
            if include_completed or state != "complete":
                entry["tasks"].append(task)  # type: ignore[index, union-attr]
            counts = entry["counts"]  # type: ignore[assignment]
            assert isinstance(counts, dict)
            counts[state] = int(counts.get(state, 0)) + 1
            entry["total_task_count"] = int(entry["total_task_count"]) + 1
            if state == "complete":
                entry["complete_task_count"] = int(entry["complete_task_count"]) + 1
            else:
                entry["incomplete_task_count"] = int(entry["incomplete_task_count"]) + 1
                if startable:
                    entry["startable_task_count"] = int(entry["startable_task_count"]) + 1
                else:
                    entry["non_startable_task_count"] = int(entry["non_startable_task_count"]) + 1
            workflow_counts = entry["workflow_counts"]  # type: ignore[assignment]
            assert isinstance(workflow_counts, dict)
            workflow_kind = str(task.get("workflow_kind") or "unknown")
            workflow_counts[workflow_kind] = int(workflow_counts.get(workflow_kind, 0)) + 1
            workflow_state_counts = entry["workflow_state_counts"]  # type: ignore[assignment]
            assert isinstance(workflow_state_counts, dict)
            workflow_entry = workflow_state_counts.setdefault(
                workflow_kind,
                {"total": 0, "incomplete": 0, "startable": 0, "non_startable": 0, "complete": 0, "states": {}},
            )
            assert isinstance(workflow_entry, dict)
            workflow_entry["total"] = int(workflow_entry.get("total", 0)) + 1
            workflow_entry["complete" if state == "complete" else "incomplete"] = int(
                workflow_entry.get("complete" if state == "complete" else "incomplete", 0)
            ) + 1
            if state != "complete":
                workflow_entry["startable" if startable else "non_startable"] = int(
                    workflow_entry.get("startable" if startable else "non_startable", 0)
                ) + 1
            workflow_states = workflow_entry.setdefault("states", {})
            assert isinstance(workflow_states, dict)
            workflow_states[state] = int(workflow_states.get(state, 0)) + 1
            component = str(task.get("component_name") or "").strip()
            if component:
                component_counts = entry["component_counts"]  # type: ignore[assignment]
                assert isinstance(component_counts, dict)
                component_counts[component] = int(component_counts.get(component, 0)) + 1
            if include_completed or state != "complete":
                entry_tasks = entry["tasks"]  # type: ignore[assignment]
                assert isinstance(entry_tasks, list)
                entry_tasks[-1] = _redact_user_summary_row(task)
        for entry in recordings.values():
            no_open_task_summary = _no_open_task_summary(entry)
            if no_open_task_summary is None:
                continue
            reason, message = no_open_task_summary
            entry["no_open_task_reason"] = reason
            entry["no_open_task_message"] = message
        failed_promotion_events = self.list_events(
            event_type="promotion_failed",
            assignee_user=str(user),
            limit=200,
        )
        promotion_success_events = self.list_events(
            event_type="promotion_success",
            assignee_user=str(user),
            limit=500,
        )
        resolved_failed_event_ids: set[str] = set()
        for event in promotion_success_events:
            target = event.get("target")
            if isinstance(target, Mapping):
                retry_of = str(target.get("retry_of_event_id") or "").strip()
                if retry_of:
                    resolved_failed_event_ids.add(retry_of)
        failed_promotions = [
            event
            for event in failed_promotion_events
            if str(event.get("event_id") or "") not in resolved_failed_event_ids
        ][:50]
        redacted_failed_promotions = [
            _redact_user_summary_row(event)
            for event in failed_promotions
        ]
        return {
            "user": str(user),
            "recording_count": len(recordings),
            "task_count": len(tasks),
            "total_task_count": len(all_tasks),
            "complete_task_count": sum(1 for task in all_tasks if str(task.get("state") or "") == "complete"),
            "incomplete_task_count": sum(1 for task in all_tasks if str(task.get("state") or "") != "complete"),
            "startable_task_count": sum(1 for task in all_tasks if str(task.get("state") or "") in LABELER_START_TASK_STATES),
            "non_startable_task_count": sum(
                1
                for task in all_tasks
                if str(task.get("state") or "") != "complete"
                and str(task.get("state") or "") not in LABELER_START_TASK_STATES
            ),
            "failed_promotion_count": len(redacted_failed_promotions),
            "failed_promotions": redacted_failed_promotions,
            "recordings": list(recordings.values()),
        }
