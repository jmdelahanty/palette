"""Which registered recording a dataset belongs to when it names only its session.

Some stores (the August 2026 sampled-training canaries) carry
``recording_id == session_uuid`` while the recording itself is registered
under another id, ``<session>_<protocol>``. Registering such a store as written
would add a second ``recordings`` row for the same recording.

This module owns the one rule that prevents that. It reads the registry and
writes nothing.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Optional


def resolve_session_named_recording(
    conn: sqlite3.Connection, recording_id: Optional[str], session_uuid: Optional[str]
) -> Optional[str]:
    """The registered recording a store means when it names only its session.

    The store belongs to the registered recording only when all of these hold:
    it names its recording by the bare session id; no recording is registered
    under that id; and exactly one recording is registered for that session.
    Anything else is returned unchanged, including a session with several
    recordings (one per camera), where the session name does not say which is
    meant.
    """

    if not recording_id or not session_uuid or recording_id != session_uuid:
        return recording_id
    if conn.execute(
        "SELECT 1 FROM recordings WHERE recording_id = ?;", (recording_id,)
    ).fetchone():
        return recording_id
    rows = conn.execute(
        "SELECT recording_id FROM recordings WHERE session_uuid = ? LIMIT 2;",
        (session_uuid,),
    ).fetchall()
    if len(rows) != 1:
        return recording_id
    return str(rows[0][0])


def resolve_dataset_recording_id(
    conn: sqlite3.Connection,
    recording_id: Optional[str],
    session_uuid: Optional[str],
    zarr_path: Path,
) -> Optional[str]:
    """The recording id a dataset row is written with.

    A store under ``recordings/`` that states no recording is taken to belong
    to the recording named like its session, as before. A bare session name is
    then resolved through :func:`resolve_session_named_recording`.
    """

    resolved = recording_id
    if resolved is None and session_uuid:
        path_text = str(zarr_path).replace("\\", "/").lower()
        if "/recordings/" in path_text:
            resolved = session_uuid
    return resolve_session_named_recording(conn, resolved, session_uuid)


def named_by_session_only(
    declared_recording_id: Optional[str],
    resolved_recording_id: Optional[str],
    authoritative_current_source: bool = False,
) -> bool:
    """True when a store reached its recording only through the session name.

    Such a store adds dataset rows. It must not write the recording's own
    fields (name, path, protocol): those stay as the recording's own archives
    wrote them.
    """

    return (
        not authoritative_current_source
        and resolved_recording_id is not None
        and declared_recording_id is not None
        and declared_recording_id != resolved_recording_id
    )


__all__ = [
    "named_by_session_only",
    "resolve_dataset_recording_id",
    "resolve_session_named_recording",
]
