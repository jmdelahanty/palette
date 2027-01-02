"""Recording intake class: the ``recordings.intake_class`` column and its triggers.

Migration 088 adds the column and four triggers, all owned here
(docs/design/2026-12-24-external-orange-intake, sections 4, 7 and 8).

``recordings.intake_class``
    Which intake route admitted the recording. Only
    ``'external_unsealed_v1'`` is written today; NULL is every lab recording,
    old or new, because the lab's sealed route writes no label
    (``'sealed_transfer_v2'`` is an allowed value that nothing writes yet).
    Nullable, with no column CHECK: a CHECK could not be
    widened for a third class without rebuilding the table, so the allowed
    values are held by two triggers that a later migration can replace.
    ``'not_recorded'`` is never a stored value. It is the label the
    ``recording_overview`` and ``recording_discovery`` views give to NULL in
    their never-null ``intake_class_label`` column, so that a filter such as
    ``intake_class_label <> 'external_unsealed_v1'`` keeps the unlabelled rows.

Value triggers (``recordings``, BEFORE INSERT and BEFORE UPDATE OF
``intake_class``)
    Abort unless the new value is NULL or one of :data:`INTAKE_CLASSES`.

Immutability trigger (``recordings``, BEFORE UPDATE OF ``intake_class``)
    Aborts a change of a class that is set (to another class or to NULL), and
    aborts giving a class to a row that already has a
    ``recording_identity_current`` row. So a recording that has an identity
    and no class never gains one: history is not relabelled. A row with no
    class and no identity row is not protected by this trigger: an UPDATE can
    give it either class. No code performs that UPDATE: registration writes
    the class only in the INSERT that creates the row, and refuses an import
    that finds a row without a class under its recording id (a row another
    store created before the recording was registered). Recordings registered
    before the identity authority existed have no identity row either, and
    nothing but the code's own checks keeps an UPDATE from labelling one.

Duplicate frame-table trigger (``recording_identity_revisions``, BEFORE INSERT)
    An external recording's identity claim carries one optional block,
    ``session_id_minting`` = ``{"profile", "camera_serial",
    "frame_table_sha256"}``. The trigger aborts a revision whose evidence
    carries a ``frame_table_sha256`` that the evidence of a revision of a
    different ``recording_id`` already carries (the same frame table under
    another camera serial, for example). It does nothing when the block is
    absent, so sealed claims are unaffected, and a second evidence row for the
    same ``recording_id`` passes. It reads the claim through
    ``recording_identity_revisions.evidence_digest`` ->
    ``recording_identity_evidence.evidence_json``; evidence is inserted before
    its revision.

The class names are owned by :mod:`fisheye.shared.intake_class`; this module
takes them from there. The text of the two value triggers is what migration
088 stored and is kept here as a literal, so a class added to the shared tuple
later cannot change what 088 creates: it needs its own migration that replaces
the triggers.

Nothing in this module writes the column (``registered_intake_class`` reads
it, read-only). The one writer is the INSERT in
``RegistryRecordingIdentityMixin.project_regular_source_recording_identity``.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Final, Tuple

from fisheye.shared.intake_class import (
    INTAKE_CLASS_EXTERNAL,
    INTAKE_CLASS_SEALED,
)

INTAKE_CLASS_COLUMN: Final = "intake_class"
INTAKE_CLASS_LABEL_COLUMN: Final = "intake_class_label"
INTAKE_CLASS_COLUMNS: Final = {INTAKE_CLASS_COLUMN: "TEXT"}

SEALED_TRANSFER_INTAKE_CLASS: Final = INTAKE_CLASS_SEALED
EXTERNAL_UNSEALED_INTAKE_CLASS: Final = INTAKE_CLASS_EXTERNAL
INTAKE_CLASSES: Final[Tuple[str, ...]] = (
    SEALED_TRANSFER_INTAKE_CLASS,
    EXTERNAL_UNSEALED_INTAKE_CLASS,
)
# View label of a NULL class. Refused as a stored value.
INTAKE_CLASS_NOT_RECORDED_LABEL: Final = "not_recorded"

FRAME_TABLE_SHA256_JSON_PATH: Final = "$.session_id_minting.frame_table_sha256"

# The ``recordings`` columns an external recording's own store states (design
# section 3): its identity, where it lies, the camera serial from the file
# name, the route's default recording type, and the experiment-context status
# the archive owner writes for a recording without an H5 ("absent"). Every
# other column the registry mirrors from a store root is a fact the producer
# did not record (start time, rig, arena, canvas, protocol, dish, context
# source, intent, data origin). For a root that declares the external class
# the registry's extractor returns NULL for those, whatever a root attribute,
# the session context or the manifest says.
EXTERNAL_RECORDING_CONTEXT_FIELDS: Final = frozenset(
    {
        "recording_id",
        "session_uuid",
        "recording_name",
        "recording_path",
        "camera_id",
        "recording_type",
        "recording_subtype",
        "behavior_mode",
        "artifact_schema_id",
        "experiment_context_status",
        "experiment_context_source",
        "experiment_context_status_detail",
        "stimulus_runs_available",
        INTAKE_CLASS_COLUMN,
    }
)

# What the registry's projection reads about the acquisition and writes to
# ``provenance``, and the other Orange did not record: every camera setting
# (the keys of ``extractors.snapshot_camera.camera_provenance_fields``) and
# the dish. Written as NULL for an external recording.
EXTERNAL_UNRECORDED_ACQUISITION_FIELDS: Final[Tuple[str, ...]] = (
    "exposure",
    "exposure_unit",
    "gain",
    "frame_rate",
    "pixel_format",
    "binning",
    "adc",
    "camera_model",
    "camera_serial",
    "camera_metadata_json",
    "dish_design",
)

VALUE_INSERT_TRIGGER: Final = "recordings_reject_unknown_intake_class_insert"
VALUE_UPDATE_TRIGGER: Final = "recordings_reject_unknown_intake_class_update"
IMMUTABILITY_TRIGGER: Final = "recordings_reject_intake_class_change"
DUPLICATE_FRAME_TABLE_TRIGGER: Final = (
    "recording_identity_revisions_reject_duplicate_frame_table"
)

UNKNOWN_VALUE_MESSAGE: Final = (
    "recordings.intake_class must be NULL, sealed_transfer_v2 or external_unsealed_v1"
)
IMMUTABLE_MESSAGE: Final = "recordings.intake_class is immutable once set"
IDENTITY_BOUND_MESSAGE: Final = (
    "recordings.intake_class cannot be added to a recording that has an identity"
)
DUPLICATE_FRAME_TABLE_MESSAGE: Final = (
    "frame table is already registered under a different recording id"
)

# The allowed list as migration 088 stored it. A literal on purpose: see the
# module docstring. ``test_registry_recording_intake_class`` pins the stored
# trigger text, and a test keeps this list equal to the shared names.
_ALLOWED_SQL: Final = "'sealed_transfer_v2', 'external_unsealed_v1'"

# SQL fragments for the views: is this row's class the external one?
# ``IS`` / ``IS NOT`` so that a NULL class reads as "not external".


def is_external_sql(column: str) -> str:
    return f"{column} IS '{EXTERNAL_UNSEALED_INTAKE_CLASS}'"


def is_not_external_sql(column: str) -> str:
    return f"{column} IS NOT '{EXTERNAL_UNSEALED_INTAKE_CLASS}'"


def intake_class_label_sql(column: str) -> str:
    return f"COALESCE({column}, '{INTAKE_CLASS_NOT_RECORDED_LABEL}')"


VALUE_INSERT_TRIGGER_SQL: Final = f"""
            CREATE TRIGGER IF NOT EXISTS {VALUE_INSERT_TRIGGER}
            BEFORE INSERT ON recordings
            WHEN NEW.intake_class IS NOT NULL
             AND NEW.intake_class NOT IN ({_ALLOWED_SQL})
            BEGIN
                SELECT RAISE(ABORT, '{UNKNOWN_VALUE_MESSAGE}');
            END;
"""

VALUE_UPDATE_TRIGGER_SQL: Final = f"""
            CREATE TRIGGER IF NOT EXISTS {VALUE_UPDATE_TRIGGER}
            BEFORE UPDATE OF intake_class ON recordings
            WHEN NEW.intake_class IS NOT NULL
             AND NEW.intake_class NOT IN ({_ALLOWED_SQL})
            BEGIN
                SELECT RAISE(ABORT, '{UNKNOWN_VALUE_MESSAGE}');
            END;
"""

IMMUTABILITY_TRIGGER_SQL: Final = f"""
            CREATE TRIGGER IF NOT EXISTS {IMMUTABILITY_TRIGGER}
            BEFORE UPDATE OF intake_class ON recordings
            WHEN NEW.intake_class IS NOT OLD.intake_class
             AND (
                 OLD.intake_class IS NOT NULL
                 OR EXISTS (
                     SELECT 1 FROM recording_identity_current current_identity
                     WHERE current_identity.recording_id = OLD.recording_id
                 )
             )
            BEGIN
                SELECT RAISE(ABORT, '{IMMUTABLE_MESSAGE}')
                WHERE OLD.intake_class IS NOT NULL;
                SELECT RAISE(ABORT, '{IDENTITY_BOUND_MESSAGE}');
            END;
"""

# ``new_evidence`` is one row by primary key and its NOT NULL test is decided
# there, so a claim without the block never reaches the scan of the others.
DUPLICATE_FRAME_TABLE_TRIGGER_SQL: Final = f"""
            CREATE TRIGGER IF NOT EXISTS {DUPLICATE_FRAME_TABLE_TRIGGER}
            BEFORE INSERT ON recording_identity_revisions
            WHEN EXISTS (
                SELECT 1
                FROM recording_identity_evidence new_evidence
                CROSS JOIN recording_identity_revisions other_revision
                CROSS JOIN recording_identity_evidence other_evidence
                WHERE new_evidence.evidence_digest = NEW.evidence_digest
                  AND json_extract(
                          new_evidence.evidence_json,
                          '{FRAME_TABLE_SHA256_JSON_PATH}'
                      ) IS NOT NULL
                  AND other_revision.recording_id != NEW.recording_id
                  AND other_evidence.evidence_digest = other_revision.evidence_digest
                  AND json_extract(
                          other_evidence.evidence_json,
                          '{FRAME_TABLE_SHA256_JSON_PATH}'
                      ) = json_extract(
                          new_evidence.evidence_json,
                          '{FRAME_TABLE_SHA256_JSON_PATH}'
                      )
            )
            BEGIN
                SELECT RAISE(ABORT, '{DUPLICATE_FRAME_TABLE_MESSAGE}');
            END;
"""

RECORDINGS_TRIGGER_SQL: Final[Tuple[Tuple[str, str], ...]] = (
    (VALUE_INSERT_TRIGGER, VALUE_INSERT_TRIGGER_SQL),
    (VALUE_UPDATE_TRIGGER, VALUE_UPDATE_TRIGGER_SQL),
    (IMMUTABILITY_TRIGGER, IMMUTABILITY_TRIGGER_SQL),
)


def registered_intake_class(registry_path: Path, recording_id: str) -> str | None:
    """The stored class of one recording, read with SQLite ``mode=ro``.

    None when the row has no class, when there is no row, and when the
    registry has no ``intake_class`` column yet (a schema before 88). The
    database is never created or migrated by this read.
    """

    path = Path(registry_path).expanduser().resolve()
    if not path.is_file():
        return None
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(recordings)")}
        if INTAKE_CLASS_COLUMN not in columns:
            return None
        row = conn.execute(
            f"SELECT {INTAKE_CLASS_COLUMN} FROM recordings WHERE recording_id = ?;",
            (recording_id,),
        ).fetchone()
    finally:
        conn.close()
    return None if row is None else row[0]

__all__ = [
    "DUPLICATE_FRAME_TABLE_MESSAGE",
    "DUPLICATE_FRAME_TABLE_TRIGGER",
    "DUPLICATE_FRAME_TABLE_TRIGGER_SQL",
    "EXTERNAL_RECORDING_CONTEXT_FIELDS",
    "EXTERNAL_UNRECORDED_ACQUISITION_FIELDS",
    "EXTERNAL_UNSEALED_INTAKE_CLASS",
    "FRAME_TABLE_SHA256_JSON_PATH",
    "IDENTITY_BOUND_MESSAGE",
    "IMMUTABILITY_TRIGGER",
    "IMMUTABILITY_TRIGGER_SQL",
    "IMMUTABLE_MESSAGE",
    "INTAKE_CLASSES",
    "INTAKE_CLASS_COLUMN",
    "INTAKE_CLASS_COLUMNS",
    "INTAKE_CLASS_LABEL_COLUMN",
    "INTAKE_CLASS_NOT_RECORDED_LABEL",
    "RECORDINGS_TRIGGER_SQL",
    "SEALED_TRANSFER_INTAKE_CLASS",
    "UNKNOWN_VALUE_MESSAGE",
    "VALUE_INSERT_TRIGGER",
    "VALUE_INSERT_TRIGGER_SQL",
    "VALUE_UPDATE_TRIGGER",
    "VALUE_UPDATE_TRIGGER_SQL",
    "intake_class_label_sql",
    "is_external_sql",
    "is_not_external_sql",
    "registered_intake_class",
]
