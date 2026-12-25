"""Recording discovery: the ``recording_discovery`` view and protocol assay families.

Migration 085 adds two registry objects, both owned here; migration 088
replaces the view (see the end of this docstring):

``protocol_assay_assignments``
    One row per exact ``protocol_name``: the assay family it belongs to and
    whether it is an experimental or a control protocol. Protocol names are
    free text chosen at acquisition, so the assay a recording belongs to is a
    curated assignment, not something parsed from the name. The rows come
    from a reviewed assignment file
    (``fisheye/shared/protocol_assay_assignments_v1.json``) written by
    ``python -m fisheye.registry.protocol_assays --apply``. The table holds
    that file's content; the file in git is the record of who decided what.

``recording_discovery``
    One row per ``recordings`` row, for answering "which recordings exist for
    this species, age, line, assay or fish, and where are their files". It
    reads, and does not re-derive:

    - recording context and the acquisition dataset from
      ``recording_overview``, which owns the acquisition-dataset rule;
    - species, dpf, line, sex and fish ids of that dataset from
      ``dataset_context_current``;
    - effective fish ids (MetaZebrobot corrections applied) from
      ``recording_subjects_effective``;
    - the assay family from ``protocol_assay_assignments``. A protocol with no
      row reads ``'unclassified'``; a recording with no protocol reads
      ``'no_protocol'``. Neither is dropped;
    - the stimulus modes and chaser contents of the dataset's latest stimulus
      runs, which are evidence independent of the assignment;
    - the recording's training zarr: the newest non-missing ``training``
      dataset, else the newest ``recovered_training`` one
      (``training_zarr_use`` says which; ``training_zarr_count`` counts both);
    - full-frame and crop video locations from ``acquisition_video_streams``.
      A single-file stream gives ``*_video_path``. A clip-collection stream
      (unified recordings) has no single file; it gives
      ``*_clip_index_path``, the recording clip index that lists the clip
      videos, and ``*_clip_count``.

The view adds no rule of its own beyond the column choices documented on each
column below; a value it cannot determine stays NULL.

Migration 088 (the intake class) replaces the 085 definition
(:data:`RECORDING_DISCOVERY_V1_SQL`) with :func:`recording_discovery_sql`.
Every earlier column keeps its position and, for a recording whose
``intake_class`` is not ``'external_unsealed_v1'``, its value. The new
definition:

- appends ``intake_class`` and the never-null ``intake_class_label``
  (``'not_recorded'`` for NULL), read from ``recording_overview``;
- for an ``'external_unsealed_v1'`` recording, shows the subject columns it
  reads from ``dataset_context_current`` only when that view's
  ``subject_identity_status`` is ``'explicit'`` or ``'partial'``, that is
  when the recording has ``recording_subjects`` rows. Otherwise they are NULL
  and ``subject_identity_status`` reads ``'missing'``: ``dataset_context_current``
  falls back to ``provenance`` for species, dpf, line, genotype, sex and
  subject count, and a value some stage wrote there must not read as a
  declared subject (docs/design/2026-12-24-external-orange-intake, section 8).
  Rig, arena, camera, canvas, dish and protocol are closed the same way in
  ``recording_overview``.

As in :mod:`fisheye.registry.recording_overview_view`, each definition is
frozen text for the migration that created it: 085 executes
:data:`RECORDING_DISCOVERY_V1_SQL` and only 088 executes
:func:`recording_discovery_sql`.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Tuple

from .recording_intake_class import (
    INTAKE_CLASS_COLUMN,
    INTAKE_CLASS_LABEL_COLUMN,
    is_external_sql,
    is_not_external_sql,
)

ASSAY_ASSIGNMENTS_TABLE = "protocol_assay_assignments"
RECORDING_DISCOVERY_VIEW = "recording_discovery"

ASSAY_ROLES: Tuple[str, ...] = ("experimental", "control")
UNCLASSIFIED_ASSAY = "unclassified"
NO_PROTOCOL_ASSAY = "no_protocol"
RESERVED_ASSAY_FAMILIES: Tuple[str, ...] = (UNCLASSIFIED_ASSAY, NO_PROTOCOL_ASSAY)

ASSAY_ASSIGNMENTS_TABLE_SQL = """
            CREATE TABLE IF NOT EXISTS protocol_assay_assignments (
                protocol_name TEXT PRIMARY KEY,
                assay_family TEXT NOT NULL,
                assay_role TEXT NOT NULL,
                vocabulary_id TEXT NOT NULL,
                note TEXT,
                assignment_method TEXT NOT NULL,
                assigned_by TEXT NOT NULL,
                assigned_at_utc TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                CHECK(length(trim(protocol_name)) > 0),
                CHECK(length(trim(assay_family)) > 0),
                CHECK(assay_family NOT IN ('unclassified', 'no_protocol')),
                CHECK(assay_role IN ('experimental', 'control')),
                CHECK(length(trim(vocabulary_id)) > 0),
                CHECK(length(trim(assignment_method)) > 0),
                CHECK(length(trim(assigned_by)) > 0),
                CHECK(length(source_sha256) = 64)
            );
"""

ASSAY_ASSIGNMENTS_INDEX_SQL: Tuple[str, ...] = (
    """
            CREATE INDEX IF NOT EXISTS idx_protocol_assay_assignments_family
            ON protocol_assay_assignments(assay_family, assay_role, protocol_name);
""",
)

# Objects the view reads. The migration creates the view only when all exist.
VIEW_DEPENDENCIES: Tuple[str, ...] = (
    "recordings",
    "datasets",
    "recording_overview",
    "dataset_context_current",
    "recording_subjects_effective",
    "recording_stimulus_runs",
    "recording_stimulus_modes",
    "recording_chasers",
    "acquisition_video_streams",
    ASSAY_ASSIGNMENTS_TABLE,
)


ASSIGNMENT_COLUMNS: Tuple[str, ...] = (
    "protocol_name",
    "assay_family",
    "assay_role",
    "vocabulary_id",
    "note",
    "assignment_method",
    "assigned_by",
    "assigned_at_utc",
    "source_path",
    "source_sha256",
    "created_utc",
    "updated_utc",
)


class RegistryProtocolAssayAssignmentsMixin:
    def replace_protocol_assay_assignments(
        self,
        assignments: Iterable[Mapping[str, Any]],
        *,
        vocabulary_id: str,
        assignment_method: str,
        assigned_by: str,
        source_path: str,
        source_sha256: str,
        assigned_at_utc: str,
    ) -> None:
        """Make ``protocol_assay_assignments`` equal to one assignment file, in one transaction.

        A protocol absent from ``assignments`` loses its row and reads
        ``'unclassified'`` again. ``created_utc`` is kept for a protocol that
        already had a row. Validation of the file is the caller's
        (:mod:`fisheye.registry.protocol_assays`); the table's CHECK
        constraints refuse reserved families, unknown roles and blanks.
        """

        if not self._sqlite_object_exists(ASSAY_ASSIGNMENTS_TABLE, object_types=("table",)):
            raise RuntimeError(
                f"Registry has no {ASSAY_ASSIGNMENTS_TABLE} table; migration 085 is not applied."
            )
        rows = [dict(row) for row in assignments]
        with self._maybe_transaction():
            created = dict(
                self.conn.execute(
                    f"SELECT protocol_name, created_utc FROM {ASSAY_ASSIGNMENTS_TABLE};"
                ).fetchall()
            )
            self.conn.execute(f"DELETE FROM {ASSAY_ASSIGNMENTS_TABLE};")
            for row in rows:
                name = str(row["protocol_name"])
                payload = {
                    "protocol_name": name,
                    "assay_family": str(row["assay_family"]),
                    "assay_role": str(row["assay_role"]),
                    "vocabulary_id": vocabulary_id,
                    "note": row.get("note"),
                    "assignment_method": assignment_method,
                    "assigned_by": assigned_by,
                    "assigned_at_utc": assigned_at_utc,
                    "source_path": source_path,
                    "source_sha256": source_sha256,
                    "created_utc": created.get(name, assigned_at_utc),
                    "updated_utc": assigned_at_utc,
                }
                self.conn.execute(
                    f"INSERT INTO {ASSAY_ASSIGNMENTS_TABLE} ({', '.join(ASSIGNMENT_COLUMNS)}) "
                    f"VALUES ({', '.join(':' + name for name in ASSIGNMENT_COLUMNS)});",
                    payload,
                )


def _stream_columns(alias: str, prefix: str) -> list[str]:
    path = (
        f"CASE WHEN {alias}.video_path IS NULL THEN NULL"
        f" WHEN {alias}.video_path LIKE '/%' THEN {alias}.video_path"
        f" ELSE rtrim(ro.recording_path, '/') || '/' || {alias}.video_path END"
    )
    clip_index = (
        f"CASE WHEN {alias}.clip_index IS NULL THEN NULL"
        f" WHEN {alias}.clip_index LIKE '/%' THEN {alias}.clip_index"
        f" ELSE rtrim(ro.recording_path, '/') || '/' || {alias}.clip_index END"
    )
    return [
        f"COALESCE({alias}.stream_rows, 0) AS {prefix}_stream_rows",
        f"{path} AS {prefix}_video_path",
        f"{alias}.video_exists AS {prefix}_video_exists",
        f"{alias}.video_bytes AS {prefix}_video_bytes",
        f"{clip_index} AS {prefix}_clip_index_path",
        f"{alias}.clip_count AS {prefix}_clip_count",
    ]


def _stream_cte(alias: str, output_kind: str) -> str:
    # Several streams of one kind for one dataset: no single answer, so the
    # path columns read NULL and *_stream_rows says why.
    return f"""{alias} AS (
                SELECT
                    v.dataset_id AS dataset_id,
                    COUNT(*) AS stream_rows,
                    CASE WHEN COUNT(*) = 1 THEN MAX(v.video_path) END AS video_path,
                    CASE WHEN COUNT(*) = 1 THEN MAX(v.video_exists) END AS video_exists,
                    CASE WHEN COUNT(*) = 1
                         THEN MAX(json_extract(v.files_json, '$.video.size_bytes')) END AS video_bytes,
                    CASE WHEN COUNT(*) = 1
                         THEN MAX(json_extract(v.contract_json, '$.recording_clip_index')) END AS clip_index,
                    CASE WHEN COUNT(*) = 1
                         THEN MAX(json_extract(v.contract_json, '$.member_count')) END AS clip_count
                FROM acquisition_video_streams v
                WHERE v.output_kind = '{output_kind}'
                GROUP BY v.dataset_id
            )"""


# ``dataset_context_current.subject_identity_status`` values that mean the
# recording has ``recording_subjects`` rows.
DECLARED_SUBJECT_STATUSES: Tuple[str, ...] = ("explicit", "partial")
MISSING_SUBJECT_STATUS = "missing"


def _discovery_sql(*, intake_class: bool) -> str:
    # ``intake_class=False`` must keep returning the migration-085 text byte
    # for byte: it is what every registry at schema 85..87 stores.
    declared = ", ".join(f"'{status}'" for status in DECLARED_SUBJECT_STATUSES)

    def subject(expression: str, name: str) -> str:
        """A subject column read from ``dataset_context_current``."""

        if not intake_class:
            return f"{expression} AS {name}"
        return (
            f"CASE WHEN {is_not_external_sql('ro.' + INTAKE_CLASS_COLUMN)}"
            f" OR dcc.subject_identity_status IN ({declared})"
            f" THEN {expression} END AS {name}"
        )

    subject_identity_status = "dcc.subject_identity_status AS subject_identity_status"
    if intake_class:
        subject_identity_status = (
            f"CASE WHEN {is_external_sql('ro.' + INTAKE_CLASS_COLUMN)}"
            f" AND dcc.subject_identity_status NOT IN ({declared})"
            f" THEN '{MISSING_SUBJECT_STATUS}' ELSE dcc.subject_identity_status END"
            " AS subject_identity_status"
        )
    started_iso = (
        "CASE WHEN ro.started_utc GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]-[0-9][0-9]-[0-9][0-9]*'"
        " THEN substr(ro.started_utc, 1, 13) || ':' || substr(ro.started_utc, 15, 2) || ':'"
        " || substr(ro.started_utc, 18) ELSE ro.started_utc END"
    )
    columns = [
        # Identity and time.
        "ro.recording_id AS recording_id",
        "ro.recording_name AS recording_name",
        "ro.recording_type AS recording_type",
        "ro.started_utc AS started_utc",
        f"{started_iso} AS started_utc_iso",
        "substr(ro.started_utc, 1, 10) AS recording_date",
        # Whether a registered, non-missing source dataset backs the recording.
        "CASE WHEN ro.acquisition_dataset_id IS NULL THEN 0 ELSE 1 END AS source_available",
        "ro.acquisition_dataset_id AS acquisition_dataset_id",
        # Context.
        "ro.rig_id AS rig_id",
        "ro.arena_id AS arena_id",
        "ro.camera_id AS camera_id",
        "ro.canvas_name AS canvas_name",
        "ro.dish_design AS dish_design",
        "ro.protocol_name AS protocol_name",
        # Assay.
        "CASE WHEN pa.protocol_name IS NOT NULL THEN pa.assay_family"
        f" WHEN NULLIF(TRIM(ro.protocol_name), '') IS NULL THEN '{NO_PROTOCOL_ASSAY}'"
        f" ELSE '{UNCLASSIFIED_ASSAY}' END AS assay_family",
        "pa.assay_role AS assay_role",
        "pa.vocabulary_id AS assay_vocabulary_id",
        "sm.stimulus_modes AS stimulus_modes",
        "COALESCE(ch.chaser_count, 0) AS chaser_count",
        "COALESCE(ch.aggressive_chaser_count, 0) AS aggressive_chaser_count",
        "COALESCE(ch.inert_chaser_count, 0) AS inert_chaser_count",
        "CASE WHEN COALESCE(sm.has_chaser_mode, 0) = 1 OR COALESCE(ch.chaser_count, 0) > 0"
        " THEN 1 ELSE 0 END AS chaser_stimulus_recorded",
        # Subject.
        subject("dcc.species_effective", "species"),
        subject("dcc.dpf_at_acquisition_effective", "dpf_at_acquisition"),
        subject("dcc.line_strain_effective", "line_strain"),
        subject("dcc.genotype_effective", "genotype"),
        subject("dcc.sex_effective", "sex"),
        subject("dcc.subject_count_effective", "subject_count"),
        subject_identity_status,
        subject("dcc.subject_id", "subject_id"),
        subject("dcc.subject_ids_json", "subject_ids_json"),
        "fish.effective_subject_ids_json AS effective_subject_ids_json",
        "COALESCE(fish.fish_correction_count, 0) AS fish_correction_count",
        subject("dcc.dish_id", "dish_id"),
        subject("dcc.cross_id", "cross_id"),
        subject("dcc.species_values_json", "species_values_json"),
        subject("dcc.dpf_values_json", "dpf_values_json"),
        # Files.
        "ro.recording_path AS recording_path",
        "dcc.zarr_path AS analysis_zarr_path",
        "tr.zarr_path AS training_zarr_path",
        "tr.zarr_use AS training_zarr_use",
        "COALESCE(tr.candidates, 0) AS training_zarr_count",
    ]
    columns += _stream_columns("fs", "full")
    columns += _stream_columns("cs", "crop")
    if intake_class:
        # Appended last, so every earlier column keeps its position.
        columns += [
            f"ro.{INTAKE_CLASS_COLUMN} AS {INTAKE_CLASS_COLUMN}",
            f"ro.{INTAKE_CLASS_LABEL_COLUMN} AS {INTAKE_CLASS_LABEL_COLUMN}",
        ]
    joined = ",\n                ".join(columns)
    return f"""
            CREATE VIEW recording_discovery AS
            WITH latest_runs AS (
                SELECT dataset_id, stimulus_run_id
                FROM recording_stimulus_runs
                WHERE is_latest = 1
            ),
            sm AS (
                SELECT
                    dataset_id,
                    group_concat(stimulus_mode, ',') AS stimulus_modes,
                    MAX(CASE WHEN stimulus_mode = 'CHASER' THEN 1 ELSE 0 END) AS has_chaser_mode
                FROM (
                    SELECT DISTINCT m.dataset_id AS dataset_id, m.stimulus_mode AS stimulus_mode
                    FROM recording_stimulus_modes m
                    JOIN latest_runs lr
                      ON lr.dataset_id = m.dataset_id
                     AND lr.stimulus_run_id = m.stimulus_run_id
                    WHERE m.stimulus_mode IS NOT NULL
                    ORDER BY m.dataset_id, m.stimulus_mode
                )
                GROUP BY dataset_id
            ),
            ch AS (
                SELECT
                    c.dataset_id AS dataset_id,
                    COUNT(*) AS chaser_count,
                    SUM(CASE WHEN c.behavior_class = 'aggressive' THEN 1 ELSE 0 END) AS aggressive_chaser_count,
                    SUM(CASE WHEN c.behavior_class = 'inert' THEN 1 ELSE 0 END) AS inert_chaser_count
                FROM recording_chasers c
                JOIN latest_runs lr
                  ON lr.dataset_id = c.dataset_id
                 AND lr.stimulus_run_id = c.stimulus_run_id
                GROUP BY c.dataset_id
            ),
            fish AS (
                SELECT
                    recording_id,
                    json_group_array(effective_subject_id) AS effective_subject_ids_json,
                    SUM(has_correction) AS fish_correction_count
                FROM (
                    SELECT
                        recording_id,
                        effective_subject_id,
                        MAX(CASE WHEN correction_id IS NULL THEN 0 ELSE 1 END) AS has_correction
                    FROM recording_subjects_effective
                    WHERE effective_subject_id IS NOT NULL
                    GROUP BY recording_id, effective_subject_id
                    ORDER BY recording_id, effective_subject_id
                )
                GROUP BY recording_id
            ),
            training_candidates AS (
                SELECT
                    d.recording_id AS recording_id,
                    d.zarr_path AS zarr_path,
                    d.zarr_use AS zarr_use,
                    COUNT(*) OVER (PARTITION BY d.recording_id) AS candidates,
                    ROW_NUMBER() OVER (
                        PARTITION BY d.recording_id
                        ORDER BY
                            CASE WHEN d.zarr_use = 'training' THEN 0 ELSE 1 END,
                            COALESCE(d.last_seen_utc, '') DESC,
                            COALESCE(d.created_utc, '') DESC,
                            d.dataset_id DESC
                    ) AS _rn
                FROM datasets d
                WHERE d.recording_id IS NOT NULL
                  AND d.zarr_use IN ('training', 'recovered_training')
                  AND (d.status IS NULL OR d.status != 'missing')
            ),
            tr AS (
                SELECT recording_id, zarr_path, zarr_use, candidates
                FROM training_candidates
                WHERE _rn = 1
            ),
            {_stream_cte("fs", "full")},
            {_stream_cte("cs", "crop")}
            SELECT
                {joined}
            FROM recording_overview ro
            LEFT JOIN dataset_context_current dcc ON dcc.dataset_id = ro.acquisition_dataset_id
            LEFT JOIN protocol_assay_assignments pa ON pa.protocol_name = ro.protocol_name
            LEFT JOIN sm ON sm.dataset_id = ro.acquisition_dataset_id
            LEFT JOIN ch ON ch.dataset_id = ro.acquisition_dataset_id
            LEFT JOIN fish ON fish.recording_id = ro.recording_id
            LEFT JOIN tr ON tr.recording_id = ro.recording_id
            LEFT JOIN fs ON fs.dataset_id = ro.acquisition_dataset_id
            LEFT JOIN cs ON cs.dataset_id = ro.acquisition_dataset_id;
            """


# The migration-085 definition, frozen: no ``intake_class`` reference.
RECORDING_DISCOVERY_V1_SQL = _discovery_sql(intake_class=False)


def recording_discovery_sql() -> str:
    """CREATE VIEW statement of the current ``recording_discovery`` (migration 088)."""

    return _discovery_sql(intake_class=True)


__all__ = [
    "ASSIGNMENT_COLUMNS",
    "ASSAY_ASSIGNMENTS_INDEX_SQL",
    "ASSAY_ASSIGNMENTS_TABLE",
    "ASSAY_ASSIGNMENTS_TABLE_SQL",
    "ASSAY_ROLES",
    "DECLARED_SUBJECT_STATUSES",
    "MISSING_SUBJECT_STATUS",
    "NO_PROTOCOL_ASSAY",
    "RECORDING_DISCOVERY_V1_SQL",
    "RECORDING_DISCOVERY_VIEW",
    "RESERVED_ASSAY_FAMILIES",
    "RegistryProtocolAssayAssignmentsMixin",
    "UNCLASSIFIED_ASSAY",
    "VIEW_DEPENDENCIES",
    "recording_discovery_sql",
]
