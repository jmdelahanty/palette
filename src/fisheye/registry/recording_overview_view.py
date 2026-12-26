"""The ``recording_overview`` view: its one owner of SQL.

``recording_overview`` has one row per ``recordings`` row. Migrations 001 and
003/004 created the original definition (:data:`RECORDING_OVERVIEW_V1_SQL`);
the unified-acquisition migration (080) replaces it with
:data:`RECORDING_OVERVIEW_V2_SQL`, which keeps every original column, value
and row and appends:

- ``acquisition_dataset_id``: the dataset whose provenance and encoder rows
  supply the acquisition columns. It is the recording's current analysis
  dataset (newest-seen ``zarr_use='analysis'`` dataset that is not
  ``'missing'``, as in ``recording_run_members``); a recording without one
  falls back to its newest non-missing source dataset (``zarr_origin='source'``
  or ``artifact_kind='source_recording'``). ``acquisition_dataset_candidates``
  counts the datasets that qualified.
- recording context from ``recordings`` (canvas, intent, origin, context
  source). ``rig_id``, ``arena_id``, ``camera_id``, ``protocol_name`` and
  ``canvas_name`` fall back to the acquisition dataset's provenance snapshot,
  with the same precedence as ``dataset_context_current``: provenance carries
  those fields only for datasets registered before their recording row, from
  the same context the recording row is written from.
- camera and video-probe fields of the acquisition dataset's ``provenance``.
- the MP4-tag encoder fields recorded in ``provenance`` (``provenance_encoder_*``).
  Legacy imports parse them from the full-frame video's container comment.
- full-frame (``full_*``) and crop (``crop_*``) encoder settings READ from
  ``acquisition_video_stream_encoders``, aggregated over the acquisition
  dataset's streams of that output kind. A field shows its value when every
  stream that recorded it agrees and NULL otherwise; ``*_encoder_conflict`` is
  1 when any field disagreed. ``*_encoder_rows`` counts the streams and
  ``*_encoder_summaries_read`` those whose recorder summary was read, so a NULL
  field from a missing summary is distinguishable from no stream at all.

The MP4-tag fields and the recorder-summary fields are kept apart: they come
from different Orange artifacts and their vocabularies (for example ``rc``
against ``rate_control_strategy``) have not been shown to agree.

The intake-class migration (088) replaces that definition with
:func:`recording_overview_sql`. It keeps every column, value and row of
:data:`RECORDING_OVERVIEW_V2_SQL` for a recording whose
``recordings.intake_class`` is not ``'external_unsealed_v1'``, and:

- appends ``intake_class`` (the ``recordings`` column, NULL for a recording
  admitted before the label existed) and the never-null
  ``intake_class_label`` (``'not_recorded'`` for NULL);
- for an ``'external_unsealed_v1'`` recording, shows ``rig_id``,
  ``arena_id``, ``camera_id``, ``protocol_name``, ``canvas_name`` and
  ``dish_design`` from the ``recordings`` row alone. A fact the producer did
  not record stays NULL there: a value some stage wrote into ``provenance``
  must not read as known (docs/design/2026-12-24-external-orange-intake,
  section 8).

Each definition is frozen text for the migration that created it. A registry
built from scratch runs every migration in order, and ``recordings`` has no
``intake_class`` column before 088, so an older migration must not execute a
newer definition: 080 executes :data:`RECORDING_OVERVIEW_V2_SQL`, and only
088 executes :func:`recording_overview_sql`.
"""

from __future__ import annotations

from typing import Tuple

from .recording_intake_class import (
    INTAKE_CLASS_COLUMN,
    INTAKE_CLASS_LABEL_COLUMN,
    intake_class_label_sql,
    is_external_sql,
    is_not_external_sql,
)

_V1_COLUMNS_SQL = """
                r.recording_id AS recording_id,
                r.session_uuid AS session_uuid,
                r.recording_name AS recording_name,
                r.recording_path AS recording_path,
                r.started_utc AS started_utc,
                r.recording_type AS recording_type,
                r.recording_subtype AS recording_subtype,
                r.behavior_mode AS behavior_mode,
                r.artifact_schema_id AS artifact_schema_id,
                r.experiment_context_status AS experiment_context_status,
                r.experiment_context_source AS experiment_context_source,
                r.experiment_context_status_detail AS experiment_context_status_detail,
                r.stimulus_runs_available AS stimulus_runs_available,
                COALESCE(
                    NULLIF(TRIM(r.dish_design), ''),
                    GROUP_CONCAT(DISTINCT NULLIF(TRIM(dcc.dish_design), ''))
                ) AS dish_design,
                r.rig_id AS rig_id,
                r.arena_id AS arena_id,
                r.camera_id AS camera_id,
                r.protocol_name AS protocol_name,
                COUNT(DISTINCT d.dataset_id) AS dataset_count,
                SUM(CASE WHEN d.zarr_use = 'training' THEN 1 ELSE 0 END) AS training_dataset_count,
                SUM(CASE WHEN d.zarr_use = 'analysis' THEN 1 ELSE 0 END) AS analysis_dataset_count,
                SUM(CASE WHEN d.zarr_use = 'inference' THEN 1 ELSE 0 END) AS inference_dataset_count,
                SUM(CASE WHEN d.zarr_use = 'export' THEN 1 ELSE 0 END) AS export_dataset_count,
                SUM(CASE WHEN lower(COALESCE(d.status, 'active')) = 'active' THEN 1 ELSE 0 END) AS active_dataset_count,
                SUM(CASE WHEN lower(COALESCE(d.status, '')) = 'missing' THEN 1 ELSE 0 END) AS missing_dataset_count,
                COALESCE(MAX(d.last_seen_utc), r.updated_utc, r.created_utc) AS last_seen_utc"""

_V1_FROM_SQL = """
            FROM recordings r
            LEFT JOIN datasets d ON d.recording_id = r.recording_id
            LEFT JOIN dataset_context_current dcc ON dcc.dataset_id = d.dataset_id
            GROUP BY
                r.recording_id,
                r.session_uuid,
                r.recording_name,
                r.recording_path,
                r.started_utc,
                r.recording_type,
                r.recording_subtype,
                r.behavior_mode,
                r.artifact_schema_id,
                r.experiment_context_status,
                r.experiment_context_source,
                r.experiment_context_status_detail,
                r.stimulus_runs_available,
                r.dish_design,
                r.rig_id,
                r.arena_id,
                r.camera_id,
                r.protocol_name"""

RECORDING_OVERVIEW_V1_SQL = (
    f"\n            CREATE VIEW recording_overview AS\n            SELECT{_V1_COLUMNS_SQL}{_V1_FROM_SQL};\n"
)

# Original columns whose value is unchanged (``base.<name>``), in order.
_BASE_COLUMNS: Tuple[str, ...] = (
    "recording_id", "session_uuid", "recording_name", "recording_path", "started_utc",
    "recording_type", "recording_subtype", "behavior_mode", "artifact_schema_id",
    "experiment_context_status", "experiment_context_source",
    "experiment_context_status_detail", "stimulus_runs_available", "dish_design",
    "rig_id", "arena_id", "camera_id", "protocol_name", "dataset_count",
    "training_dataset_count", "analysis_dataset_count", "inference_dataset_count",
    "export_dataset_count", "active_dataset_count", "missing_dataset_count", "last_seen_utc",
)

# Recording context that falls back to the acquisition dataset's provenance snapshot.
_CONTEXT_FALLBACK_COLUMNS = frozenset({"rig_id", "arena_id", "camera_id", "protocol_name"})

_RECORDING_COLUMNS: Tuple[str, ...] = (
    "recording_intent", "data_origin", "context_source", "recording_context_schema_version",
)

PROVENANCE_CAMERA_COLUMNS: Tuple[str, ...] = (
    "fps", "video_codec", "video_pix_fmt", "exposure", "exposure_unit", "gain", "frame_rate",
    "pixel_format", "binning", "adc", "camera_model", "camera_serial",
)

PROVENANCE_ENCODER_COLUMNS: Tuple[str, ...] = (
    "encoder_name", "encoder_codec", "encoder_preset", "encoder_tuning", "encoder_rc",
    "encoder_bpp", "encoder_target_bps", "encoder_res_width", "encoder_res_height", "encoder_fps",
)

STREAM_ENCODER_COLUMNS: Tuple[str, ...] = (
    "encoder_name", "encoder_codec", "encoder_profile_name", "tuning", "encoder_tuning", "preset",
    "rate_control_strategy", "const_qp", "quality_value", "target_bps", "max_bps", "gop_length",
    "source_format", "output_width", "output_height",
)

CROP_COMPRESSION_COLUMNS: Tuple[str, ...] = (
    "crop_compression_status", "crop_compression_rule", "crop_compression_qp",
    "crop_compression_lossless",
)

_INDENT = ",\n                "


def _stream_aggregate(alias: str, output_kind: str, columns: Tuple[str, ...]) -> str:
    agreed = [
        f"CASE WHEN COUNT(DISTINCT e.{name}) > 1 THEN NULL ELSE MAX(e.{name}) END AS {name}"
        for name in columns
    ]
    conflict = "\n                    OR ".join(f"COUNT(DISTINCT e.{name}) > 1" for name in columns)
    return f"""{alias} AS (
            SELECT
                e.dataset_id AS dataset_id,
                COUNT(*) AS encoder_rows,
                SUM(CASE WHEN e.summary_status = 'read' THEN 1 ELSE 0 END) AS summaries_read,
                CASE WHEN {conflict}
                THEN 1 ELSE 0 END AS encoder_conflict,
                {_INDENT.join(agreed)}
            FROM acquisition_video_stream_encoders e
            WHERE e.output_kind = '{output_kind}'
            GROUP BY e.dataset_id
            )"""


def _stream_select(alias: str, prefix: str, columns: Tuple[str, ...]) -> list[str]:
    lines = [
        f"COALESCE({alias}.encoder_rows, 0) AS {prefix}_encoder_rows",
        f"COALESCE({alias}.summaries_read, 0) AS {prefix}_encoder_summaries_read",
        f"{alias}.encoder_conflict AS {prefix}_encoder_conflict",
    ]
    for name in columns:
        out = name if name.startswith(f"{prefix}_") else f"{prefix}_{name}"
        lines.append(f"{alias}.{name} AS {out}")
    return lines


def _overview_sql(*, intake_class: bool) -> str:
    # ``intake_class=False`` must keep returning the migration-080 text byte
    # for byte: it is what every registry at schema 80..87 stores.
    not_external = f"{is_not_external_sql('r.' + INTAKE_CLASS_COLUMN)} AND " if intake_class else ""
    columns = []
    for name in _BASE_COLUMNS:
        if name in _CONTEXT_FALLBACK_COLUMNS:
            # The recording's own value wins byte for byte whenever it is non-blank.
            # An external recording shows its own value only.
            columns.append(
                f"CASE WHEN {not_external}"
                f"NULLIF(TRIM(base.{name}), '') IS NULL AND NULLIF(TRIM(p.{name}), '') IS NOT NULL"
                f" THEN TRIM(p.{name}) ELSE base.{name} END AS {name}"
            )
        elif intake_class and name == "dish_design":
            # ``base.dish_design`` falls back to the datasets' context
            # (``dataset_context_current``, which reads ``provenance``).
            columns.append(
                f"CASE WHEN {is_external_sql('r.' + INTAKE_CLASS_COLUMN)}"
                f" THEN NULLIF(TRIM(r.{name}), '') ELSE base.{name} END AS {name}"
            )
        else:
            columns.append(f"base.{name} AS {name}")
    canvas_fallback = "NULLIF(TRIM(p.canvas_name), '')"
    if intake_class:
        canvas_fallback = (
            f"CASE WHEN {is_not_external_sql('r.' + INTAKE_CLASS_COLUMN)} THEN {canvas_fallback} END"
        )
    columns += [
        "acq.dataset_id AS acquisition_dataset_id",
        "acq.zarr_use AS acquisition_dataset_zarr_use",
        "acq.candidates AS acquisition_dataset_candidates",
        f"COALESCE(NULLIF(TRIM(r.canvas_name), ''), {canvas_fallback}) AS canvas_name",
    ]
    columns += [f"r.{name} AS {name}" for name in _RECORDING_COLUMNS]
    columns += [f"p.{name} AS {name}" for name in PROVENANCE_CAMERA_COLUMNS]
    columns += [f"p.{name} AS provenance_{name}" for name in PROVENANCE_ENCODER_COLUMNS]
    columns += _stream_select("fe", "full", STREAM_ENCODER_COLUMNS)
    columns += _stream_select("ce", "crop", STREAM_ENCODER_COLUMNS + CROP_COMPRESSION_COLUMNS)
    if intake_class:
        # Appended last, so every earlier column keeps its position. Read from
        # the joined ``recordings`` row; not part of the ``base`` GROUP BY.
        columns += [
            f"r.{INTAKE_CLASS_COLUMN} AS {INTAKE_CLASS_COLUMN}",
            f"{intake_class_label_sql('r.' + INTAKE_CLASS_COLUMN)} AS {INTAKE_CLASS_LABEL_COLUMN}",
        ]
    return f"""
            CREATE VIEW recording_overview AS
            WITH base AS (
            SELECT{_V1_COLUMNS_SQL},
                r.rowid AS _recording_rowid{_V1_FROM_SQL}
            ),
            acquisition_candidates AS (
                SELECT
                    d.dataset_id AS dataset_id,
                    d.recording_id AS recording_id,
                    d.zarr_use AS zarr_use,
                    COUNT(*) OVER (PARTITION BY d.recording_id) AS candidates,
                    ROW_NUMBER() OVER (
                        PARTITION BY d.recording_id
                        ORDER BY
                            CASE WHEN d.zarr_use = 'analysis' THEN 0 ELSE 1 END,
                            COALESCE(d.last_seen_utc, '') DESC,
                            COALESCE(d.created_utc, '') DESC,
                            d.dataset_id DESC
                    ) AS _rn
                FROM datasets d
                WHERE d.recording_id IS NOT NULL
                  AND (d.status IS NULL OR d.status != 'missing')
                  AND (
                      d.zarr_use = 'analysis'
                      OR d.zarr_origin = 'source'
                      OR d.artifact_kind = 'source_recording'
                  )
            ),
            acq AS (
                SELECT dataset_id, recording_id, zarr_use, candidates
                FROM acquisition_candidates
                WHERE _rn = 1
            ),
            {_stream_aggregate("fe", "full", STREAM_ENCODER_COLUMNS)},
            {_stream_aggregate("ce", "crop", STREAM_ENCODER_COLUMNS + CROP_COMPRESSION_COLUMNS)}
            SELECT
                {_INDENT.join(columns)}
            FROM base
            LEFT JOIN recordings r ON r.rowid = base._recording_rowid
            LEFT JOIN acq ON acq.recording_id = base.recording_id
            LEFT JOIN provenance p ON p.dataset_id = acq.dataset_id
            LEFT JOIN fe ON fe.dataset_id = acq.dataset_id
            LEFT JOIN ce ON ce.dataset_id = acq.dataset_id;
            """


# The migration-080 definition, frozen: no ``intake_class`` reference.
RECORDING_OVERVIEW_V2_SQL = _overview_sql(intake_class=False)


def recording_overview_sql() -> str:
    """CREATE VIEW statement of the current ``recording_overview`` (migration 088)."""

    return _overview_sql(intake_class=True)


__all__ = [
    "CROP_COMPRESSION_COLUMNS",
    "PROVENANCE_CAMERA_COLUMNS",
    "PROVENANCE_ENCODER_COLUMNS",
    "RECORDING_OVERVIEW_V1_SQL",
    "RECORDING_OVERVIEW_V2_SQL",
    "STREAM_ENCODER_COLUMNS",
    "recording_overview_sql",
]
