"""Recording-level views over the run inventory.

``recording_stage_runs`` has one row per recording and run family of the
recording's acquisition dataset (``recording_overview.acquisition_dataset_id``).
``recording_processing`` has one row per recording with one column per
pipeline stage. Each stage column shows the selected run. When the stage's
families select none, it shows ``'<run> (complete, not selected)'`` for a
single complete run, ``'<n> complete runs, none selected'`` for several, or
``'no complete run'`` when runs exist but none is complete. It is NULL when
the stage has no runs. Naming a sole complete run is a description, not a
selection: nothing is chosen on the stage's behalf.

Both views only read the inventory tables. They add no completion or
selection rule of their own: "selected" is the family selector the scanner
recorded, which is not an acceptance claim.
"""

from __future__ import annotations

from typing import Final

BODY_FRAME_FAMILY: Final = "analysis/body_frame_runs"

# (view column, stage key). The stage key is the catalog stage id, except
# body_frame, whose family has no catalog stage.
STAGE_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("detect", "detect"),
    ("refined_detect", "refined_detect"),
    ("keypoints", "keypoints"),
    ("refined_keypoints", "refined_keypoints"),
    ("subject_masks", "subject_masks"),
    ("refined_subject_masks", "refined_subject_masks"),
    ("subject_shape", "subject_shape"),
    ("body_frame", "body_frame"),
    ("tracks", "tracks"),
    ("track_kinematics", "track_kinematics"),
    ("swim_bouts", "swim_bouts"),
    ("stimulus", "stimulus"),
    ("stimulus_epochs", "stimulus_epochs"),
    ("arena_geometry_selection", "arena_geometry_selection"),
)

STAGE_RUNS_VIEW: Final = "recording_stage_runs"
PROCESSING_VIEW: Final = "recording_processing"
VIEW_DEPENDENCIES: Final = (
    "recording_overview",
    "zarr_run_scans",
    "zarr_run_families",
    "zarr_runs",
)

SOLE_UNSELECTED_SUFFIX: Final = " (complete, not selected)"
MANY_UNSELECTED_SUFFIX: Final = " complete runs, none selected"
NO_COMPLETE_RUN_STATE: Final = "no complete run"

_STAGE_KEY_SQL = (
    "COALESCE(f.stage_id, CASE WHEN f.family_path = "
    f"'{BODY_FRAME_FAMILY}' THEN 'body_frame' END)"
)


def recording_stage_runs_sql() -> str:
    return f"""
CREATE VIEW {STAGE_RUNS_VIEW} AS
SELECT
    ro.recording_id,
    ro.recording_name,
    ro.protocol_name,
    f.dataset_id,
    f.family_path,
    f.stage_id,
    {_STAGE_KEY_SQL} AS stage_key,
    f.selected_run,
    f.selected_by,
    f.run_count,
    f.complete_run_count,
    f.latest_pending,
    f.authoritative_run,
    f.completion_epoch,
    f.scanned_utc
FROM recording_overview ro
JOIN zarr_run_families f ON f.dataset_id = ro.acquisition_dataset_id
"""


def recording_processing_sql() -> str:
    keys = ", ".join(f"'{key}'" for _, key in STAGE_COLUMNS)
    pivots = ",\n        ".join(
        f"MAX(CASE WHEN stage_key = '{key}' THEN state END) AS {column}"
        for column, key in STAGE_COLUMNS
    )
    outer = ",\n    ".join(f"p.{column}" for column, _ in STAGE_COLUMNS)
    return f"""
CREATE VIEW {PROCESSING_VIEW} AS
WITH stage_rollup AS (
    SELECT
        f.dataset_id,
        {_STAGE_KEY_SQL} AS stage_key,
        GROUP_CONCAT(DISTINCT f.selected_run) AS selected,
        SUM(f.complete_run_count) AS complete_runs,
        SUM(f.run_count) AS runs
    FROM zarr_run_families f
    WHERE {_STAGE_KEY_SQL} IN ({keys})
    GROUP BY f.dataset_id, stage_key
),
complete_named AS (
    SELECT
        r.dataset_id,
        {_STAGE_KEY_SQL} AS stage_key,
        MIN(r.run_name) AS any_complete_run
    FROM zarr_runs r
    JOIN zarr_run_families f
      ON f.dataset_id = r.dataset_id AND f.family_path = r.family_path
    WHERE r.counts_as_complete = 1 AND {_STAGE_KEY_SQL} IN ({keys})
    GROUP BY r.dataset_id, stage_key
),
stage_state AS (
    SELECT
        s.dataset_id,
        s.stage_key,
        s.complete_runs,
        CASE
            WHEN s.selected IS NOT NULL THEN s.selected
            WHEN s.complete_runs = 1
                THEN c.any_complete_run || '{SOLE_UNSELECTED_SUFFIX}'
            WHEN s.complete_runs > 1
                THEN s.complete_runs || '{MANY_UNSELECTED_SUFFIX}'
            WHEN s.runs > 0 THEN '{NO_COMPLETE_RUN_STATE}'
        END AS state
    FROM stage_rollup s
    LEFT JOIN complete_named c
      ON c.dataset_id = s.dataset_id AND c.stage_key = s.stage_key
),
pivot AS (
    SELECT
        dataset_id,
        SUM(complete_runs > 0) AS stages_with_complete_run,
        {pivots}
    FROM stage_state
    GROUP BY dataset_id
)
SELECT
    ro.recording_id,
    ro.recording_name,
    ro.protocol_name,
    ro.acquisition_dataset_id AS dataset_id,
    s.scan_status AS inventory_scan_status,
    s.scanned_utc AS inventory_scanned_utc,
    COALESCE(p.stages_with_complete_run, 0) AS stages_with_complete_run,
    {outer}
FROM recording_overview ro
LEFT JOIN zarr_run_scans s ON s.dataset_id = ro.acquisition_dataset_id
LEFT JOIN pivot p ON p.dataset_id = ro.acquisition_dataset_id
"""


VIEW_SQL: Final[tuple[tuple[str, str], ...]] = (
    (STAGE_RUNS_VIEW, recording_stage_runs_sql()),
    (PROCESSING_VIEW, recording_processing_sql()),
)


__all__ = [
    "BODY_FRAME_FAMILY",
    "MANY_UNSELECTED_SUFFIX",
    "NO_COMPLETE_RUN_STATE",
    "SOLE_UNSELECTED_SUFFIX",
    "PROCESSING_VIEW",
    "STAGE_COLUMNS",
    "STAGE_RUNS_VIEW",
    "VIEW_DEPENDENCIES",
    "VIEW_SQL",
    "recording_processing_sql",
    "recording_stage_runs_sql",
]
