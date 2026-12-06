"""Registry rows of each recording's effective fish (migration 082).

Projected on every registry refresh from the archive's current
``analysis/subject_fish_resolution_runs`` record
(``fisheye.utils.subject_fish_resolution``): one row per place of the sealed
usage link (the link's own fish and each sealed member). A projection, not an
authority; the archive record is the answer. ``recording_subjects`` keeps the
as-recorded fish; the view ``recording_subjects_effective`` overlays these
rows on it and names where each answer came from.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Optional

RESOLUTION_COLUMNS = (
    "dataset_id",
    "recording_id",
    "place_index",
    "place",
    "sealed_fish_id",
    "sealed_fish_revision",
    "effective_fish_id",
    "effective_fish_revision",
    "dish_id",
    "unit_id",
    "source",
    "correction_id",
    "correction_supersedes",
    "correction_attested_by",
    "correction_corrected_at",
    "correction_json",
    "resolution_status",
    "recording_ref",
    "ref_kind",
    "resolution_sha256",
    "resolution_run",
    "resolved_at_utc",
    "updated_utc",
)

TABLE_SQL = """
CREATE TABLE IF NOT EXISTS recording_fish_resolutions (
    dataset_id TEXT NOT NULL,
    recording_id TEXT,
    place_index INTEGER NOT NULL CHECK (place_index >= 0),
    place TEXT NOT NULL CHECK (place IN ('link', 'member')),
    sealed_fish_id TEXT NOT NULL,
    sealed_fish_revision INTEGER,
    effective_fish_id TEXT,
    effective_fish_revision INTEGER,
    dish_id TEXT NOT NULL,
    unit_id TEXT,
    source TEXT NOT NULL CHECK (source IN ('sealed', 'metazebrobot_correction')),
    correction_id INTEGER,
    correction_supersedes INTEGER,
    correction_attested_by TEXT,
    correction_corrected_at TEXT,
    correction_json TEXT CHECK (correction_json IS NULL OR json_valid(correction_json)),
    resolution_status TEXT NOT NULL CHECK (resolution_status IN ('served', 'link_not_found')),
    recording_ref TEXT NOT NULL,
    ref_kind TEXT NOT NULL,
    resolution_sha256 TEXT NOT NULL,
    resolution_run TEXT NOT NULL,
    resolved_at_utc TEXT,
    updated_utc TEXT NOT NULL,
    PRIMARY KEY (dataset_id, place_index),
    CHECK (
        (source = 'sealed' AND correction_id IS NULL AND correction_json IS NULL
            AND effective_fish_id = sealed_fish_id)
        OR (source = 'metazebrobot_correction' AND correction_id IS NOT NULL
            AND correction_json IS NOT NULL)
    )
);
"""

INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_recording_fish_resolutions_recording "
    "ON recording_fish_resolutions(recording_id);",
    "CREATE INDEX IF NOT EXISTS idx_recording_fish_resolutions_effective "
    "ON recording_fish_resolutions(effective_fish_id);",
)

# recording_subjects holds a recording's as-recorded individual (dish groups
# write no row). The view answers "which fish was this" after corrections:
# effective_subject_id is NULL when a correction says the fish is unknown.
VIEW_SQL = """
CREATE VIEW IF NOT EXISTS recording_subjects_effective AS
SELECT
    rs.recording_id AS recording_id,
    rs.dataset_id AS dataset_id,
    rs.subject_id AS sealed_subject_id,
    CASE WHEN r.dataset_id IS NULL THEN rs.subject_id ELSE r.effective_fish_id END
        AS effective_subject_id,
    COALESCE(r.dish_id, rs.dish_id) AS dish_id,
    r.unit_id AS unit_id,
    CASE WHEN r.dataset_id IS NULL THEN 'unresolved' ELSE r.source END AS source,
    r.correction_id AS correction_id,
    r.correction_attested_by AS correction_attested_by,
    r.resolution_sha256 AS resolution_sha256,
    r.resolved_at_utc AS resolved_at_utc
FROM recording_subjects rs
LEFT JOIN recording_fish_resolutions r
    ON r.recording_id = rs.recording_id
    AND r.place = 'link'
    AND r.sealed_fish_id = rs.subject_id;
"""


def extract_recording_fish_resolution_rows(
    root: Any, *, recording_id: Optional[str], updated_utc: str
) -> list[Dict[str, Any]]:
    """Rows of the archive's current resolution; none when it has none."""

    from fisheye.utils.subject_fish_resolution import RUNS_PATH, current_resolution

    current = current_resolution(root)
    if current is None:
        return []
    run = root[f"{RUNS_PATH}/{current.run_name}"]
    record = current.record
    link = record["usage_link"]
    rows = []
    for index, place in enumerate(record["places"]):
        correction = place.get("correction")
        rows.append({
            "recording_id": recording_id,
            "place_index": index,
            "place": "member" if place["member"] else "link",
            "sealed_fish_id": place["sealed_fish_id"],
            "sealed_fish_revision": place["sealed_fish_revision"],
            "effective_fish_id": place["fish_id"],
            "effective_fish_revision": place["fish_revision"],
            "dish_id": place["dish_id"],
            "unit_id": place["unit_id"],
            "source": place["source"],
            "correction_id": None if correction is None else correction["id"],
            "correction_supersedes": None if correction is None else correction.get("supersedes"),
            "correction_attested_by": None if correction is None else correction.get("attested_by"),
            "correction_corrected_at": None if correction is None else correction.get("corrected_at"),
            "correction_json": None if correction is None else json.dumps(correction, sort_keys=True),
            "resolution_status": record["status"],
            "recording_ref": link["recording_ref"],
            "ref_kind": link["ref_kind"],
            "resolution_sha256": current.sha256,
            "resolution_run": current.run_name,
            "resolved_at_utc": run.attrs.get("resolved_at_utc"),
            "updated_utc": updated_utc,
        })
    return rows


class RegistryRecordingFishResolutionsMixin:
    def replace_recording_fish_resolutions(
        self, dataset_id: str, rows: Iterable[Dict[str, Any]]
    ) -> None:
        """Replace a dataset's resolution rows whole."""

        if not self._sqlite_object_exists("recording_fish_resolutions", object_types=("table",)):
            self._migration_082_recording_fish_resolutions()
        with self._maybe_transaction():
            self.conn.execute(
                "DELETE FROM recording_fish_resolutions WHERE dataset_id = ?;", (str(dataset_id),)
            )
            for row in rows:
                payload = {name: row.get(name) for name in RESOLUTION_COLUMNS}
                payload["dataset_id"] = str(dataset_id)
                self.conn.execute(
                    f"INSERT INTO recording_fish_resolutions ({', '.join(RESOLUTION_COLUMNS)}) "
                    f"VALUES ({', '.join(':' + name for name in RESOLUTION_COLUMNS)});",
                    payload,
                )


__all__ = [
    "INDEX_SQL",
    "RESOLUTION_COLUMNS",
    "RegistryRecordingFishResolutionsMixin",
    "TABLE_SQL",
    "VIEW_SQL",
    "extract_recording_fish_resolution_rows",
]
