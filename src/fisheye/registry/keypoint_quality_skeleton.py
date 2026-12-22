"""Skeleton identity on ``keypoint_quality`` rows, and the by-skeleton view.

One dataset can hold refined keypoint runs of several skeletons (5-point,
10-point, 19-point), often under one keypoint method. Migration 087 adds
``skeleton_id`` and ``keypoint_count`` to ``keypoint_quality`` and the view
``keypoint_quality_current_by_skeleton``, which keeps one current run per
(dataset, keypoint method, skeleton).

``keypoint_quality_current`` is left exactly as it was: one row per
(dataset, keypoint method). Code older than migration 087 keeps reading it
and must keep seeing the same rows.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Iterable, List, Mapping, Optional, Sequence

KEYPOINT_QUALITY_SKELETON_COLUMNS = {"skeleton_id": "TEXT", "keypoint_count": "INTEGER"}

BY_SKELETON_VIEW = "keypoint_quality_current_by_skeleton"
VIEW_DEPENDENCIES = ("keypoint_quality", "keypoint_performance_latest")

# Same ordering inside a partition as ``keypoint_quality_current``; the
# partition also splits by skeleton. A NULL skeleton is its own partition,
# the way a NULL keypoint method is.
BY_SKELETON_VIEW_SQL = f"""
CREATE VIEW {BY_SKELETON_VIEW} AS
WITH latest_keypoint AS (
    SELECT
        dataset_id,
        keypoint_run AS latest_keypoint_run
    FROM keypoint_performance_latest
),
ranked AS (
    SELECT
        kq.*,
        ROW_NUMBER() OVER (
            PARTITION BY
                kq.dataset_id,
                COALESCE(kq.keypoint_method, ''),
                COALESCE(kq.skeleton_id, '')
            ORDER BY
                CASE
                    WHEN lk.latest_keypoint_run IS NOT NULL
                        AND COALESCE(kq.source_keypoint_run, '') = COALESCE(lk.latest_keypoint_run, '')
                    THEN 0
                    ELSE 1
                END,
                COALESCE(kq.review_timestamp_utc, kq.refined_created_utc, kq.quality_updated_utc) DESC,
                COALESCE(kq.refined_created_utc, '') DESC,
                kq.refined_run DESC
        ) AS _rn
    FROM keypoint_quality kq
    LEFT JOIN latest_keypoint lk ON lk.dataset_id = kq.dataset_id
)
SELECT
    dataset_id,
    refined_run,
    refined_created_utc,
    source_keypoint_run,
    keypoint_method,
    skeleton_id,
    keypoint_count,
    review_state,
    review_method,
    review_intended_use,
    review_reviewer,
    review_notes,
    review_policy_id,
    review_policy_version,
    review_timestamp_utc,
    usable_keypoints,
    total_keypoints,
    usable_keypoints_rate,
    raw_keypoints_success_rate,
    raw_keypoints_successful,
    quality_updated_utc,
    zarr_mtime_ns
FROM ranked
WHERE _rn = 1;
"""


def set_keypoint_quality_skeletons(
    conn: sqlite3.Connection, dataset_id: str, records: Iterable[Mapping[str, Any]]
) -> None:
    """Store each record's skeleton on its existing ``keypoint_quality`` row."""

    for record in records:
        conn.execute(
            "UPDATE keypoint_quality SET skeleton_id = ?, keypoint_count = ? "
            "WHERE dataset_id = ? AND refined_run = ?;",
            (
                record.get("skeleton_id"),
                record.get("keypoint_count"),
                str(dataset_id),
                str(record["refined_run"]),
            ),
        )


def query_keypoint_quality_by_skeleton(
    conn: sqlite3.Connection,
    *,
    skeleton_id: Optional[str] = None,
    dataset_ids: Optional[Sequence[str]] = None,
    keypoint_method: Optional[str] = None,
    review_state: Optional[str] = None,
    review_intended_use: Optional[str] = None,
    current_only: bool = False,
) -> List[sqlite3.Row]:
    """Keypoint quality rows filtered by skeleton and review.

    With ``current_only`` the rows come from the by-skeleton view (one run
    per dataset, method and skeleton); otherwise every run's row is returned,
    which is what "every approved run of this skeleton" needs.
    """

    source = BY_SKELETON_VIEW if current_only else "keypoint_quality"
    sql = [f"SELECT * FROM {source} WHERE 1=1"]
    params: List[Any] = []
    if dataset_ids is not None:
        wanted = [str(dataset_id) for dataset_id in dataset_ids if dataset_id]
        if not wanted:
            return []
        sql.append(f"AND dataset_id IN ({', '.join('?' for _ in wanted)})")
        params.extend(wanted)
    for column, value in (
        ("skeleton_id", skeleton_id),
        ("keypoint_method", keypoint_method),
        ("review_state", review_state),
        ("review_intended_use", review_intended_use),
    ):
        if value is not None:
            sql.append(f"AND {column} = ?")
            params.append(str(value))
    sql.append("ORDER BY dataset_id, refined_run")
    previous_factory = conn.row_factory
    conn.row_factory = sqlite3.Row
    try:
        return list(conn.execute(" ".join(sql), params).fetchall())
    finally:
        conn.row_factory = previous_factory
