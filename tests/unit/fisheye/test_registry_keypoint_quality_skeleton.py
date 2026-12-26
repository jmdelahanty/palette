"""Migration 087: skeleton identity on keypoint quality rows.

One dataset can hold refined runs of several skeletons under one keypoint
method. The registry now records each run's skeleton and offers a view with
one current run per (dataset, method, skeleton). ``keypoint_quality_current``
keeps returning exactly what it returned before.
"""

from pathlib import Path

import numpy as np
import zarr

from fisheye.registry.db import Registry
from fisheye.registry.keypoint_quality_skeleton import (
    BY_SKELETON_VIEW,
    keep_one_skeleton_per_dataset,
    query_keypoint_quality_by_skeleton,
)
from fisheye.registry.maintenance import _backfill_keypoint_quality
from fisheye.registry.migrations import (
    ADDITIVE_MIGRATIONS,
    LATEST_MIGRATION_VERSION,
    MIGRATION_METHODS,
)

FIVE = "pose_skel_traditional_v2"
TEN = "pose_skel_traditional_v3"


def _two_skeleton_zarr(path: Path) -> None:
    """One source run refined twice: a 5-point run and a newer 10-point run."""

    root = zarr.open_group(str(path), mode="w")
    root.attrs["session_uuid"] = "session_two"
    raw = root.create_group("raw_video")
    raw.create_array("images_ds", data=np.zeros((4, 8, 8), dtype=np.uint8), chunks=(1, 8, 8))
    crop = root.create_group("crop_runs").create_group("crop_001")
    crop.attrs["detection_source_type"] = "filtered"
    crop.create_array("roi_images", data=np.zeros((4, 8, 8), dtype=np.uint8), chunks=(1, 8, 8))
    source = root.create_group("keypoints_runs").create_group("kp_001")
    source.attrs.update(method="yolo_pose", source_crop_run="crop_001", skeleton_id=FIVE)
    source.create_array("keypoints_roi", data=np.zeros((4, 5, 2), dtype=np.float32), chunks=(4, 5, 2))
    refined_parent = root.create_group("refined_keypoints_runs")
    for name, skeleton, count, created, state in (
        ("refined_five", FIVE, 5, "2026-06-25T00:00:00+00:00", "approved"),
        ("refined_ten", TEN, 10, "2026-06-26T00:00:00+00:00", "needs_review"),
    ):
        refined = refined_parent.create_group(name)
        refined.attrs.update(
            source_keypoints_run="kp_001",
            created_utc=created,
            skeleton_id=skeleton,
            # Test fixture only: production writes this through
            # fisheye.shared.keypoint_review_state.write_keypoint_review_status.
            keypoint_review_status={
                "state": state, "intended_use": "training", "timestamp_utc": created,
            },
        )
        refined.create_array(
            "keypoints_roi", data=np.zeros((4, count, 2), dtype=np.float32), chunks=(4, count, 2)
        )
        refined.create_array("usable_keypoints", data=np.ones(4, dtype=np.bool_), chunks=(4,))
    # A run that declares no skeleton still gets a row, with its point count.
    plain = refined_parent.create_group("refined_plain")
    plain.attrs.update(source_keypoints_run="kp_001", created_utc="2026-06-24T00:00:00+00:00")
    plain.create_array("keypoints_roi", data=np.zeros((4, 3, 2), dtype=np.float32), chunks=(4, 3, 2))
    plain.create_array("usable_keypoints", data=np.ones(4, dtype=np.bool_), chunks=(4,))


def _registered(tmp_path: Path) -> tuple[Registry, Path]:
    registry = Registry(tmp_path / "registry.sqlite")
    path = tmp_path / "two.zarr"
    _two_skeleton_zarr(path)
    registry.register_from_root(zarr.open_group(str(path), mode="r"), path)
    return registry, path


def _current_rows(registry: Registry) -> list[tuple]:
    return [tuple(row) for row in registry.conn.execute(
        "SELECT * FROM keypoint_quality_current ORDER BY dataset_id, refined_run;"
    ).fetchall()]


def test_migration_087_is_additive_and_registered(tmp_path: Path) -> None:
    assert (
        87, "keypoint_quality_skeleton", "_migration_087_keypoint_quality_skeleton"
    ) in MIGRATION_METHODS
    assert 87 in ADDITIVE_MIGRATIONS
    assert LATEST_MIGRATION_VERSION >= 87
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        columns = {row[1]: row[2] for row in registry.conn.execute(
            "PRAGMA table_info(keypoint_quality);").fetchall()}
        assert columns["skeleton_id"] == "TEXT" and columns["keypoint_count"] == "INTEGER"
        assert registry.conn.execute(
            "SELECT type FROM sqlite_master WHERE name = ?;", (BY_SKELETON_VIEW,)
        ).fetchone()[0] == "view"
        assert registry.conn.execute(
            "SELECT additive FROM schema_version WHERE version = 87;").fetchone()[0] == 1
    finally:
        registry.close()


def test_registration_records_each_runs_skeleton(tmp_path: Path) -> None:
    registry, _path = _registered(tmp_path)
    try:
        rows = {row["refined_run"]: (row["skeleton_id"], row["keypoint_count"])
                for row in query_keypoint_quality_by_skeleton(registry.conn)}
        assert rows == {
            "refined_five": (FIVE, 5),
            "refined_ten": (TEN, 10),
            "refined_plain": (None, 3),
        }
    finally:
        registry.close()


def test_old_view_hides_a_skeleton_and_the_new_view_keeps_each(tmp_path: Path) -> None:
    registry, _path = _registered(tmp_path)
    try:
        # One method, so the old view keeps a single run: the newest.
        old = [row[1] for row in _current_rows(registry)]
        assert old == ["refined_ten"]
        by_skeleton = {
            row["skeleton_id"]: row["refined_run"]
            for row in query_keypoint_quality_by_skeleton(registry.conn, current_only=True)
        }
        assert by_skeleton == {FIVE: "refined_five", TEN: "refined_ten", None: "refined_plain"}
        approved_five = query_keypoint_quality_by_skeleton(
            registry.conn, skeleton_id=FIVE, review_state="approved"
        )
        assert [row["refined_run"] for row in approved_five] == ["refined_five"]
        assert query_keypoint_quality_by_skeleton(
            registry.conn, skeleton_id=TEN, review_state="approved"
        ) == []
        assert query_keypoint_quality_by_skeleton(registry.conn, dataset_ids=[]) == []
        assert [row["refined_run"] for row in query_keypoint_quality_by_skeleton(
            registry.conn, dataset_ids=["session_two"], keypoint_method="yolo_pose",
            review_intended_use="training",
        )] == ["refined_five", "refined_ten"]
    finally:
        registry.close()


def test_upgrade_from_086_leaves_rows_and_the_old_view_unchanged(tmp_path: Path) -> None:
    registry, path = _registered(tmp_path)
    registry_path = Path(registry.path)
    # Rewind to schema 86: no skeleton columns, no by-skeleton view.
    old_view_sql = registry.conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'keypoint_quality_current';").fetchone()[0]
    registry.conn.execute(f"DROP VIEW {BY_SKELETON_VIEW};")
    registry.conn.execute("ALTER TABLE keypoint_quality DROP COLUMN skeleton_id;")
    registry.conn.execute("ALTER TABLE keypoint_quality DROP COLUMN keypoint_count;")
    # Every migration from 87 on, so a later migration does not leave the
    # registry looking current after the rewind.
    registry.conn.execute("DELETE FROM schema_version WHERE version >= 87;")
    registry.conn.execute("PRAGMA user_version = 86;")
    registry.conn.commit()
    rows_before = [tuple(row) for row in registry.conn.execute(
        "SELECT * FROM keypoint_quality ORDER BY refined_run;").fetchall()]
    current_before = _current_rows(registry)
    registry.close()

    registry = Registry(registry_path)
    try:
        assert registry.conn.execute("PRAGMA user_version;").fetchone()[0] == LATEST_MIGRATION_VERSION
        assert registry.conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'keypoint_quality_current';"
        ).fetchone()[0] == old_view_sql
        assert _current_rows(registry) == current_before
        rows_after = [tuple(row) for row in registry.conn.execute(
            "SELECT * FROM keypoint_quality ORDER BY refined_run;").fetchall()]
        # Same rows, with the two new columns NULL until the next refresh.
        assert [row[:-2] for row in rows_after] == rows_before
        assert all(row[-2:] == (None, None) for row in rows_after)
        assert registry.conn.execute("PRAGMA foreign_key_check;").fetchall() == []

        # A dry-run backfill sees the rows as needing an update; a refresh fills them.
        dry = _backfill_keypoint_quality(registry, dry_run=True, scope_paths=[path], refresh=True)
        assert dry["rows_updated"] == 3
        _backfill_keypoint_quality(registry, dry_run=False, scope_paths=[path], refresh=True)
        filled = {row["refined_run"]: row["skeleton_id"]
                  for row in query_keypoint_quality_by_skeleton(registry.conn)}
        assert filled == {"refined_five": FIVE, "refined_ten": TEN, "refined_plain": None}
        assert _current_rows(registry) != [] and [r[1] for r in _current_rows(registry)] == ["refined_ten"]
    finally:
        registry.close()


def test_backfill_without_refresh_fills_skeletons_for_a_new_dataset(tmp_path: Path) -> None:
    registry, path = _registered(tmp_path)
    try:
        registry.conn.execute("DELETE FROM keypoint_quality;")
        registry.conn.commit()
        summary = _backfill_keypoint_quality(registry, dry_run=False, scope_paths=[path], refresh=False)
        assert summary["rows_inserted"] == 3
        rows = {row["refined_run"]: (row["skeleton_id"], row["keypoint_count"])
                for row in query_keypoint_quality_by_skeleton(registry.conn)}
        assert rows["refined_five"] == (FIVE, 5) and rows["refined_ten"] == (TEN, 10)
    finally:
        registry.close()


def test_keep_one_skeleton_per_dataset_never_guesses() -> None:
    def row(dataset_id: str, skeleton_id: str | None, run: str) -> dict:
        return {"dataset_id": dataset_id, "skeleton_id": skeleton_id, "refined_run": run}

    rows = [
        row("both", FIVE, "both_five"),
        row("both", TEN, "both_ten"),
        row("only_five", FIVE, "five_a"),
        row("only_five", FIVE, "five_b"),
        row("unfilled", None, "unfilled_run"),
        row("mixed", None, "mixed_plain"),
        row("mixed", TEN, "mixed_ten"),
    ]

    def runs(kept: list[dict]) -> list[str]:
        return [item["refined_run"] for item in kept]

    kept, ambiguous = keep_one_skeleton_per_dataset(rows, skeleton_id=None)
    assert runs(kept) == ["five_a", "five_b", "unfilled_run"]
    assert ambiguous == {"both": [FIVE, TEN], "mixed": [None, TEN]}

    kept, ambiguous = keep_one_skeleton_per_dataset(rows, skeleton_id=TEN)
    # A dataset with no row of the skeleton keeps only rows that record none.
    assert runs(kept) == ["both_ten", "unfilled_run", "mixed_ten"]
    assert ambiguous == {}

    kept, _ = keep_one_skeleton_per_dataset(rows, skeleton_id=FIVE)
    assert runs(kept) == ["both_five", "five_a", "five_b", "unfilled_run", "mixed_plain"]


def test_current_rows_filter_on_usable_rate_and_order_by_method(tmp_path: Path) -> None:
    registry, _path = _registered(tmp_path)
    try:
        registry.conn.execute(
            "UPDATE keypoint_quality SET usable_keypoints_rate = 0.5 WHERE refined_run = 'refined_ten';"
        )
        registry.conn.execute(
            "UPDATE keypoint_quality SET usable_keypoints_rate = NULL WHERE refined_run = 'refined_plain';"
        )
        registry.conn.commit()
        current = query_keypoint_quality_by_skeleton(
            registry.conn, current_only=True, min_usable_keypoints_rate=0.7
        )
        assert [row["refined_run"] for row in current] == ["refined_five"]
        ordered = query_keypoint_quality_by_skeleton(registry.conn, current_only=True)
        assert [row["skeleton_id"] for row in ordered] == [None, FIVE, TEN]
    finally:
        registry.close()
