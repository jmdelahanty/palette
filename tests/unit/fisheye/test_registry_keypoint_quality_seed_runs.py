"""Mask-tail (seed-sourced) refined runs get ``keypoint_quality`` rows.

A mask-tail run names the keypoint run it started from as ``source_seed_run``
and carries only the run-completion marker's times. The registry lists it,
orders it by when it was made, and reads its review from the Zarr as it is on
disk, not from consolidated metadata written before the review.
"""

from pathlib import Path

import numpy as np
import zarr

from fisheye.registry.db import Registry
from fisheye.registry.keypoint_quality_skeleton import query_keypoint_quality_by_skeleton
from fisheye.registry.maintenance import _backfill_keypoint_quality

TEN = "pose_skel_traditional_v3"
NINETEEN = "pose_skel_head_tail11_fins_v2"


def _points(group: zarr.Group, count: int) -> None:
    group.create_array(
        "keypoints_roi", data=np.zeros((4, count, 2), dtype=np.float32), chunks=(4, count, 2)
    )
    group.create_array("usable_keypoints", data=np.ones(4, dtype=np.bool_), chunks=(4,))


def _review(state: str, when: str) -> dict[str, str]:
    # Test fixture only: production writes this through
    # fisheye.shared.keypoint_review_state.write_keypoint_review_status.
    return {"state": state, "intended_use": "training", "timestamp_utc": when}


def _training_zarr(path: Path) -> None:
    """A 10-point model run with one refined run, and a 19-point mask-tail chain."""

    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs["session_uuid"] = "session_seed"
    raw = root.create_group("raw_video")
    raw.create_array("images_ds", data=np.zeros((4, 8, 8), dtype=np.uint8), chunks=(1, 8, 8))
    crop = root.create_group("crop_runs").create_group("crop_001")
    crop.create_array("roi_images", data=np.zeros((4, 8, 8), dtype=np.uint8), chunks=(1, 8, 8))
    keypoints = root.create_group("keypoints_runs")
    model = keypoints.create_group("kp_model")
    # The model run is the dataset's latest keypoint run, as in the real
    # training zarrs, so neither mask-tail run is preferred for its source.
    model.attrs.update(
        method="yolo_pose",
        source_crop_run="crop_001",
        skeleton_id=TEN,
        created_utc="2026-10-01T00:00:00+00:00",
    )
    _points(model, 10)
    for seed in ("seed_first", "seed_second"):
        seed_group = keypoints.create_group(seed)
        seed_group.attrs.update(
            source_crop_run="crop_001",
            skeleton_id=NINETEEN,
            created_utc="2026-09-19T00:00:00+00:00",
        )
        _points(seed_group, 19)

    refined_parent = root.create_group("refined_keypoints_runs")
    ten = refined_parent.create_group("refined_ten")
    ten.attrs.update(
        source_keypoints_run="kp_model",
        created_utc="2026-06-25T00:00:00+00:00",
        skeleton_id=TEN,
        keypoint_review_status=_review("approved", "2026-06-26T00:00:00+00:00"),
    )
    _points(ten, 10)
    # Named so that the unreviewed run sorts last by name: only its time may
    # keep it from being the current run.
    for name, seed, started in (
        ("edit_a_reviewed", "seed_first", "2026-09-20T00:00:00+00:00"),
        ("edit_z_unreviewed", "seed_second", "2026-09-22T00:00:00+00:00"),
    ):
        run = refined_parent.create_group(name)
        run.attrs.update(
            source_seed_run=seed,
            skeleton_id=NINETEEN,
            palette_run_started_at_utc=started,
        )
        _points(run, 19)


def _registered(tmp_path: Path) -> tuple[Registry, Path]:
    path = tmp_path / "seed_training.zarr"
    _training_zarr(path)
    registry = Registry(tmp_path / "registry.sqlite")
    registry.register_from_root(zarr.open_group(str(path), mode="r", use_consolidated=False), path)
    return registry, path


def test_seed_sourced_runs_are_listed_with_their_seed_and_start_time(tmp_path: Path) -> None:
    registry, _path = _registered(tmp_path)
    try:
        rows = {row["refined_run"]: row for row in query_keypoint_quality_by_skeleton(registry.conn)}
        assert set(rows) == {"refined_ten", "edit_a_reviewed", "edit_z_unreviewed"}
        seeded = rows["edit_z_unreviewed"]
        assert seeded["source_keypoint_run"] == "seed_second"
        assert seeded["keypoint_method"] is None
        assert (seeded["skeleton_id"], seeded["keypoint_count"]) == (NINETEEN, 19)
        assert seeded["refined_created_utc"] == "2026-09-22T00:00:00+00:00"
        # A run that declares its own creation time keeps it.
        assert rows["refined_ten"]["refined_created_utc"] == "2026-06-25T00:00:00+00:00"

        # The view older code reads keeps the model run under its method and
        # gains one row for the runs that have no method.
        old = {
            row["keypoint_method"]: row["refined_run"]
            for row in registry.query_keypoint_quality_current()
        }
        assert old == {"yolo_pose": "refined_ten", None: "edit_z_unreviewed"}
        current = {
            row["skeleton_id"]: row["refined_run"]
            for row in query_keypoint_quality_by_skeleton(registry.conn, current_only=True)
        }
        assert current == {TEN: "refined_ten", NINETEEN: "edit_z_unreviewed"}
    finally:
        registry.close()


def test_refresh_reads_a_review_written_after_metadata_was_consolidated(tmp_path: Path) -> None:
    registry, path = _registered(tmp_path)
    try:
        zarr.consolidate_metadata(str(path))
        run = zarr.open_group(str(path), mode="a", use_consolidated=False)[
            "refined_keypoints_runs/edit_a_reviewed"
        ]
        run.attrs["keypoint_review_status"] = _review("approved", "2026-12-20T00:00:00+00:00")
        # The consolidated copy still predates the review.
        stale = zarr.open_group(str(path), mode="r")["refined_keypoints_runs/edit_a_reviewed"]
        assert "keypoint_review_status" not in stale.attrs

        summary = _backfill_keypoint_quality(
            registry, dry_run=False, scope_paths=[path], refresh=True
        )
        assert summary["datasets_errors"] == 0
        approved = query_keypoint_quality_by_skeleton(
            registry.conn, skeleton_id=NINETEEN, review_state="approved"
        )
        assert [row["refined_run"] for row in approved] == ["edit_a_reviewed"]
        # Reviewed in December, it is now the current 19-point run, ahead of
        # the unreviewed run started in September.
        current = query_keypoint_quality_by_skeleton(
            registry.conn, skeleton_id=NINETEEN, current_only=True
        )
        assert [row["refined_run"] for row in current] == ["edit_a_reviewed"]
        # The 10-point run is untouched.
        assert [
            row["refined_run"]
            for row in query_keypoint_quality_by_skeleton(
                registry.conn, skeleton_id=TEN, review_state="approved", current_only=True
            )
        ] == ["refined_ten"]
    finally:
        registry.close()
