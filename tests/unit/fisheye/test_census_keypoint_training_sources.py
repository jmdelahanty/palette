from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.utils import census_keypoint_training_sources as census


class _Array:
    def __init__(self, values: object) -> None:
        self._values = np.asarray(values)

    def __getitem__(self, key: object) -> np.ndarray:
        return self._values[key]


class _Group:
    def __init__(self, arrays: dict[str, object], attrs: dict[str, object]) -> None:
        self._arrays = {name: _Array(values) for name, values in arrays.items()}
        self.attrs = attrs

    def __getitem__(self, path: str) -> _Array:
        return self._arrays[path]


def test_leakage_group_prefers_subject_then_acquisition_cohort() -> None:
    assert census._leakage_group_id(
        recording_id="recording-a",
        subject_ids=("subject-2", "subject-1"),
        started_utc="2026-01-01T00:00:00Z",
    ) == ("subjects:subject-1,subject-2", "registered_subject")
    assert census._leakage_group_id(
        recording_id="recording-a",
        subject_ids=(),
        started_utc="2026-01-01T00:00:00Z",
    ) == (
        "acquisition_cohort:2026-01-01T00:00:00Z",
        "acquisition_start_fallback",
    )
    assert census._leakage_group_id(
        recording_id="recording-a",
        subject_ids=(),
        started_utc=None,
    ) == ("recording:recording-a", "recording_fallback")


def test_frame_domain_distinguishes_local_and_acquisition_indices() -> None:
    local = np.asarray([0, 1, 3], dtype=np.int64)
    acquisition = np.asarray([0, 5000, 15000], dtype=np.int64)

    assert (
        census._frame_domain(local, local=local, acquisition=acquisition)
        == "source_sample_row"
    )
    assert (
        census._frame_domain(acquisition, local=local, acquisition=acquisition)
        == "source_acquisition_frame"
    )
    assert (
        census._frame_domain(
            np.asarray([9, 10, 11]),
            local=local,
            acquisition=acquisition,
        )
        == "mismatch"
    )


def test_direct_array_probe_sees_lineage_hidden_from_inline_snapshot(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "source.zarr"
    root = zarr.open_group(str(archive), mode="w")
    crop = root.create_group("crop_runs").create_group("crop_001")
    crop.create_array("roi_images", data=np.zeros((2, 4, 4), dtype=np.uint8))
    zarr.consolidate_metadata(str(archive))

    direct = open_zarr_group_direct(archive / "crop_runs" / "crop_001", mode="r+")
    direct.create_array(
        "source_refined_row_ids",
        data=np.asarray([11, -1], dtype=np.int64),
    )

    relative = "crop_runs/crop_001/source_refined_row_ids"
    assert census._node_array_exists(archive, relative)
    assert census._direct_int_array(archive, relative).tolist() == [11, -1]


def test_historical_comparison_reports_split_leakage_and_mixed_frame_domains(
    monkeypatch,
) -> None:
    root = _Group(
        {
            "source_index/source_dataset_idx": [0, 0, 1, 1],
            "source_index/source_frame_idx": [0, 1, 100, 200],
            "source_index/source_roi_idx": [0, 1, 0, 1],
            "source_index/source_detect_row_index": [10, 11, 20, 21],
            "source_index/source_refined_row_ids": [30, 31, 40, 41],
            "splits/train_indices": [0, 2],
            "splits/val_indices": [1, 3],
        },
        {
            "training_export": {
                "source_dataset_ids": ["recording-a:dataset", "recording-b:dataset"],
                "split": {"strategy": "global_random"},
            }
        },
    )
    monkeypatch.setattr(
        census, "open_zarr_group_direct", lambda *_args, **_kwargs: root
    )
    sources = [
        {"recording_id": "recording-a", "rows": {"usable": 2}},
        {"recording_id": "recording-b", "rows": {"usable": 2}},
    ]
    internals = {
        "recording-a": {
            "frame_local": np.asarray([0, 1]),
            "frame_acquisition": np.asarray([0, 10]),
            "roi_index": np.asarray([0, 1]),
            "source_detect_row_index": np.asarray([10, 11]),
            "source_refined_row_ids": np.asarray([30, 31]),
        },
        "recording-b": {
            "frame_local": np.asarray([0, 1]),
            "frame_acquisition": np.asarray([100, 200]),
            "roi_index": np.asarray([0, 1]),
            "source_detect_row_index": np.asarray([20, 21]),
            "source_refined_row_ids": np.asarray([40, 41]),
        },
    }

    result = census._historical_comparison(
        Path("historical.zarr"),
        sources=sources,
        internals=internals,
    )

    assert result["row_count_mismatches"] == {}
    assert result["lineage_array_mismatches"] == []
    assert result["source_frame_idx_domain_counts"] == {
        "source_acquisition_frame": 1,
        "source_sample_row": 1,
    }
    assert result["source_frame_idx_semantics_are_uniform"] is False
    assert result["split"]["source_overlap_count"] == 2
    assert result["split"]["source_overlap_fraction"] == 1.0
    assert result["split"]["leakage_safe"] is False


def _census_registry(path: Path, *, by_skeleton: bool) -> None:
    import sqlite3

    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE datasets (dataset_id TEXT, recording_id TEXT, zarr_path TEXT);
        CREATE TABLE quality (
            dataset_id TEXT, refined_run TEXT, source_keypoint_run TEXT,
            keypoint_method TEXT, review_state TEXT, review_intended_use TEXT,
            review_method TEXT, review_reviewer TEXT, review_policy_id TEXT,
            review_policy_version INTEGER, review_timestamp_utc TEXT,
            usable_keypoints INTEGER, total_keypoints INTEGER, skeleton_id TEXT,
            current_before_087 INTEGER
        );
        """)
    # (dataset, run, method, state, skeleton, visible in the pre-087 view)
    quality = [
        ("both", "both_five", "yolo_pose", "approved", "skel_five", 0),
        ("both", "both_ten", "yolo_pose", "approved", "skel_ten", 1),
        ("only_ten", "ten_only", "yolo_pose", "approved", "skel_ten", 1),
        ("unfilled", "unfilled_run", "yolo_pose", "approved", None, 1),
        ("pending", "pending_five", "yolo_pose", "needs_review", "skel_five", 1),
    ]
    for dataset_id, run, method, state, skeleton, current in quality:
        connection.execute(
            "INSERT INTO quality VALUES (?, ?, 'kp_001', ?, ?, 'training', NULL, NULL, NULL, NULL, NULL, 3, 4, ?, ?);",
            (dataset_id, run, method, state, skeleton, current),
        )
    for dataset_id in ("both", "only_ten", "unfilled", "pending"):
        connection.execute(
            "INSERT INTO datasets VALUES (?, ?, ?);",
            (dataset_id, f"rec_{dataset_id}", f"/data/{dataset_id}.zarr"),
        )
    columns = (
        "dataset_id, refined_run, source_keypoint_run, keypoint_method, review_state, "
        "review_intended_use, review_method, review_reviewer, review_policy_id, "
        "review_policy_version, review_timestamp_utc, usable_keypoints, total_keypoints"
    )
    if by_skeleton:
        connection.execute(
            f"CREATE VIEW keypoint_quality_current_by_skeleton AS SELECT {columns}, skeleton_id FROM quality;"
        )
    connection.execute(
        f"CREATE VIEW keypoint_quality_current AS SELECT {columns} FROM quality WHERE current_before_087 = 1;"
    )
    connection.commit()
    connection.close()


def test_reviewed_rows_keep_the_target_skeleton_when_a_dataset_has_two(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.sqlite"
    _census_registry(registry_path, by_skeleton=True)
    connection = census._readonly_connection(registry_path)  # noqa: SLF001
    try:
        rows = census._query_reviewed_rows(connection, skeleton_id="skel_five")  # noqa: SLF001
    finally:
        connection.close()
    # "both" gives its five-point run only; a dataset with no five-point run
    # still gives its row, to be reported as excluded; unapproved rows never.
    assert [row["refined_run"] for row in rows] == ["both_five", "ten_only", "unfilled_run"]
    assert all("skeleton_id" not in row for row in rows)
    assert rows[0]["usable_keypoints"] == 3 and rows[0]["zarr_path"] == "/data/both.zarr"


def test_reviewed_rows_read_a_registry_older_than_migration_087(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.sqlite"
    _census_registry(registry_path, by_skeleton=False)
    connection = census._readonly_connection(registry_path)  # noqa: SLF001
    try:
        rows = census._query_reviewed_rows(connection, skeleton_id="skel_five")  # noqa: SLF001
    finally:
        connection.close()
    assert [row["refined_run"] for row in rows] == ["both_ten", "ten_only", "unfilled_run"]
