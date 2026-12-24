"""The pose loader on merged keypoint exports with and without ``keypoint_visibility``.

The merged keypoint export writes ``keypoints_runs/<run>/keypoint_visibility``
(2 placed, 0 no position). A point a person marked not visible is stored
empty (NaN); the points of a box-only row are stored 0. The loader reads the
array in place of the constant 2, hands the trainer finite coordinates with
visibility 0 for a point with no position, and computes a full row's box from
the placed points, so its box is the exporter's.

Every case exports with the real exporter and loads with the real loader, on
stores on disk. The last section pins what must not change: an export without
the array loads to the label bytes recorded from the code before the array
existed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.training.zarr_yolo_dataset_loader import (
    ZarrDatasetConfig,
    create_zarr_dataset,
)
from fisheye.utils import export_keypoint_training_zarr as mod
from tests.unit.fisheye import test_export_keypoint_source_run_digests as records
from tests.unit.fisheye.test_export_keypoint_not_visible import (
    EYE_LEFT,
    POINTS,
    ROI,
    SWIM_BLADDER,
    TAIL_TIP,
    V3,
    _box_only_export,
    _edited_export,
    _export,
    _runs,
    _set,
    _source,
    _stamp_storage_version,
    _without_the_array,
)
from tests.unit.fisheye.test_export_keypoint_training_zarr import _write_source_pose_zarr


def _dataset(export: Path, mode: str = "train", **augmentation):
    config = ZarrDatasetConfig(
        datasets={"pose": {"zarr_path": str(export), "source_type": "refined", "input_format": "gray",
                           "split": {"train": 0.5, "val": 0.5}}},
        task="pose", random_seed=11, sampling_strategy="proportional",
        augmentation_enabled=bool(augmentation), augmentation=augmentation,
    )
    return create_zarr_dataset(config, mode=mode)


def _sample(dataset, export_row: int) -> dict:
    position = next(i for i, (_path, row) in enumerate(dataset.indices) if int(row) == export_row)
    return dataset[position]


def _label_points(dataset, export_row: int) -> np.ndarray:
    """The label tensor of one row as (points, 3): x, y (normalised) and visibility."""

    return np.asarray(_sample(dataset, export_row)["keypoints"]).reshape(-1, 3)


def _assert_loader_matches_export(export: Path, hidden: dict[int, list[int]]) -> None:
    """The real loader on ``export``: visibility, finite coordinates and the exporter's boxes."""

    crop, keypoints = _runs(export)
    exported_boxes = np.asarray(crop["bbox_norm_coords"][:])
    exported_points = np.asarray(keypoints["keypoints_roi"][:])
    dataset = _dataset(export)
    assert sorted(int(row) for _path, row in dataset.indices) == list(range(exported_boxes.shape[0]))
    key = next(iter(dataset.kp_bbox_cache))
    # The loader computes each full row's box itself; it is the exporter's, to the byte.
    assert dataset.kp_bbox_cache[key].tobytes() == exported_boxes.tobytes()
    # Nothing non-finite reaches the trainer, though a marked point is stored NaN.
    assert np.isfinite(dataset.kp_flat_cache[key]).all()
    for export_row in range(exported_boxes.shape[0]):
        sample = _sample(dataset, export_row)
        assert np.asarray(sample["bboxes"], dtype=np.float32).tobytes() == exported_boxes[export_row].tobytes()
        label = _label_points(dataset, export_row)
        assert np.isfinite(label).all()
        assert np.isnan(exported_points[export_row][hidden.get(export_row, [])]).all()
        expected = np.full(POINTS, 2.0, dtype=np.float32)
        expected[hidden.get(export_row, [])] = 0.0
        assert label[:, 2].tolist() == expected.tolist()
        placed = expected == 2.0
        assert np.array_equal(label[placed, :2], exported_points[export_row][placed] / np.float32(ROI))
        assert np.array_equal(label[~placed, :2], np.zeros((int((~placed).sum()), 2), dtype=np.float32))


# --- a point without a position is loaded with visibility 0 ------------------------------------


@pytest.mark.parametrize(
    "marks, hidden",
    [
        ([], {}),
        ([(0, TAIL_TIP)], {0: [TAIL_TIP]}),
        ([(0, EYE_LEFT)], {0: [EYE_LEFT]}),
        ([(1, SWIM_BLADDER), (1, TAIL_TIP)], {1: [SWIM_BLADDER, TAIL_TIP]}),
        ([(0, EYE_LEFT), (3, SWIM_BLADDER), (3, EYE_LEFT), (3, TAIL_TIP)], {0: [EYE_LEFT], 2: [0, 1, 4]}),
    ],
    ids=["no_marks", "tail_tip", "head_point", "two_points_of_one_row", "two_rows_one_with_two_placed"],
)
def test_the_loader_gives_marked_points_visibility_zero_and_the_exporters_box(
    tmp_path: Path, marks, hidden,
) -> None:
    export = _export(tmp_path, _source(tmp_path, marks=marks))
    _assert_loader_matches_export(export, hidden)


def test_the_loader_reads_a_padded_export_with_a_marked_point(tmp_path: Path) -> None:
    export = _export(tmp_path, _source(tmp_path, marks=[(0, TAIL_TIP)]),
                     roi_transform_mode="pad_to_shape", target_roi_hw=(72, 72))
    dataset = _dataset(export)
    key = next(iter(dataset.kp_bbox_cache))
    assert dataset.kp_bbox_cache[key].tobytes() == np.asarray(_runs(export)[0]["bbox_norm_coords"][:]).tobytes()
    label = _label_points(dataset, 0)
    assert label[:, 2].tolist() == [2.0, 2.0, 2.0, 2.0, 0.0]
    assert label[TAIL_TIP, :2].tolist() == [0.0, 0.0]


def test_the_loader_gives_box_only_rows_visibility_zero_from_the_array(tmp_path: Path) -> None:
    export = _box_only_export(tmp_path)
    crop_run, _keypoints = _runs(export)
    dataset = _dataset(export)
    label = _label_points(dataset, 2)
    assert label[:, 2].tolist() == [0.0, 0.0, 0.0] and np.isfinite(label).all()
    assert np.asarray(_sample(dataset, 2)["bboxes"]).tobytes() == np.asarray(crop_run["bbox_norm_coords"][:])[2].tobytes()
    assert _label_points(dataset, 0)[:, 2].tolist() == [2.0, 2.0, 2.0]


@pytest.mark.parametrize(
    "augmentation",
    [{"fliplr": 1.0}, {"flipud": 1.0}, {"degrees": 5.0, "translate": 0.02, "scale": 0.05}],
    ids=["fliplr", "flipud", "affine"],
)
def test_a_marked_point_stays_without_a_position_under_augmentation(tmp_path: Path, augmentation) -> None:
    export = _export(tmp_path, _source(tmp_path, marks=[(0, EYE_LEFT)]))
    dataset = _dataset(export, **augmentation)
    plain = _label_points(_dataset(export), 0)
    # The augmentations draw from numpy's global generator.
    state = np.random.get_state()
    np.random.seed(3)
    try:
        label = _label_points(dataset, 0)
    finally:
        np.random.set_state(state)
    assert np.isfinite(label).all()
    assert label[EYE_LEFT, 2] == 0.0
    # The augmentation moved the placed points; none of them lost its label here.
    assert label[:, 2].tolist() == [2.0, 0.0, 2.0, 2.0, 2.0]
    assert not np.array_equal(label[[0, 2, 3, 4], :2], plain[[0, 2, 3, 4], :2])


# --- augmentation that filters out every label of a sample -------------------------------------


def test_a_sample_whose_labels_are_all_filtered_out_is_an_empty_label_set(tmp_path: Path) -> None:
    """Five level points give a flat box; the affine box filter drops it.

    The sample used to raise "cannot reshape array of size 0 into shape
    (0,newaxis)". It is a sample with no labels, like a row without keypoints.
    """

    level = {(0, point): (10.0 + 8.0 * point, 30.0) for point in range(POINTS)}
    export = _export(tmp_path, _source(tmp_path, place=level))
    dataset = _dataset(export, scale=0.1, translate=0.05)
    position = next(i for i, (_path, row) in enumerate(dataset.indices) if int(row) == 0)
    state = np.random.get_state()
    try:
        for seed in range(20):
            np.random.seed(seed)
            sample = dataset[position]
            assert sample["cls"].shape == (0,) and sample["cls"].dtype == np.float32
            assert sample["bboxes"].shape == (0, 4) and sample["bboxes"].dtype == np.float32
            assert sample["keypoints"].shape == (0, POINTS * 3) and sample["keypoints"].dtype == np.float32
            assert sample["img"].shape == (3, ROI, ROI)
        # A row whose box survives keeps its one label, in the same layout.
        np.random.seed(0)
        kept = _sample(dataset, 1)
        assert kept["cls"].shape == (1,) and kept["bboxes"].shape == (1, 4)
        assert kept["keypoints"].shape == (1, POINTS * 3)
    finally:
        np.random.set_state(state)


# --- a set newer than the loader knows ----------------------------------------------------------


@pytest.mark.parametrize("layout", ["legacy", "immutable_layout"])
def test_the_loader_refuses_a_set_newer_than_it_knows(tmp_path: Path, layout: str) -> None:
    storage = V3 if layout == "immutable_layout" else {}
    export = _export(tmp_path, _source(tmp_path, marks=[(0, TAIL_TIP)]), **storage)
    schema_id, newest = (
        ("palette.merged_keypoint_training", 4) if storage
        else ("palette.legacy_merged_keypoint_training_storage", 2)
    )
    _stamp_storage_version(export, newest + 1)
    with pytest.raises(ValueError) as raised:
        _dataset(export)
    assert str(raised.value) == (
        f"merged.zarr: this merged keypoint set declares storage {schema_id} version {newest + 1}; "
        f"the newest version this code reads is {newest}. Update the trainer checkout (Palette) to "
        "one that reads that version before using the set."
    )
    _stamp_storage_version(export, newest)
    assert len(_dataset(export)) == 3


# --- the loader refuses an array it cannot use -------------------------------------------------


def test_the_loader_refuses_a_visibility_array_of_another_shape(tmp_path: Path) -> None:
    def edit(root, run) -> None:
        del run["keypoint_visibility"]
        run.create_array("keypoint_visibility", data=np.full((3, 4), 2, dtype=np.uint8))

    export = _edited_export(tmp_path, edit)
    with pytest.raises(ValueError, match=r"keypoint_visibility must be uint8 with shape \(3, 5\)"):
        _dataset(export)


def test_the_loader_refuses_a_full_row_with_one_placed_point(tmp_path: Path) -> None:
    export = _edited_export(
        tmp_path,
        lambda root, run: (_set(run["keypoint_visibility"], (0, slice(1, 5)), 0),
                           _set(run["keypoints_roi"], (0, slice(1, 5)), np.nan)),
    )
    with pytest.raises(ValueError, match=r"rows \[0\] have fewer than 2 placed points"):
        _dataset(export)


# --- preserved: an export without the array loads as before -------------------------------------

# The loader's caches for the export of ``_pinned_source`` (no marks), recorded with the
# code at 2b37f552d, before the array existed: float32 (3, 15) x, y, visibility per point,
# and float32 (3, 4) boxes.
KP_FLAT_BEFORE = (
    "a215493e27d8443e00000040a32b8c3e4b41573e00000040b6aec63ec3d1093f000000400f990e3e3898a43e00000040"
    "c275cd3ee4409e3e000000408ff5043f59a5dc3e000000402beb003f8572f23d000000401d3b243ef847c33d00000040"
    "484ef43ea43d0b3f00000040aa538e3d870cea3e00000040c8c79c3ec21d023f00000040f59f3c3e1be4973e00000040"
    "0bc9753e9b79213e000000403941993ea6fe1c3e00000040c18bec3ef364bd3e00000040"
)
KP_BBOX_BEFORE = (
    "25618a3ecd07bb3ed73dc93e96e9043f04c0963ea3a6a33ea7c02c3ff83e2c3fde6da53e6c5da93ea959d53e254d083f"
)


def _cache_bytes(export: Path) -> tuple[str, str]:
    dataset = _dataset(export)
    key = next(iter(dataset.kp_flat_cache))
    assert dataset.kp_flat_cache[key].dtype == np.float32 and dataset.kp_bbox_cache[key].dtype == np.float32
    return dataset.kp_flat_cache[key].tobytes().hex(), dataset.kp_bbox_cache[key].tobytes().hex()


def _pinned_source(tmp_path: Path) -> Path:
    """The source the bytes above were recorded from: the 16 px fixture with seeded values."""

    path = tmp_path / "pinned.zarr"
    _write_source_pose_zarr(
        path, skeleton_id="pose_skel_traditional_v1", kpt_shape=(3, 3), keypoint_count=3,
        refined_run_name="refined_kp_pose_v2_001", refined_skeleton_id="pose_skel_traditional_v2",
        refined_runtime_kpt_shape=(POINTS, 2), refined_keypoint_count=POINTS,
        refined_pose_schema_name="traditional_v2",
    )
    records._distinct_values(path, 2)
    return path


def test_an_export_without_the_array_loads_to_the_bytes_recorded_before_the_change(tmp_path: Path) -> None:
    export = _export(tmp_path, _pinned_source(tmp_path), train_ratio=0.5, val_ratio=0.5)
    # With the array (every point placed) the labels are already those bytes ...
    assert _cache_bytes(export) == (KP_FLAT_BEFORE, KP_BBOX_BEFORE)
    # ... and without it, under the storage version from before the array, they are the same.
    _without_the_array(export, storage_version=1)
    mod.validate_merged_keypoint_training_zarr(export)
    assert "keypoint_visibility" not in _runs(export)[1]
    assert _cache_bytes(export) == (KP_FLAT_BEFORE, KP_BBOX_BEFORE)
    # A set with no storage record at all (older still) loads the same way.
    root = zarr.open_group(str(export), mode="r+", use_consolidated=False)
    training_export = dict(root.attrs["training_export"])
    del training_export["storage"]
    root.attrs["training_export"] = training_export
    assert _cache_bytes(export) == (KP_FLAT_BEFORE, KP_BBOX_BEFORE)
