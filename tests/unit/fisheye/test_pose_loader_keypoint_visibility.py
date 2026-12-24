"""The pose loader on merged keypoint exports with and without ``keypoint_visibility``.

The merged keypoint export writes ``keypoints_runs/<run>/keypoint_visibility``
(2 placed, 0 no position; the stored x and y are then the placeholder 0). The
loader reads it in place of the constant 2 and computes a full row's box from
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

from fisheye.training.zarr_yolo_dataset_loader import (
    ZarrDatasetConfig,
    create_zarr_dataset,
)
from fisheye.utils import export_keypoint_training_zarr as mod
from tests.unit.fisheye.test_export_keypoint_not_visible import (
    EYE_LEFT,
    POINTS,
    ROI,
    SWIM_BLADDER,
    TAIL_TIP,
    _box_only_export,
    _edited_export,
    _export,
    _runs,
    _set,
    _source,
    _without_the_array,
)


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
    for export_row in range(exported_boxes.shape[0]):
        sample = _sample(dataset, export_row)
        assert np.asarray(sample["bboxes"], dtype=np.float32).tobytes() == exported_boxes[export_row].tobytes()
        label = _label_points(dataset, export_row)
        assert np.isfinite(label).all()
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
                     roi_transform_mode="pad_to_shape", target_roi_hw=(20, 20))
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
    [{"fliplr": 1.0}, {"flipud": 1.0}, {"degrees": 20.0, "translate": 0.1, "scale": 0.2}],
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
                           _set(run["keypoints_roi"], (0, slice(1, 5)), 0.0)),
    )
    with pytest.raises(ValueError, match=r"rows \[0\] have fewer than 2 placed points"):
        _dataset(export)


# --- preserved: an export without the array loads as before -------------------------------------

# The loader's caches for the export of ``_source(tmp_path)`` (no marks), recorded with the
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


def test_an_export_without_the_array_loads_to_the_bytes_recorded_before_the_change(tmp_path: Path) -> None:
    export = _export(tmp_path, _source(tmp_path, origin=False), train_ratio=0.5, val_ratio=0.5)
    # With the array (every point placed) the labels are already those bytes ...
    assert _cache_bytes(export) == (KP_FLAT_BEFORE, KP_BBOX_BEFORE)
    # ... and without it, as an export made before the array existed, they are the same.
    _without_the_array(export, storage_version=1)
    mod.validate_merged_keypoint_training_zarr(export)
    assert "keypoint_visibility" not in _runs(export)[1]
    assert _cache_bytes(export) == (KP_FLAT_BEFORE, KP_BBOX_BEFORE)
