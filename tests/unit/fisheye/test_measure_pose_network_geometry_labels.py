"""The labels ``measure_pose_network_geometry`` measures a model against.

A point of a merged keypoint set whose ``keypoint_visibility`` is 0 has no
position and is not a label. The measurement reads its labels through
``sampled_labels``, which returns such a point as NaN (the statistics skip
NaN), whether the set stores it empty (a point marked not visible) or as 0
(a box-only row). No model weights are needed: the sets are written by the
real exporter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from fisheye.shared.pose_network_geometry_measurement import native_window_origin
from fisheye.utils.measure_pose_network_geometry import sampled_labels
from tests.unit.fisheye.test_export_keypoint_not_visible import (
    EYE_LEFT,
    POINTS,
    TAIL_TIP,
    _box_only_export,
    _export,
    _fish_points,
    _source,
    _without_the_array,
)


def _set_and_path(export: Path) -> tuple[zarr.Group, str]:
    group = zarr.open_group(str(export), mode="r", use_consolidated=False)
    run = group["keypoints_runs"].attrs["latest"]
    return group, f"keypoints_runs/{run}/keypoints_roi"


def test_a_marked_point_is_not_a_label(tmp_path: Path) -> None:
    export = _export(tmp_path, _source(tmp_path, marks=[(0, EYE_LEFT), (3, TAIL_TIP)]))
    group, path = _set_and_path(export)
    # Export rows 0, 1, 2 are crop rows 0, 1, 3.
    labels = sampled_labels(group, path, [0, 1, 2])
    fish = _fish_points().astype(np.float64)[[0, 1, 3]]
    assert [label.shape for label in labels] == [(POINTS, 2)] * 3
    assert all(label.dtype == np.float64 for label in labels)
    for row, hidden in ((0, [EYE_LEFT]), (1, []), (2, [TAIL_TIP])):
        placed = np.ones(POINTS, dtype=bool)
        placed[hidden] = False
        assert np.array_equal(labels[row][placed], fish[row][placed])
        assert np.isnan(labels[row][~placed]).all()
    # The measurement window is centred on the placed points only.
    origin = native_window_origin(labels[0], source_shape_hw=(64, 64), native_shape_hw=(32, 32))
    placed_mean = fish[0][[0, 2, 3, 4]].mean(axis=0)
    assert origin == (int(round(placed_mean[1])) - 16, int(round(placed_mean[0])) - 16)


def test_the_points_of_a_box_only_row_are_not_labels(tmp_path: Path) -> None:
    group, path = _set_and_path(_box_only_export(tmp_path))
    stored = np.asarray(group[path][:])
    assert np.array_equal(stored[2], np.zeros((3, 2), dtype=stored.dtype))
    full, box_only = sampled_labels(group, path, [1, 2])
    assert np.array_equal(full, stored[1].astype(np.float64))
    assert np.isnan(box_only).all()


def test_a_set_without_the_array_is_measured_as_stored(tmp_path: Path) -> None:
    export = _export(tmp_path, _source(tmp_path))
    group, path = _set_and_path(export)
    with_array = sampled_labels(group, path, [0, 1, 2])
    _without_the_array(export, storage_version=1)
    group, path = _set_and_path(export)
    without_array = sampled_labels(group, path, [0, 1, 2])
    stored = np.asarray(group[path][:]).astype(np.float64)
    for row in range(3):
        assert with_array[row].tobytes() == without_array[row].tobytes() == stored[row].tobytes()
