"""A labelled row with a point marked not visible, through the merged keypoint export.

In a per-recording training store a point a person marked not visible is NaN
in ``keypoints_roi`` and ``manual_not_visible`` in the run's
``keypoint_origin``. The merged keypoint export writes
``keypoints_runs/<run>/keypoint_visibility`` (2 placed, 0 no position) beside
the coordinates, stores the placeholder 0 at a point with no position, and
computes the row's box from its placed points.

Every case runs the real exporter (``_export_merged`` or the immutable
publication) and the real validator on stores on disk. What the trainer's
loader does with these exports is in ``test_pose_loader_keypoint_visibility.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.keypoint_origin import (
    MANUAL,
    MANUAL_CODE,
    MANUAL_NOT_VISIBLE,
    MANUAL_NOT_VISIBLE_CODE,
    MISSING,
    MODEL_PREDICTION,
    MODEL_PREDICTION_CODE,
    keypoint_origin_codebook,
)
from fisheye.shared.zarr import merged_keypoint_visibility as visibility_contract
from fisheye.shared.zarr.merged_keypoint_training_storage import (
    validate_merged_keypoint_training_storage,
)
from fisheye.utils import census_keypoint_training_sources as census
from fisheye.utils import export_keypoint_training_zarr as mod
from tests.unit.fisheye import test_export_keypoint_source_run_digests as records
from tests.unit.fisheye.test_export_keypoint_training_zarr import (
    _manifest_for_single_source,
    _write_source_pose_zarr,
)

REFINED = records.REFINED
RAW = records.RAW
ROI = 16
POINTS = 5
# Crop rows 0, 1 and 3 are usable; they are export rows 0, 1 and 2.
USABLE_CROP_ROWS = [0, 1, 3]
SWIM_BLADDER, EYE_LEFT, TAIL_TIP = 0, 1, 4
ALL_TRAIN = dict(train_ratio=1.0, val_ratio=0.0)
V3 = dict(use_storage_contract_v2=True, split_unit="leakage_group", keypoint_dtype_policy="float32_checked",
          **ALL_TRAIN)


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _source(tmp_path: Path, *, marks=(), unmarked_nan=(), origin: bool = True, declare: bool = True,
            marked_with_coordinates=(), name: str = "refined.zarr") -> Path:
    """A reviewed five-point run (usable crop rows 0, 1, 3) as the editor leaves it.

    ``marks`` are (crop row, point) pairs a person marked not visible: NaN in
    ``keypoints_roi``, ``manual_not_visible`` in ``keypoint_origin`` and set in
    ``keypoint_manual_edit``. ``unmarked_nan`` are points that are NaN with no
    mark; ``marked_with_coordinates`` carry the mark and keep their coordinates.
    """

    path = tmp_path / name
    _write_source_pose_zarr(
        path, skeleton_id="pose_skel_traditional_v1", kpt_shape=(3, 3), keypoint_count=3,
        refined_run_name="refined_kp_pose_v2_001", refined_skeleton_id="pose_skel_traditional_v2",
        refined_runtime_kpt_shape=(POINTS, 2), refined_keypoint_count=POINTS,
        refined_pose_schema_name="traditional_v2",
    )
    records._distinct_values(path, 2)
    run = _open(path, "r+")[REFINED]
    points = np.asarray(run["keypoints_roi"][:])
    codes = np.full((4, POINTS), MODEL_PREDICTION_CODE, dtype=np.uint8)
    edited = np.zeros((4, POINTS), dtype=np.bool_)
    for row, point in marks:
        points[row, point] = np.nan
        codes[row, point] = MANUAL_NOT_VISIBLE_CODE
        edited[row, point] = True
    for row, point in marked_with_coordinates:
        codes[row, point] = MANUAL_NOT_VISIBLE_CODE
        edited[row, point] = True
    for row, point in unmarked_nan:
        points[row, point] = np.nan
    run["keypoints_roi"][:] = points
    if origin:
        run.create_array("keypoint_origin", data=codes, chunks=(4, POINTS))
        run.create_array("keypoint_manual_edit", data=edited, chunks=(4, POINTS))
        names = [MISSING, MANUAL, MODEL_PREDICTION] + ([MANUAL_NOT_VISIBLE] if declare else [])
        run.attrs["keypoint_origin_codes"] = keypoint_origin_codebook(*names)
    return path


def _manifest(path: Path) -> dict:
    return records._refined_manifest(path, refined_keypoint_run="refined_kp_pose_v2_001")


def _export(tmp_path: Path, path: Path, **overrides) -> Path:
    arguments = dict(row_gate_policy="auto", **ALL_TRAIN)
    arguments.update(overrides)
    export = records._export(tmp_path, _manifest(path), **arguments)
    mod.validate_merged_keypoint_training_zarr(export)
    return export


def _runs(export: Path) -> tuple[zarr.Group, zarr.Group]:
    root = _open(export)
    name = root["keypoints_runs"].attrs["latest"]
    return root[f"crop_runs/{name}"], root[f"keypoints_runs/{name}"]


def _visibility(export: Path) -> np.ndarray:
    return np.asarray(_runs(export)[1]["keypoint_visibility"][:])


def _source_points(path: Path) -> np.ndarray:
    """The source labels at the exported rows, float32 as exported."""

    return np.asarray(_open(path)[f"{REFINED}/keypoints_roi"][:], dtype=np.float32)[USABLE_CROP_ROWS]


def _box_of_placed(points_px: np.ndarray) -> np.ndarray:
    """The pose box (cx, cy, w, h; normalised) of the placed points: their envelope plus half its span."""

    normalised = np.clip(np.asarray(points_px, dtype=np.float32) / np.float32(ROI), 0.0, 1.0)
    low, high = normalised.min(axis=0), normalised.max(axis=0)
    span = high - low
    return np.concatenate([np.clip((low + high) / 2.0, 0.0, 1.0), np.clip(span * 1.5, 1e-6, 1.0)])


# --- a marked point is exported with visibility 0 --------------------------------------


@pytest.mark.parametrize(
    "marks, hidden",
    [
        ([(0, TAIL_TIP)], {0: [TAIL_TIP]}),
        ([(0, EYE_LEFT)], {0: [EYE_LEFT]}),
        ([(1, SWIM_BLADDER), (1, TAIL_TIP)], {1: [SWIM_BLADDER, TAIL_TIP]}),
        ([(0, EYE_LEFT), (3, SWIM_BLADDER), (3, EYE_LEFT), (3, TAIL_TIP)], {0: [EYE_LEFT], 2: [0, 1, 4]}),
    ],
    ids=["tail_tip", "head_point", "two_points_of_one_row", "two_rows_one_with_two_placed"],
)
def test_marked_points_are_exported_without_a_position_and_loaded_with_visibility_zero(
    tmp_path: Path, marks, hidden,
) -> None:
    source = _source(tmp_path, marks=marks)
    export = _export(tmp_path, source)
    crop, keypoints = _runs(export)

    expected_visibility = np.full((3, POINTS), 2, dtype=np.uint8)
    for export_row, points in hidden.items():
        expected_visibility[export_row, points] = 0
    visibility = _visibility(export)
    assert visibility.dtype == np.uint8 and np.array_equal(visibility, expected_visibility)

    exported = np.asarray(keypoints["keypoints_roi"][:])
    source_points = _source_points(source)
    placed = expected_visibility == 2
    assert np.isfinite(exported).all()
    assert np.array_equal(exported[placed], source_points[placed])
    assert np.array_equal(exported[~placed], np.zeros((int((~placed).sum()), 2), dtype=np.float32))
    # Every row keeps its keypoints: none became box-only, none was dropped.
    assert not np.asarray(keypoints["keypoint_box_only"][:]).any()
    assert np.asarray(keypoints["detection_success"][:]).all()
    assert np.asarray(_open(export)["source_index/source_roi_idx"][:]).tolist() == USABLE_CROP_ROWS

    boxes = np.asarray(crop["bbox_norm_coords"][:])
    for export_row in range(3):
        np.testing.assert_allclose(
            boxes[export_row], _box_of_placed(source_points[export_row][placed[export_row]]), rtol=1e-6, atol=0,
        )
    assert keypoints.attrs["keypoint_visibility_semantics"] == {
        "0": "no_position_coordinates_are_placeholder_0", "2": "placed"}
    assert _open(export).attrs["training_export"]["storage"] == {
        "schema_id": "palette.legacy_merged_keypoint_training_storage", "schema_version": 2,
        "profile_id": "legacy_per_array_chunks"}


def test_a_source_without_marks_exports_every_point_placed(tmp_path: Path) -> None:
    export = _export(tmp_path, _source(tmp_path))
    assert np.array_equal(_visibility(export), np.full((3, POINTS), 2, dtype=np.uint8))


def test_a_mark_in_a_row_that_is_not_exported_changes_nothing(tmp_path: Path) -> None:
    plain = _export(tmp_path, _source(tmp_path, name="plain.zarr"), name="plain_merged.zarr")
    marked = _export(tmp_path, _source(tmp_path, marks=[(2, EYE_LEFT)], name="marked.zarr"),
                     name="marked_merged.zarr")
    assert np.array_equal(_visibility(marked), np.full((3, POINTS), 2, dtype=np.uint8))
    for group, array in ((0, "bbox_norm_coords"), (1, "keypoints_roi"), (1, "keypoint_visibility")):
        assert np.asarray(_runs(marked)[group][array][:]).tobytes() == np.asarray(_runs(plain)[group][array][:]).tobytes()


def test_marks_are_read_from_the_run_the_keypoints_come_from(tmp_path: Path) -> None:
    """Raw labels: the keypoint run itself carries the origin arrays."""

    path = tmp_path / "raw.zarr"
    _write_source_pose_zarr(path, skeleton_id="pose_skel_shared")
    records._distinct_values(path, 1)
    run = _open(path, "r+")[RAW]
    points = np.asarray(run["keypoints_roi"][:])
    points[1, 2] = np.nan
    run["keypoints_roi"][:] = points
    codes = np.full((4, 3), MANUAL_CODE, dtype=np.uint8)
    codes[1, 2] = MANUAL_NOT_VISIBLE_CODE
    run.create_array("keypoint_origin", data=codes, chunks=(4, 3))
    run.attrs["keypoint_origin_codes"] = keypoint_origin_codebook(MANUAL, MANUAL_NOT_VISIBLE)
    export = records._export(tmp_path, _manifest_for_single_source(path), **ALL_TRAIN)
    mod.validate_merged_keypoint_training_zarr(export)
    # detection_success is true on crop rows 0, 1, 3.
    assert _visibility(export).tolist() == [[2, 2, 2], [2, 2, 0], [2, 2, 2]]
    assert np.asarray(_runs(export)[1]["keypoints_roi"][:])[1, 2].tolist() == [0.0, 0.0]


def test_padding_moves_placed_points_and_leaves_the_placeholder_at_zero(tmp_path: Path) -> None:
    source = _source(tmp_path, marks=[(0, TAIL_TIP)])
    export = _export(tmp_path, source, roi_transform_mode="pad_to_shape", target_roi_hw=(20, 20))
    exported = np.asarray(_runs(export)[1]["keypoints_roi"][:])
    source_points = _source_points(source)
    assert exported[0, TAIL_TIP].tolist() == [0.0, 0.0]
    assert np.array_equal(exported[0, :TAIL_TIP], source_points[0, :TAIL_TIP] + np.float32(2.0))
    assert _visibility(export)[0].tolist() == [2, 2, 2, 2, 0]


def _box_only_export(tmp_path: Path) -> Path:
    """Crop row 2 is exported box-only (tagged ``fish_present_no_keypoints``, no keypoints)."""

    path = tmp_path / "box_only.zarr"
    _write_source_pose_zarr(path, skeleton_id="pose_skel_shared", refined_skeleton_id="pose_skel_shared",
                            refined_reasons=["", "", "fish_present_no_keypoints", ""])
    records._distinct_values(path, 5)
    # A box-only row has a box and no keypoints in its source.
    crop = _open(path, "r+")[records.CROP]
    crop["bbox_norm_coords"][:] = np.tile(np.asarray([0.4, 0.6, 0.3, 0.2], dtype=np.float32), (4, 1))
    run = _open(path, "r+")[RAW]
    points = np.asarray(run["keypoints_roi"][:])
    points[2] = np.nan
    run["keypoints_roi"][:] = points
    export = records._export(tmp_path, _manifest_for_single_source(path),
                             row_gate_policy="raw_success_plus_box_only", **ALL_TRAIN)
    mod.validate_merged_keypoint_training_zarr(export)
    return export


def test_box_only_rows_have_no_position_at_any_point(tmp_path: Path) -> None:
    export = _box_only_export(tmp_path)
    _crop_run, keypoints = _runs(export)
    assert np.asarray(keypoints["keypoint_box_only"][:]).tolist() == [False, False, True, False]
    assert _visibility(export).tolist() == [[2, 2, 2], [2, 2, 2], [0, 0, 0], [2, 2, 2]]
    assert np.array_equal(np.asarray(keypoints["keypoints_roi"][:])[2], np.zeros((3, 2), dtype=np.float32))


# --- what is still refused, with the rows and the reason ------------------------------------


def _refusal(tmp_path: Path, **source) -> str:
    with pytest.raises(ValueError) as raised:
        _export(tmp_path, _source(tmp_path, **source))
    return str(raised.value)


def test_a_point_without_a_position_and_without_a_mark_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path, marks=[(0, TAIL_TIP)], unmarked_nan=[(1, EYE_LEFT), (3, TAIL_TIP)])
    assert "Cannot compute pose bbox: 2 row(s) contain non-finite keypoints that are not marked not visible" in message
    assert "source crop rows [1, 3]" in message
    assert f"The source run {REFINED} declares manual_not_visible; these points do not carry that mark." in message
    assert str(tmp_path / "refined.zarr") in message


def test_a_nan_point_in_a_run_that_does_not_declare_the_code_is_refused(tmp_path: Path) -> None:
    # The origin array says 6 at the point, but the run's codebook does not declare 6.
    message = _refusal(tmp_path, marks=[(0, TAIL_TIP)], declare=False)
    assert "1 row(s) contain non-finite keypoints that are not marked not visible (source crop rows [0])" in message
    assert f"The source run {REFINED} does not declare manual_not_visible=6 in keypoint_origin_codes." in message


def test_a_nan_point_in_a_run_without_an_origin_array_is_refused_as_before(tmp_path: Path) -> None:
    message = _refusal(tmp_path, unmarked_nan=[(3, SWIM_BLADDER)], origin=False)
    assert "Cannot compute pose bbox: 1 row(s) contain non-finite keypoints" in message
    assert "source crop rows [3]" in message
    assert f"The source run {REFINED} has no keypoint_origin array." in message


def test_a_marked_row_with_fewer_than_two_placed_points_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path, marks=[(1, 0), (1, 1), (1, 2), (1, 3)])
    assert ("1 row(s) with points marked manual_not_visible have fewer than 2 placed points "
            "(source crop rows [1])") in message


def test_a_row_with_every_point_marked_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path, marks=[(0, point) for point in range(POINTS)])
    assert "fewer than 2 placed points (source crop rows [0])" in message


def test_a_marked_point_that_still_has_coordinates_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path, marked_with_coordinates=[(3, EYE_LEFT)])
    assert ("1 row(s) have a point marked manual_not_visible that also has coordinates "
            "(source crop rows [3])") in message


def test_a_misaligned_origin_array_in_a_run_that_declares_the_code_is_refused(tmp_path: Path) -> None:
    source = _source(tmp_path)
    run = _open(source, "r+")[REFINED]
    del run["keypoint_origin"]
    run.create_array("keypoint_origin", data=np.zeros((4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match=r"keypoint_origin shape \(4, 3\) is not \(rows, points\) \(4, 5\)"):
        _export(tmp_path, source)


# --- the immutable publication ----------------------------------------------------------------


def test_the_immutable_publication_carries_the_array_under_storage_version_4(tmp_path: Path) -> None:
    source = _source(tmp_path, marks=[(0, EYE_LEFT), (3, TAIL_TIP)])
    manifest = _manifest(source)
    manifest["set_id"] = "immutable_not_visible"
    manifest_path = tmp_path / "immutable_not_visible.manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    scratch = tmp_path / "bounded_scratch"
    scratch.mkdir()
    target = tmp_path / "published" / "immutable_not_visible.zarr"
    result = mod._publish_immutable_merged(
        scratch_root=scratch, manifest_payload=manifest, manifest_path=manifest_path, out_zarr=target,
        merged_dataset_id="immutable_not_visible", train_ratio=1.0, val_ratio=0.0, test_ratio=0.0, seed=42,
        copy_batch_size=2, row_gate_policy="auto", invocation={}, roi_transform_mode="pad_to_shape",
        target_roi_hw=(20, 20), split_unit="leakage_group",
    )
    storage = _open(target).attrs["training_export"]["storage"]
    assert (storage["schema_id"], storage["schema_version"]) == ("palette.merged_keypoint_training", 4)
    path = f"keypoints_runs/{result.run_name}/keypoint_visibility"
    declared = storage["arrays"][path]
    assert declared["logical_contract"]["dtype"]["numpy_dtype"] == "uint8"
    assert declared["logical_contract"]["shape_template"] == ["N", "K"]
    assert declared["fill_value"] == 0
    assert declared["logical_contract"]["schema_version"] == 4
    assert validate_merged_keypoint_training_storage(target, plans=result.storage_plans) == ()
    consolidated = zarr.open_group(str(target), mode="r", use_consolidated=True)
    assert np.asarray(consolidated[path][:]).tolist() == [[2, 0, 2, 2, 2], [2, 2, 2, 2, 2], [2, 2, 2, 2, 0]]
    assert _open(target)[path].attrs["logical_schema_version"] == 4
    assert _open(target)[f"keypoints_runs/{result.run_name}/keypoints_roi"].attrs["logical_schema_version"] == 4


# --- the validator checks the exported array ---------------------------------------------------


def _edited_export(tmp_path: Path, edit) -> Path:
    export = _export(tmp_path, _source(tmp_path, marks=[(0, TAIL_TIP)]))
    root = _open(export, "r+")
    edit(root, root[f"keypoints_runs/{root['keypoints_runs'].attrs['latest']}"])
    return export


def _set(array: zarr.Array, index, value) -> None:
    values = np.asarray(array[:])
    values[index] = value
    array[:] = values


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda root, run: _set(run["keypoint_visibility"], (1, 0), 1), r"values must be 0 or 2, found \[1\]"),
        (lambda root, run: _set(run["keypoints_roi"], (0, TAIL_TIP, 0), 3.0),
         r"is 0 where keypoints_roi is not the placeholder 0 \(rows \[0\]\)"),
        (lambda root, run: _set(run["keypoints_roi"], (2, 1, 1), np.nan),
         r"is 2 where keypoints_roi is not finite \(rows \[2\]\)"),
        (lambda root, run: _set(run["keypoint_box_only"], 1, True),
         "must be 0 for every point of a keypoint_box_only row"),
        (lambda root, run: (_set(run["keypoint_visibility"], (0, slice(1, 5)), 0),
                            _set(run["keypoints_roi"], (0, slice(1, 5)), 0.0)),
         r"leaves fewer than 2 placed points on full rows \[0\]"),
    ],
    ids=["other_value", "position_under_zero", "nan_under_two", "box_only_row_placed", "one_placed_point"],
)
def test_the_validator_refuses_an_inconsistent_visibility_array(tmp_path: Path, edit, message: str) -> None:
    export = _edited_export(tmp_path, edit)
    with pytest.raises(ValueError, match=message):
        mod.validate_merged_keypoint_training_zarr(export)


@pytest.mark.parametrize("shape, dtype", [((3, 4), np.uint8), ((2, POINTS), np.uint8), ((3, POINTS), np.int8)])
def test_the_validator_refuses_another_shape_or_dtype(tmp_path: Path, shape, dtype) -> None:
    def edit(root, run) -> None:
        del run["keypoint_visibility"]
        run.create_array("keypoint_visibility", data=np.full(shape, 2, dtype=dtype))

    export = _edited_export(tmp_path, edit)
    with pytest.raises(ValueError, match="keypoint_visibility must (be uint8|have shape)"):
        mod.validate_merged_keypoint_training_zarr(export)


def _without_the_array(export: Path, *, storage_version: int | None) -> None:
    """Make ``export`` what the exporter wrote before the array existed."""

    root = _open(export, "r+")
    name = root["keypoints_runs"].attrs["latest"]
    shutil.rmtree(export / "keypoints_runs" / name / "keypoint_visibility")
    run = _open(export, "r+")[f"keypoints_runs/{name}"]
    del run.attrs["keypoint_visibility_semantics"]
    if storage_version is not None:
        training_export = dict(root.attrs["training_export"])
        training_export["storage"] = {**training_export["storage"], "schema_version": storage_version}
        root.attrs["training_export"] = training_export


def test_the_array_is_required_from_the_storage_version_that_introduced_it(tmp_path: Path) -> None:
    export = _export(tmp_path, _source(tmp_path))
    _without_the_array(export, storage_version=None)
    with pytest.raises(ValueError, match="missing required array keypoints_runs/.*/keypoint_visibility for storage "
                                         "palette.legacy_merged_keypoint_training_storage version 2"):
        mod.validate_merged_keypoint_training_zarr(export)
    # The same export declaring the earlier version is an export from before the array: valid.
    training_export = dict(_open(export).attrs["training_export"])
    training_export["storage"] = {**training_export["storage"], "schema_version": 1}
    _open(export, "r+").attrs["training_export"] = training_export
    mod.validate_merged_keypoint_training_zarr(export)


def test_storage_versions_that_require_the_array() -> None:
    requires = visibility_contract.storage_requires_visibility
    assert requires({"schema_id": "palette.merged_keypoint_training", "schema_version": 4})
    assert not requires({"schema_id": "palette.merged_keypoint_training", "schema_version": 3})
    assert requires({"schema_id": "palette.legacy_merged_keypoint_training_storage", "schema_version": 2})
    assert not requires({"schema_id": "palette.legacy_merged_keypoint_training_storage", "schema_version": 1})
    assert not requires({}) and not requires(None)


# --- the source record -------------------------------------------------------------------------


def test_the_origin_array_is_in_the_labels_digest_and_its_codebook_in_the_attributes(tmp_path: Path) -> None:
    source = _source(tmp_path, marks=[(0, TAIL_TIP)])
    export = _export(tmp_path, source)
    (record,) = records._record(export)["sources"]
    # Per crop row, so digested at the rows exported, like the keypoints.
    assert {"path": f"{REFINED}/keypoint_origin", "dtype": "|u1", "shape": [3, POINTS], "rows": "selected",
            "read": "stored"} in record["labels"]["arrays"]
    assert f"{REFINED}/keypoint_origin" not in record["labels"]["absent"]
    assert records._attribute(record, "labels", REFINED, "keypoint_origin_codes") == {
        "path": REFINED, "name": "keypoint_origin_codes", "present": True,
        "value": {"missing": 0, "manual": 3, "model_prediction": 5, "manual_not_visible": 6}}
    for part in sd.PARTS:
        assert records._digest_from_sources(export, record, part) == record[part]["sha256"]
    assert records._statuses(export) == ["unchanged"]


def test_a_run_without_an_origin_array_records_that_it_was_looked_for(tmp_path: Path) -> None:
    source = _source(tmp_path, origin=False)
    export = _export(tmp_path, source)
    (record,) = records._record(export)["sources"]
    assert f"{REFINED}/keypoint_origin" in record["labels"]["absent"]
    assert records._attribute(record, "labels", REFINED, "keypoint_origin_codes") is None
    assert records._statuses(export) == ["unchanged"]
    # An origin array that arrives later would be read by a re-export.
    run = _open(source, "r+")[REFINED]
    run.create_array("keypoint_origin", data=np.zeros((4, POINTS), dtype=np.uint8))
    assert records._part(export)["absent_now_present"] == [
        f"{REFINED}/keypoint_origin is now present; it was absent at export"]
    assert records._statuses(export) == ["labels_changed"]


def test_marking_a_point_not_visible_after_the_export_is_labels_changed(tmp_path: Path) -> None:
    source = _source(tmp_path)
    export = _export(tmp_path, source)
    assert records._statuses(export) == ["unchanged"]
    run = _open(source, "r+")[REFINED]
    # What the editor writes for the mark, on exported crop row 1.
    _set(run["keypoints_roi"], (1, EYE_LEFT), np.nan)
    _set(run["keypoint_origin"], (1, EYE_LEFT), MANUAL_NOT_VISIBLE_CODE)
    _set(run["keypoint_manual_edit"], (1, EYE_LEFT), True)
    assert records._statuses(export) == ["labels_changed"]
    report = records._report(export)
    assert report["exit_code"] == records.check.EXIT_CHANGED
    assert report["sources"][0]["images"]["changed"] is False


def test_a_changed_origin_code_alone_is_labels_changed(tmp_path: Path) -> None:
    source = _source(tmp_path)
    export = _export(tmp_path, source)
    _set(_open(source, "r+")[f"{REFINED}/keypoint_origin"], (3, 2), MANUAL_CODE)
    assert records._statuses(export) == ["labels_changed"]


def test_an_origin_change_in_a_row_that_was_not_exported_is_unchanged(tmp_path: Path) -> None:
    source = _source(tmp_path)
    export = _export(tmp_path, source)
    _set(_open(source, "r+")[f"{REFINED}/keypoint_origin"], (2, 2), MANUAL_CODE)
    assert records._statuses(export) == ["unchanged"]


def test_a_changed_codebook_is_labels_changed(tmp_path: Path) -> None:
    source = _source(tmp_path)
    export = _export(tmp_path, source)
    run = _open(source, "r+")[REFINED]
    run.attrs["keypoint_origin_codes"] = keypoint_origin_codebook(MISSING, MANUAL, MODEL_PREDICTION)
    assert records._statuses(export) == ["labels_changed"]
    assert "keypoint_origin_codes" in records._part(export)["attribute_differences"][0]


# --- reading the array ---------------------------------------------------------------------------


def test_reading_a_run_without_the_array_gives_none_and_leaves_coordinates_alone() -> None:
    points = np.asarray([[[1.0, 2.0], [0.0, 0.0]]], dtype=np.float32)
    assert visibility_contract.read_keypoint_visibility({}, rows=1, points=2, where="run") is None
    assert visibility_contract.keypoints_with_no_position_as_nan({}, points, where="run") is points
    marked = {"keypoint_visibility": np.asarray([[2, 0]], dtype=np.uint8)}
    out = visibility_contract.keypoints_with_no_position_as_nan(marked, points, where="run")
    assert out[0, 0].tolist() == [1.0, 2.0] and np.isnan(out[0, 1]).all()
    assert points[0, 1].tolist() == [0.0, 0.0]


# --- the source census counts marked points on their own ----------------------------------------


def test_the_census_does_not_call_a_marked_point_non_finite_or_out_of_bounds() -> None:
    points = np.asarray(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[1.0, 2.0], [np.nan, np.nan], [5.0, 6.0]],
        ]
    )
    no_marks = np.zeros((2, 3), dtype=np.bool_)
    marked = no_marks.copy()
    marked[1, 1] = True

    counts, problems = census._usable_point_census(points, marked, roi_height=16, roi_width=16)  # noqa: SLF001
    assert problems == []
    assert counts == {"usable_finite": 2, "usable_in_bounds": 2, "usable_with_not_visible_points": 1,
                      "not_visible_points": 1}

    # The same rows without the mark: as before, not safe to merge.
    counts, problems = census._usable_point_census(points, no_marks, roi_height=16, roi_width=16)  # noqa: SLF001
    assert problems == ["usable_keypoints_nonfinite", "usable_keypoints_out_of_roi_bounds"]
    assert counts == {"usable_finite": 1, "usable_in_bounds": 1, "usable_with_not_visible_points": 0,
                      "not_visible_points": 0}


def test_the_census_reports_what_the_export_would_refuse() -> None:
    points = np.asarray([[[1.0, 2.0], [np.nan, np.nan], [np.nan, np.nan]], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    marked = np.asarray([[False, True, True], [False, True, False]])
    _counts, problems = census._usable_point_census(points, marked, roi_height=16, roi_width=16)  # noqa: SLF001
    assert problems == ["not_visible_points_with_coordinates", "not_visible_rows_with_fewer_than_two_placed_points"]
    empty, problems = census._usable_point_census(  # noqa: SLF001
        np.zeros((0, 3, 2)), np.zeros((0, 3), dtype=np.bool_), roi_height=16, roi_width=16)
    assert problems == [] and set(empty.values()) == {0}
