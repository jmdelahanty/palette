"""``training_export.source_run_digests`` written by the merged detection export.

The merged export records, per source store, the runs it read, their edit
revisions, a digest of the label arrays it read and a digest of the frames it
copied (``fisheye.shared.training_export_source_digest``).
``fisheye.utils.check_training_export_source_digests`` re-reads the sources
from that record.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.core.dtype import VariableLengthUTF8

from fisheye.diagnostics.prepare_detect_training import DatasetManifest, TrainingManifest
from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.detect_reason_codec import write_reason_columns
from fisheye.shared.zarr.detect_frame_decisions import (
    FRAME_REVIEW_CONTRACT_ATTR,
    FRAME_REVIEW_CONTRACT_ID,
    clear_detect_frame_decision,
    set_detect_frame_negative,
)
from fisheye.shared.zarr.detection_frame_supervision import build_detection_frame_supervision_plan
from fisheye.utils import check_training_export_source_digests as check
from fisheye.utils.export_detect_training_zarr import (
    _copy_indexed_frames,
    _export_merged,
    validate_merged_training_zarr,
)
from tests.unit.fisheye.test_export_detect_training_zarr_paths import (
    _write_detect_source_zarr,
    _write_multi_instance_negative_source_zarr,
)

POSITIVE_RUN = "refined_detect_runs/refined_detect_001"
REVIEWED_RUN = "refined_detect_runs/reviewed"
DECISION_RUN = "detect_frame_decision_runs/reviewed"
IMAGE_ROWS = {"export_array": "source_index/source_frame_idx",
              "source_member_array": "source_index/source_dataset_idx"}


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _dataset(name: str, store: Path, run: str, boxes: int) -> DatasetManifest:
    return DatasetManifest(
        name=name, zarr_path=str(store), dataset_id=name, session_uuid=name, crop_run=None,
        bbox_array_path=f"{run}/instances/bbox_norm_coords", detection_source_type="refined",
        detection_source_path=f"{run}/instances", includes_interpolated=False, input_format="gray",
        images_ds_shape=[8, 8], total_bboxes=boxes, invalid_bboxes=0,
    )


def _export(tmp_path: Path, datasets: list[DatasetManifest], *, name: str = "merged.zarr",
            include_rgb: bool = False, copy_batch_size: int = 2) -> Path:
    manifest_path = tmp_path / "detect.manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    manifest = TrainingManifest(
        created_at_utc="2026-02-06T00:00:00+00:00", task="detect", source_type="refined",
        input_format="gray", imgsz=[8, 8], datasets=datasets, provenance_policy="warn",
        set_name="digests", set_version=1, set_id="detect_digests_v001",
    )
    out = tmp_path / name
    _export_merged(
        manifest=manifest, manifest_path=manifest_path, out_zarr=out, merged_dataset_id=None,
        overwrite=True, train_ratio=0.5, val_ratio=0.5, test_ratio=0.0, seed=42,
        include_rgb=include_rgb, copy_batch_size=copy_batch_size, invocation={},
    )
    return out


@pytest.fixture
def positive(tmp_path: Path) -> Path:
    """Positive-only source: 6 frames, boxes on frames 1, 2, 4, 5; no decision run."""

    path = tmp_path / "positive_only.zarr"
    _write_detect_source_zarr(path)
    return path


@pytest.fixture
def reviewed(tmp_path: Path) -> Path:
    """Decision-bound source: 4 frames, boxes on 0 and 2, frames 1 and 3 reviewed negative."""

    path = tmp_path / "reviewed.zarr"
    _write_multi_instance_negative_source_zarr(path)
    return path


@pytest.fixture
def datasets(positive: Path, reviewed: Path) -> list[DatasetManifest]:
    return [_dataset("positive_only", positive, POSITIVE_RUN, 4), _dataset("reviewed", reviewed, REVIEWED_RUN, 3)]


@pytest.fixture
def merged(tmp_path: Path, datasets) -> Path:
    return _export(tmp_path, datasets)


def _record(export: Path) -> dict:
    return _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]


def _statuses(export: Path) -> list[str]:
    return [source["status"] for source in check.check_training_export_source_digests(export)["sources"]]


# --- the record -------------------------------------------------------------------


def test_the_export_records_one_valid_entry_per_source_in_source_order(merged, positive, reviewed) -> None:
    record = _record(merged)
    assert sd.validate_source_run_digests(record) == record
    assert record["export_tool"] == "fisheye.utils.export_detect_training_zarr"
    assert record["taken"] == "at_export"
    first, second = record["sources"]
    assert [first["source_index"], second["source_index"]] == [0, 1]
    assert [first["dataset_id"], second["dataset_id"]] == ["positive_only", "reviewed"]
    assert [first["store_path"], second["store_path"]] == [str(positive), str(reviewed)]

    assert first["label_runs"] == [{"path": POSITIVE_RUN, "edit_revision": None}]
    assert first["image_runs"] == [{"path": "raw_video", "edit_revision": None}]
    assert first["frame_supervision"] == "positive_only"
    assert "frame_decision_digest" not in first
    instances = f"{POSITIVE_RUN}/instances"
    # The box array first, then every other label array the export read, in path order.
    assert first["labels"]["arrays"] == [
        {"path": f"{instances}/bbox_norm_coords", "dtype": "<f4", "shape": [4, 4], "rows": "all", "read": "stored"},
        {"path": f"{instances}/frame_indices", "dtype": "<i8", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{instances}/instance_key", "dtype": "<u8", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{instances}/manual_edit_flags", "dtype": "|b1", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{instances}/refined_row_ids", "dtype": "<i8", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{instances}/source_detect_row_index", "dtype": "<i4", "shape": [4], "rows": "all",
         "read": "stored"},
        {"path": f"{instances}/source_kind_codes", "dtype": "|i1", "shape": [4], "rows": "all", "read": "stored"},
    ]
    assert first["labels"]["selected_rows"] is None
    assert first["images"]["arrays"] == [
        {"path": "raw_video/images_ds", "dtype": "|u1", "shape": [4, 8, 8], "rows": "selected", "read": "stored"}]
    assert first["images"]["selected_rows"] == IMAGE_ROWS

    assert second["label_runs"] == [
        {"path": REVIEWED_RUN, "edit_revision": None}, {"path": DECISION_RUN, "edit_revision": None}]
    assert second["frame_supervision"] == "frame_decision_run"
    paths = [entry["path"] for entry in second["labels"]["arrays"]]
    assert paths[0] == f"{REVIEWED_RUN}/instances/bbox_norm_coords"
    assert paths[1:] == sorted(paths[1:])
    assert {f"{DECISION_RUN}/{name}" for name in (
        "decision_codes", "reason_codes", "frame_indices", "source_acquisition_frame_index")} <= set(paths)
    assert f"{REVIEWED_RUN}/instances/class_ids" in paths
    assert all(entry["rows"] == "all" and entry["read"] == "stored" for entry in second["labels"]["arrays"])
    assert second["images"]["arrays"][0]["shape"] == [4, 8, 8]


def test_the_frame_decision_digest_is_the_one_the_export_already_records(merged) -> None:
    export = _open(merged).attrs["training_export"]
    assert export["source_frame_decisions"] == [{
        "dataset_id": "reviewed", "path": DECISION_RUN,
        "digest": export[sd.SOURCE_RUN_DIGESTS_KEY]["sources"][1]["frame_decision_digest"],
    }]


def test_the_label_digest_is_of_the_stored_arrays_in_the_recorded_order(merged, positive) -> None:
    part = _record(merged)["sources"][0]["labels"]
    source = _open(positive)
    hasher = sd.SourceRowsHasher("labels")
    for entry in part["arrays"]:
        hasher.add(entry["path"], np.asarray(source[entry["path"]][:]), rows="all")
    assert hasher.result() == {key: part[key] for key in ("sha256", "byte_count", "arrays")}


def test_the_export_arrays_give_back_the_frames_hashed_in_the_order_hashed(merged, positive, reviewed) -> None:
    out = _open(merged)
    frame_idx = np.asarray(out["source_index/source_frame_idx"][:])
    member = np.asarray(out["source_index/source_dataset_idx"][:])
    record = _record(merged)
    expected_rows = {0: [1, 2, 4, 5], 1: [0, 1, 2, 3]}
    offset = 0
    for index, store in enumerate((positive, reviewed)):
        rows = frame_idx[member == index]
        assert rows.tolist() == expected_rows[index]
        frames = np.asarray(_open(store)["raw_video/images_ds"][:])[rows]
        hasher = sd.SourceRowsHasher("images")
        hasher.add("raw_video/images_ds", frames, rows="selected")
        assert hasher.result()["sha256"] == record["sources"][index]["images"]["sha256"]
        # The same frames are the export's own, at this source's positions.
        assert np.array_equal(np.asarray(out["raw_video/images_ds"][offset:offset + len(rows)]), frames)
        # Another order of the same frames is another digest.
        reordered = sd.SourceRowsHasher("images")
        reordered.add("raw_video/images_ds", frames[::-1], rows="selected")
        assert reordered.result()["sha256"] != record["sources"][index]["images"]["sha256"]
        offset += len(rows)


def test_every_instance_row_is_exported_so_labels_cover_all_rows(merged, positive, reviewed) -> None:
    out = _open(merged)
    roi = np.asarray(out["source_index/source_roi_idx"][:])
    member = np.asarray(out["source_index/source_instance_dataset_idx"][:])
    for index, (store, run) in enumerate(((positive, POSITIVE_RUN), (reviewed, REVIEWED_RUN))):
        boxes = _open(store)[f"{run}/instances/bbox_norm_coords"]
        assert roi[member == index].tolist() == list(range(int(boxes.shape[0])))
        plan = build_detection_frame_supervision_plan(
            _open(store), bbox_path=f"{run}/instances/bbox_norm_coords",
            frame_indices_path=f"{run}/instances/frame_indices",
            n_frames=int(_open(store)["raw_video/images_ds"].shape[0]),
        )
        assert plan.source_instance_row_indices.tolist() == list(range(int(boxes.shape[0])))


def test_copy_block_size_does_not_change_the_digests(tmp_path: Path, datasets) -> None:
    records = [
        _record(_export(tmp_path, datasets, name=f"merged_{size}.zarr", copy_batch_size=size))["sources"]
        for size in (1, 2, 128)
    ]
    assert records[0] == records[1] == records[2]


def test_copy_indexed_frames_hands_out_each_source_block_in_order() -> None:
    class _Array:
        def __init__(self, data: np.ndarray) -> None:
            self.data = data
            self.vindex = self

        def __getitem__(self, item):
            return self.data[item]

        def __setitem__(self, item, value) -> None:
            self.data[item] = value

    source = np.arange(10 * 2, dtype=np.int16).reshape(10, 2)
    for rows, batch in (([7, 1, 2, 9, 4], 2), ([3, 4, 5, 6], 2), ([3, 4, 5, 6], 3), ([0, 5], 128)):
        dest = _Array(np.zeros((len(rows) + 1, 2), dtype=np.int16))
        blocks: list[np.ndarray] = []
        _copy_indexed_frames(_Array(source), np.asarray(rows, dtype=np.int64), dest, 1,
                             batch_size=batch, on_source_block=lambda block: blocks.append(np.asarray(block)))
        assert np.array_equal(np.concatenate(blocks), source[rows])
        assert np.array_equal(dest.data[1:], source[rows])


# --- the check command ---------------------------------------------------------------


def test_the_check_command_reports_a_fresh_export_unchanged(merged, capsys) -> None:
    assert check.main(["--export", str(merged)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "2 sources: 2 unchanged"
    assert _statuses(merged) == ["unchanged", "unchanged"]


def test_an_edited_box_value_is_labels_changed_only(merged, positive) -> None:
    _open(positive, "r+")[f"{POSITIVE_RUN}/instances/bbox_norm_coords"][2, 1] = 0.5
    report = check.check_training_export_source_digests(merged)
    assert [source["status"] for source in report["sources"]] == ["labels_changed", "unchanged"]
    assert report["sources"][0]["images"]["changed"] is False
    assert report["exit_code"] == 1


def test_a_flipped_frame_decision_is_labels_changed(merged, reviewed) -> None:
    root = _open(reviewed, "a")
    clear_detect_frame_decision(root, source_refined_detect_run="reviewed", n_frames=4, frame_index=1)
    assert _statuses(merged) == ["unchanged", "labels_changed"]
    # Back to the exported decision: the same values, the same digest.
    set_detect_frame_negative(root, source_refined_detect_run="reviewed", n_frames=4, frame_index=1)
    assert _statuses(merged) == ["unchanged", "unchanged"]


@pytest.mark.parametrize("array", ["instance_key", "manual_edit_flags", "source_kind_codes", "refined_row_ids",
                                   "source_detect_row_index", "frame_indices"])
def test_an_edited_instance_array_is_labels_changed(merged, positive, array: str) -> None:
    node = _open(positive, "r+")[f"{POSITIVE_RUN}/instances/{array}"]
    value = node[3]
    node[3] = (not bool(value)) if node.dtype == np.dtype(bool) else (4 if array == "source_kind_codes" else value + 1)
    assert _statuses(merged) == ["labels_changed", "unchanged"]


def test_an_edited_pixel_of_an_exported_frame_is_images_changed_only(merged, positive) -> None:
    images = _open(positive, "r+")["raw_video/images_ds"]
    images[4, 3, 3] = 255 - int(images[4, 3, 3])
    report = check.check_training_export_source_digests(merged)
    assert [source["status"] for source in report["sources"]] == ["images_changed", "unchanged"]
    assert report["sources"][0]["labels"]["changed"] is False


@pytest.mark.parametrize("frame", [0, 3])
def test_an_edited_pixel_of_a_frame_that_was_not_exported_is_unchanged(merged, positive, frame: int) -> None:
    images = _open(positive, "r+")["raw_video/images_ds"]
    images[frame, 3, 3] = 255 - int(images[frame, 3, 3])
    assert _statuses(merged) == ["unchanged", "unchanged"]
    assert check.main(["--export", str(merged)]) == 0


# --- edit revisions -------------------------------------------------------------------


def test_the_edit_revision_is_the_int_the_run_carries_or_null(tmp_path: Path, positive, reviewed, datasets) -> None:
    # No detect writer sets a revision today; when one does, the reference reads it:
    # the group that holds the boxes first, then the run.
    _open(positive, "r+")[POSITIVE_RUN].attrs["edit_revision"] = 3
    _open(reviewed, "r+")[f"{REVIEWED_RUN}/instances"].attrs["edit_revision"] = 7
    _open(reviewed, "r+")[REVIEWED_RUN].attrs["edit_revision"] = 2
    _open(reviewed, "r+")["raw_video"].attrs["edit_revision"] = 1
    sources = _record(_export(tmp_path, datasets))["sources"]
    assert sources[0]["label_runs"] == [{"path": POSITIVE_RUN, "edit_revision": 3}]
    assert sources[0]["image_runs"] == [{"path": "raw_video", "edit_revision": None}]
    assert sources[1]["label_runs"] == [
        {"path": REVIEWED_RUN, "edit_revision": 7}, {"path": DECISION_RUN, "edit_revision": None}]
    assert sources[1]["image_runs"] == [{"path": "raw_video", "edit_revision": 1}]

    merged = tmp_path / "merged.zarr"
    runs = check.check_training_export_source_digests(merged)["sources"][1]["runs"]
    assert [(run["path"], run["edit_revision_recorded"], run["edit_revision_now"], run["edit_revision_changed"])
            for run in runs] == [(REVIEWED_RUN, 7, 7, False), (DECISION_RUN, None, None, False),
                                 ("raw_video", 1, 1, False)]
    _open(reviewed, "r+")[f"{REVIEWED_RUN}/instances"].attrs["edit_revision"] = 8
    report = check.check_training_export_source_digests(merged)
    assert report["exit_code"] == 0
    assert report["sources"][1]["runs"][0]["edit_revision_now"] == 8
    assert report["sources"][1]["runs"][0]["edit_revision_changed"] is True


def test_an_unparsed_edit_revision_does_not_fail_the_export(tmp_path: Path, positive) -> None:
    _open(positive, "r+")[POSITIVE_RUN].attrs["edit_revision"] = "draft-2"
    merged = _export(tmp_path, [_dataset("positive_only", positive, POSITIVE_RUN, 4)])
    validate_merged_training_zarr(merged, expected_input_format="gray", expected_total_samples=4)
    assert _record(merged)["sources"][0]["label_runs"] == [
        {"path": POSITIVE_RUN, "edit_revision": None, "edit_revision_unparsed": "'draft-2'"}]
    report = check.check_training_export_source_digests(merged)
    assert report["exit_code"] == 0
    assert report["sources"][0]["runs"][0]["edit_revision_changed"] is False


# --- frame-supervision variants, other label surfaces ----------------------------------


def test_a_review_contract_source_with_every_frame_positive_is_named(tmp_path: Path, positive) -> None:
    root = _open(positive, "a")
    root["raw_video"].create_array(
        "images_ds", data=np.arange(4 * 8 * 8, dtype=np.uint8).reshape(4, 8, 8), chunks=(2, 8, 8), overwrite=True)
    root[f"{POSITIVE_RUN}/instances"].create_array(
        "frame_indices", data=np.asarray([0, 1, 2, 3], dtype=np.int64), overwrite=True)
    root[POSITIVE_RUN].attrs[FRAME_REVIEW_CONTRACT_ATTR] = FRAME_REVIEW_CONTRACT_ID
    merged = _export(tmp_path, [_dataset("positive_only", positive, POSITIVE_RUN, 4)])
    source = _record(merged)["sources"][0]
    assert source["frame_supervision"] == "frame_review_contract_all_positive"
    assert "frame_decision_digest" not in source and len(source["label_runs"]) == 1
    assert _statuses(merged) == ["unchanged"]


def test_reason_confidence_and_detection_source_arrays_are_digested(tmp_path: Path, positive, reviewed) -> None:
    instances = _open(positive, "a")[f"{POSITIVE_RUN}/instances"]
    reason = instances.create_array("reason", shape=(4,), dtype=VariableLengthUTF8(), fill_value="", chunks=(4,))
    reason[:] = np.asarray(["clean", "manual_edit", "clean", "x"], dtype=object)
    instances.create_array("scores", data=np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float64))
    instances.create_array("detection_source", data=np.zeros((4,), dtype=np.int16))
    # float64 boxes: digested as stored, before the export's float32 conversion.
    instances.create_array("bbox_norm_coords", data=np.full((4, 4), 0.25, dtype=np.float64), overwrite=True)
    reviewed_instances = _open(reviewed, "a")[f"{REVIEWED_RUN}/instances"]
    write_reason_columns(reviewed_instances, np.asarray(["manual", "manual", "redrawn"], dtype=object), 3)
    reviewed_instances.create_array("confidence_scores", data=np.asarray([0.5, 0.25, 0.125], dtype=np.float32))

    merged = _export(tmp_path, [_dataset("positive_only", positive, POSITIVE_RUN, 4),
                                _dataset("reviewed", reviewed, REVIEWED_RUN, 3)])
    first, second = _record(merged)["sources"]
    by_path = {entry["path"]: entry for entry in first["labels"]["arrays"]}
    prefix = f"{POSITIVE_RUN}/instances"
    assert by_path[f"{prefix}/bbox_norm_coords"]["dtype"] == "<f8"
    # A variable-length string column has no fixed bytes: hashed in the reason_bytes encoding.
    assert by_path[f"{prefix}/reason"] == {
        "path": f"{prefix}/reason", "dtype": "|u1", "shape": [4, 64], "rows": "all",
        "read": "strings_utf8_null_terminated"}
    assert by_path[f"{prefix}/scores"]["dtype"] == "<f8"
    assert by_path[f"{prefix}/detection_source"]["dtype"] == "<i2"
    by_path = {entry["path"]: entry for entry in second["labels"]["arrays"]}
    assert by_path[f"{REVIEWED_RUN}/instances/reason_bytes"]["shape"] == [3, 64]
    assert by_path[f"{REVIEWED_RUN}/instances/reason_bytes"]["read"] == "stored"
    assert by_path[f"{REVIEWED_RUN}/instances/confidence_scores"]["dtype"] == "<f4"
    assert _statuses(merged) == ["unchanged", "unchanged"]

    _open(positive, "r+")[f"{prefix}/reason"][3] = "y"
    assert _statuses(merged) == ["labels_changed", "unchanged"]
    _open(reviewed, "r+")[f"{REVIEWED_RUN}/instances/confidence_scores"][0] = 0.75
    assert _statuses(merged) == ["labels_changed", "labels_changed"]


def test_gray_and_rgb_frames_are_both_digested_when_both_are_copied(tmp_path: Path, positive) -> None:
    _open(positive, "a")["raw_video"].create_array(
        "images_ds_rgb", data=np.arange(6 * 8 * 8 * 3, dtype=np.uint8).reshape(6, 8, 8, 3), chunks=(3, 8, 8, 3))
    merged = _export(tmp_path, [_dataset("positive_only", positive, POSITIVE_RUN, 4)], include_rgb=True)
    images = _record(merged)["sources"][0]["images"]
    assert images["arrays"] == [
        {"path": "raw_video/images_ds", "dtype": "|u1", "shape": [4, 8, 8], "rows": "selected", "read": "stored"},
        {"path": "raw_video/images_ds_rgb", "dtype": "|u1", "shape": [4, 8, 8, 3], "rows": "selected",
         "read": "stored"},
    ]
    assert images["byte_count"] == 4 * 64 + 4 * 64 * 3
    assert _statuses(merged) == ["unchanged"]
    rgb = _open(positive, "r+")["raw_video/images_ds_rgb"]
    rgb[0, 0, 0, 0] = 9  # frame 0 was not exported
    assert _statuses(merged) == ["unchanged"]
    rgb[5, 7, 7, 2] = 255 - int(rgb[5, 7, 7, 2])
    assert _statuses(merged) == ["images_changed"]


# --- nothing else in the export changed --------------------------------------------------

# The keys ``_export_merged`` wrote into ``training_export`` before the record
# was added (the dict literal at e6dc87db0). No existing test pins them all.
TRAINING_EXPORT_KEYS_BEFORE = {
    "schema_version", "task", "set_id", "set_name", "set_version", "source_type_requested",
    "source_type_resolved", "canonical_label_path", "merged_export_contract_version", "bbox_coordinate_space",
    "source_image_transform_kinds", "source_image_aspect_changed", "sample_axis",
    "zero_instance_frame_semantics", "total_supervised_frames", "total_instances", "positive_frame_count",
    "negative_frame_count", "source_frame_decisions", "interpolation_policy", "input_format", "include_rgb",
    "created_at_utc", "manifest_path", "manifest_sha256", "query_filter", "invocation", "source_dataset_ids",
    "source_zarr_paths", "required_pixel_contract_name", "pixel_contract_name",
    "pixel_contract_names_by_format", "decode_backend", "decode_backends_by_format", "split",
}


def _array_paths(group: zarr.Group, prefix: str = "") -> list[str]:
    paths: list[str] = []
    for name, node in sorted(group.members()):
        if hasattr(node, "dtype"):
            paths.append(f"{prefix}{name}")
        else:
            paths.extend(_array_paths(node, f"{prefix}{name}/"))
    return paths


def test_the_record_is_the_only_addition_to_the_export(tmp_path: Path, merged, positive, reviewed) -> None:
    out = _open(merged)
    export = dict(out.attrs["training_export"])
    assert set(export) - TRAINING_EXPORT_KEYS_BEFORE == {sd.SOURCE_RUN_DIGESTS_KEY}
    assert TRAINING_EXPORT_KEYS_BEFORE - set(export) == set()
    run = out["refined_detect_runs"].attrs["latest"]
    volatile = {"created_at_utc", sd.SOURCE_RUN_DIGESTS_KEY}
    assert {key: value for key, value in export.items() if key not in volatile} == {
        "schema_version": "2.0.0",
        "task": "detect",
        "set_id": "detect_digests_v001",
        "set_name": "digests",
        "set_version": 1,
        "source_type_requested": "refined",
        "source_type_resolved": "refined",
        "canonical_label_path": f"refined_detect_runs/{run}/instances",
        "merged_export_contract_version": 5,
        "bbox_coordinate_space": "stored_image_normalized_cxcywh",
        "source_image_transform_kinds": ["undeclared_same_aspect", "undeclared_same_aspect"],
        "source_image_aspect_changed": [False, False],
        "sample_axis": "frame",
        "zero_instance_frame_semantics": "explicit_reviewed_negative",
        "total_supervised_frames": 8,
        "total_instances": 7,
        "positive_frame_count": 6,
        "negative_frame_count": 2,
        "source_frame_decisions": [{
            "dataset_id": "reviewed", "path": DECISION_RUN,
            "digest": export[sd.SOURCE_RUN_DIGESTS_KEY]["sources"][1]["frame_decision_digest"]}],
        "interpolation_policy": "forbidden_for_merged_training_export",
        "input_format": "gray",
        "include_rgb": False,
        "manifest_path": str(tmp_path / "detect.manifest.json"),
        "manifest_sha256": hashlib.sha256(b"{}").hexdigest(),
        "query_filter": None,
        "invocation": {},
        "source_dataset_ids": ["positive_only", "reviewed"],
        "source_zarr_paths": [str(positive), str(reviewed)],
        "required_pixel_contract_name": None,
        "pixel_contract_name": "legacy_gray_uint8_v1",
        "pixel_contract_names_by_format": {"gray": ["legacy_gray_uint8_v1"]},
        "decode_backend": "mixed_decode_backends",
        "decode_backends_by_format": {"gray": ["legacy_import_gray", "test"]},
        "split": {"train_ratio": 0.5, "val_ratio": 0.5, "test_ratio": None, "seed": 42,
                  "strategy": "global_random"},
    }
    # The record is in the run provenance too, through its params.
    params = out[f"refined_detect_runs/{run}"].attrs["run_provenance"]["params"]
    assert params[sd.SOURCE_RUN_DIGESTS_KEY] == export[sd.SOURCE_RUN_DIGESTS_KEY]
    # No array was added and the contract versions did not move.
    instances = f"refined_detect_runs/{run}/instances"
    detections = f"refined_detect_runs/{run}/source_detections"
    assert _array_paths(out) == sorted([
        "detection_training_supervision/label_state_codes", "detection_training_supervision/reason_codes",
        "raw_video/images_ds",
        *(f"{instances}/{name}" for name in (
            "bbox_img_xyxy", "bbox_norm_coords", "class_ids", "frame_counts", "frame_indices", "frame_offsets",
            "instance_key", "manual_edit_flags", "reason_bytes", "refined_row_ids", "source_detect_row_index",
            "source_kind_codes")),
        *(f"{detections}/{name}" for name in (
            "bbox_img_xyxy", "bbox_norm_coords", "decision_codes", "frame_indices", "reason_bytes",
            "resolved_refined_row_id", "source_detect_row_index")),
        *(f"source_index/{name}" for name in (
            "source_dataset_id", "source_dataset_idx", "source_detect_row_index", "source_frame_idx",
            "source_frame_shape_hw", "source_image_aspect_changed", "source_image_transform_json",
            "source_image_transform_kind", "source_instance_dataset_idx", "source_refined_row_ids",
            "source_roi_idx", "source_zarr_path")),
        "splits/train_indices", "splits/val_indices",
    ])
    assert out["source_index"].attrs["mapping_version"] == 3
    validate_merged_training_zarr(merged, expected_input_format="gray", expected_total_samples=8)
    # What the existing lineage test asserts for these sources still holds.
    assert np.asarray(out["source_index/source_frame_idx"][:]).tolist() == [1, 2, 4, 5, 0, 1, 2, 3]
    assert np.asarray(out["source_index/source_roi_idx"][:]).tolist() == [0, 1, 2, 3, 0, 1, 2]
    assert np.asarray(out[f"{instances}/instance_key"][:]).tolist() == [1000, 1001, 1002, 1003, 2000, 2001, 2002]
    assert np.asarray(out["detection_training_supervision/label_state_codes"][:]).tolist() == [1, 1, 1, 1, 1, 2, 1, 2]
