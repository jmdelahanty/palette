"""``training_export.source_run_digests`` written by the merged detection export.

The merged export records, per source store, the runs it read, their edit
revisions, a digest of the label arrays it read and a digest of the frames it
copied (``fisheye.shared.training_export_source_digest``).
``fisheye.utils.check_training_export_source_digests`` re-reads the sources
from that record.
"""

from __future__ import annotations

import hashlib
import json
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
from tests.unit.fisheye import test_export_detect_training_zarr_letterbox as letterbox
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


def _dataset(name: str, store: Path, run: str, boxes: int, crop_run: str | None = None) -> DatasetManifest:
    return DatasetManifest(
        name=name, zarr_path=str(store), dataset_id=name, session_uuid=name, crop_run=crop_run,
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


def _positive_export(tmp_path: Path, positive: Path, **kwargs) -> Path:
    return _export(tmp_path, [_dataset("positive_only", positive, POSITIVE_RUN, 4)], **kwargs)


def _source_report(export: Path, index: int = 0) -> dict:
    return check.check_training_export_source_digests(export)["sources"][index]


def _exported_frames(export: Path) -> list[int]:
    return np.asarray(_open(export)["source_index/source_frame_idx"][:]).tolist()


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
    # What the export looked for in this source and did not find.
    assert first["labels"]["absent"] == [
        "detect_frame_decision_runs/refined_detect_001",
        "raw_video/images_ds_rgb",
        "raw_video/images_full",
        f"{instances}/class_ids",
        f"{instances}/confidence_scores",
        f"{instances}/detection_source",
        f"{instances}/reason",
        f"{instances}/reason_bytes",
        f"{instances}/scores",
        f"{instances}/source_refined_row_ids",
    ]
    assert first["images"]["absent"] == []
    # The attributes it read that decide the frame set and the box mapping.
    assert first["labels"]["attributes"] == [
        {"path": "", "name": "height", "present": True, "value": 8},
        {"path": "", "name": "width", "present": True, "value": 8},
        {"path": "raw_video", "name": "downsample_transform", "present": False, "value": None},
        {"path": "raw_video", "name": "original_resolution", "present": True, "value": [8, 8]},
        {"path": "raw_video/images_ds", "name": "source_to_stored_transform", "present": False, "value": None},
        {"path": POSITIVE_RUN, "name": "detect_frame_review_contract", "present": False, "value": None},
    ]
    # And the pixel attributes of the image format it copied (rgb is not copied here).
    image_attributes = {(item["path"], item["name"]): item for item in first["images"]["attributes"]}
    assert image_attributes[("raw_video", "pixel_contract_name")]["value"] == "legacy_gray_uint8_v1"
    assert image_attributes[("raw_video", "decode_backend")]["value"] == "legacy_import_gray"
    assert image_attributes[("raw_video", "fps")] == {
        "path": "raw_video", "name": "fps", "present": False, "value": None}
    assert {path for path, _name in image_attributes} == {"raw_video", "raw_video/images_ds"}
    assert {name for _path, name in image_attributes} == {
        "pixel_contract_name", "raw_pixel_contract_name", "source_pixel_contract_name", "decode_backend",
        "decode_backend_effective", "source_decode_backend", "source_pixels", "applied_range_semantics",
        "source_pixel_contract", "source_pixel_range", "fps"}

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
    # The lineage array the decision run is validated against is read, so it is digested.
    assert "raw_video/original_frame_indices" in paths
    assert DECISION_RUN not in second["labels"]["absent"]
    second_attributes = {(item["path"], item["name"]): item["value"] for item in second["labels"]["attributes"]}
    # Every source frame is exported for a decision-bound source: the frame count decides the set.
    assert second_attributes[("raw_video/images_ds", "@row_count")] == 4
    assert second_attributes[(DECISION_RUN, "n_frames")] == 4
    assert second_attributes[(DECISION_RUN, "source_refined_detect_run")] == "reviewed"
    assert {name for path, name in second_attributes if path == DECISION_RUN} == {
        "schema_id", "schema_version", "source_refined_detect_run", "n_frames", "decision_code_map",
        "reason_code_map", "selector_eligible", "lifecycle_state"}
    # The review-contract attribute decides nothing while a decision run is bound.
    assert (REVIEWED_RUN, "detect_frame_review_contract") not in second_attributes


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
    # A variable-length string column has no fixed bytes: hashed length-prefixed.
    encoded = sd.strings_as_bytes(np.asarray(["clean", "manual_edit", "clean", "x"], dtype=object))
    assert by_path[f"{prefix}/reason"] == {
        "path": f"{prefix}/reason", "dtype": "|u1", "shape": [int(encoded.size)], "rows": "all",
        "read": "strings_length_prefixed_utf8"}
    # The higher-priority column that was not there is recorded as absent.
    assert f"{prefix}/reason_bytes" in first["labels"]["absent"]
    assert f"{prefix}/confidence_scores" in first["labels"]["absent"]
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


# --- content that was absent at export, and attributes -----------------------------------
#
# The check re-reads the recorded arrays. A re-export can also change because
# something the exporter looked for and did not find is there now, or because
# an attribute it read has another value. Both are recorded and compared.


def test_frames_marked_negative_after_export_are_labels_changed(tmp_path: Path, positive) -> None:
    merged = _positive_export(tmp_path, positive)
    assert _exported_frames(merged) == [1, 2, 4, 5]
    assert _statuses(merged) == ["unchanged"]
    root = _open(positive, "a")
    for frame in (0, 3):  # creates detect_frame_decision_runs/refined_detect_001
        set_detect_frame_negative(root, source_refined_detect_run="refined_detect_001", n_frames=6, frame_index=frame)

    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [
        "detect_frame_decision_runs/refined_detect_001 is now present; it was absent at export"]
    # No recorded array changed: without the absent paths this would have read as unchanged.
    assert report["labels"]["array_differences"] == [] and report["labels"]["attribute_differences"] == []
    assert report["labels"]["sha256_now"] == report["labels"]["sha256_recorded"]
    assert report["images"]["changed"] is False
    assert check.main(["--export", str(merged)]) == 1
    # A re-export does read something else: every frame, two of them negative.
    again = _positive_export(tmp_path, positive, name="again.zarr")
    assert _exported_frames(again) == [0, 1, 2, 3, 4, 5]
    assert _record(again)["sources"][0]["frame_supervision"] == "frame_decision_run"
    assert _statuses(again) == ["unchanged"]


def test_class_ids_added_after_export_are_labels_changed(tmp_path: Path, positive) -> None:
    merged = _positive_export(tmp_path, positive)
    instances = _open(positive, "a")[f"{POSITIVE_RUN}/instances"]
    instances.create_array("class_ids", data=np.asarray([0, 1, 1, 0], dtype=np.int32))
    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [
        f"{POSITIVE_RUN}/instances/class_ids is now present; it was absent at export"]
    assert report["labels"]["array_differences"] == []
    again = _open(_positive_export(tmp_path, positive, name="again.zarr"))
    run = again["refined_detect_runs"].attrs["latest"]
    assert np.asarray(again[f"refined_detect_runs/{run}/instances/class_ids"][:]).tolist() == [0, 1, 1, 0]


def test_reason_bytes_added_beside_a_legacy_reason_column_is_labels_changed(tmp_path: Path, positive) -> None:
    instances = _open(positive, "a")[f"{POSITIVE_RUN}/instances"]
    reason = instances.create_array("reason", shape=(4,), dtype=VariableLengthUTF8(), fill_value="", chunks=(4,))
    reason[:] = np.asarray(["clean"] * 4, dtype=object)
    merged = _positive_export(tmp_path, positive)
    assert _statuses(merged) == ["unchanged"]
    # reason_bytes takes priority over reason in read_reason_labels. (The canonical
    # writer, write_reason_columns, would also delete ``reason``; here both stay.)
    instances.create_array(
        "reason_bytes", data=np.frombuffer(b"manual".ljust(64, b"\0") * 4, dtype=np.uint8).reshape(4, 64))
    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [
        f"{POSITIVE_RUN}/instances/reason_bytes is now present; it was absent at export"]
    assert report["labels"]["array_differences"] == []  # the legacy column itself is untouched


def test_a_changed_original_resolution_is_labels_changed(tmp_path: Path, positive, capsys) -> None:
    merged = _positive_export(tmp_path, positive)
    _open(positive, "a")["raw_video"].attrs["original_resolution"] = [16, 8]
    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["attribute_differences"] == ["raw_video original_resolution was [8, 8], is [16, 8]"]
    assert report["labels"]["array_differences"] == [] and report["labels"]["absent_now_present"] == []
    assert check.main(["--export", str(merged)]) == 1
    assert "raw_video original_resolution was [8, 8], is [16, 8]" in capsys.readouterr().out
    # --json keeps the three kinds apart.
    assert check.main(["--export", str(merged), "--json"]) == 1
    labels = json.loads(capsys.readouterr().out)["sources"][0]["labels"]
    assert labels["attribute_differences"] == ["raw_video original_resolution was [8, 8], is [16, 8]"]
    assert labels["array_differences"] == [] and labels["absent_now_present"] == []
    assert labels["differences"] == labels["attribute_differences"]


def test_a_removed_attribute_is_labels_changed(tmp_path: Path, positive) -> None:
    merged = _positive_export(tmp_path, positive)
    raw = _open(positive, "a")["raw_video"]
    attrs = {key: value for key, value in dict(raw.attrs).items() if key != "original_resolution"}
    raw.attrs.clear()
    raw.attrs.update(attrs)
    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["attribute_differences"] == ["raw_video original_resolution was [8, 8], is absent"]


@pytest.mark.parametrize("node,name,value,words", [
    ("raw_video", "downsample_transform", {"mode": "direct_resize"},
     'raw_video downsample_transform was absent, is {"mode": "direct_resize"}'),
    (POSITIVE_RUN, FRAME_REVIEW_CONTRACT_ATTR, FRAME_REVIEW_CONTRACT_ID,
     f'{POSITIVE_RUN} detect_frame_review_contract was absent, is "{FRAME_REVIEW_CONTRACT_ID}"'),
    ("raw_video/images_ds", "source_to_stored_transform", {"mode": "letterbox"},
     'raw_video/images_ds source_to_stored_transform was absent, is {"mode": "letterbox"}'),
])
def test_an_attribute_that_was_not_there_and_now_is_is_labels_changed(
    tmp_path: Path, positive, node: str, name: str, value, words: str
) -> None:
    merged = _positive_export(tmp_path, positive)
    recorded = {(item["path"], item["name"]): item for item in _record(merged)["sources"][0]["labels"]["attributes"]}
    assert recorded[(node, name)] == {"path": node, "name": name, "present": False, "value": None}
    _open(positive, "a")[node].attrs[name] = value
    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["attribute_differences"] == [words]


def test_root_size_attributes_are_compared(tmp_path: Path, positive) -> None:
    merged = _positive_export(tmp_path, positive)
    _open(positive, "a").attrs["height"] = 16
    assert _source_report(merged)["labels"]["attribute_differences"] == ["(store root) height was 8, is 16"]


def test_what_was_absent_and_still_is_and_what_was_never_looked_for_stay_unchanged(tmp_path: Path, positive) -> None:
    merged = _positive_export(tmp_path, positive)
    assert len(_record(merged)["sources"][0]["labels"]["absent"]) == 10
    assert _statuses(merged) == ["unchanged"]
    root = _open(positive, "a")
    # Not covered, by design: an array and an attribute the exporter never looks at.
    root[f"{POSITIVE_RUN}/instances"].create_array("annotator_notes", data=np.zeros((4,), dtype=np.uint8))
    root[POSITIVE_RUN].attrs["curation_updated_at_utc"] = "2026-12-24T00:00:00+00:00"
    root.create_group("crop_runs")
    assert _statuses(merged) == ["unchanged"]


def test_a_changed_pixel_attribute_is_images_changed_only(tmp_path: Path, positive) -> None:
    merged = _positive_export(tmp_path, positive)
    _open(positive, "a")["raw_video"].attrs["pixel_contract_name"] = "another_contract_v1"
    report = _source_report(merged)
    assert report["status"] == "images_changed"
    assert report["images"]["attribute_differences"] == [
        'raw_video pixel_contract_name was "legacy_gray_uint8_v1", is "another_contract_v1"']
    assert report["images"]["sha256_now"] == report["images"]["sha256_recorded"]
    assert report["labels"]["changed"] is False
    # A higher-priority name on the image array was read and absent; it is compared too.
    _open(positive, "a")["raw_video"].attrs["pixel_contract_name"] = "legacy_gray_uint8_v1"
    assert _statuses(merged) == ["unchanged"]
    _open(positive, "a")["raw_video/images_ds"].attrs["raw_pixel_contract_name"] = "another_contract_v1"
    assert _source_report(merged)["images"]["attribute_differences"] == [
        'raw_video/images_ds raw_pixel_contract_name was absent, is "another_contract_v1"']


def test_more_instances_are_labels_changed(tmp_path: Path, positive) -> None:
    merged = _positive_export(tmp_path, positive)
    instances = _open(positive, "a")[f"{POSITIVE_RUN}/instances"]
    for name, row in (("bbox_norm_coords", np.zeros((1, 4), dtype=np.float32)), ("frame_indices", [5]),
                      ("source_kind_codes", [1]), ("manual_edit_flags", [False]), ("refined_row_ids", [104]),
                      ("source_detect_row_index", [204]), ("instance_key", [1004])):
        stored = np.asarray(instances[name][:])
        instances.create_array(name, data=np.concatenate([stored, np.asarray(row, dtype=stored.dtype)]),
                               overwrite=True)
    report = _source_report(merged)
    assert report["status"] == "labels_changed" and report["labels"]["sha256_now"] is None
    assert report["labels"]["array_differences"][0] == (
        f"{POSITIVE_RUN}/instances/bbox_norm_coords: was <f4 [4, 4], is <f4 [5, 4]")
    assert len(report["labels"]["array_differences"]) == 7


def test_rgb_images_that_appear_after_a_gray_export_are_labels_changed(tmp_path: Path, positive) -> None:
    # They can carry a transform that would move the boxes, so the export looks for them.
    merged = _positive_export(tmp_path, positive)
    _open(positive, "a")["raw_video"].create_array(
        "images_ds_rgb", data=np.zeros((6, 8, 8, 3), dtype=np.uint8), chunks=(3, 8, 8, 3))
    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [
        "raw_video/images_ds_rgb is now present; it was absent at export"]
    assert report["images"]["changed"] is False


def test_a_frame_indices_array_at_a_higher_priority_path_is_labels_changed(tmp_path: Path, positive) -> None:
    # With a crop run in the manifest, crop_runs/<crop>/frame_indices is looked for first.
    dataset = _dataset("positive_only", positive, POSITIVE_RUN, 4, crop_run="crop_001")
    merged = _export(tmp_path, [dataset])
    absent = _record(merged)["sources"][0]["labels"]["absent"]
    assert "crop_runs/crop_001/frame_indices" in absent and "crop_runs/crop_001/detection_source" in absent
    assert _statuses(merged) == ["unchanged"]
    crop = _open(positive, "a").create_group("crop_runs").create_group("crop_001")
    assert _statuses(merged) == ["unchanged"]  # the group alone is not what was looked for
    crop.create_array("frame_indices", data=np.asarray([0, 1, 2, 3], dtype=np.int64))
    report = _source_report(merged)
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [
        "crop_runs/crop_001/frame_indices is now present; it was absent at export"]
    assert _exported_frames(_export(tmp_path, [dataset], name="again.zarr")) == [0, 1, 2, 3]


def test_appended_frames_matter_only_where_every_frame_is_exported(tmp_path: Path, positive, reviewed) -> None:
    merged = _export(tmp_path, [_dataset("positive_only", positive, POSITIVE_RUN, 4),
                                _dataset("reviewed", reviewed, REVIEWED_RUN, 3)])
    for store in (positive, reviewed):
        raw = _open(store, "a")["raw_video"]
        frames = np.asarray(raw["images_ds"][:])
        raw.create_array("images_ds", data=np.concatenate([frames, frames[:1]]), chunks=(2, 8, 8), overwrite=True)
    first, second = check.check_training_export_source_digests(merged)["sources"]
    # Positive-only: a frame without a box is not exported, so nothing a re-export reads changed.
    assert first["status"] == "unchanged"
    # Decision-bound: every frame is exported, so the frame count is part of the labels.
    assert second["status"] == "labels_changed"
    assert second["labels"]["attribute_differences"] == ["raw_video/images_ds @row_count was 4, is 5"]
    assert second["images"]["changed"] is False


def test_a_source_whose_boxes_are_moved_records_the_box_space_and_the_transform(tmp_path: Path) -> None:
    transform = letterbox.sampled_training_downsample_transform(
        source_hw=(16, 32), target_hw=(8, 8), method="area", preserve_aspect=True)
    source = tmp_path / "v1_pad.zarr"
    letterbox._write_source(
        source, images=np.zeros((1, 8, 8), dtype=np.uint8),
        boxes=np.asarray([[0.5, 0.5, 0.25, 0.5]], dtype=np.float32), key_base=100,
        raw_transform=transform, images_ds_transform=transform, box_space=("source_image", 32, 16),
        images_full_shape=(1, 16, 32),
    )
    merged = letterbox._export(tmp_path, [letterbox._dataset(source, "v1_pad", (8, 8))])
    labels = _record(merged)["sources"][0]["labels"]
    attributes = {(item["path"], item["name"]): item["value"] for item in labels["attributes"]}
    instances = "refined_detect_runs/reviewed/instances"
    # Read only when boxes are moved; an identity source does not record them (see the first test).
    assert attributes[(instances, "bbox_norm_reference_space")] == "source_image"
    assert attributes[(instances, "bbox_norm_reference_width")] == 32
    assert attributes[(instances, "bbox_norm_reference_height")] == 16
    assert attributes[("raw_video", "downsample_transform")] == transform
    assert attributes[("raw_video/images_ds", "source_to_stored_transform")] == transform
    assert attributes[("raw_video/images_full", "@row_shape")] == [16, 32]
    assert "raw_video/images_full" not in labels["absent"]
    assert _statuses(merged) == ["unchanged"]

    root = _open(source, "a")
    root[instances].attrs["bbox_norm_reference_width"] = 64
    assert _source_report(merged)["labels"]["attribute_differences"] == [
        f"{instances} bbox_norm_reference_width was 32, is 64"]
    root[instances].attrs["bbox_norm_reference_width"] = 32
    root["raw_video"].create_array("images_full", shape=(1, 32, 32), dtype=np.uint8, chunks=(1, 32, 32),
                                   overwrite=True)
    assert _source_report(merged)["labels"]["attribute_differences"] == [
        "raw_video/images_full @row_shape was [16, 32], is [32, 32]"]


def test_rechunking_a_source_leaves_the_check_unchanged(tmp_path: Path, positive, reviewed, capsys) -> None:
    merged = _export(tmp_path, [_dataset("positive_only", positive, POSITIVE_RUN, 4),
                                _dataset("reviewed", reviewed, REVIEWED_RUN, 3)])
    for store, run in ((positive, POSITIVE_RUN), (reviewed, REVIEWED_RUN)):
        root = _open(store, "a")
        for path, chunks in ((f"{run}/instances/bbox_norm_coords", (1, 4)), (f"{run}/instances/frame_indices", (1,)),
                             ("raw_video/images_ds", (1, 4, 4))):
            node = root[path]
            before = tuple(node.chunks)
            parent, _, name = path.rpartition("/")
            root[parent].create_array(name, data=np.asarray(node[:]), chunks=chunks, overwrite=True)
            assert tuple(root[path].chunks) == chunks != before
    assert check.main(["--export", str(merged)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "2 sources: 2 unchanged"


def _write_tiny_source(path: Path, index: int) -> None:
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update({"width": 8, "height": 8})
    raw = root.create_group("raw_video")
    raw.attrs.update({"original_resolution": [8, 8], "pixel_contract_name": "tiny_gray_uint8_v1"})
    raw.create_array("images_ds", data=np.full((2, 8, 8), index % 251, dtype=np.uint8))
    instances = root.create_group("refined_detect_runs").create_group("r").create_group("instances")
    instances.create_array("bbox_norm_coords", data=np.full((2, 4), 0.25, dtype=np.float32))
    instances.create_array("frame_indices", data=np.asarray([0, 1], dtype=np.int64))
    instances.create_array("instance_key", data=np.asarray([2 * index, 2 * index + 1], dtype=np.uint64))


def test_many_sources_keep_the_record_small_and_the_check_exact(tmp_path: Path) -> None:
    count = 150
    stores = [tmp_path / "sources" / f"s{index:03d}.zarr" for index in range(count)]
    for index, store in enumerate(stores):
        _write_tiny_source(store, index)
    merged = _export(
        tmp_path, [_dataset(f"s{index:03d}", store, "refined_detect_runs/r", 2) for index, store in enumerate(stores)],
        copy_batch_size=128,
    )
    record = _record(merged)
    assert [source["source_index"] for source in record["sources"]] == list(range(count))
    # 4,165 bytes of JSON per source for this layout on 2026-12-24 (most of it
    # the attributes read); the bound is a guard against growth, not a budget.
    per_source = len(json.dumps(record)) / count
    assert 3000 < per_source < 6000, per_source
    report = check.check_training_export_source_digests(merged)
    assert report["exit_code"] == 0 and report["counts"] == {"unchanged": count}

    _open(stores[77], "r+")["refined_detect_runs/r/instances/bbox_norm_coords"][1, 0] = 0.5
    _open(stores[3], "r+")["raw_video/images_ds"][0, 0, 0] = 200
    _open(stores[149], "a")["refined_detect_runs/r/instances"].create_array(
        "class_ids", data=np.asarray([0, 1], dtype=np.int32))
    report = check.check_training_export_source_digests(merged)
    changed = {source["source_index"]: source["status"] for source in report["sources"]
               if source["status"] != "unchanged"}
    assert changed == {3: "images_changed", 77: "labels_changed", 149: "labels_changed"}
    assert report["counts"] == {"images_changed": 1, "labels_changed": 2, "unchanged": count - 3}
    assert report["exit_code"] == 1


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
