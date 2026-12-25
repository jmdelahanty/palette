"""``training_export.source_run_digests`` written by the merged keypoint export.

The merged export records, per source store, the runs it read, their edit
revisions, a digest of the label values it read and a digest of the crops it
copied (``fisheye.shared.training_export_source_digest``).
``fisheye.utils.check_training_export_source_digests`` re-reads the sources
from that record. These tests cover the ``legacy_crop_keypoints`` source kind;
the materialized kinds are covered beside their fixtures in
``tests/integration/fisheye/test_materialized_pose_source_run_digests.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared import training_export_source_digest as sd
from fisheye.utils import check_training_export_source_digests as check
from fisheye.utils import export_keypoint_source_digests as ksd
from fisheye.utils import export_keypoint_training_zarr as mod
from tests.unit.fisheye.test_export_keypoint_training_zarr import (
    FIVE_POINT_SKELETON,
    THREE_POINT_SKELETON,
    _manifest_for_single_source,
    _manifest_for_sources,
    _write_source_pose_zarr,
)

CROP = "crop_runs/crop_pose_001"
RAW = "keypoints_runs/kp_pose_001"
REFINED = "refined_keypoints_runs/refined_kp_pose_v2_001"
EXTERNAL = "refined_keypoints_runs/refined_ext_001"
SELECTED_ROWS = {"export_array": "source_index/source_roi_idx",
                 "source_member_array": "source_index/source_dataset_idx"}
# The keys of training_export at 9a48b7938 (before the record), for a legacy-kind export.
KEYS_BEFORE = {
    "created_at_utc", "input_format", "invocation", "keypoint_dtype", "keypoint_labels",
    "keypoint_supervision_counts", "kpt_shape", "lineage_policy", "manifest_path", "manifest_sha256",
    "pose_schema", "query_filter", "roi_transform", "row_gate", "schema_version", "set_id", "set_name",
    "set_version", "skeleton", "skeleton_id", "skeleton_signature", "source_annotation_zarr_paths",
    "source_dataset_ids", "source_skeleton_signatures", "source_type_requested", "source_type_resolved",
    "source_type_resolved_counts", "source_zarr_paths", "split", "storage", "task",
}


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _distinct_values(path: Path, seed: int) -> None:
    """Give every row of the fixture's constant arrays its own values, so a wrong row shows."""

    rng = np.random.default_rng(seed)
    root = _open(path, "r+")
    paths = [f"{CROP}/roi_images", f"{CROP}/bbox_norm_coords", f"{RAW}/keypoints_roi"]
    if "refined_keypoints_runs" in root:
        paths += [f"refined_keypoints_runs/{run}/keypoints_roi" for run in root["refined_keypoints_runs"].group_keys()]
    for name in paths:
        array = root[name]
        if array.dtype == np.uint8:
            array[:] = rng.integers(0, 255, size=array.shape, dtype=np.uint8)
        else:
            array[:] = rng.uniform(1.0, 9.0, size=array.shape).astype(array.dtype)


def _export(tmp_path: Path, manifest: dict, *, name: str = "merged.zarr", **overrides) -> Path:
    manifest.setdefault("set_id", "pose_digests_v001")
    manifest_path = tmp_path / f"{name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / name
    arguments = dict(
        manifest_payload=manifest, manifest_path=manifest_path, out_zarr=out, merged_dataset_id=None,
        overwrite=True, train_ratio=0.5, val_ratio=0.5, test_ratio=0.0, seed=42, copy_batch_size=2,
        row_gate_policy="raw_success", invocation={},
    )
    arguments.update(overrides)
    mod._export_merged(**arguments)
    return out


V3 = dict(use_storage_contract_v2=True, split_unit="leakage_group", keypoint_dtype_policy="float32_checked",
          train_ratio=1.0, val_ratio=0.0)


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    """Raw labels: 4 crop rows, ``detection_success`` true on rows 0, 1, 3."""

    path = tmp_path / "raw.zarr"
    _write_source_pose_zarr(path, skeleton_id="pose_skel_shared")
    _distinct_values(path, 1)
    return path


@pytest.fixture
def refined(tmp_path: Path) -> Path:
    """A refined run bound to the raw run: the row gate switches the labels to it."""

    path = tmp_path / "refined.zarr"
    _write_source_pose_zarr(
        path, skeleton_id="pose_skel_traditional_v1", kpt_shape=(3, 3), keypoint_count=3,
        refined_run_name="refined_kp_pose_v2_001", refined_skeleton_id="pose_skel_traditional_v2",
        refined_runtime_kpt_shape=(5, 2), refined_keypoint_count=5, refined_pose_schema_name="traditional_v2",
    )
    _distinct_values(path, 2)
    return path


def _refined_manifest(path: Path, **dataset) -> dict:
    manifest = _manifest_for_single_source(path)
    manifest["pose_schema"] = {"skeleton_id": "pose_skel_traditional_v2", "kpt_shape": [5, 3],
                               "skeleton": FIVE_POINT_SKELETON}
    manifest["datasets"][0].update(dataset)
    return manifest


@pytest.fixture
def separate(tmp_path: Path) -> tuple[Path, Path]:
    """Crops in one store; the refined labels in a separate annotation store (usable rows 0, 2, 3)."""

    source = tmp_path / "ext_source.zarr"
    _write_source_pose_zarr(source, skeleton_id="pose_skel_shared")
    _distinct_values(source, 3)
    annotation = tmp_path / "ext_annotation.zarr"
    run = _open(annotation, "w").create_group("refined_keypoints_runs").create_group("refined_ext_001")
    run.attrs.update({
        "source_keypoints_run": "kp_pose_001", "skeleton_id": "pose_skel_shared", "kpt_shape": [3, 2],
        "pose_schema": {"name": "pose_skel_shared_schema", "skeleton_id": "pose_skel_shared",
                        "kpt_shape": [3, 2], "edges": THREE_POINT_SKELETON},
        "keypoint_skeleton": THREE_POINT_SKELETON, "keypoint_labels": ["kpt_0", "kpt_1", "kpt_2"],
    })
    rng = np.random.default_rng(4)
    run.create_array("keypoints_roi", data=rng.uniform(1, 9, size=(4, 3, 2)).astype(np.float32), chunks=(4, 3, 2))
    run.create_array("usable_keypoints", data=np.array([True, False, True, True]), chunks=(4,))
    return source, annotation


def _separate_manifest(source: Path, annotation: Path) -> dict:
    manifest = _manifest_for_single_source(source)
    manifest["datasets"][0].update(refined_keypoint_run="refined_ext_001", annotation_zarr_path=str(annotation))
    return manifest


def _record(export: Path) -> dict:
    return _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]


def _report(export: Path) -> dict:
    return check.check_training_export_source_digests(export)


def _statuses(export: Path) -> list[str]:
    return [source["status"] for source in _report(export)["sources"]]


def _paths(part: dict) -> list[str]:
    return [entry["path"] for entry in part["arrays"]]


def _exported_rows(export: Path, source_index: int) -> np.ndarray:
    root = _open(export)
    rows = np.asarray(root["source_index/source_roi_idx"][:])
    return rows[np.asarray(root["source_index/source_dataset_idx"][:]) == source_index]


def _digest_from_sources(export: Path, source: dict, part: str) -> str:
    """The part's digest, rebuilt here from the source stores and the export's own row arrays."""

    rows = _exported_rows(export, source["source_index"])
    hasher = sd.SourceRowsHasher(part)
    for entry in source[part]["arrays"]:
        store = source["annotation_store_path"] if entry.get("store") == "annotation" else source["store_path"]
        values = np.asarray(_open(Path(store))[entry["path"]][:])
        hasher.add(entry["path"], values[rows] if entry["rows"] == "selected" else values,
                   rows=entry["rows"], store=entry.get("store"))
    return hasher.result()["sha256"]


# --- the record -------------------------------------------------------------------


def test_raw_labels_record_one_valid_entry(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    record = _record(export)
    assert sd.validate_source_run_digests(record) == record
    assert record["export_tool"] == "fisheye.utils.export_keypoint_training_zarr"
    assert record["taken"] == "at_export"
    (source,) = record["sources"]
    assert (source["source_index"], source["dataset_id"], source["store_path"]) == (0, "dataset_single", str(raw))
    assert "annotation_store_path" not in source
    # The run of the keypoint array first, then the other runs a label array came from.
    assert source["label_runs"] == [{"path": RAW, "edit_revision": None}, {"path": CROP, "edit_revision": None}]
    assert source["image_runs"] == [{"path": CROP, "edit_revision": None}]
    assert source["source_kind"] == "legacy_crop_keypoints"
    assert source["row_gate_policy"] == "raw_success"
    assert source["mask_derivation_status"] == "not_applicable"
    assert source["mask_derivation_checked_run"] == RAW
    # The keypoint array first, the rest in path order; per-row arrays at the 3 exported
    # rows, the array that decides the rows and the frame lookup table whole.
    assert source["labels"]["arrays"] == [
        {"path": f"{RAW}/keypoints_roi", "dtype": "<f4", "shape": [3, 3, 2], "rows": "selected", "read": "stored"},
        {"path": f"{CROP}/bbox_norm_coords", "dtype": "<f4", "shape": [3, 4], "rows": "selected", "read": "stored"},
        {"path": f"{CROP}/source_detect_row_index", "dtype": "<i4", "shape": [3], "rows": "selected",
         "read": "stored"},
        {"path": f"{CROP}/source_refined_row_ids", "dtype": "<i8", "shape": [3], "rows": "selected",
         "read": "stored"},
        {"path": f"{RAW}/detection_success", "dtype": "|b1", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{RAW}/frame_indices", "dtype": "<i8", "shape": [3], "rows": "selected", "read": "stored"},
        {"path": "raw_video/original_frame_indices", "dtype": "<i8", "shape": [4], "rows": "all", "read": "stored"},
    ]
    assert source["labels"]["selected_rows"] == SELECTED_ROWS
    assert source["images"]["arrays"] == [
        {"path": f"{CROP}/roi_images", "dtype": "|u1", "shape": [3, 16, 16], "rows": "selected", "read": "stored"},
    ]
    assert source["images"]["selected_rows"] == SELECTED_ROWS


def test_two_sources_are_recorded_in_source_order(tmp_path: Path, raw: Path) -> None:
    second = tmp_path / "raw_b.zarr"
    _write_source_pose_zarr(second, skeleton_id="pose_skel_shared", roi_hw=(12, 12))
    _distinct_values(second, 9)
    export = _export(tmp_path, _manifest_for_sources(raw, second), roi_transform_mode="pad_to_shape",
                     target_roi_hw=(20, 20), split_unit="source_dataset")
    first, other = _record(export)["sources"]
    assert [first["source_index"], other["source_index"]] == [0, 1]
    assert [first["dataset_id"], other["dataset_id"]] == ["dataset_a", "dataset_b"]
    assert [first["store_path"], other["store_path"]] == [str(raw), str(second)]
    # The crops are hashed as read, before the padding to 20 x 20.
    assert first["images"]["arrays"][0]["shape"] == [3, 16, 16]
    assert other["images"]["arrays"][0]["shape"] == [3, 12, 12]
    assert _statuses(export) == ["unchanged", "unchanged"]
    for source in (first, other):
        for part in sd.PARTS:
            assert _digest_from_sources(export, source, part) == source[part]["sha256"]


def test_the_refined_switch_records_the_refined_run_as_the_label_run(tmp_path: Path, refined: Path) -> None:
    export = _export(tmp_path, _refined_manifest(refined, refined_keypoint_run="refined_kp_pose_v2_001"),
                     row_gate_policy="auto")
    (source,) = _record(export)["sources"]
    assert source["row_gate_policy"] == "refined_usable"
    assert source["label_runs"] == [{"path": REFINED, "edit_revision": None}, {"path": CROP, "edit_revision": None}]
    # Neither the raw run's keypoints nor its success array were exported or decided the rows.
    assert not [path for path in _paths(source["labels"]) if path.startswith(RAW)]
    assert _paths(source["labels"])[0] == f"{REFINED}/keypoints_roi"
    assert {"path": f"{REFINED}/usable_keypoints", "dtype": "|b1", "shape": [4], "rows": "all",
            "read": "stored"} in source["labels"]["arrays"]
    # The mask check ran on the run resolved before the switch; the record says which.
    assert source["mask_derivation_checked_run"] == RAW
    assert _statuses(export) == ["unchanged"]


def test_the_box_only_policy_records_the_reason_column_it_read(tmp_path: Path) -> None:
    path = tmp_path / "box_only.zarr"
    _write_source_pose_zarr(path, skeleton_id="pose_skel_shared", refined_skeleton_id="pose_skel_shared",
                            refined_reasons=["", "", "fish_present_no_keypoints", ""])
    export = _export(tmp_path, _manifest_for_single_source(path), row_gate_policy="raw_success_plus_box_only")
    (source,) = _record(export)["sources"]
    reasons = "refined_keypoints_runs/refined_kp_pose_001"
    assert source["row_gate_policy"] == "raw_success_plus_box_only"
    assert [run["path"] for run in source["label_runs"]] == [RAW, CROP, reasons]
    assert {"path": f"{reasons}/reason_bytes", "dtype": "|u1", "shape": [4, 64], "rows": "all",
            "read": "stored"} in source["labels"]["arrays"]
    assert {"path": f"{RAW}/detection_success", "dtype": "|b1", "shape": [4], "rows": "all",
            "read": "stored"} in source["labels"]["arrays"]
    assert _exported_rows(export, 0).tolist() == [0, 1, 2, 3]
    assert _statuses(export) == ["unchanged"]
    # Untagging the row removes it from a re-export: the reason column decided the rows.
    from fisheye.shared.detect_reason_codec import write_reason_columns

    write_reason_columns(_open(path, "r+")[reasons], np.asarray(["", "", "", ""], dtype=object),
                         chunk_size=4, overwrite=True)
    assert _statuses(export) == ["labels_changed"]


def test_a_separate_annotation_store_is_named_on_the_record(tmp_path: Path, separate) -> None:
    source_store, annotation_store = separate
    export = _export(tmp_path, _separate_manifest(source_store, annotation_store), row_gate_policy="refined_usable")
    record = _record(export)
    assert sd.validate_source_run_digests(record) == record
    (source,) = record["sources"]
    assert source["store_path"] == str(source_store)
    assert source["annotation_store_path"] == str(annotation_store)
    assert source["label_runs"] == [
        {"path": EXTERNAL, "edit_revision": None, "store": "annotation"},
        {"path": CROP, "edit_revision": None},
    ]
    in_annotation = [entry["path"] for entry in source["labels"]["arrays"] if entry.get("store") == "annotation"]
    assert in_annotation == [f"{EXTERNAL}/keypoints_roi", f"{EXTERNAL}/usable_keypoints"]
    assert all("store" not in entry for entry in source["images"]["arrays"])
    assert _exported_rows(export, 0).tolist() == [0, 2, 3]
    for part in sd.PARTS:
        assert _digest_from_sources(export, source, part) == source[part]["sha256"]
    report = _report(export)
    assert (report["status"], report["exit_code"]) == ("unchanged", 0)
    assert report["sources"][0]["annotation_store_path"] == str(annotation_store)
    assert [(run["path"], run.get("store")) for run in report["sources"][0]["runs"]] == [
        (EXTERNAL, "annotation"), (CROP, None), (CROP, None),
    ]


# --- the export arrays name the rows hashed ------------------------------------------


@pytest.mark.parametrize("layout", ["mapping_version_2", "mapping_version_3"])
@pytest.mark.parametrize("case", ["raw", "refined", "separate"])
def test_the_export_arrays_give_back_the_rows_hashed_in_the_order_hashed(
    tmp_path: Path, raw: Path, refined: Path, separate, case: str, layout: str,
) -> None:
    storage = V3 if layout == "mapping_version_3" else {}
    if case == "raw":
        export = _export(tmp_path, _manifest_for_single_source(raw), **storage)
        expected = [0, 1, 3]
    elif case == "refined":
        export = _export(tmp_path, _refined_manifest(refined, refined_keypoint_run="refined_kp_pose_v2_001"),
                         row_gate_policy="auto", **storage)
        expected = [0, 1, 3]
    else:
        export = _export(tmp_path, _separate_manifest(*separate), row_gate_policy="refined_usable", **storage)
        expected = [0, 2, 3]
    assert _open(export)["source_index"].attrs["mapping_version"] == (3 if storage else 2)
    (source,) = _record(export)["sources"]
    assert source["labels"]["selected_rows"] == source["images"]["selected_rows"] == SELECTED_ROWS
    # export[source_roi_idx][export[source_dataset_idx] == 0] are the crop rows read ...
    assert _exported_rows(export, 0).tolist() == expected
    # ... and hashing the source arrays at exactly those rows, in that order, gives the recorded digests.
    for part in sd.PARTS:
        assert _digest_from_sources(export, source, part) == source[part]["sha256"]
    # The rows are in the order exported: the export's crops are the source crops at those rows.
    merged = _open(export)
    run = merged["crop_runs"].attrs["latest"]
    crops = np.asarray(_open(Path(source["store_path"]))[f"{CROP}/roi_images"][:])
    assert np.array_equal(np.asarray(merged[f"crop_runs/{run}/roi_images"][:]), crops[expected])
    assert _statuses(export) == ["unchanged"]


def test_a_reversed_row_order_would_not_give_the_recorded_digest(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    crops = np.asarray(_open(raw)[f"{CROP}/roi_images"][:])
    hasher = sd.SourceRowsHasher("images")
    hasher.add(f"{CROP}/roi_images", crops[[3, 1, 0]], rows="selected")
    assert hasher.result()["sha256"] != source["images"]["sha256"]


def test_copy_block_size_does_not_change_the_digests(tmp_path: Path, raw: Path) -> None:
    records = [_record(_export(tmp_path, _manifest_for_single_source(raw), name=f"batch_{size}.zarr",
                               copy_batch_size=size))["sources"] for size in (1, 2, 128)]
    assert records[0] == records[1] == records[2]


@pytest.mark.parametrize("padded", [False, True])
def test_the_copy_hands_out_each_source_block_before_padding(padded: bool) -> None:
    source = np.arange(5 * 2 * 2, dtype=np.uint8).reshape(5, 2, 2)
    rows = np.array([4, 0, 2], dtype=np.int64)
    blocks: list[np.ndarray] = []
    if padded:
        dest = np.zeros((3, 4, 4), dtype=np.uint8)
        mod._copy_rows_indexed_with_padding(source, dest, 0, rows, pad_before=(1, 1), pad_after=(1, 1),
                                            batch_size=2, on_source_block=blocks.append)
        assert np.array_equal(dest[:, 1:3, 1:3], source[rows])
    else:
        dest = np.zeros((3, 2, 2), dtype=np.uint8)
        mod._copy_rows_indexed(source, dest, 0, rows, batch_size=2, on_source_block=blocks.append)
        assert np.array_equal(dest, source[rows])
    assert [block.shape for block in blocks] == [(2, 2, 2), (1, 2, 2)]
    assert np.array_equal(np.concatenate(blocks), source[rows])


# --- the check command ----------------------------------------------------------------


def test_the_check_command_reports_a_fresh_export_unchanged(tmp_path: Path, raw: Path, capsys) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    assert check.main(["--export", str(export)]) == check.EXIT_UNCHANGED
    assert capsys.readouterr().out.splitlines()[-1] == "1 source: 1 unchanged"


def test_an_edited_keypoint_of_an_exported_row_is_labels_changed_only(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    array = _open(raw, "r+")[f"{RAW}/keypoints_roi"]
    array[3, 1, 0] = float(array[3, 1, 0]) + 1.0
    report = _report(export)
    assert [source["status"] for source in report["sources"]] == ["labels_changed"]
    assert report["sources"][0]["images"]["changed"] is False
    assert report["exit_code"] == check.EXIT_CHANGED


def test_an_edited_keypoint_of_a_row_that_was_not_exported_is_unchanged(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    array = _open(raw, "r+")[f"{RAW}/keypoints_roi"]
    array[2, 1, 0] = float(array[2, 1, 0]) + 1.0  # row 2 failed the gate and still does
    assert _statuses(export) == ["unchanged"]


@pytest.mark.parametrize("row", [1, 2])
def test_a_flipped_success_flag_is_labels_changed(tmp_path: Path, raw: Path, row: int) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    array = _open(raw, "r+")[f"{RAW}/detection_success"]
    array[row] = not bool(array[row])  # an exported row dropped, or a dropped row admitted
    report = _report(export)
    assert [source["status"] for source in report["sources"]] == ["labels_changed"]
    assert report["sources"][0]["images"]["changed"] is False


def test_an_edited_pixel_of_an_exported_crop_is_images_changed_only(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    array = _open(raw, "r+")[f"{CROP}/roi_images"]
    array[1, 0, 0] = (int(array[1, 0, 0]) + 1) % 256
    report = _report(export)
    assert [source["status"] for source in report["sources"]] == ["images_changed"]
    assert report["sources"][0]["labels"]["changed"] is False


def test_an_edited_pixel_of_a_crop_that_was_not_exported_is_unchanged(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    array = _open(raw, "r+")[f"{CROP}/roi_images"]
    array[2, 0, 0] = (int(array[2, 0, 0]) + 1) % 256
    assert _statuses(export) == ["unchanged"]


@pytest.mark.parametrize("array", ["bbox_norm_coords", "source_refined_row_ids", "source_detect_row_index"])
def test_an_edited_box_or_row_identity_value_of_an_exported_row_is_labels_changed(
    tmp_path: Path, raw: Path, array: str,
) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    target = _open(raw, "r+")[f"{CROP}/{array}"]
    before = np.asarray(target[0]).copy()
    target[0] = before + 1
    assert _statuses(export) == ["labels_changed"]
    target[0] = before
    target[2] = np.asarray(target[2]) + 1  # row 2 was not exported
    assert _statuses(export) == ["unchanged"]


def test_an_edit_in_the_refined_run_is_detected_and_one_in_the_raw_run_is_not(
    tmp_path: Path, refined: Path,
) -> None:
    export = _export(tmp_path, _refined_manifest(refined, refined_keypoint_run="refined_kp_pose_v2_001"),
                     row_gate_policy="auto")
    root = _open(refined, "r+")
    # The raw run supplied nothing that was exported.
    root[f"{RAW}/keypoints_roi"][0, 0, 0] = 99.0
    root[f"{RAW}/detection_success"][0] = False
    assert _statuses(export) == ["unchanged"]
    root[f"{REFINED}/keypoints_roi"][0, 0, 0] = 99.0
    assert _statuses(export) == ["labels_changed"]


def test_a_flipped_usable_flag_in_the_refined_run_is_labels_changed(tmp_path: Path, refined: Path) -> None:
    export = _export(tmp_path, _refined_manifest(refined, refined_keypoint_run="refined_kp_pose_v2_001"),
                     row_gate_policy="auto")
    _open(refined, "r+")[f"{REFINED}/usable_keypoints"][2] = True
    assert _statuses(export) == ["labels_changed"]


def test_an_edit_in_the_annotation_store_is_detected_there(tmp_path: Path, separate, capsys) -> None:
    source_store, annotation_store = separate
    export = _export(tmp_path, _separate_manifest(source_store, annotation_store), row_gate_policy="refined_usable")
    # The source store's own raw labels were not exported.
    _open(source_store, "r+")[f"{RAW}/keypoints_roi"][0, 0, 0] = 99.0
    assert _statuses(export) == ["unchanged"]
    array = _open(annotation_store, "r+")[f"{EXTERNAL}/keypoints_roi"]
    array[1, 0, 0] = 99.0  # row 1 is not usable: not exported
    assert _statuses(export) == ["unchanged"]
    array[2, 0, 0] = 99.0
    report = _report(export)
    assert [source["status"] for source in report["sources"]] == ["labels_changed"]
    assert report["sources"][0]["images"]["changed"] is False
    capsys.readouterr()
    assert check.main(["--export", str(export)]) == check.EXIT_CHANGED
    line = capsys.readouterr().out.splitlines()[0]
    assert f"annotation store {annotation_store}" in line and str(source_store) in line


def test_a_missing_annotation_store_or_array_names_the_annotation_store(tmp_path: Path, separate) -> None:
    source_store, annotation_store = separate
    export = _export(tmp_path, _separate_manifest(source_store, annotation_store), row_gate_policy="refined_usable")
    del _open(annotation_store, "r+")[EXTERNAL]["usable_keypoints"]
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed"
    assert source["labels"]["differences"] == [f"{EXTERNAL}/usable_keypoints (annotation store): array is absent"]
    del _open(annotation_store, "r+")["refined_keypoints_runs"]["refined_ext_001"]
    source = _report(export)["sources"][0]
    assert source["status"] == "source_run_missing"
    assert source["detail"] == [f"{EXTERNAL} is absent from the annotation store"]
    annotation_store.rename(tmp_path / "moved.zarr")
    source = _report(export)["sources"][0]
    assert source["status"] == "source_store_missing"
    assert source["detail"] == [f"annotation store: {annotation_store} does not exist"]


# --- edit revisions ---------------------------------------------------------------------


def test_the_edit_revision_is_the_int_the_run_carries_or_null(tmp_path: Path, refined: Path) -> None:
    root = _open(refined, "r+")
    root[REFINED].attrs["edit_revision"] = 7
    root[CROP].attrs["edit_revision"] = 2
    export = _export(tmp_path, _refined_manifest(refined, refined_keypoint_run="refined_kp_pose_v2_001"),
                     row_gate_policy="auto")
    (source,) = _record(export)["sources"]
    assert source["label_runs"] == [{"path": REFINED, "edit_revision": 7}, {"path": CROP, "edit_revision": 2}]
    assert source["image_runs"] == [{"path": CROP, "edit_revision": 2}]
    # A later revision with the same values is reported and is not a change.
    _open(refined, "r+")[REFINED].attrs["edit_revision"] = 8
    report = _report(export)
    assert (report["status"], report["exit_code"]) == ("unchanged", 0)
    label_run = report["sources"][0]["runs"][0]
    assert (label_run["edit_revision_recorded"], label_run["edit_revision_now"]) == (7, 8)
    assert label_run["edit_revision_changed"] is True


def test_an_unparsed_edit_revision_does_not_fail_the_export(tmp_path: Path, raw: Path) -> None:
    _open(raw, "r+")[RAW].attrs["edit_revision"] = "seven"
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    assert source["label_runs"][0] == {"path": RAW, "edit_revision": None, "edit_revision_unparsed": "'seven'"}
    assert source["label_runs"][1] == {"path": CROP, "edit_revision": None}
    report = _report(export)
    assert (report["status"], report["exit_code"]) == ("unchanged", 0)
    assert report["sources"][0]["runs"][0]["edit_revision_changed"] is False


def test_an_edit_revision_in_the_annotation_store_is_read_there(tmp_path: Path, separate) -> None:
    source_store, annotation_store = separate
    _open(annotation_store, "r+")[EXTERNAL].attrs["edit_revision"] = 5
    export = _export(tmp_path, _separate_manifest(source_store, annotation_store), row_gate_policy="refined_usable")
    (source,) = _record(export)["sources"]
    assert source["label_runs"][0] == {"path": EXTERNAL, "edit_revision": 5, "store": "annotation"}
    _open(annotation_store, "r+")[EXTERNAL].attrs["edit_revision"] = 6
    label_run = _report(export)["sources"][0]["runs"][0]
    assert (label_run["store"], label_run["edit_revision_recorded"], label_run["edit_revision_now"]) == (
        "annotation", 5, 6)


# --- nothing else changes ---------------------------------------------------------------


def test_the_record_is_the_only_key_added_to_training_export(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    training_export = dict(_open(export).attrs["training_export"])
    assert set(training_export) == KEYS_BEFORE | {sd.SOURCE_RUN_DIGESTS_KEY}
    assert training_export["schema_version"] == "2.0.0"
    mod.validate_merged_keypoint_training_zarr(export)


def test_the_immutable_publication_carries_the_record(tmp_path: Path, raw: Path) -> None:
    second = tmp_path / "raw_b.zarr"
    _write_source_pose_zarr(second, skeleton_id="pose_skel_shared", roi_hw=(12, 12))
    manifest = _manifest_for_sources(raw, second)
    manifest["set_id"] = "immutable_digests"
    manifest_path = tmp_path / "immutable_digests.manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    scratch = tmp_path / "bounded_scratch"
    scratch.mkdir()
    target = tmp_path / "published" / "immutable_digests.zarr"
    mod._publish_immutable_merged(
        scratch_root=scratch, manifest_payload=manifest, manifest_path=manifest_path, out_zarr=target,
        merged_dataset_id="immutable_digests", train_ratio=0.5, val_ratio=0.5, test_ratio=0.0, seed=42,
        copy_batch_size=2, row_gate_policy="raw_success", invocation={}, roi_transform_mode="pad_to_shape",
        target_roi_hw=(20, 20), split_unit="leakage_group",
    )
    direct = _open(target)
    consolidated = zarr.open_group(str(target), mode="r", use_consolidated=True)
    record = direct.attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]
    assert consolidated.attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY] == record
    assert sd.validate_source_run_digests(record) == record
    assert set(direct.attrs["training_export"]) == KEYS_BEFORE | {sd.SOURCE_RUN_DIGESTS_KEY}
    assert direct["source_index"].attrs["mapping_version"] == 3
    assert [source["store_path"] for source in record["sources"]] == [str(raw), str(second)]
    for source in record["sources"]:
        for part in sd.PARTS:
            assert _digest_from_sources(target, source, part) == source[part]["sha256"]
    assert _statuses(target) == ["unchanged", "unchanged"]


# --- what was looked for and absent, the attributes read, the runs listed ----------------
#
# Each case below is something that can be added to or changed in a source without changing
# any array the export read, and that a re-export would read differently. The real exporter
# records it and the real check reports it.


def _part(export: Path, part: str = "labels", source_index: int = 0) -> dict:
    return _report(export)["sources"][source_index][part]


def _attribute(source: dict, part: str, path: str, name: str) -> dict | None:
    for entry in source[part]["attributes"]:
        if (entry["path"], entry["name"]) == (path, name):
            return entry
    return None


def _refined_run(path: Path, name: str, *, created: str, usable: bool, bound_to: str = "kp_pose_001",
                 keypoint_count: int = 5) -> None:
    run = _open(path, "r+")["refined_keypoints_runs"].create_group(name)
    run.attrs.update({"source_keypoints_run": bound_to, "created_utc": created})
    run.create_array("keypoints_roi", data=np.zeros((4, keypoint_count, 2), dtype=np.float32))
    if usable:
        run.create_array("usable_keypoints", data=np.array([True, True, True, True]))


def test_the_record_lists_what_was_absent_and_the_attributes_read(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw), row_gate_policy="auto")
    (source,) = _record(export)["sources"]
    assert source["labels"]["absent"] == [
        f"{CROP}/detection_source",
        "keypoints_refined_runs",
        # Looked for, to learn which points a person marked not visible.
        f"{RAW}/keypoint_origin",
        f"{RAW}/source_acquisition_frame_index",
        f"{RAW}/source_detect_row_index",
        f"{RAW}/source_refined_row_ids",
        "refined_keypoints_runs",
    ]
    assert source["images"]["absent"] == []
    names = [(entry["path"], entry["name"], entry["present"]) for entry in source["labels"]["attributes"]]
    assert names == [
        (CROP, "detection_source_type", True),
        (RAW, "keypoint_labels", True),
        (RAW, "keypoint_skeleton", True),
        (RAW, "kpt_shape", True),
        (RAW, "pose_model_schema_binding", False),
        (RAW, "pose_schema", True),
        # The mask-derivation check ran on this run and read its schema.
        (RAW, "schema_id", False),
        (RAW, "skeleton_id", True),
        (RAW, "source_bindings", False),
    ]
    assert _attribute(source, "labels", RAW, "keypoint_labels")["value"] == ["kpt_0", "kpt_1", "kpt_2"]
    assert [(entry["path"], entry["name"], entry["present"]) for entry in source["images"]["attributes"]] == [
        (CROP, "roi_pixel_contract", True),
        (CROP, "roi_pixel_contract_name", False),
        (CROP, "roi_pixel_provider", False),
        (CROP, "source_pixels", False),
        (CROP, "training_crop_materialization_binding", False),
        (CROP, "training_materialization_provider", False),
    ]
    # The manifest names the keypoint run and the crop run, so neither attribute was read.
    assert _attribute(source, "labels", "keypoints_runs", "latest") is None
    assert _attribute(source, "labels", RAW, "source_crop_run") is None
    assert _statuses(export) == ["unchanged"]


def test_a_newer_bound_refined_run_added_later_is_labels_changed(tmp_path: Path, refined: Path) -> None:
    # No refined run is named: the gate lists the refined runs and takes the newest bound one.
    export = _export(tmp_path, _refined_manifest(refined), row_gate_policy="auto")
    (source,) = _record(export)["sources"]
    assert _attribute(source, "labels", "refined_keypoints_runs", "@members") == {
        "path": "refined_keypoints_runs", "name": "@members", "present": True,
        "value": ["refined_kp_pose_v2_001"],
    }
    assert _attribute(source, "labels", REFINED, "source_keypoints_run")["value"] == "kp_pose_001"
    assert _attribute(source, "labels", REFINED, "created_utc")["value"] == "2026-02-27T00:00:00+00:00"
    assert _attribute(source, "labels", REFINED, "timestamp_utc")["present"] is False
    assert _statuses(export) == ["unchanged"]

    _refined_run(refined, "refined_newer", created="2026-12-01T00:00:00+00:00", usable=True)
    labels = _part(export)
    assert labels["changed"] is True and labels["array_differences"] == []
    assert labels["attribute_differences"] == [
        'refined_keypoints_runs @members was ["refined_kp_pose_v2_001"], '
        'is ["refined_kp_pose_v2_001", "refined_newer"]'
    ]
    assert _statuses(export) == ["labels_changed"]


def test_an_unrelated_refined_run_added_later_is_reported_too(tmp_path: Path, refined: Path) -> None:
    # The check errs towards changed: it does not know which runs the gate would bind.
    export = _export(tmp_path, _refined_manifest(refined), row_gate_policy="auto")
    _refined_run(refined, "refined_of_another_run", created="2026-12-01T00:00:00+00:00", usable=True,
                 bound_to="kp_pose_other")
    assert _statuses(export) == ["labels_changed"]
    assert _open(export).attrs["training_export"]["row_gate"]["applied_policy"] == "refined_usable"


def test_a_named_refined_run_or_the_raw_success_policy_lists_no_refined_runs(tmp_path: Path, refined: Path) -> None:
    named = _export(tmp_path, _refined_manifest(refined, refined_keypoint_run="refined_kp_pose_v2_001"),
                    row_gate_policy="auto", name="named.zarr")
    raw_policy = _export(tmp_path, _manifest_for_single_source(refined), row_gate_policy="raw_success",
                         name="raw_policy.zarr")
    for export in (named, raw_policy):
        (source,) = _record(export)["sources"]
        assert _attribute(source, "labels", "refined_keypoints_runs", "@members") is None
    (source,) = _record(raw_policy)["sources"]
    assert not [entry for entry in source["labels"]["attributes"] if entry["path"] == REFINED]
    # A refined run added later is not a candidate of either re-export.
    _refined_run(refined, "refined_newer", created="2026-12-01T00:00:00+00:00", usable=True)
    assert _statuses(named) == ["unchanged"]
    assert _statuses(raw_policy) == ["unchanged"]


def test_a_passed_over_candidate_that_gains_usable_keypoints_is_labels_changed(tmp_path: Path, refined: Path) -> None:
    newer = "refined_keypoints_runs/refined_newer"
    _refined_run(refined, "refined_newer", created="2026-12-01T00:00:00+00:00", usable=False)
    export = _export(tmp_path, _refined_manifest(refined), row_gate_policy="auto")
    (source,) = _record(export)["sources"]
    # The newest bound run has no usable_keypoints, so the older one was taken.
    assert source["label_runs"][0]["path"] == REFINED
    assert f"{newer}/usable_keypoints" in source["labels"]["absent"]
    assert _attribute(source, "labels", "refined_keypoints_runs", "@members")["value"] == [
        "refined_kp_pose_v2_001", "refined_newer"]
    assert _statuses(export) == ["unchanged"]
    _open(refined, "r+")[newer].create_array("usable_keypoints", data=np.array([True, True, True, True]))
    labels = _part(export)
    assert labels["absent_now_present"] == [f"{newer}/usable_keypoints is now present; it was absent at export"]
    assert labels["attribute_differences"] == [] and labels["array_differences"] == []
    assert _statuses(export) == ["labels_changed"]


def test_a_refined_run_that_is_rebound_or_restamped_is_labels_changed(tmp_path: Path, refined: Path) -> None:
    export = _export(tmp_path, _refined_manifest(refined), row_gate_policy="auto")
    run = _open(refined, "r+")[REFINED]
    run.attrs["created_utc"] = "2026-03-01T00:00:00+00:00"
    assert _part(export)["attribute_differences"] == [
        f'{REFINED} created_utc was "2026-02-27T00:00:00+00:00", is "2026-03-01T00:00:00+00:00"'
    ]
    run.attrs["created_utc"] = "2026-02-27T00:00:00+00:00"
    assert _statuses(export) == ["unchanged"]
    run.attrs["source_keypoints_run"] = "kp_pose_other"
    assert _statuses(export) == ["labels_changed"]


def test_a_keypoint_run_that_appears_where_the_manifest_annotation_was_used_is_labels_changed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest_named.zarr"
    _write_source_pose_zarr(path, skeleton_id="pose_skel_shared", refined_skeleton_id="pose_skel_shared")
    run = "refined_keypoints_runs/refined_kp_pose_001"
    manifest = _manifest_for_single_source(path)
    manifest["datasets"][0].update(
        keypoint_run="kp_not_there", annotation_source_parent="refined_keypoints_runs",
        refined_keypoint_run="refined_kp_pose_001", keypoints_array_path=f"{run}/keypoints_roi",
        detection_success_path=f"{run}/usable_keypoints",
    )
    export = _export(tmp_path, manifest)
    (source,) = _record(export)["sources"]
    assert source["label_runs"][0]["path"] == run
    assert "keypoints_runs/kp_not_there" in source["labels"]["absent"]
    assert source["mask_derivation_checked_run"] == run
    assert _statuses(export) == ["unchanged"]
    _open(path, "r+")["keypoints_runs"].create_group("kp_not_there")
    assert _part(export)["absent_now_present"] == [
        "keypoints_runs/kp_not_there is now present; it was absent at export"]
    assert _statuses(export) == ["labels_changed"]


def test_detection_success_appearing_beside_pose_success_is_labels_changed(tmp_path: Path) -> None:
    path = tmp_path / "strict.zarr"
    _write_source_pose_zarr(path, skeleton_id="pose_skel_shared", strict_v2_names=True)
    export = _export(tmp_path, _manifest_for_single_source(path))
    (source,) = _record(export)["sources"]
    assert f"{RAW}/pose_success" in _paths(source["labels"])
    assert f"{RAW}/detection_success" in source["labels"]["absent"]
    assert _statuses(export) == ["unchanged"]
    _open(path, "r+")[RAW].create_array("detection_success", data=np.array([True, True, True, True]))
    assert _part(export)["absent_now_present"] == [
        f"{RAW}/detection_success is now present; it was absent at export"]
    assert _statuses(export) == ["labels_changed"]


def test_a_chosen_refined_run_that_gains_keypoints_is_labels_changed(tmp_path: Path) -> None:
    path = tmp_path / "usable_only.zarr"
    _write_source_pose_zarr(path, skeleton_id="pose_skel_shared", refined_skeleton_id="pose_skel_shared")
    run = "refined_keypoints_runs/refined_kp_pose_001"
    del _open(path, "r+")[run]["keypoints_roi"]
    manifest = _manifest_for_single_source(path)
    manifest["datasets"][0]["refined_keypoint_run"] = "refined_kp_pose_001"
    export = _export(tmp_path, manifest, row_gate_policy="auto")
    (source,) = _record(export)["sources"]
    # The refined run decides the rows; the raw run supplies the keypoints while it has none.
    assert source["row_gate_policy"] == "refined_usable"
    assert _paths(source["labels"])[0] == f"{RAW}/keypoints_roi"
    assert f"{run}/usable_keypoints" in _paths(source["labels"])
    assert [reference["path"] for reference in source["label_runs"]] == [RAW, CROP, run]
    assert f"{run}/keypoints_roi" in source["labels"]["absent"]
    assert _statuses(export) == ["unchanged"]
    _open(path, "r+")[run].create_array("keypoints_roi", data=np.zeros((4, 3, 2), dtype=np.float32))
    assert _part(export)["absent_now_present"] == [f"{run}/keypoints_roi is now present; it was absent at export"]
    assert _statuses(export) == ["labels_changed"]


@pytest.mark.parametrize("array", ["frame_indices", "source_acquisition_frame_index"])
def test_a_frame_index_array_that_appears_is_labels_changed(tmp_path: Path, raw: Path, array: str) -> None:
    run = _open(raw, "r+")[RAW]
    del run["frame_indices"]
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    assert {f"{RAW}/frame_indices", f"{RAW}/source_acquisition_frame_index"} <= set(source["labels"]["absent"])
    assert _statuses(export) == ["unchanged"]
    run.create_array(array, data=np.array([3, 2, 1, 0], dtype=np.int64))
    assert _part(export)["absent_now_present"] == [f"{RAW}/{array} is now present; it was absent at export"]
    assert _statuses(export) == ["labels_changed"]


def test_a_detection_source_array_that_appears_is_labels_changed(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    _open(raw, "r+")[CROP].create_array("detection_source", data=np.zeros(4, dtype=np.int8))
    assert _part(export)["absent_now_present"] == [
        f"{CROP}/detection_source is now present; it was absent at export"]


def test_a_refined_parent_group_that_appears_is_labels_changed_under_a_policy_that_consults_it(
    tmp_path: Path, raw: Path,
) -> None:
    consulted = _export(tmp_path, _manifest_for_single_source(raw), row_gate_policy="auto", name="auto.zarr")
    not_consulted = _export(tmp_path, _manifest_for_single_source(raw), name="raw_success.zarr")
    _open(raw, "r+").create_group("refined_keypoints_runs")
    assert _part(consulted)["absent_now_present"] == [
        "refined_keypoints_runs is now present; it was absent at export"]
    assert _statuses(not_consulted) == ["unchanged"]


def test_the_frame_lookup_table_that_appears_is_labels_changed(tmp_path: Path, raw: Path) -> None:
    import shutil

    shutil.rmtree(raw / "raw_video" / "original_frame_indices")
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    assert "raw_video/original_frame_indices" in source["labels"]["absent"]
    assert _statuses(export) == ["unchanged"]
    _open(raw, "r+")["raw_video"].create_array("original_frame_indices", data=np.arange(100, 104, dtype=np.int64))
    assert _part(export)["absent_now_present"] == [
        "raw_video/original_frame_indices is now present; it was absent at export"]


def test_a_row_identity_array_that_appears_in_the_label_run_is_labels_changed(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    _open(raw, "r+")[RAW].create_array("source_detect_row_index", data=np.arange(4, dtype=np.int32))
    assert _part(export)["absent_now_present"] == [
        f"{RAW}/source_detect_row_index is now present; it was absent at export"]


def test_the_crop_run_type_is_compared_when_the_manifest_gives_none(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    _open(raw, "r+")[CROP].attrs["detection_source_type"] = "manual"
    assert _part(export)["attribute_differences"] == [
        f'{CROP} detection_source_type was "refined", is "manual"']
    stated = _manifest_for_single_source(raw)
    stated["datasets"][0]["source_type_resolved"] = "manual"
    (source,) = _record(_export(tmp_path, stated, name="stated.zarr"))["sources"]
    assert _attribute(source, "labels", CROP, "detection_source_type") is None


def test_a_changed_label_name_attribute_is_labels_changed(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    _open(raw, "r+")[RAW].attrs["keypoint_labels"] = ["snout", "kpt_1", "kpt_2"]
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["array_differences"] == []
    assert report["labels"]["attribute_differences"] == [
        f'{RAW} keypoint_labels was ["kpt_0", "kpt_1", "kpt_2"], is ["snout", "kpt_1", "kpt_2"]'
    ]
    assert report["images"]["changed"] is False


def test_a_changed_crop_pixel_contract_attribute_is_images_changed(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    crop = _open(raw, "r+")[CROP]
    crop.attrs["roi_pixel_contract_name"] = "reviewed_gray_uint8_v2"
    report = _report(export)["sources"][0]
    assert report["status"] == "images_changed"
    assert report["images"]["array_differences"] == []
    assert report["images"]["attribute_differences"] == [
        f'{CROP} roi_pixel_contract_name was absent, is "reviewed_gray_uint8_v2"']
    assert report["labels"]["changed"] is False


def test_the_keypoint_run_picked_by_latest_is_recorded_as_an_attribute(tmp_path: Path, raw: Path) -> None:
    manifest = _manifest_for_single_source(raw)
    del manifest["datasets"][0]["keypoint_run"]
    del manifest["datasets"][0]["source_crop_run"]
    export = _export(tmp_path, manifest)
    (source,) = _record(export)["sources"]
    assert _attribute(source, "labels", "keypoints_runs", "latest")["value"] == "kp_pose_001"
    assert _attribute(source, "labels", RAW, "source_crop_run")["value"] == "crop_pose_001"
    _open(raw, "r+")["keypoints_runs"].attrs["latest"] = "kp_pose_002"
    assert _part(export)["attribute_differences"] == [
        'keypoints_runs latest was "kp_pose_001", is "kp_pose_002"']


def test_absent_paths_and_attributes_in_the_annotation_store_are_checked_there(tmp_path: Path, separate) -> None:
    source_store, annotation_store = separate
    export = _export(tmp_path, _separate_manifest(source_store, annotation_store), row_gate_policy="refined_usable")
    record = _record(export)
    assert sd.validate_source_run_digests(record) == record
    (source,) = record["sources"]
    assert source["labels"]["absent"] == [
        f"{CROP}/detection_source",
        {"path": f"{EXTERNAL}/frame_indices", "store": "annotation"},
        {"path": f"{EXTERNAL}/keypoint_origin", "store": "annotation"},
        {"path": f"{EXTERNAL}/source_acquisition_frame_index", "store": "annotation"},
        {"path": f"{EXTERNAL}/source_detect_row_index", "store": "annotation"},
        {"path": f"{EXTERNAL}/source_refined_row_ids", "store": "annotation"},
    ]
    assert _attribute(source, "labels", EXTERNAL, "keypoint_labels") == {
        "path": EXTERNAL, "name": "keypoint_labels", "present": True, "value": ["kpt_0", "kpt_1", "kpt_2"],
        "store": "annotation"}
    assert "store" not in _attribute(source, "labels", CROP, "detection_source_type")
    assert _statuses(export) == ["unchanged"]

    # The same paths in the source store are not what was looked at.
    stray = _open(source_store, "r+").create_group("refined_keypoints_runs").create_group("refined_ext_001")
    stray.attrs["keypoint_labels"] = ["other"]
    stray.create_array("frame_indices", data=np.arange(4, dtype=np.int64))
    assert _statuses(export) == ["unchanged"]

    run = _open(annotation_store, "r+")[EXTERNAL]
    run.create_array("frame_indices", data=np.arange(4, dtype=np.int64))
    assert _part(export)["absent_now_present"] == [
        f"{EXTERNAL}/frame_indices (annotation store) is now present; it was absent at export"]
    del run["frame_indices"]
    assert _statuses(export) == ["unchanged"]
    run.attrs["keypoint_labels"] = ["snout", "kpt_1", "kpt_2"]
    assert _part(export)["attribute_differences"] == [
        f'{EXTERNAL} (annotation store) keypoint_labels was ["kpt_0", "kpt_1", "kpt_2"], '
        'is ["snout", "kpt_1", "kpt_2"]'
    ]
    assert _statuses(export) == ["labels_changed"]


# --- edge cases of what is hashed ----------------------------------------------------------


def test_a_box_array_gathered_through_the_detect_row_map_is_hashed_whole(tmp_path: Path, raw: Path) -> None:
    crop = _open(raw, "r+")[CROP]
    boxes = np.random.default_rng(5).uniform(0.1, 0.9, size=(6, 4)).astype(np.float32)
    crop.create_array("bbox_norm_coords", data=boxes, overwrite=True)
    crop["source_detect_row_index"][:] = np.asarray([5, 4, 3, 2], dtype=np.int32)
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    # Its rows are detect rows, not crop rows, so source_roi_idx cannot name them.
    assert {"path": f"{CROP}/bbox_norm_coords", "dtype": "<f4", "shape": [6, 4], "rows": "all",
            "read": "stored"} in source["labels"]["arrays"]
    merged = _open(export)
    run = merged["crop_runs"].attrs["latest"]
    assert np.array_equal(np.asarray(merged[f"crop_runs/{run}/crop_bbox_norm_coords"][:]), boxes[[5, 4, 2]])
    assert _statuses(export) == ["unchanged"]
    crop["bbox_norm_coords"][0, 0] = 0.95  # a box no exported crop row maps to
    assert _statuses(export) == ["labels_changed"]


def test_a_row_identity_array_set_aside_for_its_length_is_still_digested(tmp_path: Path, raw: Path) -> None:
    # The label run holds source_refined_row_ids of the wrong length: the crop run's is used.
    _open(raw, "r+")[RAW].create_array("source_refined_row_ids", data=np.array([5, 6], dtype=np.int64))
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    assert {"path": f"{RAW}/source_refined_row_ids", "dtype": "<i8", "shape": [2], "rows": "all",
            "read": "stored"} in source["labels"]["arrays"]
    assert {"path": f"{CROP}/source_refined_row_ids", "dtype": "<i8", "shape": [3], "rows": "selected",
            "read": "stored"} in source["labels"]["arrays"]
    assert f"{RAW}/source_refined_row_ids" not in source["labels"]["absent"]
    assert np.asarray(_open(export)["source_index/source_refined_row_ids"][:]).tolist() == [1000, 1001, 1003]
    assert _statuses(export) == ["unchanged"]
    # Given the right length it would be used by a re-export in place of the crop run's.
    _open(raw, "r+")[RAW].create_array(
        "source_refined_row_ids", data=np.array([5, 6, 7, 8], dtype=np.int64), overwrite=True)
    assert _part(export)["array_differences"] == [f"{RAW}/source_refined_row_ids: was <i8 [2], is <i8 [4]"]
    assert _statuses(export) == ["labels_changed"]


def test_the_crop_run_row_identity_is_not_recorded_when_the_label_run_supplies_it(tmp_path: Path, raw: Path) -> None:
    run = _open(raw, "r+")[RAW]
    run.create_array("source_refined_row_ids", data=np.array([5, 6, 7, 8], dtype=np.int64))
    run.create_array("source_detect_row_index", data=np.array([1, 2, 3, 4], dtype=np.int32))
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    paths = _paths(source["labels"])
    assert f"{RAW}/source_refined_row_ids" in paths and f"{RAW}/source_detect_row_index" in paths
    assert f"{CROP}/source_refined_row_ids" not in paths and f"{CROP}/source_detect_row_index" not in paths
    # What the crop run holds for them decides nothing.
    _open(raw, "r+")[CROP]["source_refined_row_ids"][0] = 77
    assert _statuses(export) == ["unchanged"]


def test_row_identity_reads_are_noted_as_stored_for_what_decided_the_result(tmp_path: Path) -> None:
    from fisheye.shared.frame_flags import load_row_identity_arrays, resolve_row_identity_arrays

    root = _open(tmp_path / "identity.zarr", "w")
    primary, fallback = root.create_group("primary"), root.create_group("fallback")
    primary.create_array("source_refined_row_ids", data=np.asarray([7, 8, 9], dtype=np.int32))
    primary.create_array("source_detect_row_index", data=np.asarray([1, 2], dtype=np.int32))  # wrong length
    fallback.create_array("source_refined_row_ids", data=np.asarray([0, 0, 0], dtype=np.int64))
    fallback.create_array("source_detect_row_index", data=np.asarray([4, 5, 6], dtype=np.int16))

    plain = resolve_row_identity_arrays(primary, fallback, total_rois=3)
    log = sd.SourceReadLog()
    logged = resolve_row_identity_arrays(
        primary, fallback, total_rois=3,
        reads=log.view(prefix="labels_run"), fallback_reads=log.view(prefix="crop_run"))
    for before, after in zip(plain, logged):
        assert before.dtype == after.dtype and np.array_equal(before, after)
    assert logged[0].tolist() == [7, 8, 9] and logged[1].tolist() == [4, 5, 6]
    # Both primary arrays (the one set aside too), and the fallback only for what the primary
    # did not supply; each in its stored dtype.
    assert {path: (values.dtype.str, values.tolist()) for path, values in log.arrays().items()} == {
        "labels_run/source_refined_row_ids": ("<i4", [7, 8, 9]),
        "labels_run/source_detect_row_index": ("<i4", [1, 2]),
        "crop_run/source_detect_row_index": ("<i2", [4, 5, 6]),
    }
    assert log.absent("labels") == []

    del fallback["source_detect_row_index"]
    del primary["source_refined_row_ids"]
    log = sd.SourceReadLog()
    refined, detect = load_row_identity_arrays(primary, total_rois=3, reads=log.view(prefix="labels_run"))
    assert refined is None and detect is None
    assert log.absent("labels") == ["labels_run/source_refined_row_ids"]
    assert list(log.arrays()) == ["labels_run/source_detect_row_index"]
    log = sd.SourceReadLog()
    resolve_row_identity_arrays(primary, fallback, total_rois=3, reads=log.view(prefix="labels_run"),
                                fallback_reads=log.view(prefix="crop_run", store="annotation"))
    assert log.absent("labels") == [
        {"path": "crop_run/source_detect_row_index", "store": "annotation"},
        "labels_run/source_refined_row_ids",
    ]
    assert list(log.arrays("annotation")) == ["crop_run/source_refined_row_ids"]


def test_the_fallback_group_is_not_asked_for_an_array_the_primary_group_supplied(tmp_path: Path, monkeypatch) -> None:
    """It was read and not noted: a read behind the record's back (it decided nothing)."""

    from fisheye.shared.frame_flags import load_row_identity_arrays, resolve_row_identity_arrays

    root = _open(tmp_path / "identity.zarr", "w")
    primary, fallback = root.create_group("primary"), root.create_group("fallback")
    primary.create_array("source_refined_row_ids", data=np.asarray([7, 8, 9], dtype=np.int64))
    fallback.create_array("source_refined_row_ids", data=np.asarray([0, 0, 0], dtype=np.int64))
    fallback.create_array("source_detect_row_index", data=np.asarray([4, 5, 6], dtype=np.int32))
    read: list[str] = []
    looked_for: list[str] = []
    getitem, get = zarr.Array.__getitem__, zarr.Group.get
    monkeypatch.setattr(zarr.Array, "__getitem__",
                        lambda self, selection: (read.append(self.path), getitem(self, selection))[1])
    monkeypatch.setattr(zarr.Group, "get",
                        lambda self, name, default=None: (looked_for.append(f"{self.path}/{name}"),
                                                          get(self, name, default))[1])
    refined, detect = resolve_row_identity_arrays(primary, fallback, total_rois=3)
    assert refined.tolist() == [7, 8, 9] and detect.tolist() == [4, 5, 6]
    assert read == ["primary/source_refined_row_ids", "fallback/source_detect_row_index"]
    assert "fallback/source_refined_row_ids" not in looked_for
    # Asked for one array, the loader gives the other as not supplied without looking.
    read.clear(), looked_for.clear()
    assert load_row_identity_arrays(fallback, total_rois=3, names=["source_detect_row_index"])[0] is None
    assert read == ["fallback/source_detect_row_index"] and looked_for == ["fallback/source_detect_row_index"]
    # Asked for both (the default), it reads both.
    both = load_row_identity_arrays(fallback, total_rois=3)
    assert both[0].tolist() == [0, 0, 0] and both[1].tolist() == [4, 5, 6]


def test_a_source_edited_between_the_row_gate_and_the_copy_is_flagged(
    tmp_path: Path, raw: Path, monkeypatch, capsys,
) -> None:
    discover = mod._discover_merge_sources

    def discover_then_edit(*args, **kwargs):
        found = discover(*args, **kwargs)
        _open(raw, "r+")[f"{RAW}/detection_success"][2] = True  # after the gate read it, before the copy
        return found

    monkeypatch.setattr(mod, "_discover_merge_sources", discover_then_edit)
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    assert _exported_rows(export, 0).tolist() == [0, 1, 3]  # the rows the gate chose
    assert source[sd.ARRAYS_REREAD_KEY] == [{"path": f"{RAW}/detection_success"}]
    # The digest is of the values that decided the rows; the source no longer holds them.
    assert _statuses(export) == ["labels_changed"]
    _open(raw, "r+")[f"{RAW}/detection_success"][2] = False
    report = _report(export)
    # Put back, the source reads unchanged, and the report still says what happened at export.
    assert (report["status"], report["exit_code"]) == ("unchanged", 0)
    sentence = (
        f"the export read {RAW}/detection_success twice and the two reads differed, "
        "so the export itself may be internally inconsistent"
    )
    assert report["sources"][0][sd.ARRAYS_REREAD_KEY] == [
        {"path": f"{RAW}/detection_success", "meaning": sentence}]
    capsys.readouterr()
    assert check.main(["--export", str(export)]) == check.EXIT_UNCHANGED
    assert f"[{sentence}]" in capsys.readouterr().out.splitlines()[0]


def test_an_unedited_export_carries_no_reread_flag(tmp_path: Path, raw: Path) -> None:
    export = _export(tmp_path, _manifest_for_single_source(raw))
    (source,) = _record(export)["sources"]
    assert sd.ARRAYS_REREAD_KEY not in source
    assert sd.ARRAYS_REREAD_KEY not in _report(export)["sources"][0]


def test_the_arrays_kept_for_hashing_are_let_go_once_the_record_is_built(
    tmp_path: Path, raw: Path, monkeypatch,
) -> None:
    discover = mod._discover_merge_sources
    logs: list[ksd.KeypointSourceReads] = []

    def discover_and_keep(*args, **kwargs):
        specs, layout = discover(*args, **kwargs)
        logs.extend(spec.source_reads for spec in specs)
        # At discovery the log holds only the array that decided the rows.
        assert list(logs[0].arrays()) == [f"{RAW}/detection_success"]
        return specs, layout

    monkeypatch.setattr(mod, "_discover_merge_sources", discover_and_keep)
    _export(tmp_path, _manifest_for_single_source(raw))
    assert logs[0].arrays() == {}
    assert logs[0].attributes("labels") and logs[0].absent("labels")  # the small lists stay
