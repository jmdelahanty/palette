"""``training_export.source_run_digests`` for materialized and recovered pose crop sources.

Both kinds read everything from ``crop_runs/<materialized_crop_run>`` and are
exported only in the immutable merged v3 layout (``mapping_version`` 3). The
legacy source kind is covered in
``tests/unit/fisheye/test_export_keypoint_source_run_digests.py``.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared import training_export_source_digest as sd
from fisheye.utils import check_training_export_source_digests as check
from fisheye.utils import export_keypoint_training_zarr as mod

# The sibling module holds the source fixtures; this directory is not a package.
_SPEC = importlib.util.spec_from_file_location(
    "materialized_pose_merged_export_fixtures",
    Path(__file__).with_name("test_materialized_pose_merged_export.py"),
)
fixtures = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fixtures)

RUN = f"crop_runs/{fixtures.RUN_ID}"
SELECTED_ROWS = {"export_array": "source_index/source_roi_idx",
                 "source_member_array": "source_index/source_dataset_idx"}
V3 = dict(overwrite=False, seed=7, copy_batch_size=2, row_gate_policy="auto", invocation={},
          roi_transform_mode="strict", target_roi_hw=(64, 64), split_unit="leakage_group",
          use_storage_contract_v2=True, test_ratio=0.0)


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _entry(name: str, dtype: str, shape: list[int], rows: str = "selected") -> dict:
    return {"path": f"{RUN}/{name}", "dtype": dtype, "shape": shape, "rows": rows, "read": "stored"}


@pytest.fixture
def materialized(tmp_path: Path) -> tuple[Path, list[Path]]:
    paths = [tmp_path / "a.zarr", tmp_path / "b.zarr"]
    for index, path in enumerate(paths):
        fixtures._source(path, pixel_value=index + 1)
        # Distinct crops per row, with the pinned pixel digest restated, so a wrong row shows.
        run = _open(path, "r+")[RUN]
        pixels = np.random.default_rng(index).integers(0, 255, size=(2, 64, 64), dtype=np.uint8)
        run["roi_images"][:] = pixels
        run.attrs["pixel_sha256"] = fixtures._digest(pixels)
    manifest = fixtures._manifest(paths)
    manifest_path = tmp_path / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "merged.zarr"
    mod._export_merged(manifest_payload=manifest, manifest_path=manifest_path, out_zarr=output,
                       merged_dataset_id="pose_materialized_reuse_v001_merged", train_ratio=0.5, val_ratio=0.5, **V3)
    return output, paths


@pytest.fixture
def recovered(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "recovered.zarr"
    fixtures._recovered_source(source)
    manifest = fixtures._recovered_manifest(source)
    manifest_path = tmp_path / "recovered_sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "merged_recovered.zarr"
    mod._export_merged(manifest_payload=manifest, manifest_path=manifest_path, out_zarr=output,
                       merged_dataset_id="recovered_pose_reuse_v001_merged", train_ratio=1.0, val_ratio=0.0, **V3)
    return output, source


def _record(export: Path) -> dict:
    return _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]


def _statuses(export: Path) -> list[str]:
    return [source["status"] for source in check.check_training_export_source_digests(export)["sources"]]


def _exported_rows(export: Path, source_index: int) -> np.ndarray:
    root = _open(export)
    rows = np.asarray(root["source_index/source_roi_idx"][:])
    return rows[np.asarray(root["source_index/source_dataset_idx"][:]) == source_index]


def _digest_from_source(export: Path, source: dict, part: str) -> str:
    rows = _exported_rows(export, source["source_index"])
    hasher = sd.SourceRowsHasher(part)
    for entry in source[part]["arrays"]:
        values = np.asarray(_open(Path(source["store_path"]))[entry["path"]][:])
        hasher.add(entry["path"], values[rows] if entry["rows"] == "selected" else values, rows=entry["rows"])
    return hasher.result()["sha256"]


# --- materialized_pose_crop ---------------------------------------------------------------


def test_materialized_sources_record_the_crop_run_for_labels_and_images(materialized) -> None:
    export, paths = materialized
    record = _record(export)
    assert sd.validate_source_run_digests(record) == record
    assert record["export_tool"] == "fisheye.utils.export_keypoint_training_zarr"
    first, second = record["sources"]
    assert [first["source_index"], second["source_index"]] == [0, 1]
    assert [first["dataset_id"], second["dataset_id"]] == ["source_0", "source_1"]
    assert [first["store_path"], second["store_path"]] == [str(path) for path in paths]
    for source in (first, second):
        assert source["label_runs"] == [{"path": RUN, "edit_revision": None}]
        assert source["image_runs"] == [{"path": RUN, "edit_revision": None}]
        assert source["source_kind"] == "materialized_pose_crop"
        assert source["row_gate_policy"] == "materialized_all_visible"
        assert "mask_derivation_status" not in source and "annotation_store_path" not in source
        # Every row is exported; the per-row arrays still go through the export's row arrays.
        assert source["labels"]["arrays"] == [
            _entry("keypoints_roi", "<f4", [2, 3, 2]),
            _entry("bbox_img_xyxy", "<f4", [2, 4]),
            _entry("keypoint_visibility", "|u1", [2, 3], rows="all"),
            _entry("roi_coordinates_full", "<i4", [2, 2]),
            _entry("source_crop_row_ids", "<i8", [2]),
            _entry("source_frame_indices", "<i8", [2]),
            _entry("source_keypoint_row_ids", "<i8", [2]),
            _entry("source_training_row_indices", "<i8", [2]),
        ]
        assert source["images"]["arrays"] == [_entry("roi_images", "|u1", [2, 64, 64])]
        assert source["labels"]["selected_rows"] == source["images"]["selected_rows"] == SELECTED_ROWS
        # Every array of the run is required, so nothing was looked for and absent.
        assert source["labels"]["absent"] == source["images"]["absent"] == []
        # The run's attributes the inspection and the discovery read, and the bound crop run's type.
        assert [(entry["path"], entry["name"], entry["present"]) for entry in source["labels"]["attributes"]] == [
            (RUN, "crop_storage_mode", True),
            (RUN, "keypoint_skeleton", False),
            (RUN, "keypoint_visibility_sha256", True),
            (RUN, "keypoints_roi_sha256", True),
            (RUN, "pixel_sha256", True),
            (RUN, "pose_schema", True),
            (RUN, "roi_size", True),
            (RUN, "schema_id", True),
            (RUN, "schema_version", True),
            (RUN, "skeleton_id", False),
            (RUN, "source_bindings", True),
            (RUN, "stage_selector_eligible", True),
            ("crop_runs/original_crop", "detection_source_type", True),
        ]
        assert source["images"]["attributes"] == []
    assert _statuses(export) == ["unchanged", "unchanged"]


def test_materialized_export_arrays_give_back_the_rows_hashed(materialized) -> None:
    export, paths = materialized
    root = _open(export)
    assert root["source_index"].attrs["mapping_version"] == 3
    run = root["crop_runs"].attrs["latest"]
    exported = np.asarray(root[f"crop_runs/{run}/roi_images"][:])
    members = np.asarray(root["source_index/source_dataset_idx"][:])
    for source, path in zip(_record(export)["sources"], paths):
        rows = _exported_rows(export, source["source_index"])
        # source_roi_idx is the row of the crop run's arrays (not source_crop_row_id,
        # which names the row of the run the crop was cut from).
        assert rows.tolist() == [0, 1]
        assert np.asarray(root["source_index/source_crop_row_id"][:])[
            members == source["source_index"]].tolist() == [3, 4]
        assert np.array_equal(exported[members == source["source_index"]],
                              np.asarray(_open(path)[f"{RUN}/roi_images"][:])[rows])
        for part in sd.PARTS:
            assert _digest_from_source(export, source, part) == source[part]["sha256"]


def test_materialized_edits_are_reported_by_part(materialized) -> None:
    export, paths = materialized
    run = _open(paths[1], "r+")[RUN]
    run["keypoints_roi"][1, 0, 0] = 26.0
    assert _statuses(export) == ["unchanged", "labels_changed"]
    run["keypoints_roi"][1, 0, 0] = 25.0
    assert _statuses(export) == ["unchanged", "unchanged"]
    run["roi_images"][0, 5, 5] = (int(run["roi_images"][0, 5, 5]) + 1) % 256
    assert _statuses(export) == ["unchanged", "images_changed"]
    _open(paths[0], "r+")[RUN]["source_crop_row_ids"][0] = 9
    assert _statuses(export) == ["labels_changed", "images_changed"]


def test_materialized_attributes_that_reach_the_export_are_compared(materialized) -> None:
    export, paths = materialized
    # The bound crop run's type is written into the export's source binding.
    _open(paths[0], "r+")["crop_runs/original_crop"].attrs["detection_source_type"] = "manual"
    report = check.check_training_export_source_digests(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["array_differences"] == []
    assert report["labels"]["attribute_differences"] == [
        'crop_runs/original_crop detection_source_type was "refined", is "manual"']
    run = _open(paths[1], "r+")[RUN]
    bindings = dict(run.attrs["source_bindings"])
    bindings["source_keypoint_run"] = "another_pose"
    run.attrs["source_bindings"] = bindings
    assert _statuses(export) == ["labels_changed", "labels_changed"]


def test_materialized_edit_revision_is_recorded_and_the_export_keeps_its_logical_hash(tmp_path: Path) -> None:
    paths = [tmp_path / "a.zarr", tmp_path / "b.zarr"]
    for index, path in enumerate(paths):
        fixtures._source(path, pixel_value=index + 1)
    _open(paths[0], "r+")[RUN].attrs["edit_revision"] = 4
    _open(paths[1], "r+")[RUN].attrs["edit_revision"] = "four"
    manifest = fixtures._manifest(paths)
    manifest_path = tmp_path / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "merged.zarr"
    mod._export_merged(manifest_payload=manifest, manifest_path=manifest_path, out_zarr=output,
                       merged_dataset_id="pose_materialized_reuse_v001_merged", train_ratio=0.5, val_ratio=0.5, **V3)
    first, second = _record(output)["sources"]
    assert first["label_runs"] == first["image_runs"] == [{"path": RUN, "edit_revision": 4}]
    assert second["label_runs"] == [{"path": RUN, "edit_revision": None, "edit_revision_unparsed": "'four'"}]
    # The validator recomputes logical_dataset_hash from the arrays; the record is not part of it.
    mod.validate_merged_keypoint_training_zarr(output, expected_total_samples=4)
    assert _statuses(output) == ["unchanged", "unchanged"]


# --- recovered_pose_crop ------------------------------------------------------------------


def test_recovered_source_records_the_rows_exported_and_the_visibility_that_chose_them(recovered) -> None:
    export, source_path = recovered
    record = _record(export)
    assert sd.validate_source_run_digests(record) == record
    (source,) = record["sources"]
    assert (source["source_index"], source["dataset_id"], source["store_path"]) == (
        0, "recovered_source", str(source_path))
    assert source["label_runs"] == source["image_runs"] == [{"path": RUN, "edit_revision": None}]
    assert source["source_kind"] == "recovered_pose_crop"
    assert source["row_gate_policy"] == "recovered_materialized_all_visible"
    # Rows 0 and 1 are fully visible; keypoint_visibility chose them and is hashed once, whole.
    assert source["labels"]["arrays"] == [
        _entry("keypoints_roi", "<f4", [2, 3, 2]),
        _entry("keypoint_visibility", "|u1", [3, 3], rows="all"),
        _entry("roi_origin_xy_in_pose_512", "<i4", [2, 2]),
        _entry("source_bbox_norm_coords", "<f4", [2, 4]),
        _entry("source_detect_local_row", "<i4", [2]),
        _entry("source_detect_merged_row", "<i8", [2]),
        _entry("source_frame_idx", "<i8", [2]),
        _entry("source_pose_local_row", "<i8", [2]),
        _entry("source_pose_merged_row", "<i8", [2]),
    ]
    assert source["images"]["arrays"] == [_entry("roi_images", "|u1", [2, 64, 64])]
    assert source["labels"]["absent"] == []
    assert {entry["name"] for entry in source["labels"]["attributes"]} >= {
        "schema_id", "source_bindings", "array_sha256", "source_coordinate_system", "crop_recipe"}
    assert "arrays_reread_with_other_values" not in source
    assert _open(export)["source_index"].attrs["mapping_version"] == 3
    assert _exported_rows(export, 0).tolist() == [0, 1]
    for part in sd.PARTS:
        assert _digest_from_source(export, source, part) == source[part]["sha256"]
    assert _statuses(export) == ["unchanged"]


def test_recovered_edits_are_reported_by_part(recovered) -> None:
    export, source_path = recovered
    run = _open(source_path, "r+")[RUN]
    # Row 2 is partly hidden: not exported.
    run["keypoints_roi"][2, 1, 0] = 99.0
    run["roi_images"][2, 0, 0] = 77
    run["source_frame_idx"][2] = 31
    assert _statuses(export) == ["unchanged"]
    run["keypoints_roi"][1, 1, 0] = 26.0
    assert _statuses(export) == ["labels_changed"]
    run["keypoints_roi"][1, 1, 0] = 25.0
    assert _statuses(export) == ["unchanged"]
    # A visibility value decides the rows, exported row or not.
    run["keypoint_visibility"][2, 0] = 2
    assert _statuses(export) == ["labels_changed"]
    run["keypoint_visibility"][2, 0] = 0
    run["roi_images"][0, 0, 0] = 77
    assert _statuses(export) == ["images_changed"]


# --- keypoint_visibility of the export ------------------------------------------------------


def _export_run(export: Path) -> tuple[zarr.Group, str]:
    root = _open(export)
    return root, str(root["keypoints_runs"].attrs["latest"])


@pytest.mark.parametrize("kind", ["materialized", "recovered"])
def test_pose_crop_exports_place_every_point_and_keep_their_logical_hash(kind: str, request) -> None:
    """Both pose-crop paths keep only rows with every point visible: the export says 2 everywhere.

    The array is not part of ``logical_dataset_hash``: the recorded digest is
    the digest of the export with the array taken away.
    """

    export = request.getfixturevalue(kind)[0]
    root, run = _export_run(export)
    visibility = np.asarray(root[f"keypoints_runs/{run}/keypoint_visibility"][:])
    rows = int(root[f"keypoints_runs/{run}/keypoints_roi"].shape[0])
    assert visibility.dtype == np.uint8 and np.array_equal(visibility, np.full((rows, 3), 2, dtype=np.uint8))
    training_export = root.attrs["training_export"]
    assert training_export["storage"]["schema_version"] == 4
    assert training_export["materialized_pose_source_contract"]["source_keypoint_visibility"] == (
        "all_2_verified_at_export")
    mod.validate_merged_keypoint_training_zarr(export, expected_total_samples=rows)
    # Nothing new was looked for in a pose-crop source.
    for source in _record(export)["sources"]:
        assert source["labels"]["absent"] == []
        assert not [entry for entry in source["labels"]["arrays"] if entry["path"].endswith("keypoint_origin")]

    recorded = training_export["logical_dataset_hash"]

    def logical_hash() -> str:
        return mod._logical_materialized_pose_dataset_sha256(
            _open(export), run_name=run, manifest_sha256=str(training_export["manifest_sha256"]),
            skeleton_id=str(training_export["skeleton_id"]), labels=list(training_export["keypoint_labels"]),
            lineage_schema_version=int(recorded["schema_version"]),
        )

    assert logical_hash() == recorded["digest"]
    shutil.rmtree(export / "keypoints_runs" / run / "keypoint_visibility")
    assert logical_hash() == recorded["digest"]


def test_a_pose_crop_row_with_a_point_without_a_position_fails_validation(materialized) -> None:
    export, _paths = materialized
    root, run = _export_run(export)
    writable = _open(export, "r+")[f"keypoints_runs/{run}"]
    values = np.asarray(writable["keypoint_visibility"][:])
    values[0, 1] = 0
    writable["keypoint_visibility"][:] = values
    points = np.asarray(writable["keypoints_roi"][:])
    points[0, 1] = np.nan
    writable["keypoints_roi"][:] = points
    with pytest.raises(ValueError, match="keypoint_visibility must be 2 for every point of a materialized pose-crop row"):
        mod.validate_merged_keypoint_training_zarr(export, expected_total_samples=4)


def test_an_earlier_validation_error_on_a_pose_crop_export_is_reported(materialized) -> None:
    """It used to end in UnboundLocalError: the lineage checks ran without the source index."""

    export, _paths = materialized
    root, run = _export_run(export)
    writable = _open(export, "r+")[f"keypoints_runs/{run}"]
    values = np.asarray(writable["keypoint_visibility"][:])
    values[0, 1] = 1
    writable["keypoint_visibility"][:] = values
    with pytest.raises(ValueError, match=r"keypoint_visibility values must be 0 or 2, found \[1\]"):
        mod.validate_merged_keypoint_training_zarr(export, expected_total_samples=4)
