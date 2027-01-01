"""Tests for the read-only training-data catalogue and the standalone collaborator reader."""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.utils import training_data_catalog as catalog

READER_PATH = Path(__file__).resolve().parents[3] / "docs" / "examples" / "palette_zarr_reader.py"


def _reader():
    spec = importlib.util.spec_from_file_location("palette_zarr_reader", READER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _arr(group, name, data):
    data = np.asarray(data)
    arr = group.create_array(name, shape=data.shape, dtype=data.dtype)
    arr[...] = data
    return arr


def _merged_root(path: Path, set_id: str | None):
    root = zarr.open_group(str(path), mode="w")
    export = {"split": {"strategy": "global_random", "seed": 42}}
    if set_id:
        export["set_id"] = set_id
    root.attrs.update({"zarr_purpose": "training", "training_export": export})
    splits = root.create_group("splits")
    return root, splits


def _source_index(root, n):
    idx = root.create_group("source_index")
    _arr(idx, "source_dataset_idx", np.zeros(n, dtype=np.int32))
    _arr(idx, "source_frame_idx", np.arange(n, dtype=np.int64) + 10)
    idx.create_array("source_dataset_id", shape=(1,), dtype=str)[...] = np.array(["rec_a"])
    idx.create_array("source_zarr_path", shape=(1,), dtype=str)[...] = np.array(["/nvme1/rec_a_training.zarr"])


def make_legacy_detect_set(path: Path) -> None:
    root, splits = _merged_root(path, "detect_set_v1")
    _arr(root.create_group("raw_video"), "images_ds", np.arange(3 * 8 * 8, dtype=np.uint8).reshape(3, 8, 8))
    crop = root.create_group("crop_runs")
    crop.attrs["latest"] = "merged_export_x"
    run = crop.create_group("merged_export_x")
    # rows stored out of image order on purpose
    _arr(run, "frame_indices", np.array([2, 0, 1], dtype=np.int64))
    _arr(run, "bbox_norm_coords", np.array([[0.2, 0.2, 0.1, 0.1], [0.0, 0.0, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32))
    _arr(splits, "train_indices", np.array([0, 1], dtype=np.int64))
    _arr(splits, "val_indices", np.array([2], dtype=np.int64))
    _source_index(root, 3)


def make_frame_axis_detect_set(path: Path) -> None:
    root, splits = _merged_root(path, "detect_set_v2")
    _arr(root.create_group("raw_video"), "images_ds", np.zeros((3, 8, 8), dtype=np.uint8))
    parent = root.create_group("refined_detect_runs")
    parent.attrs["latest"] = "r"
    inst = parent.create_group("r").create_group("instances")
    _arr(inst, "bbox_norm_coords", np.array([[0.1, 0.1, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.7, 0.7, 0.1, 0.1]]))
    _arr(inst, "frame_offsets", np.array([0, 2, 2, 3], dtype=np.int64))  # frame 1 is a negative
    _arr(splits, "train_indices", np.array([0, 1, 2], dtype=np.int64))
    _source_index(root, 3)


def make_pose_set(path: Path, *, names=("swim_bladder", "eye_left", "eye_right"), columns=3) -> None:
    root, splits = _merged_root(path, "pose_set_v1")
    crop = root.create_group("crop_runs")
    crop.attrs["latest"] = "m"
    _arr(crop.create_group("m"), "roi_images", np.zeros((2, 16, 16), dtype=np.uint8))
    kps = root.create_group("keypoints_runs")
    kps.attrs["latest"] = "m"
    run = kps.create_group("m")
    run.attrs.update({"keypoint_labels": list(names), "skeleton_id": "pose_skel_test", "keypoint_skeleton": [[0, 1]]})
    _arr(run, "keypoints_roi", np.full((2, columns, 2), 4.0, dtype=np.float32))
    _arr(run, "keypoint_box_only", np.array([False, True]))
    _arr(splits, "train_indices", np.array([0, 1], dtype=np.int64))
    _source_index(root, 2)


def make_mask_set(path: Path) -> None:
    root, splits = _merged_root(path, None)
    crop = root.create_group("crop_runs")
    crop.attrs["latest"] = "merged_subject_masks"
    _arr(crop.create_group("merged_subject_masks"), "roi_images", np.zeros((2, 4, 4), dtype=np.uint8))
    masks = root.create_group("subject_mask_runs")
    masks.attrs["latest"] = "merged_subject_masks"
    run = masks.create_group("merged_subject_masks")
    run.attrs["mask_labels"] = ["subject_body", "eyes_union"]
    _arr(run, "masks_roi", np.ones((2, 2, 4, 4), dtype=np.uint8))
    _arr(run, "target_valid_channels", np.array([[True, False], [True, True]]))
    _arr(splits, "train_indices", np.array([0, 1], dtype=np.int64))
    _source_index(root, 2)


def make_recording(path: Path) -> None:
    """A modern analysis zarr: sparse refined detections, v2 keypoints, a dense mask member."""

    root = zarr.open_group(str(path), mode="w")
    inst = root.create_group("refined_detect_runs").create_group("rd").create_group("instances")
    inst.attrs["bbox_norm_reference_space"] = "source_image"
    _arr(inst, "frame_indices", np.array([0, 2], dtype=np.int32))
    _arr(inst, "frame_offsets", np.array([0, 1, 1, 2], dtype=np.int64))
    _arr(inst, "bbox_img_xyxy", np.array([[10, 10, 20, 20], [30, 30, 40, 40]], dtype=np.float64))
    _arr(inst, "bbox_norm_coords", np.zeros((2, 4)))
    _arr(inst, "instance_key", np.array([7, 9], dtype=np.uint64))
    kp = root.create_group("refined_keypoints_runs").create_group("rk")
    kp.attrs["source_bindings"] = {
        "skeleton": {"skeleton_id": "pose_skel_traditional_v2", "semantics": {"keypoint_labels": ["a", "b"]}}
    }
    _arr(kp, "keypoints_img", np.full((2, 2, 2), 15.0, dtype=np.float32))
    _arr(kp, "frame_row_offsets", np.array([0, 1, 1, 2], dtype=np.int64))
    mask = root.create_group("refined_subject_masks_runs").create_group("rm")
    mask.attrs["mask_labels"] = ["subject_body"]
    _arr(mask, "masks_roi", np.ones((2, 1, 4, 4), dtype=np.uint8))
    _arr(mask, "source_crop_xywh", np.array([[8, 8, 4, 4], [28, 28, 4, 4]], dtype=np.float32))
    _arr(mask, "instance_key", np.array([7, 9], dtype=np.uint64))


# ------------------------------------------------------------------ reader


def test_reader_legacy_detect_layout_groups_boxes_by_image_row(tmp_path):
    path = tmp_path / "d_merged.zarr"
    make_legacy_detect_set(path)
    ts = _reader().TrainingSet(str(path))
    assert ts.task == "detect" and ts.layout == "crop_runs_one_box_per_row" and len(ts) == 3
    np.testing.assert_allclose(ts.labels(0)["boxes_cxcywh_norm"], [[0.0, 0.0, 0.1, 0.1]])
    np.testing.assert_allclose(ts.labels(2)["boxes_cxcywh_norm"], [[0.2, 0.2, 0.1, 0.1]])
    assert ts.splits["train"].tolist() == [0, 1]
    assert ts.source(1) == {
        "source_dataset_id": "rec_a",
        "source_zarr_path": "/nvme1/rec_a_training.zarr",
        "source_frame_idx": 11,
    }


def test_reader_frame_axis_detect_layout_keeps_negatives(tmp_path):
    path = tmp_path / "d2_merged.zarr"
    make_frame_axis_detect_set(path)
    ts = _reader().TrainingSet(str(path))
    assert ts.layout == "frame_axis"
    assert ts.labels(0)["boxes_cxcywh_norm"].shape == (2, 4)
    assert ts.labels(1)["boxes_cxcywh_norm"].shape == (0, 4)


def test_reader_pose_and_mask_sets(tmp_path):
    reader = _reader()
    make_pose_set(tmp_path / "p_merged.zarr")
    pose = reader.TrainingSet(str(tmp_path / "p_merged.zarr"))
    assert pose.task == "pose" and pose.keypoint_names_complete
    assert pose.labels(1)["box_only"] is True
    assert pose.skeleton_edges == [(0, 1)]

    make_mask_set(tmp_path / "m_merged.zarr")
    masks = reader.TrainingSet(str(tmp_path / "m_merged.zarr"))
    assert masks.task == "subject_masks" and masks.set_id is None
    sample = masks.labels(0)
    assert sample["channel_names"] == ["subject_body", "eyes_union"]
    assert sample["valid_channels"].tolist() == [True, False]


def test_reader_gives_each_pose_point_its_visibility(tmp_path):
    reader = _reader()
    # A set exported before the array existed: every point of a row with
    # keypoints is placed; a box-only row has none.
    make_pose_set(tmp_path / "old_merged.zarr")
    old = reader.TrainingSet(str(tmp_path / "old_merged.zarr"))
    assert old.labels(0)["keypoint_visibility"].tolist() == [2, 2, 2]
    assert old.labels(1)["keypoint_visibility"].tolist() == [0, 0, 0]

    make_pose_set(tmp_path / "new_merged.zarr")
    root = zarr.open_group(str(tmp_path / "new_merged.zarr"), mode="r+", use_consolidated=False)
    _arr(root["keypoints_runs/m"], "keypoint_visibility", np.array([[2, 0, 2], [0, 0, 0]], dtype=np.uint8))
    new = reader.TrainingSet(str(tmp_path / "new_merged.zarr"))
    assert new.labels(0)["keypoint_visibility"].tolist() == [2, 0, 2]
    assert new.labels(1)["keypoint_visibility"].tolist() == [0, 0, 0]


def test_reader_flags_unnamed_keypoint_columns(tmp_path):
    make_pose_set(tmp_path / "p_merged.zarr", columns=5)
    pose = _reader().TrainingSet(str(tmp_path / "p_merged.zarr"))
    assert pose.keypoint_names_complete is False


def test_reader_recording_outputs(tmp_path):
    reader = _reader()
    z = tmp_path / "rec_analysis.zarr"
    make_recording(z)
    det = reader.read_detections(str(z), "refined_detect_runs/rd/instances")
    assert det["frame_offsets"].tolist() == [0, 1, 1, 2]
    assert det["bbox_norm_reference_space"] == "source_image"
    kp = reader.read_keypoints(str(z), "refined_keypoints_runs/rk")
    assert kp["skeleton_id"] == "pose_skel_traditional_v2" and kp["keypoint_names"] == ["a", "b"]
    assert kp["keypoint_names_complete"] is True
    masks = reader.read_masks(str(z), "refined_subject_masks_runs/rm", [1])
    assert masks["masks"].shape == (1, 1, 4, 4)
    assert masks["crop_xywh"].tolist() == [[28, 28, 4, 4]]


def test_reader_never_writes(tmp_path):
    z = tmp_path / "rec_analysis.zarr"
    make_recording(z)
    before = sorted((p.relative_to(z), p.stat().st_mtime_ns) for p in z.rglob("*"))
    reader = _reader()
    reader.read_detections(str(z), "refined_detect_runs/rd/instances")
    reader.read_masks(str(z), "refined_subject_masks_runs/rm", slice(0, 2))
    assert sorted((p.relative_to(z), p.stat().st_mtime_ns) for p in z.rglob("*")) == before


# ---------------------------------------------------------------- catalogue


def test_scan_runs_reads_modern_skeleton_binding(tmp_path):
    z = tmp_path / "rec_analysis.zarr"
    make_recording(z)
    rows = {row["family"]: row for row in catalog.scan_runs(z)}
    assert rows["refined_keypoints_runs"]["skeleton_id"] == "pose_skel_traditional_v2"
    assert rows["refined_keypoints_runs"]["n_keypoints"] == 2
    assert rows["refined_detect_runs"]["primary_array"] == "instances/bbox_img_xyxy"
    assert rows["refined_subject_masks_runs"]["mask_labels"] == ["subject_body"]


def test_summarize_skeletons_separates_store_kinds_and_registry_names():
    runs = [
        {"family": "refined_keypoints_runs", "skeleton_id": "s", "n_keypoints": 2, "keypoint_labels": ["a", "b"],
         "n_rows": 5, "zarr_kind": "training", "zarr_path": "/t1", "review_state": "approved"},
        {"family": "refined_keypoints_runs", "skeleton_id": "s", "n_keypoints": 2, "keypoint_labels": ["a", "b"],
         "n_rows": 3, "zarr_kind": "training", "zarr_path": "/t2", "review_state": "needs_review"},
        {"family": "keypoints_runs", "skeleton_id": "s", "n_keypoints": 2, "keypoint_labels": ["a", "b"],
         "n_rows": 100, "zarr_kind": "analysis", "zarr_path": "/a1"},
        {"family": "keypoints_runs", "skeleton_id": "s", "n_keypoints": 2, "keypoint_labels": ["a", "b"],
         "n_rows": 7, "zarr_kind": "merged_training_set", "zarr_path": "/m1"},
    ]
    specs = [{"skeleton_id": "pose_skel_hash", "name": "pose_schema", "kpt_shape_json": "[2, 3]",
              "keypoint_labels_json": json.dumps(["a", "b"]), "edges_json": None}]
    out = {e["skeleton_id"]: e for e in catalog.summarize_skeletons(runs, specs)}
    s = out["s"]
    assert (s["training_zarr_rows"], s["analysis_zarr_rows"], s["merged_set_rows"]) == (8, 100, 7)
    assert (s["approved_label_runs"], s["approved_label_rows"]) == (1, 5)
    assert s["in_registry"] is False and s["registry_specs_same_labels"] == ["pose_skel_hash"]
    assert out["pose_skel_hash"]["in_registry"] is True


def test_build_catalog_end_to_end_readonly(tmp_path):
    recordings = tmp_path / "recordings"
    make_recording(recordings / "rec1" / "zarr" / "rec1_analysis.zarr")
    training = tmp_path / "training"
    make_pose_set(training / "pose_set_v1" / "zarr" / "pose_set_v1_merged.zarr")
    (tmp_path / "registries").mkdir()
    registry = tmp_path / "registries" / "registry.sqlite"
    conn = sqlite3.connect(registry)
    conn.execute("create table schema_version (version integer)")
    conn.execute("insert into schema_version values (83)")
    conn.commit()
    conn.close()
    registry_bytes = registry.read_bytes()

    out = tmp_path / "out"
    meta = catalog.build_catalog(
        out_dir=out, registry=registry, recordings_root=recordings, training_roots=(training,), resolve=False
    )
    assert meta["registry_schema_version"] == 83
    assert registry.read_bytes() == registry_bytes
    sets = list(csv.DictReader((out / "training_sets.csv").open()))
    assert [row["set_id"] for row in sets] == ["pose_set_v1"]
    assert "not registered in training_sets" in sets[0]["notes"]
    runs = list(csv.DictReader((out / "runs.csv").open()))
    assert {row["family"] for row in runs if row["zarr_kind"] == "analysis"} == {
        "refined_detect_runs", "refined_keypoints_runs", "refined_subject_masks_runs",
    }


def test_build_catalog_refuses_to_write_inside_a_store_root(tmp_path):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    registry = tmp_path / "registry.sqlite"
    sqlite3.connect(registry).close()
    with pytest.raises(SystemExit):
        catalog.build_catalog(
            out_dir=recordings / "catalog", registry=registry, recordings_root=recordings, training_roots=(), resolve=False
        )


def test_excluded_set_dirs_are_skipped(tmp_path):
    training = tmp_path / "training"
    make_pose_set(training / "detect_omnifin0_palm3_lanes_v001" / "zarr" / "subset.zarr")
    make_pose_set(training / "pose_set_v1" / "zarr" / "pose_set_v1_merged.zarr")
    found = catalog.discover_merged_training_zarrs([training])
    assert [p.parent.parent.name for p in found] == ["pose_set_v1"]


def test_reader_label_run_pairs_keypoints_with_crop_images(tmp_path):
    z = tmp_path / "rec_training.zarr"
    root = zarr.open_group(str(z), mode="w")
    crop = root.create_group("crop_runs").create_group("c")
    _arr(crop, "roi_images", np.stack([np.full((4, 4), v, dtype=np.uint8) for v in (10, 20, 30)]))
    _arr(crop, "roi_coordinates_full", np.array([[0, 0], [5, 5], [9, 9]], dtype=np.int32))
    run = root.create_group("refined_keypoints_runs").create_group("r")
    run.attrs.update({
        "keypoint_labels": ["a", "b"], "skeleton_id": "pose_skel_traditional_v3", "source_crop_run": "c",
        "keypoint_review_status": {"state": "approved", "reviewer": "someone"},
    })
    _arr(run, "keypoints_roi", np.ones((2, 2, 2), dtype=np.float32))
    _arr(run, "source_crop_row_ids", np.array([2, 0], dtype=np.int64))
    _arr(run, "frame_indices", np.array([100, 7], dtype=np.int64))
    lr = _reader().LabelRun(str(z), "refined_keypoints_runs/r")
    assert lr.review_state == "approved" and lr.keypoint_names == ["a", "b"] and lr.keypoint_names_complete
    assert int(lr.image(0)[0, 0]) == 30 and lr.crop_origin_xy(0).tolist() == [9, 9]
    assert int(lr.image(1)[0, 0]) == 10


def test_subject_shape_runs_are_catalogued_and_readable(tmp_path):
    z = tmp_path / "rec_analysis.zarr"
    root = zarr.open_group(str(z), mode="w")
    run = root.create_group("analysis").create_group("subject_shape_runs").create_group("shape_v1")
    run.attrs.update({
        "method": "subject_shape_from_recording_mask_bundle_v12",
        "point_coordinate_space": "source_camera_image_px",
        "source_refined_subject_masks_run": "masks_v1",
        "stage_selector_eligible": False,
    })
    body = run.create_group("components").create_group("subject_body")
    _arr(body, "bspline_sample_xy", np.arange(3 * 64 * 2, dtype=np.float32).reshape(3, 64, 2))
    _arr(body, "bspline_valid", np.array([True, False, True]))
    _arr(run, "source_acquisition_frame_index", np.array([10, 11, 12], dtype=np.int64))
    rows = [r for r in catalog.scan_runs(z) if r["family"] == "analysis/subject_shape_runs"]
    assert len(rows) == 1 and rows[0]["n_rows"] == 3 and rows[0]["source_run"] == "masks_v1"
    assert rows[0]["point_coordinate_space"] == "source_camera_image_px"
    assert rows[0]["stored_point_convention"] == "raster_index"
    # A v13 run that does not record its ruler is not taken at its method's word.
    run.attrs["method"] = "subject_shape_from_recording_mask_bundle_v13"
    rows = [r for r in catalog.scan_runs(z) if r["family"] == "analysis/subject_shape_runs"]
    assert rows[0]["stored_point_convention"].startswith("error: ")
    run.attrs["method"] = "subject_shape_from_refined_masks_v8"
    rows = [r for r in catalog.scan_runs(z) if r["family"] == "analysis/subject_shape_runs"]
    assert rows[0]["stored_point_convention"] is None
    run.attrs["method"] = "subject_shape_from_recording_mask_bundle_v12"
    out = _reader().read_shapes(str(z), "analysis/subject_shape_runs/shape_v1", [2, 0])
    assert out["source_acquisition_frame_index"].tolist() == [12, 10]
    assert out["components/subject_body/bspline_sample_xy"].shape == (2, 64, 2)
    assert out["attrs"]["stage_selector_eligible"] is False
    # A v12 run records no ruler: the reader says so and does not guess one.
    assert out["attrs"]["stored_point_convention"] is None
    run.attrs.update({
        "method": "subject_shape_from_recording_mask_bundle_v13",
        "stored_point_convention": "continuous_pixel_edge",
    })
    out = _reader().read_shapes(str(z), "analysis/subject_shape_runs/shape_v1", [0])
    assert out["attrs"]["stored_point_convention"] == "continuous_pixel_edge"
    rows = [r for r in catalog.scan_runs(z) if r["family"] == "analysis/subject_shape_runs"]
    assert rows[0]["stored_point_convention"] == "continuous_pixel_edge"


@pytest.mark.parametrize(
    ("method", "recorded", "expected"),
    [
        ("subject_shape_from_refined_masks_v11", None, "raster_index"),
        ("subject_shape_from_recording_mask_bundle_v12", None, "raster_index"),
        ("subject_shape_from_recording_mask_bundle_v13", "continuous_pixel_edge", "continuous_pixel_edge"),
        ("subject_shape_from_refined_masks_v8", None, None),
        (None, None, None),
    ],
)
def test_subject_shape_point_convention_states_the_method_ruler_when_the_run_agrees(method, recorded, expected):
    attrs = {"method": method} if method is not None else {}
    if recorded is not None:
        attrs["stored_point_convention"] = recorded
    assert catalog.subject_shape_point_convention(attrs) == expected


@pytest.mark.parametrize(
    ("method", "recorded", "names"),
    [
        # a v12 run that carries the edge ruler: its points are one or the other
        ("subject_shape_from_recording_mask_bundle_v12", "continuous_pixel_edge", ("continuous_pixel_edge", "raster_index")),
        # a v13 run that carries the raster ruler
        ("subject_shape_from_recording_mask_bundle_v13", "raster_index", ("raster_index", "continuous_pixel_edge")),
        # a v13 run that records nothing: every maintained v13 run records it
        ("subject_shape_from_recording_mask_bundle_v13", None, ("continuous_pixel_edge", "records no")),
        # a method this table does not know, with a recorded ruler
        ("subject_shape_from_recording_mask_bundle_v14", "continuous_pixel_edge", ("continuous_pixel_edge", "v14")),
        ("subject_shape_from_refined_masks_v8", "raster_index", ("raster_index", "v8")),
    ],
)
def test_subject_shape_point_convention_records_a_disagreement_and_never_picks_a_side(method, recorded, names):
    attrs = {"method": method}
    if recorded is not None:
        attrs["stored_point_convention"] = recorded
    cell = catalog.subject_shape_point_convention(attrs)
    assert cell.startswith("error: ")
    assert cell not in ("raster_index", "continuous_pixel_edge")
    for name in names:
        assert name in cell


def _crop_summary_record(summary_name="orange_crop_summary_cqp29_2026_12_07_v1"):
    from fisheye.shared.orange_crop_compression import classify_crop_summary

    path = Path(__file__).resolve().parents[2] / "fixtures" / summary_name / "crop_external_summary.json"
    summary = json.loads(path.read_text())
    return {**classify_crop_summary(summary), "summary_path": str(path), "summary_sha256": "0" * 64}


def test_crop_runs_state_their_source_compression_beside_the_pixel_format_name(tmp_path):
    """Lossless and constant-QP crops share one pixel-format name; the catalogue says which is which."""

    name = "orange_mono_pynvvc_luma_hybrid_uint8_v1"
    constant_qp = _crop_summary_record()
    assert constant_qp["qp"] == 29 and constant_qp["lossless"] is False
    lossless = {"rule": "palette.orange_crop_lossless.v1", "tuning": "lossless", "lossless": True}
    z = tmp_path / "rec_training.zarr"
    root = zarr.open_group(str(z), mode="w")
    crops = root.create_group("crop_runs")
    for run, attrs in {
        "compressed": {"roi_pixel_contract_name": name, "source_crop_compression": constant_qp},
        "lossless": {"roi_pixel_contract_name": name, "source_crop_compression": lossless},
        "silent": {"roi_pixel_contract_name": name},
        "odd": {"source_crop_compression": {"rule": "something_else"}},
    }.items():
        group = crops.create_group(run)
        group.attrs.update(attrs)
        _arr(group, "roi_coordinates_full", np.zeros((2, 2), dtype=np.int32))
    rows = {row["run"]: row for row in catalog.scan_runs(z)}
    assert rows["compressed"]["declared_roi_pixel_contract_name"] == rows["lossless"]["declared_roi_pixel_contract_name"] == name
    assert (
        rows["compressed"]["crop_source_compression_status"],
        rows["compressed"]["crop_source_compression_kind"],
        rows["compressed"]["crop_source_compression_qp"],
        rows["compressed"]["crop_source_compression_rule"],
    ) == ("recorded", "constant_qp", 29, "palette.orange_crop_cqp_gop1.v1")
    assert (rows["lossless"]["crop_source_compression_status"], rows["lossless"]["crop_source_compression_kind"]) == (
        "recorded", "lossless",
    )
    # A run that says nothing is unknown, never assumed lossless.
    assert (rows["silent"]["crop_source_compression_status"], rows["silent"]["crop_source_compression_kind"]) == (
        "not_recorded", "unknown",
    )
    assert rows["odd"]["crop_source_compression_status"] == "not_admitted"
    assert rows["odd"]["crop_source_compression_kind"] == "unknown"
    assert "names no admitted rule" in rows["odd"]["crop_source_compression_reason"]
    assert set(catalog.CROP_COMPRESSION_COLUMNS) <= set(catalog.RUN_COLUMNS)


def test_crop_compression_disagreement_is_recorded_not_raised():
    """A run whose two compression records disagree is reported as an error, never as either one."""

    constant_qp = {k: v for k, v in _crop_summary_record().items() if k in ("rule", "profile_name", "tuning", "qp")}
    attrs = {
        "roi_pixel_contract_name": "orange_mono_pynvvc_luma_hybrid_uint8_v1",
        "source_crop_compression": {"rule": "palette.orange_crop_lossless.v1", "tuning": "lossless", "lossless": True},
        "acquisition_encoder_contract": {
            "encoder": {"codec": "hevc", "profile_name": "external_crop_hevc_cqp_gop1", "tuning": "hq", "qp": 29,
                        "rate_control_strategy": "cqp", "resolved_gop_length": 1},
            "crop_compression": constant_qp,
        },
    }
    columns = catalog.crop_compression_columns(attrs)
    assert columns["crop_source_compression_status"] == "error"
    assert "disagrees" in columns["crop_source_compression_reason"]
    # The column is "<exception type name>: <message>", cut at 300 characters, so
    # the type's name is recorded text: a change of it changes this column.
    assert columns["crop_source_compression_reason"].startswith(
        "CropRunDeclaredStateRefusal: source_crop_compression disagrees with acquisition_encoder_contract: ")
    assert len(columns["crop_source_compression_reason"]) == 300
    assert "crop_source_compression_kind" not in columns
    assert columns["declared_roi_pixel_contract_name"] == "orange_mono_pynvvc_luma_hybrid_uint8_v1"
    # The same encoder record on its own is a recorded constant-QP source.
    del attrs["source_crop_compression"]
    alone = catalog.crop_compression_columns(attrs)
    assert (alone["crop_source_compression_status"], alone["crop_source_compression_kind"], alone["crop_source_compression_qp"]) == (
        "recorded", "constant_qp", 29,
    )


def test_subject_shape_point_convention_table_matches_the_publication_profiles():
    from fisheye.shared import mask_geometry
    from fisheye.shared import subject_shape_coordinate_publication as publication

    raster = mask_geometry.STORED_POINT_CONVENTION_RASTER_INDEX
    edge = mask_geometry.STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE
    assert catalog.SUBJECT_SHAPE_METHOD_POINT_CONVENTION == {
        publication.CANONICAL_SUBJECT_SHAPE_METHOD: raster,
        publication.CANONICAL_SUBJECT_SHAPE_BUNDLE_METHOD: raster,
        publication.CANONICAL_SUBJECT_SHAPE_BUNDLE_EDGE_METHOD: edge,
    }
    assert publication.subject_shape_bundle_edge_maintained_profile_record()[
        publication.SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR
    ] == edge
    assert (
        catalog.SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR
        == publication.SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR
    )
    # The profile records themselves pass the catalogue's cross-check.
    assert catalog.subject_shape_point_convention(
        publication.subject_shape_bundle_edge_maintained_profile_record()
    ) == edge
    assert catalog.subject_shape_point_convention(
        publication.subject_shape_bundle_maintained_profile_record()
    ) == raster
