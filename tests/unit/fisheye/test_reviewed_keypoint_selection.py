"""Training preparation chooses reviewed keypoint runs by skeleton, from the zarr.

A training zarr may hold several skeletons and several versions of one. The
selection takes the one run of the requested skeleton in the requested review
state, lists only its usable rows, and refuses to guess between two matches.
"""

import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
import zarr

from fisheye.shared.keypoint_origin import keypoint_origin_codebook
from fisheye.training.reviewed_keypoint_selection import (
    STORED_CROP_ONLY,
    ReviewedKeypointSelectionError,
    build_reviewed_run_selection,
    select_reviewed_keypoint_run,
    summarize_refined_keypoint_runs,
)
from fisheye.utils import list_reviewed_keypoint_training_rows as listing

TAIL = "pose_skel_tail_test_v1"
HEAD = "pose_skel_head_test_v1"
TAIL_LABELS = ["head", "tail_base", "tail_tip"]
HEAD_LABELS = ["eye_left", "eye_right"]


def _open(path, mode="r"):
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _add_crop(root, name, rows, *, anchored=False, size=(8, 8)):
    crop = root.require_group("crop_runs").create_group(name)
    crop["roi_images"] = np.zeros((rows, *size), dtype=np.uint8)
    crop["frame_indices"] = np.arange(rows, dtype=np.int64) * 10
    if anchored:
        root.attrs.update(width=100, height=100)
        crop["roi_coordinates_full"] = np.tile(
            np.array([[5, 7]], dtype=np.int32), (rows, 1)
        )
        crop["source_acquisition_frame_index"] = np.arange(rows, dtype=np.int64) + 500
        crop["source_crop_video_frame_indices"] = np.arange(rows, dtype=np.int64) + 500
        crop["pixel_source_codes"] = np.array([0, 1] * rows, dtype=np.uint8)[:rows]
        crop.attrs.update(
            pixel_source_code_map={
                "0": "acquisition_crop_video_lossless",
                "1": "sampled_images_full_fallback",
            },
            acquisition_crop_video_path="/recordings/rec/crop.mp4",
            source_pixel_range="0_255",
        )
    else:
        crop.attrs.update(frame_index_domain="legacy_training_sample_row")
    return crop


def _add_run(
    root,
    name,
    *,
    crop,
    skeleton=TAIL,
    labels=TAIL_LABELS,
    state=None,
    intended_use="training",
    usable=(True, True, False),
    origin_names=("missing", "manual", "mask_derived"),
    origins=None,
    points=None,
):
    rows, count = len(usable), len(labels)
    group = root.require_group("refined_keypoints_runs").create_group(name)
    values = (
        np.arange(rows * count * 2, dtype=np.float64).reshape(rows, count, 2)
        if points is None
        else np.asarray(points, dtype=np.float64)
    )
    group["keypoints_roi"] = values
    group["usable_keypoints"] = np.asarray(usable, dtype=bool)
    group.attrs.update(
        skeleton_id=skeleton,
        keypoint_labels=list(labels),
        kpt_shape=[count, 2],
        source_crop_run=crop,
    )
    if origin_names is not None:
        codebook = keypoint_origin_codebook(*origin_names)
        group.attrs["keypoint_origin_codes"] = codebook
        group["keypoint_origin"] = (
            np.full((rows, count), codebook["manual"], dtype=np.int8)
            if origins is None
            else np.asarray(origins, dtype=np.int8)
        )
        group["keypoint_manual_edit"] = np.asarray(group["keypoint_origin"][:]) == 3
    if state is not None:
        # Test fixture only: production code writes this through
        # fisheye.shared.keypoint_review_state.write_keypoint_review_status.
        group.attrs["keypoint_review_status"] = {
            "state": state,
            "intended_use": intended_use,
            "reviewer": "tester",
        }
    return group


@pytest.fixture
def training_zarr(tmp_path):
    """One zarr with an approved run of each of two skeletons, plus versions."""

    path = tmp_path / "rec_training.zarr"
    root = _open(path, mode="w")
    root.attrs.update(recording_id="rec", zarr_use="training")
    _add_crop(root, "crop_tail", 3)
    _add_crop(root, "crop_head", 3)
    _add_run(root, "head_v1", crop="crop_head", skeleton=HEAD, labels=HEAD_LABELS, state="approved")
    _add_run(root, "tail_v1", crop="crop_tail", state="needs_review")
    _add_run(root, "tail_v2", crop="crop_tail", state="approved")
    _add_run(root, "tail_v3", crop="crop_tail")  # Newest version, never reviewed.
    return path


def test_selects_the_approved_run_of_the_requested_skeleton(training_zarr):
    root = _open(training_zarr)
    chosen, of_skeleton = select_reviewed_keypoint_run(root, skeleton_id=TAIL)
    assert chosen.run_name == "tail_v2"
    assert [run.run_name for run in of_skeleton] == ["tail_v1", "tail_v2", "tail_v3"]
    other, _ = select_reviewed_keypoint_run(root, skeleton_id=HEAD)
    assert other.run_name == "head_v1"
    assert len(summarize_refined_keypoint_runs(root)) == 4


def test_no_matching_run_selects_nothing(training_zarr):
    root = _open(training_zarr)
    chosen, of_skeleton = select_reviewed_keypoint_run(
        root, skeleton_id=TAIL, review_state="rejected"
    )
    assert chosen is None and len(of_skeleton) == 3
    assert select_reviewed_keypoint_run(root, skeleton_id="absent") == (None, [])
    wrong_use, _ = select_reviewed_keypoint_run(
        root, skeleton_id=TAIL, intended_use="analysis"
    )
    assert wrong_use is None


def test_two_approved_runs_of_one_skeleton_are_refused(training_zarr):
    root = _open(training_zarr, mode="r+")
    _add_run(root, "tail_v4", crop="crop_tail", state="approved")
    with pytest.raises(ReviewedKeypointSelectionError, match="tail_v2, tail_v4"):
        select_reviewed_keypoint_run(_open(training_zarr), skeleton_id=TAIL)


def test_unknown_review_state_is_refused(training_zarr):
    with pytest.raises(ValueError, match="Unsupported keypoint review state"):
        select_reviewed_keypoint_run(
            _open(training_zarr), skeleton_id=TAIL, review_state="done"
        )


def test_lists_only_usable_rows_with_point_origins(training_zarr):
    root = _open(training_zarr)
    chosen, _ = select_reviewed_keypoint_run(root, skeleton_id=TAIL)
    selection = build_reviewed_run_selection(
        root, zarr_path=training_zarr, run=chosen, dataset_id="rec:z1"
    )
    record, rows, points = selection["run"], selection["rows"], selection["points"]
    assert rows["row_index"] == [0, 1]
    assert record["row_count"] == 3 and record["usable_row_count"] == 2
    assert record["crop_anchoring"] == "unanchored"
    assert record["crop_size_hw"] == [8, 8]
    assert record["review_status"]["state"] == "approved"
    assert record["keypoint_origin_codes"] == {"missing": 0, "mask_derived": 2, "manual": 3}
    # Crop-only rows name no other pixel source and no acquisition frame.
    assert set(rows["pixel_source"]) == {STORED_CROP_ONLY}
    assert rows["acquisition_frame_index"] == [None, None]
    assert rows["frame_index"] == [0, 10]
    assert rows["frame_index_domain"] == ["legacy_training_sample_row"] * 2
    assert points["bodypart"] == TAIL_LABELS * 2
    assert points["x"][:3] == [0.0, 2.0, 4.0] and points["y"][:3] == [1.0, 3.0, 5.0]
    assert set(points["origin"]) == {"manual"}
    assert record["origin_counts_usable_rows"] == {"manual": 6}


def test_not_visible_point_stays_distinct_from_a_point_nobody_placed(tmp_path):
    path = tmp_path / "cand_training.zarr"
    root = _open(path, mode="w")
    _add_crop(root, "crop", 2, anchored=True)
    points = np.arange(12, dtype=np.float64).reshape(2, 3, 2)
    points[0, 1] = np.nan  # Marked not visible by a person.
    points[1, 2] = np.nan  # Never placed.
    _add_run(
        root,
        "cand",
        crop="crop",
        state="approved",
        usable=(True, True),
        origin_names=("missing", "manual", "model_prediction", "manual_not_visible"),
        origins=[[5, 6, 3], [5, 5, 0]],
        points=points,
    )
    root = _open(path)
    chosen, _ = select_reviewed_keypoint_run(root, skeleton_id=TAIL)
    selection = build_reviewed_run_selection(root, zarr_path=path, run=chosen)
    points_out, rows, record = selection["points"], selection["rows"], selection["run"]
    assert points_out["origin"] == [
        "model_prediction", "manual_not_visible", "manual",
        "model_prediction", "model_prediction", "missing",
    ]
    assert points_out["x"][1] is None and points_out["x"][5] is None
    assert points_out["manual_edit"] == [False, False, True, False, False, False]
    # Only the never-placed point counts as unplaced.
    assert record["usable_rows_with_unplaced_points"] == 1
    assert record["crop_anchoring"] == "anchored"
    assert rows["acquisition_frame_index"] == [500, 501]
    assert rows["crop_video_frame_index"] == [500, 501]
    assert rows["pixel_source"] == [
        "acquisition_crop_video_lossless", "sampled_images_full_fallback",
    ]
    assert (rows["roi_origin_x"], rows["roi_origin_y"]) == ([5, 5], [7, 7])
    assert record["acquisition_crop_video_path"] == "/recordings/rec/crop.mp4"
    assert record["pixel_declarations"]["crop_run"] == {"source_pixel_range": "0_255"}


def test_run_without_origin_arrays_lists_points_without_origin(tmp_path):
    path = tmp_path / "plain_training.zarr"
    root = _open(path, mode="w")
    _add_crop(root, "crop", 3)
    _add_run(root, "plain", crop="crop", state="approved", origin_names=None)
    root = _open(path)
    chosen, _ = select_reviewed_keypoint_run(root, skeleton_id=TAIL)
    selection = build_reviewed_run_selection(root, zarr_path=path, run=chosen)
    assert set(selection["points"]["origin"]) == {None}
    assert selection["run"]["keypoint_origin_codes"] is None


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda g: g["keypoint_origin"].__setitem__((0, 0), 5), "does not declare"),
        (
            lambda g: g.attrs.update(keypoint_origin_codes={"missing": 0, "manual": 4}),
            "not in the shared keypoint origin codebook",
        ),
        (lambda g: g.attrs.update(source_crop_run="absent"), "missing or has no roi_images"),
        (lambda g: g.attrs.update(keypoint_labels=["only_one"]), "keypoint labels"),
    ],
    ids=["undeclared_origin_value", "noncanonical_codebook", "missing_crop", "label_count"],
)
def test_inconsistent_chosen_run_is_refused(training_zarr, mutate, message):
    mutate(_open(training_zarr, mode="r+")["refined_keypoints_runs/tail_v2"])
    root = _open(training_zarr)
    chosen, _ = select_reviewed_keypoint_run(root, skeleton_id=TAIL)
    with pytest.raises(ReviewedKeypointSelectionError, match=message):
        build_reviewed_run_selection(root, zarr_path=training_zarr, run=chosen)


def _registry(tmp_path, entries):
    path = tmp_path / "registry.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE datasets (dataset_id TEXT, zarr_path TEXT, zarr_use TEXT)")
    conn.executemany("INSERT INTO datasets VALUES (?, ?, ?)", entries)
    conn.commit()
    conn.close()
    return path


def test_command_reads_the_registry_read_only_and_writes_the_tables(
    training_zarr, tmp_path, capsys
):
    waiting = tmp_path / "waiting_training.zarr"
    root = _open(waiting, mode="w")
    _add_crop(root, "crop", 3)
    _add_run(root, "tail_v1", crop="crop", state="needs_review")
    registry = _registry(
        tmp_path,
        [
            ("rec:z1", str(training_zarr), "training"),
            ("rec:z1_dup", str(training_zarr), "training"),
            ("wait:z1", str(waiting), "recovered_training"),
            ("gone:z1", str(tmp_path / "gone_training.zarr"), "training"),
            ("ana:z1", str(tmp_path / "rec_analysis.zarr"), "analysis"),
        ],
    )
    before = hashlib.sha256(registry.read_bytes()).hexdigest()
    out_dir = tmp_path / "out"
    code = listing.main(
        ["--skeleton-id", TAIL, "--registry", str(registry), "--out-dir", str(out_dir)]
    )
    assert code == 0
    assert hashlib.sha256(registry.read_bytes()).hexdigest() == before
    manifest = json.loads((out_dir / "selection.json").read_text())
    assert manifest["schema_id"] == "palette.training.reviewed_keypoint_selection"
    assert [run["refined_run"] for run in manifest["runs"]] == ["tail_v2"]
    assert manifest["runs"][0]["dataset_ids"] == ["rec:z1", "rec:z1_dup"]
    assert [run["refined_run"] for run in manifest["runs"][0]["other_runs_with_skeleton"]] == [
        "tail_v1", "tail_v3",
    ]
    assert [entry["zarr_path"] for entry in manifest["not_selected"]] == [str(waiting)]
    assert manifest["not_selected"][0]["runs_with_skeleton"][0]["review_state"] == "needs_review"
    assert [entry["dataset_ids"] for entry in manifest["missing_zarrs"]] == [["gone:z1"]]
    rows = pd.read_parquet(out_dir / "rows.parquet")
    points = pd.read_parquet(out_dir / "points.parquet")
    assert rows["row_index"].tolist() == [0, 1] and len(points) == 6
    assert rows["acquisition_frame_index"].isna().all()
    assert points["origin"].unique().tolist() == ["manual"]
    # A second run refuses to replace the files unless asked to.
    assert listing.main(
        ["--skeleton-id", TAIL, "--registry", str(registry), "--out-dir", str(out_dir)]
    ) == 2
    assert "already holds" in capsys.readouterr().err


def test_command_writes_nothing_when_a_zarr_is_ambiguous(training_zarr, tmp_path, capsys):
    _add_run(_open(training_zarr, mode="r+"), "tail_v4", crop="crop_tail", state="approved")
    out_dir = tmp_path / "out"
    code = listing.main(
        ["--skeleton-id", TAIL, "--zarr", str(training_zarr), "--out-dir", str(out_dir)]
    )
    assert code == 2
    assert not out_dir.exists()
    err = capsys.readouterr().err
    assert "tail_v2, tail_v4" in err and "Nothing was written" in err


def test_command_fails_when_no_run_is_selected(training_zarr, tmp_path):
    out_dir = tmp_path / "out"
    code = listing.main(
        ["--skeleton-id", "absent", "--zarr", str(training_zarr), "--out-dir", str(out_dir)]
    )
    assert code == 2 and not out_dir.exists()


def _selection_with_code_map(tmp_path, *, version, code_map):
    path = tmp_path / f"v{version}_training.zarr"
    root = _open(path, mode="w")
    crop = _add_crop(root, "crop", 2, anchored=True)
    crop.attrs["pixel_source_code_map"] = code_map
    if version is not None:
        crop.attrs["pixel_source_code_map_version"] = version
    points = np.arange(12, dtype=np.float64).reshape(2, 3, 2)
    _add_run(root, "cand", crop="crop", state="approved", usable=(True, True),
             origin_names=("missing", "manual", "model_prediction", "manual_not_visible"),
             origins=[[5, 6, 3], [5, 5, 0]], points=points)
    root = _open(path)
    chosen, _ = select_reviewed_keypoint_run(root, skeleton_id=TAIL)
    return build_reviewed_run_selection(root, zarr_path=path, run=chosen)


def test_both_code_map_versions_list_rows_and_an_unknown_one_is_refused(tmp_path):
    v1 = _selection_with_code_map(
        tmp_path, version=None,
        code_map={"0": "acquisition_crop_video_lossless", "1": "sampled_images_full_fallback"},
    )
    v2 = _selection_with_code_map(
        tmp_path, version=2,
        code_map={"0": "acquisition_crop_video", "1": "sampled_images_full_fallback"},
    )
    # The same codes, each version's own labels; a v1 record is unchanged.
    assert v1["rows"]["pixel_source"] == ["acquisition_crop_video_lossless", "sampled_images_full_fallback"]
    assert v2["rows"]["pixel_source"] == ["acquisition_crop_video", "sampled_images_full_fallback"]
    assert "pixel_source_code_map_version" not in v1["run"]
    assert v2["run"]["pixel_source_code_map_version"] == 2
    with pytest.raises(ReviewedKeypointSelectionError, match="pixel_source_code_map_version 3"):
        _selection_with_code_map(
            tmp_path, version=3,
            code_map={"0": "acquisition_crop_video", "1": "sampled_images_full_fallback"},
        )
