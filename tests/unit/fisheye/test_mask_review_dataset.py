"""Preserve source identity and review semantics in small mask-review exports."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.training.mask_review_dataset import (
    build_dataset,
    plan_dataset,
    validate_dataset,
)
from fisheye.shared.zarr_run_completion import mark_run_complete, mark_run_started


def _make_source(path, frames):
    frames = np.asarray(frames, dtype=np.int64)
    n = len(frames)
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs.update(recording_id="recording-a", zarr_purpose="training")
    crop = root.create_group("crop_runs/crop")
    crop.attrs.update(
        crop_storage_mode="materialized", roi_size=[32, 32], width=128, height=128
    )
    detection_source = np.asarray([1, 2] * n, dtype=np.int8)[:n]
    for name, data in {
        "roi_images": np.arange(n * 32 * 32, dtype=np.uint8).reshape(n, 32, 32),
        "frame_indices": frames,
        "frame_counts": np.bincount(frames),
        "source_recording_frame_ids": frames + 1,
        "roi_coordinates_full": np.asarray(
            [[i, i + 10] for i in range(n)], dtype=np.int32
        ),
        "source_crop_xywh": np.asarray(
            [[i, i + 10, 32, 32] for i in range(n)], dtype=np.float32
        ),
        "detection_source": detection_source,
    }.items():
        crop.create_array(name, data=data)
    masks = np.zeros((n, 1, 32, 32), dtype=np.uint8)
    masks[:, 0, 8:20, 10:21] = 1
    masks[2, 0, 4:8, 9:16] = 1
    mask = root.create_group("subject_mask_runs/raw")
    mask.attrs.update(
        source_crop_run="crop", mask_labels=["subject_body"], method="fixture"
    )
    for name, data in {
        "masks_roi": masks,
        "available_channels": np.asarray([True]),
        "source_crop_row_ids": np.arange(n, dtype=np.int64),
        "frame_indices": frames,
        "detection_source": detection_source,
    }.items():
        mask.create_array(name, data=data)
    mark_run_started(mask, run_name="raw", stage="subject_mask")
    mark_run_complete(mask, parent_group=root["subject_mask_runs"], run_name="raw")
    return path


@pytest.fixture
def source(tmp_path):
    return _make_source(tmp_path / "source.zarr", [11, 19, 41, 73, 89])


def plan(source):
    return plan_dataset(source, count=3, subject_run="raw", pixel_policy="cached")


def test_plan_refuses_wrong_source_join(source):
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root["subject_mask_runs/raw/frame_indices"][2] = 42
    with pytest.raises(ValueError, match="frame"):
        plan(source)


def test_build_preserves_pixels_rows_and_opens_unpatched_editor(source, tmp_path):
    from fisheye.labeling.web_runtimes import _get_subject_mask_runtime

    p = plan(source)
    output = tmp_path / "review.zarr"
    result = build_dataset(p, output)
    assert validate_dataset(output)["row_count"] == 3
    r = zarr.open_group(str(output), mode="r", use_consolidated=False)
    original = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert r.attrs["recording_id"] == "recording-a"
    assert r.attrs["stage_selector_eligible"] is False
    assert r.attrs["training_artifact_status"] == "review_active"
    # The store-level flag of the v1 stores is gone: that name means a
    # per-row keypoint flag elsewhere in Palette.
    assert "training_eligible" not in r.attrs
    assert r["crop_runs/review_crops/frame_indices"][:].tolist() == [11, 41, 89]
    np.testing.assert_array_equal(
        r["subject_mask_runs/review_seeds/masks_roi"][:],
        original["subject_mask_runs/raw/masks_roi"][[0, 2, 4]],
    )
    task = result["tasks"][0]
    state = SimpleNamespace(
        subject_mask_sessions={}, config=SimpleNamespace(background_apply_effects=False)
    )
    runtime = _get_subject_mask_runtime(
        state, {**task, "session_id": "test", "user": "reviewer"}
    )
    assert runtime.roi_indices.tolist() == [0, 1, 2]
    assert runtime.component_name == "subject_body"
    assert (
        runtime.refined.group.attrs["component_review_statuses"]["subject_body"][
            "state"
        ]
        == "pending"
    )
    from fisheye.tune.refined_subject_mask_review import save_refined_subject_roi

    before = np.asarray(original["subject_mask_runs/raw/masks_roi"][:])
    edited = np.asarray(runtime.refined.group["masks_roi"][0])
    edited[0, 1, 1] = 1
    save_refined_subject_roi(
        source=runtime.source,
        refined=runtime.refined,
        roi_idx=0,
        edited_masks=edited,
        component_names=["subject_body"],
    )
    np.testing.assert_array_equal(runtime.refined.group["masks_roi"][0], edited)
    np.testing.assert_array_equal(
        original["subject_mask_runs/raw/masks_roi"][:], before
    )
    assert validate_dataset(output)["seed_payloads_valid"]
    from fisheye.labeling.web_manifests import _parse_task_manifest
    import json

    manifest = tmp_path / "tasks.json"
    manifest.write_text(json.dumps({"tasks": result["tasks"]}))
    assert _parse_task_manifest(str(manifest))[0]["task_id"] == task["task_id"]
    with pytest.raises(FileExistsError):
        build_dataset(p, output)


def test_stale_plan_is_rejected_before_destination_write(source, tmp_path):
    p = plan(source)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root["subject_mask_runs/raw"].attrs["changed"] = True
    output = tmp_path / "review.zarr"
    with pytest.raises(ValueError, match="changed"):
        build_dataset(p, output)
    assert not output.exists()


def test_tampered_plan_is_rejected(source, tmp_path):
    p = plan(source)
    p["rows"][0]["source_mask_row"] = 99
    with pytest.raises(ValueError, match="digest"):
        build_dataset(p, tmp_path / "review.zarr")


def test_failed_pixel_read_does_not_publish(source, tmp_path, monkeypatch):
    from fisheye.shared.crop_image_source import CropImageSource

    p = plan(source)

    def broken(*args, **kwargs):
        raise RuntimeError("test decoder failure")

    monkeypatch.setattr(CropImageSource, "read_indices", broken)
    output = tmp_path / "review.zarr"
    with pytest.raises(RuntimeError, match="decoder"):
        build_dataset(p, output)
    assert not output.exists()


def test_tampered_payload_fails_validation(source, tmp_path):
    output = tmp_path / "review.zarr"
    build_dataset(plan(source), output)
    root = zarr.open_group(str(output), mode="a", use_consolidated=False)
    root["crop_runs/review_crops/roi_images"][0, 0, 0] = 255
    with pytest.raises(ValueError, match="digest"):
        validate_dataset(output)


@pytest.mark.parametrize("acquisition_domain", [False, True])
def test_full_frames_pose_and_masks_share_compact_frame_axis(
    source, tmp_path, acquisition_domain
):
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    raw_video = root.create_group("raw_video")
    raw_video.attrs["source_video_path"] = str(tmp_path / "original.mp4")
    images = np.arange(100 * 128 * 128, dtype=np.uint8).reshape(100, 128, 128)
    raw_video.create_array("images_full", data=images, chunks=(1, 128, 128))
    raw_video.create_array(
        "original_frame_indices", data=np.arange(100, dtype=np.int64) + 1000
    )
    pose = root.create_group("keypoints_runs/pose")
    pose.attrs.update(source_crop_run="crop", keypoint_labels=["snout", "tail"])
    pose.create_array("source_crop_row_ids", data=np.arange(5, dtype=np.int64))
    pose.create_array(
        "frame_indices", data=np.asarray([11, 19, 41, 73, 89], dtype=np.int64)
    )
    pose.create_array(
        "keypoints_roi", data=np.arange(20, dtype=np.float32).reshape(5, 2, 2)
    )
    pose.create_array("keypoint_valid", data=np.ones((5, 2), dtype=bool))
    mark_run_started(pose, run_name="pose", stage="keypoints")
    mark_run_complete(pose, parent_group=root["keypoints_runs"], run_name="pose")
    if acquisition_domain:
        acquired = np.asarray([1011, 1019, 1041, 1073, 1089], dtype=np.int64)
        root["crop_runs/crop/frame_indices"][:] = acquired
        root["crop_runs/crop"].create_array(
            "frame_counts", data=np.bincount(acquired), overwrite=True
        )
        root["crop_runs/crop"].create_array("source_frame_indices", data=acquired)
        root["subject_mask_runs/raw/frame_indices"][:] = acquired
        pose["frame_indices"][:] = acquired
    p = plan_dataset(
        source, count=3, subject_run="raw", mode="uniform", include_full_frames=True
    )
    out = tmp_path / "full.zarr"
    result = build_dataset(p, out)
    r = zarr.open_group(str(out), mode="r", use_consolidated=False)
    np.testing.assert_array_equal(r["raw_video/images_full"][:], images[[11, 41, 89]])
    assert r["raw_video/original_frame_indices"][:].tolist() == [1011, 1041, 1089]
    assert r["crop_runs/review_crops/frame_indices"][:].tolist() == [0, 1, 2]
    assert r["crop_runs/review_crops/frame_counts"][:].tolist() == [1, 1, 1]
    assert r["subject_mask_runs/review_seeds/frame_indices"][:].tolist() == [0, 1, 2]
    assert r["keypoints_runs/review_pose/frame_indices"][:].tolist() == [0, 1, 2]
    assert r["crop_runs/review_crops/source_frame_indices"][:].tolist() == [
        1011,
        1041,
        1089,
    ]
    np.testing.assert_array_equal(
        r["keypoints_runs/review_pose/keypoints_roi"][:],
        pose["keypoints_roi"][[0, 2, 4]],
    )
    assert result["dataset_chain"]["full_frames"] == "self_contained"


def test_swim_bout_mode_refuses_missing_evidence(source):
    with pytest.raises(ValueError, match="swim bouts"):
        plan_dataset(source, count=3, subject_run="raw", mode="swim-bouts")


def test_incomplete_source_is_rejected(source):
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root["subject_mask_runs/raw"].attrs["palette_run_completion_status"] = "running"
    with pytest.raises(ValueError, match="complete"):
        plan(source)


def test_selected_geometry_payload_change_refuses_plan(source, tmp_path):
    p = plan(source)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root["crop_runs/crop/roi_coordinates_full"][0, 0] += 1
    with pytest.raises(ValueError, match="crop payload changed"):
        build_dataset(p, tmp_path / "changed.zarr")


def test_confidence_uses_foreground_pixels(source):
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    raw = root["subject_mask_runs/raw"]
    masks = np.asarray(raw["masks_roi"][:])
    probs = (masks * 250).astype(np.uint8)
    probs[4, 0][masks[4, 0].astype(bool)] = 130
    raw.create_array("mask_probs_roi", data=probs)
    raw.attrs["probabilities_encoding"] = "linear_uint8_0_255"
    p = plan_dataset(source, count=4, subject_run="raw")
    picked = [r for r in p["rows"] if r["reason"] == "low_foreground_confidence"]
    assert [r["source_mask_row"] for r in picked] == [4]
    assert picked[0]["metrics"]["foreground_mean_probability"] == pytest.approx(
        130 / 255
    )


def _add_anatomy_source(source):
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    order = np.asarray([2, 0, 4, 1, 3])
    group = root.create_group("refined_subject_masks_runs/anatomy")
    labels = ["subject_body", "eye_left", "eye_right", "swim_bladder"]
    group.attrs.update(
        source_crop_run="crop", source_subject_mask_run="raw", mask_labels=labels
    )
    masks = np.zeros((5, 4, 32, 32), dtype=np.uint8)
    masks[:, 0] = root["subject_mask_runs/raw/masks_roi"][:, 0]
    for row in range(5):
        masks[row, 1, 5:8, 5 + row : 8 + row] = 1
        masks[row, 2, 5:8, 21 - row : 24 - row] = 1
        masks[row, 3, 15:19, 13:17] = 1
    group.create_array("masks_roi", data=masks[order])
    group.create_array("available_channels", data=np.ones(4, dtype=bool))
    group.create_array("source_crop_row_ids", data=order)
    group.create_array(
        "frame_indices", data=root["crop_runs/crop/frame_indices"][:][order]
    )
    mark_run_started(group, run_name="anatomy", stage="refine_subject_masks")
    mark_run_complete(
        group, parent_group=root["refined_subject_masks_runs"], run_name="anatomy"
    )
    return masks


def test_add_anatomy_preserves_existing_body_edits_and_source_row_join(
    source, tmp_path
):
    from fisheye.training.mask_review_components import add_anatomy_review_components

    masks = _add_anatomy_source(source)
    output = tmp_path / "with_anatomy.zarr"
    build_dataset(plan(source), output)
    root = zarr.open_group(str(output), mode="a", use_consolidated=False)
    body = root["refined_subject_masks_runs/review_masks"]
    body["masks_roi"][0, 0, 1, 1] = 1
    body.attrs["edit_revision"] = 7
    before = np.asarray(body["masks_roi"][:])
    attrs_before = dict(body.attrs)
    seed_before = dict(root.attrs["seed_payload_evidence"])
    report = add_anatomy_review_components(output)
    root = zarr.open_group(str(output), mode="r", use_consolidated=False)
    np.testing.assert_array_equal(
        root["refined_subject_masks_runs/review_masks/masks_roi"][:], before
    )
    assert dict(root["refined_subject_masks_runs/review_masks"].attrs) == attrs_before
    assert {
        k: root.attrs["seed_payload_evidence"][k] for k in seed_before
    } == seed_before
    added = root["refined_subject_masks_runs/review_anatomy_masks"]
    np.testing.assert_array_equal(added["masks_roi"][:], masks[[0, 2, 4], 1:])
    assert added.attrs["mask_labels"] == ["eye_left", "eye_right", "swim_bladder"]
    assert all(
        v["state"] == "pending"
        for v in added.attrs["component_review_statuses"].values()
    )
    assert [t["component_name"] for t in report["tasks"]] == [
        "eye_left",
        "eye_right",
        "swim_bladder",
    ]
    assert validate_dataset(output)["seed_payloads_valid"]
    with pytest.raises(FileExistsError):
        add_anatomy_review_components(output)


def test_add_anatomy_refuses_wrong_source_frame_without_changing_dataset(
    source, tmp_path
):
    from fisheye.training.mask_review_components import add_anatomy_review_components

    _add_anatomy_source(source)
    output = tmp_path / "bad_anatomy.zarr"
    build_dataset(plan(source), output)
    upstream = zarr.open_group(str(source), mode="a", use_consolidated=False)
    upstream["refined_subject_masks_runs/anatomy/frame_indices"][0] = 999
    with pytest.raises(ValueError, match="frame"):
        add_anatomy_review_components(output)
    root = zarr.open_group(str(output), mode="r", use_consolidated=False)
    assert "review_anatomy_masks" not in root["refined_subject_masks_runs"]
    assert "review_anatomy_seeds" not in root["subject_mask_runs"]
    assert validate_dataset(output)["seed_payloads_valid"]


def test_add_anatomy_refuses_unavailable_components(source, tmp_path):
    from fisheye.training.mask_review_components import add_anatomy_review_components

    _add_anatomy_source(source)
    output = tmp_path / "missing_eye.zarr"
    build_dataset(plan(source), output)
    upstream = zarr.open_group(str(source), mode="a", use_consolidated=False)
    upstream["refined_subject_masks_runs/anatomy/available_channels"][1] = False
    with pytest.raises(ValueError, match="unavailable"):
        add_anatomy_review_components(output)
    root = zarr.open_group(str(output), mode="r", use_consolidated=False)
    assert "review_anatomy_seeds" not in root["subject_mask_runs"]
    assert validate_dataset(output)["seed_payloads_valid"]


def test_add_anatomy_failed_install_rolls_back_only_added_groups(
    source, tmp_path, monkeypatch
):
    from fisheye.training import mask_review_components as extension

    _add_anatomy_source(source)
    output = tmp_path / "rollback.zarr"
    build_dataset(plan(source), output)
    root = zarr.open_group(str(output), mode="r", use_consolidated=False)
    original_attrs = dict(root.attrs)
    original_body = np.asarray(
        root["refined_subject_masks_runs/review_masks/masks_roi"][:]
    )
    rename = extension.os.rename

    def fail_second_rename(src, dst):
        if Path(dst).name == extension.ANATOMY_MASKS:
            raise OSError("injected second rename failure")
        return rename(src, dst)

    monkeypatch.setattr(extension.os, "rename", fail_second_rename)
    with pytest.raises(OSError, match="injected"):
        extension.add_anatomy_review_components(output)
    fresh = zarr.open_group(str(output), mode="r", use_consolidated=False)
    assert dict(fresh.attrs) == original_attrs
    assert "review_anatomy_seeds" not in fresh["subject_mask_runs"]
    assert "review_anatomy_masks" not in fresh["refined_subject_masks_runs"]
    np.testing.assert_array_equal(
        fresh["refined_subject_masks_runs/review_masks/masks_roi"][:], original_body
    )
    assert validate_dataset(output)["seed_payloads_valid"]


def test_plan_embeds_the_selection_record_it_was_made_from(source):
    from fisheye.labeling.selection.record import validate_selection_record

    p = plan(source)
    assert p["schema"] == "palette.mask_review_dataset.v2"
    record = validate_selection_record(p["selection_record"])
    assert record["policy"]["policy_id"] == "mask_mixed_with_full_bouts_v1"
    assert [row["source_row"] for row in record["rows"]] == [
        row["source_mask_row"] for row in p["rows"]
    ]
    # One picker: the rows and reasons are the selection package's, unchanged.
    assert [(row["source_mask_row"], row["reason"]) for row in p["rows"]] == [
        (0, "temporal_coverage"),
        (2, "mask_area_outlier"),
        (4, "temporal_coverage"),
    ]
    assert p["source"]["subject_run"] == record["source"]["subject_run"] == "raw"
    # Planning the same source again gives the same plan digest and task id,
    # even though the record's creation time differs.
    again = plan(source)
    assert (
        again["selection_record"]["provenance"]
        is not p["selection_record"]["provenance"]
    )
    assert again["plan_digest"] == p["plan_digest"]
    uniform = plan_dataset(
        source, count=3, subject_run="raw", pixel_policy="cached", mode="uniform"
    )
    assert {row["reason"] for row in uniform["rows"]} == {"temporal_coverage"}


def test_a_changed_selection_record_is_refused_even_with_a_matching_plan_digest(
    source, tmp_path
):
    from fisheye.training.mask_review_dataset import plan_digest

    p = plan(source)
    p["selection_record"]["rows"][0]["reason"] = "swim_bout"
    p["plan_digest"] = plan_digest(p)
    output = tmp_path / "review.zarr"
    with pytest.raises(ValueError, match="Selection record digest mismatch"):
        build_dataset(p, output)
    assert not output.exists()


def _bouts(*rows, digest="a"):
    from fisheye.labeling.selection.swim_bout_rows import SwimBoutTable

    return SwimBoutTable(
        bouts=np.asarray(
            list(rows),
            dtype=[
                ("bout_id", "i4"),
                ("start_frame", "i8"),
                ("peak_frame", "i8"),
                ("end_frame", "i8"),
                ("gap_censored", "?"),
            ],
        ),
        # The real reader digests the bout table; staleness is judged on that.
        provenance={"run": "fixture_bouts", "bout_table_digest": digest},
    )


def test_whole_swim_bouts_reach_the_review_store_frame_for_frame(tmp_path, monkeypatch):
    from fisheye.labeling.selection import mask_plan
    from fisheye.training import mask_review_dataset

    frames = np.arange(200, 230)
    path = _make_source(tmp_path / "bouts_training.zarr", frames)
    table = _bouts(
        (1, 201, 203, 206, False),
        (2, 208, 210, 213, False),
        (3, 215, 217, 220, False),
        (4, 222, 224, 227, False),
    )
    monkeypatch.setattr(mask_plan, "load_swim_bout_table", lambda root, f: table)
    monkeypatch.setattr(
        mask_review_dataset, "load_swim_bout_table", lambda root, f: table
    )
    p = plan_dataset(path, count=6, subject_run="raw", pixel_policy="cached")
    whole = [row for row in p["rows"] if row["reason"] == "full_swim_bout"]
    # Bouts 2 and 3, every frame, on top of the six requested rows.
    assert [row["source_frame"] for row in whole] == [
        *range(208, 214),
        *range(215, 221),
    ]
    assert len(p["rows"]) == 6 + 12

    output = tmp_path / "review.zarr"
    result = build_dataset(p, output)
    store = zarr.open_group(str(output), mode="r", use_consolidated=False)
    stored_frames = store["crop_runs/review_crops/frame_indices"][:].tolist()
    assert stored_frames == [row["source_frame"] for row in p["rows"]]
    assert set(range(208, 214)) <= set(stored_frames)
    assert (
        store.attrs["plan"]["selection_record"]["selection_digest"]
        == (p["selection_record"]["selection_digest"])
    )
    assert result["tasks"][0]["scope"]["selection"] == {
        "schema_id": "palette.labeling.row_selection",
        "selection_digest": p["selection_record"]["selection_digest"],
        "zarr_attr": "plan",
    }

    # Bout evidence that changed after planning stops a second build.
    changed = _bouts((1, 201, 203, 206, False), digest="b")
    monkeypatch.setattr(
        mask_review_dataset, "load_swim_bout_table", lambda root, f: changed
    )
    with pytest.raises(ValueError, match="swim-bout evidence changed"):
        build_dataset(p, tmp_path / "second.zarr")
    assert not (tmp_path / "second.zarr").exists()


def test_october_v1_stores_still_validate_and_unknown_schemas_do_not(source, tmp_path):
    output = tmp_path / "review.zarr"
    build_dataset(plan(source), output)
    root = zarr.open_group(str(output), mode="a", use_consolidated=False)
    assert root.attrs["mask_review_dataset_schema"] == "palette.mask_review_dataset.v2"
    assert validate_dataset(output)["training_artifact_status"] == "review_active"
    # A reviewed store may move on to review_complete; nothing else is allowed.
    root.attrs["training_artifact_status"] = "review_complete"
    assert validate_dataset(output)["row_count"] == 3
    root.attrs["training_artifact_status"] = "complete"
    with pytest.raises(ValueError, match="review_active or review_complete"):
        validate_dataset(output)
    root.attrs["stage_selector_eligible"] = True
    with pytest.raises(ValueError, match="selector ineligible"):
        validate_dataset(output)
    root.attrs["stage_selector_eligible"] = False
    # A v1 store has no lifecycle attr and still validates.
    del root.attrs["training_artifact_status"]
    root.attrs["mask_review_dataset_schema"] = "palette.mask_review_dataset.v1"
    assert validate_dataset(output)["row_count"] == 3
    root.attrs["mask_review_dataset_schema"] = "palette.mask_review_dataset.v3"
    with pytest.raises(ValueError, match="Wrong dataset schema"):
        validate_dataset(output)


def test_review_store_run_parents_are_provenance_strict_and_runs_carry_provenance(
    source, tmp_path
):
    from fisheye.shared.zarr_run_completion import (
        COMPLETION_EPOCH_ATTR,
        RUN_PROVENANCE_ATTR,
        is_run_complete_in_parent,
        requires_completion_provenance,
    )

    p = plan(source)
    output = tmp_path / "review.zarr"
    build_dataset(p, output)
    root = zarr.open_group(str(output), mode="r", use_consolidated=False)
    parent = root["subject_mask_runs"]
    # Created through require_runs_parent, not as a side effect of a nested path.
    assert parent.attrs[COMPLETION_EPOCH_ATTR] is not None
    assert requires_completion_provenance(parent)
    seeds = parent["review_seeds"]
    assert is_run_complete_in_parent(parent, seeds, legacy_default=False)
    provenance = seeds.attrs[RUN_PROVENANCE_ATTR]
    assert provenance["command"] == "fisheye.training.mask_review_dataset:build_dataset"
    assert provenance["params"]["plan_digest"] == p["plan_digest"]
    assert (
        provenance["params"]["selection_digest"]
        == (p["selection_record"]["selection_digest"])
    )
    assert provenance["input_run_ids"]["source_subject_mask_run"] == "raw"
    assert provenance["input_run_ids"]["source_zarr_path"] == str(source)
    assert provenance["git_sha"]


def test_store_tasks_split_into_one_per_labeler_on_different_rows(tmp_path):
    from fisheye.labeling.assignment_store import LabelingStore
    from fisheye.labeling.task_import_rules import task_import_refusals
    from fisheye.labeling.web_runtimes import _get_subject_mask_runtime

    path = _make_source(tmp_path / "wide_training.zarr", np.arange(300, 330))
    p = plan_dataset(path, count=9, subject_run="raw", pixel_policy="cached")
    output = tmp_path / "review.zarr"
    labelers = ["ana", "ben", "cho"]
    result = build_dataset(p, output, assignees=labelers)
    tasks = result["tasks"]
    assert [t["assignee_user"] for t in tasks] == labelers
    assert [t["task_id"].rsplit("-", 1)[1] for t in tasks] == [
        "part1of3",
        "part2of3",
        "part3of3",
    ]
    rows = [t["scope"]["target_roi_indices"] for t in tasks]
    assert sorted(r for group in rows for r in group) == list(range(9))
    assert [len(group) for group in rows] == [3, 3, 3]
    assert all(t["scope"]["zarr_path"] == str(output) for t in tasks)
    assert all(t["scope"]["selection"]["zarr_attr"] == "plan" for t in tasks)

    store = LabelingStore(tmp_path / "labeling.sqlite")
    try:
        for user in labelers:
            store.upsert_labeling_user(user_id=user, status="active")
        # Disjoint rows on one run: the import rules accept the whole set.
        assert task_import_refusals(store, tasks) == []
    finally:
        store.close()
    # The real mask editor opens the second labeler's task on exactly their rows.
    state = SimpleNamespace(
        subject_mask_sessions={}, config=SimpleNamespace(background_apply_effects=False)
    )
    runtime = _get_subject_mask_runtime(
        state, {**tasks[1], "session_id": "s", "user": "ben"}
    )
    assert runtime.roi_indices.tolist() == rows[1]

    # Without a split there is one task, with no assignee of its own.
    single = build_dataset(p, tmp_path / "single.zarr")["tasks"]
    assert len(single) == 1 and "assignee_user" not in single[0]
    assert "target_roi_indices" not in single[0]["scope"]


def test_an_impossible_split_is_refused_before_the_store_is_written(source, tmp_path):
    p = plan(source)  # three rows
    output = tmp_path / "review.zarr"
    with pytest.raises(ValueError, match="Cannot make 4 tasks"):
        build_dataset(p, output, parts=4)
    assert not output.exists()
    assert not list(tmp_path.glob(".review.zarr.building-*"))


def test_anatomy_tasks_follow_the_body_split(source, tmp_path):
    from fisheye.training.mask_review_components import add_anatomy_review_components

    _add_anatomy_source(source)
    output = tmp_path / "with_anatomy.zarr"
    labelers = ["ana", "ben", "cho"]
    body = build_dataset(plan(source), output, assignees=labelers)["tasks"]
    with pytest.raises(ValueError, match="Cannot make 4 tasks"):
        add_anatomy_review_components(output, parts=4)
    report = add_anatomy_review_components(output, assignees=labelers)
    tasks = report["tasks"]
    # Three components, each split the same way as the body task.
    assert len(tasks) == 9
    by_labeler = {
        user: [t for t in tasks if t["assignee_user"] == user] for user in labelers
    }
    for body_task in body:
        mine = by_labeler[body_task["assignee_user"]]
        assert sorted(t["component_name"] for t in mine) == [
            "eye_left",
            "eye_right",
            "swim_bladder",
        ]
        assert all(
            t["scope"]["target_roi_indices"] == body_task["scope"]["target_roi_indices"]
            for t in mine
        )
    assert len({t["task_id"] for t in [*body, *tasks]}) == 12
