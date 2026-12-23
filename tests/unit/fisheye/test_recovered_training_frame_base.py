"""A recovered store takes a frame base, its reviewed boxes and anchor boxes.

Design: docs/design/2026-12-22-recovered-store-frame-base/README.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import zarr

from fisheye.shared.detect_review_basis import (
    REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
    REVIEW_BASIS_RECOVERED_HISTORICAL,
    SOURCE_KEYPOINT_ANCHOR_ATTR,
    SOURCE_RECOVERED_BOXES_ATTR,
    WRITTEN_BOXES_KEY,
    written_boxes_record,
)
from fisheye.shared.refined_detect_curation import REFINED_SOURCE_KIND_CODE_MAP
from fisheye.shared.zarr.detect_frame_decisions import (
    DETECT_FRAME_DECISION_FAMILY,
    FRAME_REVIEW_CONTRACT_ATTR,
    FRAME_REVIEW_CONTRACT_ID,
)
from fisheye.shared.zarr import sampled_training_detection_publication as detection_publication
from fisheye.shared.zarr.sampled_training_crop_materialization import (
    build_sampled_training_crop_plan,
)
from fisheye.shared.zarr.training_base_frames import (
    BASE_KIND_RECOVERED,
    FRAME_INDEX_DOMAIN_LEGACY_ROW,
    RECOVERED_BASE_PUBLICATION_ATTR,
    read_training_base_frames,
)
from fisheye.shared.zarr.training_dataset_composition import (
    TrainingDatasetCompositionError,
    validate_training_detection_review_base,
)
from fisheye.training.recover_merged_training_recording import (
    SOURCE_ONLY_SCHEMA_ID,
    _sha256_array,
    validate_recovered_recording,
)
from fisheye.training.recovered_pose_placement import (
    LEGACY_CROP_ORIGIN_RULE,
    check_row_placement,
    legacy_crop_origins,
)
from fisheye.training.recovered_training_frame_base import (
    RecoveredFrameBaseError,
    publish_recovered_training_frame_base,
    validate_recovered_training_frame_base,
)
from fisheye.utils import accept_detect_review
from fisheye.utils import seed_refined_detect_from_keypoint_anchor as anchor_seed
from fisheye.utils import seed_refined_detect_from_recovered_boxes as box_seed
from fisheye.utils.import_refined_detect_boxes import require_candidate_training_base
from fisheye.utils.validate_refined_detect_run import validate_refined_detect_run

# A small stand-in for the January geometry: 960 px camera frames stored at
# 240 px (the real ones are 4512 and 640), pose crops of 128 camera px.
CAMERA = 960
STORED = 240
CROP = 128
CAMERA_HW = [CAMERA, CAMERA]
# Fish centres on the camera frame. The last one puts its crop across the left edge.
FISH_XY = [(300, 400), (520, 610), (700, 250), (40, 500)]
# The swim bladder sits this far from the box centre, so a box centred on it moves.
SWIM_BLADDER_OFFSET = (9.0, -6.0)
BOXES_RUN = "refined_recovered_boxes_v1"
ANCHOR_RUN = "refined_swim_bladder_boxes_v1"
NOTES = "Accepted on the user's decision of 2026-12-23."


def _open(store: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _camera_frames() -> np.ndarray:
    rng = np.random.default_rng(7)
    frames = []
    for x, y in FISH_XY:
        coarse = rng.integers(60, 200, size=(CAMERA // 16, CAMERA // 16)).astype(np.uint8)
        frame = cv2.resize(coarse, (CAMERA, CAMERA), interpolation=cv2.INTER_CUBIC)
        cv2.ellipse(frame, (x, y), (34, 12), 25, 0, 360, 10, -1)
        cv2.circle(frame, (x + 22, y + 8), 6, 245, -1)
        frames.append(frame)
    return np.stack(frames)


def _recovered_store(
    path: Path,
    *,
    pose_frames: tuple[int, ...] = (0, 1, 2, 3),
    crop_shift_px: dict[int, int] | None = None,
    review_gate: str | None = "require_approved/manual_from_historical_manifest",
) -> Path:
    """A source-only recovered store whose crops were cut by the January rule."""

    camera = _camera_frames()
    stored = np.stack(
        [cv2.resize(frame, (STORED, STORED), interpolation=cv2.INTER_AREA) for frame in camera]
    )
    boxes = np.array(
        [[x / CAMERA, y / CAMERA, 0.12, 0.10] for x, y in FISH_XY], dtype=np.float32
    )
    origins = legacy_crop_origins(boxes, frame_hw=(CAMERA, CAMERA), crop_hw=(CROP, CROP))
    crops, points = [], []
    for frame_index in pose_frames:
        x0, y0 = (int(value) for value in origins[frame_index])
        # A crop cut somewhere else than the rule says, for the refusal test.
        cut_x0 = x0 + (crop_shift_px or {}).get(frame_index, 0)
        padded = np.zeros((CROP, CROP), dtype=np.uint8)
        left, top = max(0, -cut_x0), max(0, -y0)
        right, bottom = min(CROP, CAMERA - cut_x0), min(CROP, CAMERA - y0)
        padded[top:bottom, left:right] = camera[frame_index][
            y0 + top:y0 + bottom, cut_x0 + left:cut_x0 + right
        ]
        crops.append(padded)
        x, y = FISH_XY[frame_index]
        swim_bladder = (x + SWIM_BLADDER_OFFSET[0] - x0, y + SWIM_BLADDER_OFFSET[1] - y0)
        points.append([swim_bladder, (swim_bladder[0] + 20, 60.0), (swim_bladder[0] + 20, 70.0)])
    frame_count = len(FISH_XY)
    arrays = {
        "recovered_sources/detect/images_ds": stored,
        "recovered_sources/detect/bbox_norm_coords": boxes,
        "recovered_sources/detect/source_merged_row": np.arange(100, 100 + frame_count, dtype=np.int64),
        "recovered_sources/detect/source_frame_idx": np.arange(frame_count, dtype=np.int64),
        "recovered_sources/detect/detect_only_local_row": np.setdiff1d(
            np.arange(frame_count), np.asarray(pose_frames, dtype=np.int64)
        ).astype(np.int32),
    }
    if pose_frames:
        rows = np.asarray(pose_frames, dtype=np.int32)
        arrays.update(
            {
                "recovered_sources/pose/roi_images": np.stack(crops),
                "recovered_sources/pose/keypoints_roi": np.asarray(points, dtype=np.float64),
                "recovered_sources/pose/source_merged_row": np.arange(200, 200 + len(rows), dtype=np.int64),
                "recovered_sources/pose/source_frame_idx": rows.astype(np.int64),
                "recovered_sources/pose/detect_local_row": rows,
                "recovered_sources/pose/crop_bbox_norm_coords": boxes[rows],
            }
        )
    root = zarr.open_group(str(path), mode="w", zarr_format=3, use_consolidated=False)
    for name, values in arrays.items():
        group_name, array_name = name.rsplit("/", 1)
        root.require_group(group_name).create_array(
            array_name, shape=values.shape, dtype=values.dtype,
            chunks=(max(1, min(2, len(values))), *values.shape[1:]),
        )
        if len(values):
            root[name][:] = values
    source_detect = {
        "set_id": "detect_set_v007",
        "run_id": "merged_export_1",
        "dataset_id": "rec_a",
        "manifest_sha256": "ab" * 32,
    }
    if review_gate is not None:
        source_detect["review_gate"] = review_gate
    root.attrs.update(
        {
            "schema_id": SOURCE_ONLY_SCHEMA_ID,
            "schema_version": 1,
            "zarr_purpose": "training",
            "training_artifact_status": "complete",
            "stage_selector_eligible": False,
            "recording_id": "rec_a",
            "recovery_mode": "source_only",
            "source_pose": (
                {"run_id": "pose_run", "dataset_id": "rec_a:pose"} if pose_frames else None
            ),
            "source_detect": source_detect,
            "review_snapshot": {
                "species": "Danio rerio",
                "pose_review_state": "approved",
                "pose_review_intended_use": "training",
                "pose_review_method": "manual",
            },
            "pose_source_row_count": len(pose_frames),
            "detect_source_row_count": frame_count,
            "detect_only_row_count": frame_count - len(pose_frames),
            "array_sha256": {name: _sha256_array(values) for name, values in arrays.items()},
        }
    )
    zarr.consolidate_metadata(str(path))
    return path


def _publish(store: Path, **overrides):
    arguments = dict(camera_frame_hw=CAMERA_HW, apply=True)
    arguments.update(overrides)
    return publish_recovered_training_frame_base(store, **arguments)


def _accept(store: Path, run: str, *, basis: str | None, method: str, capsys, extra=()) -> tuple[int, dict]:
    argv = [
        str(store), "--refined-run", run, "--state", "approved", "--method", method,
        "--intended-use", "training", "--reviewer", "tester", "--notes", NOTES,
        "--selector-ineligible-candidate", "--json", *extra,
    ]
    if basis is not None:
        argv += ["--review-basis", basis]
    code = accept_detect_review.main(argv)
    return code, json.loads(capsys.readouterr().out)


def _store_with_accepted_boxes(tmp_path: Path, capsys, **store_overrides) -> Path:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr", **store_overrides)
    _publish(store)
    box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN, apply=True)
    code, _ = _accept(
        store, BOXES_RUN, basis=REVIEW_BASIS_RECOVERED_HISTORICAL, method="manual", capsys=capsys
    )
    assert code == 0
    return store


def _identity_ok(store: Path, run: str) -> bool:
    # No detector run exists in a recovered store for the validator to resolve.
    result = validate_refined_detect_run(
        store, refined_family_path="refined_detect_runs", run_name=run,
        require_source_detect_exists=False,
    )
    return result["status"] == "ok" and result["identity_validation"]["ok"] is True


def _tree_bytes(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


# --------------------------------------------------------------------------
# the base


def test_a_dry_run_reports_the_base_and_writes_nothing(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    before = _tree_bytes(store)

    report = _publish(store, apply=False)

    assert report["status"] == "would_write"
    assert (report["frames"], report["stored_frame_shape_hw"]) == (4, [STORED, STORED])
    assert report["camera_frame_size_evidence"]["checked_against_pose_crops"] is True
    assert report["camera_frame_size_evidence"]["rows_checked"] == 4
    assert _tree_bytes(store) == before


def test_the_base_holds_the_recovered_frames_and_claims_nothing_else(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    source_before = {
        name: data for name, data in _tree_bytes(store).items()
        if name.startswith("recovered_sources/")
    }

    report = _publish(store)

    assert report["status"] == "written" and report["validation"]["valid"] is True
    root = _open(store)
    raw = root["raw_video"]
    assert "images_full" not in raw
    np.testing.assert_array_equal(
        np.asarray(raw["images_ds"][:]), np.asarray(root["recovered_sources/detect/images_ds"][:])
    )
    assert tuple(raw["images_ds"].chunks) == (1, STORED, STORED)
    assert raw["original_frame_indices"].dtype == np.dtype("int32")
    assert raw.attrs["original_resolution"] == CAMERA_HW
    for unclaimed in ("downsample_method", "downsample_transform", "decode_backend"):
        assert unclaimed not in raw.attrs
    record = root.attrs[RECOVERED_BASE_PUBLICATION_ATTR]
    assert record["camera_frames_available"] is False
    assert record["pixel_contract"] is None
    assert record["frames_available"] == ["images_ds"]
    assert record["source"]["source_detect"]["set_id"] == "detect_set_v007"

    frames = read_training_base_frames(root)
    assert frames.kind == BASE_KIND_RECOVERED
    assert (frames.frame_count, frames.source_frame_shape_hw) == (4, (CAMERA, CAMERA))
    assert frames.frame_index_domain == FRAME_INDEX_DOMAIN_LEGACY_ROW
    assert frames.camera_frames_available is False

    # Nothing the recovery wrote changed, and its own validator still passes
    # through the refreshed consolidated view, which now lists the base.
    after = _tree_bytes(store)
    assert {name: after[name] for name in source_before} == source_before
    validate_recovered_recording(store, require_source_only=True)
    consolidated = zarr.open_group(str(store), mode="r", use_consolidated=True)
    assert "raw_video/images_ds" in consolidated
    assert root.attrs["training_artifact_status"] == "complete"


def test_a_store_without_pose_crops_takes_the_stated_size_and_says_it_was_not_checked(
    tmp_path: Path,
) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr", pose_frames=())

    report = _publish(store)

    assert report["camera_frame_size_evidence"] == {
        "kind": "stated_by_caller",
        "checked_against_pose_crops": False,
        "reason": "the store holds no pose crops",
    }


@pytest.mark.parametrize(
    ("camera_frame_hw", "message"),
    [
        ([CAMERA * 2, CAMERA * 2], "does not put"),
        ([CAMERA, CAMERA * 2], "aspect ratios differ"),
        ([CAMERA, 0], "two positive whole numbers"),
    ],
)
def test_a_camera_frame_size_the_pixels_do_not_support_is_refused(
    tmp_path: Path, camera_frame_hw: list[int], message: str
) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    before = _tree_bytes(store)

    with pytest.raises(RecoveredFrameBaseError, match=message):
        _publish(store, camera_frame_hw=camera_frame_hw)

    assert _tree_bytes(store) == before


def test_a_second_publication_and_a_foreign_raw_video_are_refused(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    _publish(store)
    with pytest.raises(RecoveredFrameBaseError, match="already holds a recovered"):
        _publish(store)

    other = _recovered_store(tmp_path / "rec_b_recovered_training.zarr")
    _open(other, "r+").create_group("raw_video")
    zarr.consolidate_metadata(str(other))
    with pytest.raises(RecoveredFrameBaseError, match="did not start"):
        _publish(other)


def test_an_unfinished_build_is_replaced(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    leftover = _open(store, "r+").create_group("raw_video")
    leftover.attrs["recovered_training_frame_base_build"] = "in_progress"
    zarr.consolidate_metadata(str(store))

    report = _publish(store)

    assert report["leftover_unfinished_build"] is True
    assert validate_recovered_training_frame_base(store)["valid"] is True


def test_recovered_frames_that_no_longer_match_their_digest_are_refused(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    root = _open(store, "r+")
    frame = np.asarray(root["recovered_sources/detect/images_ds"][0])
    frame[0, 0] ^= 0xFF
    root["recovered_sources/detect/images_ds"][0] = frame

    with pytest.raises(RecoveredFrameBaseError, match="not a valid recovered training store"):
        _publish(store)


def test_a_base_whose_copy_was_changed_fails_validation(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    _publish(store)
    root = _open(store, "r+")
    frame = np.asarray(root["raw_video/images_ds"][1])
    frame[5, 5] ^= 0xFF
    root["raw_video/images_ds"][1] = frame

    with pytest.raises(RecoveredFrameBaseError, match="not pixel for pixel"):
        validate_recovered_training_frame_base(store)


def test_tools_that_read_camera_pixels_refuse_the_base_by_name(tmp_path: Path, capsys) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys)

    with pytest.raises(ValueError, match="needs camera frames"):
        build_sampled_training_crop_plan(_open(store), refined_run_id=BOXES_RUN)
    with pytest.raises(TrainingDatasetCompositionError, match="needs camera frames"):
        validate_training_detection_review_base(store, refined_run_id=BOXES_RUN)
    # The registered detector run's binding to the base (no public entry reaches
    # it without a detector artifact).
    with pytest.raises(ValueError, match="Publishing a detector run .* needs camera frames"):
        detection_publication._mapping_from_archive(store)


# --------------------------------------------------------------------------
# the recovered boxes


def test_the_recovered_boxes_become_a_candidate_run_unchanged(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    _publish(store)

    dry = box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN)
    assert dry["status"] == "would_write" and "refined_detect_runs" not in _open(store)

    report = box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN, apply=True)

    assert (report["status"], report["boxes"], report["frames_without_boxes"]) == ("written", 4, 0)
    root = _open(store)
    run = root[f"refined_detect_runs/{BOXES_RUN}"]
    np.testing.assert_array_equal(
        np.asarray(run["instances/bbox_norm_coords"][:], dtype=np.float32),
        np.asarray(root["recovered_sources/detect/bbox_norm_coords"][:]),
    )
    np.testing.assert_array_equal(np.asarray(run["instances/frame_indices"][:]), np.arange(4))
    assert run.attrs["stage_selector_eligible"] is False
    assert "detect_review_status" not in run.attrs
    # Curated rows with no detector row behind them, none flagged as edited;
    # the run passes Palette's own identity rules.
    assert set(np.asarray(run["instances/source_kind_codes"][:]).tolist()) == {
        REFINED_SOURCE_KIND_CODE_MAP["manual"]
    }
    assert not np.asarray(run["instances/manual_edit_flags"][:]).any()
    assert _identity_ok(store, BOXES_RUN)
    record = run.attrs[SOURCE_RECOVERED_BOXES_ATTR]
    assert record["review_gate"].startswith("require_approved/")
    assert record["boxes_changed"] is False
    assert f"refined_detect_runs/{BOXES_RUN}/instances" in zarr.open_group(
        str(store), mode="r", use_consolidated=True
    )


def test_boxes_the_recovery_did_not_gate_on_review_are_not_carried(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr", review_gate=None)
    _publish(store)

    with pytest.raises(ValueError, match="required approved boxes"):
        box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN, apply=True)


def test_the_recovered_boxes_are_accepted_only_on_their_stated_basis(tmp_path: Path, capsys) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    _publish(store)
    box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN, apply=True)

    # No review session opened the run, so plain acceptance still refuses it.
    code, out = _accept(store, BOXES_RUN, basis=None, method="manual", capsys=capsys)
    assert code == 1 and "frame-review contract" in out["error"]
    # The basis is recorded with the method the boxes were reviewed by.
    code, out = _accept(
        store, BOXES_RUN, basis=REVIEW_BASIS_RECOVERED_HISTORICAL, method="algorithmic", capsys=capsys
    )
    assert code == 1 and "--method manual" in out["error"]
    # And only for a run whose record carries that evidence.
    code, out = _accept(
        store, BOXES_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, method="algorithmic", capsys=capsys
    )
    assert code == 1 and "carries no" in out["error"]
    assert "detect_review_status" not in _open(store)[f"refined_detect_runs/{BOXES_RUN}"].attrs

    code, out = _accept(
        store, BOXES_RUN, basis=REVIEW_BASIS_RECOVERED_HISTORICAL, method="manual", capsys=capsys
    )

    assert code == 0 and out["review_basis"] == REVIEW_BASIS_RECOVERED_HISTORICAL
    root = _open(store)
    run = root[f"refined_detect_runs/{BOXES_RUN}"]
    status = run.attrs["detect_review_status"]
    assert (status["state"], status["method"], status["intended_use"]) == ("approved", "manual", "training")
    assert status["review_basis"] == REVIEW_BASIS_RECOVERED_HISTORICAL
    evidence = status["review_basis_evidence"]
    assert evidence["source_manifest_sha256"] == "ab" * 32
    assert evidence["frame_review_contract_declared_at_acceptance"] is True
    # The untouched run's boxes were read and compared with the recovered boxes.
    assert evidence["boxes_at_acceptance"]["row_count"] == 4
    assert evidence["boxes_at_acceptance"] == written_boxes_record(
        np.arange(4), root["recovered_sources/detect/bbox_norm_coords"][:]
    )
    assert run.attrs[FRAME_REVIEW_CONTRACT_ATTR] == FRAME_REVIEW_CONTRACT_ID
    assert status["selector_ineligible_candidate_receipt"]["positive_frame_count"] == 4
    assert f"{DETECT_FRAME_DECISION_FAMILY}/{BOXES_RUN}" in root
    # A recovered store keeps the status its own validator requires.
    assert root.attrs["training_artifact_status"] == "complete"
    validate_recovered_recording(store, require_source_only=True)


def _edit_run(store: Path, run: str, array: str, row: int, value) -> None:
    """Change one stored row of a run, as an edit after seeding would."""

    node = _open(store, "r+")[f"refined_detect_runs/{run}/instances/{array}"]
    values = np.asarray(node[:])
    values[row] = value
    node[:] = values


def _refused_unaccepted(store: Path, run: str, *, basis: str, method: str, capsys) -> str:
    code, out = _accept(store, run, basis=basis, method=method, capsys=capsys)
    attrs = _open(store)[f"refined_detect_runs/{run}"].attrs
    assert code == 1, out
    assert FRAME_REVIEW_CONTRACT_ATTR not in attrs and "detect_review_status" not in attrs
    return out["error"]


@pytest.mark.parametrize(
    ("array", "row", "value"),
    [
        ("bbox_norm_coords", 1, [0.5, 0.5, 0.2, 0.2]),  # a moved box
        ("frame_indices", 3, 2),  # a box moved to another frame
    ],
)
def test_recovered_boxes_edited_after_seeding_are_not_accepted_as_reviewed(
    tmp_path: Path, capsys, array: str, row: int, value
) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    _publish(store)
    box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN, apply=True)
    _edit_run(store, BOXES_RUN, array, row, value)

    error = _refused_unaccepted(
        store, BOXES_RUN, basis=REVIEW_BASIS_RECOVERED_HISTORICAL, method="manual", capsys=capsys
    )

    assert "no longer the recovered boxes" in error


def test_recovered_boxes_with_a_row_removed_are_not_accepted_as_reviewed(
    tmp_path: Path, capsys
) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    _publish(store)
    box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN, apply=True)
    instances = _open(store, "r+")[f"refined_detect_runs/{BOXES_RUN}/instances"]
    for name in ("frame_indices", "bbox_norm_coords"):
        instances[name].resize((3, *instances[name].shape[1:]))

    error = _refused_unaccepted(
        store, BOXES_RUN, basis=REVIEW_BASIS_RECOVERED_HISTORICAL, method="manual", capsys=capsys
    )

    assert "now has 3 rows and the tool wrote 4" in error


@pytest.mark.parametrize(
    ("array", "row", "value"),
    [
        ("bbox_norm_coords", 1, [0.5, 0.5, 0.2, 0.2]),
        ("frame_indices", 3, 2),
    ],
)
def test_anchor_boxes_edited_after_seeding_are_not_accepted_on_the_keypoints(
    tmp_path: Path, capsys, array: str, row: int, value
) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys)
    anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN,
        apply=True,
    )
    _edit_run(store, ANCHOR_RUN, array, row, value)

    error = _refused_unaccepted(
        store, ANCHOR_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, method="algorithmic",
        capsys=capsys,
    )

    assert "not the boxes its tool placed on the reviewed keypoints" in error


def test_anchor_boxes_in_another_row_order_are_not_accepted_on_the_keypoints(
    tmp_path: Path, capsys
) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys)
    anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN,
        apply=True,
    )
    instances = _open(store, "r+")[f"refined_detect_runs/{ANCHOR_RUN}/instances"]
    for name in ("frame_indices", "bbox_norm_coords"):
        instances[name][:] = np.asarray(instances[name][:])[[1, 0, 2, 3]]

    error = _refused_unaccepted(
        store, ANCHOR_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, method="algorithmic",
        capsys=capsys,
    )

    assert "rows were reordered" in error


def test_an_anchor_run_made_before_the_box_digest_is_refused_by_name(
    tmp_path: Path, capsys
) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys)
    anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN,
        apply=True,
    )
    run = _open(store, "r+")[f"refined_detect_runs/{ANCHOR_RUN}"]
    record = dict(run.attrs[SOURCE_KEYPOINT_ANCHOR_ATTR])
    del record[WRITTEN_BOXES_KEY]
    run.attrs[SOURCE_KEYPOINT_ANCHOR_ATTR] = record

    error = _refused_unaccepted(
        store, ANCHOR_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, method="algorithmic",
        capsys=capsys,
    )

    assert "made before that digest was recorded" in error and "Seed the run again" in error


def test_a_review_basis_needs_a_box_on_every_frame(tmp_path: Path, capsys) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys)
    anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN,
        apply=True,
    )
    # A run whose record agrees with its boxes but leaves a frame without one.
    # The tools never write this; the rule is kept for a record that claims it.
    _edit_run(store, ANCHOR_RUN, "frame_indices", 3, 2)
    run = _open(store, "r+")[f"refined_detect_runs/{ANCHOR_RUN}"]
    record = dict(run.attrs[SOURCE_KEYPOINT_ANCHOR_ATTR])
    record[WRITTEN_BOXES_KEY] = written_boxes_record(
        run["instances/frame_indices"][:], run["instances/bbox_norm_coords"][:]
    )
    run.attrs[SOURCE_KEYPOINT_ANCHOR_ATTR] = record

    error = _refused_unaccepted(
        store, ANCHOR_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, method="algorithmic",
        capsys=capsys,
    )

    assert "needs a box on every frame" in error


# --------------------------------------------------------------------------
# boxes centred on the reviewed swim bladder


def test_the_crop_rule_places_an_edge_crop_without_shifting_it() -> None:
    boxes = np.array([[40 / CAMERA, 0.5, 0.1, 0.1]], dtype=np.float32)

    origins = legacy_crop_origins(boxes, frame_hw=(CAMERA, CAMERA), crop_hw=(CROP, CROP))

    # The corner is left of the frame; the crop code padded it and did not move it.
    assert origins.tolist() == [[40 - CROP // 2, CAMERA // 2 - CROP // 2]]


def test_the_crop_rule_multiplies_in_float32_as_the_crop_code_did() -> None:
    # 500/960 stored as float32, times 960, is just under 500: the old code's
    # int() gave 499. Reproducing that is what keeps the corner within a pixel.
    boxes = np.array([[0.25, 500 / CAMERA, 0.1, 0.1]], dtype=np.float32)

    origins = legacy_crop_origins(boxes, frame_hw=(CAMERA, CAMERA), crop_hw=(CROP, CROP))

    assert origins.tolist() == [[240 - CROP // 2, 499 - CROP // 2]]


def test_the_placement_check_passes_the_rule_and_fails_a_shifted_corner(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    root = _open(store)
    crops = np.asarray(root["recovered_sources/pose/roi_images"][:])
    frames = np.asarray(root["recovered_sources/detect/images_ds"][:])
    points = np.asarray(root["recovered_sources/pose/keypoints_roi"][:])[:, 0, :]
    origins = legacy_crop_origins(
        np.asarray(root["recovered_sources/pose/crop_bbox_norm_coords"][:]),
        frame_hw=(CAMERA, CAMERA), crop_hw=(CROP, CROP),
    )
    for row in range(4):  # row 3 crosses the frame edge
        right = check_row_placement(
            crop=crops[row], frame=frames[row], origin_xy=tuple(origins[row]),
            anchor_xy_in_crop=tuple(points[row]), frame_hw=(CAMERA, CAMERA),
        )
        assert right.passed, (row, right)
        # 20 camera px is 5 px of the stored frame here, beyond the tolerance.
        wrong = check_row_placement(
            crop=crops[row], frame=frames[row],
            origin_xy=(int(origins[row, 0]) + 20, int(origins[row, 1])),
            anchor_xy_in_crop=tuple(points[row]), frame_hw=(CAMERA, CAMERA),
        )
        assert not wrong.passed, (row, wrong)


def test_anchor_boxes_are_centred_on_the_reviewed_swim_bladder(tmp_path: Path, capsys) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys)

    dry = anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN
    )
    assert dry["status"] == "would_write"
    assert dry["placement_check"]["rows_failed"] == 0

    report = anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN,
        apply=True,
    )

    assert (report["status"], report["boxes"]) == ("written", 4)
    root = _open(store)
    run = root[f"refined_detect_runs/{ANCHOR_RUN}"]
    boxes = np.asarray(run["instances/bbox_norm_coords"][:], dtype=np.float64)
    expected = np.asarray(FISH_XY, dtype=np.float64) + np.asarray(SWIM_BLADDER_OFFSET)
    # Rows 0-2 are whole boxes centred on the point; row 3 is cut at the left edge.
    np.testing.assert_allclose(boxes[:3, :2] * CAMERA, expected[:3], atol=1e-3)
    np.testing.assert_allclose(boxes[:3, 2:], [[0.12, 0.10]] * 3, atol=1e-6)
    assert boxes[3, 0] - boxes[3, 2] / 2 == pytest.approx(0.0, abs=1e-6)
    assert report["boxes_cut_at_frame_edge"] == 1
    record = run.attrs[SOURCE_KEYPOINT_ANCHOR_ATTR]
    assert record["schema_version"] == 2
    assert record["crop_origin_rule"] == LEGACY_CROP_ORIGIN_RULE
    assert record["placement_check"]["rows_checked"] == 4
    assert record[WRITTEN_BOXES_KEY] == written_boxes_record(
        run["instances/frame_indices"][:], run["instances/bbox_norm_coords"][:]
    )
    assert "detect_review_status" not in run.attrs
    assert _identity_ok(store, ANCHOR_RUN)

    code, out = _accept(
        store, ANCHOR_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, method="algorithmic",
        capsys=capsys,
    )
    assert code == 0, out
    status = _open(store)[f"refined_detect_runs/{ANCHOR_RUN}"].attrs["detect_review_status"]
    assert (status["method"], status["review_basis"]) == (
        "algorithmic", REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
    )
    assert status["review_basis_evidence"]["frames_reviewed_at_acceptance"] is False
    assert status["review_basis_evidence"]["boxes_at_acceptance"] == record[WRITTEN_BOXES_KEY]
    assert status["review_basis_evidence"]["placement_check"]["rows_failed"] == 0
    validate_recovered_recording(store, require_source_only=True)


def test_a_store_with_a_frame_that_has_no_reviewed_point_gets_no_run(tmp_path: Path, capsys) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys, pose_frames=(0, 1, 3))
    before = _tree_bytes(store)

    with pytest.raises(ValueError, match="1 of 4 frames have no reviewed pose row"):
        anchor_seed.seed_refined_detect_from_keypoint_anchor(
            store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN,
            apply=True,
        )

    assert _tree_bytes(store) == before


def test_a_crop_that_does_not_sit_where_the_rule_puts_it_stops_the_run(tmp_path: Path) -> None:
    # The base's own size check sees the same misplaced crop and refuses first.
    store = _recovered_store(
        tmp_path / "rec_a_recovered_training.zarr", crop_shift_px={1: 24}
    )
    with pytest.raises(RecoveredFrameBaseError, match="does not put 1 of 4 pose crops"):
        _publish(store)


def test_a_recovered_store_names_its_box_run_and_no_keypoint_run(tmp_path: Path, capsys) -> None:
    store = _store_with_accepted_boxes(tmp_path, capsys)

    with pytest.raises(ValueError, match="do not name a keypoint run"):
        anchor_seed.seed_refined_detect_from_keypoint_anchor(
            store, keypoints_run="anything", anchor="swim_bladder", run_name=ANCHOR_RUN,
            source_refined_run=BOXES_RUN,
        )
    with pytest.raises(ValueError, match="--source-refined-run"):
        anchor_seed.seed_refined_detect_from_keypoint_anchor(
            store, anchor="swim_bladder", run_name=ANCHOR_RUN
        )
    with pytest.raises(ValueError, match="no point named"):
        anchor_seed.seed_refined_detect_from_keypoint_anchor(
            store, anchor="tail_tip", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN
        )


def test_the_box_tools_guard_reports_which_base_the_store_holds(tmp_path: Path) -> None:
    store = _recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    with pytest.raises(ValueError, match="not a published sampled training base"):
        require_candidate_training_base(_open(store))

    _publish(store)
    base = require_candidate_training_base(_open(store))

    assert base["base_kind"] == BASE_KIND_RECOVERED
    assert base["camera_frames_available"] is False
    assert (base["frames"], base["source_frame_shape_hw"]) == (4, CAMERA_HW)
