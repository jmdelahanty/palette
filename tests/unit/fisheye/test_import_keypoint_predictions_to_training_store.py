"""A published keypoint run seeds a training store as an unreviewed candidate.

The source is a raw keypoint run in a recording's analysis Zarr; the
destination is a crop run in the recording's training Zarr. Rows are joined
on the acquisition frame and points move through full-frame pixels, so a row
whose crop origin differs from the model's own crop is still placed
correctly. The candidate opens in the real labeling backend as an anchored
run, and an edit through the real checkpoint and Apply path marks only the
changed point manual.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.web_keypoint_checkpoint_apply import apply_keypoint_checkpoints
from fisheye.labeling.web_keypoint_checkpoints import (
    keypoint_checkpoint_state,
    stage_keypoint_checkpoint,
)
from fisheye.labeling.web_runtimes import KeypointRuntimeSession
from fisheye.shared.detect_reason_codec import read_reason_labels
from fisheye.shared.keypoint_origin import (
    MANUAL_CODE,
    MODEL_PREDICTION_CODE,
)
from fisheye.shared.keypoint_review_state import (
    ANCHORED,
    KEYPOINT_REVIEW_STATUS_ATTR,
    KEYPOINT_REVIEW_STATUS_LATEST_ATTR,
    crop_anchoring,
)
from fisheye.shared.pose_model_schema_binding import (
    build_explicit_pose_model_schema_binding,
)
from fisheye.shared.pose_schema import schema_payload_from_package
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr.keypoint_manifest import KeypointPreprocessingReference
from fisheye.shared.zarr.keypoint_publication import (
    prepare_raw_keypoint_v2_snapshot,
    publish_selector_ineligible_keypoint_snapshot,
)
from fisheye.shared.zarr.keypoint_publication_mode import (
    KEYPOINT_PUBLICATION_MODE_PRODUCTION_CANDIDATE,
    KeypointPublicationDisposition,
)
from fisheye.shared.zarr_helpers import (
    archive_publication_lock_held_by_current_thread,
    consolidate_metadata_capture_expected_warnings,
)
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.tune import keypoint_review_backend as backend
from fisheye.utils import import_keypoint_predictions_to_training_store as seed

from tests.unit.fisheye import test_keypoint_publication as v2_fixtures
from tests.unit.fisheye import test_training_store_chain as chain_fixtures

RECORDING_ID = "source_recording_" + "5" * 64
FRAME_HW = (90, 120)  # camera frame, height x width
SOURCE_RUN = "keypoints_whole_recording_v2"
CROP_RUN = "crop_reviewed_v1"
NAME = "tailcycle_seed_v1"
LABELS_5 = list(schema_payload_from_package("traditional_v2")[1]["keypoint_labels"])
LABELS_19 = list(schema_payload_from_package("head_tail11_fins_v2")[1]["keypoint_labels"])
MODEL_SHA256 = "d" * 64
PIXEL_SOURCE_CODE_MAP = {
    "0": "acquisition_crop_video_lossless",
    "1": "sampled_images_full_fallback",
}


@pytest.fixture(autouse=True)
def _no_registry_and_no_live_labeling_store(tmp_path: Path, monkeypatch):
    """The tool and the review calls here must never open a registry."""

    guard = tmp_path / "registry_must_not_be_opened.sqlite"
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(guard))
    monkeypatch.setenv("PALETTE_DISABLE_REGISTRY_WRITES", "1")
    monkeypatch.setenv("PALETTE_LABELING_STORE_PATH", str(tmp_path / "unused_labeling.sqlite"))
    yield
    assert not guard.exists()


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _tree(path: Path) -> dict[str, bytes]:
    return {
        str(item.relative_to(path)): item.read_bytes()
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _provenance() -> dict[str, object]:
    return build_writer_run_provenance(command="pytest")


def _binding(labels: list[str], *, skeleton_id: str = "pose_skel_pytest") -> dict:
    return build_explicit_pose_model_schema_binding(
        model_sha256=MODEL_SHA256,
        assertion_id="pytest_keypoint_model",
        skeleton_id=skeleton_id,
        model_kpt_shape=[len(labels), 3],
        keypoint_labels=list(labels),
        edges=[[0, 1], [0, 2], [1, 2]],
    )


def _preprocessing(document: dict | None = None) -> dict:
    return KeypointPreprocessingReference(
        profile_id="pytest_pose_profile_v1",
        profile_version=1,
        input_mode="crop_pixel_package",
        document=document or {"decoded_dtype": "uint8"},
    ).as_manifest()


def _write_source(
    path: Path,
    *,
    labels: list[str],
    frames: list[int],
    origins: list[list[int]],
    points_roi: np.ndarray,
    success: list[bool] | None = None,
    recording_id: str | None = RECORDING_ID,
    complete: bool = True,
    frame_hw: tuple[int, int] = FRAME_HW,
    preprocessing: dict | None = None,
) -> Path:
    """An analysis Zarr with one raw keypoint run in the published v2 array layout."""

    root = zarr.open_group(str(path), mode="w", zarr_format=3, use_consolidated=False)
    root.attrs.update({"zarr_purpose": "analysis", "zarr_use": "analysis"})
    if recording_id is not None:
        root.attrs["recording_id"] = recording_id
    parent = require_runs_parent(root, "keypoints_runs")
    run = parent.create_group(SOURCE_RUN)
    mark_run_started(run, run_name=SOURCE_RUN, stage="keypoints")
    roi = np.asarray(points_roi, dtype=np.float32)
    rows, points = roi.shape[:2]
    assert points == len(labels) and rows == len(frames)
    origin = np.asarray(origins, dtype=np.float32)
    ok = np.ones(rows, dtype=bool) if success is None else np.asarray(success, dtype=bool)
    roi = np.where(ok[:, None, None], roi, np.nan).astype(np.float32)
    valid = np.isfinite(roi).all(axis=2)
    arrays = {
        "source_acquisition_frame_index": np.asarray(frames, dtype=np.int64),
        "frame_indices": np.asarray(frames, dtype=np.int64),
        "instance_key": np.arange(1000, 1000 + rows, dtype=np.uint64),
        "source_crop_row_ids": np.arange(rows, dtype=np.int64),
        "keypoints_roi": roi,
        "keypoints_img": (roi + origin[:, None, :]).astype(np.float32),
        "keypoint_valid": valid,
        "keypoint_confidences": np.where(valid, np.float32(0.75), np.float32(np.nan)),
        "pose_confidence": np.where(ok, np.float32(0.9), np.float32(np.nan)),
        "pose_success": ok,
    }
    for name, values in arrays.items():
        run.create_array(name, data=values, chunks=values.shape)
    run.attrs.update(
        {
            "stage_selector_eligible": False,
            "artifact_class": "raw_keypoint_observations",
            "logical_schema": {
                "schema_id": "palette.stage.keypoint_observations",
                "schema_version": 2,
                "dimensions": {
                    "n_keypoints": points,
                    "source_height": frame_hw[0],
                    "source_width": frame_hw[1],
                },
            },
            "pose_model_schema_binding": _binding(labels),
            "preprocessing": preprocessing or _preprocessing(),
        }
    )
    if complete:
        mark_run_complete(
            run, parent_group=parent, run_name=SOURCE_RUN, run_provenance=_provenance()
        )
    return path


def _write_training(
    path: Path,
    *,
    frames: list[int],
    origins: list[list[int]],
    crop_hw: tuple[int, int] = (16, 16),
    frame_hw: tuple[int, int] = FRAME_HW,
    recording_id: str | None = RECORDING_ID,
    pixel_source_codes: list[int] | None = None,
) -> Path:
    """A training Zarr with one anchored crop run, laid out as the chain's crops are."""

    root = zarr.open_group(str(path), mode="w", zarr_format=3, use_consolidated=False)
    root.attrs.update(
        {"zarr_purpose": "training", "zarr_use": "training", "stage_selector_eligible": False}
    )
    if recording_id is not None:
        root.attrs["recording_id"] = recording_id
    rows = len(frames)
    raw = root.create_group("raw_video")
    raw.create_array(
        "images_full", data=np.zeros((rows, *frame_hw), dtype=np.uint8), chunks=(1, *frame_hw)
    )
    raw.create_array(
        "original_frame_indices", data=np.asarray(frames, dtype=np.int32), chunks=(rows,)
    )
    parent = require_runs_parent(root, "crop_runs")
    crop = parent.create_group(CROP_RUN)
    mark_run_started(crop, run_name=CROP_RUN, stage="crop")
    crop.attrs["stage_selector_eligible"] = False
    arrays = {
        # The row of the sampled base, not a video frame.
        "frame_indices": np.arange(rows, dtype=np.int64),
        "source_acquisition_frame_index": np.asarray(frames, dtype=np.int64),
        "source_frame_indices": np.asarray(frames, dtype=np.int64),
        "instance_key": np.arange(7000, 7000 + rows, dtype=np.uint64),
        "roi_coordinates_full": np.asarray(origins, dtype=np.int32),
        "roi_images": np.full((rows, *crop_hw), 90, dtype=np.uint8),
    }
    if pixel_source_codes is not None:
        arrays["pixel_source_codes"] = np.asarray(pixel_source_codes, dtype=np.uint8)
        crop.attrs["pixel_source_code_map"] = PIXEL_SOURCE_CODE_MAP
    for name, values in arrays.items():
        crop.create_array(name, data=values, chunks=values.shape)
    mark_run_complete(
        crop, parent_group=parent, run_name=CROP_RUN, run_provenance=_provenance()
    )
    return path


def _row(first: float, points: int) -> np.ndarray:
    """``points`` distinct points on a short diagonal starting at (first, first + 1)."""

    steps = np.arange(points, dtype=np.float32) * 0.5
    return np.stack([first + steps, first + 1 + steps], axis=1)


def _five_point_case(tmp_path: Path) -> tuple[Path, Path]:
    """Five training rows that exercise every row outcome once."""

    points = np.zeros((6, 5, 2), dtype=np.float32)
    # frame 30 and frame 0: in the source run, not in the training store
    points[0] = _row(1.0, 5)
    points[2] = _row(1.0, 5)
    # frame 5: same origin as the training row; the model gave no snout_tip
    points[1] = [[2, 3], [4, 5], [6, 7], [np.nan, np.nan], [10.5, 11.25]]
    # frame 15: the model failed on this frame
    points[3] = _row(1.0, 5)
    # frame 10: the training row's crop sits 4 px right and 2 px down of the model's
    points[4] = [[6, 4], [8, 6], [10, 8], [3, 10], [20, 17]]
    # frame 25: same origin, every point given
    points[5] = _row(2.0, 5)
    source = _write_source(
        tmp_path / "rec_analysis.zarr",
        labels=LABELS_5,
        # Deliberately not in frame order.
        frames=[30, 5, 0, 15, 10, 25],
        origins=[[70, 70], [30, 40], [1, 1], [10, 10], [46, 18], [0, 0]],
        points_roi=points,
        success=[True, True, True, False, True, True],
    )
    training = _write_training(
        tmp_path / "rec_training.zarr",
        frames=[5, 10, 15, 20, 25],
        origins=[[30, 40], [50, 20], [10, 10], [60, 60], [0, 0]],
        pixel_source_codes=[0, 1, 0, 1, 0],
    )
    return training, source


def _seed(training: Path, source: Path, **overrides: object) -> dict:
    arguments: dict[str, object] = {
        "source_zarr": source,
        "source_run": f"keypoints_runs/{SOURCE_RUN}",
        "crop_run": CROP_RUN,
        "target_pose_schema": "traditional_v2",
        "run_name": NAME,
        "apply": True,
    }
    arguments.update(overrides)
    return seed.import_keypoint_predictions_to_training_store(training, **arguments)


# --- the seed ---------------------------------------------------------------------


def test_dry_run_reports_the_seed_and_writes_nothing(tmp_path: Path) -> None:
    training, source = _five_point_case(tmp_path)
    before = (_tree(training), _tree(source))

    report = _seed(training, source, apply=False)

    assert report["status"] == "would_write"
    assert report["counts"]["rows"] == 5 and report["counts"]["points_seeded"] == 12
    assert report["refined_run"] == f"refined_keypoints_runs/{NAME}"
    assert (_tree(training), _tree(source)) == before


def test_points_land_in_training_crop_pixels_and_missing_points_are_nan(
    tmp_path: Path,
) -> None:
    training, source = _five_point_case(tmp_path)
    source_before = _tree(source)

    report = _seed(training, source)

    assert report["status"] == "written"
    assert _tree(source) == source_before
    refined = _open(training)["refined_keypoints_runs"][NAME]
    nan = [np.nan, np.nan]
    expected = np.asarray(
        [
            # Same origin: the model's own crop coordinates, unchanged.
            [[2, 3], [4, 5], [6, 7], nan, [10.5, 11.25]],
            # Origin 4 px right, 2 px down: every point moves by (-4, -2). One
            # lands left of the crop and one on its right edge; both are dropped.
            [[2, 2], [4, 4], [6, 6], nan, nan],
            [nan] * 5,  # the model failed on this frame
            [nan] * 5,  # the source run has no row for this frame
            _row(2.0, 5).tolist(),
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(refined["keypoints_roi"][:], expected)
    assert refined["keypoints_roi"].dtype == np.dtype("float64")

    # Full-frame position is the crop position plus this row's own origin, and
    # for the moved row it is where the model put the point: (6 + 46, 4 + 18).
    origins = np.asarray([[30, 40], [50, 20], [10, 10], [60, 60], [0, 0]], dtype=np.float64)
    np.testing.assert_array_equal(refined["keypoints_img"][:], expected + origins[:, None, :])
    np.testing.assert_array_equal(refined["keypoints_img"][1, 0], [52.0, 22.0])
    np.testing.assert_array_equal(
        refined["keypoints_norm"][:], (expected + origins[:, None, :]) / [120.0, 90.0]
    )

    seeded = np.isfinite(expected).all(axis=2)
    np.testing.assert_array_equal(
        refined["keypoint_origin"][:], np.where(seeded, MODEL_PREDICTION_CODE, 0)
    )
    assert refined["keypoint_origin"].dtype == np.dtype("uint8")
    assert not refined["keypoint_manual_edit"][:].any()
    np.testing.assert_array_equal(
        np.isfinite(refined["keypoint_confidences"][:]), seeded
    )
    np.testing.assert_allclose(refined["confidence"][:], [0.9, 0.9, np.nan, np.nan, 0.9])
    assert read_reason_labels(refined).tolist() == [
        "model_prediction_seed",
        "model_prediction_seed",
        "no_model_prediction",
        "no_model_prediction",
        "model_prediction_seed",
    ]

    # Rows are joined on the acquisition frame, never on row position or on
    # the two stores' unrelated instance keys.
    assert refined["source_acquisition_frame_index"][:].tolist() == [5, 10, 15, 20, 25]
    assert refined["source_prediction_row_index"][:].tolist() == [1, 4, 3, -1, 5]
    assert refined["source_prediction_instance_key"][:].tolist() == [1001, 1004, 1003, 0, 1005]
    assert refined["instance_key"][:].tolist() == [7000, 7001, 7002, 7003, 7004]
    assert refined["frame_indices"][:].tolist() == [0, 1, 2, 3, 4]
    assert refined["source_crop_row_ids"][:].tolist() == [0, 1, 2, 3, 4]

    assert report["counts"] == {
        "rows": 5,
        "keypoints_per_row": 5,
        "rows_with_points": 3,
        "rows_with_every_point": 1,
        "rows_without_points": 2,
        "rows_frame_not_in_source_run": 1,
        "rows_source_row_failed": 1,
        "rows_every_point_outside_crop": 0,
        "rows_seeded_through_identical_origin": 2,
        "rows_seeded_through_different_origin": 1,
        "points_seeded": 12,
        "points_missing": 13,
        "points_given_but_outside_crop": 2,
    }
    assert report["origin_by_pixel_source"] == {
        "acquisition_crop_video_lossless": {"identical_origin": 2, "different_origin": 0},
        "sampled_images_full_fallback": {"identical_origin": 0, "different_origin": 1},
    }


def test_the_candidate_is_complete_unselected_unreviewed_and_traceable(
    tmp_path: Path,
) -> None:
    training, source = _five_point_case(tmp_path)
    report = _seed(training, source)

    root = _open(training)
    binding = _open(source)["keypoints_runs"][SOURCE_RUN].attrs["pose_model_schema_binding"]
    for family in ("keypoints_runs", "refined_keypoints_runs"):
        parent = root[family]
        run = parent[NAME]
        assert run.attrs[RUN_COMPLETION_STATUS_ATTR] == RUN_STATUS_COMPLETE
        assert run.attrs["stage_selector_eligible"] is False
        assert KEYPOINT_REVIEW_STATUS_ATTR not in run.attrs
        for selector in (
            "latest",
            "latest_complete",
            "authoritative_run",
            KEYPOINT_REVIEW_STATUS_LATEST_ATTR,
        ):
            assert selector not in parent.attrs
        assert run.attrs["schema_id"] == "palette.training.keypoint_prediction_candidate"
        assert run.attrs["source_crop_run"] == CROP_RUN
        assert run.attrs["keypoint_labels"] == LABELS_5
        assert run.attrs["kpt_shape"] == [5, 2]
        assert run.attrs["pose_schema"]["name"] == "traditional_v2"
        assert run.attrs["skeleton_id"] == "pose_skel_traditional_v2"

        record = run.attrs["source_model_prediction"]
        assert record["review_state"] == "unreviewed_candidate"
        assert record["source_zarr_path"] == str(source.resolve())
        assert record["source_run"] == f"keypoints_runs/{SOURCE_RUN}"
        assert record["recording_id"] == RECORDING_ID
        assert record["pose_model_schema_binding"] == binding
        assert record["pose_model_schema_binding_sha256"] == binding["binding_sha256"]
        assert record["model_sha256"] == MODEL_SHA256
        assert record["source_skeleton_id"] == "pose_skel_pytest"
        assert record["preprocessing"]["profile_id"] == "pytest_pose_profile_v1"
        assert len(record["preprocessing"]["preprocessing_digest"]) == 64
        # This source run has no manifest and says nothing about model pixels.
        assert record["source_run_manifest"] is None
        assert "model_input_pixels" not in record
        assert record["frame_match"]["training_frame_array"] == (
            f"crop_runs/{CROP_RUN}/source_acquisition_frame_index"
        )
        assert record["counts"] == report["counts"]
        provenance = run.attrs["run_provenance"]
        assert provenance["command"] == "import_keypoint_predictions_to_training_store"
        assert provenance["input_run_ids"]["model_sha256"] == MODEL_SHA256
        assert provenance["input_artifacts"][0]["path"] == str(source.resolve())

    refined = root["refined_keypoints_runs"][NAME]
    assert refined.attrs["source_keypoints_run"] == NAME
    assert refined.attrs["keypoint_origin_codes"] == {
        "missing": 0,
        "manual": 3,
        "model_prediction": 5,
        "manual_not_visible": 6,
    }
    # No row is a label until a person saves it.
    for flag in ("usable_keypoints", "refined_success", "edit_applied"):
        assert not refined[flag][:].any()

    # The never-edited copy holds the same seed, and no origin arrays.
    raw = root["keypoints_runs"][NAME]
    np.testing.assert_array_equal(
        raw["keypoints_roi"][:], refined["keypoints_roi"][:].astype(np.float32)
    )
    np.testing.assert_array_equal(
        raw["keypoint_valid"][:], np.isfinite(refined["keypoints_roi"][:]).all(axis=2)
    )
    assert raw["pose_success"][:].tolist() == [True, True, False, False, True]
    assert "keypoint_origin" not in raw and "usable_keypoints" not in raw


def test_the_source_runs_model_pixel_record_is_carried_when_it_has_one(
    tmp_path: Path,
) -> None:
    training, source = _five_point_case(tmp_path)
    pixels = {
        "mapping": "limited_to_full_stretch_v1",
        "matches_roi_pixel_contract": False,
    }
    run = _open(source, "r+")["keypoints_runs"][SOURCE_RUN]
    run.attrs["preprocessing"] = _preprocessing(
        {"decoded_dtype": "uint8", "model_input_pixels": pixels}
    )

    _seed(training, source)

    record = _open(training)["refined_keypoints_runs"][NAME].attrs["source_model_prediction"]
    assert record["model_input_pixels"] == pixels


def test_a_nineteen_point_source_seeds_a_nineteen_point_candidate(tmp_path: Path) -> None:
    points = np.stack([_row(3.0, 19), _row(1.0, 19)])
    points[1, 18] = np.nan  # no snout_tip on the second frame
    source = _write_source(
        tmp_path / "rec_analysis.zarr",
        labels=LABELS_19,
        frames=[40, 41],
        origins=[[20, 30], [22, 31]],
        points_roi=points,
    )
    training = _write_training(
        tmp_path / "rec_training.zarr", frames=[41, 40], origins=[[22, 31], [20, 30]]
    )

    report = _seed(training, source, target_pose_schema="head_tail11_fins_v2")

    assert report["counts"]["keypoints_per_row"] == 19
    assert report["counts"]["points_seeded"] == 37
    refined = _open(training)["refined_keypoints_runs"][NAME]
    assert refined["keypoints_roi"].shape == (2, 19, 2)
    assert refined["keypoint_origin"].shape == (2, 19)
    # Training row 0 is frame 41, the source run's second row.
    np.testing.assert_array_equal(
        refined["keypoints_roi"][:], points[[1, 0]].astype(np.float64)
    )
    assert refined["keypoint_origin"][0].tolist() == [MODEL_PREDICTION_CODE] * 18 + [0]
    assert refined.attrs["keypoint_labels"] == LABELS_19
    assert refined.attrs["pose_schema"]["name"] == "head_tail11_fins_v2"
    assert refined.attrs["skeleton_id"] == "pose_skel_head_tail11_fins_v2"
    assert refined.attrs["kpt_shape"] == [19, 2]


# --- a run published by the real keypoint publisher ------------------------------


def _published_v2_source(tmp_path: Path, *, production_candidate: bool = True) -> Path:
    """The v2 publisher's own output: four rows on frames 0, 0, 2, 3 of a 100x80 frame."""

    dimensions, arrays, crop, crop_manifest, binding, preprocessing = (
        v2_fixtures._keypoint_fixture()
    )
    prepared = prepare_raw_keypoint_v2_snapshot(
        arrays,
        dimensions=dimensions,
        source_crop_arrays=crop,
        source_crop_manifest=crop_manifest,
        pose_model_schema_binding=binding,
        preprocessing=preprocessing,
    )
    disposition = (
        KeypointPublicationDisposition(
            mode=KEYPOINT_PUBLICATION_MODE_PRODUCTION_CANDIDATE,
            publication_owner_uuid=uuid.uuid4().hex,
            run_provenance=_provenance(),
        )
        if production_candidate
        else KeypointPublicationDisposition()
    )
    shadow_root = tmp_path / "published"
    publication = publish_selector_ineligible_keypoint_snapshot(
        prepared,
        destination=shadow_root / "rec_analysis.zarr",
        run_id=SOURCE_RUN,
        shadow_root=shadow_root,
        created_by="pytest",
        disposition=disposition,
    )
    # Intake stamps the recording identity on a real analysis Zarr.
    _open(publication.output_path, "r+").attrs["recording_id"] = RECORDING_ID
    return publication.output_path


def _bind_crop_run(source: Path) -> None:
    """Put the crop run the published keypoint run binds beside it, as on disk."""

    _dimensions, _arrays, _crop, crop_manifest, _binding_, _preprocessing_ = (
        v2_fixtures._keypoint_fixture()
    )
    parent = require_runs_parent(_open(source, "r+"), "crop_runs")
    parent.create_group("crop_v2_source").attrs["run_manifest"] = crop_manifest


def _v2_training(tmp_path: Path, frames: list[int]) -> tuple[Path, np.ndarray]:
    _dimensions, arrays, crop, *_rest = v2_fixtures._keypoint_fixture()
    by_frame = {int(frame): row for row, frame in enumerate(arrays["frame_indices"])}
    origins = [
        crop["roi_coordinates_full"][by_frame[frame]].tolist() if frame in by_frame else [0, 0]
        for frame in frames
    ]
    training = _write_training(
        tmp_path / "rec_training.zarr",
        frames=frames,
        origins=origins,
        crop_hw=(20, 20),
        frame_hw=(80, 100),
    )
    return training, arrays["keypoints_roi"]


def test_a_run_from_the_real_keypoint_publisher_is_read_with_its_manifest_digests(
    tmp_path: Path,
) -> None:
    source = _published_v2_source(tmp_path)
    training, points = _v2_training(tmp_path, frames=[2, 3, 1])

    report = _seed(training, source, target_pose_schema="traditional_v1")

    manifest = _open(source)["keypoints_runs"][SOURCE_RUN].attrs["run_manifest"]
    assert report["source_run_manifest_payload_digest"] == manifest["payload_digest"]
    refined = _open(training)["refined_keypoints_runs"][NAME]
    record = refined.attrs["source_model_prediction"]
    assert record["source_run_manifest"]["payload_digest"] == manifest["payload_digest"]
    assert record["source_run_manifest"]["logical_content_digest"] == (
        manifest["payload"]["logical_content"]["digest"]
    )
    assert record["source_crop_snapshot"] == manifest["payload"]["source_crop_snapshot"]
    assert record["preprocessing"]["preprocessing_digest"] == (
        manifest["payload"]["preprocessing"]["preprocessing_digest"]
    )
    # Frame 2 is predicted; frame 3 is a failed row; frame 1 has no source row.
    np.testing.assert_array_equal(refined["keypoints_roi"][0], points[2].astype(np.float64))
    assert np.isnan(refined["keypoints_roi"][1:]).all()
    assert report["counts"]["rows_source_row_failed"] == 1
    assert report["counts"]["rows_frame_not_in_source_run"] == 1
    # The bound crop run is not in this Zarr, so only the two roots were compared.
    assert report["source_run_recording_identity"] is None


def test_a_frame_with_two_source_rows_cannot_be_matched(tmp_path: Path) -> None:
    source = _published_v2_source(tmp_path)
    training, _points = _v2_training(tmp_path, frames=[0, 2])
    before = _tree(training)

    with pytest.raises(ValueError, match="more than one row on 1 of its frames"):
        _seed(training, source, target_pose_schema="traditional_v1")
    assert _tree(training) == before


def test_a_run_published_without_the_completion_contract_is_refused(
    tmp_path: Path,
) -> None:
    source = _published_v2_source(tmp_path, production_candidate=False)
    training, _points = _v2_training(tmp_path, frames=[2])

    with pytest.raises(ValueError, match="is not complete"):
        _seed(training, source, target_pose_schema="traditional_v1")


def test_the_recording_the_source_run_was_made_for_must_be_this_one(
    tmp_path: Path,
) -> None:
    # Both roots say RECORDING_ID, but the crop run the keypoint run binds by
    # manifest digest was made for recording "keypoint_v2_canary".
    source = _published_v2_source(tmp_path)
    _bind_crop_run(source)
    training, _points = _v2_training(tmp_path, frames=[2])
    before = _tree(training)

    with pytest.raises(ValueError, match="was made for recording 'keypoint_v2_canary'"):
        _seed(training, source, target_pose_schema="traditional_v1")
    assert _tree(training) == before

    for path in (source, training):
        _open(path, "r+").attrs["recording_id"] = "keypoint_v2_canary"
    report = _seed(training, source, target_pose_schema="traditional_v1")
    assert report["source_run_recording_identity"] == "keypoint_v2_canary"


# --- refusals ---------------------------------------------------------------------


def _drop_training_array(name: str):
    def damage(training: Path, source: Path) -> None:
        del _open(training, "r+")["crop_runs"][CROP_RUN][name]

    return damage


def _source_not_complete(training: Path, source: Path) -> None:
    run = _open(source, "r+")["keypoints_runs"][SOURCE_RUN]
    run.attrs[RUN_COMPLETION_STATUS_ATTR] = "running"


def _two_crop_rows_on_one_frame(training: Path, source: Path) -> None:
    crop = _open(training, "r+")["crop_runs"][CROP_RUN]
    for name in seed.TRAINING_FRAME_ARRAYS:
        crop[name][:] = [5, 10, 10, 20, 25]


def _no_frame_array(training: Path, source: Path) -> None:
    crop = _open(training, "r+")["crop_runs"][CROP_RUN]
    for name in seed.TRAINING_FRAME_ARRAYS:
        del crop[name]


def _frame_arrays_disagree(training: Path, source: Path) -> None:
    _open(training, "r+")["crop_runs"][CROP_RUN]["source_frame_indices"][0] = 6


def _no_frame_in_common(training: Path, source: Path) -> None:
    crop = _open(training, "r+")["crop_runs"][CROP_RUN]
    for name in seed.TRAINING_FRAME_ARRAYS:
        crop[name][:] = [101, 102, 103, 104, 105]


def _other_recording(training: Path, source: Path) -> None:
    _open(source, "r+").attrs["recording_id"] = "source_recording_" + "6" * 64


def _folder_name_as_identity(training: Path, source: Path) -> None:
    del _open(training, "r+").attrs["recording_id"]
    _open(training, "r+").attrs["recording_name"] = "rec"


def _not_a_training_zarr(training: Path, source: Path) -> None:
    _open(training, "r+").attrs["zarr_purpose"] = "analysis"


def _other_camera_frame(training: Path, source: Path) -> None:
    run = _open(source, "r+")["keypoints_runs"][SOURCE_RUN]
    schema = dict(run.attrs["logical_schema"])
    schema["dimensions"] = {**schema["dimensions"], "source_width": 4512}
    run.attrs["logical_schema"] = schema


def _tampered_binding(training: Path, source: Path) -> None:
    run = _open(source, "r+")["keypoints_runs"][SOURCE_RUN]
    binding = json.loads(json.dumps(run.attrs["pose_model_schema_binding"]))
    binding["pose_schema"]["keypoint_labels"][3] = "tail_tip"
    binding["pose_schema"]["keypoint_labels"][4] = "snout_tip"
    run.attrs["pose_model_schema_binding"] = binding


def _no_binding(training: Path, source: Path) -> None:
    run = _open(source, "r+")["keypoints_runs"][SOURCE_RUN]
    del run.attrs["pose_model_schema_binding"]


def _full_frame_points_disagree(training: Path, source: Path) -> None:
    run = _open(source, "r+")["keypoints_runs"][SOURCE_RUN]
    values = run["keypoints_img"][:]
    values[1, 0] += 3.0
    run["keypoints_img"][:] = values


def _crop_not_complete(training: Path, source: Path) -> None:
    crop = _open(training, "r+")["crop_runs"][CROP_RUN]
    crop.attrs[RUN_COMPLETION_STATUS_ATTR] = "running"


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (_source_not_complete, "is not complete; predictions are imported only"),
        (_drop_training_array("roi_coordinates_full"), "is not anchored in the camera frame"),
        (_crop_not_complete, f"crop_runs/{CROP_RUN} is not complete"),
        (_two_crop_rows_on_one_frame, "1 frame\\(s\\) have more than one crop row"),
        (_no_frame_array, "records no acquisition frame per row"),
        (_frame_arrays_disagree, "source_acquisition_frame_index and source_frame_indices disagree"),
        (_no_frame_in_common, "None of the 5 frames"),
        (_other_recording, "but the source Zarr is recording"),
        (_folder_name_as_identity, "training Zarr does not state a recording_id"),
        (_not_a_training_zarr, "not a training Zarr"),
        (_other_camera_frame, "camera frame is 90x4512"),
        (_tampered_binding, "invalid pose-model schema binding"),
        (_no_binding, "carries no pose-model schema binding"),
        (_full_frame_points_disagree, "keypoints_img is not keypoints_roi moved by one crop origin"),
    ],
)
def test_stores_that_do_not_fit_each_other_are_refused(
    tmp_path: Path, damage, reason: str
) -> None:
    training, source = _five_point_case(tmp_path)
    damage(training, source)
    before = _tree(training)

    with pytest.raises(ValueError, match=reason):
        _seed(training, source)
    assert _tree(training) == before


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        # A five-label source is not a nineteen-point label set.
        ({"target_pose_schema": "head_tail11_fins_v2"}, "does not accept the source run's labels"),
        # Same number of labels is not enough: traditional_v1 has three.
        ({"target_pose_schema": "traditional_v1"}, "does not accept the source run's labels"),
        ({"target_pose_schema": "no_such_schema"}, "is not a Palette pose schema"),
        ({"source_run": "refined_keypoints_runs/some_run"}, "must be a raw keypoint run"),
        ({"source_run": "no_such_run"}, "holds no keypoints_runs/no_such_run"),
        ({"crop_run": "no_such_crop"}, "holds no crop_runs/no_such_crop"),
        ({"run_name": "nested/name"}, "must be one run name"),
    ],
)
def test_a_request_the_stores_cannot_meet_is_refused(
    tmp_path: Path, overrides: dict, reason: str
) -> None:
    training, source = _five_point_case(tmp_path)
    before = _tree(training)

    with pytest.raises(ValueError, match=reason):
        _seed(training, source, **overrides)
    assert _tree(training) == before


def test_labels_in_another_order_are_refused(tmp_path: Path) -> None:
    reordered = [*LABELS_19[:17], LABELS_19[18], LABELS_19[17]]
    source = _write_source(
        tmp_path / "rec_analysis.zarr",
        labels=reordered,
        frames=[40],
        origins=[[20, 30]],
        points_roi=_row(3.0, 19)[None],
    )
    training = _write_training(tmp_path / "rec_training.zarr", frames=[40], origins=[[20, 30]])

    with pytest.raises(ValueError, match="does not accept the source run's labels"):
        _seed(training, source, target_pose_schema="head_tail11_fins_v2")


def test_an_existing_run_of_the_same_name_is_never_overwritten(tmp_path: Path) -> None:
    training, source = _five_point_case(tmp_path)
    _seed(training, source)
    before = _tree(training)

    for apply in (False, True):
        with pytest.raises(ValueError, match="already exist"):
            _seed(training, source, apply=apply)
    assert _tree(training) == before

    # One family is enough to refuse: nothing is completed around an old run.
    other = "only_refined_exists"
    require_runs_parent(_open(training, "r+"), "refined_keypoints_runs").create_group(other)
    before = _tree(training)
    with pytest.raises(ValueError, match=f"refined_keypoints_runs/{other} already exist"):
        _seed(training, source, run_name=other)
    assert _tree(training) == before


def test_a_failed_write_leaves_nothing_behind(tmp_path: Path, monkeypatch) -> None:
    training, source = _five_point_case(tmp_path)
    before = _tree(training)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    # The raw run is already complete when the refined run's last array fails.
    monkeypatch.setattr(seed, "write_reason_columns", fail)
    with pytest.raises(OSError, match="disk full"):
        _seed(training, source)

    assert _tree(training) == before
    root = _open(training)
    assert "keypoints_runs" not in root and "refined_keypoints_runs" not in root


# --- the store's lock and metadata ---------------------------------------------------


def test_the_write_holds_the_stores_lock_and_never_consolidates(
    tmp_path: Path, monkeypatch
) -> None:
    training, source = _five_point_case(tmp_path)
    # The chain consolidates the root once, when the crops are bound.
    consolidate_metadata_capture_expected_warnings(training)
    root_metadata = (training / "zarr.json").read_bytes()
    held: list[bool] = []
    write_candidate = seed._write_candidate

    def watched(*args: object, **kwargs: object) -> None:
        held.append(archive_publication_lock_held_by_current_thread(training))
        write_candidate(*args, **kwargs)

    monkeypatch.setattr(seed, "_write_candidate", watched)
    _seed(training, source)

    assert held == [True]
    assert not archive_publication_lock_held_by_current_thread(training)
    # The consolidated root still lists what it listed; the candidate is found
    # by direct reads, which is how the labeling backend opens the store.
    assert (training / "zarr.json").read_bytes() == root_metadata
    assert NAME in _open(training)["refined_keypoints_runs"]


# --- a store built by the training-store chain ---------------------------------------


def test_a_crop_run_published_by_the_training_store_chain_is_seeded(
    tmp_path: Path, monkeypatch
) -> None:
    try:
        scratch = Path(tempfile.mkdtemp(prefix="palette-seed-test-", dir="/var/tmp"))
    except OSError:
        pytest.skip("no writable local folder outside /tmp to stand in for node scratch")
    try:
        monkeypatch.setattr(chain_fixtures, "_NODE_SCRATCH", scratch)
        store, _spec = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
        chain_fixtures._seed_review(store)
        chain_fixtures._review_and_accept(store, monkeypatch)
        chain_fixtures._add_crops(store, tmp_path)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    root = _open(store)
    crop = root["crop_runs"][chain_fixtures.CROP_RUN]
    # What the chain's crop publisher writes, and what the seed relies on.
    assert crop_anchoring(root, crop) == ANCHORED
    frames = crop["source_acquisition_frame_index"][:].astype(np.int64)
    np.testing.assert_array_equal(crop["source_frame_indices"][:], frames)
    assert set(frames.tolist()) <= set(root["raw_video/original_frame_indices"][:].tolist())
    origins = crop["roi_coordinates_full"][:].astype(np.int64)
    rows = int(frames.shape[0])
    assert rows >= 1 and crop["roi_images"].shape[1:] == (16, 16)
    root_metadata = (store / "zarr.json").read_bytes()

    # The model's own crop sits 3 px left and 2 px above every training crop.
    source = _write_source(
        tmp_path / "rec_analysis.zarr",
        labels=LABELS_5,
        frames=frames.tolist(),
        origins=(origins - [3, 2]).tolist(),
        points_roi=np.stack([_row(4.0, 5)] * rows),
        recording_id=str(root.attrs["recording_id"]),
    )
    report = seed.import_keypoint_predictions_to_training_store(
        store,
        source_zarr=source,
        source_run=SOURCE_RUN,
        crop_run=chain_fixtures.CROP_RUN,
        target_pose_schema="traditional_v2",
        run_name=NAME,
        apply=True,
    )

    assert report["counts"]["rows_seeded_through_different_origin"] == rows
    assert report["training_frame_array"].endswith("/source_acquisition_frame_index")
    refined = _open(store)["refined_keypoints_runs"][NAME]
    np.testing.assert_array_equal(
        refined["keypoints_roi"][:],
        np.stack([_row(4.0, 5) - [3.0, 2.0]] * rows).astype(np.float64),
    )
    np.testing.assert_array_equal(refined["instance_key"][:], crop["instance_key"][:])
    assert (store / "zarr.json").read_bytes() == root_metadata
    session = backend.resolve_review_session(
        str(store), refined_run=NAME, crop_run=chain_fixtures.CROP_RUN, include_all=True
    )
    assert session.recovered_roi_only is False and session.records_point_origin is True


# --- the labeling backend ------------------------------------------------------------


def _editable_case(tmp_path: Path, labels: list[str], schema: str) -> tuple[Path, np.ndarray]:
    """Two 64x64 rows; the second row's last point is not given by the model."""

    points = len(labels)
    head = [[20.0, 30.0], [40.0, 20.0], [40.0, 40.0]]
    rest = [[10.0 + 2 * index, 50.0] for index in range(points - 3)]
    seeded = np.asarray([head + rest, head + rest], dtype=np.float32)
    seeded[1, points - 1] = np.nan
    source = _write_source(
        tmp_path / "rec_analysis.zarr",
        labels=labels,
        frames=[7, 9],
        origins=[[10, 12], [30, 14]],
        points_roi=seeded,
    )
    training = _write_training(
        tmp_path / "rec_training.zarr",
        frames=[7, 9],
        origins=[[10, 12], [30, 14]],
        crop_hw=(64, 64),
    )
    _seed(training, source, target_pose_schema=schema)
    return training, seeded.astype(np.float64)


def _runtime(tmp_path: Path, training: Path) -> tuple[LabelingStore, KeypointRuntimeSession]:
    # What the labeling server does for a run-targeted keypoint task.
    session = backend.resolve_review_session(
        str(training), refined_run=NAME, crop_run=CROP_RUN, include_all=True
    )
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.initialize()
    store.assign_recording(recording_id="recording-a", assignee_user="alice")
    store.upsert_task(task_id="task-a", recording_id="recording-a", workflow_kind="keypoints")
    lease = store.create_session(task_id="task-a", user="alice", ttl_seconds=600)
    runtime = KeypointRuntimeSession(
        session_id=lease.session_id,
        task_id="task-a",
        recording_id="recording-a",
        user="alice",
        review_session=session,
        task_roi_indices=np.asarray(session.failures, dtype=np.int64).copy(),
    )
    return store, runtime


def _apply(store: LabelingStore, runtime: KeypointRuntimeSession, apply_id: str) -> dict:
    state = keypoint_checkpoint_state(store, runtime)
    return apply_keypoint_checkpoints(
        store,
        runtime,
        backend,
        apply_id=apply_id,
        checkpoint_snapshot_sha256=str(state["checkpoint_snapshot_sha256"]),
    )


@pytest.mark.parametrize(
    ("labels", "schema"),
    [(LABELS_5, "traditional_v2"), (LABELS_19, "head_tail11_fins_v2")],
)
def test_the_labeling_backend_opens_the_candidate_as_an_anchored_run(
    tmp_path: Path, labels: list[str], schema: str
) -> None:
    training, seeded = _editable_case(tmp_path, labels, schema)

    session = backend.resolve_review_session(
        str(training), refined_run=NAME, crop_run=CROP_RUN, include_all=True
    )

    assert session.recovered_roi_only is False
    assert session.records_point_origin is True
    assert session.immutable_base is False
    assert session.keypoint_labels == labels
    np.testing.assert_array_equal(session.norm_factor, [120.0, 90.0])
    # Every row is in the review queue, with and without include_all.
    assert session.failures.tolist() == [0, 1]
    queued = backend.resolve_review_session(str(training), refined_run=NAME, crop_run=CROP_RUN)
    assert queued.failures.tolist() == [0, 1]
    payload = backend.load_roi_payload(session, 1)
    assert payload["labels"] == labels
    assert payload["points"][0] == [20.0, 30.0]
    assert payload["points"][-1] == [None, None]
    assert payload["roi_image"]["shape"] == [64, 64]
    assert payload["status"]["usable_keypoints"] is False


@pytest.mark.parametrize(
    ("labels", "schema"),
    [(LABELS_5, "traditional_v2"), (LABELS_19, "head_tail11_fins_v2")],
)
def test_an_edit_through_the_labeling_servers_apply_marks_only_changed_points_manual(
    tmp_path: Path, labels: list[str], schema: str
) -> None:
    training, seeded = _editable_case(tmp_path, labels, schema)
    points = len(labels)
    raw_before = _tree(training / "keypoints_runs" / NAME)
    store, runtime = _runtime(tmp_path, training)
    try:
        # Row 0: the person moves one point and leaves the rest where the model put them.
        moved = seeded[0].copy()
        moved[3] = [33.0, 44.0]
        runtime.position = 0
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points", points=moved.tolist()
        )
        # Row 1: the person places the point the model did not give.
        completed = seeded[1].copy()
        completed[points - 1] = [12.0, 13.0]
        runtime.position = 1
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points", points=completed.tolist()
        )
        result = _apply(store, runtime, "apply-candidate")
        assert result["applied_checkpoint_count"] == 2
    finally:
        store.close()

    refined = _open(training)["refined_keypoints_runs"][NAME]
    np.testing.assert_array_equal(refined["keypoints_roi"][0], moved)
    np.testing.assert_array_equal(refined["keypoints_roi"][1], completed)
    expected_origin = np.full((2, points), MODEL_PREDICTION_CODE, dtype=np.uint8)
    expected_origin[0, 3] = MANUAL_CODE
    expected_origin[1, points - 1] = MANUAL_CODE
    np.testing.assert_array_equal(refined["keypoint_origin"][:], expected_origin)
    np.testing.assert_array_equal(
        refined["keypoint_manual_edit"][:], expected_origin == MANUAL_CODE
    )
    # Saved rows are usable labels now, with full-frame positions from the crop origin.
    assert refined["usable_keypoints"][:].tolist() == [True, True]
    assert refined["refined_success"][:].tolist() == [True, True]
    np.testing.assert_array_equal(refined["keypoints_img"][0, 3], [43.0, 56.0])
    np.testing.assert_array_equal(refined["keypoints_img"][1, points - 1], [42.0, 27.0])
    assert "training_eligible" not in refined
    # The row still says its points started as a model's, and that a person saved it.
    assert read_reason_labels(refined).tolist() == [
        "model_prediction_seed|manual_correction"
    ] * 2
    # A person's edits do not make the run reviewed, selected, or change the seed.
    assert KEYPOINT_REVIEW_STATUS_ATTR not in refined.attrs
    assert _tree(training / "keypoints_runs" / NAME) == raw_before


def test_a_direct_backend_save_and_clear_record_manual_origin(tmp_path: Path) -> None:
    training, seeded = _editable_case(tmp_path, LABELS_5, "traditional_v2")
    session = backend.resolve_review_session(
        str(training), refined_run=NAME, crop_run=CROP_RUN, include_all=True
    )

    moved = seeded[0].copy()
    moved[4] = [5.0, 6.0]
    backend.save_roi_correction(session, position=0, points=moved.tolist())
    backend.mark_no_keypoints(session, position=1)

    refined = _open(training)["refined_keypoints_runs"][NAME]
    assert refined["keypoint_origin"][0].tolist() == [MODEL_PREDICTION_CODE] * 4 + [MANUAL_CODE]
    # Clearing a row is a person's edit of every point that had a position.
    assert refined["keypoint_origin"][1].tolist() == [MANUAL_CODE] * 4 + [0]
    assert np.isnan(refined["keypoints_roi"][1]).all()
    assert refined["usable_keypoints"][:].tolist() == [True, False]


def test_approving_the_candidate_records_a_training_review_and_selects_nothing(
    tmp_path: Path,
) -> None:
    training, _seeded = _editable_case(tmp_path, LABELS_19, "head_tail11_fins_v2")
    session = backend.resolve_review_session(
        str(training), refined_run=NAME, crop_run=CROP_RUN, include_all=True
    )

    result = backend.apply_review_status(session, state="approved", reviewer="alice")

    assert result["authoritative_approval"] == {
        "attempted": False,
        "reason": "training_zarr_review_only",
    }
    root = _open(training)
    status = root["refined_keypoints_runs"][NAME].attrs[KEYPOINT_REVIEW_STATUS_ATTR]
    assert (status["state"], status["intended_use"]) == ("approved", "training")
    for family in ("keypoints_runs", "refined_keypoints_runs"):
        for selector in (
            "latest",
            "latest_complete",
            "authoritative_run",
            KEYPOINT_REVIEW_STATUS_LATEST_ATTR,
        ):
            assert selector not in root[family].attrs
    # Origin is separate from review: untouched points stay model predictions.
    origin = root["refined_keypoints_runs"][NAME]["keypoint_origin"][:]
    assert (origin[0] == MODEL_PREDICTION_CODE).all()


# --- the command ------------------------------------------------------------------


def test_the_command_is_a_dry_run_unless_told_to_apply(tmp_path: Path, capsys) -> None:
    training, source = _five_point_case(tmp_path)
    before = _tree(training)
    arguments = [
        str(training),
        "--source-zarr",
        str(source),
        "--source-run",
        f"keypoints_runs/{SOURCE_RUN}",
        "--crop-run",
        CROP_RUN,
        "--target-pose-schema",
        "traditional_v2",
        "--run-name",
        NAME,
    ]

    assert seed.main(arguments) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["tool"] == "import_keypoint_predictions_to_training_store"
    assert printed["status"] == "would_write"
    assert printed["counts"]["points_seeded"] == 12
    assert not any(key.startswith("_") for key in printed)
    assert _tree(training) == before

    assert seed.main([*arguments, "--apply"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "written"
    assert NAME in _open(training)["refined_keypoints_runs"]
