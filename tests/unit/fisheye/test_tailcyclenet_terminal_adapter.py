"""TailCycleNet predictions become terminal keypoint arrays the finalizer accepts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fisheye.shared.pose_inference_failure import PoseInferenceFailureCode
from fisheye.shared.pose_model_schema_binding import validate_pose_model_schema_binding
from fisheye.shared.pose_schema import load_schema
from fisheye.shared.tailcyclenet_terminal_adapter import (
    TAILCYCLENET_PREPROCESSING_PROFILE_ID,
    TERMINAL_ARRAY_PATHS,
    TailCycleNetAdapterError,
    apply_limited_to_full_stretch_v1,
    build_tailcyclenet_pose_model_binding,
    build_tailcyclenet_preprocessing,
    build_terminal_keypoint_arrays,
    limited_to_full_stretch_lut,
    pose_schema_labels_and_edges,
    load_tailcyclenet_predictions,
    whole_crop_boxes,
)
from fisheye.shared.zarr.keypoint_manifest import keypoint_preprocessing_from_manifest
from fisheye.shared.zarr.keypoint_successor import TerminalKeypointInferenceBatch
from fisheye.utils.finalize_whole_recording_keypoint_v2 import _SOURCE_ARRAY_PATHS


REPO = Path(__file__).resolve().parents[3]
SCHEMA = REPO / "configs" / "fisheye" / "pose_schemas" / "head_tail11_fins_v2.json"
LABELS = pose_schema_labels_and_edges(load_schema(SCHEMA))[0]
K = len(LABELS)
N = 40
GROUP = "rows"


def _points(frames: int = N) -> pd.DataFrame:
    frame = np.repeat(np.arange(frames, dtype=np.int32), K)
    part = np.tile(np.arange(K), frames)
    return pd.DataFrame(
        {
            "group_id": GROUP,
            "frame": frame,
            "animal_id": "det00",
            "camera": "cam0",
            "bodypart": [LABELS[index] for index in part],
            "x": (100.0 + part * 3.0 + frame * 0.25).astype(np.float32),
            "y": (150.0 + part * 2.0 - frame * 0.5).astype(np.float32),
            "visibility_probability": (0.5 + 0.02 * part).astype(np.float32),
        }
    )


def _windows(frames: int = N, failed: tuple[int, ...] = ()) -> pd.DataFrame:
    starts = list(range(0, frames, 8))
    return pd.DataFrame(
        {
            "group_id": GROUP,
            "window_start": np.asarray(starts, dtype=np.int32),
            "window_stop": np.asarray([min(s + 8, frames) for s in starts], np.int32),
            "outcome": [
                "decode failed" if index in failed else "ok"
                for index in range(len(starts))
            ],
        }
    )


def _session(
    root: Path,
    points: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    frames: int = N,
    complete: bool = True,
    names: list[str] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    quoted = ", ".join(f'"{name}"' for name in (names or LABELS))
    (root / "session.toml").write_text(
        'mode = "2d"\nunits = "px"\n'
        f"names = [{quoted}]\n"
        "prediction_session = true\n"
        f"complete = {'true' if complete else 'false'}\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "group_id": [GROUP],
            "n_frames": np.asarray([frames], np.int32),
            "fps": np.asarray([100.0], np.float32),
            "source_video": ["staged.mp4"],
            "source_frame_start": np.asarray([0], np.int32),
            "source_frame_step": np.asarray([1], np.int32),
            "notes": [""],
        }
    ).to_parquet(root / "groups.pq")
    points.to_parquet(root / "points2d.pq")
    windows.to_parquet(root / "windows.pq")
    return root


def _crop_rows(rows: int = N) -> dict[str, np.ndarray]:
    return {
        "instance_key": np.arange(1000, 1000 + rows, dtype=np.uint64),
        "frame_indices": np.arange(12, 12 + rows, dtype=np.int64),
        "source_acquisition_frame_index": np.arange(12, 12 + rows, dtype=np.int64),
        "roi_coordinates_full": np.stack(
            [np.arange(rows, dtype=np.int32) + 2000, np.full(rows, 700, np.int32)], axis=1
        ),
        "roi_sizes_full": np.full((rows, 2), 384, dtype=np.int32),
    }


def _arrays(tmp_path: Path, points: pd.DataFrame, windows: pd.DataFrame) -> dict:
    predictions = load_tailcyclenet_predictions(
        _session(tmp_path / "pred", points, windows),
        expected_frames=N,
        keypoint_labels=LABELS,
    )
    return build_terminal_keypoint_arrays(
        predictions, keypoint_labels=LABELS, **_crop_rows()
    )


def _as_finalizer_batch(arrays: dict) -> TerminalKeypointInferenceBatch:
    """Narrow exactly as ``clip_terminal_result_from_yolo_arrays`` does."""

    return TerminalKeypointInferenceBatch(
        instance_key=arrays["instance_key"],
        keypoints_roi=arrays["keypoints_roi"].astype(np.float32),
        keypoint_confidences=arrays["keypoint_confidences"].astype(np.float32),
        pose_confidence=arrays["confidence"].astype(np.float32),
        pose_bbox_xyxy_roi=arrays["pose_bbox_xyxy_roi"].astype(np.float32),
        pose_success=arrays["detection_success"],
    )


def test_roster_matches_the_finalizer() -> None:
    assert TERMINAL_ARRAY_PATHS == _SOURCE_ARRAY_PATHS


def test_mapping_is_the_declared_stretch_without_rounding_ties() -> None:
    lut = limited_to_full_stretch_lut()
    assert lut.dtype == np.uint8 and lut.shape == (256,)
    assert lut[0] == 0 and lut[16] == 0 and lut[17] == 1
    assert lut[235] == 255 and lut[255] == 255 and lut[125] == 127
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert np.array_equal(apply_limited_to_full_stretch_v1(pixels), lut.reshape(16, 16))
    with pytest.raises(TailCycleNetAdapterError):
        apply_limited_to_full_stretch_v1(pixels.astype(np.float32))


def test_whole_crop_boxes_shape_and_corners() -> None:
    boxes = whole_crop_boxes(5, crop_width=384, crop_height=384)
    assert boxes.shape == (1, 5, 2, 2) and boxes.dtype == np.float32
    assert np.array_equal(boxes[0, 3], np.asarray([[0, 0], [384, 384]], np.float32))


def test_complete_predictions_become_rows_in_crop_order(tmp_path: Path) -> None:
    arrays = _arrays(tmp_path, _points(), _windows())
    crop = _crop_rows()
    assert tuple(arrays) == _SOURCE_ARRAY_PATHS
    assert arrays["detection_success"].all()
    assert not arrays["pose_failure_codes"].any()
    assert np.array_equal(arrays["instance_key"], crop["instance_key"])
    assert np.array_equal(arrays["frame_indices"], crop["frame_indices"])
    assert np.array_equal(arrays["source_crop_row_ids"], np.arange(N))
    assert arrays["keypoints_roi"].dtype == np.float64
    assert arrays["pose_bbox_xyxy_roi"].dtype == np.float32
    bladder, eye_left = LABELS.index("swim_bladder"), LABELS.index("eye_left")
    assert arrays["keypoints_roi"][7, eye_left].tolist() == pytest.approx(
        [100.0 + eye_left * 3.0 + 7 * 0.25, 150.0 + eye_left * 2.0 - 7 * 0.5]
    )
    assert np.allclose(
        arrays["keypoints_img"],
        arrays["keypoints_roi"] + crop["roi_coordinates_full"][:, None, :],
    )
    # Row score: the smallest visibility among swim bladder and the two eyes.
    assert arrays["confidence"][0] == pytest.approx(0.5 + 0.02 * bladder, abs=1e-6)
    box = arrays["pose_bbox_xyxy_roi"][0]
    assert box[0] == pytest.approx(100.0 - 8.0) and box[2] == pytest.approx(
        100.0 + (K - 1) * 3.0 + 8.0
    )
    assert np.allclose(
        arrays["pose_bbox_xyxy_img"][:, :2],
        arrays["pose_bbox_xyxy_roi"][:, :2] + crop["roi_coordinates_full"],
    )
    _as_finalizer_batch(arrays)


def test_out_of_crop_point_is_nan_and_row_survives(tmp_path: Path) -> None:
    points = _points()
    tip = (points["frame"] == 3) & (points["bodypart"] == "tail_tip")
    points.loc[tip, "x"] = np.float32(384.0)
    arrays = _arrays(tmp_path, points, _windows())
    index = LABELS.index("tail_tip")
    assert arrays["detection_success"][3]
    assert np.isnan(arrays["keypoints_roi"][3, index]).all()
    assert np.isnan(arrays["keypoint_confidences"][3, index])
    assert np.isfinite(arrays["keypoints_roi"][3, LABELS.index("eye_left")]).all()
    _as_finalizer_batch(arrays)


def test_missing_head_point_fails_the_row_with_nan_payload(tmp_path: Path) -> None:
    points = _points()
    eye = (points["frame"] == 5) & (points["bodypart"] == "eye_right")
    points.loc[eye, "y"] = np.float32(-1.0)
    arrays = _arrays(tmp_path, points, _windows())
    assert not arrays["detection_success"][5]
    assert arrays["pose_failure_codes"][5] == int(
        PoseInferenceFailureCode.INSUFFICIENT_KEYPOINT_COUNT
    )
    for name in ("keypoints_roi", "keypoints_img", "keypoint_confidences"):
        assert np.isnan(arrays[name][5]).all()
    assert np.isnan(arrays["confidence"][5])
    assert np.isnan(arrays["pose_bbox_xyxy_roi"][5]).all()
    assert arrays["detection_success"].sum() == N - 1
    _as_finalizer_batch(arrays)


def test_failed_window_rows_are_terminal_failures(tmp_path: Path) -> None:
    points = _points()
    points = points[(points["frame"] < 8) | (points["frame"] >= 16)]
    arrays = _arrays(tmp_path, points, _windows(failed=(1,)))
    failed = np.zeros(N, dtype=bool)
    failed[8:16] = True
    assert np.array_equal(~arrays["detection_success"], failed)
    assert set(arrays["pose_failure_codes"][failed].tolist()) == {
        int(PoseInferenceFailureCode.KEYPOINT_PAYLOAD_MISSING)
    }
    assert np.isnan(arrays["keypoints_roi"][failed]).all()
    _as_finalizer_batch(arrays)


def test_missing_rows_without_a_failed_window_are_refused(tmp_path: Path) -> None:
    points = _points()
    points = points[points["frame"] != 20]
    with pytest.raises(TailCycleNetAdapterError, match="no failed window explains"):
        _arrays(tmp_path, points, _windows())


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda p: pd.concat([p, p.iloc[:1]]), "repeat a frame and label"),
        (lambda p: p.assign(animal_id=["det00", "det01"] * (len(p) // 2)), "one animal"),
        (
            lambda p: p.assign(bodypart=p["bodypart"].replace("snout_tip", "nose")),
            "outside the binding",
        ),
        (lambda p: p.assign(frame=p["frame"] + 1), "outside the group"),
    ],
)
def test_malformed_point_tables_are_refused(tmp_path: Path, mutate, match) -> None:
    with pytest.raises(TailCycleNetAdapterError, match=match):
        _arrays(tmp_path, mutate(_points()), _windows())


def test_incomplete_or_mislabelled_sessions_are_refused(tmp_path: Path) -> None:
    with pytest.raises(TailCycleNetAdapterError, match="not a complete prediction"):
        load_tailcyclenet_predictions(
            _session(tmp_path / "a", _points(), _windows(), complete=False),
            expected_frames=N,
            keypoint_labels=LABELS,
        )
    with pytest.raises(TailCycleNetAdapterError, match="names differ"):
        load_tailcyclenet_predictions(
            _session(tmp_path / "b", _points(), _windows(), names=LABELS[::-1]),
            expected_frames=N,
            keypoint_labels=LABELS,
        )
    with pytest.raises(TailCycleNetAdapterError, match="exactly the expected frames"):
        load_tailcyclenet_predictions(
            _session(tmp_path / "c", _points(), _windows()),
            expected_frames=N + 1,
            keypoint_labels=LABELS,
        )


def test_crop_rows_must_match_the_prediction_frames(tmp_path: Path) -> None:
    predictions = load_tailcyclenet_predictions(
        _session(tmp_path / "pred", _points(), _windows()),
        expected_frames=N,
        keypoint_labels=LABELS,
    )
    short = {name: value[:-1] for name, value in _crop_rows().items()}
    with pytest.raises(TailCycleNetAdapterError, match="count, dtype or shape"):
        build_terminal_keypoint_arrays(predictions, keypoint_labels=LABELS, **short)
    wrong = _crop_rows()
    wrong["instance_key"] = wrong["instance_key"].astype(np.int64)
    with pytest.raises(TailCycleNetAdapterError, match="count, dtype or shape"):
        build_terminal_keypoint_arrays(predictions, keypoint_labels=LABELS, **wrong)


def test_binding_and_preprocessing_validate_under_the_existing_contracts() -> None:
    digest = "2f" * 32
    binding = build_tailcyclenet_pose_model_binding(
        model_sha256=digest,
        pose_schema=load_schema(SCHEMA),
        tailcyclenet_dataset_name="zebrafish-19pt-head-tail11-fins",
    )
    assert validate_pose_model_schema_binding(binding, expected_model_sha256=digest) == binding
    assert binding["pose_schema"]["keypoint_labels"] == LABELS
    with pytest.raises(ValueError):
        validate_pose_model_schema_binding(binding, expected_model_sha256="3f" * 32)

    reference = build_tailcyclenet_preprocessing(
        cache_manifest_sha256="aa" * 32,
        cache_payload_sha256="bb" * 32,
        source_pixel_dtype="uint8",
        source_pixel_shape=[N, 384, 384],
        source_pixel_contract={"name": "orange_mono_pynvvc_luma_uint8_v1"},
        roi_provider={"crop_run": "crop_hybrid", "record_sha256": "cc" * 32},
        staged_input={"container": "mp4", "codec": "libx264", "qp": 0, "frames": N},
        tailcyclenet_identity={"commit": "6f39088", "lock_sha256": "dd" * 32},
        command=["tcn", "infer", "--videos", "staged.mp4"],
        dataset_name="zebrafish-19pt-head-tail11-fins",
    )
    manifest = reference.as_manifest()
    assert manifest["profile_id"] == TAILCYCLENET_PREPROCESSING_PROFILE_ID
    assert manifest["document"]["model_input_pixels"]["matches_roi_pixel_contract"] is False
    document = manifest["document"]
    assert document["source_pixel_dtype"] == "|u1"
    assert document["coordinate_contract_mode"] == "legacy_noncanonical"
    assert document["box_prompt"] == "whole_crop"
    assert document["program_decoded_channels"] == "rgb24_three_equal_channels"
    assert document["staged_frame_to_roi_transform"] == {
        "name": "identity",
        "native_shape_hw": [384, 384],
        "model_shape_hw": [384, 384],
        "pad_top": 0,
        "pad_bottom": 0,
        "pad_left": 0,
        "pad_right": 0,
        "coordinate_mapping": "native_xy = model_xy - [pad_left, pad_top]",
    }
    assert document["result_coordinate_contract"] == (
        "external_program_result_xy_in_staged_frame_px_staged_frame_is_native_roi_grid_v1"
    )
    assert document["result_pixel_convention"] == "inherited_from_palette_training_labels_v1"
    assert document["model_input_pixels"]["formula"] == (
        "clip(round((y - 16) * 255 / 219), 0, 255)"
    )
    # Fields that describe Palette's detector preprocessing must not appear.
    for absent in (
        "model_input_transform",
        "model_input_mode",
        "model_input_stride",
        "model_input_contract",
        "model_input_runtime",
        "observed_runtime",
        "observed_input_mode_effective",
    ):
        assert absent not in document
    restored = keypoint_preprocessing_from_manifest(manifest)
    assert restored.preprocessing_digest == reference.preprocessing_digest
