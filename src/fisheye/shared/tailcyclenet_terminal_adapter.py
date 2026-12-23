"""Convert TailCycleNet predictions into whole-recording terminal keypoint arrays.

TailCycleNet runs as a separate program in its own environment and is never
imported here.  This module reads the prediction session it writes and builds
the twelve arrays that ``finalize_whole_recording_keypoint_v2`` reads from a
terminal artifact, together with the explicit model binding and the
preprocessing evidence for the cache-fed route.

Design: ``docs/design/2026-12-20-tailcyclenet-production-keypoints``.
Nothing in this module writes a store or runs a model.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fisheye.shared.model_input_transform import resolve_model_input_transform
from fisheye.shared.pose_inference_failure import (
    PoseInferenceFailureCode,
    validate_pose_inference_failure_codes,
)
from fisheye.shared.pose_model_schema_binding import (
    build_explicit_pose_model_schema_binding,
)
from fisheye.shared.pose_schema import PoseSchema
from fisheye.shared.zarr.benchmark_runtime import sha256_file
from fisheye.shared.zarr.keypoint_manifest import KeypointPreprocessingReference


TAILCYCLENET_ENV_IDENTITY_SCHEMA = "tailcyclenet.env_identity.v1"
TAILCYCLENET_PREPROCESSING_PROFILE_ID = "tailcyclenet_flat_cache_v1"
TAILCYCLENET_PREPROCESSING_PROFILE_VERSION = 1
TAILCYCLENET_PREPROCESSING_INPUT_MODE = "flat_bin_node_scratch"
TAILCYCLENET_PIXEL_MAPPING_ID = "limited_to_full_stretch_v1"
TAILCYCLENET_PIXEL_MAPPING_FORMULA = "clip(round((y - 16) * 255 / 219), 0, 255)"
TAILCYCLENET_PROGRAM_DECODED_CHANNELS = "rgb24_three_equal_channels"
TAILCYCLENET_RESULT_COORDINATE_CONTRACT = (
    "external_program_result_xy_in_staged_frame_px_staged_frame_is_native_roi_grid_v1"
)
# The model was trained on Palette's stored label coordinates moved by whole
# pixels only, so its output carries whatever sub-pixel convention those labels
# have.  It is not asserted to be pixel-centre or pixel-corner.
TAILCYCLENET_RESULT_PIXEL_CONVENTION = "inherited_from_palette_training_labels_v1"
TAILCYCLENET_ROW_SCORE_ID = "min_head_visibility_v1"
TAILCYCLENET_BBOX_ID = "finite_point_extent_padded_v1"
TAILCYCLENET_BBOX_PAD_PX = 8.0
TAILCYCLENET_HEAD_LABELS = ("swim_bladder", "eye_left", "eye_right")
TAILCYCLENET_OK_WINDOW_OUTCOME = "ok"
TERMINAL_ARRAY_PATHS = (
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_indices",
    "keypoints_roi",
    "keypoints_img",
    "keypoint_confidences",
    "confidence",
    "pose_bbox_xyxy_roi",
    "pose_bbox_xyxy_img",
    "detection_success",
    "pose_failure_codes",
)


class TailCycleNetAdapterError(ValueError):
    """The prediction session cannot be bound to the requested crop rows."""


def tailcyclenet_environment_identity(environment: Path) -> dict[str, Any]:
    """Read and check one pinned TailCycleNet environment.

    ``environment`` must already be resolved.  The terminal job and the planner
    both call this, so a plan and the job it submits state the same identity.
    """

    identity_path = environment / "IDENTITY.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if (
        not isinstance(identity, dict)
        or identity.get("schema") != TAILCYCLENET_ENV_IDENTITY_SCHEMA
        or Path(str(identity.get("path") or "")).resolve() != environment
    ):
        raise ValueError(
            "TailCycleNet environment identity is missing or names another path."
        )
    for name in ("tcn", ".pixi/envs/default/bin/ffmpeg", ".pixi/envs/default/bin/python"):
        if not (environment / name).is_file():
            raise FileNotFoundError(f"TailCycleNet environment lacks {name}.")
    return {
        "schema": identity["schema"],
        "repo": identity.get("repo"),
        "commit": identity.get("commit"),
        "version": identity.get("version"),
        "pixi_lock_sha256": identity.get("pixi_lock_sha256"),
        "path": str(environment),
        "identity_sha256": sha256_file(identity_path),
    }


def limited_to_full_stretch_lut() -> np.ndarray:
    """Return the 256-entry table of the declared model-input mapping.

    Lili Karashchuk's zebrafish model was trained on frames whose full-range
    luma had been expanded as if it were limited range.  No input value lands
    exactly halfway between two outputs, so the rounding mode cannot matter.
    """

    values = np.arange(256, dtype=np.int64)
    doubled = (values - 16) * 510
    if np.any(np.mod(doubled, 438) == 219):
        raise AssertionError("The declared mapping has a rounding tie.")
    return np.clip(np.rint((values - 16) * 255.0 / 219.0), 0, 255).astype(np.uint8)


def apply_limited_to_full_stretch_v1(pixels: np.ndarray) -> np.ndarray:
    """Map contract uint8 luma to the pixels the TailCycleNet model was trained on."""

    values = np.asarray(pixels)
    if values.dtype != np.dtype(np.uint8):
        raise TailCycleNetAdapterError("Model-input mapping requires uint8 pixels.")
    return limited_to_full_stretch_lut()[values]


def whole_crop_boxes(row_count: int, *, crop_width: int, crop_height: int) -> np.ndarray:
    """Return TailCycleNet's ``--boxes`` array for one animal filling every crop."""

    rows = int(row_count)
    if rows <= 0 or int(crop_width) <= 0 or int(crop_height) <= 0:
        raise TailCycleNetAdapterError("Whole-crop boxes need positive dimensions.")
    boxes = np.zeros((1, rows, 2, 2), dtype=np.float32)
    boxes[..., 1, 0] = float(crop_width)
    boxes[..., 1, 1] = float(crop_height)
    return boxes


@dataclass(frozen=True)
class TailCycleNetPredictions:
    """Dense per-frame predictions in the order of the requested labels."""

    keypoints: np.ndarray
    visibility: np.ndarray
    window_ok: np.ndarray
    window_outcome_histogram: Mapping[str, int]
    session: Mapping[str, Any]

    @property
    def frame_count(self) -> int:
        return int(self.keypoints.shape[0])


def _single(values: Any, *, name: str) -> str:
    unique = sorted({str(value) for value in values})
    if len(unique) != 1:
        raise TailCycleNetAdapterError(
            f"TailCycleNet predictions must hold exactly one {name}; found {unique!r}."
        )
    return unique[0]


def load_tailcyclenet_predictions(
    prediction_dir: Path,
    *,
    expected_frames: int,
    keypoint_labels: Sequence[str],
) -> TailCycleNetPredictions:
    """Read one single-animal, single-camera prediction session.

    A frame may lack points only when a window that covers it did not finish
    ``ok``.  Any other gap, duplicate, extra label or unexpected frame number is
    refused, so a truncated or mismatched table cannot pass as model failures.
    """

    directory = Path(prediction_dir).expanduser().resolve()
    labels = [str(label) for label in keypoint_labels]
    frames = int(expected_frames)
    if frames <= 0 or not labels or len(set(labels)) != len(labels):
        raise TailCycleNetAdapterError("Expected frames and unique labels are required.")
    with (directory / "session.toml").open("rb") as handle:
        session = tomllib.load(handle)
    if session.get("prediction_session") is not True or session.get("complete") is not True:
        raise TailCycleNetAdapterError("TailCycleNet session is not a complete prediction.")
    if session.get("mode") != "2d" or session.get("units") != "px":
        raise TailCycleNetAdapterError("TailCycleNet session is not 2-D pixel output.")
    if [str(name) for name in session.get("names", [])] != labels:
        raise TailCycleNetAdapterError(
            "TailCycleNet session names differ from the bound keypoint labels."
        )
    groups = pd.read_parquet(directory / "groups.pq")
    if len(groups) != 1 or int(groups["n_frames"].iloc[0]) != frames:
        raise TailCycleNetAdapterError(
            "TailCycleNet session must hold one group with exactly the expected frames."
        )
    if int(groups["source_frame_start"].iloc[0]) != 0 or int(
        groups["source_frame_step"].iloc[0]
    ) != 1:
        raise TailCycleNetAdapterError("TailCycleNet group is not a direct frame mapping.")
    group_id = str(groups["group_id"].iloc[0])

    points = pd.read_parquet(
        directory / "points2d.pq",
        columns=[
            "group_id",
            "frame",
            "animal_id",
            "camera",
            "bodypart",
            "x",
            "y",
            "visibility_probability",
        ],
    )
    keypoints = np.full((frames, len(labels), 2), np.nan, dtype=np.float64)
    visibility = np.full((frames, len(labels)), np.nan, dtype=np.float64)
    if len(points):
        if _single(points["group_id"], name="group") != group_id:
            raise TailCycleNetAdapterError("Prediction rows belong to another group.")
        _single(points["animal_id"], name="animal")
        _single(points["camera"], name="camera")
        label_index = {label: index for index, label in enumerate(labels)}
        bodyparts = points["bodypart"].astype(str)
        unknown = sorted(set(bodyparts.unique()) - set(labels))
        if unknown:
            raise TailCycleNetAdapterError(
                f"Prediction rows carry labels outside the binding: {unknown!r}."
            )
        frame = points["frame"].to_numpy(dtype=np.int64)
        column = bodyparts.map(label_index).to_numpy(dtype=np.int64)
        if np.any(frame < 0) or np.any(frame >= frames):
            raise TailCycleNetAdapterError("Prediction rows name frames outside the group.")
        flat = frame * len(labels) + column
        if np.unique(flat).shape[0] != flat.shape[0]:
            raise TailCycleNetAdapterError("Prediction rows repeat a frame and label.")
        keypoints[frame, column, 0] = points["x"].to_numpy(dtype=np.float64)
        keypoints[frame, column, 1] = points["y"].to_numpy(dtype=np.float64)
        visibility[frame, column] = points["visibility_probability"].to_numpy(
            dtype=np.float64
        )

    windows = pd.read_parquet(
        directory / "windows.pq",
        columns=["group_id", "window_start", "window_stop", "outcome"],
    )
    if len(windows) == 0 or _single(windows["group_id"], name="window group") != group_id:
        raise TailCycleNetAdapterError("TailCycleNet window table is missing or mismatched.")
    outcomes = windows["outcome"].astype(str)
    histogram = {str(key): int(value) for key, value in outcomes.value_counts().items()}
    starts = windows["window_start"].to_numpy(dtype=np.int64)
    stops = windows["window_stop"].to_numpy(dtype=np.int64)
    if np.any(starts < 0) or np.any(stops > frames) or np.any(stops <= starts):
        raise TailCycleNetAdapterError("TailCycleNet windows fall outside the group.")
    failed_cover = np.zeros(frames + 1, dtype=np.int64)
    any_cover = np.zeros(frames + 1, dtype=np.int64)
    failed = (outcomes != TAILCYCLENET_OK_WINDOW_OUTCOME).to_numpy()
    np.add.at(any_cover, starts, 1)
    np.add.at(any_cover, stops, -1)
    np.add.at(failed_cover, starts[failed], 1)
    np.add.at(failed_cover, stops[failed], -1)
    covered = np.cumsum(any_cover)[:frames] > 0
    in_failed_window = np.cumsum(failed_cover)[:frames] > 0
    if not np.all(covered):
        raise TailCycleNetAdapterError("Some frames are covered by no TailCycleNet window.")

    rows_per_frame = np.zeros(frames, dtype=np.int64)
    if len(points):
        np.add.at(rows_per_frame, points["frame"].to_numpy(dtype=np.int64), 1)
    incomplete = rows_per_frame != len(labels)
    unexplained = incomplete & ~in_failed_window
    if np.any(unexplained):
        first = np.flatnonzero(unexplained)[:8].tolist()
        raise TailCycleNetAdapterError(
            "Prediction rows are missing for frames no failed window explains: "
            f"{first!r}."
        )
    no_finite_point = ~np.any(np.isfinite(keypoints[..., 0]), axis=1)
    window_ok = ~(incomplete | (in_failed_window & no_finite_point))
    return TailCycleNetPredictions(
        keypoints=keypoints,
        visibility=visibility,
        window_ok=window_ok,
        window_outcome_histogram=histogram,
        session=session,
    )


def build_terminal_keypoint_arrays(
    predictions: TailCycleNetPredictions,
    *,
    keypoint_labels: Sequence[str],
    instance_key: np.ndarray,
    frame_indices: np.ndarray,
    source_acquisition_frame_index: np.ndarray,
    roi_coordinates_full: np.ndarray,
    roi_sizes_full: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build the twelve terminal arrays for crop rows in crop-row order.

    Prediction frame ``i`` is crop row ``i``.  Array types match the terminal
    artifacts the 5-point producer writes.  A failed row carries NaN in every
    pose field, as the raw-keypoint successor requires.
    """

    labels = [str(label) for label in keypoint_labels]
    keys = np.asarray(instance_key)
    frames = np.asarray(frame_indices)
    acquisition = np.asarray(source_acquisition_frame_index)
    origins = np.asarray(roi_coordinates_full)
    sizes = np.asarray(roi_sizes_full)
    rows = predictions.frame_count
    if (
        keys.dtype != np.dtype(np.uint64)
        or keys.shape != (rows,)
        or frames.dtype != np.dtype(np.int64)
        or frames.shape != (rows,)
        or acquisition.dtype != np.dtype(np.int64)
        or acquisition.shape != (rows,)
        or origins.dtype != np.dtype(np.int32)
        or origins.shape != (rows, 2)
        or sizes.dtype != np.dtype(np.int32)
        or sizes.shape != (rows, 2)
    ):
        raise TailCycleNetAdapterError(
            "Crop rows do not match the prediction frames in count, dtype or shape."
        )
    if np.unique(keys).shape[0] != rows:
        raise TailCycleNetAdapterError("Crop instance_key values must be unique.")
    if predictions.keypoints.shape != (rows, len(labels), 2) or (
        predictions.visibility.shape != (rows, len(labels))
    ):
        raise TailCycleNetAdapterError("Predictions do not match the bound labels.")
    if np.any(sizes <= 0) or np.any(sizes != sizes[0]):
        raise TailCycleNetAdapterError("Crop rows must share one positive crop size.")
    missing_head = [label for label in TAILCYCLENET_HEAD_LABELS if label not in labels]
    if missing_head:
        raise TailCycleNetAdapterError(
            f"Bound labels lack the heading landmarks {missing_head!r}."
        )
    width = float(sizes[0, 0])
    height = float(sizes[0, 1])

    points = np.array(predictions.keypoints, dtype=np.float64, copy=True)
    visibility = np.array(predictions.visibility, dtype=np.float64, copy=True)
    x = points[..., 0]
    y = points[..., 1]
    usable = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(visibility)
        & (x >= 0.0)
        & (x < width)
        & (y >= 0.0)
        & (y < height)
    )
    bad_visibility = np.isfinite(visibility) & ((visibility < 0.0) | (visibility > 1.0))
    if np.any(bad_visibility):
        raise TailCycleNetAdapterError("Visibility values must lie in [0, 1].")
    points[~usable] = np.nan
    visibility[~usable] = np.nan

    head = [labels.index(label) for label in TAILCYCLENET_HEAD_LABELS]
    window_ok = np.asarray(predictions.window_ok, dtype=bool)
    head_present = np.all(usable[:, head], axis=1)
    success = window_ok & head_present
    codes = np.zeros(rows, dtype=np.uint8)
    codes[~window_ok] = np.uint8(PoseInferenceFailureCode.KEYPOINT_PAYLOAD_MISSING)
    codes[window_ok & ~head_present] = np.uint8(
        PoseInferenceFailureCode.INSUFFICIENT_KEYPOINT_COUNT
    )
    validate_pose_inference_failure_codes(codes, pose_success=success)

    points[~success] = np.nan
    visibility[~success] = np.nan
    confidence = np.full(rows, np.nan, dtype=np.float64)
    confidence[success] = np.min(visibility[success][:, head], axis=1)

    bbox = np.full((rows, 4), np.nan, dtype=np.float32)
    if np.any(success):
        ok_points = points[success]
        low = np.nanmin(ok_points, axis=1) - TAILCYCLENET_BBOX_PAD_PX
        high = np.nanmax(ok_points, axis=1) + TAILCYCLENET_BBOX_PAD_PX
        box = np.stack(
            [
                np.clip(low[:, 0], 0.0, width),
                np.clip(low[:, 1], 0.0, height),
                np.clip(high[:, 0], 0.0, width),
                np.clip(high[:, 1], 0.0, height),
            ],
            axis=1,
        ).astype(np.float32)
        if np.any(box[:, 2] <= box[:, 0]) or np.any(box[:, 3] <= box[:, 1]):
            raise TailCycleNetAdapterError("A successful row has an empty pose box.")
        bbox[success] = box

    origin = origins.astype(np.float64)
    bbox_img = bbox + np.concatenate([origin, origin], axis=1).astype(np.float32)
    arrays = {
        "instance_key": np.array(keys, copy=True),
        "source_crop_row_ids": np.arange(rows, dtype=np.int64),
        "source_acquisition_frame_index": np.array(acquisition, copy=True),
        "frame_indices": np.array(frames, copy=True),
        "keypoints_roi": points,
        "keypoints_img": points + origin[:, None, :],
        "keypoint_confidences": visibility,
        "confidence": confidence,
        "pose_bbox_xyxy_roi": bbox,
        "pose_bbox_xyxy_img": bbox_img,
        "detection_success": success,
        "pose_failure_codes": codes,
    }
    if tuple(arrays) != TERMINAL_ARRAY_PATHS:
        raise AssertionError("Terminal array roster drifted from the finalizer's.")
    return arrays


def pose_schema_labels_and_edges(schema: PoseSchema) -> tuple[list[str], list[list[int]]]:
    """Return labels in node-id order and edges from one loaded pose schema."""

    nodes = sorted(schema.nodes, key=lambda node: int(node.id))
    if [int(node.id) for node in nodes] != list(range(len(nodes))):
        raise TailCycleNetAdapterError("Pose-schema node ids are not contiguous.")
    labels = [str(node.name) for node in nodes]
    edges = [[int(a), int(b)] for a, b in schema.edges]
    return labels, edges


def build_tailcyclenet_pose_model_binding(
    *,
    model_sha256: str,
    pose_schema: PoseSchema,
    tailcyclenet_dataset_name: str,
) -> dict[str, Any]:
    """Bind the packaged TailCycleNet checkpoint to one Palette pose schema."""

    labels, edges = pose_schema_labels_and_edges(pose_schema)
    dataset = str(tailcyclenet_dataset_name).strip()
    if not dataset:
        raise TailCycleNetAdapterError("The TailCycleNet dataset name is required.")
    return build_explicit_pose_model_schema_binding(
        model_sha256=model_sha256,
        assertion_id=f"tailcyclenet_dataset:{dataset}",
        skeleton_id=str(pose_schema.name),
        model_kpt_shape=[len(labels), 3],
        keypoint_labels=labels,
        edges=edges,
    )


def build_tailcyclenet_preprocessing(
    *,
    cache_manifest_sha256: str,
    cache_payload_sha256: str,
    source_pixel_dtype: str,
    source_pixel_shape: Sequence[int],
    source_pixel_contract: Any,
    roi_provider: Mapping[str, Any] | None,
    staged_input: Mapping[str, Any],
    tailcyclenet_identity: Mapping[str, Any],
    command: Sequence[str],
    dataset_name: str,
) -> KeypointPreprocessingReference:
    """Describe exactly what the model saw and how its output became rows.

    The staged frame is the native ROI grid, so the staged-frame-to-ROI transform
    is the identity.  No Ultralytics-style model-input field is written: this
    program is not fed by Palette's detector preprocessing.
    """

    shape = [int(value) for value in source_pixel_shape]
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise TailCycleNetAdapterError("Source pixel shape must be positive [N, H, W].")
    if np.dtype(source_pixel_dtype) != np.dtype(np.uint8):
        raise TailCycleNetAdapterError("Source pixels must be uint8.")
    staged_frame_to_roi = resolve_model_input_transform(
        (shape[1], shape[2]), mode="identity", model_hw=(shape[1], shape[2])
    ).to_attrs()
    return KeypointPreprocessingReference(
        profile_id=TAILCYCLENET_PREPROCESSING_PROFILE_ID,
        profile_version=TAILCYCLENET_PREPROCESSING_PROFILE_VERSION,
        input_mode=TAILCYCLENET_PREPROCESSING_INPUT_MODE,
        document={
            "source_pixel_dtype": np.dtype(source_pixel_dtype).str,
            "source_pixel_shape": shape,
            "source_pixel_contract": source_pixel_contract,
            "cache_manifest_sha256": str(cache_manifest_sha256),
            "cache_payload_sha256": str(cache_payload_sha256),
            "roi_provider": dict(roi_provider) if roi_provider is not None else None,
            "model_input_pixels": {
                "mapping": TAILCYCLENET_PIXEL_MAPPING_ID,
                "formula": TAILCYCLENET_PIXEL_MAPPING_FORMULA,
                "applied_by": "palette_before_staging",
                "matches_roi_pixel_contract": False,
                "staged_input": dict(staged_input),
            },
            "program_decoded_channels": TAILCYCLENET_PROGRAM_DECODED_CHANNELS,
            "staged_frame_to_roi_transform": staged_frame_to_roi,
            "result_coordinate_contract": TAILCYCLENET_RESULT_COORDINATE_CONTRACT,
            "result_pixel_convention": TAILCYCLENET_RESULT_PIXEL_CONVENTION,
            "box_prompt": "whole_crop",
            "row_score": TAILCYCLENET_ROW_SCORE_ID,
            "row_score_labels": list(TAILCYCLENET_HEAD_LABELS),
            "keypoint_confidence_source": "tailcyclenet_visibility_probability",
            "pose_bbox": {
                "definition": TAILCYCLENET_BBOX_ID,
                "pad_px": TAILCYCLENET_BBOX_PAD_PX,
            },
            "out_of_crop_points": "nan",
            "tailcyclenet": dict(tailcyclenet_identity),
            "tailcyclenet_dataset_name": str(dataset_name),
            "command": [str(part) for part in command],
            "coordinate_contract_mode": "legacy_noncanonical",
        },
    )
