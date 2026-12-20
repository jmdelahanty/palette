"""Helpers for fish-relative body-frame geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from fisheye.shared.detect_reason_codec import encode_reason_bytes
from fisheye.shared.heading_convention import heading_degrees, left_axis

BODY_FRAME_SCHEMA_ID = "fish_anatomical_body_frame"
BODY_FRAME_SCHEMA_VERSION = 1
BODY_FRAME_ESTIMATOR_KEYPOINT_HEAD_AXIS = "keypoint_head_axis"
BODY_FRAME_ANGLE_CONVENTION = "math_ccw_degrees_after_y_flip"
BODY_FRAME_COORDINATE_SPACE_ROI = "roi_pixels"

# Per-row codes of heading_source.
HEADING_SOURCE_MASK = np.int8(0)
HEADING_SOURCE_KEYPOINT_FALLBACK = np.int8(1)
HEADING_SOURCE_NONE = np.int8(-1)

DEFAULT_MIN_MASK_CENTROID_DISTANCE_PX = 1.0

BODY_FRAME_REASON_OK = "ok"
BODY_FRAME_REASON_DETECTION_FAILURE = "detection_failure"
BODY_FRAME_REASON_MISSING_SOURCE_ANCHOR = "missing_source_anchor"
BODY_FRAME_REASON_DEGENERATE_FORWARD_AXIS = "degenerate_forward_axis"
BODY_FRAME_REASON_LEFT_RIGHT_UNRESOLVED = "left_right_unresolved"

_EPS = 1.0e-9


@dataclass(frozen=True)
class BodyFrameResult:
    """Row-aligned fish body-frame arrays."""

    origin_xy: np.ndarray
    forward_axis_xy: np.ndarray
    left_axis_xy: np.ndarray
    heading_deg: np.ndarray
    valid: np.ndarray
    failure_reason_bytes: np.ndarray


def _unit_or_nan(vectors: np.ndarray, min_norm: float = _EPS) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(norms) & (norms > min_norm)
    out = np.full(vectors.shape, np.nan, dtype=np.float32)
    out[valid] = (vectors[valid] / norms[valid, None]).astype(np.float32, copy=False)
    return out, valid


def compute_keypoint_body_frame(
    keypoints_xy: np.ndarray,
    *,
    keypoint_indices: Mapping[str, int],
    detection_success: Optional[np.ndarray] = None,
) -> BodyFrameResult:
    """Compute a body frame from swim-bladder and eye keypoints.

    The estimator is the current keypoint-only fallback:
    ``swim_bladder -> midpoint(eye_left, eye_right)`` defines the forward axis,
    while the labeled eye pair resolves anatomical left.
    """

    points = np.asarray(keypoints_xy, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] < 2:
        raise ValueError(f"keypoints_xy must have shape (N, K, >=2); got {points.shape}.")

    try:
        bladder = points[:, int(keypoint_indices["swim_bladder"]), :2]
        eye_left = points[:, int(keypoint_indices["eye_left"]), :2]
        eye_right = points[:, int(keypoint_indices["eye_right"]), :2]
    except KeyError as exc:
        raise ValueError(f"Missing required body-frame keypoint index: {exc}") from exc

    return _body_frame_from_anchor_points(
        bladder, eye_left, eye_right, detection_success=detection_success, min_distance=_EPS
    )


def compute_mask_centroid_body_frame(
    swim_bladder_xy: np.ndarray,
    eye_left_xy: np.ndarray,
    eye_right_xy: np.ndarray,
    *,
    detection_success: Optional[np.ndarray] = None,
    min_distance_px: float = DEFAULT_MIN_MASK_CENTROID_DISTANCE_PX,
) -> BodyFrameResult:
    """Compute a body frame from swim-bladder and whole-eye mask centroids.

    Coordinates are ROI pixels, x right, y down. The forward axis runs from the
    swim-bladder centroid to the midpoint of the eye centroids; the heading is
    ``degrees(atan2(-forward_y, forward_x))`` as in ``compute_keypoint_body_frame``.
    The left axis is ``(forward_y, -forward_x)``, negated when its dot product with
    the right-eye to left-eye vector is negative.

    A row is invalid when a centroid is missing or non-finite, when the forward or
    eye-to-eye vector is not longer than ``min_distance_px``, or when
    ``detection_success`` is false (a failed pose has no left/right eye naming).

    Args:
        swim_bladder_xy, eye_left_xy, eye_right_xy: (N, 2) centroids.
        detection_success: optional (N,) bool.
        min_distance_px: exclusive lower bound on the two vector lengths.
    """

    anchors = [np.asarray(a, dtype=np.float64) for a in (swim_bladder_xy, eye_left_xy, eye_right_xy)]
    for anchor in anchors:
        if anchor.ndim != 2 or anchor.shape[1] != 2 or anchor.shape != anchors[0].shape:
            raise ValueError(
                "Mask centroids must share the shape (N, 2); got "
                f"{[a.shape for a in anchors]}."
            )
    if not min_distance_px >= 0.0:
        raise ValueError(f"min_distance_px must be non-negative; got {min_distance_px}.")
    return _body_frame_from_anchor_points(
        *anchors, detection_success=detection_success, min_distance=float(min_distance_px)
    )


def _body_frame_from_anchor_points(
    bladder: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    *,
    detection_success: Optional[np.ndarray],
    min_distance: float,
) -> BodyFrameResult:
    row_count = int(bladder.shape[0])
    origin_xy = np.full((row_count, 2), np.nan, dtype=np.float32)
    forward_axis_xy = np.full((row_count, 2), np.nan, dtype=np.float32)
    left_axis_xy = np.full((row_count, 2), np.nan, dtype=np.float32)
    heading_deg = np.full(row_count, np.nan, dtype=np.float32)
    valid = np.zeros(row_count, dtype=bool)
    reasons = np.full(row_count, BODY_FRAME_REASON_OK, dtype=object)

    success = np.ones(row_count, dtype=bool)
    if detection_success is not None:
        success = np.asarray(detection_success, dtype=bool).reshape(row_count)

    anchor_finite = (
        np.all(np.isfinite(bladder), axis=1)
        & np.all(np.isfinite(eye_left), axis=1)
        & np.all(np.isfinite(eye_right), axis=1)
    )

    origin = 0.5 * (eye_left + eye_right)
    forward_raw = origin - bladder
    lateral_raw = eye_left - eye_right
    forward_unit, forward_ok = _unit_or_nan(forward_raw, min_distance)
    lateral_unit, lateral_ok = _unit_or_nan(lateral_raw, min_distance)

    candidate_left = np.empty_like(forward_unit)
    candidate_left[:, 0], candidate_left[:, 1] = left_axis(
        forward_unit[:, 0], forward_unit[:, 1], dtype=forward_unit.dtype
    )

    orientable = anchor_finite & forward_ok & lateral_ok
    if np.any(orientable):
        dot_left = np.einsum("ij,ij->i", candidate_left[orientable], lateral_unit[orientable])
        signs = np.where(dot_left >= 0.0, 1.0, -1.0).astype(np.float32)
        left_axis_xy[orientable] = candidate_left[orientable] * signs[:, None]
        forward_axis_xy[orientable] = forward_unit[orientable]
        origin_xy[orientable] = origin[orientable].astype(np.float32, copy=False)
        heading_deg[orientable] = heading_degrees(
            forward_unit[orientable, 0], forward_unit[orientable, 1], dtype=forward_unit.dtype
        ).astype(np.float32, copy=False)

    valid = success & orientable
    reasons[~success] = BODY_FRAME_REASON_DETECTION_FAILURE
    reasons[success & ~anchor_finite] = BODY_FRAME_REASON_MISSING_SOURCE_ANCHOR
    reasons[success & anchor_finite & ~forward_ok] = BODY_FRAME_REASON_DEGENERATE_FORWARD_AXIS
    reasons[success & anchor_finite & forward_ok & ~lateral_ok] = BODY_FRAME_REASON_LEFT_RIGHT_UNRESOLVED

    origin_xy[~valid] = np.nan
    forward_axis_xy[~valid] = np.nan
    left_axis_xy[~valid] = np.nan
    heading_deg[~valid] = np.nan

    return BodyFrameResult(
        origin_xy=origin_xy,
        forward_axis_xy=forward_axis_xy,
        left_axis_xy=left_axis_xy,
        heading_deg=heading_deg,
        valid=valid,
        failure_reason_bytes=encode_reason_bytes(reasons),
    )


def select_body_frame(
    primary: BodyFrameResult, fallback: BodyFrameResult
) -> tuple[BodyFrameResult, np.ndarray]:
    """Merge two frames row by row and report which one each row came from.

    A row takes every field of the primary frame where it is valid, else of the
    fallback frame where that is valid (``heading_source`` is ``HEADING_SOURCE_MASK``
    or ``HEADING_SOURCE_KEYPOINT_FALLBACK``), else it is invalid with NaN axes and the
    primary's failure reason (``HEADING_SOURCE_NONE``). Reason-byte arrays are
    zero-padded to the wider width; differing row counts raise ``ValueError``.

    Both frames must be in the same pixel space; this cannot be checked. The frames
    are built from different points, so a change of ``heading_source`` between rows
    steps every angle measured against the merged frame.
    """

    row_count = int(primary.valid.shape[0])
    if int(fallback.valid.shape[0]) != row_count:
        raise ValueError(
            f"primary and fallback row counts differ: {row_count} vs {int(fallback.valid.shape[0])}."
        )

    use_primary = np.asarray(primary.valid, dtype=bool)
    use_fallback = ~use_primary & np.asarray(fallback.valid, dtype=bool)
    heading_source = np.full(row_count, HEADING_SOURCE_NONE, dtype=np.int8)
    heading_source[use_primary] = HEADING_SOURCE_MASK
    heading_source[use_fallback] = HEADING_SOURCE_KEYPOINT_FALLBACK

    def pick(primary_values: np.ndarray, fallback_values: np.ndarray) -> np.ndarray:
        out = primary_values.copy()
        out[use_fallback] = fallback_values[use_fallback]
        return out

    width = max(primary.failure_reason_bytes.shape[1], fallback.failure_reason_bytes.shape[1])

    def padded(reason_bytes: np.ndarray) -> np.ndarray:
        out = np.zeros((row_count, width), dtype=np.uint8)
        out[:, : reason_bytes.shape[1]] = reason_bytes
        return out

    merged_reasons = pick(padded(primary.failure_reason_bytes), padded(fallback.failure_reason_bytes))
    merged = BodyFrameResult(
        origin_xy=pick(primary.origin_xy, fallback.origin_xy),
        forward_axis_xy=pick(primary.forward_axis_xy, fallback.forward_axis_xy),
        left_axis_xy=pick(primary.left_axis_xy, fallback.left_axis_xy),
        heading_deg=pick(primary.heading_deg, fallback.heading_deg),
        valid=use_primary | use_fallback,
        failure_reason_bytes=merged_reasons,
    )
    return merged, heading_source


def compute_mask_with_keypoint_fallback_body_frame(
    keypoints_xy: np.ndarray,
    mask_centroids_xy: np.ndarray,
    *,
    keypoint_indices: Mapping[str, int],
    detection_success: Optional[np.ndarray] = None,
    min_distance_px: float = DEFAULT_MIN_MASK_CENTROID_DISTANCE_PX,
) -> tuple[BodyFrameResult, np.ndarray]:
    """Mask-centroid body frame with the keypoint frame as per-row fallback.

    ``mask_centroids_xy`` has shape (N, K, >=2) and uses the same ``keypoint_indices``
    as ``keypoints_xy``. Returns the merged frame and ``heading_source`` from
    ``select_body_frame``.
    """

    mask_points = np.asarray(mask_centroids_xy, dtype=np.float64)
    if mask_points.ndim != 3 or mask_points.shape[2] < 2:
        raise ValueError(f"mask_centroids_xy must have shape (N, K, >=2); got {mask_points.shape}.")
    try:
        mask_frame = compute_mask_centroid_body_frame(
            mask_points[:, int(keypoint_indices["swim_bladder"]), :2],
            mask_points[:, int(keypoint_indices["eye_left"]), :2],
            mask_points[:, int(keypoint_indices["eye_right"]), :2],
            detection_success=detection_success,
            min_distance_px=min_distance_px,
        )
    except KeyError as exc:
        raise ValueError(f"Missing required body-frame keypoint index: {exc}") from exc
    keypoint_frame = compute_keypoint_body_frame(
        keypoints_xy, keypoint_indices=keypoint_indices, detection_success=detection_success
    )
    return select_body_frame(mask_frame, keypoint_frame)


def signed_angle_in_body_frame_deg(vectors_xy: np.ndarray, body_frame: BodyFrameResult) -> np.ndarray:
    """Return signed fish-frame angles for row-aligned vectors.

    Positive values point toward anatomical left. Invalid body-frame rows or
    non-finite vectors produce NaN.
    """

    vectors = np.asarray(vectors_xy, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] < 2:
        raise ValueError(f"vectors_xy must have shape (N, >=2); got {vectors.shape}.")
    if vectors.shape[0] != body_frame.valid.shape[0]:
        raise ValueError("vectors_xy and body_frame row counts differ.")

    out = np.full(vectors.shape[0], np.nan, dtype=np.float32)
    finite = body_frame.valid & np.all(np.isfinite(vectors[:, :2]), axis=1)
    if not np.any(finite):
        return out

    forward = np.einsum("ij,ij->i", vectors[finite, :2], body_frame.forward_axis_xy[finite])
    left = np.einsum("ij,ij->i", vectors[finite, :2], body_frame.left_axis_xy[finite])
    out[finite] = np.rad2deg(np.arctan2(left, forward)).astype(np.float32, copy=False)
    return out


def build_keypoint_body_frame_contract_attrs(
    *,
    source_keypoints_run: Optional[str] = None,
    source_refined_keypoints_run: Optional[str] = None,
    coordinate_space: str = BODY_FRAME_COORDINATE_SPACE_ROI,
) -> dict[str, object]:
    """Return stable attrs for a keypoint-derived body-frame estimator."""

    if source_keypoints_run and source_refined_keypoints_run:
        raise ValueError(
            "A keypoint body frame cannot name both canonical base and refined sources."
        )
    source_refs: dict[str, object] = {}
    if source_keypoints_run:
        source_refs["keypoints_run"] = source_keypoints_run
        source_refs["keypoints_path"] = f"keypoints_runs/{source_keypoints_run}"
    if source_refined_keypoints_run:
        source_refs["refined_keypoints_run"] = source_refined_keypoints_run
        source_refs["refined_keypoints_path"] = f"refined_keypoints_runs/{source_refined_keypoints_run}"

    return {
        "body_frame_schema_id": BODY_FRAME_SCHEMA_ID,
        "body_frame_schema_version": BODY_FRAME_SCHEMA_VERSION,
        "body_frame_estimator": BODY_FRAME_ESTIMATOR_KEYPOINT_HEAD_AXIS,
        "body_frame_estimator_version": 1,
        "body_frame_coordinate_space": coordinate_space,
        "body_frame_angle_convention": BODY_FRAME_ANGLE_CONVENTION,
        "body_frame_source_refs": source_refs,
    }
