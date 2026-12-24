"""Per-row eye-angle arithmetic, separate from the Zarr, dask and console code in eye_angle_analysis.
Imports numpy, fisheye.pose.body_frame, fisheye.shared.heading_convention and fisheye.shared.detect_reason_codec,
so it loads without dask, rich or h5py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from fisheye.pose.body_frame import (
    BODY_FRAME_REASON_OK,
    BodyFrameResult,
    compute_keypoint_body_frame,
)
from fisheye.shared.detect_reason_codec import encode_reason_bytes
from fisheye.shared.heading_convention import heading_degrees, wrap_delta_degrees

# Reason-code bitmask values (shared across detection- and frame-level QA)
REASON_NONE = np.uint16(0)
REASON_DETECTION_FAILURE = np.uint16(1 << 0)
REASON_HEADING_INVALID = np.uint16(1 << 1)
REASON_LEFT_ELLIPSE_INVALID = np.uint16(1 << 2)
REASON_RIGHT_ELLIPSE_INVALID = np.uint16(1 << 3)
REASON_MULTI_DETECTION = np.uint16(1 << 4)
REASON_NO_DETECTION = np.uint16(1 << 5)
# eye_angle_analysis.v6 only: the subject-shape body frame was unusable for
# the row, so the keypoint body frame (if valid) was used instead.  On a
# mask-quality-gated run a row where either eye is gated is such a row too
# (the supplied forward axis is built from the eye mask centroids).
REASON_BODY_FRAME_KEYPOINT_FALLBACK = np.uint16(1 << 6)

REASON_CODE_MAP = {
    int(REASON_DETECTION_FAILURE): "detection_failure",
    int(REASON_HEADING_INVALID): "heading_invalid",
    int(REASON_LEFT_ELLIPSE_INVALID): "left_ellipse_invalid",
    int(REASON_RIGHT_ELLIPSE_INVALID): "right_ellipse_invalid",
    int(REASON_MULTI_DETECTION): "multiple_detections",
    int(REASON_NO_DETECTION): "no_detection",
}
# v5 runs persist REASON_CODE_MAP unchanged; v6 runs persist this superset.
REASON_CODE_MAP_V6 = {
    **REASON_CODE_MAP,
    int(REASON_BODY_FRAME_KEYPOINT_FALLBACK): "body_frame_keypoint_fallback",
}
# Opt-in eye-mask quality gate (v6/v7 only): the admitted quality run proposed
# that eye's refined mask unusable for the row, so its mask-derived angles are
# NaN.  Ungated runs never set these bits and keep REASON_CODE_MAP_V6.
REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE = np.uint16(1 << 7)
REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE = np.uint16(1 << 8)
REASON_CODE_MAP_V6_MASK_QUALITY_GATED = {
    **REASON_CODE_MAP_V6,
    int(REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE): "left_eye_mask_quality_unusable",
    int(REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE): "right_eye_mask_quality_unusable",
}

ELLIPSE_CIRCULARITY_THRESHOLD = 0.95  # reject nearly circular fits that lack a stable major axis
ANGLE_SMOOTHING_WINDOW = 7  # frames; moving-average window for smoothed angle outputs
MAJOR_AXIS_MARGINAL_DOT_THRESHOLD = 0.1


@dataclass
class EyeAngleResults:
    """Container for detection-level outputs."""

    left_deg: np.ndarray
    right_deg: np.ndarray
    left_signed_deg: np.ndarray
    right_signed_deg: np.ndarray
    left_major_signed_deg: np.ndarray
    right_major_signed_deg: np.ndarray
    left_eye_angle_deg: np.ndarray
    right_eye_angle_deg: np.ndarray
    vergence_eye_angle_deg: np.ndarray
    left_minor_signed_deg: np.ndarray
    right_minor_signed_deg: np.ndarray
    left_gaze_xy: np.ndarray
    right_gaze_xy: np.ndarray
    left_gaze_deg: np.ndarray
    right_gaze_deg: np.ndarray
    left_gaze_signed_deg: np.ndarray
    right_gaze_signed_deg: np.ndarray
    left_nasal_gaze_deg: np.ndarray
    right_nasal_gaze_deg: np.ndarray
    mean_eye_vergence_gaze_deg: np.ndarray
    vergence_deg: np.ndarray
    vergence_signed_deg: np.ndarray
    vergence_major_signed_deg: np.ndarray
    vergence_minor_signed_deg: np.ndarray
    vergence_gaze_deg: np.ndarray
    vergence_gaze_signed_deg: np.ndarray
    version_deg: np.ndarray
    version_major_deg: np.ndarray
    version_minor_deg: np.ndarray
    version_gaze_deg: np.ndarray
    ellipse_major: np.ndarray
    ellipse_minor: np.ndarray
    ellipse_ratio: np.ndarray
    valid_left: np.ndarray
    valid_right: np.ndarray
    valid_frame: np.ndarray
    reason_codes: np.ndarray
    left_major_axis_marginal: np.ndarray
    right_major_axis_marginal: np.ndarray
    major_axis_marginal: np.ndarray
    heading_deg: np.ndarray
    body_frame_origin_xy: np.ndarray
    body_frame_forward_axis_xy: np.ndarray
    body_frame_left_axis_xy: np.ndarray
    body_frame_valid: np.ndarray
    body_frame_failure_reason_bytes: np.ndarray
    # Centroid-based eye-position angles (auxiliary pose context)
    left_centroid_deg: np.ndarray
    right_centroid_deg: np.ndarray
    vergence_centroid_deg: np.ndarray


def _to_half_turn(angle_rad: np.ndarray) -> np.ndarray:
    """Map angles into [0, π) so 180° flips of the major axis are treated identically."""
    return np.mod(angle_rad, np.pi)


def _signed_angle_from_body_axes(
    vectors_xy: np.ndarray,
    forward_axis_xy: np.ndarray,
    left_axis_xy: np.ndarray,
) -> np.ndarray:
    """Return anatomical-left-positive signed angles against body axes."""
    forward = np.einsum("ij,ij->i", vectors_xy, forward_axis_xy)
    left = np.einsum("ij,ij->i", vectors_xy, left_axis_xy)
    return np.rad2deg(np.arctan2(left, forward)).astype(np.float32, copy=False)


def _wrap_signed_degrees(values: np.ndarray) -> np.ndarray:
    """Wrap degrees into [-180, 180)."""
    return wrap_delta_degrees(values).astype(np.float32, copy=False)


def _rotate_body_frame_90(
    vectors_xy: np.ndarray,
    forward_axis_xy: np.ndarray,
    left_axis_xy: np.ndarray,
    *,
    direction: int,
) -> np.ndarray:
    """Rotate ROI/image-space vectors by +/-90 degrees in body-frame coordinates."""
    forward_component = np.einsum("ij,ij->i", vectors_xy, forward_axis_xy)
    left_component = np.einsum("ij,ij->i", vectors_xy, left_axis_xy)
    if int(direction) >= 0:
        rotated_forward = -left_component
        rotated_left = forward_component
    else:
        rotated_forward = left_component
        rotated_left = -forward_component
    rotated = rotated_forward[:, None] * forward_axis_xy + rotated_left[:, None] * left_axis_xy
    return rotated.astype(np.float64, copy=False)


def _undirected_axis_separation_deg(left_signed_deg: np.ndarray, right_signed_deg: np.ndarray) -> np.ndarray:
    """Return the smaller angle between two directionless eye axes.

    OpenCV ellipse axes have a 180-degree ambiguity. After each eye axis is
    oriented into the forward half-plane, the biologically useful vergence is
    the smaller separation between the two undirected axis lines, not the raw
    directed left/right difference.
    """

    left = np.asarray(left_signed_deg, dtype=np.float64)
    right = np.asarray(right_signed_deg, dtype=np.float64)
    diff = np.abs(left - right)
    diff = np.mod(diff, 360.0)
    diff = np.where(diff > 180.0, 360.0 - diff, diff)
    return np.minimum(diff, 180.0 - diff).astype(np.float32, copy=False)


def _resolve_smoothing_window(length: int, desired: int) -> int:
    """Return an odd window length that fits within the sequence, else 0 for no smoothing."""
    if length <= 0:
        return 0
    window = min(desired, length)
    if window < 3:
        return 0
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return 0
    return window


def _smooth_signal(values: np.ndarray, window: int) -> np.ndarray:
    """Apply a NaN-aware moving average to 1D data."""
    if window <= 2:
        return np.array(values, copy=True)
    kernel = np.ones(window, dtype=np.float32)
    finite_mask = np.isfinite(values)
    if not np.any(finite_mask):
        return np.full_like(values, np.nan)
    sums = np.convolve(np.nan_to_num(values, nan=0.0), kernel, mode="same")
    counts = np.convolve(finite_mask.astype(np.float32), kernel, mode="same")
    smoothed = np.full_like(values, np.nan)
    valid = counts > 0
    smoothed[valid] = sums[valid] / counts[valid]
    return smoothed


def _compute_delta(values: np.ndarray) -> np.ndarray:
    """Compute absolute frame-to-frame differences, preserving NaNs."""
    delta = np.full_like(values, np.nan)
    if values.size > 1:
        prev = values[:-1]
        curr = values[1:]
        mask = np.isfinite(prev) & np.isfinite(curr)
        diffs = np.abs(curr - prev)
        out_slice = delta[1:]
        out_slice[mask] = diffs[mask]
        delta[1:] = out_slice
    return delta


def _process_chunk(
    ellipse_params: np.ndarray,
    ellipse_success: np.ndarray,
    keypoints_roi: np.ndarray,
    detection_success: np.ndarray,
    *,
    keypoint_indices: Dict[str, int],
) -> EyeAngleResults:
    """Process a chunk of detections into eye angles and QA flags."""
    body_frame = compute_keypoint_body_frame(
        keypoints_roi,
        keypoint_indices=keypoint_indices,
        detection_success=detection_success,
    )
    return _process_chunk_with_body_frame(
        ellipse_params,
        ellipse_success,
        keypoints_roi,
        detection_success,
        keypoint_indices=keypoint_indices,
        body_frame=body_frame,
    )


EYE_ANGLE_BODY_FRAME_SOURCE_NONE = 0
EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED = 1
EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK = 2


def _supplied_body_frame_usable(
    *,
    origin_xy: np.ndarray,
    forward_axis_xy: np.ndarray,
    left_axis_xy: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Rows whose supplied frame (axes and reported origin) can be used."""

    return (
        np.asarray(valid, dtype=bool).reshape(-1)
        & np.all(np.isfinite(forward_axis_xy), axis=1)
        & np.all(np.isfinite(left_axis_xy), axis=1)
        & np.all(np.isfinite(origin_xy), axis=1)
    )


def _v6_supplied_origin_xy(
    keypoints_roi: np.ndarray, *, keypoint_indices: Dict[str, int]
) -> np.ndarray:
    """The v6 reported origin: the keypoint eye midpoint in ROI pixels."""

    keypoints = np.asarray(keypoints_roi)
    return (
        0.5
        * (
            keypoints[:, int(keypoint_indices["eye_left"]), :2].astype(np.float64)
            + keypoints[:, int(keypoint_indices["eye_right"]), :2].astype(np.float64)
        )
    ).astype(np.float32)


def _eye_mask_gated_rows(eye_mask_usable: np.ndarray, rows: int) -> np.ndarray:
    """Rows where the opt-in eye-mask quality gate rejects either eye's mask."""

    return ~_require_eye_mask_usable(eye_mask_usable, int(rows)).all(axis=1)


def _mask_quality_body_frame_row_counts(
    keypoints_roi: np.ndarray,
    *,
    keypoint_indices: Dict[str, int],
    body_frame_forward_axis_xy: np.ndarray,
    body_frame_left_axis_xy: np.ndarray,
    body_frame_axis_valid: np.ndarray,
    eye_mask_usable: np.ndarray,
) -> Dict[str, int]:
    """Gated runs only: how the gated rows of a chunk lost the supplied frame.

    ``switched_from_supplied_frame`` counts rows where either eye is gated and
    the supplied (subject-shape) axes were usable under the v6 reason-bit-64
    rule (axis validity, finite axes, finite keypoint eye midpoint; detection
    success is not part of it), so the row carries bit 64 only because of the
    gate, whether or not it ends with a body frame (a gated row whose
    detection failed or whose keypoint frame is invalid has none).
    ``supplied_frame_already_unusable`` counts the other gated rows: their
    supplied axes were unusable anyway (ordinary keypoint-fallback rows).
    """

    rows = int(np.asarray(keypoints_roi).shape[0])
    gated = _eye_mask_gated_rows(eye_mask_usable, rows)
    usable = _supplied_body_frame_usable(
        origin_xy=_v6_supplied_origin_xy(keypoints_roi, keypoint_indices=keypoint_indices),
        forward_axis_xy=np.asarray(body_frame_forward_axis_xy, dtype=np.float32),
        left_axis_xy=np.asarray(body_frame_left_axis_xy, dtype=np.float32),
        valid=body_frame_axis_valid,
    )
    return {
        "switched_from_supplied_frame": int(np.count_nonzero(gated & usable)),
        "supplied_frame_already_unusable": int(np.count_nonzero(gated & ~usable)),
    }


def _process_chunk_v6(
    ellipse_params: np.ndarray,
    ellipse_success: np.ndarray,
    keypoints_roi: np.ndarray,
    detection_success: np.ndarray,
    *,
    keypoint_indices: Dict[str, int],
    body_frame_forward_axis_xy: np.ndarray,
    body_frame_left_axis_xy: np.ndarray,
    body_frame_axis_valid: np.ndarray,
    eye_mask_usable: Optional[np.ndarray] = None,
) -> tuple[EyeAngleResults, np.ndarray]:
    """eye_angle_analysis.v6 chunk: subject-shape axes, keypoint fallback.

    The reported ``body_frame_origin_xy`` is the keypoint eye midpoint in ROI
    pixels, which keeps the output's ``roi_pixels`` declaration true (the
    canonical subject-shape origin is in source-camera pixels and is never
    read).  Rows whose supplied frame is unusable carry
    ``REASON_BODY_FRAME_KEYPOINT_FALLBACK`` and are valid when the keypoint
    frame is.

    ``eye_mask_usable`` (rows x 2 bool, eye_left then eye_right) applies the
    opt-in eye-mask quality gate; ``None`` (every ungated run) leaves the
    arithmetic exactly as before.  The supplied forward axis is built from
    both eye mask centroids, so on a row where either eye is gated the
    supplied frame is treated as unusable: the row goes through the same
    supplied-vs-keypoint merge as any fallback row (keypoint frame, source
    ``EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK``, reason bit 64), and has
    no body frame at all when the keypoint frame is invalid there.  The
    surviving eye of a one-eye-gated row is measured on that keypoint frame.
    """

    origin = _v6_supplied_origin_xy(keypoints_roi, keypoint_indices=keypoint_indices)
    supplied_valid = body_frame_axis_valid
    if eye_mask_usable is not None:
        rows = int(np.asarray(keypoints_roi).shape[0])
        supplied_valid = np.asarray(body_frame_axis_valid, dtype=bool).reshape(-1) & ~(
            _eye_mask_gated_rows(eye_mask_usable, rows)
        )
    result, source = _process_chunk_with_supplied_body_frame(
        ellipse_params,
        ellipse_success,
        keypoints_roi,
        detection_success,
        keypoint_indices=keypoint_indices,
        supplied_origin_xy=origin,
        supplied_forward_axis_xy=body_frame_forward_axis_xy,
        supplied_left_axis_xy=body_frame_left_axis_xy,
        supplied_valid=supplied_valid,
        eye_mask_usable=eye_mask_usable,
    )
    unusable = ~_supplied_body_frame_usable(
        origin_xy=origin,
        forward_axis_xy=np.asarray(body_frame_forward_axis_xy, dtype=np.float32),
        left_axis_xy=np.asarray(body_frame_left_axis_xy, dtype=np.float32),
        valid=supplied_valid,
    )
    result.reason_codes[unusable] |= REASON_BODY_FRAME_KEYPOINT_FALLBACK
    return result, source


def _merge_supplied_body_frame(
    keypoint_frame: BodyFrameResult,
    *,
    supplied_origin_xy: np.ndarray,
    supplied_forward_axis_xy: np.ndarray,
    supplied_left_axis_xy: np.ndarray,
    supplied_valid: np.ndarray,
    detection_success: np.ndarray,
) -> tuple[BodyFrameResult, np.ndarray]:
    """Prefer a supplied body frame per row, else the keypoint frame.

    Returns the merged frame and an int8 per-row source indicator
    (``EYE_ANGLE_BODY_FRAME_SOURCE_*``).  A supplied row is used only where it
    is marked valid, its axes are finite, and the row's detection succeeded
    (the keypoint frame applies the same detection gate).
    """

    rows = int(keypoint_frame.valid.shape[0])
    origin = np.asarray(supplied_origin_xy, dtype=np.float32)
    forward = np.asarray(supplied_forward_axis_xy, dtype=np.float32)
    left = np.asarray(supplied_left_axis_xy, dtype=np.float32)
    valid = np.asarray(supplied_valid, dtype=bool).reshape(-1)
    for name, values in (("origin", origin), ("forward", forward), ("left", left)):
        if values.shape != (rows, 2):
            raise ValueError(
                f"Supplied body-frame {name} axis must have shape ({rows}, 2); got {values.shape}."
            )
    if valid.shape != (rows,):
        raise ValueError(f"Supplied body-frame validity must have shape ({rows},).")
    use_supplied = (
        _supplied_body_frame_usable(
            origin_xy=origin,
            forward_axis_xy=forward,
            left_axis_xy=left,
            valid=valid,
        )
        & np.asarray(detection_success, dtype=bool).reshape(rows)
    )
    fallback = ~use_supplied & np.asarray(keypoint_frame.valid, dtype=bool)
    source = np.full(rows, EYE_ANGLE_BODY_FRAME_SOURCE_NONE, dtype=np.int8)
    source[use_supplied] = EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED
    source[fallback] = EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK

    merged_origin = np.array(keypoint_frame.origin_xy, dtype=np.float32, copy=True)
    merged_forward = np.array(keypoint_frame.forward_axis_xy, dtype=np.float32, copy=True)
    merged_left = np.array(keypoint_frame.left_axis_xy, dtype=np.float32, copy=True)
    merged_heading = np.array(keypoint_frame.heading_deg, dtype=np.float32, copy=True)
    merged_origin[use_supplied] = origin[use_supplied]
    merged_forward[use_supplied] = forward[use_supplied]
    merged_left[use_supplied] = left[use_supplied]
    if np.any(use_supplied):
        # Same dtype path as ``compute_keypoint_body_frame`` (float32 axes).
        merged_heading[use_supplied] = heading_degrees(
            forward[use_supplied, 0],
            forward[use_supplied, 1],
            dtype=np.float32,
        ).astype(np.float32, copy=False)
    reason_bytes = np.array(keypoint_frame.failure_reason_bytes, dtype=np.uint8, copy=True)
    if np.any(use_supplied):
        ok_bytes = encode_reason_bytes(
            np.asarray([BODY_FRAME_REASON_OK], dtype=object),
            min_width=int(reason_bytes.shape[1]),
        )[0]
        reason_bytes[use_supplied] = ok_bytes
    merged = BodyFrameResult(
        origin_xy=merged_origin,
        forward_axis_xy=merged_forward,
        left_axis_xy=merged_left,
        heading_deg=merged_heading,
        valid=use_supplied | fallback,
        failure_reason_bytes=reason_bytes,
    )
    return merged, source


def _process_chunk_with_supplied_body_frame(
    ellipse_params: np.ndarray,
    ellipse_success: np.ndarray,
    keypoints_roi: np.ndarray,
    detection_success: np.ndarray,
    *,
    keypoint_indices: Dict[str, int],
    supplied_origin_xy: np.ndarray,
    supplied_forward_axis_xy: np.ndarray,
    supplied_left_axis_xy: np.ndarray,
    supplied_valid: np.ndarray,
    eye_mask_usable: Optional[np.ndarray] = None,
) -> tuple[EyeAngleResults, np.ndarray]:
    """Eye angles against supplied body axes, falling back to keypoint axes.

    Computation only; not used by ``run``.  The supplied axes must be unit
    vectors in the same y-down pixel orientation as ``ellipse_params`` (a
    translation-only ROI/camera placement preserves directions; the origin is
    only reported, never used in an angle, but must be expressed in the
    coordinate space the caller intends to publish).  Returns the standard
    ``EyeAngleResults`` plus an int8 per-row body-frame source indicator.
    Head-centroid angles (``*_centroid_deg``) still use keypoint positions,
    projected on whichever axes the row uses.  ``eye_mask_usable`` gates eye
    angles only; a caller whose supplied axes are built from eye masks must
    mark gated rows unusable in ``supplied_valid`` (``_process_chunk_v6``
    does).
    """

    keypoint_frame = compute_keypoint_body_frame(
        keypoints_roi,
        keypoint_indices=keypoint_indices,
        detection_success=detection_success,
    )
    body_frame, source = _merge_supplied_body_frame(
        keypoint_frame,
        supplied_origin_xy=supplied_origin_xy,
        supplied_forward_axis_xy=supplied_forward_axis_xy,
        supplied_left_axis_xy=supplied_left_axis_xy,
        supplied_valid=supplied_valid,
        detection_success=detection_success,
    )
    result = _process_chunk_with_body_frame(
        ellipse_params,
        ellipse_success,
        keypoints_roi,
        detection_success,
        keypoint_indices=keypoint_indices,
        body_frame=body_frame,
        eye_mask_usable=eye_mask_usable,
    )
    return result, source


def _require_eye_mask_usable(value: np.ndarray, rows: int) -> np.ndarray:
    usable = np.asarray(value)
    if usable.dtype != np.dtype(bool) or usable.shape != (rows, 2):
        raise ValueError(
            f"eye_mask_usable must be a ({rows}, 2) bool array (eye_left, eye_right); "
            f"got {usable.dtype} {usable.shape}."
        )
    return usable


def _process_chunk_with_body_frame(
    ellipse_params: np.ndarray,
    ellipse_success: np.ndarray,
    keypoints_roi: np.ndarray,
    detection_success: np.ndarray,
    *,
    keypoint_indices: Dict[str, int],
    body_frame: BodyFrameResult,
    eye_mask_usable: Optional[np.ndarray] = None,
) -> EyeAngleResults:
    """Eye angles and QA flags against an already computed body frame.

    With ``eye_mask_usable`` (the opt-in eye-mask quality gate), an eye whose
    mask is proposed unusable on a row is not valid there: every angle of that
    eye is NaN, every two-eye quantity of the row is NaN, ``valid_frame`` is
    False and the eye's ``*_EYE_MASK_QUALITY_UNUSABLE`` bit is set.  Its
    ellipse-invalid bit is set only when the ellipse itself is invalid.  The
    head-centroid angles use keypoint positions and are not made NaN here, but
    they (like every other angle) are projected on ``body_frame``: this
    function does not choose the frame.  The v6/v7 caller
    (``_process_chunk_v6``) gives gated rows the keypoint frame, because the
    supplied subject-shape frame is built from the eye mask centroids.
    """
    chunk_len = ellipse_params.shape[0]
    gate = (
        None
        if eye_mask_usable is None
        else _require_eye_mask_usable(eye_mask_usable, int(chunk_len))
    )

    left_angles = np.full(chunk_len, np.nan, dtype=np.float32)
    right_angles = np.full(chunk_len, np.nan, dtype=np.float32)
    vergence = np.full(chunk_len, np.nan, dtype=np.float32)
    left_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    right_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    left_major_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    right_major_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    left_eye_angle = np.full(chunk_len, np.nan, dtype=np.float32)
    right_eye_angle = np.full(chunk_len, np.nan, dtype=np.float32)
    vergence_eye_angle = np.full(chunk_len, np.nan, dtype=np.float32)
    vergence_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    vergence_major_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    version = np.full(chunk_len, np.nan, dtype=np.float32)
    version_major = np.full(chunk_len, np.nan, dtype=np.float32)
    left_minor_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    right_minor_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    left_gaze_xy = np.full((chunk_len, 2), np.nan, dtype=np.float32)
    right_gaze_xy = np.full((chunk_len, 2), np.nan, dtype=np.float32)
    vergence_minor_signed = np.full(chunk_len, np.nan, dtype=np.float32)
    version_minor = np.full(chunk_len, np.nan, dtype=np.float32)
    ellipse_major = np.full(chunk_len, np.nan, dtype=np.float32)
    ellipse_minor = np.full(chunk_len, np.nan, dtype=np.float32)
    ellipse_ratio = np.full(chunk_len, np.nan, dtype=np.float32)
    valid_left = np.zeros(chunk_len, dtype=bool)
    valid_right = np.zeros(chunk_len, dtype=bool)
    valid_frame = np.zeros(chunk_len, dtype=bool)
    reason_codes = np.zeros(chunk_len, dtype=np.uint16)
    left_major_axis_marginal = np.zeros(chunk_len, dtype=bool)
    right_major_axis_marginal = np.zeros(chunk_len, dtype=bool)

    bladder = keypoints_roi[:, int(keypoint_indices["swim_bladder"]), :]
    eye_left_kp = keypoints_roi[:, int(keypoint_indices["eye_left"]), :]
    eye_right_kp = keypoints_roi[:, int(keypoint_indices["eye_right"]), :]
    heading_out = body_frame.heading_deg.astype(np.float64, copy=True)
    body_frame_valid = body_frame.valid

    reason_codes[~detection_success] |= REASON_DETECTION_FAILURE
    reason_codes[~body_frame_valid] |= REASON_HEADING_INVALID

    # ---------- Centroid-based eye-position angles (auxiliary pose context) ----------
    # Measures eye position angle in fish-frame coordinates.
    # Paper method: vergence = |theta_L| + |theta_R|
    left_centroid = np.full(chunk_len, np.nan, dtype=np.float32)
    right_centroid = np.full(chunk_len, np.nan, dtype=np.float32)
    vergence_centroid = np.full(chunk_len, np.nan, dtype=np.float32)

    # Paper head center: mean of the 3 ROI keypoints
    head_center = (bladder + eye_left_kp + eye_right_kp) / 3.0

    centroid_mask = (
        body_frame_valid
        & np.all(np.isfinite(head_center), axis=1)
        & np.all(np.isfinite(eye_left_kp), axis=1)
        & np.all(np.isfinite(eye_right_kp), axis=1)
    )

    if np.any(centroid_mask):
        cidxs = np.where(centroid_mask)[0]

        # Vectors from head center to each eye in image coords
        vL = eye_left_kp[cidxs] - head_center[cidxs]
        vR = eye_right_kp[cidxs] - head_center[cidxs]

        theta_L = _signed_angle_from_body_axes(
            vL,
            body_frame.forward_axis_xy[cidxs].astype(np.float64, copy=False),
            body_frame.left_axis_xy[cidxs].astype(np.float64, copy=False),
        )
        theta_R = _signed_angle_from_body_axes(
            vR,
            body_frame.forward_axis_xy[cidxs].astype(np.float64, copy=False),
            body_frame.left_axis_xy[cidxs].astype(np.float64, copy=False),
        )

        left_centroid[cidxs] = theta_L
        right_centroid[cidxs] = theta_R
        vergence_centroid[cidxs] = np.abs(theta_L) + np.abs(theta_R)

    for (
        eye_idx,
        target_array,
        valid_array,
        signed_array,
        major_array,
        gaze_vector_array,
        minor_array,
        marginal_array,
        fail_bit,
    ) in (
        (
            0,
            left_angles,
            valid_left,
            left_signed,
            left_major_signed,
            left_gaze_xy,
            left_minor_signed,
            left_major_axis_marginal,
            REASON_LEFT_ELLIPSE_INVALID,
        ),
        (
            1,
            right_angles,
            valid_right,
            right_signed,
            right_major_signed,
            right_gaze_xy,
            right_minor_signed,
            right_major_axis_marginal,
            REASON_RIGHT_ELLIPSE_INVALID,
        ),
    ):
        ellipse_ok = ellipse_success[:, eye_idx]
        eye_params = ellipse_params[:, eye_idx, :]
        angle_deg = eye_params[:, 4]
        major = eye_params[:, 2]
        minor = eye_params[:, 3]

        finite_mask = (
            ellipse_ok
            & np.isfinite(angle_deg)
            & np.isfinite(major)
            & np.isfinite(minor)
            & (major > 0)
            & (minor > 0)
        )

        ratio = np.zeros_like(major, dtype=np.float64)
        ratio_mask = finite_mask & (major > 0)
        ratio[ratio_mask] = minor[ratio_mask] / major[ratio_mask]
        circular_mask = ratio_mask & (ratio > ELLIPSE_CIRCULARITY_THRESHOLD)
        finite_mask &= ~circular_mask
        if np.any(circular_mask):
            reason_codes[circular_mask] |= fail_bit

        combined_mask = finite_mask & body_frame_valid
        reason_codes[~finite_mask] |= fail_bit
        if gate is not None:
            mask_unusable = ~gate[:, eye_idx]
            reason_codes[mask_unusable] |= (
                REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE
                if eye_idx == 0
                else REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE
            )
            combined_mask &= ~mask_unusable

        if np.any(combined_mask):
            idxs = np.where(combined_mask)[0]
            # alpha_eye: major-axis angle (radians) in image coordinates; 0 rad along +x, CCW positive
            alpha_eye = np.deg2rad(angle_deg[idxs]).astype(np.float64)
            alpha_eye = _to_half_turn(alpha_eye)

            forward_axis = body_frame.forward_axis_xy[idxs].astype(np.float64, copy=False)
            left_axis = body_frame.left_axis_xy[idxs].astype(np.float64, copy=False)

            axis_major = np.stack([np.cos(alpha_eye), np.sin(alpha_eye)], axis=1)
            sign_major = np.where(np.einsum("ij,ij->i", axis_major, forward_axis) >= 0.0, 1.0, -1.0)
            axis_major_aligned = axis_major * sign_major[:, None]
            major_forward_dot = np.einsum("ij,ij->i", axis_major_aligned, forward_axis)
            signed_major = _signed_angle_from_body_axes(
                axis_major_aligned,
                forward_axis,
                left_axis,
            )

            target_array[idxs] = np.abs(signed_major)
            signed_array[idxs] = signed_major
            major_array[idxs] = signed_major
            marginal_array[idxs] = np.abs(major_forward_dot) < MAJOR_AXIS_MARGINAL_DOT_THRESHOLD

            gaze_xy = _rotate_body_frame_90(
                axis_major_aligned,
                forward_axis,
                left_axis,
                direction=1 if eye_idx == 0 else -1,
            )
            signed_gaze = _signed_angle_from_body_axes(gaze_xy, forward_axis, left_axis)
            signed_gaze = _wrap_signed_degrees(signed_gaze)

            gaze_vector_array[idxs] = gaze_xy.astype(np.float32, copy=False)
            minor_array[idxs] = signed_gaze

            ellipse_major[idxs] = major[idxs].astype(np.float32, copy=False)
            ellipse_minor[idxs] = minor[idxs].astype(np.float32, copy=False)
            # ratio stored post-thresholding to allow post-hoc tuning
            ellipse_ratio[idxs] = (minor[idxs] / major[idxs]).astype(np.float32, copy=False)
            valid_array[combined_mask] = True

        # Ensure invalid entries remain NaN
        target_array[~valid_array] = np.nan
        signed_array[~valid_array] = np.nan
        major_array[~valid_array] = np.nan
        gaze_vector_array[~valid_array, :] = np.nan
        minor_array[~valid_array] = np.nan
        marginal_array[~valid_array] = False

    left_signed[~valid_left] = np.nan
    right_signed[~valid_right] = np.nan
    left_major_signed[~valid_left] = np.nan
    right_major_signed[~valid_right] = np.nan
    left_minor_signed[~valid_left] = np.nan
    right_minor_signed[~valid_right] = np.nan
    left_gaze_xy[~valid_left, :] = np.nan
    right_gaze_xy[~valid_right, :] = np.nan

    valid_frame[:] = valid_left & valid_right & detection_success
    major_axis_marginal = (left_major_axis_marginal | right_major_axis_marginal) & (valid_left | valid_right)

    if np.any(valid_left):
        left_eye_angle[valid_left] = _wrap_signed_degrees(-left_major_signed[valid_left])
    if np.any(valid_right):
        right_eye_angle[valid_right] = _wrap_signed_degrees(right_major_signed[valid_right])
    # Bianco/Engert-style nasal-positive angles match nasal_gaze in the usual
    # regime, but are derived directly from the canonical major-axis AP angle.
    if np.any(valid_frame):
        vergence_eye_angle[valid_frame] = (
            left_eye_angle[valid_frame] + right_eye_angle[valid_frame]
        ).astype(np.float32, copy=False)

    mask = valid_frame
    if np.any(mask):
        # Body-frame signed eye angles are anatomical-left-positive. Ellipse
        # axes are directionless, so vergence is the smaller angle between the
        # two undirected eye-axis lines rather than the raw directed delta.
        left_body = left_signed[mask]
        right_body = right_signed[mask]
        left_major_body = left_major_signed[mask]
        right_major_body = right_major_signed[mask]
        left_minor_body = left_minor_signed[mask]
        right_minor_body = right_minor_signed[mask]

        vergence_signed_vals = _undirected_axis_separation_deg(left_body, right_body)
        vergence[mask] = vergence_signed_vals
        vergence_signed[mask] = vergence_signed_vals
        version[mask] = 0.5 * (left_body + right_body)

        vergence_major_signed_vals = _undirected_axis_separation_deg(left_major_body, right_major_body)
        vergence_major_signed[mask] = vergence_major_signed_vals
        version_major[mask] = 0.5 * (left_major_body + right_major_body)

        vergence_minor_signed_vals = _undirected_axis_separation_deg(left_minor_body, right_minor_body)
        vergence_minor_signed[mask] = vergence_minor_signed_vals
        version_minor[mask] = 0.5 * (left_minor_body + right_minor_body)

    left_nasal_gaze = 90.0 - np.abs(left_minor_signed)
    right_nasal_gaze = 90.0 - np.abs(right_minor_signed)
    left_nasal_gaze[~valid_left] = np.nan
    right_nasal_gaze[~valid_right] = np.nan
    mean_eye_vergence_gaze = np.full(chunk_len, np.nan, dtype=np.float32)
    if np.any(valid_frame):
        mean_eye_vergence_gaze[valid_frame] = (
            0.5 * (left_nasal_gaze[valid_frame] + right_nasal_gaze[valid_frame])
        ).astype(np.float32, copy=False)

    return EyeAngleResults(
        left_deg=left_angles,
        right_deg=right_angles,
        left_signed_deg=left_signed,
        right_signed_deg=right_signed,
        left_major_signed_deg=left_major_signed,
        right_major_signed_deg=right_major_signed,
        left_eye_angle_deg=left_eye_angle,
        right_eye_angle_deg=right_eye_angle,
        vergence_eye_angle_deg=vergence_eye_angle,
        left_minor_signed_deg=left_minor_signed,
        right_minor_signed_deg=right_minor_signed,
        left_gaze_xy=left_gaze_xy,
        right_gaze_xy=right_gaze_xy,
        left_gaze_deg=np.abs(left_minor_signed),
        right_gaze_deg=np.abs(right_minor_signed),
        left_gaze_signed_deg=left_minor_signed,
        right_gaze_signed_deg=right_minor_signed,
        left_nasal_gaze_deg=left_nasal_gaze.astype(np.float32, copy=False),
        right_nasal_gaze_deg=right_nasal_gaze.astype(np.float32, copy=False),
        mean_eye_vergence_gaze_deg=mean_eye_vergence_gaze,
        vergence_deg=vergence,
        vergence_signed_deg=vergence_signed,
        vergence_major_signed_deg=vergence_major_signed,
        vergence_minor_signed_deg=vergence_minor_signed,
        vergence_gaze_deg=vergence_minor_signed,
        vergence_gaze_signed_deg=vergence_minor_signed,
        version_deg=version,
        version_major_deg=version_major,
        version_minor_deg=version_minor,
        version_gaze_deg=version_minor,
        ellipse_major=ellipse_major,
        ellipse_minor=ellipse_minor,
        ellipse_ratio=ellipse_ratio,
        valid_left=valid_left,
        valid_right=valid_right,
        valid_frame=valid_frame,
        reason_codes=reason_codes,
        left_major_axis_marginal=left_major_axis_marginal,
        right_major_axis_marginal=right_major_axis_marginal,
        major_axis_marginal=major_axis_marginal,
        heading_deg=heading_out.astype(np.float32, copy=False),
        body_frame_origin_xy=body_frame.origin_xy,
        body_frame_forward_axis_xy=body_frame.forward_axis_xy,
        body_frame_left_axis_xy=body_frame.left_axis_xy,
        body_frame_valid=body_frame.valid,
        body_frame_failure_reason_bytes=body_frame.failure_reason_bytes,
        left_centroid_deg=left_centroid,
        right_centroid_deg=right_centroid,
        vergence_centroid_deg=vergence_centroid,
    )


def _project_detection_arrays_to_frames(
    frame_indices: np.ndarray,
    *,
    num_frames: int,
    valid_frame: np.ndarray,
    reason_codes: np.ndarray,
    arrays: Dict[str, np.ndarray],
) -> tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    frame_arrays = {name: np.full(num_frames, np.nan, dtype=np.float32) for name in arrays}
    frame_valid = np.zeros(num_frames, dtype=bool)
    frame_reason = np.zeros(num_frames, dtype=np.uint16)
    if num_frames <= 0:
        return frame_arrays, frame_valid, frame_reason

    valid_index_mask = (frame_indices >= 0) & (frame_indices < num_frames)
    valid_indices = frame_indices[valid_index_mask]
    counts = np.bincount(valid_indices, minlength=num_frames) if valid_indices.size else np.zeros(num_frames, dtype=np.int64)
    frame_reason[counts == 0] |= REASON_NO_DETECTION
    frame_reason[counts > 1] |= REASON_MULTI_DETECTION

    detection_indices = np.nonzero(valid_index_mask)[0]
    unique_detection_indices = detection_indices[counts[frame_indices[detection_indices]] == 1]
    unique_frames = frame_indices[unique_detection_indices]
    if unique_detection_indices.size:
        for name, values in arrays.items():
            frame_arrays[name][unique_frames] = values[unique_detection_indices]
        frame_valid[unique_frames] = valid_frame[unique_detection_indices]
        frame_reason[unique_frames] |= reason_codes[unique_detection_indices]
    return frame_arrays, frame_valid, frame_reason


def _project_detection_bool_to_frames(
    frame_indices: np.ndarray,
    *,
    num_frames: int,
    values: np.ndarray,
) -> np.ndarray:
    """Project row-aligned booleans to frames only when a frame has one detection row."""
    frame_values = np.zeros(num_frames, dtype=bool)
    if num_frames <= 0:
        return frame_values
    valid_index_mask = (frame_indices >= 0) & (frame_indices < num_frames)
    valid_indices = frame_indices[valid_index_mask]
    if not valid_indices.size:
        return frame_values
    counts = np.bincount(valid_indices, minlength=num_frames)
    detection_indices = np.nonzero(valid_index_mask)[0]
    unique_detection_indices = detection_indices[counts[frame_indices[detection_indices]] == 1]
    unique_frames = frame_indices[unique_detection_indices]
    if unique_detection_indices.size:
        frame_values[unique_frames] = np.asarray(values, dtype=bool)[unique_detection_indices]
    return frame_values
