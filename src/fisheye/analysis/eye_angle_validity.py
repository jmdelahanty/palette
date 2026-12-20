"""Per-row eye validity tests (policy ``geometric_v1``).

A caller ANDs ``usable_left``/``usable_right`` into the per-eye ellipse success
flags before the angle kernel runs and ORs ``extra_reason_codes`` into the
kernel's reason codes afterwards, so a policy can only invalidate an eye.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REASON_LEFT_AREA_OUT_OF_RANGE = np.uint16(1 << 6)
REASON_RIGHT_AREA_OUT_OF_RANGE = np.uint16(1 << 7)
REASON_LEFT_KEYPOINT_OFF_EYE = np.uint16(1 << 8)
REASON_RIGHT_KEYPOINT_OFF_EYE = np.uint16(1 << 9)
REASON_HEADING_FALLBACK_REJECTED = np.uint16(1 << 10)

VALIDITY_REASON_CODE_MAP = {
    int(REASON_LEFT_AREA_OUT_OF_RANGE): "left_area_out_of_range",
    int(REASON_RIGHT_AREA_OUT_OF_RANGE): "right_area_out_of_range",
    int(REASON_LEFT_KEYPOINT_OFF_EYE): "left_keypoint_off_eye",
    int(REASON_RIGHT_KEYPOINT_OFF_EYE): "right_keypoint_off_eye",
    int(REASON_HEADING_FALLBACK_REJECTED): "heading_fallback_rejected",
}


def _check_window(window_rows: int, min_samples: int) -> None:
    if window_rows < 1 or window_rows % 2 == 0:
        raise ValueError(f"reference_window_rows must be a positive odd integer, got {window_rows}")
    if not 1 <= min_samples <= window_rows:
        raise ValueError(
            f"reference_min_samples must lie in [1, reference_window_rows={window_rows}], got {min_samples}"
        )


@dataclass(frozen=True)
class EyeValidityPolicy:
    """Thresholds for the per-row eye validity tests; ``None`` turns a test off.

    Attributes:
        area_ratio_low: Lowest accepted area ratio (eye area over reference area).
        area_ratio_high: Highest accepted area ratio (eye area over reference area).
        reference_window_rows: Odd width in rows of the running-median window.
        reference_min_samples: Fewest present rows a window needs to yield a reference.
        keypoint_off_eye_px: Largest accepted distance in ROI pixels from the
            eye keypoint to the nearest pixel of the eye mask.
        invalidate_on_heading_fallback: Mark both eyes unusable on rows whose
            heading came from the fallback source.
    """

    area_ratio_low: float | None = None
    area_ratio_high: float | None = None
    reference_window_rows: int = 9001
    reference_min_samples: int = 1001
    keypoint_off_eye_px: float | None = None
    invalidate_on_heading_fallback: bool = False

    def __post_init__(self) -> None:
        _check_window(self.reference_window_rows, self.reference_min_samples)
        low, high = self.area_ratio_low, self.area_ratio_high
        if low is not None and high is not None and not low < high:
            raise ValueError(f"area_ratio_low {low} must be below area_ratio_high {high}")
        if self.keypoint_off_eye_px is not None and not self.keypoint_off_eye_px >= 0:
            raise ValueError(f"keypoint_off_eye_px must be >= 0, got {self.keypoint_off_eye_px}")


LEGACY = EyeValidityPolicy()
GEOMETRIC_V1 = EyeValidityPolicy(
    area_ratio_low=0.80,
    area_ratio_high=1.40,
    reference_window_rows=9001,
    reference_min_samples=1001,
    keypoint_off_eye_px=None,
    invalidate_on_heading_fallback=False,
)


def keypoint_to_mask_distance_px(mask: np.ndarray, point_xy: np.ndarray) -> float:
    """Return the distance from a point to the nearest foreground pixel center.

    The distance is 0 when the pixel nearest to the point is foreground, and
    NaN for an empty mask or a non-finite point (x right, y down).
    """

    mask_bool = np.asarray(mask).astype(bool, copy=False)
    if mask_bool.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_bool.shape}")
    point = np.asarray(point_xy, dtype=np.float64)
    if point.shape != (2,):
        raise ValueError(f"Expected point_xy of shape (2,), got {point.shape}")
    if not np.all(np.isfinite(point)):
        return float("nan")
    rows, cols = np.nonzero(mask_bool)
    if rows.size == 0:
        return float("nan")
    nearest_col = int(np.rint(point[0]))
    nearest_row = int(np.rint(point[1]))
    height, width = mask_bool.shape
    if 0 <= nearest_row < height and 0 <= nearest_col < width and mask_bool[nearest_row, nearest_col]:
        return 0.0
    return float(np.sqrt(np.min((cols - point[0]) ** 2 + (rows - point[1]) ** 2)))


def reference_area_px(
    area_px: np.ndarray,
    present: np.ndarray,
    window_rows: int,
    min_samples: int,
) -> np.ndarray:
    """Return the centered running median of eye area over present rows.

    Windows are truncated at the ends of the input; rows whose window holds
    fewer than ``min_samples`` present rows with finite area are NaN. The
    window counts rows, so the caller passes a gap-free whole-recording series.
    A truncation lasting more than half the window becomes the reference.
    """

    area = np.asarray(area_px, dtype=np.float64)
    present_mask = np.asarray(present, dtype=bool)
    if area.ndim != 1 or present_mask.shape != area.shape:
        raise ValueError(
            f"area_px and present must be 1D and equal in shape, got {area.shape} and {present_mask.shape}"
        )
    _check_window(window_rows, min_samples)
    valid_area = np.where(present_mask & np.isfinite(area), area, np.nan)
    reference = (
        pd.Series(valid_area)
        .rolling(window=window_rows, min_periods=min_samples, center=True)
        .median()
    )
    return reference.to_numpy(dtype=np.float64)


def _area_out_of_range(
    area: np.ndarray, reference: np.ndarray, present: np.ndarray, policy: EyeValidityPolicy
) -> np.ndarray:
    """Return true on present rows whose area ratio is outside the band or whose area is non-finite."""

    if policy.area_ratio_low is None and policy.area_ratio_high is None:
        return np.zeros(area.shape, dtype=bool)
    has_reference = np.isfinite(reference) & (reference > 0)
    ratio = np.divide(area, reference, out=np.full(area.shape, np.nan), where=has_reference)
    out = ~np.isfinite(area)
    with np.errstate(invalid="ignore"):
        if policy.area_ratio_low is not None:
            out |= ratio < policy.area_ratio_low
        if policy.area_ratio_high is not None:
            out |= ratio > policy.area_ratio_high
    return out & has_reference & present


def _keypoint_off_eye(distance: np.ndarray, present: np.ndarray, policy: EyeValidityPolicy) -> np.ndarray:
    """Return true on present rows whose distance is NaN or above the threshold."""

    if policy.keypoint_off_eye_px is None:
        return np.zeros(distance.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        return (~np.isfinite(distance) | (distance > policy.keypoint_off_eye_px)) & present


def eye_validity_flags(
    left_area: np.ndarray,
    right_area: np.ndarray,
    left_ref: np.ndarray,
    right_ref: np.ndarray,
    left_kp_dist: np.ndarray,
    right_kp_dist: np.ndarray,
    left_present: np.ndarray,
    right_present: np.ndarray,
    heading_from_fallback: np.ndarray,
    policy: EyeValidityPolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(usable_left, usable_right, extra_reason_codes)`` per row.

    A present eye is unusable when its area ratio is below
    ``area_ratio_low`` or above ``area_ratio_high``, or when its keypoint
    distance is NaN or above ``keypoint_off_eye_px``; the bounds themselves are
    accepted. A rejected fallback heading makes every present eye unusable. Absent eyes
    are not flagged; the caller's ellipse success flag covers them.

    Args:
        left_area, right_area: 1D eye areas in pixels.
        left_ref, right_ref: 1D references from ``reference_area_px``.
        left_kp_dist, right_kp_dist: 1D ``keypoint_to_mask_distance_px`` values.
        left_present, right_present: 1D boolean, true where the eye is present.
        heading_from_fallback: 1D boolean per row.
        policy: Thresholds.
    """

    arrays = {
        "left_area": left_area,
        "right_area": right_area,
        "left_ref": left_ref,
        "right_ref": right_ref,
        "left_kp_dist": left_kp_dist,
        "right_kp_dist": right_kp_dist,
    }
    left_present = np.asarray(left_present, dtype=bool)
    right_present = np.asarray(right_present, dtype=bool)
    float_arrays = {name: np.asarray(value, dtype=np.float64) for name, value in arrays.items()}
    fallback = np.asarray(heading_from_fallback, dtype=bool)
    shape = fallback.shape
    if len(shape) != 1:
        raise ValueError(f"Inputs must be 1D, heading_from_fallback has shape {shape}")
    for name, value in {**float_arrays, "left_present": left_present, "right_present": right_present}.items():
        if value.shape != shape:
            raise ValueError(f"{name} has shape {value.shape}, expected {shape}")

    left_area_bad = _area_out_of_range(float_arrays["left_area"], float_arrays["left_ref"], left_present, policy)
    right_area_bad = _area_out_of_range(float_arrays["right_area"], float_arrays["right_ref"], right_present, policy)
    left_kp_bad = _keypoint_off_eye(float_arrays["left_kp_dist"], left_present, policy)
    right_kp_bad = _keypoint_off_eye(float_arrays["right_kp_dist"], right_present, policy)
    heading_rejected = fallback if policy.invalidate_on_heading_fallback else np.zeros(shape, dtype=bool)
    left_heading_bad = heading_rejected & left_present
    right_heading_bad = heading_rejected & right_present

    codes = np.zeros(shape, dtype=np.uint16)
    for flag, bit in (
        (left_area_bad, REASON_LEFT_AREA_OUT_OF_RANGE),
        (right_area_bad, REASON_RIGHT_AREA_OUT_OF_RANGE),
        (left_kp_bad, REASON_LEFT_KEYPOINT_OFF_EYE),
        (right_kp_bad, REASON_RIGHT_KEYPOINT_OFF_EYE),
        (left_heading_bad | right_heading_bad, REASON_HEADING_FALLBACK_REJECTED),
    ):
        codes[flag] |= bit
    usable_left = ~(left_area_bad | left_kp_bad | left_heading_bad)
    usable_right = ~(right_area_bad | right_kp_bad | right_heading_bad)
    return usable_left, usable_right, codes
