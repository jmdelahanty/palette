"""Stored median-filtered eye-angle channels (eye_angle_analysis.v6 only).

The filter itself is ``angle_temporal_filters.median_filter_signal`` (used
unchanged).  This module adds what storing it needs:

* the seam rule: each channel's representation either has no discontinuity
  or is periodic with a declared period (every eye-angle channel is a function
  of directionless ellipse axes, so a major axis crossing the body-frame
  half-plane boundary at +/-90 deg shifts the channel by a whole period).
  Periodic channels are unwrapped along consecutive finite samples, filtered,
  and the result is expressed in the branch of the window-centre sample, then
  folded into the channel's declared range;
* the detection-row rule: rows are neighbours only by acquisition-frame index,
  and rows that share a frame with another detection row are not filtered
  (their output is NaN), so the frame index passed to the filter is strictly
  increasing.
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Mapping, Optional

import numpy as np

from fisheye.analysis.angle_temporal_filters import median_filter_signal
from fisheye.shared.eye_angle_schema import (
    EYE_ANGLE_MEDIAN_SUFFIX,
    MEDIAN_SOURCE_ANGLE_CHANNELS,
)

EYE_ANGLE_MEDIAN_FILTER_METHOD = "nan_aware_centered_median_frame_index_windowed"
# v2: the window is a duration in milliseconds; frames derive from the fps.
EYE_ANGLE_MEDIAN_FILTER_ALGORITHM_ID = "palette.eye_angle_median_filter.v2"
EYE_ANGLE_MEDIAN_FILTER_IMPLEMENTATION = (
    "fisheye.analysis.angle_temporal_filters.median_filter_signal"
)
# Window as a duration: frames = the odd integer nearest window_ms * fps / 1000
# (an exact tie goes to the larger odd integer), at least 3; min_finite is a
# majority of the window.  150 ms is 5 frames at 30 fps and 15 at 100 fps.
EYE_ANGLE_MEDIAN_WINDOW_MS = 150.0
EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_DEFAULT = "module_default"
EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_CLI = "cli_override"
EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCES = (
    EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_DEFAULT,
    EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_CLI,
)
EYE_ANGLE_MEDIAN_MINIMUM_WINDOW_FRAMES = 3
EYE_ANGLE_MEDIAN_FRAME_ROUNDING_RULE = (
    "nearest_odd_integer_to_window_ms_x_fps_over_1000_ties_to_larger_minimum_3_v1"
)
EYE_ANGLE_MEDIAN_MIN_FINITE_RULE = "majority_window_frames_floor_half_plus_one_v1"


def median_window_frames(window_ms: float, fps: float) -> int:
    """Odd frame count nearest ``window_ms * fps / 1000`` (ties up), at least 3.

    Computed exactly on the binary values of ``window_ms`` and ``fps`` so the
    tie rule does not depend on floating-point rounding.
    """

    ms = float(window_ms)
    rate = float(fps)
    if not math.isfinite(ms) or ms <= 0.0:
        raise ValueError("The median window must be a positive finite duration in ms.")
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(
            "The median window needs the run's positive finite fps to convert "
            "milliseconds to frames."
        )
    exact = Fraction(ms) * Fraction(rate) / 1000
    # Odd n = 2k + 1 nearest to exact: k = floor((exact - 1) / 2 + 1/2).
    k = math.floor((exact - 1) / 2 + Fraction(1, 2))
    return max(EYE_ANGLE_MEDIAN_MINIMUM_WINDOW_FRAMES, 2 * int(k) + 1)


def median_min_finite(window_frames: int) -> int:
    """A majority of the window: ``window_frames // 2 + 1``."""

    return int(window_frames) // 2 + 1

# (period_deg, range_low_deg, range_high_deg); None = no seam (filtered as
# plain numbers).  Periods follow from the formulas in the algorithm contract:
# per-eye channels are +/- (major + c) with major defined modulo 180; version
# and mean nasal gaze are half-sums of two such channels (modulo 90); the
# eye-frame vergence is a sum (modulo 180); undirected separations and |major|
# are continuous across the boundary; centroid angles are true directions.
_PER_EYE_180 = {
    "left_signed_deg": (180.0, -90.0, 90.0),
    "right_signed_deg": (180.0, -90.0, 90.0),
    "left_eye_angle_deg": (180.0, -90.0, 90.0),
    "right_eye_angle_deg": (180.0, -90.0, 90.0),
    "left_minor_signed_deg": (180.0, -180.0, 180.0),
    "right_minor_signed_deg": (180.0, -180.0, 180.0),
    "left_gaze_signed_deg": (180.0, -180.0, 180.0),
    "right_gaze_signed_deg": (180.0, -180.0, 180.0),
    "left_gaze_deg": (180.0, 0.0, 180.0),
    "right_gaze_deg": (180.0, 0.0, 180.0),
    "left_nasal_gaze_deg": (180.0, -90.0, 90.0),
    "right_nasal_gaze_deg": (180.0, -90.0, 90.0),
}
EYE_ANGLE_MEDIAN_SEAMS: dict[str, Optional[tuple[float, float, float]]] = {
    "left_deg": None,
    "right_deg": None,
    "vergence_deg": None,
    "vergence_signed_deg": None,
    "vergence_major_signed_deg": None,
    "vergence_minor_signed_deg": None,
    "vergence_gaze_deg": None,
    "vergence_gaze_signed_deg": None,
    "vergence_centroid_deg": None,
    **_PER_EYE_180,
    "vergence_eye_angle_deg": (180.0, -180.0, 180.0),
    "version_deg": (90.0, -90.0, 90.0),
    "version_major_deg": (90.0, -90.0, 90.0),
    "version_minor_deg": (90.0, -90.0, 90.0),
    "version_gaze_deg": (90.0, -90.0, 90.0),
    "mean_eye_vergence_gaze_deg": (90.0, -90.0, 90.0),
    "left_centroid_deg": (360.0, -180.0, 180.0),
    "right_centroid_deg": (360.0, -180.0, 180.0),
}
if set(EYE_ANGLE_MEDIAN_SEAMS) != set(MEDIAN_SOURCE_ANGLE_CHANNELS):
    raise RuntimeError(
        "Every median-filtered eye-angle channel needs exactly one seam rule: "
        f"missing={sorted(set(MEDIAN_SOURCE_ANGLE_CHANNELS) - set(EYE_ANGLE_MEDIAN_SEAMS))!r}, "
        f"unexpected={sorted(set(EYE_ANGLE_MEDIAN_SEAMS) - set(MEDIAN_SOURCE_ANGLE_CHANNELS))!r}."
    )


def _median_filter_signal(
    values: np.ndarray,
    *,
    window: int,
    min_finite: int,
    frame_index: Optional[np.ndarray],
) -> np.ndarray:
    """``median_filter_signal`` (unchanged), padded for short series.

    ``median_filter_signal`` raises a broadcast error for a series of 2 to
    ``window // 2 - 1`` samples (its window-stack slices disagree in length
    when an offset exceeds the series length).  Padding with NaN samples, which
    never count as finite, avoids that without changing any output; the
    padding's frame indices continue the series' own strictly increasing
    sequence.
    """

    series = np.asarray(values, dtype=np.float64)
    length = int(series.shape[0])
    if length >= int(window) or length < 2:
        return median_filter_signal(
            series,
            window=window,
            min_finite=min_finite,
            keep_invalid_nan=True,
            frame_index=frame_index,
        )
    pad = int(window)
    padded = np.concatenate(
        (np.full(pad, np.nan), series, np.full(pad, np.nan))
    )
    padded_frames = None
    if frame_index is not None:
        frames = np.asarray(frame_index, dtype=np.int64)
        padded_frames = np.concatenate(
            (
                np.arange(frames[0] - pad, frames[0], dtype=np.int64),
                frames,
                np.arange(frames[-1] + 1, frames[-1] + 1 + pad, dtype=np.int64),
            )
        )
    filtered = median_filter_signal(
        padded,
        window=window,
        min_finite=min_finite,
        keep_invalid_nan=True,
        frame_index=padded_frames,
    )
    return filtered[pad : pad + length]


def median_channel_name(source_channel: str) -> str:
    return f"{source_channel}{EYE_ANGLE_MEDIAN_SUFFIX}"


def periodic_median_filter_signal(
    values: np.ndarray,
    *,
    period: float,
    low: float,
    high: float,
    window: int,
    min_finite: int,
    frame_index: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``median_filter_signal`` for a channel defined modulo ``period``.

    Finite samples are unwrapped in order (each step taken as the shortest
    arc, the exact stored value plus a whole number of periods), filtered,
    expressed in the branch of the window-centre sample, and folded into
    ``[low, high]`` only when the result falls outside it.  Non-finite input
    stays NaN (no gap filling).
    """

    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {raw.shape}")
    finite = np.isfinite(raw)
    unwrapped = np.where(finite, raw, np.nan)
    positions = np.flatnonzero(finite)
    turns = np.zeros(raw.shape, dtype=np.float64)
    if positions.size > 1:
        sequence = raw[positions]
        steps = np.diff(sequence)
        steps = (steps + 0.5 * period) % period - 0.5 * period
        target = sequence[0] + np.concatenate(([0.0], np.cumsum(steps)))
        turns[positions] = np.round((target - sequence) / period)
        unwrapped[positions] = sequence + turns[positions] * period
    filtered = _median_filter_signal(
        unwrapped,
        window=window,
        min_finite=min_finite,
        frame_index=frame_index,
    )
    result = filtered - turns * period
    result = np.where(np.isfinite(filtered), result, np.nan)
    below = result < low
    above = result > high
    result[below] += period * np.ceil((low - result[below]) / period)
    result[above] -= period * np.ceil((result[above] - high) / period)
    return result


def median_filter_channel(
    source_channel: str,
    values: np.ndarray,
    *,
    frame_index: Optional[np.ndarray] = None,
    window: int,
    min_finite: int,
) -> np.ndarray:
    """Median-filter one stored channel by its declared seam rule (float32)."""

    seam = EYE_ANGLE_MEDIAN_SEAMS[source_channel]
    if seam is None:
        filtered = _median_filter_signal(
            np.asarray(values, dtype=np.float64),
            window=window,
            min_finite=min_finite,
            frame_index=frame_index,
        )
    else:
        period, low, high = seam
        filtered = periodic_median_filter_signal(
            values,
            period=period,
            low=low,
            high=high,
            window=window,
            min_finite=min_finite,
            frame_index=frame_index,
        )
    return np.asarray(filtered, dtype=np.float32)


def detection_row_filter_plan(
    frame_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(filtered_rows, their_frame_indices)`` for detection rows.

    Rows must be in nondecreasing frame order.  A row that shares its frame
    with another row is excluded (its median output is NaN): two detections
    of one frame are not neighbours in time, and the frame-level projection
    already leaves such frames NaN.
    """

    frames = np.asarray(frame_indices).reshape(-1)
    if not np.issubdtype(frames.dtype, np.integer):
        raise ValueError(f"Detection frame indices must be integers, got {frames.dtype}.")
    frames = frames.astype(np.int64, copy=False)
    if frames.size > 1 and np.any(np.diff(frames) < 0):
        raise ValueError(
            "Detection rows are not in nondecreasing acquisition-frame order; the "
            "median filter's frame-index windows would be undefined."
        )
    unique, counts = np.unique(frames, return_counts=True)
    shared = np.isin(frames, unique[counts > 1])
    rows = np.flatnonzero(~shared)
    return rows, frames[rows]


def median_filter_detection_rows(
    channels: Mapping[str, np.ndarray],
    frame_indices: np.ndarray,
    *,
    window: int,
    min_finite: int,
) -> dict[str, np.ndarray]:
    """Median-filter detection-row channels with frame-index windows."""

    rows, row_frames = detection_row_filter_plan(frame_indices)
    total = int(np.asarray(frame_indices).reshape(-1).shape[0])
    result: dict[str, np.ndarray] = {}
    for name, values in channels.items():
        column = np.full(total, np.nan, dtype=np.float32)
        if rows.size:
            column[rows] = median_filter_channel(
                name,
                np.asarray(values)[rows],
                frame_index=row_frames,
                window=window,
                min_finite=min_finite,
            )
        result[name] = column
    return result


def median_filter_frame_rows(
    channels: Mapping[str, np.ndarray], *, window: int, min_finite: int
) -> dict[str, np.ndarray]:
    """Median-filter video-frame channels; frame rows are consecutive frames."""

    return {
        name: median_filter_channel(
            name, np.asarray(values), window=window, min_finite=min_finite
        )
        for name, values in channels.items()
    }


def median_filter_contract(
    *,
    window_ms: float,
    window_ms_source: str,
    fps: float,
    fps_source: str,
) -> dict:
    """The recorded procedure (algorithm contract block and run attribute).

    Every derived value (frames, min_finite) is recomputed here from the
    recorded duration and fps, so a validator rebuilding the block from the
    run attributes reproduces it exactly.
    """

    if window_ms_source not in EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCES:
        raise ValueError(f"Unsupported median window source {window_ms_source!r}.")
    window_frames = median_window_frames(window_ms, fps)
    min_finite = median_min_finite(window_frames)
    return {
        "method": EYE_ANGLE_MEDIAN_FILTER_METHOD,
        "algorithm_id": EYE_ANGLE_MEDIAN_FILTER_ALGORITHM_ID,
        "implementation": EYE_ANGLE_MEDIAN_FILTER_IMPLEMENTATION,
        "window_ms": float(window_ms),
        "window_ms_source": str(window_ms_source),
        "fps": float(fps),
        "fps_source": str(fps_source),
        "fps_definition": (
            "the run's fps attribute: the same nominal rate that defines "
            "time_seconds = source_acquisition_frame_index / fps for the deg/s and "
            "deg/s2 channels"
        ),
        "window_frames": int(window_frames),
        "window_frames_rule": EYE_ANGLE_MEDIAN_FRAME_ROUNDING_RULE,
        "window_frames_formula": (
            "odd n nearest window_ms * fps / 1000 computed exactly; a value exactly "
            "midway between two odd integers takes the larger; n >= 3"
        ),
        "window_units": (
            "frames (a sample is in the window when its acquisition-frame index is "
            "within window_frames // 2 of the centre)"
        ),
        "min_finite": int(min_finite),
        "min_finite_rule": EYE_ANGLE_MEDIAN_MIN_FINITE_RULE,
        "min_finite_formula": "window_frames // 2 + 1",
        "even_count_rule": "mean of the two middle finite values",
        "edge_policy": "window truncated at the series ends",
        "nan_rule": (
            "output NaN where the input is non-finite (no gap filling); output NaN "
            "when fewer than min_finite finite samples are in the window"
        ),
        "frame_gap_rule": (
            "samples are neighbours only when their frame indices differ by at most "
            "window_frames // 2; detection rows use support/source_acquisition_frame_index, "
            "frame rows are consecutive video frames"
        ),
        "multiple_detection_rule": (
            "detection rows sharing a frame index with another row are not filtered "
            "(NaN) and are not neighbours of any row"
        ),
        "seam_rule": (
            "channels with a seam period are unwrapped along consecutive finite "
            "samples (shortest-arc steps), filtered, expressed in the branch of the "
            "window-centre sample and folded into the declared range only when "
            "outside it; channels without a seam are filtered as plain numbers"
        ),
        "seams_deg": {
            name: (
                None
                if seam is None
                else {"period": seam[0], "range": [seam[1], seam[2]]}
            )
            for name, seam in EYE_ANGLE_MEDIAN_SEAMS.items()
        },
        "source_variant": "unsmoothed base channel",
        "output_arrays": {
            "detection_rows": "roi_angles_median",
            "frame_rows": "frame_angles_median",
            "channel_index": "median_channel_index",
            "channel_name_suffix": EYE_ANGLE_MEDIAN_SUFFIX,
        },
        "frame_rows_source": (
            "the frame-projected unsmoothed channels (not re-projected detection "
            "medians)"
        ),
        "delta_variant": "not stored",
    }


__all__ = [
    "EYE_ANGLE_MEDIAN_FILTER_ALGORITHM_ID",
    "EYE_ANGLE_MEDIAN_FILTER_METHOD",
    "EYE_ANGLE_MEDIAN_FRAME_ROUNDING_RULE",
    "EYE_ANGLE_MEDIAN_MIN_FINITE_RULE",
    "EYE_ANGLE_MEDIAN_SEAMS",
    "EYE_ANGLE_MEDIAN_WINDOW_MS",
    "EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCES",
    "median_min_finite",
    "median_window_frames",
    "detection_row_filter_plan",
    "median_channel_name",
    "median_filter_channel",
    "median_filter_contract",
    "median_filter_detection_rows",
    "median_filter_frame_rows",
    "periodic_median_filter_signal",
]
