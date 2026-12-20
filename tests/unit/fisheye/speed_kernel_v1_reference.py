"""Frozen executable reference of the ``track_kinematics.v1`` speed kernel.

This module is a verbatim copy of ``compute_track_speed`` and the two numeric
helpers it depends on, taken from ``src/fisheye/analysis/compute_speed.py`` at
``origin/main`` commit ``db51627a1`` (the last commit before the gap-reset and
sample-validity correction).  Only the function names changed (``legacy_``
prefix) and the result type became a plain ``dict``.

It exists so preservation tests can prove bit-for-bit that the maintained
kernel, called with its legacy arguments (``hysteresis_gap_policy="carry"``,
``sample_valid=None``), still computes exactly what historical
``track_kinematics.v1`` runs persisted.  Do not "fix" or refactor this file:
it intentionally keeps both historical defects (hysteresis state carried
across invalid transitions; per-sample validity ignored).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import savgol_filter

LEGACY_TRANSITION_REASON_OK = 0
LEGACY_TRANSITION_REASON_FIRST_SAMPLE = 1
LEGACY_TRANSITION_REASON_FRAME_GAP = 2
LEGACY_TRANSITION_REASON_NONPOSITIVE_DT = 3
LEGACY_TRANSITION_REASON_POSITION_NAN = 4
LEGACY_TRANSITION_REASON_TELEPORT = 5

LEGACY_SMOOTHING_ALIGNMENTS = ("centered", "causal")
LEGACY_HYSTERESIS_BAND_POLICIES = ("reset", "latch")

LEGACY_TRACK_SPEED_ARRAY_FIELDS = (
    "frames",
    "delta_frames",
    "delta_seconds",
    "transition_valid",
    "transition_reason_code",
    "speed_raw",
    "speed_filtered",
    "speed_smoothed",
    "speed_averaged",
    "frame_path_distance_raw",
    "frame_path_distance_filtered",
    "frame_path_distance_smoothed",
    "cumulative_path_distance",
    "seconds",
    "speed_per_second",
)
LEGACY_TRACK_SPEED_SCALAR_FIELDS = (
    "distance_smoothing_window_frames_requested",
    "distance_smoothing_window_frames_effective",
    "speed_smoothing_window_frames_requested",
    "speed_smoothing_window_frames_effective",
)


def _legacy_effective_smoothing_window(requested: int, sample_count: int) -> int:
    """Return the bounded window actually usable by one finite row domain."""

    if sample_count <= 0:
        return 0
    return min(max(1, int(requested)), int(sample_count))


def _legacy_moving_average_ignore_mask(
    values: np.ndarray,
    valid: np.ndarray,
    window: int,
    *,
    alignment: str,
) -> np.ndarray:
    """Average values over either centered or trailing windows, ignoring invalid samples."""

    series = np.asarray(values, dtype=np.float64)
    valid_mask = np.asarray(valid, dtype=bool)
    if series.shape != valid_mask.shape:
        raise ValueError("values and valid mask must have matching shapes")
    if alignment not in LEGACY_SMOOTHING_ALIGNMENTS:
        expected = ", ".join(LEGACY_SMOOTHING_ALIGNMENTS)
        raise ValueError(f"Unsupported smoothing alignment {alignment!r}; expected one of: {expected}")
    effective_window = _legacy_effective_smoothing_window(window, int(series.size))
    if effective_window <= 1:
        result = np.zeros_like(series, dtype=np.float64)
        result[valid_mask] = series[valid_mask]
        return result

    filled = np.where(valid_mask, series, 0.0)
    counts = valid_mask.astype(np.float64)
    if alignment == "centered":
        kernel = np.ones(effective_window, dtype=np.float64)
        sum_values = np.convolve(filled, kernel, mode="same")
        count_values = np.convolve(counts, kernel, mode="same")
    else:
        cumulative_values = np.concatenate([[0.0], np.cumsum(filled, dtype=np.float64)])
        cumulative_counts = np.concatenate([[0.0], np.cumsum(counts, dtype=np.float64)])
        stops = np.arange(1, series.size + 1)
        starts = np.maximum(0, stops - effective_window)
        sum_values = cumulative_values[stops] - cumulative_values[starts]
        count_values = cumulative_counts[stops] - cumulative_counts[starts]

    averaged = np.zeros_like(series, dtype=np.float64)
    nonzero = count_values > 0
    averaged[nonzero] = sum_values[nonzero] / count_values[nonzero]
    return averaged


def legacy_compute_track_speed(
    frames: np.ndarray,
    positions: np.ndarray,
    fps: float,
    smooth_seconds: float,
    distance_smooth_seconds: Optional[float] = None,
    hysteresis_high_px: Optional[float] = None,
    hysteresis_low_px: Optional[float] = None,
    hysteresis_min_frames: Optional[int] = None,
    hysteresis_band_policy: str = "reset",
    smoothing_method: str = "moving_average",
    smoothing_alignment: str = "centered",
    savgol_polyorder: int = 3,
) -> dict:
    """Compute instantaneous and smoothed speeds for a single track.

    Optionally applies hysteresis filtering to remove micro-jitter (sub-pixel noise)
    while preserving real movement. When enabled, displacement must exceed
    hysteresis_high_px to enter "moving" state, and must remain below hysteresis_low_px
    for hysteresis_min_frames consecutive frames to exit "moving" state.
    ``hysteresis_band_policy`` controls how in-band displacements
    (``low <= displacement <= high``) affect the exit debounce counter:
    ``reset`` preserves historical Palette behavior and resets the counter;
    ``latch`` is Schmitt-style and leaves the counter unchanged.

    Displacement smoothing can use either moving average (simple) or Savitzky-Golay
    (shape-preserving polynomial fit). Moving-average smoothing can be centered or
    causal. Causal smoothing uses a trailing window so future motion cannot shift
    estimated bout onset earlier in time.

    Args:
        smoothing_method: "moving_average" (default) or "savitzky_golay"
        smoothing_alignment: "centered" (default) or "causal". Causal is currently
            supported only with moving_average.
        hysteresis_band_policy: "reset" preserves legacy Palette behavior;
            "latch" preserves state and low_count in the dead band.
        savgol_polyorder: Polynomial order for Savitzky-Golay (default: 3)
    """
    if hysteresis_band_policy not in LEGACY_HYSTERESIS_BAND_POLICIES:
        expected = ", ".join(LEGACY_HYSTERESIS_BAND_POLICIES)
        raise ValueError(f"Unsupported hysteresis band policy {hysteresis_band_policy!r}; expected one of: {expected}")
    if smoothing_alignment not in LEGACY_SMOOTHING_ALIGNMENTS:
        expected = ", ".join(LEGACY_SMOOTHING_ALIGNMENTS)
        raise ValueError(f"Unsupported smoothing alignment {smoothing_alignment!r}; expected one of: {expected}")
    if smoothing_alignment == "causal" and smoothing_method == "savitzky_golay":
        raise ValueError("causal smoothing currently supports smoothing_method='moving_average' only")

    if frames.size == 0:
        empty = np.array([], dtype=np.float32)
        empty_int64 = np.array([], dtype=np.int64)
        empty_int32 = np.array([], dtype=np.int32)
        empty_bool = np.array([], dtype=bool)
        empty_int16 = np.array([], dtype=np.int16)
        return dict(
            frames=frames,
            delta_frames=empty_int32,
            delta_seconds=empty,
            transition_valid=empty_bool,
            transition_reason_code=empty_int16,
            speed_raw=empty,
            speed_filtered=empty,
            speed_smoothed=empty,
            speed_averaged=empty,
            frame_path_distance_raw=empty,
            frame_path_distance_filtered=empty,
            frame_path_distance_smoothed=empty,
            cumulative_path_distance=empty,
            seconds=empty_int64,
            speed_per_second=empty,
            distance_smoothing_window_frames_requested=max(
                1,
                int(
                    round(
                        fps
                        * (
                            distance_smooth_seconds
                            if distance_smooth_seconds is not None
                            else smooth_seconds
                        )
                    )
                ),
            ),
            distance_smoothing_window_frames_effective=0,
            speed_smoothing_window_frames_requested=max(
                1,
                int(round(fps * smooth_seconds)),
            ),
            speed_smoothing_window_frames_effective=0,
        )

    order = np.argsort(frames)
    frames = frames[order].astype(np.int64, copy=False)
    positions = positions[order].astype(np.float64, copy=False)

    speed_raw = np.full(frames.shape[0], np.nan, dtype=np.float64)
    speed_filtered = np.full(frames.shape[0], np.nan, dtype=np.float64)
    speed_smoothed = np.full(frames.shape[0], np.nan, dtype=np.float64)
    frame_path_distance_raw = np.zeros(frames.shape[0], dtype=np.float64)
    frame_path_distance_filtered_data = np.zeros(frames.shape[0], dtype=np.float64)
    frame_path_distance_smoothed = np.zeros(frames.shape[0], dtype=np.float64)
    delta_frames_full = np.zeros(frames.shape[0], dtype=np.int32)
    delta_seconds_full = np.zeros(frames.shape[0], dtype=np.float64)
    transition_valid = np.zeros(frames.shape[0], dtype=bool)
    transition_reason_code = np.full(
        frames.shape[0],
        LEGACY_TRANSITION_REASON_FIRST_SAMPLE,
        dtype=np.int16,
    )

    distance_window_seconds = (
        distance_smooth_seconds if distance_smooth_seconds is not None else smooth_seconds
    )
    distance_window_requested = max(
        1,
        int(round(fps * distance_window_seconds)),
    )
    speed_window_requested = max(1, int(round(fps * smooth_seconds)))
    # Distance smoothing operates on transitions (N - 1); speed averaging
    # operates on the destination-sample domain (N).  Persist both requested
    # and effective values so a short track never silently claims a window it
    # could not have used.
    distance_window = _legacy_effective_smoothing_window(
        distance_window_requested,
        max(0, int(frames.size) - 1),
    )
    speed_window = _legacy_effective_smoothing_window(
        speed_window_requested,
        int(frames.size),
    )
    distance_window_effective = distance_window

    if frames.size >= 2:
        delta_frames = np.diff(frames)
        delta_seconds = delta_frames / fps
        displacement = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        delta_frames_full[1:] = delta_frames.astype(np.int32, copy=False)
        delta_seconds_full[1:] = delta_seconds

        # Only consider valid consecutive frames (no gaps) for distance calculation
        # Also filter out extremely large displacements that likely indicate teleportation
        # or data artifacts (e.g., trial state changes, coordinate system glitches)
        consecutive_frames = delta_frames == 1

        position_finite = (
            np.all(np.isfinite(positions[:-1]), axis=1)
            & np.all(np.isfinite(positions[1:]), axis=1)
        )

        # Flag displacements > 500px as suspicious (likely teleportation/reset)
        # At 60fps, a fish moving at 200mm/s (~8in/s, quite fast) would be ~3.3mm/frame
        # In camera pixels at ~51px/mm calibration, that's ~168px/frame maximum realistic
        # Setting threshold at 500px to be conservative
        reasonable_displacement = displacement < 500.0

        valid = (delta_seconds > 0) & np.isfinite(displacement) & consecutive_frames & reasonable_displacement
        transition_valid[1:] = valid

        reason = np.full(delta_frames.shape, LEGACY_TRANSITION_REASON_OK, dtype=np.int16)
        reason[~reasonable_displacement] = LEGACY_TRANSITION_REASON_TELEPORT
        reason[~position_finite] = LEGACY_TRANSITION_REASON_POSITION_NAN
        reason[~consecutive_frames] = LEGACY_TRANSITION_REASON_FRAME_GAP
        reason[delta_seconds <= 0] = LEGACY_TRANSITION_REASON_NONPOSITIVE_DT
        reason[valid] = LEGACY_TRANSITION_REASON_OK
        transition_reason_code[1:] = reason

        # Retain only reasonable, consecutive displacements; others are treated as 0 to avoid
        # adding artificial distance or leaking into the smoothing window.
        displacement_pre_hysteresis = np.zeros_like(displacement)
        displacement_pre_hysteresis[valid] = displacement[valid]

        # Save pre-hysteresis movement as frame_path_distance_raw
        displacement_post_hysteresis = displacement_pre_hysteresis.copy()

        # Apply hysteresis filtering to remove micro-jitter while preserving real movement.
        # The band policy controls whether in-band samples reset the exit debounce
        # counter (legacy Palette) or latch state/counter unchanged (Schmitt-style).
        if hysteresis_high_px is not None and hysteresis_low_px is not None:
            min_frames = hysteresis_min_frames if hysteresis_min_frames is not None else 3
            is_moving = False
            low_count = 0

            for i in range(displacement_post_hysteresis.size):
                if not valid[i]:
                    # Invalid frames don't affect state
                    continue

                current_displacement = displacement_post_hysteresis[i]

                # State transitions
                if current_displacement > hysteresis_high_px:
                    # Enter or maintain "moving" state
                    is_moving = True
                    low_count = 0
                elif current_displacement < hysteresis_low_px:
                    # Increment counter for potential exit from "moving" state
                    low_count += 1
                    if low_count >= min_frames:
                        is_moving = False
                else:
                    # Between low and high: maintain current state. Legacy
                    # Palette treats in-band samples as enough motion evidence
                    # to reset the exit debounce; Schmitt-style latch leaves
                    # the debounce counter unchanged in this dead zone.
                    if hysteresis_band_policy == "reset":
                        low_count = 0

                # Zero displacement when not moving
                if not is_moving:
                    displacement_post_hysteresis[i] = 0.0

        if distance_window > 1 and displacement_post_hysteresis.size > 0:
            if smoothing_method == "savitzky_golay":
                # Savitzky-Golay filter for shape-preserving smoothing
                # Ensure window length is odd without exceeding the live
                # transition domain.  The former round-up could exceed a
                # short trace even after its requested window was bounded.
                window_length = (
                    distance_window
                    if distance_window % 2 == 1
                    else distance_window - 1
                )
                window_length = max(1, window_length)
                # Ensure polynomial order is less than window length
                polyorder = min(savgol_polyorder, window_length - 1)

                if window_length >= polyorder + 2:  # Minimum requirement for savgol_filter
                    distance_window_effective = window_length
                    displacement_post_smoothing = savgol_filter(
                        displacement_post_hysteresis,
                        window_length=window_length,
                        polyorder=polyorder,
                        mode='nearest'  # Handle edges by extending nearest value
                    )
                else:
                    # Window too small for Savitzky-Golay, fall back to moving average
                    displacement_post_smoothing = _legacy_moving_average_ignore_mask(
                        displacement_post_hysteresis,
                        valid,
                        distance_window,
                        alignment=smoothing_alignment,
                    )
            else:
                # Moving average (default method)
                displacement_post_smoothing = _legacy_moving_average_ignore_mask(
                    displacement_post_hysteresis,
                    valid,
                    distance_window,
                    alignment=smoothing_alignment,
                )
        else:
            displacement_post_smoothing = displacement_post_hysteresis

        # Prevent gaps or invalid transitions from inheriting averaged motion.
        displacement_post_smoothing[~valid] = 0.0

        # Calculate speed_raw from raw displacement (validity filtered only)
        raw_slice = speed_raw[1:]
        raw_slice[valid] = displacement_pre_hysteresis[valid] / delta_seconds[valid]
        speed_raw[1:] = raw_slice

        # Calculate speed_filtered from hysteresis-filtered displacement
        filtered_slice = speed_filtered[1:]
        filtered_slice[valid] = displacement_post_hysteresis[valid] / delta_seconds[valid]
        speed_filtered[1:] = filtered_slice

        # Calculate speed_smoothed from temporally smoothed displacement
        smoothed_slice = speed_smoothed[1:]
        smoothed_slice[valid] = displacement_post_smoothing[valid] / delta_seconds[valid]
        speed_smoothed[1:] = smoothed_slice

        # Store displacement arrays
        frame_path_distance_raw[1:] = displacement_pre_hysteresis
        frame_path_distance_filtered_data[1:] = displacement_post_hysteresis
        frame_path_distance_smoothed[1:] = displacement_post_smoothing

    if speed_window <= 1:
        speed_averaged = speed_smoothed.copy()
    else:
        valid_speed = np.isfinite(speed_smoothed)
        values = np.where(valid_speed, speed_smoothed, 0.0)
        speed_averaged = np.full_like(speed_smoothed, np.nan)
        averaged = _legacy_moving_average_ignore_mask(
            values,
            valid_speed,
            speed_window,
            alignment=smoothing_alignment,
        )
        valid_avg = _legacy_moving_average_ignore_mask(
            valid_speed.astype(np.float64),
            valid_speed,
            speed_window,
            alignment=smoothing_alignment,
        ) > 0
        speed_averaged[valid_avg] = averaged[valid_avg]

    # Cumulative path distance with NaN values already replaced with 0.
    cumulative_path_distance = np.cumsum(frame_path_distance_smoothed)

    seconds = np.floor(frames / fps).astype(np.int64)
    unique_seconds = np.unique(seconds)
    speed_per_second = np.zeros(unique_seconds.size, dtype=np.float64)

    for idx, second_value in enumerate(unique_seconds):
        mask = seconds == second_value
        time_sum = delta_seconds_full[mask].sum()
        distance_sum = frame_path_distance_smoothed[mask].sum()
        if time_sum > 0:
            speed_per_second[idx] = distance_sum / time_sum
        else:
            speed_per_second[idx] = 0.0

    return dict(
        frames=frames,
        delta_frames=delta_frames_full.astype(np.int32),
        delta_seconds=delta_seconds_full.astype(np.float32),
        transition_valid=transition_valid.astype(bool),
        transition_reason_code=transition_reason_code.astype(np.int16),
        speed_raw=speed_raw.astype(np.float32),
        speed_filtered=speed_filtered.astype(np.float32),
        speed_smoothed=speed_smoothed.astype(np.float32),
        speed_averaged=speed_averaged.astype(np.float32),
        frame_path_distance_raw=frame_path_distance_raw.astype(np.float32),
        frame_path_distance_filtered=frame_path_distance_filtered_data.astype(np.float32),
        frame_path_distance_smoothed=frame_path_distance_smoothed.astype(np.float32),
        cumulative_path_distance=cumulative_path_distance.astype(np.float32),
        seconds=unique_seconds.astype(np.int64),
        speed_per_second=speed_per_second.astype(np.float32),
        distance_smoothing_window_frames_requested=(
            distance_window_requested
        ),
        distance_smoothing_window_frames_effective=distance_window_effective,
        speed_smoothing_window_frames_requested=speed_window_requested,
        speed_smoothing_window_frames_effective=speed_window,
    )
