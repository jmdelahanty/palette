"""Temporal filters for per-frame angle columns."""

from __future__ import annotations

import numpy as np


def _validate_window(window: int, min_finite: int) -> None:
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool):
        raise ValueError(f"window must be an integer, got {window!r}")
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window must be odd and at least 3, got {window}")
    if not 1 <= min_finite <= window:
        raise ValueError(
            f"min_finite must be in [1, window={window}], got {min_finite}"
        )


def _validate_frame_index(frame_index: np.ndarray, length: int) -> np.ndarray:
    frame_index = np.asarray(frame_index)
    if frame_index.shape != (length,):
        raise ValueError(
            f"frame_index shape {frame_index.shape} does not match values shape ({length},)"
        )
    if not np.issubdtype(frame_index.dtype, np.integer):
        raise ValueError(f"frame_index must be integer, got {frame_index.dtype}")
    if length > 1 and np.any(np.diff(frame_index.astype(np.int64)) <= 0):
        raise ValueError("frame_index must be strictly increasing")
    return frame_index.astype(np.int64, copy=False)


def median_filter_signal(
    values: np.ndarray,
    window: int = 5,
    min_finite: int = 3,
    keep_invalid_nan: bool = True,
    frame_index: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a NaN-aware centered median filter to a 1D series.

    The window is centered on each sample and truncated at the series ends.
    The output is the median of the finite samples in the window when at
    least ``min_finite`` are finite, else NaN. An even count of finite
    samples takes the mean of the two middle values. Non-finite input (NaN
    or infinity) is treated as missing.

    Angles are filtered as plain numbers; a series crossing the +/-180
    degree seam is not handled.

    Args:
        values: 1D float series, one sample per row.
        window: Odd window length, at least 3.
        min_finite: Minimum finite samples in the window for a finite output.
        keep_invalid_nan: When true, the output is NaN wherever the input is
            non-finite (NaN or infinite).
        frame_index: Optional strictly increasing integer frame number per
            sample. A sample belongs to a window only when its frame number
            lies within ``window // 2`` frames of the window center, so
            samples farther apart than that across a gap in the frame index
            are not neighbors. When omitted, rows are consecutive frames.

    Returns:
        Float array of the same shape and dtype as ``values`` (float64 for
        non-float input).
    """
    _validate_window(window, min_finite)
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {values.shape}")
    out_dtype = values.dtype if np.issubdtype(values.dtype, np.floating) else np.float64
    series = np.where(np.isfinite(values), values, np.nan).astype(np.float64, copy=False)
    length = series.size
    if frame_index is not None:
        frame_index = _validate_frame_index(frame_index, length)
    if length == 0:
        return np.empty(0, dtype=out_dtype)

    half = window // 2
    stack = np.full((length, window), np.nan, dtype=np.float64)
    for offset in range(-half, half + 1):
        src = slice(max(offset, 0), length + min(offset, 0))
        dst = slice(max(-offset, 0), length - max(offset, 0))
        column = series[src].copy()
        if frame_index is not None:
            in_window = np.abs(frame_index[src] - frame_index[dst]) <= half
            column[~in_window] = np.nan
        stack[dst, offset + half] = column

    stack.sort(axis=1)
    count = np.count_nonzero(np.isfinite(stack), axis=1)
    rows = np.arange(length)
    low = stack[rows, np.maximum(count - 1, 0) // 2]
    high = stack[rows, count // 2]
    result = 0.5 * (low + high)
    result[count < min_finite] = np.nan
    if keep_invalid_nan:
        result[~np.isfinite(series)] = np.nan
    return result.astype(out_dtype, copy=False)
