"""Tests for the NaN-aware median filter on angle columns."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pytest

from fisheye.analysis.angle_temporal_filters import median_filter_signal

NAN = np.nan


def _load_smooth_signal():
    """Load `_smooth_signal` from whichever of the two modules defines it, without importing either."""
    analysis_dir = Path(__file__).resolve().parents[3] / "src/fisheye/analysis"
    candidates = [analysis_dir / "eye_angle_kernel.py", analysis_dir / "eye_angle_analysis.py"]
    for path in candidates:
        if not path.exists():
            continue
        found = [
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "_smooth_signal"
        ]
        if len(found) == 1:
            namespace = {"np": np}
            exec(compile(ast.Module(found, type_ignores=[]), str(path), "exec"), namespace)
            return namespace["_smooth_signal"]
    raise AssertionError(f"no single top-level _smooth_signal in {candidates[0]} or {candidates[1]}")


_smooth_signal = _load_smooth_signal()


def _f(values):
    return np.array(values, dtype=np.float64)


def test_spike_removed():
    out = median_filter_signal(_f([0, 0, 0, 10, 0, 0, 0]))
    np.testing.assert_array_equal(out, np.zeros(7))


def test_step_unchanged():
    step = _f([0] * 6 + [10] * 6)
    np.testing.assert_array_equal(median_filter_signal(step), step)


def test_alternation_survives_in_interior():
    alt = _f([0, 10, 0, 10, 0, 10, 0, 10, 0])
    out = median_filter_signal(alt, min_finite=3)
    # Each window holds three samples of one level and two of the other.
    np.testing.assert_array_equal(out[2:7], alt[2:7])


def test_two_frame_spike_removed_by_window_five():
    out = median_filter_signal(_f([0, 0, 0, 10, 10, 0, 0, 0]))
    np.testing.assert_array_equal(out, np.zeros(8))


def test_nan_samples_below_min_finite():
    # Index 0 has two finite samples in its truncated window, below min_finite=3.
    out = median_filter_signal(_f([0, NAN, 0, 10, 0]))
    np.testing.assert_array_equal(out, _f([NAN, NAN, 0, 0, 0]))
    relaxed = median_filter_signal(_f([0, NAN, 0, 10, 0]), min_finite=2)
    np.testing.assert_array_equal(relaxed, _f([0, NAN, 0, 0, 0]))


def test_keep_invalid_nan_false_fills_nan_sample():
    out = median_filter_signal(_f([0, NAN, 0, 10, 0]), keep_invalid_nan=False)
    np.testing.assert_array_equal(out, _f([NAN, 0, 0, 0, 0]))


def test_isolated_finite_sample_gives_nan():
    out = median_filter_signal(_f([NAN, NAN, 1, NAN, NAN]), keep_invalid_nan=False)
    assert np.isnan(out).all()


def test_min_finite_threshold():
    series = _f([NAN, 1, NAN, 3, NAN, 5, 7])
    strict = median_filter_signal(series, min_finite=4, keep_invalid_nan=False)
    loose = median_filter_signal(series, min_finite=1, keep_invalid_nan=False)
    assert np.isnan(strict[0])
    assert loose[0] == 1.0  # truncated window {NaN, 1, NaN}
    assert loose[2] == 2.0  # finite {1, 3} in the window: mean of the two middle values
    assert not np.isnan(loose).any()


def test_even_finite_count_takes_mean_of_middle_two():
    out = median_filter_signal(_f([1, 2, 3, 100]), window=3, min_finite=2)
    assert out[3] == pytest.approx(51.5)  # window {3, 100}
    assert out[0] == pytest.approx(1.5)


def test_infinity_treated_as_missing():
    out = median_filter_signal(_f([0, np.inf, 0, 0, 0]), min_finite=2)
    np.testing.assert_array_equal(out, _f([0, NAN, 0, 0, 0]))


@pytest.mark.parametrize("window", [4, 2, 0, -3, 1, 6])
def test_bad_window_raises(window):
    with pytest.raises(ValueError, match="window must be odd"):
        median_filter_signal(_f([0, 1, 2, 3, 4, 5, 6]), window=window)


def test_non_integer_window_raises():
    with pytest.raises(ValueError, match="window must be an integer"):
        median_filter_signal(_f([0, 1, 2]), window=3.0)


def test_bad_min_finite_raises():
    with pytest.raises(ValueError, match="min_finite"):
        median_filter_signal(_f([0, 1, 2]), window=3, min_finite=4)


def test_array_ends_use_truncated_window():
    series = _f([5, 0, 0, 0, 0, 0, 7])
    out = median_filter_signal(series, window=5, min_finite=3)
    np.testing.assert_array_equal(out, np.zeros(7))
    short = median_filter_signal(_f([4, 8]), window=5, min_finite=2)
    np.testing.assert_array_equal(short, _f([6, 6]))
    short_strict = median_filter_signal(_f([4, 8]), window=5, min_finite=3)
    assert np.isnan(short_strict).all()


def test_empty_and_single_sample():
    assert median_filter_signal(_f([])).shape == (0,)
    assert np.isnan(median_filter_signal(_f([1.0]))).all()
    assert median_filter_signal(_f([1.0]), min_finite=1)[0] == 1.0


def test_preserves_float32_dtype_and_input():
    series = np.array([0, 0, 9, 0, 0], dtype=np.float32)
    original = series.copy()
    out = median_filter_signal(series)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(series, original)


def test_rejects_non_1d():
    with pytest.raises(ValueError, match="1D"):
        median_filter_signal(np.zeros((3, 3)))


def test_gap_in_frame_index_separates_neighbors():
    frames = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14])
    series = _f([0, 0, 0, 0, 10, 10, 10, 10, 10, 10])
    with_gap = median_filter_signal(series, frame_index=frames)
    assert with_gap[4] == 0.0  # window {0, 0, 10}; without the index it is 10
    assert with_gap[5] == 10.0
    strict = median_filter_signal(series, min_finite=4, frame_index=frames)
    assert np.isnan(strict[[0, 5]]).all()
    assert not np.isnan(strict[[2, 7]]).any()


def test_isolated_sample_between_gaps_has_no_neighbors():
    out = median_filter_signal(
        _f([0, 0, 7, 0, 0]),
        frame_index=np.array([0, 1, 50, 99, 100]),
        min_finite=2,
        keep_invalid_nan=False,
    )
    assert np.isnan(out[2])
    assert out[0] == 0.0 and out[4] == 0.0


def test_frame_index_validation():
    with pytest.raises(ValueError, match="shape"):
        median_filter_signal(_f([0, 1, 2]), frame_index=np.array([0, 1]))
    with pytest.raises(ValueError, match="strictly increasing"):
        median_filter_signal(_f([0, 1, 2]), frame_index=np.array([0, 2, 2]))
    with pytest.raises(ValueError, match="integer"):
        median_filter_signal(_f([0, 1, 2]), frame_index=np.array([0.0, 1.0, 2.0]))


def _reference_median_filter(series, frames, window, min_finite, keep_invalid_nan):
    half = window // 2
    expected = np.full(series.size, NAN)
    for i in range(series.size):
        near = series[np.abs(frames - frames[i]) <= half]
        finite = near[np.isfinite(near)]
        if finite.size >= min_finite and not (
            keep_invalid_nan and not np.isfinite(series[i])
        ):
            expected[i] = np.median(finite)
    return expected


@pytest.mark.parametrize("window", [3, 5, 7])
@pytest.mark.parametrize("keep_invalid_nan", [True, False])
@pytest.mark.parametrize("use_frame_index", [False, True])
def test_matches_brute_force_reference(window, keep_invalid_nan, use_frame_index):
    rng = np.random.default_rng(window)
    n = 2000
    frames = np.cumsum(rng.integers(1, 4, size=n)) if use_frame_index else np.arange(n)
    series = rng.normal(size=n)
    series[rng.random(n) < 0.2] = NAN
    series[rng.random(n) < 0.02] = np.inf
    for min_finite in range(1, window + 1):
        out = median_filter_signal(
            series,
            window=window,
            min_finite=min_finite,
            keep_invalid_nan=keep_invalid_nan,
            frame_index=frames if use_frame_index else None,
        )
        expected = _reference_median_filter(
            series, frames, window, min_finite, keep_invalid_nan
        )
        np.testing.assert_allclose(out, expected, equal_nan=True)


def test_lasting_step_in_noise_vs_moving_average():
    rng = np.random.default_rng(1)
    n, step_at, amplitude = 400, 200, 12.0
    truth = np.where(np.arange(n) >= step_at, amplitude, 0.0)
    noisy = truth + rng.normal(scale=0.5, size=n)
    median = median_filter_signal(noisy, window=5)
    average = _smooth_signal(noisy, 7)
    baseline = np.median(noisy[step_at - 50 : step_at - 5])
    top = np.median(noisy[step_at + 5 : step_at + 50])
    total = top - baseline

    def fraction(series, frames_after):
        return (series[step_at + frames_after] - baseline) / total

    # Median: at least 90 percent of the amplitude from the step frame
    # through 2 frames after, and under 10 percent just before.
    assert all(fraction(median, k) >= 0.9 for k in range(0, 3))
    assert all(fraction(median, k) <= 0.1 for k in range(-3, 0))
    # The 7-frame average leaves at least 6 frames between 5 and 95 percent of the step.
    assert fraction(average, 1) < 0.9
    intermediate = [
        k for k in range(-6, 8) if 0.05 < fraction(average, k) < 0.95
    ]
    assert len(intermediate) >= 6


def test_one_frame_ten_degree_spike_in_noise_removed():
    rng = np.random.default_rng(2)
    noisy = rng.normal(scale=0.5, size=200)
    spiked = noisy.copy()
    spiked[100] += 10.0
    out = median_filter_signal(spiked)
    assert abs(out[100] - np.median(noisy[98:103])) < 2.0
    assert np.abs(out[100]) < 2.0
    average = _smooth_signal(spiked, 7)
    assert abs(average[100] - 0.0) > 1.0


@pytest.mark.parametrize("use_frame_index", [False, True])
def test_runtime_on_three_million_samples(use_frame_index):
    rng = np.random.default_rng(3)
    n = 3_000_000
    series = rng.normal(size=n)
    series[rng.random(n) < 0.05] = NAN
    frames = np.cumsum(rng.integers(1, 3, size=n)) if use_frame_index else None
    start = time.perf_counter()
    out = median_filter_signal(series, frame_index=frames)
    elapsed = time.perf_counter() - start
    assert out.shape == (n,)
    assert elapsed < 5.0, f"median filter took {elapsed:.2f} s on {n} samples"


def test_frame_gap_of_half_window_joins_but_larger_gap_does_not():
    pair = _f([0, 10])
    at_half = median_filter_signal(
        pair, window=5, min_finite=2, frame_index=np.array([0, 2])
    )
    np.testing.assert_array_equal(at_half, _f([5, 5]))
    past_half = median_filter_signal(
        pair, window=5, min_finite=2, frame_index=np.array([0, 3])
    )
    assert np.isnan(past_half).all()


def test_seam_crossing_is_filtered_as_plain_numbers():
    out = median_filter_signal(_f([170, 179, -179, -178, -170]), window=3, min_finite=1)
    assert out[1] == 170.0  # {170, 179, -179}: -179 is ranked below 170
    assert out[2] == -178.0  # {179, -179, -178}
