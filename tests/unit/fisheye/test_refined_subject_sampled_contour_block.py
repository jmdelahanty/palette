"""The block sampled-contour kernel equals the per-row reference bitwise.

sample_largest_external_contours_block must equal
sample_contours_fixed_k([extract_largest_external_contour(m) ...]) for
points (raw float32 bits, NaN included), validity and source point counts.
Cases: empty, single and two-pixel masks at every corner and edge, full ROIs,
thin lines, equal-area ties (including zero-area pixels and lines), holes,
spurs that repeat the topmost-leftmost vertex, dense noise, random ellipse
soups with speckle, tiny random masks, 4-D block views and non-uint8 dtypes,
at K = 128, 64 and 32.  It depends on OpenCV contour tracing and numpy's
linspace/interp arithmetic; a library change that breaks equality
fails here.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.shared.refined_subject_component_contours import (
    extract_largest_external_contour,
    sample_contours_fixed_k,
    sample_largest_external_contours_block,
)


def _build_cases() -> dict[str, list[np.ndarray]]:
    rng = np.random.default_rng(12345)
    H = W = 384
    cases = {}
    def add(name, m):
        cases.setdefault(name, []).append(m.astype(np.uint8))
    z = lambda: np.zeros((H, W), np.uint8)
    add("empty", z())
    for (y, x) in [(0,0),(0,383),(383,0),(383,383),(100,200),(0,50),(383,50),(50,0),(50,383)]:
        m = z(); m[y, x] = 1; add("single_pixel", m)
    for (y, x) in [(0,0),(5,5),(382,382),(0,382)]:
        m = z(); m[y, x:x+2] = 1; add("two_pixel_h", m)
        m = z(); m[y:y+2, x] = 1; add("two_pixel_v", m)
        m = z(); m[y, x] = 1; m[y+1, x+1] = 1; add("two_pixel_diag", m)
    m = np.ones((H, W), np.uint8); add("full", m)
    m = np.full((H, W), 255, np.uint8); add("full_255", m)
    for side in range(4):
        m = z(); sl = [slice(150, 200), slice(150, 200)]
        sl[side % 2] = slice(0, 30) if side < 2 else slice(354, 384)
        m[tuple(sl)] = 1; add("border_touch", m)
    m = z(); m[0:20, 0:20] = 1; add("corner_touch", m)
    m = z(); m[364:, 364:] = 1; add("corner_touch", m)
    m = z(); m[:, 100:103] = 1; add("full_height_strip", m)
    m = z(); m[100, 50:300] = 1; add("thin_line_h", m)
    m = z(); m[50:300, 100] = 1; add("thin_line_v", m)
    m = z(); np.fill_diagonal(m[10:110, 10:110], 1); add("thin_diag", m)
    m = z(); m[10:20, 10:20] = 1; m[50:60, 50:60] = 1; add("tie_equal_squares", m)
    m = z(); m[50:60, 50:60] = 1; m[10:20, 10:20] = 1; m[10:20, 200:210] = 1; add("tie_three_squares", m)
    m = z(); m[5, 5] = 1; m[9, 9] = 1; m[5, 9] = 1; add("tie_zero_area_pixels", m)
    m = z(); m[5, 5:9] = 1; m[20, 20:24] = 1; add("tie_zero_area_lines", m)
    m = z(); cv2.circle(m, (190, 190), 40, 1, -1); cv2.circle(m, (190, 190), 20, 0, -1); add("ring_hole", m)
    m = z(); cv2.circle(m, (190, 190), 40, 1, -1); m[150:230, 189:192] = 0; add("split_disc", m)
    # thin spur at top-left so the topmost-leftmost vertex repeats
    m = z(); m[100:140, 100:140] = 1; m[90:100, 100] = 1; add("top_spur", m)
    m = z(); m[100:140, 100:140] = 1; m[100, 90:100] = 1; add("left_spur", m)
    m = z(); m[100:140, 100:140] = 1; m[60:100, 99] = 1; m[60, 99:120] = 1; add("hook_spur", m)
    m = (rng.random((H, W)) < 0.5).astype(np.uint8); add("checker_random_dense", m)
    m = z(); m[::2, ::2] = 1; add("lattice_isolated", m)
    for _ in range(120):  # random blob soups, sizes small to large
        m = z()
        for _ in range(rng.integers(1, 6)):
            cx, cy = rng.integers(-10, 394, 2); ax = rng.integers(1, 40, 2)
            cv2.ellipse(m, (int(cx), int(cy)), (int(ax[0]), int(ax[1])), float(rng.uniform(0, 180)), 0, 360, 1, -1)
        if rng.random() < 0.3:
            m &= (rng.random((H, W)) < 0.9).astype(np.uint8)  # speckle holes and fragments
        add("random_blobs", m)
    for _ in range(120):  # tiny random masks inside a small window
        m = z(); y, x = rng.integers(0, 380, 2)
        m[y:y+4, x:x+4] = (rng.random((4, 4)) < 0.5)
        add("tiny_random_4x4", m)
    return cases


_CASES = _build_cases()


@pytest.fixture(autouse=True)
def _single_opencv_thread():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(previous)


def _reference(block: np.ndarray, k: int):
    return sample_contours_fixed_k(
        [extract_largest_external_contour(mask) for mask in block],
        sample_count=k,
        min_points=2,
    )


def _assert_equal(expected, observed) -> None:
    assert np.array_equal(expected[0].view(np.uint32), observed[0].view(np.uint32))
    assert np.array_equal(expected[1], observed[1])
    assert np.array_equal(expected[2], observed[2])
    assert observed[0].dtype == np.float32 and observed[2].dtype == np.int32


@pytest.mark.parametrize("k", [128, 64, 32])
@pytest.mark.parametrize("name", sorted(_CASES))
def test_block_sampler_is_bitwise_equal_to_per_row_reference(name: str, k: int) -> None:
    block = np.stack(_CASES[name])
    _assert_equal(_reference(block, k), sample_largest_external_contours_block(block, k))


@pytest.mark.parametrize("dtype", ["u8_view", "bool", "float"])
def test_block_sampler_accepts_publisher_views_and_dtypes(dtype: str) -> None:
    blob = np.stack(_CASES["random_blobs"][:32])
    block4 = np.stack(
        [blob, np.roll(blob, 7, axis=0), blob * 255, np.roll(blob, 3, axis=2)], axis=1
    )
    for channel in range(4):
        view = block4[:, channel]
        expected = _reference(view, 64)
        source = {
            "u8_view": view,
            "bool": view.astype(bool),
            "float": view.astype(np.float32),
        }[dtype]
        _assert_equal(expected, sample_largest_external_contours_block(source, 64))
