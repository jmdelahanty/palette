"""Bitwise equality of the fast QC kernel with its reference definition.

compute_subject_mask_quality_block (production) must return exactly the
payload of compute_subject_mask_quality_block_reference for every
C-contiguous block.  Float payloads are compared as raw bits, so NaN payloads
and signed zeros must match too.  The cases are real-shaped 384x384 masks:
nominal anatomy, every ROI edge and corner, tiny masks, 4- versus 8-connected
holes, equal-area contour ties, dense noise, odd shapes and channel
availability.  Depends on OpenCV contour tracing; a library change that
breaks equality fails here.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.shared.zarr.subject_mask_quality_producer import (
    compute_subject_mask_quality_block,
    compute_subject_mask_quality_block_reference,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry

COMPONENTS = SubjectMaskComponentRegistry(
    ("subject_body", "eye_left", "eye_right", "swim_bladder")
)
ALL = np.ones(4, dtype=bool)


def disk(h, w, cy, cx, r):
    yy, xx = np.ogrid[:h, :w]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.uint8)


def synthetic_cases(rng):
    H = W = 384
    cases = {}

    def stack(*chs):
        m = np.zeros((1, 4, H, W), np.uint8)
        for i, c in enumerate(chs):
            if c is not None:
                m[0, i] = c
        return m

    z = np.zeros((H, W), np.uint8)
    cases["all_empty"] = stack(None, None, None, None)
    body = disk(H, W, 190, 190, 40)
    eye_l = disk(H, W, 170, 175, 6)
    eye_r = disk(H, W, 170, 205, 6)
    bl = disk(H, W, 205, 190, 8)
    cases["nominal"] = stack(body, eye_l, eye_r, bl)
    cases["eyes_overlap_outside"] = stack(body, disk(H, W, 150, 150, 10), disk(H, W, 155, 160, 10), bl)
    cases["body_empty_organs_present"] = stack(None, eye_l, eye_r, bl)
    # border touching, every edge and corner
    for name, (cy, cx) in {
        "top": (0, 190), "bottom": (383, 190), "left": (190, 0), "right": (190, 383),
        "tl": (0, 0), "br": (383, 383), "tr": (0, 383), "bl": (383, 0),
    }.items():
        cases[f"border_{name}"] = stack(disk(H, W, cy, cx, 30), disk(H, W, cy, cx, 5), None, disk(H, W, cy, cx, 8))
    full = np.ones((H, W), np.uint8)
    cases["full_roi"] = stack(full, full, z, full)
    one = z.copy(); one[100, 100] = 1
    two = z.copy(); two[100, 100:102] = 1
    diag = z.copy(); diag[100, 100] = 1; diag[101, 101] = 1
    line = z.copy(); line[50:60, 70] = 1
    cases["tiny"] = stack(one, two, diag, line)
    corner_px = z.copy(); corner_px[0, 0] = 1; corner_px[383, 383] = 1
    cases["corner_pixels"] = stack(corner_px, one, None, None)
    # holes: 4-connected vs 8-connected subtleties
    ring = disk(H, W, 190, 190, 30) - disk(H, W, 190, 190, 20)
    two_holes = disk(H, W, 190, 190, 40).copy(); two_holes[180:185, 180:185] = 0; two_holes[195:198, 195:199] = 0
    diag_holes = disk(H, W, 190, 190, 40).copy(); diag_holes[190, 190] = 0; diag_holes[191, 191] = 0  # 4-separate, 8-joined
    leak = disk(H, W, 190, 190, 40).copy(); leak[190, 190:240] = 0  # channel to outside: not a hole
    diag_leak = np.zeros((H, W), np.uint8); diag_leak[100:110, 100:110] = 1; diag_leak[103:106, 103:106] = 0
    diag_leak[102, 102] = 0  # hole diagonally adjacent to outside? no: inner; plus a diagonal gap to outside
    gap = np.zeros((H, W), np.uint8); gap[100:110, 100:110] = 1; gap[101:109, 101:109] = 0; gap[100, 100] = 0; gap[101, 101] = 0
    island = ring.copy(); island[188:192, 188:192] = 1  # island in hole -> 2 components, 1 hole
    cases["holes_a"] = stack(ring, two_holes, diag_holes, leak)
    cases["holes_b"] = stack(island, diag_leak, gap, ring)
    border_hole = np.zeros((H, W), np.uint8); border_hole[0:20, 0:20] = 1; border_hole[0:5, 5:10] = 0  # notch open to ROI edge
    border_hole2 = np.zeros((H, W), np.uint8); border_hole2[0:20, 0:20] = 1; border_hole2[2:5, 5:10] = 0  # true hole near edge
    cases["holes_border"] = stack(border_hole, border_hole2, None, None)
    # multiple components with equal areas (contour tie-break)
    eq = np.zeros((H, W), np.uint8); eq[10:20, 10:20] = 1; eq[50:60, 200:210] = 1; eq[300:310, 30:40] = 1
    eq2 = np.zeros((H, W), np.uint8); eq2[10:20, 10:20] = 1; eq2[40:45, 100:120] = 1  # equal area, different perimeters
    eq3 = np.zeros((H, W), np.uint8); eq3[40:45, 100:120] = 1; eq3[10:20, 10:20] = 1; eq3[200:210, 5:15] = 1
    cases["ties"] = stack(eq, eq2, eq3, eq.T.copy())
    for i in range(6):  # dense random noise, many components and holes
        d = [0.05, 0.2, 0.45, 0.6, 0.8, 0.95][i]
        cases[f"noise_{d}"] = (rng.random((1, 4, H, W)) < d).astype(np.uint8)
    blobs = np.zeros((1, 4, H, W), np.uint8)
    blobs[0, :, 150:250, 150:250] = (rng.random((4, 100, 100)) < 0.7)
    cases["noise_patch"] = blobs
    return cases


def odd_shape_cases(rng):
    out = {}
    for shape in [(3, 4, 30, 30), (2, 4, 1, 1), (2, 4, 2, 5), (2, 4, 5, 2), (2, 4, 17, 9), (0, 4, 384, 384)]:
        m = (rng.random(shape) < 0.4).astype(np.uint8)
        out[f"shape_{shape}"] = m
    base = (rng.random((3, 4, 64, 64)) < 0.3).astype(np.uint8)
    out["noncontig"] = base[:, :, ::2, ::2]
    out["fortran"] = np.asfortranarray(base)
    return out


def _bits(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    return array.view(np.uint32) if array.dtype == np.float32 else array


def _assert_bitwise_equal(reference, observed) -> None:
    expected, actual = reference.as_arrays(), observed.as_arrays()
    assert expected.keys() == actual.keys()
    for name in expected:
        assert expected[name].dtype == actual[name].dtype, name
        assert expected[name].shape == actual[name].shape, name
        assert np.array_equal(_bits(expected[name]), _bits(actual[name])), name


def _all_cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(20261219)
    out = {name: (m, ALL) for name, m in synthetic_cases(rng).items()}
    for name, m in odd_shape_cases(rng).items():
        if name != "fortran":
            out[name] = (m, ALL)
    nominal = synthetic_cases(rng)["nominal"]
    organs_only = synthetic_cases(rng)["body_empty_organs_present"]
    for avail in (
        [True, False, True, True],
        [False, True, True, True],
        [True, True, False, False],
        [False] * 4,
    ):
        out[f"avail_{avail}"] = (
            np.concatenate([nominal, organs_only]),
            np.array(avail, dtype=bool),
        )
    return out


_CASES = _all_cases()


@pytest.fixture(autouse=True)
def _single_opencv_thread():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(previous)


@pytest.mark.parametrize("name", sorted(_CASES))
def test_fast_quality_kernel_is_bitwise_equal_to_reference(name: str) -> None:
    masks, available = _CASES[name]
    reference = compute_subject_mask_quality_block_reference(
        masks, available_channels=available, components=COMPONENTS
    )
    observed = compute_subject_mask_quality_block(
        masks, available_channels=available, components=COMPONENTS
    )
    _assert_bitwise_equal(reference, observed)


def _refusal(function, *args, **kwargs) -> str:
    with pytest.raises(ValueError) as caught:
        function(*args, **kwargs)
    return str(caught.value)


@pytest.mark.parametrize(
    "case",
    ["non_binary", "wrong_dtype", "wrong_channels", "available_dtype"],
)
def test_fast_quality_kernel_refuses_exactly_like_reference(case: str) -> None:
    nominal = synthetic_cases(np.random.default_rng(1))["nominal"]
    masks, available = {
        "non_binary": (nominal.copy(), ALL),
        "wrong_dtype": (nominal.astype(np.int16), ALL),
        "wrong_channels": (np.zeros((2, 3, 8, 8), np.uint8), ALL),
        "available_dtype": (np.zeros((2, 4, 8, 8), np.uint8), np.ones(4, np.uint8)),
    }[case]
    if case == "non_binary":
        masks[0, 1, 5, 5] = 2
    kwargs = dict(available_channels=available, components=COMPONENTS)
    assert _refusal(compute_subject_mask_quality_block, masks, **kwargs) == _refusal(
        compute_subject_mask_quality_block_reference, masks, **kwargs
    )


def test_fortran_ordered_block_matches_reference() -> None:
    """The original full-ROI kernel (be0c16f1b) raised cv2.error on a
    Fortran-ordered block; both current kernels take a C-contiguous view and
    return the C-contiguous result.  Production passes C-contiguous blocks."""

    masks = np.asfortranarray(
        (np.random.default_rng(3).random((3, 4, 64, 64)) < 0.3).astype(np.uint8)
    )
    expected = compute_subject_mask_quality_block_reference(
        np.ascontiguousarray(masks), available_channels=ALL, components=COMPONENTS
    )
    for kernel in (
        compute_subject_mask_quality_block,
        compute_subject_mask_quality_block_reference,
    ):
        _assert_bitwise_equal(
            expected,
            kernel(masks, available_channels=ALL, components=COMPONENTS),
        )
