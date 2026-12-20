from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.analysis.eye_angle_validity import (
    GEOMETRIC_V1,
    LEGACY,
    REASON_HEADING_FALLBACK_REJECTED,
    REASON_LEFT_AREA_OUT_OF_RANGE,
    REASON_LEFT_KEYPOINT_OFF_EYE,
    REASON_RIGHT_AREA_OUT_OF_RANGE,
    REASON_RIGHT_KEYPOINT_OFF_EYE,
    EyeValidityPolicy,
    eye_validity_flags,
    keypoint_to_mask_distance_px,
    reference_area_px,
)

SMALL_WINDOW_POLICY = EyeValidityPolicy(
    area_ratio_low=0.70,
    area_ratio_high=1.40,
    reference_window_rows=9,
    reference_min_samples=5,
    keypoint_off_eye_px=4.0,
    invalidate_on_heading_fallback=True,
)


def _area_series() -> np.ndarray:
    area = np.full(21, 160.0)
    area[10] = 100.0
    area[11] = 240.0
    return area


def _flags(left_area, left_ref, left_dist=None, fallback=None, policy=SMALL_WINDOW_POLICY, left_present=None):
    n = len(left_area)
    zeros = np.zeros(n)
    present = np.ones(n, dtype=bool)
    return eye_validity_flags(
        left_area,
        np.full(n, 160.0),
        left_ref,
        np.full(n, 160.0),
        zeros if left_dist is None else left_dist,
        zeros,
        present if left_present is None else left_present,
        present,
        np.zeros(n, dtype=bool) if fallback is None else fallback,
        policy,
    )


def _right_flags(right_area, right_ref, right_dist, policy=SMALL_WINDOW_POLICY, right_present=None):
    n = len(right_area)
    ones = np.full(n, 160.0)
    present = np.ones(n, dtype=bool)
    return eye_validity_flags(
        ones, right_area, ones, right_ref, np.zeros(n), right_dist, present,
        present if right_present is None else right_present, np.zeros(n, dtype=bool), policy,
    )


def test_preset_values() -> None:
    assert (GEOMETRIC_V1.area_ratio_low, GEOMETRIC_V1.area_ratio_high) == (0.80, 1.40)
    assert (GEOMETRIC_V1.reference_window_rows, GEOMETRIC_V1.reference_min_samples) == (9001, 1001)
    assert GEOMETRIC_V1.keypoint_off_eye_px is None
    assert GEOMETRIC_V1.invalidate_on_heading_fallback is False
    assert LEGACY.area_ratio_low is None and LEGACY.keypoint_off_eye_px is None


def test_reason_bit_values() -> None:
    bits = (
        REASON_LEFT_AREA_OUT_OF_RANGE,
        REASON_RIGHT_AREA_OUT_OF_RANGE,
        REASON_LEFT_KEYPOINT_OFF_EYE,
        REASON_RIGHT_KEYPOINT_OFF_EYE,
        REASON_HEADING_FALLBACK_REJECTED,
    )
    assert [int(b) for b in bits] == [64, 128, 256, 512, 1024]


def test_area_outside_band_flags_the_row() -> None:
    area = _area_series()
    ref = reference_area_px(area, np.ones(21, dtype=bool), 9, 5)
    assert np.all(ref[4:17] == 160.0)
    usable_left, usable_right, codes = _flags(area, ref)
    assert np.flatnonzero(~usable_left).tolist() == [10, 11]
    assert usable_right.all()
    assert np.flatnonzero(codes).tolist() == [10, 11]
    assert np.all(codes[[10, 11]] == REASON_LEFT_AREA_OUT_OF_RANGE)
    assert codes.dtype == np.uint16


def test_right_eye_uses_its_own_bit() -> None:
    area = _area_series()
    ref = reference_area_px(area, np.ones(21, dtype=bool), 9, 5)
    usable_left, usable_right, codes = eye_validity_flags(
        np.full(21, 160.0), area, np.full(21, 160.0), ref, np.zeros(21), np.zeros(21),
        np.ones(21, dtype=bool), np.ones(21, dtype=bool), np.zeros(21, dtype=bool), SMALL_WINDOW_POLICY,
    )
    assert usable_left.all()
    assert np.flatnonzero(~usable_right).tolist() == [10, 11]
    assert np.all(codes[[10, 11]] == REASON_RIGHT_AREA_OUT_OF_RANGE)


def test_sparse_window_skips_area_test() -> None:
    area = _area_series()
    present = np.ones(21, dtype=bool)
    present[6:15] = False
    ref = reference_area_px(area, present, 9, 5)
    assert np.isnan(ref[10])
    usable_left, _, codes = _flags(area, ref)
    assert usable_left.all()
    assert not codes.any()


def test_reference_ignores_nan_areas_and_absent_rows() -> None:
    area = np.full(21, 160.0)
    area[3] = np.nan
    present = np.ones(21, dtype=bool)
    present[5] = False
    area[5] = 1e6
    ref = reference_area_px(area, present, 9, 5)
    assert np.all(ref[4:17] == 160.0)


def _ellipse_mask() -> np.ndarray:
    mask = np.zeros((384, 384), dtype=np.uint8)
    cv2.ellipse(mask, (180, 170), (9, 6), 0, 0, 360, 1, -1)
    return mask


@pytest.mark.parametrize(
    ("x", "expected", "flagged"),
    [(180.0, 0.0, False), (192.0, 3.0, False), (196.0, 7.0, True)],
)
def test_keypoint_distance_to_ellipse_mask(x: float, expected: float, flagged: bool) -> None:
    distance = keypoint_to_mask_distance_px(_ellipse_mask(), np.array([x, 170.0]))
    assert distance == pytest.approx(expected, abs=0.5)
    _, _, codes = _flags(np.array([160.0]), np.array([160.0]), left_dist=np.array([distance]))
    assert bool(codes[0] & REASON_LEFT_KEYPOINT_OFF_EYE) is flagged
    assert (distance == 0.0) is (x == 180.0)


def test_distance_is_nan_for_empty_mask_or_nonfinite_point() -> None:
    assert np.isnan(keypoint_to_mask_distance_px(np.zeros((8, 8), dtype=np.uint8), np.array([3.0, 3.0])))
    assert np.isnan(keypoint_to_mask_distance_px(_ellipse_mask(), np.array([np.nan, 170.0])))


def test_distance_handles_point_outside_the_image() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, 0] = True
    assert keypoint_to_mask_distance_px(mask, np.array([-3.0, 5.0])) == pytest.approx(3.0)


def test_heading_fallback_rejection() -> None:
    fallback = np.array([False, True])
    area = np.full(2, 160.0)
    usable_left, usable_right, codes = _flags(area, area, fallback=fallback)
    assert usable_left.tolist() == [True, False]
    assert usable_right.tolist() == [True, False]
    assert codes.tolist() == [0, int(REASON_HEADING_FALLBACK_REJECTED)]
    usable_left, usable_right, codes = _flags(
        area, area, fallback=fallback, policy=EyeValidityPolicy(
            area_ratio_low=0.7, area_ratio_high=1.4, keypoint_off_eye_px=4.0,
            invalidate_on_heading_fallback=False,
        ),
    )
    assert usable_left.all() and usable_right.all() and not codes.any()


def test_legacy_policy_passes_everything() -> None:
    area = _area_series()
    n = area.size
    usable_left, usable_right, codes = eye_validity_flags(
        area, area, np.full(n, 1.0), np.full(n, 1.0), np.full(n, 99.0), np.full(n, 99.0),
        np.ones(n, dtype=bool), np.ones(n, dtype=bool), np.ones(n, dtype=bool), LEGACY,
    )
    assert usable_left.all() and usable_right.all() and not codes.any()


def test_present_eye_with_nan_area_or_distance_is_flagged() -> None:
    nan = np.full(3, np.nan)
    ref = np.full(3, 160.0)
    usable_left, usable_right, codes = eye_validity_flags(
        nan, nan, ref, ref, nan, nan, np.ones(3, dtype=bool), np.ones(3, dtype=bool),
        np.zeros(3, dtype=bool), SMALL_WINDOW_POLICY,
    )
    assert not usable_left.any() and not usable_right.any()
    expected = (
        REASON_LEFT_AREA_OUT_OF_RANGE | REASON_RIGHT_AREA_OUT_OF_RANGE
        | REASON_LEFT_KEYPOINT_OFF_EYE | REASON_RIGHT_KEYPOINT_OFF_EYE
    )
    assert np.all(codes == expected)


def test_absent_eye_is_not_flagged() -> None:
    nan = np.full(3, np.nan)
    absent = np.zeros(3, dtype=bool)
    usable_left, usable_right, codes = eye_validity_flags(
        nan, nan, nan, nan, nan, nan, absent, absent, absent, GEOMETRIC_V1,
    )
    assert usable_left.all() and usable_right.all() and not codes.any()


def test_nan_reference_skips_the_area_test() -> None:
    usable_left, _, codes = _flags(np.array([np.nan, 10.0]), np.full(2, np.nan))
    assert usable_left.all() and not codes.any()


@pytest.mark.parametrize("reference", [0.0, -160.0])
def test_nonpositive_reference_skips_the_area_test(reference: float) -> None:
    area = np.array([100.0, 160.0, 240.0])
    usable_left, _, codes = _flags(area, np.full(3, reference))
    assert usable_left.all() and not codes.any()


def test_area_ratio_bounds_are_inclusive() -> None:
    area = np.array([112.0, 224.0, 111.9, 224.1])
    usable_left, _, codes = _flags(area, np.full(4, 160.0))
    assert usable_left.tolist() == [True, True, False, False]
    assert codes.tolist() == [0, 0, int(REASON_LEFT_AREA_OUT_OF_RANGE), int(REASON_LEFT_AREA_OUT_OF_RANGE)]


def test_keypoint_distance_bound_is_inclusive() -> None:
    usable_left, _, codes = _flags(np.full(2, 160.0), np.full(2, 160.0), left_dist=np.array([4.0, 4.01]))
    assert usable_left.tolist() == [True, False]
    assert codes.tolist() == [0, int(REASON_LEFT_KEYPOINT_OFF_EYE)]


def test_right_keypoint_distance_uses_right_flag_and_bit() -> None:
    ref = np.full(3, 160.0)
    usable_left, usable_right, codes = _right_flags(ref, ref, np.array([0.0, 4.0, 4.5]))
    assert usable_left.all()
    assert usable_right.tolist() == [True, True, False]
    assert codes.tolist() == [0, 0, int(REASON_RIGHT_KEYPOINT_OFF_EYE)]


def test_right_area_bounds_are_inclusive() -> None:
    ref = np.full(4, 160.0)
    _, usable_right, codes = _right_flags(np.array([112.0, 224.0, 111.9, 224.1]), ref, np.zeros(4))
    assert usable_right.tolist() == [True, True, False, False]
    assert codes.tolist() == [0, 0, int(REASON_RIGHT_AREA_OUT_OF_RANGE), int(REASON_RIGHT_AREA_OUT_OF_RANGE)]


def test_persistent_truncation_becomes_the_reference() -> None:
    window = 9
    area = np.full(60, 160.0)
    area[20:] = 80.0
    ref = reference_area_px(area, np.ones(60, dtype=bool), window, 5)
    assert ref[30] == 80.0
    assert ref[18] == 160.0
    usable_left, _, _ = _flags(area, ref)
    assert usable_left[30:50].all()

    brief = area.copy()
    brief[20:24] = 80.0
    brief[24:] = 160.0
    ref_brief = reference_area_px(brief, np.ones(60, dtype=bool), window, 5)
    usable_brief, _, _ = _flags(brief, ref_brief)
    assert not usable_brief[20:24].any()


def test_empty_input_returns_empty_arrays() -> None:
    empty = np.zeros(0)
    usable_left, usable_right, codes = eye_validity_flags(
        empty, empty, empty, empty, empty, empty, *(np.zeros(0, dtype=bool),) * 3, GEOMETRIC_V1,
    )
    assert usable_left.shape == usable_right.shape == codes.shape == (0,)


def test_malformed_shapes_raise() -> None:
    three, two = np.zeros(3), np.zeros(2)
    with pytest.raises(ValueError, match="right_area has shape"):
        eye_validity_flags(three, two, three, three, three, three, *(np.zeros(3, dtype=bool),) * 3, GEOMETRIC_V1)
    with pytest.raises(ValueError, match="right_present has shape"):
        eye_validity_flags(
            three, three, three, three, three, three, np.zeros(3, dtype=bool), np.zeros(2, dtype=bool),
            np.zeros(3, dtype=bool), GEOMETRIC_V1,
        )
    with pytest.raises(ValueError, match="must be 1D"):
        eye_validity_flags(
            np.zeros((3, 1)), np.zeros((3, 1)), np.zeros((3, 1)), np.zeros((3, 1)),
            np.zeros((3, 1)), np.zeros((3, 1)), *(np.zeros((3, 1), dtype=bool),) * 3, GEOMETRIC_V1,
        )
    with pytest.raises(ValueError, match="equal in shape"):
        reference_area_px(three, np.ones(2, dtype=bool), 3, 1)
    with pytest.raises(ValueError, match="positive odd"):
        reference_area_px(three, np.ones(3, dtype=bool), 4, 1)
    with pytest.raises(ValueError, match="Expected a 2D mask"):
        keypoint_to_mask_distance_px(np.zeros(5), np.zeros(2))
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        keypoint_to_mask_distance_px(np.zeros((5, 5)), np.zeros(3))


def test_preset_does_not_gate_on_keypoint_distance() -> None:
    far = np.full(2, 99.0)
    ref = np.full(2, 160.0)
    present = np.ones(2, dtype=bool)
    usable_left, usable_right, codes = eye_validity_flags(
        ref, ref, ref, ref, far, far, present, present, np.zeros(2, dtype=bool), GEOMETRIC_V1,
    )
    assert usable_left.all() and usable_right.all() and not codes.any()


def test_absent_eye_on_fallback_row_is_not_flagged() -> None:
    area = np.full(2, 160.0)
    present = np.array([True, False])
    usable_left, usable_right, codes = eye_validity_flags(
        area, area, area, area, np.zeros(2), np.zeros(2), present, present,
        np.array([True, True]), SMALL_WINDOW_POLICY,
    )
    assert usable_left.tolist() == [False, True]
    assert usable_right.tolist() == [False, True]
    assert codes.tolist() == [int(REASON_HEADING_FALLBACK_REJECTED), 0]
