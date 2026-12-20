from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.shared.mask_geometry import (
    MASK_ELLIPSE_METHOD,
    MASK_ELLIPSE_MOMENTS_METHOD,
    measure_mask_ellipse,
    measure_mask_ellipse_moments,
)


def _filled_ellipse(angle: float, semi_axes=(9, 6), center=(100, 100)) -> np.ndarray:
    mask = np.zeros((384, 384), dtype=np.uint8)
    cv2.ellipse(mask, center, semi_axes, angle, 0, 360, 1, -1)
    return mask.astype(bool)


def _coverage(center_xy, semi_major, semi_minor, angle_deg, size=40, supersample=8) -> np.ndarray:
    """Fraction of each pixel area inside the ellipse, by supersampling."""
    theta = np.radians(angle_deg)
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    dx = xx[..., None, None] + offsets[:, None] - center_xy[0]
    dy = yy[..., None, None] + offsets[None, :] - center_xy[1]
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)
    return ((u / semi_major) ** 2 + (v / semi_minor) ** 2 <= 1.0).mean(axis=(2, 3))


def _angle_error(theta: float, truth: float) -> float:
    delta = abs(theta - truth) % 180.0
    return min(delta, 180.0 - delta)


def _both_fits(mask):
    return (measure_mask_ellipse(mask), measure_mask_ellipse_moments(mask))


def test_method_identifier() -> None:
    assert MASK_ELLIPSE_MOMENTS_METHOD == (
        "second_moments_all_mask_pixels_min_13_foreground_pixels_v1"
    )
    assert MASK_ELLIPSE_MOMENTS_METHOD != MASK_ELLIPSE_METHOD


@pytest.mark.parametrize("angle", [0, 30, 60, 90, 135])
def test_both_estimators_match_drawn_ellipse(angle: int) -> None:
    contour_fit, moments_fit = _both_fits(_filled_ellipse(angle))
    assert _angle_error(float(contour_fit[1][4]), float(moments_fit[1][4])) < 1.0
    assert np.abs(contour_fit[1][:2] - moments_fit[1][:2]).max() < 0.05
    for success, ellipse, _, _, reason in (contour_fit, moments_fit):
        assert success and reason is None
        # Rasterization shifts the mask orientation by up to 3 degrees at 30 and 60 degrees.
        assert _angle_error(float(ellipse[4]), angle) < 3.5
        assert abs(ellipse[2] - 18.0) < 1.8
        assert abs(ellipse[3] - 12.0) < 1.2
        assert 0.0 <= ellipse[4] < 180.0


def test_unit_weights_equal_none_exactly() -> None:
    mask = _filled_ellipse(30)
    default = measure_mask_ellipse_moments(mask)
    unit = measure_mask_ellipse_moments(mask, np.ones(mask.shape))
    assert np.array_equal(default[1], unit[1])
    assert np.array_equal(default[2], unit[2])


def test_rim_weights_keep_angle() -> None:
    mask = _filled_ellipse(30)
    padded = np.pad(mask, 1)
    all_neighbors = (
        padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    weights = np.where(all_neighbors, 0.9, 0.55)
    success, ellipse, _, _, _ = measure_mask_ellipse_moments(mask, weights)
    unweighted = measure_mask_ellipse_moments(mask)[1]
    assert success
    assert _angle_error(float(ellipse[4]), 30) < 3.5
    assert _angle_error(float(ellipse[4]), float(unweighted[4])) < 1.0


def test_disk_is_circular() -> None:
    mask = np.zeros((384, 384), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 6, 1, -1)
    success, ellipse, _, _, reason = measure_mask_ellipse_moments(mask)
    assert success and reason is None
    assert ellipse[3] / ellipse[2] > 0.95


def test_small_mask_fails_insufficient_support() -> None:
    mask = np.zeros((384, 384), dtype=bool)
    mask[10, 10:22] = True
    success, ellipse, centroid, contour, reason = measure_mask_ellipse_moments(mask)
    assert (success, reason) == (False, "ellipse_insufficient_foreground_support")
    assert np.all(np.isnan(ellipse)) and contour is None
    assert np.allclose(centroid, [15.5, 10.0])


def test_single_pixel_fails_insufficient_support() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[5, 7] = True
    assert measure_mask_ellipse_moments(mask)[4] == "ellipse_insufficient_foreground_support"


def test_empty_mask_fails() -> None:
    success, ellipse, centroid, contour, reason = measure_mask_ellipse_moments(
        np.zeros((20, 20), dtype=bool)
    )
    assert (success, reason, contour) == (False, "empty_mask", None)
    assert np.all(np.isnan(ellipse)) and np.all(np.isnan(centroid))


def test_zero_weights_fail() -> None:
    mask = _filled_ellipse(30)
    success, ellipse, _, _, reason = measure_mask_ellipse_moments(mask, np.zeros(mask.shape))
    assert (success, reason) == (False, "weights_zero")
    assert np.all(np.isnan(ellipse))


def test_collinear_pixels_fail_invalid_params() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[20, 5:25] = True
    assert measure_mask_ellipse_moments(mask)[4] == "ellipse_invalid_params"


def test_bad_weight_shape_raises() -> None:
    with pytest.raises(ValueError, match="shape"):
        measure_mask_ellipse_moments(_filled_ellipse(0), np.ones((10, 10)))


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_bad_weight_values_on_mask_raise(bad: float) -> None:
    mask = _filled_ellipse(0)
    weights = np.ones(mask.shape)
    weights[100, 100] = bad
    with pytest.raises(ValueError, match="finite and nonnegative"):
        measure_mask_ellipse_moments(mask, weights)


def test_bad_weight_values_off_mask_are_ignored() -> None:
    mask = _filled_ellipse(0)
    weights = np.ones(mask.shape)
    weights[0, 0] = np.nan
    assert measure_mask_ellipse_moments(mask, weights)[0]


def test_weights_outside_mask_do_not_change_fit() -> None:
    mask = _filled_ellipse(60)
    weights = np.where(mask, 0.8, 5.0)
    assert np.array_equal(
        measure_mask_ellipse_moments(mask, weights)[1],
        measure_mask_ellipse_moments(mask, np.full(mask.shape, 0.8))[1],
    )


def test_orientation_error_on_sub_pixel_shifted_ellipses() -> None:
    rng = np.random.default_rng(0)
    errors = {"contour_binary": [], "moments_binary": [], "moments_soft": []}
    for _ in range(300):
        angle = rng.uniform(0.0, 180.0)
        center = 20.0 + rng.uniform(-0.5, 0.5, size=2)
        coverage = _coverage(center, 9.0, 5.75, angle)
        binary = coverage >= 0.5
        errors["contour_binary"].append(_angle_error(measure_mask_ellipse(binary)[1][4], angle))
        errors["moments_binary"].append(
            _angle_error(measure_mask_ellipse_moments(binary)[1][4], angle)
        )
        errors["moments_soft"].append(
            _angle_error(measure_mask_ellipse_moments(coverage > 0, coverage)[1][4], angle)
        )
    assert np.median(errors["contour_binary"]) < 1.0
    assert np.median(errors["moments_binary"]) < 0.85
    assert np.percentile(errors["moments_binary"], 99) < 3.5
    assert np.median(errors["moments_soft"]) < np.median(errors["moments_binary"])
    assert np.median(errors["moments_soft"]) < 0.1
    assert np.percentile(errors["moments_soft"], 99) < 0.3


@pytest.mark.parametrize("bad", [True, 0, -3, 13.0, "13"])
def test_invalid_min_foreground_pixels_raises_like_contour_fit(bad) -> None:
    mask = _filled_ellipse(0)
    with pytest.raises(ValueError, match="min_foreground_pixels") as moments_error:
        measure_mask_ellipse_moments(mask, min_foreground_pixels=bad)
    with pytest.raises(ValueError, match="min_foreground_pixels") as contour_error:
        measure_mask_ellipse(mask, min_foreground_pixels=bad)
    assert str(moments_error.value) == str(contour_error.value)


def test_min_foreground_pixels_threshold_is_respected() -> None:
    mask = _filled_ellipse(0)
    count = int(mask.sum())
    assert measure_mask_ellipse_moments(mask, min_foreground_pixels=count)[0]
    assert (
        measure_mask_ellipse_moments(mask, min_foreground_pixels=count + 1)[4]
        == "ellipse_insufficient_foreground_support"
    )


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_invalid_min_axis_length_raises(bad: float) -> None:
    with pytest.raises(ValueError, match="min_axis_length_px"):
        measure_mask_ellipse_moments(_filled_ellipse(0), min_axis_length_px=bad)


def test_thin_13_pixel_mask_fails_both_estimators_with_same_reason() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[20, 5:18] = True
    assert int(mask.sum()) == 13
    assert measure_mask_ellipse(mask)[4] == "ellipse_invalid_params"
    assert measure_mask_ellipse_moments(mask)[4] == "ellipse_invalid_params"


def test_weighted_minor_axis_below_one_pixel_fails() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[20, 5:18] = True
    mask[21, 10] = True
    weights = np.ones(mask.shape)
    weights[21, 10] = 0.1
    assert measure_mask_ellipse_moments(mask)[0]
    success, _, _, _, reason = measure_mask_ellipse_moments(mask, weights)
    assert (success, reason) == (False, "ellipse_invalid_params")


def test_min_axis_length_above_axes_fails_both_estimators_with_same_reason() -> None:
    mask = _filled_ellipse(30)
    assert measure_mask_ellipse(mask, min_axis_length_px=13.0)[4] == "ellipse_invalid_params"
    assert measure_mask_ellipse_moments(mask, min_axis_length_px=13.0)[4] == "ellipse_invalid_params"
    assert measure_mask_ellipse_moments(mask, min_axis_length_px=0.0)[0]


def test_bad_min_axis_length_raises_before_mask_is_read() -> None:
    with pytest.raises(ValueError, match="min_axis_length_px"):
        measure_mask_ellipse_moments(np.zeros((20, 20), dtype=bool), min_axis_length_px=-1.0)


def test_two_component_mask_uses_every_pixel() -> None:
    mask = np.zeros((60, 60), dtype=bool)
    mask[10:16, 10:20] = True
    mask[10:16, 40:44] = True
    contour_fit = measure_mask_ellipse(mask)
    moments_fit = measure_mask_ellipse_moments(mask)
    assert moments_fit[0]
    ys, xs = np.nonzero(mask)
    assert np.allclose(moments_fit[1][:2], [xs.mean(), ys.mean()], atol=1e-4)
    assert abs(contour_fit[1][0] - 14.5) < 0.1
    assert moments_fit[1][0] - contour_fit[1][0] > 5.0


def test_holed_mask_counts_foreground_pixels_only() -> None:
    solid = np.zeros((60, 60), dtype=bool)
    solid[10:30, 10:30] = True
    holed = solid.copy()
    holed[15:25, 15:25] = False
    solid_fit = measure_mask_ellipse_moments(solid)[1]
    holed_fit = measure_mask_ellipse_moments(holed)[1]
    ys, xs = np.nonzero(holed)
    assert np.allclose(holed_fit[:2], [xs.mean(), ys.mean()], atol=1e-4)
    assert holed_fit[2] > solid_fit[2] * 1.1
    contour_fit = measure_mask_ellipse(holed)[1]
    assert contour_fit[2] == pytest.approx(solid_fit[2], rel=0.1)
