"""Edge-ruler variants of the mask-geometry kernels (pixel-ruler plan step 1).

Truth is analytic on the pixel-edge ruler (pixel row r, column c spans
[c, c+1) x [r, r+1), centre (c+0.5, r+0.5)).  Each variant must equal its
raster-index original with exactly 0.5 px added to every point and nothing
else changed, and the originals must keep their raster-index values.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.shared.mask_geometry import (
    RASTER_INDEX_TO_PIXEL_EDGE_OFFSET_PX,
    STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
    STORED_POINT_CONVENTION_RASTER_INDEX,
    batch_mask_spatial_metrics,
    batch_mask_spatial_metrics_edge,
    extract_mask_contour,
    extract_mask_contour_edge,
    mask_pixel_centroid,
    mask_pixel_centroid_edge,
    measure_mask_ellipse,
    measure_mask_ellipse_darkness_weighted,
    measure_mask_ellipse_darkness_weighted_edge,
    measure_mask_ellipse_edge,
    measure_mask_ellipse_moments,
    measure_mask_ellipse_moments_edge,
    raster_index_points_to_pixel_edge,
)


def _rectangle() -> np.ndarray:
    """Rows 3-4, columns 5-8: edge centre (7.0, 4.0), half-open box [5, 3, 9, 5]."""

    mask = np.zeros((12, 14), dtype=np.uint8)
    mask[3:5, 5:9] = 1
    return mask


def _ellipse_mask(center=(28, 15), axes=(9, 5), angle=30) -> np.ndarray:
    mask = np.zeros((40, 60), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 1, -1)
    return mask


def test_vocabulary_matches_the_successor_tail_recipes() -> None:
    assert STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE == "continuous_pixel_edge"
    assert STORED_POINT_CONVENTION_RASTER_INDEX == "raster_index"
    assert RASTER_INDEX_TO_PIXEL_EDGE_OFFSET_PX == 0.5


def test_centroid_edge_is_analytic_and_original_is_unchanged() -> None:
    mask = _rectangle()
    np.testing.assert_array_equal(mask_pixel_centroid_edge(mask), np.float32([7.0, 4.0]))
    np.testing.assert_array_equal(mask_pixel_centroid(mask), np.float32([6.5, 3.5]))
    assert mask_pixel_centroid_edge(mask).dtype == np.float32
    assert np.all(np.isnan(mask_pixel_centroid_edge(np.zeros((4, 4), dtype=np.uint8))))


def test_batch_metrics_edge_changes_only_present_centroids() -> None:
    masks = np.zeros((2, 3, 12, 14), dtype=np.uint8)
    masks[0, 0] = _rectangle()
    masks[1, 2, 7, 2] = 1
    raster = batch_mask_spatial_metrics(masks)
    edge = batch_mask_spatial_metrics_edge(masks)

    assert set(edge) == set(raster)
    for key in raster:
        if key != "centroid_xy":
            np.testing.assert_array_equal(edge[key], raster[key])
            assert edge[key].dtype == raster[key].dtype
    np.testing.assert_array_equal(edge["centroid_xy"][0, 0], np.float32([7.0, 4.0]))
    np.testing.assert_array_equal(edge["centroid_xy"][1, 2], np.float32([2.5, 7.5]))
    np.testing.assert_array_equal(edge["bbox_xyxy"][0, 0], np.float32([5.0, 3.0, 9.0, 5.0]))
    absent = ~raster["mask_present"]
    np.testing.assert_array_equal(edge["centroid_xy"][absent], raster["centroid_xy"][absent])
    assert edge["centroid_xy"].dtype == np.float32


def test_contour_edge_shifts_points_only() -> None:
    mask = _ellipse_mask()
    raster = extract_mask_contour(mask, 5)
    edge = extract_mask_contour_edge(mask, 5)
    assert raster is not None and edge is not None
    np.testing.assert_array_equal(edge, raster + np.float32(0.5))
    assert extract_mask_contour_edge(np.zeros((5, 5), dtype=np.uint8), 5) is None


@pytest.mark.parametrize("measure, measure_edge", [
    (measure_mask_ellipse, measure_mask_ellipse_edge),
    (measure_mask_ellipse_moments, measure_mask_ellipse_moments_edge),
])
def test_ellipse_edge_shifts_centre_only(measure, measure_edge) -> None:
    mask = _ellipse_mask()
    ok, ellipse, centroid, contour, reason = measure(mask)
    ok_e, ellipse_e, centroid_e, contour_e, reason_e = measure_edge(mask)

    assert (ok_e, reason_e) == (ok, reason) == (True, None)
    np.testing.assert_array_equal(ellipse_e[2:], ellipse[2:])
    np.testing.assert_array_equal(ellipse_e[:2], raster_index_points_to_pixel_edge(ellipse[:2]))
    np.testing.assert_array_equal(centroid_e, raster_index_points_to_pixel_edge(centroid))
    if contour is None:
        assert contour_e is None
    else:
        np.testing.assert_array_equal(contour_e, raster_index_points_to_pixel_edge(contour))
    # A mask symmetric about pixel (28, 15), whose edge centre is (28.5, 15.5).
    rows, cols = np.indices((40, 60))
    symmetric = (((cols - 28) / 9.0) ** 2 + ((rows - 15) / 5.0) ** 2 <= 1.0).astype(np.uint8)
    np.testing.assert_allclose(measure_edge(symmetric)[1][:2], [28.5, 15.5], atol=1e-3)
    np.testing.assert_allclose(measure(symmetric)[1][:2], [28.0, 15.0], atol=1e-3)


def test_moments_edge_centre_is_analytic_on_a_rectangle() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[3:7, 5:13] = 1  # 32 pixels; edge centre (9.0, 5.0)
    ok, ellipse, centroid, _contour, _reason = measure_mask_ellipse_moments_edge(mask)
    assert ok
    np.testing.assert_array_equal(ellipse[:2], np.float32([9.0, 5.0]))
    np.testing.assert_array_equal(centroid, np.float32([9.0, 5.0]))


@pytest.mark.parametrize("measure_edge, reason", [
    (measure_mask_ellipse_edge, "empty_mask"),
    (measure_mask_ellipse_moments_edge, "empty_mask"),
])
def test_empty_mask_stays_nan(measure_edge, reason) -> None:
    ok, ellipse, centroid, contour, got_reason = measure_edge(np.zeros((6, 6), dtype=np.uint8))
    assert (ok, got_reason, contour) == (False, reason, None)
    assert np.all(np.isnan(ellipse)) and np.all(np.isnan(centroid))


def test_insufficient_support_centroid_is_shifted() -> None:
    mask = _rectangle()  # 8 pixels, below the 13-pixel minimum
    for measure, measure_edge in (
        (measure_mask_ellipse, measure_mask_ellipse_edge),
        (measure_mask_ellipse_moments, measure_mask_ellipse_moments_edge),
    ):
        raster = measure(mask)
        edge = measure_edge(mask)
        assert edge[0] is False and edge[4] == raster[4] == "ellipse_insufficient_foreground_support"
        assert np.all(np.isnan(edge[1]))
        np.testing.assert_array_equal(edge[2], np.float32([7.0, 4.0]))


def test_darkness_weighted_edge_shifts_centre_and_keeps_qc() -> None:
    mask = _ellipse_mask().astype(bool)
    image = np.full(mask.shape, 200, dtype=np.uint8)
    image[mask] = 40
    raster = measure_mask_ellipse_darkness_weighted(image, mask)
    edge = measure_mask_ellipse_darkness_weighted_edge(image, mask)

    assert raster.success and edge.success
    assert edge.failure_reason is None
    for name in ("reference_level", "weight_sum", "positive_weight_pixel_count", "reference_pixel_count"):
        assert getattr(edge, name) == getattr(raster, name)
    np.testing.assert_array_equal(edge.ellipse[2:], raster.ellipse[2:])
    np.testing.assert_array_equal(edge.ellipse[:2], raster_index_points_to_pixel_edge(raster.ellipse[:2]))
    np.testing.assert_array_equal(edge.centroid, raster_index_points_to_pixel_edge(raster.centroid))

    failed = measure_mask_ellipse_darkness_weighted_edge(None, mask)
    assert failed.failure_reason == "pixels_unavailable"
    assert np.all(np.isnan(failed.ellipse)) and np.all(np.isnan(failed.centroid))


def test_shift_rounds_once_from_float64() -> None:
    points = np.float32([[0.0, 1.25], [np.nan, 4095.75]])
    shifted = raster_index_points_to_pixel_edge(points)
    assert shifted.dtype == np.float32
    np.testing.assert_array_equal(shifted[0], np.float32([0.5, 1.75]))
    assert np.isnan(shifted[1, 0]) and shifted[1, 1] == np.float32(4096.25)
