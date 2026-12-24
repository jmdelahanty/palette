"""Darkness-weighted eye geometry (recipe C): pure-calculation tests.

All inputs are synthetic and in memory.  The bounds asserted here are the ones
measured on these fixed seeds with a margin, not the design report's proposals.
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID,
    DARKNESS_WEIGHTED_FAILURE_REASONS,
    INSUFFICIENT_WEIGHTED_SUPPORT_REASON,
    MASK_TOUCHES_OUT_OF_FRAME_PADDING_REASON,
    PIXELS_UNAVAILABLE_REASON,
    REFERENCE_REGION_INSUFFICIENT_REASON,
    REGISTERED_EYE_GEOMETRY_RECIPES,
    STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
    STORED_POINT_CONVENTION_KEY,
    STORED_POINT_CONVENTION_RASTER_INDEX,
    DarknessWeightedEyeGeometryRecipe,
    eye_geometry_recipe_kernel,
    eye_geometry_recipe_stored_point_convention,
    measure_mask_ellipse,
    measure_mask_ellipse_darkness_weighted,
    measure_mask_ellipse_darkness_weighted_edge,
    measure_mask_ellipse_moments,
    opencv_uint8_gaussian_kernel_size,
    raster_index_points_to_pixel_edge,
    registered_eye_geometry_recipe,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

RECIPE_V1_SHA256 = "925523db534f6e025ccd0701ef3989c9c7cf1a1d0835a03d6a4db5ae7f1f8a7f"


# ---------------------------------------------------------------- synthetic eyes


def _coverage(center_xy, semi_major, semi_minor, angle_deg, size=48, supersample=8) -> np.ndarray:
    """Fraction of each pixel's area inside the ellipse (pixel (r, c) centred at x=c, y=r)."""

    theta = np.radians(angle_deg)
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    dx = xx[..., None, None] + offsets[:, None] - center_xy[0]
    dy = yy[..., None, None] + offsets[None, :] - center_xy[1]
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)
    return ((u / semi_major) ** 2 + (v / semi_minor) ** 2 <= 1.0).mean(axis=(2, 3))


def _render(coverage, rng, field=170.0, dark=45.0, psf_sigma=0.7, noise=2.0) -> np.ndarray:
    image = field - (field - dark) * coverage
    image = cv2.GaussianBlur(image, (0, 0), psf_sigma)
    image = image + rng.normal(0.0, noise, image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _signed(estimate, truth):
    return (np.asarray(estimate, dtype=float) - truth + 90.0) % 180.0 - 90.0


def _three_thetas(image, mask):
    return (
        float(measure_mask_ellipse(mask)[1][4]),
        float(measure_mask_ellipse_moments(mask)[1][4]),
        float(measure_mask_ellipse_darkness_weighted(image, mask).ellipse[4]),
    )


def _random_eye(rng, size=48):
    angle = rng.uniform(0.0, 180.0)
    coverage = _coverage(size / 2 + rng.uniform(-0.5, 0.5, 2), 9.0, 5.75, angle, size=size)
    return angle, coverage, _render(coverage, rng), coverage >= 0.5


# ------------------------------------------------------------------ the record


def test_v1_record_values_and_digest_are_pinned() -> None:
    recipe = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
    record = recipe.record()
    assert record["recipe_id"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID == (
        "darkness_weighted_second_moments_in_refined_mask_v1"
    )
    assert record["blur"]["sigma_x_px"] == 1.0
    assert record["blur"]["resolved_kernel_size_px"] == 7
    assert record["blur"]["border_mode"] == "cv2.BORDER_DEFAULT_reflect_101"
    assert record["reference_level"]["percentile"] == 85.0
    assert record["reference_level"]["interpolation"] == "linear"
    assert record["reference_level"]["growth"]["element_size_px"] == [5, 5]
    assert record["reference_level"]["growth"]["iterations"] == 1
    assert record["reference_level"]["growth"]["element_rows"] == (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)).astype(int).tolist()
    )
    assert record["weight"]["weight_floor"] == 1e-6
    assert record["out_of_frame_padding"]["touch_distance_px"] == 3
    assert record["failure_reasons"] == list(DARKNESS_WEIGHTED_FAILURE_REASONS)
    assert set(record["uncalibrated_parameters"]) == {
        "blur_sigma_px",
        "reference_percentile",
        "reference_growth_element_size_px",
        "reference_growth_iterations",
        "weight_floor",
        "min_reference_pixels",
        "min_positive_weight_pixels",
    }
    assert recipe.digest == RECIPE_V1_SHA256
    assert registered_eye_geometry_recipe(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID) is recipe


def test_v1_record_names_the_raster_kernel_and_declares_no_point_convention() -> None:
    """The v1 record keeps its exact key set and its raster-index wording."""

    record = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.record()
    assert list(record) == [
        "schema_id",
        "schema_version",
        "recipe_id",
        "kernel",
        "pixel_input",
        "blur",
        "weighted_region",
        "reference_level",
        "weight",
        "moments",
        "out_of_frame_padding",
        "validity",
        "failure_policy",
        "failure_reasons",
        "uncalibrated_parameters",
    ]
    assert "stored_point_convention" not in record
    assert record["kernel"] == "fisheye.shared.mask_geometry.measure_mask_ellipse_moments(weights=...)"
    assert record["moments"] == {
        "coordinates": "pixel_index_pixel_row_r_col_c_at_x_c_y_r_as_measure_mask_ellipse",
        "accumulation_dtype": "float64",
        "axes": "4_sqrt_covariance_eigenvalues_full_length_px",
        "theta": "major_axis_degrees_0_to_180_y_down",
    }
    assert canonical_json_sha256(record) == RECIPE_V1_SHA256


def test_opencv_kernel_size_rule_matches_opencv() -> None:
    image = np.random.default_rng(0).integers(0, 256, (40, 40), dtype=np.uint8)
    for sigma in (0.5, 1.0, 1.5, 2.0):
        size = opencv_uint8_gaussian_kernel_size(sigma)
        assert np.array_equal(
            cv2.GaussianBlur(image, (0, 0), sigma), cv2.GaussianBlur(image, (size, size), sigma)
        )
    assert opencv_uint8_gaussian_kernel_size(1.0) == 7


_CHANGES = {
    "recipe_id": "darkness_weighted_second_moments_in_refined_mask_v2",
    "blur_sigma_px": 1.25,
    "reference_percentile": 80.0,
    "reference_growth_element_size_px": 7,
    "reference_growth_iterations": 2,
    "weight_floor": 1e-5,
    "min_reference_pixels": 20,
    "min_positive_weight_pixels": 20,
    "min_foreground_pixels": 14,
    "min_axis_length_px": 1.5,
    "uncalibrated_parameters": ("blur_sigma_px",),
    "stored_point_convention": STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
}


def test_every_field_is_covered_by_the_change_table() -> None:
    assert set(_CHANGES) == {field.name for field in dataclasses.fields(DarknessWeightedEyeGeometryRecipe)}


@pytest.mark.parametrize("field", sorted(_CHANGES))
def test_digest_changes_when_any_value_changes(field: str) -> None:
    changed = dataclasses.replace(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1, **{field: _CHANGES[field]})
    assert changed.digest != RECIPE_V1_SHA256


def test_digest_is_stable_for_equal_values() -> None:
    copy = dataclasses.replace(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1)
    assert copy is not DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
    assert copy.digest == RECIPE_V1_SHA256
    reordered = dataclasses.replace(
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
        uncalibrated_parameters=tuple(reversed(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.uncalibrated_parameters)),
    )
    assert reordered.digest == RECIPE_V1_SHA256


@pytest.mark.parametrize(
    "field,value",
    [
        ("recipe_id", ""),
        ("blur_sigma_px", 0.0),
        ("blur_sigma_px", float("nan")),
        ("reference_percentile", 101.0),
        ("reference_growth_element_size_px", 4),
        ("reference_growth_iterations", 0),
        ("min_reference_pixels", True),
        ("weight_floor", -1.0),
        ("uncalibrated_parameters", ("not_a_field",)),
    ],
)
def test_invalid_recipe_values_are_refused(field: str, value) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1, **{field: value})


def test_unknown_recipe_id_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown eye-geometry recipe"):
        registered_eye_geometry_recipe("darkness_weighted_second_moments_in_refined_mask_v0")


def test_unknown_stored_point_convention_is_refused() -> None:
    with pytest.raises(ValueError, match="stored_point_convention"):
        dataclasses.replace(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1, stored_point_convention="pixel_center")


# ------------------------------------------------- v2: the pixel-edge successor

RECIPE_V2_SHA256 = "4750faf6c1ca0cce1ac03b17856880ddb2b27ca3587515b911aec282828a86cb"


def test_v2_record_declares_the_edge_ruler_and_names_the_edge_kernel() -> None:
    v1, v2 = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1, DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2
    assert v2.recipe_id == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID == (
        "darkness_weighted_second_moments_in_refined_mask_v2"
    )
    assert registered_eye_geometry_recipe(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID) is v2
    assert set(REGISTERED_EYE_GEOMETRY_RECIPES) == {
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID,
    }
    # Same numerical values as v1; only the id and the stored ruler differ.
    assert dataclasses.replace(
        v2, recipe_id=v1.recipe_id, stored_point_convention=STORED_POINT_CONVENTION_RASTER_INDEX
    ) == v1
    record, v1_record = v2.record(), v1.record()
    assert record[STORED_POINT_CONVENTION_KEY] == STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE
    assert record["kernel"] == "fisheye.shared.mask_geometry.measure_mask_ellipse_darkness_weighted_edge"
    assert record["moments"]["coordinates"] == (
        "pixel_edge_pixel_row_r_col_c_spans_x_c_to_c_plus_1_y_r_to_r_plus_1_"
        "centre_at_x_c_plus_0.5_y_r_plus_0.5"
    )
    assert "raster_index_points_to_pixel_edge" in record["moments"]["centre_conversion"]
    # Everything else, including the failure reasons and policy, is v1's.
    changed = {"recipe_id", "kernel", "moments", STORED_POINT_CONVENTION_KEY}
    assert set(record) - changed == set(v1_record) - changed
    for key in set(v1_record) - changed:
        assert record[key] == v1_record[key], key
    assert {k: v for k, v in record["moments"].items() if k not in {"coordinates", "centre_conversion"}} == {
        k: v for k, v in v1_record["moments"].items() if k != "coordinates"
    }
    assert v2.digest == canonical_json_sha256(record) == RECIPE_V2_SHA256
    assert v2.digest != v1.digest == RECIPE_V1_SHA256


def test_stored_point_convention_helper_states_each_recipe_and_refuses_unknown() -> None:
    assert eye_geometry_recipe_stored_point_convention(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID) == (
        STORED_POINT_CONVENTION_RASTER_INDEX
    )
    assert eye_geometry_recipe_stored_point_convention(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID) == (
        STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE
    )
    for unknown in ("darkness_weighted_second_moments_in_refined_mask_v0", None, ""):
        with pytest.raises(ValueError, match="Unknown eye-geometry recipe"):
            eye_geometry_recipe_stored_point_convention(unknown)


def test_kernel_for_each_recipe_and_refusal_of_unregistered_values() -> None:
    assert eye_geometry_recipe_kernel(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1) is (
        measure_mask_ellipse_darkness_weighted
    )
    assert eye_geometry_recipe_kernel(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2) is (
        measure_mask_ellipse_darkness_weighted_edge
    )
    for forged in (
        dataclasses.replace(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1, blur_sigma_px=1.25),
        # v1's id claiming the edge ruler, and v2's id claiming the raster ruler.
        dataclasses.replace(
            DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
            stored_point_convention=STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
        ),
        dataclasses.replace(
            DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
            stored_point_convention=STORED_POINT_CONVENTION_RASTER_INDEX,
        ),
    ):
        with pytest.raises(ValueError, match="differ from the registered recipe"):
            eye_geometry_recipe_kernel(forged)
    with pytest.raises(ValueError, match="Unknown eye-geometry recipe"):
        eye_geometry_recipe_kernel(
            dataclasses.replace(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1, recipe_id="not_registered_v1")
        )


def test_v2_kernel_is_v1_with_centre_plus_half_pixel_only() -> None:
    rng = np.random.default_rng(5)
    for _ in range(8):
        _angle, _coverage_map, image, mask = _random_eye(rng)
        v1 = eye_geometry_recipe_kernel(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1)(
            image, mask, None, None, DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
        )
        v2 = eye_geometry_recipe_kernel(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2)(
            image, mask, None, None, DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2
        )
        assert v1.success and v2.success and v2.failure_reason is None
        np.testing.assert_array_equal(v2.ellipse[:2], raster_index_points_to_pixel_edge(v1.ellipse[:2]))
        np.testing.assert_array_equal(v2.ellipse[2:], v1.ellipse[2:])
        for name in ("reference_level", "weight_sum", "positive_weight_pixel_count", "reference_pixel_count"):
            assert getattr(v2, name) == getattr(v1, name)


# ------------------------------------------------------------- prototype parity


def _two_eye_scene(rng, size=96):
    """Two dark eyes on a graded, noisy field, with network-like ragged masks."""

    angles = rng.uniform(0.0, 180.0, 2)
    centers = [
        np.array([size * 0.35, size * 0.5]) + rng.uniform(-2.0, 2.0, 2),
        np.array([size * 0.62, size * 0.5]) + rng.uniform(-2.0, 2.0, 2),
    ]
    semi = [(rng.uniform(7.0, 11.0), rng.uniform(4.5, 7.0)) for _ in range(2)]
    coverages = [_coverage(c, a, b, t, size=size) for c, (a, b), t in zip(centers, semi, angles)]
    yy, xx = np.mgrid[0:size, 0:size]
    field = 150.0 + 0.3 * xx - 0.2 * yy
    image = field - (field - rng.uniform(30.0, 70.0)) * np.maximum(*coverages)
    image = cv2.GaussianBlur(image, (0, 0), 0.8) + rng.normal(0.0, 3.0, image.shape)
    image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    masks = []
    for coverage in coverages:
        threshold = rng.uniform(0.3, 0.7, coverage.shape)
        masks.append(coverage >= threshold)
    return image, masks


def _prototype(image, masks, eye):
    """strict_test.py measure C, transcribed: returns (ref, weights on mask, theta_deg, centre)."""

    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    Ib = cv2.GaussianBlur(image, (0, 0), 1.0).astype(np.float32)
    dil = [cv2.dilate(masks[e].astype(np.uint8), ker) > 0 for e in (0, 1)]
    reg = dil[eye] & ~dil[1 - eye]
    ref = np.percentile(Ib[reg], 85)
    ys, xs = np.nonzero(masks[eye])
    vals = Ib[ys, xs]
    w1 = np.maximum(ref - vals, 0)
    w = w1 + 1e-6
    x, y = xs + 0.5, ys + 0.5
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    dx, dy = x - mx, y - my
    sxx, syy, sxy = (np.average(v, weights=w) for v in (dx * dx, dy * dy, dx * dy))
    th = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    return ref, w1, w, float(np.degrees(th) % 180.0), np.array([mx, my])


def test_prototype_parity_on_random_two_eye_scenes() -> None:
    rng = np.random.default_rng(11)
    for _ in range(60):
        image, masks = _two_eye_scene(rng)
        for eye in (0, 1):
            ref, w1, w, theta, centre = _prototype(image, masks, eye)
            assert w1.sum() > 0
            result = measure_mask_ellipse_darkness_weighted(image, masks[eye], masks[1 - eye])
            assert result.success, result.failure_reason
            # Reference level and weights are the prototype's, bit for bit: the
            # kernel given the prototype's own weights returns identical bytes.
            assert result.reference_level == float(ref)
            weights = np.zeros(image.shape, dtype=np.float64)
            weights[np.nonzero(masks[eye])] = w
            direct = measure_mask_ellipse_moments(masks[eye], weights)
            assert result.ellipse.tobytes() == direct[1].tobytes()
            assert result.centroid.tobytes() == direct[2].tobytes()
            assert result.positive_weight_pixel_count == int(np.count_nonzero(w1 > 0))
            # The prototype's closed-form orientation agrees to float32 resolution;
            # its +0.5 pixel-centre offset moves only the centre.
            assert abs(float(_signed(result.ellipse[4], theta))) < 1e-4
            assert np.abs(result.ellipse[:2] - (centre - 0.5)).max() < 1e-4


# ---------------------------------------------------------------- synthetic truth


def test_synthetic_truth_angle_error() -> None:
    rng = np.random.default_rng(1)
    grid = np.repeat([0.0, 45.0, 90.0, 135.0], 25)
    truths = np.concatenate([grid, rng.uniform(0.0, 180.0, 300)])
    errors = {"contour": [], "moments": [], "C": []}
    for angle in truths:
        coverage = _coverage(24 + rng.uniform(-0.5, 0.5, 2), 9.0, 5.75, angle)
        image = _render(coverage, rng)
        for key, theta in zip(errors, _three_thetas(image, coverage >= 0.5)):
            errors[key].append(float(_signed(theta, angle)))
    summary = {}
    for key, values in errors.items():
        signed = np.asarray(values)
        absolute = np.abs(signed)
        summary[key] = (
            float(np.median(absolute)),
            float(np.percentile(absolute, 99)),
            float(np.polyfit(truths, truths + signed, 1)[0]),
            {g: float(signed[truths == g].mean()) for g in (0.0, 45.0, 90.0, 135.0)},
        )
    # Measured: contour 0.60 / 2.34, moments 0.59 / 2.08, C 0.32 / 1.10 (median / p99 deg).
    median_c, p99_c, slope_c, bias_c = summary["C"]
    assert median_c < 0.4
    assert p99_c < 1.5
    assert abs(slope_c - 1.0) < 0.01
    assert max(abs(v) for v in bias_c.values()) < 0.2
    assert median_c < 0.7 * summary["contour"][0]
    assert p99_c < 0.6 * summary["contour"][1]
    for key in ("contour", "moments"):
        assert summary[key][0] < 1.0
        assert abs(summary[key][2] - 1.0) < 0.01


# -------------------------------------------------------------------- flicker


def _flicker(mask, rng, probability=0.25):
    m8 = mask.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    inner = mask & ~(cv2.erode(m8, k) > 0)
    outer = (cv2.dilate(m8, k) > 0) & ~mask
    out = mask.copy()
    out[inner & (rng.random(mask.shape) < probability)] = False
    out[outer & (rng.random(mask.shape) < probability)] = True
    return out


def test_mask_edge_flicker_spread() -> None:
    rng = np.random.default_rng(2)
    ratios = []
    for _ in range(10):
        angle, _coverage_, image, base = _random_eye(rng)
        thetas = {"contour": [], "moments": [], "C": []}
        for _ in range(100):
            for key, theta in zip(thetas, _three_thetas(image, _flicker(base, rng))):
                thetas[key].append(float(_signed(theta, angle)))
        spread = {key: float(np.std(values)) for key, values in thetas.items()}
        ratios.append(spread["C"] / spread["contour"])
        assert spread["C"] < spread["moments"] < spread["contour"] * 1.05
    # Measured standard deviations (deg, median over scenes): contour 3.05,
    # moments 2.60, C 1.41; C / contour ratio median 0.47, max 0.63.
    assert np.median(ratios) < 0.55
    assert max(ratios) < 0.7


# ------------------------------------------------------------------ rotation


def _textured_patch(rng, size=64):
    coverage = _coverage((32.3, 31.8), 10.0, 6.2, 20.0, size=size)
    texture = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)), (0, 0), 1.5) * 25.0
    image = 165.0 + texture - (120.0 + 0.4 * texture) * coverage
    yy, xx = np.mgrid[0:size, 0:size]
    image -= 15.0 * np.exp(-((xx - 35) ** 2 + (yy - 30) ** 2) / 4.0)  # pigment speck
    image += 30.0 * np.exp(-((xx - 30) ** 2 + (yy - 33) ** 2) / 2.0)  # lens highlight
    return image, coverage


def test_known_rotation_is_recovered() -> None:
    rng = np.random.default_rng(3)
    image0, coverage0 = _textured_patch(rng)
    applied = np.concatenate([[0.0], np.arange(-30.0, 31.0, 2.5), rng.uniform(-90.0, 90.0, 40)])
    thetas = {"contour": [], "moments": [], "C": []}
    for angle in applied:
        rotation = cv2.getRotationMatrix2D((31.5, 31.5), float(angle), 1.0)
        image = cv2.warpAffine(image0, rotation, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        coverage = cv2.warpAffine(coverage0, rotation, (64, 64), flags=cv2.INTER_LINEAR)
        image_u8 = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        for key, theta in zip(thetas, _three_thetas(image_u8, coverage >= 0.5)):
            thetas[key].append(theta)
    errors = {}
    for key, values in thetas.items():
        # cv2 rotates counter-clockwise on screen, so y-down theta falls by the
        # applied angle: theta + applied is constant.  The textured patch has no
        # known absolute angle, so that constant is the mean over all rotations.
        invariant = np.asarray(values) + applied
        invariant = _signed(invariant, invariant[0])
        errors[key] = invariant - invariant.mean()
    absolute = {key: np.abs(values) for key, values in errors.items()}
    # Measured (recovered minus applied, deg): C median 0.28, p99 1.10, slope
    # 0.9993; contour median 0.66, p99 2.78; moments median 0.54, p99 2.12.
    assert np.median(absolute["C"]) < 0.4
    assert np.percentile(absolute["C"], 99) < 1.5
    assert np.median(absolute["C"]) < 0.6 * np.median(absolute["contour"])
    assert np.percentile(absolute["C"], 99) < 0.6 * np.percentile(absolute["contour"], 99)
    slope = np.polyfit(applied, applied + errors["C"], 1)[0]
    assert abs(slope - 1.0) < 0.01


# ------------------------------------------------------------- dark neighbours


def _neighbour_scene(rng, kind, gap):
    angle, _cov, image, mask = _random_eye(rng)
    right = int(np.nonzero(mask.any(axis=0))[0].max())
    column = right + 1 + gap  # ``gap`` background columns between mask and neighbour
    altered = image.copy()
    in_frame = None
    if kind == "blob":
        row = int(np.nonzero(mask[:, right])[0].mean())
        cv2.circle(altered, (column + 3, row), 3, 30, -1)
    elif kind == "band":
        altered[:, column:] = np.minimum(altered[:, column:], 35)
    else:
        altered[:, column:] = 0
        in_frame = np.ones(mask.shape, dtype=bool)
        in_frame[:, column:] = False
    return image, altered, mask, in_frame


# Largest shift (deg) allowed per gap of 0..4 background pixels; measured
# maxima over these 30 scenes are blob 0.53/0.10/0.02/0.01/0.00 and band
# 1.86/0.46/0.06/0.03/0.01.  A neighbour touching the mask (gap 0) is inside
# the blur's reach and is not bounded tightly.
_NEIGHBOUR_BOUNDS = {
    "blob": (0.8, 0.2, 0.1, 0.05, 0.05),
    "band": (3.0, 0.6, 0.15, 0.1, 0.05),
}


@pytest.mark.parametrize("kind", ["blob", "band"])
@pytest.mark.parametrize("gap", [0, 1, 2, 3, 4])
def test_dark_neighbour_shift(kind: str, gap: int) -> None:
    rng = np.random.default_rng(4 + gap)
    for _ in range(30):
        image, altered, mask, _ = _neighbour_scene(rng, kind, gap)
        clean = measure_mask_ellipse_darkness_weighted(image, mask)
        near = measure_mask_ellipse_darkness_weighted(altered, mask)
        assert clean.success and near.success
        assert abs(float(_signed(near.ellipse[4], float(clean.ellipse[4])))) < _NEIGHBOUR_BOUNDS[kind][gap]


@pytest.mark.parametrize("gap", [0, 1, 2, 3, 4])
def test_out_of_frame_padding_fails_or_is_excluded(gap: int) -> None:
    rng = np.random.default_rng(40 + gap)
    for _ in range(30):
        image, altered, mask, in_frame = _neighbour_scene(rng, "padding", gap)
        result = measure_mask_ellipse_darkness_weighted(altered, mask, in_frame=in_frame)
        if gap <= 2:  # padding within the blur's 3 px reach of a mask pixel
            assert result.failure_reason == MASK_TOUCHES_OUT_OF_FRAME_PADDING_REASON
            assert not result.success and np.all(np.isnan(result.ellipse))
        else:
            clean = measure_mask_ellipse_darkness_weighted(image, mask)
            assert result.success
            # Measured maximum shift 0.05 deg; padding never enters the reference.
            assert abs(float(_signed(result.ellipse[4], float(clean.ellipse[4])))) < 0.1
            assert result.reference_pixel_count < clean.reference_pixel_count


def test_padding_never_enters_the_reference_level() -> None:
    rng = np.random.default_rng(5)
    _angle, _cov, image, mask = _random_eye(rng)
    in_frame = np.ones(mask.shape, dtype=bool)
    right = int(np.nonzero(mask.any(axis=0))[0].max())
    in_frame[:, right + 4 :] = False
    padded = image.copy()
    padded[~in_frame] = 0
    with_padding = measure_mask_ellipse_darkness_weighted(padded, mask, in_frame=in_frame)
    # Any in-frame value written where the padding is gives the same answer.
    bright = image.copy()
    bright[~in_frame] = 255
    with_bright = measure_mask_ellipse_darkness_weighted(bright, mask, in_frame=in_frame)
    assert with_padding.success
    assert with_padding.ellipse.tobytes() == with_bright.ellipse.tobytes()
    assert with_padding.reference_level == with_bright.reference_level
    # Without the validity mask the zeros would be read as eye-dark pixels.
    assert measure_mask_ellipse_darkness_weighted(padded, mask).reference_level != with_padding.reference_level


# ------------------------------------------------------------- failure reasons


def _scene():
    return _random_eye(np.random.default_rng(6))


def _assert_failed(result, reason):
    assert result.success is False
    assert result.failure_reason == reason
    assert reason in DARKNESS_WEIGHTED_FAILURE_REASONS
    assert result.ellipse.dtype == np.float32 and np.all(np.isnan(result.ellipse))
    assert np.all(np.isnan(result.centroid))


def test_empty_mask_fails() -> None:
    _a, _c, image, mask = _scene()
    _assert_failed(measure_mask_ellipse_darkness_weighted(image, np.zeros_like(mask)), "empty_mask")


def test_small_mask_fails_insufficient_foreground_support() -> None:
    _a, _c, image, _mask = _scene()
    small = np.zeros(image.shape, dtype=bool)
    small[20:23, 20:24] = True  # 12 px
    _assert_failed(
        measure_mask_ellipse_darkness_weighted(image, small), "ellipse_insufficient_foreground_support"
    )


def test_missing_pixels_fail() -> None:
    _a, _c, _image, mask = _scene()
    _assert_failed(measure_mask_ellipse_darkness_weighted(None, mask), PIXELS_UNAVAILABLE_REASON)


def test_mask_on_padding_fails() -> None:
    _a, _c, image, mask = _scene()
    in_frame = ~mask  # every mask pixel is padding
    _assert_failed(
        measure_mask_ellipse_darkness_weighted(image, mask, in_frame=in_frame),
        MASK_TOUCHES_OUT_OF_FRAME_PADDING_REASON,
    )


def test_reference_region_swallowed_by_other_eye_fails() -> None:
    _a, _c, image, mask = _scene()
    result = measure_mask_ellipse_darkness_weighted(image, mask, other_mask=mask)
    _assert_failed(result, REFERENCE_REGION_INSUFFICIENT_REASON)
    assert result.reference_pixel_count == 0


def test_flat_patch_fails_insufficient_weighted_support() -> None:
    _a, _c, _image, mask = _scene()
    result = measure_mask_ellipse_darkness_weighted(np.full(mask.shape, 120, np.uint8), mask)
    _assert_failed(result, INSUFFICIENT_WEIGHTED_SUPPORT_REASON)
    assert result.positive_weight_pixel_count == 0
    assert result.reference_level == 120.0


def test_collinear_mask_fails_invalid_params_without_contour_fallback() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[20, 5:25] = True
    image = np.full(mask.shape, 170, np.uint8)
    image[20, 5:25] = 40
    result = measure_mask_ellipse_darkness_weighted(image, mask)
    _assert_failed(result, "ellipse_invalid_params")
    assert result.positive_weight_pixel_count == 20


def test_weights_zero_is_unreachable_with_the_positive_support_rule() -> None:
    # The kernel's ``weights_zero`` needs an all-zero weight sum, but a row
    # only reaches the kernel with at least min_positive_weight_pixels > 0
    # weights.  Even a zero floor cannot produce it.
    _a, _c, image, mask = _scene()
    zero_floor = dataclasses.replace(
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1, recipe_id="test_zero_floor", weight_floor=0.0
    )
    assert measure_mask_ellipse_darkness_weighted(image, mask, recipe=zero_floor).success


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"image": np.zeros((48, 48), np.float32)}, "uint8"),
        ({"image": np.zeros((40, 40), np.uint8)}, "uint8"),
        ({"other_mask": np.zeros((40, 40), bool)}, "other_mask"),
        ({"in_frame": np.ones((48, 48), np.uint8)}, "in_frame"),
    ],
)
def test_bad_inputs_raise(kwargs, match) -> None:
    _a, _c, image, mask = _scene()
    call = {"image": image, "mask": mask, **kwargs}
    with pytest.raises(ValueError, match=match):
        measure_mask_ellipse_darkness_weighted(**call)


def test_qc_values_on_success() -> None:
    _a, _c, image, mask = _scene()
    result = measure_mask_ellipse_darkness_weighted(image, mask)
    assert result.success and result.failure_reason is None
    grown = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    assert result.reference_pixel_count == int(grown.sum())
    assert 13 <= result.positive_weight_pixel_count <= int(mask.sum())
    assert result.weight_sum > 0.0 and np.isfinite(result.reference_level)


# --------------------------------------------------------------- determinism


def test_same_inputs_same_bytes() -> None:
    rng = np.random.default_rng(7)
    for _ in range(10):
        image, masks = _two_eye_scene(rng)
        first = measure_mask_ellipse_darkness_weighted(image, masks[0], masks[1])
        second = measure_mask_ellipse_darkness_weighted(
            np.ascontiguousarray(image.copy()), masks[0].astype(np.uint8) * 255, masks[1].copy()
        )
        assert first.ellipse.tobytes() == second.ellipse.tobytes()
        assert first.centroid.tobytes() == second.centroid.tobytes()
        assert (first.reference_level, first.weight_sum, first.positive_weight_pixel_count) == (
            second.reference_level,
            second.weight_sum,
            second.positive_weight_pixel_count,
        )


# ------------------------------------------------------------ angle domain


def _tiny_tilt_case(dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    """A dark horizontal eye plus one bright, floor-weighted mask pixel off-axis.

    The off-axis pixel carries only the recipe's 1e-6 weight floor, so it
    tilts the major axis by about 1e-8 degrees.  For a negative tilt the
    moments kernel's float64 ``theta % 180`` is just below 180 and rounds to
    exactly ``180.0`` in float32.
    """

    yy, xx = np.mgrid[:32, :32]
    eye = (((yy - 16) / 2.5) ** 2 + ((xx - 16) / 6.0) ** 2) <= 1.0
    image = np.full((32, 32), 200, np.uint8)
    image[eye] = 60
    mask = eye.copy()
    mask[16 + dy, 16 + dx] = True
    return image, mask


def test_darkness_weighted_angle_is_always_below_180(monkeypatch) -> None:
    import fisheye.shared.mask_geometry as module

    kernel_angles: list[np.float32] = []
    original = module.measure_mask_ellipse_moments

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        kernel_angles.append(result[1][4])
        return result

    monkeypatch.setattr(module, "measure_mask_ellipse_moments", spy)
    wrapped = []
    for dy, dx in ((-5, -9), (-5, 9), (5, -9), (5, 9)):
        image, mask = _tiny_tilt_case(dy, dx)
        kernel_angles.clear()
        result = module.measure_mask_ellipse_darkness_weighted(image, mask)
        assert result.success and result.ellipse.dtype == np.float32
        assert np.float32(0.0) <= result.ellipse[4] < np.float32(180.0)
        if kernel_angles[0] == np.float32(180.0):
            # The shared kernel's own output is unchanged; only recipe C wraps it.
            assert result.ellipse[4] == np.float32(0.0)
            wrapped.append((dy, dx))
        else:
            assert result.ellipse[4] == kernel_angles[0]
    # The constructed negative tilts really reach the float32 boundary.
    assert wrapped == [(-5, 9), (5, -9)]


def test_float32_angle_wrap_is_exact_and_narrow() -> None:
    from fisheye.shared.mask_geometry import wrap_float32_major_axis_angle

    below = np.nextafter(180.0, 0.0)
    assert np.float32(below) == np.float32(180.0)
    wrapped = wrap_float32_major_axis_angle(np.asarray([1.0, 2.0, 5.0, 3.0, below]))
    assert wrapped.dtype == np.float32 and wrapped[4] == 0.0
    np.testing.assert_array_equal(wrapped[:4], np.asarray([1, 2, 5, 3], np.float32))
    for theta in (0.0, 45.5, float(np.nextafter(np.float32(180.0), np.float32(0.0)))):
        values = np.asarray([1.0, 2.0, 5.0, 3.0, theta], np.float32)
        assert wrap_float32_major_axis_angle(values).tobytes() == values.tobytes()
