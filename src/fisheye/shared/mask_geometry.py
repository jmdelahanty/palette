"""Reusable binary-mask geometry helpers.

These functions are deliberately policy-free. They provide small OpenCV/NumPy
primitives used by subject-mask and eye-mask refinement code while leaving
stage-specific review routing in the caller.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from typing import Any, Callable

import cv2
import numpy as np

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

_COORD_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

# OpenCV's ellipse fit is numerically unstable for the 4--12 foreground-pixel
# components observed in production.  Keep the fail-closed boundary explicit so
# scientific producers can stamp the exact estimator they used.
DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS = 13
MASK_ELLIPSE_METHOD = "cv2.fitEllipse_component_contour_min_13_foreground_pixels_v2"
MASK_ELLIPSE_MOMENTS_METHOD = "second_moments_all_mask_pixels_min_13_foreground_pixels_v1"


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes in a 2D binary mask."""

    mask_bool = mask.astype(bool, copy=False)
    if not np.any(mask_bool):
        return mask_bool.copy()
    holes = hole_mask(mask_bool)
    if not np.any(holes):
        return mask_bool.copy()
    return mask_bool | holes


def hole_mask(mask: np.ndarray) -> np.ndarray:
    """Return enclosed background pixels using a cv2 flood-fill from outside.

    The padded border makes the outside background explicit even when the
    top-left pixel in the original mask is foreground.
    """

    mask_bool = mask.astype(bool, copy=False)
    if mask_bool.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_bool.shape}")
    if not np.any(mask_bool):
        return np.zeros(mask_bool.shape, dtype=bool)
    height, width = mask_bool.shape
    padded = np.pad(
        mask_bool.astype(np.uint8, copy=False) * np.uint8(2),
        1,
        mode="constant",
        constant_values=0,
    )
    flood_mask = np.zeros((int(height) + 4, int(width) + 4), dtype=np.uint8)
    cv2.floodFill(padded, flood_mask, (0, 0), 1)
    return padded[1:-1, 1:-1] == 0


def hole_stats(mask: np.ndarray) -> tuple[int, float, int]:
    """Return hole count, filled-area fraction, and hole area for a 2D mask."""

    mask_bool = mask.astype(bool, copy=False)
    if not np.any(mask_bool):
        return 0, 0.0, 0
    holes = hole_mask(mask_bool)
    hole_area = int(np.count_nonzero(holes))
    if hole_area == 0:
        return 0, 0.0, 0
    _labels, count = connected_component_labels(holes)
    denom = max(1, int(np.count_nonzero(mask_bool)) + hole_area)
    return int(count), float(hole_area / denom), hole_area


def connected_component_labels(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected foreground components in a 2D binary mask."""

    num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return labels.astype(np.int32, copy=False), int(num_labels - 1)


def batch_mask_spatial_metrics(masks: np.ndarray) -> dict[str, np.ndarray]:
    """Compute area, centroid, and bbox metrics for a stack of binary masks.

    The final two axes are interpreted as ``(H, W)``. Any leading dimensions are
    preserved, so callers can pass either ``(N,H,W)`` component masks or
    ``(N,C,H,W)`` multi-component masks. Bounding boxes use half-open pixel-edge
    bounds ``[x_min, y_min, x_max_exclusive, y_max_exclusive]``.
    """

    binary = np.asarray(masks, dtype=np.uint8) > 0
    if binary.ndim < 3:
        raise ValueError(f"Expected masks with at least 3 dimensions (...,H,W), got {tuple(binary.shape)}.")
    leading_shape = tuple(int(dim) for dim in binary.shape[:-2])
    height = int(binary.shape[-2])
    width = int(binary.shape[-1])
    flat_count = int(np.prod(leading_shape, dtype=np.int64)) if leading_shape else 1
    flat = binary.reshape(flat_count, height, width)

    area_px_flat = flat.reshape(flat_count, -1).sum(axis=1, dtype=np.int64).astype(np.float32)
    mask_present_flat = area_px_flat > 0.0
    centroid_xy_flat = np.zeros((flat_count, 2), dtype=np.float32)
    bbox_xyxy_flat = np.zeros((flat_count, 4), dtype=np.float32)

    if flat_count > 0 and bool(np.any(mask_present_flat)):
        y_counts = flat.sum(axis=2, dtype=np.float32)
        x_counts = flat.sum(axis=1, dtype=np.float32)
        y_coords = np.arange(height, dtype=np.float32)
        x_coords = np.arange(width, dtype=np.float32)
        denominator = np.maximum(area_px_flat, 1.0).astype(np.float32, copy=False)
        centroid_xy_flat[:, 0] = np.asarray(x_counts @ x_coords, dtype=np.float32) / denominator
        centroid_xy_flat[:, 1] = np.asarray(y_counts @ y_coords, dtype=np.float32) / denominator
        centroid_xy_flat[~mask_present_flat] = 0.0

        row_has_mask = flat.any(axis=2)
        col_has_mask = flat.any(axis=1)
        y_indices = np.arange(height, dtype=np.int32).reshape(1, height)
        x_indices = np.arange(width, dtype=np.int32).reshape(1, width)
        y_min = np.where(row_has_mask, y_indices, height).min(axis=1)
        y_max_exclusive = np.where(row_has_mask, y_indices + 1, 0).max(axis=1)
        x_min = np.where(col_has_mask, x_indices, width).min(axis=1)
        x_max_exclusive = np.where(col_has_mask, x_indices + 1, 0).max(axis=1)
        bbox_xyxy_flat[:, 0] = x_min.astype(np.float32, copy=False)
        bbox_xyxy_flat[:, 1] = y_min.astype(np.float32, copy=False)
        bbox_xyxy_flat[:, 2] = x_max_exclusive.astype(np.float32, copy=False)
        bbox_xyxy_flat[:, 3] = y_max_exclusive.astype(np.float32, copy=False)
        bbox_xyxy_flat[~mask_present_flat] = 0.0

    return {
        "mask_present": mask_present_flat.reshape(leading_shape).astype(bool, copy=False),
        "area_px": area_px_flat.reshape(leading_shape).astype(np.float32, copy=False),
        "centroid_xy": centroid_xy_flat.reshape((*leading_shape, 2)).astype(np.float32, copy=False),
        "centroid_valid": mask_present_flat.reshape(leading_shape).astype(bool, copy=False),
        "bbox_xyxy": bbox_xyxy_flat.reshape((*leading_shape, 4)).astype(np.float32, copy=False),
        "bbox_valid": mask_present_flat.reshape(leading_shape).astype(bool, copy=False),
    }


def select_component_near_point(mask: np.ndarray, point_xy: np.ndarray) -> np.ndarray:
    """Return the connected component whose centroid is nearest ``point_xy``.

    If the foreground has exactly one component, the binary mask is returned
    immediately. That fast path preserves the legacy nearest-centroid result
    while avoiding unnecessary stats work for the common case.
    """

    binary = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8, copy=False)
    selected = np.zeros_like(binary, dtype=bool)
    if int(np.count_nonzero(binary)) <= 0:
        return selected

    label_count, labels = cv2.connectedComponents(binary, connectivity=8)
    if label_count <= 1:
        return selected
    if label_count == 2:
        return binary.astype(bool, copy=False)

    point = np.asarray(point_xy, dtype=np.float32).reshape(-1)
    x_grid, y_grid = coordinate_grids(binary.shape)
    foreground = binary > 0
    label_values = labels[foreground].reshape(-1)
    areas = np.bincount(label_values, minlength=int(label_count)).astype(np.float32)
    sum_x = np.bincount(
        label_values,
        weights=x_grid[foreground].reshape(-1),
        minlength=int(label_count),
    ).astype(np.float32)
    sum_y = np.bincount(
        label_values,
        weights=y_grid[foreground].reshape(-1),
        minlength=int(label_count),
    ).astype(np.float32)
    centroid_x = np.divide(sum_x, areas, out=np.zeros_like(sum_x), where=areas > 0)
    centroid_y = np.divide(sum_y, areas, out=np.zeros_like(sum_y), where=areas > 0)
    valid = np.arange(int(label_count), dtype=np.int32) > 0
    valid &= areas > 0
    distance = (centroid_x - float(point[0])) ** 2 + (centroid_y - float(point[1])) ** 2
    distance[~valid] = np.inf
    best_label = int(np.argmin(distance))

    if best_label > 0 and bool(np.isfinite(distance[best_label])):
        selected = labels == best_label
    return selected


def coordinate_grids(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return cached x/y float32 coordinate grids for a 2D mask shape."""

    if len(shape) != 2:
        raise ValueError(f"Expected 2D mask shape, got {shape!r}.")
    key = (int(shape[0]), int(shape[1]))
    cached = _COORD_GRID_CACHE.get(key)
    if cached is None:
        y_grid, x_grid = np.indices(key, dtype=np.float32)
        cached = (x_grid, y_grid)
        _COORD_GRID_CACHE[key] = cached
    return cached


def mask_pixel_centroid(mask: np.ndarray) -> np.ndarray:
    """Return the foreground pixel centroid as ``[x, y]`` or NaNs if empty."""

    ys, xs = np.nonzero(mask.astype(np.uint8))
    if ys.size > 0:
        return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float32)
    return np.full(2, np.nan, dtype=np.float32)


def extract_mask_contour(mask: np.ndarray, min_points: int) -> np.ndarray | None:
    """Return the largest external contour for a binary mask in ``(x, y)`` order."""

    mask_u8 = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if contour.shape[0] < min_points:
        return None
    return contour


def measure_mask_ellipse(
    mask: np.ndarray,
    min_contour_points: int = 5,
    min_axis_length_px: float = 1.0,
    min_foreground_pixels: int = DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray | None, str | None]:
    """Extract ellipse metrics from a binary mask using OpenCV ellipse fitting.

    Masks below ``min_foreground_pixels`` fail before ``cv2.fitEllipse``.  The
    default boundary covers the production population for which repeated calls
    on identical 4--12-pixel masks returned different fits.
    """

    try:
        minimum_foreground = operator.index(min_foreground_pixels)
    except TypeError as exc:
        raise ValueError(
            "min_foreground_pixels must be an integer, "
            f"got {min_foreground_pixels!r}."
        ) from exc
    if isinstance(min_foreground_pixels, (bool, np.bool_)) or minimum_foreground < 1:
        raise ValueError(
            "min_foreground_pixels must be a positive integer, "
            f"got {min_foreground_pixels!r}."
        )

    mask_u8 = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8, copy=False)
    if mask_u8.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_u8.shape!r}.")
    foreground_pixels = int(np.count_nonzero(mask_u8))

    if foreground_pixels == 0:
        ellipse = np.full(5, np.nan, dtype=np.float32)
        centroid = np.full(2, np.nan, dtype=np.float32)
        return False, ellipse, centroid, None, "empty_mask"

    if foreground_pixels < minimum_foreground:
        ellipse = np.full(5, np.nan, dtype=np.float32)
        centroid = mask_pixel_centroid(mask_u8)
        contour = extract_mask_contour(mask_u8, 1)
        return (
            False,
            ellipse,
            centroid,
            contour,
            "ellipse_insufficient_foreground_support",
        )

    contour = extract_mask_contour(mask_u8, min_contour_points)
    if contour is None:
        ellipse = np.full(5, np.nan, dtype=np.float32)
        centroid = np.full(2, np.nan, dtype=np.float32)
        return False, ellipse, centroid, None, "contour_missing"

    contour = contour.astype(np.float32)

    try:
        (xc, yc), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
    except cv2.error:
        ellipse = np.full(5, np.nan, dtype=np.float32)
        centroid = mask_pixel_centroid(mask_u8)
        return False, ellipse, centroid, contour, "ellipse_estimate_failed"

    major = float(axis_a)
    minor = float(axis_b)
    theta = float(angle)
    if major < minor:
        major, minor = minor, major
        theta += 90.0
    theta = float((theta + 180.0) % 180.0)

    minimum_axis = float(min_axis_length_px)
    if not np.isfinite(minimum_axis) or minimum_axis < 0.0:
        raise ValueError(f"min_axis_length_px must be finite and nonnegative, got {min_axis_length_px!r}.")
    if (
        not all(np.isfinite([xc, yc, major, minor, theta]))
        or major <= 0.0
        or minor <= 0.0
        or major < minimum_axis
        or minor < minimum_axis
    ):
        ellipse = np.full(5, np.nan, dtype=np.float32)
        centroid = mask_pixel_centroid(mask_u8)
        return False, ellipse, centroid, contour, "ellipse_invalid_params"

    centroid = np.array([float(xc), float(yc)], dtype=np.float32)
    ellipse = np.array(
        [
            float(xc),
            float(yc),
            major,
            minor,
            theta,
        ],
        dtype=np.float32,
    )

    return True, ellipse, centroid, contour, None


def _failed_ellipse(
    reason: str, centroid: np.ndarray | None = None
) -> tuple[bool, np.ndarray, np.ndarray, None, str]:
    """Return a failed measurement with NaN ellipse and the given reason."""

    ellipse = np.full(5, np.nan, dtype=np.float32)
    if centroid is None:
        centroid = np.full(2, np.nan, dtype=np.float32)
    return False, ellipse, centroid, None, reason


def measure_mask_ellipse_moments(
    mask: np.ndarray,
    weights: np.ndarray | None = None,
    min_foreground_pixels: int = DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
    min_axis_length_px: float = 1.0,
) -> tuple[bool, np.ndarray, np.ndarray, None, str | None]:
    """Fit an ellipse to a mask from the weighted second moments of its pixels.

    Returns the 5-tuple of ``measure_mask_ellipse`` with the contour always
    ``None``.  ``weights`` has the shape of ``mask``, is read on mask pixels
    only, and ``None`` weights each pixel 1.  Axis lengths are
    ``4 * sqrt(eigenvalue)`` of the weighted covariance, the full-length
    convention of ``cv2.fitEllipse``, and theta is the major-axis angle in
    ``[0, 180)`` degrees.  Every mask pixel is used, not only the largest
    component or its outer contour.

    Failure reasons: ``empty_mask``, ``ellipse_insufficient_foreground_support``,
    ``weights_zero`` and ``ellipse_invalid_params``.  ``ValueError`` is raised
    for a non-2D mask, weights of another shape or negative or non-finite on
    the mask, and an invalid ``min_foreground_pixels`` or ``min_axis_length_px``.
    """

    try:
        minimum_foreground = operator.index(min_foreground_pixels)
    except TypeError as exc:
        raise ValueError(
            "min_foreground_pixels must be an integer, "
            f"got {min_foreground_pixels!r}."
        ) from exc
    if isinstance(min_foreground_pixels, (bool, np.bool_)) or minimum_foreground < 1:
        raise ValueError(
            "min_foreground_pixels must be a positive integer, "
            f"got {min_foreground_pixels!r}."
        )
    minimum_axis = float(min_axis_length_px)
    if not np.isfinite(minimum_axis) or minimum_axis < 0.0:
        raise ValueError(f"min_axis_length_px must be finite and nonnegative, got {min_axis_length_px!r}.")
    mask_bool = np.asarray(mask) > 0
    if mask_bool.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_bool.shape!r}.")
    if weights is None:
        mask_weights = None
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != mask_bool.shape:
            raise ValueError(
                f"weights shape {weights.shape!r} does not match mask shape {mask_bool.shape!r}."
            )
        mask_weights = weights[mask_bool]
        if not np.all(np.isfinite(mask_weights)) or np.any(mask_weights < 0.0):
            raise ValueError("weights must be finite and nonnegative on mask pixels.")

    ys, xs = np.nonzero(mask_bool)
    if xs.size == 0:
        return _failed_ellipse("empty_mask")
    if xs.size < minimum_foreground:
        return _failed_ellipse(
            "ellipse_insufficient_foreground_support", mask_pixel_centroid(mask_bool)
        )
    if mask_weights is None:
        mask_weights = np.ones(xs.size, dtype=np.float64)
    total = float(mask_weights.sum())
    if total <= 0.0:
        return _failed_ellipse("weights_zero", mask_pixel_centroid(mask_bool))

    coords = np.stack([xs, ys]).astype(np.float64)
    center = (coords * mask_weights).sum(axis=1) / total
    offsets = coords - center[:, None]
    covariance = (offsets * mask_weights) @ offsets.T / total
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    minor = 4.0 * float(np.sqrt(max(eigenvalues[0], 0.0)))
    major = 4.0 * float(np.sqrt(max(eigenvalues[1], 0.0)))
    theta = float(np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])) % 180.0)

    centroid = center.astype(np.float32)
    if (
        not all(np.isfinite([major, minor, theta]))
        or major <= 0.0
        or minor <= 0.0
        or major < minimum_axis
        or minor < minimum_axis
    ):
        return _failed_ellipse("ellipse_invalid_params", centroid)
    ellipse = np.array([center[0], center[1], major, minor, theta], dtype=np.float32)
    return True, ellipse, centroid, None, None


# ---------------------------------------------------------------------------
# Darkness-weighted eye geometry (recipe C).
#
# The refined mask says where the eye is; the image's darkness inside that mask
# says how much each mask pixel counts.  The reference grey level comes from the
# mask grown by about 2 px (minus the other eye), but only the eye's own mask
# pixels are weighted.  The moments are those of
# ``measure_mask_ellipse_moments``; this section only builds the weights.
# Every mechanical choice is pinned in the recipe record, and any change to a
# value is a different recipe digest.  The v1 values are the 2026-12-21
# prototype's and are uncalibrated.
# ---------------------------------------------------------------------------

EYE_GEOMETRY_RECIPE_SCHEMA_ID = "palette.eye_geometry_recipe"
EYE_GEOMETRY_RECIPE_SCHEMA_VERSION = 1
DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID = "darkness_weighted_second_moments_in_refined_mask_v1"
# The v1 values on the pixel-edge ruler (pixel-ruler plan step 3c): stored
# ellipse centres are the v1 centres plus 0.5 px per axis.
DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID = "darkness_weighted_second_moments_in_refined_mask_v2"

# Rulers of stored mask-derived points (see the edge-ruler section below).
# ``stored_point_convention`` is the recorded-recipe key that declares one, as
# in the successor tail recipes (palette#637); a recipe record without it is
# raster index.
STORED_POINT_CONVENTION_KEY = "stored_point_convention"
STORED_POINT_CONVENTION_RASTER_INDEX = "raster_index"
STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE = "continuous_pixel_edge"
STORED_POINT_CONVENTIONS = (
    STORED_POINT_CONVENTION_RASTER_INDEX,
    STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
)

# Failure reasons beyond the kernel's own (``empty_mask``,
# ``ellipse_insufficient_foreground_support``, ``weights_zero`` and
# ``ellipse_invalid_params``, which pass through unchanged).
PIXELS_UNAVAILABLE_REASON = "pixels_unavailable"
MASK_TOUCHES_OUT_OF_FRAME_PADDING_REASON = "mask_touches_out_of_frame_padding"
REFERENCE_REGION_INSUFFICIENT_REASON = "reference_region_insufficient"
INSUFFICIENT_WEIGHTED_SUPPORT_REASON = "insufficient_weighted_support"
DARKNESS_WEIGHTED_FAILURE_REASONS = (
    "empty_mask",
    "ellipse_insufficient_foreground_support",
    PIXELS_UNAVAILABLE_REASON,
    MASK_TOUCHES_OUT_OF_FRAME_PADDING_REASON,
    REFERENCE_REGION_INSUFFICIENT_REASON,
    INSUFFICIENT_WEIGHTED_SUPPORT_REASON,
    "weights_zero",
    "ellipse_invalid_params",
)


def opencv_uint8_gaussian_kernel_size(sigma_px: float) -> int:
    """Kernel size ``cv2.GaussianBlur`` resolves for ``ksize=(0, 0)`` on uint8.

    OpenCV's rule for 8-bit images is ``cvRound(sigma * 3 * 2 + 1) | 1``
    (``cvRound`` rounds half to even, as Python's ``round`` does).
    """

    return int(round(float(sigma_px) * 3.0 * 2.0 + 1.0)) | 1


@dataclasses.dataclass(frozen=True)
class DarknessWeightedEyeGeometryRecipe:
    """Values of a darkness-weighted eye-geometry recipe.

    Use a registered recipe (``DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1`` or
    ``_V2``); a recipe built with other values must carry another
    ``recipe_id``.  ``record()`` states every mechanical choice, and
    ``digest`` is the canonical JSON SHA-256 of that record.

    ``stored_point_convention`` is the ruler of the stored ellipse centre.
    The default (raster index) is v1's and adds nothing to the record, so v1's
    record and digest are unchanged; a pixel-edge recipe's record names the
    edge kernel and its coordinates and carries ``stored_point_convention``.
    """

    recipe_id: str
    blur_sigma_px: float
    reference_percentile: float
    reference_growth_element_size_px: int
    reference_growth_iterations: int
    weight_floor: float
    min_reference_pixels: int
    min_positive_weight_pixels: int
    min_foreground_pixels: int
    min_axis_length_px: float
    uncalibrated_parameters: tuple[str, ...]
    stored_point_convention: str = STORED_POINT_CONVENTION_RASTER_INDEX

    def __post_init__(self) -> None:
        if not isinstance(self.recipe_id, str) or not self.recipe_id:
            raise ValueError("recipe_id must be a non-empty string.")
        if self.stored_point_convention not in STORED_POINT_CONVENTIONS:
            raise ValueError(
                f"stored_point_convention must be one of {list(STORED_POINT_CONVENTIONS)}, "
                f"got {self.stored_point_convention!r}."
            )
        for name in ("blur_sigma_px", "reference_percentile", "weight_floor", "min_axis_length_px"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}.")
        if self.blur_sigma_px <= 0.0:
            raise ValueError("blur_sigma_px must be positive.")
        if not 0.0 <= self.reference_percentile <= 100.0:
            raise ValueError("reference_percentile must be within [0, 100].")
        if self.weight_floor < 0.0 or self.min_axis_length_px < 0.0:
            raise ValueError("weight_floor and min_axis_length_px must be nonnegative.")
        for name in (
            "reference_growth_element_size_px",
            "reference_growth_iterations",
            "min_reference_pixels",
            "min_positive_weight_pixels",
            "min_foreground_pixels",
        ):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.reference_growth_element_size_px % 2 != 1:
            raise ValueError("reference_growth_element_size_px must be odd.")
        fields = {field.name for field in dataclasses.fields(self)}
        unknown = set(self.uncalibrated_parameters) - fields
        if unknown:
            raise ValueError(f"uncalibrated_parameters names unknown fields: {sorted(unknown)}.")

    @property
    def blur_kernel_size_px(self) -> int:
        return opencv_uint8_gaussian_kernel_size(self.blur_sigma_px)

    @property
    def padding_touch_distance_px(self) -> int:
        """Chebyshev radius of the blur's support: pixels this close to padding mix it in."""

        return self.blur_kernel_size_px // 2

    def growth_element(self) -> np.ndarray:
        size = int(self.reference_growth_element_size_px)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    def record(self) -> dict[str, Any]:
        """Every value and mechanical choice of the recipe, as canonical JSON data."""

        size = int(self.reference_growth_element_size_px)
        record = {
            "schema_id": EYE_GEOMETRY_RECIPE_SCHEMA_ID,
            "schema_version": EYE_GEOMETRY_RECIPE_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "kernel": "fisheye.shared.mask_geometry.measure_mask_ellipse_moments(weights=...)",
            "pixel_input": {
                "dtype": "uint8",
                "layout": "2d_single_grey_plane_rows_by_columns",
                "value_mapping": "identity_no_range_stretch",
            },
            "blur": {
                "implementation": "cv2.GaussianBlur",
                "ksize_argument": [0, 0],
                "sigma_x_px": float(self.blur_sigma_px),
                "sigma_y": "0_argument_equals_sigma_x",
                "kernel_size_rule": "opencv_8u_cvRound_sigma_x6_plus_1_or_1",
                "resolved_kernel_size_px": self.blur_kernel_size_px,
                "border_mode": "cv2.BORDER_DEFAULT_reflect_101",
                "computed_dtype": "uint8_opencv_8u_path",
                "working_dtype": "float32_cast_of_uint8_result",
            },
            "weighted_region": "this_eye_refined_binary_mask_all_pixels_no_growth_holes_not_filled",
            "reference_level": {
                "statistic": "numpy.percentile",
                "percentile": float(self.reference_percentile),
                "interpolation": "linear",
                "input": "blurred_float32",
                "region": (
                    "this_eye_mask_grown_minus_other_eye_mask_grown_minus_pixels_"
                    "whose_blur_support_contains_out_of_frame_padding"
                ),
                "growth": {
                    "implementation": "cv2.dilate",
                    "element": "cv2.MORPH_ELLIPSE",
                    "element_size_px": [size, size],
                    "element_rows": self.growth_element().astype(int).tolist(),
                    "iterations": int(self.reference_growth_iterations),
                    "border": "opencv_default_constant_does_not_grow_from_outside",
                },
                "min_reference_pixels": int(self.min_reference_pixels),
            },
            "weight": {
                "formula": "maximum(reference_level - blurred, 0) + weight_floor",
                "weight_floor": float(self.weight_floor),
                "dtype": "float32_floor_added_in_float32",
                "positive_weight_pixel": "reference_level - blurred > 0",
                "min_positive_weight_pixels": int(self.min_positive_weight_pixels),
            },
            "moments": {
                "coordinates": "pixel_index_pixel_row_r_col_c_at_x_c_y_r_as_measure_mask_ellipse",
                "accumulation_dtype": "float64",
                "axes": "4_sqrt_covariance_eigenvalues_full_length_px",
                "theta": "major_axis_degrees_0_to_180_y_down",
            },
            "out_of_frame_padding": {
                "input": "optional_in_frame_boolean_mask_true_on_camera_pixels",
                "touch_rule": "blur_support_chebyshev_radius_contains_a_padding_pixel",
                "touch_distance_px": self.padding_touch_distance_px,
                "mask_touches": MASK_TOUCHES_OUT_OF_FRAME_PADDING_REASON,
                "reference_region": "touching_pixels_excluded",
            },
            "validity": {
                "min_foreground_pixels": int(self.min_foreground_pixels),
                "min_axis_length_px": float(self.min_axis_length_px),
            },
            "failure_policy": "nan_parameters_success_false_reason_stored_never_falls_back_to_contour_fit",
            "failure_reasons": list(DARKNESS_WEIGHTED_FAILURE_REASONS),
            "uncalibrated_parameters": sorted(self.uncalibrated_parameters),
        }
        if self.stored_point_convention == STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE:
            # Only a pixel-edge recipe differs; the raster-index record (v1)
            # is returned exactly as it was first sealed.
            record["kernel"] = "fisheye.shared.mask_geometry.measure_mask_ellipse_darkness_weighted_edge"
            record["moments"]["coordinates"] = (
                "pixel_edge_pixel_row_r_col_c_spans_x_c_to_c_plus_1_y_r_to_r_plus_1_"
                "centre_at_x_c_plus_0.5_y_r_plus_0.5"
            )
            record["moments"]["centre_conversion"] = (
                "raster_index_weighted_centroid_plus_0.5_px_per_axis_float64_add_one_float32_"
                "rounding_raster_index_points_to_pixel_edge_axes_theta_qc_unchanged"
            )
            record[STORED_POINT_CONVENTION_KEY] = STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE
        return record

    @property
    def digest(self) -> str:
        return canonical_json_sha256(self.record())


DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1 = DarknessWeightedEyeGeometryRecipe(
    recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
    blur_sigma_px=1.0,
    reference_percentile=85.0,
    reference_growth_element_size_px=5,
    reference_growth_iterations=1,
    weight_floor=1e-6,
    min_reference_pixels=DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
    min_positive_weight_pixels=DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
    min_foreground_pixels=DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
    min_axis_length_px=1.0,
    uncalibrated_parameters=(
        "blur_sigma_px",
        "reference_percentile",
        "reference_growth_element_size_px",
        "reference_growth_iterations",
        "weight_floor",
        "min_reference_pixels",
        "min_positive_weight_pixels",
    ),
)
DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2 = dataclasses.replace(
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID,
    stored_point_convention=STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
)
REGISTERED_EYE_GEOMETRY_RECIPES: dict[str, DarknessWeightedEyeGeometryRecipe] = {
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.recipe_id: DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.recipe_id: DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
}
# Ruler of each registered recipe's stored points, stated per id: the v1
# record has no ``stored_point_convention`` key, so its raster-index ruler is
# named here rather than inferred from the key's absence.
EYE_GEOMETRY_RECIPE_STORED_POINT_CONVENTIONS: dict[str, str] = {
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID: STORED_POINT_CONVENTION_RASTER_INDEX,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID: STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
}


def registered_eye_geometry_recipe(recipe_id: str) -> DarknessWeightedEyeGeometryRecipe:
    """Return the registered recipe named ``recipe_id``; refuse unknown ids."""

    recipe = REGISTERED_EYE_GEOMETRY_RECIPES.get(recipe_id) if isinstance(recipe_id, str) else None
    if recipe is None:
        raise ValueError(
            f"Unknown eye-geometry recipe {recipe_id!r}; registered: "
            + ", ".join(sorted(REGISTERED_EYE_GEOMETRY_RECIPES))
        )
    return recipe


def eye_geometry_recipe_stored_point_convention(recipe_id: str) -> str:
    """Ruler of the points a registered recipe stores; refuse unknown ids.

    ``STORED_POINT_CONVENTION_RASTER_INDEX`` for v1,
    ``STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE`` for v2.
    """

    recipe = registered_eye_geometry_recipe(recipe_id)
    convention = EYE_GEOMETRY_RECIPE_STORED_POINT_CONVENTIONS.get(recipe.recipe_id)
    if convention is None or convention != recipe.stored_point_convention:
        raise ValueError(
            f"Eye-geometry recipe {recipe_id!r} has no stated stored point convention "
            "matching its registered values."
        )
    return convention


@dataclasses.dataclass(frozen=True)
class DarknessWeightedEllipseResult:
    """One eye's darkness-weighted ellipse and its QC values.

    ``ellipse`` is float32 ``[cx, cy, major, minor, theta]`` exactly as
    ``measure_mask_ellipse_moments`` returns it (NaN on failure).  QC values
    not reached before a failure are NaN (floats) or -1 (counts).
    """

    success: bool
    ellipse: np.ndarray
    centroid: np.ndarray
    failure_reason: str | None
    reference_level: float
    weight_sum: float
    positive_weight_pixel_count: int
    reference_pixel_count: int


def _darkness_failure(
    reason: str,
    *,
    reference_level: float = math.nan,
    weight_sum: float = math.nan,
    positive_weight_pixel_count: int = -1,
    reference_pixel_count: int = -1,
) -> DarknessWeightedEllipseResult:
    return DarknessWeightedEllipseResult(
        success=False,
        ellipse=np.full(5, np.nan, dtype=np.float32),
        centroid=np.full(2, np.nan, dtype=np.float32),
        failure_reason=reason,
        reference_level=reference_level,
        weight_sum=weight_sum,
        positive_weight_pixel_count=positive_weight_pixel_count,
        reference_pixel_count=reference_pixel_count,
    )


def wrap_float32_major_axis_angle(ellipse: np.ndarray) -> np.ndarray:
    """Return a float32 ``[cx, cy, major, minor, theta]`` copy with theta in ``[0, 180)``.

    ``measure_mask_ellipse_moments`` wraps theta with ``% 180`` in float64 and
    then casts to float32, so a float64 angle within half a float32 ulp below
    180 becomes exactly ``180.0``.  That is the same major axis as ``0.0``, so
    it is stored as ``0.0``; every other value is returned unchanged.  Only the
    darkness-weighted (recipe C) path applies this; the shared moments kernel
    keeps its output bytes for its other callers.
    """

    values = np.array(ellipse, dtype=np.float32, copy=True)
    if values[4] >= np.float32(180.0):
        values[4] = np.float32(values[4] - np.float32(180.0))
    if not (np.float32(0.0) <= values[4] < np.float32(180.0)):
        raise ValueError(f"Major-axis angle {values[4]!r} is outside [0, 180) after wrapping.")
    return values


def measure_mask_ellipse_darkness_weighted(
    image: np.ndarray | None,
    mask: np.ndarray,
    other_mask: np.ndarray | None = None,
    in_frame: np.ndarray | None = None,
    recipe: DarknessWeightedEyeGeometryRecipe = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
) -> DarknessWeightedEllipseResult:
    """Fit one eye's ellipse from its refined mask, weighted by image darkness.

    ``image`` is the uint8 grey crop the mask was inferred on (``None`` when
    the row's pixels are unavailable); ``mask`` is this eye's binary mask,
    ``other_mask`` the other eye's (excluded from the reference region), and
    ``in_frame`` is True on real camera pixels and False on out-of-frame zero
    padding (``None``: every pixel is in frame).  Only this eye's own mask
    pixels are weighted; the grown rim only sets the reference grey level.

    Padding rule: a mask pixel whose blur support reaches a padding pixel
    fails the row with ``mask_touches_out_of_frame_padding`` (the eye may be
    cut by the frame edge and its blurred values are pulled toward zero), and
    such pixels are dropped from the reference region.  A failed row is NaN
    with a reason; there is no fallback to the contour fit.
    """

    mask_bool = np.asarray(mask) > 0
    if mask_bool.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_bool.shape!r}.")
    shape = mask_bool.shape
    other_bool = None
    if other_mask is not None:
        other_bool = np.asarray(other_mask) > 0
        if other_bool.shape != shape:
            raise ValueError(f"other_mask shape {other_bool.shape!r} does not match mask shape {shape!r}.")
    in_frame_bool = None
    if in_frame is not None:
        in_frame_bool = np.asarray(in_frame)
        if in_frame_bool.dtype != np.bool_ or in_frame_bool.shape != shape:
            raise ValueError("in_frame must be a boolean array with the mask's shape.")
    if image is not None:
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.shape != shape:
            raise ValueError(f"image must be uint8 with the mask's shape {shape!r}, got {image.dtype} {image.shape!r}.")

    foreground = int(np.count_nonzero(mask_bool))
    if foreground == 0:
        return _darkness_failure("empty_mask")
    if foreground < int(recipe.min_foreground_pixels):
        return _darkness_failure("ellipse_insufficient_foreground_support")
    if image is None:
        return _darkness_failure(PIXELS_UNAVAILABLE_REASON)

    contaminated = None
    if in_frame_bool is not None and not bool(in_frame_bool.all()):
        side = 2 * recipe.padding_touch_distance_px + 1
        contaminated = cv2.dilate(
            (~in_frame_bool).astype(np.uint8), np.ones((side, side), dtype=np.uint8)
        ) > 0
        if bool(np.any(contaminated & mask_bool)):
            return _darkness_failure(MASK_TOUCHES_OUT_OF_FRAME_PADDING_REASON)

    blurred = cv2.GaussianBlur(image, (0, 0), float(recipe.blur_sigma_px)).astype(np.float32)
    element = recipe.growth_element()
    iterations = int(recipe.reference_growth_iterations)
    region = cv2.dilate(mask_bool.astype(np.uint8), element, iterations=iterations) > 0
    if other_bool is not None:
        region &= ~(cv2.dilate(other_bool.astype(np.uint8), element, iterations=iterations) > 0)
    if contaminated is not None:
        region &= ~contaminated
    reference_pixels = int(np.count_nonzero(region))
    if reference_pixels < int(recipe.min_reference_pixels):
        return _darkness_failure(REFERENCE_REGION_INSUFFICIENT_REASON, reference_pixel_count=reference_pixels)
    reference_level = np.percentile(blurred[region], float(recipe.reference_percentile))

    ys, xs = np.nonzero(mask_bool)
    darkness = np.maximum(reference_level - blurred[ys, xs], 0)
    positive = int(np.count_nonzero(darkness > 0))
    weights_on_mask = darkness + float(recipe.weight_floor)
    weight_sum = float(weights_on_mask.astype(np.float64).sum())
    qc = {
        "reference_level": float(reference_level),
        "weight_sum": weight_sum,
        "positive_weight_pixel_count": positive,
        "reference_pixel_count": reference_pixels,
    }
    if positive < int(recipe.min_positive_weight_pixels):
        return _darkness_failure(INSUFFICIENT_WEIGHTED_SUPPORT_REASON, **qc)

    weights = np.zeros(shape, dtype=np.float64)
    weights[ys, xs] = weights_on_mask
    success, ellipse, centroid, _contour, reason = measure_mask_ellipse_moments(
        mask_bool,
        weights,
        min_foreground_pixels=int(recipe.min_foreground_pixels),
        min_axis_length_px=float(recipe.min_axis_length_px),
    )
    if not success:
        return _darkness_failure(str(reason), **qc)
    ellipse = wrap_float32_major_axis_angle(ellipse)
    return DarknessWeightedEllipseResult(
        success=True, ellipse=ellipse, centroid=centroid, failure_reason=None, **qc
    )


# ---------------------------------------------------------------------------
# Edge-ruler variants (pixel-ruler plan step 1).
#
# The functions above return points on the raster-index ruler: pixel row ``r``,
# column ``c`` is the point ``(c, r)``.  Palette's ``continuous`` label means
# the pixel-edge ruler, on which that pixel's centre is ``(c + 0.5, r + 0.5)``
# (docs/design/2026-10-12-coordinate-spaces-contract/README.md §2;
# pixel_ruler_unification_2026-12-23.md beside it).
#
# Each ``*_edge`` function below calls its raster-index original unchanged and
# adds 0.5 px to every returned point (centroids, ellipse centres, contour
# points) through ``raster_index_points_to_pixel_edge``.  Lengths, angles, areas, boxes (already half-open pixel
# edges), validity flags and failure reasons are returned as the original
# returns them.  So every edge value equals
# ``raster_index_points_to_pixel_edge(stored raster value)`` exactly, which is
# the crosswalk for stored raster-index outputs.  The originals and their
# goldens are not changed; producers adopt these only through a named
# successor version that records ``stored_point_convention``.
# ``STORED_POINT_CONVENTION_*`` are defined above, with the eye-geometry
# recipes that record them.
# ---------------------------------------------------------------------------

RASTER_INDEX_TO_PIXEL_EDGE_OFFSET_PX = 0.5


def raster_index_points_to_pixel_edge(points: np.ndarray) -> np.ndarray:
    """Return float32 raster-index points as pixel-edge points.

    Adds 0.5 in float64 and rounds once to float32.  NaN stays NaN.  The last
    axis holds ``(x, y)``, or more coordinates that are all positions, such as
    a flattened contour.  Never pass a length, an angle or a box.
    """

    values = np.asarray(points, dtype=np.float64)
    return (values + RASTER_INDEX_TO_PIXEL_EDGE_OFFSET_PX).astype(np.float32)


def _ellipse_centre_to_pixel_edge(ellipse: np.ndarray) -> np.ndarray:
    shifted = np.array(ellipse, dtype=np.float32, copy=True)
    shifted[..., 0:2] = raster_index_points_to_pixel_edge(shifted[..., 0:2])
    return shifted


def mask_pixel_centroid_edge(mask: np.ndarray) -> np.ndarray:
    """``mask_pixel_centroid`` on the pixel-edge ruler: ``[x, y]`` or NaNs if empty."""

    return raster_index_points_to_pixel_edge(mask_pixel_centroid(mask))


def batch_mask_spatial_metrics_edge(masks: np.ndarray) -> dict[str, np.ndarray]:
    """``batch_mask_spatial_metrics`` with ``centroid_xy`` on the pixel-edge ruler.

    Only ``centroid_xy`` differs: present masks gain 0.5 px per axis, and absent
    masks keep the original's ``0.0`` with ``centroid_valid`` False.  Area,
    validity flags and the half-open ``bbox_xyxy`` are the original's arrays.
    """

    metrics = batch_mask_spatial_metrics(masks)
    centroid = metrics["centroid_xy"]
    present = metrics["mask_present"]
    shifted = raster_index_points_to_pixel_edge(centroid)
    metrics["centroid_xy"] = np.where(present[..., None], shifted, centroid).astype(np.float32, copy=False)
    return metrics


def extract_mask_contour_edge(mask: np.ndarray, min_points: int) -> np.ndarray | None:
    """``extract_mask_contour`` with points on the pixel-edge ruler.

    The points are still boundary pixels' centres, not the pixel-edge outline.
    """

    contour = extract_mask_contour(mask, min_points)
    return None if contour is None else raster_index_points_to_pixel_edge(contour)


def measure_mask_ellipse_edge(
    mask: np.ndarray,
    min_contour_points: int = 5,
    min_axis_length_px: float = 1.0,
    min_foreground_pixels: int = DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray | None, str | None]:
    """``measure_mask_ellipse`` with centre, centroid and contour on the pixel-edge ruler."""

    success, ellipse, centroid, contour, reason = measure_mask_ellipse(
        mask,
        min_contour_points=min_contour_points,
        min_axis_length_px=min_axis_length_px,
        min_foreground_pixels=min_foreground_pixels,
    )
    return (
        success,
        _ellipse_centre_to_pixel_edge(ellipse),
        raster_index_points_to_pixel_edge(centroid),
        None if contour is None else raster_index_points_to_pixel_edge(contour),
        reason,
    )


def measure_mask_ellipse_moments_edge(
    mask: np.ndarray,
    weights: np.ndarray | None = None,
    min_foreground_pixels: int = DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
    min_axis_length_px: float = 1.0,
) -> tuple[bool, np.ndarray, np.ndarray, None, str | None]:
    """``measure_mask_ellipse_moments`` with centre and centroid on the pixel-edge ruler."""

    success, ellipse, centroid, contour, reason = measure_mask_ellipse_moments(
        mask,
        weights,
        min_foreground_pixels=min_foreground_pixels,
        min_axis_length_px=min_axis_length_px,
    )
    return (
        success,
        _ellipse_centre_to_pixel_edge(ellipse),
        raster_index_points_to_pixel_edge(centroid),
        contour,
        reason,
    )


def measure_mask_ellipse_darkness_weighted_edge(
    image: np.ndarray | None,
    mask: np.ndarray,
    other_mask: np.ndarray | None = None,
    in_frame: np.ndarray | None = None,
    recipe: DarknessWeightedEyeGeometryRecipe = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
) -> DarknessWeightedEllipseResult:
    """``measure_mask_ellipse_darkness_weighted`` with centre and centroid on the pixel-edge ruler.

    QC values, success and failure reason are unchanged.  A recipe that stores
    this output needs its own recipe id; the v1 recipe record describes
    raster-index coordinates.
    """

    result = measure_mask_ellipse_darkness_weighted(image, mask, other_mask, in_frame, recipe)
    return dataclasses.replace(
        result,
        ellipse=_ellipse_centre_to_pixel_edge(result.ellipse),
        centroid=raster_index_points_to_pixel_edge(result.centroid),
    )


DarknessWeightedEyeGeometryKernel = Callable[..., DarknessWeightedEllipseResult]


def eye_geometry_recipe_kernel(recipe: DarknessWeightedEyeGeometryRecipe) -> DarknessWeightedEyeGeometryKernel:
    """The measuring function of a registered eye-geometry recipe.

    ``measure_mask_ellipse_darkness_weighted`` for a raster-index recipe (v1),
    ``measure_mask_ellipse_darkness_weighted_edge`` for a pixel-edge recipe
    (v2).  Callers measure through this, never by choosing a kernel by hand.
    Refuses a recipe whose values are not the registered recipe of its id.
    """

    if registered_eye_geometry_recipe(recipe.recipe_id) != recipe:
        raise ValueError("Recipe values differ from the registered recipe of that id.")
    kernels: dict[str, DarknessWeightedEyeGeometryKernel] = {
        STORED_POINT_CONVENTION_RASTER_INDEX: measure_mask_ellipse_darkness_weighted,
        STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE: measure_mask_ellipse_darkness_weighted_edge,
    }
    return kernels[eye_geometry_recipe_stored_point_convention(recipe.recipe_id)]

# fast-path probe 3, 2027-01-02: throwaway comment, never merged
