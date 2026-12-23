"""Assign raw union eye masks into canonical left/right subject-mask components."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import time
from typing import Mapping, Sequence

import numpy as np

from ..shared.heading_convention import left_axis as _left_axis
from ..shared.mask_geometry import measure_mask_ellipse as _measure_mask
from ..shared.mask_geometry import (
    connected_component_labels as _connected_component_labels,
)
from ..shared.mask_geometry import mask_pixel_centroid as _mask_pixel_centroid
from ..shared.mask_geometry import (
    select_component_near_point as _select_component_near_point,
)
from .subject_mask_finalization import default_eyes_union_policy

EYES_UNION_ASSIGNMENT_METHOD = "subject_eyes_union_keypoint_assignment_v1"
# Component-based assignment: connected components of the cleaned union are
# the eyes; keypoints only choose which component is anatomical left.
EYES_UNION_COMPONENT_ASSIGNMENT_METHOD = "subject_eyes_union_component_assignment_v1"
EYES_UNION_ASSIGNMENT_METHODS = (
    EYES_UNION_ASSIGNMENT_METHOD,
    EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
)
# Two components whose smaller one has less than this fraction of the larger
# one's area are still kept whole as the two eyes (the small one is usually the
# visible part of an eye whose partner is truly absent or occluded); the row is
# tagged ``eye_pair_small_component_kept_whole`` and the small eye is left to
# the downstream minimum-supported-area rule.  Measured eye pairs are near 1:1
# (about 150-160 px each on the 2026-08-06 sleepyfish crops).
DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO = 0.30
# Components smaller than this are debris and never become an eye.  It equals
# the connectivity floor the finalizer's eyes_union policy already applies
# upstream (``default_eyes_union_policy().min_component_area_px``), so in
# production it only matters for direct callers.
DEFAULT_EYE_COMPONENT_MINIMUM_AREA_PX = int(
    default_eyes_union_policy().min_component_area_px
)
# Left/right naming refuses a row when the absolute cosine between the
# component-centroid axis and the eye-keypoint axis is below this value: the
# keypoints then sit nearly along the line through both components' centroids'
# perpendicular, and which component is "left" is decided by noise.  0.2 is the
# cut-off of the colleague's whole-component rule (PR #570), about 78 degrees.
DEFAULT_LABEL_MINIMUM_ABS_COSINE = 0.2
MIDLINE_AXIS_SOURCE_ORDER = (
    "swim_bladder_mask_centroid_to_union_centroid",
    "swim_bladder_keypoint_to_eye_keypoint_midpoint",
    "perpendicular_to_eye_keypoint_pair",
)
EYE_COMPONENTS = ("eye_left", "eye_right")
_HALFPLANE_EXACT_BOUNDARY_EPS = np.float32(0.25)
_AXIS_EPS = 1.0e-6


@dataclass(frozen=True)
class EyesUnionAssignmentResult:
    masks: Mapping[str, np.ndarray]
    reason_labels: Mapping[str, np.ndarray]
    assignment_status: np.ndarray
    summary: dict[str, object]
    phase_seconds: Mapping[str, float]
    eye_geometry: Mapping[str, object]
    # Per-row consistency measurements.  Empty for the keypoint-distance method.
    assignment_metrics: Mapping[str, np.ndarray] = field(default_factory=dict)


def _read_optional_source_crop_row_ids(value: object | None) -> np.ndarray | None:
    if value is None:
        return None
    try:
        data = np.asarray(value[:], dtype=np.int64)  # type: ignore[index]
    except Exception:
        data = np.asarray(value, dtype=np.int64)
    return data.reshape(-1)


def reconcile_keypoint_mask_row_identity(
    *,
    keypoint_source_crop_row_ids: object | None,
    mask_source_crop_row_ids: object | None,
    expected_rows: int,
    keypoint_run_name: str,
    mask_run_name: str,
    keypoint_group_name: str = "keypoints_runs",
    mask_group_name: str = "subject_mask_runs",
) -> dict[str, object]:
    """Fail closed if keypoint and mask rows identify different crop instances.

    The eye-union splitter binds keypoints to masks by row position. Modern runs
    therefore need explicit row-identity equality before splitting. Legacy runs
    that do not carry ``source_crop_row_ids`` keep the historical row-count-only
    behavior; callers still pass through ``assign_eyes_union_to_lr`` for that
    count check.
    """

    keypoint_ids = _read_optional_source_crop_row_ids(keypoint_source_crop_row_ids)
    mask_ids = _read_optional_source_crop_row_ids(mask_source_crop_row_ids)
    keypoint_path = f"{keypoint_group_name}/{keypoint_run_name}"
    mask_path = f"{mask_group_name}/{mask_run_name}"
    expected = int(expected_rows)

    if keypoint_ids is None or mask_ids is None:
        return {
            "row_identity_check": "skipped_missing_source_crop_row_ids",
            "keypoint_has_source_crop_row_ids": keypoint_ids is not None,
            "mask_has_source_crop_row_ids": mask_ids is not None,
            "expected_rows": expected,
        }

    if int(keypoint_ids.shape[0]) != expected:
        raise ValueError(
            f"Cannot assign eyes_union with {keypoint_path}: keypoint source_crop_row_ids "
            f"has {int(keypoint_ids.shape[0])} rows, expected {expected} to match {mask_path}."
        )
    if int(mask_ids.shape[0]) != expected:
        raise ValueError(
            f"Cannot assign eyes_union from {mask_path}: mask source_crop_row_ids has "
            f"{int(mask_ids.shape[0])} rows, expected {expected}."
        )
    if not np.array_equal(keypoint_ids, mask_ids):
        mismatch_rows = np.flatnonzero(keypoint_ids != mask_ids)
        first = int(mismatch_rows[0])
        raise ValueError(
            f"Keypoint-mask row identity mismatch before eyes_union split: {keypoint_path} "
            f"and {mask_path} have different source_crop_row_ids at row {first} "
            f"(keypoint={int(keypoint_ids[first])}, mask={int(mask_ids[first])}); "
            "refusing to split eye masks by row index."
        )

    return {
        "row_identity_check": "source_crop_row_ids_match",
        "rows_checked": expected,
        "keypoint_has_source_crop_row_ids": True,
        "mask_has_source_crop_row_ids": True,
    }


def _split_union_by_keypoints(
    union_mask: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left_mask = np.zeros_like(union_mask, dtype=bool)
    right_mask = np.zeros_like(union_mask, dtype=bool)
    ys, xs = np.nonzero(np.asarray(union_mask, dtype=bool))
    if ys.size <= 0:
        return left_mask, right_mask

    x_coords = xs.astype(np.float32)
    y_coords = ys.astype(np.float32)
    dist_left = (x_coords - float(eye_left[0])) ** 2 + (
        y_coords - float(eye_left[1])
    ) ** 2
    dist_right = (x_coords - float(eye_right[0])) ** 2 + (
        y_coords - float(eye_right[1])
    ) ** 2
    assign_left = dist_left <= dist_right
    left_mask[ys[assign_left], xs[assign_left]] = True
    right_mask[ys[~assign_left], xs[~assign_left]] = True
    return left_mask, right_mask


def _split_union_by_keypoints_distance_batch_into(
    union_masks: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    *,
    row_indices: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    batch_size: int = 32,
) -> None:
    """Reference split by explicit squared distances into caller-owned buffers."""

    rows = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return
    if batch_size <= 0:
        raise ValueError("split batch_size must be positive.")

    union_bool = np.asarray(union_masks, dtype=bool)
    if union_bool.ndim != 3:
        raise ValueError(
            f"union_masks must have shape (N,H,W), got {tuple(union_bool.shape)}."
        )
    height = int(union_bool.shape[1])
    width = int(union_bool.shape[2])
    x_grid = np.arange(width, dtype=np.float32).reshape(1, 1, width)
    y_grid = np.arange(height, dtype=np.float32).reshape(1, height, 1)

    left_points = np.asarray(eye_left, dtype=np.float32)
    right_points = np.asarray(eye_right, dtype=np.float32)
    for offset in range(0, int(rows.size), int(batch_size)):
        batch_rows = rows[offset : offset + int(batch_size)]
        left = left_points[batch_rows]
        right = right_points[batch_rows]
        union = union_bool[batch_rows]
        left_dx = x_grid - left[:, 0].reshape(-1, 1, 1)
        left_dy = y_grid - left[:, 1].reshape(-1, 1, 1)
        right_dx = x_grid - right[:, 0].reshape(-1, 1, 1)
        right_dy = y_grid - right[:, 1].reshape(-1, 1, 1)
        dist_left = left_dx * left_dx + left_dy * left_dy
        dist_right = right_dx * right_dx + right_dy * right_dy
        assign_left = dist_left <= dist_right
        left_out[batch_rows] = np.asarray(union & assign_left, dtype=np.uint8)
        right_out[batch_rows] = np.asarray(union & ~assign_left, dtype=np.uint8)


def _split_union_by_keypoints_halfplane_batch_into(
    union_masks: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    *,
    row_indices: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    batch_size: int = 32,
) -> None:
    """Split candidate rows by the keypoint bisector half-plane.

    This is algebraically equivalent to ``dist_left <= dist_right`` but avoids
    materializing two dense squared-distance fields per row. Ties still go left.
    """

    rows = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return
    if batch_size <= 0:
        raise ValueError("split batch_size must be positive.")

    union_bool = np.asarray(union_masks, dtype=bool)
    if union_bool.ndim != 3:
        raise ValueError(
            f"union_masks must have shape (N,H,W), got {tuple(union_bool.shape)}."
        )
    height = int(union_bool.shape[1])
    width = int(union_bool.shape[2])
    x_grid = np.arange(width, dtype=np.float32).reshape(1, 1, width)
    y_grid = np.arange(height, dtype=np.float32).reshape(1, height, 1)

    left_points = np.asarray(eye_left, dtype=np.float32)
    right_points = np.asarray(eye_right, dtype=np.float32)
    for offset in range(0, int(rows.size), int(batch_size)):
        batch_rows = rows[offset : offset + int(batch_size)]
        left = left_points[batch_rows]
        right = right_points[batch_rows]
        union = union_bool[batch_rows]
        signed_distance_delta = (
            (np.float32(2.0) * (right[:, 0] - left[:, 0]).reshape(-1, 1, 1) * x_grid)
            + (np.float32(2.0) * (right[:, 1] - left[:, 1]).reshape(-1, 1, 1) * y_grid)
            + (
                left[:, 0] * left[:, 0]
                + left[:, 1] * left[:, 1]
                - right[:, 0] * right[:, 0]
                - right[:, 1] * right[:, 1]
            ).reshape(-1, 1, 1)
        )
        assign_left = signed_distance_delta <= 0.0
        boundary = union & (
            np.abs(signed_distance_delta) <= _HALFPLANE_EXACT_BOUNDARY_EPS
        )
        if bool(np.any(boundary)):
            local_rows, ys, xs = np.nonzero(boundary)
            x_coords = xs.astype(np.float32, copy=False)
            y_coords = ys.astype(np.float32, copy=False)
            boundary_left = left[local_rows]
            boundary_right = right[local_rows]
            dist_left = (x_coords - boundary_left[:, 0]) * (
                x_coords - boundary_left[:, 0]
            ) + (y_coords - boundary_left[:, 1]) * (y_coords - boundary_left[:, 1])
            dist_right = (x_coords - boundary_right[:, 0]) * (
                x_coords - boundary_right[:, 0]
            ) + (y_coords - boundary_right[:, 1]) * (y_coords - boundary_right[:, 1])
            assign_left[local_rows, ys, xs] = dist_left <= dist_right
        left_out[batch_rows] = np.asarray(union & assign_left, dtype=np.uint8)
        right_out[batch_rows] = np.asarray(union & ~assign_left, dtype=np.uint8)


def _split_union_by_keypoints_sparse_batch_into(
    union_masks: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    *,
    row_indices: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    batch_size: int = 32,
) -> None:
    """Split foreground pixels only, preserving the explicit distance rule.

    This avoids dense 512x512 distance fields when ``eyes_union`` is sparse.
    Ties still go left via ``dist_left <= dist_right``.
    """

    rows = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return
    if batch_size <= 0:
        raise ValueError("split batch_size must be positive.")

    union_bool = np.asarray(union_masks, dtype=bool)
    if union_bool.ndim != 3:
        raise ValueError(
            f"union_masks must have shape (N,H,W), got {tuple(union_bool.shape)}."
        )

    left_points = np.asarray(eye_left, dtype=np.float32)
    right_points = np.asarray(eye_right, dtype=np.float32)
    for offset in range(0, int(rows.size), int(batch_size)):
        batch_rows = rows[offset : offset + int(batch_size)]
        left_out[batch_rows] = 0
        right_out[batch_rows] = 0

        local_rows, ys, xs = np.nonzero(union_bool[batch_rows])
        if local_rows.size <= 0:
            continue

        global_rows = batch_rows[local_rows]
        x_coords = xs.astype(np.float32, copy=False)
        y_coords = ys.astype(np.float32, copy=False)
        left = left_points[global_rows]
        right = right_points[global_rows]
        dist_left = (x_coords - left[:, 0]) * (x_coords - left[:, 0]) + (
            y_coords - left[:, 1]
        ) * (y_coords - left[:, 1])
        dist_right = (x_coords - right[:, 0]) * (x_coords - right[:, 0]) + (
            y_coords - right[:, 1]
        ) * (y_coords - right[:, 1])
        assign_left = dist_left <= dist_right
        left_out[global_rows[assign_left], ys[assign_left], xs[assign_left]] = 1
        right_out[global_rows[~assign_left], ys[~assign_left], xs[~assign_left]] = 1


def _select_label_near_point(
    *,
    labels: np.ndarray,
    label_values: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    candidate_labels: np.ndarray,
    point_xy: np.ndarray,
    label_count: int,
) -> np.ndarray:
    selected = np.zeros(labels.shape, dtype=bool)
    if int(candidate_labels.size) <= 0:
        return selected
    if int(candidate_labels.size) == 1:
        return labels == int(candidate_labels[0])

    areas = np.bincount(label_values, minlength=int(label_count) + 1).astype(np.float32)
    sum_x = np.bincount(
        label_values,
        weights=xs.astype(np.float32, copy=False),
        minlength=int(label_count) + 1,
    ).astype(np.float32)
    sum_y = np.bincount(
        label_values,
        weights=ys.astype(np.float32, copy=False),
        minlength=int(label_count) + 1,
    ).astype(np.float32)
    centroid_x = np.divide(sum_x, areas, out=np.zeros_like(sum_x), where=areas > 0)
    centroid_y = np.divide(sum_y, areas, out=np.zeros_like(sum_y), where=areas > 0)
    point = np.asarray(point_xy, dtype=np.float32).reshape(-1)
    distances = (centroid_x[candidate_labels] - float(point[0])) ** 2 + (
        centroid_y[candidate_labels] - float(point[1])
    ) ** 2
    best_label = int(candidate_labels[int(np.argmin(distances))])
    if best_label > 0:
        selected = labels == best_label
    return selected


def _assign_union_components_fast_batch_into(
    union_masks: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    *,
    row_indices: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
) -> np.ndarray:
    """Assign whole connected components when no component crosses the split.

    Returns the subset of ``row_indices`` that were handled exactly. Any row
    containing a component with pixels on both sides is left untouched so the
    caller can fall back to the standard split/select path.
    """

    rows = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return np.zeros((0,), dtype=np.int64)

    union_bool = np.asarray(union_masks, dtype=bool)
    if union_bool.ndim != 3:
        raise ValueError(
            f"union_masks must have shape (N,H,W), got {tuple(union_bool.shape)}."
        )

    left_points = np.asarray(eye_left, dtype=np.float32)
    right_points = np.asarray(eye_right, dtype=np.float32)
    handled: list[int] = []
    for row in rows:
        row_idx = int(row)
        binary = np.asarray(union_bool[row_idx], dtype=bool)
        if not bool(np.any(binary)):
            continue

        labels, component_count = _connected_component_labels(binary)
        if int(component_count) <= 0:
            continue

        ys, xs = np.nonzero(binary)
        label_values = labels[ys, xs].astype(np.int32, copy=False)
        x_coords = xs.astype(np.float32, copy=False)
        y_coords = ys.astype(np.float32, copy=False)
        left = left_points[row_idx]
        right = right_points[row_idx]
        dist_left = (x_coords - left[0]) * (x_coords - left[0]) + (
            y_coords - left[1]
        ) * (y_coords - left[1])
        dist_right = (x_coords - right[0]) * (x_coords - right[0]) + (
            y_coords - right[1]
        ) * (y_coords - right[1])
        assign_left = dist_left <= dist_right

        counts = np.bincount(label_values, minlength=int(component_count) + 1)
        left_counts = np.bincount(
            label_values[assign_left], minlength=int(component_count) + 1
        )
        right_counts = counts - left_counts
        crosses_split = (left_counts[1:] > 0) & (right_counts[1:] > 0)
        if bool(np.any(crosses_split)):
            continue

        left_labels = np.flatnonzero(left_counts > 0).astype(np.int32, copy=False)
        right_labels = np.flatnonzero(right_counts > 0).astype(np.int32, copy=False)
        left_labels = left_labels[left_labels > 0]
        right_labels = right_labels[right_labels > 0]

        left_out[row_idx] = _select_label_near_point(
            labels=labels,
            label_values=label_values,
            xs=xs,
            ys=ys,
            candidate_labels=left_labels,
            point_xy=left,
            label_count=int(component_count),
        ).astype(np.uint8, copy=False)
        right_out[row_idx] = _select_label_near_point(
            labels=labels,
            label_values=label_values,
            xs=xs,
            ys=ys,
            candidate_labels=right_labels,
            point_xy=right,
            label_count=int(component_count),
        ).astype(np.uint8, copy=False)
        handled.append(row_idx)

    return np.asarray(handled, dtype=np.int64)


def _split_union_by_keypoints_batch_into(
    union_masks: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    *,
    row_indices: np.ndarray,
    left_out: np.ndarray,
    right_out: np.ndarray,
    batch_size: int = 32,
) -> None:
    """Split candidate rows by keypoint distance into caller-owned buffers."""

    _split_union_by_keypoints_distance_batch_into(
        union_masks,
        eye_left,
        eye_right,
        row_indices=row_indices,
        left_out=left_out,
        right_out=right_out,
        batch_size=batch_size,
    )


def _join_reason_tags(tags: list[str]) -> str:
    return "|".join(str(tag) for tag in tags if str(tag).strip())


def _add_phase(phase_seconds: dict[str, float], name: str, started_at: float) -> None:
    phase_seconds[str(name)] = float(phase_seconds.get(str(name), 0.0)) + float(
        time.perf_counter() - started_at
    )


def assign_eyes_union_to_lr(
    union_masks: np.ndarray,
    *,
    keypoints_roi: np.ndarray,
    keypoint_success: np.ndarray,
    eye_keypoint_indices: tuple[int, int],
    split_batch_size: int = 32,
    use_component_fast_path: bool = False,
    measure_ellipses: bool = True,
    minimum_component_area_px_by_name: Mapping[str, int] | None = None,
) -> EyesUnionAssignmentResult:
    """Convert raw ``eyes_union`` masks into canonical LR eye component masks.

    The assignment is intentionally fail-closed: anatomical identity requires
    valid left/right eye keypoints. Failed rows emit empty LR masks plus reason
    labels so finalization can still create a reviewable refined run without
    pretending those rows are valid.

    ``measure_ellipses=False`` is a diagnostic/benchmark mode for evaluating a
    possible future contract where left/right assignment is separated from
    ellipse-shape QC. Production callers should keep the default.
    """

    union = np.asarray(union_masks, dtype=np.uint8)
    if union.ndim != 3:
        raise ValueError(
            f"eyes_union masks must have shape (N,H,W), got {tuple(union.shape)}."
        )
    total_rows = int(union.shape[0])
    height = int(union.shape[1])
    width = int(union.shape[2])
    minimum_area_by_name: dict[str, int] = {}
    for name, value in dict(minimum_component_area_px_by_name or {}).items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError("Eye component-area minima must be positive integers.")
        minimum_area_by_name[str(name)] = int(value)
    if set(minimum_area_by_name) - set(EYE_COMPONENTS):
        raise ValueError(
            "Eye component-area minima may only name eye_left and eye_right."
        )
    if any(value <= 0 for value in minimum_area_by_name.values()):
        raise ValueError("Eye component-area minima must be positive integers.")

    keypoints = np.asarray(keypoints_roi, dtype=np.float32)
    if (
        keypoints.ndim != 3
        or int(keypoints.shape[0]) != total_rows
        or int(keypoints.shape[2]) < 2
    ):
        raise ValueError(
            "keypoints_roi must have shape (N,K,>=2) and match eyes_union rows; "
            f"got {tuple(keypoints.shape)} for {total_rows} rows."
        )
    success = np.asarray(keypoint_success, dtype=bool).reshape(-1)
    if int(success.shape[0]) != total_rows:
        raise ValueError(
            f"keypoint_success row count {int(success.shape[0])} does not match eyes_union rows {total_rows}."
        )

    left_idx, right_idx = int(eye_keypoint_indices[0]), int(eye_keypoint_indices[1])
    if left_idx >= int(keypoints.shape[1]) or right_idx >= int(keypoints.shape[1]):
        raise ValueError(
            f"eye keypoint indices {eye_keypoint_indices!r} exceed keypoints_roi shape {tuple(keypoints.shape)}."
        )

    left_masks = np.zeros((total_rows, height, width), dtype=np.uint8)
    right_masks = np.zeros((total_rows, height, width), dtype=np.uint8)
    reason_labels = {
        "eye_left": np.empty((total_rows,), dtype=object),
        "eye_right": np.empty((total_rows,), dtype=object),
    }
    assignment_status = np.empty((total_rows,), dtype=object)
    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    phase_seconds: dict[str, float] = {}
    ellipse_params = np.full((total_rows, 2, 5), np.nan, dtype=np.float32)
    ellipse_success = np.zeros((total_rows, 2), dtype=bool)
    centroids = np.full((total_rows, 2, 2), np.nan, dtype=np.float32)
    contours: dict[str, list[np.ndarray | None]] = {
        "eye_left": [None] * total_rows,
        "eye_right": [None] * total_rows,
    }
    support_rejected = {
        component_name: np.zeros((total_rows,), dtype=bool)
        for component_name in EYE_COMPONENTS
    }

    phase_start = time.perf_counter()
    union_bool = union > 0
    union_nonempty = np.any(union_bool, axis=(1, 2))
    left_points = np.asarray(keypoints[:, left_idx, :2], dtype=np.float32)
    right_points = np.asarray(keypoints[:, right_idx, :2], dtype=np.float32)
    left_valid = np.all(np.isfinite(left_points), axis=1)
    right_valid = np.all(np.isfinite(right_points), axis=1)
    coincident = np.all(np.isclose(left_points, right_points, atol=1e-3), axis=1)
    candidate_rows = np.flatnonzero(
        union_nonempty & success & left_valid & right_valid & ~coincident
    )
    fast_path_rows = np.zeros((0,), dtype=np.int64)
    fast_path_mask = np.zeros((total_rows,), dtype=bool)
    if bool(use_component_fast_path):
        fast_phase_start = time.perf_counter()
        fast_path_rows = _assign_union_components_fast_batch_into(
            union_bool,
            left_points,
            right_points,
            row_indices=candidate_rows,
            left_out=left_masks,
            right_out=right_masks,
        )
        fast_path_mask[fast_path_rows] = True
        _add_phase(phase_seconds, "component_fast_path", fast_phase_start)
    fallback_rows = candidate_rows[~fast_path_mask[candidate_rows]]
    _split_union_by_keypoints_batch_into(
        union_bool,
        left_points,
        right_points,
        row_indices=fallback_rows,
        left_out=left_masks,
        right_out=right_masks,
        batch_size=int(split_batch_size),
    )
    _add_phase(phase_seconds, "split_by_keypoint", phase_start)

    for row_idx in range(total_rows):
        tags = ["assigned_from_eyes_union"]
        status = "assigned"

        if not bool(union_nonempty[row_idx]):
            tags.append("eyes_union_empty")
            status = "failed_empty_union"
        elif not bool(success[row_idx]):
            tags.append("keypoint_fail")
            status = "failed_keypoint_status"
        else:
            eye_left = left_points[row_idx]
            eye_right = right_points[row_idx]
            if not bool(left_valid[row_idx]) or not bool(right_valid[row_idx]):
                tags.append("missing_eye_keypoints")
                status = "failed_missing_eye_keypoints"
            elif bool(coincident[row_idx]):
                tags.append("coincident_eye_keypoints")
                status = "failed_coincident_eye_keypoints"
            else:
                if bool(fast_path_mask[row_idx]):
                    selected_left = np.asarray(left_masks[row_idx], dtype=bool).copy()
                    selected_right = np.asarray(right_masks[row_idx], dtype=bool).copy()
                    left_masks[row_idx] = 0
                    right_masks[row_idx] = 0
                else:
                    split_left = np.asarray(left_masks[row_idx], dtype=bool).copy()
                    split_right = np.asarray(right_masks[row_idx], dtype=bool).copy()
                    left_masks[row_idx] = 0
                    right_masks[row_idx] = 0
                    phase_start = time.perf_counter()
                    selected_left = _select_component_near_point(split_left, eye_left)
                    selected_right = _select_component_near_point(
                        split_right, eye_right
                    )
                    _add_phase(phase_seconds, "select_components", phase_start)
                if (
                    int(np.count_nonzero(selected_left)) <= 0
                    or int(np.count_nonzero(selected_right)) <= 0
                ):
                    tags.append("split_empty_component")
                    status = "failed_empty_split_component"
                elif bool(np.any(np.logical_and(selected_left, selected_right))):
                    tags.append("split_overlap")
                    status = "failed_split_overlap"
                else:
                    left_masks[row_idx] = selected_left.astype(np.uint8, copy=False)
                    right_masks[row_idx] = selected_right.astype(np.uint8, copy=False)
                    tags.append("split_by_keypoint")
                    left_minimum = minimum_area_by_name.get("eye_left")
                    right_minimum = minimum_area_by_name.get("eye_right")
                    support_rejected["eye_left"][row_idx] = bool(
                        left_minimum is not None
                        and int(np.count_nonzero(selected_left)) < int(left_minimum)
                    )
                    support_rejected["eye_right"][row_idx] = bool(
                        right_minimum is not None
                        and int(np.count_nonzero(selected_right)) < int(right_minimum)
                    )
                    if measure_ellipses:
                        phase_start = time.perf_counter()
                        measurement_results: dict[
                            str,
                            tuple[
                                bool,
                                tuple[float, float, float, float, float],
                                tuple[float, float],
                                np.ndarray | None,
                                str | None,
                            ],
                        ] = {}
                        for eye_idx, component_name in enumerate(EYE_COMPONENTS):
                            if bool(support_rejected[component_name][row_idx]):
                                continue
                            component_mask = (
                                left_masks[row_idx]
                                if component_name == "eye_left"
                                else right_masks[row_idx]
                            )
                            measurement = _measure_mask(component_mask)
                            measurement_results[component_name] = measurement
                            (
                                measured_success,
                                measured_ellipse,
                                measured_centroid,
                                measured_contour,
                                _measured_failure,
                            ) = measurement
                            ellipse_params[row_idx, eye_idx] = np.asarray(
                                measured_ellipse, dtype=np.float32
                            )
                            ellipse_success[row_idx, eye_idx] = bool(measured_success)
                            centroids[row_idx, eye_idx] = np.asarray(
                                measured_centroid, dtype=np.float32
                            )
                            contours[component_name][row_idx] = measured_contour
                        _add_phase(phase_seconds, "measure_ellipse", phase_start)
                        for component_name, suffix in (
                            ("eye_left", "left"),
                            ("eye_right", "right"),
                        ):
                            measurement = measurement_results.get(component_name)
                            if measurement is None:
                                continue
                            measured_success, *_rest, measured_failure = measurement
                            if not bool(measured_success):
                                tags.append(f"ellipse_fail_{suffix}")
                                if measured_failure:
                                    tags.append(f"{measured_failure}_{suffix}")
                        if any(
                            bool(support_rejected[name][row_idx])
                            or not bool(ellipse_success[row_idx, eye_idx])
                            for eye_idx, name in enumerate(EYE_COMPONENTS)
                        ):
                            status = "assigned_needs_review"

        phase_start = time.perf_counter()
        reason = _join_reason_tags(tags)
        assignment_status[row_idx] = status
        reason_labels["eye_left"][row_idx] = reason
        reason_labels["eye_right"][row_idx] = reason
        _add_phase(phase_seconds, "reason_labels", phase_start)

    for eye_idx, component_name in enumerate(EYE_COMPONENTS):
        minimum_area = minimum_area_by_name.get(component_name)
        if minimum_area is None:
            continue
        component_masks = left_masks if component_name == "eye_left" else right_masks
        rejected_rows = np.flatnonzero(support_rejected[component_name])
        for row_idx in rejected_rows:
            component_masks[int(row_idx)] = 0
            reason_labels[component_name][int(row_idx)] = _join_reason_tags(
                [
                    str(reason_labels[component_name][int(row_idx)]),
                    "needs_review_below_model_supported_area",
                ]
            )
            ellipse_params[int(row_idx), eye_idx] = np.nan
            ellipse_success[int(row_idx), eye_idx] = False
            centroids[int(row_idx), eye_idx] = np.nan
            contours[component_name][int(row_idx)] = None

    for row_idx in range(total_rows):
        status = str(assignment_status[row_idx])
        if status in {"assigned", "assigned_needs_review"}:
            left_present = bool(np.any(left_masks[row_idx]))
            right_present = bool(np.any(right_masks[row_idx]))
            any_support_rejected = any(
                "needs_review_below_model_supported_area"
                in str(reason_labels[name][row_idx])
                for name in EYE_COMPONENTS
            )
            if any_support_rejected:
                status = (
                    "assigned_needs_review"
                    if left_present or right_present
                    else "failed_below_model_supported_area"
                )
                assignment_status[row_idx] = status
        status_counts[status] += 1
        left_reason = str(reason_labels["eye_left"][row_idx])
        right_reason = str(reason_labels["eye_right"][row_idx])
        reason_key = (
            left_reason
            if left_reason == right_reason
            else f"eye_left={left_reason};eye_right={right_reason}"
        )
        reason_counts[reason_key] += 1

    assigned_count = int(status_counts.get("assigned", 0))
    needs_review_count = int(status_counts.get("assigned_needs_review", 0))
    failed_count = int(total_rows - assigned_count - needs_review_count)
    summary = {
        "assignment_method": EYES_UNION_ASSIGNMENT_METHOD,
        "total_rows": total_rows,
        "assigned_rows": assigned_count,
        "assigned_needs_review_rows": needs_review_count,
        "failed_rows": failed_count,
        "status_counts": dict(status_counts),
        "reason_counts": dict(reason_counts),
        "component_fast_path_requested": bool(use_component_fast_path),
        "component_fast_path_rows": int(fast_path_rows.size),
        "distance_split_rows": int(fallback_rows.size),
        "ellipse_measurement_requested": bool(measure_ellipses),
        "minimum_component_area_px_by_name": dict(minimum_area_by_name),
        "below_model_supported_area_rows_by_component": {
            component_name: int(np.count_nonzero(support_rejected[component_name]))
            for component_name in EYE_COMPONENTS
        },
    }
    return EyesUnionAssignmentResult(
        masks={"eye_left": left_masks, "eye_right": right_masks},
        reason_labels=reason_labels,
        assignment_status=assignment_status,
        summary=summary,
        phase_seconds=phase_seconds,
        eye_geometry={
            "ellipse_params": ellipse_params,
            "ellipse_success": ellipse_success,
            "centroids": centroids,
            "contours": contours,
        },
    )


SPLIT_MODE_NONE = 0
SPLIT_MODE_EYE_COMPONENTS = 1
SPLIT_MODE_BODY_MIDLINE = 2
MIDLINE_AXIS_NONE = 0
MIDLINE_AXIS_SWIM_BLADDER_MASK = 1
MIDLINE_AXIS_KEYPOINT_HEADING = 2
MIDLINE_AXIS_EYE_KEYPOINT_PAIR = 3
_MIDLINE_AXIS_TAGS = {
    MIDLINE_AXIS_SWIM_BLADDER_MASK: "midline_axis_swim_bladder_mask",
    MIDLINE_AXIS_KEYPOINT_HEADING: "midline_axis_keypoint_heading",
    MIDLINE_AXIS_EYE_KEYPOINT_PAIR: "midline_axis_eye_keypoint_pair",
}
_SPLIT_MODE_NAMES = {
    SPLIT_MODE_EYE_COMPONENTS: "eye_components",
    SPLIT_MODE_BODY_MIDLINE: "body_midline",
}


def eye_assignment_method_parameters(
    method: str,
    *,
    minimum_pair_area_ratio: float = DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO,
    label_minimum_abs_cosine: float = DEFAULT_LABEL_MINIMUM_ABS_COSINE,
) -> dict[str, object]:
    """Return the effective scientific parameters recorded for ``method``.

    The keypoint-distance method has no recorded parameters (its historical
    provenance never carried any), so it returns an empty mapping.
    """

    if method == EYES_UNION_ASSIGNMENT_METHOD:
        return {}
    if method != EYES_UNION_COMPONENT_ASSIGNMENT_METHOD:
        raise ValueError(
            f"Unknown eyes_union assignment method {method!r}; expected one of "
            f"{EYES_UNION_ASSIGNMENT_METHODS!r}."
        )
    ratio = float(minimum_pair_area_ratio)
    if not np.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        raise ValueError("minimum_pair_area_ratio must be in (0, 1].")
    cosine = float(label_minimum_abs_cosine)
    if not np.isfinite(cosine) or not 0.0 <= cosine < 1.0:
        raise ValueError("label_minimum_abs_cosine must be in [0, 1).")
    return {
        "component_connectivity": 8,
        "minimum_component_area_px": DEFAULT_EYE_COMPONENT_MINIMUM_AREA_PX,
        "minimum_pair_area_ratio": ratio,
        "pair_below_minimum_area_ratio": "keep_both_components_whole_and_tag",
        "single_component_split": "body_midline_through_component_pixel_centroid",
        "midline_axis_source_order": list(MIDLINE_AXIS_SOURCE_ORDER),
        "left_right_label_source": (
            "sign_of_cosine_between_component_centroid_axis_and_eye_keypoint_axis"
        ),
        "left_right_label_minimum_abs_cosine": cosine,
        "label_below_minimum_abs_cosine": "fail_row_ambiguous_component_naming",
        "label_geometry_check": (
            "left_axis(swim_bladder_mask_forward)_side_of_eye_left_component"
        ),
    }


def _unit_vector(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.hypot(float(vector[0]), float(vector[1])))
    if not np.isfinite(norm) or norm <= _AXIS_EPS:
        return None
    return np.asarray(vector, dtype=np.float64) / norm


def assign_eyes_union_components_to_lr(
    union_masks: np.ndarray,
    *,
    keypoints_roi: np.ndarray,
    keypoint_success: np.ndarray,
    eye_keypoint_indices: tuple[int, int],
    swim_bladder_masks: np.ndarray | None = None,
    swim_bladder_keypoint_index: int | None = None,
    minimum_pair_area_ratio: float = DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO,
    label_minimum_abs_cosine: float = DEFAULT_LABEL_MINIMUM_ABS_COSINE,
    measure_ellipses: bool = True,
    minimum_component_area_px_by_name: Mapping[str, int] | None = None,
) -> EyesUnionAssignmentResult:
    """Assign ``eyes_union`` masks to left/right eyes by connected component.

    Method ``subject_eyes_union_component_assignment_v1``:

    * Components below ``DEFAULT_EYE_COMPONENT_MINIMUM_AREA_PX`` are debris
      (tagged ``eyes_union_debris_discarded``).  Of the rest, the two largest
      are the two eyes, kept whole; extra components are dropped and tagged.
      When the smaller of the two has less than ``minimum_pair_area_ratio`` of
      the larger's area it is still kept whole (tag
      ``eye_pair_small_component_kept_whole``) and left to the
      ``minimum_component_area_px_by_name`` support rule.
    * A single component is a merged eye pair and is split along the body
      midline through its pixel centroid.  The midline direction comes from the
      swim-bladder mask centroid to the union centroid when a swim-bladder mask
      is supplied and non-empty for the row; otherwise from the swim-bladder
      keypoint to the eye-keypoint midpoint (when its index is supplied);
      otherwise perpendicular to the eye-keypoint pair.  The row is tagged with
      the axis source used.
    * Eye keypoint positions are used only for the discrete left/right choice:
      the sign of the cosine between the component-centroid axis (first minus
      second) and the eye-keypoint axis (left minus right).  When its absolute
      value is below ``label_minimum_abs_cosine`` (or either axis is
      degenerate) the row fails with ``failed_ambiguous_component_naming``.

    Rows without usable eye keypoints keep the keypoint-distance method's
    failure statuses and tags.  ``assignment_metrics`` carries per-row
    consistency measurements (keypoint-to-component distances, LR area against
    union area, split mode, midline-axis source, label/geometry disagreement).
    """

    parameters = eye_assignment_method_parameters(
        EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
        minimum_pair_area_ratio=minimum_pair_area_ratio,
        label_minimum_abs_cosine=label_minimum_abs_cosine,
    )
    ratio = float(parameters["minimum_pair_area_ratio"])
    minimum_abs_cosine = float(parameters["left_right_label_minimum_abs_cosine"])
    minimum_component_area = int(parameters["minimum_component_area_px"])
    union = np.asarray(union_masks, dtype=np.uint8)
    if union.ndim != 3:
        raise ValueError(
            f"eyes_union masks must have shape (N,H,W), got {tuple(union.shape)}."
        )
    total_rows, height, width = (int(value) for value in union.shape)
    minimum_area_by_name: dict[str, int] = {}
    for name, value in dict(minimum_component_area_px_by_name or {}).items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError("Eye component-area minima must be positive integers.")
        minimum_area_by_name[str(name)] = int(value)
    if set(minimum_area_by_name) - set(EYE_COMPONENTS):
        raise ValueError(
            "Eye component-area minima may only name eye_left and eye_right."
        )
    if any(value <= 0 for value in minimum_area_by_name.values()):
        raise ValueError("Eye component-area minima must be positive integers.")

    keypoints = np.asarray(keypoints_roi, dtype=np.float32)
    if (
        keypoints.ndim != 3
        or int(keypoints.shape[0]) != total_rows
        or int(keypoints.shape[2]) < 2
    ):
        raise ValueError(
            "keypoints_roi must have shape (N,K,>=2) and match eyes_union rows; "
            f"got {tuple(keypoints.shape)} for {total_rows} rows."
        )
    success = np.asarray(keypoint_success, dtype=bool).reshape(-1)
    if int(success.shape[0]) != total_rows:
        raise ValueError(
            f"keypoint_success row count {int(success.shape[0])} does not match eyes_union rows {total_rows}."
        )
    left_idx, right_idx = int(eye_keypoint_indices[0]), int(eye_keypoint_indices[1])
    if left_idx >= int(keypoints.shape[1]) or right_idx >= int(keypoints.shape[1]):
        raise ValueError(
            f"eye keypoint indices {eye_keypoint_indices!r} exceed keypoints_roi shape {tuple(keypoints.shape)}."
        )
    bladder_kp_idx: int | None = None
    if swim_bladder_keypoint_index is not None:
        bladder_kp_idx = int(swim_bladder_keypoint_index)
        if not 0 <= bladder_kp_idx < int(keypoints.shape[1]):
            raise ValueError(
                f"swim_bladder keypoint index {bladder_kp_idx} exceeds keypoints_roi shape {tuple(keypoints.shape)}."
            )
    bladder_masks: np.ndarray | None = None
    if swim_bladder_masks is not None:
        bladder_masks = np.asarray(swim_bladder_masks, dtype=np.uint8) > 0
        if bladder_masks.shape != union.shape:
            raise ValueError(
                "swim_bladder_masks must match eyes_union shape; got "
                f"{tuple(bladder_masks.shape)} for {tuple(union.shape)}."
            )

    left_masks = np.zeros((total_rows, height, width), dtype=np.uint8)
    right_masks = np.zeros((total_rows, height, width), dtype=np.uint8)
    reason_labels = {
        "eye_left": np.empty((total_rows,), dtype=object),
        "eye_right": np.empty((total_rows,), dtype=object),
    }
    assignment_status = np.empty((total_rows,), dtype=object)
    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    phase_seconds: dict[str, float] = {}
    ellipse_params = np.full((total_rows, 2, 5), np.nan, dtype=np.float32)
    ellipse_success = np.zeros((total_rows, 2), dtype=bool)
    centroids = np.full((total_rows, 2, 2), np.nan, dtype=np.float32)
    contours: dict[str, list[np.ndarray | None]] = {
        "eye_left": [None] * total_rows,
        "eye_right": [None] * total_rows,
    }
    support_rejected = {
        component_name: np.zeros((total_rows,), dtype=bool)
        for component_name in EYE_COMPONENTS
    }
    metrics = {
        "eye_left_keypoint_to_component_centroid_px": np.full(
            (total_rows,), np.nan, dtype=np.float32
        ),
        "eye_right_keypoint_to_component_centroid_px": np.full(
            (total_rows,), np.nan, dtype=np.float32
        ),
        "eye_pair_area_fraction_of_union": np.full(
            (total_rows,), np.nan, dtype=np.float32
        ),
        "split_mode": np.zeros((total_rows,), dtype=np.int8),
        "midline_axis_source": np.zeros((total_rows,), dtype=np.int8),
        "label_geometry_disagree": np.zeros((total_rows,), dtype=bool),
        "label_axis_abs_cosine": np.full((total_rows,), np.nan, dtype=np.float32),
        "small_component_kept_whole": np.zeros((total_rows,), dtype=bool),
        "label_ambiguous": np.zeros((total_rows,), dtype=bool),
    }

    union_bool = union > 0
    union_nonempty = np.any(union_bool, axis=(1, 2))
    left_points = np.asarray(keypoints[:, left_idx, :2], dtype=np.float64)
    right_points = np.asarray(keypoints[:, right_idx, :2], dtype=np.float64)
    left_valid = np.all(np.isfinite(left_points), axis=1)
    right_valid = np.all(np.isfinite(right_points), axis=1)
    coincident = np.all(np.isclose(left_points, right_points, atol=1e-3), axis=1)

    for row_idx in range(total_rows):
        tags = ["assigned_from_eyes_union"]
        status = "assigned"
        if not bool(union_nonempty[row_idx]):
            tags.append("eyes_union_empty")
            status = "failed_empty_union"
        elif not bool(success[row_idx]):
            tags.append("keypoint_fail")
            status = "failed_keypoint_status"
        elif not bool(left_valid[row_idx]) or not bool(right_valid[row_idx]):
            tags.append("missing_eye_keypoints")
            status = "failed_missing_eye_keypoints"
        elif bool(coincident[row_idx]):
            tags.append("coincident_eye_keypoints")
            status = "failed_coincident_eye_keypoints"
        else:
            phase_start = time.perf_counter()
            eye_left_kp = left_points[row_idx]
            eye_right_kp = right_points[row_idx]
            labels, component_count = _connected_component_labels(union_bool[row_idx])
            areas = np.bincount(labels.reshape(-1), minlength=component_count + 1)[1:]
            kept_labels = np.flatnonzero(areas >= minimum_component_area) + 1
            if int(kept_labels.size) < component_count:
                tags.append("eyes_union_debris_discarded")
            if int(kept_labels.size) == 0:
                # Only sub-floor debris: split the largest fragment as before.
                kept_labels = np.asarray([int(np.argmax(areas)) + 1])
            # Largest first; ties keep the lower label (stable sort).
            order = kept_labels[np.argsort(-areas[kept_labels - 1], kind="stable")]
            if int(order.size) > 2:
                tags.append("eyes_union_extra_components_ignored")
            two_eyes = bool(order.size >= 2)
            if two_eyes:
                first = labels == int(order[0])
                second = labels == int(order[1])
                if float(areas[order[1] - 1]) < ratio * float(areas[order[0] - 1]):
                    metrics["small_component_kept_whole"][row_idx] = True
                    tags.append("eye_pair_small_component_kept_whole")
                reference_xy = 0.5 * (
                    _mask_pixel_centroid(first).astype(np.float64)
                    + _mask_pixel_centroid(second).astype(np.float64)
                )
            else:
                merged = labels == int(order[0])
                reference_xy = _mask_pixel_centroid(merged).astype(np.float64)

            mask_forward: np.ndarray | None = None
            if bladder_masks is not None and bool(np.any(bladder_masks[row_idx])):
                bladder_xy = _mask_pixel_centroid(bladder_masks[row_idx]).astype(
                    np.float64
                )
                mask_forward = _unit_vector(reference_xy - bladder_xy)

            split_ok = True
            if two_eyes:
                metrics["split_mode"][row_idx] = SPLIT_MODE_EYE_COMPONENTS
                tags.append("split_by_eye_components")
            else:
                axis: np.ndarray | None = None
                axis_source = MIDLINE_AXIS_NONE
                if mask_forward is not None:
                    axis = mask_forward
                    axis_source = MIDLINE_AXIS_SWIM_BLADDER_MASK
                if axis is None and bladder_kp_idx is not None:
                    bladder_kp = keypoints[row_idx, bladder_kp_idx, :2].astype(
                        np.float64
                    )
                    if bool(np.all(np.isfinite(bladder_kp))):
                        axis = _unit_vector(
                            0.5 * (eye_left_kp + eye_right_kp) - bladder_kp
                        )
                        if axis is not None:
                            axis_source = MIDLINE_AXIS_KEYPOINT_HEADING
                if axis is None:
                    lateral = _unit_vector(eye_left_kp - eye_right_kp)
                    if lateral is not None:
                        axis = np.asarray([lateral[1], -lateral[0]], dtype=np.float64)
                        axis_source = MIDLINE_AXIS_EYE_KEYPOINT_PAIR
                metrics["split_mode"][row_idx] = SPLIT_MODE_BODY_MIDLINE
                metrics["midline_axis_source"][row_idx] = axis_source
                if axis is None:
                    tags.append("midline_axis_unavailable")
                    status = "failed_midline_axis_unavailable"
                    split_ok = False
                else:
                    tags.append("split_by_body_midline")
                    tags.append(_MIDLINE_AXIS_TAGS[axis_source])
                    ys, xs = np.nonzero(merged)
                    side = axis[0] * (ys - reference_xy[1]) - axis[1] * (
                        xs - reference_xy[0]
                    )
                    first = np.zeros_like(merged)
                    second = np.zeros_like(merged)
                    positive = side > 0.0
                    first[ys[positive], xs[positive]] = True
                    second[ys[~positive], xs[~positive]] = True
            _add_phase(phase_seconds, "split_by_components", phase_start)

            if split_ok and (not bool(np.any(first)) or not bool(np.any(second))):
                tags.append("split_empty_component")
                status = "failed_empty_split_component"
                split_ok = False

            if split_ok:
                phase_start = time.perf_counter()
                c_first = _mask_pixel_centroid(first).astype(np.float64)
                c_second = _mask_pixel_centroid(second).astype(np.float64)
                component_axis = c_first - c_second
                keypoint_axis = eye_left_kp - eye_right_kp
                norms = float(np.linalg.norm(component_axis)) * float(
                    np.linalg.norm(keypoint_axis)
                )
                cosine = (
                    float(np.dot(component_axis, keypoint_axis)) / norms
                    if np.isfinite(norms) and norms > _AXIS_EPS
                    else float("nan")
                )
                metrics["label_axis_abs_cosine"][row_idx] = np.float32(abs(cosine))
                if not np.isfinite(cosine) or abs(cosine) < minimum_abs_cosine:
                    metrics["label_ambiguous"][row_idx] = True
                    tags.append("ambiguous_component_naming")
                    status = "failed_ambiguous_component_naming"
                    split_ok = False
                _add_phase(phase_seconds, "label_components", phase_start)

            if split_ok:
                phase_start = time.perf_counter()
                if cosine > 0.0:
                    selected_left, selected_right = first, second
                    c_left, c_right = c_first, c_second
                else:
                    selected_left, selected_right = second, first
                    c_left, c_right = c_second, c_first
                metrics["eye_left_keypoint_to_component_centroid_px"][row_idx] = (
                    np.float32(np.linalg.norm(c_left - eye_left_kp))
                )
                metrics["eye_right_keypoint_to_component_centroid_px"][row_idx] = (
                    np.float32(np.linalg.norm(c_right - eye_right_kp))
                )
                union_area = int(np.count_nonzero(union_bool[row_idx]))
                metrics["eye_pair_area_fraction_of_union"][row_idx] = np.float32(
                    float(
                        np.count_nonzero(selected_left)
                        + np.count_nonzero(selected_right)
                    )
                    / float(max(1, union_area))
                )
                if mask_forward is not None:
                    anatomical_left = np.asarray(
                        _left_axis(mask_forward[0], mask_forward[1]), dtype=np.float64
                    )
                    if float(np.dot(anatomical_left, c_left - c_right)) < 0.0:
                        metrics["label_geometry_disagree"][row_idx] = True
                        tags.append("eye_label_geometry_disagree")
                _add_phase(phase_seconds, "label_components", phase_start)

                left_masks[row_idx] = selected_left.astype(np.uint8, copy=False)
                right_masks[row_idx] = selected_right.astype(np.uint8, copy=False)
                left_minimum = minimum_area_by_name.get("eye_left")
                right_minimum = minimum_area_by_name.get("eye_right")
                support_rejected["eye_left"][row_idx] = bool(
                    left_minimum is not None
                    and int(np.count_nonzero(selected_left)) < int(left_minimum)
                )
                support_rejected["eye_right"][row_idx] = bool(
                    right_minimum is not None
                    and int(np.count_nonzero(selected_right)) < int(right_minimum)
                )
                if measure_ellipses:
                    phase_start = time.perf_counter()
                    for eye_idx, (component_name, suffix) in enumerate(
                        (("eye_left", "left"), ("eye_right", "right"))
                    ):
                        if bool(support_rejected[component_name][row_idx]):
                            continue
                        component_mask = (
                            left_masks[row_idx]
                            if component_name == "eye_left"
                            else right_masks[row_idx]
                        )
                        (
                            measured_success,
                            measured_ellipse,
                            measured_centroid,
                            measured_contour,
                            measured_failure,
                        ) = _measure_mask(component_mask)
                        ellipse_params[row_idx, eye_idx] = np.asarray(
                            measured_ellipse, dtype=np.float32
                        )
                        ellipse_success[row_idx, eye_idx] = bool(measured_success)
                        centroids[row_idx, eye_idx] = np.asarray(
                            measured_centroid, dtype=np.float32
                        )
                        contours[component_name][row_idx] = measured_contour
                        if not bool(measured_success):
                            tags.append(f"ellipse_fail_{suffix}")
                            if measured_failure:
                                tags.append(f"{measured_failure}_{suffix}")
                    _add_phase(phase_seconds, "measure_ellipse", phase_start)
                    if any(
                        bool(support_rejected[name][row_idx])
                        or not bool(ellipse_success[row_idx, eye_idx])
                        for eye_idx, name in enumerate(EYE_COMPONENTS)
                    ):
                        status = "assigned_needs_review"

        reason = _join_reason_tags(tags)
        assignment_status[row_idx] = status
        reason_labels["eye_left"][row_idx] = reason
        reason_labels["eye_right"][row_idx] = reason

    for eye_idx, component_name in enumerate(EYE_COMPONENTS):
        if minimum_area_by_name.get(component_name) is None:
            continue
        component_masks = left_masks if component_name == "eye_left" else right_masks
        for row_idx in np.flatnonzero(support_rejected[component_name]):
            component_masks[int(row_idx)] = 0
            reason_labels[component_name][int(row_idx)] = _join_reason_tags(
                [
                    str(reason_labels[component_name][int(row_idx)]),
                    "needs_review_below_model_supported_area",
                ]
            )
            ellipse_params[int(row_idx), eye_idx] = np.nan
            ellipse_success[int(row_idx), eye_idx] = False
            centroids[int(row_idx), eye_idx] = np.nan
            contours[component_name][int(row_idx)] = None

    for row_idx in range(total_rows):
        status = str(assignment_status[row_idx])
        if status in {"assigned", "assigned_needs_review"} and any(
            bool(support_rejected[name][row_idx]) for name in EYE_COMPONENTS
        ):
            status = (
                "assigned_needs_review"
                if bool(np.any(left_masks[row_idx])) or bool(np.any(right_masks[row_idx]))
                else "failed_below_model_supported_area"
            )
            assignment_status[row_idx] = status
        status_counts[status] += 1
        left_reason = str(reason_labels["eye_left"][row_idx])
        right_reason = str(reason_labels["eye_right"][row_idx])
        reason_key = (
            left_reason
            if left_reason == right_reason
            else f"eye_left={left_reason};eye_right={right_reason}"
        )
        reason_counts[reason_key] += 1

    assigned_count = int(status_counts.get("assigned", 0))
    needs_review_count = int(status_counts.get("assigned_needs_review", 0))
    split_mode = metrics["split_mode"]
    axis_source = metrics["midline_axis_source"]
    summary = {
        "assignment_method": EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
        "assignment_parameters": dict(parameters),
        "total_rows": total_rows,
        "assigned_rows": assigned_count,
        "assigned_needs_review_rows": needs_review_count,
        "failed_rows": int(total_rows - assigned_count - needs_review_count),
        "status_counts": dict(status_counts),
        "reason_counts": dict(reason_counts),
        "split_mode_rows": {
            name: int(np.count_nonzero(split_mode == code))
            for code, name in _SPLIT_MODE_NAMES.items()
        },
        "midline_axis_source_rows": {
            tag: int(np.count_nonzero(axis_source == code))
            for code, tag in _MIDLINE_AXIS_TAGS.items()
        },
        "label_geometry_disagree_rows": int(
            np.count_nonzero(metrics["label_geometry_disagree"])
        ),
        "small_component_kept_whole_rows": int(
            np.count_nonzero(metrics["small_component_kept_whole"])
        ),
        "ambiguous_component_naming_rows": int(
            np.count_nonzero(metrics["label_ambiguous"])
        ),
        "swim_bladder_masks_supplied": bladder_masks is not None,
        "swim_bladder_keypoint_index": bladder_kp_idx,
        "ellipse_measurement_requested": bool(measure_ellipses),
        "minimum_component_area_px_by_name": dict(minimum_area_by_name),
        "below_model_supported_area_rows_by_component": {
            component_name: int(np.count_nonzero(support_rejected[component_name]))
            for component_name in EYE_COMPONENTS
        },
    }
    return EyesUnionAssignmentResult(
        masks={"eye_left": left_masks, "eye_right": right_masks},
        reason_labels=reason_labels,
        assignment_status=assignment_status,
        summary=summary,
        phase_seconds=phase_seconds,
        eye_geometry={
            "ellipse_params": ellipse_params,
            "ellipse_success": ellipse_success,
            "centroids": centroids,
            "contours": contours,
        },
        assignment_metrics=metrics,
    )


# --------------------------------------------------------------------------
# Eye instances from a promptable model (no eyes_union, no keypoints needed)
#
# Design: docs/design/2026-12-20-sam3-mask-seeds/README.md, "Left and right
# eye".  A promptable model returns separate eye instance masks without a side.
# The side comes from the masks of the same row: heading runs from the swim
# bladder centroid (body centroid when the bladder is absent) to the midpoint
# of the two eye centroids, and the eye on the anatomical left of that heading
# (``heading_convention.left_axis``) is ``eye_left``.  Keypoints are never
# needed and never override; when given they are only compared.

# v2 (2026-12-23): three refusals for ambiguous geometry added after the v1
# ones (``eyes_overlap``, ``heading_too_short``, ``eyes_not_across_heading``);
# v1 assigned a side on such rows. Only scratch seeds used v1.
EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD = (
    "subject_eye_instances_mask_heading_assignment_v2"
)
EYE_INSTANCE_REFERENCE_SWIM_BLADDER = "swim_bladder_mask_centroid"
EYE_INSTANCE_REFERENCE_SUBJECT_BODY = "subject_body_mask_centroid"
EYE_INSTANCE_REFERENCE_ORDER = (
    EYE_INSTANCE_REFERENCE_SWIM_BLADDER,
    EYE_INSTANCE_REFERENCE_SUBJECT_BODY,
)
# Per-row refusal reasons.  The three count reasons are the seed stage's count
# vocabulary for the eye component; the geometric ones belong to this rule.
EYE_INSTANCE_REASON_NO_DETECTION = "no_detection"
EYE_INSTANCE_REASON_ONE_EYE_ONLY = "one_eye_only"
EYE_INSTANCE_REASON_TOO_MANY = "too_many_detections"
EYE_INSTANCE_REASON_COINCIDENT = "eyes_coincident"
EYE_INSTANCE_REASON_HEADING_UNDEFINED = "heading_undefined"
EYE_INSTANCE_REASON_ON_HEADING_AXIS = "eyes_on_heading_axis"
# The two eye masks overlap: two detections of one eye, or one eye and a mask
# over both.
EYE_INSTANCE_REASON_OVERLAP = "eyes_overlap"
# The reference centroid is too close to the eye midpoint, relative to the eye
# separation, for the heading to be trusted (a bladder centroid about 1 px
# ahead of the eye midpoint swapped the sides).
EYE_INSTANCE_REASON_HEADING_TOO_SHORT = "heading_too_short"
# The eye axis is too far from perpendicular to the heading.
EYE_INSTANCE_REASON_NOT_ACROSS_HEADING = "eyes_not_across_heading"
# The swim bladder reference lies ahead of the eyes: along the heading, the eye
# midpoint is not far enough ahead of the body centroid, so the heading points
# tailward (a false bladder ahead of the eyes flips the sides).
EYE_INSTANCE_REASON_NOT_AWAY_FROM_BODY = "heading_not_away_from_body"
EYE_INSTANCE_REASONS = (
    EYE_INSTANCE_REASON_NO_DETECTION,
    EYE_INSTANCE_REASON_ONE_EYE_ONLY,
    EYE_INSTANCE_REASON_TOO_MANY,
    EYE_INSTANCE_REASON_COINCIDENT,
    EYE_INSTANCE_REASON_HEADING_UNDEFINED,
    EYE_INSTANCE_REASON_ON_HEADING_AXIS,
    EYE_INSTANCE_REASON_OVERLAP,
    EYE_INSTANCE_REASON_HEADING_TOO_SHORT,
    EYE_INSTANCE_REASON_NOT_ACROSS_HEADING,
    EYE_INSTANCE_REASON_NOT_AWAY_FROM_BODY,
)
# Defaults of the three geometric limits. Measured basis (2026-12-23, pentimento
# 22_eye_rule_geometry.py): reviewed rows with a swim bladder (RedScare 200,
# sleepyfish 200, Batman 180) have heading/separation ratio >= 1.75 and eye-axis
# deviation <= 12 degrees, apart from one Batman row whose two reviewed eye
# masks are the same region (IoU 0.90); on 3,126 November dry-run seeds these
# limits refuse 5 rows, and eye IoU is 0 on all.
DEFAULT_EYES_OVERLAP_MAX_IOU = 0.05
DEFAULT_HEADING_MIN_SEPARATION_RATIO = 1.4
DEFAULT_EYE_AXIS_MAX_DEVIATION_DEG = 20.0
# Added 2026-12-23 (pentimento 23_eye_rule_body_direction.py): on reviewed rows
# with body, bladder and both eyes (n = 580) the lead is at least 0.67 (medians
# about 1.3 to 1.4); on 3,126 November dry-run seeds at least 0.65; a tailward
# heading gives a negative lead.
DEFAULT_HEADING_MIN_BODY_LEAD = 0.3
# Keypoint cross-check outcomes (stored, never acted on).
KEYPOINT_CHECK_NOT_REQUESTED = "not_requested"
KEYPOINT_CHECK_NOT_AVAILABLE = "not_available"
KEYPOINT_CHECK_NOT_APPLICABLE = "not_applicable"
KEYPOINT_CHECK_AGREE = "agree"
KEYPOINT_CHECK_DISAGREE = "disagree"
KEYPOINT_CHECK_UNDEFINED = "undefined"
KEYPOINT_CHECK_OUTCOMES = (
    KEYPOINT_CHECK_NOT_REQUESTED,
    KEYPOINT_CHECK_NOT_AVAILABLE,
    KEYPOINT_CHECK_NOT_APPLICABLE,
    KEYPOINT_CHECK_AGREE,
    KEYPOINT_CHECK_DISAGREE,
    KEYPOINT_CHECK_UNDEFINED,
)


@dataclass(frozen=True)
class EyeInstanceAssignment:
    """One row's side assignment for two unlabelled eye instance masks."""

    assigned: bool
    reason: str | None
    # Indices into the eye masks passed in; ``None`` when not assigned.
    left_index: int | None
    right_index: int | None
    # Which mask's centroid was the heading reference (``None`` when the row
    # was refused before a reference was needed, or none was available).
    reference: str | None
    body_fallback_used: bool
    keypoint_check: str
    source_channels: tuple[str, ...]


def eye_instance_assignment_parameters(
    *,
    eyes_overlap_max_iou: float = DEFAULT_EYES_OVERLAP_MAX_IOU,
    heading_min_separation_ratio: float = DEFAULT_HEADING_MIN_SEPARATION_RATIO,
    eye_axis_max_deviation_deg: float = DEFAULT_EYE_AXIS_MAX_DEVIATION_DEG,
    heading_min_body_lead: float = DEFAULT_HEADING_MIN_BODY_LEAD,
) -> dict[str, object]:
    """The provenance fields of ``subject_eye_instances_mask_heading_assignment_v2``."""

    return {
        "heading_min_body_lead": float(heading_min_body_lead),
        "body_lead_rule": (
            "with the swim bladder as reference and a non-empty body mask: heading_not_away_from_body "
            "if dot(heading, eye_midpoint - body_centroid) / |heading|^2 < heading_min_body_lead"
        ),
        "eyes_overlap_max_iou": float(eyes_overlap_max_iou),
        "heading_min_separation_ratio": float(heading_min_separation_ratio),
        "eye_axis_max_deviation_deg": float(eye_axis_max_deviation_deg),
        "geometric_limits_rule": (
            "after the v1 refusals: eyes_overlap if IoU(eye masks) > eyes_overlap_max_iou; "
            "heading_too_short if |midpoint - reference| / |eye separation| < heading_min_separation_ratio; "
            "eyes_not_across_heading if asin(|heading . eye_axis| / (|heading| |eye_axis|)) > "
            "eye_axis_max_deviation_deg"
        ),
        "assignment_method": EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD,
        "required_eye_instance_count": 2,
        "heading_reference_order": list(EYE_INSTANCE_REFERENCE_ORDER),
        "heading": "reference_mask_centroid_to_eye_centroid_midpoint",
        "centroid": "foreground_pixel_mean_xy",
        "left_rule": "dot(eye_centroid - midpoint, heading_convention.left_axis(heading)) > 0",
        "handedness": "forward_cross_left_negative_source_camera_xy",
        "keypoint_role": "cross_check_only_never_overrides",
        "keypoint_check_rule": (
            "sign of dot(eye_left_keypoint - eye_right_keypoint, "
            "assigned_left_centroid - assigned_right_centroid)"
        ),
        "refusal_reasons": list(EYE_INSTANCE_REASONS),
    }


def _foreground_centroid(mask: np.ndarray) -> np.ndarray | None:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"masks must be 2-D (H,W); got shape {tuple(array.shape)}.")
    if not np.any(array):
        return None
    return np.asarray(_mask_pixel_centroid(array > 0), dtype=np.float64)


def _finite_point(value: object | None) -> np.ndarray | None:
    if value is None:
        return None
    point = np.asarray(value, dtype=np.float64).reshape(-1)
    if point.shape[0] < 2 or not np.all(np.isfinite(point[:2])):
        return None
    return point[:2]


def assign_eye_instances_by_mask_heading(
    eye_masks: Sequence[np.ndarray],
    *,
    swim_bladder_mask: np.ndarray | None = None,
    body_mask: np.ndarray | None = None,
    eye_left_keypoint: object | None = None,
    eye_right_keypoint: object | None = None,
    eyes_overlap_max_iou: float = DEFAULT_EYES_OVERLAP_MAX_IOU,
    heading_min_separation_ratio: float = DEFAULT_HEADING_MIN_SEPARATION_RATIO,
    eye_axis_max_deviation_deg: float = DEFAULT_EYE_AXIS_MAX_DEVIATION_DEG,
    heading_min_body_lead: float = DEFAULT_HEADING_MIN_BODY_LEAD,
) -> EyeInstanceAssignment:
    """Name two eye instance masks left and right from the row's own masks.

    Method ``subject_eye_instances_mask_heading_assignment_v2``:

    * exactly two non-empty eye masks are required (``no_detection``,
      ``one_eye_only`` or ``too_many_detections`` otherwise);
    * the heading reference is the swim bladder mask centroid, or the body
      mask centroid when the bladder mask is absent or empty
      (``body_fallback_used``); neither gives ``heading_undefined``;
    * heading = reference centroid -> midpoint of the two eye centroids
      (``heading_undefined`` when the two coincide; ``eyes_coincident`` when
      the eye centroids coincide);
    * the eye whose centroid lies on ``left_axis(heading)`` from the midpoint
      is ``eye_left``. In image coordinates (y down) that is
      ``cross(heading, eye - midpoint) < 0``. An eye exactly on the heading
      line has no side (``eyes_on_heading_axis``);
    * then, for ambiguous geometry: ``eyes_overlap`` when the IoU of the two
      eye masks exceeds ``eyes_overlap_max_iou``; ``heading_too_short`` when
      ``|midpoint - reference| / |eye separation|`` is below
      ``heading_min_separation_ratio``; ``eyes_not_across_heading`` when the
      eye axis deviates from the perpendicular to the heading by more than
      ``eye_axis_max_deviation_deg`` degrees;
    * last, only when the swim bladder is the reference and a non-empty body
      mask is given: ``heading_not_away_from_body`` when
      ``dot(heading, midpoint - body_centroid) / |heading|^2`` (how far ahead
      of the body centroid the eye midpoint lies, in heading lengths) is below
      ``heading_min_body_lead``.

    Eye keypoints, when both are given and finite, are compared with the
    assignment and the outcome stored in ``keypoint_check``. They never change
    the assignment.
    """

    masks = [np.asarray(mask) for mask in eye_masks]
    for mask in masks:
        if mask.ndim != 2:
            raise ValueError(f"eye masks must be 2-D (H,W); got shape {tuple(mask.shape)}.")
        if not np.any(mask):
            raise ValueError("eye instance masks must be non-empty; drop empty detections first.")
    keypoints_requested = eye_left_keypoint is not None or eye_right_keypoint is not None
    refused_check = (
        KEYPOINT_CHECK_NOT_APPLICABLE if keypoints_requested else KEYPOINT_CHECK_NOT_REQUESTED
    )
    source_channels: list[str] = ["eye"]

    def refuse(reason: str, *, reference: str | None = None, fallback: bool = False):
        return EyeInstanceAssignment(
            assigned=False,
            reason=reason,
            left_index=None,
            right_index=None,
            reference=reference,
            body_fallback_used=fallback,
            keypoint_check=refused_check,
            source_channels=tuple(source_channels),
        )

    if len(masks) == 0:
        return refuse(EYE_INSTANCE_REASON_NO_DETECTION)
    if len(masks) == 1:
        return refuse(EYE_INSTANCE_REASON_ONE_EYE_ONLY)
    if len(masks) > 2:
        return refuse(EYE_INSTANCE_REASON_TOO_MANY)
    if masks[0].shape != masks[1].shape:
        raise ValueError("the two eye masks must have one shape.")
    for name, other in (("swim_bladder_mask", swim_bladder_mask), ("body_mask", body_mask)):
        if other is not None and np.asarray(other).shape != masks[0].shape:
            raise ValueError(f"{name} must have the eye masks' shape {masks[0].shape}.")

    reference: str | None = None
    reference_xy: np.ndarray | None = None
    fallback = False
    bladder_xy = _foreground_centroid(swim_bladder_mask) if swim_bladder_mask is not None else None
    if bladder_xy is not None:
        reference, reference_xy = EYE_INSTANCE_REFERENCE_SWIM_BLADDER, bladder_xy
        source_channels.append("swim_bladder")
    else:
        body_xy = _foreground_centroid(body_mask) if body_mask is not None else None
        if body_xy is not None:
            reference, reference_xy = EYE_INSTANCE_REFERENCE_SUBJECT_BODY, body_xy
            fallback = True
            source_channels.append("subject_body")
    if reference_xy is None:
        return refuse(EYE_INSTANCE_REASON_HEADING_UNDEFINED)

    first = _foreground_centroid(masks[0])
    second = _foreground_centroid(masks[1])
    assert first is not None and second is not None  # non-empty checked above
    separation = second - first
    if float(np.hypot(separation[0], separation[1])) <= _AXIS_EPS:
        return refuse(EYE_INSTANCE_REASON_COINCIDENT, reference=reference, fallback=fallback)
    midpoint = (first + second) / 2.0
    heading = midpoint - reference_xy
    heading_norm = float(np.hypot(heading[0], heading[1]))
    if not np.isfinite(heading_norm) or heading_norm <= _AXIS_EPS:
        return refuse(EYE_INSTANCE_REASON_HEADING_UNDEFINED, reference=reference, fallback=fallback)
    left_x, left_y = _left_axis(heading[0], heading[1])
    offset = first - midpoint
    side = float(offset[0] * float(left_x) + offset[1] * float(left_y))
    offset_norm = float(np.hypot(offset[0], offset[1]))
    if abs(side) <= _AXIS_EPS * heading_norm * offset_norm:
        return refuse(EYE_INSTANCE_REASON_ON_HEADING_AXIS, reference=reference, fallback=fallback)
    first_mask, second_mask = masks[0] > 0, masks[1] > 0
    union = int(np.count_nonzero(first_mask | second_mask))
    iou = float(np.count_nonzero(first_mask & second_mask)) / float(union) if union else 0.0
    if iou > float(eyes_overlap_max_iou):
        return refuse(EYE_INSTANCE_REASON_OVERLAP, reference=reference, fallback=fallback)
    separation_norm = float(np.hypot(separation[0], separation[1]))
    if heading_norm / separation_norm < float(heading_min_separation_ratio):
        return refuse(EYE_INSTANCE_REASON_HEADING_TOO_SHORT, reference=reference, fallback=fallback)
    along = abs(float(np.dot(heading, separation))) / (heading_norm * separation_norm)
    if float(np.degrees(np.arcsin(min(1.0, along)))) > float(eye_axis_max_deviation_deg):
        return refuse(EYE_INSTANCE_REASON_NOT_ACROSS_HEADING, reference=reference, fallback=fallback)
    if reference == EYE_INSTANCE_REFERENCE_SWIM_BLADDER and body_mask is not None:
        body_xy = _foreground_centroid(body_mask)
        if body_xy is not None:
            lead = float(np.dot(heading, midpoint - body_xy)) / (heading_norm * heading_norm)
            if lead < float(heading_min_body_lead):
                return refuse(EYE_INSTANCE_REASON_NOT_AWAY_FROM_BODY, reference=reference, fallback=fallback)
    left_index, right_index = (0, 1) if side > 0 else (1, 0)

    keypoint_check = KEYPOINT_CHECK_NOT_REQUESTED
    if keypoints_requested:
        left_kp = _finite_point(eye_left_keypoint)
        right_kp = _finite_point(eye_right_keypoint)
        if left_kp is None or right_kp is None:
            keypoint_check = KEYPOINT_CHECK_NOT_AVAILABLE
        else:
            centroids = (first, second)
            mask_axis = centroids[left_index] - centroids[right_index]
            keypoint_axis = left_kp - right_kp
            agreement = float(np.dot(mask_axis, keypoint_axis))
            if float(np.hypot(keypoint_axis[0], keypoint_axis[1])) <= _AXIS_EPS or agreement == 0.0:
                keypoint_check = KEYPOINT_CHECK_UNDEFINED
            elif agreement > 0.0:
                keypoint_check = KEYPOINT_CHECK_AGREE
            else:
                keypoint_check = KEYPOINT_CHECK_DISAGREE

    return EyeInstanceAssignment(
        assigned=True,
        reason=None,
        left_index=left_index,
        right_index=right_index,
        reference=reference,
        body_fallback_used=fallback,
        keypoint_check=keypoint_check,
        source_channels=tuple(source_channels),
    )


__all__ = [
    "DEFAULT_EYE_COMPONENT_MINIMUM_AREA_PX",
    "DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO",
    "DEFAULT_LABEL_MINIMUM_ABS_COSINE",
    "EYE_COMPONENTS",
    "EYES_UNION_ASSIGNMENT_METHOD",
    "EYES_UNION_ASSIGNMENT_METHODS",
    "EYES_UNION_COMPONENT_ASSIGNMENT_METHOD",
    "DEFAULT_EYE_AXIS_MAX_DEVIATION_DEG",
    "DEFAULT_HEADING_MIN_BODY_LEAD",
    "DEFAULT_EYES_OVERLAP_MAX_IOU",
    "DEFAULT_HEADING_MIN_SEPARATION_RATIO",
    "EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD",
    "EYE_INSTANCE_REASONS",
    "EYE_INSTANCE_REFERENCE_ORDER",
    "EyeInstanceAssignment",
    "EyesUnionAssignmentResult",
    "KEYPOINT_CHECK_OUTCOMES",
    "assign_eye_instances_by_mask_heading",
    "assign_eyes_union_components_to_lr",
    "assign_eyes_union_to_lr",
    "eye_assignment_method_parameters",
    "eye_instance_assignment_parameters",
    "reconcile_keypoint_mask_row_identity",
]
