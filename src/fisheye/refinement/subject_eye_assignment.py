"""Assign raw union eye masks into canonical left/right subject-mask components."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import time
from typing import Mapping

import numpy as np

from ..shared.mask_geometry import measure_mask_ellipse as _measure_mask
from ..shared.mask_geometry import (
    connected_component_labels as _connected_component_labels,
)
from ..shared.mask_geometry import (
    select_component_near_point as _select_component_near_point,
)
from .subject_mask_finalization import default_eyes_union_policy

EYES_UNION_ASSIGNMENT_METHOD = "subject_eyes_union_keypoint_assignment_v1"
WHOLE_COMPONENT_ASSIGNMENT_METHOD = (
    "subject_eyes_union_whole_component_assignment_v1"
)
SPLIT_POLICY_BISECTOR = "bisector"
SPLIT_POLICY_WHOLE_COMPONENTS = "whole_components"
SPLIT_POLICIES = (SPLIT_POLICY_BISECTOR, SPLIT_POLICY_WHOLE_COMPONENTS)
SPLIT_MODE_NONE = 0
SPLIT_MODE_WHOLE_COMPONENTS = 1
SPLIT_MODE_BISECTOR = 2
COMPONENT_NAMING_MIN_ABS_COS = 0.2
EYE_COMPONENTS = ("eye_left", "eye_right")
_HALFPLANE_EXACT_BOUNDARY_EPS = np.float32(0.25)


@dataclass(frozen=True)
class EyesUnionAssignmentResult:
    masks: Mapping[str, np.ndarray]
    reason_labels: Mapping[str, np.ndarray]
    assignment_status: np.ndarray
    summary: dict[str, object]
    phase_seconds: Mapping[str, float]
    eye_geometry: Mapping[str, object]
    # Per row: 0 = failed before any split; 1 = two components kept whole by
    # ``whole_components``; 2 = went through the nearest-keypoint split
    # (including the component fast path), whether or not the split succeeded.
    split_mode: np.ndarray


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


def _assign_whole_components_row(
    union_row: np.ndarray,
    eye_left: np.ndarray,
    eye_right: np.ndarray,
) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    """Return ``(component_count, left_mask, right_mask)`` for one union mask.

    Components below the eyes-union minimum area are ignored. The two largest
    of the rest are kept whole, so a third component larger than an eye
    replaces that eye; ties in pixel count go to the lower label. Both masks
    are None when fewer than two components remain or the naming is ambiguous.
    """

    labels, label_total = _connected_component_labels(union_row)
    areas = np.bincount(labels.ravel(), minlength=label_total + 1)[1:]
    minimum_area = default_eyes_union_policy().min_component_area_px
    kept_labels = np.flatnonzero(areas >= minimum_area) + 1
    component_count = int(kept_labels.size)
    if component_count < 2:
        return component_count, None, None
    order = np.argsort(-areas[kept_labels - 1], kind="stable")
    first, second = (int(kept_labels[i]) for i in order[:2])
    mask_first = labels == first
    mask_second = labels == second
    ys_first, xs_first = np.nonzero(mask_first)
    ys_second, xs_second = np.nonzero(mask_second)
    component_axis = np.array(
        [xs_first.mean() - xs_second.mean(), ys_first.mean() - ys_second.mean()]
    )
    eye_axis = np.asarray(eye_left, dtype=np.float64) - np.asarray(
        eye_right, dtype=np.float64
    )
    component_norm = float(np.linalg.norm(component_axis))
    if component_norm < 1e-9:
        return component_count, None, None
    cosine = float(
        np.dot(component_axis, eye_axis) / (component_norm * np.linalg.norm(eye_axis))
    )
    if cosine >= COMPONENT_NAMING_MIN_ABS_COS:
        return component_count, mask_first, mask_second
    if cosine <= -COMPONENT_NAMING_MIN_ABS_COS:
        return component_count, mask_second, mask_first
    return component_count, None, None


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
    split_policy: str = SPLIT_POLICY_BISECTOR,
) -> EyesUnionAssignmentResult:
    """Convert raw ``eyes_union`` masks into canonical LR eye component masks.

    The assignment is intentionally fail-closed: anatomical identity requires
    valid left/right eye keypoints. Failed rows emit empty LR masks plus reason
    labels so finalization can still create a reviewable refined run without
    pretending those rows are valid.

    ``measure_ellipses=False`` is a diagnostic/benchmark mode for evaluating a
    possible future contract where left/right assignment is separated from
    ellipse-shape QC. Production callers should keep the default.

    ``split_policy`` is ``"bisector"`` (default) or ``"whole_components"``; see
    ``docs/refined_subject_masks_runs_contract.md``.
    """

    if split_policy not in SPLIT_POLICIES:
        raise ValueError(
            f"split_policy must be one of {SPLIT_POLICIES!r}, got {split_policy!r}."
        )
    whole_policy = split_policy == SPLIT_POLICY_WHOLE_COMPONENTS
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
    whole_mask = np.zeros((total_rows,), dtype=bool)
    ambiguous_mask = np.zeros((total_rows,), dtype=bool)
    extra_component_mask = np.zeros((total_rows,), dtype=bool)
    if whole_policy:
        whole_phase_start = time.perf_counter()
        for row_idx in candidate_rows:
            component_count, whole_left, whole_right = _assign_whole_components_row(
                union_bool[row_idx], left_points[row_idx], right_points[row_idx]
            )
            if component_count < 2:
                continue
            if whole_left is None:
                ambiguous_mask[row_idx] = True
                continue
            whole_mask[row_idx] = True
            extra_component_mask[row_idx] = component_count > 2
            left_masks[row_idx] = whole_left
            right_masks[row_idx] = whole_right
        candidate_rows = candidate_rows[
            ~(whole_mask[candidate_rows] | ambiguous_mask[candidate_rows])
        ]
        _add_phase(phase_seconds, "whole_components", whole_phase_start)
        phase_start = time.perf_counter()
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
            elif bool(ambiguous_mask[row_idx]):
                tags.append("ambiguous_component_naming")
                status = "failed_ambiguous_component_naming"
            else:
                if bool(fast_path_mask[row_idx]) or bool(whole_mask[row_idx]):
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
                    if bool(whole_mask[row_idx]):
                        tags.append("split_whole_components")
                        if bool(extra_component_mask[row_idx]):
                            tags.append("extra_component_dropped")
                    else:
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

    split_mode = np.full((total_rows,), SPLIT_MODE_NONE, dtype=np.int8)
    split_mode[whole_mask] = SPLIT_MODE_WHOLE_COMPONENTS
    split_mode[candidate_rows] = SPLIT_MODE_BISECTOR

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
        "assignment_method": (
            WHOLE_COMPONENT_ASSIGNMENT_METHOD
            if whole_policy
            else EYES_UNION_ASSIGNMENT_METHOD
        ),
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
    if whole_policy:
        summary["split_policy"] = split_policy
        summary["split_mode_counts"] = {
            str(code): int(np.count_nonzero(split_mode == code))
            for code in (
                SPLIT_MODE_NONE,
                SPLIT_MODE_WHOLE_COMPONENTS,
                SPLIT_MODE_BISECTOR,
            )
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
        split_mode=split_mode,
    )


__all__ = [
    "EYE_COMPONENTS",
    "EYES_UNION_ASSIGNMENT_METHOD",
    "SPLIT_POLICIES",
    "WHOLE_COMPONENT_ASSIGNMENT_METHOD",
    "EyesUnionAssignmentResult",
    "assign_eyes_union_to_lr",
    "reconcile_keypoint_mask_row_identity",
]
