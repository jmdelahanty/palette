"""Per-point visibility of a merged keypoint training export.

A merged keypoint export stores, beside the coordinates,
``keypoints_runs/<run>/keypoint_visibility``: uint8, shape (rows, points).

- ``2``: the point was placed. Its ``keypoints_roi`` x and y are the label.
- ``0``: the point has no position. Its ``keypoints_roi`` x and y are the
  placeholder ``0`` and are not a label.

A point is ``0`` in two cases only: every point of a box-only row
(``keypoint_box_only``), and a point a person marked not visible in the
editor (``manual_not_visible`` in the source run's ``keypoint_origin``). The
box of a row with marked points is computed from its placed points, and such
a row has at least two of them.

An export written before the array existed carries none and reads as "every
point of a full row placed", which is what those exports hold. The array
arrived with storage version 4 (``palette.merged_keypoint_training``) and
legacy storage version 2 (``palette.legacy_merged_keypoint_training_storage``);
exports that declare those versions must carry it.

This module owns the values, what a source run's ``keypoint_origin`` means
for them, the checks on an exported array, and the read used by tools that
plot or measure the coordinates. The exporter, its validator, the trainer's
loader and those tools import it, so the rule is written once.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from fisheye.shared.keypoint_origin import (
    MANUAL_NOT_VISIBLE,
    MANUAL_NOT_VISIBLE_CODE,
)

KEYPOINT_VISIBILITY_ARRAY = "keypoint_visibility"
VISIBILITY_PLACED = 2
VISIBILITY_NO_POSITION = 0
VISIBILITY_VALUES = (VISIBILITY_NO_POSITION, VISIBILITY_PLACED)
VISIBILITY_DTYPE = np.dtype(np.uint8)
# The stored x and y of a point with no position.
PLACEHOLDER_COORDINATE = 0.0
# A full row's box is the envelope of its placed points; one point has none.
MIN_PLACED_POINTS = 2
KEYPOINT_VISIBILITY_SEMANTICS: Mapping[str, str] = {
    str(VISIBILITY_NO_POSITION): "no_position_coordinates_are_placeholder_0",
    str(VISIBILITY_PLACED): "placed",
}
SOURCE_ORIGIN_ARRAY = "keypoint_origin"
SOURCE_ORIGIN_CODES_ATTR = "keypoint_origin_codes"
# Storage versions from which an export must carry the array.
STORAGE_VERSION_WITH_VISIBILITY = 4
LEGACY_STORAGE_SCHEMA_ID = "palette.legacy_merged_keypoint_training_storage"
LEGACY_STORAGE_VERSION_WITH_VISIBILITY = 2


def declares_not_visible(origin_codes: Any) -> bool:
    """Whether a run's ``keypoint_origin_codes`` declares ``manual_not_visible`` with the codebook's code."""

    return (
        isinstance(origin_codes, Mapping)
        and origin_codes.get(MANUAL_NOT_VISIBLE) == MANUAL_NOT_VISIBLE_CODE
    )


def not_visible_points_from_origin(
    origin: Optional[np.ndarray],
    origin_codes: Any,
    *,
    rows: int,
    points: int,
    where: str,
) -> np.ndarray:
    """Which points of a source run a person marked not visible: bool (rows, points).

    All false when the run has no ``keypoint_origin`` or does not declare
    ``manual_not_visible``. A run that declares the code must carry an origin
    array aligned (rows, points) with its keypoints.
    """

    marked = np.zeros((int(rows), int(points)), dtype=np.bool_)
    if origin is None or not declares_not_visible(origin_codes):
        return marked
    values = np.asarray(origin)
    if values.shape != marked.shape:
        raise ValueError(
            f"{where}: {SOURCE_ORIGIN_ARRAY} shape {tuple(values.shape)} is not "
            f"(rows, points) {marked.shape}; the not-visible marks cannot be read."
        )
    return values == MANUAL_NOT_VISIBLE_CODE


def _listed(rows: np.ndarray, limit: int = 20) -> str:
    values = [int(value) for value in np.asarray(rows).reshape(-1)]
    shown = ", ".join(str(value) for value in values[:limit])
    more = f", and {len(values) - limit} more" if len(values) > limit else ""
    return f"[{shown}{more}]"


def point_problems_of_full_rows(
    keypoints: np.ndarray,
    marked: np.ndarray,
    *,
    row_ids: np.ndarray,
    origin_state: str,
) -> list[str]:
    """Why rows that carry keypoint supervision cannot be exported; empty when they can.

    ``keypoints`` (rows, points, 2) and ``marked`` (rows, points) are the
    rows that are exported with their keypoints (not box-only rows);
    ``row_ids`` names each row in the messages (its source crop row);
    ``origin_state`` says what the source run records about not-visible marks.

    A point with no finite position is accepted only when a person marked it
    not visible. A marked point must not also carry coordinates. A row needs
    ``MIN_PLACED_POINTS`` placed points for a box.
    """

    values = np.asarray(keypoints)
    marks = np.asarray(marked, dtype=np.bool_)
    ids = np.asarray(row_ids)
    problems: list[str] = []
    if values.shape[0] == 0:
        return problems
    placed = np.isfinite(values).all(axis=2)
    unmarked = (~placed & ~marks).any(axis=1)
    if unmarked.any():
        problems.append(
            f"{int(unmarked.sum())} row(s) contain non-finite keypoints that are not marked "
            f"not visible (source crop rows {_listed(ids[unmarked])}). {origin_state} "
            f"Only a point marked {MANUAL_NOT_VISIBLE} in {SOURCE_ORIGIN_ARRAY} is exported "
            "without a position."
        )
    contradicted = (placed & marks).any(axis=1)
    if contradicted.any():
        problems.append(
            f"{int(contradicted.sum())} row(s) have a point marked {MANUAL_NOT_VISIBLE} that "
            f"also has coordinates (source crop rows {_listed(ids[contradicted])}). "
            "The mark and the coordinates disagree; correct the row in the editor."
        )
    # Only a row with a marked point can fall short; a row without one has
    # every point placed, whatever the skeleton's size.
    too_few = (
        marks.any(axis=1)
        & ((placed & ~marks).sum(axis=1) < MIN_PLACED_POINTS)
        & ~unmarked
    )
    if too_few.any():
        problems.append(
            f"{int(too_few.sum())} row(s) with points marked {MANUAL_NOT_VISIBLE} have fewer "
            f"than {MIN_PLACED_POINTS} placed points (source crop rows {_listed(ids[too_few])}). "
            "A box cannot be computed from fewer; mark the row unusable or place another point."
        )
    return problems


def exported_visibility(marked: np.ndarray, box_only: np.ndarray) -> np.ndarray:
    """The export's visibility rows: ``2`` placed, ``0`` for marked points and box-only rows."""

    visibility = np.where(
        np.asarray(marked, dtype=np.bool_), VISIBILITY_NO_POSITION, VISIBILITY_PLACED
    ).astype(VISIBILITY_DTYPE)
    visibility[np.asarray(box_only, dtype=np.bool_)] = VISIBILITY_NO_POSITION
    return visibility


def storage_requires_visibility(storage_declaration: Any) -> bool:
    """Whether ``training_export.storage`` declares a version that carries the array."""

    if not isinstance(storage_declaration, Mapping):
        return False
    try:
        version = int(storage_declaration.get("schema_version") or 0)
    except (TypeError, ValueError):
        return False
    schema_id = storage_declaration.get("schema_id")
    if schema_id == LEGACY_STORAGE_SCHEMA_ID:
        return version >= LEGACY_STORAGE_VERSION_WITH_VISIBILITY
    if schema_id == "palette.merged_keypoint_training":
        return version >= STORAGE_VERSION_WITH_VISIBILITY
    return False


def visibility_errors(
    visibility: Any,
    *,
    keypoints: np.ndarray,
    box_only: np.ndarray,
) -> list[str]:
    """What is wrong with an exported ``keypoint_visibility``; empty when nothing is.

    Checks dtype, shape (rows, points) and values; that a point with no
    position stores the placeholder and a placed point is finite; that
    box-only rows are all ``0``; and that every other row with a ``0`` keeps
    ``MIN_PLACED_POINTS`` placed points.

    A placed point may itself be at (0, 0), the corner of the crop, so the
    placeholder alone does not make a point unplaced.
    """

    values = np.asarray(visibility)
    points = np.asarray(keypoints)
    name = KEYPOINT_VISIBILITY_ARRAY
    if values.dtype != VISIBILITY_DTYPE:
        return [f"{name} must be uint8, got {values.dtype}."]
    if points.ndim != 3 or values.shape != tuple(points.shape[:2]):
        return [
            f"{name} must have shape (N,K) matching keypoints_roi "
            f"{tuple(points.shape[:2])}, got {tuple(values.shape)}."
        ]
    errors: list[str] = []
    other = sorted({int(v) for v in np.unique(values)} - set(VISIBILITY_VALUES))
    if other:
        return [f"{name} values must be 0 or 2, found {other}."]
    no_position = values == VISIBILITY_NO_POSITION
    if np.any(points[no_position] != PLACEHOLDER_COORDINATE):
        rows = np.flatnonzero((no_position[..., None] & (points != PLACEHOLDER_COORDINATE)).any(axis=(1, 2)))
        errors.append(
            f"{name} is 0 where keypoints_roi is not the placeholder 0 (rows {_listed(rows)})."
        )
    if not np.isfinite(points[~no_position]).all():
        rows = np.flatnonzero((~no_position[..., None] & ~np.isfinite(points)).any(axis=(1, 2)))
        errors.append(
            f"{name} is 2 where keypoints_roi is not finite (rows {_listed(rows)})."
        )
    box_rows = np.asarray(box_only, dtype=np.bool_)
    if box_rows.shape == (values.shape[0],):
        if np.any(values[box_rows] != VISIBILITY_NO_POSITION):
            errors.append(f"{name} must be 0 for every point of a keypoint_box_only row.")
        too_few = (
            ~box_rows
            & no_position.any(axis=1)
            & ((values == VISIBILITY_PLACED).sum(axis=1) < MIN_PLACED_POINTS)
        )
        if too_few.any():
            errors.append(
                f"{name} leaves fewer than {MIN_PLACED_POINTS} placed points on full rows "
                f"{_listed(np.flatnonzero(too_few))}."
            )
    return errors


def read_keypoint_visibility(
    keypoint_run: Any, *, rows: int, points: int, where: str
) -> Optional[np.ndarray]:
    """A keypoint run's ``keypoint_visibility`` (rows, points) uint8, or None when it has none.

    None means the run predates the array: every point of a full row is
    placed. A present array with another shape, dtype or value is refused.
    """

    if KEYPOINT_VISIBILITY_ARRAY not in keypoint_run:
        return None
    values = np.asarray(keypoint_run[KEYPOINT_VISIBILITY_ARRAY][:])
    if values.dtype != VISIBILITY_DTYPE or values.shape != (int(rows), int(points)):
        raise ValueError(
            f"{where}: {KEYPOINT_VISIBILITY_ARRAY} must be uint8 with shape "
            f"({int(rows)}, {int(points)}), got {values.dtype} {tuple(values.shape)}."
        )
    other = sorted({int(v) for v in np.unique(values)} - set(VISIBILITY_VALUES))
    if other:
        raise ValueError(
            f"{where}: {KEYPOINT_VISIBILITY_ARRAY} values must be 0 or 2, found {other}."
        )
    return values


def keypoints_with_no_position_as_nan(
    keypoint_run: Any, keypoints: np.ndarray, *, where: str
) -> np.ndarray:
    """``keypoints`` with NaN at the points ``keypoint_visibility`` says have no position.

    For tools that plot or measure the coordinates and already skip NaN: the
    placeholder ``0`` of an unplaced point is then not drawn or measured as a
    point at the crop's corner. A run without the array is returned unchanged.
    """

    values = np.asarray(keypoints)
    visibility = read_keypoint_visibility(
        keypoint_run, rows=int(values.shape[0]), points=int(values.shape[1]), where=where
    )
    if visibility is None:
        return values
    out = values.astype(values.dtype, copy=True)
    out[visibility == VISIBILITY_NO_POSITION] = np.nan
    return out


__all__ = [
    "KEYPOINT_VISIBILITY_ARRAY",
    "KEYPOINT_VISIBILITY_SEMANTICS",
    "LEGACY_STORAGE_SCHEMA_ID",
    "LEGACY_STORAGE_VERSION_WITH_VISIBILITY",
    "MIN_PLACED_POINTS",
    "PLACEHOLDER_COORDINATE",
    "SOURCE_ORIGIN_ARRAY",
    "SOURCE_ORIGIN_CODES_ATTR",
    "STORAGE_VERSION_WITH_VISIBILITY",
    "VISIBILITY_DTYPE",
    "VISIBILITY_NO_POSITION",
    "VISIBILITY_PLACED",
    "VISIBILITY_VALUES",
    "declares_not_visible",
    "exported_visibility",
    "keypoints_with_no_position_as_nan",
    "not_visible_points_from_origin",
    "point_problems_of_full_rows",
    "read_keypoint_visibility",
    "storage_requires_visibility",
    "visibility_errors",
]
