"""Per-point visibility of a merged keypoint training export.

A merged keypoint export stores, beside the coordinates,
``keypoints_runs/<run>/keypoint_visibility``: uint8, shape (rows, points).

- ``2``: the point was placed. Its ``keypoints_roi`` x and y are the label.
- ``0``: the point has no position. Its ``keypoints_roi`` x and y are not a
  label. They take one of two forms, and no other:

  - a point a person marked not visible in the editor
    (``manual_not_visible`` in the source run's ``keypoint_origin``) is
    empty: x and y are NaN (``NOT_VISIBLE_COORDINATE``). A reader that does
    not know the array therefore cannot take it for a point at the crop's
    corner;
  - every point of a box-only row (``keypoint_box_only``) is 0
    (``BOX_ONLY_COORDINATE``), as it was before the array existed.

The box of a row with marked points is computed from its placed points. Such
a row has at least two of them, and its box is at least
``MIN_MARKED_ROW_BOX_SIDE_PX`` crop pixels wide and high: a thinner box gives
the trainer no target, so the row would train as background.

The two stored forms are chosen here and nowhere else
(:func:`write_no_position` writes them, :func:`visibility_errors` checks
them). Readers take a point's state from the visibility array, never from
its coordinates, and give a point with no position whatever value they need
(the loader a finite label with visibility 0, plots and measurements NaN).

An export written before the array existed carries none and reads as "every
point of a full row placed", which is what those exports hold. The array
arrived with storage version 4 (``palette.merged_keypoint_training``) and
legacy storage version 2 (``palette.legacy_merged_keypoint_training_storage``);
exports that declare those versions must carry it
(``fisheye.shared.zarr.merged_keypoint_training_storage`` owns the versions).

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
from fisheye.shared.zarr.merged_keypoint_training_storage import (
    FIRST_STORAGE_VERSION_WITH_KEYPOINT_VISIBILITY,
    declared_storage_version,
)

KEYPOINT_VISIBILITY_ARRAY = "keypoint_visibility"
VISIBILITY_PLACED = 2
VISIBILITY_NO_POSITION = 0
VISIBILITY_VALUES = (VISIBILITY_NO_POSITION, VISIBILITY_PLACED)
VISIBILITY_DTYPE = np.dtype(np.uint8)
# The stored x and y of a point with no position, in its two forms. This is
# the one place they are chosen; see write_no_position and visibility_errors.
# A point a person marked not visible is empty:
NOT_VISIBLE_COORDINATE = float("nan")
# Every point of a box-only row, the contract from before the array existed:
BOX_ONLY_COORDINATE = 0.0
# A full row's box is the envelope of its placed points; one point has none.
MIN_PLACED_POINTS = 2
# Smallest width and smallest height of the box of a row that has a point
# marked not visible. Unit: crop pixels at the stored crop scale, that is
# pixels of the export's ``roi_images`` (crops are padded, never resized).
# The box is the row's exported ``bbox_norm_coords``: the envelope of its
# placed points plus half its span. Rows with every point placed are not
# held to it. The value is the maintainer's to change.
MIN_MARKED_ROW_BOX_SIDE_PX = 8.0
KEYPOINT_VISIBILITY_SEMANTICS: Mapping[str, str] = {
    str(VISIBILITY_NO_POSITION): (
        "no_position_nan_where_marked_not_visible_0_on_box_only_rows"
    ),
    str(VISIBILITY_PLACED): "placed",
}
SOURCE_ORIGIN_ARRAY = "keypoint_origin"
SOURCE_ORIGIN_CODES_ATTR = "keypoint_origin_codes"


def write_no_position(
    keypoints: np.ndarray, *, box_only_rows: np.ndarray, marked_points: np.ndarray
) -> None:
    """Store, in place, the coordinates of points with no position.

    ``box_only_rows`` (rows,) get ``BOX_ONLY_COORDINATE`` at every point;
    ``marked_points`` (rows, points) of the other rows get
    ``NOT_VISIBLE_COORDINATE``.
    """

    box_rows = np.asarray(box_only_rows, dtype=np.bool_)
    marks = np.asarray(marked_points, dtype=np.bool_) & ~box_rows[:, None]
    if box_rows.any():
        keypoints[box_rows] = BOX_ONLY_COORDINATE
    if marks.any():
        keypoints[marks] = NOT_VISIBLE_COORDINATE


def box_sides_px(boxes_xywhn: np.ndarray, *, roi_h: int, roi_w: int) -> np.ndarray:
    """Width and height (N, 2), in crop pixels, of normalised (cx, cy, w, h) boxes."""

    boxes = np.asarray(boxes_xywhn, dtype=np.float64).reshape(-1, 4)
    return boxes[:, 2:4] * np.asarray([float(roi_w), float(roi_h)])


def box_below_floor(boxes_xywhn: np.ndarray, *, roi_h: int, roi_w: int) -> np.ndarray:
    """Per box (N,): whether its width or its height is under ``MIN_MARKED_ROW_BOX_SIDE_PX``."""

    return (
        box_sides_px(boxes_xywhn, roi_h=roi_h, roi_w=roi_w) < MIN_MARKED_ROW_BOX_SIDE_PX
    ).any(axis=1)


def box_floor_problem(
    boxes_xywhn: np.ndarray,
    marked_rows: np.ndarray,
    *,
    row_ids: np.ndarray,
    roi_h: int,
    roi_w: int,
    row_name: str,
) -> Optional[str]:
    """Why rows with a point without a position cannot be trained on for their box; None when they can.

    ``boxes_xywhn`` (N, 4) are the rows' boxes; ``marked_rows`` (N,) says
    which rows have a point without a position (rows with every point placed
    are not held to the floor); ``row_ids`` names each row in the message and
    ``row_name`` says what the ids are.
    """

    below = np.asarray(marked_rows, dtype=np.bool_) & box_below_floor(
        boxes_xywhn, roi_h=roi_h, roi_w=roi_w
    )
    if not below.any():
        return None
    sides = box_sides_px(boxes_xywhn, roi_h=roi_h, roi_w=roi_w)[below]
    smallest = sides[np.argmin(sides.min(axis=1))]
    return (
        f"{int(below.sum())} row(s) with points marked {MANUAL_NOT_VISIBLE} have a box "
        f"from their placed points smaller than {MIN_MARKED_ROW_BOX_SIDE_PX:g} px in width "
        f"or height ({row_name} {_listed(np.asarray(row_ids)[below])}; the smallest is "
        f"{smallest[0]:.2f} x {smallest[1]:.2f} px). The box is the envelope of the placed "
        "points plus half its span, in crop pixels. A box that thin gives the trainer no "
        "target and the row would train as background; mark the row unusable or correct "
        "it in the editor."
    )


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

    declared = declared_storage_version(storage_declaration)
    if declared is None:
        return False
    schema_id, version = declared
    return version >= int(FIRST_STORAGE_VERSION_WITH_KEYPOINT_VISIBILITY[schema_id])


def visibility_errors(
    visibility: Any,
    *,
    keypoints: np.ndarray,
    box_only: np.ndarray,
    boxes_xywhn: Optional[np.ndarray] = None,
    roi_hw: Optional[tuple[int, int]] = None,
) -> list[str]:
    """What is wrong with an exported ``keypoint_visibility``; empty when nothing is.

    Checks dtype, shape (rows, points) and values; that a placed point is
    finite; that a point with no position is stored in one of its two forms
    (0 at every point of a box-only row, NaN at a marked point of any other
    row); that box-only rows are all ``0``; that every other row with a ``0``
    keeps ``MIN_PLACED_POINTS`` placed points; and, given the rows' boxes and
    the crop size, that such a row's box is not under
    ``MIN_MARKED_ROW_BOX_SIDE_PX`` in width or height.

    A placed point may itself be at (0, 0), the corner of the crop, so
    coordinates of 0 alone do not make a point unplaced.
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
    if not np.isfinite(points[~no_position]).all():
        rows = np.flatnonzero((~no_position[..., None] & ~np.isfinite(points)).any(axis=(1, 2)))
        errors.append(
            f"{name} is 2 where keypoints_roi is not finite (rows {_listed(rows)})."
        )
    box_rows = np.asarray(box_only, dtype=np.bool_)
    if box_rows.shape == (values.shape[0],):
        # The two stored forms of a point with no position, and no other.
        on_box_row = no_position & box_rows[:, None]
        not_zero = on_box_row & ~(points == BOX_ONLY_COORDINATE).all(axis=2)
        if not_zero.any():
            errors.append(
                f"{name} is 0 on keypoint_box_only rows where keypoints_roi is not "
                f"{BOX_ONLY_COORDINATE:g} (rows {_listed(np.flatnonzero(not_zero.any(axis=1)))})."
            )
        marked = no_position & ~box_rows[:, None]
        not_empty = marked & ~np.isnan(points).all(axis=2)
        if not_empty.any():
            errors.append(
                f"{name} is 0 where keypoints_roi is not NaN, on rows that keep their "
                f"keypoints (rows {_listed(np.flatnonzero(not_empty.any(axis=1)))}). A point "
                "marked not visible is stored empty."
            )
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
        boxes = None if boxes_xywhn is None else np.asarray(boxes_xywhn)
        if boxes is not None and roi_hw is not None and boxes.shape == (values.shape[0], 4):
            problem = box_floor_problem(
                boxes,
                ~box_rows & no_position.any(axis=1),
                row_ids=np.arange(values.shape[0]),
                roi_h=int(roi_hw[0]),
                roi_w=int(roi_hw[1]),
                row_name="rows",
            )
            if problem is not None:
                errors.append(problem)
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

    For tools that plot or measure the coordinates and already skip NaN: no
    point without a position is then drawn or measured, in either stored form
    (a marked point is NaN already; the 0 of a box-only row's points would
    otherwise be a point at the crop's corner). A run without the array is
    returned unchanged.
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
    "MIN_MARKED_ROW_BOX_SIDE_PX",
    "MIN_PLACED_POINTS",
    "NOT_VISIBLE_COORDINATE",
    "SOURCE_ORIGIN_ARRAY",
    "SOURCE_ORIGIN_CODES_ATTR",
    "VISIBILITY_DTYPE",
    "VISIBILITY_NO_POSITION",
    "VISIBILITY_PLACED",
    "VISIBILITY_VALUES",
    "BOX_ONLY_COORDINATE",
    "box_below_floor",
    "box_floor_problem",
    "box_sides_px",
    "declares_not_visible",
    "exported_visibility",
    "keypoints_with_no_position_as_nan",
    "not_visible_points_from_origin",
    "point_problems_of_full_rows",
    "read_keypoint_visibility",
    "storage_requires_visibility",
    "visibility_errors",
    "write_no_position",
]
