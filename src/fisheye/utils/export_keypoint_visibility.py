"""Which points of a merged keypoint export have no position, and why.

``fisheye.utils.export_keypoint_training_zarr`` writes
``keypoints_runs/<run>/keypoint_visibility`` beside the coordinates
(``fisheye.shared.zarr.merged_keypoint_visibility`` owns the values). The two
steps the exporter takes per source are here:

- :func:`read_source_not_visible_points` reads the source run's
  ``keypoint_origin`` and ``keypoint_origin_codes`` and tells the source
  record what it read or found absent;
- :func:`export_rows_with_visibility` turns the selected rows into the
  exported coordinates and visibility, or refuses the source and says which
  rows and why.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

from fisheye.shared.keypoint_origin import MANUAL_NOT_VISIBLE, MANUAL_NOT_VISIBLE_CODE
from fisheye.shared.zarr.merged_keypoint_visibility import (
    SOURCE_ORIGIN_ARRAY,
    SOURCE_ORIGIN_CODES_ATTR,
    VISIBILITY_NO_POSITION,
    box_floor_problem,
    declares_not_visible,
    exported_visibility,
    not_visible_points_from_origin,
    point_problems_of_full_rows,
    write_no_position,
)

MATERIALIZED_ORIGIN_STATE = (
    "A materialized pose-crop source keeps only rows with every point visible."
)


def read_source_not_visible_points(
    run_group: Any,
    *,
    run_path: str,
    reads: Any,
    store: Optional[str],
    rows: int,
    points: int,
    source_zarr: Path,
) -> Tuple[np.ndarray, str]:
    """The points of a source label run a person marked not visible, and what the run records.

    Returns a bool (rows, points) array and a sentence for refusal messages.
    ``reads`` (``KeypointSourceReads``) is told the origin array as read (per
    crop row, so it is digested at the rows exported), the
    ``keypoint_origin_codes`` attribute that decides whether marks count, or
    that the origin array was looked for and absent.
    """

    origin_path = f"{run_path}/{SOURCE_ORIGIN_ARRAY}"
    if SOURCE_ORIGIN_ARRAY not in run_group:
        reads.note_absent(origin_path, store=store)
        return (
            np.zeros((int(rows), int(points)), dtype=np.bool_),
            f"The source run {run_path} has no {SOURCE_ORIGIN_ARRAY} array.",
        )
    origin = reads.take(
        origin_path, run_group[SOURCE_ORIGIN_ARRAY][:], store=store, per_row=True
    )
    reads.note_attributes(
        run_path, run_group.attrs, (SOURCE_ORIGIN_CODES_ATTR,), store=store
    )
    codes = run_group.attrs.get(SOURCE_ORIGIN_CODES_ATTR)
    marked = not_visible_points_from_origin(
        origin,
        codes,
        rows=rows,
        points=points,
        where=f"{source_zarr}:{run_path}",
    )
    if declares_not_visible(codes):
        state = (
            f"The source run {run_path} declares {MANUAL_NOT_VISIBLE}; these points do "
            "not carry that mark."
        )
    else:
        state = (
            f"The source run {run_path} does not declare "
            f"{MANUAL_NOT_VISIBLE}={MANUAL_NOT_VISIBLE_CODE} in {SOURCE_ORIGIN_CODES_ATTR}."
        )
    return marked, state


def export_rows_with_visibility(
    keypoints: np.ndarray,
    *,
    marked: np.ndarray,
    box_only: np.ndarray,
    source_rows: np.ndarray,
    origin_state: str,
    source_zarr: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """The exported coordinates and visibility of one source's selected rows.

    ``keypoints`` (rows, points, 2) are the selected rows on the output
    canvas; ``marked`` (rows, points) their not-visible marks; ``box_only``
    (rows,) the rows exported without keypoints; ``source_rows`` each row's
    crop row in the source, for messages. Marked points and box-only rows get
    visibility 0; a marked point is stored empty (NaN) and a box-only row's
    points 0. A row that keeps its keypoints and cannot be exported refuses
    the whole source.
    """

    box_rows = np.asarray(box_only, dtype=np.bool_)
    full_rows = ~box_rows
    marks = np.asarray(marked, dtype=np.bool_).copy()
    problems = point_problems_of_full_rows(
        keypoints[full_rows],
        marks[full_rows],
        row_ids=np.asarray(source_rows)[full_rows],
        origin_state=origin_state,
    )
    if problems:
        raise ValueError(
            f"{source_zarr}: Cannot compute pose bbox: " + " ".join(problems)
        )
    out = np.array(keypoints, copy=True)
    visibility = exported_visibility(marks, box_rows)
    # Box-only rows keep their 0 coordinates, as before; a marked point of a
    # row that keeps its keypoints is stored empty (NaN).
    write_no_position(out, box_only_rows=box_rows, marked_points=marks)
    return out, visibility


def require_boxes_above_floor(
    boxes_xywhn: np.ndarray,
    *,
    visibility: np.ndarray,
    source_rows: np.ndarray,
    roi_h: int,
    roi_w: int,
    source_zarr: Path,
) -> None:
    """Refuse the source when a row with a marked point has a box under the floor.

    ``boxes_xywhn`` (rows, 4) and ``visibility`` (rows, points) are the rows
    exported with their keypoints; ``source_rows`` each row's crop row in the
    source. A row with every point placed is not held to the floor.
    """

    problem = box_floor_problem(
        boxes_xywhn,
        (np.asarray(visibility) == VISIBILITY_NO_POSITION).any(axis=1),
        row_ids=source_rows,
        roi_h=roi_h,
        roi_w=roi_w,
        row_name="source crop rows",
    )
    if problem is not None:
        raise ValueError(f"{source_zarr}: Cannot export this source: {problem}")


__all__ = [
    "MATERIALIZED_ORIGIN_STATE",
    "export_rows_with_visibility",
    "require_boxes_above_floor",
    "read_source_not_visible_points",
]
