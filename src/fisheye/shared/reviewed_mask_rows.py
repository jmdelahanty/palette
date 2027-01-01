"""Reading a reviewed subject-mask run for boxes placed on a mask's centre.

``seed_refined_detect_from_keypoint_anchor --anchor-source masks`` centres a
box on the centre of a reviewed mask (``fisheye.training.mask_centroid_anchor``),
and ``derived_from_reviewed_masks`` accepts such a run on the masks' review
(``fisheye.shared.detect_review_basis``). Both must agree on which mask run
counts as reviewed, which of its rows are reviewed rows, and how the rows a
box was placed on are recorded. That is decided here, once, below the
training layer, so the basis check, the named-run admission, the training
export and the crop gate read the masks the same way the tool did.

- **The run** is one ``refined_subject_masks_runs/<run>``, named exactly. It
  must be complete, and the component must be approved by a person for
  training (``component_review_statuses``: state ``approved``, method
  ``manual``, intended use ``training`` or ``analysis_and_training``).
- **A reviewed row** is decided by
  ``fisheye.shared.subject_mask_seed_validity.refined_run_row_validity``, the
  mask training export's rule: in a run made from a mask seed a row counts
  where ``seed_valid`` or ``edit_applied``, or where a person marked the
  component absent (``marked_absent``); a run not made from a seed counts
  every row. A run's own ``target_valid_channels`` restricts further.
  Maintainer, 2026-12-24, asked whether an approved, unedited seed mask
  counts as a reviewed row for the rig detector's boxes: "yes".
- **The name of that rule**, recorded as ``mask_row_validity_rule``, is the
  one ``subject_mask_seed_validity`` itself reports for the run
  (``validity_export_rule`` of the run's marks, as the mask export records
  it): ``supervised_where_seed_valid_or_edit_applied`` for a seeded run that
  holds no absent mark, ``..._or_marked_absent`` for one that holds a mark on
  any component. No rule name is written out here. A marked row is a reviewed
  row with an empty mask, so it has no centre and gives no box; the name says
  by which rule the rows were told apart. The record keeps the name as what
  was true of the mask run when the boxes were placed. It is the run's name,
  not the component's, so a mark on another part changes it; the basis
  re-check therefore does not compare it, and compares the recorded rows
  themselves (``fisheye.shared.detect_review_basis``).
- **The rows used** are recorded with ``ROW_PIXEL_DIGEST_RULE`` digests of
  the component's pixels (``fisheye.shared.mask_row_pixel_digest``).
- **The centre rule** id is ``MASK_CENTROID_POINT_RULE``; the rule itself is
  ``fisheye.training.mask_tail_keypoints.mask_centroid_head_points``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.mask_row_pixel_digest import ROW_PIXEL_DIGEST_RULE
from fisheye.shared.subject_mask_seed_validity import (
    SeedValidityError,
    marked_absent_cells,
    marked_absent_matrix,
    refined_run_row_validity,
    validity_export_rule,
)
from fisheye.shared.zarr_run_completion import is_run_complete

MASK_FAMILY = "refined_subject_masks_runs"
# The components a box may be centred on. The swim bladder is the one asked
# for; another component is a new decision, not a default.
MASK_ANCHOR_COMPONENTS = ("swim_bladder",)
# The centre of a mask as a point: the mean of the foreground pixel indices
# plus 0.5 px (continuous crop pixels). Named here so that code below the
# training layer can check a record against it; the rule is implemented by
# fisheye.training.mask_tail_keypoints.mask_centroid_head_points, which
# imports this id as MASK_HEAD_POINT_METHOD.
MASK_CENTROID_POINT_RULE = "mask_pixel_centroid_plus_half_pixel_continuous_edge_v1"
UNRESTRICTED_VALIDITY_RULE = "every_row_of_a_run_not_made_from_a_mask_seed"
TARGET_VALID_RULE = "target_valid_channels"
_TRAINING_USES = {"training", "analysis_and_training"}


def _approved_for_training(status: Any) -> bool:
    return (
        isinstance(status, Mapping)
        and str(status.get("state") or "").strip().lower() == "approved"
        and str(status.get("method") or "").strip().lower() == "manual"
        and str(status.get("intended_use") or "").strip().lower() in _TRAINING_USES
    )


def _describe(status: Any) -> str:
    if not isinstance(status, Mapping):
        return "no review status"
    return (
        f"state {status.get('state') or 'none'}, method {status.get('method') or 'none'}, "
        f"intended use {status.get('intended_use') or 'none'}"
    )


def approved_mask_run(
    root: Any, mask_run: str, component: str, *, error: type[Exception]
) -> tuple[Any, list[str], dict[str, Any]]:
    """The run, its channel names and the component's review status, or refuse."""

    name = str(mask_run or "")
    if not name or name.startswith(".") or "/" in name:
        raise error("Name one refined subject-mask run exactly; a selector is not a run.")
    family = root.get(MASK_FAMILY)
    if family is None or name not in family:
        raise error(f"The store has no {MASK_FAMILY}/{name}.")
    mask = family[name]
    labels = [str(item) for item in mask.attrs.get("mask_labels") or []]
    if not labels or len(set(labels)) != len(labels) or not mask.attrs.get("label_schema_id"):
        raise error(f"{MASK_FAMILY}/{name} does not name its mask channels.")
    if component not in labels:
        raise error(f"{MASK_FAMILY}/{name} has no {component!r} channel; it has {labels}.")
    if not is_run_complete(mask, legacy_default=False):
        raise error(f"{MASK_FAMILY}/{name} is not a complete run.")
    reviews = mask.attrs.get("component_review_statuses")
    status = reviews.get(component) if isinstance(reviews, Mapping) else None
    if not _approved_for_training(status):
        raise error(
            f"The {component!r} masks of {MASK_FAMILY}/{name} are not approved by a "
            f"person for training ({_describe(status)}); boxes are placed only on "
            "masks a person has approved."
        )
    return mask, labels, dict(status)


def row_supervision(
    mask: Any, labels: Sequence[str], component: str, rows: int, *, label: str,
    error: type[Exception],
) -> tuple[np.ndarray, str]:
    """Per row, whether the component's pixels are reviewed pixels, and the rule."""

    try:
        valid = refined_run_row_validity(mask, None, [component])
        # The run's absent marks, as the mask export reads them: ``None``
        # unless the run holds a true mark.
        marked = None if valid is None else marked_absent_matrix(
            mask, stage_group=MASK_FAMILY, mask_labels=list(labels), rows=rows, label=label
        )
    except SeedValidityError as exc:
        raise error(
            f"{label} was made from a mask seed but its seed validity cannot be read, "
            f"so its empty seed rows cannot be told from reviewed ones ({exc})"
        ) from exc
    if valid is None:
        supervised, rule = np.ones((rows,), dtype=bool), UNRESTRICTED_VALIDITY_RULE
    else:
        # The name subject_mask_seed_validity reports for this run's rule.
        supervised, rule = np.asarray(valid, dtype=bool).reshape(-1), validity_export_rule(marked)
    if supervised.shape != (rows,):
        raise error(f"{label} seed validity does not have one entry per mask row.")
    if "target_valid_channels" in mask:
        target_valid = np.asarray(mask["target_valid_channels"][:], dtype=bool)
        if target_valid.shape != (rows, len(labels)):
            raise error(f"{label}/target_valid_channels is not (rows, channels).")
        supervised = supervised & target_valid[:, list(labels).index(component)]
        rule = f"{rule}+{TARGET_VALID_RULE}"
    return supervised, rule


def rows_marked_absent(
    mask: Any, component: str, rows: Sequence[int], *, label: str, error: type[Exception]
) -> list[int]:
    """Which of these rows of the mask run have the component marked absent."""

    try:
        flags = marked_absent_cells(mask, None, component, rows)
    except SeedValidityError as exc:
        raise error(f"{label}: its absent marks cannot be read ({exc})") from exc
    return [int(row) for row, flag in zip(rows, flags) if flag]


def dense_masks(mask: Any, labels: Sequence[str], *, label: str, error: type[Exception]) -> Any:
    if "masks_roi" not in mask:
        raise error(f"{label} has no dense masks_roi.")
    masks = mask["masks_roi"]
    if len(masks.shape) != 4 or masks.dtype != np.uint8 or int(masks.shape[1]) != len(labels):
        raise error(f"{label}/masks_roi is not uint8 (rows, channels, height, width).")
    return masks


def rows_sha256(rows: Sequence[int], digests: Sequence[str]) -> str:
    payload = json.dumps(
        {"rows": [int(row) for row in rows], "row_sha256": [str(item) for item in digests]},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mask_rows_record(component: str, rows: Sequence[int], digests: Sequence[str]) -> dict[str, Any]:
    """The mask rows a run's boxes were placed on, with each row's pixel digest.

    ``rows`` are rows of the mask run, in the order of the boxes; ``row_sha256``
    is ``ROW_PIXEL_DIGEST_RULE`` over the component's pixels of each.
    ``rows_sha256`` is one digest over both lists. The anchor record (schema
    ``palette.refined_detect_mask_anchor_boxes`` version 1) repeats it at its
    top level as ``mask_rows_sha256``; no version 1 record was ever written
    to a real store without it.
    """

    rows = [int(row) for row in rows]
    digests = [str(item) for item in digests]
    return {
        "digest_rule": ROW_PIXEL_DIGEST_RULE,
        "channels": [component],
        "row_count": len(rows),
        "rows": rows,
        "row_sha256": digests,
        "rows_sha256": rows_sha256(rows, digests),
    }


def valid_mask_rows(record: Mapping[str, Any]) -> tuple[list[int], list[str]] | None:
    used = record.get("mask_rows")
    component = record.get("mask_component")
    if not isinstance(used, Mapping) or used.get("digest_rule") != ROW_PIXEL_DIGEST_RULE:
        return None
    rows, digests = used.get("rows"), used.get("row_sha256")
    if (
        used.get("channels") != [component]
        or not isinstance(rows, list)
        or not isinstance(digests, list)
        or len(rows) != len(digests)
        or used.get("row_count") != len(rows)
        or any(isinstance(row, bool) or not isinstance(row, int) or row < 0 for row in rows)
        or len(set(rows)) != len(rows)
        or used.get("rows_sha256") != rows_sha256(rows, digests)
    ):
        return None
    return list(rows), [str(item) for item in digests]


__all__ = [
    "MASK_ANCHOR_COMPONENTS",
    "MASK_CENTROID_POINT_RULE",
    "MASK_FAMILY",
    "TARGET_VALID_RULE",
    "UNRESTRICTED_VALIDITY_RULE",
    "approved_mask_run",
    "dense_masks",
    "mask_rows_record",
    "row_supervision",
    "rows_marked_absent",
    "rows_sha256",
    "valid_mask_rows",
]
