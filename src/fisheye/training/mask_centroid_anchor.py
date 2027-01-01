"""The centre of a reviewed subject mask as the point a box is centred on.

``seed_refined_detect_from_keypoint_anchor`` centres boxes on one anatomical
point. With ``--anchor-source keypoints`` the point is a reviewed keypoint.
With ``--anchor-source masks`` it is the centre of a reviewed mask, read here:
the swim bladder has its own mask channel, so a store whose masks were
reviewed needs no keypoint step to say where the swim bladder is.

Which mask run counts as reviewed, which of its rows are reviewed rows, and
the record of the rows used are decided in ``fisheye.shared.reviewed_mask_rows``,
which the acceptance basis ``derived_from_reviewed_masks``
(``fisheye.shared.detect_review_basis``) reads the same way. This module adds
the point:

- **The point** is ``fisheye.training.mask_tail_keypoints.mask_centroid_head_points``
  of the component's pixels (the mean of the foreground pixel indices plus
  0.5 px: continuous crop pixels), the rule ``native_mask_tail_review
  --head-source masks`` uses for the same point.
- **The point must be on the component.** A reviewed row gives no anchor when
  its mask is empty; when it has more than one 8-connected piece
  (``fisheye.shared.mask_geometry.connected_component_labels``, the
  connectivity the subject-shape code's ``_single_component_count`` uses);
  when it touches the first or last row or column of the crop (the test the
  tail derivation applies to the body, ``body_touches_crop_border``: the
  component may be cut off, so its centre is not the component's centre); or
  when the pixel that holds the centre is not a pixel of the mask (a ring or
  a crescent). Nothing is invented for such a row.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fisheye.shared.keypoint_motion_authority import keypoint_source_crop_run_from_attributes
from fisheye.shared.mask_geometry import connected_component_labels
from fisheye.shared.mask_row_pixel_digest import read_row_pixel_digests
from fisheye.shared.reviewed_mask_rows import (
    MASK_ANCHOR_COMPONENTS,
    MASK_FAMILY,
    approved_mask_run,
    dense_masks,
    mask_rows_record,
    row_supervision,
)
from fisheye.training.mask_tail_keypoints import (
    mask_centroid_head_points,
    supervised_mask_pixels,
)

# Why a row has no anchor.
NOT_REVIEWED = "mask_row_not_reviewed"
EMPTY_MASK = "mask_empty"
NOT_ONE_COMPONENT = "mask_not_one_component"
TOUCHES_CROP_BORDER = "mask_touches_crop_border"
CENTRE_NOT_ON_MASK = "mask_centre_not_on_mask"
NO_MASK_ROW = "no_mask_row"
NO_ANCHOR_REASONS = (
    NOT_REVIEWED, EMPTY_MASK, NOT_ONE_COMPONENT, TOUCHES_CROP_BORDER, CENTRE_NOT_ON_MASK,
    NO_MASK_ROW,
)
MAX_MASK_BYTES = 512 * 1024 * 1024


def _mask_shape_reason(pixels: np.ndarray, centre_xy: np.ndarray) -> str | None:
    """Why a reviewed row's mask gives no anchor, or ``None`` when it gives one.

    ``pixels`` is the component's ``(H, W)`` 0/1 mask and ``centre_xy`` its
    centre in continuous crop pixels, where pixel ``(column, row)`` covers
    ``[column, column + 1) x [row, row + 1)``.
    """

    if not pixels.any():
        return EMPTY_MASK
    if connected_component_labels(pixels)[1] != 1:
        return NOT_ONE_COMPONENT
    if pixels[(0, -1), :].any() or pixels[:, (0, -1)].any():
        return TOUCHES_CROP_BORDER
    column, row = int(np.floor(centre_xy[0])), int(np.floor(centre_xy[1]))
    if not pixels[row, column]:
        return CENTRE_NOT_ON_MASK
    return None


def read_mask_anchors(root: Any, *, mask_run: str, component: str) -> dict[str, Any]:
    """Each mask row's anchor in its crop, from an approved mask run. Writes nothing.

    Returns the crop run the masks were drawn on, each mask row's crop row,
    the anchor in continuous crop pixels (NaN where the row has none), why a
    row has none (``NO_ANCHOR_REASONS``), and each row's pixel digest. Refuses a run that is not
    complete, whose component is not approved, or whose rows cannot be tied
    to its crop run.
    """

    if component not in MASK_ANCHOR_COMPONENTS:
        raise ValueError(
            f"A mask anchor is the centre of one of {list(MASK_ANCHOR_COMPONENTS)}; "
            f"{component!r} is not offered."
        )
    mask, labels, status = approved_mask_run(root, mask_run, component, error=ValueError)
    label = f"{MASK_FAMILY}/{mask_run}"
    try:
        crop_name = keypoint_source_crop_run_from_attributes(mask.attrs)
    except ValueError as exc:
        raise ValueError(f"{label} does not name the crop run it was drawn on: {exc}") from exc
    crops = root.get("crop_runs")
    if crops is None or crop_name not in crops:
        raise ValueError(f"{label} names crop run {crop_name!r}, which the store does not hold.")
    crop = crops[crop_name]
    masks = dense_masks(mask, labels, label=label, error=ValueError)
    rows = int(masks.shape[0])
    if rows == 0:
        raise ValueError(f"{label} has no rows.")
    if "roi_images" not in crop or tuple(crop["roi_images"].shape[1:]) != tuple(masks.shape[2:]):
        raise ValueError(f"{label} masks and crop run {crop_name!r} images differ in size.")
    if "frame_indices" not in crop or "source_crop_row_ids" not in mask or "frame_indices" not in mask:
        raise ValueError(f"{label} and crop run {crop_name!r} do not record row identities.")
    crop_frames = np.asarray(crop["frame_indices"][:])
    crop_rows = np.asarray(mask["source_crop_row_ids"][:])
    if (
        crop_rows.shape != (rows,)
        or crop_rows.dtype.kind not in "iu"
        or np.unique(crop_rows).size != rows
        or (crop_rows < 0).any()
        or (crop_rows >= crop_frames.shape[0]).any()
        or not np.array_equal(np.asarray(mask["frame_indices"][:]), crop_frames[crop_rows])
    ):
        raise ValueError(f"{label} rows do not match the rows of crop run {crop_name!r}.")
    channel = labels.index(component)
    available = (
        np.asarray(mask["available_channels"][:], dtype=bool)
        if "available_channels" in mask else None
    )
    if available is None or available.shape != (len(labels),) or not available[channel]:
        raise ValueError(f"{label} does not declare its {component!r} channel available.")
    if rows * int(np.prod(masks.shape[2:])) > MAX_MASK_BYTES:
        raise ValueError(f"{label} is larger than the bounded 512 MiB mask read.")
    supervised, rule = row_supervision(
        mask, labels, component, rows, label=label, error=ValueError
    )
    pixels = np.asarray(masks.oindex[:, [channel]])
    if pixels.size and int(pixels.max()) > 1:
        raise ValueError(f"{label} masks must hold only 0 and 1.")
    # Never from an unreviewed row's pixels, even stray ones.
    points = mask_centroid_head_points(
        supervised_mask_pixels(pixels, supervised[:, None]), (component,),
        point_labels=(component,),
    )[:, 0].astype(np.float64)
    reasons = [
        NOT_REVIEWED if not supervised[row] else _mask_shape_reason(pixels[row, 0], points[row])
        for row in range(rows)
    ]
    # A row with a reason has no anchor, whatever its centroid is.
    points[[row for row, reason in enumerate(reasons) if reason is not None]] = np.nan
    if any((reason is None) != bool(np.isfinite(points[row]).all())
           for row, reason in enumerate(reasons)):
        raise ValueError(f"{label} centres and reviewed rows disagree.")
    return {
        "mask_run": str(mask_run),
        "component": component,
        "crop_run": str(crop_name),
        "crop": crop,
        "mask_hw": (int(masks.shape[2]), int(masks.shape[3])),
        "crop_rows": crop_rows.astype(np.int64),
        "points_roi": points,
        "no_anchor_reason": reasons,
        "row_digests": read_row_pixel_digests(masks, tuple(labels), (component,), range(rows)),
        "review_status": status,
        "validity_rule": rule,
    }


__all__ = [
    "CENTRE_NOT_ON_MASK",
    "EMPTY_MASK",
    "MASK_ANCHOR_COMPONENTS",
    "MASK_FAMILY",
    "NOT_ONE_COMPONENT",
    "NOT_REVIEWED",
    "NO_ANCHOR_REASONS",
    "NO_MASK_ROW",
    "TOUCHES_CROP_BORDER",
    "mask_rows_record",
    "read_mask_anchors",
]
