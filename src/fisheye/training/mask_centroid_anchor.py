"""The centre of a reviewed subject mask as the point a box is centred on.

``seed_refined_detect_from_keypoint_anchor`` centres boxes on one anatomical
point. With ``--anchor-source keypoints`` the point is a reviewed keypoint.
With ``--anchor-source masks`` it is the centre of a reviewed mask, read here:
the swim bladder has its own mask channel, so a store whose masks were
reviewed needs no keypoint step to say where the swim bladder is.

What a row's anchor is, and when it has none:

- **The mask run** is one ``refined_subject_masks_runs/<run>`` named by the
  caller (never a selector such as ``latest``). It must be complete, and the
  anchor's component must be approved by a person for training
  (``component_review_statuses``: state ``approved``, method ``manual``,
  intended use training), which is what the mask editor records.
- **Which rows count as reviewed** is decided by
  ``fisheye.shared.subject_mask_seed_validity.refined_run_row_validity``, the
  rule the mask training export applies: in a run made from a mask seed a row
  counts where the seed was valid or a person drew and applied it. Approving a
  component approves every row, including rows the seed left empty and nobody
  drew; those rows are not reviewed pixels and give no anchor.
- **The point** is ``fisheye.training.mask_tail_keypoints.mask_centroid_head_points``
  of the component's pixels (the mean of the foreground pixel indices plus
  0.5 px: continuous crop pixels), the rule ``native_mask_tail_review
  --head-source masks`` uses for the same point. An empty mask has no centre
  and gives no anchor. Nothing is invented for such a row.

The module also owns the record a run seeded this way carries
(``source_mask_anchor``) and the check ``accept_detect_review --review-basis
derived_from_reviewed_masks`` makes before accepting it. The record keeps,
per mask row used, the digest of the component's pixels under the row digest
rule of ``fisheye.training.mask_derivation_currency``. A mask corrected after
the boxes were made has another digest, and its row is named in the refusal.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.detect_review_basis import (
    ANCHOR_SOURCE_KIND_MASK_CENTROID,
    MASK_ANCHOR_BOXES_SCHEMA_ID,
    MASK_ANCHOR_BOXES_SCHEMA_VERSION,
    SOURCE_MASK_ANCHOR_ATTR,
    WRITTEN_BOXES_KEY,
    ReviewBasisError,
    _record,
    _require_written_boxes_unchanged,
)
from fisheye.shared.keypoint_motion_authority import keypoint_source_crop_run_from_attributes
from fisheye.shared.subject_mask_seed_validity import (
    EXPORT_RULE,
    SeedValidityError,
    refined_run_row_validity,
)
from fisheye.shared.zarr_run_completion import is_run_complete
from fisheye.training.mask_derivation_currency import (
    ROW_PIXEL_DIGEST_RULE,
    mask_run_row_pixel_digests,
)
from fisheye.training.mask_tail_keypoints import (
    MASK_HEAD_POINT_METHOD,
    mask_centroid_head_points,
    supervised_mask_pixels,
)

MASK_FAMILY = "refined_subject_masks_runs"
# The components a box may be centred on. The swim bladder is the one asked
# for; another component is a new decision, not a default.
MASK_ANCHOR_COMPONENTS = ("swim_bladder",)
UNRESTRICTED_VALIDITY_RULE = "every_row_of_a_run_not_made_from_a_mask_seed"
TARGET_VALID_RULE = "target_valid_channels"
# Why a row has no anchor.
NOT_REVIEWED = "mask_row_not_reviewed"
EMPTY_MASK = "mask_empty"
NO_MASK_ROW = "no_mask_row"
MAX_MASK_BYTES = 512 * 1024 * 1024
_TRAINING_USES = {"training", "analysis_and_training"}
_REPORTED_ROWS = 10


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


def _approved_mask_run(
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


def _row_supervision(
    mask: Any, labels: Sequence[str], component: str, rows: int, *, label: str,
    error: type[Exception],
) -> tuple[np.ndarray, str]:
    """Per row, whether the component's pixels are reviewed pixels, and the rule."""

    try:
        valid = refined_run_row_validity(mask, None, [component])
    except SeedValidityError as exc:
        raise error(
            f"{label} was made from a mask seed but its seed validity cannot be read, "
            f"so its empty seed rows cannot be told from reviewed ones ({exc})"
        ) from exc
    if valid is None:
        supervised, rule = np.ones((rows,), dtype=bool), UNRESTRICTED_VALIDITY_RULE
    else:
        supervised, rule = np.asarray(valid, dtype=bool).reshape(-1), EXPORT_RULE
    if supervised.shape != (rows,):
        raise error(f"{label} seed validity does not have one entry per mask row.")
    if "target_valid_channels" in mask:
        target_valid = np.asarray(mask["target_valid_channels"][:], dtype=bool)
        if target_valid.shape != (rows, len(labels)):
            raise error(f"{label}/target_valid_channels is not (rows, channels).")
        supervised = supervised & target_valid[:, list(labels).index(component)]
        rule = f"{rule}+{TARGET_VALID_RULE}"
    return supervised, rule


def _masks(mask: Any, labels: Sequence[str], *, label: str, error: type[Exception]) -> Any:
    if "masks_roi" not in mask:
        raise error(f"{label} has no dense masks_roi.")
    masks = mask["masks_roi"]
    if len(masks.shape) != 4 or masks.dtype != np.uint8 or int(masks.shape[1]) != len(labels):
        raise error(f"{label}/masks_roi is not uint8 (rows, channels, height, width).")
    return masks


def read_mask_anchors(root: Any, *, mask_run: str, component: str) -> dict[str, Any]:
    """Each mask row's anchor in its crop, from an approved mask run. Writes nothing.

    Returns the crop run the masks were drawn on, each mask row's crop row,
    the anchor in continuous crop pixels (NaN where the row has none), why a
    row has none, and each row's pixel digest. Refuses a run that is not
    complete, whose component is not approved, or whose rows cannot be tied
    to its crop run.
    """

    if component not in MASK_ANCHOR_COMPONENTS:
        raise ValueError(
            f"A mask anchor is the centre of one of {list(MASK_ANCHOR_COMPONENTS)}; "
            f"{component!r} is not offered."
        )
    mask, labels, status = _approved_mask_run(root, mask_run, component, error=ValueError)
    label = f"{MASK_FAMILY}/{mask_run}"
    try:
        crop_name = keypoint_source_crop_run_from_attributes(mask.attrs)
    except ValueError as exc:
        raise ValueError(f"{label} does not name the crop run it was drawn on: {exc}") from exc
    crops = root.get("crop_runs")
    if crops is None or crop_name not in crops:
        raise ValueError(f"{label} names crop run {crop_name!r}, which the store does not hold.")
    crop = crops[crop_name]
    masks = _masks(mask, labels, label=label, error=ValueError)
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
    supervised, rule = _row_supervision(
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
    empty = ~pixels.reshape(rows, -1).any(axis=1)
    reasons = [
        NOT_REVIEWED if not supervised[row] else EMPTY_MASK if empty[row] else None
        for row in range(rows)
    ]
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
        "row_digests": mask_run_row_pixel_digests(masks, labels, (component,), range(rows)),
        "review_status": status,
        "validity_rule": rule,
    }


def _rows_sha256(rows: Sequence[int], digests: Sequence[str]) -> str:
    payload = json.dumps(
        {"rows": [int(row) for row in rows], "row_sha256": [str(item) for item in digests]},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mask_rows_record(component: str, rows: Sequence[int], digests: Sequence[str]) -> dict[str, Any]:
    """The mask rows a run's boxes were placed on, with each row's pixel digest.

    ``rows`` are rows of the mask run, in the order of the boxes; ``row_sha256``
    is ``ROW_PIXEL_DIGEST_RULE`` over the component's pixels of each.
    """

    rows = [int(row) for row in rows]
    digests = [str(item) for item in digests]
    return {
        "digest_rule": ROW_PIXEL_DIGEST_RULE,
        "channels": [component],
        "row_count": len(rows),
        "rows": rows,
        "row_sha256": digests,
        "rows_sha256": _rows_sha256(rows, digests),
    }


def _valid_mask_rows(record: Mapping[str, Any]) -> tuple[list[int], list[str]] | None:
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
        or used.get("rows_sha256") != _rows_sha256(rows, digests)
    ):
        return None
    return list(rows), [str(item) for item in digests]


def mask_anchor_basis_evidence(refined_run: Any, *, root: Any) -> dict[str, Any]:
    """Evidence for ``derived_from_reviewed_masks``, or refuse.

    The run must carry the mask record of the anchor tool with a box for every
    frame. Its boxes must still be the ones the tool wrote, the mask run it
    names must still have the component approved, and every mask row a box
    was placed on must still be a reviewed row with the pixels the tool read.
    A run seeded from keypoints carries no mask record and is refused.
    """

    record = _record(refined_run, SOURCE_MASK_ANCHOR_ATTR, MASK_ANCHOR_BOXES_SCHEMA_ID)
    component = record.get("mask_component")
    mask_path = str(record.get("mask_run") or "")
    used = _valid_mask_rows(record)
    if (
        record.get("schema_version") != MASK_ANCHOR_BOXES_SCHEMA_VERSION
        or record.get("anchor_source_kind") != ANCHOR_SOURCE_KIND_MASK_CENTROID
        or component not in MASK_ANCHOR_COMPONENTS
        or record.get("anchor") != component
        or record.get("centroid_rule") != MASK_HEAD_POINT_METHOD
        or not mask_path.startswith(f"{MASK_FAMILY}/")
        or used is None
        or used[0] == []
        or record.get("box_count") != len(used[0])
    ):
        raise ReviewBasisError(
            "The run's record does not show boxes placed on the centres of a "
            "reviewed mask, one recorded mask row per box."
        )
    without = record.get("frames_without_anchor")
    if without != []:
        count = len(without) if isinstance(without, list) else "some"
        raise ReviewBasisError(
            f"The run was written without a box for {count} frame(s) whose mask gave "
            "no centre. Those frames need a person's decision in the box app, and "
            "the run is then accepted after that review session, not on the masks' "
            "review."
        )
    current = _require_written_boxes_unchanged(
        refined_run, record, placed_on="reviewed mask centres"
    )
    mask_name = mask_path.split("/", 1)[1]
    mask, labels, status = _approved_mask_run(
        root, mask_name, str(component), error=ReviewBasisError
    )
    masks = _masks(mask, labels, label=mask_path, error=ReviewBasisError)
    total = int(masks.shape[0])
    rows, digests = used
    if max(rows) >= total:
        raise ReviewBasisError(
            f"{mask_path} now has {total} rows; the record names row {max(rows)}."
        )
    supervised, rule = _row_supervision(
        mask, labels, str(component), total, label=mask_path, error=ReviewBasisError
    )
    if rule != record.get("mask_row_validity_rule"):
        raise ReviewBasisError(
            f"Which rows of {mask_path} count as reviewed is now decided by {rule}, "
            f"not by {record.get('mask_row_validity_rule')} as when the boxes were placed."
        )
    unreviewed = [row for row in rows if not supervised[row]]
    if unreviewed:
        raise ReviewBasisError(
            f"{len(unreviewed)} mask row(s) the boxes were placed on are no longer "
            f"reviewed rows of {mask_path} (rule {rule}), starting with rows "
            f"{unreviewed[:_REPORTED_ROWS]}."
        )
    now = mask_run_row_pixel_digests(masks, labels, (str(component),), rows)
    changed = [row for row, digest in zip(rows, digests) if now[row] != digest]
    if changed:
        raise ReviewBasisError(
            f"{len(changed)} of {len(rows)} {component!r} mask rows of {mask_path} were "
            "changed after the boxes were placed on them: rows "
            f"{changed[:_REPORTED_ROWS]}{' and more' if len(changed) > _REPORTED_ROWS else ''}. "
            "The boxes are centred on the masks as they were. Seed the run again "
            "from the corrected masks, or accept it after a review session."
        )
    return {
        "run_record": SOURCE_MASK_ANCHOR_ATTR,
        "anchor": record.get("anchor"),
        "anchor_source_kind": record.get("anchor_source_kind"),
        "mask_run": mask_path,
        "mask_component": component,
        "mask_component_review_status_when_seeded": record.get("mask_component_review_status"),
        "mask_component_review_status_at_acceptance": status,
        "mask_row_validity_rule": rule,
        "centroid_rule": record.get("centroid_rule"),
        "crop_run": record.get("crop_run"),
        "mask_rows_compared_at_acceptance": "equal to the record's mask_rows digests",
        "mask_rows_at_acceptance": {
            "digest_rule": ROW_PIXEL_DIGEST_RULE,
            "channels": [component],
            "row_count": len(rows),
            "rows_sha256": _rows_sha256(rows, [now[row] for row in rows]),
        },
        "box_count": record.get("box_count"),
        "boxes_compared_at_acceptance": "equal to the record's " + WRITTEN_BOXES_KEY,
        "boxes_at_acceptance": current,
        "frames_reviewed_at_acceptance": False,
    }


__all__ = [
    "EMPTY_MASK",
    "MASK_ANCHOR_COMPONENTS",
    "MASK_FAMILY",
    "NOT_REVIEWED",
    "NO_MASK_ROW",
    "mask_anchor_basis_evidence",
    "mask_rows_record",
    "read_mask_anchors",
]
