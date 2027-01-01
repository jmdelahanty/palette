"""Seed boxes centred on a reviewed keypoint, as a reviewable run on a training base.

The rig centres its crop on the detector's box. A detector learns where to
put that box from its training boxes, so boxes centred on one anatomical
point teach it to centre the fish there. This tool makes such boxes from what
a training store already holds, and from nothing else:

- an approved refined keypoint run (the labels a person reviewed), for the
  anchor point, for example ``swim_bladder``;
- the crop run those keypoints were labelled on, for each row's position in
  the camera frame;
- the accepted box review that crop run was cut from, for which boxes exist
  and how large they are.

Every box of the accepted review gets one new box: centred on the anchor of
the keypoint row labelled on that box's crop, with the median width and
height of the accepted boxes. A box that would cross the frame edge is cut at
the edge. The command refuses unless every accepted box has a reviewed row
with the anchor placed, so no frame loses its box.

**A recovered store** (a recovered training frame base, for a recording whose
video no longer exists) has no refined keypoint run and no crop run with a
stored corner. Its reviewed keypoints are the recovered pose rows, and each
crop's corner on the camera frame comes from the crop rule of the time
(``fisheye.training.recovered_pose_placement``). Every row is checked against
its own stored frame before a box is written, and the store gets a run only
if every frame has a reviewed row that passes. The accepted box run to take
sizes from is named with ``--source-refined-run``.

**The anchor from reviewed masks** (``--anchor-source masks --mask-run <run>``).
A store whose subject masks were reviewed needs no keypoints to say where the
swim bladder is: it has its own mask channel. The anchor is then the centre
of that row's swim-bladder mask in the named ``refined_subject_masks_runs``
run, by the rule ``native_mask_tail_review --head-source masks`` uses for the
same point, placed on the camera frame through the crop run the masks were
drawn on. The component must be approved by a person for training, and a row
counts only where the mask export would train on it
(``fisheye.training.mask_centroid_anchor``). ``--anchor-source`` is always the
caller's choice; nothing falls back from one source to the other. A box whose
row has no reviewed, non-empty mask has no anchor. The command then lists
those frames and writes nothing, unless ``--leave-frames-without-anchor`` is
given: the other boxes are written, those frames get no box, and the run can
be accepted only after a person resolved them in the box app (never on the
masks' review).

The result is a new ``refined_detect_runs`` entry written by the same curation
writer as the other entries. **The boxes are unreviewed candidates.** The run
is selector-ineligible and carries no review status, no frame-review contract
and no frame decisions; it changes nothing about the accepted review or the
crops. Training export still needs the run accepted with
``accept_detect_review``: after a review in the labeling web app, or on the
stated basis ``derived_from_reviewed_keypoints`` (``derived_from_reviewed_masks``
for a run placed on mask centres) when the person responsible decides the rule
and the reviewed labels are enough.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from fisheye.shared.detect_review_basis import (
    ANCHOR_BOXES_SCHEMA_ID,
    ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE,
    ANCHOR_SOURCE_KIND_MASK_CENTROID,
    MASK_ANCHOR_BOXES_SCHEMA_ID,
    MASK_ANCHOR_BOXES_SCHEMA_VERSION,
    SOURCE_KEYPOINT_ANCHOR_ATTR,
    SOURCE_MASK_ANCHOR_ATTR,
    WRITTEN_BOXES_KEY,
    written_boxes_record,
)
from fisheye.shared.keypoint_review_state import APPROVED
from fisheye.shared.refined_detect_curation import write_curated_refined_detect_surfaces
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr.training_base_frames import BASE_KIND_RECOVERED
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.training.recover_merged_training_recording import HEAD_LABELS, _sha256_array
from fisheye.training.recovered_pose_placement import (
    LEGACY_CROP_ORIGIN_RULE,
    LEGACY_CROP_ORIGIN_SOURCE,
    LEGACY_CROP_ORIGIN_UNCERTAINTY_PX,
    check_row_placement,
    legacy_crop_origins,
    summarize_placements,
)
from fisheye.training.recovered_training_frame_base import refresh_recovered_store_metadata
from fisheye.training.reviewed_keypoint_selection import (
    ReviewedKeypointSelectionError,
    build_reviewed_run_selection,
    summarize_refined_keypoint_runs,
)
from fisheye.utils.import_refined_detect_boxes import require_candidate_training_base

TOOL_NAME = "seed_refined_detect_from_keypoint_anchor"
ANCHOR_BOXES_SCHEMA_VERSION = 1
# Version 2 is the record of a run whose keypoints are recovered pose rows.
ANCHOR_BOXES_RECOVERED_SCHEMA_VERSION = 2
RECOVERED_POSE = "recovered_sources/pose"
REFINED_FAMILY = "refined_detect_runs"
SEED_REASON = "keypoint_anchor_box_unreviewed"
SEED_OPERATION = "keypoint_anchor_box_seed"
SIZE_RULE = "median_width_and_height_of_source_run"
EDGE_RULE = "cut_at_frame_edge"
SOURCE_ANCHOR_ATTR = SOURCE_KEYPOINT_ANCHOR_ATTR
# Where the anchor comes from. The caller names it; there is no fallback.
ANCHOR_SOURCE_KEYPOINTS = "keypoints"
ANCHOR_SOURCE_MASKS = "masks"
ANCHOR_SOURCES = (ANCHOR_SOURCE_KEYPOINTS, ANCHOR_SOURCE_MASKS)
MASK_SEED_REASON = "mask_anchor_box_unreviewed"
MASK_SEED_OPERATION = "mask_anchor_box_seed"
MASK_CROP_ORIGIN_ARRAY = "roi_coordinates_full"
_TRAINING_USES = {"training", "analysis_and_training"}


def _review(group: Any, attr: str) -> tuple[str, str]:
    status = group.attrs.get(attr)
    if not isinstance(status, Mapping):
        return "", ""
    return (
        str(status.get("state") or "").strip().lower(),
        str(status.get("intended_use") or "").strip().lower(),
    )


def _accepted_source_boxes(
    root: Any, source_run: str, *, frame_width: int, frame_height: int
) -> dict[str, Any]:
    """The accepted box run the new boxes take their rows and size from."""

    family = root.get(REFINED_FAMILY)
    if not source_run or family is None or source_run not in family:
        raise ValueError(f"The store has no box run {source_run!r}.")
    source = family[source_run]
    state, use = _review(source, "detect_review_status")
    if state != "approved" or use not in _TRAINING_USES:
        raise ValueError(
            f"Box review {source_run!r} is not accepted for training (state "
            f"{state or 'none'}, intended use {use or 'none'})."
        )
    instances = source["instances"] if "instances" in source else source
    for name in ("frame_indices", "bbox_norm_coords", "instance_key"):
        if name not in instances:
            raise ValueError(f"Box review {source_run!r} has no {name}.")
    if (
        instances.attrs.get("bbox_norm_reference_space") != "source_image"
        or int(instances.attrs.get("bbox_norm_reference_width", -1)) != int(frame_width)
        or int(instances.attrs.get("bbox_norm_reference_height", -1)) != int(frame_height)
    ):
        raise ValueError(
            f"Box review {source_run!r} does not record the camera frame as its box reference."
        )
    return {
        "keys": np.asarray(instances["instance_key"][:]),
        "frames": np.asarray(instances["frame_indices"][:], dtype=np.int64),
        "coords": np.asarray(instances["bbox_norm_coords"][:], dtype=np.float64),
        "class_ids": (
            np.asarray(instances["class_ids"][:], dtype=np.int32)
            if "class_ids" in instances
            else None
        ),
    }


def _plan_seed_recovered(
    root: Any, *, base: dict[str, Any], anchor: str, source_refined_run: str
) -> dict[str, Any]:
    """Boxes from a recovered store's reviewed pose rows. Writes nothing."""

    frame_height, frame_width = base["source_frame_shape_hw"]
    frame_count = int(base["frames"])
    review = root.attrs.get("review_snapshot")
    if (
        not isinstance(review, Mapping)
        or str(review.get("pose_review_state") or "").lower() != "approved"
        or str(review.get("pose_review_intended_use") or "").lower() not in _TRAINING_USES
    ):
        raise ValueError(
            "The recovery did not record the store's pose rows as approved for "
            "training; boxes are seeded only from labels a person has approved."
        )
    if RECOVERED_POSE not in root:
        raise ValueError("The recovered store holds no reviewed pose rows.")
    if anchor not in HEAD_LABELS:
        raise ValueError(
            f"The recovered pose rows have no point named {anchor!r}; they have "
            f"{list(HEAD_LABELS)}."
        )
    pose = root[RECOVERED_POSE]
    recorded = root.attrs.get("array_sha256")
    arrays: dict[str, np.ndarray] = {}
    for name in ("roi_images", "keypoints_roi", "crop_bbox_norm_coords", "detect_local_row"):
        path = f"{RECOVERED_POSE}/{name}"
        if name not in pose or not isinstance(recorded, Mapping) or path not in recorded:
            raise ValueError(f"The store holds no {path} with a recorded digest.")
        arrays[name] = np.asarray(pose[name][:])
        if _sha256_array(arrays[name]) != recorded[path]:
            raise ValueError(f"{path} no longer matches the digest the recovery recorded.")
    crops = arrays["roi_images"]
    frame_of_row = arrays["detect_local_row"].astype(np.int64)
    if crops.ndim != 3 or frame_of_row.shape != (crops.shape[0],):
        raise ValueError("The recovered pose rows are not one crop per row.")
    # Every frame needs a box (see the module docstring): a store with a frame
    # that has no reviewed pose row gets no run.
    if not np.array_equal(np.sort(frame_of_row), np.arange(frame_count, dtype=np.int64)):
        have = np.unique(frame_of_row)
        missing = np.setdiff1d(np.arange(frame_count, dtype=np.int64), have)
        raise ValueError(
            f"{missing.size} of {frame_count} frames have no reviewed pose row, "
            f"starting with frames {missing[:5].tolist()}. Every frame needs one, "
            "so that no frame loses its box."
        )
    points = arrays["keypoints_roi"][:, HEAD_LABELS.index(anchor), :].astype(np.float64)
    crop_h, crop_w = int(crops.shape[1]), int(crops.shape[2])
    unplaced = np.flatnonzero(
        ~np.isfinite(points).all(axis=1)
        | (points[:, 0] < 0) | (points[:, 0] > crop_w)
        | (points[:, 1] < 0) | (points[:, 1] > crop_h)
    )
    if unplaced.size:
        raise ValueError(
            f"{unplaced.size} reviewed pose row(s) have no {anchor!r} position inside "
            f"the crop, starting with rows {unplaced[:5].tolist()}."
        )
    origins = legacy_crop_origins(
        arrays["crop_bbox_norm_coords"],
        frame_hw=(int(frame_height), int(frame_width)),
        crop_hw=(crop_h, crop_w),
    )
    stored = np.asarray(root["raw_video/images_ds"][:])
    placements = [
        check_row_placement(
            crop=crops[row], frame=stored[frame_of_row[row]],
            origin_xy=(int(origins[row, 0]), int(origins[row, 1])),
            anchor_xy_in_crop=(float(points[row, 0]), float(points[row, 1])),
            frame_hw=(int(frame_height), int(frame_width)),
        )
        for row in range(int(crops.shape[0]))
    ]
    check = summarize_placements(placements)
    failed = [row for row, placement in enumerate(placements) if not placement.passed]
    if failed:
        raise ValueError(
            f"{len(failed)} of {len(placements)} reviewed pose rows do not sit where "
            f"the crop rule puts them on their frame, starting with rows {failed[:5]}. "
            "No run is written, so that no frame loses its box."
        )
    anchor_xy = origins.astype(np.float64) + points
    outside = (
        (anchor_xy[:, 0] < 0) | (anchor_xy[:, 0] > frame_width)
        | (anchor_xy[:, 1] < 0) | (anchor_xy[:, 1] > frame_height)
    )
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} reviewed row(s) put {anchor!r} outside the camera frame."
        )

    source = _accepted_source_boxes(
        root, source_refined_run, frame_width=frame_width, frame_height=frame_height
    )
    if not np.array_equal(source["frames"], np.arange(frame_count, dtype=np.int64)):
        raise ValueError(
            f"Box review {source_refined_run!r} is not one box per frame, in frame order."
        )
    row_of_frame = np.argsort(frame_of_row)
    centre = anchor_xy[row_of_frame] / np.asarray([frame_width, frame_height], dtype=np.float64)
    size = np.median(source["coords"][:, 2:], axis=0)
    low = np.maximum(centre - size / 2, 0.0)
    high = np.minimum(centre + size / 2, 1.0)
    cut = ((centre - size / 2 < 0.0) | (centre + size / 2 > 1.0)).any(axis=1)
    boxes = np.concatenate([(low + high) / 2, high - low], axis=1).astype(np.float32)
    moved = np.hypot(
        (centre[:, 0] - source["coords"][:, 0]) * frame_width,
        (centre[:, 1] - source["coords"][:, 1]) * frame_height,
    )
    size_norm = [float(size[0]), float(size[1])]
    keypoints_path = f"{RECOVERED_POSE}/keypoints_roi"
    record = {
        "schema_id": ANCHOR_BOXES_SCHEMA_ID,
        "schema_version": ANCHOR_BOXES_RECOVERED_SCHEMA_VERSION,
        "review_state": "unreviewed_candidate",
        "anchor": anchor,
        "keypoint_source_kind": ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE,
        "keypoint_source": keypoints_path,
        "keypoints_sha256": str(recorded[keypoints_path]),
        "keypoint_labels": list(HEAD_LABELS),
        "keypoint_review": dict(review),
        "crop_origin_rule": LEGACY_CROP_ORIGIN_RULE,
        "crop_origin_rule_source": LEGACY_CROP_ORIGIN_SOURCE,
        "crop_origin_uncertainty_camera_px": LEGACY_CROP_ORIGIN_UNCERTAINTY_PX,
        "placement_check": check,
        "source_refined_run": f"{REFINED_FAMILY}/{source_refined_run}",
        "row_correspondence": "row i is the box of source_refined_run row i, moved",
        "size_rule": SIZE_RULE,
        "box_size_norm": size_norm,
        "edge_rule": EDGE_RULE,
        "box_count": int(frame_count),
        "boxes_cut_at_frame_edge": int(cut.sum()),
    }
    parameters = {
        "method": SEED_OPERATION,
        "anchor": anchor,
        "keypoint_source": keypoints_path,
        "source_refined_run": source_refined_run,
        "size_rule": SIZE_RULE,
        "edge_rule": EDGE_RULE,
        "crop_origin_rule": LEGACY_CROP_ORIGIN_RULE,
    }
    return {
        "recording_id": base["recording_id"],
        "frames": frame_count,
        "source_frame_shape_hw": [int(frame_height), int(frame_width)],
        "keypoint_source": keypoints_path,
        "anchor": anchor,
        "source_refined_run": source_refined_run,
        "boxes": frame_count,
        "frames_with_boxes": frame_count,
        "box_size_px": [float(size[0] * frame_width), float(size[1] * frame_height)],
        "boxes_cut_at_frame_edge": int(cut.sum()),
        "centre_shift_px": {"median": float(np.median(moved)), "max": float(moved.max())},
        "placement_check": check,
        "_frame_indices": source["frames"].astype(np.int32),
        "_boxes": boxes,
        "_class_ids": (
            source["class_ids"]
            if source["class_ids"] is not None
            else np.zeros(frame_count, dtype=np.int32)
        ),
        "_record": record,
        "_parameters": parameters,
        "_source_context": {
            "selection_policy": "one_box_per_accepted_box_centred_on_keypoint_anchor",
            "anchor": anchor,
            "keypoint_source": keypoints_path,
            "source_refined_run": source_refined_run,
        },
        "_input_artifacts": [
            {"role": "keypoint_labels", "path": keypoints_path,
             "sha256": str(recorded[keypoints_path])},
            {"role": "accepted_box_review", "path": record["source_refined_run"]},
            {"role": "stored_frames", "path": "raw_video/images_ds"},
        ],
        "_recovered_base": True,
    }


def _frames_without_anchor_text(without: list[dict[str, Any]]) -> str:
    by_reason: dict[str, list[int]] = {}
    for item in without:
        by_reason.setdefault(str(item["reason"]), []).append(int(item["frame_index"]))
    return "; ".join(
        f"{reason}: frames {frames[:50]}" + (f" and {len(frames) - 50} more" if len(frames) > 50 else "")
        for reason, frames in sorted(by_reason.items())
    )


def _plan_seed_masks(
    root: Any, *, base: dict[str, Any], mask_run: str, anchor: str,
    leave_frames_without_anchor: bool,
) -> dict[str, Any]:
    """Boxes from the centres of an approved mask run's component. Writes nothing."""

    # Imported here so the keypoint sources load nothing of the mask code.
    from fisheye.training.mask_centroid_anchor import (
        MASK_FAMILY,
        NO_MASK_ROW,
        mask_rows_record,
        read_mask_anchors,
    )
    from fisheye.training.mask_tail_keypoints import MASK_HEAD_POINT_METHOD

    frame_height, frame_width = base["source_frame_shape_hw"]
    source = read_mask_anchors(root, mask_run=mask_run, component=anchor)
    crop_name, crop = source["crop_run"], source["crop"]
    crop_rows = source["crop_rows"]
    side = source["mask_hw"][0]
    if MASK_CROP_ORIGIN_ARRAY not in crop or "roi_sizes_full" not in crop:
        raise ValueError(
            f"Crop run {crop_name!r} does not record where its crops sit in the camera frame."
        )
    origins = np.asarray(crop[MASK_CROP_ORIGIN_ARRAY][:])
    sizes_full = np.asarray(crop["roi_sizes_full"][:])
    if origins.ndim != 2 or origins.shape[1] != 2 or sizes_full.shape != origins.shape:
        raise ValueError(f"Crop run {crop_name!r} does not record one corner and size per crop.")
    # A square crop stored at its camera size: one crop pixel is one frame pixel.
    if (
        source["mask_hw"] != (side, side)
        or np.unique(sizes_full[crop_rows], axis=0).tolist() != [[side, side]]
    ):
        raise ValueError(
            f"Crop run {crop_name!r} is not stored at camera scale as one square size; "
            "this tool does not rescale mask centres."
        )
    anchor_xy = origins[crop_rows].astype(np.float64) + source["points_roi"]
    placed = np.isfinite(anchor_xy).all(axis=1)
    outside = placed & (
        (anchor_xy[:, 0] < 0) | (anchor_xy[:, 0] > frame_width)
        | (anchor_xy[:, 1] < 0) | (anchor_xy[:, 1] > frame_height)
    )
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} reviewed mask row(s) put {anchor!r} outside the camera frame."
        )

    source_run = str(crop.attrs.get("source_refined_detect_run") or "")
    family = root.get(REFINED_FAMILY)
    if not source_run or family is None or source_run not in family:
        raise ValueError(
            f"Crop run {crop_name!r} does not name an accepted box review in this store."
        )
    accepted = _accepted_source_boxes(
        root, source_run, frame_width=frame_width, frame_height=frame_height
    )
    box_keys, box_frames, box_coords = accepted["keys"], accepted["frames"], accepted["coords"]
    if "instance_key" not in crop:
        raise ValueError(f"Crop run {crop_name!r} has no instance_key.")
    row_keys = np.asarray(crop["instance_key"][:])[crop_rows]
    if np.unique(box_keys).size != box_keys.size or np.unique(row_keys).size != row_keys.size:
        raise ValueError("Box or crop instance keys repeat; rows cannot be matched to boxes.")
    order = np.argsort(row_keys)
    at = np.searchsorted(row_keys[order], box_keys)
    matched = (at < order.size) & (row_keys[order][np.minimum(at, order.size - 1)] == box_keys)
    if int(row_keys.size - matched.sum()):
        raise ValueError(
            f"{int(row_keys.size - matched.sum())} mask row(s) belong to no box of {source_run!r}."
        )
    # The mask row each accepted box was drawn on, -1 where the run has none.
    mask_row = np.where(matched, order[np.minimum(at, order.size - 1)], -1)
    has_anchor = matched & placed[np.maximum(mask_row, 0)]
    without = [
        {
            "source_box_row": int(box),
            "frame_index": int(box_frames[box]),
            "mask_row": int(mask_row[box]) if matched[box] else None,
            "reason": (
                source["no_anchor_reason"][int(mask_row[box])] if matched[box] else NO_MASK_ROW
            ),
        }
        for box in np.flatnonzero(~has_anchor)
    ]
    if without and not leave_frames_without_anchor:
        raise ValueError(
            f"{len(without)} of {box_keys.size} accepted boxes have no reviewed {anchor!r} "
            f"mask centre to be placed on ({_frames_without_anchor_text(without)}). Every "
            "box needs one, so that no frame loses its box. Draw and apply the mask on "
            "those rows in the mask editor and run again, or pass "
            "--leave-frames-without-anchor to write the other boxes and resolve these "
            "frames in the box app."
        )
    kept = np.flatnonzero(has_anchor)
    if kept.size == 0:
        raise ValueError(f"No accepted box has a reviewed {anchor!r} mask centre.")
    used_rows = mask_row[kept]
    centre = anchor_xy[used_rows] / np.asarray([frame_width, frame_height], dtype=np.float64)
    # The size rule reads every accepted box, with or without an anchor.
    size = np.median(box_coords[:, 2:], axis=0)
    low = np.maximum(centre - size / 2, 0.0)
    high = np.minimum(centre + size / 2, 1.0)
    cut = ((centre - size / 2 < 0.0) | (centre + size / 2 > 1.0)).any(axis=1)
    boxes = np.concatenate([(low + high) / 2, high - low], axis=1).astype(np.float32)
    moved = np.hypot(
        (centre[:, 0] - box_coords[kept, 0]) * frame_width,
        (centre[:, 1] - box_coords[kept, 1]) * frame_height,
    )
    class_ids = (
        accepted["class_ids"][kept]
        if accepted["class_ids"] is not None
        else np.zeros(kept.size, dtype=np.int32)
    )
    mask_path = f"{MASK_FAMILY}/{mask_run}"
    mask_rows = mask_rows_record(
        anchor, used_rows.tolist(), [source["row_digests"][int(row)] for row in used_rows]
    )
    record = {
        "schema_id": MASK_ANCHOR_BOXES_SCHEMA_ID,
        "schema_version": MASK_ANCHOR_BOXES_SCHEMA_VERSION,
        "review_state": "unreviewed_candidate",
        "anchor": anchor,
        "anchor_source_kind": ANCHOR_SOURCE_KIND_MASK_CENTROID,
        "mask_run": mask_path,
        "mask_component": anchor,
        "mask_component_review_status": source["review_status"],
        "mask_row_validity_rule": source["validity_rule"],
        "centroid_rule": MASK_HEAD_POINT_METHOD,
        "mask_rows": mask_rows,
        # The same digest as mask_rows.rows_sha256, at the top of the record
        # where a training set's box rule copies it from.
        "mask_rows_sha256": mask_rows["rows_sha256"],
        "crop_run": f"crop_runs/{crop_name}",
        "crop_origin_array": MASK_CROP_ORIGIN_ARRAY,
        "source_refined_run": f"{REFINED_FAMILY}/{source_run}",
        "row_correspondence": (
            "row i is the box of source_refined_run row source_box_rows[i], moved"
            if without else "row i is the box of source_refined_run row i, moved"
        ),
        "size_rule": SIZE_RULE,
        "box_size_norm": [float(size[0]), float(size[1])],
        "edge_rule": EDGE_RULE,
        "box_count": int(kept.size),
        "boxes_cut_at_frame_edge": int(cut.sum()),
        "frames_without_anchor": without,
    }
    if without:
        record["source_box_rows"] = kept.tolist()
    parameters = {
        "method": MASK_SEED_OPERATION,
        "anchor": anchor,
        "anchor_source": ANCHOR_SOURCE_MASKS,
        "mask_run": mask_run,
        "source_refined_run": source_run,
        "size_rule": SIZE_RULE,
        "edge_rule": EDGE_RULE,
        "centroid_rule": MASK_HEAD_POINT_METHOD,
        "leave_frames_without_anchor": bool(leave_frames_without_anchor),
    }
    return {
        "recording_id": base["recording_id"],
        "frames": base["frames"],
        "source_frame_shape_hw": [int(frame_height), int(frame_width)],
        "anchor_source": ANCHOR_SOURCE_MASKS,
        "mask_run": mask_run,
        "mask_component_review_status": source["review_status"],
        "anchor": anchor,
        "crop_run": crop_name,
        "source_refined_run": source_run,
        "boxes": int(kept.size),
        "frames_with_boxes": int(np.unique(box_frames[kept]).size),
        "frames_without_anchor": without,
        "box_size_px": [float(size[0] * frame_width), float(size[1] * frame_height)],
        "boxes_cut_at_frame_edge": int(cut.sum()),
        "centre_shift_px": {"median": float(np.median(moved)), "max": float(moved.max())},
        "_frame_indices": box_frames[kept].astype(np.int32),
        "_boxes": boxes,
        "_class_ids": class_ids,
        "_record": record,
        "_record_attr": SOURCE_MASK_ANCHOR_ATTR,
        "_seed_operation": MASK_SEED_OPERATION,
        "_seed_reason": MASK_SEED_REASON,
        "_parameters": parameters,
        "_source_context": {
            "selection_policy": "one_box_per_accepted_box_centred_on_mask_centre",
            "anchor": anchor,
            "mask_run": mask_run,
            "source_refined_run": source_run,
        },
        "_input_artifacts": [
            {"role": "reviewed_subject_masks", "path": mask_path},
            {"role": "accepted_box_review", "path": record["source_refined_run"]},
            {"role": "crop_geometry", "path": record["crop_run"]},
        ],
    }


def plan_seed(
    root: Any,
    *,
    zarr_path: Path,
    keypoints_run: Optional[str],
    anchor: str,
    source_refined_run: Optional[str] = None,
    anchor_source: str = ANCHOR_SOURCE_KEYPOINTS,
    mask_run: Optional[str] = None,
    leave_frames_without_anchor: bool = False,
) -> dict[str, Any]:
    """Work out the boxes from the store. Writes nothing."""

    if anchor_source not in ANCHOR_SOURCES:
        raise ValueError(f"Unknown anchor source {anchor_source!r}; expected one of {ANCHOR_SOURCES}.")
    base = require_candidate_training_base(root, boxes_are="seeded")
    if anchor_source == ANCHOR_SOURCE_MASKS:
        if keypoints_run is not None:
            raise ValueError("Anchor source 'masks' reads no keypoint run; do not name one.")
        if base["base_kind"] == BASE_KIND_RECOVERED:
            raise ValueError(
                "Anchor source 'masks' is not offered on a recovered store, which has "
                "no crop run with a stored corner to place a mask on the frame."
            )
        if source_refined_run is not None:
            raise ValueError(
                "--source-refined-run is for recovered stores; here the box review is "
                "the one the masks' crop run was cut from."
            )
        if not mask_run:
            raise ValueError("Name the approved refined subject-mask run with --mask-run.")
        return _plan_seed_masks(
            root, base=base, mask_run=mask_run, anchor=anchor,
            leave_frames_without_anchor=leave_frames_without_anchor,
        )
    if mask_run is not None or leave_frames_without_anchor:
        raise ValueError(
            "--mask-run and --leave-frames-without-anchor belong to --anchor-source masks."
        )
    if base["base_kind"] == BASE_KIND_RECOVERED:
        if keypoints_run is not None:
            raise ValueError(
                "A recovered store's reviewed keypoints are its recovered pose rows; "
                "do not name a keypoint run."
            )
        if not source_refined_run:
            raise ValueError(
                "Name the store's accepted box run with --source-refined-run; a "
                "recovered store has no crop run that names it."
            )
        return _plan_seed_recovered(
            root, base=base, anchor=anchor, source_refined_run=source_refined_run
        )
    if keypoints_run is None:
        raise ValueError("Name the approved refined keypoint run with --keypoints-run.")
    if source_refined_run is not None:
        raise ValueError(
            "--source-refined-run is for recovered stores; here the box review is "
            "the one the keypoints' crop run was cut from."
        )
    frame_height, frame_width = base["source_frame_shape_hw"]

    try:
        runs = {
            run.run_name: run
            for run in summarize_refined_keypoint_runs(root, zarr_path=zarr_path)
        }
    except ReviewedKeypointSelectionError as exc:
        raise ValueError(f"The store's keypoint runs cannot be read: {exc}") from exc
    run = runs.get(keypoints_run)
    if run is None:
        raise ValueError(
            f"The store has no refined keypoint run {keypoints_run!r}; it has "
            f"{sorted(runs) or 'none'}."
        )
    if run.review_state != APPROVED or run.intended_use not in _TRAINING_USES:
        raise ValueError(
            f"Keypoint run {keypoints_run!r} is not approved for training (state "
            f"{run.review_state or 'none'}, intended use {run.intended_use or 'none'}); "
            "boxes are seeded only from labels a person has approved."
        )
    try:
        selection = build_reviewed_run_selection(root, zarr_path=zarr_path, run=run)
    except ReviewedKeypointSelectionError as exc:
        raise ValueError(f"Keypoint run {keypoints_run!r} cannot be used: {exc}") from exc
    labels = list(selection["run"]["keypoint_labels"])
    if anchor not in labels:
        raise ValueError(
            f"Keypoint run {keypoints_run!r} has no point named {anchor!r}; it has {labels}."
        )
    anchor_index = labels.index(anchor)
    rows = selection["rows"]
    points = selection["points"]
    row_index = np.asarray(rows["row_index"], dtype=np.int64)
    if row_index.size == 0:
        raise ValueError(f"Keypoint run {keypoints_run!r} has no usable rows.")
    crop_names = set(rows["crop_run"])
    if len(crop_names) != 1:
        raise ValueError(f"Keypoint run {keypoints_run!r} names more than one crop run.")
    crop_name = str(next(iter(crop_names)))
    crop = root[f"crop_runs/{crop_name}"]

    point_count = len(labels)
    of_anchor = slice(anchor_index, None, point_count)
    anchor_rows = np.asarray(points["row_index"][of_anchor], dtype=np.int64)
    if not np.array_equal(anchor_rows, row_index):
        raise ValueError("The keypoint listing is not one point of each kind per row.")
    xs, ys = points["x"][of_anchor], points["y"][of_anchor]
    unplaced = [int(row) for row, x, y in zip(row_index, xs, ys) if x is None or y is None]
    if unplaced:
        raise ValueError(
            f"{len(unplaced)} reviewed row(s) have no {anchor!r} position (not placed, "
            f"or marked not visible), starting with rows {unplaced[:5]}."
        )
    if any(value is None for value in rows["roi_origin_x"]):
        raise ValueError(
            f"Crop run {crop_name!r} does not record where its crops sit in the camera frame."
        )
    crop_hw = {(int(h), int(w)) for h, w in zip(rows["crop_height"], rows["crop_width"])}
    if "roi_sizes_full" not in crop:
        raise ValueError(f"Crop run {crop_name!r} has no roi_sizes_full.")
    sizes_full = np.unique(np.asarray(crop["roi_sizes_full"][:])[row_index], axis=0)
    side = next(iter(crop_hw))[0]
    # A square crop stored at its camera size: one crop pixel is one frame pixel.
    if (
        len(crop_hw) != 1
        or crop_hw != {(side, side)}
        or sizes_full.shape[0] != 1
        or sizes_full[0].tolist() != [side, side]
    ):
        raise ValueError(
            f"Crop run {crop_name!r} is not stored at camera scale as one square size; "
            "this tool does not rescale keypoints."
        )
    anchor_xy = np.stack(
        [
            np.asarray(rows["roi_origin_x"], dtype=np.float64) + np.asarray(xs, dtype=np.float64),
            np.asarray(rows["roi_origin_y"], dtype=np.float64) + np.asarray(ys, dtype=np.float64),
        ],
        axis=1,
    )
    outside = (
        (anchor_xy[:, 0] < 0) | (anchor_xy[:, 0] > frame_width)
        | (anchor_xy[:, 1] < 0) | (anchor_xy[:, 1] > frame_height)
    )
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} reviewed row(s) put {anchor!r} outside the camera frame."
        )

    source_run = str(crop.attrs.get("source_refined_detect_run") or "")
    family = root.get(REFINED_FAMILY)
    if not source_run or family is None or source_run not in family:
        raise ValueError(
            f"Crop run {crop_name!r} does not name an accepted box review in this store."
        )
    accepted = _accepted_source_boxes(
        root, source_run, frame_width=frame_width, frame_height=frame_height
    )
    box_keys, box_frames, box_coords = accepted["keys"], accepted["frames"], accepted["coords"]
    if "instance_key" not in crop:
        raise ValueError(f"Crop run {crop_name!r} has no instance_key.")
    row_keys = np.asarray(crop["instance_key"][:])[row_index]
    if np.unique(box_keys).size != box_keys.size or np.unique(row_keys).size != row_keys.size:
        raise ValueError("Box or crop instance keys repeat; rows cannot be matched to boxes.")
    order = np.argsort(row_keys)
    at = np.searchsorted(row_keys[order], box_keys)
    matched = (at < order.size) & (row_keys[order][np.minimum(at, order.size - 1)] == box_keys)
    if not matched.all():
        missing = np.flatnonzero(~matched)
        raise ValueError(
            f"{missing.size} of {box_keys.size} accepted boxes have no reviewed keypoint "
            f"row, starting with box rows {missing[:5].tolist()}. Every box needs one, "
            "so that no frame loses its box."
        )
    unused = int(row_keys.size - box_keys.size)
    if unused:
        raise ValueError(
            f"{unused} reviewed keypoint row(s) belong to no box of {source_run!r}."
        )
    centre = anchor_xy[order][at] / np.asarray([frame_width, frame_height], dtype=np.float64)
    size = np.median(box_coords[:, 2:], axis=0)
    low = np.maximum(centre - size / 2, 0.0)
    high = np.minimum(centre + size / 2, 1.0)
    cut = ((centre - size / 2 < 0.0) | (centre + size / 2 > 1.0)).any(axis=1)
    boxes = np.concatenate([(low + high) / 2, high - low], axis=1).astype(np.float32)
    moved = np.hypot(
        (centre[:, 0] - box_coords[:, 0]) * frame_width,
        (centre[:, 1] - box_coords[:, 1]) * frame_height,
    )
    class_ids = (
        accepted["class_ids"]
        if accepted["class_ids"] is not None
        else np.zeros(box_keys.size, dtype=np.int32)
    )
    return {
        "recording_id": base["recording_id"],
        "frames": base["frames"],
        "source_frame_shape_hw": [int(frame_height), int(frame_width)],
        "keypoints_run": keypoints_run,
        "anchor": anchor,
        "crop_run": crop_name,
        "source_refined_run": source_run,
        "boxes": int(box_keys.size),
        "frames_with_boxes": int(np.unique(box_frames).size),
        "box_size_px": [float(size[0] * frame_width), float(size[1] * frame_height)],
        "boxes_cut_at_frame_edge": int(cut.sum()),
        "centre_shift_px": {
            "median": float(np.median(moved)),
            "max": float(moved.max()),
        },
        "_frame_indices": box_frames.astype(np.int32),
        "_boxes": boxes,
        "_class_ids": class_ids,
        "_box_size_norm": [float(size[0]), float(size[1])],
        "_review_status": dict(run.review_status or {}),
    }


def _sampled_run_documents(
    plan: dict[str, Any], *, keypoints_run: str, anchor: str, rows: int,
    size_norm: list[float], review_status: dict[str, Any],
) -> dict[str, Any]:
    """The record, parameters and inputs of a run seeded from a keypoint run."""

    record = {
        "schema_id": ANCHOR_BOXES_SCHEMA_ID,
        "schema_version": ANCHOR_BOXES_SCHEMA_VERSION,
        "review_state": "unreviewed_candidate",
        "anchor": anchor,
        "keypoints_run": f"refined_keypoints_runs/{keypoints_run}",
        "keypoints_review_status": review_status,
        "crop_run": f"crop_runs/{plan['crop_run']}",
        "source_refined_run": f"{REFINED_FAMILY}/{plan['source_refined_run']}",
        "row_correspondence": "row i is the box of source_refined_run row i, moved",
        "size_rule": SIZE_RULE,
        "box_size_norm": size_norm,
        "edge_rule": EDGE_RULE,
        "box_count": rows,
        "boxes_cut_at_frame_edge": plan["boxes_cut_at_frame_edge"],
    }
    parameters = {
        "method": SEED_OPERATION,
        "anchor": anchor,
        "keypoints_run": keypoints_run,
        "source_refined_run": plan["source_refined_run"],
        "size_rule": SIZE_RULE,
        "edge_rule": EDGE_RULE,
    }
    return {
        "record": record,
        "parameters": parameters,
        "source_context": {
            "selection_policy": "one_box_per_accepted_box_centred_on_keypoint_anchor",
            "anchor": anchor,
            "keypoints_run": keypoints_run,
            "source_refined_run": plan["source_refined_run"],
        },
        "input_artifacts": [
            {"role": "keypoint_labels", "path": record["keypoints_run"]},
            {"role": "accepted_box_review", "path": record["source_refined_run"]},
            {"role": "crop_geometry", "path": record["crop_run"]},
        ],
    }


def seed_refined_detect_from_keypoint_anchor(
    zarr_path: Path,
    *,
    keypoints_run: Optional[str] = None,
    anchor: str,
    run_name: str,
    source_refined_run: Optional[str] = None,
    apply: bool = False,
    anchor_source: str = ANCHOR_SOURCE_KEYPOINTS,
    mask_run: Optional[str] = None,
    leave_frames_without_anchor: bool = False,
) -> dict[str, Any]:
    zarr_path = Path(zarr_path)
    root = open_zarr_group_direct(zarr_path, mode="a" if apply else "r")
    plan = plan_seed(
        root, zarr_path=zarr_path, keypoints_run=keypoints_run, anchor=anchor,
        source_refined_run=source_refined_run, anchor_source=anchor_source,
        mask_run=mask_run, leave_frames_without_anchor=leave_frames_without_anchor,
    )
    frame_indices = plan.pop("_frame_indices")
    boxes = plan.pop("_boxes")
    class_ids = plan.pop("_class_ids")
    recovered_base = bool(plan.pop("_recovered_base", False))
    # A run placed on mask centres carries its own record and labels.
    record_attr = plan.pop("_record_attr", SOURCE_ANCHOR_ATTR)
    seed_operation = plan.pop("_seed_operation", SEED_OPERATION)
    seed_reason = plan.pop("_seed_reason", SEED_REASON)
    rows = int(boxes.shape[0])
    if "_record" in plan:
        documents = {
            "record": plan.pop("_record"),
            "parameters": plan.pop("_parameters"),
            "source_context": plan.pop("_source_context"),
            "input_artifacts": plan.pop("_input_artifacts"),
        }
    else:
        documents = _sampled_run_documents(
            plan, keypoints_run=str(keypoints_run), anchor=anchor, rows=rows,
            size_norm=plan.pop("_box_size_norm"), review_status=plan.pop("_review_status"),
        )
    record, parameters = documents["record"], documents["parameters"]
    report = {"zarr_path": str(zarr_path), "refined_run": run_name, **plan}
    existing = root.get(REFINED_FAMILY)
    if existing is not None and run_name in existing:
        raise ValueError(f"{REFINED_FAMILY}/{run_name} already exists")
    if not apply:
        return {**report, "status": "would_write"}

    frame_height, frame_width = plan["source_frame_shape_hw"]
    parent = require_runs_parent(root, REFINED_FAMILY)
    group = parent.create_group(run_name)
    try:
        mark_run_started(group, run_name=run_name, stage="refined_detect")
        group.attrs.update(
            {
                # A candidate on a selector-ineligible base: never `latest`.
                "stage_selector_eligible": False,
                record_attr: record,
                "refined_family_path": REFINED_FAMILY,
                "refinement_timestamp": datetime.now(timezone.utc).isoformat(),
                "operations": [seed_operation],
                "parameters": parameters,
                "coverage_frames_total": plan["frames"],
            }
        )
        write_curated_refined_detect_surfaces(
            root,
            zarr_path=zarr_path,
            refined_run_name=run_name,
            instance_frame_indices=frame_indices,
            instance_bbox_norm_coords=boxes,
            # The curation codebook has no kind for a box derived from a label.
            # It is not a detector row: a raw_detect row with no detector row
            # to point at breaks the run's identity rules
            # (fisheye.shared.refined_detect_identity). "manual" is the kind
            # for a curated row without detector lineage; no row is flagged as
            # edited, and the reason and the run's record say what made it.
            instance_source_kind_labels=["manual"] * rows,
            instance_reason_labels=[seed_reason] * rows,
            # No bound detect run: -1 makes the writer mint a stable key per box.
            instance_source_detect_row_index=np.full(rows, -1, dtype=np.int32),
            instance_manual_edit_flags=np.zeros(rows, dtype=bool),
            instance_confidence_scores=np.ones(rows, dtype=np.float32),
            instance_class_ids=class_ids,
            command=" ".join(sys.argv),
            source_context=documents["source_context"],
        )
        instances = group["instances"]
        if "instance_key" not in instances or int(instances["frame_indices"].shape[0]) != rows:
            raise ValueError("the refined run was not written with one keyed row per box")
        if (
            instances.attrs.get("bbox_norm_reference_space") != "source_image"
            or int(instances.attrs.get("bbox_norm_reference_width", -1)) != int(frame_width)
            or int(instances.attrs.get("bbox_norm_reference_height", -1)) != int(frame_height)
        ):
            raise ValueError(
                "the refined run did not record the camera frame as its box reference"
            )
        stored_frames = np.asarray(instances["frame_indices"][:])
        stored_boxes = np.asarray(instances["bbox_norm_coords"][:])
        if not np.array_equal(
            stored_frames.astype(np.int64), np.asarray(frame_indices, dtype=np.int64)
        ) or not np.array_equal(
            stored_boxes.astype(np.float32), np.asarray(boxes, dtype=np.float32)
        ):
            raise ValueError("the refined run's boxes differ from the boxes that were derived")
        # What acceptance on the keypoints' review compares the run with: a run
        # edited after this point is no longer the derived boxes.
        record = {**record, WRITTEN_BOXES_KEY: written_boxes_record(stored_frames, stored_boxes)}
        group.attrs[record_attr] = record
        mark_run_complete(
            group,
            parent_group=parent,
            run_name=run_name,
            run_provenance=build_writer_run_provenance(
                command=TOOL_NAME,
                params=parameters,
                input_artifacts=documents["input_artifacts"],
            ),
        )
    except Exception:
        # A failed seed leaves no partial run behind.
        del parent[run_name]
        raise
    if recovered_base:
        # Recovered stores are read through consolidated metadata.
        refresh_recovered_store_metadata(zarr_path.expanduser().resolve())
    return {**report, "status": "written"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path,
                        help="A training store with a published base (sampled or recovered).")
    parser.add_argument("--keypoints-run", default=None,
                        help="Name of the approved refined keypoint run to take the anchor from. "
                             "Not for a recovered store, whose keypoints are its recovered pose rows.")
    parser.add_argument("--source-refined-run", default=None,
                        help="Recovered stores only: the accepted box run to take rows and size from.")
    parser.add_argument("--anchor", default="swim_bladder",
                        help="Keypoint the boxes are centred on (default: swim_bladder).")
    parser.add_argument("--anchor-source", choices=list(ANCHOR_SOURCES),
                        default=ANCHOR_SOURCE_KEYPOINTS,
                        help="Where the anchor comes from: reviewed keypoints (default), or "
                             "the centre of a reviewed subject mask (--mask-run). Never both; "
                             "there is no fallback from one to the other.")
    parser.add_argument("--mask-run", default=None,
                        help="With --anchor-source masks: the approved refined subject-mask run "
                             "whose --anchor mask centre the boxes are centred on, by exact name.")
    parser.add_argument("--leave-frames-without-anchor", action="store_true",
                        help="With --anchor-source masks: write the boxes that have a reviewed, "
                             "non-empty mask and leave the other frames without a box, to be "
                             "resolved by a person in the box app. Without it the command "
                             "lists those frames and writes nothing.")
    parser.add_argument("--run-name", required=True, help="Name of the new refined detect run.")
    parser.add_argument("--apply", action="store_true", help="Write the run. Default is a dry run.")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    args = parser.parse_args(argv)
    report = seed_refined_detect_from_keypoint_anchor(
        args.zarr_path,
        keypoints_run=args.keypoints_run,
        anchor=args.anchor,
        run_name=args.run_name,
        source_refined_run=args.source_refined_run,
        apply=bool(args.apply),
        anchor_source=args.anchor_source,
        mask_run=args.mask_run,
        leave_frames_without_anchor=bool(args.leave_frames_without_anchor),
    )
    if args.json:
        json.dump(report, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        for key, value in report.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
