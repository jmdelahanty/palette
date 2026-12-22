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

The result is a new ``refined_detect_runs`` entry written by the same curation
writer as the other entries. **The boxes are unreviewed candidates.** The run
is selector-ineligible and carries no review status, no frame-review contract
and no frame decisions; it changes nothing about the accepted review or the
crops. Training export still needs the run reviewed in the labeling web app
and accepted with ``accept_detect_review``.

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

from fisheye.shared.keypoint_review_state import APPROVED
from fisheye.shared.refined_detect_curation import write_curated_refined_detect_surfaces
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.training.reviewed_keypoint_selection import (
    ReviewedKeypointSelectionError,
    build_reviewed_run_selection,
    summarize_refined_keypoint_runs,
)
from fisheye.utils.import_refined_detect_boxes import require_candidate_training_base

TOOL_NAME = "seed_refined_detect_from_keypoint_anchor"
ANCHOR_BOXES_SCHEMA_ID = "palette.refined_detect_keypoint_anchor_boxes"
ANCHOR_BOXES_SCHEMA_VERSION = 1
REFINED_FAMILY = "refined_detect_runs"
SEED_REASON = "keypoint_anchor_box_unreviewed"
SEED_OPERATION = "keypoint_anchor_box_seed"
SIZE_RULE = "median_width_and_height_of_source_run"
EDGE_RULE = "cut_at_frame_edge"
SOURCE_ANCHOR_ATTR = "source_keypoint_anchor"
_TRAINING_USES = {"training", "analysis_and_training"}


def _review(group: Any, attr: str) -> tuple[str, str]:
    status = group.attrs.get(attr)
    if not isinstance(status, Mapping):
        return "", ""
    return (
        str(status.get("state") or "").strip().lower(),
        str(status.get("intended_use") or "").strip().lower(),
    )


def plan_seed(
    root: Any, *, zarr_path: Path, keypoints_run: str, anchor: str
) -> dict[str, Any]:
    """Work out the boxes from the store. Writes nothing."""

    base = require_candidate_training_base(root, boxes_are="seeded")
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
    box_keys = np.asarray(instances["instance_key"][:])
    box_frames = np.asarray(instances["frame_indices"][:], dtype=np.int64)
    box_coords = np.asarray(instances["bbox_norm_coords"][:], dtype=np.float64)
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
        np.asarray(instances["class_ids"][:], dtype=np.int32)
        if "class_ids" in instances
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


def seed_refined_detect_from_keypoint_anchor(
    zarr_path: Path,
    *,
    keypoints_run: str,
    anchor: str,
    run_name: str,
    apply: bool = False,
) -> dict[str, Any]:
    zarr_path = Path(zarr_path)
    root = open_zarr_group_direct(zarr_path, mode="a" if apply else "r")
    plan = plan_seed(root, zarr_path=zarr_path, keypoints_run=keypoints_run, anchor=anchor)
    frame_indices = plan.pop("_frame_indices")
    boxes = plan.pop("_boxes")
    class_ids = plan.pop("_class_ids")
    size_norm = plan.pop("_box_size_norm")
    review_status = plan.pop("_review_status")
    report = {"zarr_path": str(zarr_path), "refined_run": run_name, **plan}
    existing = root.get(REFINED_FAMILY)
    if existing is not None and run_name in existing:
        raise ValueError(f"{REFINED_FAMILY}/{run_name} already exists")
    if not apply:
        return {**report, "status": "would_write"}

    rows = int(boxes.shape[0])
    frame_height, frame_width = plan["source_frame_shape_hw"]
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
    parent = require_runs_parent(root, REFINED_FAMILY)
    group = parent.create_group(run_name)
    try:
        mark_run_started(group, run_name=run_name, stage="refined_detect")
        group.attrs.update(
            {
                # A candidate on a selector-ineligible base: never `latest`.
                "stage_selector_eligible": False,
                SOURCE_ANCHOR_ATTR: record,
                "refined_family_path": REFINED_FAMILY,
                "refinement_timestamp": datetime.now(timezone.utc).isoformat(),
                "operations": [SEED_OPERATION],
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
            # As for imported box tables, the reason and the run's record say
            # what made the box.
            instance_source_kind_labels=["raw_detect"] * rows,
            instance_reason_labels=[SEED_REASON] * rows,
            # No bound detect run: -1 makes the writer mint a stable key per box.
            instance_source_detect_row_index=np.full(rows, -1, dtype=np.int32),
            instance_manual_edit_flags=np.zeros(rows, dtype=bool),
            instance_confidence_scores=np.ones(rows, dtype=np.float32),
            instance_class_ids=class_ids,
            command=" ".join(sys.argv),
            source_context={
                "selection_policy": "one_box_per_accepted_box_centred_on_keypoint_anchor",
                "anchor": anchor,
                "keypoints_run": keypoints_run,
                "source_refined_run": plan["source_refined_run"],
            },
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
        mark_run_complete(
            group,
            parent_group=parent,
            run_name=run_name,
            run_provenance=build_writer_run_provenance(
                command=TOOL_NAME,
                params=parameters,
                input_artifacts=[
                    {"role": "keypoint_labels", "path": record["keypoints_run"]},
                    {"role": "accepted_box_review", "path": record["source_refined_run"]},
                    {"role": "crop_geometry", "path": record["crop_run"]},
                ],
            ),
        )
    except Exception:
        # A failed seed leaves no partial run behind.
        del parent[run_name]
        raise
    return {**report, "status": "written"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path, help="A published sampled training base.")
    parser.add_argument("--keypoints-run", required=True,
                        help="Name of the approved refined keypoint run to take the anchor from.")
    parser.add_argument("--anchor", default="swim_bladder",
                        help="Keypoint the boxes are centred on (default: swim_bladder).")
    parser.add_argument("--run-name", required=True, help="Name of the new refined detect run.")
    parser.add_argument("--apply", action="store_true", help="Write the run. Default is a dry run.")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    args = parser.parse_args(argv)
    report = seed_refined_detect_from_keypoint_anchor(
        args.zarr_path,
        keypoints_run=args.keypoints_run,
        anchor=args.anchor,
        run_name=args.run_name,
        apply=bool(args.apply),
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
