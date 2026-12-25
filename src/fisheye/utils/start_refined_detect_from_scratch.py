#!/usr/bin/env python3
"""Start a box run with no boxes, for a person to draw every box from scratch.

A box normally enters a training base from a registered detector run, from
``seed_refined_detect_from_blob_artifact``, from ``import_refined_detect_boxes``
or from a person drawing it in the labeling web app. The web app opens a
complete ``refined_detect_runs`` entry; on a store no detector has run on,
none exists. This tool writes one: complete, with no boxes, every frame
undecided, through the same curation writer the other entries use.

The run records why it has no detector run behind it
(``fisheye.shared.refined_detect_from_scratch``). It is an unreviewed
candidate: selector-ineligible, with no review status, no frame-review
contract and no frame decisions. A person then decides every frame in the box
review app (one or more boxes, or a reviewed negative), and
``accept_detect_review --selector-ineligible-candidate`` accepts the run only
when no frame is left undecided.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from fisheye.shared.refined_detect_curation import write_curated_refined_detect_surfaces
from fisheye.shared.refined_detect_from_scratch import (
    FROM_SCRATCH_OPERATION,
    FROM_SCRATCH_START_ATTR,
    from_scratch_start_record,
    require_from_scratch_start,
)
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr.training_base_frames import BASE_KIND_SAMPLED
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.utils.import_refined_detect_boxes import require_candidate_training_base

TOOL_NAME = "start_refined_detect_from_scratch"
REFINED_FAMILY = "refined_detect_runs"


def plan_start(root: Any) -> dict[str, Any]:
    """Check the store is a published, unaccepted base with camera frames. Writes nothing."""

    base = require_candidate_training_base(root, boxes_are="drawn")
    if base["base_kind"] != BASE_KIND_SAMPLED:
        raise ValueError(
            "A from-scratch box run is for a sampled training base, whose frames "
            "are camera frames; this store's base is a recovered training frame "
            "base, which already holds reviewed boxes."
        )
    raw = root.get("raw_video")
    if raw is None or "images_ds" not in raw or "images_full" not in raw:
        raise ValueError(
            "The store lacks raw_video/images_ds (what the box review app shows) "
            "or raw_video/images_full (what acceptance and the crop step read)."
        )
    frame_height, frame_width = base["source_frame_shape_hw"]
    return {
        "recording_id": base["recording_id"],
        "frames": int(base["frames"]),
        "source_frame_shape_hw": [int(frame_height), int(frame_width)],
        "boxes": 0,
        "frames_with_boxes": 0,
        "frames_without_boxes": int(base["frames"]),
    }


def start_refined_detect_from_scratch(
    zarr_path: Path, *, run_name: str, reason: str, apply: bool = False
) -> dict[str, Any]:
    zarr_path = Path(zarr_path)
    root = open_zarr_group_direct(zarr_path, mode="a" if apply else "r")
    plan = plan_start(root)
    record = from_scratch_start_record(reason=reason, frame_count=plan["frames"])
    report = {"zarr_path": str(zarr_path), "refined_run": run_name, **plan,
              "reason": record["reason"]}
    existing = root.get(REFINED_FAMILY)
    if existing is not None and run_name in existing:
        raise ValueError(f"{REFINED_FAMILY}/{run_name} already exists")
    if not apply:
        return {**report, "status": "would_write"}

    frame_height, frame_width = plan["source_frame_shape_hw"]
    parameters = {"method": FROM_SCRATCH_OPERATION, "boxes": 0, "detector_run": None}
    family_is_new = REFINED_FAMILY not in root
    parent = require_runs_parent(root, REFINED_FAMILY)
    group = parent.create_group(run_name)
    try:
        mark_run_started(group, run_name=run_name, stage="refined_detect")
        group.attrs.update(
            {
                # A candidate on a selector-ineligible base: never `latest`.
                "stage_selector_eligible": False,
                FROM_SCRATCH_START_ATTR: record,
                "refined_family_path": REFINED_FAMILY,
                "refinement_timestamp": datetime.now(timezone.utc).isoformat(),
                "operations": [FROM_SCRATCH_OPERATION],
                "parameters": parameters,
                "coverage_frames_total": plan["frames"],
            }
        )
        write_curated_refined_detect_surfaces(
            root,
            zarr_path=zarr_path,
            refined_run_name=run_name,
            instance_frame_indices=np.empty((0,), dtype=np.int32),
            instance_bbox_norm_coords=np.empty((0, 4), dtype=np.float64),
            instance_source_kind_labels=[],
            instance_reason_labels=[],
            instance_source_detect_row_index=np.empty((0,), dtype=np.int32),
            instance_manual_edit_flags=np.zeros(0, dtype=bool),
            instance_confidence_scores=np.ones(0, dtype=np.float32),
            instance_class_ids=np.zeros(0, dtype=np.int32),
            # Given, though empty: the writer mints keys only for rows, and a
            # run without the key column is opened by the box review app as
            # one box per frame, not as a set of boxes per frame.
            instance_key=np.empty((0,), dtype=np.uint64),
            instance_key_origin_codes=np.empty((0,), dtype=np.int8),
            command=" ".join(sys.argv),
            source_context={"selection_policy": "from_scratch_no_boxes"},
        )
        instances = group["instances"]
        if "instance_key" not in instances or int(instances["frame_indices"].shape[0]) != 0:
            raise ValueError("the refined run was not written as an empty keyed table")
        if (
            instances.attrs.get("bbox_norm_reference_space") != "source_image"
            or int(instances.attrs.get("bbox_norm_reference_width", -1)) != int(frame_width)
            or int(instances.attrs.get("bbox_norm_reference_height", -1)) != int(frame_height)
        ):
            raise ValueError(
                "the refined run did not record the camera frame as its box "
                "reference; the archive's size attributes disagree with its frames"
            )
        require_from_scratch_start(group, frame_count=plan["frames"])
        mark_run_complete(
            group,
            parent_group=parent,
            run_name=run_name,
            run_provenance=build_writer_run_provenance(
                command=TOOL_NAME, params=parameters, input_artifacts=[]
            ),
        )
    except Exception:
        # A failed start leaves no partial run behind.
        del parent[run_name]
        if family_is_new:
            del root[REFINED_FAMILY]
        raise
    return {**report, "status": "written"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path, help="published sampled training base")
    parser.add_argument("--run-name", required=True, help="name of the refined run to create")
    parser.add_argument("--reason", required=True,
                        help="who decided the boxes are drawn from scratch, and when")
    parser.add_argument("--apply", action="store_true", help="write the run; without it nothing changes")
    args = parser.parse_args(argv)
    result = start_refined_detect_from_scratch(
        args.zarr_path, run_name=args.run_name, reason=args.reason, apply=args.apply
    )
    json.dump({"tool": TOOL_NAME, **result}, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
