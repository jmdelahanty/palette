#!/usr/bin/env python3
"""Write a recovered store's reviewed boxes as a refined detect run.

A recovered training store keeps the boxes of the merged detector set it was
recovered from, under ``recovered_sources/detect``: one box per frame, admitted
by the recovery only because that set's manifest required approved, manually
reviewed boxes. This tool writes those boxes, unchanged, as a
``refined_detect_runs`` entry on the store's recovered frame base, through the
same curation writer every other box entry uses.

The run is a candidate until it is accepted. Its record names the merged set,
its manifest digest and the review gate the recovery applied, which is the
evidence ``accept_detect_review --review-basis recovered_historical_review``
requires. The review itself happened before the recovery; this tool does not
claim a new one.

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

from fisheye.shared.detect_review_basis import (
    RECOVERED_BOXES_SCHEMA_ID,
    RECOVERED_BOXES_SCHEMA_VERSION,
    RECOVERED_BOXES_SOURCE_PATH,
    REVIEW_BASIS_RECOVERED_HISTORICAL,
    SOURCE_RECOVERED_BOXES_ATTR,
)
from fisheye.shared.refined_detect_curation import write_curated_refined_detect_surfaces
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr.training_base_frames import BASE_KIND_RECOVERED
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.training.recover_merged_training_recording import _sha256_array
from fisheye.training.recovered_training_frame_base import refresh_recovered_store_metadata
from fisheye.utils.import_refined_detect_boxes import require_candidate_training_base

TOOL_NAME = "seed_refined_detect_from_recovered_boxes"
REFINED_FAMILY = "refined_detect_runs"
SOURCE_BOXES = RECOVERED_BOXES_SOURCE_PATH
SEED_REASON = "recovered_reviewed_box"
SEED_OPERATION = "recovered_box_seed"
REQUIRED_REVIEW_GATE_PREFIX = "require_approved/"


def plan_seed(root: Any) -> dict[str, Any]:
    """Read the recovered boxes and their review evidence. Writes nothing."""

    base = require_candidate_training_base(root, boxes_are="seeded")
    if base["base_kind"] != BASE_KIND_RECOVERED:
        raise ValueError(
            "This tool reads the boxes of a recovered training store; the archive's "
            "base is not a recovered training frame base."
        )
    source_detect = root.attrs.get("source_detect")
    gate = str((source_detect or {}).get("review_gate") or "") if isinstance(source_detect, dict) else ""
    if not gate.startswith(REQUIRED_REVIEW_GATE_PREFIX):
        raise ValueError(
            "The recovery did not record that the store's boxes came from a set "
            "that required approved boxes (source_detect review_gate); they cannot "
            "be carried as reviewed."
        )
    recorded = root.attrs.get("array_sha256")
    if SOURCE_BOXES not in root or not isinstance(recorded, dict) or SOURCE_BOXES not in recorded:
        raise ValueError(f"The store holds no {SOURCE_BOXES} with a recorded digest.")
    stored = np.asarray(root[SOURCE_BOXES][:])
    if _sha256_array(stored) != recorded[SOURCE_BOXES]:
        raise ValueError(f"{SOURCE_BOXES} no longer matches the digest the recovery recorded.")
    frames = int(base["frames"])
    boxes = np.asarray(stored, dtype=np.float64)
    if boxes.shape != (frames, 4):
        raise ValueError(
            f"{SOURCE_BOXES} is not one [cx, cy, w, h] box per stored frame "
            f"({boxes.shape} for {frames} frames)."
        )
    if not np.isfinite(boxes).all() or boxes.min() < 0.0 or boxes.max() > 1.0:
        raise ValueError(f"{SOURCE_BOXES} holds a box that is not normalised to [0, 1].")
    if (boxes[:, 2:] <= 0.0).any():
        raise ValueError(f"{SOURCE_BOXES} holds a box with no width or no height.")
    frame_height, frame_width = base["source_frame_shape_hw"]
    return {
        "recording_id": base["recording_id"],
        "frames": frames,
        "source_frame_shape_hw": [int(frame_height), int(frame_width)],
        "boxes": frames,
        "frames_with_boxes": frames,
        "frames_without_boxes": 0,
        "review_gate": gate,
        "source_set_id": str(source_detect.get("set_id") or ""),
        "source_boxes_sha256": str(recorded[SOURCE_BOXES]),
        "_boxes": stored,
        "_source_detect": dict(source_detect),
        "_recovery_schema_id": str(root.attrs.get("schema_id") or ""),
    }


def seed_refined_detect_from_recovered_boxes(
    zarr_path: Path, *, run_name: str, apply: bool = False
) -> dict[str, Any]:
    zarr_path = Path(zarr_path)
    root = open_zarr_group_direct(zarr_path, mode="a" if apply else "r")
    plan = plan_seed(root)
    boxes = plan.pop("_boxes")
    source_detect = plan.pop("_source_detect")
    recovery_schema_id = plan.pop("_recovery_schema_id")
    report = {"zarr_path": str(zarr_path), "refined_run": run_name, **plan}
    existing = root.get(REFINED_FAMILY)
    if existing is not None and run_name in existing:
        raise ValueError(f"{REFINED_FAMILY}/{run_name} already exists")
    if not apply:
        return {**report, "status": "would_write"}

    rows = int(boxes.shape[0])
    frame_height, frame_width = plan["source_frame_shape_hw"]
    record = {
        "schema_id": RECOVERED_BOXES_SCHEMA_ID,
        "schema_version": RECOVERED_BOXES_SCHEMA_VERSION,
        "review_state": "unaccepted_candidate",
        "review_basis": REVIEW_BASIS_RECOVERED_HISTORICAL,
        "boxes": SOURCE_BOXES,
        "boxes_sha256": plan["source_boxes_sha256"],
        "boxes_changed": False,
        "box_count": rows,
        "recovery_schema_id": recovery_schema_id,
        "source_detect": source_detect,
        "review_gate": plan["review_gate"],
    }
    parameters = {
        "method": SEED_OPERATION,
        "source_boxes_sha256": plan["source_boxes_sha256"],
        "boxes_changed": False,
    }
    family_is_new = REFINED_FAMILY not in root
    parent = require_runs_parent(root, REFINED_FAMILY)
    group = parent.create_group(run_name)
    try:
        mark_run_started(group, run_name=run_name, stage="refined_detect")
        group.attrs.update(
            {
                # A candidate on a selector-ineligible base: never `latest`.
                "stage_selector_eligible": False,
                SOURCE_RECOVERED_BOXES_ATTR: record,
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
            instance_frame_indices=np.arange(rows, dtype=np.int32),
            instance_bbox_norm_coords=boxes,
            # The merged set these boxes came from was the reviewed manual
            # detection export (the recovery refused any other), and no
            # detector row exists in this store for them to point at. A
            # raw_detect row without its detector row would break the run's
            # identity rules. Whether a person moved each box is not known, so
            # no row is flagged as edited.
            instance_source_kind_labels=["manual"] * rows,
            instance_reason_labels=[SEED_REASON] * rows,
            # No bound detect run: -1 makes the writer mint a stable key per box.
            instance_source_detect_row_index=np.full(rows, -1, dtype=np.int32),
            instance_manual_edit_flags=np.zeros(rows, dtype=bool),
            instance_confidence_scores=np.ones(rows, dtype=np.float32),
            instance_class_ids=np.zeros(rows, dtype=np.int32),
            command=" ".join(sys.argv),
            source_context={
                "selection_policy": "every_recovered_reviewed_box",
                "source_boxes_sha256": plan["source_boxes_sha256"],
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
        written = np.asarray(instances["bbox_norm_coords"][:], dtype=np.float32)
        if not np.array_equal(written, np.asarray(boxes, dtype=np.float32)):
            raise ValueError("the refined run's boxes differ from the recovered boxes")
        mark_run_complete(
            group,
            parent_group=parent,
            run_name=run_name,
            run_provenance=build_writer_run_provenance(
                command=TOOL_NAME,
                params=parameters,
                input_artifacts=[
                    {"role": "recovered_reviewed_boxes", "path": SOURCE_BOXES,
                     "sha256": plan["source_boxes_sha256"]},
                ],
            ),
        )
    except Exception:
        # A failed seed leaves no partial run behind.
        del parent[run_name]
        if family_is_new:
            del root[REFINED_FAMILY]
        raise
    refresh_recovered_store_metadata(zarr_path)
    return {**report, "status": "written"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path, help="A recovered store with a recovered frame base.")
    parser.add_argument("--run-name", required=True, help="Name of the new refined detect run.")
    parser.add_argument("--apply", action="store_true", help="Write the run. Default is a dry run.")
    args = parser.parse_args(argv)
    report = seed_refined_detect_from_recovered_boxes(
        args.zarr_path, run_name=args.run_name, apply=bool(args.apply)
    )
    json.dump({"tool": TOOL_NAME, **report}, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
