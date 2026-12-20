"""Bring a table of boxes onto a published training base as a reviewable run.

A box normally enters a training base from a registered detector run, from
``seed_refined_detect_from_blob_artifact`` (blob-detector boxes already in the
archive), or from a person drawing it in the labeling web app. This tool is
the declared entry for boxes that exist only as a table outside the archive,
for example proposals made before the base was published.

It writes the boxes, unchanged, into a new ``refined_detect_runs`` entry
through the same curation writer the other entries use: one row per box with
a minted ``instance_key``. It refuses a table that does not say what made the
boxes.

The boxes are unreviewed candidates. The run is written selector-ineligible
with no review status, no frame-review contract and no frame decisions, so the
merged training export still requires review in the labeling web app and
``accept_detect_review``. A ``prior_review`` note in the table is copied into
the run's record for the reviewer to cite; it is never treated as a review.

Box coordinates are ``[cx, cy, w, h]`` normalised to the camera's full frame
(not to a downsampled or padded training image), so they mean the same thing
whatever image transform the base records.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from fisheye.shared.instance_keys import resolve_recording_identity
from fisheye.shared.refined_detect_curation import write_curated_refined_detect_surfaces
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)

TOOL_NAME = "import_refined_detect_boxes"
BOX_TABLE_SCHEMA_ID = "palette.refined_detect_box_table"
BOX_TABLE_SCHEMA_VERSION = 1
BOX_TABLE_BBOX_FORMAT = "cxcywh_normalized_to_source_frame"
REFINED_FAMILY = "refined_detect_runs"
RUN_PREFIX = "refined_box_import_"
IMPORT_REASON = "box_table_import_unreviewed"
IMPORT_OPERATION = "box_table_import"
SOURCE_BOX_TABLE_ATTR = "source_box_table"

_TABLE_FIELDS = {
    "schema_id",
    "schema_version",
    "recording_id",
    "source_frame_shape_hw",
    "bbox_format",
    "origin",
    "prior_review",
    "boxes",
}
_ORIGIN_REQUIRED = ("method", "description", "produced_at_utc", "produced_by")
_ORIGIN_FIELDS = {*_ORIGIN_REQUIRED, "inputs"}
_PRIOR_REVIEW_REQUIRED = ("reviewer", "reviewed_at_utc", "evidence")
_BOX_FIELDS = {"source_frame_index", "bbox_norm", "class_id"}


def _whole_number(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_text_fields(
    record: Any, names: Sequence[str], *, where: str
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"The box table's {where} must be a JSON object.")
    for name in names:
        value = record.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"The box table's {where} must state {name!r}.")
    return record


def read_box_table(path: str | Path) -> dict[str, Any]:
    """Read and check a box-table document. Nothing about an archive is checked here."""

    source = Path(path).expanduser().resolve()
    raw_bytes = source.read_bytes()
    try:
        document = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Box table {source} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"Box table {source} must be a JSON object.")
    if document.get("schema_id") != BOX_TABLE_SCHEMA_ID:
        raise ValueError(f"Box table must declare schema_id {BOX_TABLE_SCHEMA_ID!r}.")
    if document.get("schema_version") != BOX_TABLE_SCHEMA_VERSION:
        raise ValueError(
            f"Box table must declare schema_version {BOX_TABLE_SCHEMA_VERSION}."
        )
    unknown = sorted(set(document) - _TABLE_FIELDS)
    if unknown:
        raise ValueError(f"Box table has unknown fields: {unknown}.")
    if document.get("bbox_format") != BOX_TABLE_BBOX_FORMAT:
        raise ValueError(
            f"Box table must declare bbox_format {BOX_TABLE_BBOX_FORMAT!r}: "
            "boxes are [cx, cy, w, h] normalised to the camera's full frame."
        )
    recording_id = document.get("recording_id")
    if not isinstance(recording_id, str) or not recording_id.strip():
        raise ValueError("Box table must state the recording_id its boxes belong to.")
    shape = document.get("source_frame_shape_hw")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or not all(_whole_number(value) and value > 0 for value in shape)
    ):
        raise ValueError(
            "Box table must state source_frame_shape_hw as [height, width] in pixels."
        )

    # What made the boxes is required; without it the run cannot say where
    # its rows came from.
    origin = _require_text_fields(
        document.get("origin"), _ORIGIN_REQUIRED, where="origin"
    )
    unknown = sorted(set(origin) - _ORIGIN_FIELDS)
    if unknown:
        raise ValueError(f"The box table's origin has unknown fields: {unknown}.")
    inputs = origin.get("inputs", [])
    if not isinstance(inputs, list):
        raise ValueError("The box table's origin inputs must be a JSON array.")
    for item in inputs:
        _require_text_fields(item, ("path", "sha256"), where="origin input")
    prior_review = document.get("prior_review")
    if prior_review is not None:
        _require_text_fields(prior_review, _PRIOR_REVIEW_REQUIRED, where="prior_review")
        unknown = sorted(set(prior_review) - set(_PRIOR_REVIEW_REQUIRED))
        if unknown:
            raise ValueError(
                f"The box table's prior_review has unknown fields: {unknown}."
            )

    boxes = document.get("boxes")
    if not isinstance(boxes, list) or not boxes:
        raise ValueError("Box table holds no boxes.")
    frames = np.empty(len(boxes), dtype=np.int64)
    coords = np.empty((len(boxes), 4), dtype=np.float64)
    classes = np.zeros(len(boxes), dtype=np.int32)
    for index, box in enumerate(boxes):
        if not isinstance(box, dict) or set(box) - _BOX_FIELDS:
            raise ValueError(
                f"Box {index} must be an object with source_frame_index, bbox_norm "
                "and optionally class_id."
            )
        frame = box.get("source_frame_index")
        if not _whole_number(frame) or frame < 0:
            raise ValueError(f"Box {index} needs a non-negative source_frame_index.")
        values = box.get("bbox_norm")
        if (
            not isinstance(values, list)
            or len(values) != 4
            or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in values
            )
        ):
            raise ValueError(f"Box {index} needs bbox_norm as four numbers.")
        class_id = box.get("class_id", 0)
        if not _whole_number(class_id) or class_id < 0:
            raise ValueError(f"Box {index} has an invalid class_id {class_id!r}.")
        frames[index] = frame
        coords[index] = values
        classes[index] = class_id
    # The same rule the labeling web app applies to a drawn box, except that
    # a box outside the rule is refused here rather than clipped.
    if not np.isfinite(coords).all():
        raise ValueError("Box table holds a box that is not finite.")
    if coords.min() < 0.0 or coords.max() > 1.0:
        row = int(np.argwhere((coords < 0.0) | (coords > 1.0))[0][0])
        raise ValueError(
            f"Box {row} is not normalised to [0, 1]: {coords[row].tolist()}."
        )
    if (coords[:, 2:] <= 0.0).any():
        row = int(np.argwhere((coords[:, 2:] <= 0.0).any(axis=1))[0][0])
        raise ValueError(f"Box {row} has no width or no height.")
    keyed = np.concatenate([frames[:, None].astype(np.float64), coords, classes[:, None]], axis=1)
    if np.unique(keyed, axis=0).shape[0] != keyed.shape[0]:
        raise ValueError("Box table holds the same box twice on one frame.")
    return {
        "path": str(source),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "recording_id": recording_id.strip(),
        "source_frame_shape_hw": [int(shape[0]), int(shape[1])],
        "origin": origin,
        "prior_review": prior_review,
        "source_frame_indices": frames,
        "bbox_norm_coords": coords,
        "class_ids": classes,
    }


def read_candidate_base(root: Any) -> dict[str, Any]:
    """Check that ``root`` is a published base still awaiting review.

    Returns its recording id, camera frame size and the source frame each
    stored frame came from. Writes nothing.
    """

    publication = root.attrs.get("sampled_training_base_publication")
    if (
        str(root.attrs.get("zarr_purpose") or "") != "training"
        or not isinstance(publication, dict)
        or publication.get("publication_status") != "complete"
    ):
        raise ValueError(
            "The archive is not a published sampled training base; publish one "
            "with fisheye.utils.publish_sampled_training_base first."
        )
    if root.attrs.get("stage_selector_eligible") is not False:
        raise ValueError(
            "The archive is not a selector-ineligible training candidate; boxes "
            "are imported only before review is accepted."
        )
    raw = root.get("raw_video")
    if raw is None or any(
        name not in raw for name in ("images_full", "images_ds", "original_frame_indices")
    ):
        raise ValueError(
            "The archive is missing raw_video/images_full, images_ds or "
            "original_frame_indices."
        )
    frame_count = int(raw["images_full"].shape[0])
    frame_hw = [int(value) for value in raw["images_full"].shape[1:3]]
    declared = raw.attrs.get("original_resolution")
    if declared is not None and [int(value) for value in list(declared)[:2]] != frame_hw:
        raise ValueError(
            "raw_video/images_full and raw_video original_resolution disagree on "
            "the camera frame size."
        )
    source_frames = np.asarray(raw["original_frame_indices"][:], dtype=np.int64)
    if source_frames.shape[0] != frame_count or np.any(np.diff(source_frames) <= 0):
        raise ValueError(
            "raw_video/original_frame_indices is not one increasing source frame "
            "per stored frame."
        )
    return {
        "recording_id": resolve_recording_identity(root.attrs),
        "frame_count": frame_count,
        "source_frame_shape_hw": frame_hw,
        "source_frame_indices": source_frames,
    }


def plan_import(root: Any, table: dict[str, Any]) -> dict[str, Any]:
    """Check the table against a published base. Writes nothing."""

    base = read_candidate_base(root)
    recording_identity = base["recording_id"]
    if table["recording_id"] != recording_identity:
        raise ValueError(
            f"The box table is for recording {table['recording_id']!r} but the "
            f"archive is {recording_identity!r}."
        )
    frame_count = base["frame_count"]
    frame_hw = base["source_frame_shape_hw"]
    if table["source_frame_shape_hw"] != frame_hw:
        raise ValueError(
            f"The box table is normalised to a {table['source_frame_shape_hw'][0]}x"
            f"{table['source_frame_shape_hw'][1]} frame (height x width) but the "
            f"archive's camera frame is {frame_hw[0]}x{frame_hw[1]}."
        )
    source_frames = base["source_frame_indices"]
    wanted = table["source_frame_indices"]
    rows = np.searchsorted(source_frames, wanted)
    found = (rows < frame_count) & (
        source_frames[np.minimum(rows, frame_count - 1)] == wanted
    )
    if not found.all():
        missing = sorted({int(value) for value in wanted[~found].tolist()})
        raise ValueError(
            f"The box table names {len(missing)} source frame(s) the archive does "
            f"not hold, starting with {missing[:5]}."
        )
    # Rows ordered by stored frame; boxes on one frame keep their table order.
    order = np.argsort(rows, kind="stable")
    counts = np.bincount(rows, minlength=frame_count)
    return {
        "recording_id": recording_identity,
        "frames": frame_count,
        "source_frame_shape_hw": frame_hw,
        "boxes": int(wanted.shape[0]),
        "frames_with_boxes": int(np.count_nonzero(counts)),
        "frames_without_boxes": int(frame_count - np.count_nonzero(counts)),
        "max_boxes_per_frame": int(counts.max()),
        "_frame_indices": rows[order].astype(np.int32),
        "_boxes": table["bbox_norm_coords"][order],
        "_class_ids": table["class_ids"][order],
    }


def _source_box_table_record(table: dict[str, Any], *, boxes: int) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_id": BOX_TABLE_SCHEMA_ID,
        "schema_version": BOX_TABLE_SCHEMA_VERSION,
        "path": table["path"],
        "sha256": table["sha256"],
        "box_count": int(boxes),
        "bbox_format": BOX_TABLE_BBOX_FORMAT,
        "origin": table["origin"],
        "review_state": "unreviewed_candidate",
    }
    if table["prior_review"] is not None:
        # Kept for the reviewer to cite. It is not a review of this run.
        record["prior_review_note"] = table["prior_review"]
    return record


def write_unreviewed_candidate_run(
    root: Any,
    *,
    zarr_path: Path,
    run_name: str,
    frame_count: int,
    source_frame_shape_hw: Sequence[int],
    frame_indices: np.ndarray,
    boxes: np.ndarray,
    class_ids: np.ndarray,
    confidence_scores: np.ndarray,
    reason: str,
    operation: str,
    parameters: dict[str, Any],
    source_attr: str,
    source_record: dict[str, Any],
    source_context: dict[str, Any],
    tool_name: str,
    input_artifacts: Sequence[dict[str, Any]],
) -> None:
    """Write boxes on a published base as one unreviewed candidate run.

    ``frame_indices`` are stored-frame rows of the base and ``boxes`` are
    ``[cx, cy, w, h]`` normalised to the camera's full frame. The run is
    selector-ineligible and carries no review. A failed write leaves no
    partial run behind.
    """

    rows = int(boxes.shape[0])
    frame_height, frame_width = source_frame_shape_hw
    family_is_new = REFINED_FAMILY not in root
    parent = require_runs_parent(root, REFINED_FAMILY)
    group = parent.create_group(run_name)
    try:
        mark_run_started(group, run_name=run_name, stage="refined_detect")
        group.attrs.update(
            {
                # A candidate on a selector-ineligible base: never `latest`.
                "stage_selector_eligible": False,
                source_attr: source_record,
                "refined_family_path": REFINED_FAMILY,
                "refinement_timestamp": datetime.now(timezone.utc).isoformat(),
                "operations": [operation],
                "parameters": parameters,
                "coverage_frames_total": int(frame_count),
            }
        )
        write_curated_refined_detect_surfaces(
            root,
            zarr_path=zarr_path,
            refined_run_name=run_name,
            instance_frame_indices=frame_indices,
            instance_bbox_norm_coords=boxes,
            instance_source_kind_labels=["raw_detect"] * rows,
            instance_reason_labels=[reason] * rows,
            # No bound detect run: -1 makes the writer mint a stable key per box.
            instance_source_detect_row_index=np.full(rows, -1, dtype=np.int32),
            instance_manual_edit_flags=np.zeros(rows, dtype=bool),
            instance_confidence_scores=confidence_scores,
            instance_class_ids=class_ids,
            command=" ".join(sys.argv),
            source_context=source_context,
        )
        instances = group["instances"]
        if "instance_key" not in instances or int(instances["frame_indices"].shape[0]) != rows:
            raise ValueError("the refined run was not written with one keyed row per box")
        # The boxes are normalised to the camera frame. Refuse a run whose
        # recorded reference is anything else.
        if (
            instances.attrs.get("bbox_norm_reference_space") != "source_image"
            or int(instances.attrs.get("bbox_norm_reference_width", -1)) != int(frame_width)
            or int(instances.attrs.get("bbox_norm_reference_height", -1)) != int(frame_height)
        ):
            raise ValueError(
                "the refined run did not record the camera frame as its box "
                "reference; the archive's size attributes disagree with its frames"
            )
        mark_run_complete(
            group,
            parent_group=parent,
            run_name=run_name,
            run_provenance=build_writer_run_provenance(
                command=tool_name,
                params=parameters,
                input_artifacts=list(input_artifacts),
            ),
        )
    except Exception:
        # A failed write leaves no partial run behind.
        del parent[run_name]
        if family_is_new:
            del root[REFINED_FAMILY]
        raise


def import_refined_detect_boxes(
    zarr_path: Path,
    box_table_path: Path,
    *,
    run_name: str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    zarr_path = Path(zarr_path)
    table = read_box_table(box_table_path)
    root = open_zarr_group_direct(zarr_path, mode="a" if apply else "r")
    plan = plan_import(root, table)
    frame_indices = plan.pop("_frame_indices")
    boxes = plan.pop("_boxes")
    class_ids = plan.pop("_class_ids")
    run_name = run_name or (
        f"{RUN_PREFIX}{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    report = {
        "zarr_path": str(zarr_path),
        "refined_run": run_name,
        "box_table": table["path"],
        "box_table_sha256": table["sha256"],
        **plan,
    }
    existing = root.get(REFINED_FAMILY)
    if existing is not None and run_name in existing:
        raise ValueError(f"{REFINED_FAMILY}/{run_name} already exists")
    if not apply:
        return {**report, "status": "would_write"}

    parameters = {
        "method": IMPORT_OPERATION,
        "source_box_table_sha256": table["sha256"],
        "boxes_changed": False,
    }
    rows = int(boxes.shape[0])
    write_unreviewed_candidate_run(
        root,
        zarr_path=zarr_path,
        run_name=run_name,
        frame_count=plan["frames"],
        source_frame_shape_hw=plan["source_frame_shape_hw"],
        frame_indices=frame_indices,
        boxes=boxes,
        class_ids=class_ids,
        # A table carries no confidence.
        confidence_scores=np.ones(rows, dtype=np.float32),
        reason=IMPORT_REASON,
        operation=IMPORT_OPERATION,
        parameters=parameters,
        source_attr=SOURCE_BOX_TABLE_ATTR,
        source_record=_source_box_table_record(table, boxes=rows),
        source_context={
            "selection_policy": "box_table_import_all_boxes",
            "source_box_table_sha256": table["sha256"],
        },
        tool_name=TOOL_NAME,
        input_artifacts=[
            {"role": "box_table", "path": table["path"], "sha256": table["sha256"]}
        ],
    )
    return {**report, "status": "written"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path, help="published sampled training base")
    parser.add_argument("box_table", type=Path, help=f"{BOX_TABLE_SCHEMA_ID} JSON document")
    parser.add_argument("--run-name", default=None, help="name of the refined run to create")
    parser.add_argument("--apply", action="store_true", help="write the run; without it nothing changes")
    args = parser.parse_args(argv)
    result = import_refined_detect_boxes(
        args.zarr_path, args.box_table, run_name=args.run_name, apply=args.apply
    )
    json.dump({"tool": TOOL_NAME, **result}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
