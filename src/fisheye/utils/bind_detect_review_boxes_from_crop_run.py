#!/usr/bin/env python3
"""Bind an already accepted box run's boxes to its approval, on the proof of a crop run.

``accept_detect_review`` records, with every approval, which boxes it is an
approval of (``fisheye.shared.detect_review_box_binding``). A run accepted
before that has no such record, and its approval alone does not say whether a
box was changed afterwards. This command adds the record to ONE named run of
ONE training store, and only when the store itself proves the boxes: a crop
run that was cut from this review holds its own copy of every box.

The proof, all of it required:

- the run is a training candidate, approved for training, with its
  acceptance receipt;
- a crop run of the store is marked complete, names this refined run and the
  receipt's frame-decision digest as its source, and binds to the store's
  review as the crop gate requires
  (``bind_training_dataset_composition``: the crop run's own binding is
  intact, and the store's composition record, written when the crops were
  published, still equals what the store gives: the same review status
  digest and the same digest of the run's stored box array);
- every row of the run has exactly one crop row with the same
  ``instance_key``, and that crop row's frame and ``bbox_norm_coords`` equal
  the run's, bit for bit as float32. Float32 is what the crop step wrote
  (it stores the run's boxes cast to float32) and what the binding digests.
  The crop run's ``bbox_img_xyxy`` is not compared: the crop step derives it
  from its ``bbox_norm_coords`` and its own binding already requires that
  projection to be exact.

Then the binding is written on the run, marked ``bound_by:
crop_run_evidence`` and citing the crop run, its binding digest, the row
count and when the crops were completed. Nothing else is written: not the
review status, not the receipt, not a selector, not the crop run.

What this proves is that the boxes are the ones the crops were cut from, for
the review that is on the run now. It cannot show that no box was changed
between the approval and the crop step.

If no crop run proves the boxes, or one row differs, the command refuses and
the run must be accepted again with ``accept_detect_review``, which records
the binding itself.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from fisheye.shared.detect_review_basis import written_boxes_record
from fisheye.shared.detect_review_box_binding import (
    BOUND_BY_CROP_RUN_EVIDENCE,
    BOX_BINDING_ATTR,
    BoxBindingError,
    build_box_binding,
    check_box_binding,
    read_box_binding,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.training_crop_materialization import (
    TrainingCropMaterializationError,
)
from fisheye.shared.zarr.training_dataset_composition import (
    SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE,
    bind_training_dataset_composition,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import is_run_complete_in_parent

REFINED_FAMILY = "refined_detect_runs"
CROP_FAMILY = "crop_runs"
ROWS_COMPARED_AS = (
    "each row's frame and the crop run's bbox_norm_coords (float32), matched through "
    "instance_key, bit for bit against the run's bbox_norm_coords as float32"
)
ACCEPT_AGAIN = "The run must be accepted again with accept_detect_review."


class BindRefused(ValueError):
    """The store does not prove the run's boxes."""


class _CropRunRefused(ValueError):
    """One crop run is not proof; another may be."""


def _same_bits(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Per row, whether two float32 arrays hold the same bits."""

    return (
        np.ascontiguousarray(left, dtype="<f4").view("<u4")
        == np.ascontiguousarray(right, dtype="<f4").view("<u4")
    ).all(axis=1)


def _crop_run_evidence(
    root: Any,
    store: Path,
    *,
    refined_name: str,
    refined_run: Any,
    status: Mapping[str, Any],
    crop_name: str,
) -> dict[str, Any]:
    """What one crop run proves about the run's boxes, or why it proves nothing."""

    parent = root[CROP_FAMILY]
    crop = parent[crop_name]
    if not is_run_complete_in_parent(parent, crop, legacy_default=False):
        raise _CropRunRefused("it is not marked complete")
    receipt = status["selector_ineligible_candidate_receipt"]
    source_run = crop.attrs.get("source_refined_detect_run")
    if source_run != refined_name:
        raise _CropRunRefused(f"it was cut from refined run {source_run!r}, not from this run")
    decision_digest = receipt.get("frame_decision_digest")
    if (
        crop.attrs.get("source_frame_decision_path")
        != f"detect_frame_decision_runs/{refined_name}"
        or crop.attrs.get("source_frame_decision_digest") != decision_digest
    ):
        raise _CropRunRefused(
            "it was cut under other frame decisions (digest "
            f"{crop.attrs.get('source_frame_decision_digest')!r}; the run's acceptance "
            f"records {decision_digest!r})"
        )
    missing = [
        array
        for array in ("instance_key", "bbox_norm_coords", "source_frame_indices")
        if array not in crop
    ]
    if missing or "raw_video/original_frame_indices" not in root:
        raise _CropRunRefused(
            f"it holds no copy of the boxes to compare (missing {missing or 'the store frame axis'})"
        )
    instances = refined_run["instances"]
    run_keys = np.asarray(instances["instance_key"][:], dtype=np.uint64)
    run_frames = np.asarray(instances["frame_indices"][:], dtype=np.int64)
    run_boxes_stored = np.asarray(instances["bbox_norm_coords"][:])
    run_boxes = np.ascontiguousarray(run_boxes_stored, dtype="<f4")
    crop_keys = np.asarray(crop["instance_key"][:], dtype=np.uint64)
    crop_boxes = np.asarray(crop["bbox_norm_coords"][:])
    if crop_boxes.dtype != np.dtype(np.float32):
        raise _CropRunRefused(f"its bbox_norm_coords are {crop_boxes.dtype}, not float32")
    # The crop row's frame on the store's frame axis, as the crop gate maps it.
    local_by_source = {
        int(source): local
        for local, source in enumerate(
            np.asarray(root["raw_video/original_frame_indices"][:], dtype=np.int64).tolist()
        )
    }
    crop_frames = np.asarray(
        [local_by_source.get(int(value), -1) for value in crop["source_frame_indices"][:]],
        dtype=np.int64,
    )
    crop_row = {int(key): row for row, key in enumerate(crop_keys.tolist())}
    without_crop = [int(key) for key in run_keys.tolist() if int(key) not in crop_row]
    if without_crop or crop_keys.shape[0] != run_keys.shape[0] or len(crop_row) != crop_keys.shape[0]:
        raise _CropRunRefused(
            f"it does not hold exactly one crop row per box ({run_keys.shape[0]} boxes, "
            f"{crop_keys.shape[0]} crop rows, {len(without_crop)} boxes without a crop row)"
        )
    order = np.asarray([crop_row[int(key)] for key in run_keys.tolist()], dtype=np.int64)
    same = _same_bits(crop_boxes[order], run_boxes) & (crop_frames[order] == run_frames)
    differing = np.flatnonzero(~same)
    if differing.size:
        raise _CropRunRefused(
            f"{differing.size} of {run_keys.shape[0]} rows differ between the run's boxes "
            f"and the crop run's copy, starting with rows {differing[:5].tolist()}"
        )
    boxes = written_boxes_record(run_frames, run_boxes)
    if written_boxes_record(crop_frames[order], crop_boxes[order]) != boxes:
        raise _CropRunRefused("its copy of the boxes does not digest to the run's boxes")
    # The crop gate's own check of the crop run against the store's review.
    detect_run = refined_run.attrs.get("source_detect_run")
    try:
        bound = bind_training_dataset_composition(
            store,
            crop_run_id=crop_name,
            detect_run_id=str(detect_run) if detect_run else None,
            refined_run_id=refined_name,
        )
    except (ValueError, KeyError, OSError, TrainingCropMaterializationError) as exc:
        raise _CropRunRefused(f"it does not bind to the store's review: {exc}") from exc
    detection = bound.binding["payload"]["review_surfaces"]["detection"]
    if detection["review_status_digest"] != canonical_json_sha256(dict(status)):
        raise _CropRunRefused("it was cut from another review of the run")

    binding_digest = bound.crop.binding["payload_digest"]
    return {
        "evidence": {
            "crop_run": crop_name,
            "crop_binding_digest": str(binding_digest),
            "composition_digest": str(bound.binding["payload_digest"]),
            "row_count": int(run_keys.shape[0]),
            "crops_completed_at_utc": crop.attrs.get("palette_run_completed_at_utc"),
            "source_frame_decision_digest": str(decision_digest),
            "refined_bbox_source_dtype": detection["refined_bbox_source_dtype"],
            "refined_bbox_source_digest": detection["refined_bbox_source_digest"],
            "rows_compared_as": ROWS_COMPARED_AS,
        },
        "boxes": boxes,
        "rows_compared": int(run_keys.shape[0]),
        "rows_differing": 0,
        "run_boxes_stored_dtype": str(run_boxes_stored.dtype),
        # Whether the float32 comparison is also exact for the stored values.
        "run_boxes_are_float32_values": bool(
            np.array_equal(run_boxes_stored, run_boxes.astype(run_boxes_stored.dtype))
        ),
        "frame_indices": run_frames,
        "bbox_norm_coords": run_boxes_stored,
    }


def bind_detect_review_boxes_from_crop_run(
    zarr_path: str | Path,
    *,
    refined_run: str,
    crop_run: Optional[str] = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Add the box binding to one accepted run when a crop run proves its boxes.

    Returns a report; ``status`` is ``would_bind``, ``bound`` or
    ``already_bound``. Raises ``BindRefused`` otherwise. ``crop_run`` names
    the crop run to take as proof; without it every crop run of the store is
    tried in name order and the first that proves the boxes is cited.
    """

    store = Path(zarr_path).expanduser().resolve()
    root = open_zarr_group_direct(store, mode="r")
    name = str(refined_run).strip()
    label = f"{REFINED_FAMILY}/{name}"
    parent = root.get(REFINED_FAMILY)
    if not name or "/" in name or parent is None or name not in parent:
        raise BindRefused(f"{store}: {label} is not in the store.")
    run = parent[name]
    status = run.attrs.get("detect_review_status")
    instances = run.get("instances")
    if (
        not isinstance(status, Mapping)
        or str(status.get("state") or "").strip().lower() != "approved"
        or str(status.get("intended_use") or "").strip().lower() != "training"
        or str(status.get("authority_scope") or "") != SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE
        or not isinstance(status.get("selector_ineligible_candidate_receipt"), Mapping)
    ):
        raise BindRefused(
            f"{store}: {label} is not a training candidate approved for training with "
            "its acceptance receipt; there is no approval to bind boxes to."
        )
    if instances is None or any(
        array not in instances for array in ("instance_key", "frame_indices", "bbox_norm_coords")
    ):
        raise BindRefused(f"{store}: {label} does not hold the refined instances surface.")
    report: dict[str, Any] = {"zarr_path": str(store), "refined_run": name}
    try:
        existing = read_box_binding(run)
        if existing is not None:
            bound_by = check_box_binding(
                existing,
                run_name=name,
                status=status,
                frame_indices=np.asarray(instances["frame_indices"][:]),
                bbox_norm_coords=np.asarray(instances["bbox_norm_coords"][:]),
            )
            return {**report, "status": "already_bound", "bound_by": bound_by,
                    "binding": dict(existing)}
    except BoxBindingError as exc:
        raise BindRefused(
            f"{store}: the run already carries a box binding that does not hold: {exc}"
        ) from exc

    crop_parent = root.get(CROP_FAMILY)
    if crop_run is not None:
        if crop_parent is None or str(crop_run) not in crop_parent:
            raise BindRefused(f"{store}: {CROP_FAMILY}/{crop_run} is not in the store. {ACCEPT_AGAIN}")
        candidates = [str(crop_run)]
    else:
        candidates = sorted(str(key) for key in crop_parent.group_keys()) if crop_parent is not None else []
    refusals: dict[str, str] = {}
    proof: Optional[dict[str, Any]] = None
    for crop_name in candidates:
        try:
            proof = _crop_run_evidence(
                root, store, refined_name=name, refined_run=run, status=status,
                crop_name=crop_name,
            )
            break
        except _CropRunRefused as exc:
            refusals[crop_name] = str(exc)
    if proof is None:
        tried = (
            "; ".join(f"{CROP_FAMILY}/{crop}: {reason}" for crop, reason in refusals.items())
            or "the store holds no crop run"
        )
        raise BindRefused(
            f"{store}: no crop run proves the boxes of {label} ({tried}). {ACCEPT_AGAIN}"
        )
    binding = build_box_binding(
        run_name=name,
        status=status,
        frame_indices=proof.pop("frame_indices"),
        bbox_norm_coords=proof.pop("bbox_norm_coords"),
        bound_by=BOUND_BY_CROP_RUN_EVIDENCE,
        evidence=proof.pop("evidence"),
    )
    report.update(
        {
            "crop_run": binding["evidence"]["crop_run"],
            "crop_runs_refused": refusals,
            **proof,
            "rows_compared_as": ROWS_COMPARED_AS,
            "binding": binding,
        }
    )
    if not apply:
        return {**report, "status": "would_bind"}
    writable = open_zarr_group_direct(store, mode="r+")
    writable[REFINED_FAMILY][name].attrs[BOX_BINDING_ATTR] = binding
    # Read back: the binding holds, and the crop run still binds to the review.
    written = open_zarr_group_direct(store, mode="r")[REFINED_FAMILY][name]
    check_box_binding(
        read_box_binding(written) or {},
        run_name=name,
        status=written.attrs["detect_review_status"],
        frame_indices=np.asarray(written["instances"]["frame_indices"][:]),
        bbox_norm_coords=np.asarray(written["instances"]["bbox_norm_coords"][:]),
    )
    detect_run = written.attrs.get("source_detect_run")
    bind_training_dataset_composition(
        store,
        crop_run_id=binding["evidence"]["crop_run"],
        detect_run_id=str(detect_run) if detect_run else None,
        refined_run_id=name,
    )
    return {**report, "status": "bound"}


def _emit(report: Mapping[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(f"zarr_path: {report['zarr_path']}")
    print(f"refined_run: {report['refined_run']}")
    print(f"status: {report['status']}")
    binding = report["binding"]
    if report["status"] == "already_bound":
        print(f"bound_by: {report['bound_by']} at {binding.get('bound_at_utc')}")
        return
    evidence = binding["evidence"]
    print(f"crop_run: {evidence['crop_run']} (completed {evidence['crops_completed_at_utc']})")
    print(f"crop_binding_digest: {evidence['crop_binding_digest']}")
    print(f"rows compared: {report['rows_compared']}; rows differing: {report['rows_differing']}")
    print(f"compared as: {report['rows_compared_as']}")
    print(
        f"run boxes stored as {report['run_boxes_stored_dtype']}; every stored value is a "
        f"float32 value: {report['run_boxes_are_float32_values']}"
    )
    print(f"boxes digest: {json.dumps(binding['boxes'], sort_keys=True)}")
    print(f"review_status_sha256: {binding['review_status_sha256']}")
    for crop, reason in report.get("crop_runs_refused", {}).items():
        print(f"not proof: {CROP_FAMILY}/{crop}: {reason}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path, help="The training store.")
    parser.add_argument("--refined-run", required=True, help="The accepted refined detect run to bind.")
    parser.add_argument(
        "--crop-run",
        help=(
            "The crop run to take as proof. Default: every crop run of the store is "
            "tried in name order and the first that proves the boxes is cited."
        ),
    )
    parser.add_argument("--apply", action="store_true", help="Write the binding (default: dry run).")
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    args = parser.parse_args(argv)
    try:
        report = bind_detect_review_boxes_from_crop_run(
            args.zarr_path, refined_run=args.refined_run, crop_run=args.crop_run,
            apply=bool(args.apply),
        )
    except (BindRefused, BoxBindingError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Refused: {exc}", file=sys.stderr)
        return 1
    _emit(report, as_json=bool(args.json))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
