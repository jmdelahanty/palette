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
- the run was accepted before bindings existed. A run whose review status
  says its approval was made with a binding (``box_binding_schema_version``)
  and which carries none had its binding removed; it is refused and must be
  reviewed and accepted again;
- the store records no save of the run's boxes after the approval (next
  section);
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

Saves after the approval
------------------------

The crop gate takes a run that has no binding, so crops can be cut from a
run whose box was moved after it was approved, and such a crop run holds the
moved box. The crop run is therefore proof only when the store shows no save
of the run after the approval. Two things in the store record a save:

- ``curation_updated_at_utc`` on the run: the time of the last write through
  the curated-surface writer. One function sets it,
  ``fisheye.shared.refined_detect_curation._refresh_curated_refined_detect_metadata``,
  at the end of every ``write_curated_refined_detect_surfaces``
  (``write_curated_refined_detect_root`` and
  ``update_curated_refined_detect_rows`` end in it). That writer is the save
  of the box review web app
  (``fisheye.tune.detect_review_backend.apply_detection_collection`` and
  ``apply_manual_edit``), of the video box review
  (``fisheye.tune.video_detect_review_backend``) and of the desktop review
  (``fisheye.tune.detect_review``), and the write of the tools that make a
  run through it (``refine_detect``, the ``seed_refined_detect_from_*``
  tools, ``import_refined_detect_boxes``, ``migrate_refined_detect_sparse``,
  ``migrate_legacy_detect_labels`` and the merged detection export).
- ``instances/manual_edit_flags``: one flag per row. Those review saves set
  it on a row they add or change; nothing clears it, and it holds no time.
  Other code writes the array whole, without the curated writer and without
  the time: ``fisheye.tune.detect_training_promotion_backend`` (every new
  row flagged) and the clipped-collection writers
  (``fisheye.shared.zarr.refined_detection_transition``,
  ``refined_detection_delta``, ``clipped_refined_detection_finalization``
  and ``fisheye.utils.publish_clipped_refined_detect_snapshot``).

The time can be missing although the run was written by the curated writer:
an attribute written afterwards through a store handle opened before that
write replaces the run's attributes with the older set. ``refine_detect``
does this to its own run, so a run seeded for review has no
``curation_updated_at_utc`` until someone saves a box. The flags are an
array and are not lost that way.

The rule, from those two:

- the approval's ``timestamp_utc`` must be a time with a UTC offset;
- a recorded last save must be such a time too, and not later than the
  approval. A save after the approval is refused even if it changed nothing,
  because the time does not say what the save changed;
- with no recorded last save, no row may be flagged as edited, and the flags
  must be there, one per row. Flagged rows without a save time are edits of
  unknown date, and are refused.

The two times come from the clocks of the machines that wrote them.

What this cannot see
--------------------

The check reads what the store records about saves. A box changed by writing
the array directly (anything but the writers above) leaves no save time and
no flag. If the crops were cut after such a change, the crop run holds the
changed box, every comparison here passes and the binding is written. So the
binding proves that the boxes are the ones the crops were cut from, for the
review that is on the run now, and that the store records no save after the
approval. It does not prove that the boxes are the ones that were approved:
the crop run shows the boxes at crop time, not at approval time. The report
says so and prints the three times: the approval, the run's last save, the
crop run's completion.

If no crop run proves the boxes, one row differs, or the run was saved after
its approval, the command refuses and the run must be reviewed and accepted
again with ``accept_detect_review``, which records the binding itself. A new
approval is a new review status: crop runs cut from the present one do not
bind to it and are cut again.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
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
    read_box_binding_for_status,
)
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
ACCEPT_AGAIN = (
    "The run must be accepted again with accept_detect_review; crop runs cut from the "
    "present approval do not bind to a new one and are cut again."
)
APPROVAL_TIME_KEY = "timestamp_utc"
RUN_LAST_SAVE_ATTR = "curation_updated_at_utc"
EDIT_FLAGS_ARRAY = "manual_edit_flags"
NO_SAVE_AFTER_APPROVAL = "the run's last recorded save is not later than its approval"
NO_SAVE_RECORDED = "the run records no save and no row is marked as edited by hand"
WHAT_THIS_SHOWS = (
    "The boxes are the ones the crop run was cut from, for the review on the run now, "
    "and the store records no save of the run after its approval. This does not show "
    "that they are the boxes that were approved: a box changed by writing the array "
    "directly leaves no save time and no edit mark, and crops cut after such a change "
    "hold the changed box. The crop run shows the boxes at crop time, not at approval time."
)


class BindRefused(ValueError):
    """The store does not prove the run's boxes.

    ``facts`` holds what was read about the run's approval and saves before
    the refusal (empty when the run was refused before they were read).
    """

    facts: dict[str, Any] = {}


class _CropRunRefused(ValueError):
    """One crop run is not proof; another may be."""


def _utc_time(value: Any) -> Optional[datetime]:
    """An ISO 8601 time with a UTC offset, as the writers of both times store it."""

    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _save_record(run: Any, status: Mapping[str, Any], instances: Any) -> dict[str, Any]:
    """What the store records about when the run was approved and last saved."""

    rows = int(instances["frame_indices"].shape[0])
    marked: Optional[int] = None
    if EDIT_FLAGS_ARRAY in instances:
        flags = np.asarray(instances[EDIT_FLAGS_ARRAY][:])
        if flags.shape == (rows,) and flags.dtype == np.dtype(bool):
            marked = int(np.count_nonzero(flags))
    return {
        "approved_at_utc": status.get(APPROVAL_TIME_KEY),
        "run_last_saved_at_utc": run.attrs.get(RUN_LAST_SAVE_ATTR),
        EDIT_FLAGS_ARRAY: {"rows": rows, "rows_marked_edited": marked},
    }


def _marked(record: Mapping[str, Any]) -> str:
    flags = record[EDIT_FLAGS_ARRAY]
    if flags["rows_marked_edited"] is None:
        return f"the run holds no instances/{EDIT_FLAGS_ARRAY} of one boolean per row"
    return (
        f"{flags['rows_marked_edited']} of {flags['rows']} rows are marked as edited by "
        f"hand (instances/{EDIT_FLAGS_ARRAY})"
    )


def _require_no_save_after_approval(label: str, record: Mapping[str, Any]) -> str:
    """Refuse a run the store shows, or may show, was saved after its approval.

    Returns which of the two passing cases applies (module docstring, "Saves
    after the approval").
    """

    approved_raw, saved_raw = record["approved_at_utc"], record["run_last_saved_at_utc"]
    approved, saved = _utc_time(approved_raw), _utc_time(saved_raw)
    review_again = (
        "Review the run and accept it again with accept_detect_review, which records "
        "the boxes; crop runs cut from the present approval do not bind to a new one "
        "and are cut again."
    )
    if approved is None:
        raise BindRefused(
            f"{label}: the time of its approval (detect_review_status.{APPROVAL_TIME_KEY}) "
            f"is {approved_raw!r}, not a time with a UTC offset, so nothing shows whether "
            f"the run was saved after it was approved (last save, {RUN_LAST_SAVE_ATTR}: "
            f"{saved_raw!r}; {_marked(record)}). {review_again}"
        )
    if saved_raw is not None:
        if saved is None:
            raise BindRefused(
                f"{label}: the time of its last save ({RUN_LAST_SAVE_ATTR}) is "
                f"{saved_raw!r}, not a time with a UTC offset, so nothing shows whether "
                f"that save came before the approval ({approved_raw}); {_marked(record)}. "
                f"{review_again}"
            )
        if saved > approved:
            raise BindRefused(
                f"{label} was saved after it was approved: its last recorded save "
                f"({RUN_LAST_SAVE_ATTR}) is {saved_raw} and its approval "
                f"(detect_review_status.{APPROVAL_TIME_KEY}) is {approved_raw}; "
                f"{_marked(record)}. A crop run cut after that save holds the saved "
                "boxes, so it is no proof of the boxes that were approved. "
                f"{review_again}"
            )
        return NO_SAVE_AFTER_APPROVAL
    if record[EDIT_FLAGS_ARRAY]["rows_marked_edited"] != 0:
        raise BindRefused(
            f"{label}: {_marked(record)} and the run records no time of its last save "
            f"({RUN_LAST_SAVE_ATTR}), so nothing shows that it was not edited after its "
            f"approval ({approved_raw}). {review_again}"
        )
    return NO_SAVE_RECORDED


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
    # ``bound`` is built from the store as it is now and equals the record
    # written when the crops were published, so its review status digest is
    # the digest of ``status``: a crop run cut from another review of the run
    # was refused just above ("does not bind to the store's review").
    detection = bound.binding["payload"]["review_surfaces"]["detection"]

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

    Every report, and every refusal made after they were read
    (``BindRefused.facts``), holds the approval time, the run's last recorded
    save and the count of rows marked as edited by hand.
    """

    facts: dict[str, Any] = {}
    try:
        return _bind(zarr_path, refined_run=refined_run, crop_run=crop_run, apply=apply, facts=facts)
    except BindRefused as exc:
        exc.facts = dict(facts)
        raise


def _bind(
    zarr_path: str | Path,
    *,
    refined_run: str,
    crop_run: Optional[str],
    apply: bool,
    facts: dict[str, Any],
) -> dict[str, Any]:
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
    saves = _save_record(run, status, instances)
    facts.update(saves)
    report: dict[str, Any] = {"zarr_path": str(store), "refined_run": name, **saves}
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
    try:
        # A run whose status says its approval was made with a binding, and
        # which carries none, was not accepted before bindings existed.
        read_box_binding_for_status(run, status, run_name=name)
    except BoxBindingError as exc:
        raise BindRefused(
            f"{store}: {exc} This command binds only runs accepted before bindings existed."
        ) from exc
    report["save_check"] = _require_no_save_after_approval(f"{store}: {label}", saves)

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
            "crops_completed_at_utc": binding["evidence"]["crops_completed_at_utc"],
            "what_this_shows": WHAT_THIS_SHOWS,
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


def _save_lines(facts: Mapping[str, Any]) -> list[str]:
    """The approval time, the last save and the edit marks, as the report prints them."""

    flags = facts[EDIT_FLAGS_ARRAY]
    return [
        f"approved at: {facts['approved_at_utc']}",
        f"run last saved at: {facts['run_last_saved_at_utc'] or 'no save recorded'}",
        f"rows marked as edited by hand: {flags['rows_marked_edited']} of {flags['rows']}"
        if flags["rows_marked_edited"] is not None
        else f"rows marked as edited by hand: no {EDIT_FLAGS_ARRAY} array of one boolean per row",
    ]


def _emit(report: Mapping[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(f"zarr_path: {report['zarr_path']}")
    print(f"refined_run: {report['refined_run']}")
    print(f"status: {report['status']}")
    for line in _save_lines(report):
        print(line)
    binding = report["binding"]
    if report["status"] == "already_bound":
        print(f"bound_by: {report['bound_by']} at {binding.get('bound_at_utc')}")
        return
    evidence = binding["evidence"]
    print(f"crops completed at: {report['crops_completed_at_utc']}")
    print(f"save check: {report['save_check']}")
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
    print(f"what this shows: {report['what_this_shows']}")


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
        facts = dict(getattr(exc, "facts", {}))
        if args.json:
            print(json.dumps({"error": str(exc), **facts}, indent=2))
        else:
            print(f"Refused: {exc}", file=sys.stderr)
            for line in _save_lines(facts) if facts else []:
                print(line, file=sys.stderr)
        return 1
    _emit(report, as_json=bool(args.json))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
