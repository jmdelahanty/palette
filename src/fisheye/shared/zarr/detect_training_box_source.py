"""Which reviewed box run a detection training set takes its boxes from.

``prepare_detect_training`` normally takes a store's boxes from the refined
run its parent group selects (``authoritative_run``, else a complete
``latest``). A training store also holds box runs that are approved for
training and deliberately never selected: reviewed training candidates,
accepted with ``accept_detect_review --selector-ineligible-candidate``, for
example the two runs of a recovered January store (the reviewed boxes, and
the same boxes moved onto the swim bladder). ``prepare_detect_training
--refined-run NAME`` names such a run. This module is the one place that
decides whether a named run may be used, and what the manifest and the merged
set record about it.

Only a reviewed training candidate can be named. A run the selectors may
choose (``stage_selector_eligible`` true, missing or not a boolean) is refused
by name: it goes through the default route, which reads the selectors.

A named run is admitted only if

- it exists in the store, is marked complete and holds the refined
  ``instances`` surface;
- its ``stage_selector_eligible`` is exactly ``false`` and the store is a
  training-purpose store;
- its review status is ``approved`` with intended use ``training`` and
  authority scope ``selector_ineligible_training_candidate``;
- its acceptance receipt equals what the store gives today: the bound
  frame-decision run exists and digests to the recorded value, every frame is
  decided, the run and the store are still selector-ineligible and no
  selector names the run. On a store with camera frames this is
  ``validate_training_detection_review_base``, the crop gate's validator. A
  recovered frame base has no camera frames and no detector run, so that
  validator refuses it; there the same receipt check
  (``validate_selector_ineligible_candidate_receipt``) and the same box-table
  checks (``read_reviewed_box_table``) are applied, except the rule that a
  whole box lies on the frame, which the reviewed boxes of a recovered store
  do not all meet;
- its boxes are the boxes bound to that approval (next section).

What "approved" covers
----------------------

The acceptance receipt binds the frame decisions and the row and frame
counts. It does not hold the box coordinates. What ties the coordinates to
the approval is one of three things, ``_boxes_bound_to_approval`` is the one
place that checks them, and the record's ``boxes_bound_to_approval`` says
which:

- A run accepted on a review basis (``recovered_historical_review``,
  ``derived_from_reviewed_keypoints``, ``derived_from_reviewed_masks``):
  acceptance compared the boxes with
  what the run's tool wrote and recorded their digest in the status
  (``review_basis_evidence.boxes_at_acceptance``). Admission makes the
  comparison again and requires the recorded digest to equal the boxes now
  (``fisheye.shared.detect_review_basis.recheck_accepted_review_basis``,
  the one function that checks an accepted basis again; the crop gate's
  validator calls it too). ``compared_with_boxes_at_acceptance``.
- A run that carries a box binding made at acceptance
  (``fisheye.shared.detect_review_box_binding``, written by
  ``accept_detect_review`` beside the status): the binding must be of the
  review status on the run now, and its digest must equal the boxes now.
  ``compared_with_boxes_at_acceptance``.
- A run accepted before bindings existed, whose binding was added by
  ``bind_detect_review_boxes_from_crop_run`` on the proof of a crop run cut
  from that review: checked the same way.
  ``compared_with_boxes_bound_from_crop_run_evidence``. This shows the boxes
  are the ones the crops were cut from; it cannot show that no box changed
  between the approval and the crop step.

A run accepted after a review session with no binding is refused: its
approval does not say which boxes it is of. The refusal says what to do,
from what the store holds. If crop runs were cut from the run and the
store's record of its crops is of the review status on the run now, the
binding is added from one of them
(``bind_detect_review_boxes_from_crop_run``), which changes neither the
approval nor the crops; accepting the run again would write a new review
status, and the crop runs cut from the present one would no longer bind to
it. If the store holds no crop run cut from the run, or its record of its
crops is of another box run or another review status (the backfill then
refuses), the run is accepted again. The advice does not say why a run has
no binding: a run whose binding and status field were both removed by hand
reads as one accepted before bindings existed, with a status its crops were
not cut from.

A run whose review status says its approval was made with a binding
(``box_binding_schema_version``, written by ``accept_detect_review`` since
bindings exist) and which carries none is refused whatever its basis: the
binding was removed (``read_box_binding_for_status``).

The digest covers the instance frame indices and box coordinates only; a
frame reviewed as negative is covered by the receipt's frame-decision
digest. No binding is signed: a box changed together with a recomputed
binding is not detected.

Decision: maintainer, 2026-12-24 ("record a fingerprint of the boxes at
approval, backfill existing sets only where the crop version proves the
boxes, and put a set back to 'needs review' when a box is edited." "I
agree").

The result is a record: the run, the review it was admitted on, the digests
of its review status and acceptance receipt, its frame decisions, a digest of
its boxes, whether the approval is bound to those boxes and, for a run a tool
placed by rule, that rule. ``prepare_detect_training`` writes the record into
the manifest (``datasets[].box_source``). The merged export admits the run
again, refuses unless the result equals the manifest's record, and copies the
records into ``training_export.box_sources`` in source order.

Design: ``docs/design/2026-12-22-recovered-store-frame-base/README.md``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.detect_review_basis import (
    REVIEW_BASIS_KEY,
    SOURCE_KEYPOINT_ANCHOR_ATTR,
    SOURCE_MASK_ANCHOR_ATTR,
    SOURCE_RECOVERED_BOXES_ATTR,
    recheck_accepted_review_basis,
    written_boxes_record,
)
from fisheye.shared.detect_review_box_binding import (
    BOUND_BY_ACCEPTANCE,
    check_box_binding,
    read_box_binding_for_status,
)
from fisheye.shared.refined_detect_curation import has_curated_refined_detect_surface
from fisheye.shared.zarr.detection_frame_supervision import (
    build_detection_frame_supervision_plan,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_bytes, canonical_json_sha256
from fisheye.shared.zarr.training_base_frames import (
    RECOVERED_BASE_PUBLICATION_ATTR,
    read_training_base_frames,
)
from fisheye.shared.zarr.training_dataset_composition import (
    SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE,
    TRAINING_DATASET_COMPOSITION_ATTRIBUTE,
    read_reviewed_box_table,
    validate_selector_ineligible_candidate_receipt,
    validate_training_detection_review_base,
)
from fisheye.shared.zarr_run_completion import is_run_complete_in_parent

# Manifest: one record per dataset, and what was asked for the whole set.
BOX_SOURCE_KEY = "box_source"
BOX_SOURCE_SELECTION_KEY = "box_source_selection"
# Merged set: ``training_export.box_sources``.
BOX_SOURCES_KEY = "box_sources"
BOX_SOURCE_SCHEMA_ID = "palette.detect_training_box_source"
BOX_SOURCE_SCHEMA_VERSION = 1
BOX_SOURCES_SCHEMA_ID = "palette.detect_training_box_sources"
BOX_SOURCES_SCHEMA_VERSION = 1
SELECTION_NAMED_REFINED_RUN = "named_refined_run"

# ``boxes_bound_to_approval`` of a record (module docstring, "What approved covers").
BOXES_COMPARED_WITH_ACCEPTANCE = "compared_with_boxes_at_acceptance"
BOXES_COMPARED_WITH_CROP_RUN_EVIDENCE = "compared_with_boxes_bound_from_crop_run_evidence"

REFINED_FAMILY = "refined_detect_runs"
_REVIEW_FIELDS = (
    "state",
    "method",
    "intended_use",
    REVIEW_BASIS_KEY,
    "reviewer",
    "timestamp_utc",
    "authority_scope",
    "notes",
)
# What a keypoint-anchor record says about how its boxes were placed.
_KEYPOINT_ANCHOR_RULE_FIELDS = (
    "schema_id",
    "schema_version",
    "anchor",
    "size_rule",
    "box_size_norm",
    "edge_rule",
    "source_refined_run",
    "row_correspondence",
    "keypoint_source_kind",
    "keypoint_source",
    "keypoints_sha256",
    "keypoints_run",
    "crop_run",
    "crop_origin_rule",
    "box_count",
    "boxes_cut_at_frame_edge",
)
# What a mask-anchor record says about how its boxes were placed: the mask run
# and component, the rule that decided which rows were reviewed, the centre
# rule, and the digest over the mask rows used with their pixel digests.
_MASK_ANCHOR_RULE_FIELDS = (
    "schema_id",
    "schema_version",
    "anchor",
    "anchor_source_kind",
    "mask_run",
    "mask_component",
    "mask_row_validity_rule",
    "centroid_rule",
    "mask_rows_sha256",
    "size_rule",
    "box_size_norm",
    "edge_rule",
    "source_refined_run",
    "row_correspondence",
    "crop_run",
    "crop_origin_array",
    "box_count",
    "boxes_cut_at_frame_edge",
)
# The records a box-placing tool leaves on its run, by the run attribute that
# holds them, with the fields that say how the boxes were placed. Each record
# names, in ``source_refined_run``, the accepted box review its boxes were
# placed from. A new anchor tool adds one entry here; nothing else changes.
_ANCHOR_RECORDS: dict[str, tuple[str, ...]] = {
    SOURCE_KEYPOINT_ANCHOR_ATTR: _KEYPOINT_ANCHOR_RULE_FIELDS,
    SOURCE_MASK_ANCHOR_ATTR: _MASK_ANCHOR_RULE_FIELDS,
}
_RECOVERED_RULE_FIELDS = (
    "schema_id",
    "schema_version",
    "boxes",
    "boxes_sha256",
    "boxes_changed",
    "box_count",
    "review_gate",
)


class NamedRefinedRunError(ValueError):
    """The named box run may not be used for training."""


class NamedRefinedRunMissingError(NamedRefinedRunError):
    """The store holds no run of that name."""


def named_run_bbox_path(run_name: str) -> str:
    return f"{REFINED_FAMILY}/{run_name}/instances/bbox_norm_coords"


def _run_component(run_name: Any) -> str:
    name = str(run_name or "").strip()
    if not name or "/" in name or name in {".", ".."}:
        raise NamedRefinedRunError(
            f"A refined run is named by one path component, not {run_name!r}."
        )
    return name


def _anchor_record(run: Any) -> tuple[str, Mapping[str, Any]] | None:
    """The anchor record the run carries, with its name, from ``_ANCHOR_RECORDS``."""

    for name in _ANCHOR_RECORDS:
        record = run.attrs.get(name)
        if isinstance(record, Mapping):
            return name, record
    return None


def _box_rule(run: Any) -> dict[str, Any] | None:
    """How a tool placed the run's boxes, from the run's own record."""

    anchor = _anchor_record(run)
    if anchor is not None:
        name, record = anchor
        return {
            "record": name,
            **{key: record[key] for key in _ANCHOR_RECORDS[name] if record.get(key) is not None},
        }
    recovered = run.attrs.get(SOURCE_RECOVERED_BOXES_ATTR)
    if isinstance(recovered, Mapping):
        rule: dict[str, Any] = {
            "record": SOURCE_RECOVERED_BOXES_ATTR,
            **{
                key: recovered[key]
                for key in _RECOVERED_RULE_FIELDS
                if recovered.get(key) is not None
            },
        }
        source = recovered.get("source_detect")
        if isinstance(source, Mapping):
            for key in ("set_id", "run_id"):
                if source.get(key) is not None:
                    rule[f"source_{key}"] = source[key]
        return rule
    return None


def _source_detect_run(root: Any, run: Any) -> str | None:
    """The detector run behind a box run on a store that has one.

    A reviewed run names it. Boxes a tool placed by rule have no detector row
    of their own; their anchor record names the accepted box review they were
    placed from, and that review names the detector run.
    """

    detect_run = run.attrs.get("source_detect_run")
    if not detect_run:
        anchor = _anchor_record(run)
        source = anchor[1].get("source_refined_run") if anchor is not None else None
        if isinstance(source, str) and source.strip("/") in root:
            detect_run = root[source.strip("/")].attrs.get("source_detect_run")
    return str(detect_run) if detect_run else None


def _candidate_frame_plan(
    root: Any, run: Any, name: str, status: Mapping[str, Any], *, archive_path: Path
) -> Any:
    """Check a training candidate's rows and acceptance; return its frame plan.

    The two kinds of store are told apart as ``accept_detect_review`` tells
    them apart when it writes the receipt.
    """

    purpose = str(root.attrs.get("zarr_purpose") or "").strip().lower()
    if purpose != "training":
        raise NamedRefinedRunError(
            f"the store's zarr_purpose is {purpose or None!r}; a named run is "
            "exported from a training-purpose store only."
        )
    if RECOVERED_BASE_PUBLICATION_ATTR in root.attrs:
        # No camera frames and no detector run, so the crop gate's validator
        # cannot run. Its box-table checks and its receipt check are applied
        # here, on the base's downsampled frames. One table check is left out:
        # that a whole box lies on the frame (read_reviewed_box_table).
        frames = read_training_base_frames(root)
        rows = read_reviewed_box_table(
            run, frame_count=frames.frame_count, boxes_inside_frame=False
        )
        return validate_selector_ineligible_candidate_receipt(
            root,
            refined_run_id=name,
            review_status=status,
            frame_count=frames.frame_count,
            instance_count=int(rows[0].shape[0]),
        )
    base = validate_training_detection_review_base(
        archive_path,
        detect_run_id=_source_detect_run(root, run),
        refined_run_id=name,
    )
    # The validator checked the receipt against this same plan.
    return build_detection_frame_supervision_plan(
        root,
        bbox_path=named_run_bbox_path(name),
        frame_indices_path=f"{REFINED_FAMILY}/{name}/instances/frame_indices",
        n_frames=base.frame_count,
    )


def _crop_runs_cut_from(root: Any, name: str) -> list[str] | None:
    """The store's crop runs that name this box run as their source.

    ``None`` when the store's crop runs cannot be listed. Read from each crop
    run's ``source_refined_detect_run``, the attribute the crop-run backfill
    itself requires; whether one of them proves the boxes is that tool's to say.
    """

    try:
        parent = root.get("crop_runs")
        if parent is None:
            return []
        return sorted(
            str(key)
            for key in parent.group_keys()
            if parent[key].attrs.get("source_refined_detect_run") == name
        )
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        return None


def _composition_is_of_this_review(root: Any, status: Mapping[str, Any]) -> bool:
    """Whether the store's record of its crops is of this run under the status on it now.

    The store keeps one record of its published crops
    (``training_dataset_composition``, a root attribute), which names the box
    run and the digest of the review status the crops were cut from. The
    crop-run backfill binds only from a crop run that binds to that record as
    the store stands, so when the record is of another box run or of another
    review status, the backfill refuses whatever the crop rows hold.
    """

    try:
        record = root.attrs.get(TRAINING_DATASET_COMPOSITION_ATTRIBUTE)
        detection = record["payload"]["review_surfaces"]["detection"]
        # A candidate's status holds its receipt, which names the run, so the
        # digest of this run's status is never the digest of another run's.
        return detection.get("review_status_digest") == canonical_json_sha256(dict(status))
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        return False


def _no_binding_advice(root: Any, name: str, status: Mapping[str, Any]) -> str:
    """What to do about a session-reviewed run without a box binding.

    Said from what the store holds: whether crop runs were cut from the run,
    and whether the store's record of its crops is of the review status that
    is on the run now. It does not say why a run has no binding. A run
    accepted before bindings existed and a run whose binding and status
    field were both removed by hand read the same here; the second has a
    status its crops were not cut from, and gets the advice for that.
    """

    backfill = "fisheye.utils.bind_detect_review_boxes_from_crop_run"
    stale = (
        "a new approval is a new review status, and crop runs cut from the present "
        "one, with everything made from them, no longer bind to it"
    )
    crops = _crop_runs_cut_from(root, name)
    if crops is None:
        return (
            f"If a crop run of the store was cut from this run under the review status "
            f"that is on it now, add the binding with {backfill}, which changes neither "
            "the approval nor the crops, and which refuses if no crop run proves the "
            "boxes. Otherwise accept it again with accept_detect_review, which records "
            f"the boxes; {stale}."
        )
    if not crops:
        return (
            "The store holds no crop run cut from this run: accept it again with "
            "accept_detect_review, which records the boxes."
        )
    held = f"The store holds crop runs cut from this run ({', '.join(crops)})"
    if _composition_is_of_this_review(root, status):
        return (
            f"{held}, and its record of its crops ({TRAINING_DATASET_COMPOSITION_ATTRIBUTE}) "
            f"is of the review status on the run now: add the binding with {backfill}, "
            "which writes it only if a crop run proves the boxes and changes neither "
            "the approval nor the crops. If it refuses, its message says why and what "
            f"to do. Do not accept the run again only to get a binding: {stale}."
        )
    return (
        f"{held}, but its record of its crops ({TRAINING_DATASET_COMPOSITION_ATTRIBUTE}) "
        "is absent or is not of this run under the review status on it now: crops were "
        "published for another box run since, or this run was accepted again or its "
        "status changed after its crops were cut. Those crop runs do not bind to the present "
        f"approval, so {backfill} refuses to bind the boxes from them. Accept the run "
        "again with accept_detect_review, which records the boxes; its crops are then "
        "cut again."
    )


def _boxes_bound_to_approval(
    root: Any,
    run: Any,
    name: str,
    status: Mapping[str, Any],
    *,
    frame_indices: np.ndarray,
    bbox_norm_coords: np.ndarray,
) -> tuple[str, Mapping[str, Any] | None]:
    """Compare the run's boxes with what was approved; say how they are bound.

    The one place where box coordinates are held against the approval.
    Returns the record's ``boxes_bound_to_approval`` and the run's box
    binding, if it carries one. Three cases:

    - the run was accepted on a review basis: its boxes must be the ones its
      tool wrote and the ones acceptance recorded in the status;
    - the run carries a box binding (``fisheye.shared.detect_review_box_binding``)
      made at acceptance or added later on crop-run evidence: the binding
      must be of the current review status and its boxes the run's boxes;
    - neither: refused. An approval made after a review session, before
      acceptance recorded a box digest, does not say which boxes it is of.

    Before any of them: a run whose status says its approval was made with a
    binding, and which carries none, is refused.
    """

    binding = read_box_binding_for_status(run, status, run_name=name)
    bound_by = None
    if binding is not None:
        bound_by = check_box_binding(
            binding,
            run_name=name,
            status=status,
            frame_indices=frame_indices,
            bbox_norm_coords=bbox_norm_coords,
        )
    # A run accepted on a review basis: the basis is checked again, by the
    # function every consumer uses (the boxes are still the ones the run's
    # tool wrote, and the ones acceptance recorded in the status).
    if recheck_accepted_review_basis(root, run, status) is not None:
        return BOXES_COMPARED_WITH_ACCEPTANCE, binding
    if binding is None:
        raise NamedRefinedRunError(
            "it was accepted after a review session and carries no box binding "
            "(detect_review_box_binding), so its approval does not say which boxes it "
            f"is of. {_no_binding_advice(root, name, status)}"
        )
    if bound_by == BOUND_BY_ACCEPTANCE:
        return BOXES_COMPARED_WITH_ACCEPTANCE, binding
    return BOXES_COMPARED_WITH_CROP_RUN_EVIDENCE, binding


def admit_named_refined_detect_run(
    root: Any, run_name: str, *, archive_path: str | Path
) -> dict[str, Any]:
    """Admit one named box run of one store for training, or refuse.

    ``root`` is the store opened for reading and ``archive_path`` its path.
    Returns the box-source record (module docstring). The record holds no
    path, time of admission or null value, so admitting the same unchanged
    run twice gives equal records.

    Admission shows that the run is a reviewed training candidate whose
    acceptance still matches the store, and that its boxes are the boxes
    bound to that acceptance. How they are bound is recorded as
    ``boxes_bound_to_approval`` (module docstring, "What approved covers").
    """

    name = _run_component(run_name)
    path = f"{REFINED_FAMILY}/{name}"
    parent = root.get(REFINED_FAMILY)
    if parent is None or name not in parent:
        held = sorted(str(key) for key in parent.group_keys()) if parent is not None else []
        raise NamedRefinedRunMissingError(
            f"{path} is not in the store (it holds {held if held else 'no refined detect runs'})."
        )
    run = parent[name]
    marker = run.attrs.get("stage_selector_eligible", "missing")
    if marker is not False:
        raise NamedRefinedRunError(
            f"{path} is not a selector-ineligible training candidate "
            f"(stage_selector_eligible is {marker!r}, not false). Naming a run is for "
            "reviewed training candidates accepted with accept_detect_review "
            "--selector-ineligible-candidate; a run the store's selectors may choose "
            "is exported by the default route, without --refined-run."
        )
    if not is_run_complete_in_parent(parent, run, legacy_default=False):
        raise NamedRefinedRunError(f"{path} is not marked complete.")
    instances = run.get("instances")
    if (
        instances is None
        or "bbox_norm_coords" not in instances
        or "frame_indices" not in instances
        or not has_curated_refined_detect_surface(run)
    ):
        raise NamedRefinedRunError(
            f"{path} does not hold the refined instances surface (boxes and frame indices)."
        )
    status = run.attrs.get("detect_review_status")
    if not isinstance(status, Mapping):
        raise NamedRefinedRunError(
            f"{path} carries no review status; accept it with "
            "fisheye.utils.accept_detect_review --selector-ineligible-candidate first."
        )
    state = str(status.get("state") or "").strip().lower()
    intended_use = str(status.get("intended_use") or "").strip().lower()
    if state != "approved" or intended_use != "training":
        raise NamedRefinedRunError(
            f"{path} is not approved for training (state {state or None!r}, "
            f"intended use {intended_use or None!r})."
        )
    scope = str(status.get("authority_scope") or "").strip()
    if scope != SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE:
        raise NamedRefinedRunError(
            f"{path} was not accepted as a training candidate (authority scope "
            f"{scope or None!r}); accept it with accept_detect_review "
            "--selector-ineligible-candidate."
        )
    frame_indices = np.asarray(instances["frame_indices"][:])
    bbox_norm_coords = np.asarray(instances["bbox_norm_coords"][:])
    try:
        plan = _candidate_frame_plan(root, run, name, status, archive_path=Path(archive_path))
        if plan.source_decision_run_path is None or plan.source_decision_digest is None:
            raise NamedRefinedRunError("its frame-decision run is absent.")
        boxes_bound, binding = _boxes_bound_to_approval(
            root, run, name, status,
            frame_indices=frame_indices, bbox_norm_coords=bbox_norm_coords,
        )
    except (ValueError, KeyError) as exc:
        # A check that already names the run is not given the name twice.
        reason = str(exc)
        if reason.startswith(f"{path}: "):
            reason = reason[len(path) + 2:]
        raise NamedRefinedRunError(f"{path}: its approval does not hold: {reason}") from exc
    receipt = status["selector_ineligible_candidate_receipt"]
    record: dict[str, Any] = {
        "schema_id": BOX_SOURCE_SCHEMA_ID,
        "schema_version": BOX_SOURCE_SCHEMA_VERSION,
        "selection": SELECTION_NAMED_REFINED_RUN,
        "refined_run": name,
        "bbox_array_path": named_run_bbox_path(name),
        "selector_eligible": False,
        "review": {key: status[key] for key in _REVIEW_FIELDS if status.get(key) is not None},
        "review_status_sha256": canonical_json_sha256(dict(status)),
        "candidate_receipt": {
            "schema_id": receipt["schema_id"],
            "status": receipt["status"],
            "sha256": canonical_json_sha256(dict(receipt)),
        },
        "frame_decision": {
            "path": str(plan.source_decision_run_path),
            "digest": str(plan.source_decision_digest),
            "frame_count": int(plan.frame_count),
            "positive_frame_count": int(plan.positive_frame_count),
            "negative_frame_count": int(plan.negative_frame_count),
        },
        "boxes": written_boxes_record(frame_indices, bbox_norm_coords),
        "boxes_bound_to_approval": boxes_bound,
    }
    if binding is not None:
        record["box_binding"] = {
            "bound_by": binding["bound_by"],
            "bound_at_utc": binding.get("bound_at_utc"),
            "sha256": canonical_json_sha256(dict(binding)),
        }
        evidence = binding.get("evidence")
        if isinstance(evidence, Mapping) and evidence.get("crop_run"):
            record["box_binding"]["crop_run"] = evidence["crop_run"]
    source_detect_run = run.attrs.get("source_detect_run")
    if source_detect_run:
        record["source_detect_run"] = str(source_detect_run)
    rule = _box_rule(run)
    if rule is not None:
        record["box_rule"] = rule
    return record


def manifest_box_source(dataset: Any) -> Mapping[str, Any] | None:
    """The box-source record a manifest dataset carries, if any."""

    extra = getattr(dataset, "model_extra", None)
    if extra is None and isinstance(dataset, Mapping):
        extra = dataset
    value = (extra or {}).get(BOX_SOURCE_KEY)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise NamedRefinedRunError(f"A manifest dataset's {BOX_SOURCE_KEY} must be a mapping.")
    return value


def _differing_fields(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    return sorted(
        key
        for key in set(recorded) | set(current)
        if canonical_json_bytes(recorded.get(key)) != canonical_json_bytes(current.get(key))
    )


def manifest_box_source_selection(manifest: Any) -> Mapping[str, Any] | None:
    """What a manifest says was asked for the whole set, if a run was named."""

    extra = getattr(manifest, "model_extra", None)
    if extra is None and isinstance(manifest, Mapping):
        extra = manifest
    value = (extra or {}).get(BOX_SOURCE_SELECTION_KEY)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise NamedRefinedRunError(f"A manifest's {BOX_SOURCE_SELECTION_KEY} must be a mapping.")
    return value


def verify_manifest_box_source(
    root: Any, dataset: Any, *, manifest: Any, source_zarr: str | Path
) -> None:
    """Export-time check of one manifest dataset's box-source record.

    ``prepare_detect_training --refined-run`` names one run for every store
    and says so at the top of the manifest. So a manifest either names a run
    there and carries a record of that run on every dataset, or does neither;
    anything between was edited by hand and is refused. A manifest that does
    neither is left alone: it is a manifest of the default route.

    A dataset with a record must name the record's box array and label group
    and no crop run (the export would take frame indices from a crop run),
    and has its run admitted again from the store as it is now; the export is
    refused unless the result equals the record.
    """

    recorded = manifest_box_source(dataset)
    selection = manifest_box_source_selection(manifest)
    datasets = getattr(manifest, "datasets", None) or []
    if recorded is None:
        if selection is not None or any(
            manifest_box_source(other) is not None for other in datasets
        ):
            raise NamedRefinedRunError(
                f"{source_zarr}: the manifest names a box run for the set or for other "
                "datasets, and records none for this one; build it again with "
                "prepare_detect_training."
            )
        return
    bbox_path = str(getattr(dataset, "bbox_array_path", "")).strip("/")
    labels_path = str(getattr(dataset, "detection_source_path", None) or "").strip("/")
    crop_run = getattr(dataset, "crop_run", None)
    run_name = recorded.get("refined_run")
    if selection is None or selection.get("refined_run") != run_name:
        raise NamedRefinedRunError(
            f"{source_zarr}: the manifest's {BOX_SOURCE_SELECTION_KEY} names "
            f"{selection.get('refined_run') if selection is not None else None!r} and this "
            f"dataset's record names {run_name!r}."
        )
    if (
        recorded.get("schema_id") != BOX_SOURCE_SCHEMA_ID
        or recorded.get("schema_version") != BOX_SOURCE_SCHEMA_VERSION
        or recorded.get("selection") != SELECTION_NAMED_REFINED_RUN
        or not isinstance(run_name, str)
        or recorded.get("bbox_array_path") != bbox_path
        or bbox_path != named_run_bbox_path(run_name)
        or labels_path != f"{REFINED_FAMILY}/{run_name}/instances"
        or crop_run
    ):
        raise NamedRefinedRunError(
            f"{source_zarr}: the manifest's box-source record does not describe the "
            f"box array ({bbox_path!r}), label group ({labels_path!r}) and crop run "
            f"({crop_run!r}) the dataset names."
        )
    try:
        current = admit_named_refined_detect_run(root, run_name, archive_path=source_zarr)
    except NamedRefinedRunError as exc:
        raise NamedRefinedRunError(f"{source_zarr}: {exc}") from exc
    differing = _differing_fields(recorded, current)
    if differing:
        raise NamedRefinedRunError(
            f"{source_zarr}: {REFINED_FAMILY}/{run_name} is not as the manifest "
            f"recorded it (differs in {differing}); build the manifest again with "
            "prepare_detect_training."
        )


def require_no_box_sources_for_copy_export(datasets: Sequence[Any]) -> None:
    """Refuse the per-dataset copy export for a manifest that names its box run.

    Only the merged export checks the named run again and records it; the copy
    mode (the exporter's default without ``--merge``) does neither.
    """

    if any(manifest_box_source(dataset) is not None for dataset in datasets):
        raise NamedRefinedRunError(
            "This manifest names its box run (prepare_detect_training --refined-run); "
            "export it with --merge, which checks the run again and records it in the set."
        )


def training_export_box_sources(
    datasets: Sequence[Any], dataset_ids: Sequence[str]
) -> dict[str, Any]:
    """The ``training_export`` entry for the manifest's box-source records.

    Empty when the manifest carries none, so such an export is unchanged.
    ``dataset_ids`` are the export's source ids, in source order.
    """

    records = [manifest_box_source(dataset) for dataset in datasets]
    if all(record is None for record in records):
        return {}
    if any(record is None for record in records) or len(records) != len(dataset_ids):
        raise NamedRefinedRunError(
            "The manifest must record a box source for every source or for none."
        )
    return {
        BOX_SOURCES_KEY: {
            "schema_id": BOX_SOURCES_SCHEMA_ID,
            "schema_version": BOX_SOURCES_SCHEMA_VERSION,
            "verified_at_export": (
                "each run was admitted again from its store and equals the manifest's record"
            ),
            "sources": [
                {"source_index": index, "dataset_id": str(dataset_id), **dict(record)}
                for index, (dataset_id, record) in enumerate(zip(dataset_ids, records))
            ],
        }
    }


__all__ = [
    "BOXES_COMPARED_WITH_ACCEPTANCE",
    "BOXES_COMPARED_WITH_CROP_RUN_EVIDENCE",
    "BOX_SOURCES_KEY",
    "BOX_SOURCES_SCHEMA_ID",
    "BOX_SOURCES_SCHEMA_VERSION",
    "BOX_SOURCE_KEY",
    "BOX_SOURCE_SCHEMA_ID",
    "BOX_SOURCE_SCHEMA_VERSION",
    "BOX_SOURCE_SELECTION_KEY",
    "NamedRefinedRunError",
    "NamedRefinedRunMissingError",
    "SELECTION_NAMED_REFINED_RUN",
    "admit_named_refined_detect_run",
    "manifest_box_source",
    "manifest_box_source_selection",
    "named_run_bbox_path",
    "require_no_box_sources_for_copy_export",
    "training_export_box_sources",
    "verify_manifest_box_source",
]
