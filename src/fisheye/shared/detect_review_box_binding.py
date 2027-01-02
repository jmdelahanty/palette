"""Bind an approved box run's box coordinates to its approval.

A refined detect run is approved by writing ``detect_review_status`` on it
(``fisheye.utils.accept_detect_review``). For a training candidate that
status holds an acceptance receipt, and the receipt binds the frame
decisions and the row and frame counts. Neither holds the box coordinates,
and saving a box in the labeling app does not rewrite them. So an approval,
on its own, does not say which boxes were approved.

The box binding closes that. It is one attribute of the refined run,
``detect_review_box_binding``, written beside the status and never inside it:

- ``boxes``: the digest of the run's boxes, by the rule a review basis
  already uses for ``review_basis_evidence.boxes_at_acceptance``
  (``fisheye.shared.detect_review_basis.written_boxes_record``): the instance
  ``frame_indices`` as ``<i8`` and ``bbox_norm_coords`` as ``<f4``, each
  whole and in row order, and the row count. Nothing else is digested: no
  class ids, no instance keys, no confidences. A frame without a box is not
  a row; the decision that such a frame is negative is covered by the
  receipt's frame-decision digest, not by this binding.
- ``row_sha256_16``: one short digest per row, so a check can say how many
  rows differ.
- ``review_status_sha256``, and for a training candidate
  ``candidate_receipt_sha256`` and ``frame_decision_digest``: the review the
  binding was made for. A binding is good only for that review: once the
  status is reopened, redone or edited, its digest differs and every check
  refuses the binding, even though the attribute is still in the store.
- ``bound_by``: ``acceptance`` when ``accept_detect_review`` wrote it with
  the approval, or ``crop_run_evidence`` when
  ``fisheye.utils.bind_detect_review_boxes_from_crop_run`` added it later to
  a run accepted before bindings existed, on the proof of a crop run cut
  from that review (``evidence`` then cites the crop run).

Why beside the status and not in it: a crop run's composition record, the
review gate and the crop gate all record ``canonical_json_sha256`` of the
whole ``detect_review_status`` attribute. Anything added inside the status
of an already accepted run would change that digest and orphan every crop
run and mask-seed chain built on it. An attribute beside it changes none of
them.

What the status says about the binding. An acceptance that writes the
binding also writes one field inside the status it writes,
``box_binding_schema_version``: the binding's schema version, an integer. It
says that this approval was made with a box binding. It is written with the
status, by ``accept_detect_review`` only, so no status that already exists
changes and no digest recorded of one changes. It is not the binding's
digest: the binding holds the status digest, so the status cannot hold the
binding's. Only the field at the top level of the status counts; a status
kept inside another one (``previous_review_status``) claims nothing.

- A status with the field, on a run with no binding: the binding was removed
  after the approval. Every check refuses the run
  (``read_box_binding_for_status``), and the crop-run backfill refuses to
  bind it, because it was never "accepted before bindings existed".
- A status with the field, on a run whose binding was added later on crop-run
  evidence, or is of another schema version: refused the same way.
- A status without the field: a run accepted before bindings existed, or
  approved by a tool that binds nothing. A tool that rewrites a status
  without writing a binding must not keep the field
  (``backfill_detect_review_status`` drops it).

What the binding does not do: it is not signed. Someone who edits a box and
recomputes the binding by hand is not detected; the binding catches a box
changed by a tool that does not also re-approve the run. Someone who removes
the binding and also removes the field from the status leaves a run that
reads as accepted before bindings existed; that changes the status digest,
so crop runs already cut from the review stop binding to it, but crops cut
afterwards do bind.

Decision: maintainer, 2026-12-24 ("record a fingerprint of the boxes at
approval, backfill existing sets only where the crop version proves the
boxes, and put a set back to 'needs review' when a box is edited." "I
agree"). The third part is done by the box editors' save paths
(``fisheye.tune.detect_review_backend.reopen_run_review``): a saved edit on
an approved run writes ``needs_review`` before the boxes, and keeps the
withdrawn status inside the new one as ``previous_review_status``.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Mapping

import numpy as np

from fisheye.shared.detect_review_basis import written_boxes_record
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

BOX_BINDING_ATTR = "detect_review_box_binding"
BOX_BINDING_SCHEMA_ID = "palette.detect_review_box_binding"
BOX_BINDING_SCHEMA_VERSION = 1
BOUND_BY_ACCEPTANCE = "acceptance"
BOUND_BY_CROP_RUN_EVIDENCE = "crop_run_evidence"
_BOUND_BY = (BOUND_BY_ACCEPTANCE, BOUND_BY_CROP_RUN_EVIDENCE)
# Inside ``detect_review_status``: this approval was made with a box binding
# of this schema version (module docstring, "What the status says").
BOX_BINDING_STATUS_KEY = "box_binding_schema_version"
_ROW_DIGEST_RULE = b"palette.detect_review_box_binding.row.v1\x00"
_RECEIPT_KEY = "selector_ineligible_candidate_receipt"


class BoxBindingError(ValueError):
    """The run's boxes are not bound to its approval, or are not the bound boxes."""


def row_digests(frame_indices: Any, bbox_norm_coords: Any) -> list[str]:
    """One 16-hex digest per row of ``<i8`` frame index and ``<f4`` box."""

    frames = np.ascontiguousarray(np.asarray(frame_indices), dtype="<i8").reshape(-1)
    boxes = np.ascontiguousarray(np.asarray(bbox_norm_coords), dtype="<f4").reshape(-1, 4)
    if boxes.shape[0] != frames.shape[0]:
        raise BoxBindingError(
            f"Expected one [cx, cy, w, h] box per frame index ({frames.shape[0]} "
            f"frame indices, {boxes.shape[0]} boxes)."
        )
    return [
        hashlib.sha256(_ROW_DIGEST_RULE + frames[row].tobytes() + boxes[row].tobytes()).hexdigest()[:16]
        for row in range(frames.shape[0])
    ]


def _status_bindings(status: Mapping[str, Any]) -> dict[str, Any]:
    """The digests that say which review a binding belongs to."""

    bound: dict[str, Any] = {"review_status_sha256": canonical_json_sha256(dict(status))}
    receipt = status.get(_RECEIPT_KEY)
    if isinstance(receipt, Mapping):
        bound["candidate_receipt_sha256"] = canonical_json_sha256(dict(receipt))
        bound["frame_decision_digest"] = receipt.get("frame_decision_digest")
    return bound


def build_box_binding(
    *,
    run_name: str,
    status: Mapping[str, Any],
    frame_indices: Any,
    bbox_norm_coords: Any,
    bound_by: str,
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The binding of these boxes to this review status."""

    if bound_by not in _BOUND_BY:
        raise BoxBindingError(f"bound_by must be one of {_BOUND_BY}, not {bound_by!r}.")
    if (evidence is None) != (bound_by == BOUND_BY_ACCEPTANCE):
        raise BoxBindingError(
            "A binding made at acceptance cites no evidence; one made later cites its evidence."
        )
    binding: dict[str, Any] = {
        "schema_id": BOX_BINDING_SCHEMA_ID,
        "schema_version": BOX_BINDING_SCHEMA_VERSION,
        "source_refined_detect_run": str(run_name),
        "bound_by": bound_by,
        "bound_at_utc": datetime.now(timezone.utc).isoformat(),
        "boxes": written_boxes_record(frame_indices, bbox_norm_coords),
        "row_sha256_16": row_digests(frame_indices, bbox_norm_coords),
        **_status_bindings(status),
    }
    if evidence is not None:
        binding["evidence"] = dict(evidence)
    return binding


def read_box_binding(run: Any) -> Mapping[str, Any] | None:
    """The run's box binding as stored, or ``None`` when it has none."""

    value = run.attrs.get(BOX_BINDING_ATTR)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise BoxBindingError(f"{BOX_BINDING_ATTR} must be a mapping.")
    return value


def status_records_box_binding(status: Any) -> bool:
    """Whether this review status says its approval was made with a box binding.

    True when the status carries ``box_binding_schema_version`` at its top
    level, whatever the value: a value this code does not know is still a
    claim, and is refused where the binding is checked.
    """

    return isinstance(status, Mapping) and BOX_BINDING_STATUS_KEY in status


def read_box_binding_for_status(
    run: Any, status: Mapping[str, Any], *, run_name: str
) -> Mapping[str, Any] | None:
    """The run's box binding, refusing a run whose status records one it no longer has.

    What every consumer reads the binding through. ``None`` means the run
    has no binding and its status does not say one was written: a run
    accepted before bindings existed, or approved by a tool that binds
    nothing.
    """

    binding = read_box_binding(run)
    if binding is None and status_records_box_binding(status):
        raise BoxBindingError(
            f"refined_detect_runs/{run_name}: its review status records that the approval "
            f"was made with a box binding ({BOX_BINDING_STATUS_KEY}), and the run carries "
            f"none ({BOX_BINDING_ATTR}): the binding was removed after the run was "
            "accepted, so nothing shows which boxes were approved. Review the run and "
            "accept it again with accept_detect_review; crop runs cut from the present "
            "approval do not bind to a new one and are cut again."
        )
    return binding


def check_box_binding(
    binding: Mapping[str, Any],
    *,
    run_name: str,
    status: Mapping[str, Any],
    frame_indices: Any,
    bbox_norm_coords: Any,
) -> str:
    """Require the binding to belong to this review and to these boxes.

    ``status`` is the run's current ``detect_review_status`` and the arrays
    are its instance rows as stored now. Returns ``bound_by``. Refuses a
    binding of another schema, of another run, made for another review
    status, receipt or frame-decision digest, or whose boxes are not the
    run's boxes; the last names how many rows differ.
    """

    label = f"refined_detect_runs/{run_name}"
    bound_by = binding.get("bound_by")
    if (
        binding.get("schema_id") != BOX_BINDING_SCHEMA_ID
        or binding.get("schema_version") != BOX_BINDING_SCHEMA_VERSION
        or bound_by not in _BOUND_BY
        or not isinstance(binding.get("boxes"), Mapping)
        or (bound_by == BOUND_BY_CROP_RUN_EVIDENCE) != isinstance(binding.get("evidence"), Mapping)
    ):
        raise BoxBindingError(f"{label}: its box binding is not a {BOX_BINDING_SCHEMA_ID} record.")
    if binding.get("source_refined_detect_run") != run_name:
        raise BoxBindingError(
            f"{label}: its box binding was made for "
            f"{binding.get('source_refined_detect_run')!r}, not for this run."
        )
    if status_records_box_binding(status) and (
        status[BOX_BINDING_STATUS_KEY] != binding.get("schema_version")
        or type(status[BOX_BINDING_STATUS_KEY]) is not int
        or bound_by != BOUND_BY_ACCEPTANCE
    ):
        raise BoxBindingError(
            f"{label}: its review status records that the approval was made with a box "
            f"binding ({BOX_BINDING_STATUS_KEY} {status[BOX_BINDING_STATUS_KEY]!r}), and "
            f"the binding on the run is not that one (bound_by {bound_by!r}, schema "
            f"version {binding.get('schema_version')!r}): the binding written at "
            "acceptance was removed or replaced. Review the run and accept it again "
            "with accept_detect_review; crop runs cut from the present approval do not "
            "bind to a new one and are cut again."
        )
    for key, value in _status_bindings(status).items():
        if binding.get(key) != value:
            raise BoxBindingError(
                f"{label}: its box binding was made for another review ({key} differs): "
                "the review was reopened, redone or edited after the boxes were bound. "
                "Accept the run again with accept_detect_review."
            )
    current = written_boxes_record(frame_indices, bbox_norm_coords)
    bound = dict(binding["boxes"])
    if current == bound:
        return str(bound_by)
    bound_rows = bound.get("row_count")
    if current["row_count"] != bound_rows:
        difference = f"it now has {current['row_count']} rows and {bound_rows} were bound"
    else:
        recorded = binding.get("row_sha256_16")
        now = row_digests(frame_indices, bbox_norm_coords)
        if isinstance(recorded, list) and len(recorded) == len(now):
            rows = [row for row, (old, new) in enumerate(zip(recorded, now)) if old != new]
            difference = (
                f"{len(rows)} of {len(now)} rows differ, starting with rows {rows[:5]}"
                if rows
                else "the bound digest does not match its own rows"
            )
        else:
            difference = "a row's frame index or box was changed"
    raise BoxBindingError(
        f"{label}: its boxes are not the boxes bound to its approval: {difference}. "
        "A box was changed after the run was approved; accept the run again after a review."
    )


def acceptance_binds_boxes(run: Any, *, state: Any) -> bool:
    """Whether an acceptance writing a status of this state on this run binds its boxes.

    True for an ``approved`` status on a run that holds the refined
    ``instances`` surface. ``accept_detect_review`` asks this before it
    writes the status, to record in it that a binding is written
    (``box_binding_schema_version``), and ``write_box_binding_at_acceptance``
    asks it again of the status as written.
    """

    instances = run.get("instances") if hasattr(run, "get") else None
    return (
        str(state or "").strip().lower() == "approved"
        and instances is not None
        and "frame_indices" in instances
        and "bbox_norm_coords" in instances
    )


def write_box_binding_at_acceptance(run: Any, run_name: str) -> dict[str, Any] | None:
    """Bind the run's boxes, as stored now, to the status just written on it.

    Called by ``accept_detect_review`` straight after it writes
    ``detect_review_status``. Writes nothing, and returns ``None``, unless
    that status is ``approved`` and the run holds the refined ``instances``
    surface (``acceptance_binds_boxes``). A binding left from an earlier
    approval is replaced by an approval and is otherwise left: it names the
    earlier status, so no check accepts it.

    The status must say that a binding is written exactly when one is: a
    status that claims a binding nobody wrote, or a binding the status does
    not claim, is refused here before anything is written.
    """

    status = run.attrs.get("detect_review_status")
    binds = isinstance(status, Mapping) and acceptance_binds_boxes(run, state=status.get("state"))
    claimed = status_records_box_binding(status)
    if binds != claimed or (claimed and status[BOX_BINDING_STATUS_KEY] != BOX_BINDING_SCHEMA_VERSION):
        raise BoxBindingError(
            f"refined_detect_runs/{run_name}: the status just written "
            f"{'records' if claimed else 'does not record'} a box binding "
            f"({BOX_BINDING_STATUS_KEY}) and this acceptance "
            f"{'writes' if binds else 'does not write'} one of schema version "
            f"{BOX_BINDING_SCHEMA_VERSION}."
        )
    if not binds:
        return None
    instances = run["instances"]
    binding = build_box_binding(
        run_name=run_name,
        status=status,
        frame_indices=np.asarray(instances["frame_indices"][:]),
        bbox_norm_coords=np.asarray(instances["bbox_norm_coords"][:]),
        bound_by=BOUND_BY_ACCEPTANCE,
    )
    run.attrs[BOX_BINDING_ATTR] = binding
    return binding


__all__ = [
    "BOUND_BY_ACCEPTANCE",
    "BOUND_BY_CROP_RUN_EVIDENCE",
    "BOX_BINDING_ATTR",
    "BOX_BINDING_SCHEMA_ID",
    "BOX_BINDING_SCHEMA_VERSION",
    "BOX_BINDING_STATUS_KEY",
    "BoxBindingError",
    "acceptance_binds_boxes",
    "build_box_binding",
    "check_box_binding",
    "read_box_binding",
    "read_box_binding_for_status",
    "row_digests",
    "status_records_box_binding",
    "write_box_binding_at_acceptance",
]
