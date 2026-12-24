"""Re-approving a mask-derived keypoint version against its corrected masks.

A mask-derived tail version (``fisheye.training.mask_derivation_currency``)
is *outdated* when the masks its labels were derived from were corrected
afterwards. Training export refuses it until the outdated rows are approved
again against the corrected masks, which writes a ``mask_reapproval`` record
on the approved review status. This module is the labeling app's side of
that:

Serving
    The keypoint editor's state carries ``mask_derivation`` (only for an
    outdated or unverifiable version). A row payload of an outdated row
    carries ``mask_reapproval_row``: the row's current derivation-channel
    outline, in the stored keypoint convention (``continuous``: pixel i is
    centred at i + 0.5), so the reviewer judges the existing points against
    the corrected mask.
Served rows
    Each served outdated row is recorded once per (reviewer, archive, keypoint
    run, row, digest rule, digests) as a ``ROW_SERVED_EVENT`` task event. The
    key is in the event target; a row served again at the same digests adds
    nothing. The events answer, after a restart, which outdated rows a
    reviewer has been shown and at which digests, across sessions and tasks.
Re-approval
    ``mask_reapproval_request`` is its own POST action and never goes through
    ``partial_task_review.apply_keypoint_review_status``. It accepts only an
    outdated, approved version every currently outdated row of which this
    reviewer was shown at its current digests, then calls
    ``reapprove_mask_derived_rows``, the only writer of the record.
Tasks
    ``mask_reapproval_tasks_after_refused_refresh`` opens one keypoint task per
    outdated version, scoped to exactly its outdated rows, when a mask Apply
    leaves a version outdated without publishing a successor.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from http import HTTPStatus
from pathlib import Path
from typing import Any

import numpy as np

from fisheye.shared.keypoint_review_state import (
    APPROVED,
    KEYPOINT_REVIEW_STATUS_ATTR,
    MASK_REAPPROVAL_KEY,
)
from fisheye.shared.zarr_helpers import archive_metadata_publication_lock
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.training.mask_derivation_currency import (
    CURRENT,
    MASK_DERIVED_SCHEMAS,
    NOT_APPLICABLE,
    OUTDATED,
    ROW_PIXEL_DIGEST_RULE,
    UNVERIFIABLE,
    MaskReapprovalError,
    check_mask_derivation,
    check_mask_derivation_rows,
    mask_derivation_compared_runs,
    mask_derivation_edited_rows,
    mask_derivation_row_digests,
    mask_derivation_row_pixels,
    reapprove_mask_derived_rows,
)

from .assignment_store import OPEN_TASK_STATES

_LOG = logging.getLogger(__name__)

ROW_SERVED_EVENT = "mask_reapproval_row_served"
REAPPROVAL_EVENT = "keypoint_mask_reapproval"
TASK_OFFER_EVENT = "mask_reapproval_task_offer"
# Opening re-approval tasks failed for one Apply; the Apply itself completes.
TASK_ERROR_EVENT = "mask_reapproval_task_error"
_TASK_ERROR_MAX_CHARS = 500
# Scope key naming a keypoint task as a mask re-approval task.
TASK_SCOPE_KEY = "mask_reapproval"
REAPPROVAL_TASK_PRIORITY = 85
_NOTICE_STATUSES = (OUTDATED, UNVERIFIABLE)


def _archive(zarr_path: object) -> str:
    return str(Path(str(zarr_path)).expanduser().resolve())


def _keypoint_run_path(run: str) -> str:
    return f"refined_keypoints_runs/{run}"


# --------------------------------------------------------------------------
# The version's currency, cached per browser runtime


def _currency_key(root: Any, run: str) -> str:
    """What the cached answer depends on: review status and compared-run revisions.

    A mask Apply stamps ``edit_revision`` (with time and apply id) on the run
    it wrote; a review write changes the status. Pixels written without a
    revision stamp are not seen here; the re-approval POST and export always
    check afresh.
    """
    pose = root[_keypoint_run_path(run)]
    compared = mask_derivation_compared_runs(root, run)
    revisions = {}
    for path in compared:
        attrs = root[path].attrs if path in root else {}
        revisions[path] = [
            attrs.get("edit_revision"),
            attrs.get("edit_revision_updated_at_utc"),
            attrs.get("edit_revision_last_apply_id"),
        ]
    return json.dumps(
        {
            "status": pose.attrs.get(KEYPOINT_REVIEW_STATUS_ATTR),
            "bindings": pose.attrs.get("source_bindings"),
            "sealed": pose.attrs.get("source_subject_mask_run"),
            "compared": revisions,
        },
        sort_keys=True,
        default=str,
    )


def is_mask_derived_runtime(runtime: Any) -> bool:
    """Whether the runtime's keypoint run is a mask-derived tail version.

    Reads the already-open run's attributes only; anything that is not a
    readable refined keypoint run is not mask-derived.
    """
    refined = getattr(getattr(runtime, "review_session", None), "refined", None)
    try:
        return refined.attrs.get("schema_id") in MASK_DERIVED_SCHEMAS  # type: ignore[union-attr]
    except Exception:
        return False


def runtime_mask_derivation_check(runtime: Any, *, refresh: bool = False):
    """``check_mask_derivation`` for the runtime's version, or None when not mask-derived.

    The full check reads every row of the derivation channels, so the answer
    is kept on the runtime until the review status or a compared run's edit
    revision changes.
    """
    if not is_mask_derived_runtime(runtime):
        return None
    session = runtime.review_session
    run = str(session.refined_run)
    root = open_zarr_root(str(session.zarr_path), mode="r", use_consolidated=False)
    key = _currency_key(root, run)
    cached = getattr(runtime, "mask_derivation_cache", None)
    if not refresh and isinstance(cached, tuple) and cached[0] == key:
        return cached[1]
    check = check_mask_derivation(root, run)
    try:
        # The third slot holds the outdated rows' digests once read.
        runtime.mask_derivation_cache = (key, check, {})
    except AttributeError:  # pragma: no cover - a runtime without attributes
        pass
    return check


def _runtime_outdated_digests(runtime: Any, check) -> dict[int, dict[str, str]] | None:
    """Current digests of the cached check's outdated rows (read once per cache key)."""
    cached = getattr(runtime, "mask_derivation_cache", None)
    memo = cached[2] if isinstance(cached, tuple) and len(cached) > 2 and cached[1] is check else None
    if memo is not None and "digests" in memo:
        return memo["digests"]
    session = runtime.review_session
    root = open_zarr_root(str(session.zarr_path), mode="r", use_consolidated=False)
    try:
        digests = mask_derivation_row_digests(
            root, str(session.refined_run), [row.roi_idx for row in check.outdated_rows]
        )
    except MaskReapprovalError:
        digests = None
    if memo is not None:
        memo["digests"] = digests
    return digests


ROW_LIST_TEXT_LIMIT = 20


def capped_row_list(rows: Any, limit: int = ROW_LIST_TEXT_LIMIT) -> str:
    """Row numbers for human-readable text: the first ``limit``, then "and N more".

    Structured fields keep the full lists; only prose is capped. The editor's
    ``cappedRowList`` (keypoint_editor.js) renders the same way.
    """
    values = [str(int(row)) for row in rows]
    shown = ", ".join(values[:limit])
    more = len(values) - limit
    return f"{shown} and {more} more" if more > 0 else shown


def regeneration_cost(head_source: str | None) -> str:
    """What regenerating a mask-derived version from the corrected masks loses."""
    if head_source == "masks":
        return (
            "for a masks-head version it starts fresh, so hand-placed points (fins included) "
            "and hand corrections are lost"
        )
    return "it re-derives the labels, so hand corrections of mask-derived points are lost"


def _outdated_message(check, state, rows) -> tuple[str, list[str]]:
    """The notice for an outdated version, and its next steps in order."""
    listed = capped_row_list(row["roi_idx"] for row in rows)
    head = (
        f"These labels were derived from masks that have since been corrected "
        f"({', '.join(check.changed_channels)}) in {len(rows)} row(s): ROI {listed}. "
        "Training export refuses them until those rows are re-approved against the "
        "corrected masks; approving the version as usual does not change that."
    )
    alternative = (
        "Regenerating the labels from the corrected masks is the alternative, but "
        + regeneration_cost(check.head_source) + "."
    )
    if state == APPROVED:
        steps = [
            "View each outdated row; its corrected mask outline is drawn over the image.",
            "Use 'Re-approve against corrected masks'.",
        ]
    else:
        steps = [
            "Keep labeling: finish the labels and approve the version.",
            "View each outdated row; its corrected mask outline is drawn over the image "
            "already, and rows you view now still count after the approval.",
            "Use 'Re-approve against corrected masks'.",
        ]
    numbered = " ".join(f"{index}. {step}" for index, step in enumerate(steps, 1))
    return f"{head} {numbered} {alternative}", steps


def _review_state(attrs: Mapping[str, Any]) -> str | None:
    status = attrs.get(KEYPOINT_REVIEW_STATUS_ATTR)
    return str(status.get("state")) if isinstance(status, Mapping) else None


def _row_summary(row) -> dict[str, object]:
    return {
        "roi_idx": int(row.roi_idx),
        **{key: int(value) for key, value in row.identity.items()},
        "channels": list(row.channels),
    }


def _task_rows(store: Any, runtime: Any) -> tuple[Mapping[str, Any], frozenset[int] | None]:
    """The session task's scope and the rows it covers (None: the whole run).

    Uses the partial-review module's own row rule, read-only.
    """
    from .partial_task_review import keypoint_run_review, task_scope_for, task_scope_rows

    scope = task_scope_for(store, runtime.task_id) if store is not None else {}
    _target, total, frames = keypoint_run_review(runtime, scope)
    return scope, task_scope_rows(scope, total_rows=total, frame_indices=frames)


def _ordinary_approve_warning(*, scoped_rows, record_rows, reapproval_task, status) -> str | None:
    """What an ordinary review-state change does here, said before it is pressed.

    Pinned by the ``test_ordinary_approve_*`` tests: in a task covering only
    some rows the change is recorded for the task's rows and the version's
    review status is not written; anywhere else the status is rewritten
    without the re-approval record.
    """
    if scoped_rows is not None and (reapproval_task or record_rows or status == OUTDATED):
        return (
            f"Setting the review state in this task records it for this task's "
            f"{len(scoped_rows)} row(s) only; it does not change the version's review state "
            "and does not re-approve against the corrected masks. Use 'Re-approve against "
            "corrected masks' for that."
        )
    if scoped_rows is None and record_rows:
        return (
            f"This version's labels were re-approved against corrected masks in {record_rows} "
            "row(s). Setting any review state here, approved included, rewrites the version's "
            "review status and discards that re-approval: training export then refuses the "
            "version again until its rows are re-approved."
        )
    return None


def keypoint_mask_derivation_notice(runtime: Any, store: Any = None) -> dict[str, object] | None:
    """Editor notice for a mask-derived version; None where nothing needs saying.

    Present for an outdated or unverifiable version, for a version carrying a
    re-approval record, and in a re-approval task. None for every other
    version (not mask-derived, or current without a record), so their editor
    state is unchanged.
    """
    check = runtime_mask_derivation_check(runtime)
    if check is None:
        return None
    # Read the status afresh: the runtime's own group caches attributes from
    # when the session opened, and a re-approval is written through another.
    session = runtime.review_session
    attrs = open_zarr_root(str(session.zarr_path), mode="r", use_consolidated=False)[
        _keypoint_run_path(str(session.refined_run))
    ].attrs
    status = attrs.get(KEYPOINT_REVIEW_STATUS_ATTR)
    record = status.get(MASK_REAPPROVAL_KEY) if isinstance(status, Mapping) else None
    record_rows = len(record.get("rows") or ()) if isinstance(record, Mapping) else 0
    scope, scoped_rows = _task_rows(store, runtime)
    reapproval_task = isinstance(scope.get(TASK_SCOPE_KEY), Mapping)
    if check.status not in _NOTICE_STATUSES and not record_rows and not reapproval_task:
        return None
    state = _review_state(attrs)
    outdated = [_row_summary(row) for row in check.outdated_rows]
    steps: list[str] = []
    to_view = changed_since = None
    if check.status == OUTDATED:
        message, steps = _outdated_message(check, state, outdated)
        digests = _runtime_outdated_digests(runtime, check) if store is not None else None
        if digests is not None:
            _served, not_viewed, changed = reapproval_readiness(
                store, recording_id=runtime.recording_id, archive=_archive(session.zarr_path),
                run=str(session.refined_run), reviewer=runtime.user, check=check,
                current_digests=digests,
            )
            to_view = [row["roi_idx"] for row in not_viewed]
            changed_since = [row["roi_idx"] for row in changed]
    elif check.status == UNVERIFIABLE:
        message = (
            "These labels were derived from masks, and whether they are still current "
            f"with them cannot be checked ({check.reason}). Training export refuses them, "
            "and they cannot be re-approved; regenerate the labels from the current masks ("
            + regeneration_cost(check.head_source) + ")."
        )
    else:
        message = (
            "These labels are current with their masks"
            + (
                f"; {len(check.reapproved_rows)} row(s) were re-approved against corrected masks"
                if check.reapproved_rows
                else ""
            )
            + "."
        )
    return {
        "status": check.status,
        "reason": check.reason,
        "head_source": check.head_source,
        "channels": list(check.channels),
        "changed_channels": list(check.changed_channels),
        "outdated_row_count": len(outdated),
        "outdated_rows": outdated,
        "reapproved_row_count": len(check.reapproved_rows),
        "reapproval_record_row_count": record_rows,
        "review_state": state,
        "reapproval_available": check.status == OUTDATED and state == APPROVED,
        "reapproval_task": reapproval_task,
        # In order; for an outdated version that is not approved: finish and
        # approve, view the rows, re-approve.
        "next_steps": steps,
        # For this reviewer, from the served-row events (None when unknown).
        "rows_to_view": to_view,
        "rows_changed_since_viewed": changed_since,
        "ordinary_approve_warning": _ordinary_approve_warning(
            scoped_rows=scoped_rows, record_rows=record_rows,
            reapproval_task=reapproval_task, status=check.status,
        ),
        "message": message,
    }


# --------------------------------------------------------------------------
# Outline of the corrected masks


def mask_outline_points(mask: Any) -> list[list[float]]:
    """Largest external outline of one binary mask, in ``continuous`` ROI points.

    The outline is the app's contour machinery
    (``extract_largest_external_contour``: boundary pixel centres, raster
    index ``(x, y)``), shifted by ``PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX`` into
    the stored keypoint convention, where pixel i is centred at i + 0.5. An
    empty mask has no outline.
    """
    from fisheye.shared.refined_subject_component_contours import (
        extract_largest_external_contour,
    )
    from fisheye.training.mask_tail_keypoints import PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX

    contour = extract_largest_external_contour(np.asarray(mask) > 0, min_points=1)
    if contour is None:
        return []
    shifted = np.asarray(contour, dtype=np.float64) + PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX
    return [[float(x), float(y)] for x, y in shifted.tolist()]


# --------------------------------------------------------------------------
# Served-row events


def _served_target(*, reviewer, archive, run, roi_idx, runs) -> dict[str, object]:
    return {
        "reviewer": str(reviewer),
        "archive": str(archive),
        "keypoint_run": _keypoint_run_path(run),
        "roi_idx": int(roi_idx),
        "digest_rule": ROW_PIXEL_DIGEST_RULE,
        "runs": {str(k): str(v) for k, v in sorted(runs.items())},
    }


def served_row_events(
    store: Any, *, recording_id: str, archive: str, run: str, reviewer: str | None = None
) -> list[dict[str, object]]:
    """Served-row events of one version, optionally for one reviewer, oldest first.

    Reads the store only, so the answer survives a server restart.
    """
    wanted_run = _keypoint_run_path(run)
    out = []
    for event in store.list_recording_events(
        recording_id=str(recording_id), event_type=ROW_SERVED_EVENT
    ):
        target = event.get("target")
        if (
            isinstance(target, Mapping)
            and target.get("archive") == str(archive)
            and target.get("keypoint_run") == wanted_run
            and target.get("digest_rule") == ROW_PIXEL_DIGEST_RULE
            and (reviewer is None or target.get("reviewer") == str(reviewer))
        ):
            out.append(event)
    return out


def record_row_served(store, runtime, *, check, row, runs) -> dict[str, object]:
    """Record that ``runtime.user`` was shown ``row`` at ``runs`` digests (once per key)."""
    session = runtime.review_session
    archive = _archive(session.zarr_path)
    run = str(session.refined_run)
    target = _served_target(
        reviewer=runtime.user, archive=archive, run=run, roi_idx=row.roi_idx, runs=runs
    )
    for event in served_row_events(
        store, recording_id=runtime.recording_id, archive=archive, run=run,
        reviewer=runtime.user,
    ):
        if event.get("target") == target:
            return event
    return store.record_event(
        task_id=runtime.task_id,
        recording_id=runtime.recording_id,
        user=runtime.user,
        event_type=ROW_SERVED_EVENT,
        target=target,
        after={
            **_row_summary(row),
            "against_runs": list(row.against_runs),
            "sealed_mask_run": check.sealed_mask_run,
            "session_id": str(getattr(runtime, "session_id", "") or ""),
        },
    )


def keypoint_mask_reapproval_row(
    store: Any, runtime: Any, *, roi_idx: int, image_shape: Any
) -> dict[str, object] | None:
    """Row payload for an outdated row of an outdated version; None otherwise.

    Reads the row's current derivation pixels once and outlines them. Only
    when every outline was produced are the digests of exactly those pixels
    recorded as served to the runtime's user; a row whose outline is
    unavailable, or whose pixels cannot be read, is not recorded, so
    re-approval lists it as not viewed. An empty channel is marked
    ``empty`` (nothing to draw is not the same as nothing drawn).
    """
    check = runtime_mask_derivation_check(runtime)
    if check is None or check.status != OUTDATED:
        return None
    row = next((item for item in check.outdated_rows if item.roi_idx == int(roi_idx)), None)
    if row is None:
        return None
    session = runtime.review_session
    root = open_zarr_root(str(session.zarr_path), mode="r", use_consolidated=False)
    try:
        current = mask_derivation_row_pixels(root, str(session.refined_run), int(roi_idx))
    except MaskReapprovalError as exc:
        return {"roi_idx": int(roi_idx), "outdated": True, "served": False, "error": str(exc)}
    runs = {path: digest for path, (_pixels, digest) in current.items()}
    shape = [int(value) for value in (image_shape or [])][:2]
    outlines: list[dict[str, object]] = []
    seen_digests: set[str] = set()
    unavailable = None
    for path, (pixels, digest) in current.items():
        if list(pixels.shape[1:]) != shape:
            unavailable = (
                f"mask rows of shape {list(pixels.shape[1:])} do not match the "
                f"image shape {shape}"
            )
            break
        if digest in seen_digests:
            continue  # identical pixels in another compared run: one outline
        seen_digests.add(digest)
        for index, channel in enumerate(check.channels):
            empty = not bool(np.any(pixels[index]))
            outline = {
                "run": path,
                "channel": channel,
                "changed": channel in row.channels,
                "points": [] if empty else mask_outline_points(pixels[index]),
            }
            if empty:
                outline["empty"] = True
            outlines.append(outline)
    payload: dict[str, object] = {
        **_row_summary(row),
        "outdated": True,
        "digest_rule": ROW_PIXEL_DIGEST_RULE,
        "runs": runs,
        "point_convention": "continuous",
    }
    if unavailable:
        # Nothing was drawn, so the row is not recorded as shown.
        return {**payload, "outlines": [], "outline_unavailable": unavailable, "served": False}
    event = record_row_served(store, runtime, check=check, row=row, runs=runs)
    return {
        **payload,
        "outlines": outlines,
        "empty_channels": sorted({o["channel"] for o in outlines if o.get("empty")}),
        "served": True,
        "served_event_id": str(event.get("event_id") or ""),
    }


# --------------------------------------------------------------------------
# The re-approval POST


def _respond(payload, status=HTTPStatus.OK) -> dict[str, object]:
    return {"payload": payload, "status": status}


def _refuse(error: str, details: str, **extra) -> dict[str, object]:
    from .web_responses import _format_error
    from .web_runtimes import _redact_labeler_runtime_payload

    payload = _format_error(error, details=details, status=HTTPStatus.CONFLICT, extra=extra)
    return _respond(_redact_labeler_runtime_payload(payload), HTTPStatus.CONFLICT)


def reapproval_readiness(store, *, recording_id, archive, run, reviewer, check, current_digests):
    """Which outdated rows ``reviewer`` saw at their current digests.

    Returns ``(served_digests, not_viewed, changed_since_viewed)``: the
    digests to record for rows seen at their current digests, rows never
    shown to this reviewer, and rows shown only at other digests.
    """
    seen: dict[int, list[dict[str, str]]] = {}
    for event in served_row_events(
        store, recording_id=recording_id, archive=archive, run=run, reviewer=reviewer
    ):
        target = event["target"]
        seen.setdefault(int(target["roi_idx"]), []).append(dict(target["runs"]))
    served: dict[int, dict[str, str]] = {}
    not_viewed, changed = [], []
    for row in check.outdated_rows:
        current = current_digests[row.roi_idx]
        if row.roi_idx not in seen:
            not_viewed.append(_row_summary(row))
        elif current not in seen[row.roi_idx]:
            changed.append(_row_summary(row))
        else:
            served[row.roi_idx] = current
    return served, not_viewed, changed


def mask_reapproval_request(
    *,
    store: Any,
    runtime: Any,
    backend_module: Any,
    session: Mapping[str, object],
    user: str,
    operator_validation_mutation_gate: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Handle ``POST .../keypoints/mask-reapproval``; returns ``{"payload", "status"}``.

    The caller has run the browser mutation preflight (target token and
    operator gate). Refuses with 409 and a payload naming what is missing;
    writes only through ``reapprove_mask_derived_rows``.
    """
    from .web_authorization_metadata import _browser_mutation_response_metadata
    from .web_keypoint_checkpoints import count_unfinished_keypoint_checkpoint_edits
    from .web_runtimes import (
        _keypoint_runtime_request_lock,
        _keypoint_runtime_state,
        _redact_labeler_runtime_payload,
    )

    review_session = runtime.review_session
    zarr_path = str(review_session.zarr_path)
    run = str(review_session.refined_run)
    archive = _archive(zarr_path)
    with _keypoint_runtime_request_lock(runtime):
        unapplied = int(count_unfinished_keypoint_checkpoint_edits(store, task_id=runtime.task_id))
        if unapplied > 0:
            return _refuse(
                "unapplied_session_edits",
                "Apply saved keypoint edits to Zarr before re-approving against the corrected masks.",
                unapplied_session_edit_count=unapplied,
                required_action="apply_saved_edits_to_zarr",
            )
        with archive_metadata_publication_lock(zarr_path):
            root = open_zarr_root(zarr_path, mode="a", use_consolidated=False)
            check = check_mask_derivation(root, run)
            summary = check.as_dict()
            if check.status == NOT_APPLICABLE:
                return _refuse(
                    "mask_reapproval_not_applicable",
                    "This keypoint version was not derived from masks; there is nothing to re-approve.",
                    mask_derivation=summary,
                )
            if check.status == UNVERIFIABLE:
                return _refuse(
                    "mask_derivation_unverifiable",
                    f"Whether these labels are current with their masks cannot be checked "
                    f"({check.reason}); they cannot be re-approved. Regenerate them from the "
                    "current masks.",
                    mask_derivation=summary,
                )
            if check.status == CURRENT:
                return _refuse(
                    "mask_derivation_current",
                    "No row of this version is outdated against its masks"
                    + (
                        f" ({len(check.reapproved_rows)} row(s) are already re-approved)"
                        if check.reapproved_rows
                        else ""
                    )
                    + "; there is nothing to re-approve.",
                    mask_derivation=summary,
                )
            attrs = root[_keypoint_run_path(run)].attrs
            state = _review_state(attrs)
            if state != APPROVED:
                return _refuse(
                    "review_state_not_approved",
                    f"Re-approval keeps an existing approval, and this version's review state "
                    f"is {state or 'unset'}. Keep labeling: finish the labels and approve the "
                    "version, then re-approve its outdated rows against the corrected masks. "
                    "Rows you have already viewed with the corrected outline still count. "
                    "Regenerating the labels from the corrected masks is the alternative, but "
                    + regeneration_cost(check.head_source) + ".",
                    review_state=state,
                    mask_derivation=summary,
                )
            rows = [row.roi_idx for row in check.outdated_rows]
            current = mask_derivation_row_digests(root, run, rows)
            served, not_viewed, changed = reapproval_readiness(
                store, recording_id=runtime.recording_id, archive=archive, run=run,
                reviewer=user, check=check, current_digests=current,
            )
            if not_viewed or changed:
                return _refuse(
                    "mask_reapproval_rows_not_viewed",
                    f"View every outdated row with the corrected mask outline before "
                    f"re-approving: {len(not_viewed)} row(s) not viewed by {user}, "
                    f"{len(changed)} row(s) whose masks changed since {user} viewed them.",
                    rows_not_viewed=not_viewed,
                    rows_changed_since_viewed=changed,
                    mask_derivation=summary,
                )
            before = attrs.get(KEYPOINT_REVIEW_STATUS_ATTR)
            try:
                record = reapprove_mask_derived_rows(
                    root, run, reviewer=user, served_digests=served
                )
            except MaskReapprovalError as exc:
                return _refuse("mask_reapproval_refused", str(exc), mask_derivation=summary)
            # The runtime's group caches attributes; give it the written status.
            review_session.refined = root[_keypoint_run_path(run)]
        runtime.mask_derivation_cache = None
        runtime.summary_cache = None
        event = store.record_event(
            task_id=runtime.task_id,
            recording_id=runtime.recording_id,
            user=user,
            event_type=REAPPROVAL_EVENT,
            target={"refined_run": run},
            before={
                "mask_reapproval": (
                    before.get(MASK_REAPPROVAL_KEY) if isinstance(before, Mapping) else None
                ),
                "outdated_rows": [_row_summary(row) for row in check.outdated_rows],
            },
            after={"mask_reapproval": record},
        )
        state_payload = _keypoint_runtime_state(runtime, backend_module, store=store)
    return _respond(
        _redact_labeler_runtime_payload(
            {
                "ok": True,
                "result": {
                    "action": "mask_reapproval",
                    "reapproved_rows": [_row_summary(row) for row in check.outdated_rows],
                    "mask_reapproval": record,
                },
                "mutation": _browser_mutation_response_metadata(
                    workflow_kind="keypoints",
                    session=session,
                    mutation_event=event,
                    operator_validation_mutation_gate=operator_validation_mutation_gate,
                ),
                "state": state_payload,
            }
        )
    )


def handle_mask_reapproval_post(
    handler: Any,
    state: Any,
    session: Mapping[str, object],
    body: Mapping[str, object],
    runtime: Any,
    backend_module: Any,
    user: str,
) -> bool:
    """Serve ``POST .../keypoints/mask-reapproval`` on the labeling handler.

    Runs the handler's browser mutation preflight (forged row selectors,
    operator gate, target token) like the other keypoint mutations, then
    ``mask_reapproval_request``, and writes the response. Never goes through
    the ordinary review-status write. Returns True: the request is handled.
    """
    from .admin_dashboard import _runtime_operator_validation_mutation_gate

    if handler._reject_browser_mutation_preflight(session, body, runtime):
        return True
    response = mask_reapproval_request(
        store=state.store,
        runtime=runtime,
        backend_module=backend_module,
        session=session,
        user=user,
        operator_validation_mutation_gate=_runtime_operator_validation_mutation_gate(state.config),
    )
    handler._write_json(response["payload"], status=response["status"])
    return True


# --------------------------------------------------------------------------
# Re-approval tasks after a mask Apply that left labels outdated


def is_reapproval_task(task: Mapping[str, object], *, archive: str, run: str) -> bool:
    scope = task.get("scope")
    return (
        str(task.get("workflow_kind") or "") == "keypoints"
        and isinstance(scope, Mapping)
        and isinstance(scope.get(TASK_SCOPE_KEY), Mapping)
        and str(scope.get("refined_run") or "") == run
        and bool(scope.get("zarr_path"))
        and _archive(scope["zarr_path"]) == archive
    )


def _task_summary(task: Mapping[str, object]) -> dict[str, object]:
    return {
        "task_id": str(task["task_id"]),
        "workflow_kind": str(task["workflow_kind"]),
        "title": str(task.get("title") or ""),
    }


def _ensure_reapproval_task(store, runtime, *, archive, zarr_path, run, check, apply_id, revision):
    """The open re-approval task for this version's outdated rows, created if needed.

    One task per (version, mask edit revision), so a retried Apply effect
    finds it again. An open re-approval task of an earlier revision with the
    same rows is kept; one with other rows is superseded by the new task.
    """
    rows = sorted(row.roi_idx for row in check.outdated_rows)
    recording_id = str(runtime.recording_id)
    task_id = f"{recording_id}-mask-reapproval-{run}-r{int(revision)}"
    existing = store.get_task(task_id)
    if existing is not None:
        return _task_summary(existing)
    open_tasks = [
        task for task in store.list_tasks(recording_id=recording_id)
        if is_reapproval_task(task, archive=archive, run=run)
        and str(task.get("state") or "") in OPEN_TASK_STATES
    ]
    for task in open_tasks:
        if sorted(int(v) for v in task["scope"].get("target_roi_indices") or ()) == rows:
            return _task_summary(task)
    mask_task = store.get_task(str(runtime.task_id)) or {}
    assignment = store.get_assignment(recording_id) or {}
    assigned_whole = str(assignment.get("status") or "") == "active"
    mask_run = f"refined_subject_masks_runs/{runtime.refined.run_name}"
    task = {
        "task_id": task_id,
        "recording_id": recording_id,
        "workflow_kind": "keypoints",
        "dataset_id": mask_task.get("dataset_id"),
        "zarr_use": mask_task.get("zarr_use"),
        "stage_group": "refined_keypoints_runs",
        "run_name": run,
        "title": f"Re-approve tail labels against corrected masks ({len(rows)} row(s))",
        "priority": REAPPROVAL_TASK_PRIORITY,
        "notes": (
            "The masks these labels were derived from were corrected, so training export "
            "refuses the version. Open each row, judge the points against the corrected mask "
            "outline, correct them if needed, then use 'Re-approve against corrected masks'. "
            "Ordinary approval does not make the version exportable."
        ),
        "scope": {
            "zarr_path": str(zarr_path),
            "refined_run": run,
            "include_all": True,
            "target_roi_indices": rows,
            "selector_eligible": False,
            "registry_activation": "deferred",
            "review_method": "manual",
            "review_intended_use": "training",
            TASK_SCOPE_KEY: {
                "source_mask_run": mask_run,
                "source_mask_edit_revision": int(revision),
                "source_mask_apply_id": str(apply_id),
                "source_mask_task_id": str(runtime.task_id),
                "outdated_channels": list(check.changed_channels),
            },
        },
    }
    previous = {}
    if open_tasks:
        previous = store.supersede_tasks(
            task_ids=[str(item["task_id"]) for item in open_tasks],
            user=runtime.user,
            reason="mask_reapproval_rows_changed",
            details={"replacing_task_id": task_id, "source_mask_apply_id": str(apply_id)},
        )
    try:
        created = store.upsert_task(
            **task,
            actor_user=runtime.user,
            task_assignee_user=None if assigned_whole else (str(runtime.user) or None),
        )
    except Exception:
        # As the successor path does: a replacement that was not created
        # must not leave the older task superseded.
        if previous:
            store.restore_superseded_tasks(
                previous_states=previous, user=runtime.user,
                reason="mask_reapproval_task_not_created",
            )
        raise
    return _task_summary(created)


NO_TASK_NOT_APPROVED = "not_approved_yet_reapprove_after_approval"
# How the Apply effect decided which rows are outdated (``comparison_path``).
EDITED_ROWS_PATH = "edited_rows"
FULL_PATH = "full"


def _open_task_rows(store: Any, *, recording_id: str, archive: str, run: str) -> set[int]:
    """Rows of the open re-approval tasks of one version."""
    rows: set[int] = set()
    for task in store.list_tasks(recording_id=str(recording_id)):
        if is_reapproval_task(task, archive=archive, run=run) and str(
            task.get("state") or ""
        ) in OPEN_TASK_STATES:
            rows.update(int(value) for value in task["scope"].get("target_roi_indices") or ())
    return rows


def apply_effect_mask_derivation(store: Any, root: Any, run: str, *, recording_id: str, archive: str):
    """The Apply effect's currency answer for one version, and how it was reached.

    Compares only candidate rows (``check_mask_derivation_rows``): rows with
    ``edit_applied`` in any compared editable run
    (``mask_derivation_edited_rows``) plus the rows of the version's open
    re-approval task. When that premise cannot be established the full
    check runs instead and the reason is kept. Returns ``(check, comparison)``
    where ``comparison`` is ``{comparison_path, candidate_row_count, row_count,
    fallback_reason}``. Only the Apply effect uses this; the editor, the
    re-approval POST and export use the full check, so a row this misses (a
    write that bypassed ``edit_applied``) is still found and required there.
    """
    pose = root[_keypoint_run_path(run)]
    rows_total = int(pose["keypoints_roi"].shape[0]) if "keypoints_roi" in pose else None
    edited, reason = mask_derivation_edited_rows(root, run)
    if edited is None:
        check = check_mask_derivation(root, run)
        return check, {
            "comparison_path": FULL_PATH,
            "candidate_row_count": rows_total,
            "row_count": rows_total,
            "fallback_reason": reason,
        }
    candidates = set(edited) | _open_task_rows(
        store, recording_id=recording_id, archive=archive, run=run
    )
    candidates = sorted(row for row in candidates if rows_total is None or 0 <= row < rows_total)
    check = check_mask_derivation_rows(root, run, candidates)
    return check, {
        "comparison_path": EDITED_ROWS_PATH,
        "candidate_row_count": len(candidates),
        "row_count": rows_total,
        "fallback_reason": None,
    }


def mask_reapproval_tasks_after_refused_refresh(
    store: Any, runtime: Any, *, apply_id: str, mask_revision: int
) -> list[dict[str, object]]:
    """Open re-approval tasks for approved versions a mask Apply left outdated; once per Apply.

    Covers every mask-derived keypoint version compared with the applied mask
    run that is outdated now, judged on candidate rows only
    (``apply_effect_mask_derivation``; each version entry records the
    comparison path, candidate and total row counts and any fallback
    reason). Re-approval keeps an existing approval, so only
    an approved version gets a task; an outdated version in any other review
    state gets none and is listed in the event's ``versions`` with
    ``task_opened: false`` and ``no_task_reason``: labeling goes on, the
    version is approved, and its outdated rows are then re-approved in the
    keypoint editor (regenerating it instead loses hand-placed points on a
    masks-head version). No task is opened at approval time. The answer is recorded as a
    ``TASK_OFFER_EVENT`` keyed by the Apply, so a retried effect returns it
    without creating anything. A runtime without an archive path has nothing
    to check. Returns the tasks opened.
    """
    zarr_path = getattr(runtime, "zarr_path", None)
    if store is None or not zarr_path:
        return []
    target = {"apply_id": str(apply_id)}
    recorded = store.get_event_for_target(
        task_id=str(runtime.task_id), event_type=TASK_OFFER_EVENT, target=target
    )
    if recorded is not None:
        return list((recorded.get("after") or {}).get("tasks") or [])
    archive = _archive(zarr_path)
    root = open_zarr_root(str(zarr_path), mode="r", use_consolidated=False)
    mask_run = f"refined_subject_masks_runs/{runtime.refined.run_name}"
    parent = root.get("refined_keypoints_runs")
    tasks, versions = [], []
    for name, pose in sorted(parent.groups()) if parent is not None else ():
        if pose.attrs.get("schema_id") not in MASK_DERIVED_SCHEMAS:
            continue
        if mask_run not in mask_derivation_compared_runs(root, name):
            continue
        check, comparison = apply_effect_mask_derivation(
            store, root, name, recording_id=runtime.recording_id, archive=archive
        )
        state = _review_state(pose.attrs)
        version = {
            "refined_run": name,
            "status": check.status,
            # From the comparison named in ``comparison_path`` (the task's
            # rows and, for a version not approved, the offered count).
            "outdated_row_count": len(check.outdated_rows),
            "review_state": state,
            "head_source": check.head_source,
            "task_opened": False,
            **comparison,
        }
        if check.status == OUTDATED and state != APPROVED:
            version["no_task_reason"] = NO_TASK_NOT_APPROVED
        elif check.status == OUTDATED:
            task = _ensure_reapproval_task(
                store, runtime, archive=archive, zarr_path=zarr_path, run=name, check=check,
                apply_id=apply_id, revision=mask_revision,
            )
            tasks.append(task)
            version.update(task_opened=True, task_id=task["task_id"])
        versions.append(version)
    store.record_event(
        task_id=runtime.task_id,
        recording_id=runtime.recording_id,
        user=runtime.user,
        event_type=TASK_OFFER_EVENT,
        target=target,
        after={
            "source_mask_run": mask_run,
            "mask_revision": int(mask_revision),
            "versions": versions,
            "tasks": tasks,
        },
    )
    return tasks


def _short_error(exc: Exception) -> str:
    """Exception class and message, path-redacted like labeler payloads, no traceback."""
    from .web_runtimes import _labeler_safe_error_details

    text = _labeler_safe_error_details(f"{type(exc).__name__}: {exc}") or type(exc).__name__
    return text[:_TASK_ERROR_MAX_CHARS]


def open_reapproval_tasks_after_refused_refresh(
    store: Any, runtime: Any, *, apply_id: str, mask_revision: int
) -> None:
    """``mask_reapproval_tasks_after_refused_refresh`` that cannot fail the mask Apply.

    Called from the Apply's derived effects (``_record_mask_head_refusal``,
    under the refined-run write lock, before the registry refresh and the
    effects receipt). Any ``Exception`` from the task work is recorded once
    per Apply as a ``TASK_ERROR_EVENT`` instead of propagating, so the Apply
    still completes. If recording the error fails too, it is logged.
    ``BaseException`` is not caught.

    Do not wait for a retry: because the error is swallowed, this Apply's
    effects are marked complete and are not run again. The tasks are opened by
    the next mask Apply on the run (a new Apply ID; its task covers every row
    outdated then), or by an administrator importing the task. No offer event
    is recorded on failure, so if this Apply's effect is ever run again it can
    still open them.
    """
    try:
        mask_reapproval_tasks_after_refused_refresh(
            store, runtime, apply_id=apply_id, mask_revision=mask_revision
        )
    except Exception as exc:
        reason = _short_error(exc)
        try:
            target = {"apply_id": str(apply_id)}
            if store.get_event_for_target(
                task_id=str(runtime.task_id), event_type=TASK_ERROR_EVENT, target=target
            ) is None:
                store.record_event(
                    task_id=runtime.task_id,
                    recording_id=runtime.recording_id,
                    user=runtime.user,
                    event_type=TASK_ERROR_EVENT,
                    target=target,
                    after={"error": reason, "mask_revision": int(mask_revision)},
                )
        except Exception:
            _LOG.exception(
                "Could not record that mask re-approval tasks failed for Apply %s: %s",
                apply_id, reason,
            )


def recorded_reapproval_offer(store: Any, *, task_id: str, apply_id: str) -> dict[str, object]:
    """Offer keys recorded for one Apply: tasks opened and outdated unapproved versions.

    ``tail_refresh_tasks`` lists the re-approval tasks;
    ``tail_refresh_outdated_unapproved`` the outdated versions that got no task
    because they are not approved. Each key is present only when non-empty.
    Without an offer event, a recorded task error is given as
    ``tail_refresh_reapproval_task_error``; once the tasks were opened the
    error is no longer shown.
    """
    target = {"apply_id": str(apply_id)}
    event = store.get_event_for_target(
        task_id=str(task_id), event_type=TASK_OFFER_EVENT, target=target
    )
    if event is None:
        error = store.get_event_for_target(
            task_id=str(task_id), event_type=TASK_ERROR_EVENT, target=target
        )
        reason = ((error or {}).get("after") or {}).get("error")
        return {"tail_refresh_reapproval_task_error": str(reason)} if reason else {}
    after = (event or {}).get("after") or {}
    out: dict[str, object] = {}
    tasks = list(after.get("tasks") or [])
    if tasks:
        out["tail_refresh_tasks"] = tasks
    unapproved = [
        {
            key: version.get(key)
            for key in ("refined_run", "review_state", "outdated_row_count", "head_source")
        }
        for version in after.get("versions") or ()
        if isinstance(version, Mapping) and version.get("no_task_reason") == NO_TASK_NOT_APPROVED
    ]
    if unapproved:
        out["tail_refresh_outdated_unapproved"] = unapproved
    return out
