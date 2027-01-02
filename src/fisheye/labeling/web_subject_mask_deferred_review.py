"""Component review status for subject-mask tasks, including deferred requests.

While background Apply effects are owed on a mask run, the run lock is held
by the effects worker and review-status writes would wait on it.  A labeler
may still record a non-approval review state (``needs_review``): it is kept as
a durable task event and applied by the worker, under the run lock, once the
effects finish.  Approval stays gated on complete effects, because approval
certifies the derived products.

``apply_review_status_locked`` is the single writer used by the browser route
and by the worker.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

DEFERRED_REVIEW_EVENT = "subject_mask_review_status_deferred"
REVIEW_STATUS_EVENT = "set_review_status"
DEFERRABLE_REVIEW_STATES = frozenset({"needs_review"})
REOPENED_STATE = "needs_review"
REOPENED_METHOD = "reopened_by_mask_edit"
_REOPENED_ROW_LIMIT = 50


def _review_target(runtime) -> dict[str, str]:
    return {
        "component_name": str(runtime.component_name),
        "refined_run": str(runtime.refined.run_name),
    }


def pending_deferred_review(store, runtime) -> dict[str, object] | None:
    """The newest deferred review request not yet superseded by a written status."""

    if store is None:
        return None
    target = _review_target(runtime)
    deferred = store.get_event_for_target(
        task_id=str(runtime.task_id), event_type=DEFERRED_REVIEW_EVENT, target=target
    )
    if not deferred:
        return None
    written = store.get_event_for_target(
        task_id=str(runtime.task_id), event_type=REVIEW_STATUS_EVENT, target=target
    )
    if written and str(written.get("created_at_utc") or "") >= str(
        deferred.get("created_at_utc") or ""
    ):
        return None
    request = deferred.get("after")
    return dict(request) if isinstance(request, Mapping) else None


def record_deferred_review(store, runtime, *, user: str, request: Mapping[str, object]) -> dict[str, object]:
    """Durably record a review state to apply once owed effects complete."""

    state = str(request.get("state") or "")
    if state not in DEFERRABLE_REVIEW_STATES:
        raise ValueError(f"Review state {state!r} cannot be deferred past owed Apply effects.")
    payload = {**dict(request), "reviewer": user}
    store.record_event(
        task_id=runtime.task_id,
        recording_id=runtime.recording_id,
        user=user,
        event_type=DEFERRED_REVIEW_EVENT,
        target=_review_target(runtime),
        after=payload,
    )
    return payload


def apply_review_status_locked(
    store,
    runtime,
    *,
    user: str,
    request: Mapping[str, object],
    refresh_registry: Callable[..., bool],
    registry_scope: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Write one component review status; the caller holds the refined run lock.

    Returns the component payload, run payload, and the recorded audit event.
    For an approval from a task covering only some rows that the run cannot
    take yet, the payloads are the run's current ones and the event is the
    task's recorded review state.
    """

    from fisheye.tune import refined_subject_mask_review as review_mod

    from .partial_task_review import gate_review_request

    before_component_reviews = runtime.refined.group.attrs.get("component_review_statuses")
    before_run_review = runtime.refined.group.attrs.get("refined_subject_mask_review_status")
    # A task covering only some rows records its state first; approval reaches
    # the run only once every row's task is approved.
    scoped, notes = gate_review_request(
        store,
        runtime,
        workflow_kind="subject_mask_component",
        user=user,
        state=str(request["state"]),
        notes=str(request.get("notes") or runtime.review_notes or "").strip() or None,
    )
    if scoped is not None and not scoped.write_run_status:
        component_reviews = dict(before_component_reviews) if isinstance(before_component_reviews, Mapping) else {}
        held = component_reviews.get(runtime.component_name)
        return (
            dict(held) if isinstance(held, Mapping) else None,
            dict(before_run_review) if isinstance(before_run_review, Mapping) else None,
            dict(scoped.event or {}),
        )
    component_payload, run_payload = review_mod.apply_component_review_status(
        runtime.refined.parent,
        str(runtime.refined.run_name),
        runtime.refined.group,
        component_name=runtime.component_name,
        state=str(request["state"]),
        method=str(request.get("method") or runtime.review_method or "manual"),
        intended_use=str(request.get("intended_use") or runtime.review_intended_use or "training"),
        reviewer=user,
        notes=notes,
        zarr_path=runtime.zarr_path,
    )
    event = store.record_event(
        task_id=runtime.task_id,
        recording_id=runtime.recording_id,
        user=user,
        event_type=REVIEW_STATUS_EVENT,
        target=_review_target(runtime),
        before={
            "component_review_statuses": dict(before_component_reviews) if isinstance(before_component_reviews, Mapping) else None,
            "run_review_status": dict(before_run_review) if isinstance(before_run_review, Mapping) else None,
        },
        after={
            "component_review_status": component_payload,
            "run_review_status": run_payload,
        },
    )
    refresh_registry(
        store=store,
        task_id=runtime.task_id,
        recording_id=runtime.recording_id,
        user=user,
        workflow_kind="subject_mask_component",
        scope=registry_scope.get("scope") or {},
        zarr_path=runtime.zarr_path,
        dataset_id=registry_scope.get("dataset_id"),
        zarr_use=registry_scope.get("zarr_use"),
    )
    return component_payload, run_payload, event


def apply_pending_deferred_review_locked(
    store,
    runtime,
    *,
    refresh_registry: Callable[..., bool],
    registry_scope: Mapping[str, object],
) -> dict[str, object] | None:
    """Apply a deferred review request after effects complete (run lock held)."""

    request = pending_deferred_review(store, runtime)
    if request is None:
        return None
    component_payload, _run_payload, _event = apply_review_status_locked(
        store,
        runtime,
        user=str(request.get("reviewer") or ""),
        request=request,
        refresh_registry=refresh_registry,
        registry_scope=registry_scope,
    )
    return component_payload


__all__ = [
    "DEFERRABLE_REVIEW_STATES",
    "DEFERRED_REVIEW_EVENT",
    "apply_pending_deferred_review_locked",
    "apply_review_status_locked",
    "pending_deferred_review",
    "record_deferred_review",
]


def reopen_review_after_applied_edit(
    store,
    runtime,
    *,
    user: str,
    apply_id: str,
    changed_rows: list[int],
    refresh_registry: Callable[..., bool],
    registry_scope: Mapping[str, object],
) -> dict[str, object] | None:
    """Set an approved component back to ``needs_review`` when an Apply changes its rows.

    ``changed_rows`` are the rows whose pixels or absent mark the write
    changes, or that it makes count as labelled or stop counting
    (``web_subject_mask_apply_state.rows_the_apply_changes``).
    An approval certifies the pixels that were there when it was given; a
    review record holds no revision or digest, so after an edit the stored
    ``approved`` would be read by the export, the catalogue and the registry as
    covering pixels nobody approved. The caller holds the refined run lock and
    calls this *before* writing the pixels: a crash in between leaves an
    unedited component at ``needs_review``, never an edited one at ``approved``,
    and the retried Apply still sees the rows as changed.

    Reopens when the run's component is ``approved``, or when this task covers
    only some rows and its own recorded state is ``approved`` (its approval
    counts toward the run's). Written through ``apply_review_status_locked``,
    like a labeler's own ``needs_review``: the task event, the run status and
    the registry are updated together. Returns ``None`` when nothing changed
    or nothing was approved.
    """

    if not changed_rows:
        return None
    from .partial_task_review import runtime_task_review_scope

    reviews = runtime.refined.group.attrs.get("component_review_statuses")
    held = reviews.get(runtime.component_name) if isinstance(reviews, Mapping) else None
    held = dict(held) if isinstance(held, Mapping) else {}
    run_state = str(held.get("state") or "pending")
    scoped = runtime_task_review_scope(store, runtime, workflow_kind="subject_mask_component")
    task_state = str(scoped.get("state") or "pending") if scoped is not None else None
    if run_state != "approved" and task_state != "approved":
        return None
    rows = sorted(int(row) for row in changed_rows)
    apply_review_status_locked(
        store,
        runtime,
        user=user,
        request={
            "state": REOPENED_STATE,
            "method": REOPENED_METHOD,
            "intended_use": held.get("intended_use"),
            "notes": f"mask edit applied after approval (apply {apply_id}, {len(rows)} row(s) changed)",
        },
        refresh_registry=refresh_registry,
        registry_scope=registry_scope,
    )
    return {
        "component_name": str(runtime.component_name),
        "state": REOPENED_STATE,
        "run_state_before": run_state,
        "task_state_before": task_state,
        "approved_by": held.get("reviewer") if run_state == "approved" else None,
        "approved_at_utc": held.get("timestamp_utc") if run_state == "approved" else None,
        "changed_row_count": len(rows),
        "changed_rows": rows[:_REOPENED_ROW_LIMIT],
    }
