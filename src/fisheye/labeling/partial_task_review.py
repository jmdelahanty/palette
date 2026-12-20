"""Review status from a task that covers only some rows of a run.

A run's review status (``component_review_statuses`` on a refined subject-mask
run, ``keypoint_review_status`` on a refined keypoint run) is one value for
every row of the run.  When the rows of a run are split across several tasks,
one labeler's approval used to stamp the whole run approved, rows nobody had
looked at included.

A task is *partial* when its scope names rows (``target_roi_indices``, and for
keypoints also ``target_frames``) and those rows do not cover the run.  For a
partial task the labeler's state is recorded as a task event first.  Approval
then reaches the run only once every row of the run is covered by tasks on the
same run whose latest recorded state is ``approved``; until then the run's
status is left as it is.  Any other state (``needs_review``, ``rejected``,
``pending``) is still written to the run, as before: it never claims rows were
reviewed.

Tasks whose scope names no rows cover the whole run and keep the old path.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

SCOPED_REVIEW_EVENT = "scoped_review_status"
APPROVED_STATE = "approved"
_INACTIVE_TASK_STATES = frozenset({"superseded"})


def _int_values(value: object) -> list[int]:
    if value is None or isinstance(value, (str, bytes)):
        return []
    if not isinstance(value, Iterable):
        return []
    out: list[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def task_scope_rows(
    scope: Mapping[str, object] | None,
    *,
    total_rows: int,
    frame_indices: Sequence[int] | np.ndarray | None = None,
) -> frozenset[int] | None:
    """Rows of the run a task covers, or None when it covers the whole run.

    Mirrors the editors' row selection: ``target_roi_indices`` inside the run,
    plus, when ``frame_indices`` is given (keypoint runs), every row whose
    frame is in ``target_frames``.
    """

    scope = scope or {}
    total = int(total_rows)
    roi_values = _int_values(scope.get("target_roi_indices"))
    frame_values = _int_values(scope.get("target_frames")) if frame_indices is not None else []
    if not roi_values and not frame_values:
        return None
    rows = {idx for idx in roi_values if 0 <= idx < total}
    if frame_values:
        frames = np.asarray(frame_indices, dtype=np.int64).reshape(-1)[:total]
        rows.update(int(i) for i in np.flatnonzero(np.isin(frames, np.asarray(frame_values, dtype=np.int64))))
    if total > 0 and len(rows) >= total and rows.issuperset(range(total)):
        return None
    return frozenset(rows)


@dataclass(frozen=True)
class RunReviewTarget:
    """One run-level review status: the run, and the component for masks."""

    workflow_kind: str
    zarr_path: str
    run_name: str
    component_name: str | None = None

    def event_target(self) -> dict[str, object]:
        target: dict[str, object] = {"refined_run": self.run_name}
        if self.component_name is not None:
            target["component_name"] = self.component_name
        return target

    def matches(self, task: Mapping[str, object]) -> bool:
        scope = task.get("scope") if isinstance(task.get("scope"), Mapping) else {}
        if str(task.get("workflow_kind") or "") != self.workflow_kind:
            return False
        if str(scope.get("zarr_path") or "") != self.zarr_path:
            return False
        run = str(scope.get("refined_run") or task.get("run_name") or "")
        if run != self.run_name:
            return False
        if self.component_name is not None:
            component = str(scope.get("component_name") or task.get("component_name") or "")
            if component != self.component_name:
                return False
        return True


@dataclass(frozen=True)
class ScopedReviewOutcome:
    """What a partial task's review request did."""

    task_rows: int
    run_rows: int
    state: str
    rows_awaiting_approval: int
    write_run_status: bool
    approving_task_ids: tuple[str, ...] = ()
    event: Mapping[str, object] | None = None

    def payload(self) -> dict[str, object]:
        return {
            "state": self.state,
            "rows_in_task": self.task_rows,
            "rows_in_run": self.run_rows,
            "rows_awaiting_approval": self.rows_awaiting_approval,
            "run_status_written": self.write_run_status,
        }


def latest_scoped_state(store, *, task_id: str, target: RunReviewTarget) -> str | None:
    event = store.get_event_for_target(
        task_id=str(task_id), event_type=SCOPED_REVIEW_EVENT, target=target.event_target()
    )
    if not event:
        return None
    after = event.get("after")
    if not isinstance(after, Mapping):
        return None
    return str(after.get("state") or "") or None


def approved_coverage(
    store,
    *,
    recording_id: str,
    target: RunReviewTarget,
    total_rows: int,
    frame_indices: Sequence[int] | np.ndarray | None = None,
) -> tuple[frozenset[int], tuple[str, ...]]:
    """Rows covered by partial tasks on this run whose latest state is approved."""

    covered: set[int] = set()
    task_ids: list[str] = []
    for task in store.list_tasks(recording_id=str(recording_id), include_completed=True):
        if str(task.get("state") or "") in _INACTIVE_TASK_STATES or not target.matches(task):
            continue
        scope = task.get("scope") if isinstance(task.get("scope"), Mapping) else {}
        rows = task_scope_rows(scope, total_rows=total_rows, frame_indices=frame_indices)
        if rows is None:
            continue
        task_id = str(task.get("task_id") or "")
        if latest_scoped_state(store, task_id=task_id, target=target) != APPROVED_STATE:
            continue
        covered.update(rows)
        task_ids.append(task_id)
    return frozenset(covered), tuple(sorted(task_ids))


def task_review_scope_state(
    store,
    *,
    task_id: str,
    recording_id: str,
    scope: Mapping[str, object] | None,
    target: RunReviewTarget,
    total_rows: int,
    frame_indices: Sequence[int] | np.ndarray | None = None,
) -> dict[str, object] | None:
    """Editor state for a partial task; None for a task covering the whole run."""

    rows = task_scope_rows(scope, total_rows=total_rows, frame_indices=frame_indices)
    if rows is None or store is None:
        return None
    covered, _ = approved_coverage(
        store,
        recording_id=recording_id,
        target=target,
        total_rows=total_rows,
        frame_indices=frame_indices,
    )
    return {
        "state": latest_scoped_state(store, task_id=task_id, target=target) or "pending",
        "rows_in_task": len(rows),
        "rows_in_run": int(total_rows),
        "rows_awaiting_approval": int(total_rows) - len(covered & frozenset(range(int(total_rows)))),
    }


def record_scoped_review(
    store,
    *,
    task_id: str,
    recording_id: str,
    user: str,
    scope: Mapping[str, object] | None,
    target: RunReviewTarget,
    total_rows: int,
    state: str,
    frame_indices: Sequence[int] | np.ndarray | None = None,
) -> ScopedReviewOutcome | None:
    """Record a partial task's review state and say whether the run gets it.

    Returns None when the task covers the whole run: the caller writes the
    run status exactly as before and records nothing here.
    """

    rows = task_scope_rows(scope, total_rows=total_rows, frame_indices=frame_indices)
    if rows is None:
        return None
    event = store.record_event(
        task_id=str(task_id),
        recording_id=str(recording_id),
        user=str(user),
        event_type=SCOPED_REVIEW_EVENT,
        target=target.event_target(),
        after={"state": str(state), "rows_in_task": len(rows), "rows_in_run": int(total_rows)},
    )
    covered, task_ids = approved_coverage(
        store,
        recording_id=recording_id,
        target=target,
        total_rows=total_rows,
        frame_indices=frame_indices,
    )
    awaiting = int(total_rows) - len(covered & frozenset(range(int(total_rows))))
    if str(state) == APPROVED_STATE:
        write = awaiting == 0
    else:
        write = True
    return ScopedReviewOutcome(
        task_rows=len(rows),
        run_rows=int(total_rows),
        state=str(state),
        rows_awaiting_approval=awaiting,
        write_run_status=write,
        approving_task_ids=task_ids if str(state) == APPROVED_STATE else (),
        event=event,
    )


def mask_run_review(runtime, scope: Mapping[str, object]) -> tuple[RunReviewTarget, int, None]:
    """Target and row count for a subject-mask runtime (rows by roi index only)."""

    target = RunReviewTarget(
        workflow_kind="subject_mask_component",
        zarr_path=str(scope.get("zarr_path") or runtime.zarr_path),
        run_name=str(runtime.refined.run_name),
        component_name=str(runtime.component_name),
    )
    return target, int(runtime.refined.group["masks_roi"].shape[0]), None


def keypoint_run_review(runtime, scope: Mapping[str, object]) -> tuple[RunReviewTarget, int, np.ndarray]:
    """Target, row count and row frames for a keypoint runtime."""

    review_session = runtime.review_session
    frame_indices = np.asarray(review_session.frame_indices).reshape(-1)
    target = RunReviewTarget(
        workflow_kind="keypoints",
        zarr_path=str(scope.get("zarr_path") or review_session.zarr_path),
        run_name=str(review_session.refined_run),
    )
    return target, int(frame_indices.shape[0]), frame_indices


def _scope_names_rows(scope: Mapping[str, object], *, workflow_kind: str) -> bool:
    """Cheap check before touching the run: does the scope name any rows?"""

    if _int_values(scope.get("target_roi_indices")):
        return True
    return workflow_kind == "keypoints" and bool(_int_values(scope.get("target_frames")))


def task_scope_for(store, task_id: str) -> Mapping[str, object]:
    task = store.get_task(str(task_id)) if store is not None else None
    scope = task.get("scope") if isinstance(task, Mapping) else None
    return scope if isinstance(scope, Mapping) else {}


def runtime_task_review_scope(store, runtime, *, workflow_kind: str) -> dict[str, object] | None:
    """``task_review_scope`` for an editor state payload; None for whole-run tasks."""

    if store is None:
        return None
    scope = task_scope_for(store, runtime.task_id)
    if not _scope_names_rows(scope, workflow_kind=workflow_kind):
        return None
    resolve = mask_run_review if workflow_kind == "subject_mask_component" else keypoint_run_review
    target, total_rows, frame_indices = resolve(runtime, scope)
    return task_review_scope_state(
        store,
        task_id=str(runtime.task_id),
        recording_id=str(runtime.recording_id),
        scope=scope,
        target=target,
        total_rows=total_rows,
        frame_indices=frame_indices,
    )


def gate_review_request(
    store,
    runtime,
    *,
    workflow_kind: str,
    user: str,
    state: str,
    notes: str | None,
) -> tuple[ScopedReviewOutcome | None, str | None]:
    """Record a review request against the task's rows before any run write.

    Returns the outcome (None for a whole-run task) and the notes to write
    with the run status.  The caller must not write the run status when the
    outcome says ``write_run_status`` is false.
    """

    scope = task_scope_for(store, runtime.task_id)
    if not _scope_names_rows(scope, workflow_kind=workflow_kind):
        return None, notes
    resolve = mask_run_review if workflow_kind == "subject_mask_component" else keypoint_run_review
    target, total_rows, frame_indices = resolve(runtime, scope)
    outcome = record_scoped_review(
        store,
        task_id=str(runtime.task_id),
        recording_id=str(runtime.recording_id),
        user=user,
        scope=scope,
        target=target,
        total_rows=total_rows,
        state=state,
        frame_indices=frame_indices,
    )
    if outcome is not None and outcome.write_run_status and outcome.state == APPROVED_STATE:
        notes = approval_note(outcome, notes)
    return outcome, notes


def apply_keypoint_review_status(
    store,
    runtime,
    backend_module,
    *,
    state: str,
    method: str,
    intended_use: str | None,
    reviewer: str,
    notes: str | None,
) -> dict[str, object]:
    """The keypoint route's review write, held for a partial task's approval.

    A held approval returns the run's current status unchanged with
    ``changed`` false; everything else goes to ``backend_module``.
    """

    from fisheye.shared.keypoint_review_state import require_keypoint_review_state

    require_keypoint_review_state(state)
    outcome, notes = gate_review_request(
        store, runtime, workflow_kind="keypoints", user=reviewer, state=state, notes=notes
    )
    if outcome is not None and not outcome.write_run_status:
        current = runtime.review_session.refined.attrs.get("keypoint_review_status")
        return {
            "action": "apply_review_status",
            "changed": False,
            "review_status": dict(current) if isinstance(current, Mapping) else None,
            "task_review_scope": outcome.payload(),
        }
    return backend_module.apply_review_status(
        runtime.review_session,
        state=state,
        method=method,
        intended_use=intended_use,
        reviewer=reviewer,
        notes=notes,
    )


def approval_note(outcome: ScopedReviewOutcome, notes: str | None) -> str:
    """Notes for a run approval completed across several tasks."""

    joined = ", ".join(outcome.approving_task_ids)
    text = f"approved across {len(outcome.approving_task_ids)} tasks covering every row: {joined}"
    return f"{notes}; {text}" if notes else text


__all__ = [
    "APPROVED_STATE",
    "RunReviewTarget",
    "SCOPED_REVIEW_EVENT",
    "ScopedReviewOutcome",
    "approval_note",
    "apply_keypoint_review_status",
    "approved_coverage",
    "gate_review_request",
    "keypoint_run_review",
    "latest_scoped_state",
    "mask_run_review",
    "record_scoped_review",
    "runtime_task_review_scope",
    "task_review_scope_state",
    "task_scope_for",
    "task_scope_rows",
]
