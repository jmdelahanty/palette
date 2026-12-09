"""Readiness checks for completing a labeling task on a labeler's behalf.

The browser Complete button refuses a task while saved edits are unapplied, while
a detection task has frames without a decision, and while a subject-mask task's
component review status is unset (or Apply effects are still owed). Operator
completion paths (``labeling_work set-task-state`` and the admin task-state
route) must refuse in the same cases; this module evaluates those cases through
the same guard functions the browser endpoint uses, so the two cannot drift.

This module does not change task state. Callers that are ready call
``LabelingStore.update_task_state`` with :func:`operator_completion_details`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from .web_keypoint_checkpoints import count_unfinished_keypoint_checkpoint_edits
from .web_runtimes import (
    _detect_training_completion_guard,
    _get_detect_runtime,
    _get_subject_mask_runtime,
    _subject_mask_component_completion_guard,
)
from .web_subject_mask_apply_effects import completion_details

OPERATOR_COMPLETION_CONTRACT = "palette.labeling.operator_task_completion.v1"


@dataclass(frozen=True)
class TaskCompletionCheck:
    """Whether a task may be completed now, and why not when it may not."""

    task_id: str
    workflow_kind: str
    ready: bool
    error: str = ""
    details: str = ""
    required_action: str = ""
    unapplied_session_edit_count: int = 0
    guard: Mapping[str, object] | None = None
    completion_details: Mapping[str, object] | None = field(default=None)

    def as_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "workflow_kind": self.workflow_kind,
            "ready": self.ready,
            "error": self.error,
            "details": self.details,
            "required_action": self.required_action,
            "unapplied_session_edit_count": int(self.unapplied_session_edit_count),
            "guard": dict(self.guard) if isinstance(self.guard, Mapping) else None,
        }


def _operator_runtime_state(*, background_apply_effects: bool) -> Any:
    """A private runtime cache, so operator checks never reuse a labeler's runtime."""

    return SimpleNamespace(
        keypoint_sessions={},
        detect_sessions={},
        video_detect_sessions={},
        subject_mask_sessions={},
        config=SimpleNamespace(background_apply_effects=bool(background_apply_effects)),
    )


def _task_as_session(task: Mapping[str, object]) -> dict[str, object]:
    """The session fields the runtime builders read, taken from the task.

    A browser session's scope is its task's ``scope_json`` (``get_session`` joins
    it), so the runtime built here resolves the same Zarr, run, component and rows.
    """

    task_id = str(task.get("task_id") or "")
    scope = task.get("scope")
    return {
        "session_id": f"operator-completion-check:{task_id}",
        "task_id": task_id,
        "recording_id": str(task.get("recording_id") or ""),
        "user": str(task.get("assignee_user") or ""),
        "workflow_kind": str(task.get("workflow_kind") or ""),
        "component_name": task.get("component_name"),
        "scope": dict(scope) if isinstance(scope, Mapping) else {},
    }


def check_task_completion_ready(
    store: Any,
    task: Mapping[str, object],
    *,
    background_apply_effects: bool = False,
) -> TaskCompletionCheck:
    """Apply the browser Complete button's refusals to ``task``.

    ``background_apply_effects`` mirrors the server option of the same name. The
    CLI default (False) is the stricter choice: owed subject-mask Apply effects
    block completion instead of being allowed to finish afterwards.
    """

    task_id = str(task.get("task_id") or "")
    workflow_kind = str(task.get("workflow_kind") or "")
    if workflow_kind == "keypoints":
        unapplied = int(count_unfinished_keypoint_checkpoint_edits(store, task_id=task_id))
    else:
        unapplied = int(store.count_unapplied_session_checkpoints(task_id=task_id))
    if unapplied > 0:
        return TaskCompletionCheck(
            task_id=task_id,
            workflow_kind=workflow_kind,
            ready=False,
            error="unapplied_session_edits",
            details="Apply saved edits to Zarr before completing this task.",
            required_action="apply_saved_edits_to_zarr",
            unapplied_session_edit_count=unapplied,
        )

    session = _task_as_session(task)
    runtime_state = _operator_runtime_state(background_apply_effects=background_apply_effects)

    if workflow_kind == "detect_training":
        try:
            guard = _detect_training_completion_guard(_get_detect_runtime(runtime_state, session))
        except Exception as exc:
            return TaskCompletionCheck(
                task_id=task_id,
                workflow_kind=workflow_kind,
                ready=False,
                error="detect_frame_review_status_check_failed",
                details=str(exc),
            )
        if not bool(guard.get("ready")):
            return TaskCompletionCheck(
                task_id=task_id,
                workflow_kind=workflow_kind,
                ready=False,
                error="detect_frame_review_pending",
                details=(
                    "Every task frame must contain at least one detection or be explicitly "
                    "marked negative before completion."
                ),
                guard=guard,
            )
        return TaskCompletionCheck(task_id=task_id, workflow_kind=workflow_kind, ready=True, guard=guard)

    if workflow_kind == "subject_mask_component":
        try:
            guard = _subject_mask_component_completion_guard(
                _get_subject_mask_runtime(runtime_state, session),
                store=store,
            )
        except Exception as exc:
            return TaskCompletionCheck(
                task_id=task_id,
                workflow_kind=workflow_kind,
                ready=False,
                error="subject_mask_review_status_check_failed",
                details=str(exc),
            )
        if not bool(guard.get("ready")):
            reason = str(guard.get("not_ready_reason") or "component_review_pending")
            return TaskCompletionCheck(
                task_id=task_id,
                workflow_kind=workflow_kind,
                ready=False,
                error=reason,
                details=(
                    "Retry pending subject-mask Apply effects before completing this task."
                    if reason == "pending_apply_effects"
                    else "Set component review status before completing this subject-mask task."
                ),
                required_action=str(guard.get("required_action") or ""),
                guard=guard,
            )
        return TaskCompletionCheck(
            task_id=task_id,
            workflow_kind=workflow_kind,
            ready=True,
            guard=guard,
            completion_details=completion_details(guard),
        )

    return TaskCompletionCheck(task_id=task_id, workflow_kind=workflow_kind, ready=True)


def operator_completion_details(
    task: Mapping[str, object],
    check: TaskCompletionCheck,
    *,
    operator_user: str,
    completion_path: str,
    reason: str | None = None,
) -> dict[str, object]:
    """Fields recorded on the ``task_completed`` event of an operator completion."""

    details: dict[str, object] = {
        "operator_completion_contract": OPERATOR_COMPLETION_CONTRACT,
        "completed_by_operator": str(operator_user),
        "completed_on_behalf_of": str(task.get("assignee_user") or ""),
        "completion_path": str(completion_path),
    }
    if reason:
        details["operator_completion_reason"] = str(reason)
    if check.completion_details:
        details.update(dict(check.completion_details))
    return details
