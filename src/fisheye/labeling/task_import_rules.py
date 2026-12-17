"""Rules a task manifest must pass before any of it is imported.

Two tasks may share one store and run only if they cover different rows: that
is what lets several labelers work one recording without editing the same row.
A task may have its own labeler only on a recording that is not assigned whole
to someone. Both are checked for the whole manifest first, so a refused
manifest imports nothing.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .assignment_store import KEEP_TASK_ASSIGNEE, OPEN_TASK_STATES, LabelingStore

# Workflows whose task scope limits the rows a labeler can edit. Box tasks are
# left out: their saves are not safe for parallel work whatever the scopes are.
ROW_SCOPED_KINDS = ("subject_mask_component", "keypoints")
_ROW_KEYS = ("target_roi_indices", "target_frames")


def task_assignee_argument(row: Mapping[str, object]) -> object:
    """``upsert_task``'s ``task_assignee_user`` for one manifest row.

    A row without the field keeps whatever the task already has.
    """

    if "assignee_user" not in row:
        return KEEP_TASK_ASSIGNEE
    value = row["assignee_user"]
    return (str(value).strip() or None) if value is not None else None


def _scope(task: Mapping[str, object]) -> Mapping[str, object]:
    scope = task.get("scope")
    return scope if isinstance(scope, Mapping) else {}


def _target(task: Mapping[str, object]) -> tuple[str, str, str] | None:
    """(store, workflow, component) a task edits, or None if it has no store path."""

    kind = str(task.get("workflow_kind") or "")
    scope = _scope(task)
    zarr_path = str(scope.get("zarr_path") or "").strip()
    if kind not in ROW_SCOPED_KINDS or not zarr_path:
        return None
    component = ""
    if kind == "subject_mask_component":
        component = str(scope.get("component_name") or task.get("component_name") or "")
    return zarr_path, kind, component


def _run(task: Mapping[str, object]) -> str:
    return str(_scope(task).get("refined_run") or task.get("run_name") or "").strip()


def _rows(task: Mapping[str, object]) -> dict[str, frozenset[int]]:
    scope = _scope(task)
    result = {}
    for key in _ROW_KEYS:
        values = scope.get(key)
        if (
            isinstance(values, Sequence)
            and not isinstance(values, (str, bytes))
            and values
        ):
            result[key] = frozenset(int(value) for value in values)
    return result


def scope_overlap(
    first: Mapping[str, object], second: Mapping[str, object]
) -> dict[str, Any] | None:
    """Why two open tasks cannot both exist, or None if their rows are disjoint."""

    target = _target(first)
    if target is None or target != _target(second):
        return None
    run_a, run_b = _run(first), _run(second)
    # A task that names no run edits whichever run is current, so it can meet
    # any named run on the same store.
    if run_a and run_b and run_a != run_b:
        return None
    rows_a, rows_b = _rows(first), _rows(second)
    if not rows_a or not rows_b:
        return {"reason": "a task without a row scope covers every row"}
    shared_keys = [key for key in _ROW_KEYS if key in rows_a and key in rows_b]
    if not shared_keys:
        return {
            "reason": (
                "one task lists target_roi_indices and the other target_frames, "
                "so their rows cannot be compared"
            )
        }
    for key in shared_keys:
        shared = sorted(rows_a[key] & rows_b[key])
        if shared:
            return {
                "reason": f"both tasks list the same {key}",
                "shared_row_count": len(shared),
                "shared_rows_first": shared[:10],
            }
    return None


def task_import_refusals(
    store: LabelingStore, rows: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Every reason this manifest must not be imported. Empty means it may be."""

    from .web_assignment_validation import _active_assignee_user_issues

    refusals: list[dict[str, object]] = []
    manifest_ids = {str(row.get("task_id")) for row in rows}
    open_rows = [
        row for row in rows if str(row.get("state") or "pending") in OPEN_TASK_STATES
    ]
    stored = [
        task
        for task in store.list_tasks(include_completed=False)
        if str(task.get("state")) in OPEN_TASK_STATES
        and str(task.get("task_id")) not in manifest_ids
    ]
    for index, row in enumerate(open_rows):
        for other in [*open_rows[index + 1 :], *stored]:
            overlap = scope_overlap(row, other)
            if overlap is not None:
                refusals.append(
                    {
                        "code": "task_scope_overlap",
                        "task_id": row.get("task_id"),
                        "other_task_id": other.get("task_id"),
                        "other_task_is_in": (
                            "this manifest"
                            if str(other.get("task_id")) in manifest_ids
                            else "the store"
                        ),
                        **overlap,
                        "details": (
                            "Two open tasks on the same store, run and component must cover "
                            "different rows, so that two labelers never edit the same row."
                        ),
                    }
                )
    assigned = [row for row in rows if row.get("assignee_user")]
    for issue in _active_assignee_user_issues(store, assigned):
        refusals.append(
            {
                **issue,
                "task_id": next(
                    (
                        row.get("task_id")
                        for row in assigned
                        if str(row.get("assignee_user"))
                        == str(issue.get("assignee_user"))
                    ),
                    None,
                ),
            }
        )
    recording_owner = {
        str(a.get("recording_id")): str(a.get("assignee_user"))
        for a in store.list_assignments(status="active")
    }
    for row in assigned:
        owner = recording_owner.get(str(row.get("recording_id")))
        if owner is not None and str(row.get("state") or "pending") in OPEN_TASK_STATES:
            refusals.append(
                {
                    "code": "task_assignee_on_assigned_recording",
                    "task_id": row.get("task_id"),
                    "recording_id": row.get("recording_id"),
                    "recording_assignee_user": owner,
                    "assignee_user": row.get("assignee_user"),
                    "details": (
                        "This recording is assigned whole to one labeler. A recording is "
                        "either assigned whole or shared through per-task assignees, not both."
                    ),
                }
            )
    return refusals
