"""A keypoint edit applied to an approved version puts its review back to needs review.

An approved refined keypoint run may be used for training. When a labeler's
applied edit changes a stored row of such a run (a point moved, placed,
cleared or marked not visible), the approval no longer describes what is
stored, so the review state is set back to ``needs_review`` before the rows
are written. The same holds for a task that covers only some rows and whose
own recorded state is ``approved`` while the run is not yet approved: its
approval is withdrawn, so the run cannot become approved through row coverage
without that task being reviewed again.

The state is written through ``partial_task_review.apply_keypoint_review_status``,
the labeling app's one keypoint review write, so the task's scoped record and
the run's status change together. An ordinary status write drops a
``mask_reapproval`` record; that is intended here too.

An immutable base with review deltas is not covered: its saves never reach the
base, and the base cannot change review state in place.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from fisheye.shared.keypoint_review_state import APPROVED, KEYPOINT_REVIEW_STATUS_ATTR, NEEDS_REVIEW
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

REOPENED_STATE = NEEDS_REVIEW
REOPENED_METHOD = "reopened_by_keypoint_edit"
_REOPENED_ROW_LIMIT = 50


def changed_checkpoint_rows(
    checkpoints: Iterable[Mapping[str, object]],
    intended: Mapping[int, Mapping[str, object]],
) -> list[int]:
    """Rows whose intended stored state differs from the state the save was made on.

    A checkpoint without a recorded base row state counts as changed: the
    Apply refuses it after writing, and a refusal must not leave an approval
    standing over rows that were written.
    """

    from .web_keypoint_checkpoints import _checkpoint_metadata

    rows = []
    for checkpoint in checkpoints:
        roi_idx = int(checkpoint.get("roi_idx") or 0)
        binding = _checkpoint_metadata(checkpoint).get("binding")
        base = binding.get("expected_row_state") if isinstance(binding, Mapping) else None
        if not isinstance(base, Mapping) or canonical_json_sha256(base) != canonical_json_sha256(
            intended[roi_idx]
        ):
            rows.append(roi_idx)
    return sorted(set(rows))


def points_differ(before: object, after: object) -> bool:
    """Whether two point lists differ; an unplaced point (``None`` or NaN) equals another."""

    import numpy as np

    def as_array(points: object):
        rows = points if isinstance(points, (list, tuple)) else []
        try:
            return np.asarray(
                [[np.nan if value is None else float(value) for value in list(row)[:2]] for row in rows],
                dtype=np.float64,
            ).reshape(-1, 2)
        except (TypeError, ValueError):
            return None

    first, second = as_array(before), as_array(after)
    if first is None or second is None or first.shape != second.shape:
        return True
    return not np.array_equal(first, second, equal_nan=True)


def reopen_keypoint_review_after_edit(
    store,
    runtime,
    backend_module,
    *,
    changed_rows: Iterable[int],
    source: str,
    user: str | None = None,
) -> dict[str, object] | None:
    """Set the run (and a partial task's own record) back to needs review.

    ``runtime.review_session`` must be the session the rows are about to be
    written through, opened fresh under the archive lock, so an approval
    written by another process is seen. ``source`` names the edit in the
    review notes (``apply <id>``, ``admin correction``). Returns what was
    reopened, or ``None`` when no row changes or nothing was approved.
    """

    rows = sorted({int(row) for row in changed_rows})
    if not rows:
        return None
    from .partial_task_review import apply_keypoint_review_status, runtime_task_review_scope

    session = runtime.review_session
    if bool(getattr(session, "immutable_base", False)):
        return None
    held = session.refined.attrs.get(KEYPOINT_REVIEW_STATUS_ATTR)
    held = dict(held) if isinstance(held, Mapping) else {}
    run_state = str(held.get("state") or "") or None
    scoped = runtime_task_review_scope(store, runtime, workflow_kind="keypoints")
    task_state = str(scoped.get("state") or "") or None if scoped is not None else None
    if run_state != APPROVED and task_state != APPROVED:
        return None
    reviewer = str(user or getattr(runtime, "user", "") or "") or "unknown"
    apply_keypoint_review_status(
        store,
        runtime,
        backend_module,
        state=REOPENED_STATE,
        method=REOPENED_METHOD,
        intended_use=str(held.get("intended_use") or "") or None,
        reviewer=reviewer,
        notes=f"keypoint edit applied after approval ({source}, {len(rows)} row(s) changed)",
    )
    return {
        "state": REOPENED_STATE,
        "method": REOPENED_METHOD,
        "refined_run": str(session.refined_run),
        "run_state_before": run_state,
        "task_state_before": task_state,
        "approved_by": held.get("reviewer") if run_state == APPROVED else None,
        "approved_at_utc": held.get("timestamp_utc") if run_state == APPROVED else None,
        "changed_row_count": len(rows),
        "changed_rows": rows[:_REOPENED_ROW_LIMIT],
    }


__all__ = [
    "REOPENED_METHOD",
    "REOPENED_STATE",
    "changed_checkpoint_rows",
    "points_differ",
    "reopen_keypoint_review_after_edit",
]
