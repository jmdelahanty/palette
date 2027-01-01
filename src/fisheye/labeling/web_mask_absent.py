"""Mask editor side of the absent mark.

A labeler can say that an eye or the swim bladder cannot be seen on a row. An
empty mask alone does not say that: on a row whose seed was empty, an applied
empty mask leaves ``edit_applied`` False (the writer sets it to "differs from
the seed"), so the row stays unsupervised and looks like one nobody reviewed.

The mark travels as the optional checkpoint payload key ``marked_absent``:

- the save route accepts it only with an all-zero mask on a markable component;
- Apply checks it again and hands one flag per written row to the mask writer,
  which records it in ``refined_subject_masks_runs/<run>/marked_absent`` before
  the edit revision is stamped, so a retried Apply cannot lose it;
- every applied save sets the row's cell to that save's flag, so drawing on a
  marked row clears the mark;
- a task on a run that carries seed validity cannot be completed while one of
  its rows is neither seeded, drawn nor marked.

The store array, its writer argument and the validity rule
(``seed_valid | edit_applied | marked_absent``) are owned by
``fisheye.shared.subject_mask_seed_validity``.

Rollback: Apply ignores payload keys it does not know. Servers rolled back
past this module would apply a marked save as a plain empty mask. Apply every
unapplied marked save first (``fisheye.labeling.absent_mark_check`` lists them).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from fisheye.shared import subject_mask_seed_validity as seed_validity

PAYLOAD_KEY = "marked_absent"
NOT_READY_REASON = "rows_neither_drawn_nor_marked_absent"
REQUIRED_ACTION = "draw_or_mark_absent_then_apply"
_GUARD_ROW_LIMIT = 50


def markable(component_name: str) -> bool:
    return str(component_name) in seed_validity.MARKED_ABSENT_COMPONENTS


def _refuse_unless_allowed(component_name: str, mask: np.ndarray, *, where: str) -> None:
    if not markable(component_name):
        raise ValueError(f"{where}: {component_name} cannot be marked absent.")
    if bool(np.any(np.asarray(mask) > 0)):
        raise ValueError(
            f"{where}: a row can be marked absent only when its mask is empty. Erase the mask first."
        )


def save_fields(runtime, edited_mask: np.ndarray, requested: object) -> dict[str, object]:
    """Payload fields for one save; ``requested`` is the save body's ``marked_absent``."""

    if requested is None or requested is False:
        return {}
    if requested is not True:
        raise ValueError("marked_absent must be true or false.")
    _refuse_unless_allowed(runtime.component_name, edited_mask, where="save")
    return {PAYLOAD_KEY: True}


def checkpoint_flag(checkpoint: Mapping[str, object] | None) -> bool:
    payload = checkpoint.get("payload") if isinstance(checkpoint, Mapping) else None
    if not isinstance(payload, Mapping) or PAYLOAD_KEY not in payload:
        return False
    flag = payload[PAYLOAD_KEY]
    if not isinstance(flag, bool):
        raise ValueError(f"checkpoint {PAYLOAD_KEY} must be true or false.")
    return flag


def apply_row_flag(runtime, checkpoint: Mapping[str, object], *, roi_idx: int, edited_mask: np.ndarray) -> bool:
    """The flag Apply writes for one row, checked before any pixel is written."""

    flag = checkpoint_flag(checkpoint)
    if flag:
        _refuse_unless_allowed(runtime.component_name, edited_mask, where=f"Apply row {int(roi_idx)}")
    return flag


def writer_flags(flags: list[bool]) -> list[bool] | None:
    """What Apply passes to the mask writer.

    ``None`` when no written row is marked: the writer then clears the cells of
    the rows it writes if the array exists and never creates it.
    """

    return [bool(flag) for flag in flags] if any(flags) else None


def row_status(runtime, *, roi_idx: int, checkpoint: Mapping[str, object] | None) -> dict[str, object]:
    """What the editor shows for the open row.

    ``marked`` is what the next Apply would leave on this row: the unapplied
    save's flag when there is one, the store's cell otherwise.
    """

    can_mark = markable(runtime.component_name)
    applied = False
    if can_mark:
        applied = bool(
            seed_validity.marked_absent_cells(
                runtime.refined.group, None, runtime.component_name, [int(roi_idx)]
            )[0]
        )
    saved = checkpoint_flag(checkpoint) if checkpoint is not None else None
    return {
        "markable": can_mark,
        "applied": applied,
        "saved": saved,
        "marked": bool(saved) if saved is not None else applied,
    }


def unsupervised_rows(runtime) -> list[int]:
    """Task rows whose component is neither seeded, drawn (applied) nor marked absent.

    Empty for a run without seed validity and for a component that cannot be
    marked. Read from three ``(N, C)`` bool arrays, never from pixels: on a row
    with an invalid seed, an applied drawing is what sets ``edit_applied``.
    Cached per edit revision, because only Apply changes the terms.
    """

    if not markable(runtime.component_name):
        return []
    revision = runtime.refined.group.attrs.get("edit_revision")
    cached = getattr(runtime, "_absent_mark_unsupervised_rows", None)
    if cached is not None and cached[0] == revision:
        return list(cached[1])
    terms = seed_validity.refined_run_row_validity_terms(
        runtime.refined.group, None, [runtime.component_name]
    )
    rows: list[int] = []
    if terms is not None:
        valid = np.asarray(terms.valid, dtype=bool)[:, 0]
        rows = [int(row) for row in runtime.roi_indices.tolist() if not bool(valid[int(row)])]
    runtime._absent_mark_unsupervised_rows = (revision, tuple(rows))
    return rows


def completion_block(runtime) -> dict[str, object] | None:
    """Completion-guard fields while a task row is neither drawn nor marked, else ``None``."""

    rows = unsupervised_rows(runtime)
    if not rows:
        return None
    return {
        "not_ready_reason": NOT_READY_REASON,
        "required_action": REQUIRED_ACTION,
        "unlabelled_row_count": len(rows),
        "unlabelled_rows": rows[:_GUARD_ROW_LIMIT],
    }


def guard_details(guard: Mapping[str, object]) -> str:
    """The sentence a refused completion shows, for each reason the mask completion guard gives."""

    reason = str(guard.get("not_ready_reason") or "")
    if reason == "pending_apply_effects":
        return "Retry pending subject-mask Apply effects before completing this task."
    if reason != NOT_READY_REASON:
        return "Set component review status before completing this subject-mask task."
    rows = [int(row) for row in guard.get("unlabelled_rows") or []]
    count = int(guard.get("unlabelled_row_count") or len(rows))
    shown = ", ".join(str(row) for row in rows[:10]) + (", ..." if count > 10 else "")
    return (
        f"{count} row(s) have neither a drawn mask nor an absent mark (ROI {shown}). "
        "Draw the part or mark it absent on each, then Apply, before completing this task."
    )
