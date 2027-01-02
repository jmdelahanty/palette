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
- an empty mask saved without the mark on a marked row removes the mark only
  where that returns the row to "not labelled" (a run with seed validity and
  a row whose seed was empty: the empty mask equals the seed, no edit is
  applied, and completion is blocked again). Anywhere else it is refused: it
  would leave an empty row that counts as labelled and carries no mark, which
  is what the mark exists to prevent. There the mark is removed by drawing;
- a task on a run that carries seed validity cannot be completed while one of
  its rows is neither seeded, drawn nor marked;
- when the run's row validity cannot be read (``SeedValidityError``: a
  seed-derived run whose validity is missing or no longer matches its record)
  the editor still opens and shows why; the task cannot be completed until
  the run is repaired.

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
UNREADABLE_REASON = "row_validity_unreadable"
UNREADABLE_ACTION = "ask_an_administrator_to_repair_the_run"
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


def _stored_mark(runtime, roi_idx: int) -> bool:
    return bool(
        seed_validity.marked_absent_cells(runtime.refined.group, None, runtime.component_name, [int(roi_idx)])[0]
    )


def _unapplied_save(store, runtime, roi_idx: int) -> Mapping[str, object] | None:
    if store is None:
        return None
    for state in ("active", "applying"):
        checkpoint = store.get_session_checkpoint(
            task_id=runtime.task_id, roi_idx=int(roi_idx), component_name=runtime.component_name, state=state,
        )
        if checkpoint is not None:
            return checkpoint
    return None


def _refuse_unmark_that_leaves_a_labelled_empty_row(store, runtime, roi_idx: int) -> None:
    """Refuse an empty, unmarked save on a marked row unless it returns the row to "not labelled"."""

    name = runtime.component_name
    saved = _unapplied_save(store, runtime, roi_idx)
    marked = checkpoint_flag(saved) if saved is not None else _stored_mark(runtime, roi_idx)
    if not marked:
        return
    terms = seed_validity.refined_run_row_validity_terms(runtime.refined.group, None, [name])
    if terms is not None and not bool(np.asarray(terms.seed_valid, dtype=bool)[int(roi_idx), 0]):
        return  # the seed was empty: the row is not labelled again and completion waits for it
    raise ValueError(
        f"save: {name} is marked absent on this row. To remove the mark, draw {name} and save: an empty "
        "mask without the mark would leave an empty row that counts as labelled."
    )


def save_fields(
    runtime, edited_mask: np.ndarray, requested: object, *, store=None, roi_idx: int | None = None
) -> dict[str, object]:
    """Payload fields for one save; ``requested`` is the save body's ``marked_absent``.

    With ``roi_idx``, an empty mask without the mark on a marked row is
    checked first (``_refuse_unmark_that_leaves_a_labelled_empty_row``).
    """

    if requested is None or requested is False:
        if roi_idx is not None and markable(runtime.component_name) and not bool(np.any(np.asarray(edited_mask) > 0)):
            _refuse_unmark_that_leaves_a_labelled_empty_row(store, runtime, int(roi_idx))
        return {}
    if requested is not True:
        raise ValueError("marked_absent must be true or false.")
    _refuse_unless_allowed(runtime.component_name, edited_mask, where="save")
    return {PAYLOAD_KEY: True}


def event_fields(checkpoint: Mapping[str, object] | None) -> dict[str, object]:
    """What the save's audit event records: the flag, only when the save carries the mark."""

    return {PAYLOAD_KEY: True} if checkpoint_flag(checkpoint) else {}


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
    unreadable: str | None = None
    if can_mark:
        try:
            applied = _stored_mark(runtime, roi_idx)
        except seed_validity.SeedValidityError as exc:
            # The row still opens; the panel says why the stored mark is not shown.
            unreadable = str(exc)
    saved = checkpoint_flag(checkpoint) if checkpoint is not None else None
    return {
        "markable": can_mark,
        "applied": applied,
        "saved": saved,
        "marked": bool(saved) if saved is not None else applied,
        **({"unreadable": unreadable} if unreadable is not None else {}),
    }


def _unsupervised(runtime) -> tuple[list[int], str | None]:
    """(task rows neither seeded, drawn nor marked; why they cannot be told, or None)."""

    if not markable(runtime.component_name):
        return [], None
    revision = runtime.refined.group.attrs.get("edit_revision")
    cached = getattr(runtime, "_absent_mark_unsupervised_rows", None)
    if cached is not None and cached[0] == revision:
        return list(cached[1]), None
    try:
        terms = seed_validity.refined_run_row_validity_terms(
            runtime.refined.group, None, [runtime.component_name]
        )
    except seed_validity.SeedValidityError as exc:
        # Not kept: a repair of the run changes no edit revision.
        return [], str(exc)
    rows: list[int] = []
    if terms is not None:
        valid = np.asarray(terms.valid, dtype=bool)[:, 0]
        rows = [int(row) for row in runtime.roi_indices.tolist() if not bool(valid[int(row)])]
    runtime._absent_mark_unsupervised_rows = (revision, tuple(rows))
    return rows, None


def unsupervised_rows(runtime) -> list[int]:
    """Task rows whose component is neither seeded, drawn (applied) nor marked absent.

    Empty for a run without seed validity and for a component that cannot be
    marked. Read from three ``(N, C)`` bool arrays, never from pixels: on a row
    with an invalid seed, an applied drawing is what sets ``edit_applied``.
    Cached per edit revision, because only Apply changes the terms. Empty
    also when the run's row validity cannot be read; ``completion_block``
    then says so.
    """

    return _unsupervised(runtime)[0]


def completion_block(runtime) -> dict[str, object] | None:
    """Completion-guard fields while the task cannot be completed for its rows, else ``None``.

    Blocked while a task row is neither drawn nor marked, and while the run's
    row validity cannot be read (which rows those are is then not known).
    """

    rows, unreadable = _unsupervised(runtime)
    if unreadable is not None:
        return {
            "not_ready_reason": UNREADABLE_REASON,
            "required_action": UNREADABLE_ACTION,
            "row_validity_error": unreadable,
        }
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
    if reason == UNREADABLE_REASON:
        return (
            "Which rows of this task are drawn or marked absent cannot be read "
            f"({guard.get('row_validity_error')}). Ask an administrator: the task cannot be completed "
            "until the run is repaired."
        )
    if reason != NOT_READY_REASON:
        return "Set component review status before completing this subject-mask task."
    rows = [int(row) for row in guard.get("unlabelled_rows") or []]
    count = int(guard.get("unlabelled_row_count") or len(rows))
    shown = ", ".join(str(row) for row in rows[:10]) + (", ..." if count > 10 else "")
    return (
        f"{count} row(s) have neither a drawn mask nor an absent mark (ROI {shown}). "
        "Draw the part or mark it absent on each, then Apply, before completing this task."
    )
