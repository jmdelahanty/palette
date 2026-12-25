"""Turn a mask selection record into a labeling task manifest."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from fisheye.shared.subject_mask_seed_validity import MARKED_ABSENT_COMPONENTS

from .record import SELECTION_RECORD_SCHEMA_ID, validate_selection_record
from .task_split import split_rows_into_parts, split_task


def mask_task_manifest(
    record: Mapping[str, Any],
    *,
    record_path: str | Path,
    refined_run: str | None = None,
    priority: int = 0,
    parts: int = 1,
    assignees: list[str] | None = None,
    empty_seed_rows: Sequence[int] | None = None,
    empty_seed_priority: int = 70,
    rows_left_out: Sequence[int] | None = None,
    rows_left_out_reason: str | None = None,
) -> dict[str, Any]:
    """Return ``{"tasks": [...]}`` for ``labeling_work import-tasks``.

    The task limits the mask editor to the selected rows through
    ``scope.target_roi_indices``. That only works where labelers can edit the
    source in place, so a record made from a read-only analysis zarr is refused:
    its rows have to be copied into a review store first.

    ``parts`` splits the selection into that many row-disjoint tasks, keeping
    each whole swim bout in one task. ``assignees`` gives each part its own
    labeler, so several labelers can share the one store.

    ``empty_seed_rows`` are rows of the selection whose seed left this
    component empty and that nobody has drawn (store row numbers). When any is
    given, those rows become their own task, "Draw missing ...", at
    ``empty_seed_priority``, and the other rows keep the ordinary task, so the
    labeler meets the rows that need drawing first. The two tasks share no row
    and together hold the whole selection. Not combined with ``parts``.

    ``rows_left_out`` are rows of the selection that go into no task (store row
    numbers), for ``rows_left_out_reason``: rows whose crop pixels have no
    named format are not offered to a labeler, because a mask drawn on them
    could not be exported. Every task's note names them.
    """

    record = validate_selection_record(record)
    if record.get("label_kind") != "subject_mask":
        raise ValueError("This manifest builder only handles subject-mask records.")
    source = record["source"]
    if not source.get("editable"):
        raise ValueError(
            "The selection was made from a read-only analysis zarr. Labelers cannot "
            "edit it in place; copy the selected rows into a review store instead."
        )
    rows = [int(row["source_row"]) for row in record["rows"]]
    left_out = sorted({int(row) for row in rows_left_out or ()})
    unknown_left_out = [row for row in left_out if row not in set(rows)]
    if unknown_left_out:
        raise ValueError(f"Rows left out are not in the selection: {unknown_left_out[:10]}")
    if left_out:
        if not rows_left_out_reason:
            raise ValueError("rows_left_out needs rows_left_out_reason.")
        if parts != 1 or (assignees is not None and len(assignees) > 1):
            raise ValueError("Rows are not left out together with a split into parts.")
        rows = [row for row in rows if row not in set(left_out)]
        if not rows:
            raise ValueError("Every selected row is left out; there is no task to make.")
    left_out_note = (
        f"Not in this task: {len(left_out)} selected row(s) {left_out[:20]}"
        f"{' ...' if len(left_out) > 20 else ''}, {rows_left_out_reason}."
        if left_out else None
    )
    digest = str(record["selection_digest"])
    # Tasks are filed under the name labeling uses for the recording; a record
    # written before ``recording_name`` existed has only ``recording_id``.
    recording_id = str(source.get("recording_name") or source["recording_id"])
    component = str(record["component"])
    scope: dict[str, Any] = {
        "zarr_path": str(source["path"]),
        "subject_run": str(source["subject_run"]),
        "crop_run": str(source["crop_run"]),
        "component_name": component,
        "target_roi_indices": rows,
        "review_method": "manual",
        "review_intended_use": "training",
        "auto_advance_on_save": True,
        "selection": {
            "schema_id": SELECTION_RECORD_SCHEMA_ID,
            "record_path": str(Path(record_path).expanduser().resolve()),
            "selection_digest": digest,
        },
    }
    if refined_run:
        scope["refined_run"] = str(refined_run)
    safe_recording = re.sub(r"[^A-Za-z0-9_.-]+", "_", recording_id)
    task = {
        "task_id": f"mask-select-{safe_recording}-{component}-{digest[:12]}",
        "title": f"{component} masks · {len(rows)} selected rows · {recording_id}",
        "workflow_kind": "subject_mask_component",
        "component_name": component,
        "recording_id": recording_id,
        "zarr_use": "training",
        "stage_group": "refined_subject_masks_runs",
        "run_name": str(refined_run) if refined_run else None,
        "priority": int(priority),
        "scope": scope,
    }
    if left_out_note:
        task["notes"] = left_out_note
    if assignees is not None and parts != len(assignees):
        parts = len(assignees)
    if empty_seed_rows is not None:
        missing = sorted({int(row) for row in empty_seed_rows})
        if parts != 1:
            raise ValueError("The empty-seed split is not combined with a split into parts.")
        unknown = [row for row in missing if row not in set(rows)]
        if unknown:
            raise ValueError(f"Empty-seed rows are not in the selection: {unknown[:10]}")
        if missing:
            rest = [row for row in rows if row not in set(missing)]
            draw = dict(task)
            draw["task_id"] = f"{task['task_id']}-missing"
            draw["title"] = f"Draw missing {component} · {len(missing)} rows · {recording_id}"
            draw["priority"] = int(empty_seed_priority)
            draw["notes"] = (
                f"The model left {component} empty on these rows. Draw it, or mark it absent "
                "if the part cannot be seen; a row neither drawn nor marked absent is not "
                "used as a label."
                if component in MARKED_ABSENT_COMPONENTS else
                f"The model left {component} empty on these rows. Draw it; a row that is "
                "not drawn is not used as a label."
            )
            if left_out_note:
                draw["notes"] = f"{draw['notes']} {left_out_note}"
            draw["scope"] = {**scope, "target_roi_indices": missing}
            tasks = [draw]
            if rest:
                other = dict(task)
                other["task_id"] = f"{task['task_id']}-seeded"
                other["title"] = f"{component} masks · {len(rest)} seeded rows · {recording_id}"
                other["scope"] = {**scope, "target_roi_indices": rest}
                tasks.append(other)
            if assignees is not None:
                for item in tasks:
                    item["assignee_user"] = str(assignees[0])
            return {"tasks": tasks}
    selected = [int(row["source_row"]) for row in record["rows"]]
    groups = [
        [selected[position] for position in group if selected[position] not in set(left_out)]
        for group in split_rows_into_parts(record["rows"], parts)
    ]
    return {"tasks": split_task(task, groups, assignees=assignees)}
