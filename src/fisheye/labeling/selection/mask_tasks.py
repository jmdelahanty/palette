"""Turn a mask selection record into a labeling task manifest."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from .record import SELECTION_RECORD_SCHEMA_ID, validate_selection_record


def mask_task_manifest(
    record: Mapping[str, Any],
    *,
    record_path: str | Path,
    refined_run: str | None = None,
    priority: int = 0,
) -> dict[str, Any]:
    """Return ``{"tasks": [...]}`` for ``labeling_work import-tasks``.

    The task limits the mask editor to the selected rows through
    ``scope.target_roi_indices``. That only works where labelers can edit the
    source in place, so a record made from a read-only analysis zarr is refused:
    its rows have to be copied into a review store first.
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
    digest = str(record["selection_digest"])
    recording_id = str(source["recording_id"])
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
    return {
        "tasks": [
            {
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
        ]
    }
