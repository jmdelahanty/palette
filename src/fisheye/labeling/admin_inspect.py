"""Read-only admin inspection of any labeler's work, applied and saved.

The editors open archives for writing and their runtimes may create editable
runs, so inspection never uses them. Here every Zarr open is ``mode="r"``,
the store is read through a read-only SQLite connection, and no session,
event or checkpoint is created: an operator can look at a task while its
labeler is working on it.

A row is ``applied`` when its latest checkpoint was applied, ``saved`` when it
has a checkpoint not yet applied (active or applying), and ``untouched`` when
no labeler checkpoint exists in this store.

Detect (``detect_training``) tasks have no checkpoints: the box editor writes
each save straight to the refined detect run and records a
``save_detect_bbox`` or ``mark_detect_frame_negative`` event. For them a row is
one review frame (``roi_idx`` is the ``raw_video/images_ds`` frame index), it is
``applied`` when such an event names that frame and ``untouched`` otherwise,
and it is never ``saved``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .task_assignee_sql import task_assignee_sql

SAVED_STATES = ("active", "applying")
INSPECTABLE_KINDS = ("subject_mask_component", "keypoints", "detect_training")
DETECT_EDIT_EVENTS = ("save_detect_bbox", "mark_detect_frame_negative")


class InspectError(ValueError):
    """The task or row cannot be inspected."""


def _connect(store_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(store_path)}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _task(conn: sqlite3.Connection, task_id: str) -> dict[str, Any]:
    row = conn.execute(
        f"""
        SELECT t.*, {task_assignee_sql(conn)} AS assignee_user FROM labeling_tasks t
        LEFT JOIN recording_assignments a ON a.recording_id = t.recording_id
        WHERE t.task_id = ?;
        """,
        (task_id,),
    ).fetchone()
    if row is None:
        raise InspectError(f"Unknown task_id: {task_id}")
    task = dict(row)
    task["scope"] = json.loads(task.get("scope_json") or "{}")
    return task


def _open_root(zarr_path: str):
    import zarr

    if not zarr_path:
        raise InspectError("Task scope has no zarr_path.")
    return zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)


def _mask_sources(task: Mapping[str, Any]):
    """Resolve, read-only, the refined mask run, component index and crop images."""

    scope = task["scope"]
    root = _open_root(str(scope.get("zarr_path") or ""))
    run_name = str(scope.get("refined_run") or "").strip()
    runs = root.get("refined_subject_masks_runs")
    if not run_name or runs is None or run_name not in runs:
        raise InspectError(f"refined_subject_masks_runs/{run_name or '<unset>'} not found.")
    run = runs[run_name]
    labels = [str(v) for v in (run.attrs.get("mask_labels") or [])]
    component = str(task.get("component_name") or scope.get("component_name") or "")
    if component not in labels:
        raise InspectError(f"Component {component!r} is not in {labels}.")
    # Same crop resolution as the mask editor: the task scope's crop_run, else
    # the source subject run's crop run from the review module's own loader
    # (which also checks that run's declared lineage). Read-only.
    from fisheye.tune import refined_subject_mask_review as review_mod

    crop_name = str(scope.get("crop_run") or "").strip()
    if not crop_name:
        try:
            source = review_mod._load_source_subject_mask_run(  # type: ignore[attr-defined]
                root, str(scope.get("subject_run") or "").strip() or None
            )
        except Exception as exc:
            raise InspectError(f"Could not resolve the source subject run: {exc}") from exc
        crop_name = str(source.crop_run or "")
    if not crop_name:
        raise InspectError("No crop run is declared for this mask run.")
    crops = root.get("crop_runs")
    if crops is None or crop_name not in crops or "roi_images" not in crops[crop_name]:
        raise InspectError(f"crop_runs/{crop_name}/roi_images not found.")
    images = crops[crop_name]["roi_images"]
    masks = run["masks_roi"]
    if int(images.shape[0]) != int(masks.shape[0]) or tuple(images.shape[1:3]) != tuple(masks.shape[2:4]):
        raise InspectError(f"Crop images {tuple(images.shape)} do not match masks {tuple(masks.shape)}.")
    return run, labels.index(component), images, run_name, crop_name


def _keypoint_sources(task: Mapping[str, Any]):
    from fisheye.tune import keypoint_review_backend as backend

    scope = task["scope"]
    _root, refined, crop, refined_run, crop_run = backend.resolve_latest_refined_and_crop(
        str(scope.get("zarr_path") or ""),
        refined_run=str(scope.get("refined_run") or "").strip() or None,
        crop_run=str(scope.get("crop_run") or "").strip() or None,
        mode="r",
    )
    return refined, crop, str(refined_run), str(crop_run)


def _detect_session(task: Mapping[str, Any]):
    """The box editor's own session resolution, opened read-only."""

    from fisheye.tune import detect_review_backend as backend

    scope = task["scope"]
    zarr_path = str(scope.get("zarr_path") or "").strip()
    if not zarr_path:
        raise InspectError("Task scope has no zarr_path.")
    targets = scope.get("target_frames")
    max_items = scope.get("max_items")
    try:
        return backend.resolve_review_context(
            zarr_path,
            refined_run=str(scope.get("refined_run") or "").strip() or None,
            include_all=bool(scope.get("include_all", False)),
            target_frames=list(targets) if isinstance(targets, list) else None,
            max_items=int(max_items) if max_items is not None and str(max_items).strip() else None,
            read_only=True,
        )
    except (RuntimeError, ValueError) as exc:
        raise InspectError(f"Could not open the detect review run: {exc}") from exc


def _detect_review_frames(session) -> list[int]:
    """Frame index (into ``raw_video/images_ds``) of each review position, in order."""

    rows = np.asarray(session.review_rows, dtype=np.int64).reshape(-1)
    if session.review_axis == "frame_instances":
        return [int(v) for v in rows]
    frames = np.asarray(session.payload["frame_indices"], dtype=np.int64).reshape(-1)
    return [int(frames[r]) for r in rows]


def _detect_edit_events(conn: sqlite3.Connection, task_id: str) -> dict[int, list[dict[str, Any]]]:
    """Box-editor events per frame, oldest first."""

    events: dict[int, list[dict[str, Any]]] = {}
    placeholders = ",".join("?" for _ in DETECT_EDIT_EVENTS)
    for row in conn.execute(
        f"""
        SELECT event_type, user, created_at_utc, target_json, before_json, after_json
        FROM labeling_task_events
        WHERE task_id = ? AND event_type IN ({placeholders})
        ORDER BY created_at_utc, event_id;
        """,
        (task_id, *DETECT_EDIT_EVENTS),
    ):
        target = json.loads(row["target_json"] or "{}")
        frame = target.get("frame_idx")
        if frame is None:
            continue
        events.setdefault(int(frame), []).append({
            "event_type": row["event_type"],
            "user": row["user"],
            "created_at_utc": row["created_at_utc"],
            "before": json.loads(row["before_json"] or "{}"),
            "after": json.loads(row["after_json"] or "{}"),
        })
    return events


def _detect_row_summary(frame: int, edits: Mapping[int, list[dict[str, Any]]]) -> dict[str, Any]:
    history = edits.get(int(frame)) or []
    last = history[-1] if history else None
    return {
        "roi_idx": int(frame),
        "status": "applied" if last else "untouched",
        "labeler": last["user"] if last else None,
        "saved_at_utc": last["created_at_utc"] if last else None,
        "applied_at_utc": last["created_at_utc"] if last else None,
    }


def _row_count(task: Mapping[str, Any]) -> int:
    if task["workflow_kind"] == "subject_mask_component":
        run, _idx, _images, _run, _crop = _mask_sources(task)
        return int(run["masks_roi"].shape[0])
    if task["workflow_kind"] == "keypoints":
        refined, _crop, _run, _crop_run = _keypoint_sources(task)
        return int(refined["keypoints_roi"].shape[0])
    raise InspectError(f"Inspection supports mask and keypoint tasks, not {task['workflow_kind']!r}.")


def _latest_checkpoints(conn: sqlite3.Connection, task_id: str, roi_idx: int | None = None):
    sql = """
        SELECT checkpoint_id, roi_idx, state, user, updated_at_utc, applied_at_utc, apply_id
        FROM labeling_session_checkpoints
        WHERE task_id = ? AND state != 'discarded'
    """
    params: list[object] = [task_id]
    if roi_idx is not None:
        sql += " AND roi_idx = ?"
        params.append(int(roi_idx))
    latest: dict[int, dict[str, Any]] = {}
    for row in conn.execute(sql + " ORDER BY updated_at_utc;", params):
        latest[int(row["roi_idx"])] = dict(row)
    return latest


def _status(checkpoint: Mapping[str, Any] | None) -> str:
    if checkpoint is None:
        return "untouched"
    return "saved" if checkpoint["state"] in SAVED_STATES else "applied"


def inspect_task(store_path: Path, task_id: str) -> dict[str, Any]:
    """Every row of one task with its applied/saved/untouched status."""

    conn = _connect(store_path)
    try:
        task = _task(conn, task_id)
        if task["workflow_kind"] == "detect_training":
            edits = _detect_edit_events(conn, task_id)
            listed = [_detect_row_summary(f, edits) for f in _detect_review_frames(_detect_session(task))]
            rows = []
        else:
            targets = task["scope"].get("target_roi_indices")
            rows = [int(v) for v in targets] if isinstance(targets, list) and targets else list(range(_row_count(task)))
            listed = []
        latest = _latest_checkpoints(conn, task_id)
        for roi in rows:
            checkpoint = latest.get(roi)
            listed.append({
                "roi_idx": roi,
                "status": _status(checkpoint),
                "labeler": checkpoint["user"] if checkpoint else None,
                "saved_at_utc": checkpoint["updated_at_utc"] if checkpoint else None,
                "applied_at_utc": checkpoint["applied_at_utc"] if checkpoint else None,
            })
        counts = {name: sum(1 for r in listed if r["status"] == name) for name in ("applied", "saved", "untouched")}
        return {
            "ok": True,
            "task_id": task_id,
            "title": task.get("title") or task_id,
            "recording_id": task.get("recording_id"),
            "workflow_kind": task.get("workflow_kind"),
            "component_name": task.get("component_name"),
            "state": task.get("state"),
            "assignee": task.get("assignee_user"),
            "counts": counts,
            "rows": listed,
        }
    finally:
        conn.close()


def inspect_row(store_path: Path, task_id: str, roi_idx: int) -> dict[str, Any]:
    """One row's crop image with its applied label and any saved, unapplied label."""

    from .web_responses import _raw_array_payload
    from .web_runtimes import _subject_mask_checkpoint_mask

    conn = _connect(store_path)
    try:
        task = _task(conn, task_id)
        roi_idx = int(roi_idx)
        payload_row = conn.execute(
            """
            SELECT state, user, updated_at_utc, payload_json FROM labeling_session_checkpoints
            WHERE task_id = ? AND roi_idx = ? AND state != 'discarded'
            ORDER BY updated_at_utc DESC LIMIT 1;
            """,
            (task_id, roi_idx),
        ).fetchone()
        checkpoint = dict(payload_row) if payload_row else None
        status = _status(checkpoint)
        saved_payload = json.loads(checkpoint["payload_json"]) if checkpoint and status == "saved" else None
        result: dict[str, Any] = {
            "ok": True, "task_id": task_id, "roi_idx": roi_idx, "status": status,
            "workflow_kind": task["workflow_kind"],
            "labeler": checkpoint["user"] if checkpoint else None,
            "saved_at_utc": checkpoint["updated_at_utc"] if checkpoint else None,
            "read_only": True,
        }
        if task["workflow_kind"] == "detect_training":
            return _inspect_detect_row(conn, task, task_id, roi_idx)
        if task["workflow_kind"] == "subject_mask_component":
            run, comp_idx, images, run_name, crop_name = _mask_sources(task)
            if not 0 <= roi_idx < int(run["masks_roi"].shape[0]):
                raise InspectError("roi_idx is out of range.")
            result.update({
                "component_name": task.get("component_name"),
                "refined_run": run_name, "crop_run": crop_name,
                "image": _raw_array_payload(np.asarray(images[roi_idx], dtype=np.uint8)),
                "applied_mask": _raw_array_payload((np.asarray(run["masks_roi"][roi_idx, comp_idx]) > 0).astype(np.uint8)),
                "saved_mask": (
                    _raw_array_payload(_subject_mask_checkpoint_mask({"payload": saved_payload}))
                    if saved_payload is not None else None
                ),
            })
        elif task["workflow_kind"] == "keypoints":
            refined, crop, run_name, crop_name = _keypoint_sources(task)
            if not 0 <= roi_idx < int(refined["keypoints_roi"].shape[0]):
                raise InspectError("roi_idx is out of range.")
            points = np.asarray(refined["keypoints_roi"][roi_idx], dtype=float)
            labels = [str(v) for v in (refined.attrs.get("keypoint_labels") or [])] or [
                str(i + 1) for i in range(int(points.shape[0]))
            ]
            result.update({
                "refined_run": run_name, "crop_run": crop_name, "labels": labels,
                "image": _raw_array_payload(np.asarray(crop["roi_images"][roi_idx], dtype=np.uint8)),
                "applied_points": [[float(x) if np.isfinite(x) else None, float(y) if np.isfinite(y) else None]
                                   for x, y in points],
                "saved_operation": (saved_payload or {}).get("operation") if saved_payload else None,
                "saved_points": (saved_payload or {}).get("points") if saved_payload else None,
            })
        else:
            raise InspectError(f"Inspection supports mask and keypoint tasks, not {task['workflow_kind']!r}.")
        return result
    finally:
        conn.close()


def _inspect_detect_row(conn: sqlite3.Connection, task: Mapping[str, Any], task_id: str, frame_idx: int) -> dict[str, Any]:
    """One review frame of a box task: image, current boxes, frame decision, edit history."""

    from fisheye.tune import detect_review_backend as backend

    session = _detect_session(task)
    frames = _detect_review_frames(session)
    if int(frame_idx) not in frames:
        raise InspectError(f"Frame {frame_idx} is not one of this task's review frames.")
    payload = dict(backend.load_frame_payload(session, position=frames.index(int(frame_idx))))
    history = _detect_edit_events(conn, task_id).get(int(frame_idx)) or []
    summary = _detect_row_summary(int(frame_idx), {int(frame_idx): history})
    saves = [e for e in history if e["event_type"] == "save_detect_bbox"]
    last_save = saves[-1]["after"] if saves else {}
    return {
        "ok": True, "task_id": task_id, "roi_idx": int(frame_idx), "status": summary["status"],
        "workflow_kind": "detect_training",
        "labeler": summary["labeler"], "saved_at_utc": summary["saved_at_utc"], "read_only": True,
        "refined_run": session.refined_run_name,
        "image": payload["frame_image"],
        "detections": payload.get("detections") or [],
        "bbox_norm_coordinate_space": payload.get("bbox_norm_coordinate_space"),
        "bbox_display_transform": payload.get("bbox_display_transform"),
        "frame_label_state": payload.get("frame_label_state"),
        "frame_label_reason": payload.get("frame_label_reason"),
        # The boxes as they were before the first labeler save on this frame:
        # the seed the labeler started from. None when the frame was never saved.
        "detections_before_edits": saves[0]["before"].get("detections") if saves else None,
        "last_save_change": {k: last_save.get(k) for k in ("added", "updated", "removed")} if saves else None,
        "edit_history": [
            {"event_type": e["event_type"], "user": e["user"], "created_at_utc": e["created_at_utc"]}
            for e in history
        ],
    }


def inspect_tasks(store_path: Path) -> dict[str, Any]:
    """Mask, keypoint and box tasks with labeler and applied/saved row counts."""

    conn = _connect(store_path)
    try:
        tasks = []
        for row in conn.execute(
            f"""
            SELECT t.task_id, t.title, t.recording_id, t.workflow_kind, t.component_name, t.state,
                   t.scope_json, {task_assignee_sql(conn)} AS assignee_user
            FROM labeling_tasks t LEFT JOIN recording_assignments a ON a.recording_id = t.recording_id
            WHERE t.workflow_kind IN ('subject_mask_component', 'keypoints', 'detect_training')
            ORDER BY assignee_user, t.recording_id, t.component_name;
            """
        ):
            scope = json.loads(row["scope_json"] or "{}")
            if row["workflow_kind"] == "detect_training":
                # Listing must stay cheap: count edited frames from events, without opening the zarr.
                edits = _detect_edit_events(conn, row["task_id"])
                statuses = ["applied"] * len(edits)
                labelers = sorted({e["user"] for history in edits.values() for e in history})
                targets = scope.get("target_frames")
            else:
                latest = _latest_checkpoints(conn, row["task_id"])
                statuses = [_status(c) for c in latest.values()]
                labelers = sorted({c["user"] for c in latest.values()})
                targets = scope.get("target_roi_indices")
            tasks.append({
                "task_id": row["task_id"],
                "title": row["title"] or row["task_id"],
                "recording_id": row["recording_id"],
                "workflow_kind": row["workflow_kind"],
                "component_name": row["component_name"],
                "state": row["state"],
                "assignee": row["assignee_user"],
                "applied_rows": statuses.count("applied"),
                "saved_rows": statuses.count("saved"),
                "row_total": len(targets) if isinstance(targets, list) and targets else None,
                "labelers": labelers,
            })
        return {"ok": True, "tasks": tasks}
    finally:
        conn.close()
