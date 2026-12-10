"""Operator command: finish an unfinished keypoint Apply and re-save stale keypoint saves.

A keypoint save records the exact row it was made against, and Apply refuses a
save whose row has changed since ("Keypoint checkpoint base row changed."). When
a run's stored layout is repaired under saved-but-unapplied work (for example
its derived-metric arrays are widened to match its skeleton), every such save
is stale even though the labeler's points are still right.

This command acts for the task's assignee through the keypoint editor's own
routes, in a private session:

``--finish-apply``
    Retry the task's unfinished Apply under its own apply id, as the editor's
    retry does. The Apply's rows must now hold the state it intended.
``--resave``
    Save each unapplied row again with exactly what it was saved with: the
    same points, or the same row mark (no keypoints, detection issue, cleared
    failure label).
    The new save is bound to the row as it is now. Nothing is applied; the
    labeler applies as usual afterwards.

It is a dry run unless ``--execute`` is given. Executing backs up the store,
closes the assignee's open sessions on the task (they reopen it afterwards) and
records a ``rebase_stale_keypoint_saves`` event with the operator, the reason
and, per row, the old and new save ids.

Examples:

    scripts/py -m fisheye.labeling.rebase_stale_keypoint_saves \\
        --store ~/.palette/labeling_work.sqlite --task-id TASK --actor OPERATOR \\
        --reason "run widened to ten derived metrics" --finish-apply --resave [--execute]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from fisheye.labeling.admin_apply_on_behalf import _request, private_assignee_session
from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.store_backup import DEFAULT_BACKUP_DIR, backup_labeling_store

EVENT_TYPE = "rebase_stale_keypoint_saves"
# Row marks are saved through the editor's action route and carry no points.
MARK_OPERATIONS = ("mark_no_keypoints", "mark_detection_issue", "clear_failure_label")
RESAVED_OPERATIONS = ("replace_points", *MARK_OPERATIONS)


class RebaseRefused(RuntimeError):
    """The task is not in a state this command will act on."""


def _checkpoints(
    store: LabelingStore, task_id: str, state: str
) -> list[dict[str, Any]]:
    rows = store.conn.execute(
        """
        SELECT checkpoint_id, roi_idx, payload_json, metadata_json, created_at_utc
        FROM labeling_session_checkpoints
        WHERE task_id = ? AND workflow_kind = 'keypoints' AND state = ?
        ORDER BY roi_idx;
        """,
        (task_id, state),
    ).fetchall()
    return [
        {
            "checkpoint_id": str(row["checkpoint_id"]),
            "roi_idx": int(row["roi_idx"]),
            "payload": json.loads(row["payload_json"]),
            "metadata": json.loads(row["metadata_json"]),
            "created_at_utc": row["created_at_utc"],
        }
        for row in rows
    ]


def rebase_plan(store: LabelingStore, task_id: str) -> dict[str, Any]:
    """Read-only summary of the task's unapplied keypoint saves and unfinished Apply."""

    task = store.get_task(task_id)
    if task is None:
        raise RebaseRefused(f"Unknown task_id: {task_id}")
    if str(task.get("workflow_kind")) != "keypoints":
        raise RebaseRefused(f"Task {task_id} is not a keypoint task.")
    assignee = str(task.get("assignee_user") or "")
    if not assignee or str(task.get("assignment_status")) != "active":
        raise RebaseRefused(f"Task {task_id} has no active assignee.")
    receipts = [
        dict(row)
        for row in store.conn.execute(
            """
            SELECT apply_id, checkpoint_count, checkpoint_snapshot_sha256, claimed_at_utc
            FROM labeling_checkpoint_apply_receipts
            WHERE task_id = ? AND state = 'applying';
            """,
            (task_id,),
        )
    ]
    open_sessions = [
        dict(row)
        for row in store.conn.execute(
            "SELECT session_id, user, created_at_utc FROM labeling_sessions "
            "WHERE task_id = ? AND closed_at_utc IS NULL;",
            (task_id,),
        )
    ]
    active = _checkpoints(store, task_id, "active")
    return {
        "task_id": task_id,
        "recording_id": str(task.get("recording_id")),
        "assignee": assignee,
        "unfinished_applies": receipts,
        "applying_rows": [
            c["roi_idx"] for c in _checkpoints(store, task_id, "applying")
        ],
        "active_rows": [c["roi_idx"] for c in active],
        "active_operations": {
            operation: sum(
                str(c["payload"].get("operation")) == operation for c in active
            )
            for operation in sorted(
                {str(c["payload"].get("operation")) for c in active}
            )
        },
        "open_sessions": open_sessions,
    }


def _state(base: str) -> dict[str, Any]:
    status, out = _request(base, "/state")
    if status != 200:
        raise RebaseRefused(
            f"Editor state request failed ({status}): {out.get('details')}"
        )
    return out["state"]


def _finish_apply(base: str, receipt: dict[str, Any]) -> dict[str, Any]:
    state = _state(base)
    if str(state.get("resumable_apply_id") or "") != str(receipt["apply_id"]):
        raise RebaseRefused(
            "The editor does not offer this Apply for retry "
            f"(it offers {state.get('resumable_apply_id')!r})."
        )
    status, out = _request(
        base,
        "/apply",
        {
            "apply_id": receipt["apply_id"],
            "checkpoint_snapshot_sha256": receipt["checkpoint_snapshot_sha256"],
            "target_token": state["target_token"],
        },
    )
    if status != 200 or not (out.get("result") or {}).get("applied"):
        raise RebaseRefused(
            f"Retry of Apply {receipt['apply_id']} was refused ({status}): {out.get('details')}"
        )
    return {
        "apply_id": receipt["apply_id"],
        "applied_checkpoint_count": (out.get("result") or {}).get(
            "applied_checkpoint_count"
        ),
    }


def _points(checkpoint: dict[str, Any]) -> np.ndarray:
    fields = checkpoint["metadata"]["intended_row_state"]["fields"]

    def number(value: object) -> float:
        return (
            float("nan") if value is None or isinstance(value, dict) else float(value)
        )  # type: ignore[arg-type]

    return np.asarray([[number(v) for v in point] for point in fields["keypoints_roi"]])


def _require_resavable(saves: Sequence[dict[str, Any]]) -> None:
    """Refuse the whole run, before any step, if one save cannot be re-saved."""

    for save in saves:
        operation = str(save["payload"].get("operation"))
        if operation not in RESAVED_OPERATIONS:
            raise RebaseRefused(
                f"Row {save['roi_idx']} was saved with operation {operation!r}, "
                "which this command does not re-save."
            )


def _resave(base: str, store: LabelingStore, task_id: str) -> list[dict[str, Any]]:
    done: list[dict[str, Any]] = []
    saves = _checkpoints(store, task_id, "active")
    _require_resavable(saves)
    for old in saves:
        operation = str(old["payload"].get("operation"))
        status, nav = _request(base, "/nav", {"position": old["roi_idx"]})
        current = (nav.get("state") or {}).get("current") or {}
        if status != 200 or int(current.get("roi_idx", -1)) != old["roi_idx"]:
            raise RebaseRefused(
                f"Could not open row {old['roi_idx']} in the editor ({status}): {nav.get('details')}"
            )
        # advance stays off: with it on, the editor moves to the next row, and
        # reports that row's still-stale save as the result of this one.
        token = nav["state"]["target_token"]
        if operation == "replace_points":
            status, out = _request(
                base,
                "/save",
                {
                    "points": old["payload"]["points"],
                    "target_token": token,
                    "advance": False,
                },
            )
        else:
            status, out = _request(
                base,
                "/action",
                {"action": operation, "target_token": token, "advance": False},
            )
        if status != 200:
            raise RebaseRefused(
                f"Re-save of row {old['roi_idx']} was refused ({status}): {out.get('details')}"
            )
        new = next(
            c
            for c in _checkpoints(store, task_id, "active")
            if c["roi_idx"] == old["roi_idx"]
        )
        if str(new["payload"].get("operation")) != operation or not np.allclose(
            _points(new), _points(old), rtol=0, atol=1e-9, equal_nan=True
        ):
            raise RebaseRefused(
                f"Row {old['roi_idx']}: the re-saved row differs from the saved one."
            )
        binding = lambda c: c["metadata"]["binding"]["expected_row_state_sha256"]  # noqa: E731
        done.append(
            {
                "roi_idx": old["roi_idx"],
                "operation": operation,
                "old_checkpoint_id": old["checkpoint_id"],
                "old_saved_at_utc": old["created_at_utc"],
                "new_checkpoint_id": new["checkpoint_id"],
                "base_changed": binding(new) != binding(old),
            }
        )
    return done


def rebase(
    store_path: Path,
    task_id: str,
    *,
    actor: str,
    reason: str,
    finish_apply: bool,
    resave: bool,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the requested steps for the task's assignee and record them."""

    store = LabelingStore(store_path)
    try:
        plan = rebase_plan(store, task_id)
        receipts = plan["unfinished_applies"]
        if finish_apply and len(receipts) != 1:
            raise RebaseRefused(
                f"Expected one unfinished Apply, found {len(receipts)}."
            )
        if resave and receipts and not finish_apply:
            raise RebaseRefused("Finish the unfinished Apply first (--finish-apply).")
        if resave:
            _require_resavable(_checkpoints(store, task_id, "active"))
        backup = backup_labeling_store(
            store_path, backup_dir or DEFAULT_BACKUP_DIR, label=Path(store_path).stem
        )
        result: dict[str, Any] = {"backup": str(backup), "plan": plan}
        with private_assignee_session(
            store,
            Path(store_path),
            task_id,
            assignee=plan["assignee"],
            actor=actor,
            client_label=f"{EVENT_TYPE}:{actor}",
        ) as (mask_base, session_id):
            base = mask_base.removesuffix("/subject-mask") + "/keypoints"
            if finish_apply:
                result["finished_apply"] = _finish_apply(base, receipts[0])
            if resave:
                result["resaved"] = _resave(base, store, task_id)
        store.record_event(
            task_id=task_id,
            recording_id=plan["recording_id"],
            user=actor,
            event_type=EVENT_TYPE,
            target={"task_id": task_id, "on_behalf_of": plan["assignee"]},
            before={
                "unfinished_applies": [r["apply_id"] for r in receipts],
                "active_rows": plan["active_rows"],
            },
            after={
                "reason": reason,
                "session_id": session_id,
                "finished_apply": result.get("finished_apply"),
                "resaved": result.get("resaved", []),
                "store_backup": str(backup),
            },
        )
        return result
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--task-id", required=True)
    parser.add_argument(
        "--actor", required=True, help="The operator running this command."
    )
    parser.add_argument("--reason", required=True, help="Why the saves are stale.")
    parser.add_argument("--finish-apply", action="store_true")
    parser.add_argument("--resave", action="store_true")
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument(
        "--execute", action="store_true", help="Act; the default is a dry run."
    )
    args = parser.parse_args(argv)
    if not (args.finish_apply or args.resave):
        parser.error("Choose --finish-apply, --resave, or both.")
    try:
        if not args.execute:
            store = LabelingStore(args.store)
            try:
                plan = rebase_plan(store, args.task_id)
            finally:
                store.close()
            print(json.dumps({"dry_run": True, "plan": plan}, indent=1, default=str))
            return 0
        result = rebase(
            args.store,
            args.task_id,
            actor=args.actor,
            reason=args.reason,
            finish_apply=args.finish_apply,
            resave=args.resave,
            backup_dir=args.backup_dir,
        )
    except RebaseRefused as exc:
        print(json.dumps({"ok": False, "refused": str(exc)}, indent=1))
        return 2
    print(json.dumps({"ok": True, **result}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
