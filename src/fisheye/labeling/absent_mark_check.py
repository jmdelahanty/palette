"""Read-only check of absent marks: Apply receipts against the training Zarr.

A labeler's absent mark (``fisheye.labeling.web_mask_absent``) is applied into
``refined_subject_masks_runs/<run>/marked_absent``. The Apply receipt keeps the
saved payload, mark included, so the two can be compared:

- ``receipt_marked_zarr_not``: the row's latest applied save carried the mark
  but the Zarr cell is False. This is what a server older than the mark leaves
  behind when it applies a marked save (it ignores the payload key), and what a
  later write outside the web app leaves.
- ``zarr_marked_receipt_not``: the Zarr cell is True but the row's latest
  applied save in this store did not carry the mark: the mark came from
  another store or another tool.
- ``unapplied_marked_saves``: saves that carry the mark and still wait to be
  applied (state ``active``, or ``applying`` after an interrupted Apply; a discarded save is not one). Apply them before
  rolling the servers back past the mark.

The store is opened with SQLite ``mode=ro`` and each Zarr read-only; nothing is
written. Exit status 0 when the two agree, 1 when a row differs, 2 on error.

    scripts/py -m fisheye.labeling.absent_mark_check --store STORE [--task-id T | --zarr Z] [--format json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fisheye.shared import subject_mask_seed_validity as seed_validity

from .admin_inspect import _connect
from .label_history import MASK_KIND, HistoryError, _norm_path, _time_key, iter_applied_versions
from .web_mask_absent import PAYLOAD_KEY

CHECK_SCHEMA = "palette.labeling_absent_mark_check.v1"


def _mask_tasks(conn: sqlite3.Connection, *, task_id: str | None, zarr_path: str | None) -> dict[str, dict[str, Any]]:
    """Every mask task on the Zarrs in scope.

    A task names its Zarr; the check then reads every task on that Zarr, because
    another task may have applied the same row later.
    """

    if task_id and zarr_path:
        raise HistoryError("Give a task id or a Zarr path, not both.")
    tasks: dict[str, dict[str, Any]] = {}
    for row in conn.execute(
        "SELECT task_id, recording_id, workflow_kind, component_name, state, scope_json FROM labeling_tasks "
        "WHERE workflow_kind = ?;",
        (MASK_KIND,),
    ):
        try:
            scope = json.loads(row["scope_json"] or "{}")
        except json.JSONDecodeError:
            scope = {}
        tasks[str(row["task_id"])] = {
            "task_id": str(row["task_id"]), "recording_id": row["recording_id"],
            "workflow_kind": row["workflow_kind"], "component_name": row["component_name"], "state": row["state"],
            "zarr_path": _norm_path(scope.get("zarr_path") if isinstance(scope, Mapping) else None),
        }
    wanted: str | None = None
    if task_id:
        if task_id not in tasks:
            raise HistoryError(f"No mask task has the id {task_id!r}.")
        wanted = tasks[task_id]["zarr_path"]
    elif zarr_path:
        wanted = _norm_path(zarr_path)
    if wanted is not None:
        tasks = {key: task for key, task in tasks.items() if task["zarr_path"] == wanted}
        if not tasks:
            raise HistoryError(f"No mask task is on the Zarr {wanted!r}.")
    return tasks


def _unapplied_marked_saves(conn: sqlite3.Connection, tasks: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    saves = []
    # json_extract reads the one key without loading the mask pixels into Python.
    for row in conn.execute(
        f"""
        SELECT task_id, roi_idx, component_name, user, state, updated_at_utc, checkpoint_id, target_run_path
        FROM labeling_session_checkpoints
        WHERE workflow_kind = ? AND state IN ('active', 'applying') AND json_extract(payload_json, '$.{PAYLOAD_KEY}') = 1
        ORDER BY task_id, roi_idx;
        """,
        (MASK_KIND,),
    ):
        if str(row["task_id"]) in tasks:
            saves.append({name: row[name] for name in row.keys()})
    return saves


def _zarr_cells(zarr_path: str, run_path: str, component: str, rows: Sequence[int]) -> list[bool]:
    from fisheye.shared.zarr_helpers import open_zarr_group_direct

    root = open_zarr_group_direct(Path(zarr_path), mode="r")
    return [bool(flag) for flag in seed_validity.marked_absent_cells(root[run_path], None, component, list(rows))]


def check_absent_marks(
    store_path: Path, *, task_id: str | None = None, zarr_path: str | None = None
) -> dict[str, Any]:
    conn = _connect(Path(store_path))
    try:
        tasks = _mask_tasks(conn, task_id=task_id, zarr_path=zarr_path)
        scope = {"task_id": None, "zarr_path": None, "run": None, "tasks": tasks}
        latest: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        for version in iter_applied_versions(conn, scope):
            if version["workflow_kind"] != MASK_KIND or not seed_validity_markable(version["component_name"]):
                continue
            key = (version["zarr_path"], version["target_run_path"], version["component_name"], int(version["roi_idx"]))
            if key not in latest or _time_key(version) > _time_key(latest[key]):
                latest[key] = version
        unapplied = _unapplied_marked_saves(conn, tasks)
    finally:
        conn.close()

    by_run: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = {}
    for (zarr, run, component, row), version in latest.items():
        by_run.setdefault((zarr, run, component), {})[row] = version
    receipt_marked_zarr_not: list[dict[str, Any]] = []
    zarr_marked_receipt_not: list[dict[str, Any]] = []
    unreadable: list[dict[str, str]] = []
    agreeing_marks = 0
    for (zarr, run, component), versions in sorted(by_run.items()):
        rows = sorted(versions)
        try:
            cells = _zarr_cells(zarr, run, component, rows)
        except Exception as exc:  # a store that moved or lost the run is reported, not fatal
            unreadable.append({"zarr_path": zarr, "target_run_path": run, "component_name": component, "error": str(exc)})
            continue
        for row, cell in zip(rows, cells):
            version = versions[row]
            receipt = bool(version.get("marked_absent"))
            if receipt and cell:
                agreeing_marks += 1
            elif receipt != cell:
                (receipt_marked_zarr_not if receipt else zarr_marked_receipt_not).append({
                    "zarr_path": zarr, "target_run_path": run, "component_name": component, "roi_idx": row,
                    "latest_apply_id": version["apply_id"], "applied_at_utc": version["applied_at_utc"],
                    "user": version["user"], "task_id": version["task_id"],
                })
    return {
        "schema": CHECK_SCHEMA, "store": str(store_path), "store_opened": "sqlite mode=ro",
        "scope": {"task_id": task_id, "zarr_path": _norm_path(zarr_path) if zarr_path else None, "tasks": len(tasks)},
        "summary": {
            "rows_with_an_applied_save": len(latest), "marks_in_receipt_and_zarr": agreeing_marks,
            "receipt_marked_zarr_not": len(receipt_marked_zarr_not),
            "zarr_marked_receipt_not": len(zarr_marked_receipt_not),
            "unapplied_marked_saves": len(unapplied), "unreadable_runs": len(unreadable),
        },
        "receipt_marked_zarr_not": receipt_marked_zarr_not, "zarr_marked_receipt_not": zarr_marked_receipt_not,
        "unapplied_marked_saves": unapplied, "unreadable_runs": unreadable,
        "limits": [
            "Only rows with an applied save in this store are compared. A Zarr mark on a row this store never "
            "applied is not seen.",
            "Only the components that can be marked are read.",
        ],
    }


def seed_validity_markable(component_name: object) -> bool:
    return str(component_name) in seed_validity.MARKED_ABSENT_COMPONENTS


def render_text(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        f"Absent marks, Apply receipts in {report['store']} (read-only) against the training Zarrs",
        f"  rows with an applied save {summary['rows_with_an_applied_save']}; marks in both "
        f"{summary['marks_in_receipt_and_zarr']}; in the receipt but not the Zarr "
        f"{summary['receipt_marked_zarr_not']}; in the Zarr but not the receipt {summary['zarr_marked_receipt_not']}; "
        f"marked saves not yet applied {summary['unapplied_marked_saves']}; unreadable runs {summary['unreadable_runs']}",
    ]
    for title in ("receipt_marked_zarr_not", "zarr_marked_receipt_not"):
        for item in report[title]:
            lines.append(
                f"  {title}: {item['zarr_path']} {item['target_run_path']} {item['component_name']} row "
                f"{item['roi_idx']} (Apply {item['latest_apply_id']}, {item['applied_at_utc']}, by {item['user']})"
            )
    for item in report["unapplied_marked_saves"]:
        lines.append(
            f"  unapplied marked save: task {item['task_id']} {item['component_name']} row {item['roi_idx']} "
            f"by {item['user']} ({item['state']}, {item['updated_at_utc']})"
        )
    for item in report["unreadable_runs"]:
        lines.append(f"  unreadable: {item['zarr_path']} {item['target_run_path']}: {item['error']}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", type=Path, required=True, help="Labeling store SQLite file; opened read-only.")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--task-id", help="One mask task; every task on its Zarr is read.")
    where.add_argument("--zarr", help="A training Zarr path. Default: every mask task in the store.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)
    try:
        report = check_absent_marks(args.store, task_id=args.task_id, zarr_path=args.zarr)
    except (HistoryError, sqlite3.Error) as exc:
        print(f"absent_mark_check: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n" if args.format == "json" else render_text(report))
    summary = report["summary"]
    return 1 if summary["receipt_marked_zarr_not"] or summary["zarr_marked_receipt_not"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
