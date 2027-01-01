"""Read-only history of applied label edits, from the labeling store's Apply receipts.

The labeling store keeps one row per (task, row, component) in
``labeling_session_checkpoints``: a later save of the same row replaces it,
whether or not the earlier save was applied. The history is in
``labeling_checkpoint_apply_receipts.checkpoints_json``, which holds a full
copy of every checkpoint as it was applied (mask pixels or keypoint row
state, user, revisions). This module lists those applied versions per row and
rebuilds the labels of a run as they were after a given Apply or at a given
time.

It opens the store with SQLite ``mode=ro`` and never opens a Zarr. ``rebuild``
writes three files into an output directory of the caller's choosing and
refuses a directory inside a ``.zarr`` tree. Every report carries ``limits``:
what the receipts do not hold.

Versions of a row are ordered by the time their Apply finished. The run's
``edit_revision`` is reported with each version, and a warning is raised when
it does not rise with time (a run recreated at the same path, or a copy of the
store).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .admin_inspect import _connect
from .web_responses import decode_uint8_payload
from .web_subject_mask_apply_state import component_row_sha256

HISTORY_SCHEMA = "palette.labeling_label_history.v1"
REBUILD_SCHEMA = "palette.labeling_label_rebuild.v1"
MASK_KIND = "subject_mask_component"
KEYPOINT_KIND = "keypoints"
APPLY_EVENT_TYPES = ("apply_subject_mask_session_checkpoints", "apply_keypoint_session_checkpoints")
# Receipts exist since store schema v7 (2026-09-19). Applies finished before
# that were copied into receipts from the latest-save table at the first start
# on v7, so a row applied twice before then kept only its last version.
RECEIPTS_INTRODUCED_UTC = "2026-09-19"

CHAIN_FIRST = "first_applied_version"
CHAIN_FOLLOWS = "follows_previous_applied_version"
CHAIN_DIFFERS = "base_differs_from_previous_applied_version"
CHAIN_NO_HASH = "no_base_hash_recorded"

LIMITS = (
    "Only applied saves are kept. A save replaced by a later save of the same row before Apply is gone.",
    "The mask a row's first applied edit started from is not in the store. It is the run's row in the Zarr at "
    "that time (the seed or model mask); its hash is recorded as base_sha256 only for saves made since 2026-10-07.",
    "Edits made outside the web app (scripts, compaction, tail refresh, another labeling store) are not recorded. "
    f"A version whose chain is {CHAIN_DIFFERS!r} shows the row changed between two Applies without a receipt.",
    "Direct keypoint saves (save_keypoints events, including delta saves on immutable bases), admin keypoint "
    "corrections and box saves are not in Apply receipts and are not listed here. They have task events only; "
    "immutable-base saves also have delta partitions in the Zarr.",
    f"Receipts were introduced on {RECEIPTS_INTRODUCED_UTC}. Earlier Applies were copied from the latest-save "
    "table, so a row applied more than once before then kept only its last version. An Apply whose receipt holds "
    "fewer rows than its Apply event counted is marked receipt_completeness 'fewer_than_apply_event'.",
    "Rows never applied through the web app are unknown to the store. A rebuild holds only rows with an applied "
    "version, plus keypoint rows whose first later Apply recorded the state it started from.",
)


class HistoryError(ValueError):
    """The request cannot be answered from this store."""


def _parse_utc(value: object) -> datetime:
    text = str(value or "").strip()
    if not text:
        raise HistoryError("A time is required.")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HistoryError(f"Not an ISO-8601 time: {text!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _norm_path(value: object) -> str:
    return os.path.normpath(str(value)) if value else ""


def _run_matches(target_run_path: str, wanted: str | None) -> bool:
    if not wanted:
        return True
    wanted = wanted.strip("/")
    return target_run_path == wanted or target_run_path.rsplit("/", 1)[-1] == wanted


def resolve_scope(
    conn: sqlite3.Connection, *, task_id: str | None = None, zarr_path: str | None = None, run: str | None = None
) -> dict[str, Any]:
    """The tasks whose receipts are read: one task, or every task on one training Zarr."""

    if bool(task_id) == bool(zarr_path):
        raise HistoryError("Give either a task id or a Zarr path.")
    tasks: dict[str, dict[str, Any]] = {}
    for row in conn.execute(
        "SELECT task_id, recording_id, workflow_kind, component_name, state, scope_json FROM labeling_tasks;"
    ):
        try:
            scope = json.loads(row["scope_json"] or "{}")
        except json.JSONDecodeError:
            scope = {}
        task_zarr = _norm_path(scope.get("zarr_path") if isinstance(scope, Mapping) else None)
        if (task_id and row["task_id"] == task_id) or (zarr_path and task_zarr == _norm_path(zarr_path)):
            tasks[str(row["task_id"])] = {
                "task_id": str(row["task_id"]), "recording_id": row["recording_id"],
                "workflow_kind": row["workflow_kind"], "component_name": row["component_name"],
                "state": row["state"], "zarr_path": task_zarr,
            }
    if not tasks:
        raise HistoryError(f"No task matches {'task id ' + task_id if task_id else 'Zarr ' + str(zarr_path)!r}.")
    return {"task_id": task_id, "zarr_path": _norm_path(zarr_path) if zarr_path else None, "run": run, "tasks": tasks}


def _apply_event_counts(conn: sqlite3.Connection, task_ids: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    marks = ", ".join("?" for _ in APPLY_EVENT_TYPES)
    for task_id in task_ids:
        for row in conn.execute(
            f"SELECT target_json, after_json FROM labeling_task_events WHERE task_id = ? AND event_type IN ({marks});",
            (task_id, *APPLY_EVENT_TYPES),
        ):
            try:
                after = json.loads(row["after_json"] or "{}")
                target = json.loads(row["target_json"] or "{}")
            except json.JSONDecodeError:
                continue
            if not isinstance(after, Mapping):
                continue
            apply_id = after.get("apply_id") or (target.get("apply_id") if isinstance(target, Mapping) else None)
            count = after.get("applied_checkpoint_count")
            if apply_id and isinstance(count, int) and not isinstance(count, bool):
                counts[str(apply_id)] = int(count)
    return counts


def _labels_and_hashes(entry: Mapping[str, Any]) -> tuple[object, str | None, str | None, object, str | None]:
    """(labels, label_sha256, base_sha256, row_identity, operation) of one applied checkpoint copy."""

    payload = entry.get("payload") if isinstance(entry.get("payload"), Mapping) else {}
    metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
    if entry.get("workflow_kind") == MASK_KIND:
        mask = (decode_uint8_payload(payload["mask"]) > 0).astype(np.uint8)
        return (
            mask, component_row_sha256(mask), metadata.get("base_component_sha256") or None,
            metadata.get("row_identity"), payload.get("payload_kind"),
        )
    binding = metadata.get("binding") if isinstance(metadata.get("binding"), Mapping) else {}
    intended = metadata.get("intended_row_state")
    labels = {
        "intended_row_state": intended if isinstance(intended, Mapping) else None,
        "expected_row_state": binding.get("expected_row_state"),
        "points": payload.get("points"),
    }
    return (
        labels, metadata.get("intended_row_state_sha256") or None, binding.get("expected_row_state_sha256") or None,
        binding.get("row_identity"), payload.get("operation"),
    )


def iter_applied_versions(
    conn: sqlite3.Connection, scope: Mapping[str, Any], *, roi_idx: int | None = None,
    component: str | None = None, with_labels: bool = False,
) -> Iterator[dict[str, Any]]:
    """Every applied checkpoint copy in scope, one receipt in memory at a time."""

    tasks = scope["tasks"]
    event_counts = _apply_event_counts(conn, list(tasks))
    for task_id, task in tasks.items():
        for receipt in conn.execute(
            """
            SELECT apply_id, component_name, applied_at_utc, edit_revision_before, edit_revision_after,
                   checkpoint_count, checkpoints_json
            FROM labeling_checkpoint_apply_receipts
            WHERE task_id = ? AND state = 'applied'
            ORDER BY applied_at_utc ASC, apply_id ASC;
            """,
            (task_id,),
        ):
            entries = json.loads(receipt["checkpoints_json"] or "[]")
            if not isinstance(entries, list):
                raise HistoryError(f"Apply receipt {receipt['apply_id']} does not hold a list of checkpoints.")
            event_count = event_counts.get(str(receipt["apply_id"]))
            if event_count is None:
                completeness = "no_apply_event"
            elif event_count == len(entries):
                completeness = "matches_apply_event"
            else:
                completeness = "fewer_than_apply_event"
            for entry in entries:
                if not isinstance(entry, Mapping) or entry.get("roi_idx") is None:
                    continue
                run_path = str(entry.get("target_run_path") or "")
                name = str(entry.get("component_name") or receipt["component_name"] or "")
                if not _run_matches(run_path, scope.get("run")):
                    continue
                if roi_idx is not None and int(entry["roi_idx"]) != int(roi_idx):
                    continue
                if component and name != component:
                    continue
                labels, label_sha, base_sha, row_identity, operation = _labels_and_hashes(entry)
                before = receipt["edit_revision_before"]
                after = receipt["edit_revision_after"]
                version = {
                    "zarr_path": task["zarr_path"], "target_run_path": run_path, "component_name": name,
                    "roi_idx": int(entry["roi_idx"]), "workflow_kind": entry.get("workflow_kind"),
                    "task_id": task_id, "recording_id": task["recording_id"],
                    "apply_id": str(receipt["apply_id"]), "applied_at_utc": receipt["applied_at_utc"],
                    "user": entry.get("user"), "checkpoint_id": entry.get("checkpoint_id"),
                    "edit_revision_before": entry.get("edit_revision_before") if before is None else before,
                    "edit_revision_after": entry.get("edit_revision_after") if after is None else after,
                    "operation": operation, "label_sha256": label_sha, "base_sha256": base_sha,
                    "snapshot_row_sha256": entry.get("snapshot_row_sha256"), "row_identity": row_identity,
                    "receipt_checkpoint_count": len(entries), "apply_event_checkpoint_count": event_count,
                    "receipt_completeness": completeness,
                }
                payload = entry.get("payload")
                if entry.get("workflow_kind") == MASK_KIND and isinstance(payload, Mapping) and payload.get("marked_absent") is True:
                    version["marked_absent"] = True  # the labeler marked the part absent (web_mask_absent)
                if with_labels:
                    version["labels"] = labels
                yield version


def _row_key(version: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (version["zarr_path"], version["target_run_path"], version["component_name"], int(version["roi_idx"]))


def _time_key(version: Mapping[str, Any]) -> tuple[datetime, int, str]:
    return (
        _parse_utc(version["applied_at_utc"]), int(version["edit_revision_after"] or 0), str(version["apply_id"]),
    )


def _number_and_chain(versions: list[dict[str, Any]]) -> list[str]:
    """Number one row's versions in time order and say how each follows the one before."""

    warnings = []
    versions.sort(key=_time_key)
    previous: dict[str, Any] | None = None
    for number, version in enumerate(versions, start=1):
        version["version"] = number
        if previous is None:
            version["chain"] = CHAIN_FIRST
        elif not version["base_sha256"] or not previous["label_sha256"]:
            version["chain"] = CHAIN_NO_HASH
        elif version["base_sha256"] == previous["label_sha256"]:
            version["chain"] = CHAIN_FOLLOWS
        else:
            version["chain"] = CHAIN_DIFFERS
        if previous is not None and int(version["edit_revision_after"] or 0) <= int(previous["edit_revision_after"] or 0):
            warnings.append(
                f"{version['target_run_path']} {version['component_name']} row {version['roi_idx']}: version "
                f"{number} has edit revision {version['edit_revision_after']}, not above version {number - 1}'s "
                f"{previous['edit_revision_after']}. The run may have been recreated; time order is used."
            )
        previous = version
    return warnings


def label_history(
    store_path: Path, *, task_id: str | None = None, zarr_path: str | None = None, run: str | None = None,
    roi_idx: int | None = None, component: str | None = None,
) -> dict[str, Any]:
    """Each row's applied versions, and the Applies they came from."""

    conn = _connect(Path(store_path))
    try:
        scope = resolve_scope(conn, task_id=task_id, zarr_path=zarr_path, run=run)
        rows: dict[tuple, list[dict[str, Any]]] = {}
        for version in iter_applied_versions(conn, scope, roi_idx=roi_idx, component=component):
            rows.setdefault(_row_key(version), []).append(version)
    finally:
        conn.close()
    warnings: list[str] = []
    applies: dict[str, dict[str, Any]] = {}
    out_rows = []
    for key in sorted(rows):
        versions = rows[key]
        warnings.extend(_number_and_chain(versions))
        for version in versions:
            apply = applies.setdefault(version["apply_id"], {
                "apply_id": version["apply_id"], "applied_at_utc": version["applied_at_utc"],
                "task_id": version["task_id"], "target_run_path": version["target_run_path"],
                "component_name": version["component_name"], "users": [],
                "edit_revision_before": version["edit_revision_before"],
                "edit_revision_after": version["edit_revision_after"], "rows_in_scope": 0,
                "receipt_checkpoint_count": version["receipt_checkpoint_count"],
                "apply_event_checkpoint_count": version["apply_event_checkpoint_count"],
                "receipt_completeness": version["receipt_completeness"],
            })
            apply["rows_in_scope"] += 1
            if version["user"] not in apply["users"]:
                apply["users"].append(version["user"])
        out_rows.append({
            "zarr_path": key[0], "target_run_path": key[1], "component_name": key[2], "roi_idx": key[3],
            "row_identity": versions[-1]["row_identity"], "version_count": len(versions),
            "versions": [
                {name: version[name] for name in (
                    "version", "apply_id", "applied_at_utc", "user", "task_id", "checkpoint_id",
                    "edit_revision_before", "edit_revision_after", "operation", "label_sha256", "base_sha256",
                    "chain", "receipt_completeness",
                )} | ({"marked_absent": True} if version.get("marked_absent") else {})
                for version in versions
            ],
        })
    apply_list = sorted(applies.values(), key=lambda item: (_parse_utc(item["applied_at_utc"]), item["apply_id"]))
    for apply in apply_list:
        if apply["receipt_completeness"] == "fewer_than_apply_event":
            warnings.append(
                f"Apply {apply['apply_id']} ({apply['applied_at_utc']}): the receipt holds "
                f"{apply['receipt_checkpoint_count']} rows but its Apply event counted "
                f"{apply['apply_event_checkpoint_count']}. The missing rows' versions from this Apply are lost."
            )
    return {
        "schema": HISTORY_SCHEMA, "store": str(store_path), "store_opened": "sqlite mode=ro",
        "scope": {
            "task_id": scope["task_id"], "zarr_path": scope["zarr_path"], "run": scope["run"],
            "roi_idx": roi_idx, "component": component, "tasks": sorted(scope["tasks"]),
        },
        "summary": {
            "rows": len(out_rows), "versions": sum(row["version_count"] for row in out_rows),
            "rows_with_more_than_one_version": sum(1 for row in out_rows if row["version_count"] > 1),
            "applies": len(apply_list),
        },
        "applies": apply_list, "rows": out_rows, "warnings": warnings, "limits": list(LIMITS),
    }


def _refuse_output_dir(output_dir: Path, overwrite: bool) -> None:
    resolved = Path(output_dir).resolve()
    if any(part.endswith(".zarr") for part in resolved.parts):
        raise HistoryError(f"Refusing to write inside a Zarr tree: {resolved}")
    if resolved.exists() and not resolved.is_dir():
        raise HistoryError(f"Output path is not a directory: {resolved}")
    if resolved.is_dir() and any(resolved.iterdir()) and not overwrite:
        raise HistoryError(f"Output directory is not empty (pass --overwrite to replace its files): {resolved}")


def _keypoint_points(state: object, fallback: object) -> object:
    fields = state.get("fields") if isinstance(state, Mapping) else None
    points = fields.get("keypoints_roi") if isinstance(fields, Mapping) else None
    return fallback if points is None else points


def rebuild_labels(
    store_path: Path, output_dir: Path, *, as_of_apply: str | None = None, as_of_time: str | None = None,
    task_id: str | None = None, zarr_path: str | None = None, run: str | None = None,
    component: str | None = None, overwrite: bool = False,
) -> dict[str, Any]:
    """Write the applied labels of one run as they were after an Apply, or at a time."""

    if bool(as_of_apply) == bool(as_of_time):
        raise HistoryError("Give either an Apply id or a time.")
    output_dir = Path(output_dir)
    _refuse_output_dir(output_dir, overwrite)
    conn = _connect(Path(store_path))
    try:
        scope = resolve_scope(conn, task_id=task_id, zarr_path=zarr_path, run=run)
        cutoff = _parse_utc(as_of_time) if as_of_time else None
        chosen: dict[tuple, dict[str, Any]] = {}
        later: dict[tuple, dict[str, Any]] = {}
        counts: dict[tuple, int] = {}
        pending: list[dict[str, Any]] = []
        runs: set[tuple[str, str]] = set()
        for version in iter_applied_versions(conn, scope, component=component, with_labels=True):
            runs.add((version["zarr_path"], version["target_run_path"]))
            if cutoff is None:
                if version["apply_id"] == as_of_apply:
                    cutoff = _parse_utc(version["applied_at_utc"])
                pending.append(version)
                continue
            pending.append(version)
            pending = _fold(pending, cutoff, chosen, later, counts)
        if cutoff is None:
            raise HistoryError(f"Apply {as_of_apply!r} has no applied rows in this scope.")
        _fold(pending, cutoff, chosen, later, counts)
    finally:
        conn.close()
    if len(runs) != 1:
        raise HistoryError(
            "A rebuild covers one run on one Zarr; this scope has "
            f"{sorted(run_path for _zarr, run_path in runs)}. Narrow it with --run."
        )
    (zarr, run_path), = runs

    arrays: dict[str, np.ndarray] = {}
    manifest_rows: list[dict[str, Any]] = []
    keypoint_states: list[dict[str, Any]] = []
    masks: dict[str, list[tuple[int, np.ndarray]]] = {}
    keypoints: list[tuple[int, object, str]] = []

    def describe(version: Mapping[str, Any], source: str) -> dict[str, Any]:
        return {
            "component_name": version["component_name"], "roi_idx": version["roi_idx"], "source": source,
            "version": counts.get(_row_key(version), 0) if source == "applied_version" else 0,
            "apply_id": version["apply_id"], "applied_at_utc": version["applied_at_utc"], "user": version["user"],
            "task_id": version["task_id"], "edit_revision_after": version["edit_revision_after"],
            "label_sha256": version["label_sha256"] if source == "applied_version" else version["base_sha256"],
            "row_identity": version["row_identity"],
        }

    for key in sorted(chosen):
        version = chosen[key]
        manifest_rows.append(describe(version, "applied_version"))
        if version["workflow_kind"] == MASK_KIND:
            masks.setdefault(version["component_name"], []).append((version["roi_idx"], version["labels"]))
        else:
            state = version["labels"]["intended_row_state"]
            keypoints.append((version["roi_idx"], _keypoint_points(state, version["labels"]["points"]), "applied_version"))
            keypoint_states.append({"roi_idx": version["roi_idx"], "source": "applied_version", "row_state": state})
    not_in_store = []
    for key in sorted(later):
        version = later[key]
        before = version["labels"].get("expected_row_state") if version["workflow_kind"] != MASK_KIND else None
        if before is None:
            not_in_store.append({
                "component_name": version["component_name"], "roi_idx": version["roi_idx"],
                "first_apply_id": version["apply_id"], "first_applied_at_utc": version["applied_at_utc"],
                "base_sha256": version["base_sha256"],
            })
            continue
        source = "state_before_first_later_apply"
        manifest_rows.append(describe(version, source))
        keypoints.append((version["roi_idx"], _keypoint_points(before, None), source))
        keypoint_states.append({"roi_idx": version["roi_idx"], "source": source, "row_state": before})

    for name, items in masks.items():
        shapes = {mask.shape for _roi, mask in items}
        if len(shapes) == 1:
            arrays[f"roi_idx__{name}"] = np.asarray([roi for roi, _mask in items], dtype=np.int64)
            arrays[f"masks__{name}"] = np.stack([mask for _roi, mask in items]).astype(np.uint8)
        else:
            for roi, mask in items:
                arrays[f"mask__{name}__{roi}"] = mask
    if keypoints:
        width = max((len(points) for _roi, points, _source in keypoints if points is not None), default=0)
        table = np.full((len(keypoints), width, 2), np.nan, dtype=np.float64)
        for index, (_roi, points, _source) in enumerate(keypoints):
            if points is not None and len(points):
                table[index, : len(points)] = np.asarray(points, dtype=np.float64).reshape(len(points), 2)
        arrays["keypoints_roi_idx"] = np.asarray([roi for roi, _points, _source in keypoints], dtype=np.int64)
        arrays["keypoints_roi"] = table
        arrays["keypoints_source"] = np.asarray([source for _roi, _points, source in keypoints])

    manifest = {
        "schema": REBUILD_SCHEMA, "store": str(store_path), "store_opened": "sqlite mode=ro",
        "as_of": {"apply_id": as_of_apply, "time_utc": cutoff.isoformat(), "requested_time": as_of_time},
        "zarr_path": zarr, "target_run_path": run_path,
        "scope": {"task_id": scope["task_id"], "component": component, "tasks": sorted(scope["tasks"])},
        "summary": {
            "rows_from_applied_versions": len(chosen),
            "keypoint_rows_from_state_before_first_later_apply": len(manifest_rows) - len(chosen),
            "rows_first_applied_later_not_in_store": len(not_in_store),
        },
        "files": {"labels": "labels.npz", "keypoint_row_states": "keypoint_row_states.jsonl" if keypoint_states else None},
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
        "rows": manifest_rows, "rows_first_applied_later_not_in_store": not_in_store, "limits": list(LIMITS),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "labels.npz", **arrays)
    states_path = output_dir / "keypoint_row_states.jsonl"
    if keypoint_states:
        states_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in keypoint_states))
    elif states_path.exists():
        states_path.unlink()
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _fold(
    pending: list[dict[str, Any]], cutoff: datetime, chosen: dict[tuple, dict[str, Any]],
    later: dict[tuple, dict[str, Any]], counts: dict[tuple, int],
) -> list[dict[str, Any]]:
    """Keep, per row, the last version at the cutoff and the first one after it."""

    for version in pending:
        key = _row_key(version)
        if _parse_utc(version["applied_at_utc"]) <= cutoff:
            counts[key] = counts.get(key, 0) + 1
            if key not in chosen or _time_key(version) >= _time_key(chosen[key]):
                chosen[key] = version
        elif key not in later or _time_key(version) < _time_key(later[key]):
            later[key] = version
    for key in chosen:
        later.pop(key, None)
    return []


def render_text(report: Mapping[str, Any]) -> str:
    lines = [
        f"Applied label versions from {report['store']} (opened read-only)",
        f"  rows {report['summary']['rows']}, versions {report['summary']['versions']}, rows with more than one "
        f"version {report['summary']['rows_with_more_than_one_version']}, Applies {report['summary']['applies']}",
        "", "Applies (oldest first):",
    ]
    for apply in report["applies"]:
        lines.append(
            f"  {apply['applied_at_utc']}  {apply['apply_id']}  {apply['component_name']}  "
            f"rev {apply['edit_revision_before']}->{apply['edit_revision_after']}  rows {apply['rows_in_scope']}  "
            f"by {','.join(str(user) for user in apply['users'])}  {apply['receipt_completeness']}"
        )
    lines += ["", "Rows:"]
    for row in report["rows"]:
        lines.append(f"  {row['target_run_path']}  {row['component_name']}  row {row['roi_idx']}")
        for version in row["versions"]:
            lines.append(
                f"    v{version['version']}  {version['applied_at_utc']}  Apply {version['apply_id']}  "
                f"by {version['user']}  rev {version['edit_revision_before']}->{version['edit_revision_after']}  "
                f"{version['chain']}" + ("  marked absent" if version.get("marked_absent") else "")
            )
    for title in ("warnings", "limits"):
        if report[title]:
            lines += ["", f"{title.capitalize()}:"] + [f"  - {item}" for item in report[title]]
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", type=Path, required=True, help="Labeling store SQLite file; opened read-only.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("versions", "List each row's applied versions."),
        ("rebuild", "Write the labels of one run as of an Apply or a time."),
    ):
        command = commands.add_parser(name, help=text)
        where = command.add_mutually_exclusive_group(required=True)
        where.add_argument("--task-id", help="One labeling task.")
        where.add_argument("--zarr", help="A training Zarr path: every task on it.")
        command.add_argument("--run", help="Target run path or bare run name.")
        command.add_argument("--component", help="Component name (a mask component, or 'keypoints').")
        if name == "versions":
            command.add_argument("--row", type=int, help="One row (roi_idx).")
            command.add_argument("--format", choices=("text", "json"), default="text")
        else:
            when = command.add_mutually_exclusive_group(required=True)
            when.add_argument("--as-of-apply", help="Apply id: the labels after that Apply finished.")
            when.add_argument("--as-of-time", help="ISO-8601 time; UTC when no offset is given.")
            command.add_argument("--output-dir", type=Path, required=True)
            command.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "versions":
            report = label_history(
                args.store, task_id=args.task_id, zarr_path=args.zarr, run=args.run, roi_idx=args.row,
                component=args.component,
            )
            sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n" if args.format == "json" else render_text(report))
            return 0
        manifest = rebuild_labels(
            args.store, args.output_dir, as_of_apply=args.as_of_apply, as_of_time=args.as_of_time,
            task_id=args.task_id, zarr_path=args.zarr, run=args.run, component=args.component,
            overwrite=args.overwrite,
        )
    except (HistoryError, sqlite3.Error) as exc:
        print(f"label_history: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: manifest[key] for key in ("as_of", "zarr_path", "target_run_path", "summary", "files")}, indent=2))
    print(f"Wrote {args.output_dir}/manifest.json; read its 'limits' before relying on the rebuild.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
