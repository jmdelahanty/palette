#!/usr/bin/env python3
"""Check whether the sources of a merged training export still hold what was exported.

A merged export records, per source store, the runs it read, their edit
revisions, a digest of the label values it read and a digest of the image rows
it read (``training_export["source_run_digests"]``, see
``fisheye.shared.training_export_source_digest``). This command re-reads each
source at the recorded rows and compares.

Read-only: the export and every source store are opened with mode ``r``;
nothing is written and no registry is opened or imported.

Exit codes: 0 every source is unchanged; 1 at least one source changed or is
missing; 2 the export carries no record (it predates the record, nothing can
be said), the record is malformed, or the export cannot be opened.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.training_export_source_digest import (
    COMPONENT_REVIEW_STATES_KEY,
    PARTS,
    ROWS_SELECTED,
    SOURCE_RUN_DIGESTS_KEY,
    SourceDigestError,
    component_review_states,
    recompute_source_part,
    run_reference_for_arrays,
    store_node,
    validate_source_run_digests,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct

REPORT_SCHEMA = "palette.training_export_source_digest_check.v1"
EXIT_UNCHANGED = 0
EXIT_CHANGED = 1
EXIT_NO_RECORD = 2
STATUS_UNCHANGED = "unchanged"
STATUS_STORE_MISSING = "source_store_missing"
STATUS_RUN_MISSING = "source_run_missing"
_CHANGED_STATUS = {
    (False, False): STATUS_UNCHANGED,
    (True, False): "labels_changed",
    (False, True): "images_changed",
    (True, True): "labels_and_images_changed",
}
_UNPARSED = "edit_revision_unparsed"
NO_RECORD_MESSAGE = (
    "the export carries no training_export.source_run_digests record: it predates the record, "
    "so nothing can be said about its sources"
)


def _open_read_only(path: Path) -> Any:
    # A training store is a mutable archive: direct (unconsolidated) metadata.
    return open_zarr_group_direct(path, mode="r")


def _selected_rows(export_root: Any, part_record: Mapping[str, Any], source_index: int) -> np.ndarray | None:
    if not any(entry["rows"] == ROWS_SELECTED for entry in part_record["arrays"]):
        return None
    selected = part_record["selected_rows"]
    rows = store_node(export_root, selected["export_array"])
    member = store_node(export_root, selected["source_member_array"])
    if rows is None or member is None or not hasattr(rows, "shape") or not hasattr(member, "shape"):
        raise SourceDigestError(
            f"the record names export arrays {selected['export_array']!r} and "
            f"{selected['source_member_array']!r}, which the export does not hold"
        )
    rows_values = np.asarray(rows[...]).reshape(-1)
    member_values = np.asarray(member[...]).reshape(-1)
    if rows_values.shape != member_values.shape:
        raise SourceDigestError(
            f"export arrays {selected['export_array']!r} and {selected['source_member_array']!r} differ in length"
        )
    return rows_values[member_values == int(source_index)].astype(np.int64, copy=False)


def _run_reports(store_root: Any, source: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    groups: dict[str, Any] = {}
    for role, key, part in (("label", "label_runs", "labels"), ("image", "image_runs", "images")):
        for reference in source[key]:
            path = str(reference["path"])
            group = store_node(store_root, path)
            present = group is not None and not hasattr(group, "dtype")
            report: dict[str, Any] = {
                "role": role,
                "path": path,
                "present": bool(present),
                "edit_revision_recorded": reference["edit_revision"],
                "edit_revision_unparsed_recorded": reference.get(_UNPARSED),
                "edit_revision_now": None,
                "edit_revision_unparsed_now": None,
                "edit_revision_changed": None,
            }
            if present:
                groups[path] = group
                now = run_reference_for_arrays(
                    store_root, path, [entry["path"] for entry in source[part]["arrays"]]
                )
                report["edit_revision_now"] = now["edit_revision"]
                report["edit_revision_unparsed_now"] = now.get(_UNPARSED)
                report["edit_revision_changed"] = (
                    now["edit_revision"] != reference["edit_revision"]
                    or now.get(_UNPARSED) != reference.get(_UNPARSED)
                )
            reports.append(report)
    return reports, groups


def _check_source(export_root: Any, source: Mapping[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "source_index": int(source["source_index"]),
        "dataset_id": source["dataset_id"],
        "store_path": source["store_path"],
        "status": STATUS_UNCHANGED,
        "detail": [],
        "runs": [],
    }
    store_path = Path(source["store_path"])
    try:
        if not store_path.exists():
            raise FileNotFoundError(f"{store_path} does not exist")
        store_root = _open_read_only(store_path)
    except (OSError, ValueError) as exc:
        report["status"] = STATUS_STORE_MISSING
        report["detail"].append(str(exc))
        return report
    report["runs"], groups = _run_reports(store_root, source)
    missing = [run["path"] for run in report["runs"] if not run["present"]]
    if missing:
        report["status"] = STATUS_RUN_MISSING
        report["detail"].extend(f"{path} is absent" for path in missing)
        return report
    changed: dict[str, bool] = {}
    for part in PARTS:
        recorded = source[part]
        now = recompute_source_part(
            store_root, recorded, part=part,
            selected_rows=_selected_rows(export_root, recorded, int(source["source_index"])),
        )
        changed[part] = now["sha256"] != recorded["sha256"]
        report[part] = {
            "changed": changed[part],
            "sha256_recorded": recorded["sha256"],
            "sha256_now": now["sha256"],
            "differences": now["differences"],
            "notes": now["notes"],
        }
    report["status"] = _CHANGED_STATUS[(changed["labels"], changed["images"])]
    if COMPONENT_REVIEW_STATES_KEY in source and len(source["label_runs"]) == 1:
        recorded_states = source[COMPONENT_REVIEW_STATES_KEY]
        if isinstance(recorded_states, Mapping):
            group = groups[str(source["label_runs"][0]["path"])]
            now_states = component_review_states(group, list(recorded_states) or None)
            report[COMPONENT_REVIEW_STATES_KEY] = {
                "recorded": dict(recorded_states),
                "now": now_states,
                "changed": dict(recorded_states) != now_states,
            }
    return report


def check_training_export_source_digests(export_path: Path | str) -> dict[str, Any]:
    """Compare a merged export's source record with its source stores; returns the report.

    ``report["exit_code"]`` is the command's exit code. Opens everything read-only.
    """

    path = Path(export_path).expanduser().resolve()
    report: dict[str, Any] = {"schema": REPORT_SCHEMA, "export": str(path), "sources": [], "counts": {}}

    def refused(status: str, message: str) -> dict[str, Any]:
        report.update({"status": status, "exit_code": EXIT_NO_RECORD, "message": message})
        return report

    try:
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        export_root = _open_read_only(path)
    except (OSError, ValueError) as exc:
        return refused("export_unreadable", f"the export cannot be opened: {exc}")
    training_export = export_root.attrs.get("training_export")
    if not isinstance(training_export, Mapping) or SOURCE_RUN_DIGESTS_KEY not in training_export:
        return refused("no_record", NO_RECORD_MESSAGE)
    try:
        record = validate_source_run_digests(training_export[SOURCE_RUN_DIGESTS_KEY])
        sources = [_check_source(export_root, source) for source in record["sources"]]
    except SourceDigestError as exc:
        return refused("malformed_record", f"the export's source_run_digests record is malformed: {exc}")
    counts = Counter(source["status"] for source in sources)
    unchanged = counts.get(STATUS_UNCHANGED, 0) == len(sources)
    report.update({
        "status": STATUS_UNCHANGED if unchanged else "changed",
        "exit_code": EXIT_UNCHANGED if unchanged else EXIT_CHANGED,
        "message": _total_line(len(sources), counts),
        "export_tool": record["export_tool"],
        "digest_schema_id": record["digest_schema_id"],
        "sources": sources,
        "counts": dict(sorted(counts.items())),
    })
    return report


def _total_line(total: int, counts: Mapping[str, int]) -> str:
    parts = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    return f"{total} source{'s' if total != 1 else ''}: {parts}"


def _revision_text(value: Any, unparsed: Any = None) -> str:
    if unparsed is not None:
        return f"unparsed {unparsed}"
    return "none" if value is None else str(value)


def _source_line(source: Mapping[str, Any]) -> str:
    fields = [f"source {source['source_index']}", str(source["dataset_id"] or "-"), source["status"],
              str(source["store_path"])]
    remarks: list[str] = [str(item) for item in source.get("detail") or []]
    for part in PARTS:
        remarks.extend(str(item) for item in (source.get(part) or {}).get("differences") or [])
        remarks.extend(str(item) for item in (source.get(part) or {}).get("notes") or [])
    for run in source.get("runs") or []:
        if run.get("edit_revision_changed"):
            remarks.append(
                f"{run['path']} edit_revision "
                f"{_revision_text(run['edit_revision_recorded'], run['edit_revision_unparsed_recorded'])} -> "
                f"{_revision_text(run['edit_revision_now'], run['edit_revision_unparsed_now'])}"
            )
    states = source.get(COMPONENT_REVIEW_STATES_KEY)
    if states and states["changed"]:
        remarks.append(
            "component_review_states "
            f"{json.dumps(states['recorded'], sort_keys=True)} -> {json.dumps(states['now'], sort_keys=True)}"
        )
    return "  ".join(fields) + (f"  [{'; '.join(remarks)}]" if remarks else "")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True, type=Path, help="Merged training export zarr.")
    parser.add_argument("--json", action="store_true", help="Print one JSON document instead of lines.")
    args = parser.parse_args(argv)
    report = check_training_export_source_digests(args.export)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for source in report["sources"]:
            print(_source_line(source))
        print(report["message"])
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
