#!/usr/bin/env python3
"""Check whether what a merged training export read from its sources is still there.

A merged export records, per source store and per part (labels, images): the
arrays it read with a digest of their values, the paths it looked for and did
not find, and the attributes it read that decide what is exported
(``training_export["source_run_digests"]``, see
``fisheye.shared.training_export_source_digest``). This command re-reads each
source and compares. A part is ``unchanged`` only when every recorded array
re-reads to the recorded digest, no path recorded absent exists now, and
every recorded attribute has the presence and value it had. Something
recorded that can no longer be read at all (a chunk that does not decode, a
compact mask surface whose parts are gone or inconsistent, metadata that does
not parse) is a change with the error in words, in the lines and in
``--json``; the command does not stop on it. A source whose
labels were read from a second store (``annotation_store_path``) has that
store opened too, and the arrays, absent paths, attributes and runs recorded
with ``"store": "annotation"`` are looked up there.

``unchanged`` does not cover content the exporter never looked at, attributes
it did not record, rows of per-row arrays it did not read (frames or crop rows
that were not exported), or edits made while the export was running. A source
recorded with ``arrays_reread_with_other_values`` is reported with that fact
whatever its status: the export read an array twice and the two reads
differed, so the export itself may be internally inconsistent.

A keypoint source records the mask-derivation check the export ran
(``mask_derivation_status`` on ``mask_derivation_checked_run``) and the
attributes of that run the check resolved on. This command runs the same
read-only check again (``fisheye.training.mask_derivation_currency``) on the
run as it is now, so a mask-derived label version whose masks were corrected
after the export is ``labels_changed``, with what a re-export would do. Such
a difference is kept apart as ``mask_derivation_differences``.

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
    ANNOTATION_STORE_PATH_KEY,
    ARRAYS_REREAD_KEY,
    COMPONENT_REVIEW_STATES_KEY,
    PARTS,
    ROWS_SELECTED,
    SOURCE_RUN_DIGESTS_KEY,
    STORE_ANNOTATION,
    STORE_KEY,
    SourceDigestError,
    component_review_states,
    error_text,
    probe_node,
    recompute_source_part,
    run_reference_for_arrays,
    source_uses_annotation_store,
    store_node,
    validate_source_run_digests,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.training.mask_derivation_currency import (
    NOT_APPLICABLE,
    check_mask_derivation,
    refusal_message,
)
from fisheye.utils.export_keypoint_source_digests import (
    MASK_DERIVATION_CHECKED_RUN_KEY,
    MASK_DERIVATION_CHECKED_RUN_STORE_KEY,
    MASK_DERIVATION_STATUS_KEY,
    mask_derivation_attribute_names,
)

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


def _zarr_group_problem(path: Path) -> str | None:
    """Why ``path`` is not a zarr group on disk, or ``None`` when it is one.

    Decided from the store's own metadata file, not from the exception zarr
    raises for a path that holds no group: that class differs between zarr
    versions.
    """

    if not path.exists():
        return f"{path} does not exist"
    if not path.is_dir():
        return f"{path} is not a directory"
    metadata = path / "zarr.json"
    if metadata.is_file():
        try:
            node_type = json.loads(metadata.read_text(encoding="utf-8")).get("node_type")
        except (OSError, ValueError, AttributeError):
            return f"{metadata} is not readable zarr metadata"
        return None if node_type == "group" else f"{path} holds a zarr {node_type!r}, not a group"
    if (path / ".zgroup").is_file():
        return None
    return f"{path} holds no zarr group metadata (zarr.json or .zgroup)"


def _open_read_only(path: Path) -> tuple[Any | None, str | None]:
    """The zarr group at ``path`` opened read-only, or ``None`` and why it cannot be opened.

    A training store is a mutable archive: direct (unconsolidated) metadata.
    After the metadata check only a filesystem error is turned into a reason;
    anything else zarr raises for a group that is there is left to surface.
    """

    problem = _zarr_group_problem(path)
    if problem is not None:
        return None, problem
    try:
        return open_zarr_group_direct(path, mode="r"), None
    except OSError as exc:
        return None, f"{path} cannot be read: {exc}"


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


def _run_reports(
    store_root: Any, source: Mapping[str, Any], annotation_root: Any | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    groups: dict[str, Any] = {}
    for role, key, part in (("label", "label_runs", "labels"), ("image", "image_runs", "images")):
        for reference in source[key]:
            path = str(reference["path"])
            # A run in the annotation store is looked up there, with the arrays read from that store.
            store = reference.get(STORE_KEY)
            root = annotation_root if store == STORE_ANNOTATION else store_root
            group, unreadable = probe_node(root, path)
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
            if store is not None:
                report[STORE_KEY] = store
            now = None
            if present:
                groups[path] = group
                try:
                    now = run_reference_for_arrays(
                        root, path,
                        [entry["path"] for entry in source[part]["arrays"] if entry.get(STORE_KEY) == store],
                    )
                except Exception as exc:  # noqa: BLE001 - a group inside the run that cannot be read
                    unreadable = error_text(exc)
            if unreadable is not None:
                # There, but its metadata cannot be read: reported with the runs that are missing.
                report["present"] = False
                report["unreadable"] = unreadable
            elif now is not None:
                report["edit_revision_now"] = now["edit_revision"]
                report["edit_revision_unparsed_now"] = now.get(_UNPARSED)
                report["edit_revision_changed"] = (
                    now["edit_revision"] != reference["edit_revision"]
                    or now.get(_UNPARSED) != reference.get(_UNPARSED)
                )
            reports.append(report)
    return reports, groups


def _missing_run_remark(run: Mapping[str, Any]) -> str:
    """Why a recorded run counts as missing: it is absent, or it is there and cannot be read."""

    if run.get("unreadable"):
        where = " (annotation store)" if run.get(STORE_KEY) else ""
        return f"{run['path']}{where} can no longer be read ({run['unreadable']})"
    return f"{run['path']} is absent" + (" from the annotation store" if run.get(STORE_KEY) else "")


def _reread_remark(entry: Mapping[str, Any]) -> str:
    where = " (annotation store)" if entry.get(STORE_KEY) == STORE_ANNOTATION else ""
    return (
        f"the export read {entry.get('path')}{where} twice and the two reads differed, "
        "so the export itself may be internally inconsistent"
    )


def _mask_derivation_report(
    source: Mapping[str, Any], store_root: Any, annotation_root: Any | None
) -> tuple[dict[str, Any], list[str], list[str]] | None:
    """The mask-derivation check of a keypoint source, run again on the source as it is now.

    ``None`` for a source whose record carries no ``mask_derivation_status``
    (boxes, masks, the materialized keypoint kinds). Otherwise ``(report,
    differences, notes)``: the recorded and present answers of
    ``check_mask_derivation`` for the recorded run; the differences in words,
    each saying what a re-export would do; and remarks that are not changes.
    A difference is: the run is gone; the check would refuse a re-export now
    (outdated or unverifiable); its answer is not the recorded one; or the
    recorded answer is not ``not_applicable`` and the record was written
    before the export recorded the attributes the check resolves on, so that
    it cannot be said whether the version still names the masks it named at
    export. Nothing is compared here: the masks are read by the check itself.
    """

    if MASK_DERIVATION_STATUS_KEY not in source:
        return None
    recorded = str(source[MASK_DERIVATION_STATUS_KEY])
    run_path = str(source.get(MASK_DERIVATION_CHECKED_RUN_KEY) or "").strip("/")
    store = source.get(MASK_DERIVATION_CHECKED_RUN_STORE_KEY)
    if store is None:
        # A record without the key: the store of the label run of that path, else the source store.
        store = next((run.get(STORE_KEY) for run in source["label_runs"] if run["path"] == run_path), None)
    names = mask_derivation_attribute_names(recorded)
    noted = {
        entry["name"] for entry in source["labels"]["attributes"]
        if entry["path"] == run_path and entry.get(STORE_KEY) == store
    }
    report: dict[str, Any] = {
        "checked_run": run_path,
        "status_recorded": recorded,
        "status_now": None,
        "attributes_recorded": all(name in noted for name in names),
        "now": None,
    }
    if store is not None:
        report[STORE_KEY] = store
    differences: list[str] = []
    notes: list[str] = []
    where = f"{run_path} (annotation store)" if store == STORE_ANNOTATION else run_path
    root = annotation_root if store == STORE_ANNOTATION else store_root
    group = store_node(root, run_path) if root is not None and run_path else None
    if group is None or hasattr(group, "dtype"):
        differences.append(
            f"{where}: the run the mask-derivation check ran on at export ({recorded}) is not there now, "
            "so the check cannot be run again; a re-export would not find the run"
        )
        return report, differences, notes
    now = check_mask_derivation(root, group, run_name=run_path.rpartition("/")[2])
    report["status_now"], report["now"] = now.status, now.as_dict()
    if not now.exportable:
        differences.append(
            f"{where}: the mask-derivation check said {recorded} at export and says {now.status} now; "
            f"a re-export would refuse: {refusal_message(now)}"
        )
    elif now.status != recorded:
        differences.append(
            f"{where}: the mask-derivation check said {recorded} at export and says {now.status} now "
            f"({now.reason}); a re-export would pass the check with that other answer"
        )
    elif recorded != NOT_APPLICABLE and not report["attributes_recorded"]:
        differences.append(
            f"{where}: the mask-derivation check says {now.status} now, as at export, and a re-export would "
            "pass it; but this record was written before the export recorded the attributes the check "
            f"resolves on ({', '.join(names)}), so it is not known whether the version still names the "
            "masks it named at export"
        )
    if now.exportable and now.reapproved_rows:
        rows = ", ".join(f"roi {row.roi_idx} ({'/'.join(row.channels)})" for row in now.reapproved_rows)
        notes.append(
            f"{where}: {len(now.reapproved_rows)} row(s) differ from the masks the labels were derived "
            f"from and are accepted by a mask re-approval ({rows}); a re-export would pass the check. "
            "Whether the masks were corrected before or after the export is not recorded"
        )
    return report, differences, notes


def _check_source(export_root: Any, source: Mapping[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "source_index": int(source["source_index"]),
        "dataset_id": source["dataset_id"],
        "store_path": source["store_path"],
        "status": STATUS_UNCHANGED,
        "detail": [],
        "runs": [],
    }
    reread = source.get(ARRAYS_REREAD_KEY)
    if isinstance(reread, list) and reread:
        # Said whatever the status turns out to be: it is about the export, not about the source now.
        report[ARRAYS_REREAD_KEY] = [
            {**entry, "meaning": _reread_remark(entry)} for entry in reread if isinstance(entry, Mapping)
        ]
    # The source store, then the annotation store when the record names one that it read.
    roots: dict[str, Any] = {}
    stores = [("source store", source["store_path"])]
    if ANNOTATION_STORE_PATH_KEY in source:
        report[ANNOTATION_STORE_PATH_KEY] = source[ANNOTATION_STORE_PATH_KEY]
        if source_uses_annotation_store(source):
            stores.append(("annotation store", source[ANNOTATION_STORE_PATH_KEY]))
    for name, recorded_path in stores:
        roots[name], problem = _open_read_only(Path(recorded_path))
        if roots[name] is None:
            report["status"] = STATUS_STORE_MISSING
            # A one-store record keeps the bare reason; with a second store, which one is said.
            report["detail"].append(str(problem) if len(stores) == 1 else f"{name}: {problem}")
            return report
    store_root, annotation_root = roots["source store"], roots.get("annotation store")
    report["runs"], groups = _run_reports(store_root, source, annotation_root)
    missing = [run for run in report["runs"] if not run["present"]]
    if missing:
        report["status"] = STATUS_RUN_MISSING
        # A run read for both parts (a crop run) is said once.
        report["detail"].extend(dict.fromkeys(_missing_run_remark(run) for run in missing))
        return report
    changed: dict[str, bool] = {}
    for part in PARTS:
        recorded = source[part]
        now = recompute_source_part(
            store_root, recorded, part=part,
            selected_rows=_selected_rows(export_root, recorded, int(source["source_index"])),
            annotation_store_root=annotation_root,
        )
        changed[part] = not now["unchanged"]
        report[part] = {
            "changed": changed[part],
            "sha256_recorded": recorded["sha256"],
            "sha256_now": now["sha256"],
            # The three kinds of difference, then all of them in one list.
            "array_differences": now["array_differences"],
            "absent_now_present": now["absent_now_present"],
            "attribute_differences": now["attribute_differences"],
            "differences": now["differences"],
            "notes": now["notes"],
        }
    derivation = _mask_derivation_report(source, store_root, annotation_root)
    if derivation is not None:
        # A fourth kind of difference, kept apart from the three above and counted with them.
        report["mask_derivation"], differences, notes = derivation
        labels = report["labels"]
        labels["mask_derivation_differences"] = differences
        labels["differences"] = [*labels["differences"], *differences]
        labels["notes"] = [*labels["notes"], *notes]
        labels["changed"] = changed["labels"] = changed["labels"] or bool(differences)
    report["status"] = _CHANGED_STATUS[(changed["labels"], changed["images"])]
    if COMPONENT_REVIEW_STATES_KEY in source:
        # The states are those of the first label run: the mask run of a mask
        # export, which names its crop run after it.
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

    export_root, problem = _open_read_only(path)
    if export_root is None:
        return refused("export_unreadable", f"the export cannot be opened: {problem}")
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
    if source.get(ANNOTATION_STORE_PATH_KEY):
        fields.append(f"annotation store {source[ANNOTATION_STORE_PATH_KEY]}")
    remarks: list[str] = [str(item) for item in source.get("detail") or []]
    remarks.extend(str(entry["meaning"]) for entry in source.get(ARRAYS_REREAD_KEY) or [])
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
