"""Check or apply the protocol → assay-family assignment file.

The assignment file (default ``fisheye/shared/protocol_assay_assignments_v1.json``)
says which assay family each exact ``protocol_name`` belongs to and whether it
is an experimental or a control protocol. ``recording_discovery`` reads the
applied rows from ``protocol_assay_assignments``.

Default (no ``--apply``): read-only. Validates the file, opens the registry
``?mode=ro``, and reports which registered protocols the file classifies, which
it does not (they read ``'unclassified'`` in the view), and whether the
registry's applied rows match the file. Exit 0 when the file is valid, 2 when
it is not.

``--apply --assigned-by NAME``: replaces the registry's rows with the file's in
one transaction. Refuses a file whose ``status`` is not ``reviewed``, and a
registry whose schema version is not this code's latest, so applying never
migrates the registry as a side effect. Run it where registry writes are
allowed (the workstation), on the owner's word.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from fisheye.shared.batch_logging import utc_now

from .migrations import LATEST_MIGRATION_VERSION
from .recording_discovery import ASSAY_ASSIGNMENTS_TABLE, ASSAY_ROLES, RESERVED_ASSAY_FAMILIES

SCHEMA_ID = "palette.protocol_assay_assignments.v1"
STATUSES = ("draft_for_review", "reviewed")
DEFAULT_ASSIGNMENTS_PATH = (
    Path(__file__).resolve().parents[1] / "shared" / "protocol_assay_assignments_v1.json"
)
DEFAULT_REGISTRY_PATH = Path("/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite")
ASSIGNMENT_METHOD = "reviewed_assignment_file"

_TOP_KEYS = frozenset(
    {"schema_id", "vocabulary_id", "status", "reviewed_by", "assay_families", "assignments"}
)
_ASSIGNMENT_KEYS = frozenset({"protocol_name", "assay_family", "assay_role", "note"})


class AssignmentFileError(ValueError):
    """The assignment file is malformed."""


@dataclass(frozen=True)
class AssignmentFile:
    path: Path
    sha256: str
    vocabulary_id: str
    status: str
    reviewed_by: str | None
    assay_families: dict[str, str]
    assignments: tuple[dict[str, Any], ...]

    def by_protocol(self) -> dict[str, dict[str, Any]]:
        return {row["protocol_name"]: row for row in self.assignments}


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AssignmentFileError(f"{where} must be a non-empty string.")
    if value != value.strip():
        raise AssignmentFileError(f"{where} has leading or trailing whitespace: {value!r}.")
    return value


def load_assignment_file(path: Path) -> AssignmentFile:
    """Read and validate an assignment file; raise :class:`AssignmentFileError`."""

    raw = Path(path).read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssignmentFileError(f"Not JSON: {exc}.") from exc
    if not isinstance(payload, Mapping):
        raise AssignmentFileError("Top level must be an object.")
    unknown = set(payload) - _TOP_KEYS
    if unknown:
        raise AssignmentFileError(f"Unknown top-level keys: {sorted(unknown)}.")
    if payload.get("schema_id") != SCHEMA_ID:
        raise AssignmentFileError(f"schema_id must be {SCHEMA_ID!r}.")
    vocabulary_id = _text(payload.get("vocabulary_id"), "vocabulary_id")
    status = payload.get("status")
    if status not in STATUSES:
        raise AssignmentFileError(f"status must be one of {list(STATUSES)}.")
    reviewed_by = payload.get("reviewed_by")
    if status == "reviewed":
        reviewed_by = _text(reviewed_by, "reviewed_by (required when status is reviewed)")
    elif reviewed_by is not None:
        reviewed_by = _text(reviewed_by, "reviewed_by")

    families = payload.get("assay_families")
    if not isinstance(families, Mapping) or not families:
        raise AssignmentFileError("assay_families must be a non-empty object.")
    for name, description in families.items():
        _text(name, "assay family name")
        _text(description, f"description of assay family {name!r}")
        if name in RESERVED_ASSAY_FAMILIES:
            raise AssignmentFileError(f"Assay family {name!r} is reserved for the view.")

    rows = payload.get("assignments")
    if not isinstance(rows, list):
        raise AssignmentFileError("assignments must be a list.")
    seen: set[str] = set()
    assignments = []
    for index, row in enumerate(rows):
        where = f"assignments[{index}]"
        if not isinstance(row, Mapping):
            raise AssignmentFileError(f"{where} must be an object.")
        unknown = set(row) - _ASSIGNMENT_KEYS
        if unknown:
            raise AssignmentFileError(f"{where} has unknown keys: {sorted(unknown)}.")
        protocol = _text(row.get("protocol_name"), f"{where}.protocol_name")
        if protocol in seen:
            raise AssignmentFileError(f"Protocol {protocol!r} is assigned twice.")
        seen.add(protocol)
        family = _text(row.get("assay_family"), f"{where}.assay_family")
        if family not in families:
            raise AssignmentFileError(f"{where}: assay family {family!r} is not in assay_families.")
        role = row.get("assay_role")
        if role not in ASSAY_ROLES:
            raise AssignmentFileError(f"{where}: assay_role must be one of {list(ASSAY_ROLES)}.")
        note = row.get("note")
        if note is not None:
            note = _text(note, f"{where}.note")
        assignments.append(
            {"protocol_name": protocol, "assay_family": family, "assay_role": role, "note": note}
        )
    return AssignmentFile(
        path=Path(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        vocabulary_id=vocabulary_id,
        status=str(status),
        reviewed_by=reviewed_by,
        assay_families=dict(families),
        assignments=tuple(assignments),
    )


def _connect_read_only(registry_path: Path) -> sqlite3.Connection:
    if not Path(registry_path).is_file():
        raise FileNotFoundError(f"Registry not found: {registry_path}")
    conn = sqlite3.connect(f"file:{Path(registry_path)}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def build_report(registry_path: Path, assignment_file: AssignmentFile) -> dict[str, Any]:
    """Compare the file with the registry, read-only."""

    conn = _connect_read_only(registry_path)
    try:
        schema_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
        protocol_counts = {
            row["protocol_name"]: int(row["recordings"])
            for row in conn.execute(
                "SELECT protocol_name, COUNT(*) AS recordings FROM recording_overview "
                "WHERE NULLIF(TRIM(protocol_name), '') IS NOT NULL GROUP BY protocol_name;"
            )
        }
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?;",
            (ASSAY_ASSIGNMENTS_TABLE,),
        ).fetchone() is not None
        applied: dict[str, dict[str, Any]] | None = None
        if has_table:
            applied = {
                row["protocol_name"]: dict(row)
                for row in conn.execute(
                    f"SELECT protocol_name, assay_family, assay_role, note, source_sha256 "
                    f"FROM {ASSAY_ASSIGNMENTS_TABLE};"
                )
            }
    finally:
        conn.close()

    wanted = assignment_file.by_protocol()
    unclassified = sorted(
        ({"protocol_name": name, "recordings": count} for name, count in protocol_counts.items()
         if name not in wanted),
        key=lambda item: (-item["recordings"], item["protocol_name"]),
    )
    classified = [
        {**wanted[name], "recordings": protocol_counts[name]}
        for name in sorted(wanted) if name in protocol_counts
    ]
    unused = sorted(name for name in wanted if name not in protocol_counts)
    report: dict[str, Any] = {
        "registry": str(registry_path),
        "registry_schema_version": schema_version,
        "code_latest_migration": LATEST_MIGRATION_VERSION,
        "assignment_file": str(assignment_file.path),
        "assignment_file_sha256": assignment_file.sha256,
        "assignment_file_status": assignment_file.status,
        "registered_protocols": len(protocol_counts),
        "classified": classified,
        "unclassified": unclassified,
        "assigned_but_not_registered": unused,
        "applied_table_present": has_table,
    }
    if applied is not None:
        differs = sorted(
            name for name in set(applied) | set(wanted)
            if name not in applied
            or name not in wanted
            or any(applied[name][key] != wanted[name][key]
                   for key in ("assay_family", "assay_role", "note"))
        )
        report["applied_rows"] = len(applied)
        report["applied_differs_from_file"] = differs
        report["applied_source_sha256"] = sorted({row["source_sha256"] for row in applied.values()})
    return report


def apply_assignments(
    registry_path: Path, assignment_file: AssignmentFile, *, assigned_by: str
) -> None:
    """Replace the registry's assignment rows with the file's."""

    if assignment_file.status != "reviewed":
        raise RuntimeError(
            f"{assignment_file.path} has status {assignment_file.status!r}; only a file whose "
            "status is 'reviewed' (with reviewed_by) can be applied."
        )
    assigned_by = _text(assigned_by, "--assigned-by")
    conn = _connect_read_only(registry_path)
    try:
        schema_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
    finally:
        conn.close()
    if schema_version != LATEST_MIGRATION_VERSION:
        raise RuntimeError(
            f"Registry schema is {schema_version}, this code's latest migration is "
            f"{LATEST_MIGRATION_VERSION}. Refusing: opening it to write would migrate it, or the "
            "code is older than the registry. Bring the registry and the code to the same "
            "version first."
        )

    from .db import Registry

    registry = Registry(Path(registry_path))
    try:
        registry.replace_protocol_assay_assignments(
            assignment_file.assignments,
            vocabulary_id=assignment_file.vocabulary_id,
            assignment_method=ASSIGNMENT_METHOD,
            assigned_by=assigned_by,
            source_path=str(assignment_file.path),
            source_sha256=assignment_file.sha256,
            assigned_at_utc=utc_now(),
        )
    finally:
        registry.close()


def _print_report(report: Mapping[str, Any]) -> None:
    print(f"registry: {report['registry']} (schema {report['registry_schema_version']}, "
          f"code latest {report['code_latest_migration']})")
    print(f"file: {report['assignment_file']} ({report['assignment_file_status']}, "
          f"sha256 {report['assignment_file_sha256']})")
    print(f"registered protocols: {report['registered_protocols']}; "
          f"classified {len(report['classified'])}, unclassified {len(report['unclassified'])}")
    for row in report["classified"]:
        print(f"  {row['assay_family']:<18} {row['assay_role']:<12} {row['recordings']:>4}  "
              f"{row['protocol_name']}")
    if report["unclassified"]:
        print("unclassified (read 'unclassified' in recording_discovery):")
        for row in report["unclassified"]:
            print(f"  {row['recordings']:>4}  {row['protocol_name']}")
    if report["assigned_but_not_registered"]:
        print("in the file but not registered: " + ", ".join(report["assigned_but_not_registered"]))
    if not report["applied_table_present"]:
        print("registry has no protocol_assay_assignments table (migration 085 not applied)")
    else:
        print(f"applied rows: {report['applied_rows']}; differ from file: "
              f"{report['applied_differs_from_file'] or 'none'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    parser.add_argument("--apply", action="store_true", help="Write the file's rows to the registry.")
    parser.add_argument("--assigned-by", help="Who is applying; required with --apply.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        assignment_file = load_assignment_file(args.assignments)
    except AssignmentFileError as exc:
        print(f"invalid assignment file {args.assignments}: {exc}", file=sys.stderr)
        return 2
    if args.apply:
        if not args.assigned_by:
            print("--apply needs --assigned-by", file=sys.stderr)
            return 2
        try:
            apply_assignments(args.registry, assignment_file, assigned_by=args.assigned_by)
        except RuntimeError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 1
    report = build_report(args.registry, assignment_file)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
