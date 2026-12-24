"""Record what each historical training run read, with an exact digest of where it is now.

Historical training runs name their training data only by path, in the
manifest the run recorded (``training_runs.manifest_path``). Most of those
paths are on ``/nvme1``, ws1's local disk, whose recording archives were
deleted after the move to ``/groups``. This backfill writes one
``training_run_inputs`` row (migration 083) per run for the merged training
zarr the run trained on:

- ``recorded_path``: the manifest's own path, verbatim;
- ``current_path``: the same zarr on durable storage: the recorded path
  itself when it is already under ``--durable-root``, else the recorded path
  with ``--legacy-root`` replaced by ``--store-root``;
- ``tree_sha256``: ``palette.tree_sha256.path_size_content.v1`` of that copy,
  computed now from its bytes;
- ``presence = absent`` with the searched paths when no copy exists.

A run is planned only when its manifest still hashes to the run's registered
``manifest_sha256``; otherwise the path it names may not be the run's input,
and the run is skipped. ``--copy-verification`` attaches the report proving a
store copy byte-identical to its original (2026-12-03, written while both
existed); the digest recorded here is always recomputed, never copied from it.

This tool never applies migrations: it writes with ``sqlite3``, never through
``Registry()``, and refuses unless the target already has the table. Dry run
by default; ``--apply`` writes through ``publish_registry_shadow`` and leaves
a plan and a receipt in ``--receipt-dir``. Existing rows are never changed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Mapping, Optional, Sequence

from fisheye.registry import training_run_inputs as inputs
from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID, inventory_tree

TOOL = "fisheye.utils.backfill_training_run_inputs"
RECEIPT_SCHEMA = "palette.training_run_inputs_backfill.v1"
DEFAULT_STORE_ROOT = Path("/groups/johnson/johnsonlab/jeremy/training")
DEFAULT_LEGACY_ROOT = Path("/nvme1/training")
DEFAULT_DURABLE_ROOT = Path("/groups/johnson")
MERGED_INPUT_KEY = "merged"


class MissingTrainingRunInputsTableError(RuntimeError):
    """The registry lacks migration 083; apply it as its own step first."""


class StaleInputsPlanError(RuntimeError):
    """The registry changed between planning and the shadow mutation."""


@dataclass(frozen=True)
class PlannedInput:
    run_id: str
    classification: str  # present | absent
    row: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded_merged_zarr(manifest: Mapping[str, Any]) -> Optional[str]:
    """The merged training zarr a training manifest names."""

    merged = manifest.get("merged_export")
    if isinstance(merged, Mapping) and merged.get("zarr_path"):
        return str(merged["zarr_path"])
    datasets = manifest.get("datasets")
    if isinstance(datasets, list) and len(datasets) == 1 and isinstance(datasets[0], Mapping):
        path = datasets[0].get("zarr_path")
        return str(path) if path else None
    return None


def candidate_paths(
    recorded: str, *, store_root: Path, legacy_root: Path, durable_root: Path = DEFAULT_DURABLE_ROOT
) -> list[Path]:
    path = Path(recorded)
    candidates: list[Path] = []
    if path.is_relative_to(durable_root) or path.is_relative_to(store_root):
        candidates.append(path)
    if path.is_relative_to(legacy_root):
        candidates.append(store_root / path.relative_to(legacy_root))
    return candidates


def _copy_verification_index(report_path: Optional[Path]) -> dict[str, Any]:
    if report_path is None:
        return {}
    text = report_path.read_bytes()
    report = json.loads(text)
    reference = {"path": str(report_path), "sha256": hashlib.sha256(text).hexdigest(),
                 "schema": report.get("schema"), "digest_schema": report.get("digest_schema")}
    index: dict[str, Any] = {}
    for run in report.get("runs") or []:
        groups = run.get("groups") or {}
        nvme1 = run.get("nvme1") or {}
        index[str(run.get("run_id"))] = {
            "report": reference,
            "verdict": run.get("verdict"),
            "copy_path": groups.get("path"),
            "original_path": nvme1.get("path"),
            "copy_digest": groups.get("sha256"),
            "original_digest": nvme1.get("sha256"),
        }
    return index


def plan(
    registry: Path,
    *,
    run_ids: Optional[Sequence[str]] = None,
    store_root: Path = DEFAULT_STORE_ROOT,
    legacy_root: Path = DEFAULT_LEGACY_ROOT,
    durable_root: Path = DEFAULT_DURABLE_ROOT,
    copy_verification: Optional[Path] = None,
    recorded_utc: Optional[str] = None,
) -> tuple[list[PlannedInput], list[dict[str, Any]]]:
    """Read-only: plan one merged-zarr input row per training run."""

    recorded_utc = recorded_utc or datetime.now(timezone.utc).isoformat()
    verification = _copy_verification_index(copy_verification)
    con = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
    try:
        if not inputs.table_exists(con):
            raise MissingTrainingRunInputsTableError(
                f"{registry} has no {inputs.TABLE} table; apply migration 083 first"
            )
        existing = inputs.recorded_keys(con)
        rows = con.execute(
            # Promptable mask models record their inputs when they are registered.
            "SELECT run_id, manifest_path, manifest_sha256 FROM training_runs "
            "WHERE COALESCE(task_type, '') <> 'subject_masks_promptable' ORDER BY run_id"
        ).fetchall()
    finally:
        con.close()

    wanted = set(run_ids) if run_ids else None
    planned: list[PlannedInput] = []
    skipped: list[dict[str, Any]] = []
    for run_id, manifest_path, manifest_sha256 in rows:
        run_id = str(run_id)
        if wanted is not None and run_id not in wanted:
            continue
        if (run_id, inputs.ROLE_MERGED_TRAINING_ZARR, MERGED_INPUT_KEY) in existing:
            skipped.append({"run_id": run_id, "reason": "already_recorded"})
            continue
        if not manifest_path or not Path(manifest_path).is_file():
            skipped.append({"run_id": run_id, "reason": "manifest_missing", "manifest_path": manifest_path})
            continue
        actual = _sha256_file(Path(manifest_path))
        if not manifest_sha256 or actual != str(manifest_sha256).lower():
            skipped.append({"run_id": run_id, "reason": "manifest_sha256_mismatch",
                            "registered": manifest_sha256, "actual": actual})
            continue
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        recorded = recorded_merged_zarr(manifest)
        if not recorded:
            skipped.append({"run_id": run_id, "reason": "manifest_names_no_merged_zarr"})
            continue

        searched = candidate_paths(
            recorded, store_root=store_root, legacy_root=legacy_root, durable_root=durable_root
        )
        found = next((path for path in searched if path.is_dir()), None)
        evidence: dict[str, Any] = {
            "manifest_path": str(manifest_path),
            "manifest_sha256": actual,
            "store_root": str(store_root),
            "legacy_root": str(legacy_root),
            "durable_root": str(durable_root),
            "searched": [str(path) for path in searched],
        }
        base = {
            "run_id": run_id,
            "role": inputs.ROLE_MERGED_TRAINING_ZARR,
            "input_key": MERGED_INPUT_KEY,
            "recorded_path": recorded,
            "recorded_by": TOOL,
            "recorded_utc": recorded_utc,
        }
        if found is None:
            item = inputs.TrainingRunInput(
                **base, current_path=None, presence=inputs.ABSENT, digest_schema_id=None,
                tree_sha256=None, file_count=None, byte_count=None, evidence=evidence,
            )
            item.validate()
            planned.append(PlannedInput(run_id, inputs.ABSENT, item.as_row()))
            continue

        inventory = inventory_tree(found)
        evidence["resolved_by"] = "recorded_path" if found == Path(recorded) else "legacy_root_mapping"
        if run_id in verification:
            check = dict(verification[run_id])
            check["matches_current_path"] = check.get("copy_path") == str(found)
            evidence["copy_verification"] = check
        item = inputs.TrainingRunInput(
            **base, current_path=str(found), presence=inputs.PRESENT,
            digest_schema_id=TREE_DIGEST_SCHEMA_ID, tree_sha256=inventory.tree_sha256,
            file_count=inventory.file_count, byte_count=inventory.apparent_bytes, evidence=evidence,
        )
        item.validate()
        planned.append(PlannedInput(run_id, inputs.PRESENT, item.as_row()))
    return planned, skipped


def apply_plan(candidate: Path, planned: Sequence[PlannedInput]) -> dict[str, Any]:
    """Insert planned rows into the shadow candidate; fail on any drift."""

    con = sqlite3.connect(str(candidate))
    try:
        con.execute("PRAGMA foreign_keys = ON")
        if not inputs.table_exists(con):
            raise MissingTrainingRunInputsTableError(
                f"{candidate} has no {inputs.TABLE} table; apply migration 083 first"
            )
        with con:
            for item in planned:
                if con.execute("SELECT 1 FROM training_runs WHERE run_id = ?",
                               (item.run_id,)).fetchone() is None:
                    raise StaleInputsPlanError(f"training run {item.run_id!r} disappeared")
                row = dict(item.row)
                evidence = json.loads(row.pop("evidence_json"))
                try:
                    inputs.insert(con, inputs.TrainingRunInput(**row, evidence=evidence))
                except inputs.TrainingRunInputError as exc:
                    raise StaleInputsPlanError(str(exc)) from exc
    finally:
        con.close()
    return {"operation": "backfill_training_run_inputs", "rows_inserted": len(planned)}


def _summary(planned: Sequence[PlannedInput], skipped: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for item in planned:
        counts[item.classification] = counts.get(item.classification, 0) + 1
    reasons: dict[str, int] = {}
    for entry in skipped:
        reasons[entry["reason"]] = reasons.get(entry["reason"], 0) + 1
    return {"planned": counts, "skipped": reasons}


def build_receipt(*, registry: Path, planned, skipped, applied_utc: str, publication) -> dict[str, Any]:
    from fisheye.shared.system_metadata import get_git_info

    return {
        "schema_id": RECEIPT_SCHEMA,
        "tool": TOOL,
        "applied_utc": applied_utc,
        "registry": str(registry),
        "code": get_git_info(),
        "summary": _summary(planned, skipped),
        "rows": [asdict(item) for item in planned],
        "skipped": list(skipped),
        "publication": dict(publication) if publication is not None else None,
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--run-id", action="append", default=None, help="Limit to these run ids.")
    parser.add_argument("--store-root", type=Path, default=DEFAULT_STORE_ROOT)
    parser.add_argument("--legacy-root", type=Path, default=DEFAULT_LEGACY_ROOT)
    parser.add_argument("--durable-root", type=Path, default=DEFAULT_DURABLE_ROOT,
                        help="A recorded path already under this root is used as-is.")
    parser.add_argument("--copy-verification", type=Path, default=None,
                        help="Report proving store copies identical to their originals.")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup", type=Path, help="Registry backup path (required with --apply).")
    parser.add_argument("--receipt-dir", type=Path, help="Receipt directory (required with --apply).")
    args = parser.parse_args(argv)

    from fisheye.registry.write_policy import running_inside_lsf_job

    applied_utc = datetime.now(timezone.utc).isoformat()
    try:
        planned, skipped = plan(
            args.registry, run_ids=args.run_id, store_root=args.store_root,
            legacy_root=args.legacy_root, durable_root=args.durable_root,
            copy_verification=args.copy_verification,
            recorded_utc=applied_utc,
        )
    except MissingTrainingRunInputsTableError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    report = {
        "summary": _summary(planned, skipped),
        "rows": [
            {key: item.row[key] for key in ("run_id", "presence", "recorded_path", "current_path",
                                            "tree_sha256", "file_count", "byte_count")}
            for item in planned
        ],
        "skipped": skipped,
    }
    print(json.dumps(report, indent=1, default=str))
    if not args.apply:
        return 0
    if args.backup is None or args.receipt_dir is None:
        parser.error("--apply requires --backup and --receipt-dir")
    if running_inside_lsf_job():
        print("refusing to write the registry from inside an LSF job", file=sys.stderr)
        return 2
    if not planned:
        print("nothing to apply", file=sys.stderr)
        return 0

    stamp = applied_utc.replace(":", "").replace("-", "").split(".")[0]
    plan_sha = _write_json(
        args.receipt_dir / f"plan_{stamp}.json",
        build_receipt(registry=args.registry, planned=planned, skipped=skipped,
                      applied_utc=applied_utc, publication=None),
    )
    print(f"plan written: plan_{stamp}.json sha256={plan_sha}", file=sys.stderr)

    from fisheye.registry.shadow_publish import publish_registry_shadow

    publication = publish_registry_shadow(
        canonical_registry=args.registry,
        backup_path=args.backup,
        mutate=lambda candidate: apply_plan(candidate, planned),
    )
    receipt_sha = _write_json(
        args.receipt_dir / f"receipt_{stamp}.json",
        build_receipt(registry=args.registry, planned=planned, skipped=skipped,
                      applied_utc=applied_utc, publication=publication.to_json()),
    )
    print(json.dumps(dict(publication.mutation_result)), file=sys.stderr)
    print(f"receipt written: receipt_{stamp}.json sha256={receipt_sha}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
