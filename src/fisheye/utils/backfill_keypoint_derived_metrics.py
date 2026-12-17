from __future__ import annotations

from fisheye.shared.zarr_helpers import infer_zarr_use as _infer_zarr_use
from fisheye.shared.batch_logging import utc_now as _utc_now
from fisheye.shared.zarr_discovery import iter_filesystem_zarrs as _iter_zarr
import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import zarr

from fisheye.pose.metric_schema import (
    DERIVED_METRIC_ARRAY_NAMES,
    ensure_derived_metric_storage,
    plan_widened_derived_metrics,
    resolve_metric_schema_for_group,
    update_derived_metric_rows,
    write_widened_derived_metrics,
)
from fisheye.shared.keypoint_motion_authority import (
    keypoint_source_crop_run_from_attributes,
)
from fisheye.shared.zarr_helpers import archive_metadata_publication_lock
from fisheye.shared.type_conversions import normalize_attr as _as_text


@dataclass
class BackfillResult:
    status: str
    reason: Optional[str] = None
    finalized_migration: bool = False


def _pick_refined_parent(root: zarr.Group) -> Optional[zarr.Group]:
    if "refined_keypoints_runs" in root:
        return root["refined_keypoints_runs"]
    if "keypoints_refined_runs" in root:
        return root["keypoints_refined_runs"]
    return None


def _select_run_names(refined_parent: zarr.Group, all_runs: bool) -> list[str]:
    if all_runs:
        try:
            return sorted(list(refined_parent.group_keys()))
        except Exception:
            return sorted(list(refined_parent.keys()))
    latest = refined_parent.attrs.get("latest")
    if latest and str(latest) in refined_parent:
        return [str(latest)]
    try:
        names = sorted(list(refined_parent.group_keys()))
    except Exception:
        names = sorted(list(refined_parent.keys()))
    if not names:
        return []
    return [names[-1]]


def _resolve_roi_diagonal(root: zarr.Group, source_crop_run: Optional[str]) -> Optional[float]:
    if not source_crop_run:
        return None
    crop_group = root.get(f"crop_runs/{source_crop_run}")
    if crop_group is None or "roi_images" not in crop_group:
        return None
    try:
        shape = crop_group["roi_images"].shape
        roi_h = float(shape[1])
        roi_w = float(shape[2])
    except Exception:
        return None
    diagonal = float(np.hypot(roi_h, roi_w))
    return diagonal if np.isfinite(diagonal) and diagonal > 0 else None


def _chunk_len(run_group: zarr.Group, rows: int) -> int:
    kp = run_group.get("keypoints_roi")
    if kp is not None and kp.chunks:
        return int(kp.chunks[0])
    refined_success = run_group.get("refined_success")
    if refined_success is not None and refined_success.chunks:
        return int(refined_success.chunks[0])
    return max(1, min(1024, rows))


def _finalize_migration_if_complete(run_group: zarr.Group, keypoint_labels: list[str]) -> bool:
    status = _as_text(run_group.attrs.get("migration_status"))
    if status != "needs_keypoint_completion":
        return False
    required = run_group.attrs.get("migration_completion_required_keypoints")
    if not isinstance(required, (list, tuple)) or not required:
        return False
    label_map = {str(label): int(idx) for idx, label in enumerate(keypoint_labels)}
    required_indices: list[int] = []
    for label in required:
        idx = label_map.get(str(label))
        if idx is None:
            return False
        required_indices.append(idx)
    points = np.asarray(run_group["keypoints_roi"][:], dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 2:
        return False
    missing_mask = ~np.isfinite(points[:, required_indices, :]).all(axis=2)
    missing_row_count = int(np.any(missing_mask, axis=1).sum())
    run_group.attrs["migration_missing_row_count"] = missing_row_count
    if missing_row_count > 0:
        return False
    run_group.attrs["migration_status"] = "completed"
    run_group.attrs["migration_completion_required_keypoints"] = []
    run_group.attrs["migration_completed_at_utc"] = _utc_now()
    return True


def _backfill_run_group(
    root: zarr.Group,
    run_group: zarr.Group,
    *,
    overwrite_existing: bool,
    apply: bool,
    finalize_migration: bool,
    widen_existing: bool = False,
    run_path: Optional[Path] = None,
    backup_dir: Optional[Path] = None,
) -> BackfillResult:
    if "keypoints_roi" not in run_group:
        return BackfillResult(status="no_keypoints", reason="keypoints_roi missing")
    keypoints = run_group["keypoints_roi"]
    if keypoints.ndim != 3 or keypoints.shape[2] != 2:
        return BackfillResult(status="bad_shape", reason=f"keypoints_roi has shape {keypoints.shape}")
    rows = int(keypoints.shape[0])
    n_keypoints = int(keypoints.shape[1])
    if rows <= 0:
        return BackfillResult(status="no_rows", reason="keypoints_roi empty")

    labels_raw = run_group.attrs.get("keypoint_labels")
    if not isinstance(labels_raw, (list, tuple)) or len(labels_raw) != n_keypoints:
        return BackfillResult(status="missing_labels", reason="keypoint_labels missing or mismatched")
    keypoint_labels = [str(label) for label in labels_raw]

    schema = resolve_metric_schema_for_group(run_group, required=False)
    if schema is None:
        return BackfillResult(status="no_schema", reason="no metric schema resolved from pose_schema")

    has_all_arrays = all(name in run_group for name in DERIVED_METRIC_ARRAY_NAMES)
    if widen_existing:
        if not has_all_arrays:
            return BackfillResult(status="no_arrays_to_widen")
        return _widen_run_group(
            root,
            run_group,
            schema=schema,
            keypoint_labels=keypoint_labels,
            apply=apply,
            run_path=run_path,
            backup_dir=backup_dir,
        )
    if has_all_arrays and not overwrite_existing:
        if apply and finalize_migration:
            finalized = _finalize_migration_if_complete(run_group, keypoint_labels)
            return BackfillResult(status="skipped_existing", finalized_migration=finalized)
        return BackfillResult(status="skipped_existing")

    refined_success = (
        np.asarray(run_group["refined_success"][:], dtype=bool)
        if "refined_success" in run_group
        else np.ones((rows,), dtype=bool)
    )
    if refined_success.shape[0] != rows:
        return BackfillResult(
            status="shape_mismatch",
            reason=f"refined_success length {refined_success.shape[0]} != keypoints rows {rows}",
        )

    source_crop_run = _as_text(run_group.attrs.get("source_crop_run"))
    roi_diagonal = _resolve_roi_diagonal(root, source_crop_run)
    keypoints_roi = np.asarray(keypoints[:], dtype=np.float64)
    keypoints_roi[~refined_success] = np.nan

    if apply:
        storage = ensure_derived_metric_storage(
            run_group,
            schema=schema,
            row_count=rows,
            chunk_len=_chunk_len(run_group, rows),
            roi_diagonal=roi_diagonal,
            overwrite=True,
        )
        update_derived_metric_rows(
            storage,
            row_indexer=slice(None),
            keypoints_roi=keypoints_roi,
            keypoint_labels=keypoint_labels,
            roi_diagonal=roi_diagonal,
        )
        finalized = False
        if finalize_migration:
            finalized = _finalize_migration_if_complete(run_group, keypoint_labels)
        return BackfillResult(status="ok", finalized_migration=finalized)
    return BackfillResult(status="ok")


def _widen_run_group(
    root: zarr.Group,
    run_group: zarr.Group,
    *,
    schema,
    keypoint_labels: list[str],
    apply: bool,
    run_path: Optional[Path],
    backup_dir: Optional[Path],
) -> BackfillResult:
    """Give a run one derived-metric column per schema metric, keeping stored values.

    Unlike ``--overwrite-existing`` this never recomputes a stored column. A
    run seeded from a smaller skeleton keeps its stored measurements for every
    row, including rows whose ``refined_success`` is false.
    """

    normalization = run_group.attrs.get("derived_metric_normalization")
    stored_diagonal = (
        normalization.get("roi_diagonal") if isinstance(normalization, dict) else None
    )
    roi_diagonal = (
        float(stored_diagonal)
        if stored_diagonal is not None
        # Without a stored normalization, the crop run comes from the shared
        # lineage resolver, which refuses a missing or unsafe run name.
        else _resolve_roi_diagonal(
            root, keypoint_source_crop_run_from_attributes(run_group.attrs)
        )
    )
    keypoints_roi = np.asarray(run_group["keypoints_roi"][:], dtype=np.float64)
    plan = plan_widened_derived_metrics(
        run_group,
        schema=schema,
        keypoints_roi=keypoints_roi,
        keypoint_labels=keypoint_labels,
        roi_diagonal=roi_diagonal,
    )
    if plan is None:
        return BackfillResult(status="width_ok")
    summary = (
        f"{plan['stored_width']} -> {plan['schema_width']} columns, {plan['rows']} rows, "
        f"{plan['rows_with_a_new_valid_metric']} rows gain a valid new metric"
    )
    if not apply:
        return BackfillResult(status="widened", reason=summary)
    if run_path is None or backup_dir is None:
        raise ValueError("Widening needs --backup-dir.")
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in DERIVED_METRIC_ARRAY_NAMES:
        # copytree refuses an existing destination: a backup is never replaced.
        shutil.copytree(run_path / name, backup_dir / name)
    storage = write_widened_derived_metrics(
        run_group,
        plan,
        schema=schema,
        chunk_len=_chunk_len(run_group, int(plan["rows"])),
        roi_diagonal=roi_diagonal,
    )
    for array, key in (
        (storage.values, "values"),
        (storage.values_norm, "values_norm"),
        (storage.valid, "valid"),
    ):
        if not np.array_equal(np.asarray(array[:]), plan[key], equal_nan=key != "valid"):
            raise RuntimeError(f"Widened {key} did not read back as written.")
    return BackfillResult(status="widened", reason=summary + f"; backup {backup_dir}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill schema-driven derived keypoint metrics on refined keypoint runs."
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Recording roots or zarr paths.")
    parser.add_argument("--recursive", action="store_true", help="Search recursively for zarr archives.")
    parser.add_argument(
        "--zarr-use",
        choices=["analysis", "training", "any"],
        default="analysis",
        help="Filter zarr archives by purpose (default: analysis).",
    )
    parser.add_argument("--all-runs", action="store_true", help="Backfill all refined keypoint runs (default: latest).")
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Rewrite derived-metric arrays for runs where they already exist.",
    )
    parser.add_argument(
        "--finalize-migration",
        action="store_true",
        help="Mark migration_status completed when required new keypoints are fully populated.",
    )
    parser.add_argument(
        "--widen-existing",
        action="store_true",
        help=(
            "Give runs whose stored derived-metric arrays are narrower than their schema "
            "one column per metric, keeping every stored value and computing only the "
            "missing columns."
        ),
    )
    parser.add_argument("--run", help="Only this refined keypoint run (default: latest).")
    parser.add_argument(
        "--backup-dir",
        type=Path,
        help="Required with --widen-existing --apply: the old arrays are copied here first.",
    )
    parser.add_argument("--apply", action="store_true", help="Apply updates (default: dry-run).")
    args = parser.parse_args(argv)
    if args.widen_existing and args.overwrite_existing:
        parser.error("--widen-existing keeps stored values; --overwrite-existing replaces them.")
    if args.widen_existing and args.apply and args.backup_dir is None:
        parser.error("--widen-existing --apply needs --backup-dir.")

    roots = list(args.paths) if args.paths else [Path("/nvme1/recordings")]
    counts = {
        "zarr_scanned": 0,
        "runs_considered": 0,
        "ok": 0,
        "skipped_existing": 0,
        "no_keypoints": 0,
        "bad_shape": 0,
        "no_rows": 0,
        "missing_labels": 0,
        "no_schema": 0,
        "shape_mismatch": 0,
        "missing_refined": 0,
        "filtered_zarr_use": 0,
        "errors": 0,
        "migrations_finalized": 0,
        "widened": 0,
        "width_ok": 0,
        "no_arrays_to_widen": 0,
    }

    any_zarr = False
    for zarr_path in _iter_zarr(roots, recursive=bool(args.recursive)):
        any_zarr = True
        counts["zarr_scanned"] += 1
        try:
            # An edit tool reads and writes the store's own metadata, never a
            # consolidated snapshot of it. Through a consolidated view, deleting
            # and recreating arrays left them invisible to unconsolidated
            # readers (the labeling app) while still present on disk.
            root = zarr.open_group(
                str(zarr_path), mode="a" if args.apply else "r", use_consolidated=False
            )
            if args.zarr_use != "any":
                observed_use = _infer_zarr_use(root, zarr_path)
                if observed_use != args.zarr_use:
                    counts["filtered_zarr_use"] += 1
                    continue
            refined_parent = _pick_refined_parent(root)
            if refined_parent is None:
                counts["missing_refined"] += 1
                continue
            run_names = _select_run_names(refined_parent, all_runs=bool(args.all_runs))
            if args.run:
                run_names = [args.run] if args.run in refined_parent else []
            if not run_names:
                counts["missing_refined"] += 1
                continue
            for run_name in run_names:
                counts["runs_considered"] += 1
                run_path = Path(zarr_path) / refined_parent.path / run_name
                kwargs = dict(
                    overwrite_existing=bool(args.overwrite_existing),
                    apply=bool(args.apply),
                    finalize_migration=bool(args.finalize_migration),
                    widen_existing=bool(args.widen_existing),
                    run_path=run_path,
                    backup_dir=(
                        args.backup_dir / Path(zarr_path).name / run_name
                        if args.backup_dir is not None
                        else None
                    ),
                )
                if args.widen_existing and args.apply:
                    # The lock keypoint Apply holds: no row is written mid-widen.
                    with archive_metadata_publication_lock(str(zarr_path)):
                        result = _backfill_run_group(root, refined_parent[run_name], **kwargs)
                else:
                    result = _backfill_run_group(root, refined_parent[run_name], **kwargs)
                counts[result.status] += 1
                if args.widen_existing and result.status == "widened":
                    print(f"{zarr_path} {run_name}: {result.reason}")
                if result.finalized_migration:
                    counts["migrations_finalized"] += 1
        except Exception as exc:
            counts["errors"] += 1
            print(f"error: {zarr_path}: {exc}")

    if not any_zarr:
        print("No zarr files found.")
        return 1

    mode = "Applied" if args.apply else "Dry run"
    print(
        "Keypoint derived-metric backfill: "
        f"scope={args.zarr_use} zarr_scanned={counts['zarr_scanned']} "
        f"runs_considered={counts['runs_considered']} filtered_zarr_use={counts['filtered_zarr_use']} "
        f"missing_refined={counts['missing_refined']} errors={counts['errors']}"
    )
    print(
        f"{mode} ok={counts['ok']} skipped_existing={counts['skipped_existing']} "
        f"no_schema={counts['no_schema']} missing_labels={counts['missing_labels']} "
        f"shape_mismatch={counts['shape_mismatch']} migrations_finalized={counts['migrations_finalized']}"
    )
    if args.widen_existing:
        print(
            f"{mode} widened={counts['widened']} width_ok={counts['width_ok']} "
            f"no_arrays_to_widen={counts['no_arrays_to_widen']}"
        )
    return 0 if counts["errors"] == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
