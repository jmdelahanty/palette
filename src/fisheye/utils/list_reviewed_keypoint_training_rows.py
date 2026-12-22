#!/usr/bin/env python3
"""List the reviewed keypoint rows of one skeleton across training zarrs.

For each training zarr the command takes the one refined keypoint run of the
requested skeleton whose review state matches (``approved`` by default) and
lists its ``usable_keypoints`` rows and their points. It reads the zarrs
themselves; the registry is used only to find them and is opened read-only,
so it is never migrated or written.

The command refuses, and writes nothing, when a zarr has more than one
matching run or when a chosen run is inconsistent. Zarrs with no matching
run are reported, not refused.

Outputs in ``--out-dir``:

- ``selection.json``: the chosen run per zarr, and the zarrs whose runs of
  this skeleton are not in the requested review state.
- ``rows.parquet``: one row per usable row (crop, frame and pixel source).
- ``points.parquet``: one row per point of a usable row, in crop pixels,
  with its origin.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterable, Optional
from urllib.parse import quote

import zarr

from fisheye.registry.db import RegistryPaths
from fisheye.shared.keypoint_review_state import APPROVED, KEYPOINT_REVIEW_STATES
from fisheye.shared.system_metadata import build_invocation_record
from fisheye.training.reviewed_keypoint_selection import (
    SELECTION_SCHEMA_ID,
    SELECTION_SCHEMA_VERSION,
    ReviewedKeypointSelectionError,
    build_reviewed_run_selection,
    select_reviewed_keypoint_run,
)

TRAINING_ZARR_USES = ("training", "recovered_training")
OUTPUT_FILES = ("selection.json", "rows.parquet", "points.parquet")


def _registry_training_zarrs(
    registry_path: Path, *, path_contains: Optional[str]
) -> list[tuple[Path, list[str]]]:
    """Training zarr paths in the registry, each with its dataset ids."""

    if not registry_path.is_file():
        raise FileNotFoundError(f"Registry not found: {registry_path}")
    uri = f"file:{quote(str(registry_path.resolve()), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        placeholders = ", ".join("?" for _ in TRAINING_ZARR_USES)
        found = conn.execute(
            "SELECT dataset_id, zarr_path FROM datasets "
            f"WHERE zarr_use IN ({placeholders}) AND zarr_path IS NOT NULL "
            "ORDER BY zarr_path, dataset_id",
            TRAINING_ZARR_USES,
        ).fetchall()
    finally:
        conn.close()
    by_path: dict[str, list[str]] = {}
    for dataset_id, zarr_path in found:
        if path_contains and path_contains not in str(zarr_path):
            continue
        by_path.setdefault(str(zarr_path), []).append(str(dataset_id))
    return [(Path(path), ids) for path, ids in by_path.items()]


def _write_tables(out_dir: Path, rows: dict[str, list[Any]], points: dict[str, list[Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    row_schema = pa.schema(
        [
            ("dataset_id", pa.string()),
            ("recording_id", pa.string()),
            ("zarr_path", pa.string()),
            ("refined_run", pa.string()),
            ("row_index", pa.int64()),
            ("crop_run", pa.string()),
            ("crop_height", pa.int32()),
            ("crop_width", pa.int32()),
            ("frame_index", pa.int64()),
            ("frame_index_domain", pa.string()),
            ("acquisition_frame_index", pa.int64()),
            ("crop_video_frame_index", pa.int64()),
            ("pixel_source", pa.string()),
            ("roi_origin_x", pa.int64()),
            ("roi_origin_y", pa.int64()),
        ]
    )
    point_schema = pa.schema(
        [
            ("dataset_id", pa.string()),
            ("zarr_path", pa.string()),
            ("refined_run", pa.string()),
            ("row_index", pa.int64()),
            ("point_index", pa.int32()),
            ("bodypart", pa.string()),
            ("x", pa.float64()),
            ("y", pa.float64()),
            ("origin_code", pa.int16()),
            ("origin", pa.string()),
            ("manual_edit", pa.bool_()),
        ]
    )
    pq.write_table(pa.table(rows, schema=row_schema), out_dir / "rows.parquet")
    pq.write_table(pa.table(points, schema=point_schema), out_dir / "points.parquet")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--skeleton-id",
        required=True,
        help="Skeleton to select, for example pose_skel_head_tail11_fins_v2.",
    )
    parser.add_argument(
        "--review-state",
        default=APPROVED,
        choices=KEYPOINT_REVIEW_STATES,
        help="Review state a run must have (default: approved).",
    )
    parser.add_argument(
        "--intended-use",
        help="Also require this review intended_use (for example training).",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        help="Registry to find training zarrs in, opened read-only. "
        "Defaults to the configured registry when no --zarr is given.",
    )
    parser.add_argument(
        "--path-contains",
        help="Keep only registry zarr paths containing this text.",
    )
    parser.add_argument(
        "--zarr",
        type=Path,
        action="append",
        default=[],
        help="A training zarr to read, in place of the registry. Repeatable.",
    )
    parser.add_argument("--out-dir", type=Path, help="Where to write the outputs.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output files."
    )
    cli_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(cli_argv)

    registry_path: Optional[Path] = None
    if args.zarr:
        if args.registry or args.path_contains:
            parser.error("--zarr cannot be combined with --registry or --path-contains.")
        sources = [(path, []) for path in args.zarr]
    else:
        registry_path = args.registry or RegistryPaths.from_env(Path.cwd()).path
        sources = _registry_training_zarrs(
            registry_path, path_contains=args.path_contains
        )
    if not sources:
        print("No training zarrs to read.", file=sys.stderr)
        return 2

    if args.out_dir is not None and not args.overwrite:
        existing = [name for name in OUTPUT_FILES if (args.out_dir / name).exists()]
        if existing:
            print(
                f"{args.out_dir} already holds {', '.join(existing)}; "
                "pass --overwrite to replace them.",
                file=sys.stderr,
            )
            return 2

    runs: list[dict[str, Any]] = []
    not_selected: list[dict[str, Any]] = []
    without_skeleton: list[str] = []
    missing: list[dict[str, Any]] = []
    refusals: list[str] = []
    rows: dict[str, list[Any]] = {}
    points: dict[str, list[Any]] = {}
    for zarr_path, dataset_ids in sources:
        if not zarr_path.exists():
            missing.append({"zarr_path": str(zarr_path), "dataset_ids": dataset_ids})
            continue
        root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
        try:
            chosen, of_skeleton = select_reviewed_keypoint_run(
                root,
                skeleton_id=args.skeleton_id,
                review_state=args.review_state,
                intended_use=args.intended_use,
                zarr_path=zarr_path,
            )
            if chosen is None and not of_skeleton:
                without_skeleton.append(str(zarr_path))
                continue
            if chosen is None:
                not_selected.append(
                    {
                        "zarr_path": str(zarr_path),
                        "dataset_ids": dataset_ids,
                        "reason": "no_run_in_review_state",
                        "runs_with_skeleton": [run.as_brief() for run in of_skeleton],
                    }
                )
                continue
            selection = build_reviewed_run_selection(
                root,
                zarr_path=zarr_path,
                run=chosen,
                dataset_id=dataset_ids[0] if dataset_ids else None,
            )
        except ReviewedKeypointSelectionError as exc:
            refusals.append(f"{zarr_path}: {exc}")
            continue
        record = selection["run"]
        record["dataset_ids"] = dataset_ids
        record["other_runs_with_skeleton"] = [
            run.as_brief() for run in of_skeleton if run.run_name != chosen.run_name
        ]
        runs.append(record)
        for name, values in selection["rows"].items():
            rows.setdefault(name, []).extend(values)
        for name, values in selection["points"].items():
            points.setdefault(name, []).extend(values)

    if refusals:
        print(f"Refused: {len(refusals)} zarr(s) cannot be selected.", file=sys.stderr)
        for refusal in refusals:
            print(f"  - {refusal}", file=sys.stderr)
        print("Nothing was written.", file=sys.stderr)
        return 2

    print(
        f"Selected {len(runs)} run(s) of {args.skeleton_id} in state "
        f"{args.review_state}: {sum(run['usable_row_count'] for run in runs)} usable rows."
    )
    for run in runs:
        print(
            f"  - {Path(run['zarr_path']).name} {run['refined_run']}: "
            f"{run['usable_row_count']} of {run['row_count']} rows, "
            f"{run['crop_anchoring']}, crop {run['crop_size_hw']}"
        )
    if not_selected:
        print(
            f"{len(not_selected)} zarr(s) hold runs of this skeleton, none in state "
            f"{args.review_state}:"
        )
        for entry in not_selected:
            print(f"  - {Path(entry['zarr_path']).name}")
    if missing:
        print(f"{len(missing)} registered zarr path(s) do not exist and were skipped.")
    if not runs:
        print("No run was selected; nothing was written.", file=sys.stderr)
        return 2
    if args.out_dir is None:
        print("No --out-dir given; nothing was written.")
        return 0

    manifest = {
        "schema_id": SELECTION_SCHEMA_ID,
        "schema_version": SELECTION_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "skeleton_id": args.skeleton_id,
        "review_state": args.review_state,
        "intended_use": args.intended_use,
        "registry_path": str(registry_path) if registry_path is not None else None,
        "coordinates": "crop pixels of the run's source crop run (x, y); null when a point has no position",
        "tables": {"rows": "rows.parquet", "points": "points.parquet"},
        "runs": runs,
        "not_selected": not_selected,
        "zarrs_without_skeleton": without_skeleton,
        "missing_zarrs": missing,
        "invocation": build_invocation_record(
            tool="fisheye.utils.list_reviewed_keypoint_training_rows",
            args=args,
            argv=cli_argv,
        ),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_tables(args.out_dir, rows, points)
    (args.out_dir / "selection.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Wrote {', '.join(OUTPUT_FILES)} to {args.out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
