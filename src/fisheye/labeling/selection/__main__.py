"""``scripts/py -m fisheye.labeling.selection plan-masks ...``"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .mask_plan import MaskSelectionPolicy, plan_mask_selection
from .mask_source import open_mask_selection_source
from .mask_tasks import mask_task_manifest
from .record import write_selection_record


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fisheye.labeling.selection",
        description="Choose which rows labelers see, and record why.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    masks = commands.add_parser(
        "plan-masks",
        help="Select subject-mask rows and write the selection record.",
        description=(
            "Reads the source read-only. Writes a selection record, and for a "
            "training zarr a task manifest for labeling_work import-tasks. "
            "Nothing is imported and no zarr is changed."
        ),
    )
    defaults = MaskSelectionPolicy()
    masks.add_argument("--source", required=True, help="Analysis or training zarr.")
    masks.add_argument("--subject-run", default=None)
    masks.add_argument("--component", default=defaults.component)
    masks.add_argument("--count", type=int, default=defaults.count)
    masks.add_argument(
        "--full-bouts",
        type=int,
        default=defaults.full_bouts,
        help="Whole swim bouts to include, every frame, on top of --count.",
    )
    masks.add_argument(
        "--full-bout-max-frames", type=int, default=defaults.full_bout_max_frames
    )
    masks.add_argument("--pool-size", type=int, default=defaults.pool_size)
    masks.add_argument(
        "--no-swim-bouts",
        action="store_true",
        help="Skip the bout rules; their rows go to time coverage.",
    )
    masks.add_argument("--output", required=True, help="Selection record (JSON).")
    masks.add_argument(
        "--tasks-output",
        default=None,
        help="Task manifest (JSON). Training zarr sources only.",
    )
    masks.add_argument("--refined-run", default=None)
    masks.add_argument(
        "--tasks",
        type=int,
        default=1,
        help="Split the selection into this many row-disjoint tasks.",
    )
    masks.add_argument(
        "--assignees",
        default=None,
        help="Comma-separated labelers, one per task (sets --tasks).",
    )
    masks.add_argument("--priority", type=int, default=0)
    masks.add_argument(
        "--split-empty-seed",
        action="store_true",
        help=(
            "Put the selected rows whose seed left the component empty, and that "
            "nobody has drawn, in their own task ahead of the others. Needs "
            "--refined-run (the editable run made from a mask seed)."
        ),
    )
    masks.add_argument(
        "--empty-seed-priority",
        type=int,
        default=70,
        help="Priority of the task holding the empty-seed rows.",
    )
    return parser


def _empty_seed_rows(source_path: str, refined_run: str, component: str, rows: list[int]) -> list[int]:
    """Selected rows the shared seed rule leaves unsupervised for ``component``."""

    from fisheye.shared.subject_mask_seed_validity import refined_run_row_validity

    valid = refined_run_row_validity(source_path, refined_run, [component])
    if valid is None:  # not made from a seed: nothing was left empty by a model
        return []
    return [row for row in rows if not bool(valid[row, 0])]


ROWS_LEFT_OUT_REASON = (
    "their crop pixels have no named format, so the model was not run on them and a mask "
    "drawn on them could not be exported"
)


def _rows_without_named_crop_pixels(source_path: str, refined_run: str, rows: list[int]) -> list[int]:
    """Selected rows the mask seed wrote as ``crop_pixels_not_named``. Reads only.

    The editable run names the seed it was made from (``seed_validity``); the
    seed stores a reason per row and component. A run not made from a seed, or
    a seed without reasons, leaves no row out.
    """

    from fisheye.segmentation.subject_mask_seed_validation import (
        CROP_PIXELS_NOT_NAMED_REASON,
        SEED_REASON_ARRAY,
        SEED_REASON_CODES,
    )
    from fisheye.shared.zarr_helpers import open_zarr_group_direct

    root = open_zarr_group_direct(source_path, mode="r")
    try:
        refined = root["refined_subject_masks_runs"][str(refined_run)]
    except KeyError:
        return []
    record = refined.attrs.get("seed_validity")
    seed_name = record.get("source_run") if isinstance(record, dict) else None
    if not seed_name or record.get("source_stage") != "subject_mask_runs":
        return []
    try:
        seed = root["subject_mask_runs"][str(seed_name)]
    except KeyError:
        return []
    if SEED_REASON_ARRAY not in seed:
        return []
    reasons = seed[SEED_REASON_ARRAY][:]
    code = SEED_REASON_CODES[CROP_PIXELS_NOT_NAMED_REASON]
    unnamed = (reasons == code).any(axis=1)
    return [row for row in rows if 0 <= row < len(unnamed) and bool(unnamed[row])]


def _plan_masks(args: argparse.Namespace) -> int:
    output = Path(args.output).expanduser().resolve()
    tasks_output = (
        Path(args.tasks_output).expanduser().resolve() if args.tasks_output else None
    )
    for path in (output, tasks_output):
        if path is not None and path.exists():
            raise FileExistsError(f"{path} already exists; choose a new path.")
    policy = MaskSelectionPolicy(
        component=args.component,
        count=args.count,
        full_bouts=args.full_bouts,
        full_bout_max_frames=args.full_bout_max_frames,
        pool_size=args.pool_size,
        use_swim_bouts=not args.no_swim_bouts,
    )
    source = open_mask_selection_source(args.source, args.subject_run)
    record = plan_mask_selection(source, policy)
    selected_rows = [int(row["source_row"]) for row in record["rows"]]
    rows_left_out: list[int] = []
    if tasks_output is not None and args.refined_run:
        rows_left_out = _rows_without_named_crop_pixels(
            str(record["source"]["path"]), args.refined_run, selected_rows
        )
    empty_seed_rows = None
    if args.split_empty_seed:
        if tasks_output is None or not args.refined_run:
            raise ValueError("--split-empty-seed needs --tasks-output and --refined-run.")
        empty_seed_rows = _empty_seed_rows(
            str(record["source"]["path"]),
            args.refined_run,
            str(record["component"]),
            [row for row in selected_rows if row not in set(rows_left_out)],
        )
    manifest = (
        mask_task_manifest(
            record,
            record_path=output,
            refined_run=args.refined_run,
            priority=args.priority,
            parts=args.tasks,
            empty_seed_rows=empty_seed_rows,
            empty_seed_priority=args.empty_seed_priority,
            rows_left_out=rows_left_out,
            rows_left_out_reason=ROWS_LEFT_OUT_REASON if rows_left_out else None,
            assignees=(
                [name.strip() for name in args.assignees.split(",") if name.strip()]
                if args.assignees
                else None
            ),
        )
        if tasks_output is not None
        else None
    )
    write_selection_record(record, output)
    if manifest is not None and tasks_output is not None:
        fd = os.open(tasks_output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, indent=1) + "\n")
    print(
        json.dumps(
            {
                "record": str(output),
                "tasks": str(tasks_output) if tasks_output else None,
                "selection_digest": record["selection_digest"],
                "source_editable": source.editable,
                "row_count": len(record["rows"]),
                "empty_seed_rows": empty_seed_rows,
                "rows_without_named_crop_pixels": rows_left_out,
                "counts": record["counts"],
                "swim_bouts": record["signals"]["swim_bouts"] is not None,
            },
            indent=1,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "plan-masks":
        return _plan_masks(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())
