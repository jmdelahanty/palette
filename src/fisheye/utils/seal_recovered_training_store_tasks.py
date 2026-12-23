#!/usr/bin/env python3
"""Seal one task per recovered training store for the runner's chain.

The ``recovered_training_store`` chain
(``workflows/chains/recovered_training_store.json``) gives a recovered store
(``<recording>_recovered_training.zarr``, a recording whose video no longer
exists) its frame base, its reviewed boxes as an accepted run and, where every
frame has a reviewed point, boxes centred on that point as an accepted run.

The runner chooses nothing. This command reads each store (read-only) for its
recording identity, names every run from ``--run-tag``, and freezes the
decisions a person made for the whole campaign in every task: the camera frame
size, who accepts the two runs, and the note recorded with each acceptance.
The notes should say who decided, when, and on what ground, because the
acceptance steps record them as written.

It writes only inside ``--campaign-dir``. An existing task is kept if it is
byte for byte what this command would write, and refused otherwise: a changed
decision needs a new campaign folder or run tag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Optional, Sequence

from fisheye.flow.chain import seal_task
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.training.recover_merged_training_recording import (
    HEAD_LABELS,
    SOURCE_ONLY_SCHEMA_ID,
)

CHAIN_ID = "recovered_training_store"
_RUN_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_]{0,47}")
_RECORDING_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _write_once(path: Path, text: str, *, what: str) -> str:
    """Write ``text`` unless the file already holds exactly it; return its sha256."""

    data = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(
                f"{what} already exists with different content: {path}. "
                "Use a new campaign folder or run tag."
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def seal_store(
    store: Path,
    *,
    campaign_dir: Path,
    run_tag: str,
    camera_frame_hw: Sequence[int],
    reviewer: str,
    boxes_acceptance_note: str,
    anchor_acceptance_note: str,
    anchor: str = "swim_bladder",
) -> dict[str, Any]:
    store = Path(store).expanduser().resolve()
    root = open_zarr_group_direct(store, mode="r")
    if root.attrs.get("schema_id") != SOURCE_ONLY_SCHEMA_ID:
        raise ValueError(f"{store} is not a {SOURCE_ONLY_SCHEMA_ID} store.")
    recording_id = str(root.attrs.get("recording_id") or "")
    if not _RECORDING_ID.fullmatch(recording_id):
        raise ValueError(f"{store} does not name a usable recording id ({recording_id!r}).")
    if anchor not in HEAD_LABELS:
        raise ValueError(f"The recovered pose rows have no point named {anchor!r}.")
    height, width = (int(value) for value in camera_frame_hw)
    if height <= 0 or width <= 0:
        raise ValueError("The camera frame size must be two positive whole numbers.")
    for label, text in (("reviewer", reviewer), ("boxes acceptance note", boxes_acceptance_note),
                        ("anchor acceptance note", anchor_acceptance_note)):
        if not text.strip():
            raise ValueError(f"The {label} must not be empty.")
    boxes_run = f"refined_recovered_boxes_{run_tag}"
    anchor_run = f"refined_{anchor}_boxes_{run_tag}"
    frames = int(root["recovered_sources/detect/images_ds"].shape[0])
    pose_rows = (
        int(root["recovered_sources/pose/roi_images"].shape[0])
        if "recovered_sources/pose" in root
        else 0
    )
    task = seal_task(CHAIN_ID, recording_id, {
        "training_zarr": str(store),
        "camera_frame_height": str(height),
        "camera_frame_width": str(width),
        "base_path": str(store / "raw_video"),
        "boxes_run": boxes_run,
        "boxes_run_path": str(store / "refined_detect_runs" / boxes_run),
        "boxes_decision_path": str(store / "detect_frame_decision_runs" / boxes_run),
        "anchor": anchor,
        "anchor_run": anchor_run,
        "anchor_run_path": str(store / "refined_detect_runs" / anchor_run),
        "anchor_decision_path": str(store / "detect_frame_decision_runs" / anchor_run),
        "reviewer": reviewer,
        "boxes_acceptance_note": boxes_acceptance_note,
        "anchor_acceptance_note": anchor_acceptance_note,
    })
    task_path = campaign_dir / "tasks" / f"{recording_id}.json"
    _write_once(task_path, json.dumps(task, indent=2, sort_keys=True) + "\n", what="Task")
    return {
        "recording": recording_id,
        "task": str(task_path),
        "task_sha256": task["task_sha256"],
        "training_zarr": str(store),
        "frames": frames,
        "pose_rows": pose_rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--campaign-dir", type=Path, required=True,
                        help="Campaign folder; tasks/ is written inside it.")
    parser.add_argument("--store", type=Path, action="append", required=True,
                        help="A recovered training store; repeat for each store.")
    parser.add_argument("--run-tag", required=True, help="Suffix for every run name of this campaign.")
    parser.add_argument("--camera-frame-hw", type=int, nargs=2, required=True,
                        metavar=("HEIGHT", "WIDTH"), help="Camera frame size, for example 4512 4512.")
    parser.add_argument("--reviewer", required=True, help="Who accepts the two runs.")
    parser.add_argument("--boxes-acceptance-note", required=True,
                        help="Recorded with the acceptance of the recovered boxes.")
    parser.add_argument("--anchor-acceptance-note", required=True,
                        help="Recorded with the acceptance of the anchor boxes.")
    parser.add_argument("--anchor", default="swim_bladder",
                        help="Keypoint the anchor boxes are centred on (default: swim_bladder).")
    args = parser.parse_args(argv)
    if not _RUN_TAG.fullmatch(args.run_tag):
        parser.error(f"--run-tag must match {_RUN_TAG.pattern}")
    campaign_dir = args.campaign_dir.expanduser().resolve()
    sealed = [
        seal_store(
            path, campaign_dir=campaign_dir, run_tag=args.run_tag,
            camera_frame_hw=list(args.camera_frame_hw), reviewer=args.reviewer,
            boxes_acceptance_note=args.boxes_acceptance_note,
            anchor_acceptance_note=args.anchor_acceptance_note, anchor=args.anchor,
        )
        for path in args.store
    ]
    json.dump({"chain_id": CHAIN_ID, "campaign_dir": str(campaign_dir), "sealed": sealed},
              sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
