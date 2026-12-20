"""Seed a reviewable detection run on a training base from the realtime detections.

While a recording is made, Orange's detector picks one box per frame and the
crop recorder logs it. Intake mirrors that log into the recording's analysis
Zarr as the canonical crop ledger and records which detector ran. This tool
reads both from that Zarr and writes the boxes for the frames a published
training base holds into a new ``refined_detect_runs`` entry on the base,
through the same writer the box-table import uses. No file outside the two
Zarrs is read or written.

Each box keeps the detector's own confidence. The ledger's rectangle is
``[x, y, w, h]`` in full-frame pixels; it is stored as ``[cx, cy, w, h]``
normalised to the camera's full frame and is otherwise unchanged. A ledger
that does not declare that layout is refused.

A frame gets no box when the ledger has no row for it, when the detector
found nothing, or when the box leaves the camera frame. Those frames are
counted in the run's record and left for the reviewer to draw.

The boxes are unreviewed candidates. The run is selector-ineligible and has
no review status, no frame-review contract and no frame decisions, so the
merged training export still requires review in the labeling web app and
``accept_detect_review``.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from fisheye.shared.acquisition_crop_stream_ledger import (
    ACQUISITION_CROP_LEDGER_RUNS_GROUP,
    validate_current_acquisition_crop_stream_ledger,
)
from fisheye.shared.acquisition_realtime_products import read_realtime_products_record
from fisheye.shared.crop_geometry import bbox_img_xyxy_to_norm_cxcywh
from fisheye.shared.instance_keys import resolve_recording_identity
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.utils.import_refined_detect_boxes import (
    REFINED_FAMILY,
    read_candidate_base,
    write_unreviewed_candidate_run,
)

TOOL_NAME = "seed_refined_detect_from_realtime_ledger"
RUN_PREFIX = "refined_realtime_seed_"
SEED_REASON = "realtime_ledger_seed_unreviewed"
SEED_OPERATION = "realtime_ledger_seed"
SOURCE_LEDGER_ATTR = "source_realtime_detection_ledger"
CROP_STREAM_PATH = "analysis/acquisition_video_streams/streams/crop"
BOX_COORDINATE_SPACE = "full_frame_pixels"
BOX_LAYOUT = "xywh_top_left"
# What the recorder says about each box; kept in the run's record.
_DECLARED_COLUMNS = (
    "detection_rect_coordinate_space",
    "detection_rect_layout",
    "detection_rect_semantics",
    "detection_source",
    "selection_policy",
)
_DETECTOR_FIELDS = ("model_id", "engine_sha256", "weights_sha256", "onnx_sha256", "backend")


def _detector_identity(analysis_root: Any) -> dict[str, Any]:
    """Which detector made the realtime boxes, from the recording's own record."""

    record = read_realtime_products_record(analysis_root)
    if record is None:
        raise ValueError(
            "The recording's Zarr has no realtime-products record, so it does "
            "not say which detector made the realtime boxes."
        )
    detections = (record.get("products") or {}).get("detections") or {}
    model = detections.get("model") or {}
    if detections.get("status") != "present" or not all(
        isinstance(model.get(name), str) and model.get(name)
        for name in ("model_id", "engine_sha256")
    ):
        raise ValueError(
            "The recording's realtime-products record does not identify the "
            "detector (model id and engine SHA-256) that made the realtime boxes."
        )
    identity = {name: model[name] for name in _DETECTOR_FIELDS if model.get(name)}
    identity["realtime_products_record_sha256"] = record["record_sha256"]
    return identity


def _declared_values(run: Any, rows: np.ndarray) -> dict[str, list[str]]:
    """The recorder's own description of the boxes on ``rows``."""

    code_maps = run.attrs.get("categorical_code_maps") or {}
    declared: dict[str, list[str]] = {}
    for name in _DECLARED_COLUMNS:
        mapping = code_maps.get(name)
        if not isinstance(mapping, dict) or f"{name}_codes" not in run:
            raise ValueError(f"The crop ledger does not record {name}.")
        labels = {int(code): str(value) for value, code in mapping.items()}
        codes = np.unique(np.asarray(run[f"{name}_codes"][:])[rows])
        declared[name] = sorted(labels[int(code)] for code in codes)
    return declared


def plan_seed(training_root: Any, analysis_root: Any) -> dict[str, Any]:
    """Match the base's frames to the ledger's boxes. Writes nothing."""

    base = read_candidate_base(training_root)
    recording_id = resolve_recording_identity(analysis_root.attrs)
    if recording_id != base["recording_id"]:
        raise ValueError(
            f"The recording Zarr is {recording_id!r} but the training base is "
            f"for {base['recording_id']!r}."
        )
    frame_height, frame_width = base["source_frame_shape_hw"]
    video = analysis_root.attrs.get("source_video_metadata")
    if isinstance(video, dict) and "width" in video and "height" in video:
        if [int(video["height"]), int(video["width"])] != [frame_height, frame_width]:
            raise ValueError(
                f"The recording's full frame is {int(video['height'])}x"
                f"{int(video['width'])} (height x width) but the training base "
                f"holds {frame_height}x{frame_width} frames."
            )

    publication = validate_current_acquisition_crop_stream_ledger(analysis_root)
    run = analysis_root[CROP_STREAM_PATH][ACQUISITION_CROP_LEDGER_RUNS_GROUP][
        publication.run_name
    ]
    detector = _detector_identity(analysis_root)

    ledger_frames = np.asarray(run["source_recording_frame_indices"][:], dtype=np.int64)
    if ledger_frames.size == 0 or np.any(np.diff(ledger_frames) <= 0):
        raise ValueError("The crop ledger is not one row per increasing recording frame.")
    wanted = base["source_frame_indices"]
    ledger_rows = np.minimum(
        np.searchsorted(ledger_frames, wanted), ledger_frames.shape[0] - 1
    )
    in_ledger = ledger_frames[ledger_rows] == wanted
    detected = (
        in_ledger
        & np.asarray(run["detection_rect_valid"][:], dtype=bool)[ledger_rows]
        & np.asarray(run["has_detection"][:], dtype=bool)[ledger_rows]
        & ~np.asarray(run["blank_frame"][:], dtype=bool)[ledger_rows]
    )
    if not detected.any():
        raise ValueError(
            "The realtime detector found nothing on any frame the training base holds."
        )

    declared = _declared_values(run, ledger_rows[detected])
    if declared["detection_rect_coordinate_space"] != [BOX_COORDINATE_SPACE] or declared[
        "detection_rect_layout"
    ] != [BOX_LAYOUT]:
        raise ValueError(
            "The crop ledger's boxes are not declared as "
            f"{BOX_LAYOUT} in {BOX_COORDINATE_SPACE}: "
            f"{declared['detection_rect_layout']} in "
            f"{declared['detection_rect_coordinate_space']}."
        )

    xywh = np.asarray(run["source_detection_xywh"][:], dtype=np.float64)[ledger_rows]
    confidence = np.asarray(run["source_detection_confidence"][:], dtype=np.float64)[
        ledger_rows
    ]
    xyxy = np.stack(
        [xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]], axis=1
    )
    checked = xyxy[detected]
    if (
        not np.isfinite(checked).all()
        or (xywh[detected, 2:] <= 0.0).any()
        or not np.isfinite(confidence[detected]).all()
    ):
        raise ValueError(
            "The crop ledger holds a detected row whose box or confidence is "
            "not a finite, positive-size value."
        )
    with np.errstate(invalid="ignore"):
        inside = (
            (xyxy[:, 0] >= 0.0)
            & (xyxy[:, 1] >= 0.0)
            & (xyxy[:, 2] <= float(frame_width))
            & (xyxy[:, 3] <= float(frame_height))
        )
    kept = detected & inside
    if not kept.any():
        raise ValueError("Every realtime box on the training base's frames leaves the camera frame.")
    boxes = bbox_img_xyxy_to_norm_cxcywh(
        xyxy[kept], width=int(frame_width), height=int(frame_height)
    )
    frames_total = int(base["frame_count"])
    return {
        "recording_id": recording_id,
        "frames": frames_total,
        "source_frame_shape_hw": [int(frame_height), int(frame_width)],
        "boxes": int(np.count_nonzero(kept)),
        "frames_without_box": {
            "frame_not_in_ledger": int(np.count_nonzero(~in_ledger)),
            "no_realtime_detection": int(np.count_nonzero(in_ledger & ~detected)),
            "box_leaves_camera_frame": int(np.count_nonzero(detected & ~inside)),
        },
        "ledger_run": publication.run_name,
        "ledger_record_sha256": publication.record_sha256,
        "ledger_source_metadata_sha256": publication.source_metadata_sha256,
        "ledger_schema_id": str(run.attrs.get("schema_id") or ""),
        "ledger_schema_version": run.attrs.get("schema_version"),
        "declared": declared,
        "detector": detector,
        # Stored-frame rows of the base, in order; one box per frame at most.
        "_frame_indices": np.flatnonzero(kept).astype(np.int32),
        "_boxes": boxes,
        "_confidence": confidence[kept].astype(np.float32),
    }


def _sibling_analysis_zarr(training_zarr: Path) -> Path:
    candidates = sorted(training_zarr.resolve().parent.glob("*_analysis.zarr"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one *_analysis.zarr beside {training_zarr}; found "
            f"{len(candidates)}. Name the recording's Zarr with --analysis-zarr."
        )
    return candidates[0]


def seed_refined_detect_from_realtime_ledger(
    training_zarr: Path,
    *,
    analysis_zarr: Path | None = None,
    run_name: str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    training_zarr = Path(training_zarr)
    analysis_zarr = (
        Path(analysis_zarr).expanduser().resolve()
        if analysis_zarr is not None
        else _sibling_analysis_zarr(training_zarr)
    )
    # The recording's Zarr is only ever read.
    analysis_root = open_zarr_group_direct(analysis_zarr, mode="r")
    root = open_zarr_group_direct(training_zarr, mode="a" if apply else "r")
    plan = plan_seed(root, analysis_root)
    frame_indices = plan.pop("_frame_indices")
    boxes = plan.pop("_boxes")
    confidence = plan.pop("_confidence")
    run_name = run_name or (
        f"{RUN_PREFIX}{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    report = {
        "zarr_path": str(training_zarr),
        "analysis_zarr_path": str(analysis_zarr),
        "refined_run": run_name,
        **plan,
    }
    existing = root.get(REFINED_FAMILY)
    if existing is not None and run_name in existing:
        raise ValueError(f"{REFINED_FAMILY}/{run_name} already exists")
    if not apply:
        return {**report, "status": "would_write"}

    rows = int(boxes.shape[0])
    ledger_path = (
        f"{analysis_zarr}/{CROP_STREAM_PATH}/{ACQUISITION_CROP_LEDGER_RUNS_GROUP}/"
        f"{plan['ledger_run']}"
    )
    parameters = {
        "method": SEED_OPERATION,
        "source_ledger_record_sha256": plan["ledger_record_sha256"],
        "boxes_changed": False,
    }
    write_unreviewed_candidate_run(
        root,
        zarr_path=training_zarr,
        run_name=run_name,
        frame_count=plan["frames"],
        source_frame_shape_hw=plan["source_frame_shape_hw"],
        frame_indices=frame_indices,
        boxes=boxes,
        class_ids=np.zeros(rows, dtype=np.int32),
        confidence_scores=confidence,
        reason=SEED_REASON,
        operation=SEED_OPERATION,
        parameters=parameters,
        source_attr=SOURCE_LEDGER_ATTR,
        source_record={
            "analysis_zarr_path": str(analysis_zarr),
            "recording_id": plan["recording_id"],
            "ledger_path": ledger_path,
            "ledger_run": plan["ledger_run"],
            "ledger_record_sha256": plan["ledger_record_sha256"],
            "ledger_source_metadata_sha256": plan["ledger_source_metadata_sha256"],
            "ledger_schema_id": plan["ledger_schema_id"],
            "ledger_schema_version": plan["ledger_schema_version"],
            **plan["declared"],
            "detector": plan["detector"],
            "confidence_source": "realtime_detector",
            "box_count": rows,
            "frames_without_box": plan["frames_without_box"],
            "review_state": "unreviewed_candidate",
        },
        source_context={
            "selection_policy": "realtime_ledger_seed_one_box_per_frame",
            "source_ledger_record_sha256": plan["ledger_record_sha256"],
        },
        tool_name=TOOL_NAME,
        input_artifacts=[
            {
                "role": "acquisition_crop_ledger",
                "path": ledger_path,
                "sha256": plan["ledger_record_sha256"],
            }
        ],
    )
    return {**report, "status": "written"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path, help="published sampled training base")
    parser.add_argument(
        "--analysis-zarr",
        type=Path,
        default=None,
        help="the recording's analysis Zarr; default is the one beside the base",
    )
    parser.add_argument("--run-name", default=None, help="name of the refined run to create")
    parser.add_argument("--apply", action="store_true", help="write the run; without it nothing changes")
    args = parser.parse_args(argv)
    result = seed_refined_detect_from_realtime_ledger(
        args.zarr_path,
        analysis_zarr=args.analysis_zarr,
        run_name=args.run_name,
        apply=args.apply,
    )
    json.dump({"tool": TOOL_NAME, **result}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
