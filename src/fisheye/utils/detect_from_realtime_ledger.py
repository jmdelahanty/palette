#!/usr/bin/env python3
"""Make a training store's detector run from the rig's own realtime boxes.

While a recording is made, the rig's detector picks one box per frame and the
crop recorder logs it. Intake mirrors that log into the recording's analysis
Zarr as the canonical crop ledger and records which detector ran. This command
reads those boxes for the frames a training store holds and publishes them as
the store's detector run, in place of running a detector on the stored frames:

    detection_artifact_runs/<artifact>   the unbound output, producer declared
    detect_runs/<run>/instances          the bound run every later step reads

From there the store is like any other: the review run is made from the
detector run, a person reviews and accepts the boxes, and crops are published.

It reads the recording's Zarr only. No CSV or JSON beside it is read. Each box
keeps the detector's own confidence. A frame gets no box when the ledger has no
row for it, when the detector found nothing, or when the box leaves the camera
frame; those frames are counted in the output's record and left for the
reviewer to draw. Nothing is clipped. The count named
``box_leaves_camera_frame`` also holds a box that ends exactly on the frame
edge when its stored form (normalized centre and size) rounds to just past the
edge; the writer refuses such a box, so it is left for the reviewer too.

The output is written on node-local scratch and imported whole, as the model
step's output is. Without ``--apply`` the command reports what it would do.

If the job stops partway, what a second attempt needs depends on where:

- Before anything landed in the store: run the same command again.
- After the output landed and before the detector run was made from it: run
  the same command with ``--reuse-artifact-if-present``.
- While a folder was being finished in the store (the import's last step): the
  folder stays, marked failed. It is never bound, never reused and never
  removed by this command, and its name is taken. Run again under a new name:
  a new ``--artifact-run-id`` if the output is the failed one, or a new
  ``--detect-run-id`` with ``--reuse-artifact-if-present`` if the output is
  complete and the detector run is the failed one. Do not delete the failed
  folder by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Optional, Sequence

import numpy as np
import zarr

from fisheye.shared.acquisition_crop_stream_ledger import (
    ACQUISITION_CROP_LEDGER_RUNS_GROUP,
    validate_current_acquisition_crop_stream_ledger,
)
from fisheye.shared.acquisition_realtime_products import read_realtime_products_record
from fisheye.shared.crop_geometry import bbox_img_xyxy_to_norm_cxcywh
from fisheye.shared.detection_producer_lifecycle import (
    DETECTION_ARTIFACT_RUN_FAMILY,
    TRAINING_LEDGER_PRODUCER_KIND,
    TRAINING_STORE_PRODUCER_SOURCE_EVIDENCE_ATTR,
)
from fisheye.shared.zarr.sampled_training_detection_publication import (
    _mapping_from_archive,
    build_and_publish_sampled_training_detection,
    publish_detection_artifact_run,
)
from fisheye.shared.zarr.training_detection_producer_artifact import (
    SCORE_SEMANTICS_DETECTOR_CONFIDENCE,
    write_training_store_detection_artifact,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct

SCHEMA_ID = "palette.training_detection_from_realtime_ledger"
SCHEMA_VERSION = 1
CROP_STREAM_PATH = "analysis/acquisition_video_streams/streams/crop"
BOX_COORDINATE_SPACE = "full_frame_pixels"
BOX_LAYOUT = "xywh_top_left"
REALTIME_CLASS_ID = 0
# What the recorder says about each box; kept in the output's record.
_DECLARED_COLUMNS = (
    "detection_rect_coordinate_space",
    "detection_rect_layout",
    "detection_rect_semantics",
    "detection_source",
    "selection_policy",
)
_DETECTOR_FIELDS = ("model_id", "engine_sha256", "weights_sha256", "onnx_sha256", "backend")
# The parts of a store the writer reads: metadata and the frame mapping.
_SKELETON_FILES = (
    "zarr.json",
    "raw_video/zarr.json",
    "raw_video/images_full/zarr.json",
)
_SKELETON_TREES = ("raw_video/original_frame_indices",)
# Shown under --help; the module docstring says the same in full.
_RECOVERY_HELP = """\
if the job stops partway:
  nothing landed in the store   run the same command again
  the output landed, no         run the same command with
  detector run yet              --reuse-artifact-if-present
  a folder in the store is      its name is taken and it is never reused or
  marked failed (the import     removed here. Run again under a new name:
  stopped at its last step)     a new --artifact-run-id if the output failed;
                                a new --detect-run-id with
                                --reuse-artifact-if-present if the output is
                                complete and the detector run failed.
                                Do not delete the failed folder by hand.
"""


def _safe_run_id(value: str, *, option: str) -> str:
    name = str(value).strip()
    if not name or "/" in name or name.startswith(".") or name in {".", ".."}:
        raise ValueError(f"{option} must be one safe non-hidden child-group name.")
    return name


def _node_local_scratch(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Node-local scratch root does not exist: {resolved}")
    if resolved in {Path("/").resolve(), Path("/tmp").resolve(), Path("/scratch").resolve()} or str(
        resolved
    ).startswith(("/groups/", "/nrs/")):
        raise ValueError("Scratch must be a bounded node-local directory, not shared storage.")
    return resolved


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
    return {"detector": identity, "record_sha256": str(record["record_sha256"])}


def _declared_values(run: Any, rows: np.ndarray) -> dict[str, list[str]]:
    """The recorder's own description of the boxes on ``rows``."""

    code_maps = run.attrs.get("categorical_code_maps") or {}
    declared: dict[str, list[str]] = {}
    for name in _DECLARED_COLUMNS:
        mapping = code_maps.get(name)
        if not isinstance(mapping, dict) or f"{name}_codes" not in run:
            raise ValueError(f"The crop ledger does not record {name}.")
        labels = {int(code): str(label) for label, code in mapping.items()}
        codes = np.unique(np.asarray(run[f"{name}_codes"][:])[rows])
        declared[name] = sorted(labels[int(code)] for code in codes)
    return declared


def boxes_inside_frame(xyxy: np.ndarray, *, width: int, height: int) -> np.ndarray:
    """Which pixel boxes lie inside the frame, by the writer's own test.

    The output stores boxes as normalized centre and size, and the writer
    refuses one whose normalized edges leave 0..1. A box that ends exactly on
    the frame edge in pixels can round to just past 1.0 in that form. Such a
    box is treated as leaving the frame here (counted, left for the reviewer)
    so that one edge-touching box never refuses a whole run.
    """

    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    with np.errstate(invalid="ignore"):
        in_pixels = (
            (boxes[:, 0] >= 0.0)
            & (boxes[:, 1] >= 0.0)
            & (boxes[:, 2] <= float(width))
            & (boxes[:, 3] <= float(height))
        )
        finite = np.isfinite(boxes).all(axis=1)
        normalized = np.zeros((boxes.shape[0], 4), dtype=np.float64)
        if finite.any():
            normalized[finite] = bbox_img_xyxy_to_norm_cxcywh(
                boxes[finite], width=int(width), height=int(height)
            )
        left = normalized[:, 0] - normalized[:, 2] / 2.0
        right = normalized[:, 0] + normalized[:, 2] / 2.0
        top = normalized[:, 1] - normalized[:, 3] / 2.0
        bottom = normalized[:, 1] + normalized[:, 3] / 2.0
        in_normalized = (left >= 0.0) & (top >= 0.0) & (right <= 1.0) & (bottom <= 1.0)
    return finite & in_pixels & in_normalized


def _sibling_analysis_zarr(training_zarr: Path) -> Path:
    candidates = sorted(training_zarr.resolve().parent.glob("*_analysis.zarr"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one *_analysis.zarr beside {training_zarr}; found "
            f"{len(candidates)}. Name the recording's Zarr with --analysis-zarr."
        )
    return candidates[0]


def plan_realtime_detection(training_zarr: Path, analysis_zarr: Path) -> dict[str, Any]:
    """Match the store's frames to the ledger's boxes. Reads only."""

    store_root, _raw, mapping, dimensions = _mapping_from_archive(training_zarr)
    if store_root.attrs.get("stage_selector_eligible") is not False:
        raise ValueError(
            "Realtime boxes go into a published, selector-ineligible training "
            "store; this one does not say it is."
        )
    store_recording = str(store_root.attrs.get("recording_id") or "")
    analysis_root = open_zarr_group_direct(analysis_zarr, mode="r")
    # Read strictly, as the store and the binder do: no fallback to a
    # recording name or session id.
    recording_id = str(analysis_root.attrs.get("recording_id") or "")
    if not recording_id:
        raise ValueError("The recording's Zarr does not name its recording (recording_id).")
    if not store_recording or recording_id != store_recording:
        raise ValueError(
            f"The recording Zarr is {recording_id!r} but the training store is "
            f"for {store_recording!r}."
        )
    frame_height, frame_width = int(dimensions.source_height), int(dimensions.source_width)
    video = analysis_root.attrs.get("source_video_metadata")
    if isinstance(video, dict) and "width" in video and "height" in video:
        if [int(video["height"]), int(video["width"])] != [frame_height, frame_width]:
            raise ValueError(
                f"The recording's full frame is {int(video['height'])}x"
                f"{int(video['width'])} (height x width) but the training store "
                f"holds {frame_height}x{frame_width} frames."
            )

    publication = validate_current_acquisition_crop_stream_ledger(analysis_root)
    run = analysis_root[CROP_STREAM_PATH][ACQUISITION_CROP_LEDGER_RUNS_GROUP][
        publication.run_name
    ]
    realtime = _detector_identity(analysis_root)

    ledger_frames = np.asarray(run["source_recording_frame_indices"][:], dtype=np.int64)
    if ledger_frames.size == 0 or np.any(np.diff(ledger_frames) <= 0):
        raise ValueError("The crop ledger is not one row per increasing recording frame.")
    wanted = np.asarray(mapping, dtype=np.int64)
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
    declared: dict[str, list[str]] = {}
    xywh = np.asarray(run["source_detection_xywh"][:], dtype=np.float64)[ledger_rows]
    confidence = np.asarray(run["source_detection_confidence"][:], dtype=np.float64)[
        ledger_rows
    ]
    xyxy = np.stack(
        [xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]], axis=1
    )
    if detected.any():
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
        if (
            not np.isfinite(xyxy[detected]).all()
            or (xywh[detected, 2:] <= 0.0).any()
            or not np.isfinite(confidence[detected]).all()
            or (confidence[detected] < 0.0).any()
            or (confidence[detected] > 1.0).any()
        ):
            raise ValueError(
                "The crop ledger holds a detected row whose box is not finite "
                "and positive-size, or whose confidence is not within 0..1."
            )
    inside = boxes_inside_frame(xyxy, width=frame_width, height=frame_height)
    kept = detected & inside
    boxes = (
        bbox_img_xyxy_to_norm_cxcywh(xyxy[kept], width=frame_width, height=frame_height)
        if kept.any()
        else np.zeros((0, 4), dtype=np.float64)
    )
    rows_omitted = {
        "frame_not_in_ledger": int(np.count_nonzero(~in_ledger)),
        "no_realtime_detection": int(np.count_nonzero(in_ledger & ~detected)),
        "box_leaves_camera_frame": int(np.count_nonzero(detected & ~inside)),
    }
    producer = {
        "kind": TRAINING_LEDGER_PRODUCER_KIND,
        "score_semantics": SCORE_SEMANTICS_DETECTOR_CONFIDENCE,
        "recording_id": recording_id,
        "analysis_zarr": str(analysis_zarr),
        "ledger_run": publication.run_name,
        "ledger_schema_id": str(run.attrs.get("schema_id") or ""),
        "ledger_schema_version": run.attrs.get("schema_version"),
        "ledger_record_sha256": publication.record_sha256,
        "ledger_source_metadata_sha256": publication.source_metadata_sha256,
        "realtime_products_record_sha256": realtime["record_sha256"],
        "detector": realtime["detector"],
        "declared": declared,
        "class_id": REALTIME_CLASS_ID,
        "rows_omitted": rows_omitted,
    }
    return {
        "recording_id": recording_id,
        "frames": int(dimensions.n_frames),
        "source_frame_shape_hw": [frame_height, frame_width],
        "boxes": int(np.count_nonzero(kept)),
        "frames_without_box": rows_omitted,
        "producer": producer,
        # Stored-frame rows of the store, in order; one box per frame at most.
        "_frame_indices": np.flatnonzero(kept).astype(np.int32),
        "_boxes": boxes,
        "_confidence": confidence[kept].astype(np.float32),
    }


def _report(plan: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in plan.items() if not key.startswith("_")}


def _store_skeleton(store: Path, destination: Path) -> None:
    """A metadata-only copy of the store: what the writer reads, no images."""

    for relative in _SKELETON_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(store / relative, target)
    for relative in _SKELETON_TREES:
        shutil.copytree(store / relative, destination / relative)


def _existing_artifact_matches(store: Path, artifact_name: str, plan: dict[str, Any]) -> None:
    """Refuse to reuse an existing output unless it is exactly this request's.

    Both what it says about its source and the rows it holds are compared. An
    output written by another version of this tool, which chose or converted
    boxes differently from the same ledger, has the same source record and
    different rows; it is not this request's output.
    """

    artifact = zarr.open_group(
        str(store / DETECTION_ARTIFACT_RUN_FAMILY / artifact_name),
        mode="r",
        use_consolidated=False,
    )
    evidence = artifact.attrs.get(TRAINING_STORE_PRODUCER_SOURCE_EVIDENCE_ATTR)
    recorded = evidence.get("producer") if isinstance(evidence, dict) else None
    if recorded != json.loads(json.dumps(plan["producer"])):
        raise ValueError(
            "The existing detector output was made from another ledger, "
            "detector or set of frames than this request; it is not reused."
        )
    expected = {
        "frame_indices": np.asarray(plan["_frame_indices"], dtype=np.int32),
        "bbox_norm_coords": np.asarray(plan["_boxes"], dtype=np.float64),
        "scores": np.asarray(plan["_confidence"], dtype=np.float32),
        "class_ids": np.full(plan["boxes"], REALTIME_CLASS_ID, dtype=np.int32),
    }
    for name, values in expected.items():
        stored = np.asarray(artifact[name][:]) if name in artifact else None
        if (
            stored is None
            or stored.shape != values.shape
            or stored.dtype != values.dtype
            or not np.array_equal(stored, values)
        ):
            raise ValueError(
                f"The existing detector output's {name} differ from what this "
                "request would write from the same ledger; it is not reused."
            )


def detect_from_realtime_ledger(
    training_zarr: str | Path,
    *,
    scratch_root: str | Path,
    artifact_run_id: str,
    detect_run_id: str,
    analysis_zarr: str | Path | None = None,
    reuse_artifact_if_present: bool = False,
    apply: bool = False,
    argv: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Publish the store's detector run from the recording's realtime boxes."""

    store = Path(training_zarr).expanduser().resolve()
    if not store.is_dir() or store.suffix != ".zarr":
        raise FileNotFoundError(f"Training Zarr does not exist: {store}")
    analysis = (
        Path(analysis_zarr).expanduser().resolve()
        if analysis_zarr is not None
        else _sibling_analysis_zarr(store)
    )
    if not analysis.is_dir():
        raise FileNotFoundError(f"Recording Zarr does not exist: {analysis}")
    scratch = _node_local_scratch(Path(scratch_root))
    artifact_name = _safe_run_id(artifact_run_id, option="artifact_run_id")
    detect_name = _safe_run_id(detect_run_id, option="detect_run_id")
    if (store / "detect_runs" / detect_name).exists():
        raise FileExistsError(f"Target detect run already exists: detect_runs/{detect_name}")
    artifact_exists = (store / DETECTION_ARTIFACT_RUN_FAMILY / artifact_name).exists()
    if artifact_exists and not reuse_artifact_if_present:
        raise FileExistsError(
            f"Target artifact run already exists: {DETECTION_ARTIFACT_RUN_FAMILY}/{artifact_name}"
        )

    plan = plan_realtime_detection(store, analysis)
    result: dict[str, Any] = {
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "mode": "apply" if apply else "dry_run",
        "archive": str(store),
        "analysis_zarr": str(analysis),
        "artifact_run_id": artifact_name,
        "detect_run_id": detect_name,
        "plan": _report(plan),
    }
    if not apply:
        return result

    if artifact_exists:
        # A retried job: an earlier attempt published the output and stopped
        # before binding it. Bind it only if it is this request's output.
        _existing_artifact_matches(store, artifact_name, plan)
        result["artifact_publication"] = {"status": "reused_existing_immutable_artifact"}
    else:
        with tempfile.TemporaryDirectory(
            prefix="palette-realtime-detection-", dir=str(scratch)
        ) as temporary:
            local = Path(temporary) / store.name
            _store_skeleton(store, local)
            written = write_training_store_detection_artifact(
                local,
                run_name=artifact_name,
                producer=plan["producer"],
                frame_indices=plan["_frame_indices"],
                bbox_norm_coords=plan["_boxes"],
                scores=plan["_confidence"],
                class_ids=np.full(plan["boxes"], REALTIME_CLASS_ID, dtype=np.int32),
                detection_method="acquisition_realtime_detector",
                parameters={"class_id": REALTIME_CLASS_ID},
                argv=list(argv) if argv is not None else None,
            )
            result["artifact"] = {
                key: written[key]
                for key in ("artifact_path", "manifest_id", "source_evidence_sha256")
            }
            result["artifact_publication"] = publish_detection_artifact_run(
                local_archive=local,
                target_archive=store,
                artifact_run_id=artifact_name,
            )
    result["detection_publication"] = build_and_publish_sampled_training_detection(
        archive=store,
        artifact_run_id=artifact_name,
        scratch_root=scratch,
        run_id=detect_name,
    )
    result["status"] = "complete"
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=_RECOVERY_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("archive", type=Path, help="The recording's <recording>_training.zarr.")
    parser.add_argument(
        "--analysis-zarr",
        type=Path,
        help="The recording's analysis Zarr (default: the one *_analysis.zarr beside the store).",
    )
    parser.add_argument("--scratch-root", type=Path, required=True, help="Node-local scratch folder.")
    parser.add_argument("--artifact-run-id", required=True)
    parser.add_argument("--detect-run-id", required=True)
    parser.add_argument(
        "--reuse-artifact-if-present",
        action="store_true",
        help=(
            "For a retried job: bind the named output if an earlier attempt "
            "published it complete and it is this request's output; otherwise "
            "write it. An output marked failed is refused; use a new "
            "--artifact-run-id."
        ),
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    result = detect_from_realtime_ledger(
        args.archive,
        analysis_zarr=args.analysis_zarr,
        scratch_root=args.scratch_root,
        artifact_run_id=args.artifact_run_id,
        detect_run_id=args.detect_run_id,
        reuse_artifact_if_present=bool(args.reuse_artifact_if_present),
        apply=bool(args.apply),
        argv=list(argv) if argv is not None else sys.argv,
    )
    if args.json or not args.apply:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        plan = result["plan"]
        print(
            f"Published selector-ineligible detect_runs/{result['detect_run_id']}: "
            f"{plan['boxes']} realtime boxes on {plan['frames']} frames; "
            f"without a box: {plan['frames_without_box']}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
