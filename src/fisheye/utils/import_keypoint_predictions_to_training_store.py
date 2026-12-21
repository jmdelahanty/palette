"""Seed a keypoint training store with a model's published predictions.

A keypoint model's output for a whole recording is published as a raw
keypoint run (``keypoints_runs/<run>``) in the recording's analysis Zarr.
This tool copies the predictions for the frames a training store holds into
that store, as a candidate a person corrects and approves in the labeling
web app. It reads the two Zarrs and nothing else.

For each row of the chosen training crop run it finds the source run's row
for the same acquisition frame, moves the points from the source run's crop
to the training row's crop through full-frame pixels, and drops any point
the model did not give or that falls outside the training crop. A frame
with no usable prediction keeps its row, with no points.

It writes two runs of the same name:

``keypoints_runs/<name>``
    The points as the model gave them, in training-crop pixels. Never
    edited afterwards, so a person's corrections can be measured against it.
``refined_keypoints_runs/<name>``
    The copy the labeling editor opens and edits. Each point says where it
    came from (``keypoint_origin``): ``model_prediction`` or ``missing`` at
    import; the editor marks a point ``manual`` when a person changes it.

The predictions are unreviewed candidates. Both runs are written
selector-ineligible; no row is marked usable and no review status is
written, so the run reads as not yet looked at until a person reviews it.

The skeleton is whatever the source run's pose-model binding declares. The
caller names the Palette pose schema the labels are for; a source whose
ordered labels differ from it is refused.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from fisheye.shared.detect_reason_codec import write_reason_columns
from fisheye.shared.keypoint_motion_authority import (
    keypoint_source_crop_run_from_attributes,
)
from fisheye.shared.keypoint_origin import (
    KEYPOINT_ORIGIN_CODES,
    MANUAL,
    MANUAL_NOT_VISIBLE,
    MISSING,
    MODEL_PREDICTION,
    MODEL_PREDICTION_CODE,
    keypoint_origin_codebook,
)
from fisheye.shared.keypoint_review_state import (
    KEYPOINT_REVIEW_STATUS_ATTR,
    KEYPOINT_REVIEW_STATUS_LATEST_ATTR,
    crop_anchoring_gaps,
    declared_full_frame_dimensions,
)
from fisheye.shared.pose_model_schema_binding import (
    PoseModelSchemaBindingError,
    validate_pose_model_schema_binding,
)
from fisheye.shared.pose_schema import (
    resolve_head_triangle_indices,
    schema_payload_from_package,
)
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr.keypoint_manifest import (
    KEYPOINT_RUN_MANIFEST_ATTRIBUTE,
    validate_keypoint_run_manifest,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_helpers import (
    archive_metadata_publication_lock,
    open_zarr_group_direct,
)
from fisheye.shared.zarr_run_completion import (
    AUTHORITATIVE_RUN_ATTR,
    RUN_COMPLETED_AT_ATTR,
    RUN_LATEST_COMPLETE_ATTR,
    is_run_complete,
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)

TOOL_NAME = "import_keypoint_predictions_to_training_store"
IMPORT_SCHEMA_ID = "palette.training.keypoint_prediction_import"
IMPORT_SCHEMA_VERSION = 1
CANDIDATE_SCHEMA_ID = "palette.training.keypoint_prediction_candidate"
CANDIDATE_SCHEMA_VERSION = 1
SOURCE_FAMILY = "keypoints_runs"
RAW_FAMILY = "keypoints_runs"
REFINED_FAMILY = "refined_keypoints_runs"
CROP_FAMILY = "crop_runs"
RUN_PREFIX = "keypoint_prediction_import_"
SOURCE_PREDICTION_ATTR = "source_model_prediction"
REVIEW_STATE = "unreviewed_candidate"
# Says where the row's points came from; it stays on the row after a person saves it.
REASON_SEEDED = "model_prediction_seed"
REASON_NOT_SEEDED = "no_model_prediction"
# A run never gains a code after creation, so a candidate declares every code a
# reviewer may write on it: the import itself writes only missing and
# model_prediction; the editor writes manual and manual_not_visible.
CANDIDATE_ORIGIN_CODES = keypoint_origin_codebook(
    MISSING, MANUAL, MODEL_PREDICTION, MANUAL_NOT_VISIBLE
)
# The acquisition frame of a training crop row, most specific name first. A
# crop's ``frame_indices`` is not used: in a store built by the training-store
# chain it is the row of the sampled base, not a frame of the video.
TRAINING_FRAME_ARRAYS = ("source_acquisition_frame_index", "source_frame_indices")
SOURCE_FRAME_ARRAY = "source_acquisition_frame_index"
# A float32 full-frame coordinate below 65536 px is within 0.004 px of the
# value it rounds; this bounds what "the same origin" can mean.
ORIGIN_TOLERANCE_PX = 0.01
_SELECTOR_ATTRS = (
    "latest",
    RUN_LATEST_COMPLETE_ATTR,
    AUTHORITATIVE_RUN_ATTR,
    KEYPOINT_REVIEW_STATUS_LATEST_ATTR,
)
_SOURCE_REQUIRED_ARRAYS = (
    SOURCE_FRAME_ARRAY,
    "keypoints_img",
    "keypoints_roi",
    "keypoint_valid",
    "pose_success",
)


def _safe_run_name(value: object, *, label: str) -> str:
    name = str(value or "").strip()
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"{label} must be one run name, without '/' or a leading '.'.")
    return name


def _mapping(value: object) -> dict[str, Any] | None:
    return dict(value) if isinstance(value, Mapping) else None


def _recording_id(root: Any, *, label: str) -> str:
    value = root.attrs.get("recording_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"The {label} does not state a recording_id, so it cannot be shown to "
            "belong to the same recording as the other store."
        )
    return value.strip()


def _rows(array: Any, rows: np.ndarray) -> np.ndarray:
    """Read the given rows of a Zarr array, in the order asked for."""

    if rows.size == 0:
        return np.asarray(array[:0])
    order = np.argsort(rows, kind="stable")
    values = np.asarray(array.oindex[rows[order]])
    out = np.empty_like(values)
    out[order] = values
    return out


def _bound_crop_recording_identity(
    source_root: Any, run: Any
) -> tuple[str | None, str]:
    """The recording identity the source run is bound to through its crop run.

    The whole-recording finalizer refuses unless the crop run it binds names
    the recording identity it was given, and the keypoint run binds that crop
    run by manifest digest. Returns ``(identity, how_it_was_found)``; the
    identity is None when the chain cannot be followed in this Zarr.
    """

    snapshot = _mapping(run.attrs.get("source_crop_snapshot"))
    if snapshot is None:
        return None, "the source run records no source_crop_snapshot"
    run_path = str(snapshot.get("run_path") or "")
    crop = source_root.get(run_path) if run_path.startswith(f"{CROP_FAMILY}/") else None
    if crop is None:
        return None, "the crop run the source run binds is not in the source Zarr"
    manifest = _mapping(crop.attrs.get("run_manifest"))
    if manifest is None or canonical_json_sha256(manifest) != snapshot.get(
        "manifest_digest"
    ):
        return None, (
            f"{run_path} in the source Zarr is not the manifest the source run binds"
        )
    payload = _mapping(manifest.get("payload")) or {}
    refined = _mapping(payload.get("source_refined_snapshot")) or {}
    identity = refined.get("recording_identity")
    if not isinstance(identity, str) or not identity.strip():
        return None, f"{run_path} names no recording identity"
    return identity.strip(), f"{run_path} run_manifest source_refined_snapshot"


def read_source_run(source_zarr_path: str | Path, source_run: str) -> dict[str, Any]:
    """Open and check the published keypoint run. Nothing is written."""

    source_path = Path(source_zarr_path).expanduser().resolve()
    text = str(source_run or "").strip()
    family, _, name = text.rpartition("/")
    if family not in ("", SOURCE_FAMILY):
        raise ValueError(
            f"The source must be a raw keypoint run under {SOURCE_FAMILY}/, not {text!r}."
        )
    name = _safe_run_name(name, label="The source run")
    # The analysis Zarr is read directly: its consolidated metadata is not
    # relied on to list the run.
    root = open_zarr_group_direct(source_path, mode="r")
    parent = root.get(SOURCE_FAMILY)
    if parent is None or name not in parent:
        raise ValueError(f"{source_path} holds no {SOURCE_FAMILY}/{name}.")
    run = parent[name]
    if not is_run_complete(run, legacy_default=False):
        raise ValueError(
            f"{SOURCE_FAMILY}/{name} is not complete; predictions are imported "
            "only from a finished run."
        )
    missing = [array for array in _SOURCE_REQUIRED_ARRAYS if array not in run]
    if missing:
        raise ValueError(
            f"{SOURCE_FAMILY}/{name} is not a published raw keypoint run: it lacks "
            f"{missing}."
        )

    binding = run.attrs.get("pose_model_schema_binding")
    model = _mapping(binding.get("model")) if isinstance(binding, Mapping) else None
    if model is None:
        raise ValueError(
            f"{SOURCE_FAMILY}/{name} carries no pose-model schema binding, so its "
            "keypoint labels and model are not known."
        )
    try:
        binding = validate_pose_model_schema_binding(
            copy.deepcopy(dict(binding)), expected_model_sha256=model.get("sha256")
        )
    except PoseModelSchemaBindingError as exc:
        raise ValueError(
            f"{SOURCE_FAMILY}/{name} has an invalid pose-model schema binding: {exc}"
        ) from exc
    labels = [str(label) for label in binding["pose_schema"]["keypoint_labels"]]

    manifest_record: dict[str, Any] | None = None
    manifest = _mapping(run.attrs.get(KEYPOINT_RUN_MANIFEST_ATTRIBUTE))
    preprocessing = _mapping(run.attrs.get("preprocessing"))
    if manifest is not None:
        errors = validate_keypoint_run_manifest(manifest)
        if errors:
            raise ValueError(
                f"{SOURCE_FAMILY}/{name} has an invalid run manifest: "
                + "; ".join(errors)
            )
        payload = manifest["payload"]
        if payload["run_id"] != name:
            raise ValueError(
                f"{SOURCE_FAMILY}/{name} carries the manifest of run "
                f"{payload['run_id']!r}."
            )
        if payload["pose_model_schema_binding"] != binding:
            raise ValueError(
                f"{SOURCE_FAMILY}/{name}: the pose-model binding on the run differs "
                "from the one in its manifest."
            )
        if preprocessing is not None and payload["preprocessing"] != preprocessing:
            raise ValueError(
                f"{SOURCE_FAMILY}/{name}: the preprocessing record on the run "
                "differs from the one in its manifest."
            )
        preprocessing = dict(payload["preprocessing"])
        manifest_record = {
            "schema_id": manifest["schema_id"],
            "schema_version": manifest["schema_version"],
            "digest_algorithm": manifest["digest_algorithm"],
            "payload_digest": manifest["payload_digest"],
            "logical_content_digest_algorithm": payload["logical_content"][
                "digest_algorithm"
            ],
            "logical_content_digest": payload["logical_content"]["digest"],
        }

    point_count = len(labels)
    row_count = int(run[SOURCE_FRAME_ARRAY].shape[0])
    expected_shapes = {
        SOURCE_FRAME_ARRAY: (row_count,),
        "keypoints_img": (row_count, point_count, 2),
        "keypoints_roi": (row_count, point_count, 2),
        "keypoint_valid": (row_count, point_count),
        "pose_success": (row_count,),
    }
    for array, shape in expected_shapes.items():
        if tuple(run[array].shape) != shape:
            raise ValueError(
                f"{SOURCE_FAMILY}/{name}/{array} has shape {tuple(run[array].shape)}; "
                f"{shape} is expected for {row_count} rows of {point_count} "
                "bound keypoint labels."
            )

    logical = _mapping(run.attrs.get("logical_schema")) or {}
    dimensions = _mapping(logical.get("dimensions")) or {}
    frame_hw: list[int] | None = None
    if dimensions.get("source_height") and dimensions.get("source_width"):
        frame_hw = [int(dimensions["source_height"]), int(dimensions["source_width"])]
    bound_identity, bound_identity_source = _bound_crop_recording_identity(root, run)
    return {
        "path": source_path,
        "root": root,
        "run": run,
        "run_name": name,
        "recording_id": _recording_id(root, label="source Zarr"),
        "bound_recording_identity": bound_identity,
        "bound_recording_identity_source": bound_identity_source,
        "binding": binding,
        "labels": labels,
        "manifest": manifest_record,
        "preprocessing": preprocessing,
        "frame_hw": frame_hw,
        "row_count": row_count,
    }


def _training_frames(crop: Any, *, crop_run: str, rows: int) -> tuple[np.ndarray, str]:
    names = [name for name in TRAINING_FRAME_ARRAYS if name in crop]
    if not names:
        raise ValueError(
            f"{CROP_FAMILY}/{crop_run} cannot be matched to source frames: it "
            f"records no acquisition frame per row (one of {list(TRAINING_FRAME_ARRAYS)})."
        )
    frames = np.asarray(crop[names[0]][:])
    if frames.shape != (rows,) or not np.issubdtype(frames.dtype, np.integer):
        raise ValueError(
            f"{CROP_FAMILY}/{crop_run}/{names[0]} is not one whole frame number per row."
        )
    frames = frames.astype(np.int64)
    for other in names[1:]:
        if not np.array_equal(np.asarray(crop[other][:]), frames):
            raise ValueError(
                f"{CROP_FAMILY}/{crop_run} cannot be matched to source frames: its "
                f"{names[0]} and {other} disagree."
            )
    if np.any(frames < 0):
        raise ValueError(
            f"{CROP_FAMILY}/{crop_run}/{names[0]} holds a negative frame number."
        )
    values, counts = np.unique(frames, return_counts=True)
    repeated = values[counts > 1]
    if repeated.size:
        raise ValueError(
            f"{CROP_FAMILY}/{crop_run} cannot be matched to source frames "
            f"unambiguously: {repeated.size} frame(s) have more than one crop row, "
            f"starting with {repeated[:5].tolist()}. One prediction per frame cannot "
            "be assigned to several animals."
        )
    return frames, names[0]


def _target_schema(name: str, labels: list[str]) -> dict[str, Any]:
    try:
        _schema, payload = schema_payload_from_package(name)
    except FileNotFoundError as exc:
        raise ValueError(f"Target pose schema {name!r} is not a Palette pose schema.") from exc
    expected = [str(label) for label in payload["keypoint_labels"]]
    if expected != labels:
        raise ValueError(
            f"Target pose schema {name!r} does not accept the source run's labels: "
            f"it expects {expected} and the source model gives {labels}."
        )
    try:
        resolve_head_triangle_indices(labels, keypoint_count=len(labels))
    except ValueError as exc:
        raise ValueError(
            "The labeling editor cannot open this skeleton: it needs the "
            f"swim_bladder, eye_left and eye_right labels ({exc})."
        ) from exc
    return payload


def plan_import(
    training_root: Any,
    source: Mapping[str, Any],
    *,
    crop_run: str,
    target_pose_schema: str,
) -> dict[str, Any]:
    """Check the two stores against each other and work out the seed. Writes nothing."""

    if str(training_root.attrs.get("zarr_purpose") or "") != "training":
        raise ValueError("The destination is not a training Zarr (zarr_purpose).")
    training_recording = _recording_id(training_root, label="training Zarr")
    if training_recording != source["recording_id"]:
        raise ValueError(
            f"The training Zarr is recording {training_recording!r} but the source "
            f"Zarr is recording {source['recording_id']!r}."
        )
    bound_identity = source["bound_recording_identity"]
    if bound_identity is not None and bound_identity != training_recording:
        raise ValueError(
            f"The training Zarr is recording {training_recording!r} but the source "
            f"run was made for recording {bound_identity!r} "
            f"({source['bound_recording_identity_source']})."
        )

    crop_name = _safe_run_name(crop_run, label="The crop run")
    crop_parent = training_root.get(CROP_FAMILY)
    if crop_parent is None or crop_name not in crop_parent:
        raise ValueError(f"The training Zarr holds no {CROP_FAMILY}/{crop_name}.")
    crop = crop_parent[crop_name]
    if not is_run_complete(crop, legacy_default=False):
        raise ValueError(f"{CROP_FAMILY}/{crop_name} is not complete.")
    gaps = crop_anchoring_gaps(training_root, crop)
    if gaps:
        raise ValueError(
            f"{CROP_FAMILY}/{crop_name} is not anchored in the camera frame, so "
            "full-frame predictions cannot be placed on it: " + "; ".join(gaps) + "."
        )
    if "roi_images" not in crop or len(crop["roi_images"].shape) != 3:
        raise ValueError(f"{CROP_FAMILY}/{crop_name} has no [row, height, width] roi_images.")
    rows, crop_height, crop_width = (int(value) for value in crop["roi_images"].shape)
    if rows == 0:
        raise ValueError(f"{CROP_FAMILY}/{crop_name} holds no rows.")
    origins = np.asarray(crop["roi_coordinates_full"][:], dtype=np.float64)
    if origins.shape != (rows, 2) or not np.isfinite(origins).all():
        raise ValueError(
            f"{CROP_FAMILY}/{crop_name}/roi_coordinates_full is not one finite "
            "[x, y] origin per roi_images row."
        )
    crop_frames = np.asarray(crop["frame_indices"][:], dtype=np.int64)
    if crop_frames.shape != (rows,):
        raise ValueError(
            f"{CROP_FAMILY}/{crop_name}/frame_indices is not one entry per roi_images row."
        )
    full_height, full_width = declared_full_frame_dimensions(training_root)
    if source["frame_hw"] is not None and source["frame_hw"] != [full_height, full_width]:
        raise ValueError(
            f"The source run's camera frame is {source['frame_hw'][0]}x"
            f"{source['frame_hw'][1]} (height x width) but the training Zarr's is "
            f"{full_height}x{full_width}."
        )

    labels = list(source["labels"])
    point_count = len(labels)
    schema_payload = _target_schema(str(target_pose_schema), labels)

    frames, frame_array = _training_frames(crop, crop_run=crop_name, rows=rows)
    run = source["run"]
    source_frames = np.asarray(run[SOURCE_FRAME_ARRAY][:], dtype=np.int64)
    order = np.argsort(source_frames, kind="stable")
    sorted_frames = source_frames[order]
    first = np.searchsorted(sorted_frames, frames, side="left")
    count = np.searchsorted(sorted_frames, frames, side="right") - first
    if np.any(count > 1):
        several = frames[count > 1]
        raise ValueError(
            f"{CROP_FAMILY}/{crop_name} cannot be matched to the source run "
            f"unambiguously: the source run has more than one row on {several.size} "
            f"of its frames, starting with {several[:5].tolist()}."
        )
    has_source_row = count == 1
    if not has_source_row.any():
        raise ValueError(
            f"None of the {rows} frames of {CROP_FAMILY}/{crop_name} "
            f"({frame_array}) has a row in the source run, so nothing would be "
            "seeded. Check that the two stores number frames the same way."
        )
    source_rows = np.full(rows, -1, dtype=np.int64)
    source_rows[has_source_row] = order[first[has_source_row]]
    matched = np.flatnonzero(has_source_row)
    matched_source = source_rows[matched]

    points_img = _rows(run["keypoints_img"], matched_source).astype(np.float64)
    points_roi = _rows(run["keypoints_roi"], matched_source).astype(np.float64)
    success = _rows(run["pose_success"], matched_source).astype(bool)
    given = (
        _rows(run["keypoint_valid"], matched_source).astype(bool)
        & np.isfinite(points_img).all(axis=2)
        & np.isfinite(points_roi).all(axis=2)
        & success[:, None]
    )
    # The source run's own crop origin, from its two coordinate arrays.
    offsets = np.where(given[:, :, None], points_img - points_roi, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        source_origin = np.nanmedian(offsets, axis=1)
        spread = np.nanmax(np.abs(offsets - source_origin[:, None, :]), initial=0.0)
    if spread > ORIGIN_TOLERANCE_PX:
        raise ValueError(
            f"{SOURCE_FAMILY}/{source['run_name']}: keypoints_img is not "
            "keypoints_roi moved by one crop origin per row (they differ by up to "
            f"{float(spread):.3f} px), so its full-frame coordinates cannot be trusted."
        )
    has_points = given.any(axis=1)
    whole = np.rint(source_origin)
    snapped = np.abs(source_origin - whole) <= ORIGIN_TOLERANCE_PX
    source_origin = np.where(snapped, whole, source_origin)
    shift = np.where(
        has_points[:, None], source_origin - origins[matched], 0.0
    )
    identical_origin = has_points & (np.abs(shift) <= ORIGIN_TOLERANCE_PX).all(axis=1)
    shift[identical_origin] = 0.0
    different_origin = has_points & ~identical_origin
    # Training-crop pixels: full-frame position minus this row's own origin.
    moved = points_roi + shift[:, None, :]
    inside = (
        (moved[:, :, 0] >= 0)
        & (moved[:, :, 1] >= 0)
        & (moved[:, :, 0] < crop_width)
        & (moved[:, :, 1] < crop_height)
    )
    kept = given & inside

    seed_roi = np.full((rows, point_count, 2), np.nan, dtype=np.float64)
    seed_roi[matched] = np.where(kept[:, :, None], moved, np.nan)
    seeded_points = np.isfinite(seed_roi).all(axis=2)
    seed_img = seed_roi + origins[:, None, :]
    seed_norm = seed_img / np.asarray([full_width, full_height], dtype=np.float64)
    origin_codes = np.where(
        seeded_points, MODEL_PREDICTION_CODE, KEYPOINT_ORIGIN_CODES[MISSING]
    ).astype(np.uint8)

    point_confidence = np.full((rows, point_count), np.nan, dtype=np.float64)
    if "keypoint_confidences" in run:
        values = _rows(run["keypoint_confidences"], matched_source).astype(np.float64)
        point_confidence[matched] = np.where(kept, values, np.nan)
    row_confidence = np.full(rows, np.nan, dtype=np.float64)
    if "pose_confidence" in run:
        row_confidence[matched] = _rows(run["pose_confidence"], matched_source)
    source_keys = np.zeros(rows, dtype=np.uint64)
    if "instance_key" in run:
        source_keys[matched] = _rows(run["instance_key"], matched_source)
    source_success = np.zeros(rows, dtype=bool)
    source_success[matched] = success
    rows_with_points = seeded_points.any(axis=1)

    pixel_sources: dict[str, dict[str, int]] | None = None
    code_map = _mapping(crop.attrs.get("pixel_source_code_map"))
    if code_map is not None and "pixel_source_codes" in crop:
        codes = np.asarray(crop["pixel_source_codes"][:]).astype(np.int64)[matched]
        pixel_sources = {}
        for code, label in sorted(code_map.items()):
            chosen = codes == int(code)
            pixel_sources[str(label)] = {
                "identical_origin": int(np.count_nonzero(chosen & identical_origin)),
                "different_origin": int(np.count_nonzero(chosen & different_origin)),
            }

    lineage: dict[str, np.ndarray] = {
        "frame_indices": crop_frames,
        "source_crop_row_ids": np.arange(rows, dtype=np.int64),
        "source_acquisition_frame_index": frames,
        "source_prediction_row_index": source_rows,
        "source_prediction_instance_key": source_keys,
    }
    if "instance_key" in crop:
        keys = np.asarray(crop["instance_key"][:])
        if keys.shape == (rows,) and keys.dtype == np.dtype(np.uint64):
            lineage["instance_key"] = keys
    counts = {
        "rows": rows,
        "keypoints_per_row": point_count,
        "rows_with_points": int(np.count_nonzero(rows_with_points)),
        "rows_with_every_point": int(np.count_nonzero(seeded_points.all(axis=1))),
        "rows_without_points": int(rows - np.count_nonzero(rows_with_points)),
        "rows_frame_not_in_source_run": int(rows - matched.size),
        "rows_source_row_failed": int(np.count_nonzero(~success)),
        "rows_every_point_outside_crop": int(
            np.count_nonzero(has_points & ~kept.any(axis=1))
        ),
        "rows_seeded_through_identical_origin": int(np.count_nonzero(identical_origin)),
        "rows_seeded_through_different_origin": int(np.count_nonzero(different_origin)),
        "points_seeded": int(np.count_nonzero(seeded_points)),
        "points_missing": int(rows * point_count - np.count_nonzero(seeded_points)),
        "points_given_but_outside_crop": int(np.count_nonzero(given & ~inside)),
    }
    return {
        "recording_id": training_recording,
        "crop_run": crop_name,
        "crop_shape_hw": [crop_height, crop_width],
        "full_frame_shape_hw": [int(full_height), int(full_width)],
        "training_frame_array": f"{CROP_FAMILY}/{crop_name}/{frame_array}",
        "source_frame_array": (
            f"{SOURCE_FAMILY}/{source['run_name']}/{SOURCE_FRAME_ARRAY}"
        ),
        "keypoint_labels": labels,
        "target_pose_schema": str(schema_payload["name"]),
        "counts": counts,
        "origin_by_pixel_source": pixel_sources,
        "_schema_payload": schema_payload,
        "_seed_roi": seed_roi,
        "_seed_img": seed_img,
        "_seed_norm": seed_norm,
        "_origin_codes": origin_codes,
        "_point_confidence": point_confidence,
        "_row_confidence": row_confidence,
        "_source_success": source_success,
        "_rows_with_points": rows_with_points,
        "_lineage": lineage,
        "_origins": origins,
    }


def _source_prediction_record(
    source: Mapping[str, Any], plan: Mapping[str, Any]
) -> dict[str, Any]:
    binding = source["binding"]
    schema_payload = plan["_schema_payload"]
    run = source["run"]
    record: dict[str, Any] = {
        "schema_id": IMPORT_SCHEMA_ID,
        "schema_version": IMPORT_SCHEMA_VERSION,
        "review_state": REVIEW_STATE,
        "source_zarr_path": str(source["path"]),
        "source_zarr_metadata_mode": "direct_unconsolidated",
        "source_run": f"{SOURCE_FAMILY}/{source['run_name']}",
        "source_run_completed_at_utc": run.attrs.get(RUN_COMPLETED_AT_ATTR),
        "source_run_manifest": source["manifest"],
        "source_crop_snapshot": _mapping(run.attrs.get("source_crop_snapshot")),
        "recording_id": plan["recording_id"],
        "source_run_recording_identity": source["bound_recording_identity"],
        "source_run_recording_identity_source": source[
            "bound_recording_identity_source"
        ],
        "pose_model_schema_binding": binding,
        "pose_model_schema_binding_sha256": binding["binding_sha256"],
        "model_sha256": binding["model"]["sha256"],
        "source_skeleton_id": binding["pose_schema"]["skeleton_id"],
        "target_pose_schema": {
            "name": schema_payload["name"],
            "skeleton_id": schema_payload["skeleton_id"],
            "source": schema_payload["source"],
        },
        "crop_run": plan["crop_run"],
        "frame_match": {
            "training_frame_array": plan["training_frame_array"],
            "source_frame_array": plan["source_frame_array"],
            "rule": "equal acquisition frame, one source row per frame",
        },
        "coordinate_rule": (
            "keypoints_roi = source full-frame position minus this row's "
            f"{CROP_FAMILY}/{plan['crop_run']}/roi_coordinates_full; a point the "
            "model did not give, or outside the crop, is NaN"
        ),
        "origin_tolerance_px": ORIGIN_TOLERANCE_PX,
        "counts": plan["counts"],
        "origin_by_pixel_source": plan["origin_by_pixel_source"],
    }
    preprocessing = source["preprocessing"]
    if preprocessing is not None:
        record["preprocessing"] = {
            key: preprocessing.get(key)
            for key in (
                "schema_id",
                "schema_version",
                "profile_id",
                "profile_version",
                "input_mode",
                "digest_algorithm",
                "preprocessing_digest",
            )
        }
        document = _mapping(preprocessing.get("document")) or {}
        # What pixels the model saw, when the source run says so.
        if "model_input_pixels" in document:
            record["model_input_pixels"] = document["model_input_pixels"]
    return record


def _write_arrays(group: Any, arrays: Mapping[str, np.ndarray], *, rows: int) -> None:
    row_chunk = max(1, min(rows, 1024))
    for name, values in arrays.items():
        group.create_array(
            name, data=values, chunks=(row_chunk, *values.shape[1:])
        )


def _selector_state(root: Any) -> dict[str, dict[str, Any]]:
    state: dict[str, dict[str, Any]] = {}
    for family in (RAW_FAMILY, REFINED_FAMILY):
        parent = root.get(family)
        attrs = {} if parent is None else parent.attrs
        state[family] = {
            name: attrs.get(name) for name in _SELECTOR_ATTRS if name in attrs
        }
    return state


def _write_candidate(
    root: Any,
    *,
    run_name: str,
    source: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> None:
    rows = int(plan["counts"]["rows"])
    schema_payload = plan["_schema_payload"]
    labels = list(plan["keypoint_labels"])
    record = _source_prediction_record(source, plan)
    shared_attrs = {
        # A candidate: never ``latest``, never the store's selected run.
        "stage_selector_eligible": False,
        "schema_id": CANDIDATE_SCHEMA_ID,
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        SOURCE_PREDICTION_ATTR: record,
        "source_crop_run": plan["crop_run"],
        "pose_schema": schema_payload,
        "skeleton_id": schema_payload["skeleton_id"],
        "keypoint_labels": labels,
        "kpt_shape": [len(labels), 2],
        "row_count": rows,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    provenance = build_writer_run_provenance(
        command=TOOL_NAME,
        params={
            "schema_id": IMPORT_SCHEMA_ID,
            "schema_version": IMPORT_SCHEMA_VERSION,
            "crop_run": plan["crop_run"],
            "target_pose_schema": plan["target_pose_schema"],
            "origin_tolerance_px": ORIGIN_TOLERANCE_PX,
        },
        input_run_ids={
            "source_keypoints_run": record["source_run"],
            "source_run_manifest_payload_digest": (
                None
                if source["manifest"] is None
                else source["manifest"]["payload_digest"]
            ),
            "pose_model_schema_binding_sha256": record[
                "pose_model_schema_binding_sha256"
            ],
            "model_sha256": record["model_sha256"],
            "training_crop_run": f"{CROP_FAMILY}/{plan['crop_run']}",
        },
        input_artifacts=[
            {"role": "source_analysis_zarr", "path": str(source["path"])}
        ],
    )
    seed_roi = plan["_seed_roi"]
    seeded_points = np.isfinite(seed_roi).all(axis=2)
    lineage = dict(plan["_lineage"])

    raw_parent = require_runs_parent(root, RAW_FAMILY)
    raw = raw_parent.create_group(run_name)
    mark_run_started(raw, run_name=run_name, stage="keypoints")
    raw.attrs.update(
        {
            **shared_attrs,
            # Never edited after import; the editable copy is the refined run.
            "candidate_role": "model_prediction_seed",
        }
    )
    _write_arrays(
        raw,
        {
            **lineage,
            "keypoints_roi": seed_roi.astype(np.float32),
            "keypoints_img": plan["_seed_img"].astype(np.float32),
            "keypoint_valid": seeded_points,
            "keypoint_confidences": plan["_point_confidence"].astype(np.float32),
            "pose_confidence": plan["_row_confidence"].astype(np.float32),
            "pose_success": np.asarray(plan["_source_success"], dtype=bool),
        },
        rows=rows,
    )
    mark_run_complete(
        raw, parent_group=raw_parent, run_name=run_name, run_provenance=provenance
    )

    refined_parent = require_runs_parent(root, REFINED_FAMILY)
    refined = refined_parent.create_group(run_name)
    mark_run_started(refined, run_name=run_name, stage="refined_keypoints")
    refined.attrs.update(
        {
            **shared_attrs,
            "candidate_role": "editable_candidate",
            "source_keypoints_run": run_name,
            "keypoint_origin_codes": dict(CANDIDATE_ORIGIN_CODES),
        }
    )
    unset = np.zeros(rows, dtype=bool)
    _write_arrays(
        refined,
        {
            **lineage,
            "keypoints_roi": seed_roi,
            "keypoints_img": plan["_seed_img"],
            "keypoints_norm": plan["_seed_norm"],
            "keypoint_confidences": plan["_point_confidence"],
            "confidence": plan["_row_confidence"],
            "keypoint_origin": plan["_origin_codes"],
            "keypoint_manual_edit": np.zeros(seeded_points.shape, dtype=bool),
            # Nothing is a reviewed label yet: a row becomes usable, and stops
            # counting as unsolved, when a person saves it.
            "usable_keypoints": unset,
            "refined_success": unset,
            "confidence_valid": unset,
            "geometry_valid": unset,
            "edit_applied": unset,
        },
        rows=rows,
    )
    write_reason_columns(
        refined,
        np.where(plan["_rows_with_points"], REASON_SEEDED, REASON_NOT_SEEDED),
        max(1, min(rows, 1024)),
    )
    mark_run_complete(
        refined,
        parent_group=refined_parent,
        run_name=run_name,
        run_provenance=provenance,
    )


def _verify_candidate(
    root: Any,
    *,
    run_name: str,
    plan: Mapping[str, Any],
    selectors_before: Mapping[str, Any],
) -> None:
    refined = root[REFINED_FAMILY][run_name]
    raw = root[RAW_FAMILY][run_name]
    for family, group in ((RAW_FAMILY, raw), (REFINED_FAMILY, refined)):
        if not is_run_complete(group, legacy_default=False):
            raise RuntimeError(f"{family}/{run_name} was not completed.")
        if group.attrs.get("stage_selector_eligible") is not False:
            raise RuntimeError(f"{family}/{run_name} is not selector-ineligible.")
        if KEYPOINT_REVIEW_STATUS_ATTR in group.attrs:
            raise RuntimeError(f"{family}/{run_name} carries a review status.")
    if _selector_state(root) != selectors_before:
        raise RuntimeError("Importing the candidate moved a run selector.")
    if keypoint_source_crop_run_from_attributes(refined.attrs) != plan["crop_run"]:
        raise RuntimeError("The candidate does not name the crop run it was seeded on.")
    stored = np.asarray(refined["keypoints_roi"][:])
    origin = np.asarray(refined["keypoint_origin"][:])
    seeded = np.isfinite(stored).all(axis=2)
    if not np.array_equal(stored, plan["_seed_roi"], equal_nan=True) or not np.array_equal(
        origin == MODEL_PREDICTION_CODE, seeded
    ):
        raise RuntimeError("The stored candidate differs from the planned seed.")
    if np.asarray(refined["usable_keypoints"][:]).any():
        raise RuntimeError("An imported row was marked usable.")


def import_keypoint_predictions_to_training_store(
    training_zarr: str | Path,
    *,
    source_zarr: str | Path,
    source_run: str,
    crop_run: str,
    target_pose_schema: str,
    run_name: str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    training_path = Path(training_zarr).expanduser().resolve()
    if not (training_path / "zarr.json").is_file():
        raise ValueError(f"Training Zarr not found: {training_path}")
    name = _safe_run_name(
        run_name
        or f"{RUN_PREFIX}{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        label="The run name",
    )
    source = read_source_run(source_zarr, source_run)
    if source["path"] == training_path:
        raise ValueError("The source Zarr and the training Zarr are the same store.")

    def existing(root: Any) -> list[str]:
        return [
            f"{family}/{name}"
            for family in (RAW_FAMILY, REFINED_FAMILY)
            if root.get(family) is not None and name in root[family]
        ]

    root = open_zarr_group_direct(training_path, mode="r")
    plan = plan_import(
        root, source, crop_run=crop_run, target_pose_schema=target_pose_schema
    )
    taken = existing(root)
    if taken:
        raise ValueError(f"{' and '.join(taken)} already exist(s); nothing is overwritten.")
    report = {
        "training_zarr": str(training_path),
        "source_zarr": str(source["path"]),
        "source_run": f"{SOURCE_FAMILY}/{source['run_name']}",
        "source_run_manifest_payload_digest": (
            None if source["manifest"] is None else source["manifest"]["payload_digest"]
        ),
        "pose_model_schema_binding_sha256": source["binding"]["binding_sha256"],
        "model_sha256": source["binding"]["model"]["sha256"],
        "source_run_recording_identity": source["bound_recording_identity"],
        "source_run_recording_identity_source": source[
            "bound_recording_identity_source"
        ],
        "raw_run": f"{RAW_FAMILY}/{name}",
        "refined_run": f"{REFINED_FAMILY}/{name}",
        **{key: value for key, value in plan.items() if not key.startswith("_")},
    }
    if not apply:
        return {**report, "status": "would_write"}

    # The store may be open in a labeling server, whose Apply takes the same
    # lock. Nothing here consolidates the store's metadata.
    with archive_metadata_publication_lock(training_path):
        root = open_zarr_group_direct(training_path, mode="a")
        taken = existing(root)
        if taken:
            raise ValueError(
                f"{' and '.join(taken)} already exist(s); nothing is overwritten."
            )
        crop = root[CROP_FAMILY][plan["crop_run"]]
        if not np.array_equal(
            np.asarray(crop["roi_coordinates_full"][:], dtype=np.float64),
            plan["_origins"],
        ):
            raise RuntimeError(
                "The crop run changed while the import was being planned; "
                "nothing was written."
            )
        selectors_before = _selector_state(root)
        new_families = [
            family for family in (RAW_FAMILY, REFINED_FAMILY) if family not in root
        ]
        try:
            _write_candidate(root, run_name=name, source=source, plan=plan)
            _verify_candidate(
                root, run_name=name, plan=plan, selectors_before=selectors_before
            )
        except Exception:
            # A failed import leaves no partial run behind.
            for family in (RAW_FAMILY, REFINED_FAMILY):
                parent = root.get(family)
                if parent is not None and name in parent:
                    del parent[name]
                if family in new_families and family in root:
                    del root[family]
            raise
    return {**report, "status": "written"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "training_zarr", type=Path, help="the recording's <recording>_training.zarr"
    )
    parser.add_argument(
        "--source-zarr",
        type=Path,
        required=True,
        help="the recording's <recording>_analysis.zarr holding the predictions",
    )
    parser.add_argument(
        "--source-run",
        required=True,
        help="the published raw keypoint run in it (keypoints_runs/<run>)",
    )
    parser.add_argument(
        "--crop-run", required=True, help="the training crop run whose rows are seeded"
    )
    parser.add_argument(
        "--target-pose-schema",
        required=True,
        help="the Palette pose schema the labels are for, e.g. head_tail11_fins_v2",
    )
    parser.add_argument(
        "--run-name", default=None, help="name of the two candidate runs to create"
    )
    parser.add_argument(
        "--apply", action="store_true", help="write the runs; without it nothing changes"
    )
    args = parser.parse_args(argv)
    result = import_keypoint_predictions_to_training_store(
        args.training_zarr,
        source_zarr=args.source_zarr,
        source_run=args.source_run,
        crop_run=args.crop_run,
        target_pose_schema=args.target_pose_schema,
        run_name=args.run_name,
        apply=args.apply,
    )
    json.dump({"tool": TOOL_NAME, **result}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
