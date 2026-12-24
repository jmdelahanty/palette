"""Choose reviewed keypoint runs in training zarrs by skeleton and review state.

A training zarr may hold several refined keypoint runs: several skeletons,
and several versions of one skeleton. No single slot (``latest``,
``authoritative_run``) says which run a training set should use. This module
reads the zarr itself: for one skeleton it takes the run whose review state
matches (``approved`` by default), and it refuses a zarr where more than one
run matches, because then the zarr does not say which one is meant.

Only rows marked ``usable_keypoints`` are listed. Every point keeps its
origin (``fisheye.shared.keypoint_origin``), so a point a person marked not
visible stays distinguishable from a point nobody placed: both have no
coordinates, and their origins differ.

Nothing here writes to a zarr or to the registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from fisheye.shared.keypoint_motion_authority import (
    KeypointMotionAuthorityError,
    keypoint_source_crop_run_from_attributes,
)
from fisheye.shared.keypoint_origin import (
    KEYPOINT_ORIGIN_CODES,
    MANUAL_NOT_VISIBLE,
)
from fisheye.shared.keypoint_review_state import (
    ANCHORED,
    APPROVED,
    UNANCHORED,
    crop_anchoring_gaps,
    require_keypoint_review_state,
)
from fisheye.shared.type_conversions import normalize_attr as _decode_attr
from fisheye.shared.zarr.training_crop_materialization import (
    ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR,
    PixelSourceCodeMapError,
    declared_pixel_source_code_map,
)
from fisheye.training.mask_derivation_currency import (
    OutdatedMaskDerivationError,
    require_current_mask_derivation,
)
from fisheye.utils.prepare_keypoint_training_from_registry import (
    _resolve_dataset_skeleton_identity,
    _resolve_keypoint_labels,
    _resolve_keypoint_skeleton,
    _resolve_refined_parent,
    _resolve_refined_parent_name,
    _resolve_review_status_sources,
)

SELECTION_SCHEMA_ID = "palette.training.reviewed_keypoint_selection"
SELECTION_SCHEMA_VERSION = 1

# What a row's pixels are when the crop run names no other source: the crop
# stored in the zarr is the only copy.
STORED_CROP_ONLY = "stored_crop_only"

# Crop-run arrays that carry per-row lineage, when a crop run has them.
_ACQUISITION_FRAME_ARRAY = "source_acquisition_frame_index"
_CROP_VIDEO_FRAME_ARRAY = "source_crop_video_frame_indices"
_PIXEL_SOURCE_CODES_ARRAY = "pixel_source_codes"
_ROI_ORIGIN_ARRAYS = ("roi_coordinates_full", "source_roi_coordinates_full")

_CROP_PIXEL_ATTRS = (
    "source_pixel_range",
    "source_pixels",
    "pixel_operation",
    "decode_backend",
)
_RAW_VIDEO_PIXEL_ATTRS = (
    "color_range",
    "source_pixel_range",
    "source_pixel_contract",
    "applied_range_semantics",
    "decode_contract_status",
)


class ReviewedKeypointSelectionError(ValueError):
    """A zarr or run that cannot be selected without guessing."""


@dataclass(frozen=True)
class RefinedRunSummary:
    """One refined keypoint run, as far as selection needs to know it."""

    run_name: str
    skeleton_id: Optional[str]
    point_count: int
    review_state: Optional[str]
    intended_use: Optional[str]
    review_status: Optional[dict[str, Any]]

    def as_brief(self) -> dict[str, Any]:
        return {
            "refined_run": self.run_name,
            "skeleton_id": self.skeleton_id,
            "review_state": self.review_state,
            "intended_use": self.intended_use,
        }


def summarize_refined_keypoint_runs(
    root: Any, *, zarr_path: Optional[Path] = None
) -> list[RefinedRunSummary]:
    """Every refined keypoint run in ``root`` with its skeleton and review state."""

    parent = _resolve_refined_parent(root)
    if parent is None:
        return []
    parent_name = _resolve_refined_parent_name(root)
    summaries: list[RefinedRunSummary] = []
    for run_name in sorted(str(name) for name in parent.group_keys()):
        group = parent[run_name]
        if "keypoints_roi" not in group:
            continue
        shape = tuple(int(v) for v in group["keypoints_roi"].shape)
        if len(shape) != 3 or shape[2] != 2:
            continue
        try:
            skeleton_id, _ = _resolve_dataset_skeleton_identity(
                kp_group=group, keypoint_count=shape[1], fallback_kpt_shape=None
            )
        except ValueError as exc:
            raise ReviewedKeypointSelectionError(
                f"refined run '{run_name}': {exc}"
            ) from exc
        sources = _resolve_review_status_sources(
            group,
            zarr_path=zarr_path,
            refined_parent_name=parent_name,
            refined_run_name=run_name,
        )
        if sources.get("divergence") == "conflict":
            raise ReviewedKeypointSelectionError(
                f"refined run '{run_name}': its review status differs between the "
                "opened group and the file on disk."
            )
        status = sources.get("effective")
        status = dict(status) if isinstance(status, Mapping) else None
        summaries.append(
            RefinedRunSummary(
                run_name=run_name,
                skeleton_id=skeleton_id,
                point_count=shape[1],
                review_state=_decode_attr(status.get("state")) if status else None,
                intended_use=(
                    _decode_attr(status.get("intended_use")) if status else None
                ),
                review_status=status,
            )
        )
    return summaries


def select_reviewed_keypoint_run(
    root: Any,
    *,
    skeleton_id: str,
    review_state: str = APPROVED,
    intended_use: Optional[str] = None,
    zarr_path: Optional[Path] = None,
) -> tuple[Optional[RefinedRunSummary], list[RefinedRunSummary]]:
    """The one run of ``skeleton_id`` in ``review_state``, and all runs of that skeleton.

    Returns ``(None, runs)`` when no run matches. Raises when more than one
    matches: the zarr then does not say which run to train on, and picking
    the newest would be a guess.
    """

    require_keypoint_review_state(review_state)
    of_skeleton = [
        run
        for run in summarize_refined_keypoint_runs(root, zarr_path=zarr_path)
        if run.skeleton_id == skeleton_id
    ]
    matches = [
        run
        for run in of_skeleton
        if run.review_state == review_state
        and (intended_use is None or run.intended_use == intended_use)
    ]
    if len(matches) > 1:
        names = ", ".join(run.run_name for run in matches)
        raise ReviewedKeypointSelectionError(
            f"{len(matches)} runs with skeleton '{skeleton_id}' are {review_state}: "
            f"{names}. Exactly one may be; give the others another review state."
        )
    return (matches[0] if matches else None), of_skeleton


def _row_array(group: Any, name: str, rows: int) -> Optional[np.ndarray]:
    if name not in group:
        return None
    values = np.asarray(group[name][:])
    if values.shape[0] != rows:
        raise ReviewedKeypointSelectionError(
            f"array '{name}' has {values.shape[0]} rows, expected {rows}."
        )
    return values


def _declared_origin_names(group: Any) -> dict[int, str]:
    """The run's own origin codebook, checked against the shared one."""

    declared = group.attrs.get("keypoint_origin_codes")
    if not isinstance(declared, Mapping) or not declared:
        raise ReviewedKeypointSelectionError(
            "run has keypoint_origin but declares no keypoint_origin_codes."
        )
    names: dict[int, str] = {}
    for name, code in declared.items():
        if KEYPOINT_ORIGIN_CODES.get(str(name)) != code:
            raise ReviewedKeypointSelectionError(
                f"keypoint_origin_codes declares {name!r}={code!r}, which is not "
                "in the shared keypoint origin codebook."
            )
        names[int(code)] = str(name)
    return names


def _picked_attrs(attrs: Mapping[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {name: attrs.get(name) for name in names if attrs.get(name) is not None}


def _text_entries(value: Any) -> dict[str, str]:
    """The plain-text entries of a mapping attribute (nested values are left out)."""

    if not isinstance(value, Mapping):
        return {}
    return {str(key): item for key, item in value.items() if isinstance(item, str)}


def build_reviewed_run_selection(
    root: Any,
    *,
    zarr_path: Path,
    run: RefinedRunSummary,
    dataset_id: Optional[str] = None,
) -> dict[str, Any]:
    """Describe ``run`` and list its usable rows and their points.

    Returns ``{"run": ..., "rows": ..., "points": ...}``. ``run`` is a JSON
    mapping. ``rows`` and ``points`` are column mappings (name to a list)
    with one entry per usable row and per point of a usable row.
    """

    parent = _resolve_refined_parent(root)
    parent_name = _resolve_refined_parent_name(root)
    group = parent[run.run_name]
    try:
        # A mask-derived tail version is refused when its masks were since
        # corrected; every other run is not applicable and passes unchanged.
        require_current_mask_derivation(root, group, run_name=run.run_name)
    except OutdatedMaskDerivationError as exc:
        raise ReviewedKeypointSelectionError(str(exc)) from exc
    points = np.asarray(group["keypoints_roi"][:], dtype=np.float64)
    rows, point_count = int(points.shape[0]), int(points.shape[1])
    usable = _row_array(group, "usable_keypoints", rows)
    if usable is None:
        raise ReviewedKeypointSelectionError("run has no usable_keypoints.")
    usable = usable.astype(bool)

    labels = _resolve_keypoint_labels(group)
    if not labels or len(labels) != point_count:
        raise ReviewedKeypointSelectionError(
            f"run declares {len(labels or [])} keypoint labels for {point_count} points."
        )
    try:
        edges, _ = _resolve_keypoint_skeleton(group, keypoint_count=point_count)
    except ValueError:
        edges = None

    try:
        crop_name = keypoint_source_crop_run_from_attributes(group.attrs)
    except KeypointMotionAuthorityError as exc:
        raise ReviewedKeypointSelectionError(
            f"run does not name its source crop run: {exc}"
        ) from exc
    crop = root.get(f"crop_runs/{crop_name}")
    if crop is None or "roi_images" not in crop:
        raise ReviewedKeypointSelectionError(
            f"run's source crop run {crop_name!r} is missing or has no roi_images."
        )
    roi_shape = tuple(int(v) for v in crop["roi_images"].shape)
    if roi_shape[0] != rows or len(roi_shape) < 3:
        raise ReviewedKeypointSelectionError(
            f"crop run '{crop_name}' roi_images shape {roi_shape} does not match "
            f"{rows} keypoint rows."
        )
    anchoring_gaps = crop_anchoring_gaps(root, crop)

    frame_indices = _row_array(crop, "frame_indices", rows)
    acquisition_frames = _row_array(crop, _ACQUISITION_FRAME_ARRAY, rows)
    crop_video_frames = _row_array(crop, _CROP_VIDEO_FRAME_ARRAY, rows)
    pixel_source_codes = _row_array(crop, _PIXEL_SOURCE_CODES_ARRAY, rows)
    pixel_source_names = crop.attrs.get("pixel_source_code_map")
    if pixel_source_codes is not None and not isinstance(pixel_source_names, Mapping):
        raise ReviewedKeypointSelectionError(
            f"crop run '{crop_name}' has pixel_source_codes but no pixel_source_code_map."
        )
    pixel_source_map_version: Optional[int] = None
    if pixel_source_codes is not None:
        # The map's version decides its labels (v1 or v2); an unknown version
        # is refused.  Labels are passed on as declared: they say where a row's
        # pixels came from, never its compression.
        try:
            pixel_source_map_version, _ = declared_pixel_source_code_map(crop.attrs)
        except PixelSourceCodeMapError as exc:
            raise ReviewedKeypointSelectionError(f"crop run '{crop_name}': {exc}") from exc
    roi_origin: Optional[np.ndarray] = None
    roi_origin_array: Optional[str] = None
    for name in _ROI_ORIGIN_ARRAYS:
        candidate = _row_array(crop, name, rows)
        if candidate is not None and candidate.shape == (rows, 2):
            roi_origin, roi_origin_array = candidate, name
            break

    origins = _row_array(group, "keypoint_origin", rows)
    origin_names: dict[int, str] = {}
    if origins is not None:
        if origins.shape != (rows, point_count):
            raise ReviewedKeypointSelectionError(
                f"keypoint_origin shape {origins.shape} is not ({rows}, {point_count})."
            )
        origin_names = _declared_origin_names(group)
        undeclared = sorted(set(np.unique(origins).tolist()) - set(origin_names))
        if undeclared:
            raise ReviewedKeypointSelectionError(
                f"keypoint_origin holds codes the run does not declare: {undeclared}."
            )
    manual_edit = _row_array(group, "keypoint_manual_edit", rows)
    if manual_edit is not None and manual_edit.shape != (rows, point_count):
        raise ReviewedKeypointSelectionError(
            f"keypoint_manual_edit shape {manual_edit.shape} is not "
            f"({rows}, {point_count})."
        )

    selected = np.flatnonzero(usable)
    placed = np.isfinite(points).all(axis=2)
    unplaced = ~placed
    if origins is not None:
        unplaced &= origins != KEYPOINT_ORIGIN_CODES[MANUAL_NOT_VISIBLE]
    origin_counts: dict[str, int] = {}
    if origins is not None:
        codes, counts = np.unique(origins[selected], return_counts=True)
        origin_counts = {
            origin_names[int(code)]: int(count) for code, count in zip(codes, counts)
        }

    def _optional(values: Optional[np.ndarray], row: int) -> Optional[int]:
        return None if values is None else int(values[row])

    row_columns: dict[str, list[Any]] = {
        name: []
        for name in (
            "dataset_id",
            "recording_id",
            "zarr_path",
            "refined_run",
            "row_index",
            "crop_run",
            "crop_height",
            "crop_width",
            "frame_index",
            "frame_index_domain",
            "acquisition_frame_index",
            "crop_video_frame_index",
            "pixel_source",
            "roi_origin_x",
            "roi_origin_y",
        )
    }
    point_columns: dict[str, list[Any]] = {
        name: []
        for name in (
            "dataset_id",
            "zarr_path",
            "refined_run",
            "row_index",
            "point_index",
            "bodypart",
            "x",
            "y",
            "origin_code",
            "origin",
            "manual_edit",
        )
    }
    recording_id = _decode_attr(root.attrs.get("recording_id"))
    frame_index_domain = _decode_attr(crop.attrs.get("frame_index_domain"))
    for row in selected.tolist():
        if pixel_source_codes is None:
            pixel_source = STORED_CROP_ONLY
        else:
            code = str(int(pixel_source_codes[row]))
            if code not in pixel_source_names:
                raise ReviewedKeypointSelectionError(
                    f"crop run '{crop_name}' row {row} has pixel source code {code}, "
                    "which pixel_source_code_map does not name."
                )
            pixel_source = str(pixel_source_names[code])
        row_columns["dataset_id"].append(dataset_id)
        row_columns["recording_id"].append(recording_id)
        row_columns["zarr_path"].append(str(zarr_path))
        row_columns["refined_run"].append(run.run_name)
        row_columns["row_index"].append(row)
        row_columns["crop_run"].append(crop_name)
        row_columns["crop_height"].append(roi_shape[1])
        row_columns["crop_width"].append(roi_shape[2])
        row_columns["frame_index"].append(_optional(frame_indices, row))
        row_columns["frame_index_domain"].append(frame_index_domain)
        row_columns["acquisition_frame_index"].append(
            _optional(acquisition_frames, row)
        )
        row_columns["crop_video_frame_index"].append(_optional(crop_video_frames, row))
        row_columns["pixel_source"].append(pixel_source)
        row_columns["roi_origin_x"].append(
            None if roi_origin is None else int(roi_origin[row, 0])
        )
        row_columns["roi_origin_y"].append(
            None if roi_origin is None else int(roi_origin[row, 1])
        )
        for index in range(point_count):
            is_placed = bool(placed[row, index])
            point_columns["dataset_id"].append(dataset_id)
            point_columns["zarr_path"].append(str(zarr_path))
            point_columns["refined_run"].append(run.run_name)
            point_columns["row_index"].append(row)
            point_columns["point_index"].append(index)
            point_columns["bodypart"].append(labels[index])
            point_columns["x"].append(float(points[row, index, 0]) if is_placed else None)
            point_columns["y"].append(float(points[row, index, 1]) if is_placed else None)
            point_columns["origin_code"].append(
                None if origins is None else int(origins[row, index])
            )
            point_columns["origin"].append(
                None if origins is None else origin_names[int(origins[row, index])]
            )
            point_columns["manual_edit"].append(
                None if manual_edit is None else bool(manual_edit[row, index])
            )

    raw_video = root.get("raw_video")
    record = {
        "zarr_path": str(zarr_path),
        "dataset_id": dataset_id,
        "recording_id": recording_id,
        "refined_run": run.run_name,
        "refined_run_path": f"{parent_name}/{run.run_name}",
        "refined_schema_id": _decode_attr(group.attrs.get("schema_id")),
        "skeleton_id": run.skeleton_id,
        "keypoint_labels": list(labels),
        "skeleton_edges": edges,
        "keypoint_origin_codes": (
            {name: code for code, name in sorted(origin_names.items())}
            if origins is not None
            else None
        ),
        "review_status": run.review_status,
        "coordinate_system": _decode_attr(group.attrs.get("coordinate_system")),
        "source_crop_run": crop_name,
        "crop_anchoring": UNANCHORED if anchoring_gaps else ANCHORED,
        "crop_anchoring_gaps": list(anchoring_gaps),
        "crop_size_hw": [roi_shape[1], roi_shape[2]],
        "stored_pixels_path": f"crop_runs/{crop_name}/roi_images",
        "frame_index_domain": frame_index_domain,
        "roi_origin_array": roi_origin_array,
        "crop_source_bindings": _text_entries(crop.attrs.get("source_bindings")),
        "acquisition_crop_video_path": _decode_attr(
            crop.attrs.get("acquisition_crop_video_path")
        ),
        "pixel_source_code_map": (
            dict(pixel_source_names) if isinstance(pixel_source_names, Mapping) else None
        ),
        # Present only for a run that declares its map version (v2 onward), so
        # a v1 run's record is unchanged.
        **(
            {ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR: pixel_source_map_version}
            if ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR in crop.attrs
            else {}
        ),
        "pixel_declarations": {
            "crop_run": _picked_attrs(crop.attrs, _CROP_PIXEL_ATTRS),
            "raw_video": (
                _picked_attrs(raw_video.attrs, _RAW_VIDEO_PIXEL_ATTRS)
                if raw_video is not None
                else {}
            ),
        },
        "row_count": rows,
        "usable_row_count": int(selected.size),
        "point_count": point_count,
        "usable_rows_with_unplaced_points": int(unplaced[selected].any(axis=1).sum()),
        "origin_counts_usable_rows": origin_counts,
    }
    return {"run": record, "rows": row_columns, "points": point_columns}
