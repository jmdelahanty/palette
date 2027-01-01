#!/usr/bin/env python3
"""Export keypoint-training Zarr datasets from a training manifest.

Merged mode is the initial supported mode:
- one merged Zarr for the full training set
- fixed split arrays (train/val/test)
- source-index traceability arrays
- merged config/manifest emission for train_keypoints
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
import zarr
from zarr.core.dtype import VariableLengthUTF8

from fisheye.registry.db import Registry, RegistryPaths
from fisheye.pose.schema import (
    normalize_ordered_skeleton_edges,
    resolve_keypoint_labels_from_attrs,
    resolve_ordered_skeleton_edges_from_attrs,
    resolve_skeleton_identity_from_attrs,
)
from fisheye.shared.batch_logging import utc_now
from fisheye.shared.frame_flags import ROW_IDENTITY_ARRAYS, resolve_row_identity_arrays
from fisheye.shared.detect_reason_codec import read_reason_labels
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.training_export_source_digest import (
    ROWS_SELECTED,
    SOURCE_RUN_DIGESTS_KEY,
    SourceReadView,
    SourceRowsHasher,
    build_source_run_digests,
)
from fisheye.shared.type_conversions import normalize_attr as _shared_as_text
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.shared.atomic_run_publisher import tree_inventory
from fisheye.shared.zarr.metadata_equivalence import (
    validate_direct_consolidated_subtree,
)
from fisheye.shared.zarr.merged_keypoint_training_storage import (
    LEGACY_SCHEMA_ID,
    LEGACY_SCHEMA_VERSION,
    PlannedTrainingArray,
    create_planned_training_array,
    newer_storage_version_problem,
    plan_merged_keypoint_training_arrays,
    storage_plan_manifest,
    validate_merged_keypoint_training_storage,
)
from fisheye.shared.zarr.merged_keypoint_visibility import (
    KEYPOINT_VISIBILITY_ARRAY,
    KEYPOINT_VISIBILITY_SEMANTICS,
    VISIBILITY_PLACED,
    storage_requires_visibility,
    visibility_errors,
)
from fisheye.shared.training_zarr_helpers import (
    ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY,
    rows_left_out_record,
)
from fisheye.shared.zarr.crop_consumer import (
    authoritative_crop_roi_pixel_contract,
    crop_run_can_be_named_by_row,
    crop_run_rows_excluded_for_unnamed_pixels,
)
from fisheye.shared.zarr.training_crop_materialization import (
    SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER,
)
from fisheye.shared.zarr_helpers import (
    archive_metadata_publication_lock,
    consolidate_metadata_capture_expected_warnings,
    open_zarr_group_direct,
)
from fisheye.shared.zarr.refined_keypoint_manifest import (
    refined_keypoint_source_bindings_from_manifest,
)
from fisheye.shared.zarr.materialized_pose_training_source import (
    inspect_materialized_pose_crop_source,
    inspect_recovered_pose_crop_source,
)
from fisheye.utils import export_keypoint_source_digests as source_digests
from fisheye.utils import export_keypoint_visibility as export_visibility
from fisheye.utils import prepare_keypoint_training_from_registry as prepare_pose
from fisheye.shared.system_metadata import build_invocation_record
from fisheye.training.config import PoseConfig
from fisheye.training.mask_derivation_currency import require_current_mask_derivation

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        Progress,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
except Exception:  # pragma: no cover - rich is optional
    Console = None  # type: ignore
    Progress = None  # type: ignore
    TextColumn = None  # type: ignore
    BarColumn = None  # type: ignore
    TaskProgressColumn = None  # type: ignore
    TimeElapsedColumn = None  # type: ignore
    TimeRemainingColumn = None  # type: ignore


@dataclass
class PoseMergeSourceSpec:
    ordinal: int
    dataset_name: str
    dataset_id: str
    source_zarr: Path
    annotation_zarr: Path
    source_crop_run: str
    keypoint_run: str
    source_type_resolved: str
    source_sample_count: int
    sample_count: int
    selected_indices: np.ndarray
    recording_id: str
    leakage_group_id: Optional[str]
    leakage_group_source: Optional[str]
    row_gate_policy: str
    row_gate_refined_run: Optional[str]
    row_gate_selected: int
    row_gate_total: int
    row_gate_raw_success_true: int
    row_gate_usable_true: Optional[int]
    roi_path: str
    bbox_path: str
    keypoints_path: str
    success_path: str
    frame_indices_path: Optional[str]
    source_acquisition_frame_index_path: Optional[str]
    source_original_frame_map_path: Optional[str]
    frame_mapping_method: str
    detection_source_path: Optional[str]
    roi_shape: Tuple[int, ...]
    roi_dtype: np.dtype
    roi_chunks: Optional[Tuple[int, ...]]
    roi_output_shape: Tuple[int, ...]
    roi_transform_mode: str
    roi_pad_before: Tuple[int, int]
    roi_pad_after: Tuple[int, int]
    roi_pixel_contract: Optional[Dict[str, Any]]
    roi_pixel_contract_name: Optional[str]
    keypoint_shape: Tuple[int, ...]
    keypoint_dtype: np.dtype
    keypoint_output_dtype: np.dtype
    keypoint_dtype_transform: str
    keypoint_labels: List[str]
    skeleton: List[List[int]]
    skeleton_id: Optional[str]
    kpt_shape: Optional[Tuple[int, int]]
    skeleton_signature: str
    dish_design: Optional[str]
    canvas_name: Optional[str]
    rig_id: Optional[str]
    box_only_selected_mask: Optional[np.ndarray] = None
    row_gate_box_only_true: Optional[int] = None
    row_gate_box_only_selected: int = 0
    source_kind: str = "legacy_crop_keypoints"
    materialized_source_binding: Optional[Dict[str, Any]] = None
    materialized_lineage_paths: Optional[Dict[str, str]] = None
    materialized_origin_coordinate_system: Optional[str] = None
    materialized_bbox_format: Optional[str] = None
    # What discovery read from this source; the copy adds its reads
    # (training_export.source_run_digests).
    source_reads: Optional[source_digests.KeypointSourceReads] = None
    # Set only when rows of the crop run are excluded because their pixels have
    # no named format: the source's entry of
    # training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]. The rows it names
    # as left out are not in ``selected_indices``.
    rows_left_out: Optional[Dict[str, Any]] = None


@dataclass
class PoseMergeResult:
    run_name: str
    total_samples: int
    total_successful: int
    total_failed: int
    detection_source_counts: Dict[str, int]
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    source_specs: List[PoseMergeSourceSpec]
    input_format: str
    source_type: str
    source_type_counts: Dict[str, int]
    keypoint_shape: Tuple[int, ...]
    keypoint_labels: List[str]
    skeleton: List[List[int]]
    skeleton_id: Optional[str]
    kpt_shape: Optional[Tuple[int, int]]
    skeleton_signature: str
    row_gate_policy: str
    row_gate_counts: Dict[str, int]
    keypoint_supervision_counts: Dict[str, int]
    split_strategy: str
    split_unit: str
    roi_transform_mode: str
    target_roi_hw: Optional[Tuple[int, int]]
    storage_plans: Optional[Dict[str, PlannedTrainingArray]]
    keypoint_dtype_policy: str
    keypoint_cast_max_abs_error: Dict[str, float]


_utc_now = utc_now


def _sha256(path: Path) -> str:
    hasher = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_manifest_stem(value: str) -> str:
    text = str(value).strip()
    while text.endswith(".manifest"):
        text = text[: -len(".manifest")]
    return text


def _ensure_suffix(value: str, suffix: str) -> str:
    text = str(value).strip()
    return text if text.endswith(suffix) else f"{text}{suffix}"


_as_text = _shared_as_text


BOX_ONLY_REASON_TAG = "fish_present_no_keypoints"
LEAKAGE_GROUP_SOURCES = {
    "registered_subject",
    "acquisition_start_fallback",
    "recording_fallback",
}
MATERIALIZED_SOURCE_KINDS = frozenset(
    {"materialized_pose_crop", "recovered_pose_crop"}
)


def _source_type_counts(values: Sequence[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in values:
        text = str(value).strip().lower() if value is not None else ""
        if not text:
            continue
        counts[text] = int(counts.get(text, 0) + 1)
    return dict(sorted(counts.items()))


def _reason_has_tag(reason_value: object, tag: str) -> bool:
    reason_text = _as_text(reason_value)
    if reason_text is None:
        return False
    tag_norm = str(tag).strip().lower()
    if not tag_norm:
        return False
    tokens = [
        token.strip().lower()
        for token in reason_text.replace(",", "|").replace(";", "|").split("|")
        if token is not None
    ]
    return tag_norm in {token for token in tokens if token}


def _read_reason_labels_safe(
    group: zarr.Group, reads: Optional[SourceReadView] = None
) -> Optional[np.ndarray]:
    try:
        labels = read_reason_labels(group, reads=reads)
    except Exception:
        labels = None
    if labels is None:
        return None
    return np.asarray(labels, dtype=object)


def _resolve_roi_pixel_contract(
    crop_group: zarr.Group,
    *,
    run_id: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The pixel contract a source's crop run is exported under, and its name.

    ``run_id`` is the crop run's name under ``crop_runs``. The export opens
    each run at its own path, where the group has no name of its own; without
    ``run_id`` the group's ``basename`` is used.
    """

    raw_contract = crop_group.attrs.get("roi_pixel_contract")
    contract = dict(raw_contract) if isinstance(raw_contract, Mapping) else None
    contract_name = _as_text(crop_group.attrs.get("roi_pixel_contract_name")) or (
        _as_text(contract.get("name")) if contract is not None else None
    )
    if contract_name is not None:
        return contract, contract_name

    # A reviewed acquisition-hybrid training crop run written before its
    # writer stamped roi_pixel_contract resolves from its own evidence, so it
    # exports under the same name as a stamped run of the same provider.
    # Runs of every other provider keep the resolution below unchanged.
    if (
        crop_group.attrs.get("training_materialization_provider")
        == SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER
    ):
        authoritative = authoritative_crop_roi_pixel_contract(
            crop_group, run_id=str(run_id or crop_group.basename)
        )
        if authoritative is not None:
            return dict(authoritative), str(authoritative["name"])

    binding = crop_group.attrs.get("training_crop_materialization_binding")
    binding_payload = binding.get("payload") if isinstance(binding, Mapping) else None
    declarations = (
        binding_payload.get("array_declarations")
        if isinstance(binding_payload, Mapping)
        else None
    )
    roi_declaration = (
        declarations.get("roi_images") if isinstance(declarations, Mapping) else None
    )
    roi_shape = (
        roi_declaration.get("shape") if isinstance(roi_declaration, Mapping) else None
    )
    roi_dtype = (
        _as_text(roi_declaration.get("dtype"))
        if isinstance(roi_declaration, Mapping)
        else None
    )
    if (
        isinstance(binding_payload, Mapping)
        and binding_payload.get("schema_id")
        == "palette.training_crop_materialization_binding"
        and binding_payload.get("schema_version") == 1
        and isinstance(roi_shape, list)
        and len(roi_shape) == 3
        and roi_dtype in {"|u1", "uint8"}
    ):
        contract_name = "palette_training_crop_materialization_gray_uint8_v1"
        return (
            {
                "name": contract_name,
                "channels": "gray",
                "dtype": "uint8",
                "source_binding_schema_id": binding_payload.get("schema_id"),
                "source_binding_schema_version": binding_payload.get("schema_version"),
                "source_binding_digest": binding.get("payload_digest"),
            },
            contract_name,
        )
    return contract, contract_name


def _keypoint_schema_attrs(group: zarr.Group) -> Dict[str, Any]:
    """Normalize legacy flat and strict-v2 nested skeleton declarations."""

    attrs = dict(group.attrs)
    source_bindings = attrs.get("source_bindings")
    if isinstance(source_bindings, Mapping):
        bindings = refined_keypoint_source_bindings_from_manifest(source_bindings)
        semantics = dict(bindings.skeleton_semantics)
        attrs.setdefault("skeleton_id", bindings.skeleton_id)
        attrs.setdefault("kpt_shape", semantics.get("kpt_shape"))
        attrs.setdefault("keypoint_labels", semantics.get("keypoint_labels"))
        attrs.setdefault("pose_schema", semantics)
    model_binding = attrs.get("pose_model_schema_binding")
    pose_schema = (
        model_binding.get("pose_schema") if isinstance(model_binding, Mapping) else None
    )
    if isinstance(pose_schema, Mapping):
        attrs.setdefault("skeleton_id", pose_schema.get("skeleton_id"))
        attrs.setdefault("kpt_shape", pose_schema.get("kpt_shape"))
        attrs.setdefault("keypoint_labels", pose_schema.get("keypoint_labels"))
        attrs.setdefault("pose_schema", dict(pose_schema))
    return attrs


def _refined_keypoint_source_run(group: zarr.Group) -> Optional[str]:
    direct = _as_text(
        group.attrs.get("source_keypoints_run")
        or group.attrs.get("source_keypoint_run")
    )
    if direct:
        return direct
    source_bindings = group.attrs.get("source_bindings")
    if isinstance(source_bindings, Mapping):
        return refined_keypoint_source_bindings_from_manifest(
            source_bindings
        ).raw_run_id
    return None


def _resolve_required_roi_pixel_contract_name(
    *,
    manifest_payload: Mapping[str, Any],
    dataset_payload: Mapping[str, Any],
) -> Optional[str]:
    return (
        _as_text(dataset_payload.get("required_roi_pixel_contract_name"))
        or _as_text(dataset_payload.get("roi_pixel_contract_name"))
        or _as_text(manifest_payload.get("required_roi_pixel_contract_name"))
    )


def _open_source_group_direct(source_zarr: Path, relative_path: str) -> zarr.Group:
    """Open one source run at its exact path, bypassing parent inline metadata.

    Zarr 3 child traversal may reuse an inline consolidated declaration attached to
    an ancestor group even when that ancestor was opened with
    ``use_consolidated=False``.  Training sources are mutable review artifacts, so
    their run metadata must be read from the run's direct ``zarr.json`` node.
    """

    return open_zarr_group_direct(source_zarr / relative_path, mode="r")


def _open_source_array_direct(source_zarr: Path, relative_path: str) -> zarr.Array:
    group_path, separator, array_name = str(relative_path).rpartition("/")
    if not separator or not group_path or not array_name:
        raise ValueError(f"Source array path must include a group: {relative_path!r}")
    return _open_source_group_direct(source_zarr, group_path)[array_name]


def _source_array_metadata_exists(source_zarr: Path, relative_path: str) -> bool:
    node_path = source_zarr / relative_path
    return (node_path / "zarr.json").is_file() or (node_path / ".zarray").is_file()


def _clean_slug(value: Optional[str], fallback: str) -> str:
    text = _as_text(value) or fallback
    cleaned = "".join(
        ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in text.strip()
    )
    return cleaned or fallback


def _manifest_leakage_group(
    dataset: Mapping[str, Any],
    *,
    dataset_id: str,
) -> tuple[str, Optional[str], Optional[str]]:
    recording_id = _as_text(dataset.get("recording_id") or dataset.get("session_uuid"))
    if recording_id is None:
        recording_id = str(dataset_id).split(":", 1)[0].strip()
    if not recording_id:
        raise ValueError(f"Dataset {dataset_id!r} has no recording identity.")
    raw_group = dataset.get("leakage_group")
    if raw_group is None:
        return recording_id, None, None
    if not isinstance(raw_group, Mapping):
        raise ValueError(f"Dataset {dataset_id!r} leakage_group must be an object.")
    group_id = _as_text(raw_group.get("id"))
    group_source = _as_text(raw_group.get("source"))
    if group_id is None or group_source is None:
        raise ValueError(
            f"Dataset {dataset_id!r} leakage_group requires non-empty id and source."
        )
    if group_source not in LEAKAGE_GROUP_SOURCES:
        raise ValueError(
            f"Dataset {dataset_id!r} leakage_group.source {group_source!r} is unsupported."
        )
    return recording_id, group_id, group_source


def _parse_split_spec(spec: str) -> Tuple[float, float, float]:
    parts = [part.strip() for part in str(spec).split("/") if part.strip()]
    if len(parts) not in {2, 3}:
        raise ValueError(
            f"Invalid --split '{spec}'. Use train/val or train/val/test (e.g. 0.8/0.2)."
        )
    values = [float(part) for part in parts]
    if any(value < 0.0 for value in values):
        raise ValueError(f"Invalid --split '{spec}': ratios must be non-negative.")
    total = sum(values)
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(
            f"Invalid --split '{spec}': ratios must sum to 1.0 (got {total:.6f})."
        )
    if len(values) == 2:
        return values[0], values[1], 0.0
    return values[0], values[1], values[2]


def _parse_roi_hw(value: str) -> Tuple[int, int]:
    normalized = str(value).strip().lower().replace(",", "x")
    parts = [part.strip() for part in normalized.split("x") if part.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            "ROI shape must be HEIGHTxWIDTH, for example 512x512."
        )
    try:
        height, width = (int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI dimensions must be integers.") from exc
    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError("ROI dimensions must be positive.")
    return height, width


def _compute_split_indices(
    total: int,
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if total < 0:
        raise ValueError(f"Invalid sample count: {total}")
    order = np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)

    if total == 0:
        return order.copy(), order.copy(), order.copy()

    train_count = int(round(total * train_ratio))
    val_count = int(round(total * val_ratio))
    train_count = max(0, min(train_count, total))
    val_count = max(0, min(val_count, total - train_count))
    test_count = total - train_count - val_count
    if test_ratio <= 0.0:
        val_count = total - train_count
        test_count = 0

    train_idx = order[:train_count]
    val_idx = order[train_count : train_count + val_count]
    test_idx = order[train_count + val_count : train_count + val_count + test_count]
    return train_idx, val_idx, test_idx


def _compute_dataset_grouped_split_indices(
    source_specs: Sequence[PoseMergeSourceSpec],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign complete source datasets to deterministic, approximately balanced splits."""

    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    active = np.where(ratios > 0.0)[0]
    if active.size == 0:
        raise ValueError("At least one dataset-grouped split ratio must be positive.")
    nonempty = [spec for spec in source_specs if int(spec.sample_count) > 0]
    if len(nonempty) < int(active.size):
        raise ValueError(
            "Dataset-grouped splitting needs at least one non-empty source dataset "
            f"per requested split ({len(nonempty)} sources for {active.size} splits)."
        )

    total = int(sum(int(spec.sample_count) for spec in source_specs))
    targets = ratios * float(total)
    rng = np.random.default_rng(seed)
    tie_break = {int(spec.ordinal): float(rng.random()) for spec in source_specs}
    ordered = sorted(
        nonempty,
        key=lambda spec: (-int(spec.sample_count), tie_break[int(spec.ordinal)]),
    )
    assignments: list[list[PoseMergeSourceSpec]] = [[], [], []]
    counts = np.zeros(3, dtype=np.int64)

    # Seed every requested split with one complete dataset, prioritizing the
    # largest requested target. This makes the fail-closed non-empty guarantee
    # explicit rather than relying on a lucky random order.
    split_seed_order = sorted(
        active.tolist(), key=lambda idx: (-float(targets[idx]), idx)
    )
    for split_idx, spec in zip(split_seed_order, ordered):
        assignments[split_idx].append(spec)
        counts[split_idx] += int(spec.sample_count)

    for spec in ordered[len(split_seed_order) :]:
        candidates: list[tuple[float, float, int]] = []
        for split_idx in active.tolist():
            candidate_counts = counts.astype(np.float64, copy=True)
            candidate_counts[split_idx] += int(spec.sample_count)
            scale = np.maximum(targets, 1.0)
            error = float(np.sum(((candidate_counts - targets) / scale) ** 2))
            remaining_fraction = float(
                (targets[split_idx] - counts[split_idx]) / scale[split_idx]
            )
            candidates.append((error, -remaining_fraction, int(split_idx)))
        split_idx = min(candidates)[2]
        assignments[split_idx].append(spec)
        counts[split_idx] += int(spec.sample_count)

    offsets: dict[int, tuple[int, int]] = {}
    offset = 0
    for spec in source_specs:
        stop = offset + int(spec.sample_count)
        offsets[int(spec.ordinal)] = (offset, stop)
        offset = stop

    split_rows: list[np.ndarray] = []
    for split_specs in assignments:
        pieces = [
            np.arange(*offsets[int(spec.ordinal)], dtype=np.int64)
            for spec in split_specs
        ]
        rows = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)
        rng.shuffle(rows)
        split_rows.append(rows)
    return split_rows[0], split_rows[1], split_rows[2]


def _compute_leakage_grouped_split_indices(
    source_specs: Sequence[PoseMergeSourceSpec],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign complete biological/acquisition groups to deterministic splits."""

    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    active = np.where(ratios > 0.0)[0]
    if active.size == 0:
        raise ValueError("At least one leakage-grouped split ratio must be positive.")

    grouped: dict[str, list[PoseMergeSourceSpec]] = {}
    group_sources: dict[str, str] = {}
    for spec in source_specs:
        group_id = _as_text(spec.leakage_group_id)
        group_source = _as_text(spec.leakage_group_source)
        if group_id is None or group_source is None:
            raise ValueError(
                f"Dataset {spec.dataset_id!r} is missing an explicit leakage_group contract."
            )
        if group_source not in LEAKAGE_GROUP_SOURCES:
            raise ValueError(
                f"Dataset {spec.dataset_id!r} has unsupported leakage-group source "
                f"{group_source!r}."
            )
        previous_source = group_sources.setdefault(group_id, group_source)
        if previous_source != group_source:
            raise ValueError(
                f"Leakage group {group_id!r} has conflicting source declarations "
                f"({previous_source!r} != {group_source!r})."
            )
        grouped.setdefault(group_id, []).append(spec)

    nonempty = [
        (group_id, members, sum(int(spec.sample_count) for spec in members))
        for group_id, members in sorted(grouped.items())
        if sum(int(spec.sample_count) for spec in members) > 0
    ]
    if len(nonempty) < int(active.size):
        raise ValueError(
            "Leakage-grouped splitting needs at least one non-empty group per "
            f"requested split ({len(nonempty)} groups for {active.size} splits)."
        )

    total = int(sum(group[2] for group in nonempty))
    targets = ratios * float(total)
    rng = np.random.default_rng(seed)
    tie_break = {
        group_id: float(rng.random()) for group_id, _members, _count in nonempty
    }
    ordered = sorted(
        nonempty, key=lambda item: (-int(item[2]), tie_break[item[0]], item[0])
    )
    assignments: list[list[tuple[str, list[PoseMergeSourceSpec], int]]] = [[], [], []]
    counts = np.zeros(3, dtype=np.int64)

    split_seed_order = sorted(
        active.tolist(), key=lambda idx: (-float(targets[idx]), idx)
    )
    for split_idx, group in zip(split_seed_order, ordered):
        assignments[split_idx].append(group)
        counts[split_idx] += int(group[2])

    for group in ordered[len(split_seed_order) :]:
        candidates: list[tuple[float, float, int]] = []
        for split_idx in active.tolist():
            candidate_counts = counts.astype(np.float64, copy=True)
            candidate_counts[split_idx] += int(group[2])
            scale = np.maximum(targets, 1.0)
            error = float(np.sum(((candidate_counts - targets) / scale) ** 2))
            remaining_fraction = float(
                (targets[split_idx] - counts[split_idx]) / scale[split_idx]
            )
            candidates.append((error, -remaining_fraction, int(split_idx)))
        split_idx = min(candidates)[2]
        assignments[split_idx].append(group)
        counts[split_idx] += int(group[2])

    offsets: dict[int, tuple[int, int]] = {}
    offset = 0
    for spec in source_specs:
        stop = offset + int(spec.sample_count)
        offsets[int(spec.ordinal)] = (offset, stop)
        offset = stop

    split_rows: list[np.ndarray] = []
    for split_groups in assignments:
        pieces = [
            np.arange(*offsets[int(spec.ordinal)], dtype=np.int64)
            for _group_id, members, _count in split_groups
            for spec in members
        ]
        rows = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)
        rng.shuffle(rows)
        split_rows.append(rows)
    return split_rows[0], split_rows[1], split_rows[2]


def _normalize_chunks(
    chunks: Optional[Tuple[int, ...]], shape: Tuple[int, ...]
) -> Tuple[int, ...]:
    if not shape:
        return ()
    if chunks is None:
        first = 32 if shape[0] >= 32 else max(1, shape[0])
        return (first, *shape[1:])
    normalized: List[int] = []
    for idx, dim in enumerate(shape):
        if idx < len(chunks) and chunks[idx]:
            value = int(chunks[idx])
        else:
            value = int(dim)
        value = max(1, min(value, int(dim)))
        normalized.append(value)
    return tuple(normalized)


def _copy_progress(total: int) -> Optional["Progress"]:
    if total <= 0 or Progress is None:
        return None
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("{task.completed}/{task.total} samples"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=Console() if Console is not None else None,
    )


def _copy_rows(
    src_array: zarr.Array,
    dest_array: zarr.Array,
    dest_start: int,
    count: int,
    *,
    batch_size: int = 128,
    on_copied: Optional[Callable[[int], None]] = None,
) -> None:
    if count <= 0:
        return
    batch_size = max(1, int(batch_size))
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        dest_array[dest_start + start : dest_start + stop] = src_array[start:stop]
        if on_copied is not None:
            on_copied(stop - start)


def _copy_rows_indexed(
    src_array: zarr.Array,
    dest_array: zarr.Array,
    dest_start: int,
    indices: np.ndarray,
    *,
    batch_size: int = 128,
    on_copied: Optional[Callable[[int], None]] = None,
    on_source_block: Optional[Callable[[np.ndarray], None]] = None,
) -> None:
    """Copy rows; ``on_source_block`` receives each block as it was read from the source."""
    if indices.size <= 0:
        return
    batch_size = max(1, int(batch_size))
    for start in range(0, int(indices.size), batch_size):
        stop = min(start + batch_size, int(indices.size))
        idx_batch = indices[start:stop]
        block = src_array[idx_batch]
        if on_source_block is not None:
            on_source_block(block)
        dest_array[dest_start + start : dest_start + stop] = block
        if on_copied is not None:
            on_copied(stop - start)


def _copy_rows_indexed_with_padding(
    src_array: zarr.Array,
    dest_array: zarr.Array,
    dest_start: int,
    indices: np.ndarray,
    *,
    pad_before: Tuple[int, int],
    pad_after: Tuple[int, int],
    batch_size: int = 128,
    on_copied: Optional[Callable[[int], None]] = None,
    on_source_block: Optional[Callable[[np.ndarray], None]] = None,
) -> None:
    """Copy rows with padding; ``on_source_block`` receives each block before it is padded."""
    if indices.size <= 0:
        return
    top, left = (int(value) for value in pad_before)
    bottom, right = (int(value) for value in pad_after)
    if min(top, left, bottom, right) < 0:
        raise ValueError("ROI padding values must be non-negative.")
    batch_size = max(1, int(batch_size))
    for start in range(0, int(indices.size), batch_size):
        stop = min(start + batch_size, int(indices.size))
        source = np.asarray(src_array[indices[start:stop]])
        if on_source_block is not None:
            on_source_block(source)
        pad_width = [(0, 0), (top, bottom), (left, right)]
        pad_width.extend((0, 0) for _ in range(max(0, source.ndim - 3)))
        transformed = np.pad(source, pad_width, mode="constant", constant_values=0)
        dest_array[dest_start + start : dest_start + stop] = transformed
        if on_copied is not None:
            on_copied(stop - start)


def _take_crop_or_source_rows(
    values: np.ndarray,
    selected: np.ndarray,
    *,
    source_detect_row_index: np.ndarray,
    source_sample_count: int,
    source_zarr: Path,
    array_name: str,
) -> np.ndarray:
    if int(values.shape[0]) == int(source_sample_count):
        return values[selected]
    if int(source_detect_row_index.shape[0]) != int(source_sample_count):
        raise ValueError(
            f"{source_zarr}: source_detect_row_index length mismatch for {array_name} "
            f"({source_detect_row_index.shape[0]} != {source_sample_count})."
        )
    mapped = np.asarray(source_detect_row_index[selected], dtype=np.int64)
    if mapped.size and (
        int(mapped.min()) < 0 or int(mapped.max()) >= int(values.shape[0])
    ):
        raise ValueError(
            f"{source_zarr}: source_detect_row_index points outside {array_name} "
            f"(max index {int(mapped.max())}, rows {int(values.shape[0])})."
        )
    return values[mapped]


def _write_string_array(group: zarr.Group, name: str, values: Sequence[str]) -> None:
    labels = np.asarray([str(value) for value in values], dtype=object)
    chunk_size = max(1, min(1024, int(labels.shape[0])))
    arr = group.create_array(
        name,
        shape=(int(labels.shape[0]),),
        dtype=VariableLengthUTF8(),
        fill_value="",
        chunks=(chunk_size,),
        overwrite=True,
    )
    arr[:] = labels


def _json_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(item) for item in raw if item]
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "ignore")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            payload = json.loads(text)
        except Exception:
            return []
        if isinstance(payload, list):
            return [str(item) for item in payload if item]
    return []


def _json_dict(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "ignore")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            payload = json.loads(text)
        except Exception:
            return None
        if isinstance(payload, dict):
            return payload
    return None


def _as_mapping(value: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "ignore")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            payload = json.loads(text)
        except Exception:
            return None
        if isinstance(payload, Mapping):
            return payload
    return None


def _normalize_kpt_shape(value: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        k = int(value[0])
        d = int(value[1])
    except Exception:
        return None
    if k <= 0 or d <= 0:
        return None
    return (k, d)


def _format_kpt_shape(value: Optional[Tuple[int, int]]) -> str:
    if value is None:
        return "missing"
    return f"[{value[0]},{value[1]}]"


def _format_skeleton_signature(
    *, skeleton_id: Optional[str], kpt_shape: Optional[Tuple[int, int]]
) -> str:
    return f"skeleton_id={skeleton_id or 'missing'}, kpt_shape={_format_kpt_shape(kpt_shape)}"


def _resolve_dataset_skeleton_identity(
    *,
    dataset_payload: Dict[str, Any],
    kp_group: zarr.Group,
    source_zarr: Path,
    keypoint_run: str,
    keypoint_count: int,
    manifest_skeleton_id: Optional[str],
    manifest_kpt_shape: Optional[Tuple[int, int]],
) -> Tuple[Optional[str], Tuple[int, int], str]:
    runtime_identity = resolve_skeleton_identity_from_attrs(
        _keypoint_schema_attrs(kp_group),
        keypoint_count=int(keypoint_count),
    )
    dataset_identity = resolve_skeleton_identity_from_attrs(dataset_payload)
    manifest_identity = resolve_skeleton_identity_from_attrs(
        {
            "skeleton_id": manifest_skeleton_id,
            "kpt_shape": (
                list(manifest_kpt_shape) if manifest_kpt_shape is not None else None
            ),
        }
    )

    skeleton_id = (
        runtime_identity.skeleton_id
        or dataset_identity.skeleton_id
        or manifest_identity.skeleton_id
    )
    runtime_kpt_shape = runtime_identity.kpt_shape
    preferred_kpt_shape = dataset_identity.kpt_shape or manifest_identity.kpt_shape

    if runtime_kpt_shape is not None and runtime_kpt_shape[0] != int(keypoint_count):
        raise ValueError(
            f"{source_zarr}: keypoint run '{keypoint_run}' resolved "
            f"{_format_skeleton_signature(skeleton_id=skeleton_id, kpt_shape=runtime_kpt_shape)} "
            f"but keypoints_roi has K={keypoint_count}."
        )
    if preferred_kpt_shape is not None and preferred_kpt_shape[0] != keypoint_count:
        raise ValueError(
            f"{source_zarr}: manifest/dataset pose_schema kpt_shape={list(preferred_kpt_shape)} "
            f"does not match keypoint run '{keypoint_run}' keypoints_roi K={keypoint_count}."
        )

    resolved_dims = None
    if preferred_kpt_shape is not None:
        resolved_dims = int(preferred_kpt_shape[1])
    elif runtime_kpt_shape is not None:
        resolved_dims = int(runtime_kpt_shape[1])
    if resolved_dims is None or resolved_dims <= 0:
        resolved_dims = 2
    resolved_kpt_shape = (int(keypoint_count), int(resolved_dims))

    signature = _format_skeleton_signature(
        skeleton_id=skeleton_id, kpt_shape=resolved_kpt_shape
    )
    return skeleton_id, resolved_kpt_shape, signature


def _resolve_dataset_skeleton_edges(
    *,
    manifest_skeleton: Tuple[Tuple[int, int], ...],
    dataset_payload: Dict[str, Any],
    annotation_group: zarr.Group,
    source_zarr: Path,
    keypoint_run: str,
    keypoint_count: int,
) -> List[List[int]]:
    declarations: List[Tuple[str, Tuple[Tuple[int, int], ...]]] = [
        ("manifest pose_schema.skeleton", manifest_skeleton)
    ]
    if "skeleton" in dataset_payload:
        dataset_edges = normalize_ordered_skeleton_edges(
            dataset_payload.get("skeleton"),
            n_keypoints=int(keypoint_count),
            field=f"{source_zarr} dataset skeleton",
        )
        declarations.append(("dataset skeleton", dataset_edges))

    runtime_edges = resolve_ordered_skeleton_edges_from_attrs(
        dict(annotation_group.attrs),
        n_keypoints=int(keypoint_count),
        allow_package_schema=True,
    )
    if runtime_edges.source != "none":
        declarations.append((runtime_edges.source, runtime_edges.edge_pairs))

    authority_source, authority_edges = declarations[0]
    for source_name, edges in declarations[1:]:
        if edges != authority_edges:
            raise ValueError(
                f"{source_zarr}: exact ordered skeleton edges from {source_name} disagree with "
                f"{authority_source} for keypoint run '{keypoint_run}'."
            )
    return [[int(source), int(target)] for source, target in authority_edges]


def _resolve_dataset_keypoint_labels(
    *,
    manifest_payload: Dict[str, Any],
    dataset_payload: Dict[str, Any],
    annotation_group: zarr.Group,
    source_zarr: Path,
    keypoint_run: str,
    keypoint_count: int,
) -> List[str]:
    runtime_labels = list(
        resolve_keypoint_labels_from_attrs(
            _keypoint_schema_attrs(annotation_group),
            keypoint_count=int(keypoint_count),
        )
    )
    dataset_labels = list(
        resolve_keypoint_labels_from_attrs(
            dataset_payload,
            keypoint_count=int(keypoint_count),
        )
    )
    manifest_labels = list(
        resolve_keypoint_labels_from_attrs(
            {
                "keypoint_labels": manifest_payload.get("keypoint_labels"),
                "pose_schema": manifest_payload.get("pose_schema"),
            },
            keypoint_count=int(keypoint_count),
        )
    )

    selected = runtime_labels or dataset_labels or manifest_labels
    if not selected:
        raise ValueError(
            f"{source_zarr}: keypoint run '{keypoint_run}' is missing keypoint label metadata "
            "(expected keypoint_labels or pose_schema nodes on the run, dataset manifest row, or manifest pose_schema)."
        )

    for source_name, labels in (
        ("dataset", dataset_labels),
        ("manifest", manifest_labels),
    ):
        if labels and labels != selected:
            raise ValueError(
                f"{source_zarr}: {source_name} keypoint_labels {labels} do not match "
                f"resolved run labels {selected} for '{keypoint_run}'."
            )
    return [str(label) for label in selected]


def _extract_identity(
    dataset_payload: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    def _clean_text(value: Any) -> Optional[str]:
        text = _as_text(value)
        return text if text else None

    dish = _clean_text(dataset_payload.get("dish_design"))
    canvas = _clean_text(dataset_payload.get("canvas_name"))
    rig = _clean_text(dataset_payload.get("rig_id"))

    provenance = dataset_payload.get("provenance")
    if isinstance(provenance, dict):
        if not dish:
            arena = provenance.get("arena")
            if isinstance(arena, dict):
                dish = _clean_text(arena.get("dish_design"))
        rig_info = provenance.get("rig_info")
        if isinstance(rig_info, dict):
            if not canvas:
                canvas = _clean_text(rig_info.get("canvas_name"))
            if not rig:
                rig = _clean_text(rig_info.get("rig_id"))
    return dish, canvas, rig


def _resolve_row_gate_selection(
    *,
    root: zarr.Group,
    dataset_payload: Dict[str, Any],
    keypoint_run: str,
    sample_count: int,
    success_arr: zarr.Array,
    row_gate_policy: str,
    source_zarr: Path,
    refined_root: Optional[zarr.Group] = None,
    reads: Optional[source_digests.KeypointSourceReads] = None,
    success_path: Optional[str] = None,
    success_store: Optional[str] = None,
    refined_store: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Which rows a legacy source exports.

    ``reads``, when given, is told the arrays that decided the rows, as read
    (``success_arr`` under ``success_path`` in ``success_store``; a refined
    run's arrays under their paths in ``refined_store``; each store is
    ``None`` for the source store or ``"annotation"``), what was looked for
    and absent, the attributes that bind and order the refined runs, and the
    refined runs listed when the newest bound one was taken (``@members``).
    """
    policy = str(row_gate_policy).strip().lower()
    if policy not in {
        "auto",
        "refined_usable",
        "raw_success",
        "raw_success_plus_box_only",
    }:
        raise ValueError(f"Unsupported row gate policy '{row_gate_policy}'.")

    raw_success_stored = np.asarray(success_arr[:])
    raw_success = np.asarray(raw_success_stored, dtype=np.bool_)
    if int(raw_success.shape[0]) != int(sample_count):
        raise ValueError(
            f"{source_zarr}: detection_success/roi row mismatch "
            f"({raw_success.shape[0]} != {sample_count})."
        )

    resolved_refined_root = refined_root if refined_root is not None else root
    refined_parent = resolved_refined_root.get(
        "refined_keypoints_runs"
    ) or resolved_refined_root.get("keypoints_refined_runs")
    refined_candidates: List[Tuple[str, str, zarr.Group]] = []
    # The raw_success policy never consults a refined run; nothing is noted for it.
    note = reads if policy != "raw_success" else None
    refined_parent_path = (
        str(getattr(refined_parent, "path", "")).strip("/")
        if refined_parent is not None
        else None
    )
    if note is not None:
        for parent_name in ("refined_keypoints_runs", "keypoints_refined_runs"):
            if parent_name == refined_parent_path:
                break
            if parent_name not in resolved_refined_root:
                note.note_absent(parent_name, store=refined_store)
    if refined_parent is not None:
        requested_refined = _as_text(
            dataset_payload.get("refined_keypoint_run")
            or dataset_payload.get("quality_registry_refined_run")
        )
        if requested_refined and note is not None and requested_refined not in refined_parent:
            note.note_absent(
                f"{refined_parent_path}/{requested_refined}", store=refined_store
            )
        if requested_refined and requested_refined in refined_parent:
            refined_group = refined_parent[requested_refined]
            source_run = _resolve_refined_source_keypoint_run(refined_group)
            if note is not None:
                note.note_attributes(
                    f"{refined_parent_path}/{requested_refined}",
                    refined_group.attrs,
                    source_digests.REFINED_BINDING_ATTRS,
                    store=refined_store,
                )
            if source_run == keypoint_run:
                ts = (
                    _as_text(
                        refined_group.attrs.get("created_utc")
                        or refined_group.attrs.get("timestamp_utc")
                    )
                    or ""
                )
                refined_candidates.append((ts, requested_refined, refined_group))

        if not refined_candidates:
            listed_runs: List[str] = []
            for run_name in refined_parent.group_keys():
                listed_runs.append(str(run_name))
                refined_group = refined_parent[run_name]
                source_run = _resolve_refined_source_keypoint_run(refined_group)
                if note is not None:
                    note.note_attributes(
                        f"{refined_parent_path}/{run_name}",
                        refined_group.attrs,
                        source_digests.REFINED_BINDING_ATTRS,
                        store=refined_store,
                    )
                if source_run != keypoint_run:
                    continue
                if note is not None:
                    # Bound runs are tried newest first, by these attributes.
                    note.note_attributes(
                        f"{refined_parent_path}/{run_name}",
                        refined_group.attrs,
                        source_digests.REFINED_ORDER_ATTRS,
                        store=refined_store,
                    )
                ts = (
                    _as_text(
                        refined_group.attrs.get("created_utc")
                        or refined_group.attrs.get("timestamp_utc")
                    )
                    or ""
                )
                refined_candidates.append((ts, str(run_name), refined_group))
            refined_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            if note is not None:
                # A refined run added later would be a candidate of a re-export.
                note.note_members(refined_parent_path, listed_runs, store=refined_store)

    selected_policy = "raw_success"
    selected_refined_run = None
    selected_mask = raw_success.copy()
    usable_true = None
    box_only_mask = np.zeros(int(sample_count), dtype=np.bool_)
    # The refined run's usable array, as read, when it decided the rows.
    usable_read: Optional[Tuple[str, np.ndarray]] = None

    if policy in {"auto", "refined_usable"}:
        for _ts, refined_run, refined_group in refined_candidates:
            usable_arr = refined_group.get("usable_keypoints")
            if usable_arr is None:
                if note is not None:
                    note.note_absent(
                        f"{refined_parent_path}/{refined_run}/usable_keypoints",
                        store=refined_store,
                    )
                continue
            usable_stored = np.asarray(usable_arr[:])
            usable_mask = np.asarray(usable_stored, dtype=np.bool_)
            if int(usable_mask.shape[0]) != int(sample_count):
                raise ValueError(
                    f"{source_zarr}: refined run '{refined_run}' usable_keypoints length mismatch "
                    f"({usable_mask.shape[0]} != {sample_count})."
                )
            selected_policy = "refined_usable"
            selected_refined_run = refined_run
            selected_mask = usable_mask
            usable_true = int(np.sum(usable_mask))
            usable_read = (
                f"{refined_parent_path}/{refined_run}/usable_keypoints",
                usable_stored,
            )
            break

        if policy == "refined_usable" and selected_policy != "refined_usable":
            raise ValueError(
                f"{source_zarr}: row_gate_policy=refined_usable requested but no compatible "
                "refined usable_keypoints mask was found for the selected keypoint run."
            )

    if policy == "raw_success_plus_box_only":
        selected_policy = "raw_success_plus_box_only"
        for _ts, refined_run, refined_group in refined_candidates:
            # Told the reason column read (set aside or used) and each
            # higher-priority column that was not there.
            reason_values = _read_reason_labels_safe(
                refined_group,
                note.view(store=refined_store) if note is not None else None,
            )
            if reason_values is None:
                continue
            if int(reason_values.shape[0]) != int(sample_count):
                raise ValueError(
                    f"{source_zarr}: refined run '{refined_run}' reason label length mismatch "
                    f"({reason_values.shape[0]} != {sample_count})."
                )
            tagged_mask = np.asarray(
                [
                    _reason_has_tag(value, BOX_ONLY_REASON_TAG)
                    for value in reason_values
                ],
                dtype=np.bool_,
            )
            tagged_mask &= ~raw_success
            box_only_mask = tagged_mask
            selected_refined_run = refined_run
            break
        selected_mask = np.logical_or(raw_success, box_only_mask)

    selected_indices = np.where(selected_mask)[0].astype(np.int64, copy=False)
    selected_box_only_mask = box_only_mask[selected_indices].astype(
        np.bool_, copy=False
    )
    if reads is not None:
        # refined_usable takes the rows from the refined run alone; the other
        # policies take them from the raw success array (plus tagged reasons).
        if selected_policy != "refined_usable" and success_path:
            reads.note_array(success_path, raw_success_stored, store=success_store)
        if usable_read is not None:
            reads.note_array(usable_read[0], usable_read[1], store=refined_store)
    stats = {
        "policy": selected_policy,
        "refined_run": selected_refined_run,
        "selected": int(selected_indices.shape[0]),
        "total": int(sample_count),
        "raw_success_true": int(np.sum(raw_success)),
        "usable_true": usable_true,
        "box_only_true": int(np.sum(box_only_mask)),
        "box_only_selected": int(np.sum(selected_box_only_mask)),
    }
    return selected_indices, selected_box_only_mask, stats


def _resolve_refined_source_keypoint_run(refined_group: zarr.Group) -> Optional[str]:
    """Resolve the raw keypoint run bound by legacy or strict-v2 metadata."""
    direct = _as_text(
        refined_group.attrs.get("source_keypoints_run")
        or refined_group.attrs.get("source_keypoint_run")
    )
    if direct:
        return direct

    source_bindings = refined_group.attrs.get("source_bindings")
    if not isinstance(source_bindings, Mapping):
        return None
    raw_snapshot = source_bindings.get("raw_keypoint_snapshot")
    if not isinstance(raw_snapshot, Mapping):
        return None
    if _as_text(raw_snapshot.get("stage")) not in {None, "keypoints"}:
        return None
    return _as_text(raw_snapshot.get("run_id"))


def _discover_materialized_pose_source(
    *,
    ordinal: int,
    dataset: Dict[str, Any],
    manifest_payload: Dict[str, Any],
    source_zarr: Path,
    manifest_skeleton: Tuple[Tuple[int, int], ...],
    manifest_skeleton_id: Optional[str],
    manifest_kpt_shape: Tuple[int, int],
    expected_input_format: str,
    transform_mode: str,
    target_roi_hw: Optional[Tuple[int, int]],
    dtype_policy: str,
    row_gate_policy: str,
) -> PoseMergeSourceSpec:
    """Adapt a self-contained pose crop to the established merged source record."""

    if row_gate_policy != "auto":
        raise ValueError("Materialized pose sources require --row-gate-policy auto")
    if expected_input_format != "gray" or dataset.get("input_format", "gray") != "gray":
        raise ValueError("Materialized pose source requires gray input format")
    if transform_mode != "strict":
        raise ValueError("Materialized pose source requires strict ROI transform")
    run_id = _as_text(dataset.get("materialized_crop_run"))
    if not run_id or "/" in run_id or run_id.startswith("."):
        raise ValueError("materialized_pose_crop source requires an exact run ID")
    run_path = f"crop_runs/{run_id}"
    if not (source_zarr / run_path / "zarr.json").is_file():
        raise ValueError(
            f"Materialized pose source run is missing: {source_zarr}/{run_path}"
        )
    run = _open_source_group_direct(source_zarr, run_path)
    inspected = inspect_materialized_pose_crop_source(run, run_id=run_id)
    reads = source_digests.KeypointSourceReads(source_zarr)
    reads.note_attributes(run_path, run.attrs, source_digests.MATERIALIZED_RUN_ATTRS)
    expected_content = dataset.get("materialized_content")
    actual_content = {
        "schema_id": inspected.schema_id,
        "schema_version": inspected.schema_version,
        "pixel_sha256": inspected.pixel_sha256,
        "keypoints_roi_sha256": inspected.keypoints_roi_sha256,
        "keypoint_visibility_sha256": inspected.keypoint_visibility_sha256,
        "source_row_lineage_sha256": inspected.source_row_lineage_sha256,
    }
    if not isinstance(expected_content, Mapping) or any(
        expected_content.get(key) != value for key, value in actual_content.items()
    ):
        raise ValueError(
            "Materialized pose source content differs from pinned manifest"
        )
    if target_roi_hw is not None and tuple(target_roi_hw) != inspected.roi_shape:
        raise ValueError("Materialized pose ROI shape disagrees with target")

    dataset_id = _as_text(dataset.get("dataset_id")) or _as_text(
        dataset.get("session_uuid")
    )
    if not dataset_id:
        raise ValueError(f"Materialized pose source {source_zarr} lacks dataset_id")
    recording_id, leakage_group_id, leakage_group_source = _manifest_leakage_group(
        dataset, dataset_id=dataset_id
    )
    bindings = inspected.source_bindings
    source_crop_run = str(bindings["source_crop_run"])
    source_keypoint_run = str(
        bindings.get("source_keypoint_run") or bindings.get("refined_keypoint_run")
    )
    source_keypoint_group = str(
        bindings.get("source_keypoint_group") or "refined_keypoints_runs"
    )
    bound_groups = []
    for bound_path in (
        f"crop_runs/{source_crop_run}",
        f"{source_keypoint_group}/{source_keypoint_run}",
    ):
        if not (source_zarr / bound_path / "zarr.json").is_file():
            raise ValueError(
                f"Materialized pose source binding is missing: {bound_path}"
            )
        bound_groups.append(_open_source_group_direct(source_zarr, bound_path))
    bound_crop, bound_keypoints = bound_groups
    for row_name, bound_group, array_name in (
        ("source_crop_row_ids", bound_crop, "roi_images"),
        ("source_keypoint_row_ids", bound_keypoints, "keypoints_roi"),
    ):
        values = np.asarray(run[row_name][:], dtype=np.int64)
        if array_name not in bound_group or (
            values.size
            and (
                int(values.min()) < 0
                or int(values.max()) >= int(bound_group[array_name].shape[0])
            )
        ):
            raise ValueError(f"Materialized pose {row_name} escapes its bound run")
    if inspected.schema_version == 3:
        detection_id = str(bindings["source_detection_run"])
        detection_path = f"refined_detect_runs/{detection_id}"
        if not (source_zarr / detection_path / "zarr.json").is_file():
            raise ValueError("Materialized pose legacy detection binding is missing")
    source_type_resolved = _as_text(dataset.get("source_type_resolved"))
    if source_type_resolved != "materialized_pose_crop":
        raise ValueError(
            f"Materialized pose source requires source_type_resolved='materialized_pose_crop': {source_type_resolved!r}"
        )
    bound_type = _as_text(bound_crop.attrs.get("detection_source_type"))
    reads.note_attributes(
        f"crop_runs/{source_crop_run}", bound_crop.attrs, ("detection_source_type",)
    )

    roi = run["roi_images"]
    keypoints = run["keypoints_roi"]
    source_rows = np.asarray(run["source_training_row_indices"][:], dtype=np.int64)
    acquisition_frames = np.asarray(run["source_frame_indices"][:], dtype=np.int64)
    if np.any(source_rows < 0) or np.any(acquisition_frames < 0):
        raise ValueError("Materialized pose source has negative frame identity")
    original_map_path = "raw_video/original_frame_indices"
    if _source_array_metadata_exists(source_zarr, original_map_path):
        original_map = np.asarray(
            _open_source_array_direct(source_zarr, original_map_path)[:],
            dtype=np.int64,
        )
        if source_rows.size and int(source_rows.max()) >= len(original_map):
            raise ValueError("Materialized pose source row exceeds original frame map")
        if not np.array_equal(original_map[source_rows], acquisition_frames):
            raise ValueError("Materialized pose acquisition frame mapping disagrees")
    else:
        reads.note_absent(original_map_path)
        original_map_path = ""
        if not np.array_equal(source_rows, acquisition_frames):
            raise ValueError(
                "Materialized pose frame identity needs an original frame map"
            )
    image_shape = tuple(int(v) for v in bindings.get("source_images_shape", ()))
    if (
        len(image_shape) != 3
        or source_rows.size
        and int(source_rows.max()) >= image_shape[0]
    ):
        raise ValueError(
            "Materialized pose source image shape or row identity is invalid"
        )
    image_path = str(bindings.get("source_images_path") or "")
    if not image_path or not _source_array_metadata_exists(source_zarr, image_path):
        raise ValueError("Materialized pose source image binding is missing")
    if tuple(_open_source_array_direct(source_zarr, image_path).shape) != image_shape:
        raise ValueError("Materialized pose source image binding changed shape")

    run_dtype = np.dtype(keypoints.dtype)
    if dtype_policy == "float32_checked":
        output_dtype = np.dtype(np.float32)
        dtype_transform = (
            "identity_float32"
            if run_dtype == output_dtype
            else "float64_to_float32_checked"
        )
    else:
        output_dtype = run_dtype
        dtype_transform = "identity_strict"
    skeleton_id = inspected.skeleton_id
    kpt_shape = (inspected.keypoint_count, 3)
    if skeleton_id != manifest_skeleton_id or kpt_shape != manifest_kpt_shape:
        raise ValueError(
            "Materialized pose source skeleton identity disagrees with manifest"
        )
    labels = list(inspected.keypoint_labels)
    if manifest_payload.get("keypoint_labels") not in (None, labels):
        raise ValueError("Materialized pose labels disagree with manifest")
    manifest_labels = manifest_payload.get("pose_schema", {}).get("keypoint_labels")
    if manifest_labels is not None and list(manifest_labels) != labels:
        raise ValueError("Materialized pose labels disagree with manifest pose schema")
    dataset_labels = dataset.get("keypoint_labels")
    if dataset_labels is not None and list(dataset_labels) != labels:
        raise ValueError("Materialized pose labels disagree with dataset manifest row")
    runtime_edges = resolve_ordered_skeleton_edges_from_attrs(
        dict(run.attrs),
        n_keypoints=inspected.keypoint_count,
        allow_package_schema=True,
    )
    if runtime_edges.source == "none" or runtime_edges.edge_pairs != manifest_skeleton:
        raise ValueError(
            "Materialized pose source skeleton edges disagree with manifest"
        )
    skeleton = [list(edge) for edge in runtime_edges.edge_pairs]
    signature = _format_skeleton_signature(skeleton_id=skeleton_id, kpt_shape=kpt_shape)
    roi_contract_name = "materialized_pose_gray_uint8_exact_v1"
    required_contract = _resolve_required_roi_pixel_contract_name(
        manifest_payload=manifest_payload, dataset_payload=dataset
    )
    if required_contract and required_contract != roi_contract_name:
        raise ValueError("Materialized pose ROI pixel contract mismatch")
    dish_design, canvas_name, rig_id = _extract_identity(dataset)
    return PoseMergeSourceSpec(
        ordinal=ordinal,
        dataset_name=str(dataset.get("name") or source_zarr.stem),
        dataset_id=dataset_id,
        source_zarr=source_zarr,
        annotation_zarr=source_zarr,
        source_crop_run=run_id,
        keypoint_run=run_id,
        source_type_resolved=source_type_resolved,
        source_sample_count=inspected.row_count,
        sample_count=inspected.row_count,
        selected_indices=np.arange(inspected.row_count, dtype=np.int64),
        recording_id=recording_id,
        leakage_group_id=leakage_group_id,
        leakage_group_source=leakage_group_source,
        row_gate_policy="materialized_all_visible",
        row_gate_refined_run=None,
        row_gate_selected=inspected.row_count,
        row_gate_total=inspected.row_count,
        row_gate_raw_success_true=inspected.row_count,
        row_gate_usable_true=inspected.row_count,
        roi_path=f"{run_path}/roi_images",
        bbox_path=f"{run_path}/bbox_img_xyxy",
        keypoints_path=f"{run_path}/keypoints_roi",
        success_path="",
        frame_indices_path=f"{run_path}/source_training_row_indices",
        source_acquisition_frame_index_path=f"{run_path}/source_frame_indices",
        source_original_frame_map_path=original_map_path or None,
        frame_mapping_method="direct_source_acquisition_frame_index",
        detection_source_path=None,
        roi_shape=inspected.roi_shape,
        roi_dtype=np.dtype(roi.dtype),
        roi_chunks=tuple(int(v) for v in roi.chunks),
        roi_output_shape=inspected.roi_shape,
        roi_transform_mode="strict",
        roi_pad_before=(0, 0),
        roi_pad_after=(0, 0),
        roi_pixel_contract={
            "name": roi_contract_name,
            "channels": "gray",
            "dtype": "uint8",
        },
        roi_pixel_contract_name=roi_contract_name,
        keypoint_shape=(inspected.keypoint_count, 2),
        keypoint_dtype=run_dtype,
        keypoint_output_dtype=output_dtype,
        keypoint_dtype_transform=dtype_transform,
        keypoint_labels=labels,
        skeleton=skeleton,
        skeleton_id=skeleton_id,
        kpt_shape=kpt_shape,
        skeleton_signature=signature,
        dish_design=dish_design,
        canvas_name=canvas_name,
        rig_id=rig_id,
        source_kind="materialized_pose_crop",
        materialized_source_binding={
            "schema_id": inspected.schema_id,
            "schema_version": inspected.schema_version,
            "run_id": run_id,
            "source_bindings": bindings,
            "bound_crop_detection_source_type": bound_type,
            "annotation_source_type": source_type_resolved,
            "pixel_sha256": inspected.pixel_sha256,
            "keypoints_roi_sha256": inspected.keypoints_roi_sha256,
            "keypoint_visibility_sha256": inspected.keypoint_visibility_sha256,
            "source_row_lineage_sha256": inspected.source_row_lineage_sha256,
        },
        materialized_lineage_paths={
            "keypoint_row": "source_keypoint_row_ids",
            "crop_row": "source_crop_row_ids",
            "training_frame": "source_training_row_indices",
            "acquisition_frame": "source_frame_indices",
            "roi_origin": "roi_coordinates_full",
            "full_sensor_detector_box": "bbox_img_xyxy",
        },
        materialized_origin_coordinate_system="full_sensor_xy",
        materialized_bbox_format="full_sensor_xyxy",
        source_reads=reads,
    )


def _discover_recovered_pose_crop_source(
    *,
    ordinal: int,
    dataset: Dict[str, Any],
    manifest_payload: Dict[str, Any],
    source_zarr: Path,
    manifest_skeleton: Tuple[Tuple[int, int], ...],
    manifest_skeleton_id: Optional[str],
    manifest_kpt_shape: Tuple[int, int],
    expected_input_format: str,
    transform_mode: str,
    target_roi_hw: Optional[Tuple[int, int]],
    dtype_policy: str,
    row_gate_policy: str,
) -> PoseMergeSourceSpec:
    """Adapt an ROI-local recovered crop without inventing sensor geometry."""

    if row_gate_policy != "auto":
        raise ValueError("Recovered pose crop sources require --row-gate-policy auto")
    if expected_input_format != "gray" or dataset.get("input_format", "gray") != "gray":
        raise ValueError("Recovered pose crop source requires gray input format")
    if transform_mode != "strict":
        raise ValueError("Recovered pose crop source requires strict ROI transform")
    run_id = _as_text(dataset.get("materialized_crop_run"))
    if not run_id or "/" in run_id or run_id.startswith("."):
        raise ValueError("recovered_pose_crop source requires an exact run ID")
    run_path = f"crop_runs/{run_id}"
    if not (source_zarr / run_path / "zarr.json").is_file():
        raise ValueError(
            f"Recovered pose crop source run is missing: {source_zarr}/{run_path}"
        )
    run = _open_source_group_direct(source_zarr, run_path)
    inspected = inspect_recovered_pose_crop_source(run, run_id=run_id)
    reads = source_digests.KeypointSourceReads(source_zarr)
    reads.note_attributes(run_path, run.attrs, source_digests.RECOVERED_RUN_ATTRS)
    expected_content = dataset.get("materialized_content")
    actual_content = {
        "schema_id": inspected.schema_id,
        "schema_version": inspected.schema_version,
        "pixel_sha256": inspected.pixel_sha256,
        "keypoints_roi_sha256": inspected.keypoints_roi_sha256,
        "keypoint_visibility_sha256": inspected.keypoint_visibility_sha256,
        "source_row_lineage_sha256": inspected.source_row_lineage_sha256,
        "array_digest_index_sha256": inspected.array_digest_index_sha256,
        "contract_sha256": inspected.contract_sha256,
    }
    if not isinstance(expected_content, Mapping) or any(
        expected_content.get(key) != value for key, value in actual_content.items()
    ):
        raise ValueError("Recovered pose crop content differs from pinned manifest")
    if target_roi_hw is not None and tuple(target_roi_hw) != inspected.roi_shape:
        raise ValueError("Recovered pose crop ROI shape disagrees with target")

    dataset_id = _as_text(dataset.get("dataset_id")) or _as_text(
        dataset.get("session_uuid")
    )
    if not dataset_id:
        raise ValueError(f"Recovered pose crop source {source_zarr} lacks dataset_id")
    recording_id, leakage_group_id, leakage_group_source = _manifest_leakage_group(
        dataset, dataset_id=dataset_id
    )
    source_type_resolved = _as_text(dataset.get("source_type_resolved"))
    if source_type_resolved != "recovered_pose_crop":
        raise ValueError(
            "Recovered pose crop source requires "
            "source_type_resolved='recovered_pose_crop'"
        )

    roi = run["roi_images"]
    keypoints = run["keypoints_roi"]
    # The rows exported are the fully visible ones: this read decides them.
    visibility = np.asarray(
        reads.take(
            f"{run_path}/keypoint_visibility", run["keypoint_visibility"][:]
        ),
        dtype=np.uint8,
    )
    selected_indices = np.flatnonzero(np.all(visibility == 2, axis=1)).astype(
        np.int64
    )
    if selected_indices.size == 0:
        raise ValueError("Recovered pose crop source has no fully visible rows")
    run_dtype = np.dtype(keypoints.dtype)
    if dtype_policy == "float32_checked":
        output_dtype = np.dtype(np.float32)
        dtype_transform = (
            "identity_float32"
            if run_dtype == output_dtype
            else "float64_to_float32_checked"
        )
    else:
        output_dtype = run_dtype
        dtype_transform = "identity_strict"

    skeleton_id = inspected.skeleton_id
    kpt_shape = (inspected.keypoint_count, 3)
    if skeleton_id != manifest_skeleton_id or kpt_shape != manifest_kpt_shape:
        raise ValueError(
            "Recovered pose crop skeleton identity disagrees with manifest"
        )
    labels = list(inspected.keypoint_labels)
    if manifest_payload.get("keypoint_labels") not in (None, labels):
        raise ValueError("Recovered pose crop labels disagree with manifest")
    manifest_labels = manifest_payload.get("pose_schema", {}).get("keypoint_labels")
    if manifest_labels is not None and list(manifest_labels) != labels:
        raise ValueError("Recovered pose labels disagree with manifest pose schema")
    dataset_labels = dataset.get("keypoint_labels")
    if dataset_labels is not None and list(dataset_labels) != labels:
        raise ValueError("Recovered pose labels disagree with dataset manifest row")
    runtime_edges = resolve_ordered_skeleton_edges_from_attrs(
        dict(run.attrs),
        n_keypoints=inspected.keypoint_count,
        allow_package_schema=True,
    )
    if runtime_edges.source == "none" or runtime_edges.edge_pairs != manifest_skeleton:
        raise ValueError(
            "Recovered pose crop skeleton edges disagree with manifest"
        )
    skeleton = [list(edge) for edge in runtime_edges.edge_pairs]
    signature = _format_skeleton_signature(skeleton_id=skeleton_id, kpt_shape=kpt_shape)
    roi_contract_name = "materialized_pose_gray_uint8_exact_v1"
    required_contract = _resolve_required_roi_pixel_contract_name(
        manifest_payload=manifest_payload, dataset_payload=dataset
    )
    if required_contract and required_contract != roi_contract_name:
        raise ValueError("Recovered pose crop ROI pixel contract mismatch")
    dish_design, canvas_name, rig_id = _extract_identity(dataset)
    excluded_count = int(inspected.row_count - selected_indices.size)
    lineage_paths = {
        "keypoint_row": "source_pose_local_row",
        "crop_row": "source_detect_local_row",
        "training_frame": "source_pose_local_row",
        "acquisition_frame": "source_frame_idx",
        "roi_origin": "roi_origin_xy_in_pose_512",
        "normalized_detector_box": "source_bbox_norm_coords",
        "pose_merged_row": "source_pose_merged_row",
        "detect_merged_row": "source_detect_merged_row",
    }
    return PoseMergeSourceSpec(
        ordinal=ordinal,
        dataset_name=str(dataset.get("name") or source_zarr.stem),
        dataset_id=dataset_id,
        source_zarr=source_zarr,
        annotation_zarr=source_zarr,
        source_crop_run=run_id,
        keypoint_run=run_id,
        source_type_resolved=source_type_resolved,
        source_sample_count=inspected.row_count,
        sample_count=int(selected_indices.size),
        selected_indices=selected_indices,
        recording_id=recording_id,
        leakage_group_id=leakage_group_id,
        leakage_group_source=leakage_group_source,
        row_gate_policy="recovered_materialized_all_visible",
        row_gate_refined_run=None,
        row_gate_selected=int(selected_indices.size),
        row_gate_total=inspected.row_count,
        row_gate_raw_success_true=inspected.row_count,
        row_gate_usable_true=int(selected_indices.size),
        roi_path=f"{run_path}/roi_images",
        bbox_path=f"{run_path}/source_bbox_norm_coords",
        keypoints_path=f"{run_path}/keypoints_roi",
        success_path="",
        frame_indices_path=f"{run_path}/source_pose_local_row",
        source_acquisition_frame_index_path=f"{run_path}/source_frame_idx",
        source_original_frame_map_path=None,
        frame_mapping_method="recovered_source_frame_index",
        detection_source_path=None,
        roi_shape=inspected.roi_shape,
        roi_dtype=np.dtype(roi.dtype),
        roi_chunks=tuple(int(value) for value in roi.chunks),
        roi_output_shape=inspected.roi_shape,
        roi_transform_mode="strict",
        roi_pad_before=(0, 0),
        roi_pad_after=(0, 0),
        roi_pixel_contract={
            "name": roi_contract_name,
            "channels": "gray",
            "dtype": "uint8",
        },
        roi_pixel_contract_name=roi_contract_name,
        keypoint_shape=(inspected.keypoint_count, 2),
        keypoint_dtype=run_dtype,
        keypoint_output_dtype=output_dtype,
        keypoint_dtype_transform=dtype_transform,
        keypoint_labels=labels,
        skeleton=skeleton,
        skeleton_id=skeleton_id,
        kpt_shape=kpt_shape,
        skeleton_signature=signature,
        dish_design=dish_design,
        canvas_name=canvas_name,
        rig_id=rig_id,
        source_kind="recovered_pose_crop",
        materialized_source_binding={
            **actual_content,
            "run_id": run_id,
            "source_bindings": inspected.source_bindings,
            "annotation_source_type": source_type_resolved,
            "source_coordinate_system": inspected.source_coordinate_system,
            "sensor_pixel_origin_available": False,
            "row_gate_policy": "all_keypoints_visibility_2",
            "source_row_count": inspected.row_count,
            "selected_row_count": int(selected_indices.size),
            "excluded_partial_visibility_row_count": excluded_count,
            "lineage_paths": lineage_paths,
        },
        materialized_lineage_paths=lineage_paths,
        materialized_origin_coordinate_system=inspected.source_coordinate_system,
        materialized_bbox_format="normalized_xywh_unknown_source_canvas",
        source_reads=reads,
    )


def _discover_merge_sources(
    manifest_payload: Dict[str, Any],
    *,
    expected_input_format: str,
    row_gate_policy: str,
    roi_transform_mode: str = "strict",
    target_roi_hw: Optional[Tuple[int, int]] = None,
    keypoint_dtype_policy: str = "strict",
) -> Tuple[List[PoseMergeSourceSpec], Dict[str, Any]]:
    datasets = manifest_payload.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Manifest has no datasets.")

    transform_mode = str(roi_transform_mode).strip().lower()
    if transform_mode not in {"strict", "pad_to_shape"}:
        raise ValueError(
            f"Unsupported ROI transform mode {roi_transform_mode!r}; expected strict or pad_to_shape."
        )
    if target_roi_hw is not None:
        target_roi_hw = tuple(int(value) for value in target_roi_hw)
        if len(target_roi_hw) != 2 or min(target_roi_hw) <= 0:
            raise ValueError(
                f"target_roi_hw must be two positive dimensions, got {target_roi_hw!r}."
            )
    if transform_mode == "pad_to_shape" and target_roi_hw is None:
        raise ValueError("pad_to_shape requires an explicit target_roi_hw.")
    dtype_policy = str(keypoint_dtype_policy).strip().lower()
    if dtype_policy not in {"strict", "float32_checked"}:
        raise ValueError(
            f"Unsupported keypoint dtype policy {keypoint_dtype_policy!r}; "
            "expected strict or float32_checked."
        )

    specs: List[PoseMergeSourceSpec] = []
    roi_shape: Optional[Tuple[int, ...]] = None
    roi_dtype: Optional[np.dtype] = None
    roi_chunks: Optional[Tuple[int, ...]] = None
    keypoint_shape: Optional[Tuple[int, ...]] = None
    keypoint_dtype: Optional[np.dtype] = None
    keypoint_labels: Optional[List[str]] = None
    keypoint_label_members: Dict[Tuple[str, ...], List[str]] = {}
    manifest_pose_schema = _as_mapping(manifest_payload.get("pose_schema"))
    manifest_skeleton_id = _as_text(manifest_payload.get("skeleton_id")) or (
        _as_text(manifest_pose_schema.get("skeleton_id"))
        if manifest_pose_schema is not None
        else None
    )
    manifest_kpt_shape = _normalize_kpt_shape(manifest_payload.get("kpt_shape")) or (
        _normalize_kpt_shape(manifest_pose_schema.get("kpt_shape"))
        if manifest_pose_schema is not None
        else None
    )
    if manifest_pose_schema is None or "skeleton" not in manifest_pose_schema:
        raise ValueError(
            "Keypoint training manifest pose_schema must persist the exact ordered skeleton edge list."
        )
    if manifest_kpt_shape is None:
        raise ValueError(
            "Keypoint training manifest pose_schema.kpt_shape is missing or invalid."
        )
    manifest_skeleton = normalize_ordered_skeleton_edges(
        manifest_pose_schema.get("skeleton"),
        n_keypoints=int(manifest_kpt_shape[0]),
        field="manifest pose_schema.skeleton",
    )
    selected_skeleton_identity: Optional[Tuple[Optional[str], Tuple[int, int]]] = None
    selected_skeleton_signature: Optional[str] = None
    skeleton_signature_members: Dict[str, List[str]] = {}

    for ordinal, dataset in enumerate(datasets):
        if not isinstance(dataset, dict):
            raise ValueError(f"datasets[{ordinal}] is not an object.")

        zarr_path_raw = dataset.get("zarr_path")
        if not zarr_path_raw:
            raise ValueError(f"datasets[{ordinal}] is missing zarr_path.")
        source_zarr = Path(str(zarr_path_raw))
        source_kind = str(dataset.get("source_kind") or "legacy_crop_keypoints")
        if source_kind == "materialized_pose_crop":
            assert manifest_kpt_shape is not None
            specs.append(
                _discover_materialized_pose_source(
                    ordinal=ordinal,
                    dataset=dataset,
                    manifest_payload=manifest_payload,
                    source_zarr=source_zarr,
                    manifest_skeleton=manifest_skeleton,
                    manifest_skeleton_id=manifest_skeleton_id,
                    manifest_kpt_shape=manifest_kpt_shape,
                    expected_input_format=expected_input_format,
                    transform_mode=transform_mode,
                    target_roi_hw=target_roi_hw,
                    dtype_policy=dtype_policy,
                    row_gate_policy=row_gate_policy,
                )
            )
            continue
        if source_kind == "recovered_pose_crop":
            assert manifest_kpt_shape is not None
            specs.append(
                _discover_recovered_pose_crop_source(
                    ordinal=ordinal,
                    dataset=dataset,
                    manifest_payload=manifest_payload,
                    source_zarr=source_zarr,
                    manifest_skeleton=manifest_skeleton,
                    manifest_skeleton_id=manifest_skeleton_id,
                    manifest_kpt_shape=manifest_kpt_shape,
                    expected_input_format=expected_input_format,
                    transform_mode=transform_mode,
                    target_roi_hw=target_roi_hw,
                    dtype_policy=dtype_policy,
                    row_gate_policy=row_gate_policy,
                )
            )
            continue
        if source_kind != "legacy_crop_keypoints":
            raise ValueError(f"Unsupported merged pose source_kind: {source_kind!r}")
        root = zarr.open_group(str(source_zarr), mode="r", use_consolidated=False)
        annotation_zarr_raw = dataset.get("annotation_zarr_path")
        annotation_zarr = (
            Path(str(annotation_zarr_raw)) if annotation_zarr_raw else source_zarr
        )
        annotation_root = (
            root
            if annotation_zarr == source_zarr
            else zarr.open_group(str(annotation_zarr), mode="r", use_consolidated=False)
        )

        reads = source_digests.KeypointSourceReads(source_zarr)
        # None when the labels are in the source store, else "annotation".
        annotation_store = reads.store_of(annotation_zarr)
        kp_parent = root.get("keypoints_runs")
        refined_parent_name: Optional[str] = None
        if "refined_keypoints_runs" in annotation_root:
            refined_parent_name = "refined_keypoints_runs"
        elif "keypoints_refined_runs" in annotation_root:
            refined_parent_name = "keypoints_refined_runs"

        keypoint_run = _as_text(
            dataset.get("keypoint_run_resolved") or dataset.get("keypoint_run")
        )
        if not keypoint_run:
            latest = (
                _as_text(kp_parent.attrs.get("latest"))
                if kp_parent is not None
                else None
            )
            if kp_parent is not None:
                # The manifest names no keypoint run: the parent's ``latest`` picks it.
                reads.note_attribute(
                    "keypoints_runs", "latest", "latest" in kp_parent.attrs, latest
                )
            if latest:
                keypoint_run = latest
        if not keypoint_run:
            raise ValueError(f"{source_zarr}: unable to resolve keypoint run.")
        kp_group = (
            _open_source_group_direct(source_zarr, f"keypoints_runs/{keypoint_run}")
            if kp_parent is not None and keypoint_run in kp_parent
            else None
        )

        annotation_group: Optional[zarr.Group] = kp_group
        annotation_run = keypoint_run
        annotation_parent_name = "keypoints_runs" if kp_group is not None else None
        # The store ``annotation_group`` was opened from.
        annotation_group_store = None if kp_group is not None else annotation_store
        keypoints_path: Optional[str] = None
        success_path: Optional[str] = None
        if kp_group is not None:
            keypoints_path = f"keypoints_runs/{keypoint_run}/keypoints_roi"
            if "detection_success" in kp_group:
                success_path = f"keypoints_runs/{keypoint_run}/detection_success"
            elif "pose_success" in kp_group:
                reads.note_absent(f"keypoints_runs/{keypoint_run}/detection_success")
                success_path = f"keypoints_runs/{keypoint_run}/pose_success"
            else:
                # Retain the legacy path in the eventual fail-closed error.
                success_path = f"keypoints_runs/{keypoint_run}/detection_success"
        else:
            # The manifest-named annotation is used only while this run is absent.
            reads.note_absent(f"keypoints_runs/{keypoint_run}")
            keypoints_path = _as_text(dataset.get("keypoints_array_path"))
            success_path = _as_text(dataset.get("detection_success_path"))
            annotation_parent_name = _as_text(dataset.get("annotation_source_parent"))
            annotation_run = (
                _as_text(dataset.get("annotation_source_run"))
                or _as_text(dataset.get("refined_keypoint_run"))
                or annotation_run
            )
            if (
                not keypoints_path
                or not success_path
                or not annotation_parent_name
                or not annotation_run
            ):
                raise ValueError(
                    f"{source_zarr}: keypoint run '{keypoint_run}' not found in keypoints_runs and "
                    "manifest does not provide refined annotation paths."
                )
            group_path = f"{annotation_parent_name}/{annotation_run}"
            if group_path not in annotation_root:
                raise ValueError(
                    f"{annotation_zarr}: annotation group '{group_path}' not found."
                )
            annotation_group = annotation_root[group_path]
        # A mask-derived tail version is refused when its masks were since
        # corrected; every other run is not applicable and passes unchanged.
        mask_derivation = require_current_mask_derivation(
            root if kp_group is not None else annotation_root,
            annotation_group,
            run_name=annotation_run,
        )
        # The check ran on this run (the one resolved before the row gate); the
        # record keeps the attributes of it that the check resolved on.
        reads.note_mask_derivation(
            f"{annotation_parent_name}/{annotation_run}",
            annotation_group.attrs,
            mask_derivation.status,
            store=annotation_group_store,
        )
        dataset_id = (
            _as_text(dataset.get("dataset_id"))
            or _as_text(dataset.get("session_uuid"))
            or f"{_clean_slug(str(dataset.get('name') or source_zarr.stem), 'dataset')}_{ordinal}"
        )

        source_crop_run = _as_text(dataset.get("source_crop_run"))
        if not source_crop_run and kp_group is not None:
            source_crop_run = _as_text(kp_group.attrs.get("source_crop_run"))
            reads.note_attributes(
                f"keypoints_runs/{keypoint_run}", kp_group.attrs, ("source_crop_run",)
            )
        if not source_crop_run and annotation_group is not None:
            source_crop_run = _as_text(annotation_group.attrs.get("source_crop_run"))
            reads.note_attributes(
                f"{annotation_parent_name}/{annotation_run}",
                annotation_group.attrs,
                ("source_crop_run",),
                store=annotation_group_store,
            )
        if not source_crop_run:
            raise ValueError(
                f"{source_zarr}: keypoint run '{keypoint_run}' missing source_crop_run; "
                "refusing ambiguous crop fallback."
            )

        crop_parent = root.get("crop_runs")
        if crop_parent is None or source_crop_run not in crop_parent:
            raise ValueError(
                f"{source_zarr}: crop run '{source_crop_run}' not found in crop_runs."
            )
        crop_group = _open_source_group_direct(
            source_zarr, f"crop_runs/{source_crop_run}"
        )
        roi_pixel_contract, roi_pixel_contract_name = _resolve_roi_pixel_contract(
            crop_group, run_id=source_crop_run
        )
        reads.note_attributes(
            f"crop_runs/{source_crop_run}",
            crop_group.attrs,
            source_digests.CROP_PIXEL_CONTRACT_ATTRS,
            part=source_digests.IMAGES,
        )
        required_roi_pixel_contract_name = _resolve_required_roi_pixel_contract_name(
            manifest_payload=manifest_payload,
            dataset_payload=dataset,
        )
        if (
            required_roi_pixel_contract_name
            and roi_pixel_contract_name != required_roi_pixel_contract_name
        ):
            raise ValueError(
                f"{source_zarr}: crop run '{source_crop_run}' ROI pixel contract mismatch "
                f"({roi_pixel_contract_name!r} != {required_roi_pixel_contract_name!r})."
            )

        if "roi_images" not in crop_group:
            raise ValueError(
                f"{source_zarr}: crop run '{source_crop_run}' missing roi_images."
            )
        if "bbox_norm_coords" not in crop_group:
            raise ValueError(
                f"{source_zarr}: crop run '{source_crop_run}' missing bbox_norm_coords."
            )
        if not _source_array_metadata_exists(source_zarr, keypoints_path):
            raise ValueError(
                f"{source_zarr}: keypoints array '{keypoints_path}' not found."
            )
        if not _source_array_metadata_exists(source_zarr, success_path):
            raise ValueError(
                f"{source_zarr}: success array '{success_path}' not found."
            )

        roi_arr = crop_group["roi_images"]
        bbox_arr = crop_group["bbox_norm_coords"]
        keypoints_arr = annotation_group[keypoints_path.rsplit("/", 1)[-1]]
        success_arr = annotation_group[success_path.rsplit("/", 1)[-1]]

        source_sample_count = int(roi_arr.shape[0])
        if (
            int(bbox_arr.shape[0]) != source_sample_count
            and "source_detect_row_index" not in crop_group
        ):
            raise ValueError(
                f"{source_zarr}: bbox/roi row mismatch ({bbox_arr.shape[0]} != {source_sample_count}) "
                "and crop run has no source_detect_row_index for row-map gather."
            )
        if int(keypoints_arr.shape[0]) != source_sample_count:
            raise ValueError(
                f"{source_zarr}: keypoints/roi row mismatch "
                f"({keypoints_arr.shape[0]} != {source_sample_count})."
            )
        if int(success_arr.shape[0]) != source_sample_count:
            raise ValueError(
                f"{source_zarr}: detection_success/roi row mismatch "
                f"({success_arr.shape[0]} != {source_sample_count})."
            )

        if len(keypoints_arr.shape) != 3 or int(keypoints_arr.shape[2]) != 2:
            raise ValueError(
                f"{source_zarr}: keypoints_roi must have shape (N, K, 2), got {tuple(keypoints_arr.shape)}."
            )

        dataset_input_format = (
            str(dataset.get("input_format") or expected_input_format).strip().lower()
        )
        if dataset_input_format != expected_input_format:
            raise ValueError(
                f"{source_zarr}: input_format mismatch ({dataset_input_format} != {expected_input_format})."
            )

        dataset_roi_shape = tuple(int(v) for v in roi_arr.shape[1:])
        dataset_roi_dtype = np.dtype(roi_arr.dtype)
        dataset_roi_chunks = (
            tuple(int(v) for v in roi_arr.chunks) if roi_arr.chunks else None
        )
        dataset_keypoint_shape = tuple(int(v) for v in keypoints_arr.shape[1:])
        dataset_keypoint_dtype = np.dtype(keypoints_arr.dtype)
        selected_indices, selected_box_only_mask, gate_stats = (
            _resolve_row_gate_selection(
                root=root,
                dataset_payload=dataset,
                keypoint_run=keypoint_run,
                sample_count=source_sample_count,
                success_arr=success_arr,
                row_gate_policy=row_gate_policy,
                source_zarr=source_zarr,
                refined_root=annotation_root,
                reads=reads,
                success_path=success_path,
                success_store=annotation_group_store,
                refined_store=annotation_store,
            )
        )
        # Rows whose crop pixels have no named format stay out of the export
        # (maintainer decision 2026-12-24), whatever label the row gate found
        # on them. Only a crop run of the acquisition-hybrid provider names
        # its rows one by one; for any other the one attribute that says so,
        # already noted with the pixel contract above, is all that is read.
        rows_left_out: Optional[Dict[str, Any]] = None
        crop_run_path = f"crop_runs/{source_crop_run}"
        if crop_run_can_be_named_by_row(
            crop_group, reads=reads.view(prefix=crop_run_path, parts=(source_digests.IMAGES,))
        ):
            # What the rule reads decides which label rows and which image
            # rows are exported: it is noted in both parts.
            excluded = crop_run_rows_excluded_for_unnamed_pixels(
                crop_group,
                run_id=source_crop_run,
                reads=reads.view(
                    prefix=crop_run_path, parts=(source_digests.LABELS, source_digests.IMAGES)
                ),
            )
            if int(excluded["excluded_row_count"]):
                excluded_rows = np.asarray(excluded["excluded_rows"], dtype=np.bool_)
                if excluded_rows.shape != (source_sample_count,):
                    raise ValueError(
                        f"{source_zarr}: crop run '{source_crop_run}' names "
                        f"{excluded_rows.shape[0]} rows by their pixels, not {source_sample_count}."
                    )
                kept = ~excluded_rows[selected_indices]
                rows_left_out = rows_left_out_record(
                    source_index=ordinal,
                    source_crop_run=source_crop_run,
                    rule=str(excluded["rule"]),
                    excluded_rows=excluded_rows,
                    excluded_row_reasons=excluded["excluded_row_reasons"],
                    # Of the excluded rows, the ones the row gate had selected.
                    left_out_rows=selected_indices[~kept],
                )
                selected_indices = selected_indices[kept]
                selected_box_only_mask = selected_box_only_mask[kept]
                # The counts recorded as selected are the rows exported; the
                # record above says how many more the row gate had selected.
                gate_stats["selected"] = int(selected_indices.shape[0])
                gate_stats["box_only_selected"] = int(np.sum(selected_box_only_mask))

        if len(dataset_roi_shape) not in {2, 3}:
            raise ValueError(
                f"{source_zarr}: ROI samples must be rank 2 or 3, got {dataset_roi_shape}."
            )
        if transform_mode == "pad_to_shape":
            assert target_roi_hw is not None
            source_h, source_w = dataset_roi_shape[:2]
            target_h, target_w = target_roi_hw
            if source_h > target_h or source_w > target_w:
                raise ValueError(
                    f"{source_zarr}: ROI shape {dataset_roi_shape} exceeds padding target "
                    f"{target_roi_hw}; resizing is not permitted."
                )
            output_roi_shape = (target_h, target_w, *dataset_roi_shape[2:])
            height_delta = target_h - source_h
            width_delta = target_w - source_w
            pad_before = (height_delta // 2, width_delta // 2)
            pad_after = (height_delta - pad_before[0], width_delta - pad_before[1])
        else:
            output_roi_shape = dataset_roi_shape
            pad_before = (0, 0)
            pad_after = (0, 0)
            if target_roi_hw is not None and dataset_roi_shape[:2] != target_roi_hw:
                raise ValueError(
                    f"{source_zarr}: strict ROI shape {dataset_roi_shape[:2]} does not match "
                    f"target {target_roi_hw}."
                )

        if roi_shape is None:
            roi_shape = output_roi_shape
            roi_dtype = dataset_roi_dtype
            roi_chunks = (
                dataset_roi_chunks if output_roi_shape == dataset_roi_shape else None
            )
        else:
            if output_roi_shape != roi_shape:
                raise ValueError(
                    f"{source_zarr}: transformed roi shape mismatch {output_roi_shape} != {roi_shape}."
                )
            if dataset_roi_dtype != roi_dtype:
                raise ValueError(
                    f"{source_zarr}: roi dtype mismatch {dataset_roi_dtype} != {roi_dtype}."
                )

        if (
            annotation_group is None
            or annotation_parent_name is None
            or not keypoints_path
            or not success_path
        ):
            raise ValueError(
                f"{source_zarr}: unable to resolve keypoint annotation source."
            )

        detection_source_path = (
            f"crop_runs/{source_crop_run}/detection_source"
            if "detection_source" in crop_group
            else None
        )
        if detection_source_path is None:
            reads.note_absent(f"crop_runs/{source_crop_run}/detection_source")
        if not _as_text(dataset.get("source_type_resolved")):
            # The crop run's own type is consulted only when the manifest gives none.
            reads.note_attributes(
                f"crop_runs/{source_crop_run}",
                crop_group.attrs,
                ("detection_source_type",),
            )
        source_type_resolved = (
            _as_text(dataset.get("source_type_resolved"))
            or _as_text(crop_group.attrs.get("detection_source_type"))
            or _as_text(manifest_payload.get("source_type"))
            or prepare_pose.DEFAULT_KEYPOINT_SOURCE_TYPE
        )
        source_type_resolved = str(source_type_resolved).strip().lower()
        if source_type_resolved not in prepare_pose.ALLOWED_KEYPOINT_CROP_SOURCE_TYPES:
            raise ValueError(
                f"{source_zarr}: keypoint merged export requires crop lineage detection_source_type in "
                f"{sorted(prepare_pose.ALLOWED_KEYPOINT_CROP_SOURCE_TYPES)!r}, observed {source_type_resolved!r} "
                f"on crop run '{source_crop_run}'."
            )

        dish_design, canvas_name, rig_id = _extract_identity(dataset)
        recording_id, leakage_group_id, leakage_group_source = _manifest_leakage_group(
            dataset,
            dataset_id=dataset_id,
        )

        if (
            str(gate_stats.get("policy") or "").strip().lower() == "refined_usable"
            and gate_stats.get("refined_run")
            and refined_parent_name is not None
        ):
            refined_run_name = str(gate_stats["refined_run"])
            refined_group = annotation_root[f"{refined_parent_name}/{refined_run_name}"]
            if "keypoints_roi" not in refined_group:
                # The raw run's keypoints are exported while the refined run has none.
                reads.note_absent(
                    f"{refined_parent_name}/{refined_run_name}/keypoints_roi",
                    store=annotation_store,
                )
            if "keypoints_roi" in refined_group:
                refined_keypoints_arr = refined_group["keypoints_roi"]
                if int(refined_keypoints_arr.shape[0]) != source_sample_count:
                    raise ValueError(
                        f"{source_zarr}: refined keypoints/roi row mismatch "
                        f"({refined_keypoints_arr.shape[0]} != {source_sample_count})."
                    )
                keypoints_path = (
                    f"{refined_parent_name}/{refined_run_name}/keypoints_roi"
                )
                dataset_keypoint_shape = tuple(
                    int(v) for v in refined_keypoints_arr.shape[1:]
                )
                dataset_keypoint_dtype = np.dtype(refined_keypoints_arr.dtype)
                annotation_group = refined_group
                annotation_run = refined_run_name
                annotation_parent_name = refined_parent_name
                annotation_group_store = annotation_store
            if "usable_keypoints" in refined_group:
                refined_success_arr = refined_group["usable_keypoints"]
                if int(refined_success_arr.shape[0]) != source_sample_count:
                    raise ValueError(
                        f"{source_zarr}: refined usable_keypoints/roi row mismatch "
                        f"({refined_success_arr.shape[0]} != {source_sample_count})."
                    )
                success_path = (
                    f"{refined_parent_name}/{refined_run_name}/usable_keypoints"
                )
            elif "refined_success" in refined_group:
                reads.note_absent(
                    f"{refined_parent_name}/{refined_run_name}/usable_keypoints",
                    store=annotation_store,
                )
                refined_success_arr = refined_group["refined_success"]
                if int(refined_success_arr.shape[0]) != source_sample_count:
                    raise ValueError(
                        f"{source_zarr}: refined refined_success/roi row mismatch "
                        f"({refined_success_arr.shape[0]} != {source_sample_count})."
                    )
                success_path = (
                    f"{refined_parent_name}/{refined_run_name}/refined_success"
                )

        annotation_path = f"{annotation_parent_name}/{annotation_run}"
        frame_indices_path = (
            f"{annotation_path}/frame_indices"
            if "frame_indices" in annotation_group
            else None
        )
        source_acquisition_frame_index_path = (
            f"{annotation_path}/source_acquisition_frame_index"
            if "source_acquisition_frame_index" in annotation_group
            else None
        )
        source_original_frame_map_path = (
            "raw_video/original_frame_indices"
            if _source_array_metadata_exists(
                source_zarr, "raw_video/original_frame_indices"
            )
            else None
        )
        # Each of these is probed in the store named; a later arrival would
        # change the frame identity a re-export writes.
        if frame_indices_path is None:
            reads.note_absent(
                f"{annotation_path}/frame_indices", store=annotation_group_store
            )
        if source_acquisition_frame_index_path is None:
            reads.note_absent(
                f"{annotation_path}/source_acquisition_frame_index",
                store=annotation_group_store,
            )
            if source_original_frame_map_path is None:
                reads.note_absent("raw_video/original_frame_indices")
        # The exported labels, skeleton and label names are read from this run's attrs.
        reads.note_attributes(
            annotation_path,
            annotation_group.attrs,
            source_digests.ANNOTATION_SCHEMA_ATTRS,
            store=annotation_group_store,
        )
        if source_acquisition_frame_index_path is not None:
            frame_mapping_method = "direct_source_acquisition_frame_index"
        elif source_original_frame_map_path is not None:
            frame_mapping_method = "raw_video_original_frame_indices_lookup"
        else:
            frame_mapping_method = "identity_fallback"

        if dtype_policy == "float32_checked":
            if dataset_keypoint_dtype not in {
                np.dtype(np.float32),
                np.dtype(np.float64),
            }:
                raise ValueError(
                    f"{source_zarr}: float32_checked only accepts float32/float64 keypoints, "
                    f"got {dataset_keypoint_dtype}."
                )
            dataset_keypoint_output_dtype = np.dtype(np.float32)
            dataset_keypoint_dtype_transform = (
                "identity_float32"
                if dataset_keypoint_dtype == np.dtype(np.float32)
                else "float64_to_float32_checked"
            )
        else:
            dataset_keypoint_output_dtype = dataset_keypoint_dtype
            dataset_keypoint_dtype_transform = "identity_strict"

        if keypoint_shape is None:
            keypoint_shape = dataset_keypoint_shape
            keypoint_dtype = dataset_keypoint_output_dtype
        else:
            if dataset_keypoint_shape != keypoint_shape:
                raise ValueError(
                    f"{source_zarr}: keypoint shape mismatch {dataset_keypoint_shape} != {keypoint_shape}."
                )
            if dataset_keypoint_output_dtype != keypoint_dtype:
                raise ValueError(
                    f"{source_zarr}: keypoint dtype mismatch "
                    f"{dataset_keypoint_output_dtype} != {keypoint_dtype}."
                )

        dataset_skeleton_id, dataset_kpt_shape, dataset_signature = (
            _resolve_dataset_skeleton_identity(
                dataset_payload=dataset,
                kp_group=annotation_group,
                source_zarr=source_zarr,
                keypoint_run=f"{annotation_parent_name}/{annotation_run}",
                keypoint_count=int(dataset_keypoint_shape[0]),
                manifest_skeleton_id=manifest_skeleton_id,
                manifest_kpt_shape=manifest_kpt_shape,
            )
        )
        dataset_labels = _resolve_dataset_keypoint_labels(
            manifest_payload=manifest_payload,
            dataset_payload=dataset,
            annotation_group=annotation_group,
            source_zarr=source_zarr,
            keypoint_run=f"{annotation_parent_name}/{annotation_run}",
            keypoint_count=int(dataset_keypoint_shape[0]),
        )
        dataset_skeleton = _resolve_dataset_skeleton_edges(
            manifest_skeleton=manifest_skeleton,
            dataset_payload=dataset,
            annotation_group=annotation_group,
            source_zarr=source_zarr,
            keypoint_run=f"{annotation_parent_name}/{annotation_run}",
            keypoint_count=int(dataset_keypoint_shape[0]),
        )
        dataset_member = (
            f"{dataset_id} (zarr={source_zarr}, keypoint_run={keypoint_run})"
        )
        label_signature = tuple(str(label) for label in dataset_labels)
        keypoint_label_members.setdefault(label_signature, []).append(dataset_member)
        if keypoint_labels is None:
            keypoint_labels = list(dataset_labels)
        elif list(dataset_labels) != keypoint_labels:
            detail_lines = []
            for signature, members in sorted(keypoint_label_members.items()):
                detail_lines.append(f"- {list(signature)}: {', '.join(members)}")
            raise ValueError(
                "Mixed keypoint label sets detected while exporting keypoint training data. "
                "Expected one keypoint_labels ordering/signature but found:\n"
                + "\n".join(detail_lines)
            )
        skeleton_signature_members.setdefault(dataset_signature, []).append(
            dataset_member
        )
        candidate_identity = (dataset_skeleton_id, dataset_kpt_shape)
        if selected_skeleton_identity is None:
            selected_skeleton_identity = candidate_identity
            selected_skeleton_signature = dataset_signature
        elif candidate_identity != selected_skeleton_identity:
            detail_lines = []
            for signature, members in sorted(skeleton_signature_members.items()):
                detail_lines.append(f"- {signature}: {', '.join(members)}")
            raise ValueError(
                "Mixed skeleton identities detected while exporting keypoint training data. "
                "Expected one (skeleton_id, kpt_shape) signature but found:\n"
                + "\n".join(detail_lines)
            )

        specs.append(
            PoseMergeSourceSpec(
                ordinal=ordinal,
                dataset_name=str(dataset.get("name") or source_zarr.stem),
                dataset_id=dataset_id,
                source_zarr=source_zarr,
                annotation_zarr=(
                    annotation_zarr
                    if annotation_parent_name
                    in {"refined_keypoints_runs", "keypoints_refined_runs"}
                    else source_zarr
                ),
                source_crop_run=source_crop_run,
                keypoint_run=keypoint_run,
                source_type_resolved=str(source_type_resolved),
                source_sample_count=source_sample_count,
                sample_count=int(selected_indices.shape[0]),
                selected_indices=selected_indices,
                recording_id=recording_id,
                leakage_group_id=leakage_group_id,
                leakage_group_source=leakage_group_source,
                row_gate_policy=str(gate_stats["policy"]),
                row_gate_refined_run=(
                    str(gate_stats["refined_run"])
                    if gate_stats.get("refined_run") is not None
                    else None
                ),
                row_gate_selected=int(gate_stats["selected"]),
                row_gate_total=int(gate_stats["total"]),
                row_gate_raw_success_true=int(gate_stats["raw_success_true"]),
                row_gate_usable_true=(
                    int(gate_stats["usable_true"])
                    if gate_stats.get("usable_true") is not None
                    else None
                ),
                row_gate_box_only_true=int(gate_stats.get("box_only_true") or 0),
                row_gate_box_only_selected=int(
                    gate_stats.get("box_only_selected") or 0
                ),
                roi_path=f"crop_runs/{source_crop_run}/roi_images",
                bbox_path=f"crop_runs/{source_crop_run}/bbox_norm_coords",
                keypoints_path=keypoints_path,
                success_path=success_path,
                frame_indices_path=frame_indices_path,
                source_acquisition_frame_index_path=source_acquisition_frame_index_path,
                source_original_frame_map_path=source_original_frame_map_path,
                frame_mapping_method=frame_mapping_method,
                detection_source_path=detection_source_path,
                roi_shape=dataset_roi_shape,
                roi_dtype=dataset_roi_dtype,
                roi_chunks=dataset_roi_chunks,
                roi_output_shape=output_roi_shape,
                roi_transform_mode=transform_mode,
                roi_pad_before=pad_before,
                roi_pad_after=pad_after,
                roi_pixel_contract=roi_pixel_contract,
                roi_pixel_contract_name=roi_pixel_contract_name,
                keypoint_shape=dataset_keypoint_shape,
                keypoint_dtype=dataset_keypoint_dtype,
                keypoint_output_dtype=dataset_keypoint_output_dtype,
                keypoint_dtype_transform=dataset_keypoint_dtype_transform,
                keypoint_labels=list(dataset_labels),
                skeleton=[list(edge) for edge in dataset_skeleton],
                skeleton_id=dataset_skeleton_id,
                kpt_shape=dataset_kpt_shape,
                skeleton_signature=dataset_signature,
                dish_design=dish_design,
                canvas_name=canvas_name,
                rig_id=rig_id,
                box_only_selected_mask=selected_box_only_mask,
                source_reads=reads,
                rows_left_out=rows_left_out,
            )
        )

    first = specs[0]
    roi_shape = first.roi_output_shape
    roi_dtype = first.roi_dtype
    roi_chunks = first.roi_chunks
    keypoint_shape = first.keypoint_shape
    keypoint_dtype = first.keypoint_output_dtype
    keypoint_labels = first.keypoint_labels
    selected_skeleton_identity = (first.skeleton_id, first.kpt_shape)
    selected_skeleton_signature = first.skeleton_signature
    for spec in specs:
        if (
            spec.roi_output_shape != roi_shape
            or spec.roi_dtype != roi_dtype
            or spec.keypoint_shape != keypoint_shape
            or spec.keypoint_output_dtype != keypoint_dtype
            or spec.keypoint_labels != keypoint_labels
            or (spec.skeleton_id, spec.kpt_shape) != selected_skeleton_identity
            or spec.skeleton != [list(edge) for edge in manifest_skeleton]
        ):
            raise ValueError(
                f"Merged pose source {spec.dataset_id!r} disagrees with exact ROI or pose schema"
            )

    return specs, {
        "roi_shape": roi_shape,
        "roi_dtype": roi_dtype,
        "roi_chunks": roi_chunks,
        "keypoint_shape": keypoint_shape,
        "keypoint_dtype": keypoint_dtype,
        "keypoint_labels": keypoint_labels,
        "skeleton": [
            [int(source), int(target)] for source, target in manifest_skeleton
        ],
        "skeleton_id": selected_skeleton_identity[0],
        "kpt_shape": selected_skeleton_identity[1],
        "skeleton_signature": selected_skeleton_signature
        or _format_skeleton_signature(
            skeleton_id=selected_skeleton_identity[0],
            kpt_shape=selected_skeleton_identity[1],
        ),
    }


def _ensure_writable_destination(path: Path, *, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)


def _pose_bbox_from_keypoints_px(
    keypoints_px: np.ndarray,
    *,
    roi_h: int,
    roi_w: int,
    placed: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute pose-training bbox (xywhn) from keypoints in ROI pixel coordinates.

    ``placed`` (N,K) says which points have a position; the box is the
    envelope of those. Without it every point counts, as before.
    """
    if keypoints_px.ndim != 3 or int(keypoints_px.shape[2]) != 2:
        raise ValueError(
            f"keypoints_px must have shape (N,K,2), got {tuple(keypoints_px.shape)}."
        )
    if roi_h <= 0 or roi_w <= 0:
        raise ValueError(
            f"Invalid ROI dimensions for bbox normalization: h={roi_h}, w={roi_w}."
        )

    keypoints_norm = keypoints_px.astype(np.float32, copy=True)
    keypoints_norm[..., 0] /= float(roi_w)
    keypoints_norm[..., 1] /= float(roi_h)
    keypoints_norm = np.clip(keypoints_norm, 0.0, 1.0)
    if placed is not None:
        placed_mask = np.asarray(placed, dtype=np.bool_)
        if placed_mask.shape != tuple(keypoints_norm.shape[:2]):
            raise ValueError(
                f"placed must have shape (N,K) {tuple(keypoints_norm.shape[:2])}, "
                f"got {tuple(placed_mask.shape)}."
            )
        # A point with no position takes no part in the envelope.
        keypoints_norm[~placed_mask] = np.nan
        finite_mask = (
            np.isfinite(keypoints_norm).all(axis=2) | ~placed_mask
        ).all(axis=1) & placed_mask.any(axis=1)
    else:
        finite_mask = np.isfinite(keypoints_norm).all(axis=(1, 2))
    if not np.all(finite_mask):
        bad = int(np.sum(~finite_mask))
        raise ValueError(
            f"Cannot compute pose bbox: {bad} row(s) contain non-finite keypoints."
        )

    min_xy = np.nanmin(keypoints_norm, axis=1)
    max_xy = np.nanmax(keypoints_norm, axis=1)
    span = max_xy - min_xy
    margin = span * 0.5
    center = np.clip((min_xy + max_xy) / 2.0, 0.0, 1.0)
    bbox_wh = np.clip(span + margin, 1e-6, 1.0)
    return np.concatenate([center, bbox_wh], axis=1).astype(np.float32)


def _materialized_crop_bbox_norm(
    boxes_img_xyxy: np.ndarray,
    origins_xy: np.ndarray,
    *,
    roi_h: int,
    roi_w: int,
) -> np.ndarray:
    """Map source detector boxes to the visible ROI intersection, in xywhn."""

    boxes = np.asarray(boxes_img_xyxy, dtype=np.float64)
    origins = np.asarray(origins_xy, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or origins.shape != (len(boxes), 2):
        raise ValueError("Materialized source box/origin shapes disagree")
    if not np.isfinite(boxes).all() or not np.isfinite(origins).all():
        raise ValueError("Materialized source box/origin contains non-finite values")
    local_min = np.maximum(boxes[:, :2] - origins, 0)
    local_max = np.minimum(boxes[:, 2:] - origins, [roi_w, roi_h])
    extent = local_max - local_min
    if np.any(extent <= 0):
        raise ValueError("Materialized source box does not intersect its crop")
    center = (local_min + local_max) / 2
    return np.column_stack(
        (
            center[:, 0] / roi_w,
            center[:, 1] / roi_h,
            extent[:, 0] / roi_w,
            extent[:, 1] / roi_h,
        )
    ).astype(np.float32)


def _logical_materialized_pose_dataset_sha256(
    root: zarr.Group,
    *,
    run_name: str,
    manifest_sha256: str,
    skeleton_id: str,
    labels: Sequence[str],
    lineage_schema_version: int = 1,
) -> str:
    """Hash logical training content independently of Zarr chunking/layout."""

    digest = sha256()
    header = {
        "schema_id": "palette.logical_materialized_pose_training_dataset",
        "schema_version": int(lineage_schema_version),
        "manifest_sha256": manifest_sha256,
        "skeleton_id": skeleton_id,
        "keypoint_labels": list(labels),
        "visibility": "all_2_verified_from_source",
    }
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    for name in (
        "source_dataset_id",
        "source_zarr_path",
        "source_kind",
        "source_materialized_binding_json",
    ):
        values = [str(value) for value in root[f"source_index/{name}"][:]]
        digest.update(name.encode())
        digest.update(json.dumps(values, separators=(",", ":")).encode())
    paths = [
        f"crop_runs/{run_name}/roi_images",
        f"crop_runs/{run_name}/bbox_norm_coords",
        f"crop_runs/{run_name}/crop_bbox_norm_coords",
        f"keypoints_runs/{run_name}/keypoints_roi",
        f"keypoints_runs/{run_name}/detection_success",
        "source_index/source_dataset_idx",
        "source_index/source_sample_row_index",
        "source_index/source_acquisition_frame_index",
        "source_index/source_roi_idx",
        "source_index/source_keypoint_row_id",
        "source_index/source_crop_row_id",
        "source_index/source_roi_origin_xy",
        "source_index/source_bbox_img_xyxy",
        "splits/train_indices",
        "splits/val_indices",
        "splits/test_indices",
    ]
    if lineage_schema_version >= 2:
        paths.extend(
            [
                "source_index/source_bbox_norm_coords",
                "source_index/source_pose_merged_row",
                "source_index/source_detect_merged_row",
            ]
        )
    for path in paths:
        array = root[path]
        semantic_path = path.replace(run_name, "<merged_run>")
        digest.update(semantic_path.encode())
        digest.update(str(np.dtype(array.dtype)).encode())
        digest.update(json.dumps(tuple(array.shape)).encode())
        row_step = max(1, int(array.chunks[0]) if array.chunks else 1024)
        for start in range(0, int(array.shape[0]), row_step):
            digest.update(
                np.ascontiguousarray(array[start : start + row_step]).tobytes()
            )
    return digest.hexdigest()


def _checked_keypoints_float32(
    values: np.ndarray, *, source_zarr: Path
) -> Tuple[np.ndarray, float]:
    source = np.asarray(values)
    if source.dtype not in {np.dtype(np.float32), np.dtype(np.float64)}:
        raise ValueError(
            f"{source_zarr}: unsupported keypoint source dtype {source.dtype}."
        )
    converted = source.astype(np.float32, copy=True)
    if not np.array_equal(np.isfinite(source), np.isfinite(converted)):
        raise ValueError(
            f"{source_zarr}: float32 conversion changed keypoint finiteness."
        )
    finite = np.isfinite(source)
    if not np.any(finite):
        return converted, 0.0
    round_trip = converted.astype(np.float64)
    source64 = source.astype(np.float64, copy=False)
    max_error = float(np.max(np.abs(round_trip[finite] - source64[finite])))
    max_magnitude = float(np.max(np.abs(source64[finite])))
    tolerance = max(1.0e-6, max_magnitude * float(np.finfo(np.float32).eps) * 2.0)
    if max_error > tolerance:
        raise ValueError(
            f"{source_zarr}: float64-to-float32 keypoint conversion error {max_error} "
            f"exceeds bound {tolerance}."
        )
    return converted, max_error


def _export_merged(
    *,
    manifest_payload: Dict[str, Any],
    manifest_path: Path,
    out_zarr: Path,
    merged_dataset_id: Optional[str],
    overwrite: bool,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    copy_batch_size: int,
    row_gate_policy: str,
    invocation: Dict[str, Any],
    roi_transform_mode: str = "strict",
    target_roi_hw: Optional[Tuple[int, int]] = None,
    split_unit: str = "row",
    use_storage_contract_v2: bool = False,
    keypoint_dtype_policy: str = "strict",
) -> PoseMergeResult:
    keypoint_dtype_policy = str(keypoint_dtype_policy).strip().lower()
    if keypoint_dtype_policy not in {"strict", "float32_checked"}:
        raise ValueError(
            f"Unsupported keypoint dtype policy {keypoint_dtype_policy!r}; "
            "expected strict or float32_checked."
        )
    input_format = str(manifest_payload.get("input_format") or "gray").strip().lower()
    if input_format not in {"gray", "rgb"}:
        raise ValueError(
            f"Unsupported manifest.input_format '{input_format}'. Expected gray or rgb."
        )
    requested_source_type = (
        str(
            manifest_payload.get("source_type_requested")
            or manifest_payload.get("source_type")
            or prepare_pose.DEFAULT_KEYPOINT_SOURCE_TYPE
        )
        .strip()
        .lower()
    )
    allowed_source_types = prepare_pose.ALLOWED_KEYPOINT_CROP_SOURCE_TYPES | {
        "materialized_pose_crop",
        "recovered_pose_crop",
    }
    if requested_source_type not in allowed_source_types:
        raise ValueError(
            "Keypoint merged export only supports reviewed refined/manual or "
            "validated materialized pose crop sources; "
            f"observed source_type_requested={requested_source_type!r}."
        )

    source_specs, layout = _discover_merge_sources(
        manifest_payload,
        expected_input_format=input_format,
        row_gate_policy=row_gate_policy,
        roi_transform_mode=roi_transform_mode,
        target_roi_hw=target_roi_hw,
        keypoint_dtype_policy=keypoint_dtype_policy,
    )
    split_unit = str(split_unit).strip().lower()
    if split_unit not in {"row", "source_dataset", "leakage_group"}:
        raise ValueError(
            f"Unsupported split_unit {split_unit!r}; expected row, source_dataset, "
            "or leakage_group."
        )
    source_type_counts = _source_type_counts(
        [spec.source_type_resolved for spec in source_specs]
    )
    # Keep the merged artifact trainer-facing surface concrete. Heterogeneous
    # refined/manual lineage belongs in row/source provenance, not in the surface
    # identity consumed by trainers and viewers.
    source_type = requested_source_type
    resolved_source_types = {spec.source_type_resolved for spec in source_specs}
    unsupported_source_types = sorted(resolved_source_types - allowed_source_types)
    if unsupported_source_types:
        raise ValueError(
            "Keypoint merged export has unsupported source types; "
            f"unsupported source_type values={unsupported_source_types!r}."
        )
    if "materialized_pose_crop" in resolved_source_types and (
        resolved_source_types != {"materialized_pose_crop"}
        or requested_source_type != "materialized_pose_crop"
    ):
        raise ValueError(
            "Materialized pose crop export requires one truthful source type for every input"
        )
    merged_skeleton_id = _as_text(layout.get("skeleton_id"))
    merged_kpt_shape = _normalize_kpt_shape(layout.get("kpt_shape"))
    merged_skeleton = [list(edge) for edge in layout["skeleton"]]
    merged_skeleton_signature = _as_text(
        layout.get("skeleton_signature")
    ) or _format_skeleton_signature(
        skeleton_id=merged_skeleton_id, kpt_shape=merged_kpt_shape
    )
    total_samples = int(sum(spec.sample_count for spec in source_specs))
    has_materialized_sources = any(
        spec.source_kind in MATERIALIZED_SOURCE_KINDS for spec in source_specs
    )
    has_recovered_sources = any(
        spec.source_kind == "recovered_pose_crop" for spec in source_specs
    )
    row_gate_counts: Dict[str, int] = {}
    keypoint_cast_max_abs_error: Dict[str, float] = {}

    if split_unit == "leakage_group":
        train_idx, val_idx, test_idx = _compute_leakage_grouped_split_indices(
            source_specs,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        split_strategy = "biological_acquisition_grouped_v1"
    elif split_unit == "source_dataset":
        train_idx, val_idx, test_idx = _compute_dataset_grouped_split_indices(
            source_specs,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        split_strategy = "source_dataset_grouped"
    else:
        train_idx, val_idx, test_idx = _compute_split_indices(
            total_samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        split_strategy = "global_random"

    _ensure_writable_destination(out_zarr, overwrite=overwrite)
    out_root = zarr.open_group(str(out_zarr), mode="w")
    crop_parent = require_runs_parent(out_root, "crop_runs")
    keypoint_parent = require_runs_parent(out_root, "keypoints_runs")
    split_group = out_root.require_group("splits")
    source_index_group = out_root.require_group("source_index")

    run_name = f"merged_export_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    crop_group = crop_parent.require_group(run_name)
    keypoint_group = keypoint_parent.require_group(run_name)
    mark_run_started(crop_group, run_name=run_name, stage="crop")
    mark_run_started(keypoint_group, run_name=run_name, stage="keypoints")

    roi_shape = tuple(layout["roi_shape"])
    roi_dtype = np.dtype(layout["roi_dtype"])
    roi_chunks = _normalize_chunks(layout["roi_chunks"], (total_samples, *roi_shape))
    keypoint_shape = tuple(layout["keypoint_shape"])
    keypoint_dtype = np.dtype(layout["keypoint_dtype"])
    keypoint_labels = list(layout["keypoint_labels"])

    storage_plans: Optional[Dict[str, PlannedTrainingArray]] = None
    if use_storage_contract_v2:
        if roi_dtype != np.dtype(np.uint8):
            raise ValueError(
                f"Merged keypoint training v2 requires uint8 ROI pixels, got {roi_dtype}."
            )
        if keypoint_dtype != np.dtype(np.float32):
            raise ValueError(
                f"Merged keypoint training v2 requires float32 keypoints, got {keypoint_dtype}."
            )
        storage_plans = plan_merged_keypoint_training_arrays(
            run_name=run_name,
            n_samples=total_samples,
            roi_shape=roi_shape,
            keypoint_shape=(int(keypoint_shape[0]), int(keypoint_shape[1])),
            n_sources=len(source_specs),
            split_counts={
                "train": int(train_idx.shape[0]),
                "val": int(val_idx.shape[0]),
                "test": int(test_idx.shape[0]),
            },
        )

    vector_chunks = (max(1, min(8192, total_samples)),)
    bbox_chunks = (max(1, min(8192, total_samples)), 4)

    def _create_numeric_array(
        group: zarr.Group,
        *,
        name: str,
        path: str,
        shape: tuple[int, ...],
        dtype: Any,
        chunks: tuple[int, ...],
    ) -> zarr.Array:
        if storage_plans is not None:
            return create_planned_training_array(
                group,
                name=name,
                planned=storage_plans[path],
            )
        return group.require_array(
            name,
            shape=shape,
            dtype=dtype,
            chunks=chunks,
            overwrite=True,
        )

    roi_dest = _create_numeric_array(
        crop_group,
        name="roi_images",
        path=f"crop_runs/{run_name}/roi_images",
        shape=(total_samples, *roi_shape),
        dtype=roi_dtype,
        chunks=roi_chunks,
    )
    bbox_dest = _create_numeric_array(
        crop_group,
        name="bbox_norm_coords",
        path=f"crop_runs/{run_name}/bbox_norm_coords",
        shape=(total_samples, 4),
        dtype=np.float32,
        chunks=bbox_chunks,
    )
    crop_bbox_dest = _create_numeric_array(
        crop_group,
        name="crop_bbox_norm_coords",
        path=f"crop_runs/{run_name}/crop_bbox_norm_coords",
        shape=(total_samples, 4),
        dtype=np.float32,
        chunks=bbox_chunks,
    )
    frame_idx_dest = _create_numeric_array(
        crop_group,
        name="frame_indices",
        path=f"crop_runs/{run_name}/frame_indices",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=vector_chunks,
    )
    det_source_dest = _create_numeric_array(
        crop_group,
        name="detection_source",
        path=f"crop_runs/{run_name}/detection_source",
        shape=(total_samples,),
        dtype=np.int8,
        chunks=vector_chunks,
    )
    keypoints_dest = _create_numeric_array(
        keypoint_group,
        name="keypoints_roi",
        path=f"keypoints_runs/{run_name}/keypoints_roi",
        shape=(total_samples, *keypoint_shape),
        dtype=keypoint_dtype,
        chunks=_normalize_chunks(None, (total_samples, *keypoint_shape)),
    )
    success_dest = _create_numeric_array(
        keypoint_group,
        name="detection_success",
        path=f"keypoints_runs/{run_name}/detection_success",
        shape=(total_samples,),
        dtype=np.bool_,
        chunks=vector_chunks,
    )
    box_only_dest = _create_numeric_array(
        keypoint_group,
        name="keypoint_box_only",
        path=f"keypoints_runs/{run_name}/keypoint_box_only",
        shape=(total_samples,),
        dtype=np.bool_,
        chunks=vector_chunks,
    )
    # 2 = the point was placed; 0 = it has no position: NaN in keypoints_roi
    # for a point marked not visible, 0 on a box-only row
    # (fisheye.shared.zarr.merged_keypoint_visibility).
    visibility_dest = _create_numeric_array(
        keypoint_group,
        name="keypoint_visibility",
        path=f"keypoints_runs/{run_name}/keypoint_visibility",
        shape=(total_samples, int(keypoint_shape[0])),
        dtype=np.uint8,
        chunks=(vector_chunks[0], int(keypoint_shape[0])),
    )
    src_dataset_idx_dest = _create_numeric_array(
        source_index_group,
        name="source_dataset_idx",
        path="source_index/source_dataset_idx",
        shape=(total_samples,),
        dtype=np.int32,
        chunks=vector_chunks,
    )
    src_frame_idx_dest: Optional[zarr.Array] = None
    src_sample_row_index_dest: Optional[zarr.Array] = None
    src_acquisition_frame_index_dest: Optional[zarr.Array] = None
    if storage_plans is not None:
        src_sample_row_index_dest = _create_numeric_array(
            source_index_group,
            name="source_sample_row_index",
            path="source_index/source_sample_row_index",
            shape=(total_samples,),
            dtype=np.int64,
            chunks=vector_chunks,
        )
        src_acquisition_frame_index_dest = _create_numeric_array(
            source_index_group,
            name="source_acquisition_frame_index",
            path="source_index/source_acquisition_frame_index",
            shape=(total_samples,),
            dtype=np.int64,
            chunks=vector_chunks,
        )
    else:
        src_frame_idx_dest = _create_numeric_array(
            source_index_group,
            name="source_frame_idx",
            path="source_index/source_frame_idx",
            shape=(total_samples,),
            dtype=np.int64,
            chunks=vector_chunks,
        )
    src_roi_idx_dest = _create_numeric_array(
        source_index_group,
        name="source_roi_idx",
        path="source_index/source_roi_idx",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=vector_chunks,
    )
    src_refined_row_ids_dest = _create_numeric_array(
        source_index_group,
        name="source_refined_row_ids",
        path="source_index/source_refined_row_ids",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=vector_chunks,
    )
    src_detect_row_index_dest = _create_numeric_array(
        source_index_group,
        name="source_detect_row_index",
        path="source_index/source_detect_row_index",
        shape=(total_samples,),
        dtype=np.int32,
        chunks=vector_chunks,
    )
    materialized_keypoint_row_dest = None
    materialized_crop_row_dest = None
    materialized_origin_dest = None
    materialized_box_dest = None
    recovered_bbox_norm_dest = None
    recovered_pose_merged_row_dest = None
    recovered_detect_merged_row_dest = None
    if has_materialized_sources:
        if storage_plans is None:
            raise ValueError(
                "Materialized pose sources require immutable merged v3 storage"
            )
        materialized_keypoint_row_dest = source_index_group.create_array(
            "source_keypoint_row_id",
            shape=(total_samples,),
            dtype=np.int64,
            chunks=vector_chunks,
        )
        materialized_crop_row_dest = source_index_group.create_array(
            "source_crop_row_id",
            shape=(total_samples,),
            dtype=np.int64,
            chunks=vector_chunks,
        )
        materialized_origin_dest = source_index_group.create_array(
            "source_roi_origin_xy",
            shape=(total_samples, 2),
            dtype=np.int32,
            chunks=(vector_chunks[0], 2),
        )
        materialized_box_dest = source_index_group.create_array(
            "source_bbox_img_xyxy",
            shape=(total_samples, 4),
            dtype=np.float32,
            chunks=(vector_chunks[0], 4),
        )
        if has_recovered_sources:
            recovered_bbox_norm_dest = source_index_group.create_array(
                "source_bbox_norm_coords",
                shape=(total_samples, 4),
                dtype=np.float32,
                chunks=(vector_chunks[0], 4),
            )
            recovered_pose_merged_row_dest = source_index_group.create_array(
                "source_pose_merged_row",
                shape=(total_samples,),
                dtype=np.int64,
                chunks=vector_chunks,
            )
            recovered_detect_merged_row_dest = source_index_group.create_array(
                "source_detect_merged_row",
                shape=(total_samples,),
                dtype=np.int64,
                chunks=vector_chunks,
            )

    copy_total = total_samples * 2  # roi + keypoints arrays
    copy_progress = _copy_progress(copy_total)
    copy_task_id: Optional[int] = None
    if copy_progress is not None:
        copy_progress.start()
        copy_task_id = copy_progress.add_task(
            "Copying merged pose samples", total=copy_total
        )

    def _advance_copy(count: int) -> None:
        if copy_progress is not None and copy_task_id is not None:
            copy_progress.advance(copy_task_id, count)

    roi_h = int(roi_shape[0])
    roi_w = int(roi_shape[1])
    total_successful = 0
    incomplete_detection_lineage_rows = 0
    keypoint_supervision_counts: Dict[str, int] = {"full": 0, "box_only": 0}
    detection_source_counts: Dict[str, int] = {}
    # One training_export.source_run_digests entry per source, in source order.
    source_digest_records: List[Dict[str, Any]] = []
    offset = 0
    try:
        for spec in source_specs:
            if copy_progress is not None and copy_task_id is not None:
                copy_progress.update(
                    copy_task_id, description=f"Copying {spec.dataset_name}"
                )

            crop_source_group = _open_source_group_direct(
                spec.source_zarr, f"crop_runs/{spec.source_crop_run}"
            )
            annotation_group_path = spec.keypoints_path.rsplit("/", 1)[0]
            annotation_group = _open_source_group_direct(
                spec.annotation_zarr, annotation_group_path
            )
            roi_src = _open_source_array_direct(spec.source_zarr, spec.roi_path)
            selected = np.asarray(spec.selected_indices, dtype=np.int64)
            materialized = spec.source_kind in MATERIALIZED_SOURCE_KINDS
            recovered_materialized = spec.source_kind == "recovered_pose_crop"
            # Every label array below is noted as it was read (reads.take
            # returns it); the source record is built once the source is copied.
            reads = (
                spec.source_reads
                if spec.source_reads is not None
                else source_digests.KeypointSourceReads(spec.source_zarr)
            )
            crop_run_path = f"crop_runs/{spec.source_crop_run}"
            label_store = reads.store_of(spec.annotation_zarr)
            bbox_all = np.asarray(
                reads.take(
                    spec.bbox_path,
                    _open_source_array_direct(spec.source_zarr, spec.bbox_path)[:],
                    per_row=True,
                ),
                dtype=np.float32,
            )
            keypoints_source = reads.take(
                spec.keypoints_path,
                _open_source_array_direct(spec.annotation_zarr, spec.keypoints_path)[:],
                store=label_store,
                per_row=True,
                keypoints=True,
            )
            if np.dtype(keypoints_source.dtype) != spec.keypoint_dtype:
                raise ValueError(
                    f"{spec.source_zarr}: keypoint dtype changed after preflight "
                    f"({keypoints_source.dtype} != {spec.keypoint_dtype})."
                )
            if keypoint_dtype_policy == "float32_checked":
                keypoints_all, cast_error = _checked_keypoints_float32(
                    keypoints_source,
                    source_zarr=spec.source_zarr,
                )
            else:
                keypoints_all = keypoints_source.astype(keypoint_dtype, copy=False)
                cast_error = 0.0
            keypoint_cast_max_abs_error[spec.dataset_id] = float(cast_error)
            if materialized:
                visibility = np.asarray(
                    reads.take(
                        f"{crop_run_path}/keypoint_visibility",
                        crop_source_group["keypoint_visibility"][:],
                    ),
                    dtype=np.uint8,
                )
                expected_selected = np.flatnonzero(
                    np.all(visibility == 2, axis=1)
                ).astype(np.int64)
                if visibility.shape != (
                    spec.source_sample_count,
                    spec.keypoint_shape[0],
                ) or not np.array_equal(selected, expected_selected):
                    raise ValueError(
                        f"{spec.source_zarr}: materialized full-visibility row selection changed"
                    )
                success_all = np.ones(spec.source_sample_count, dtype=np.bool_)
                source_refined_row_ids = np.full(
                    spec.source_sample_count, -1, dtype=np.int64
                )
                source_detect_row_index = np.full(
                    spec.source_sample_count, -1, dtype=np.int32
                )
                # Every kept row has visibility 2 at every point (checked above).
                not_visible_all = np.zeros(
                    (spec.source_sample_count, int(spec.keypoint_shape[0])),
                    dtype=np.bool_,
                )
                origin_state = export_visibility.MATERIALIZED_ORIGIN_STATE
            else:
                # Points a person marked not visible in the run the keypoints
                # are read from; told to the source record as read or absent.
                not_visible_all, origin_state = (
                    export_visibility.read_source_not_visible_points(
                        annotation_group,
                        run_path=annotation_group_path,
                        reads=reads,
                        store=label_store,
                        rows=spec.source_sample_count,
                        points=int(spec.keypoint_shape[0]),
                        source_zarr=spec.annotation_zarr,
                    )
                )
                success_all = np.asarray(
                    reads.take(
                        spec.success_path,
                        _open_source_array_direct(
                            spec.annotation_zarr, spec.success_path
                        )[:],
                        store=label_store,
                    ),
                    dtype=np.bool_,
                )
                # Told each array read (one set aside for its length too) and
                # each one missing; the crop run only for what the label run
                # did not supply.
                source_refined_row_ids, source_detect_row_index = (
                    resolve_row_identity_arrays(
                        annotation_group,
                        crop_source_group,
                        total_rois=spec.source_sample_count,
                        reads=reads.view(prefix=annotation_group_path, store=label_store),
                        fallback_reads=reads.view(prefix=crop_run_path),
                    )
                )
                for identity_name in ROW_IDENTITY_ARRAYS:
                    reads.mark_per_row(
                        f"{annotation_group_path}/{identity_name}", store=label_store
                    )
                    reads.mark_per_row(f"{crop_run_path}/{identity_name}")
            keypoints = keypoints_all[selected]
            success = success_all[selected]
            if recovered_materialized:
                # The recovered box is retained below as lineage. Its original
                # normalization canvas cannot be proven, so it cannot become a
                # crop-local training box.
                crop_bbox = np.zeros((len(selected), 4), dtype=np.float32)
            elif materialized:
                crop_bbox = _materialized_crop_bbox_norm(
                    bbox_all[selected],
                    reads.take(
                        f"{crop_run_path}/roi_coordinates_full",
                        crop_source_group["roi_coordinates_full"][:],
                        per_row=True,
                    )[selected],
                    roi_h=roi_h,
                    roi_w=roi_w,
                )
            else:
                crop_bbox = _take_crop_or_source_rows(
                    bbox_all,
                    selected,
                    source_detect_row_index=source_detect_row_index,
                    source_sample_count=spec.source_sample_count,
                    source_zarr=spec.source_zarr,
                    array_name=spec.bbox_path,
                )
            local_total = int(spec.sample_count)
            box_only_mask = (
                np.asarray(spec.box_only_selected_mask, dtype=np.bool_)
                if spec.box_only_selected_mask is not None
                else np.zeros(local_total, dtype=np.bool_)
            )
            if box_only_mask.shape[0] != local_total:
                raise ValueError(
                    f"{spec.source_zarr}: box_only mask length mismatch "
                    f"({box_only_mask.shape[0]} != {local_total})."
                )
            full_mask = ~box_only_mask

            keypoints_export = np.asarray(keypoints, dtype=keypoint_dtype).copy()
            pad_top, pad_left = spec.roi_pad_before
            if pad_left:
                finite_x = np.isfinite(keypoints_export[..., 0])
                keypoints_export[..., 0][finite_x] += float(pad_left)
            if pad_top:
                finite_y = np.isfinite(keypoints_export[..., 1])
                keypoints_export[..., 1][finite_y] += float(pad_top)
            # Box-only rows (coordinates 0) and points marked not visible
            # (coordinates NaN) get visibility 0; any other non-finite point
            # of a row that keeps its keypoints refuses the source.
            keypoints_export, visibility_export = (
                export_visibility.export_rows_with_visibility(
                    keypoints_export,
                    marked=not_visible_all[selected],
                    box_only=box_only_mask,
                    source_rows=selected,
                    origin_state=origin_state,
                    source_zarr=spec.annotation_zarr,
                )
            )

            pose_bbox = np.zeros((local_total, 4), dtype=np.float32)
            full_idx = np.where(full_mask)[0]
            if full_idx.size > 0:
                pose_bbox_full = _pose_bbox_from_keypoints_px(
                    keypoints_export[full_idx],
                    roi_h=roi_h,
                    roi_w=roi_w,
                    placed=visibility_export[full_idx] == VISIBILITY_PLACED,
                )
                # A row with a marked point needs a box the trainer can use.
                export_visibility.require_boxes_above_floor(
                    pose_bbox_full,
                    visibility=visibility_export[full_idx],
                    source_rows=selected[full_idx],
                    roi_h=roi_h,
                    roi_w=roi_w,
                    source_zarr=spec.annotation_zarr,
                )
                pose_bbox[full_idx] = pose_bbox_full
            if recovered_materialized:
                crop_bbox = pose_bbox.copy()
            box_only_idx = np.where(box_only_mask)[0]
            if box_only_idx.size > 0:
                crop_bbox_box_only = crop_bbox[box_only_idx]
                if not np.isfinite(crop_bbox_box_only).all():
                    raise ValueError(
                        f"{spec.source_zarr}: box-only rows include non-finite crop bbox values."
                    )
                pose_bbox[box_only_idx] = crop_bbox_box_only

            if spec.frame_indices_path:
                source_sample_row_index = np.asarray(
                    reads.take(
                        spec.frame_indices_path,
                        _open_source_array_direct(
                            spec.source_zarr, spec.frame_indices_path
                        )[:],
                        per_row=True,
                    ),
                    dtype=np.int64,
                )
            else:
                source_sample_row_index = np.arange(
                    spec.source_sample_count, dtype=np.int64
                )
            if source_sample_row_index.shape != (int(spec.source_sample_count),):
                raise ValueError(
                    f"{spec.source_zarr}: frame_indices length mismatch "
                    f"({source_sample_row_index.shape} != ({spec.source_sample_count},))."
                )
            if spec.source_acquisition_frame_index_path is not None:
                source_acquisition_frame_index = np.asarray(
                    reads.take(
                        spec.source_acquisition_frame_index_path,
                        _open_source_array_direct(
                            spec.source_zarr,
                            spec.source_acquisition_frame_index_path,
                        )[:],
                        per_row=True,
                    ),
                    dtype=np.int64,
                )
                if source_acquisition_frame_index.shape != (
                    int(spec.source_sample_count),
                ):
                    raise ValueError(
                        f"{spec.source_zarr}: source_acquisition_frame_index length mismatch "
                        f"({source_acquisition_frame_index.shape} != "
                        f"({spec.source_sample_count},))."
                    )
            elif spec.source_original_frame_map_path is not None:
                # A lookup table indexed by frame, not by crop row: kept whole.
                original_frame_indices = np.asarray(
                    reads.take(
                        spec.source_original_frame_map_path,
                        _open_source_array_direct(
                            spec.source_zarr, spec.source_original_frame_map_path
                        )[:],
                    ),
                    dtype=np.int64,
                )
                if original_frame_indices.ndim != 1:
                    raise ValueError(
                        f"{spec.source_zarr}: {spec.source_original_frame_map_path} must be 1D."
                    )
                if source_sample_row_index.size and (
                    int(source_sample_row_index.min()) < 0
                    or int(source_sample_row_index.max())
                    >= int(original_frame_indices.shape[0])
                ):
                    raise ValueError(
                        f"{spec.source_zarr}: source local frame indices fall outside "
                        f"{spec.source_original_frame_map_path}."
                    )
                source_acquisition_frame_index = original_frame_indices[
                    source_sample_row_index
                ]
            else:
                source_acquisition_frame_index = source_sample_row_index.copy()
            source_sample_row_index = source_sample_row_index[selected]
            source_acquisition_frame_index = source_acquisition_frame_index[selected]

            if spec.detection_source_path:
                detection_source = np.asarray(
                    reads.take(
                        spec.detection_source_path,
                        _open_source_array_direct(
                            spec.source_zarr, spec.detection_source_path
                        )[:],
                        per_row=True,
                    ),
                    dtype=np.int8,
                )
                detection_source = _take_crop_or_source_rows(
                    detection_source,
                    selected,
                    source_detect_row_index=source_detect_row_index,
                    source_sample_count=spec.source_sample_count,
                    source_zarr=spec.source_zarr,
                    array_name=spec.detection_source_path,
                )
            else:
                detection_source = np.zeros(local_total, dtype=np.int8)

            # The crops as the copy reads them, before any padding, in the
            # order of ``selected`` (recorded in source_index/source_roi_idx).
            images_hasher = SourceRowsHasher("images")
            images_hasher.begin(
                spec.roi_path,
                roi_src.dtype,
                (int(selected.shape[0]), *roi_src.shape[1:]),
                rows=ROWS_SELECTED,
            )
            if spec.roi_transform_mode == "pad_to_shape":
                _copy_rows_indexed_with_padding(
                    roi_src,
                    roi_dest,
                    offset,
                    selected,
                    pad_before=spec.roi_pad_before,
                    pad_after=spec.roi_pad_after,
                    batch_size=copy_batch_size,
                    on_copied=_advance_copy,
                    on_source_block=images_hasher.update,
                )
            else:
                _copy_rows_indexed(
                    roi_src,
                    roi_dest,
                    offset,
                    selected,
                    batch_size=copy_batch_size,
                    on_copied=_advance_copy,
                    on_source_block=images_hasher.update,
                )
            images_hasher.end()
            keypoints_dest[offset : offset + local_total] = keypoints_export
            _advance_copy(local_total)
            # Canonical pose bbox for training semantics.
            bbox_dest[offset : offset + local_total] = pose_bbox
            # Crop-stage bbox provenance for audit/debug.
            crop_bbox_dest[offset : offset + local_total] = crop_bbox
            success_dest[offset : offset + local_total] = success
            box_only_dest[offset : offset + local_total] = box_only_mask
            visibility_dest[offset : offset + local_total] = visibility_export
            frame_idx_dest[offset : offset + local_total] = np.arange(
                offset, offset + local_total, dtype=np.int64
            )
            det_source_dest[offset : offset + local_total] = detection_source
            src_dataset_idx_dest[offset : offset + local_total] = int(spec.ordinal)
            if src_frame_idx_dest is not None:
                src_frame_idx_dest[offset : offset + local_total] = (
                    source_sample_row_index
                )
            else:
                assert src_sample_row_index_dest is not None
                assert src_acquisition_frame_index_dest is not None
                src_sample_row_index_dest[offset : offset + local_total] = (
                    source_sample_row_index
                )
                src_acquisition_frame_index_dest[offset : offset + local_total] = (
                    source_acquisition_frame_index
                )
            src_roi_idx_dest[offset : offset + local_total] = selected
            src_refined_row_ids_dest[offset : offset + local_total] = (
                source_refined_row_ids[selected]
            )
            src_detect_row_index_dest[offset : offset + local_total] = (
                source_detect_row_index[selected]
            )
            if materialized_keypoint_row_dest is not None:
                assert materialized_crop_row_dest is not None
                assert materialized_origin_dest is not None
                assert materialized_box_dest is not None
                if materialized:
                    assert spec.materialized_lineage_paths is not None
                    keypoint_rows = np.asarray(
                        reads.take(
                            f"{crop_run_path}/{spec.materialized_lineage_paths['keypoint_row']}",
                            crop_source_group[
                                spec.materialized_lineage_paths["keypoint_row"]
                            ][:],
                            per_row=True,
                        ),
                        dtype=np.int64,
                    )[selected]
                    crop_rows = np.asarray(
                        reads.take(
                            f"{crop_run_path}/{spec.materialized_lineage_paths['crop_row']}",
                            crop_source_group[
                                spec.materialized_lineage_paths["crop_row"]
                            ][:],
                            per_row=True,
                        ),
                        dtype=np.int64,
                    )[selected]
                    origins_xy = np.asarray(
                        reads.take(
                            f"{crop_run_path}/{spec.materialized_lineage_paths['roi_origin']}",
                            crop_source_group[
                                spec.materialized_lineage_paths["roi_origin"]
                            ][:],
                            per_row=True,
                        ),
                        dtype=np.int32,
                    )[selected]
                    identity = np.column_stack(
                        (
                            keypoint_rows,
                            crop_rows,
                            source_sample_row_index,
                            source_acquisition_frame_index,
                        )
                    )
                    if (
                        np.any(identity < 0)
                        or len(np.unique(identity, axis=0)) != local_total
                    ):
                        raise ValueError(
                            f"{spec.source_zarr}: materialized source has invalid or duplicate row identity"
                        )
                    materialized_keypoint_row_dest[offset : offset + local_total] = (
                        keypoint_rows
                    )
                    materialized_crop_row_dest[offset : offset + local_total] = (
                        crop_rows
                    )
                    materialized_origin_dest[offset : offset + local_total] = origins_xy
                    if recovered_materialized:
                        materialized_box_dest[offset : offset + local_total] = np.nan
                        assert recovered_bbox_norm_dest is not None
                        assert recovered_pose_merged_row_dest is not None
                        assert recovered_detect_merged_row_dest is not None
                        recovered_bbox_norm_dest[offset : offset + local_total] = (
                            bbox_all[selected]
                        )
                        recovered_pose_merged_row_dest[
                            offset : offset + local_total
                        ] = np.asarray(
                            reads.take(
                                f"{crop_run_path}/{spec.materialized_lineage_paths['pose_merged_row']}",
                                crop_source_group[
                                    spec.materialized_lineage_paths["pose_merged_row"]
                                ][:],
                                per_row=True,
                            ),
                            dtype=np.int64,
                        )[selected]
                        recovered_detect_merged_row_dest[
                            offset : offset + local_total
                        ] = np.asarray(
                            reads.take(
                                f"{crop_run_path}/{spec.materialized_lineage_paths['detect_merged_row']}",
                                crop_source_group[
                                    spec.materialized_lineage_paths["detect_merged_row"]
                                ][:],
                                per_row=True,
                            ),
                            dtype=np.int64,
                        )[selected]
                    else:
                        materialized_box_dest[offset : offset + local_total] = bbox_all[
                            selected
                        ]
                        if recovered_bbox_norm_dest is not None:
                            assert recovered_pose_merged_row_dest is not None
                            assert recovered_detect_merged_row_dest is not None
                            recovered_bbox_norm_dest[
                                offset : offset + local_total
                            ] = np.nan
                            recovered_pose_merged_row_dest[
                                offset : offset + local_total
                            ] = -1
                            recovered_detect_merged_row_dest[
                                offset : offset + local_total
                            ] = -1
                else:
                    materialized_keypoint_row_dest[offset : offset + local_total] = -1
                    materialized_crop_row_dest[offset : offset + local_total] = -1
                    materialized_origin_dest[offset : offset + local_total] = -1
                    materialized_box_dest[offset : offset + local_total] = np.nan
                    if recovered_bbox_norm_dest is not None:
                        assert recovered_pose_merged_row_dest is not None
                        assert recovered_detect_merged_row_dest is not None
                        recovered_bbox_norm_dest[offset : offset + local_total] = np.nan
                        recovered_pose_merged_row_dest[offset : offset + local_total] = -1
                        recovered_detect_merged_row_dest[offset : offset + local_total] = -1
            incomplete_detection_lineage_rows += int(
                np.count_nonzero(
                    (source_refined_row_ids[selected] < 0)
                    & (source_detect_row_index[selected] < 0)
                )
            )

            total_successful += int(success.sum())
            keypoint_supervision_counts["box_only"] += int(np.sum(box_only_mask))
            keypoint_supervision_counts["full"] += int(np.sum(full_mask))
            uniques, counts = np.unique(detection_source, return_counts=True)
            for value, count in zip(uniques.tolist(), counts.tolist()):
                key = str(int(value))
                detection_source_counts[key] = detection_source_counts.get(
                    key, 0
                ) + int(count)
            row_gate_counts[spec.row_gate_policy] = row_gate_counts.get(
                spec.row_gate_policy, 0
            ) + int(local_total)
            source_digest_records.append(
                source_digests.keypoint_source_record(
                    source_index=int(spec.ordinal),
                    dataset_id=spec.dataset_id,
                    reads=reads,
                    images=images_hasher,
                    selected=selected,
                    source_row_count=spec.source_sample_count,
                    extra={
                        "source_kind": spec.source_kind,
                        "row_gate_policy": spec.row_gate_policy,
                    },
                )
            )

            offset += local_total
    finally:
        if copy_progress is not None:
            copy_progress.stop()

    total_failed = int(total_samples - total_successful)
    for split_name, split_values in (
        ("train_indices", train_idx),
        ("val_indices", val_idx),
        ("test_indices", test_idx),
    ):
        if (
            split_name == "test_indices"
            and split_values.size == 0
            and storage_plans is None
        ):
            continue
        split_array = _create_numeric_array(
            split_group,
            name=split_name,
            path=f"splits/{split_name}",
            shape=tuple(split_values.shape),
            dtype=split_values.dtype,
            chunks=(max(1, min(8192, split_values.shape[0] or 1)),),
        )
        if split_values.size:
            split_array[:] = split_values

    _write_string_array(
        source_index_group,
        "source_dataset_id",
        [spec.dataset_id for spec in source_specs],
    )
    _write_string_array(
        source_index_group,
        "source_zarr_path",
        [str(spec.source_zarr) for spec in source_specs],
    )
    _write_string_array(
        source_index_group,
        "source_annotation_zarr_path",
        [str(spec.annotation_zarr) for spec in source_specs],
    )
    if has_materialized_sources:
        _write_string_array(
            source_index_group,
            "source_kind",
            [spec.source_kind for spec in source_specs],
        )
        _write_string_array(
            source_index_group,
            "source_materialized_binding_json",
            [
                json.dumps(
                    spec.materialized_source_binding,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if spec.materialized_source_binding is not None
                else "null"
                for spec in source_specs
            ],
        )
        source_index_group.attrs["materialized_pose_source_contract"] = {
            "schema_id": "palette.merged_materialized_pose_source_lineage",
            "schema_version": 2 if has_recovered_sources else 1,
            "source_row_arrays": {
                "keypoint": "source_index/source_keypoint_row_id",
                "crop": "source_index/source_crop_row_id",
                "training_frame": "source_index/source_sample_row_index",
                "acquisition_frame": "source_index/source_acquisition_frame_index",
                "roi_origin": "source_index/source_roi_origin_xy",
                "detector_box": "source_index/source_bbox_img_xyxy",
                **(
                    {
                        "normalized_detector_box": "source_index/source_bbox_norm_coords",
                        "pose_merged_row": "source_index/source_pose_merged_row",
                        "detect_merged_row": "source_index/source_detect_merged_row",
                    }
                    if has_recovered_sources
                    else {}
                ),
            },
            "legacy_row_sentinel": -1,
            **(
                {
                    "origin_coordinates_by_source_kind": {
                        "materialized_pose_crop": "full_sensor_xy",
                        "recovered_pose_crop": "recovered_pose_roi_512_xy",
                    },
                    "box_coordinates_by_source_kind": {
                        "materialized_pose_crop": "full_sensor_xyxy",
                        "recovered_pose_crop": (
                            "normalized_xywh_unknown_source_canvas_lineage_only"
                        ),
                    },
                }
                if has_recovered_sources
                else {"source_box_coordinates": "full_sensor_xyxy"}
            ),
        }
    _write_string_array(
        source_index_group,
        "source_roi_transform_json",
        [
            json.dumps(
                {
                    "schema_id": "palette.training_roi_transform",
                    "schema_version": 1,
                    "mode": spec.roi_transform_mode,
                    "source_shape": list(spec.roi_shape),
                    "output_shape": list(spec.roi_output_shape),
                    "pad_before_yx": list(spec.roi_pad_before),
                    "pad_after_yx": list(spec.roi_pad_after),
                    "padding_value": 0,
                    "keypoint_translation_xy": [
                        spec.roi_pad_before[1],
                        spec.roi_pad_before[0],
                    ],
                    "resize_applied": False,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            for spec in source_specs
        ],
    )
    if storage_plans is not None:
        missing_groups = [
            spec.dataset_id
            for spec in source_specs
            if not spec.leakage_group_id or not spec.leakage_group_source
        ]
        if missing_groups:
            raise ValueError(
                "Merged keypoint training v3 requires leakage-group metadata for every "
                f"source; missing={missing_groups!r}."
            )
        _write_string_array(
            source_index_group,
            "source_frame_mapping_json",
            [
                json.dumps(
                    {
                        "schema_id": "palette.training_source_frame_mapping",
                        "schema_version": 1,
                        "recording_id": spec.recording_id,
                        "source_sample_row_index_path": spec.frame_indices_path
                        or "implicit_source_row_order",
                        "source_acquisition_frame_index_path": (
                            spec.source_acquisition_frame_index_path
                            or spec.source_original_frame_map_path
                            or "identity_fallback"
                        ),
                        "mapping_method": spec.frame_mapping_method,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                for spec in source_specs
            ],
        )
        _write_string_array(
            source_index_group,
            "leakage_group_id",
            [str(spec.leakage_group_id) for spec in source_specs],
        )
        _write_string_array(
            source_index_group,
            "leakage_group_source",
            [str(spec.leakage_group_source) for spec in source_specs],
        )
    source_index_group.attrs.update(
        {
            "mapping_version": 3 if storage_plans is not None else 2,
            "source_count": int(len(source_specs)),
            "roi_transform_contract": "palette.training_roi_transform.v1",
            **(
                {
                    "frame_mapping_contract": "palette.training_source_frame_mapping.v1",
                    "source_sample_row_index_semantics": (
                        "per-source row identity declared in source_frame_mapping_json"
                        if has_recovered_sources
                        else "frame index in the source training archive local frame domain"
                    ),
                    "source_acquisition_frame_index_semantics": (
                        "per-source frame identity declared in source_frame_mapping_json"
                        if has_recovered_sources
                        else "frame index in the original acquisition-camera frame domain"
                    ),
                    "leakage_group_contract": "subject_then_acquisition_then_recording_v1",
                }
                if storage_plans is not None
                else {}
            ),
        }
    )

    crop_group.attrs.update(
        {
            "detection_source_type": source_type,
            "source_type_resolved_counts": dict(source_type_counts),
            "includes_interpolated": bool(np.sum(det_source_dest[:] != 0) > 0),
            "n_real_detections": int(np.sum(det_source_dest[:] == 0)),
            "n_interpolated_detections": int(np.sum(det_source_dest[:] != 0)),
            "source_count": int(len(source_specs)),
            "bbox_norm_coords_semantics": "pose_xywhn_with_box_only_crop_fallback",
            "crop_bbox_norm_coords_semantics": (
                "per_source_kind_declared"
                if has_recovered_sources
                else "source_box_intersection_with_materialized_crop_xywhn"
                if has_materialized_sources
                else "crop_stage_provenance_xywhn"
            ),
            **(
                {
                    "crop_bbox_norm_coords_semantics_by_source_kind": {
                        "materialized_pose_crop": (
                            "source_box_intersection_with_materialized_crop_xywhn"
                        ),
                        "recovered_pose_crop": (
                            "pose_keypoint_envelope_xywhn_because_source_box_canvas_is_unrecoverable"
                        ),
                    }
                }
                if has_recovered_sources
                else {}
            ),
        }
    )
    keypoint_group.attrs.update(
        {
            "method": "merged_export",
            "source_crop_run": run_name,
            "keypoint_labels": keypoint_labels,
            "keypoint_skeleton": merged_skeleton,
            "skeleton_id": merged_skeleton_id,
            "kpt_shape": list(merged_kpt_shape)
            if merged_kpt_shape is not None
            else None,
            "pose_schema": {
                "skeleton_id": merged_skeleton_id,
                "kpt_shape": list(merged_kpt_shape)
                if merged_kpt_shape is not None
                else None,
                "keypoint_labels": keypoint_labels,
                "skeleton": merged_skeleton,
            },
            "skeleton_signature": merged_skeleton_signature,
            "keypoints_processed": int(total_samples),
            "success_rate": (
                (float(total_successful) / float(total_samples))
                if total_samples > 0
                else 0.0
            ),
            "row_gate_policy": (
                next(iter(row_gate_counts.keys()))
                if len(row_gate_counts) == 1
                else "mixed"
            ),
            "row_gate_applied": True,
            "row_gate_counts": dict(row_gate_counts),
            "keypoint_supervision_counts": dict(keypoint_supervision_counts),
            "keypoint_box_only_semantics": {
                "false": "full_keypoint_supervision",
                "true": "box_only_no_keypoint_coordinates",
            },
            "keypoint_visibility_semantics": dict(KEYPOINT_VISIBILITY_SEMANTICS),
        }
    )

    training_export = {
        "schema_version": "2.0.0",
        "task": "pose",
        "set_id": manifest_payload.get("set_id"),
        "set_name": manifest_payload.get("set_name"),
        "set_version": manifest_payload.get("set_version"),
        "source_type_requested": requested_source_type,
        "source_type_resolved": source_type,
        "source_type_resolved_counts": dict(source_type_counts),
        "input_format": input_format,
        "created_at_utc": _utc_now(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "query_filter": manifest_payload.get("query_filter"),
        "invocation": invocation,
        "source_dataset_ids": [spec.dataset_id for spec in source_specs],
        "source_zarr_paths": [str(spec.source_zarr) for spec in source_specs],
        "source_annotation_zarr_paths": [
            str(spec.annotation_zarr) for spec in source_specs
        ],
        **(
            {
                "materialized_pose_source_contract": {
                    "schema_id": "palette.merged_materialized_pose_source_lineage",
                    "schema_version": 2 if has_recovered_sources else 1,
                    "all_keypoints_visible_required": True,
                    "source_kinds": [spec.source_kind for spec in source_specs],
                    "source_binding_array": "source_index/source_materialized_binding_json",
                    "source_keypoint_visibility": "all_2_verified_at_export",
                    **(
                        {
                            "partial_visibility_rows": "excluded_at_source_preflight",
                            "recovered_geometry": {
                                "sensor_pixel_origin_available": False,
                                "source_origin_coordinates": (
                                    "recovered_pose_roi_512_xy"
                                ),
                                "source_normalized_detector_box": (
                                    "lineage_only_unknown_source_canvas"
                                ),
                                "trainer_crop_bbox": "pose_keypoint_envelope_xywhn",
                            },
                        }
                        if has_recovered_sources
                        else {}
                    ),
                }
            }
            if has_materialized_sources
            else {}
        ),
        "skeleton_id": merged_skeleton_id,
        "kpt_shape": list(merged_kpt_shape) if merged_kpt_shape is not None else None,
        "keypoint_labels": keypoint_labels,
        "skeleton": merged_skeleton,
        "pose_schema": {
            "skeleton_id": merged_skeleton_id,
            "kpt_shape": list(merged_kpt_shape)
            if merged_kpt_shape is not None
            else None,
            "keypoint_labels": keypoint_labels,
            "skeleton": merged_skeleton,
        },
        "skeleton_signature": merged_skeleton_signature,
        "source_skeleton_signatures": [
            {
                "dataset_id": spec.dataset_id,
                "skeleton_id": spec.skeleton_id,
                "kpt_shape": list(spec.kpt_shape)
                if spec.kpt_shape is not None
                else None,
                "skeleton": [list(edge) for edge in spec.skeleton],
                "signature": spec.skeleton_signature,
                "zarr_path": str(spec.source_zarr),
            }
            for spec in source_specs
        ],
        "row_gate": {
            "requested_policy": row_gate_policy,
            "applied_policy": (
                next(iter(row_gate_counts.keys()))
                if len(row_gate_counts) == 1
                else "mixed"
            ),
            "per_policy_counts": dict(row_gate_counts),
        },
        "lineage_policy": {
            "schema_id": "palette.pose_only_incomplete_detection_lineage_policy",
            "schema_version": 1,
            "intended_use": "pose_only_training",
            "incomplete_detection_lineage_rows": int(incomplete_detection_lineage_rows),
            "fallback_identity": (
                "recording_id+source_acquisition_frame_index+source_roi_idx"
            ),
            "permitted": ["pose_training", "pose_evaluation"],
            "prohibited": [
                "joint_detection_pose_training",
                "detection_edit_propagation",
                "complete_detection_lineage_claims",
            ],
        },
        "keypoint_supervision_counts": dict(keypoint_supervision_counts),
        "keypoint_dtype": {
            "policy": str(keypoint_dtype_policy),
            "output_dtype": str(keypoint_dtype),
            "per_source": [
                {
                    "dataset_id": spec.dataset_id,
                    "source_dtype": str(spec.keypoint_dtype),
                    "output_dtype": str(spec.keypoint_output_dtype),
                    "transform": spec.keypoint_dtype_transform,
                    "max_abs_round_trip_error": keypoint_cast_max_abs_error[
                        spec.dataset_id
                    ],
                }
                for spec in source_specs
            ],
        },
        "roi_transform": {
            "mode": str(roi_transform_mode),
            "target_roi_hw": list(target_roi_hw) if target_roi_hw is not None else None,
            "padding_value": 0,
            "resize_applied": False,
            "per_source_array": "source_index/source_roi_transform_json",
        },
        "storage": (
            storage_plan_manifest(storage_plans)
            if storage_plans is not None
            else {
                "schema_id": LEGACY_SCHEMA_ID,
                # 2: the export carries keypoints_runs/<run>/keypoint_visibility.
                "schema_version": LEGACY_SCHEMA_VERSION,
                "profile_id": "legacy_per_array_chunks",
            }
        ),
        "split": {
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio) if test_ratio > 0.0 else None,
            "seed": int(seed),
            "strategy": split_strategy,
            "unit": split_unit,
            "leakage_group_contract": (
                "subject_then_acquisition_then_recording_v1"
                if split_unit == "leakage_group"
                else None
            ),
        },
        # What was read from each source, digested as it was read; no schema
        # version bump (fisheye.shared.training_export_source_digest).
        SOURCE_RUN_DIGESTS_KEY: build_source_run_digests(
            source_digest_records, export_tool=source_digests.EXPORT_TOOL
        ),
    }
    # Written only when a source left rows out because their crop pixels have
    # no named format, so other exports are unchanged.
    rows_left_out_records = [
        dict(spec.rows_left_out) for spec in source_specs if spec.rows_left_out is not None
    ]
    if rows_left_out_records:
        training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY] = rows_left_out_records
    if has_materialized_sources:
        training_export["logical_dataset_hash"] = {
            "schema_id": "palette.logical_materialized_pose_training_dataset",
            "schema_version": 2 if has_recovered_sources else 1,
            "algorithm": "sha256",
            "digest": _logical_materialized_pose_dataset_sha256(
                out_root,
                run_name=run_name,
                manifest_sha256=training_export["manifest_sha256"],
                skeleton_id=str(merged_skeleton_id),
                labels=keypoint_labels,
                lineage_schema_version=2 if has_recovered_sources else 1,
            ),
        }
    out_root.attrs.update(
        {
            "zarr_purpose": "training",
            "training_export": training_export,
            **(
                {
                    "session_uuid": str(merged_dataset_id),
                    "session_id": str(merged_dataset_id),
                }
                if merged_dataset_id
                else {}
            ),
        }
    )

    split_group.attrs.update(
        {
            "split_mode": "fixed_indices",
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio) if test_ratio > 0.0 else None,
            "seed": int(seed),
            "strategy": split_strategy,
            "unit": split_unit,
            "created_at_utc": _utc_now(),
        }
    )
    run_provenance = build_writer_run_provenance(
        command="fisheye.utils.export_keypoint_training_zarr",
        params=training_export,
        input_run_ids={
            "source_dataset_ids": [spec.dataset_id for spec in source_specs],
            "source_zarr_paths": [str(spec.source_zarr) for spec in source_specs],
            "source_crop_runs": [spec.source_crop_run for spec in source_specs],
            "keypoint_runs": [spec.keypoint_run for spec in source_specs],
        },
    )
    mark_run_complete(
        crop_group,
        parent_group=crop_parent,
        run_name=run_name,
        run_provenance=run_provenance,
    )
    mark_run_complete(
        keypoint_group,
        parent_group=keypoint_parent,
        run_name=run_name,
        run_provenance=run_provenance,
    )

    return PoseMergeResult(
        run_name=run_name,
        total_samples=total_samples,
        total_successful=total_successful,
        total_failed=total_failed,
        detection_source_counts=detection_source_counts,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        source_specs=source_specs,
        input_format=input_format,
        source_type=source_type,
        source_type_counts=dict(source_type_counts),
        keypoint_shape=keypoint_shape,
        keypoint_labels=keypoint_labels,
        skeleton=merged_skeleton,
        skeleton_id=merged_skeleton_id,
        kpt_shape=merged_kpt_shape,
        skeleton_signature=merged_skeleton_signature,
        row_gate_policy=(
            next(iter(row_gate_counts.keys())) if len(row_gate_counts) == 1 else "mixed"
        ),
        row_gate_counts=row_gate_counts,
        keypoint_supervision_counts=dict(keypoint_supervision_counts),
        split_strategy=split_strategy,
        split_unit=split_unit,
        roi_transform_mode=str(roi_transform_mode),
        target_roi_hw=target_roi_hw,
        storage_plans=storage_plans,
        keypoint_dtype_policy=str(keypoint_dtype_policy),
        keypoint_cast_max_abs_error=dict(keypoint_cast_max_abs_error),
    )


def _require_bounded_node_local_scratch(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Merged training publication scratch root not found: {resolved}"
        )
    if resolved in {
        Path("/").resolve(),
        Path("/tmp").resolve(),
        Path("/scratch").resolve(),
    } or str(resolved).startswith(("/groups/", "/nrs/")):
        raise ValueError(
            "Merged training publication scratch must be a bounded node-local path."
        )
    return resolved


def _publish_immutable_merged(
    *,
    scratch_root: Path,
    manifest_payload: Dict[str, Any],
    manifest_path: Path,
    out_zarr: Path,
    merged_dataset_id: Optional[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    copy_batch_size: int,
    row_gate_policy: str,
    invocation: Dict[str, Any],
    roi_transform_mode: str,
    target_roi_hw: Optional[Tuple[int, int]],
    split_unit: str,
    keypoint_dtype_policy: str = "strict",
) -> PoseMergeResult:
    """Build, seal, and atomically publish one immutable merged training artifact."""

    if str(split_unit).strip().lower() != "leakage_group":
        raise ValueError(
            "Immutable merged keypoint training v3 requires --split-unit leakage_group."
        )
    scratch = _require_bounded_node_local_scratch(scratch_root)
    target = out_zarr.expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"Immutable merged training destination exists: {target}")
    source_manifest = manifest_path.expanduser().resolve()
    source_manifest_sha256 = _sha256(source_manifest)
    published_source_manifest = target.with_name(f"{target.stem}.source_manifest.json")

    with tempfile.TemporaryDirectory(
        prefix="palette-keypoint-merge-v3-", dir=str(scratch)
    ) as temporary:
        local = Path(temporary) / "candidate.zarr"
        result = _export_merged(
            manifest_payload=manifest_payload,
            manifest_path=manifest_path,
            out_zarr=local,
            merged_dataset_id=merged_dataset_id,
            overwrite=False,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            copy_batch_size=copy_batch_size,
            row_gate_policy=row_gate_policy,
            invocation=invocation,
            roi_transform_mode=roi_transform_mode,
            target_roi_hw=target_roi_hw,
            split_unit=split_unit,
            use_storage_contract_v2=True,
            keypoint_dtype_policy=keypoint_dtype_policy,
        )
        validation = validate_merged_keypoint_training_zarr(
            local,
            expected_input_format=result.input_format,
            expected_total_samples=result.total_samples,
        )
        if result.storage_plans is None:
            raise RuntimeError(
                "Immutable merged publication did not resolve storage plans."
            )
        storage_errors = validate_merged_keypoint_training_storage(
            local,
            plans=result.storage_plans,
        )
        if storage_errors:
            raise ValueError(
                "Merged keypoint training storage validation failed:\n- "
                + "\n- ".join(storage_errors)
            )
        publication_validation = dict(validation)
        publication_validation.pop("zarr_path", None)
        publication_validation["published_zarr_path"] = str(target)
        local_root = open_zarr_group_direct(local, mode="a")
        local_root.attrs.update(
            {
                "training_artifact_status": "complete",
                "training_artifact_mutability": "immutable",
                "stage_selector_eligible": False,
                "registry_activation": "deferred",
                "immutable_training_publication": {
                    "schema_id": "palette.immutable_merged_keypoint_training_publication",
                    "schema_version": 2,
                    "policy": "node_local_build_then_manifest_and_checked_hidden_sibling_rename_v2",
                    "manifest_path": str(published_source_manifest),
                    "manifest_sha256": source_manifest_sha256,
                    "task": "keypoints",
                    "source_count": int(len(result.source_specs)),
                    "sample_count": int(result.total_samples),
                    "split_strategy": result.split_strategy,
                    "split_unit": result.split_unit,
                    "roi_transform_mode": result.roi_transform_mode,
                    "target_roi_hw": (
                        list(result.target_roi_hw)
                        if result.target_roi_hw is not None
                        else None
                    ),
                    "validation": publication_validation,
                    "stage_selector_eligible": False,
                    "registry_activation": "deferred",
                },
            }
        )
        consolidate_metadata_capture_expected_warnings(local)
        for subtree in ("crop_runs", "keypoints_runs", "splits", "source_index"):
            validate_direct_consolidated_subtree(local, subtree_path=subtree)
        zarr.open_group(str(local), mode="r", use_consolidated=True)
        local_inventory = tree_inventory(local, hash_content=True)

        target.parent.mkdir(parents=True, exist_ok=True)
        hidden = target.with_name(
            f".{target.name}.publish_tmp.{os.getpid()}.{uuid.uuid4().hex}"
        )
        hidden_manifest = published_source_manifest.with_name(
            f".{published_source_manifest.name}.publish_tmp."
            f"{os.getpid()}.{uuid.uuid4().hex}"
        )
        with archive_metadata_publication_lock(target):
            if target.exists() or hidden.exists():
                raise FileExistsError(
                    f"Immutable merged training target became occupied: {target}"
                )
            manifest_created = False
            try:
                if source_manifest != published_source_manifest:
                    if published_source_manifest.exists() or hidden_manifest.exists():
                        raise FileExistsError(
                            "Immutable merged training source-manifest destination "
                            f"exists: {published_source_manifest}"
                        )
                    shutil.copy2(source_manifest, hidden_manifest)
                    if _sha256(hidden_manifest) != source_manifest_sha256:
                        raise RuntimeError(
                            "Published source-manifest copy differs from its input."
                        )
                    os.replace(hidden_manifest, published_source_manifest)
                    manifest_created = True
                elif _sha256(published_source_manifest) != source_manifest_sha256:
                    raise RuntimeError(
                        "Published source manifest changed during publication."
                    )
                shutil.copytree(local, hidden)
                if tree_inventory(hidden, hash_content=True) != local_inventory:
                    raise RuntimeError(
                        "Published merged training copy differs from node-local candidate."
                    )
                validate_merged_keypoint_training_zarr(
                    hidden,
                    expected_input_format=result.input_format,
                    expected_total_samples=result.total_samples,
                )
                storage_errors = validate_merged_keypoint_training_storage(
                    hidden,
                    plans=result.storage_plans,
                )
                if storage_errors:
                    raise ValueError(
                        "Published merged keypoint storage validation failed:\n- "
                        + "\n- ".join(storage_errors)
                    )
                for subtree in (
                    "crop_runs",
                    "keypoints_runs",
                    "splits",
                    "source_index",
                ):
                    validate_direct_consolidated_subtree(hidden, subtree_path=subtree)
                if target.exists():
                    raise FileExistsError(
                        f"Immutable merged training target appeared: {target}"
                    )
                os.replace(hidden, target)
            except Exception:
                if hidden.exists():
                    shutil.rmtree(hidden)
                if hidden_manifest.exists():
                    hidden_manifest.unlink()
                if manifest_created and published_source_manifest.exists():
                    published_source_manifest.unlink()
                raise

    validate_merged_keypoint_training_zarr(
        target,
        expected_input_format=result.input_format,
        expected_total_samples=result.total_samples,
    )
    zarr.open_group(str(target), mode="r", use_consolidated=True)
    return result


def validate_merged_keypoint_training_zarr(
    zarr_path: Path,
    *,
    expected_input_format: Optional[str] = None,
    expected_total_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate merged keypoint-training Zarr layout and trainer-facing invariants."""
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    errors: List[str] = []

    if str(root.attrs.get("zarr_purpose", "")).strip().lower() != "training":
        errors.append("root attr zarr_purpose must be 'training'.")
    for group_name in ("crop_runs", "keypoints_runs", "splits", "source_index"):
        if group_name not in root:
            errors.append(f"missing group {group_name}.")
    if errors:
        raise ValueError(
            "Merged keypoint zarr validation failed:\n- " + "\n- ".join(errors)
        )

    crop_parent = root["crop_runs"]
    keypoint_parent = root["keypoints_runs"]

    crop_latest = _as_text(crop_parent.attrs.get("latest"))
    keypoint_latest = _as_text(keypoint_parent.attrs.get("latest"))
    if not crop_latest or crop_latest not in crop_parent:
        errors.append("crop_runs/latest missing or points to a non-existent run.")
    if not keypoint_latest or keypoint_latest not in keypoint_parent:
        errors.append("keypoints_runs/latest missing or points to a non-existent run.")
    if errors:
        raise ValueError(
            "Merged keypoint zarr validation failed:\n- " + "\n- ".join(errors)
        )

    crop = crop_parent[str(crop_latest)]
    kp = keypoint_parent[str(keypoint_latest)]
    required_crop_arrays = (
        "roi_images",
        "bbox_norm_coords",
        "crop_bbox_norm_coords",
        "frame_indices",
        "detection_source",
    )
    for name in required_crop_arrays:
        if name not in crop:
            errors.append(f"missing required array crop_runs/{crop_latest}/{name}.")
    required_kp_arrays = ("keypoints_roi", "detection_success")
    for name in required_kp_arrays:
        if name not in kp:
            errors.append(
                f"missing required array keypoints_runs/{keypoint_latest}/{name}."
            )
    if errors:
        raise ValueError(
            "Merged keypoint zarr validation failed:\n- " + "\n- ".join(errors)
        )

    roi = np.asarray(crop["roi_images"][:])
    bbox = np.asarray(crop["bbox_norm_coords"][:])
    crop_bbox = np.asarray(crop["crop_bbox_norm_coords"][:])
    frame_indices = np.asarray(crop["frame_indices"][:])
    detection_source = np.asarray(crop["detection_source"][:])
    keypoints = np.asarray(kp["keypoints_roi"][:])
    detection_success = np.asarray(kp["detection_success"][:])
    keypoint_box_only = (
        np.asarray(kp["keypoint_box_only"][:], dtype=np.bool_)
        if "keypoint_box_only" in kp
        else np.zeros(int(keypoints.shape[0]), dtype=np.bool_)
    )

    if roi.ndim < 3:
        errors.append(f"roi_images must have shape (N, ...), got {tuple(roi.shape)}.")
    total_samples = int(roi.shape[0]) if roi.ndim >= 1 else 0

    training_export = root.attrs.get("training_export")
    storage_declaration = (
        training_export.get("storage")
        if isinstance(training_export, Mapping)
        and isinstance(training_export.get("storage"), Mapping)
        else {}
    )
    is_v3 = (
        storage_declaration.get("schema_id") == "palette.merged_keypoint_training"
        and int(storage_declaration.get("schema_version") or 0) >= 3
    )
    # A set written under a storage version newer than this code knows is not
    # validated on a guess of what that version holds.
    newer_version = newer_storage_version_problem(storage_declaration)
    if newer_version is not None:
        raise ValueError(
            f"Merged keypoint zarr validation failed:\n- {newer_version}"
        )
    train_input_format = expected_input_format
    if train_input_format is None:
        if isinstance(training_export, dict):
            train_input_format = _as_text(training_export.get("input_format"))
    if train_input_format:
        train_input_format = train_input_format.strip().lower()
        if train_input_format not in {"gray", "rgb"}:
            errors.append(f"Unsupported expected input format '{train_input_format}'.")
        elif train_input_format == "rgb":
            if roi.ndim != 4 or int(roi.shape[-1]) != 3:
                errors.append("roi_images must be (N,H,W,3) for rgb input format.")
        elif train_input_format == "gray":
            if roi.ndim == 4 and int(roi.shape[-1]) == 3:
                errors.append("roi_images appears rgb but expected gray input format.")

    if bbox.ndim != 2 or int(bbox.shape[1]) != 4:
        errors.append(
            f"bbox_norm_coords must have shape (N,4), got {tuple(bbox.shape)}."
        )
    if bbox.ndim == 2 and int(bbox.shape[0]) != total_samples:
        errors.append(
            f"bbox_norm_coords length mismatch ({bbox.shape[0]} != {total_samples})."
        )
    if crop_bbox.ndim != 2 or int(crop_bbox.shape[1]) != 4:
        errors.append(
            f"crop_bbox_norm_coords must have shape (N,4), got {tuple(crop_bbox.shape)}."
        )
    if crop_bbox.ndim == 2 and int(crop_bbox.shape[0]) != total_samples:
        errors.append(
            f"crop_bbox_norm_coords length mismatch ({crop_bbox.shape[0]} != {total_samples})."
        )

    if keypoints.ndim != 3 or int(keypoints.shape[2]) != 2:
        errors.append(
            f"keypoints_roi must have shape (N,K,2), got {tuple(keypoints.shape)}."
        )
    if keypoints.ndim == 3 and int(keypoints.shape[0]) != total_samples:
        errors.append(
            f"keypoints_roi length mismatch ({keypoints.shape[0]} != {total_samples})."
        )

    if detection_success.ndim != 1:
        errors.append(
            f"detection_success must be 1D, got ndim={detection_success.ndim}."
        )
    if detection_success.ndim == 1 and int(detection_success.shape[0]) != total_samples:
        errors.append(
            f"detection_success length mismatch ({detection_success.shape[0]} != {total_samples})."
        )
    if keypoint_box_only.ndim != 1:
        errors.append(
            f"keypoint_box_only must be 1D, got ndim={keypoint_box_only.ndim}."
        )
    if keypoint_box_only.ndim == 1 and int(keypoint_box_only.shape[0]) != total_samples:
        errors.append(
            f"keypoint_box_only length mismatch ({keypoint_box_only.shape[0]} != {total_samples})."
        )
    # An export from before the array carries none: every point of a full row
    # is placed. From the storage version that introduced it, it is required.
    keypoint_visibility: Optional[np.ndarray] = None
    if KEYPOINT_VISIBILITY_ARRAY in kp:
        keypoint_visibility = np.asarray(kp[KEYPOINT_VISIBILITY_ARRAY][:])
        errors.extend(
            visibility_errors(
                keypoint_visibility,
                keypoints=keypoints,
                box_only=keypoint_box_only,
                boxes_xywhn=bbox,
                roi_hw=(
                    (int(roi.shape[1]), int(roi.shape[2])) if roi.ndim >= 3 else None
                ),
            )
        )
    elif storage_requires_visibility(storage_declaration):
        errors.append(
            f"missing required array keypoints_runs/{keypoint_latest}/"
            f"{KEYPOINT_VISIBILITY_ARRAY} for storage "
            f"{storage_declaration.get('schema_id')} version "
            f"{storage_declaration.get('schema_version')}."
        )

    if frame_indices.ndim != 1:
        errors.append(f"frame_indices must be 1D, got ndim={frame_indices.ndim}.")
    if frame_indices.ndim == 1 and int(frame_indices.shape[0]) != total_samples:
        errors.append(
            f"frame_indices length mismatch ({frame_indices.shape[0]} != {total_samples})."
        )
    if frame_indices.ndim == 1 and np.issubdtype(frame_indices.dtype, np.integer):
        expected_local = np.arange(total_samples, dtype=np.int64)
        if not np.array_equal(
            frame_indices.astype(np.int64, copy=False), expected_local
        ):
            errors.append("frame_indices must be local 0..N-1 indexing.")
    elif frame_indices.ndim == 1:
        errors.append(
            f"frame_indices must be integer dtype, got {frame_indices.dtype}."
        )

    if detection_source.ndim != 1:
        errors.append(f"detection_source must be 1D, got ndim={detection_source.ndim}.")
    if detection_source.ndim == 1 and int(detection_source.shape[0]) != total_samples:
        errors.append(
            f"detection_source length mismatch ({detection_source.shape[0]} != {total_samples})."
        )
    if detection_source.ndim == 1 and np.issubdtype(detection_source.dtype, np.integer):
        unique_codes = np.unique(detection_source.astype(np.int64, copy=False))
        invalid_codes = [
            int(code) for code in unique_codes.tolist() if int(code) not in (0, 1)
        ]
        if invalid_codes:
            errors.append(
                f"detection_source contains invalid codes: {sorted(set(invalid_codes))}."
            )
    elif detection_source.ndim == 1:
        errors.append(
            f"detection_source must be integer dtype, got {detection_source.dtype}."
        )

    if (
        expected_total_samples is not None
        and int(expected_total_samples) != total_samples
    ):
        errors.append(
            f"total sample mismatch ({total_samples} != expected {int(expected_total_samples)})."
        )

    merged_skeleton_id: Optional[str] = None
    merged_kpt_shape: Optional[Tuple[int, int]] = None
    merged_skeleton: Optional[Tuple[Tuple[int, int], ...]] = None
    merged_skeleton_signature: Optional[str] = None
    if not isinstance(training_export, dict):
        errors.append(
            "root attr training_export must be an object with skeleton identity metadata."
        )
    else:
        training_export_schema_version = _as_text(training_export.get("schema_version"))
        exact_skeleton_required = training_export_schema_version == "2.0.0"
        if training_export_schema_version not in {None, "1.0.0", "2.0.0"}:
            errors.append(
                "training_export.schema_version must be one of legacy 1.0.0 or exact-skeleton 2.0.0."
            )
        merged_skeleton_id = _as_text(training_export.get("skeleton_id"))
        merged_kpt_shape = _normalize_kpt_shape(training_export.get("kpt_shape"))
        merged_skeleton_signature = _format_skeleton_signature(
            skeleton_id=merged_skeleton_id,
            kpt_shape=merged_kpt_shape,
        )
        if merged_kpt_shape is None:
            errors.append(
                "training_export.kpt_shape missing or invalid (expected [K,D])."
            )
        elif keypoints.ndim == 3 and merged_kpt_shape[0] != int(keypoints.shape[1]):
            errors.append(
                "training_export.kpt_shape/keypoints_roi mismatch "
                f"(kpt_shape={list(merged_kpt_shape)} vs keypoints_roi K={int(keypoints.shape[1])})."
            )

        if merged_kpt_shape is not None and exact_skeleton_required:
            try:
                merged_skeleton = normalize_ordered_skeleton_edges(
                    training_export.get("skeleton"),
                    n_keypoints=int(merged_kpt_shape[0]),
                    field="training_export.skeleton",
                )
            except ValueError as exc:
                errors.append(str(exc))

            pose_schema = training_export.get("pose_schema")
            if not isinstance(pose_schema, Mapping):
                errors.append("training_export.pose_schema must be an exact object.")
            else:
                try:
                    pose_schema_edges = normalize_ordered_skeleton_edges(
                        pose_schema.get("skeleton"),
                        n_keypoints=int(merged_kpt_shape[0]),
                        field="training_export.pose_schema.skeleton",
                    )
                    if (
                        merged_skeleton is not None
                        and pose_schema_edges != merged_skeleton
                    ):
                        errors.append(
                            "training_export.pose_schema.skeleton disagrees with training_export.skeleton."
                        )
                except ValueError as exc:
                    errors.append(str(exc))

            try:
                keypoint_group_edges = normalize_ordered_skeleton_edges(
                    kp.attrs.get("keypoint_skeleton"),
                    n_keypoints=int(merged_kpt_shape[0]),
                    field="keypoints run keypoint_skeleton",
                )
                if (
                    merged_skeleton is not None
                    and keypoint_group_edges != merged_skeleton
                ):
                    errors.append(
                        "keypoints run keypoint_skeleton disagrees with training_export.skeleton."
                    )
            except ValueError as exc:
                errors.append(str(exc))

            keypoint_pose_schema = kp.attrs.get("pose_schema")
            if not isinstance(keypoint_pose_schema, Mapping):
                errors.append("keypoints run pose_schema must be an exact object.")
            else:
                try:
                    keypoint_pose_edges = normalize_ordered_skeleton_edges(
                        keypoint_pose_schema.get("skeleton"),
                        n_keypoints=int(merged_kpt_shape[0]),
                        field="keypoints run pose_schema.skeleton",
                    )
                    if (
                        merged_skeleton is not None
                        and keypoint_pose_edges != merged_skeleton
                    ):
                        errors.append(
                            "keypoints run pose_schema.skeleton disagrees with training_export.skeleton."
                        )
                except ValueError as exc:
                    errors.append(str(exc))

        keypoint_dtype_receipt = training_export.get("keypoint_dtype")
        if isinstance(keypoint_dtype_receipt, dict):
            dtype_policy = _as_text(keypoint_dtype_receipt.get("policy"))
            output_dtype = _as_text(keypoint_dtype_receipt.get("output_dtype"))
            if dtype_policy not in {"strict", "float32_checked"}:
                errors.append("training_export.keypoint_dtype.policy is invalid.")
            if output_dtype != str(keypoints.dtype):
                errors.append(
                    "training_export.keypoint_dtype.output_dtype/keypoints_roi mismatch "
                    f"({output_dtype!r} != {str(keypoints.dtype)!r})."
                )
            raw_dtype_sources = keypoint_dtype_receipt.get("per_source")
            if not isinstance(raw_dtype_sources, list) or not raw_dtype_sources:
                errors.append(
                    "training_export.keypoint_dtype.per_source missing or empty."
                )
            else:
                for idx, raw_dtype_source in enumerate(raw_dtype_sources):
                    if not isinstance(raw_dtype_source, dict):
                        errors.append(
                            f"training_export.keypoint_dtype.per_source[{idx}] must be an object."
                        )
                        continue
                    transform = _as_text(raw_dtype_source.get("transform"))
                    if transform not in {
                        "identity_strict",
                        "identity_float32",
                        "float64_to_float32_checked",
                    }:
                        errors.append(
                            f"training_export.keypoint_dtype.per_source[{idx}].transform is invalid."
                        )
                    try:
                        cast_error = float(
                            raw_dtype_source.get("max_abs_round_trip_error")
                        )
                    except (TypeError, ValueError):
                        errors.append(
                            "training_export.keypoint_dtype.per_source"
                            f"[{idx}].max_abs_round_trip_error must be numeric."
                        )
                    else:
                        if not np.isfinite(cast_error) or cast_error < 0.0:
                            errors.append(
                                "training_export.keypoint_dtype.per_source"
                                f"[{idx}].max_abs_round_trip_error must be finite and non-negative."
                            )
        elif str(training_export.get("schema_version") or "").startswith(("2", "3")):
            errors.append("training_export.keypoint_dtype missing for schema v2/v3.")

        raw_source_signatures = training_export.get("source_skeleton_signatures")
        if not isinstance(raw_source_signatures, list) or not raw_source_signatures:
            errors.append(
                "training_export.source_skeleton_signatures missing or empty."
            )
        else:
            source_signature_members: Dict[str, List[str]] = {}
            source_identity: Optional[Tuple[Optional[str], Tuple[int, int]]] = None
            for idx, raw_entry in enumerate(raw_source_signatures):
                if not isinstance(raw_entry, dict):
                    errors.append(
                        f"training_export.source_skeleton_signatures[{idx}] must be an object."
                    )
                    continue
                entry_dataset_id = (
                    _as_text(raw_entry.get("dataset_id")) or f"entry[{idx}]"
                )
                entry_skeleton_id = _as_text(raw_entry.get("skeleton_id"))
                entry_kpt_shape = _normalize_kpt_shape(raw_entry.get("kpt_shape"))
                if entry_kpt_shape is None:
                    errors.append(
                        f"training_export.source_skeleton_signatures[{idx}] has invalid kpt_shape "
                        f"for dataset '{entry_dataset_id}'."
                    )
                    continue
                entry_identity = (entry_skeleton_id, entry_kpt_shape)
                if exact_skeleton_required:
                    try:
                        entry_skeleton = normalize_ordered_skeleton_edges(
                            raw_entry.get("skeleton"),
                            n_keypoints=int(entry_kpt_shape[0]),
                            field=f"training_export.source_skeleton_signatures[{idx}].skeleton",
                        )
                        if (
                            merged_skeleton is not None
                            and entry_skeleton != merged_skeleton
                        ):
                            errors.append(
                                "training_export source exact ordered skeleton disagrees with merged skeleton "
                                f"for dataset '{entry_dataset_id}'."
                            )
                    except ValueError as exc:
                        errors.append(str(exc))
                entry_signature = _format_skeleton_signature(
                    skeleton_id=entry_skeleton_id,
                    kpt_shape=entry_kpt_shape,
                )
                source_signature_members.setdefault(entry_signature, []).append(
                    entry_dataset_id
                )
                if source_identity is None:
                    source_identity = entry_identity
                elif entry_identity != source_identity:
                    detail = "; ".join(
                        f"{signature}: {', '.join(members)}"
                        for signature, members in sorted(
                            source_signature_members.items()
                        )
                    )
                    errors.append(
                        "Mixed skeleton identities detected in training_export.source_skeleton_signatures: "
                        + detail
                    )
                    break
            if source_identity is not None and merged_kpt_shape is not None:
                merged_identity = (merged_skeleton_id, merged_kpt_shape)
                if source_identity != merged_identity:
                    errors.append(
                        "training_export skeleton identity mismatch between merged metadata and source signatures "
                        f"(merged={_format_skeleton_signature(skeleton_id=merged_identity[0], kpt_shape=merged_identity[1])}, "
                        f"source={_format_skeleton_signature(skeleton_id=source_identity[0], kpt_shape=source_identity[1])})."
                    )

        supervision_counts = training_export.get("keypoint_supervision_counts")
        if isinstance(supervision_counts, dict):
            expected_full = int(np.sum(~keypoint_box_only))
            expected_box_only = int(np.sum(keypoint_box_only))
            if _as_text(supervision_counts.get("full")) is not None:
                try:
                    if int(supervision_counts.get("full")) != expected_full:
                        errors.append(
                            "training_export.keypoint_supervision_counts.full does not match keypoint_box_only."
                        )
                except Exception:
                    errors.append(
                        "training_export.keypoint_supervision_counts.full must be an integer."
                    )
            if _as_text(supervision_counts.get("box_only")) is not None:
                try:
                    if int(supervision_counts.get("box_only")) != expected_box_only:
                        errors.append(
                            "training_export.keypoint_supervision_counts.box_only does not match keypoint_box_only."
                        )
                except Exception:
                    errors.append(
                        "training_export.keypoint_supervision_counts.box_only must be an integer."
                    )

    split_arrays: Dict[str, np.ndarray] = {}
    for name in ("train_indices", "val_indices", "test_indices"):
        path = f"splits/{name}"
        if name == "test_indices" and path not in root:
            split_arrays[name] = np.empty(0, dtype=np.int64)
            continue
        if path not in root:
            errors.append(f"missing required array {path}.")
            continue
        arr = np.asarray(root[path][:])
        if arr.ndim != 1:
            errors.append(f"{path} must be 1D, got ndim={arr.ndim}.")
            continue
        if not np.issubdtype(arr.dtype, np.integer):
            errors.append(f"{path} must be integer dtype, got {arr.dtype}.")
            continue
        arr_i64 = arr.astype(np.int64, copy=False)
        if arr_i64.size > 0:
            min_idx = int(arr_i64.min())
            max_idx = int(arr_i64.max())
            if min_idx < 0 or max_idx >= total_samples:
                errors.append(
                    f"{path} indices out of bounds (min={min_idx}, max={max_idx}, total_samples={total_samples})."
                )
            if np.unique(arr_i64).size != arr_i64.size:
                errors.append(f"{path} contains duplicate indices.")
        split_arrays[name] = arr_i64

    train_idx = split_arrays.get("train_indices", np.empty(0, dtype=np.int64))
    val_idx = split_arrays.get("val_indices", np.empty(0, dtype=np.int64))
    test_idx = split_arrays.get("test_indices", np.empty(0, dtype=np.int64))
    if np.intersect1d(train_idx, val_idx).size > 0:
        errors.append("splits/train_indices overlaps with splits/val_indices.")
    if np.intersect1d(train_idx, test_idx).size > 0:
        errors.append("splits/train_indices overlaps with splits/test_indices.")
    if np.intersect1d(val_idx, test_idx).size > 0:
        errors.append("splits/val_indices overlaps with splits/test_indices.")
    combined = (
        np.concatenate([train_idx, val_idx, test_idx])
        if total_samples > 0
        else np.empty(0, dtype=np.int64)
    )
    if total_samples > 0:
        if combined.size != total_samples:
            errors.append(
                "split coverage mismatch "
                f"(train+val+test={combined.size} but total_samples={total_samples})."
            )
        elif np.unique(combined).size != total_samples:
            errors.append(
                "split coverage must be exact and non-duplicated across split arrays."
            )
    if is_v3 and _as_text(root["splits"].attrs.get("strategy")) != (
        "biological_acquisition_grouped_v1"
    ):
        errors.append(
            "merged keypoint v3 requires biological_acquisition_grouped_v1 splitting."
        )

    src_dataset_idx_path = "source_index/source_dataset_idx"
    src_frame_idx_path = (
        "source_index/source_sample_row_index"
        if is_v3
        else "source_index/source_frame_idx"
    )
    src_acquisition_frame_idx_path = "source_index/source_acquisition_frame_index"
    src_dataset_id_path = "source_index/source_dataset_id"
    src_zarr_path_path = "source_index/source_zarr_path"
    required_source_paths = [
        src_dataset_idx_path,
        src_frame_idx_path,
        src_dataset_id_path,
        src_zarr_path_path,
    ]
    if is_v3:
        required_source_paths.extend(
            [
                src_acquisition_frame_idx_path,
                "source_index/source_frame_mapping_json",
                "source_index/leakage_group_id",
                "source_index/leakage_group_source",
                "source_index/source_refined_row_ids",
                "source_index/source_detect_row_index",
            ]
        )
        if "source_index/source_frame_idx" in root:
            errors.append(
                "merged keypoint v3 forbids ambiguous source_index/source_frame_idx."
            )
    for path in required_source_paths:
        if path not in root:
            errors.append(f"missing required array {path}.")

    # The source index is read only when nothing above failed.
    source_index_read = not errors
    if not errors:
        source_dataset_idx = np.asarray(root[src_dataset_idx_path][:])
        source_frame_idx = np.asarray(root[src_frame_idx_path][:])
        source_acquisition_frame_idx = (
            np.asarray(root[src_acquisition_frame_idx_path][:]) if is_v3 else None
        )
        source_dataset_id = np.asarray(root[src_dataset_id_path][:])
        source_zarr_path = np.asarray(root[src_zarr_path_path][:])

        if source_dataset_idx.ndim != 1 or source_dataset_idx.shape[0] != total_samples:
            errors.append(
                f"{src_dataset_idx_path} must be 1D length N ({total_samples}), got {source_dataset_idx.shape}."
            )
        if source_frame_idx.ndim != 1 or source_frame_idx.shape[0] != total_samples:
            errors.append(
                f"{src_frame_idx_path} must be 1D length N ({total_samples}), got {source_frame_idx.shape}."
            )
        if is_v3 and (
            source_acquisition_frame_idx is None
            or source_acquisition_frame_idx.ndim != 1
            or source_acquisition_frame_idx.shape[0] != total_samples
        ):
            observed_shape = (
                None
                if source_acquisition_frame_idx is None
                else source_acquisition_frame_idx.shape
            )
            errors.append(
                f"{src_acquisition_frame_idx_path} must be 1D length N "
                f"({total_samples}), got {observed_shape}."
            )
        if source_dataset_id.ndim != 1 or source_zarr_path.ndim != 1:
            errors.append(
                "source_index/source_dataset_id and source_index/source_zarr_path must be 1D arrays."
            )
        elif source_dataset_id.shape[0] != source_zarr_path.shape[0]:
            errors.append(
                "source_index/source_dataset_id and source_index/source_zarr_path length mismatch "
                f"({source_dataset_id.shape[0]} != {source_zarr_path.shape[0]})."
            )
        elif total_samples > 0 and source_dataset_id.shape[0] == 0:
            errors.append(
                "source index mapping arrays are empty but dataset has samples."
            )

        if source_dataset_idx.ndim == 1 and np.issubdtype(
            source_dataset_idx.dtype, np.integer
        ):
            source_dataset_idx_i64 = source_dataset_idx.astype(np.int64, copy=False)
            if (
                source_dataset_idx_i64.size > 0
                and int(source_dataset_idx_i64.min()) < 0
            ):
                errors.append(f"{src_dataset_idx_path} contains negative indices.")
            if (
                source_dataset_id.ndim == 1
                and source_dataset_id.shape[0] > 0
                and source_dataset_idx_i64.size > 0
            ):
                max_idx = int(source_dataset_idx_i64.max())
                if max_idx >= int(source_dataset_id.shape[0]):
                    errors.append(
                        f"{src_dataset_idx_path} has value {max_idx} outside mapping length {source_dataset_id.shape[0]}."
                    )
            split_strategy = _as_text(root["splits"].attrs.get("strategy"))
            if split_strategy == "source_dataset_grouped":
                split_source_sets = [
                    set(source_dataset_idx_i64[indices].tolist())
                    for indices in (train_idx, val_idx, test_idx)
                ]
                if split_source_sets[0].intersection(split_source_sets[1]):
                    errors.append(
                        "dataset-grouped train and validation splits share a source dataset."
                    )
                if split_source_sets[0].intersection(split_source_sets[2]):
                    errors.append(
                        "dataset-grouped train and test splits share a source dataset."
                    )
                if split_source_sets[1].intersection(split_source_sets[2]):
                    errors.append(
                        "dataset-grouped validation and test splits share a source dataset."
                    )
            elif split_strategy == "biological_acquisition_grouped_v1":
                leakage_group_ids = np.asarray(
                    root["source_index/leakage_group_id"][:], dtype=object
                )
                leakage_group_sources = np.asarray(
                    root["source_index/leakage_group_source"][:], dtype=object
                )
                if leakage_group_ids.shape != source_dataset_id.shape:
                    errors.append(
                        "source_index/leakage_group_id must have one entry per source dataset."
                    )
                if leakage_group_sources.shape != source_dataset_id.shape:
                    errors.append(
                        "source_index/leakage_group_source must have one entry per source dataset."
                    )
                if leakage_group_ids.shape == source_dataset_id.shape:
                    row_groups = leakage_group_ids[source_dataset_idx_i64]
                    split_group_sets = [
                        set(str(value) for value in row_groups[indices].tolist())
                        for indices in (train_idx, val_idx, test_idx)
                    ]
                    if split_group_sets[0].intersection(split_group_sets[1]):
                        errors.append(
                            "leakage-grouped train and validation splits share a group."
                        )
                    if split_group_sets[0].intersection(split_group_sets[2]):
                        errors.append(
                            "leakage-grouped train and test splits share a group."
                        )
                    if split_group_sets[1].intersection(split_group_sets[2]):
                        errors.append(
                            "leakage-grouped validation and test splits share a group."
                        )
                if leakage_group_sources.shape == source_dataset_id.shape:
                    invalid_sources = sorted(
                        {
                            str(value)
                            for value in leakage_group_sources.tolist()
                            if str(value) not in LEAKAGE_GROUP_SOURCES
                        }
                    )
                    if invalid_sources:
                        errors.append(
                            "source_index/leakage_group_source contains unsupported values: "
                            f"{invalid_sources!r}."
                        )
        else:
            errors.append(f"{src_dataset_idx_path} must be integer dtype.")

        if source_frame_idx.ndim == 1 and np.issubdtype(
            source_frame_idx.dtype, np.integer
        ):
            source_frame_idx_i64 = source_frame_idx.astype(np.int64, copy=False)
            if source_frame_idx_i64.size > 0 and int(source_frame_idx_i64.min()) < 0:
                errors.append(f"{src_frame_idx_path} contains negative indices.")
        else:
            errors.append(f"{src_frame_idx_path} must be integer dtype.")
        if is_v3 and source_acquisition_frame_idx is not None:
            if source_acquisition_frame_idx.ndim == 1 and np.issubdtype(
                source_acquisition_frame_idx.dtype, np.integer
            ):
                acquisition_i64 = source_acquisition_frame_idx.astype(
                    np.int64, copy=False
                )
                if acquisition_i64.size > 0 and int(acquisition_i64.min()) < 0:
                    errors.append(
                        f"{src_acquisition_frame_idx_path} contains negative indices."
                    )
            else:
                errors.append(
                    f"{src_acquisition_frame_idx_path} must be integer dtype."
                )

        if is_v3:
            lineage_policy = training_export.get("lineage_policy")
            if not isinstance(lineage_policy, Mapping):
                errors.append(
                    "training_export.lineage_policy is required for schema v3."
                )
            else:
                expected_lineage_fields = {
                    "schema_id",
                    "schema_version",
                    "intended_use",
                    "incomplete_detection_lineage_rows",
                    "fallback_identity",
                    "permitted",
                    "prohibited",
                }
                if set(lineage_policy) != expected_lineage_fields:
                    errors.append(
                        "training_export.lineage_policy must have the exact v1 field set."
                    )
                if (
                    lineage_policy.get("schema_id")
                    != "palette.pose_only_incomplete_detection_lineage_policy"
                    or lineage_policy.get("schema_version") != 1
                    or lineage_policy.get("intended_use") != "pose_only_training"
                    or lineage_policy.get("fallback_identity")
                    != "recording_id+source_acquisition_frame_index+source_roi_idx"
                    or lineage_policy.get("permitted")
                    != ["pose_training", "pose_evaluation"]
                    or lineage_policy.get("prohibited")
                    != [
                        "joint_detection_pose_training",
                        "detection_edit_propagation",
                        "complete_detection_lineage_claims",
                    ]
                ):
                    errors.append(
                        "training_export.lineage_policy does not match the frozen "
                        "pose-only policy."
                    )
                source_refined = np.asarray(
                    root["source_index/source_refined_row_ids"][:], dtype=np.int64
                )
                source_detect = np.asarray(
                    root["source_index/source_detect_row_index"][:], dtype=np.int64
                )
                observed_incomplete = int(
                    np.count_nonzero((source_refined < 0) & (source_detect < 0))
                )
                try:
                    declared_incomplete = int(
                        lineage_policy.get("incomplete_detection_lineage_rows")
                    )
                except (TypeError, ValueError):
                    errors.append(
                        "training_export.lineage_policy.incomplete_detection_lineage_rows "
                        "must be an integer."
                    )
                else:
                    if declared_incomplete != observed_incomplete:
                        errors.append(
                            "training_export.lineage_policy incomplete-row count does not "
                            "match persisted lineage arrays."
                        )

        for opt_path, require_nonnegative in (
            ("source_index/source_roi_idx", True),
            ("source_index/source_refined_row_ids", False),
            ("source_index/source_detect_row_index", False),
        ):
            if opt_path not in root:
                continue
            opt_arr = np.asarray(root[opt_path][:])
            if opt_arr.ndim != 1 or opt_arr.shape[0] != total_samples:
                errors.append(
                    f"{opt_path} must be 1D length N ({total_samples}), got {opt_arr.shape}."
                )
                continue
            if not np.issubdtype(opt_arr.dtype, np.integer):
                errors.append(f"{opt_path} must be integer dtype, got {opt_arr.dtype}.")
                continue
            opt_i64 = opt_arr.astype(np.int64, copy=False)
            if require_nonnegative and opt_i64.size > 0 and int(opt_i64.min()) < 0:
                errors.append(f"{opt_path} contains negative indices.")

        mapping_version = int(root["source_index"].attrs.get("mapping_version", 1))
        transform_path = "source_index/source_roi_transform_json"
        if mapping_version >= 2:
            if transform_path not in root:
                errors.append(
                    f"missing required array {transform_path} for source-index mapping v2."
                )
            else:
                raw_transforms = np.asarray(root[transform_path][:], dtype=object)
                if (
                    raw_transforms.ndim != 1
                    or raw_transforms.shape[0] != source_dataset_id.shape[0]
                ):
                    errors.append(
                        f"{transform_path} must be 1D with one entry per source dataset."
                    )
                else:
                    for idx, raw_transform in enumerate(raw_transforms.tolist()):
                        try:
                            transform = json.loads(str(raw_transform))
                        except (TypeError, ValueError, json.JSONDecodeError):
                            errors.append(f"{transform_path}[{idx}] is not valid JSON.")
                            continue
                        if (
                            transform.get("schema_id")
                            != "palette.training_roi_transform"
                        ):
                            errors.append(
                                f"{transform_path}[{idx}] has an invalid schema_id."
                            )
                        if transform.get("schema_version") != 1:
                            errors.append(
                                f"{transform_path}[{idx}] has an invalid schema_version."
                            )
                        if transform.get("resize_applied") is not False:
                            errors.append(
                                f"{transform_path}[{idx}] must declare resize_applied=false."
                            )
                        if transform.get("output_shape") != list(roi.shape[1:]):
                            errors.append(
                                f"{transform_path}[{idx}] output_shape does not match roi_images."
                            )
        if is_v3:
            if mapping_version != 3:
                errors.append(
                    f"merged keypoint v3 requires source_index mapping_version=3, got {mapping_version}."
                )
            frame_mapping_path = "source_index/source_frame_mapping_json"
            raw_frame_mappings = np.asarray(root[frame_mapping_path][:], dtype=object)
            if raw_frame_mappings.shape != source_dataset_id.shape:
                errors.append(
                    f"{frame_mapping_path} must have one entry per source dataset."
                )
            else:
                for idx, raw_mapping in enumerate(raw_frame_mappings.tolist()):
                    try:
                        frame_mapping = json.loads(str(raw_mapping))
                    except (TypeError, ValueError, json.JSONDecodeError):
                        errors.append(f"{frame_mapping_path}[{idx}] is not valid JSON.")
                        continue
                    if (
                        frame_mapping.get("schema_id")
                        != "palette.training_source_frame_mapping"
                    ):
                        errors.append(
                            f"{frame_mapping_path}[{idx}] has an invalid schema_id."
                        )
                    if frame_mapping.get("schema_version") != 1:
                        errors.append(
                            f"{frame_mapping_path}[{idx}] has an invalid schema_version."
                        )
                    if frame_mapping.get("mapping_method") not in {
                        "direct_source_acquisition_frame_index",
                        "raw_video_original_frame_indices_lookup",
                        "identity_fallback",
                        "recovered_source_frame_index",
                    }:
                        errors.append(
                            f"{frame_mapping_path}[{idx}] has an invalid mapping_method."
                        )

    materialized_contract = (
        training_export.get("materialized_pose_source_contract")
        if isinstance(training_export, Mapping)
        else None
    )
    if not source_index_read and isinstance(materialized_contract, Mapping):
        # The lineage checks below use the source index, which was not read
        # because of the errors above; report those instead of failing on it.
        raise ValueError(
            "Merged keypoint zarr validation failed:\n- " + "\n- ".join(errors)
        )
    if isinstance(materialized_contract, Mapping):
        materialized_contract_version = int(
            materialized_contract.get("schema_version") or 1
        )
        required_lineage = [
            "source_kind",
            "source_materialized_binding_json",
            "source_keypoint_row_id",
            "source_crop_row_id",
            "source_roi_origin_xy",
            "source_bbox_img_xyxy",
        ]
        if materialized_contract_version >= 2:
            required_lineage.extend(
                [
                    "source_bbox_norm_coords",
                    "source_pose_merged_row",
                    "source_detect_merged_row",
                ]
            )
        missing_lineage = [
            name for name in required_lineage if name not in root["source_index"]
        ]
        if missing_lineage:
            errors.append(f"materialized source lineage missing {missing_lineage!r}")
        else:
            source_kinds = [str(value) for value in root["source_index/source_kind"][:]]
            if len(source_kinds) != int(source_dataset_id.shape[0]):
                errors.append("materialized source kinds length mismatch")
            elif source_dataset_idx.shape == (total_samples,):
                kinds_per_row = np.asarray(source_kinds, dtype=object)[
                    source_dataset_idx.astype(np.int64)
                ]
                materialized_rows = kinds_per_row == "materialized_pose_crop"
                recovered_rows = kinds_per_row == "recovered_pose_crop"
                kp_rows = np.asarray(root["source_index/source_keypoint_row_id"][:])
                crop_rows = np.asarray(root["source_index/source_crop_row_id"][:])
                origins = np.asarray(root["source_index/source_roi_origin_xy"][:])
                boxes = np.asarray(root["source_index/source_bbox_img_xyxy"][:])
                if (
                    kp_rows.shape != (total_samples,)
                    or crop_rows.shape != (total_samples,)
                    or origins.shape != (total_samples, 2)
                    or boxes.shape != (total_samples, 4)
                ):
                    errors.append("materialized source row lineage shape mismatch")
                elif np.any(materialized_rows):
                    if (
                        np.any(kp_rows[materialized_rows] < 0)
                        or np.any(crop_rows[materialized_rows] < 0)
                        or np.any(origins[materialized_rows] < 0)
                        or not np.isfinite(boxes[materialized_rows]).all()
                        or not np.all(detection_success[materialized_rows])
                        or np.any(keypoint_box_only[materialized_rows])
                    ):
                        errors.append(
                            "materialized source row provenance or supervision invalid"
                        )
                if (
                    keypoint_visibility is not None
                    and keypoint_visibility.shape[:1] == (total_samples,)
                    and np.any(
                        keypoint_visibility[materialized_rows | recovered_rows]
                        != VISIBILITY_PLACED
                    )
                ):
                    errors.append(
                        f"{KEYPOINT_VISIBILITY_ARRAY} must be 2 for every point of a "
                        "materialized pose-crop row"
                    )
                if materialized_contract_version >= 2 and np.any(recovered_rows):
                    normalized_boxes = np.asarray(
                        root["source_index/source_bbox_norm_coords"][:]
                    )
                    pose_merged_rows = np.asarray(
                        root["source_index/source_pose_merged_row"][:]
                    )
                    detect_merged_rows = np.asarray(
                        root["source_index/source_detect_merged_row"][:]
                    )
                    if (
                        normalized_boxes.shape != (total_samples, 4)
                        or pose_merged_rows.shape != (total_samples,)
                        or detect_merged_rows.shape != (total_samples,)
                    ):
                        errors.append("recovered source row lineage shape mismatch")
                    elif (
                        np.any(kp_rows[recovered_rows] < 0)
                        or np.any(crop_rows[recovered_rows] < 0)
                        or np.any(origins[recovered_rows] < 0)
                        or not np.isnan(boxes[recovered_rows]).all()
                        or not np.isfinite(normalized_boxes[recovered_rows]).all()
                        or np.any(normalized_boxes[recovered_rows, 2:] <= 0)
                        or np.any(pose_merged_rows[recovered_rows] < 0)
                        or np.any(detect_merged_rows[recovered_rows] < 0)
                        or not np.all(detection_success[recovered_rows])
                        or np.any(keypoint_box_only[recovered_rows])
                    ):
                        errors.append(
                            "recovered source row provenance or supervision invalid"
                        )
            raw_bindings = root["source_index/source_materialized_binding_json"][:]
            if len(raw_bindings) != len(source_kinds):
                errors.append("materialized source bindings length mismatch")
            else:
                for kind, raw_binding in zip(source_kinds, raw_bindings):
                    if kind not in MATERIALIZED_SOURCE_KINDS:
                        continue
                    try:
                        binding = json.loads(str(raw_binding))
                    except (TypeError, ValueError, json.JSONDecodeError):
                        binding = None
                    expected_schema = (
                        "palette.training.pose_head_materialized_crop"
                        if kind == "materialized_pose_crop"
                        else "palette.training.recovered_pose_head_crop_visibility.v1"
                    )
                    if (
                        not isinstance(binding, Mapping)
                        or binding.get("schema_id") != expected_schema
                        or not binding.get("run_id")
                    ):
                        errors.append("materialized source binding is invalid")
                    elif kind == "recovered_pose_crop" and (
                        binding.get("sensor_pixel_origin_available") is not False
                        or binding.get("source_coordinate_system")
                        != "recovered_pose_roi_512_xy"
                        or binding.get("row_gate_policy")
                        != "all_keypoints_visibility_2"
                        or int(binding.get("selected_row_count") or -1)
                        + int(
                            binding.get("excluded_partial_visibility_row_count")
                            or 0
                        )
                        != int(binding.get("source_row_count") or -1)
                    ):
                        errors.append("recovered source binding is invalid")
        logical_hash = training_export.get("logical_dataset_hash")
        if (
            not isinstance(logical_hash, Mapping)
            or logical_hash.get("schema_version")
            != materialized_contract_version
        ):
            errors.append("materialized pose logical dataset hash is missing")
        elif not errors:
            observed_hash = _logical_materialized_pose_dataset_sha256(
                root,
                run_name=str(crop_latest),
                manifest_sha256=str(training_export.get("manifest_sha256")),
                skeleton_id=str(merged_skeleton_id),
                labels=list(training_export.get("keypoint_labels") or []),
                lineage_schema_version=materialized_contract_version,
            )
            if observed_hash != logical_hash.get("digest"):
                errors.append("materialized pose logical dataset hash mismatch")

    if errors:
        raise ValueError(
            "Merged keypoint zarr validation failed:\n- " + "\n- ".join(errors)
        )

    success_count = int(np.asarray(kp["detection_success"][:], dtype=np.bool_).sum())
    return {
        "zarr_path": str(zarr_path),
        "run_name": str(crop_latest),
        "training_input_format": train_input_format,
        "skeleton_id": merged_skeleton_id,
        "kpt_shape": list(merged_kpt_shape) if merged_kpt_shape is not None else None,
        "skeleton": [list(edge) for edge in merged_skeleton]
        if merged_skeleton is not None
        else None,
        "skeleton_signature": merged_skeleton_signature,
        "total_samples": int(total_samples),
        "success_count": int(success_count),
        "failure_count": int(total_samples - success_count),
        "keypoint_supervision_counts": {
            "full": int(np.sum(~keypoint_box_only)),
            "box_only": int(np.sum(keypoint_box_only)),
        },
        "split_counts": {
            "train": int(train_idx.shape[0]),
            "val": int(val_idx.shape[0]),
            "test": int(test_idx.shape[0]),
        },
        "source_count": int(np.asarray(root[src_dataset_id_path][:]).shape[0]),
    }


def _register_merged_dataset_in_registry(
    *,
    registry_path: Path,
    merged_zarr: Path,
    set_id: Optional[str],
    set_name: Optional[str],
    source_dataset_ids: Sequence[str],
    query_filter: Optional[Dict[str, Any]],
    invocation: Optional[Dict[str, Any]],
) -> Tuple[str, bool]:
    """Register merged zarr and update training-set linkage.

    Returns (merged_dataset_id, training_set_link_updated).
    """
    registry = Registry(registry_path)
    try:
        dataset_id = registry.scan_zarr(merged_zarr)
        if not dataset_id:
            raise RuntimeError(f"Failed to register merged zarr: {merged_zarr}")

        linked = False
        if set_id:
            existing = registry.conn.execute(
                "SELECT name, query_filter, dataset_ids_json, invocation_json FROM training_sets WHERE set_id = ?",
                (set_id,),
            ).fetchone()
            existing_ids = _json_list(existing["dataset_ids_json"]) if existing else []
            merged_ids = sorted(
                {
                    *(str(item) for item in source_dataset_ids if item),
                    *existing_ids,
                    str(dataset_id),
                }
            )
            existing_query_filter = (
                _json_dict(existing["query_filter"]) if existing else None
            )
            existing_invocation = (
                _json_dict(existing["invocation_json"]) if existing else None
            )
            registry.upsert_training_set(
                set_id=set_id,
                name=set_name or (existing["name"] if existing else None),
                task_type="pose",
                query_filter=query_filter or existing_query_filter,
                dataset_ids=merged_ids,
                invocation=invocation or existing_invocation,
            )
            linked = True
        registry.replace_dataset_lineage(
            child_dataset_id=str(dataset_id),
            parent_dataset_ids=[str(item) for item in source_dataset_ids if item],
            relationship_type="training_merge_source",
            source_set_id=set_id,
            metadata={"producer": "export_keypoint_training_zarr"},
        )
        return str(dataset_id), linked
    finally:
        registry.close()


def _build_merged_manifest_payload(
    *,
    manifest_payload: Dict[str, Any],
    merged_zarr: Path,
    merged_dataset_id: str,
    merged_dataset_name: str,
    run_name: str,
    out_manifest: Path,
    out_config: Path,
    merge_result: PoseMergeResult,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, Any]:
    def _collapse(values: set[str], *, mixed_label: str) -> Optional[str]:
        if len(values) == 1:
            return next(iter(values))
        if len(values) > 1:
            return mixed_label
        return None

    source_datasets_payload: List[Dict[str, Any]] = []
    dish_values: set[str] = set()
    canvas_values: set[str] = set()
    rig_values: set[str] = set()
    roi_contract_names: set[str] = set()
    for spec in merge_result.source_specs:
        if spec.dish_design:
            dish_values.add(spec.dish_design)
        if spec.canvas_name:
            canvas_values.add(spec.canvas_name)
        if spec.rig_id:
            rig_values.add(spec.rig_id)
        if spec.roi_pixel_contract_name:
            roi_contract_names.add(spec.roi_pixel_contract_name)
        source_datasets_payload.append(
            {
                "name": spec.dataset_name,
                "dataset_id": spec.dataset_id,
                "zarr_path": str(spec.source_zarr),
                "annotation_zarr_path": str(spec.annotation_zarr),
                "sample_count": int(spec.sample_count),
                "source_sample_count": int(spec.source_sample_count),
                "row_gate_policy": spec.row_gate_policy,
                "row_gate_refined_run": spec.row_gate_refined_run,
                "row_gate_selected": int(spec.row_gate_selected),
                "row_gate_total": int(spec.row_gate_total),
                "row_gate_raw_success_true": int(spec.row_gate_raw_success_true),
                "row_gate_usable_true": spec.row_gate_usable_true,
                "row_gate_box_only_true": int(spec.row_gate_box_only_true or 0),
                "row_gate_box_only_selected": int(spec.row_gate_box_only_selected),
                "source_crop_run": spec.source_crop_run,
                "keypoint_run": spec.keypoint_run,
                "roi_pixel_contract": spec.roi_pixel_contract,
                "roi_pixel_contract_name": spec.roi_pixel_contract_name,
                # Only for a source that left rows out because their crop pixels
                # have no named format; sample_count and row_gate_selected count
                # the rows exported, the row gate had selected left_out_row_count more.
                **(
                    {ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY: dict(spec.rows_left_out)}
                    if spec.rows_left_out is not None
                    else {}
                ),
                "keypoint_dtype": {
                    "source_dtype": str(spec.keypoint_dtype),
                    "output_dtype": str(spec.keypoint_output_dtype),
                    "transform": spec.keypoint_dtype_transform,
                    "max_abs_round_trip_error": float(
                        merge_result.keypoint_cast_max_abs_error.get(
                            spec.dataset_id, 0.0
                        )
                    ),
                },
                "roi_transform": {
                    "schema_id": "palette.training_roi_transform",
                    "schema_version": 1,
                    "mode": spec.roi_transform_mode,
                    "source_shape": list(spec.roi_shape),
                    "output_shape": list(spec.roi_output_shape),
                    "pad_before_yx": list(spec.roi_pad_before),
                    "pad_after_yx": list(spec.roi_pad_after),
                    "padding_value": 0,
                    "keypoint_translation_xy": [
                        spec.roi_pad_before[1],
                        spec.roi_pad_before[0],
                    ],
                    "resize_applied": False,
                },
                "skeleton_id": spec.skeleton_id,
                "kpt_shape": list(spec.kpt_shape)
                if spec.kpt_shape is not None
                else None,
                "skeleton": [list(edge) for edge in spec.skeleton],
                "skeleton_signature": spec.skeleton_signature,
                "dish_design": spec.dish_design,
                "canvas_name": spec.canvas_name,
                "rig_id": spec.rig_id,
            }
        )

    merged_dish = _collapse(dish_values, mixed_label="mixed_dishes")
    merged_canvas = _collapse(canvas_values, mixed_label="mixed_canvas")
    merged_rig = _collapse(rig_values, mixed_label="mixed_rigs")
    merged_roi_contract_name = _collapse(
        roi_contract_names, mixed_label="mixed_roi_pixel_contracts"
    )

    requested_source_type = (
        _as_text(manifest_payload.get("source_type_requested"))
        or _as_text(manifest_payload.get("source_type"))
        or merge_result.source_type
    )

    merged_dataset = {
        "name": merged_dataset_name,
        "zarr_path": str(merged_zarr),
        "dataset_id": merged_dataset_id,
        "session_uuid": None,
        "dish_design": merged_dish,
        "canvas_name": merged_canvas,
        "rig_id": merged_rig,
        "source_type_requested": requested_source_type,
        "source_type_resolved": merge_result.source_type,
        "source_type_resolved_counts": dict(merge_result.source_type_counts),
        "source_crop_run": run_name,
        "input_format": merge_result.input_format,
        "roi_pixel_contract_name": merged_roi_contract_name,
        "keypoint_run_requested": "merged_export",
        "keypoint_run_resolved": run_name,
        "skeleton_id": merge_result.skeleton_id,
        "kpt_shape": list(merge_result.kpt_shape)
        if merge_result.kpt_shape is not None
        else None,
        "skeleton": [list(edge) for edge in merge_result.skeleton],
        "skeleton_signature": merge_result.skeleton_signature,
        "row_gate_policy": merge_result.row_gate_policy,
        "keypoint_supervision_counts": dict(merge_result.keypoint_supervision_counts),
        "keypoints_array_path": f"keypoints_runs/{run_name}/keypoints_roi",
        "detection_success_path": f"keypoints_runs/{run_name}/detection_success",
        "keypoints_total": int(merge_result.total_samples),
        "keypoints_successful": int(merge_result.total_successful),
        "keypoints_success_rate": (
            float(merge_result.total_successful) / float(merge_result.total_samples)
            if merge_result.total_samples > 0
            else 0.0
        ),
        "warnings": [],
    }

    payload = dict(manifest_payload)
    # This exporter always produces a pose-training manifest.  Source manifests
    # for materialized adapters may use their own schema and omit the generic
    # task discriminator, but the trainer requires the finalized manifest to
    # declare its task explicitly.
    payload["task"] = "pose"
    payload["datasets"] = [merged_dataset]
    payload["output_manifest_path"] = str(out_manifest)
    payload["output_config_path"] = str(out_config)
    payload["source_type_requested"] = requested_source_type
    payload["source_type"] = merge_result.source_type
    payload["source_type_resolved_counts"] = dict(merge_result.source_type_counts)
    payload["roi_pixel_contract_name"] = merged_roi_contract_name
    payload["roi_pixel_contract_names"] = sorted(roi_contract_names)
    payload["dish_design"] = merged_dish
    payload["canvas_name"] = merged_canvas
    payload["rig_name"] = merged_rig
    payload["exported_at_utc"] = _utc_now()
    payload_pose_schema = payload.get("pose_schema")
    if isinstance(payload_pose_schema, dict):
        pose_schema_out = dict(payload_pose_schema)
    else:
        pose_schema_out = {}
    pose_schema_out["skeleton_id"] = merge_result.skeleton_id
    pose_schema_out["kpt_shape"] = (
        list(merge_result.kpt_shape) if merge_result.kpt_shape is not None else None
    )
    pose_schema_out["keypoint_labels"] = list(merge_result.keypoint_labels)
    pose_schema_out["skeleton"] = [list(edge) for edge in merge_result.skeleton]
    pose_schema_out["skeleton_signature"] = merge_result.skeleton_signature
    payload["pose_schema"] = pose_schema_out
    payload["merged_export"] = {
        "enabled": True,
        "zarr_path": str(merged_zarr),
        "run_name": run_name,
        "input_format": merge_result.input_format,
        "source_type": merge_result.source_type,
        "source_type_resolved_counts": dict(merge_result.source_type_counts),
        "roi_pixel_contract_name": merged_roi_contract_name,
        "roi_pixel_contract_names": sorted(roi_contract_names),
        "skeleton_id": merge_result.skeleton_id,
        "kpt_shape": list(merge_result.kpt_shape)
        if merge_result.kpt_shape is not None
        else None,
        "skeleton": [list(edge) for edge in merge_result.skeleton],
        "skeleton_signature": merge_result.skeleton_signature,
        "row_gate_policy": merge_result.row_gate_policy,
        "row_gate_counts": dict(merge_result.row_gate_counts),
        "keypoint_supervision_counts": dict(merge_result.keypoint_supervision_counts),
        "keypoint_dtype": {
            "policy": getattr(merge_result, "keypoint_dtype_policy", "strict"),
            "output_dtype": "float32",
            "per_source_max_abs_round_trip_error": dict(
                getattr(merge_result, "keypoint_cast_max_abs_error", {})
            ),
        },
        "keypoint_shape": list(merge_result.keypoint_shape),
        "keypoint_labels": list(merge_result.keypoint_labels),
        "split": {
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio) if test_ratio > 0.0 else None,
            "seed": int(seed),
            "strategy": getattr(merge_result, "split_strategy", "global_random"),
            "unit": getattr(merge_result, "split_unit", "row"),
        },
        "roi_transform": {
            "mode": getattr(merge_result, "roi_transform_mode", "strict"),
            "target_roi_hw": (
                list(merge_result.target_roi_hw)
                if getattr(merge_result, "target_roi_hw", None) is not None
                else None
            ),
            "padding_value": 0,
            "resize_applied": False,
        },
        "counts": {
            "total_samples": int(merge_result.total_samples),
            "successful": int(merge_result.total_successful),
            "failed": int(merge_result.total_failed),
            "train": int(merge_result.train_indices.shape[0]),
            "val": int(merge_result.val_indices.shape[0]),
            "test": int(merge_result.test_indices.shape[0]),
            "source_count": int(len(merge_result.source_specs)),
            "row_gate_policy": merge_result.row_gate_policy,
            "row_gate_counts": dict(merge_result.row_gate_counts),
            "keypoint_supervision_counts": dict(
                merge_result.keypoint_supervision_counts
            ),
        },
        "source_datasets": source_datasets_payload,
    }
    return payload


def _resolve_source_config_path(manifest_payload: Dict[str, Any]) -> Optional[Path]:
    output_config_path = _as_text(manifest_payload.get("output_config_path"))
    if output_config_path:
        candidate = Path(output_config_path)
        if candidate.exists():
            return candidate
    base_config_path = _as_text(manifest_payload.get("base_config_path"))
    if base_config_path:
        candidate = Path(base_config_path)
        if candidate.exists():
            return candidate
    return None


def _write_merged_config(
    *,
    source_config_path: Optional[Path],
    out_config: Path,
    merged_zarr: Path,
    dataset_name: str,
    source_type: str,
    input_format: str,
    keypoint_run: str,
    train_ratio: float,
    val_ratio: float,
    random_seed: int,
    kpt_shape: Optional[Tuple[int, int]],
    target_roi_hw: Optional[Tuple[int, int]],
) -> None:
    default_config_path = (
        Path(__file__).resolve().parents[3] / "configs" / "fisheye" / "pose_config.yaml"
    )
    loaded_default = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded_default, dict):
        raise ValueError(
            f"Default pose config must contain a YAML mapping: {default_config_path}"
        )

    # The repository default supplies complete, validated training hyperparameters.
    # Do not copy its unrelated inference-only `keypoints` block into a generated
    # training handoff.
    cfg: Dict[str, Any] = {
        key: value for key, value in loaded_default.items() if key != "keypoints"
    }
    default_training_params = cfg.get("training_params")
    if not isinstance(default_training_params, dict):
        raise ValueError(
            f"Default pose config is missing training_params: {default_config_path}"
        )

    if source_config_path and source_config_path.exists():
        loaded = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            source_training_params = loaded.get("training_params")
            cfg.update(loaded)
            cfg["training_params"] = {
                **default_training_params,
                **(
                    source_training_params
                    if isinstance(source_training_params, dict)
                    else {}
                ),
            }

    if kpt_shape is None:
        raise ValueError("Merged pose training config requires an exact kpt_shape.")
    if target_roi_hw is None or len(target_roi_hw) != 2:
        raise ValueError(
            "Merged pose training config requires the materialized target_roi_hw."
        )
    target_h, target_w = (int(target_roi_hw[0]), int(target_roi_hw[1]))
    if target_h <= 0 or target_w <= 0:
        raise ValueError("Merged pose target_roi_hw entries must be positive.")
    training_imgsz: int | List[int] = (
        target_h if target_h == target_w else [target_h, target_w]
    )

    cfg["train"] = "./"
    cfg["val"] = "./"
    cfg["nc"] = 1
    cfg["names"] = ["fish"]
    cfg["task"] = "pose"
    cfg["kpt_shape"] = [int(kpt_shape[0]), int(kpt_shape[1])]
    cfg["datasets"] = {
        dataset_name: {
            "zarr_path": str(merged_zarr),
            "source_type": source_type,
            "input_format": input_format,
            "keypoint_run": keypoint_run,
            "split": {
                "train": float(train_ratio),
                "val": float(val_ratio),
            },
        }
    }
    cfg["random_seed"] = int(random_seed)
    training_params = dict(cfg["training_params"])
    training_params["imgsz"] = training_imgsz
    cfg["training_params"] = training_params

    # Fail before emitting a sidecar that the real trainer cannot consume.
    PoseConfig(**cfg)
    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _write_merge_summary(
    *,
    summary_path: Path,
    out_zarr: Path,
    merge_result: PoseMergeResult,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> None:
    payload = {
        "created_at_utc": _utc_now(),
        "zarr_path": str(out_zarr),
        "input_format": merge_result.input_format,
        "source_type": merge_result.source_type,
        "source_type_resolved_counts": dict(merge_result.source_type_counts),
        "skeleton_id": merge_result.skeleton_id,
        "kpt_shape": list(merge_result.kpt_shape)
        if merge_result.kpt_shape is not None
        else None,
        "skeleton": [list(edge) for edge in merge_result.skeleton],
        "skeleton_signature": merge_result.skeleton_signature,
        "row_gate_policy": merge_result.row_gate_policy,
        "row_gate_counts": dict(merge_result.row_gate_counts),
        "keypoint_supervision_counts": dict(merge_result.keypoint_supervision_counts),
        "keypoint_dtype": {
            "policy": getattr(merge_result, "keypoint_dtype_policy", "strict"),
            "output_dtype": "float32",
            "per_source_max_abs_round_trip_error": dict(
                getattr(merge_result, "keypoint_cast_max_abs_error", {})
            ),
        },
        "keypoint_shape": list(merge_result.keypoint_shape),
        "keypoint_labels": list(merge_result.keypoint_labels),
        "counts": {
            "total_samples": int(merge_result.total_samples),
            "successful": int(merge_result.total_successful),
            "failed": int(merge_result.total_failed),
            "detection_source_counts": merge_result.detection_source_counts,
            "train": int(merge_result.train_indices.shape[0]),
            "val": int(merge_result.val_indices.shape[0]),
            "test": int(merge_result.test_indices.shape[0]),
        },
        "split": {
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio) if test_ratio > 0.0 else None,
            "seed": int(seed),
        },
        "sources": [
            {
                "dataset_name": spec.dataset_name,
                "dataset_id": spec.dataset_id,
                "zarr_path": str(spec.source_zarr),
                "annotation_zarr_path": str(spec.annotation_zarr),
                "sample_count": int(spec.sample_count),
                "source_sample_count": int(spec.source_sample_count),
                "row_gate_policy": spec.row_gate_policy,
                "row_gate_refined_run": spec.row_gate_refined_run,
                "row_gate_selected": int(spec.row_gate_selected),
                "row_gate_total": int(spec.row_gate_total),
                "row_gate_raw_success_true": int(spec.row_gate_raw_success_true),
                "row_gate_usable_true": spec.row_gate_usable_true,
                "row_gate_box_only_true": int(spec.row_gate_box_only_true or 0),
                "row_gate_box_only_selected": int(spec.row_gate_box_only_selected),
                "source_crop_run": spec.source_crop_run,
                "keypoint_run": spec.keypoint_run,
                "keypoint_dtype": {
                    "source_dtype": str(spec.keypoint_dtype),
                    "output_dtype": str(spec.keypoint_output_dtype),
                    "transform": spec.keypoint_dtype_transform,
                    "max_abs_round_trip_error": float(
                        merge_result.keypoint_cast_max_abs_error.get(
                            spec.dataset_id, 0.0
                        )
                    ),
                },
                "skeleton_id": spec.skeleton_id,
                "kpt_shape": list(spec.kpt_shape)
                if spec.kpt_shape is not None
                else None,
                "skeleton": [list(edge) for edge in spec.skeleton],
                "skeleton_signature": spec.skeleton_signature,
                "dish_design": spec.dish_design,
                "canvas_name": spec.canvas_name,
                "rig_id": spec.rig_id,
            }
            for spec in merge_result.source_specs
        ],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _add_arg(cmd: List[str], flag: str, value: Any) -> None:
    if value is None:
        return
    cmd.extend([flag, str(value)])


def _load_keypoint_data_card_main() -> tuple[
    Optional[Callable[[Optional[List[str]]], int]], Optional[str]
]:
    try:
        module = importlib.import_module(
            "fisheye.utils.aggregate_keypoint_training_data_card"
        )
    except Exception as exc:  # pragma: no cover - exercised when module is unavailable
        return None, f"{exc.__class__.__name__}: {exc}"
    main_fn = getattr(module, "main", None)
    if not callable(main_fn):
        return None, "module does not define callable main(argv)."
    return main_fn, None


def _run_keypoint_data_card_aggregation(*, cli: List[str], required: bool) -> int:
    main_fn, load_error = _load_keypoint_data_card_main()
    if main_fn is None:
        if required:
            raise SystemExit(
                "Keypoint training data-card aggregation requested, but "
                "fisheye.utils.aggregate_keypoint_training_data_card is unavailable "
                f"({load_error})."
            )
        print(
            "Skipping keypoint training data-card aggregation: "
            f"aggregator unavailable ({load_error})."
        )
        return 0
    try:
        result = main_fn(cli)
    except (
        SystemExit
    ) as exc:  # pragma: no cover - defensive wrapper around argparse exits
        rc = int(exc.code) if isinstance(exc.code, int) else 1
        if required:
            return rc
        print(
            "Skipping keypoint training data-card aggregation: "
            f"aggregator exited with code {rc}."
        )
        return 0
    rc = int(result) if result is not None else 0
    if rc != 0 and not required:
        print(
            "Skipping keypoint training data-card aggregation: "
            f"aggregator returned code {rc}."
        )
        return 0
    return rc


def _build_data_card_cli(
    *,
    manifest_path: Path,
    merged_zarr: Path,
    registry_path: Path,
    args: argparse.Namespace,
) -> List[str]:
    card_cli: List[str] = [
        "--manifest",
        str(manifest_path),
        "--merged-zarr",
        str(merged_zarr),
        "--registry",
        str(registry_path),
        "--split",
        str(args.data_card_split),
    ]
    _add_arg(card_cli, "--output", args.data_card_output)
    if args.data_card_no_plots:
        card_cli.append("--no-plots")
    _add_arg(card_cli, "--plot-dir", args.data_card_plot_dir)
    _add_arg(card_cli, "--plot-prefix", args.data_card_plot_prefix)
    _add_arg(
        card_cli, "--plot-heatmap-bin-factor", args.data_card_plot_heatmap_bin_factor
    )
    if args.data_card_allow_profile_mtime_mismatch:
        card_cli.append("--allow-profile-mtime-mismatch")
    if args.data_card_allow_profile_fallback_scan:
        card_cli.append("--allow-profile-fallback-scan")
    if args.data_card_view:
        card_cli.append("--view")
    if args.data_card_force_plots:
        card_cli.append("--force")
    return card_cli


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="Training manifest JSON."
    )
    parser.add_argument(
        "--out-dir", type=Path, help="Output directory for merged artifacts."
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--immutable-publication",
        action="store_true",
        help=(
            "Build under bounded node-local scratch, validate and consolidate, then publish "
            "through a checked hidden-sibling rename. The final artifact remains selector-ineligible."
        ),
    )
    parser.add_argument(
        "--scratch-root",
        type=Path,
        help="Existing bounded node-local scratch root required by --immutable-publication.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--expect-source-count",
        type=int,
        help="Fail unless preflight/export resolves exactly this many sources.",
    )
    parser.add_argument(
        "--expect-sample-count",
        type=int,
        help="Fail unless row gating resolves exactly this many merged samples.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merged mode (current supported mode).",
    )
    parser.add_argument(
        "--out-zarr",
        type=Path,
        help="Output path for merged Zarr.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="0.8/0.2",
        help="Split ratios: train/val or train/val/test.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for merged split generation.",
    )
    parser.add_argument(
        "--split-unit",
        choices=["row", "source_dataset", "leakage_group"],
        default="row",
        help=(
            "Split individual rows (legacy), keep each source dataset together, or use "
            "the required subject/acquisition/recording leakage groups for immutable v3."
        ),
    )
    parser.add_argument(
        "--roi-transform",
        choices=["strict", "pad_to_shape"],
        default="strict",
        help=(
            "Require identical native ROI shapes (legacy default), or zero-pad each source "
            "onto an explicit target canvas without resizing."
        ),
    )
    parser.add_argument(
        "--target-roi-shape",
        type=_parse_roi_hw,
        help="Explicit output ROI canvas as HEIGHTxWIDTH; required by --roi-transform pad_to_shape.",
    )
    parser.add_argument(
        "--keypoint-dtype-policy",
        choices=["strict", "float32_checked"],
        default="strict",
        help=(
            "Require identical keypoint dtypes (legacy default), or normalize float32/float64 "
            "sources to exact float32 output with a measured conversion-error gate."
        ),
    )
    parser.add_argument(
        "--copy-batch-size",
        type=int,
        default=128,
        help="Row-copy batch size for merged export.",
    )
    parser.add_argument(
        "--row-gate-policy",
        choices=["auto", "refined_usable", "raw_success", "raw_success_plus_box_only"],
        default="auto",
        help=(
            "Row-level inclusion policy for merged export: "
            "auto prefers refined usable_keypoints when available, otherwise raw detection_success. "
            "raw_success_plus_box_only additionally keeps refined rows tagged fish_present_no_keypoints "
            "as box-only supervision."
        ),
    )
    parser.add_argument(
        "--registry",
        type=Path,
        help="Optional registry SQLite path. Registers merged dataset and updates training_set linkage.",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip merged-zarr post-export validation checks.",
    )
    aggregate_group = parser.add_mutually_exclusive_group()
    aggregate_group.add_argument(
        "--aggregate-training-data-card",
        dest="aggregate_training_data_card",
        action="store_true",
        help="Aggregate keypoint training data card after export/validation (default: enabled).",
    )
    aggregate_group.add_argument(
        "--no-aggregate-training-data-card",
        dest="aggregate_training_data_card",
        action="store_false",
        help="Disable automatic keypoint training data-card aggregation after export.",
    )
    parser.set_defaults(aggregate_training_data_card=True)
    parser.add_argument(
        "--data-card-output",
        type=Path,
        help="Optional output JSON path for keypoint training data-card aggregation.",
    )
    parser.add_argument(
        "--data-card-split",
        type=str,
        default="train",
        help="Split label for data-card selection metadata (default: train).",
    )
    parser.add_argument(
        "--data-card-no-plots",
        action="store_true",
        help="Skip plot PNG generation when aggregating the keypoint training data card.",
    )
    parser.add_argument(
        "--data-card-plot-dir",
        type=Path,
        help="Optional output directory for keypoint training data-card plots.",
    )
    parser.add_argument(
        "--data-card-plot-prefix",
        type=str,
        help="Optional filename prefix for keypoint training data-card plots.",
    )
    parser.add_argument(
        "--data-card-plot-heatmap-bin-factor",
        type=int,
        default=2,
        help="Coarsening factor for keypoint heatmap bins in data-card plots (default: 2).",
    )
    parser.add_argument(
        "--data-card-allow-profile-mtime-mismatch",
        action="store_true",
        help="Allow keypoint_data_profile_latest mtime mismatches during data-card aggregation.",
    )
    parser.add_argument(
        "--data-card-allow-profile-fallback-scan",
        action="store_true",
        help="Allow data-card aggregation to scan Zarr directly when profile rows are missing.",
    )
    parser.add_argument(
        "--data-card-view",
        action="store_true",
        help="Open keypoint data-card plots after aggregation.",
    )
    parser.add_argument(
        "--data-card-force-plots",
        action="store_true",
        help="Regenerate keypoint data-card plots even when files already exist.",
    )
    args = parser.parse_args(argv)

    if not args.merge:
        raise SystemExit("Only merged export mode is supported. Re-run with --merge.")
    if args.immutable_publication and args.scratch_root is None:
        raise ValueError("--immutable-publication requires --scratch-root.")
    if args.immutable_publication and args.overwrite:
        raise ValueError(
            "Immutable publication forbids --overwrite; publish a new versioned artifact."
        )
    if args.immutable_publication and args.registry:
        raise ValueError(
            "Immutable canary publication keeps registry activation deferred; omit --registry."
        )

    manifest_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest_payload, dict):
        raise ValueError(f"Manifest root must be an object: {args.manifest}")
    if not isinstance(
        manifest_payload.get("datasets"), list
    ) or not manifest_payload.get("datasets"):
        raise ValueError(f"Manifest has no datasets: {args.manifest}")

    set_id_source = _as_text(manifest_payload.get("set_id")) or args.manifest.stem
    set_id = _normalize_manifest_stem(set_id_source)
    if not set_id:
        set_id = "training_set"
    out_dir = args.out_dir or (prepare_pose._resolve_dataset_root("pose") / set_id)
    out_manifest = out_dir / f"{set_id}.manifest.json"
    out_config = out_dir / f"{set_id}.yaml"
    merged_zarr = args.out_zarr or (out_dir / "zarr" / f"{set_id}_merged.zarr")
    merged_dataset_id = _ensure_suffix(set_id, "_merged")
    merged_dataset_name = _ensure_suffix(
        str(manifest_payload.get("set_name") or "merged"), "_merged"
    )

    train_ratio, val_ratio, test_ratio = _parse_split_spec(args.split)
    if train_ratio + val_ratio <= 0.0:
        raise ValueError(
            f"Invalid --split '{args.split}': train+val must be > 0 for training config generation."
        )
    config_train_ratio = train_ratio / (train_ratio + val_ratio)
    config_val_ratio = val_ratio / (train_ratio + val_ratio)

    invocation = build_invocation_record(
        tool="fisheye.utils.export_keypoint_training_zarr",
        args=args,
    )

    print(f"Manifest: {args.manifest}")
    print(f"Merged output: {merged_zarr}")
    print(f"Datasets: {len(manifest_payload['datasets'])}")
    print(
        f"Split: train={train_ratio:.3f} val={val_ratio:.3f} test={test_ratio:.3f} seed={args.seed}"
    )
    print(f"Copy batch size: {int(args.copy_batch_size)}")
    print(f"Row gate policy: {args.row_gate_policy}")
    print(f"Split unit: {args.split_unit}")
    print(f"ROI transform: {args.roi_transform} target={args.target_roi_shape}")
    print(f"Keypoint dtype policy: {args.keypoint_dtype_policy}")
    print(f"Training input format: {manifest_payload.get('input_format', 'gray')}")
    for entry in manifest_payload["datasets"]:
        if isinstance(entry, dict):
            print(f"- {entry.get('name')}: {entry.get('zarr_path')}")

    if args.dry_run:
        source_specs, _layout = _discover_merge_sources(
            manifest_payload,
            expected_input_format=str(manifest_payload.get("input_format") or "gray")
            .strip()
            .lower(),
            row_gate_policy=str(args.row_gate_policy),
            roi_transform_mode=str(args.roi_transform),
            target_roi_hw=args.target_roi_shape,
            keypoint_dtype_policy=str(args.keypoint_dtype_policy),
        )
        source_count = len(source_specs)
        sample_count = int(sum(spec.sample_count for spec in source_specs))
        if args.expect_source_count is not None and source_count != int(
            args.expect_source_count
        ):
            raise ValueError(
                f"Resolved source count {source_count} != expected "
                f"{int(args.expect_source_count)}."
            )
        if args.expect_sample_count is not None and sample_count != int(
            args.expect_sample_count
        ):
            raise ValueError(
                f"Resolved sample count {sample_count} != expected "
                f"{int(args.expect_sample_count)}."
            )
        if args.split_unit == "leakage_group":
            train_idx, val_idx, test_idx = _compute_leakage_grouped_split_indices(
                source_specs,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=int(args.seed),
            )
        elif args.split_unit == "source_dataset":
            train_idx, val_idx, test_idx = _compute_dataset_grouped_split_indices(
                source_specs,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=int(args.seed),
            )
        else:
            train_idx, val_idx, test_idx = _compute_split_indices(
                sample_count,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=int(args.seed),
            )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "writes_performed": False,
                    "source_count": source_count,
                    "sample_count": sample_count,
                    "leakage_group_count": len(
                        {spec.leakage_group_id for spec in source_specs}
                    ),
                    "split_unit": args.split_unit,
                    "split_counts": {
                        "train": int(train_idx.shape[0]),
                        "val": int(val_idx.shape[0]),
                        "test": int(test_idx.shape[0]),
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    export_kwargs = {
        "manifest_payload": manifest_payload,
        "manifest_path": args.manifest,
        "out_zarr": merged_zarr,
        "merged_dataset_id": merged_dataset_id,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": int(args.seed),
        "copy_batch_size": int(args.copy_batch_size),
        "row_gate_policy": str(args.row_gate_policy),
        "invocation": invocation,
        "roi_transform_mode": str(args.roi_transform),
        "target_roi_hw": args.target_roi_shape,
        "split_unit": str(args.split_unit),
        "keypoint_dtype_policy": str(args.keypoint_dtype_policy),
    }
    if args.immutable_publication:
        merge_result = _publish_immutable_merged(
            scratch_root=Path(args.scratch_root),
            **export_kwargs,
        )
    else:
        merge_result = _export_merged(
            overwrite=bool(args.overwrite),
            **export_kwargs,
        )

    if not args.skip_validate:
        validation_summary = validate_merged_keypoint_training_zarr(
            merged_zarr,
            expected_input_format=merge_result.input_format,
            expected_total_samples=merge_result.total_samples,
        )
        split_counts = validation_summary["split_counts"]
        print(
            "Validated merged zarr: "
            f"samples={validation_summary['total_samples']} "
            f"train={split_counts['train']} "
            f"val={split_counts['val']} "
            f"test={split_counts['test']} "
            f"sources={validation_summary['source_count']}"
        )

    if args.expect_source_count is not None and len(merge_result.source_specs) != int(
        args.expect_source_count
    ):
        raise ValueError(
            f"Published source count {len(merge_result.source_specs)} != expected "
            f"{int(args.expect_source_count)}."
        )
    if args.expect_sample_count is not None and merge_result.total_samples != int(
        args.expect_sample_count
    ):
        raise ValueError(
            f"Published sample count {merge_result.total_samples} != expected "
            f"{int(args.expect_sample_count)}."
        )

    if args.registry:
        try:
            merged_dataset_id, linked = _register_merged_dataset_in_registry(
                registry_path=Path(args.registry),
                merged_zarr=merged_zarr,
                set_id=_as_text(manifest_payload.get("set_id")),
                set_name=_as_text(manifest_payload.get("set_name")),
                source_dataset_ids=[
                    spec.dataset_id for spec in merge_result.source_specs
                ],
                query_filter=manifest_payload.get("query_filter"),
                invocation=manifest_payload.get("invocation"),
            )
            print(f"Registered merged dataset in registry: {merged_dataset_id}")
            if linked and manifest_payload.get("set_id"):
                print(
                    f"Updated training_set dataset_ids linkage: {manifest_payload['set_id']}"
                )
        except Exception as exc:
            print(f"Warning: merged dataset registry update skipped: {exc}")

    summary_path = merged_zarr.with_suffix(".summary.json")
    _write_merge_summary(
        summary_path=summary_path,
        out_zarr=merged_zarr,
        merge_result=merge_result,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=int(args.seed),
    )

    merged_manifest_payload = _build_merged_manifest_payload(
        manifest_payload=manifest_payload,
        merged_zarr=merged_zarr,
        merged_dataset_id=merged_dataset_id,
        merged_dataset_name=merged_dataset_name,
        run_name=merge_result.run_name,
        out_manifest=out_manifest,
        out_config=out_config,
        merge_result=merge_result,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=int(args.seed),
    )
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(
        json.dumps(merged_manifest_payload, indent=2), encoding="utf-8"
    )

    _write_merged_config(
        source_config_path=_resolve_source_config_path(manifest_payload),
        out_config=out_config,
        merged_zarr=merged_zarr,
        dataset_name=merged_dataset_name,
        source_type=merge_result.source_type,
        input_format=merge_result.input_format,
        keypoint_run=merge_result.run_name,
        train_ratio=config_train_ratio,
        val_ratio=config_val_ratio,
        random_seed=int(args.seed),
        kpt_shape=merge_result.kpt_shape,
        target_roi_hw=merge_result.target_roi_hw,
    )

    if args.aggregate_training_data_card:
        card_registry = (
            Path(args.registry)
            if args.registry is not None
            else RegistryPaths.from_env(Path.cwd()).path
        )
        card_cli = _build_data_card_cli(
            manifest_path=out_manifest,
            merged_zarr=merged_zarr,
            registry_path=card_registry,
            args=args,
        )
        card_rc = _run_keypoint_data_card_aggregation(
            cli=card_cli,
            required=True,
        )
        if card_rc != 0:
            return int(card_rc)

    print(f"\nWrote merged zarr: {merged_zarr}")
    print(f"Wrote summary: {summary_path}")
    print(f"Wrote manifest: {out_manifest}")
    print(f"Wrote config: {out_config}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
