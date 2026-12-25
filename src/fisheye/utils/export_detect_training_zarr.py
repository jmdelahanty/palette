#!/usr/bin/env python3
"""Export detection-training Zarr datasets from a training manifest.

Modes:
- Legacy copy mode (default): one exported Zarr per source dataset.
- Merged mode (`--merge`): one merged Zarr for the full training set.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml
import zarr
from zarr.core.dtype import VariableLengthUTF8

from fisheye.diagnostics.prepare_detect_training import DatasetManifest, TrainingManifest
from fisheye.registry.db import Registry
from fisheye.shared.detect_reason_codec import read_reason_labels
from fisheye.shared.refined_detect_curation import (
    REFINED_SOURCE_KIND_CODE_MAP,
    write_curated_refined_detect_surfaces,
)
from fisheye.shared.batch_logging import utc_now
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.shared.system_metadata import build_invocation_record
from fisheye.shared.training_export_source_digest import (
    NODE_ROW_COUNT,
    NODE_ROW_SHAPE,
    READ_STRINGS,
    SOURCE_RUN_DIGESTS_KEY,
    SourceReadLog,
    SourceRowsHasher,
    build_source_record,
    build_source_run_digests,
    is_string_array,
    run_reference,
    run_reference_for_arrays,
    strings_as_bytes,
)
from fisheye.shared.training_zarr_helpers import (
    RECORDING_RULE,
    SPLIT_NAMES,
    SPLIT_STRATEGY_BY_RECORDING,
    SPLIT_STRATEGY_CHOICES,
    SPLIT_STRATEGY_GLOBAL_RANDOM,
    check_split_by_recording,
    split_by_recording,
    split_recording_row_counts,
)
from fisheye.shared.zarr.detect_training_box_source import (
    require_no_box_sources_for_copy_export,
    training_export_box_sources,
    verify_manifest_box_source,
)
from fisheye.shared.zarr_metadata import get_downsample_array_name, get_downsample_array_path
from fisheye.shared.zarr.training_image_storage import (
    direct_resize_preserves_aspect,
    require_proven_training_image_recipe,
    source_to_stored_boxes,
    validate_training_image_transform,
)
from fisheye.training.detection_frame_supervision import (
    DETECTION_TRAINING_SUPERVISION_GROUP,
    FRAME_SUPERVISION_POSITIVE_ONLY,
    LABEL_STATE_NEGATIVE,
    LABEL_STATE_POSITIVE,
    DetectionFrameSupervisionPlan,
    build_detection_frame_supervision_plan,
    validate_exported_frame_supervision,
    write_exported_frame_supervision,
)

try:
    from rich.console import Console
    from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
except Exception:  # pragma: no cover - rich is optional
    Console = None  # type: ignore
    Progress = None  # type: ignore
    TextColumn = None  # type: ignore
    BarColumn = None  # type: ignore
    TaskProgressColumn = None  # type: ignore
    TimeElapsedColumn = None  # type: ignore
    TimeRemainingColumn = None  # type: ignore


@dataclass
class ExportPlan:
    dataset_name: str
    source_zarr: Path
    dest_zarr: Path
    bbox_path: str
    detection_source_path: Optional[str]
    input_format: str
    crop_run: Optional[str]
    includes_interpolated: bool
    detection_source_type: str


# Merged export contract v5 (docs/detection_merged_export_contract.md): every
# source's image transform is read, boxes are written normalised to the stored
# image, and each source's transform is recorded in source_index.
MERGED_DETECT_EXPORT_CONTRACT_VERSION = 5
MERGED_BBOX_COORDINATE_SPACE = "stored_image_normalized_cxcywh"
SOURCE_INDEX_MAPPING_VERSION = 3
# A source that records no transform but whose source frame has the stored
# image's aspect ratio: a plain resize, so stored and source boxes are equal.
UNDECLARED_SAME_ASPECT_TRANSFORM_KIND = "undeclared_same_aspect"
MERGED_EXPORT_WRITER = "Merged detect export"
# A split by recording (``--split-strategy by_recording``) records, beside what
# the shared rule records, the frames each recording gives its split.
SPLIT_RECORDING_FRAME_COUNTS_KEY = "recording_frame_counts"
# The detection trainer validates on val and never reads test, so a split by
# recording must name a val recording.
SPLIT_BY_RECORDING_REQUIRED_SPLIT = "val"


@dataclass(frozen=True)
class SourceImageGeometry:
    """How one source's stored images were made from its source frames.

    ``kind`` is ``"v1"``, a registered v2 recipe id, or
    ``UNDECLARED_SAME_ASPECT_TRANSFORM_KIND``. ``identity`` is true only when
    boxes normalised to the source frame are the same numbers on the stored
    image; those boxes are then copied verbatim.
    """

    kind: str
    transform: Optional[Dict[str, Any]]
    source_hw: Tuple[int, int]
    stored_hw: Tuple[int, int]
    identity: bool
    # A declared v1 direct resize of a frame with another aspect ratio: its
    # boxes are right, but the image is stretched and no rig detector sees it.
    aspect_changed: bool = False


@dataclass
class MergeSourceSpec:
    ordinal: int
    dataset_name: str
    dataset_id: str
    source_zarr: Path
    bbox_path: str
    frame_indices_path: Optional[str]
    detection_source_path: Optional[str]
    detection_source_type: str
    sample_count: int
    has_gray: bool
    has_rgb: bool
    gray_shape: Optional[Tuple[int, ...]]
    rgb_shape: Optional[Tuple[int, ...]]
    gray_dtype: Optional[np.dtype]
    rgb_dtype: Optional[np.dtype]
    gray_chunks: Optional[Tuple[int, ...]]
    rgb_chunks: Optional[Tuple[int, ...]]
    fps: Optional[float]
    gray_pixel_contract_name: Optional[str] = None
    rgb_pixel_contract_name: Optional[str] = None
    gray_decode_backend: Optional[str] = None
    rgb_decode_backend: Optional[str] = None
    gray_source_pixels: Optional[str] = None
    rgb_source_pixels: Optional[str] = None
    gray_applied_range_semantics: Optional[str] = None
    rgb_applied_range_semantics: Optional[str] = None
    gray_source_pixel_contract: Optional[str] = None
    rgb_source_pixel_contract: Optional[str] = None
    gray_source_pixel_range: Optional[str] = None
    rgb_source_pixel_range: Optional[str] = None
    instance_count: int = 0
    supervision_plan: Optional[DetectionFrameSupervisionPlan] = None
    image_geometry: Optional[SourceImageGeometry] = None
    # What discovery read from this source to plan it; the copy adds what it
    # reads, and the whole goes into training_export.source_run_digests.
    source_reads: Optional[SourceReadLog] = None


@dataclass
class MergeResult:
    run_name: str
    total_samples: int
    total_real: int
    total_interpolated: int
    source_kind_counts: Dict[str, int]
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    source_specs: List[MergeSourceSpec]
    downsample_formats: List[str]
    training_input_format: str
    total_instances: int = 0
    # ``training_export.split`` of a split by recording; None for the default split.
    split_record: Optional[Dict[str, Any]] = None


_utc_now = utc_now


def _sha256(path: Path) -> str:
    hasher = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_default_dataset_root() -> Path:
    env_override = os.getenv("PALETTE_TRAINING_DATASETS_ROOT")
    if env_override:
        return Path(env_override).expanduser().resolve()
    nvme_default = Path("/nvme1/training/datasets")
    if nvme_default.exists():
        return nvme_default
    return Path("datasets") / "detect"


def _chunk_slices(shape: Tuple[int, ...], chunks: Tuple[int, ...]) -> Iterable[Tuple[slice, ...]]:
    if not chunks:
        yield tuple(slice(0, size) for size in shape)
        return
    grid = [math.ceil(dim / chunk) for dim, chunk in zip(shape, chunks)]
    for index in np.ndindex(*grid):
        slices = []
        for dim_idx, chunk_idx in enumerate(index):
            start = chunk_idx * chunks[dim_idx]
            stop = min(start + chunks[dim_idx], shape[dim_idx])
            slices.append(slice(start, stop))
        yield tuple(slices)


def _copy_array(src: zarr.Array, dest_group: zarr.Group, name: str) -> zarr.Array:
    chunks = src.chunks if src.chunks is not None else None
    dest = dest_group.require_array(
        name,
        shape=src.shape,
        dtype=src.dtype,
        chunks=chunks,
        overwrite=True,
    )
    if chunks is None:
        dest[...] = src[...]
        return dest
    for slc in _chunk_slices(src.shape, chunks):
        dest[slc] = src[slc]
    return dest


def _copy_attrs(src: zarr.attrs.Attributes, dest: zarr.attrs.Attributes) -> None:
    dest.update(dict(src))


def _build_plan(manifest: TrainingManifest, out_dir: Path) -> List[ExportPlan]:
    plans: List[ExportPlan] = []
    for dataset in manifest.datasets:
        source_zarr = Path(dataset.zarr_path)
        dest_zarr = out_dir / "zarr" / f"{dataset.name}.zarr"
        plans.append(
            ExportPlan(
                dataset_name=dataset.name,
                source_zarr=source_zarr,
                dest_zarr=dest_zarr,
                bbox_path=dataset.bbox_array_path,
                detection_source_path=dataset.detection_source_path,
                input_format=dataset.input_format,
                crop_run=dataset.crop_run,
                includes_interpolated=dataset.includes_interpolated,
                detection_source_type=dataset.detection_source_type,
            )
        )
    return plans


def _export_dataset(plan: ExportPlan, *, overwrite: bool, run_name: str, manifest_path: Path) -> None:
    if plan.dest_zarr.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists: {plan.dest_zarr}")
        if plan.dest_zarr.is_dir():
            shutil.rmtree(plan.dest_zarr)
        else:
            plan.dest_zarr.unlink()

    plan.dest_zarr.parent.mkdir(parents=True, exist_ok=True)

    src_root = open_zarr_group_direct(plan.source_zarr, mode="r")
    dest_root = zarr.open_group(str(plan.dest_zarr), mode="w")

    raw_src = src_root["raw_video"]
    raw_dest = dest_root.require_group("raw_video")
    _copy_attrs(raw_src.attrs, raw_dest.attrs)
    array_name = get_downsample_array_name(src_root, format_hint=plan.input_format)
    if array_name is None:
        raise KeyError(f"Missing downsampled frames for format '{plan.input_format}' in {plan.source_zarr}")
    _copy_array(raw_src[array_name], raw_dest, array_name)

    crop_parent = require_runs_parent(dest_root, "crop_runs")
    crop_group = crop_parent.require_group(run_name)
    mark_run_started(crop_group, run_name=run_name, stage="crop")
    bbox_src = src_root[plan.bbox_path]
    _copy_array(bbox_src, crop_group, "bbox_norm_coords")
    total_samples = int(bbox_src.shape[0])

    frame_indices_path = None
    if plan.crop_run and "crop_runs" in src_root and plan.crop_run in src_root["crop_runs"]:
        if "frame_indices" in src_root["crop_runs"][plan.crop_run]:
            frame_indices_path = f"crop_runs/{plan.crop_run}/frame_indices"
    if frame_indices_path and frame_indices_path in src_root:
        _copy_array(src_root[frame_indices_path], crop_group, "frame_indices")

    if plan.crop_run and "crop_runs" in src_root and plan.crop_run in src_root["crop_runs"]:
        crop_src = src_root["crop_runs"][plan.crop_run]
        for name in ("detection_indices",):
            if name in crop_src and int(crop_src[name].shape[0]) == total_samples:
                _copy_array(crop_src[name], crop_group, name)

    source_refined_row_ids, source_detect_row_index = _resolve_source_row_identity(
        src_root,
        bbox_path=plan.bbox_path,
        crop_run=plan.crop_run,
        frame_indices_path=frame_indices_path,
        total_rows=total_samples,
    )
    crop_group.create_array(
        "source_refined_row_ids",
        data=source_refined_row_ids,
        chunks=(max(1, min(8192, total_samples)),),
        overwrite=True,
    )
    crop_group.create_array(
        "source_detect_row_index",
        data=source_detect_row_index,
        chunks=(max(1, min(8192, total_samples)),),
        overwrite=True,
    )
    crop_group.attrs["source_refined_row_ids_available"] = bool(np.any(source_refined_row_ids >= 0))
    crop_group.attrs["source_detect_row_index_available"] = bool(np.any(source_detect_row_index >= 0))

    if plan.detection_source_path and plan.detection_source_path in src_root:
        _copy_array(src_root[plan.detection_source_path], crop_group, "detection_source")
        detection_source = src_root[plan.detection_source_path][:]
        n_interpolated = int(np.sum(detection_source != 0))
        n_real = int(np.sum(detection_source == 0))
    else:
        n_real = int(bbox_src.shape[0])
        n_interpolated = 0

    crop_group.attrs.update(
        {
            "detection_source_type": plan.detection_source_type,
            "includes_interpolated": bool(plan.includes_interpolated),
            "n_real_detections": n_real,
            "n_interpolated_detections": n_interpolated,
            "source_bbox_path": plan.bbox_path,
            "source_detection_source_path": plan.detection_source_path,
            "source_crop_run": plan.crop_run,
            "source_zarr_path": str(plan.source_zarr),
        }
    )

    dest_root.attrs.update(
        {
            "zarr_purpose": "training",
            "training_export": {
                "created_at_utc": _utc_now(),
                "source_manifest": str(manifest_path),
                "source_manifest_sha256": _sha256(manifest_path),
                "source_zarr": str(plan.source_zarr),
                "source_bbox_path": plan.bbox_path,
                "source_frame_array_path": get_downsample_array_path(
                    src_root, format_hint=plan.input_format
                ),
            },
        }
    )
    mark_run_complete(
        crop_group,
        parent_group=crop_parent,
        run_name=run_name,
        run_provenance=build_writer_run_provenance(
            command="fisheye.utils.export_detect_training_zarr",
            params=dest_root.attrs.get("training_export", {}),
            input_run_ids={
                "source_zarr": str(plan.source_zarr),
                "source_bbox_path": plan.bbox_path,
                "source_crop_run": plan.crop_run,
                "source_detection_source_path": plan.detection_source_path,
            },
        ),
    )


def _update_manifest_paths(
    manifest_payload: Dict[str, object],
    plans: List[ExportPlan],
    out_manifest: Path,
    out_config: Path,
    out_dir: Path,
) -> None:
    plan_map = {plan.dataset_name: plan for plan in plans}
    datasets = manifest_payload.get("datasets", [])
    for entry in datasets:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        plan = plan_map.get(str(name))
        if plan is None:
            continue
        entry["zarr_path"] = str(plan.dest_zarr)

    manifest_payload["output_manifest_path"] = str(out_manifest)
    manifest_payload["output_config_path"] = str(out_config)
    manifest_payload["exported_at_utc"] = _utc_now()
    manifest_payload["export_root"] = str(out_dir)


def _write_config(source_config: Path, out_config: Path, plans: List[ExportPlan]) -> None:
    cfg = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    datasets = cfg.get("datasets") or {}
    plan_map = {plan.dataset_name: plan for plan in plans}
    for name, dataset_cfg in datasets.items():
        plan = plan_map.get(str(name))
        if plan is None or not isinstance(dataset_cfg, dict):
            continue
        dataset_cfg["zarr_path"] = str(plan.dest_zarr)
    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _parse_split_spec(spec: str) -> Tuple[float, float, float]:
    parts = [part.strip() for part in str(spec).split("/") if part.strip()]
    if len(parts) not in {2, 3}:
        raise ValueError(f"Invalid --split '{spec}'. Use train/val or train/val/test (e.g. 0.8/0.2).")
    values = [float(part) for part in parts]
    if any(value < 0.0 for value in values):
        raise ValueError(f"Invalid --split '{spec}': ratios must be non-negative.")
    total = sum(values)
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Invalid --split '{spec}': ratios must sum to 1.0 (got {total:.6f}).")
    if len(values) == 2:
        return values[0], values[1], 0.0
    return values[0], values[1], values[2]


def _normalize_manifest_stem(value: str) -> str:
    text = str(value).strip()
    while text.endswith(".manifest"):
        text = text[: -len(".manifest")]
    return text


def _ensure_suffix(value: str, suffix: str) -> str:
    text = str(value).strip()
    return text if text.endswith(suffix) else f"{text}{suffix}"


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


def _split_merge_sources_by_recording(
    source_specs: Sequence["MergeSourceSpec"],
    *,
    val_recordings: Sequence[str],
    test_recordings: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """The split by recording of the merged frame axis, and its record.

    The rule is the shared one (``split_by_recording``): every frame of a
    source, reviewed negatives included, goes to the split its recording was
    named for, and to train otherwise. Ratios and a seed play no part. The
    record adds the frames each recording gives its split.
    """

    frame_counts = [int(spec.sample_count) for spec in source_specs]
    train_idx, val_idx, test_idx, record, _names = split_by_recording(
        [(spec.source_zarr, count) for spec, count in zip(source_specs, frame_counts)],
        test_recordings=test_recordings,
        val_recordings=val_recordings,
        required=SPLIT_BY_RECORDING_REQUIRED_SPLIT,
    )
    recording_frame_counts = split_recording_row_counts(
        record["source_recordings"], record["source_splits"], frame_counts
    )
    empty = [
        name
        for name in SPLIT_NAMES
        if record[f"{name}_recordings"] and sum(recording_frame_counts[name].values()) == 0
    ]
    if empty:
        raise ValueError(
            f"split by recording leaves {empty} with no frames: the recordings named for it "
            "have no supervised frame."
        )
    return train_idx, val_idx, test_idx, {**record, SPLIT_RECORDING_FRAME_COUNTS_KEY: recording_frame_counts}


def _normalize_input_format(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"gray", "grey", "grayscale"}:
        return "gray"
    if text in {"rgb", "color", "colour"}:
        return "rgb"
    if text == "both":
        return "both"
    return None


_PIXEL_CONTRACT_NAME_ATTRS = (
    "pixel_contract_name",
    "raw_pixel_contract_name",
    "source_pixel_contract_name",
)
_DECODE_BACKEND_ATTRS = (
    "decode_backend",
    "decode_backend_effective",
    "source_decode_backend",
)
_SOURCE_PIXELS_ATTRS = ("source_pixels",)
_APPLIED_RANGE_SEMANTICS_ATTRS = ("applied_range_semantics",)
_SOURCE_PIXEL_CONTRACT_ATTRS = ("source_pixel_contract",)
_SOURCE_PIXEL_RANGE_ATTRS = ("source_pixel_range",)


def _as_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _first_attr_text(
    attrs: Any,
    names: Sequence[str],
    *,
    reads: Optional[SourceReadLog] = None,
    path: str = "",
) -> Optional[str]:
    """The first of ``names`` with a non-empty value in ``attrs``.

    ``reads`` is told each attribute of the source node at ``path`` that was
    read on the way (the pixel-contract and decode attributes of the images).
    """

    for name in names:
        try:
            value = attrs.get(name)
        except Exception:
            value = None
        if reads is not None:
            try:
                present = name in attrs
            except Exception:
                present = False
            reads.note_attribute(path, name, present, value, part="images")
        text = _as_text(value)
        if text:
            return text
    return None


def _raw_image_attr_text(
    raw_group: zarr.Group,
    array_name: str,
    names: Sequence[str],
    reads: Optional[SourceReadLog] = None,
) -> Optional[str]:
    if array_name in raw_group:
        text = _first_attr_text(
            raw_group[array_name].attrs,
            names,
            reads=reads,
            path=f"{raw_group.path}/{array_name}",
        )
        if text:
            return text
    return _first_attr_text(raw_group.attrs, names, reads=reads, path=raw_group.path)


def _collapse_metadata_values(
    values: Sequence[Optional[str]],
    *,
    mixed_label: str,
    partial_label: str,
) -> Optional[str]:
    observed = [str(value) for value in values if value]
    if not observed:
        return None
    if len(observed) != len(values):
        return partial_label
    unique = sorted(set(observed))
    if len(unique) == 1:
        return unique[0]
    if len(unique) > 1:
        return mixed_label
    return None


def _format_raw_metadata_summary(
    source_specs: Sequence[MergeSourceSpec],
    *,
    need_gray: bool,
    need_rgb: bool,
) -> dict[str, Any]:
    contract_names_by_format: dict[str, list[str]] = {}
    decode_backends_by_format: dict[str, list[str]] = {}
    if need_gray:
        contract_names_by_format["gray"] = sorted(
            {str(spec.gray_pixel_contract_name) for spec in source_specs if spec.gray_pixel_contract_name}
        )
        decode_backends_by_format["gray"] = sorted(
            {str(spec.gray_decode_backend) for spec in source_specs if spec.gray_decode_backend}
        )
    if need_rgb:
        contract_names_by_format["rgb"] = sorted(
            {str(spec.rgb_pixel_contract_name) for spec in source_specs if spec.rgb_pixel_contract_name}
        )
        decode_backends_by_format["rgb"] = sorted(
            {str(spec.rgb_decode_backend) for spec in source_specs if spec.rgb_decode_backend}
        )
    return {
        "pixel_contract_names_by_format": contract_names_by_format,
        "decode_backends_by_format": decode_backends_by_format,
        "gray_pixel_contract_name": _collapse_metadata_values(
            [spec.gray_pixel_contract_name for spec in source_specs],
            mixed_label="mixed_raw_video_pixel_contracts",
            partial_label="partial_raw_video_pixel_contracts",
        ),
        "rgb_pixel_contract_name": _collapse_metadata_values(
            [spec.rgb_pixel_contract_name for spec in source_specs],
            mixed_label="mixed_raw_video_pixel_contracts",
            partial_label="partial_raw_video_pixel_contracts",
        ),
        "gray_decode_backend": _collapse_metadata_values(
            [spec.gray_decode_backend for spec in source_specs],
            mixed_label="mixed_decode_backends",
            partial_label="partial_decode_backends",
        ),
        "rgb_decode_backend": _collapse_metadata_values(
            [spec.rgb_decode_backend for spec in source_specs],
            mixed_label="mixed_decode_backends",
            partial_label="partial_decode_backends",
        ),
        "gray_source_pixels": _collapse_metadata_values(
            [spec.gray_source_pixels for spec in source_specs],
            mixed_label="mixed_source_pixels",
            partial_label="partial_source_pixels",
        ),
        "rgb_source_pixels": _collapse_metadata_values(
            [spec.rgb_source_pixels for spec in source_specs],
            mixed_label="mixed_source_pixels",
            partial_label="partial_source_pixels",
        ),
        "gray_applied_range_semantics": _collapse_metadata_values(
            [spec.gray_applied_range_semantics for spec in source_specs],
            mixed_label="mixed_range_semantics",
            partial_label="partial_range_semantics",
        ),
        "rgb_applied_range_semantics": _collapse_metadata_values(
            [spec.rgb_applied_range_semantics for spec in source_specs],
            mixed_label="mixed_range_semantics",
            partial_label="partial_range_semantics",
        ),
        "gray_source_pixel_contract": _collapse_metadata_values(
            [spec.gray_source_pixel_contract for spec in source_specs],
            mixed_label="mixed_source_pixel_contracts",
            partial_label="partial_source_pixel_contracts",
        ),
        "rgb_source_pixel_contract": _collapse_metadata_values(
            [spec.rgb_source_pixel_contract for spec in source_specs],
            mixed_label="mixed_source_pixel_contracts",
            partial_label="partial_source_pixel_contracts",
        ),
        "gray_source_pixel_range": _collapse_metadata_values(
            [spec.gray_source_pixel_range for spec in source_specs],
            mixed_label="mixed_source_pixel_ranges",
            partial_label="partial_source_pixel_ranges",
        ),
        "rgb_source_pixel_range": _collapse_metadata_values(
            [spec.rgb_source_pixel_range for spec in source_specs],
            mixed_label="mixed_source_pixel_ranges",
            partial_label="partial_source_pixel_ranges",
        ),
    }


def _validate_source_image_transforms(
    root: zarr.Group, raw: zarr.Group, training_export: Dict[str, Any]
) -> List[str]:
    """Check the contract v5 box space and per-source transform record.

    Merged zarrs written before contract v5 declare no version and are left as
    they are: their boxes were copied verbatim, which is what v5 writes for
    every kind of source that existed then.
    """

    version = training_export.get("merged_export_contract_version")
    if version is None:
        return []
    if isinstance(version, bool) or not isinstance(version, int) or version < 5:
        return [f"training_export.merged_export_contract_version {version!r} is invalid."]
    errors: List[str] = []
    space = training_export.get("bbox_coordinate_space")
    if space != MERGED_BBOX_COORDINATE_SPACE:
        errors.append(
            f"training_export.bbox_coordinate_space must be "
            f"{MERGED_BBOX_COORDINATE_SPACE!r}, got {space!r}."
        )
    paths = {
        name: f"source_index/{name}"
        for name in (
            "source_dataset_id",
            "source_image_transform_kind",
            "source_image_transform_json",
            "source_image_aspect_changed",
            "source_frame_shape_hw",
        )
    }
    missing = [path for path in paths.values() if path not in root]
    if missing:
        return errors + [f"missing required array {path}." for path in missing]
    source_count = int(np.asarray(root[paths["source_dataset_id"]][:]).shape[0])
    kinds = [str(value) for value in np.asarray(root[paths["source_image_transform_kind"]][:])]
    documents = [str(value) for value in np.asarray(root[paths["source_image_transform_json"]][:])]
    source_shapes = np.asarray(root[paths["source_frame_shape_hw"]][:])
    aspect_changed = np.asarray(root[paths["source_image_aspect_changed"]][:], dtype=bool)
    if (
        len(kinds) != source_count
        or len(documents) != source_count
        or aspect_changed.shape != (source_count,)
    ):
        errors.append("source image transform arrays must have one entry per source.")
        return errors
    if source_shapes.shape != (source_count, 2):
        errors.append(
            f"{paths['source_frame_shape_hw']} must have shape ({source_count}, 2), "
            f"got {tuple(source_shapes.shape)}."
        )
        return errors
    image_name = "images_ds" if "images_ds" in raw else "images_ds_rgb"
    stored_hw = tuple(int(dim) for dim in raw[image_name].shape[1:3])
    for index, (kind, document, source_hw) in enumerate(
        zip(kinds, documents, source_shapes.tolist())
    ):
        source_hw = (int(source_hw[0]), int(source_hw[1]))
        if kind == UNDECLARED_SAME_ASPECT_TRANSFORM_KIND:
            if document:
                errors.append(f"source {index}: an undeclared source records a transform.")
            elif bool(aspect_changed[index]):
                errors.append(f"source {index}: an undeclared source is flagged aspect_changed.")
            elif not direct_resize_preserves_aspect(source_hw, stored_hw):
                errors.append(
                    f"source {index}: undeclared source frame {source_hw} differs in "
                    f"aspect ratio from the stored images {stored_hw}."
                )
            continue
        try:
            transform = json.loads(document)
            recorded_kind = validate_training_image_transform(transform)
            if recorded_kind != "v1":
                require_proven_training_image_recipe(
                    recorded_kind, writer=MERGED_EXPORT_WRITER
                )
        except ValueError as exc:
            errors.append(f"source {index}: {exc}")
            continue
        if recorded_kind != kind:
            errors.append(f"source {index}: kind {kind!r} != transform {recorded_kind!r}.")
        if tuple(transform["stored_shape_hw"]) != stored_hw:
            errors.append(
                f"source {index}: transform stored shape {transform['stored_shape_hw']} "
                f"!= stored images {list(stored_hw)}."
            )
        if tuple(transform["source_shape_hw"]) != source_hw:
            errors.append(
                f"source {index}: transform source shape {transform['source_shape_hw']} "
                f"!= recorded source frame {list(source_hw)}."
            )
        expected_changed = bool(
            transform.get("mode") == "direct_resize"
            and not direct_resize_preserves_aspect(source_hw, stored_hw)
        )
        if bool(aspect_changed[index]) != expected_changed:
            errors.append(
                f"source {index}: source_image_aspect_changed must be {expected_changed}."
            )
    return errors


def validate_merged_training_zarr(
    zarr_path: Path,
    *,
    expected_input_format: Optional[str] = None,
    expected_total_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate current merged training Zarr layout and trainer-facing invariants."""
    root = zarr.open_group(str(zarr_path), mode="r")
    errors: List[str] = []

    if str(root.attrs.get("zarr_purpose", "")).strip().lower() != "training":
        errors.append("root attr zarr_purpose must be 'training'.")

    if "raw_video" not in root:
        errors.append("missing group raw_video.")
    if "refined_detect_runs" not in root:
        errors.append("missing group refined_detect_runs.")
    if "splits" not in root:
        errors.append("missing group splits.")
    if "source_index" not in root:
        errors.append("missing group source_index.")

    if errors:
        raise ValueError("Merged training zarr validation failed:\n- " + "\n- ".join(errors))

    raw = root["raw_video"]
    refined_parent = root["refined_detect_runs"]

    training_export = root.attrs.get("training_export")
    training_export = training_export if isinstance(training_export, dict) else {}
    train_input_format = _normalize_input_format(expected_input_format)
    if train_input_format is None:
        train_input_format = _normalize_input_format(training_export.get("input_format"))

    if train_input_format == "gray" and "images_ds" not in raw:
        errors.append("missing required array raw_video/images_ds for gray training input.")
    if train_input_format == "rgb" and "images_ds_rgb" not in raw:
        errors.append("missing required array raw_video/images_ds_rgb for rgb training input.")
    if "images_ds" not in raw and "images_ds_rgb" not in raw:
        errors.append("raw_video must include at least one of images_ds or images_ds_rgb.")

    latest_run = refined_parent.attrs.get("latest")
    if not latest_run or latest_run not in refined_parent:
        errors.append("refined_detect_runs/latest missing or points to a non-existent run.")
        raise ValueError("Merged training zarr validation failed:\n- " + "\n- ".join(errors))
    instances_path = f"refined_detect_runs/{latest_run}/instances"
    if instances_path not in root:
        errors.append(f"missing required group {instances_path}.")
        raise ValueError("Merged training zarr validation failed:\n- " + "\n- ".join(errors))

    bbox_path = f"{instances_path}/bbox_norm_coords"
    frame_idx_path = f"{instances_path}/frame_indices"
    source_kind_path = f"{instances_path}/source_kind_codes"
    manual_flags_path = f"{instances_path}/manual_edit_flags"
    frame_counts_path = f"{instances_path}/frame_counts"
    source_detect_path = f"{instances_path}/source_detect_row_index"
    instance_key_path = f"{instances_path}/instance_key"
    for path in (
        bbox_path,
        frame_idx_path,
        source_kind_path,
        manual_flags_path,
        frame_counts_path,
        source_detect_path,
        instance_key_path,
    ):
        if path not in root:
            errors.append(f"missing required array {path}.")

    if errors:
        raise ValueError("Merged training zarr validation failed:\n- " + "\n- ".join(errors))

    bbox = np.asarray(root[bbox_path][:])
    frame_indices = np.asarray(root[frame_idx_path][:])
    source_kind_codes = np.asarray(root[source_kind_path][:])
    manual_edit_flags = np.asarray(root[manual_flags_path][:])
    frame_counts = np.asarray(root[frame_counts_path][:])
    source_detect_row_index = np.asarray(root[source_detect_path][:])
    instance_keys = np.asarray(root[instance_key_path][:])

    if bbox.ndim != 2 or int(bbox.shape[1]) != 4:
        errors.append(f"{bbox_path} must have shape (N, 4), got {tuple(int(v) for v in bbox.shape)}.")
    total_instances = int(bbox.shape[0]) if bbox.ndim >= 1 else 0
    sample_axis = str(training_export.get("sample_axis") or "instance").strip().lower()
    if sample_axis == "frame":
        total_samples = int(frame_counts.shape[0]) if frame_counts.ndim == 1 else 0
    else:
        total_samples = total_instances

    if frame_indices.ndim != 1:
        errors.append(f"{frame_idx_path} must be 1D, got ndim={frame_indices.ndim}.")
    if source_kind_codes.ndim != 1:
        errors.append(f"{source_kind_path} must be 1D, got ndim={source_kind_codes.ndim}.")
    if manual_edit_flags.ndim != 1:
        errors.append(f"{manual_flags_path} must be 1D, got ndim={manual_edit_flags.ndim}.")
    if source_detect_row_index.ndim != 1:
        errors.append(f"{source_detect_path} must be 1D, got ndim={source_detect_row_index.ndim}.")
    if instance_keys.shape != (total_instances,):
        errors.append(
            f"{instance_key_path} must have exact shape ({total_instances},), "
            f"got {instance_keys.shape}."
        )
    elif instance_keys.dtype != np.dtype(np.uint64):
        errors.append(
            f"{instance_key_path} must use exact uint64 dtype, got {instance_keys.dtype}."
        )
    elif np.unique(instance_keys).shape[0] != total_instances:
        errors.append(f"{instance_key_path} values must be unique.")
    if frame_counts.ndim != 1:
        errors.append(f"{frame_counts_path} must be 1D, got ndim={frame_counts.ndim}.")
    if frame_indices.ndim == 1 and frame_indices.shape[0] != total_instances:
        errors.append(f"{frame_idx_path} length mismatch ({frame_indices.shape[0]} != {total_instances}).")
    for path, arr in (
        (source_kind_path, source_kind_codes),
        (manual_flags_path, manual_edit_flags),
        (source_detect_path, source_detect_row_index),
    ):
        if arr.ndim == 1 and arr.shape[0] != total_instances:
            errors.append(f"{path} length mismatch ({arr.shape[0]} != {total_instances}).")

    if frame_indices.ndim == 1 and not np.issubdtype(frame_indices.dtype, np.integer):
        errors.append(f"{frame_idx_path} must be integer dtype, got {frame_indices.dtype}.")
    if source_kind_codes.ndim == 1 and not np.issubdtype(source_kind_codes.dtype, np.integer):
        errors.append(f"{source_kind_path} must be integer dtype, got {source_kind_codes.dtype}.")
    if source_detect_row_index.ndim == 1 and not np.issubdtype(source_detect_row_index.dtype, np.integer):
        errors.append(f"{source_detect_path} must be integer dtype, got {source_detect_row_index.dtype}.")
    if manual_edit_flags.ndim == 1 and not np.issubdtype(manual_edit_flags.dtype, np.bool_):
        errors.append(f"{manual_flags_path} must be bool dtype, got {manual_edit_flags.dtype}.")
    if frame_indices.ndim == 1 and frame_indices.shape[0] == total_instances:
        frame_indices_i64 = frame_indices.astype(np.int64, copy=False)
        if frame_indices_i64.size and (
            int(frame_indices_i64.min()) < 0
            or int(frame_indices_i64.max()) >= total_samples
        ):
            errors.append(f"{frame_idx_path} contains indices outside the frame sample axis.")
        if frame_indices_i64.size > 1 and np.any(np.diff(frame_indices_i64) < 0):
            errors.append(f"{frame_idx_path} must be ordered by nondecreasing frame index.")
    if source_kind_codes.ndim == 1 and source_kind_codes.size > 0:
        source_codes = np.unique(source_kind_codes.astype(np.int64, copy=False))
        valid_codes = {int(value) for value in REFINED_SOURCE_KIND_CODE_MAP.values()}
        invalid_codes = [int(code) for code in source_codes.tolist() if int(code) not in valid_codes]
        if invalid_codes:
            errors.append(f"{source_kind_path} contains invalid codes: {sorted(set(invalid_codes))}.")
        interpolated_code = int(REFINED_SOURCE_KIND_CODE_MAP["interpolated"])
        interpolated_count = int(np.count_nonzero(source_kind_codes == interpolated_code))
        if interpolated_count:
            errors.append(
                f"{source_kind_path} contains {interpolated_count} interpolated rows; "
                "new merged exports must be interpolation-free."
            )
    if frame_counts.ndim == 1 and int(np.sum(frame_counts, dtype=np.int64)) != total_instances:
        errors.append(
            f"{frame_counts_path} must sum to instance count "
            f"({int(np.sum(frame_counts, dtype=np.int64))} != {total_instances})."
        )
    if (
        frame_counts.ndim == 1
        and frame_indices.ndim == 1
        and (
            frame_indices.size == 0
            or (
                int(frame_indices.min()) >= 0
                and int(frame_indices.max()) < int(frame_counts.shape[0])
            )
        )
    ):
        observed_counts = np.bincount(
            frame_indices.astype(np.int64, copy=False),
            minlength=int(frame_counts.shape[0]),
        ).astype(np.int64, copy=False)
        if not np.array_equal(
            observed_counts, frame_counts.astype(np.int64, copy=False)
        ):
            errors.append(f"{frame_counts_path} does not exactly index {frame_idx_path}.")

    if sample_axis == "frame":
        if DETECTION_TRAINING_SUPERVISION_GROUP not in root:
            errors.append(
                f"missing required group {DETECTION_TRAINING_SUPERVISION_GROUP}."
            )
        elif frame_counts.ndim == 1:
            try:
                validate_exported_frame_supervision(
                    root[DETECTION_TRAINING_SUPERVISION_GROUP],
                    frame_counts=frame_counts,
                )
            except ValueError as exc:
                errors.append(str(exc))
    elif sample_axis != "instance":
        errors.append(f"unsupported training sample_axis {sample_axis!r}.")

    if expected_total_samples is not None and int(expected_total_samples) != total_samples:
        errors.append(f"total sample mismatch ({total_samples} != expected {int(expected_total_samples)}).")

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
    combined = np.concatenate([train_idx, val_idx, test_idx]) if total_samples > 0 else np.empty(0, dtype=np.int64)
    if total_samples > 0:
        if combined.size != total_samples:
            errors.append(
                "split coverage mismatch "
                f"(train+val+test={combined.size} but total_samples={total_samples})."
            )
        elif np.unique(combined).size != total_samples:
            errors.append("split coverage must be exact and non-duplicated across all split arrays.")

    src_dataset_idx_path = "source_index/source_dataset_idx"
    src_frame_idx_path = "source_index/source_frame_idx"
    src_dataset_id_path = "source_index/source_dataset_id"
    src_zarr_path_path = "source_index/source_zarr_path"
    for path in (src_dataset_idx_path, src_frame_idx_path, src_dataset_id_path, src_zarr_path_path):
        if path not in root:
            errors.append(f"missing required array {path}.")

    if not errors:
        source_dataset_idx = np.asarray(root[src_dataset_idx_path][:])
        source_frame_idx = np.asarray(root[src_frame_idx_path][:])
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
        if source_dataset_id.ndim != 1 or source_zarr_path.ndim != 1:
            errors.append("source_index/source_dataset_id and source_index/source_zarr_path must be 1D arrays.")
        elif source_dataset_id.shape[0] != source_zarr_path.shape[0]:
            errors.append(
                "source_index/source_dataset_id and source_index/source_zarr_path length mismatch "
                f"({source_dataset_id.shape[0]} != {source_zarr_path.shape[0]})."
            )
        elif total_samples > 0 and source_dataset_id.shape[0] == 0:
            errors.append("source index mapping arrays are empty but dataset has samples.")

        if source_dataset_idx.ndim == 1 and np.issubdtype(source_dataset_idx.dtype, np.integer):
            source_dataset_idx_i64 = source_dataset_idx.astype(np.int64, copy=False)
            if source_dataset_idx_i64.size > 0 and int(source_dataset_idx_i64.min()) < 0:
                errors.append(f"{src_dataset_idx_path} contains negative indices.")
            if source_dataset_id.ndim == 1 and source_dataset_id.shape[0] > 0 and source_dataset_idx_i64.size > 0:
                max_idx = int(source_dataset_idx_i64.max())
                if max_idx >= int(source_dataset_id.shape[0]):
                    errors.append(
                        f"{src_dataset_idx_path} has value {max_idx} outside mapping length {source_dataset_id.shape[0]}."
                    )
        else:
            errors.append(f"{src_dataset_idx_path} must be integer dtype.")

        if source_frame_idx.ndim == 1 and np.issubdtype(source_frame_idx.dtype, np.integer):
            source_frame_idx_i64 = source_frame_idx.astype(np.int64, copy=False)
            if source_frame_idx_i64.size > 0 and int(source_frame_idx_i64.min()) < 0:
                errors.append(f"{src_frame_idx_path} contains negative indices.")
        else:
            errors.append(f"{src_frame_idx_path} must be integer dtype.")

        optional_source_vectors = (
            ("source_index/source_instance_dataset_idx", np.integer, True),
            ("source_index/source_roi_idx", np.integer, True),
            ("source_index/source_refined_row_ids", np.integer, False),
            ("source_index/source_detect_row_index", np.integer, False),
        )
        for opt_path, dtype_kind, require_nonnegative in optional_source_vectors:
            if opt_path not in root:
                continue
            opt_arr = np.asarray(root[opt_path][:])
            if opt_arr.ndim != 1 or opt_arr.shape[0] != total_instances:
                errors.append(
                    f"{opt_path} must be 1D length N ({total_instances}), "
                    f"got {opt_arr.shape}."
                )
                continue
            if not np.issubdtype(opt_arr.dtype, dtype_kind):
                errors.append(f"{opt_path} must be integer dtype, got {opt_arr.dtype}.")
                continue
            opt_i64 = opt_arr.astype(np.int64, copy=False)
            if require_nonnegative and opt_i64.size > 0 and int(opt_i64.min()) < 0:
                errors.append(f"{opt_path} contains negative indices.")

    # A split by recording: the record, the stored indices and the source index must agree.
    split_record = training_export.get("split")
    recorded_strategy = split_record.get("strategy") if isinstance(split_record, dict) else None
    stored_strategy = root["splits"].attrs.get("strategy")
    if SPLIT_STRATEGY_BY_RECORDING in (recorded_strategy, stored_strategy):
        if recorded_strategy != stored_strategy:
            errors.append(
                f"split strategy disagrees: training_export.split records {recorded_strategy!r}, "
                f"splits attrs record {stored_strategy!r}."
            )
        elif not errors:
            errors.extend(
                check_split_by_recording(
                    split_record,
                    source_paths=[str(value) for value in np.asarray(root[src_zarr_path_path][:]).tolist()],
                    row_source_index=np.asarray(root[src_dataset_idx_path][:]),
                    split_indices={"train": train_idx, "val": val_idx, "test": test_idx},
                    row_counts_key=SPLIT_RECORDING_FRAME_COUNTS_KEY,
                    required=SPLIT_BY_RECORDING_REQUIRED_SPLIT,
                )
            )

    errors.extend(_validate_source_image_transforms(root, raw, training_export))

    if errors:
        raise ValueError("Merged training zarr validation failed:\n- " + "\n- ".join(errors))

    return {
        "zarr_path": str(zarr_path),
        "run_name": str(latest_run),
        "instances_path": instances_path,
        "training_input_format": train_input_format,
        "total_samples": int(total_samples),
        "total_instances": int(total_instances),
        "sample_axis": sample_axis,
        "split_counts": {
            "train": int(train_idx.shape[0]),
            "val": int(val_idx.shape[0]),
            "test": int(test_idx.shape[0]),
        },
        "source_count": int(np.asarray(root[src_dataset_id_path][:]).shape[0]),
        # Present only for a split by recording, whose extra checks then ran.
        **(
            {"split_strategy": SPLIT_STRATEGY_BY_RECORDING}
            if recorded_strategy == SPLIT_STRATEGY_BY_RECORDING
            else {}
        ),
    }


def _resolve_frame_indices_path(
    root: zarr.Group, dataset: DatasetManifest, reads: Optional[SourceReadLog] = None
) -> Optional[str]:
    candidates: List[str] = []
    if dataset.crop_run:
        candidates.append(f"crop_runs/{dataset.crop_run}/frame_indices")
    bbox_path = dataset.bbox_array_path
    if bbox_path.endswith("/bbox_norm_coords"):
        candidates.append(f"{bbox_path.rsplit('/', 1)[0]}/frame_indices")
    if bbox_path.startswith("detect_runs/") and bbox_path.count("/") >= 2:
        run = bbox_path.split("/")[1]
        candidates.append(f"detect_runs/{run}/frame_indices")
    for candidate in candidates:
        if candidate in root:
            return candidate
        if reads is not None:
            reads.note_absent(candidate)
    return None


def _resolve_detection_source_path(
    root: zarr.Group, dataset: DatasetManifest, reads: Optional[SourceReadLog] = None
) -> Optional[str]:
    candidates: List[str] = []
    if dataset.crop_run:
        candidates.append(f"crop_runs/{dataset.crop_run}/detection_source")
    bbox_path = dataset.bbox_array_path
    if bbox_path.endswith("/bbox_norm_coords"):
        candidates.append(f"{bbox_path.rsplit('/', 1)[0]}/detection_source")
    if dataset.detection_source_path:
        source_path = dataset.detection_source_path.rstrip("/")
        candidates.append(source_path)
        if not source_path.endswith("/detection_source"):
            candidates.append(f"{source_path}/detection_source")
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate not in root:
            if reads is not None:
                reads.note_absent(candidate)
            continue
        if isinstance(root[candidate], zarr.Array):
            return candidate
    return None


def _resolve_bbox_parent_group(root: zarr.Group, bbox_path: str) -> Optional[zarr.Group]:
    if "/" not in bbox_path:
        return None
    parent_path = bbox_path.rsplit("/", 1)[0]
    if parent_path not in root:
        return None
    group = root[parent_path]
    return group if isinstance(group, zarr.Group) else None


def _store_relative_path(path: str) -> str:
    return str(path).strip("/")


def _source_attr(
    reads: Optional[SourceReadLog],
    node: Any,
    name: str,
    *,
    part: str = "labels",
) -> Tuple[bool, Any]:
    """One attribute of a source group or array: whether it is there, and its value.

    The read is noted in ``reads`` for ``training_export.source_run_digests``
    (``part`` says whether it decides labels or images).
    """

    attrs = node.attrs
    present = name in attrs
    value = attrs.get(name) if present else None
    if reads is not None:
        reads.note_attribute(node.path, name, present, value, part=part)
    return present, value


def _read_optional_source_vector(
    group: Optional[zarr.Group],
    name: str,
    *,
    expected_len: int,
    dtype: np.dtype | type,
    reads: Optional[SourceReadLog] = None,
) -> Optional[np.ndarray]:
    if group is None or name not in group:
        if reads is not None and group is not None:
            reads.note_absent(f"{group.path}/{name}")
        return None
    stored = np.asarray(group[name][:])
    if reads is not None:
        reads.note_array(f"{group.path}/{name}", stored)
    arr = np.asarray(stored, dtype=dtype).reshape(-1)
    if int(arr.shape[0]) != int(expected_len):
        raise ValueError(f"{name} length mismatch ({arr.shape[0]} != {expected_len}).")
    return arr


def _read_required_source_instance_keys(
    group: Optional[zarr.Group],
    *,
    expected_len: int,
    source_zarr: Path,
    reads: Optional[SourceReadLog] = None,
) -> np.ndarray:
    """Read the exact stable observation identities for one merged source.

    A merged export is a new physical artifact, not a new observation lineage.
    Positional row numbers therefore are not an acceptable replacement for the
    source ``instance_key`` values, especially when a frame may contain more
    than one reviewed detection.
    """

    if group is None or "instance_key" not in group:
        raise ValueError(
            f"{source_zarr}: canonical merged export requires source instance_key."
        )
    node = group["instance_key"]
    if np.dtype(node.dtype) != np.dtype(np.uint64):
        raise ValueError(
            f"{source_zarr}: source instance_key must use exact uint64 dtype; "
            f"got {node.dtype}."
        )
    stored = np.asarray(node[:])
    if reads is not None:
        reads.note_array(f"{group.path}/instance_key", stored)
    keys = np.asarray(stored, dtype=np.uint64).reshape(-1)
    if keys.shape != (int(expected_len),):
        raise ValueError(
            f"{source_zarr}: instance_key length mismatch "
            f"({keys.shape[0]} != {expected_len})."
        )
    if np.unique(keys).shape[0] != keys.shape[0]:
        raise ValueError(f"{source_zarr}: source instance_key values are not unique.")
    return keys


def _source_kind_payload_for_merge(
    *,
    source_zarr: Path,
    spec: MergeSourceSpec,
    source_group: Optional[zarr.Group],
    detection_source: np.ndarray,
    row_count: int,
    reads: Optional[SourceReadLog] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Dict[str, int]]:
    """Return canonical refined-instance payload vectors for one source dataset.

    New merged exports are canonical sparse refined-detect datasets. Legacy
    ``detection_source`` is still read only to reject old interpolated rows before
    they are copied into a new export.
    """

    reverse_kind_map = {int(value): str(key) for key, value in REFINED_SOURCE_KIND_CODE_MAP.items()}
    source_kind_codes = _read_optional_source_vector(
        source_group,
        "source_kind_codes",
        expected_len=row_count,
        dtype=np.int8,
        reads=reads,
    )
    if source_kind_codes is not None:
        invalid_codes = sorted(
            {
                int(code)
                for code in np.unique(source_kind_codes.astype(np.int64, copy=False)).tolist()
                if int(code) not in reverse_kind_map
            }
        )
        if invalid_codes:
            raise ValueError(f"{source_zarr}: source_kind_codes contains unknown codes: {invalid_codes}.")
        interpolated_code = int(REFINED_SOURCE_KIND_CODE_MAP["interpolated"])
        interpolated_count = int(np.count_nonzero(source_kind_codes == interpolated_code))
        if interpolated_count:
            raise ValueError(
                f"{source_zarr}: merged canonical detection export refuses {interpolated_count} "
                "legacy interpolated rows. Review/migrate/exclude them before exporting."
            )
        source_kind_labels = np.asarray(
            [reverse_kind_map[int(code)] for code in source_kind_codes.tolist()],
            dtype=object,
        )
    else:
        if detection_source.shape[0] != row_count:
            raise ValueError(
                f"{source_zarr}: detection_source length mismatch ({detection_source.shape[0]} != {row_count})."
            )
        interpolated_count = int(np.count_nonzero(detection_source != 0))
        if interpolated_count:
            raise ValueError(
                f"{source_zarr}: merged canonical detection export refuses {interpolated_count} "
                "legacy interpolated detection_source rows. Review/migrate/exclude them before exporting."
            )
        default_kind = "manual" if str(spec.detection_source_type).strip().lower() == "manual" else "raw_detect"
        source_kind_labels = np.full(row_count, default_kind, dtype=object)

    manual_edit_flags = _read_optional_source_vector(
        source_group,
        "manual_edit_flags",
        expected_len=row_count,
        dtype=bool,
        reads=reads,
    )
    if manual_edit_flags is None:
        manual_edit_flags = source_kind_labels == "manual"

    reason_labels = (
        read_reason_labels(source_group, reads=reads)
        if source_group is not None
        else None
    )
    if reason_labels is None or int(np.asarray(reason_labels).reshape(-1).shape[0]) != row_count:
        reason_labels = np.asarray(source_kind_labels, dtype=object)
    else:
        reason_labels = np.asarray(reason_labels, dtype=object).reshape(-1)

    confidence_scores = _read_optional_source_vector(
        source_group,
        "confidence_scores",
        expected_len=row_count,
        dtype=np.float32,
        reads=reads,
    )
    if confidence_scores is None:
        confidence_scores = _read_optional_source_vector(
            source_group,
            "scores",
            expected_len=row_count,
            dtype=np.float32,
            reads=reads,
        )
    class_ids = _read_optional_source_vector(
        source_group,
        "class_ids",
        expected_len=row_count,
        dtype=np.int32,
        reads=reads,
    )

    code_by_label = {str(key): int(value) for key, value in REFINED_SOURCE_KIND_CODE_MAP.items()}
    source_kind_counts: Dict[str, int] = {}
    for label in source_kind_labels.tolist():
        key = str(code_by_label[str(label)])
        source_kind_counts[key] = source_kind_counts.get(key, 0) + 1
    return (
        source_kind_labels,
        manual_edit_flags.astype(bool, copy=False),
        reason_labels,
        confidence_scores,
        class_ids,
        source_kind_counts,
    )


def _sanitize_dataset_id(dataset: DatasetManifest, ordinal: int) -> str:
    if dataset.dataset_id:
        return dataset.dataset_id
    if dataset.session_uuid:
        return dataset.session_uuid
    return f"{dataset.name}_{ordinal}"


def _normalize_chunks(chunks: Optional[Tuple[int, ...]], shape: Tuple[int, ...]) -> Tuple[int, ...]:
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


def _copy_indexed_frames(
    src_array: zarr.Array,
    frame_indices: np.ndarray,
    dest_array: zarr.Array,
    dest_start: int,
    *,
    batch_size: int = 128,
    on_copied: Optional[Callable[[int], None]] = None,
    on_source_block: Optional[Callable[[np.ndarray], None]] = None,
) -> None:
    """Copy the frames at ``frame_indices``, in that order, into ``dest_array``.

    ``on_source_block`` receives each block as it was read from the source,
    in the order read, which is the order of ``frame_indices``.
    """

    if frame_indices.size == 0:
        return
    batch_size = max(1, int(batch_size))
    total = int(frame_indices.shape[0])

    # Fast path: fully contiguous source slice can be copied in one operation.
    if total > 0:
        first = int(frame_indices[0])
        expected = np.arange(first, first + total, dtype=np.int64)
        if np.array_equal(frame_indices.astype(np.int64, copy=False), expected):
            block = src_array[first : first + total]
            if on_source_block is not None:
                on_source_block(block)
            dest_array[dest_start : dest_start + total] = block
            if on_copied is not None:
                on_copied(total)
            return

    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        selection = frame_indices[start:stop]
        if selection.size == 0:
            continue

        # Secondary fast path: batch itself is contiguous.
        if selection.size > 1 and np.all(np.diff(selection.astype(np.int64, copy=False)) == 1):
            batch_first = int(selection[0])
            batch_last = int(selection[-1]) + 1
            batch = src_array[batch_first:batch_last, ...]
        else:
            try:
                batch = src_array.vindex[selection, ...]
            except Exception:
                batch = np.stack([src_array[int(idx)] for idx in selection], axis=0)
        if on_source_block is not None:
            on_source_block(batch)
        dest_array[dest_start + start : dest_start + stop] = batch
        if on_copied is not None:
            on_copied(stop - start)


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


def _read_optional_vector(
    group: zarr.Group,
    names: Sequence[str],
    *,
    expected_len: int,
    dtype: np.dtype | type,
    reads: Optional[SourceReadLog] = None,
) -> Optional[np.ndarray]:
    for name in names:
        if name not in group:
            if reads is not None:
                reads.note_absent(f"{group.path}/{name}")
            continue
        stored = np.asarray(group[name][:])
        if reads is not None:
            reads.note_array(f"{group.path}/{name}", stored)
        arr = np.asarray(stored, dtype=dtype)
        if arr.ndim == 1 and int(arr.shape[0]) == int(expected_len):
            return arr
    return None


def _candidate_lineage_groups(
    root: zarr.Group,
    *,
    bbox_path: str,
    crop_run: Optional[str] = None,
    frame_indices_path: Optional[str] = None,
) -> List[zarr.Group]:
    paths: List[str] = []
    if crop_run:
        paths.append(f"crop_runs/{crop_run}")
    if frame_indices_path and "/" in frame_indices_path:
        paths.append(frame_indices_path.rsplit("/", 1)[0])
    if bbox_path and "/" in bbox_path:
        paths.append(bbox_path.rsplit("/", 1)[0])

    groups: List[zarr.Group] = []
    seen: set[str] = set()
    for path in paths:
        if not path or path in seen or path not in root:
            continue
        seen.add(path)
        group = root[path]
        if isinstance(group, zarr.Group):
            groups.append(group)
    return groups


def _resolve_source_row_identity(
    root: zarr.Group,
    *,
    bbox_path: str,
    total_rows: int,
    crop_run: Optional[str] = None,
    frame_indices_path: Optional[str] = None,
    reads: Optional[SourceReadLog] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    refined = None
    detect = None
    for group in _candidate_lineage_groups(
        root,
        bbox_path=bbox_path,
        crop_run=crop_run,
        frame_indices_path=frame_indices_path,
    ):
        if refined is None:
            refined = _read_optional_vector(
                group,
                ("source_refined_row_ids", "refined_row_ids"),
                expected_len=total_rows,
                dtype=np.int64,
                reads=reads,
            )
        if detect is None:
            detect = _read_optional_vector(
                group,
                ("source_detect_row_index",),
                expected_len=total_rows,
                dtype=np.int32,
                reads=reads,
            )
        if refined is not None and detect is not None:
            break

    if refined is None:
        refined = np.full((total_rows,), -1, dtype=np.int64)
    else:
        refined = refined.astype(np.int64, copy=False)
    if detect is None:
        detect = np.full((total_rows,), -1, dtype=np.int32)
    else:
        detect = detect.astype(np.int32, copy=False)
    return refined, detect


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
            existing_query_filter = _json_dict(existing["query_filter"]) if existing else None
            existing_invocation = _json_dict(existing["invocation_json"]) if existing else None
            registry.upsert_training_set(
                set_id=set_id,
                name=set_name or (existing["name"] if existing else None),
                task_type="detect",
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
            metadata={"producer": "export_detect_training_zarr"},
        )
        return str(dataset_id), linked
    finally:
        registry.close()


def _plain_json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return int(value)


_ROOT_SIZE_EVIDENCE = "root height/width attrs"


def _recorded_source_frame_hw(
    root: zarr.Group,
    raw: zarr.Group,
    source_zarr: Path,
    reads: Optional[SourceReadLog] = None,
) -> Tuple[Optional[Tuple[int, int]], Tuple[str, ...]]:
    """Return the source frame [height, width] the store records, and where.

    Evidence: ``raw_video/images_full``, ``raw_video.attrs.original_resolution``
    ([height, width], written by every per-recording training writer) and root
    ``height``/``width``. All that are present must agree.
    """

    recorded: Dict[str, Tuple[int, int]] = {}
    if "images_full" in raw:
        shape = tuple(int(dim) for dim in raw["images_full"].shape)
        if reads is not None:
            reads.note_attribute(
                f"{raw.path}/images_full", NODE_ROW_SHAPE, True, list(shape[1:])
            )
        if len(shape) >= 3:
            recorded["raw_video/images_full"] = (shape[1], shape[2])
    elif reads is not None:
        reads.note_absent(f"{raw.path}/images_full")
    _, original = _source_attr(reads, raw, "original_resolution")
    if original is not None:
        values = list(original) if isinstance(original, (list, tuple)) else []
        if len(values) != 2 or any(_positive_int(value) is None for value in values):
            raise ValueError(
                f"{source_zarr}: raw_video.original_resolution {original!r} is not "
                "[height, width] of positive integers."
            )
        recorded["raw_video.original_resolution"] = (int(values[0]), int(values[1]))
    height = _positive_int(_source_attr(reads, root, "height")[1])
    width = _positive_int(_source_attr(reads, root, "width")[1])
    if height is not None and width is not None:
        recorded[_ROOT_SIZE_EVIDENCE] = (height, width)
    if len(set(recorded.values())) > 1:
        raise ValueError(
            f"{source_zarr}: recorded source frame sizes disagree: {recorded}."
        )
    hw = next(iter(recorded.values())) if recorded else None
    return hw, tuple(sorted(recorded))


def _resolve_source_image_geometry(
    root: zarr.Group,
    raw: zarr.Group,
    *,
    stored_hw: Tuple[int, int],
    source_zarr: Path,
    reads: Optional[SourceReadLog] = None,
) -> SourceImageGeometry:
    """Read how a source's stored images were made, or refuse the source.

    A recorded transform must be well formed (``validate_training_image_transform``),
    agree wherever it is recorded, and match the stored image and any recorded
    source frame size. A source with no recorded transform is accepted only when
    its source frame has the stored image's aspect ratio, so that a plain resize
    is the only thing that could have made it.
    """

    declared: Dict[str, Any] = {}
    present, value = _source_attr(reads, raw, "downsample_transform")
    if present:
        declared["raw_video.downsample_transform"] = value
    for name in ("images_ds", "images_ds_rgb"):
        if name not in raw:
            if reads is not None:
                reads.note_absent(f"{raw.path}/{name}")
            continue
        present, value = _source_attr(reads, raw[name], "source_to_stored_transform")
        if present:
            declared[f"raw_video/{name}.source_to_stored_transform"] = value
    recorded_hw, evidence = _recorded_source_frame_hw(root, raw, source_zarr, reads)

    if declared:
        documents = [_plain_json(value) for value in declared.values()]
        transform = documents[0]
        if any(document != transform for document in documents[1:]):
            raise ValueError(
                f"{source_zarr}: recorded image transforms disagree: {sorted(declared)}."
            )
        try:
            kind = validate_training_image_transform(transform)
            if kind != "v1":
                require_proven_training_image_recipe(kind, writer=MERGED_EXPORT_WRITER)
        except ValueError as exc:
            raise ValueError(f"{source_zarr}: {exc}") from exc
        source_hw = (
            int(transform["source_shape_hw"][0]),
            int(transform["source_shape_hw"][1]),
        )
        transform_stored_hw = (
            int(transform["stored_shape_hw"][0]),
            int(transform["stored_shape_hw"][1]),
        )
        if transform_stored_hw != stored_hw:
            raise ValueError(
                f"{source_zarr}: image transform stored shape {transform_stored_hw} "
                f"!= stored images {stored_hw}."
            )
        if recorded_hw is not None and recorded_hw != source_hw:
            raise ValueError(
                f"{source_zarr}: image transform source shape {source_hw} != "
                f"recorded source frame {recorded_hw}."
            )
        # A v2 recipe always shifts boxes (its sampling has no half-pixel
        # offset), so only an unpadded v1 resize is an identity.
        identity = (
            kind == "v1"
            and list(transform["padding_tblr"]) == [0, 0, 0, 0]
            and list(transform["resized_shape_hw"]) == list(transform["stored_shape_hw"])
        )
        return SourceImageGeometry(
            kind=kind,
            transform=transform,
            source_hw=source_hw,
            stored_hw=stored_hw,
            identity=identity,
            aspect_changed=bool(
                transform.get("mode") == "direct_resize"
                and not direct_resize_preserves_aspect(source_hw, stored_hw)
            ),
        )

    if recorded_hw is None:
        raise ValueError(
            f"{source_zarr}: no recorded image transform and no recorded source "
            "frame size (raw_video/images_full or root height/width), so the "
            "stored boxes cannot be shown to match the stored images."
        )
    if evidence == (_ROOT_SIZE_EVIDENCE,) and recorded_hw == stored_hw:
        # Some writers set root height/width to the stored size; alone it
        # cannot tell a square frame from a stretched non-square one.
        raise ValueError(
            f"{source_zarr}: no recorded image transform, and the only recorded "
            f"frame size is root height/width {recorded_hw}, equal to the stored "
            "images; that cannot distinguish a resize from a stretch. Record "
            "raw_video.original_resolution or the image transform."
        )
    if not direct_resize_preserves_aspect(recorded_hw, stored_hw):
        raise ValueError(
            f"{source_zarr}: source frame {recorded_hw} and stored images "
            f"{stored_hw} differ in aspect ratio and the store records no image "
            "transform; a stretch or letterbox was never declared. Re-import "
            "the source with a recorded transform."
        )
    return SourceImageGeometry(
        kind=UNDECLARED_SAME_ASPECT_TRANSFORM_KIND,
        transform=None,
        source_hw=recorded_hw,
        stored_hw=stored_hw,
        identity=True,
    )


def _require_source_normalised_boxes(
    bbox_group: Optional[zarr.Group],
    geometry: SourceImageGeometry,
    *,
    bbox_path: str,
    source_zarr: Path,
    reads: Optional[SourceReadLog] = None,
) -> None:
    """Refuse to move boxes that are not declared normalised to the source frame.

    Writers declare the box space per run (``bbox_norm_reference_space``, written
    by ``refined_detect_curation``); boxes may already be normalised to an
    inference image. For an identity geometry both spaces are the same numbers,
    so nothing is required.
    """

    if geometry.identity:
        return
    attrs = bbox_group.attrs if bbox_group is not None else {}
    space = attrs.get("bbox_norm_reference_space")
    width = attrs.get("bbox_norm_reference_width")
    height = attrs.get("bbox_norm_reference_height")
    if reads is not None and bbox_group is not None:
        for name, value in (
            ("bbox_norm_reference_space", space),
            ("bbox_norm_reference_width", width),
            ("bbox_norm_reference_height", height),
        ):
            reads.note_attribute(bbox_group.path, name, name in attrs, value)
    source_h, source_w = geometry.source_hw
    if (
        space != "source_image"
        or _positive_int(width) != source_w
        or _positive_int(height) != source_h
    ):
        raise ValueError(
            f"{source_zarr}: {bbox_path} must be declared normalised to the "
            f"source frame (bbox_norm_reference_space='source_image', reference "
            f"width/height {source_w}x{source_h}) before transform {geometry.kind!r} "
            f"can map it; found space={space!r}, width={width!r}, height={height!r}."
        )


def _source_boxes_to_stored(
    bbox: np.ndarray, geometry: SourceImageGeometry, *, source_zarr: Path
) -> np.ndarray:
    """Map source-normalised cxcywh boxes onto the stored image."""

    if geometry.transform is None:
        return bbox
    mapped = source_to_stored_boxes(bbox, geometry.transform)
    if geometry.identity:
        # Copy verbatim so existing kinds of source export identical bytes;
        # the mapping must agree that nothing moves.
        if not np.allclose(mapped, bbox, rtol=0.0, atol=1e-6, equal_nan=True):
            raise RuntimeError(
                f"{source_zarr}: an unpadded resize moved boxes; refusing to export."
            )
        return bbox
    return mapped.astype(np.float32)


def _discover_merge_sources(
    manifest: TrainingManifest,
    *,
    need_gray: bool,
    need_rgb: bool,
    required_pixel_contract_name: Optional[str] = None,
) -> Tuple[List[MergeSourceSpec], Dict[str, Any]]:
    specs: List[MergeSourceSpec] = []
    gray_shape: Optional[Tuple[int, ...]] = None
    rgb_shape: Optional[Tuple[int, ...]] = None
    gray_dtype: Optional[np.dtype] = None
    rgb_dtype: Optional[np.dtype] = None
    gray_chunks: Optional[Tuple[int, ...]] = None
    rgb_chunks: Optional[Tuple[int, ...]] = None
    fps_values: List[float] = []

    for ordinal, dataset in enumerate(manifest.datasets):
        source_zarr = Path(dataset.zarr_path)
        root = open_zarr_group_direct(source_zarr, mode="r")
        if "raw_video" not in root:
            raise KeyError(f"{source_zarr}: missing raw_video group.")
        raw = root["raw_video"]
        # A manifest that names its box run (prepare_detect_training --refined-run)
        # has that run admitted again here; a manifest without the record is unchanged.
        verify_manifest_box_source(
            root, dataset, manifest=manifest, source_zarr=source_zarr
        )
        # What planning reads from this source; the copy adds to it.
        reads = SourceReadLog()

        has_gray = "images_ds" in raw
        has_rgb = "images_ds_rgb" in raw
        if need_gray and not has_gray:
            raise KeyError(f"{source_zarr}: required raw_video/images_ds is missing.")
        if need_rgb and not has_rgb:
            raise KeyError(f"{source_zarr}: required raw_video/images_ds_rgb is missing.")

        bbox = root[dataset.bbox_array_path]
        if len(bbox.shape) != 2 or int(bbox.shape[1]) != 4:
            raise ValueError(f"{source_zarr}: bbox array '{dataset.bbox_array_path}' must have shape (N, 4).")
        instance_count = int(bbox.shape[0])

        frame_indices_path = _resolve_frame_indices_path(root, dataset, reads)
        detection_source_path = _resolve_detection_source_path(root, dataset, reads)

        image_frame_counts = []
        if has_gray:
            image_frame_counts.append(int(raw["images_ds"].shape[0]))
        if has_rgb:
            image_frame_counts.append(int(raw["images_ds_rgb"].shape[0]))
        if not image_frame_counts or len(set(image_frame_counts)) != 1:
            raise ValueError(
                f"{source_zarr}: gray/RGB image axes must resolve to one frame count; "
                f"observed {image_frame_counts}."
            )
        supervision_plan = build_detection_frame_supervision_plan(
            root,
            bbox_path=dataset.bbox_array_path,
            frame_indices_path=frame_indices_path,
            n_frames=image_frame_counts[0],
            reads=reads,
        )
        sample_count = supervision_plan.frame_count
        # Pixel attributes are recorded for the image formats this export copies.
        gray_reads = reads if need_gray else None
        rgb_reads = reads if need_rgb else None

        dataset_gray_shape = tuple(int(dim) for dim in raw["images_ds"].shape[1:]) if has_gray else None
        dataset_rgb_shape = tuple(int(dim) for dim in raw["images_ds_rgb"].shape[1:]) if has_rgb else None
        dataset_gray_dtype = np.dtype(raw["images_ds"].dtype) if has_gray else None
        dataset_rgb_dtype = np.dtype(raw["images_ds_rgb"].dtype) if has_rgb else None
        dataset_gray_chunks = tuple(int(c) for c in raw["images_ds"].chunks) if has_gray and raw["images_ds"].chunks else None
        dataset_rgb_chunks = (
            tuple(int(c) for c in raw["images_ds_rgb"].chunks)
            if has_rgb and raw["images_ds_rgb"].chunks
            else None
        )
        dataset_gray_pixel_contract_name = (
            _raw_image_attr_text(raw, "images_ds", _PIXEL_CONTRACT_NAME_ATTRS, gray_reads)
            if has_gray
            else None
        )
        dataset_rgb_pixel_contract_name = (
            _raw_image_attr_text(raw, "images_ds_rgb", _PIXEL_CONTRACT_NAME_ATTRS, rgb_reads)
            if has_rgb
            else None
        )
        dataset_gray_decode_backend = (
            _raw_image_attr_text(raw, "images_ds", _DECODE_BACKEND_ATTRS, gray_reads)
            if has_gray
            else None
        )
        dataset_rgb_decode_backend = (
            _raw_image_attr_text(raw, "images_ds_rgb", _DECODE_BACKEND_ATTRS, rgb_reads)
            if has_rgb
            else None
        )
        dataset_gray_source_pixels = (
            _raw_image_attr_text(raw, "images_ds", _SOURCE_PIXELS_ATTRS, gray_reads)
            if has_gray
            else None
        )
        dataset_rgb_source_pixels = (
            _raw_image_attr_text(raw, "images_ds_rgb", _SOURCE_PIXELS_ATTRS, rgb_reads)
            if has_rgb
            else None
        )
        dataset_gray_applied_range_semantics = (
            _raw_image_attr_text(raw, "images_ds", _APPLIED_RANGE_SEMANTICS_ATTRS, gray_reads)
            if has_gray
            else None
        )
        dataset_rgb_applied_range_semantics = (
            _raw_image_attr_text(raw, "images_ds_rgb", _APPLIED_RANGE_SEMANTICS_ATTRS, rgb_reads)
            if has_rgb
            else None
        )
        dataset_gray_source_pixel_contract = (
            _raw_image_attr_text(raw, "images_ds", _SOURCE_PIXEL_CONTRACT_ATTRS, gray_reads)
            if has_gray
            else None
        )
        dataset_rgb_source_pixel_contract = (
            _raw_image_attr_text(raw, "images_ds_rgb", _SOURCE_PIXEL_CONTRACT_ATTRS, rgb_reads)
            if has_rgb
            else None
        )
        dataset_gray_source_pixel_range = (
            _raw_image_attr_text(raw, "images_ds", _SOURCE_PIXEL_RANGE_ATTRS, gray_reads)
            if has_gray
            else None
        )
        dataset_rgb_source_pixel_range = (
            _raw_image_attr_text(raw, "images_ds_rgb", _SOURCE_PIXEL_RANGE_ATTRS, rgb_reads)
            if has_rgb
            else None
        )

        required_contract = _as_text(required_pixel_contract_name)
        if required_contract:
            required_checks: list[tuple[str, Optional[str]]] = []
            if need_gray:
                required_checks.append(("raw_video/images_ds", dataset_gray_pixel_contract_name))
            if need_rgb:
                required_checks.append(("raw_video/images_ds_rgb", dataset_rgb_pixel_contract_name))
            for surface_name, observed_name in required_checks:
                if observed_name != required_contract:
                    raise ValueError(
                        f"{source_zarr}: {surface_name} pixel contract mismatch "
                        f"({observed_name!r} != {required_contract!r})."
                    )

        if need_gray and dataset_gray_shape is not None:
            if gray_shape is None:
                gray_shape = dataset_gray_shape
                gray_dtype = dataset_gray_dtype
                gray_chunks = dataset_gray_chunks
            else:
                if dataset_gray_shape != gray_shape:
                    raise ValueError(
                        f"{source_zarr}: gray shape mismatch {dataset_gray_shape} != {gray_shape}."
                    )
                if dataset_gray_dtype != gray_dtype:
                    raise ValueError(
                        f"{source_zarr}: gray dtype mismatch {dataset_gray_dtype} != {gray_dtype}."
                    )
        if need_rgb and dataset_rgb_shape is not None:
            if rgb_shape is None:
                rgb_shape = dataset_rgb_shape
                rgb_dtype = dataset_rgb_dtype
                rgb_chunks = dataset_rgb_chunks
            else:
                if dataset_rgb_shape != rgb_shape:
                    raise ValueError(
                        f"{source_zarr}: rgb shape mismatch {dataset_rgb_shape} != {rgb_shape}."
                    )
                if dataset_rgb_dtype != rgb_dtype:
                    raise ValueError(
                        f"{source_zarr}: rgb dtype mismatch {dataset_rgb_dtype} != {rgb_dtype}."
                    )

        stored_shape = dataset_gray_shape if need_gray and has_gray else dataset_rgb_shape
        if stored_shape is None:
            stored_shape = dataset_gray_shape or dataset_rgb_shape
        if stored_shape is None:
            raise ValueError(f"{source_zarr}: could not resolve the stored image shape.")
        image_geometry = _resolve_source_image_geometry(
            root,
            raw,
            stored_hw=(int(stored_shape[0]), int(stored_shape[1])),
            source_zarr=source_zarr,
            reads=reads,
        )
        _require_source_normalised_boxes(
            _resolve_bbox_parent_group(root, dataset.bbox_array_path),
            image_geometry,
            bbox_path=dataset.bbox_array_path,
            source_zarr=source_zarr,
            reads=reads,
        )

        fps = raw.attrs.get("fps")
        reads.note_attribute(raw.path, "fps", "fps" in raw.attrs, fps, part="images")
        if isinstance(fps, (int, float)):
            fps_values.append(float(fps))

        specs.append(
            MergeSourceSpec(
                ordinal=ordinal,
                dataset_name=dataset.name,
                dataset_id=_sanitize_dataset_id(dataset, ordinal),
                source_zarr=source_zarr,
                bbox_path=dataset.bbox_array_path,
                frame_indices_path=frame_indices_path,
                detection_source_path=detection_source_path,
                detection_source_type=dataset.detection_source_type,
                sample_count=sample_count,
                instance_count=instance_count,
                supervision_plan=supervision_plan,
                has_gray=has_gray,
                has_rgb=has_rgb,
                gray_shape=dataset_gray_shape,
                rgb_shape=dataset_rgb_shape,
                gray_dtype=dataset_gray_dtype,
                rgb_dtype=dataset_rgb_dtype,
                gray_chunks=dataset_gray_chunks,
                rgb_chunks=dataset_rgb_chunks,
                fps=float(fps) if isinstance(fps, (int, float)) else None,
                gray_pixel_contract_name=dataset_gray_pixel_contract_name,
                rgb_pixel_contract_name=dataset_rgb_pixel_contract_name,
                gray_decode_backend=dataset_gray_decode_backend,
                rgb_decode_backend=dataset_rgb_decode_backend,
                gray_source_pixels=dataset_gray_source_pixels,
                rgb_source_pixels=dataset_rgb_source_pixels,
                gray_applied_range_semantics=dataset_gray_applied_range_semantics,
                rgb_applied_range_semantics=dataset_rgb_applied_range_semantics,
                gray_source_pixel_contract=dataset_gray_source_pixel_contract,
                rgb_source_pixel_contract=dataset_rgb_source_pixel_contract,
                gray_source_pixel_range=dataset_gray_source_pixel_range,
                rgb_source_pixel_range=dataset_rgb_source_pixel_range,
                image_geometry=image_geometry,
                source_reads=reads,
            )
        )

    layout = {
        "gray_shape": gray_shape,
        "rgb_shape": rgb_shape,
        "gray_dtype": gray_dtype,
        "rgb_dtype": rgb_dtype,
        "gray_chunks": gray_chunks,
        "rgb_chunks": rgb_chunks,
        "fps_values": fps_values,
    }
    return specs, layout


def _supervision_plans_equal(
    left: DetectionFrameSupervisionPlan,
    right: DetectionFrameSupervisionPlan,
) -> bool:
    return (
        left.source_decision_run_path == right.source_decision_run_path
        and left.source_decision_digest == right.source_decision_digest
        and np.array_equal(left.source_frame_indices, right.source_frame_indices)
        and np.array_equal(left.label_state_codes, right.label_state_codes)
        and np.array_equal(left.reason_codes, right.reason_codes)
        and np.array_equal(
            left.source_instance_row_indices, right.source_instance_row_indices
        )
        and np.array_equal(
            left.instance_output_frame_indices,
            right.instance_output_frame_indices,
        )
    )


SOURCE_DIGEST_EXPORT_TOOL = "fisheye.utils.export_detect_training_zarr"
# Where the merged export itself records which source frames it read, in order.
SOURCE_DIGEST_IMAGE_ROWS = {
    "export_array": "source_index/source_frame_idx",
    "source_member_array": "source_index/source_dataset_idx",
}


def _source_label_run_path(bbox_path: str) -> str:
    """The run that holds a source's boxes: ``<family>/<run>`` of ``<family>/<run>/...``."""

    parts = _store_relative_path(bbox_path).split("/")
    return "/".join(parts[:2]) if len(parts) >= 3 else "/".join(parts[:-1])


def _source_run_digest_record(
    root: zarr.Group,
    spec: MergeSourceSpec,
    plan: DetectionFrameSupervisionPlan,
    *,
    reads: SourceReadLog,
    images: SourceRowsHasher,
) -> Dict[str, Any]:
    """One source's entry of ``training_export.source_run_digests``.

    Labels: the box array, then every other label array this export read from
    the source (``reads``), in path order, each whole and in its stored dtype;
    with the paths it looked for and did not find and the attributes it read.
    Images: ``images`` already holds the frames as the copy read them.
    """

    bbox_path = _store_relative_path(spec.bbox_path)
    arrays = reads.arrays()
    labels = SourceRowsHasher("labels")
    for path in (bbox_path, *sorted(name for name in arrays if name != bbox_path)):
        values = arrays[path]
        if is_string_array(values):
            labels.add(path, strings_as_bytes(values), rows="all", read=READ_STRINGS)
        else:
            labels.add(path, values, rows="all")
    # The group that holds the box array (a refined run's ``instances``) is
    # asked for an edit revision first, then the run.
    label_paths = [entry["path"] for entry in labels.result()["arrays"]]
    label_runs = [
        run_reference_for_arrays(root, _source_label_run_path(spec.bbox_path), label_paths)
    ]
    if plan.source_decision_run_path is not None:
        label_runs.append(
            run_reference_for_arrays(root, plan.source_decision_run_path, label_paths)
        )
    extra: Dict[str, Any] = {"frame_supervision": str(plan.variant)}
    if plan.source_decision_digest is not None:
        extra["frame_decision_digest"] = str(plan.source_decision_digest)
    return build_source_record(
        source_index=int(spec.ordinal),
        dataset_id=str(spec.dataset_id),
        store_path=os.path.abspath(str(spec.source_zarr)),
        label_runs=label_runs,
        image_runs=[run_reference(root["raw_video"], "raw_video")],
        labels=labels,
        images=images,
        images_selected_rows=SOURCE_DIGEST_IMAGE_ROWS,
        reads=reads,
        extra=extra,
    )


def _ensure_writable_destination(path: Path, *, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)


def _export_merged(
    *,
    manifest: TrainingManifest,
    manifest_path: Path,
    out_zarr: Path,
    merged_dataset_id: Optional[str],
    overwrite: bool,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    include_rgb: bool,
    copy_batch_size: int,
    invocation: Dict[str, Any],
    required_pixel_contract_name: Optional[str] = None,
    split_strategy: str = SPLIT_STRATEGY_GLOBAL_RANDOM,
    val_recordings: Sequence[str] = (),
    test_recordings: Sequence[str] = (),
) -> MergeResult:
    """Write one merged detection training Zarr.

    ``split_strategy="by_recording"`` with ``val_recordings`` and
    ``test_recordings`` (added 2026-12-24): every frame of a recording goes to
    the split named for it, every other recording to train; ``train_ratio``,
    ``val_ratio``, ``test_ratio`` and ``seed`` are not used. Without it the
    export is what it was.
    """

    if split_strategy not in SPLIT_STRATEGY_CHOICES:
        raise ValueError(
            f"Unsupported split_strategy {split_strategy!r}; expected one of {SPLIT_STRATEGY_CHOICES}."
        )
    if split_strategy != SPLIT_STRATEGY_BY_RECORDING and (val_recordings or test_recordings):
        raise ValueError("val_recordings and test_recordings need split_strategy='by_recording'.")
    train_input_format = str(manifest.input_format).strip().lower()
    if train_input_format not in {"gray", "rgb"}:
        raise ValueError(f"Unsupported manifest.input_format '{manifest.input_format}'. Expected gray or rgb.")
    need_gray = train_input_format == "gray"
    need_rgb = train_input_format == "rgb" or include_rgb

    source_specs, layout = _discover_merge_sources(
        manifest,
        need_gray=need_gray,
        need_rgb=need_rgb,
        required_pixel_contract_name=required_pixel_contract_name,
    )
    total_samples = int(sum(spec.sample_count for spec in source_specs))
    total_instances = int(sum(spec.instance_count for spec in source_specs))
    # A split by recording is settled, or refused, before the destination is touched.
    recording_split: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]] = None
    if split_strategy == SPLIT_STRATEGY_BY_RECORDING:
        recording_split = _split_merge_sources_by_recording(
            source_specs, val_recordings=val_recordings, test_recordings=test_recordings
        )

    _ensure_writable_destination(out_zarr, overwrite=overwrite)
    out_root = zarr.open_group(str(out_zarr), mode="w")
    raw_group = out_root.require_group("raw_video")
    refined_parent = require_runs_parent(out_root, "refined_detect_runs")
    source_index_group = out_root.require_group("source_index")
    split_group = out_root.require_group("splits")

    run_name = f"merged_export_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    refined_run = refined_parent.require_group(run_name)
    mark_run_started(refined_run, run_name=run_name, stage="refined_detect")

    frame_vector_chunks = (max(1, min(8192, total_samples)),)
    instance_vector_chunks = (max(1, min(8192, total_instances)),)

    merged_bbox_norm = np.empty((total_instances, 4), dtype=np.float32)
    merged_source_kind_labels = np.empty((total_instances,), dtype=object)
    merged_reason_labels = np.empty((total_instances,), dtype=object)
    merged_manual_edit_flags = np.zeros((total_instances,), dtype=bool)
    merged_source_detect_row_index = np.full((total_instances,), -1, dtype=np.int32)
    merged_instance_frame_indices = np.empty((total_instances,), dtype=np.int32)
    merged_instance_keys = np.empty((total_instances,), dtype=np.uint64)
    merged_confidence_scores: Optional[np.ndarray] = None
    merged_class_ids: Optional[np.ndarray] = None
    merged_label_state_codes = np.empty((total_samples,), dtype=np.uint8)
    merged_frame_reason_codes = np.empty((total_samples,), dtype=np.uint16)

    src_dataset_idx_dest = source_index_group.require_array(
        "source_dataset_idx",
        shape=(total_samples,),
        dtype=np.int32,
        chunks=frame_vector_chunks,
        overwrite=True,
    )
    src_frame_idx_dest = source_index_group.require_array(
        "source_frame_idx",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=frame_vector_chunks,
        overwrite=True,
    )
    src_instance_dataset_idx_dest = source_index_group.require_array(
        "source_instance_dataset_idx",
        shape=(total_instances,),
        dtype=np.int32,
        chunks=instance_vector_chunks,
        overwrite=True,
    )
    src_roi_idx_dest = source_index_group.require_array(
        "source_roi_idx",
        shape=(total_instances,),
        dtype=np.int64,
        chunks=instance_vector_chunks,
        overwrite=True,
    )
    src_refined_row_ids_dest = source_index_group.require_array(
        "source_refined_row_ids",
        shape=(total_instances,),
        dtype=np.int64,
        chunks=instance_vector_chunks,
        overwrite=True,
    )
    src_detect_row_index_dest = source_index_group.require_array(
        "source_detect_row_index",
        shape=(total_instances,),
        dtype=np.int32,
        chunks=instance_vector_chunks,
        overwrite=True,
    )

    gray_dest = None
    rgb_dest = None
    if need_gray:
        gray_shape = tuple(layout["gray_shape"])
        gray_dtype = np.dtype(layout["gray_dtype"])
        gray_chunks = _normalize_chunks(layout["gray_chunks"], (total_samples, *gray_shape))
        gray_dest = raw_group.require_array(
            "images_ds",
            shape=(total_samples, *gray_shape),
            dtype=gray_dtype,
            chunks=gray_chunks,
            overwrite=True,
        )
        raw_metadata = _format_raw_metadata_summary(source_specs, need_gray=True, need_rgb=False)
        if raw_metadata["gray_pixel_contract_name"]:
            gray_dest.attrs["pixel_contract_name"] = raw_metadata["gray_pixel_contract_name"]
        if raw_metadata["gray_decode_backend"]:
            gray_dest.attrs["decode_backend"] = raw_metadata["gray_decode_backend"]
    if need_rgb:
        rgb_shape = tuple(layout["rgb_shape"])
        rgb_dtype = np.dtype(layout["rgb_dtype"])
        rgb_chunks = _normalize_chunks(layout["rgb_chunks"], (total_samples, *rgb_shape))
        rgb_dest = raw_group.require_array(
            "images_ds_rgb",
            shape=(total_samples, *rgb_shape),
            dtype=rgb_dtype,
            chunks=rgb_chunks,
            overwrite=True,
        )
        raw_metadata = _format_raw_metadata_summary(source_specs, need_gray=False, need_rgb=True)
        if raw_metadata["rgb_pixel_contract_name"]:
            rgb_dest.attrs["pixel_contract_name"] = raw_metadata["rgb_pixel_contract_name"]
        if raw_metadata["rgb_decode_backend"]:
            rgb_dest.attrs["decode_backend"] = raw_metadata["rgb_decode_backend"]

    resolution: Optional[List[int]] = None
    if train_input_format == "gray" and layout["gray_shape"] is not None:
        gray_shape = tuple(layout["gray_shape"])
        resolution = [int(gray_shape[0]), int(gray_shape[1])]
    elif layout["rgb_shape"] is not None:
        rgb_shape = tuple(layout["rgb_shape"])
        resolution = [int(rgb_shape[0]), int(rgb_shape[1])]
    if resolution is None:
        raise ValueError("Could not resolve merged training image resolution.")
    image_height, image_width = int(resolution[0]), int(resolution[1])
    out_root.attrs.update(
        {
            "total_frames": int(total_samples),
            "n_frames": int(total_samples),
            "height": image_height,
            "width": image_width,
            "inference_height": image_height,
            "inference_width": image_width,
        }
    )
    refined_run.attrs.update(
        {
            "coverage_frames_total": int(total_samples),
            "detection_source_type": "refined",
            "interpolation_enabled": False,
            "interpolation_policy": "forbidden_for_merged_training_export",
        }
    )

    total_real = 0
    total_interpolated = 0
    merged_source_kind_counts: Dict[str, int] = {}

    copy_passes = int(bool(need_gray)) + int(bool(need_rgb))
    copy_total = total_samples * copy_passes
    copy_progress = _copy_progress(copy_total)
    copy_task_id: Optional[int] = None
    if copy_progress is not None:
        copy_progress.start()
        copy_task_id = copy_progress.add_task("Copying merged samples", total=copy_total)

    def _advance_copy(count: int) -> None:
        if copy_progress is not None and copy_task_id is not None:
            copy_progress.advance(copy_task_id, count)

    frame_offset = 0
    instance_offset = 0
    source_digest_records: List[Dict[str, Any]] = []
    try:
        for spec in source_specs:
            if copy_progress is not None and copy_task_id is not None:
                copy_progress.update(copy_task_id, description=f"Copying {spec.dataset_name}")

            root = open_zarr_group_direct(spec.source_zarr, mode="r")
            plan = spec.supervision_plan
            if plan is None:
                raise RuntimeError(
                    f"{spec.source_zarr}: missing detection frame-supervision plan."
                )
            if spec.image_geometry is None:
                raise RuntimeError(f"{spec.source_zarr}: missing source image geometry.")
            # What is read from this source, as it is read; recorded once the
            # source is copied (source_run_digests). Planning began the log.
            reads = spec.source_reads
            if reads is None:
                raise RuntimeError(f"{spec.source_zarr}: missing source read log.")
            bbox_stored = np.asarray(root[spec.bbox_path][:])
            reads.note_array(spec.bbox_path, bbox_stored)
            bbox_all = np.asarray(bbox_stored, dtype=np.float32)
            source_image_axis_path = (
                "raw_video/images_ds" if spec.has_gray else "raw_video/images_ds_rgb"
            )
            source_image_axis = int(root[source_image_axis_path].shape[0])
            current_plan = build_detection_frame_supervision_plan(
                root,
                bbox_path=spec.bbox_path,
                frame_indices_path=spec.frame_indices_path,
                n_frames=source_image_axis,
                reads=reads,
            )
            if not _supervision_plans_equal(plan, current_plan):
                raise ValueError(
                    f"{spec.source_zarr}: detection review changed after export planning; "
                    "restart from a stable completed review."
                )
            if current_plan.variant != FRAME_SUPERVISION_POSITIVE_ONLY:
                # Every source frame is exported, so the frame count decides the set.
                reads.note_attribute(
                    source_image_axis_path, NODE_ROW_COUNT, True, source_image_axis
                )
            local_instance_total = int(bbox_all.shape[0])
            source_rows = plan.source_instance_row_indices
            bbox = bbox_all[source_rows]
            local_instance_count = int(source_rows.shape[0])
            local_frame_count = int(plan.frame_count)
            if local_instance_count != local_instance_total:
                raise ValueError(
                    f"{spec.source_zarr}: supervision plan omitted canonical positive instances."
                )
            source_refined_row_ids, source_detect_row_index = _resolve_source_row_identity(
                root,
                bbox_path=spec.bbox_path,
                frame_indices_path=spec.frame_indices_path,
                total_rows=local_instance_total,
                reads=reads,
            )
            source_refined_row_ids = source_refined_row_ids[source_rows]
            source_detect_row_index = source_detect_row_index[source_rows]

            if spec.frame_indices_path:
                instance_source_frames = np.asarray(
                    root[spec.frame_indices_path][:], dtype=np.int64
                )
            else:
                instance_source_frames = np.arange(
                    local_instance_total, dtype=np.int64
                )
            if instance_source_frames.shape[0] != local_instance_total:
                raise ValueError(
                    f"{spec.source_zarr}: frame_indices length mismatch "
                    f"({instance_source_frames.shape[0]} != {local_instance_total})."
                )
            instance_source_frames = instance_source_frames[source_rows]
            supervised_source_frames = plan.source_frame_indices

            if spec.detection_source_path:
                detection_source_stored = np.asarray(root[spec.detection_source_path][:])
                reads.note_array(spec.detection_source_path, detection_source_stored)
                detection_source_all = np.asarray(detection_source_stored, dtype=np.int8)
                if detection_source_all.shape[0] != local_instance_total:
                    raise ValueError(
                        f"{spec.source_zarr}: detection_source length mismatch "
                        f"({detection_source_all.shape[0]} != {local_instance_total})."
                    )
                detection_source = detection_source_all[source_rows]
            else:
                detection_source = np.zeros(local_instance_count, dtype=np.int8)

            source_group = _resolve_bbox_parent_group(root, spec.bbox_path)
            source_instance_keys = _read_required_source_instance_keys(
                source_group,
                expected_len=local_instance_total,
                source_zarr=spec.source_zarr,
                reads=reads,
            )[source_rows]
            (
                source_kind_labels,
                manual_edit_flags,
                reason_labels,
                confidence_scores,
                class_ids,
                local_source_kind_counts,
            ) = _source_kind_payload_for_merge(
                source_zarr=spec.source_zarr,
                spec=spec,
                source_group=source_group,
                detection_source=detection_source,
                row_count=local_instance_count,
                reads=reads,
            )

            # The frames as the copy reads them, in the order of
            # supervised_source_frames (recorded in source_index/source_frame_idx).
            images_hasher = SourceRowsHasher("images")
            if need_gray and gray_dest is not None:
                src_gray = root["raw_video/images_ds"]
                frame_limit = int(src_gray.shape[0])
                if supervised_source_frames.size > 0:
                    min_idx = int(np.min(supervised_source_frames))
                    max_idx = int(np.max(supervised_source_frames))
                    if min_idx < 0 or max_idx >= frame_limit:
                        raise IndexError(
                            f"{spec.source_zarr}: frame_indices out of bounds for images_ds "
                            f"(min={min_idx}, max={max_idx}, frame_count={frame_limit})."
                        )
                images_hasher.begin(
                    "raw_video/images_ds",
                    src_gray.dtype,
                    (int(supervised_source_frames.shape[0]), *src_gray.shape[1:]),
                    rows="selected",
                )
                _copy_indexed_frames(
                    src_gray,
                    supervised_source_frames,
                    gray_dest,
                    frame_offset,
                    batch_size=copy_batch_size,
                    on_copied=_advance_copy,
                    on_source_block=images_hasher.update,
                )
                images_hasher.end()

            if need_rgb and rgb_dest is not None:
                src_rgb = root["raw_video/images_ds_rgb"]
                frame_limit = int(src_rgb.shape[0])
                if supervised_source_frames.size > 0:
                    min_idx = int(np.min(supervised_source_frames))
                    max_idx = int(np.max(supervised_source_frames))
                    if min_idx < 0 or max_idx >= frame_limit:
                        raise IndexError(
                            f"{spec.source_zarr}: frame_indices out of bounds for images_ds_rgb "
                            f"(min={min_idx}, max={max_idx}, frame_count={frame_limit})."
                        )
                images_hasher.begin(
                    "raw_video/images_ds_rgb",
                    src_rgb.dtype,
                    (int(supervised_source_frames.shape[0]), *src_rgb.shape[1:]),
                    rows="selected",
                )
                _copy_indexed_frames(
                    src_rgb,
                    supervised_source_frames,
                    rgb_dest,
                    frame_offset,
                    batch_size=copy_batch_size,
                    on_copied=_advance_copy,
                    on_source_block=images_hasher.update,
                )
                images_hasher.end()

            instance_slice = slice(
                instance_offset, instance_offset + local_instance_count
            )
            frame_slice = slice(frame_offset, frame_offset + local_frame_count)
            merged_bbox_norm[instance_slice] = _source_boxes_to_stored(
                bbox, spec.image_geometry, source_zarr=spec.source_zarr
            )
            merged_source_kind_labels[instance_slice] = source_kind_labels
            merged_reason_labels[instance_slice] = reason_labels
            merged_manual_edit_flags[instance_slice] = manual_edit_flags
            merged_source_detect_row_index[instance_slice] = source_detect_row_index
            merged_instance_keys[instance_slice] = source_instance_keys
            merged_instance_frame_indices[instance_slice] = (
                plan.instance_output_frame_indices + frame_offset
            )
            merged_label_state_codes[frame_slice] = (
                plan.label_state_codes
            )
            merged_frame_reason_codes[frame_slice] = plan.reason_codes
            if confidence_scores is not None and merged_confidence_scores is None:
                merged_confidence_scores = np.full(
                    (total_instances,), np.nan, dtype=np.float32
                )
            if merged_confidence_scores is not None and confidence_scores is not None:
                merged_confidence_scores[instance_slice] = confidence_scores
            if class_ids is not None and merged_class_ids is None:
                merged_class_ids = np.zeros((total_instances,), dtype=np.int32)
            if merged_class_ids is not None and class_ids is not None:
                merged_class_ids[instance_slice] = class_ids

            src_dataset_idx_dest[frame_slice] = int(spec.ordinal)
            src_frame_idx_dest[frame_slice] = supervised_source_frames
            src_instance_dataset_idx_dest[instance_slice] = int(spec.ordinal)
            src_roi_idx_dest[instance_slice] = source_rows
            src_refined_row_ids_dest[instance_slice] = source_refined_row_ids
            src_detect_row_index_dest[instance_slice] = source_detect_row_index

            for key, count in local_source_kind_counts.items():
                merged_source_kind_counts[key] = merged_source_kind_counts.get(key, 0) + int(count)
            total_real += int(local_instance_count)

            final_bbox = np.asarray(root[spec.bbox_path][:], dtype=np.float32)
            final_plan = build_detection_frame_supervision_plan(
                root,
                bbox_path=spec.bbox_path,
                frame_indices_path=spec.frame_indices_path,
                n_frames=source_image_axis,
            )
            if not np.array_equal(bbox_all, final_bbox) or not _supervision_plans_equal(
                plan, final_plan
            ):
                raise ValueError(
                    f"{spec.source_zarr}: detection review changed while images were "
                    "being copied; the partial destination is not publishable."
                )
            source_digest_records.append(
                _source_run_digest_record(
                    root,
                    spec,
                    current_plan,
                    reads=reads,
                    images=images_hasher,
                )
            )

            frame_offset += local_frame_count
            instance_offset += local_instance_count
    finally:
        if copy_progress is not None:
            copy_progress.stop()

    if frame_offset != total_samples or instance_offset != total_instances:
        raise RuntimeError(
            "Merged detection export axis accounting mismatch: "
            f"frames={frame_offset}/{total_samples}, "
            f"instances={instance_offset}/{total_instances}."
        )
    if np.unique(merged_instance_keys).shape[0] != total_instances:
        raise ValueError(
            "Merged source instance_key values collide across input datasets; "
            "refusing to replace stable observation identity with row position."
        )

    write_exported_frame_supervision(
        out_root,
        label_state_codes=merged_label_state_codes,
        reason_codes=merged_frame_reason_codes,
    )

    write_curated_refined_detect_surfaces(
        out_root,
        zarr_path=out_zarr,
        refined_run_name=run_name,
        instance_frame_indices=merged_instance_frame_indices,
        instance_bbox_norm_coords=merged_bbox_norm,
        instance_source_kind_labels=merged_source_kind_labels,
        instance_reason_labels=merged_reason_labels,
        instance_source_detect_row_index=merged_source_detect_row_index,
        instance_manual_edit_flags=merged_manual_edit_flags,
        instance_confidence_scores=merged_confidence_scores,
        instance_class_ids=merged_class_ids,
        instance_key=merged_instance_keys,
        command="fisheye.utils.export_detect_training_zarr --merge",
        source_context={
            "source_type_requested": str(manifest.source_type),
            "source_type_resolved": "refined",
            "source_count": int(len(source_specs)),
            "interpolation_policy": "forbidden_for_merged_training_export",
        },
    )

    split_record: Optional[Dict[str, Any]] = None
    if recording_split is not None:
        train_idx, val_idx, test_idx, split_record = recording_split
    else:
        train_idx, val_idx, test_idx = _compute_split_indices(
            total_samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

    split_group.require_array(
        "train_indices",
        shape=train_idx.shape,
        dtype=train_idx.dtype,
        chunks=(max(1, min(8192, train_idx.shape[0] or 1)),),
        overwrite=True,
    )[:] = train_idx
    split_group.require_array(
        "val_indices",
        shape=val_idx.shape,
        dtype=val_idx.dtype,
        chunks=(max(1, min(8192, val_idx.shape[0] or 1)),),
        overwrite=True,
    )[:] = val_idx
    if test_idx.size > 0:
        split_group.require_array(
            "test_indices",
            shape=test_idx.shape,
            dtype=test_idx.dtype,
            chunks=(max(1, min(8192, test_idx.shape[0])),),
            overwrite=True,
        )[:] = test_idx

    downsample_formats: List[str] = []
    if need_gray:
        downsample_formats.append("gray")
    if need_rgb:
        downsample_formats.append("rgb")

    raw_attrs: Dict[str, Any] = {
        "downsample_formats": downsample_formats,
    }
    raw_metadata = _format_raw_metadata_summary(source_specs, need_gray=need_gray, need_rgb=need_rgb)
    selected_pixel_contract_name = (
        raw_metadata["gray_pixel_contract_name"]
        if train_input_format == "gray"
        else raw_metadata["rgb_pixel_contract_name"]
    )
    selected_decode_backend = (
        raw_metadata["gray_decode_backend"]
        if train_input_format == "gray"
        else raw_metadata["rgb_decode_backend"]
    )
    selected_source_pixels = (
        raw_metadata["gray_source_pixels"]
        if train_input_format == "gray"
        else raw_metadata["rgb_source_pixels"]
    )
    selected_applied_range_semantics = (
        raw_metadata["gray_applied_range_semantics"]
        if train_input_format == "gray"
        else raw_metadata["rgb_applied_range_semantics"]
    )
    selected_source_pixel_contract = (
        raw_metadata["gray_source_pixel_contract"]
        if train_input_format == "gray"
        else raw_metadata["rgb_source_pixel_contract"]
    )
    selected_source_pixel_range = (
        raw_metadata["gray_source_pixel_range"]
        if train_input_format == "gray"
        else raw_metadata["rgb_source_pixel_range"]
    )
    if selected_pixel_contract_name:
        raw_attrs["pixel_contract_name"] = selected_pixel_contract_name
    if selected_decode_backend:
        raw_attrs["decode_backend"] = selected_decode_backend
    if selected_source_pixels:
        raw_attrs["source_pixels"] = selected_source_pixels
    if selected_applied_range_semantics:
        raw_attrs["applied_range_semantics"] = selected_applied_range_semantics
    if selected_source_pixel_contract:
        raw_attrs["source_pixel_contract"] = selected_source_pixel_contract
    if selected_source_pixel_range:
        raw_attrs["source_pixel_range"] = selected_source_pixel_range
    if any(raw_metadata["pixel_contract_names_by_format"].values()):
        raw_attrs["pixel_contract_names_by_format"] = raw_metadata["pixel_contract_names_by_format"]
    if any(raw_metadata["decode_backends_by_format"].values()):
        raw_attrs["decode_backends_by_format"] = raw_metadata["decode_backends_by_format"]
    if resolution is not None:
        raw_attrs["downsampled_resolution"] = resolution
    fps_values = [float(value) for value in layout["fps_values"] if value is not None]
    if fps_values and np.isclose(max(fps_values), min(fps_values), atol=1e-6):
        raw_attrs["fps"] = float(fps_values[0])
    raw_group.attrs.update(raw_attrs)

    refined_run.attrs.update(
        {
            "detection_source_type": "refined",
            "source_type_requested": str(manifest.source_type),
            "source_type_resolved": "refined",
            "includes_interpolated": False,
            "interpolation_enabled": False,
            "interpolation_policy": "forbidden_for_merged_training_export",
            "n_real_detections": int(total_real),
            "n_interpolated_detections": 0,
            "source_count": int(len(source_specs)),
        }
    )

    _write_string_array(source_index_group, "source_dataset_id", [spec.dataset_id for spec in source_specs])
    _write_string_array(source_index_group, "source_zarr_path", [str(spec.source_zarr) for spec in source_specs])
    source_geometries = [spec.image_geometry for spec in source_specs]
    if any(geometry is None for geometry in source_geometries):
        raise RuntimeError("A merge source has no resolved image geometry.")
    _write_string_array(
        source_index_group,
        "source_image_transform_kind",
        [geometry.kind for geometry in source_geometries],
    )
    _write_string_array(
        source_index_group,
        "source_image_transform_json",
        [
            _canonical_json(geometry.transform) if geometry.transform is not None else ""
            for geometry in source_geometries
        ],
    )
    source_index_group.create_array(
        "source_image_aspect_changed",
        data=np.asarray(
            [geometry.aspect_changed for geometry in source_geometries], dtype=bool
        ),
        overwrite=True,
    )
    source_index_group.create_array(
        "source_frame_shape_hw",
        data=np.asarray(
            [list(geometry.source_hw) for geometry in source_geometries], dtype=np.int64
        ).reshape(-1, 2),
        overwrite=True,
    )
    source_index_group.attrs.update(
        {
            "mapping_version": SOURCE_INDEX_MAPPING_VERSION,
            "source_count": int(len(source_specs)),
            "source_axis_arrays": [
                "source_dataset_id",
                "source_zarr_path",
                "source_image_transform_kind",
                "source_image_transform_json",
                "source_image_aspect_changed",
                "source_frame_shape_hw",
            ],
            "frame_axis_arrays": ["source_dataset_idx", "source_frame_idx"],
            "instance_axis_arrays": [
                "source_instance_dataset_idx",
                "source_roi_idx",
                "source_refined_row_ids",
                "source_detect_row_index",
            ],
        }
    )

    training_export = {
        "schema_version": "2.0.0",
        "task": str(manifest.task),
        "set_id": manifest.set_id,
        "set_name": manifest.set_name,
        "set_version": manifest.set_version,
        "source_type_requested": str(manifest.source_type),
        "source_type_resolved": "refined",
        "canonical_label_path": f"refined_detect_runs/{run_name}/instances",
        "merged_export_contract_version": MERGED_DETECT_EXPORT_CONTRACT_VERSION,
        "bbox_coordinate_space": MERGED_BBOX_COORDINATE_SPACE,
        "source_image_transform_kinds": [geometry.kind for geometry in source_geometries],
        "source_image_aspect_changed": [
            bool(geometry.aspect_changed) for geometry in source_geometries
        ],
        "sample_axis": "frame",
        "zero_instance_frame_semantics": "explicit_reviewed_negative",
        "total_supervised_frames": int(total_samples),
        "total_instances": int(total_instances),
        "positive_frame_count": int(
            np.count_nonzero(merged_label_state_codes == LABEL_STATE_POSITIVE)
        ),
        "negative_frame_count": int(
            np.count_nonzero(merged_label_state_codes == LABEL_STATE_NEGATIVE)
        ),
        "source_frame_decisions": [
            {
                "dataset_id": spec.dataset_id,
                "path": spec.supervision_plan.source_decision_run_path,
                "digest": spec.supervision_plan.source_decision_digest,
            }
            for spec in source_specs
            if spec.supervision_plan is not None
            and spec.supervision_plan.source_decision_run_path is not None
        ],
        "interpolation_policy": "forbidden_for_merged_training_export",
        "input_format": "both" if (need_gray and need_rgb) else train_input_format,
        "include_rgb": bool(need_rgb),
        "created_at_utc": _utc_now(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "query_filter": manifest.query_filter,
        "invocation": invocation,
        "source_dataset_ids": [spec.dataset_id for spec in source_specs],
        "source_zarr_paths": [str(spec.source_zarr) for spec in source_specs],
        "required_pixel_contract_name": _as_text(required_pixel_contract_name),
        "pixel_contract_name": selected_pixel_contract_name,
        "pixel_contract_names_by_format": raw_metadata["pixel_contract_names_by_format"],
        "decode_backend": selected_decode_backend,
        "decode_backends_by_format": raw_metadata["decode_backends_by_format"],
        "split": {
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio) if test_ratio > 0.0 else None,
            "seed": int(seed),
            "strategy": "global_random",
        },
        # What was read from each source, digested as it was read; no contract
        # version bump (fisheye.shared.training_export_source_digest).
        SOURCE_RUN_DIGESTS_KEY: build_source_run_digests(
            source_digest_records, export_tool=SOURCE_DIGEST_EXPORT_TOOL
        ),
        # Which reviewed box run each source's boxes are, when the manifest names it.
        **training_export_box_sources(
            manifest.datasets, [spec.dataset_id for spec in source_specs]
        ),
    }
    # A split by recording replaces the ratio-and-seed record; nothing else changes.
    if split_record is not None:
        training_export["split"] = split_record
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
            "strategy": SPLIT_STRATEGY_BY_RECORDING,
            "recording_rule": RECORDING_RULE,
            "created_at_utc": _utc_now(),
        }
        if split_record is not None
        else {
            "split_mode": "fixed_indices",
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio) if test_ratio > 0.0 else None,
            "seed": int(seed),
            "strategy": "global_random",
            "created_at_utc": _utc_now(),
        }
    )
    mark_run_complete(
        refined_run,
        parent_group=refined_parent,
        run_name=run_name,
        run_provenance=build_writer_run_provenance(
            command="fisheye.utils.export_detect_training_zarr",
            params=training_export,
            input_run_ids={
                "source_dataset_ids": [spec.dataset_id for spec in source_specs],
                "source_zarr_paths": [str(spec.source_zarr) for spec in source_specs],
                "source_bbox_paths": [spec.bbox_path for spec in source_specs],
            },
        ),
    )

    return MergeResult(
        run_name=run_name,
        total_samples=total_samples,
        total_instances=total_instances,
        total_real=total_real,
        total_interpolated=total_interpolated,
        source_kind_counts=merged_source_kind_counts,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        source_specs=source_specs,
        downsample_formats=downsample_formats,
        training_input_format=train_input_format,
        split_record=split_record,
    )


def _build_merged_manifest_payload(
    *,
    manifest: TrainingManifest,
    manifest_payload: Dict[str, Any],
    merged_zarr: Path,
    merged_dataset_id: str,
    merged_dataset_name: str,
    run_name: str,
    out_manifest: Path,
    out_config: Path,
    merge_result: MergeResult,
    include_rgb: bool,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, Any]:
    total_instances = int(
        merge_result.total_instances
        if merge_result.total_instances > 0 or merge_result.total_real == 0
        else merge_result.total_real
    )
    def _clean_text(value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _extract_identity(dataset_payload: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        dish = _clean_text(dataset_payload.get("dish_design"))
        canvas = _clean_text(dataset_payload.get("canvas_name"))
        rig = _clean_text(dataset_payload.get("rig_id"))
        provenance = dataset_payload.get("provenance")
        if isinstance(provenance, dict):
            if not dish:
                arena = provenance.get("arena")
                if isinstance(arena, dict):
                    dish = _clean_text(arena.get("dish_design"))
            if not canvas:
                rig_info = provenance.get("rig_info")
                if isinstance(rig_info, dict):
                    canvas = _clean_text(rig_info.get("canvas_name"))
            if not rig:
                rig_info = provenance.get("rig_info")
                if isinstance(rig_info, dict):
                    rig = _clean_text(rig_info.get("rig_id"))
        return dish, canvas, rig

    def _collapse(values: set[str], *, mixed_label: str) -> Optional[str]:
        if len(values) == 1:
            return next(iter(values))
        if len(values) > 1:
            return mixed_label
        return None

    payload = dict(manifest_payload)
    source_rows = payload.get("datasets")
    if not isinstance(source_rows, list):
        source_rows = []
    identity_by_path: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]] = {}
    for row in source_rows:
        if not isinstance(row, dict):
            continue
        zarr_path = _clean_text(row.get("zarr_path"))
        if not zarr_path:
            continue
        identity_by_path[zarr_path] = _extract_identity(row)

    source_datasets_payload: List[Dict[str, Any]] = []
    dish_values: set[str] = set()
    canvas_values: set[str] = set()
    rig_values: set[str] = set()
    for spec in merge_result.source_specs:
        dish, canvas, rig = identity_by_path.get(str(spec.source_zarr), (None, None, None))
        if dish:
            dish_values.add(dish)
        if canvas:
            canvas_values.add(canvas)
        if rig:
            rig_values.add(rig)
        source_datasets_payload.append(
            {
                "name": spec.dataset_name,
                "dataset_id": spec.dataset_id,
                "zarr_path": str(spec.source_zarr),
                "sample_count": int(spec.sample_count),
                "instance_count": int(spec.instance_count),
                "positive_frame_count": (
                    int(spec.supervision_plan.positive_frame_count)
                    if spec.supervision_plan is not None
                    else int(spec.sample_count)
                ),
                "negative_frame_count": (
                    int(spec.supervision_plan.negative_frame_count)
                    if spec.supervision_plan is not None
                    else 0
                ),
                "gray_pixel_contract_name": spec.gray_pixel_contract_name,
                "rgb_pixel_contract_name": spec.rgb_pixel_contract_name,
                "gray_decode_backend": spec.gray_decode_backend,
                "rgb_decode_backend": spec.rgb_decode_backend,
                "dish_design": dish,
                "canvas_name": canvas,
                "rig_id": rig,
            }
        )

    merged_dish = _collapse(dish_values, mixed_label="mixed_dishes")
    merged_canvas = _collapse(canvas_values, mixed_label="mixed_canvas")
    merged_rig = _collapse(rig_values, mixed_label="mixed_rigs")
    include_gray = merge_result.training_input_format == "gray"
    include_rgb = merge_result.training_input_format == "rgb" or bool(include_rgb)
    raw_metadata = _format_raw_metadata_summary(
        merge_result.source_specs,
        need_gray=include_gray,
        need_rgb=include_rgb,
    )
    selected_pixel_contract_name = (
        raw_metadata["gray_pixel_contract_name"]
        if merge_result.training_input_format == "gray"
        else raw_metadata["rgb_pixel_contract_name"]
    )

    if merge_result.training_input_format == "gray":
        spatial_shape = list(merge_result.source_specs[0].gray_shape or ())
    else:
        spatial_shape = list(merge_result.source_specs[0].rgb_shape or ())

    merged_dataset = {
        "name": merged_dataset_name,
        "zarr_path": str(merged_zarr),
        "dataset_id": merged_dataset_id,
        "session_uuid": None,
        "dish_design": merged_dish,
        "canvas_name": merged_canvas,
        "rig_id": merged_rig,
        "crop_run": None,
        "bbox_array_path": f"refined_detect_runs/{run_name}/instances/bbox_norm_coords",
        "detection_source_type": "refined",
        "detection_source_path": f"refined_detect_runs/{run_name}/instances",
        "source_type_requested": str(manifest.source_type),
        "source_type_resolved": "refined",
        "includes_interpolated": False,
        "interpolation_policy": "forbidden_for_merged_training_export",
        "input_format": merge_result.training_input_format,
        "pixel_contract_name": selected_pixel_contract_name,
        "images_ds_shape": spatial_shape,
        "total_bboxes": total_instances,
        "invalid_bboxes": 0,
        "invalid_bbox_sample": [],
        "source_kind_counts": merge_result.source_kind_counts,
        "frame_indices_present": True,
        "detection_source_present": False,
        "provenance": None,
    }

    payload["datasets"] = [merged_dataset]
    payload["output_manifest_path"] = str(out_manifest)
    payload["output_config_path"] = str(out_config)
    payload["merged_export"] = {
        "enabled": True,
        "zarr_path": str(merged_zarr),
        "run_name": run_name,
        "downsample_formats": merge_result.downsample_formats,
        "training_input_format": merge_result.training_input_format,
        "include_rgb": bool(include_rgb),
        "pixel_contract_name": selected_pixel_contract_name,
        "pixel_contract_names_by_format": raw_metadata["pixel_contract_names_by_format"],
        "decode_backends_by_format": raw_metadata["decode_backends_by_format"],
        "merged_export_contract_version": MERGED_DETECT_EXPORT_CONTRACT_VERSION,
        "bbox_coordinate_space": MERGED_BBOX_COORDINATE_SPACE,
        "canonical_label_path": f"refined_detect_runs/{run_name}/instances",
        "sample_axis": "frame",
        "zero_instance_frame_semantics": "explicit_reviewed_negative",
        "interpolation_policy": "forbidden_for_merged_training_export",
        "split": merge_result.split_record
        if merge_result.split_record is not None
        else {
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio) if test_ratio > 0.0 else None,
            "seed": int(seed),
        },
        "counts": {
            "total_samples": int(merge_result.total_samples),
            "total_instances": total_instances,
            "real": int(merge_result.total_real),
            "interpolated": int(merge_result.total_interpolated),
            "train": int(merge_result.train_indices.shape[0]),
            "val": int(merge_result.val_indices.shape[0]),
            "test": int(merge_result.test_indices.shape[0]),
            "source_count": int(len(merge_result.source_specs)),
        },
        "source_datasets": source_datasets_payload,
    }
    payload["dish_design"] = merged_dish
    payload["canvas_name"] = merged_canvas
    payload["rig_name"] = merged_rig
    payload["exported_at_utc"] = _utc_now()
    return payload


def _write_merged_config(
    *,
    source_config_path: Optional[Path],
    out_config: Path,
    merged_zarr: Path,
    dataset_name: str,
    source_type: str,
    input_format: str,
    train_ratio: Optional[float],
    val_ratio: Optional[float],
    random_seed: int,
) -> List[Path]:
    """Write the training config for a merged export.

    ``train_ratio`` and ``val_ratio`` are None for a split by recording: the
    dataset entry then carries no ``split`` ratios, because none made the
    split. The trainer reads the export's stored ``splits`` either way.
    """

    cfg: Dict[str, Any] = {}
    if source_config_path and source_config_path.exists():
        loaded = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg = loaded

    cfg["datasets"] = {
        dataset_name: {
            "zarr_path": str(merged_zarr),
            "source_type": source_type,
            "input_format": input_format,
            **(
                {"split": {"train": float(train_ratio), "val": float(val_ratio)}}
                if train_ratio is not None and val_ratio is not None
                else {}
            ),
        }
    }
    cfg["random_seed"] = int(random_seed)

    created_dummy_paths: List[Path] = []
    data_root = cfg.get("path")
    base_dir = Path(data_root) if data_root else out_config.parent
    for key in ("train", "val"):
        value = cfg.get(key)
        if not isinstance(value, str) or not value:
            continue
        target = Path(value)
        if not target.is_absolute():
            target = (base_dir / target).resolve()
        if target.exists():
            continue
        if target.suffix.lower() != ".txt" and "dummy" not in target.name:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
        created_dummy_paths.append(target)

    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return created_dummy_paths


def _write_merge_summary(
    *,
    summary_path: Path,
    out_zarr: Path,
    merge_result: MergeResult,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> None:
    include_gray = merge_result.training_input_format == "gray"
    include_rgb = "rgb" in merge_result.downsample_formats
    raw_metadata = _format_raw_metadata_summary(
        merge_result.source_specs,
        need_gray=include_gray,
        need_rgb=include_rgb,
    )
    payload = {
        "created_at_utc": _utc_now(),
        "zarr_path": str(out_zarr),
        "downsample_formats": merge_result.downsample_formats,
        "training_input_format": merge_result.training_input_format,
        "pixel_contract_names_by_format": raw_metadata["pixel_contract_names_by_format"],
        "decode_backends_by_format": raw_metadata["decode_backends_by_format"],
        "counts": {
            "total_samples": int(merge_result.total_samples),
            "total_instances": int(
                merge_result.total_instances
                if merge_result.total_instances > 0 or merge_result.total_real == 0
                else merge_result.total_real
            ),
            "real": int(merge_result.total_real),
            "interpolated": int(merge_result.total_interpolated),
            "source_kind_counts": merge_result.source_kind_counts,
            "train": int(merge_result.train_indices.shape[0]),
            "val": int(merge_result.val_indices.shape[0]),
            "test": int(merge_result.test_indices.shape[0]),
        },
        "split": merge_result.split_record
        if merge_result.split_record is not None
        else {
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
                "sample_count": int(spec.sample_count),
                "instance_count": int(
                    spec.instance_count
                    if spec.instance_count > 0
                    else spec.sample_count
                ),
            }
            for spec in merge_result.source_specs
        ],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _resolve_source_config_path(manifest: TrainingManifest) -> Optional[Path]:
    if manifest.output_config_path:
        candidate = Path(manifest.output_config_path)
        if candidate.exists():
            return candidate
    if manifest.base_config_path:
        candidate = Path(manifest.base_config_path)
        if candidate.exists():
            return candidate
    return None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Training manifest JSON.")
    parser.add_argument("--out-dir", type=Path, help="Output directory for exported training Zarrs.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Write one merged training Zarr instead of one Zarr per dataset.",
    )
    parser.add_argument(
        "--out-zarr",
        type=Path,
        help="Output path for merged Zarr (used with --merge).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="0.8/0.2",
        help="Merged split ratios: train/val or train/val/test.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for merged split generation.",
    )
    # The three options below default to argparse.SUPPRESS: an invocation that
    # does not use them records the same arguments as before they existed.
    parser.add_argument(
        "--split-strategy",
        choices=list(SPLIT_STRATEGY_CHOICES),
        default=argparse.SUPPRESS,
        help="global_random (default): frames split at random by --split and --seed, so frames of one "
        "recording land on both sides. by_recording: every frame of a recording goes to the split named "
        "for it with --val-recording/--test-recording, every other recording to train; --split is refused "
        "and --seed plays no part in the split (it is still written to the training config).",
    )
    parser.add_argument(
        "--val-recording",
        action="append",
        default=argparse.SUPPRESS,
        help="With --split-strategy by_recording: a recording put whole in val (repeatable; at least one). "
        "A source's recording is the folder holding its zarr folder: <recording>/zarr/<store>.zarr.",
    )
    parser.add_argument(
        "--test-recording",
        action="append",
        default=argparse.SUPPRESS,
        help="With --split-strategy by_recording: a recording held out whole in test (repeatable; optional).",
    )
    parser.add_argument(
        "--copy-batch-size",
        type=int,
        default=128,
        help="Frame-copy batch size for merged export (higher can improve throughput).",
    )
    parser.add_argument(
        "--include-rgb",
        action="store_true",
        help="In merged mode, also export raw_video/images_ds_rgb (requires RGB arrays in all sources).",
    )
    parser.add_argument(
        "--required-pixel-contract-name",
        help=(
            "Optional merged-export guard: require each copied raw-video image surface "
            "to carry this pixel_contract_name."
        ),
    )
    parser.add_argument(
        "--registry",
        type=Path,
        help="Optional registry SQLite path. In merged mode, registers merged dataset and updates training_set linkage.",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip merged-zarr post-export validation checks.",
    )
    args = parser.parse_args(argv)
    split_strategy = getattr(args, "split_strategy", SPLIT_STRATEGY_GLOBAL_RANDOM)
    val_recordings = list(getattr(args, "val_recording", []))
    test_recordings = list(getattr(args, "test_recording", []))
    by_recording = split_strategy == SPLIT_STRATEGY_BY_RECORDING
    if not by_recording and (val_recordings or test_recordings):
        parser.error("--val-recording and --test-recording need --split-strategy by_recording")
    if by_recording:
        if not args.merge:
            parser.error("--split-strategy by_recording needs --merge")
        # --split keeps its default so that other invocations record what they
        # did before; a second parse tells whether it was given here.
        parser.set_defaults(split=None)
        if parser.parse_args(argv).split is not None:
            parser.error("--split-strategy by_recording does not use --split: no ratio makes the split")
        args.split = None

    manifest_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest = TrainingManifest.model_validate(manifest_payload)
    if not manifest.datasets:
        raise ValueError(f"Manifest has no datasets: {args.manifest}")

    set_id_source = str(manifest.set_id).strip() if manifest.set_id else args.manifest.stem
    set_id = _normalize_manifest_stem(set_id_source)
    if not set_id:
        set_id = "training_set"
    out_dir = args.out_dir or (_resolve_default_dataset_root() / set_id)
    out_manifest = out_dir / f"{set_id}.manifest.json"
    out_config = out_dir / f"{set_id}.yaml"
    invocation = build_invocation_record(
        tool="fisheye.utils.export_detect_training_zarr",
        args=args,
    )

    if args.merge:
        if by_recording:
            # Not used: the recordings named decide the split.
            train_ratio = val_ratio = test_ratio = 0.0
        else:
            train_ratio, val_ratio, test_ratio = _parse_split_spec(args.split)
        merged_zarr = args.out_zarr or (out_dir / "zarr" / f"{set_id}_merged.zarr")
        merged_dataset_name = _ensure_suffix(str(manifest.set_name or "merged"), "_merged")
        merged_dataset_id_base = str(manifest.set_id).strip() if manifest.set_id else merged_zarr.stem
        merged_dataset_id_base = _normalize_manifest_stem(merged_dataset_id_base)
        merged_dataset_id = _ensure_suffix(merged_dataset_id_base, "_merged")
        config_train_ratio: Optional[float] = None
        config_val_ratio: Optional[float] = None
        if not by_recording:
            if train_ratio + val_ratio <= 0.0:
                raise ValueError(
                    f"Invalid --split '{args.split}': train+val must be > 0 for training config generation."
                )
            config_train_ratio = train_ratio / (train_ratio + val_ratio)
            config_val_ratio = val_ratio / (train_ratio + val_ratio)

        print(f"Manifest: {args.manifest}")
        print(f"Merged output: {merged_zarr}")
        print(f"Datasets: {len(manifest.datasets)}")
        if by_recording:
            print(f"Split: by recording ({RECORDING_RULE}) val={val_recordings} test={test_recordings}")
        else:
            print(f"Split: train={train_ratio:.3f} val={val_ratio:.3f} test={test_ratio:.3f} seed={args.seed}")
        print(f"Copy batch size: {int(args.copy_batch_size)}")
        print(f"Training input format: {manifest.input_format}")
        print(f"Also export RGB array: {bool(args.include_rgb)}")
        for dataset in manifest.datasets:
            print(f"- {dataset.name}: {dataset.zarr_path}")

        if args.dry_run:
            dry_run_specs, _layout = _discover_merge_sources(
                manifest,
                need_gray=str(manifest.input_format).strip().lower() == "gray",
                need_rgb=str(manifest.input_format).strip().lower() == "rgb" or bool(args.include_rgb),
                required_pixel_contract_name=args.required_pixel_contract_name,
            )
            if by_recording:
                dry_run_split = _split_merge_sources_by_recording(
                    dry_run_specs, val_recordings=val_recordings, test_recordings=test_recordings
                )[3]
                print(f"Split by recording: {json.dumps(dry_run_split[SPLIT_RECORDING_FRAME_COUNTS_KEY])}")
            print("Dry run: validation passed, no files written.")
            return 0

        merge_result = _export_merged(
            manifest=manifest,
            manifest_path=args.manifest,
            out_zarr=merged_zarr,
            merged_dataset_id=merged_dataset_id,
            overwrite=bool(args.overwrite),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=int(args.seed),
            include_rgb=bool(args.include_rgb),
            copy_batch_size=int(args.copy_batch_size),
            invocation=invocation,
            required_pixel_contract_name=args.required_pixel_contract_name,
            split_strategy=split_strategy,
            val_recordings=val_recordings,
            test_recordings=test_recordings,
        )

        if not args.skip_validate:
            validation_summary = validate_merged_training_zarr(
                merged_zarr,
                expected_input_format=merge_result.training_input_format,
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

        if args.registry:
            try:
                merged_dataset_id, linked = _register_merged_dataset_in_registry(
                    registry_path=Path(args.registry),
                    merged_zarr=merged_zarr,
                    set_id=manifest.set_id,
                    set_name=manifest.set_name,
                    source_dataset_ids=[spec.dataset_id for spec in merge_result.source_specs],
                    query_filter=manifest.query_filter,
                    invocation=manifest.invocation,
                )
                print(f"Registered merged dataset in registry: {merged_dataset_id}")
                if linked and manifest.set_id:
                    print(f"Updated training_set dataset_ids linkage: {manifest.set_id}")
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
            manifest=manifest,
            manifest_payload=manifest_payload,
            merged_zarr=merged_zarr,
            merged_dataset_id=merged_dataset_id,
            merged_dataset_name=merged_dataset_name,
            run_name=merge_result.run_name,
            out_manifest=out_manifest,
            out_config=out_config,
            merge_result=merge_result,
            include_rgb=bool(args.include_rgb),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=int(args.seed),
        )
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(merged_manifest_payload, indent=2), encoding="utf-8")

        source_config_path = _resolve_source_config_path(manifest)
        created_dummy_paths = _write_merged_config(
            source_config_path=source_config_path,
            out_config=out_config,
            merged_zarr=merged_zarr,
            dataset_name=merged_dataset_name,
            source_type="refined",
            input_format=merge_result.training_input_format,
            train_ratio=config_train_ratio,
            val_ratio=config_val_ratio,
            random_seed=int(args.seed),
        )
        for path in created_dummy_paths:
            print(f"Created dummy dataset file: {path}")

        export_log = out_dir / "export_invocation.json"
        export_log.write_text(json.dumps(invocation, indent=2), encoding="utf-8")

        print(f"\nWrote merged zarr: {merged_zarr}")
        print(f"Wrote summary: {summary_path}")
        print(f"Wrote manifest: {out_manifest}")
        print(f"Wrote config: {out_config}")
        print(f"Next: python -m fisheye.training.train_detection {out_config} --manifest {out_manifest}")
        return 0

    run_name = f"training_export_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    require_no_box_sources_for_copy_export(manifest.datasets)
    plans = _build_plan(manifest, out_dir)

    print(f"Manifest: {args.manifest}")
    print(f"Export root: {out_dir}")
    print(f"Datasets: {len(plans)}")
    for plan in plans:
        print(f"- {plan.dataset_name}: {plan.source_zarr} -> {plan.dest_zarr}")

    if args.dry_run:
        return 0

    for plan in plans:
        print(f"\nExporting {plan.dataset_name}...")
        _export_dataset(plan, overwrite=args.overwrite, run_name=run_name, manifest_path=args.manifest)

    _update_manifest_paths(manifest_payload, plans, out_manifest, out_config, out_dir)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    source_config_path = _resolve_source_config_path(manifest)
    if source_config_path and source_config_path.exists():
        _write_config(source_config_path, out_config, plans)
    else:
        print("Warning: source config not found; wrote manifest only.")

    export_log = out_dir / "export_invocation.json"
    export_log.write_text(json.dumps(invocation, indent=2), encoding="utf-8")

    print(f"\nWrote manifest: {out_manifest}")
    if out_config.exists():
        print(f"Wrote config: {out_config}")
        print(f"Next: python -m fisheye.training.train_detection {out_config} --manifest {out_manifest}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
