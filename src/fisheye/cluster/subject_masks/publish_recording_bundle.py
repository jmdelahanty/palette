"""Publish one proof-bound whole-recording subject-mask bundle.

The compute archive is treated as a selector-ineligible draft.  This command
turns its raw and refined producer receipts into production-streaming source
receipts, rematerializes both cores through the shared storage planner,
computes the independent quality run, and atomically imports the members as one
inactive bundle.  The current profile assembles a receipt-bound sampled-contour
cache as the fourth bundle-v3 member.  Omitting ``--cache-run`` remains an
explicit legacy three-member compatibility path.  Activation is separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.subject_mask_worker_pool import (
    cap_subject_mask_driver_opencv_threads,
)
from fisheye.shared.subject_mask_crop_placement import (
    normalize_subject_mask_crop_placement,
)
from fisheye.shared.subject_mask_attempt import (
    validate_subject_mask_attempt,
    validate_subject_mask_scientific_identity,
)
from fisheye.shared.subject_mask_worker_receipt import (
    build_recording_subject_mask_source_receipt,
    validate_recording_subject_mask_assembly_identity,
    validate_refined_worker_binds_raw_worker,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED,
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS,
    activate_subject_mask_bundle,
    preflight_referenced_subject_mask_member,
    publish_subject_mask_bundle_candidate,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SubjectMaskCoreValidationMode,
    build_subject_mask_core_coordinate_dependencies,
    publish_selector_ineligible_subject_mask_core_snapshot,
)
from fisheye.shared.zarr.crop_manifest import (
    CROP_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
    CROP_RUN_MANIFEST_ATTRIBUTE,
    validate_crop_run_manifest,
)
from fisheye.shared.zarr.subject_mask_cache_publication import (
    DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
    publish_selector_ineligible_subject_mask_sampled_contours,
)
from fisheye.shared.zarr.subject_mask_sampled_contour_worker_receipt import (
    build_subject_mask_sampled_contour_worker_assembly,
    load_subject_mask_sampled_contour_worker_receipt,
    sampled_contour_worker_arrays,
    validate_subject_mask_sampled_contour_worker_receipt,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    SubjectMaskQualityComposableSourceExpectation,
    publish_selector_ineligible_subject_mask_quality_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    build_subject_mask_quality_partition_assembly,
    load_subject_mask_quality_partition_arrays,
    validate_subject_mask_quality_partition,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    selected_subject_mask_quality_recipe_name,
    subject_mask_quality_recipe_by_name,
    subject_mask_quality_recipe_names,
)
from fisheye.shared.zarr.subject_mask_final_layout_units import (
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
)
from fisheye.shared.zarr.subject_mask_validation_receipt import (
    validate_subject_mask_source_run_manifest,
    validate_subject_mask_source_validation_receipt,
)
from fisheye.shared.zarr.subject_mask_schema import (
    RAW_SUBJECT_MASK_UINT8_SCHEMA_V1,
    REFINED_SUBJECT_MASK_CORE_SCHEMA_V1,
    SubjectMaskComponentRegistry,
    SubjectMaskDimensions,
    derive_subject_mask_frame_row_offsets,
)
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)

_SCIENCE_ATTR = "subject_mask_scientific_identity"
_ATTEMPT_ATTR = "subject_mask_attempt"
_WORKER_RECEIPT_ATTR = "subject_mask_worker_semantic_receipt_binding"
_RECORDING_SOURCE_RECEIPT_ATTR = "subject_mask_recording_source_receipt_binding"


class _ConcatenatedRows:
    """Read-only first-axis concatenation used during bounded publication."""

    def __init__(self, arrays: Sequence[Any]) -> None:
        if not arrays:
            raise ValueError("Concatenated array requires at least one source.")
        trailing = tuple(int(value) for value in arrays[0].shape[1:])
        dtype = np.dtype(arrays[0].dtype)
        for value in arrays:
            if tuple(int(item) for item in value.shape[1:]) != trailing:
                raise ValueError("Concatenated array trailing shapes differ.")
            if np.dtype(value.dtype) != dtype:
                raise ValueError("Concatenated array dtypes differ.")
        self._arrays = tuple(arrays)
        self._offsets = np.cumsum(
            [0, *(int(value.shape[0]) for value in self._arrays)],
            dtype=np.int64,
        )
        self.shape = (int(self._offsets[-1]), *trailing)
        self.dtype = dtype
        self.ndim = len(self.shape)

    def __getitem__(self, key: Any) -> np.ndarray:
        if key is Ellipsis:
            key = (slice(None),) * self.ndim
        elif not isinstance(key, tuple):
            key = (key,)
        key = (*key, *(slice(None),) * (self.ndim - len(key)))
        first, trailing = key[0], key[1:]
        if isinstance(first, (int, np.integer)):
            index = int(first)
            if index < 0:
                index += self.shape[0]
            if not 0 <= index < self.shape[0]:
                raise IndexError(index)
            source_index = int(np.searchsorted(self._offsets, index, side="right") - 1)
            local = index - int(self._offsets[source_index])
            return np.asarray(self._arrays[source_index][(local, *trailing)])
        if isinstance(first, slice):
            start, stop, step = first.indices(self.shape[0])
            if step != 1:
                indices = np.arange(start, stop, step, dtype=np.int64)
                return self[(indices, *trailing)]
            if start >= stop:
                return np.empty((0, *self.shape[1:]), dtype=self.dtype)[
                    (slice(None), *trailing)
                ]
            first_source = int(np.searchsorted(self._offsets, start, side="right") - 1)
            last_source = int(
                np.searchsorted(self._offsets, stop - 1, side="right") - 1
            )
            pieces: list[np.ndarray] = []
            for source_index in range(first_source, last_source + 1):
                source = self._arrays[source_index]
                source_start = int(self._offsets[source_index])
                source_stop = int(self._offsets[source_index + 1])
                left = max(start, source_start)
                right = min(stop, source_stop)
                if left < right:
                    pieces.append(
                        np.asarray(
                            source[
                                (
                                    slice(left - source_start, right - source_start),
                                    *trailing,
                                )
                            ]
                        )
                    )
            return pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=0)
        indices = np.asarray(first, dtype=np.int64).reshape(-1)
        return np.stack([self[(int(index), *trailing)] for index in indices], axis=0)


def _paths(group: Any, names: Sequence[str]) -> dict[str, Any]:
    missing = [name for name in names if name not in group]
    if missing:
        raise ValueError(f"Group {group.path!r} lacks exact arrays: {missing!r}.")
    return {name: group[name] for name in names}


def _crop_arrays(crop: Any) -> dict[str, Any]:
    arrays = _paths(
        crop,
        (
            "instance_key",
            "source_acquisition_frame_index",
            "frame_row_offsets",
            "source_crop_xywh",
        ),
    )
    arrays["source_crop_xywh"] = _subject_mask_crop_placement(crop)
    return arrays


def _subject_mask_crop_placement(crop: Any) -> np.ndarray:
    row_count = int(crop["source_crop_xywh"].shape[0])
    rows = np.arange(row_count, dtype=np.int64)
    placement, _evidence = normalize_subject_mask_crop_placement(
        crop,
        crop_run=str(crop.path).strip("/").rsplit("/", 1)[-1],
        target_rows=rows,
        values=np.asarray(crop["source_crop_xywh"][:]),
    )
    return placement


def _require_complete_order(run: Any, crop: Any, *, role: str) -> np.ndarray:
    rows = np.asarray(run["source_crop_row_ids"][...], dtype=np.int64)
    expected = np.arange(int(crop["instance_key"].shape[0]), dtype=np.int64)
    if not np.array_equal(rows, expected):
        raise ValueError(
            f"{role} draft must cover the complete crop rowset in canonical order."
        )
    return rows


def _raw_arrays(
    run: Any,
    crop: Any,
    *,
    n_frames: int,
    source_crop_arrays: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_crop_arrays = (
        _crop_arrays(crop) if source_crop_arrays is None else source_crop_arrays
    )
    _require_complete_order(run, crop, role="Raw subject-mask")
    arrays = _paths(
        run,
        (
            "source_crop_row_ids",
            "instance_key",
            "source_acquisition_frame_index",
            "mask_probs_roi",
            "available_channels",
            "metrics/prob_max",
            "metrics/mask_present",
            "metrics/area_px",
            "metrics/centroid_xy",
            "metrics/centroid_valid",
            "metrics/bbox_xyxy",
            "metrics/bbox_valid",
        ),
    )
    frames = np.asarray(arrays["source_acquisition_frame_index"][...], dtype=np.int64)
    arrays["frame_row_offsets"] = derive_subject_mask_frame_row_offsets(
        frames, n_frames=n_frames
    )
    arrays["source_crop_xywh"] = resolved_crop_arrays["source_crop_xywh"]
    return arrays


def _refined_arrays(
    run: Any,
    crop: Any,
    *,
    n_frames: int,
    source_crop_arrays: Mapping[str, Any] | None = None,
    crop_frames: np.ndarray | None = None,
) -> dict[str, Any]:
    resolved_crop_arrays = (
        _crop_arrays(crop) if source_crop_arrays is None else source_crop_arrays
    )
    resolved_crop_frames = (
        np.asarray(
            resolved_crop_arrays["source_acquisition_frame_index"][:],
            dtype=np.int64,
        )
        if crop_frames is None
        else crop_frames
    )
    rows = _require_complete_order(run, crop, role="Refined subject-mask")
    arrays = _paths(
        run,
        (
            "source_crop_row_ids",
            "masks_roi",
            "available_channels",
            "metrics/mask_present",
            "metrics/area_px",
            "metrics/centroid_xy",
            "metrics/centroid_valid",
            "metrics/bbox_xyxy",
            "metrics/bbox_valid",
        ),
    )
    frames = np.asarray(resolved_crop_frames[rows], dtype=np.int64)
    arrays.update(
        {
            "instance_key": resolved_crop_arrays["instance_key"],
            "source_acquisition_frame_index": frames,
            "frame_row_offsets": derive_subject_mask_frame_row_offsets(
                frames, n_frames=n_frames
            ),
            "source_crop_xywh": resolved_crop_arrays["source_crop_xywh"],
        }
    )
    return arrays


def _strict_attrs(attrs: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in names:
        if name in attrs:
            value = attrs[name]
            json.dumps(value, allow_nan=False)
            result[name] = value
    return result


def _worker_evidence(
    archive: Path, run: Any, *, global_start_row: int = 0
) -> dict[str, Any]:
    science = run.attrs.get(_SCIENCE_ATTR)
    attempt = run.attrs.get(_ATTEMPT_ATTR)
    binding = run.attrs.get(_WORKER_RECEIPT_ATTR)
    if run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        raise ValueError(f"{run.path} is not a complete producer run.")
    if not isinstance(science, Mapping) or validate_subject_mask_scientific_identity(
        science
    ):
        raise ValueError(f"{run.path} lacks a valid scientific identity.")
    if not isinstance(attempt, Mapping) or validate_subject_mask_attempt(attempt):
        raise ValueError(f"{run.path} lacks a valid attempt identity.")
    if not isinstance(binding, Mapping):
        raise ValueError(f"{run.path} lacks a worker semantic receipt binding.")
    relative_path = str(binding.get("relative_path") or "").strip()
    if not relative_path:
        raise ValueError(f"{run.path} worker receipt is not durably persisted.")
    receipt_bytes = (archive / relative_path).read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != binding.get("document_sha256"):
        raise ValueError(f"{run.path} worker receipt document digest changed.")
    receipt = json.loads(receipt_bytes)
    if receipt.get("payload_digest") != binding.get("payload_digest"):
        raise ValueError(f"{run.path} worker receipt payload binding changed.")
    return {
        "global_start_row": int(global_start_row),
        "scientific_identity": dict(science),
        "attempt": dict(attempt),
        "receipt": receipt,
    }


def _raw_shard_collection(
    runs: Sequence[Any],
    crop: Any,
    *,
    n_frames: int,
    archive: Path,
    source_crop_arrays: Mapping[str, Any],
    crop_frames: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Expose ordered raw shards as one exact recording array inventory."""

    if not runs:
        raise ValueError("Raw shard collection cannot be empty.")
    ordered: list[tuple[int, Any, np.ndarray]] = []
    for run in runs:
        rows = np.asarray(run["source_crop_row_ids"][:], dtype=np.int64)
        if rows.size == 0 or np.any(np.diff(rows) != 1):
            raise ValueError(f"{run.path} crop rows are not one contiguous interval.")
        ordered.append((int(rows[0]), run, rows))
    ordered.sort(key=lambda item: item[0])
    row_count = int(crop["instance_key"].shape[0])
    cursor = 0
    for start, _run, rows in ordered:
        if start != cursor or int(rows[-1]) != cursor + int(rows.size) - 1:
            raise ValueError(
                "Raw shard union must cover every canonical crop row exactly once "
                "in order."
            )
        cursor += int(rows.size)
    if cursor != row_count:
        raise ValueError(
            "Raw shard union must cover every canonical crop row exactly once in order."
        )
    expected_rows = np.arange(row_count, dtype=np.int64)
    labels = tuple(str(value) for value in ordered[0][1].attrs["mask_labels"])
    threshold = float(ordered[0][1].attrs.get("mask_probability_threshold", 0.5))
    available = np.asarray(ordered[0][1]["available_channels"][:], dtype=bool)
    for _start, run, _rows in ordered[1:]:
        if tuple(str(value) for value in run.attrs["mask_labels"]) != labels:
            raise ValueError("Raw shard component registries differ.")
        if float(run.attrs.get("mask_probability_threshold", 0.5)) != threshold:
            raise ValueError("Raw shard probability thresholds differ.")
        if not np.array_equal(
            np.asarray(run["available_channels"][:], dtype=bool), available
        ):
            raise ValueError("Raw shard available-channel declarations differ.")
    row_paths = (
        "mask_probs_roi",
        "metrics/prob_max",
        "metrics/mask_present",
        "metrics/area_px",
        "metrics/centroid_xy",
        "metrics/centroid_valid",
        "metrics/bbox_xyxy",
        "metrics/bbox_valid",
    )
    arrays: dict[str, Any] = {
        path: _ConcatenatedRows([item[1][path] for item in ordered])
        for path in row_paths
    }
    arrays.update(
        {
            "source_crop_row_ids": expected_rows,
            "instance_key": source_crop_arrays["instance_key"],
            "source_acquisition_frame_index": crop_frames,
            "frame_row_offsets": derive_subject_mask_frame_row_offsets(
                crop_frames,
                n_frames=n_frames,
            ),
            "source_crop_xywh": source_crop_arrays["source_crop_xywh"],
            "available_channels": available,
        }
    )
    workers = [
        _worker_evidence(archive, run, global_start_row=start)
        for start, run, _rows in ordered
    ]
    return arrays, workers


def _refined_shard_collection(
    runs: Sequence[Any],
    crop: Any,
    *,
    n_frames: int,
    archive: Path,
    source_crop_arrays: Mapping[str, Any],
    crop_frames: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Expose ordered refined clip outputs as one exact recording inventory."""

    if not runs:
        raise ValueError("Refined shard collection cannot be empty.")
    ordered: list[tuple[int, Any, np.ndarray]] = []
    for run in runs:
        rows = np.asarray(run["source_crop_row_ids"][:], dtype=np.int64)
        if rows.size == 0 or np.any(np.diff(rows) != 1):
            raise ValueError(f"{run.path} crop rows are not one contiguous interval.")
        ordered.append((int(rows[0]), run, rows))
    ordered.sort(key=lambda item: item[0])
    row_count = int(crop["instance_key"].shape[0])
    cursor = 0
    for start, _run, rows in ordered:
        if start != cursor or int(rows[-1]) != cursor + int(rows.size) - 1:
            raise ValueError(
                "Refined shard union must cover every canonical crop row exactly once "
                "in order."
            )
        cursor += int(rows.size)
    if cursor != row_count:
        raise ValueError(
            "Refined shard union must cover every canonical crop row exactly once "
            "in order."
        )
    expected_rows = np.arange(row_count, dtype=np.int64)
    labels = tuple(str(value) for value in ordered[0][1].attrs["mask_labels"])
    available = np.asarray(ordered[0][1]["available_channels"][:], dtype=bool)
    for _start, run, _rows in ordered[1:]:
        if tuple(str(value) for value in run.attrs["mask_labels"]) != labels:
            raise ValueError("Refined shard component registries differ.")
        if not np.array_equal(
            np.asarray(run["available_channels"][:], dtype=bool), available
        ):
            raise ValueError("Refined shard available-channel declarations differ.")
    row_paths = (
        "masks_roi",
        "metrics/mask_present",
        "metrics/area_px",
        "metrics/centroid_xy",
        "metrics/centroid_valid",
        "metrics/bbox_xyxy",
        "metrics/bbox_valid",
    )
    arrays: dict[str, Any] = {
        path: _ConcatenatedRows([item[1][path] for item in ordered])
        for path in row_paths
    }
    frames = crop_frames
    arrays.update(
        {
            "source_crop_row_ids": expected_rows,
            "instance_key": source_crop_arrays["instance_key"],
            "source_acquisition_frame_index": frames,
            "frame_row_offsets": derive_subject_mask_frame_row_offsets(
                frames,
                n_frames=n_frames,
            ),
            "source_crop_xywh": source_crop_arrays["source_crop_xywh"],
            "available_channels": available,
        }
    )
    workers = [
        _worker_evidence(archive, run, global_start_row=start)
        for start, run, _rows in ordered
    ]
    return arrays, workers


def _sampled_contour_worker_inputs(
    runs: Sequence[Any],
    receipt_paths: Sequence[Path],
    *,
    source_producer_evidence: Mapping[str, Any],
    dimensions: SubjectMaskDimensions,
    components: SubjectMaskComponentRegistry,
    producer_commit: str,
) -> tuple[dict[str, Any], dict[str, object]]:
    """Validate and concatenate worker-produced fixed-count contour rows."""

    if len(runs) != len(receipt_paths) or not runs:
        raise ValueError(
            "Sampled-contour receipts must cover every refined worker exactly once."
        )
    run_by_path = {str(run.path).strip("/"): run for run in runs}
    evidence_workers = source_producer_evidence.get("workers")
    if not isinstance(evidence_workers, list):
        raise ValueError("Refined producer evidence lacks its worker inventory.")
    dense_receipt_by_path = {
        str(worker.get("run_path")): worker.get("worker_receipt")
        for worker in evidence_workers
        if isinstance(worker, Mapping)
    }
    validated: list[dict[str, Any]] = []
    for receipt_path in receipt_paths:
        receipt = load_subject_mask_sampled_contour_worker_receipt(receipt_path)
        payload = receipt.get("payload")
        run_path = (
            payload.get("source_run_path") if isinstance(payload, Mapping) else None
        )
        run = run_by_path.get(str(run_path))
        worker_receipt = dense_receipt_by_path.get(str(run_path))
        if run is None or not isinstance(worker_receipt, Mapping):
            raise ValueError(
                "Sampled-contour receipt does not identify one refined worker."
            )
        validated.append(
            validate_subject_mask_sampled_contour_worker_receipt(
                receipt,
                run=run,
                worker_receipt=worker_receipt,
            )
        )
    ordered = sorted(
        validated,
        key=lambda receipt: receipt["payload"]["global_row_interval"]["start_row"],
    )
    ordered_runs = [
        run_by_path[receipt["payload"]["source_run_path"]] for receipt in ordered
    ]
    per_run_arrays = [
        sampled_contour_worker_arrays(run, components=components)
        for run in ordered_runs
    ]
    expected_paths = set(per_run_arrays[0])
    if any(set(arrays) != expected_paths for arrays in per_run_arrays[1:]):
        raise ValueError("Sampled-contour worker array inventories differ.")
    arrays = {
        path: _ConcatenatedRows([worker[path] for worker in per_run_arrays])
        for path in sorted(expected_paths)
    }
    assembly = build_subject_mask_sampled_contour_worker_assembly(
        ordered,
        source_producer_evidence=source_producer_evidence,
        n_rois=dimensions.n_rois,
        components=components,
        producer_commit=str(producer_commit),
    )
    return arrays, assembly


def _quality_partition_inputs(
    runs: Sequence[Any],
    partition_roots: Sequence[Path],
    *,
    source_producer_evidence: Mapping[str, Any],
    n_rois: int,
    producer_commit: str,
    raw_source_producer_evidence: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, object]]:
    """Validate and concatenate receipt-bound observation-local QC partitions.

    ``raw_source_producer_evidence`` (the raw member's recording producer
    evidence) is supplied only for a recipe that reads the raw member; each
    partition is then also validated against its exact raw worker receipt.
    """

    if len(runs) != len(partition_roots) or not runs:
        raise ValueError(
            "Quality partitions must cover every refined worker exactly once."
        )
    run_by_path = {str(run.path).strip("/"): run for run in runs}
    evidence_workers = source_producer_evidence.get("workers")
    if not isinstance(evidence_workers, list):
        raise ValueError("Refined producer evidence lacks its worker inventory.")
    dense_receipt_by_path = {
        str(worker.get("run_path")): worker.get("worker_receipt")
        for worker in evidence_workers
        if isinstance(worker, Mapping)
    }
    raw_receipt_by_path: dict[str, Any] = {}
    if raw_source_producer_evidence is not None:
        raw_workers = raw_source_producer_evidence.get("workers")
        if not isinstance(raw_workers, list):
            raise ValueError("Raw producer evidence lacks its worker inventory.")
        raw_receipt_by_path = {
            str(worker.get("run_path")): worker.get("worker_receipt")
            for worker in raw_workers
            if isinstance(worker, Mapping)
        }
    validated: list[tuple[dict[str, Any], Path]] = []
    for partition_root in partition_roots:
        receipt_path = partition_root.expanduser().resolve() / "receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        payload = receipt.get("payload") if isinstance(receipt, Mapping) else None
        run_path = (
            payload.get("source_run_path") if isinstance(payload, Mapping) else None
        )
        if run_path not in run_by_path or not isinstance(
            dense_receipt_by_path.get(str(run_path)), Mapping
        ):
            raise ValueError("Quality partition does not identify one refined worker.")
        raw_kwargs: dict[str, Any] = {}
        if raw_source_producer_evidence is not None:
            raw_binding = payload.get("source_raw_worker")
            raw_path = (
                raw_binding.get("run_path")
                if isinstance(raw_binding, Mapping)
                else None
            )
            if not isinstance(raw_receipt_by_path.get(str(raw_path)), Mapping):
                raise ValueError("Quality partition does not identify one raw worker.")
            raw_kwargs["raw_worker_receipt"] = raw_receipt_by_path[str(raw_path)]
        validated_receipt = validate_subject_mask_quality_partition(
            partition_root,
            source_worker_receipt=dense_receipt_by_path[str(run_path)],
            verify_values=True,
            **raw_kwargs,
        )
        validated.append((validated_receipt, partition_root.expanduser().resolve()))
    ordered = sorted(
        validated,
        key=lambda item: item[0]["payload"]["work_unit"]["global_row_interval"][
            "start_row"
        ],
    )
    receipts = [item[0] for item in ordered]
    per_partition = [
        load_subject_mask_quality_partition_arrays(item[1]) for item in ordered
    ]
    expected_paths = set(per_partition[0])
    if any(set(arrays) != expected_paths for arrays in per_partition[1:]):
        raise ValueError("Quality partition array inventories differ.")
    arrays = {
        path: _ConcatenatedRows([partition[path] for partition in per_partition])
        for path in sorted(expected_paths)
    }
    assembly = build_subject_mask_quality_partition_assembly(
        receipts,
        n_rois=int(n_rois),
        producer_commit=str(producer_commit),
        source_producer_evidence=source_producer_evidence,
        # Passed only for the raw-bound recipe so the default call is unchanged.
        **(
            {"raw_source_producer_evidence": raw_source_producer_evidence}
            if raw_source_producer_evidence is not None
            else {}
        ),
    )
    return arrays, assembly


def _consistent_refined_source_attrs(
    runs: Sequence[Any],
    *,
    labels: Sequence[str],
) -> dict[str, Any]:
    names = (
        "assignment_keypoint_group",
        "assignment_keypoints_run",
        "assignment_keypoint_run",
        "source_crop_xywh_normalization",
    )
    result: dict[str, Any] = {"mask_labels": [str(value) for value in labels]}
    for name in names:
        values = [run.attrs.get(name) for run in runs]
        encoded = [
            json.dumps(value, sort_keys=True, allow_nan=False) for value in values
        ]
        if len(set(encoded)) != 1:
            raise ValueError(f"Refined shard {name} declarations differ.")
        if values[0] is not None:
            result[name] = values[0]
    return result


def _prebuilt_source_documents(
    archive: Path,
    run: Any,
    *,
    kind: str,
    source_run_path: str,
    schema: Any,
    arrays: Mapping[str, Any],
    dimensions: SubjectMaskDimensions,
    components: SubjectMaskComponentRegistry,
    threshold: float | None,
) -> tuple[dict[str, object], dict[str, object]] | None:
    binding = run.attrs.get(_RECORDING_SOURCE_RECEIPT_ATTR)
    if binding is None:
        return None
    if not isinstance(binding, Mapping) or set(binding) != {
        "schema_id",
        "schema_version",
        "payload_digest",
        "relative_path",
        "document_sha256",
        "storage",
    }:
        raise ValueError(f"{run.path} recording source receipt binding is invalid.")
    relative = str(binding.get("relative_path") or "")
    if (
        binding.get("storage") != "strict_json_sidecar_v1"
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError(f"{run.path} recording source receipt path is unsafe.")
    receipt_bytes = (archive / relative).read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != binding.get("document_sha256"):
        raise ValueError(f"{run.path} recording source receipt document changed.")
    receipt = json.loads(receipt_bytes)
    if receipt.get("payload_digest") != binding.get("payload_digest"):
        raise ValueError(f"{run.path} recording source receipt payload changed.")
    manifest = run.attrs.get("run_manifest")
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{run.path} recording source manifest is absent.")
    validated_manifest = validate_subject_mask_source_run_manifest(manifest)
    validated_receipt = validate_subject_mask_source_validation_receipt(
        receipt,
        kind=kind,
        source_run_path=source_run_path,
        source_manifest=validated_manifest,
        schema=schema,
        arrays=arrays,
        dimensions=dimensions,
        components=components,
        threshold=threshold,
    )
    return validated_manifest, validated_receipt


REFERENCED_RAW_PREFLIGHT_POLICY = "referenced_raw_member_early_metadata_preflight_v1"


def _refined_draft_worker(run: Any) -> dict[str, Any]:
    """The row interval and scientific identity of one refined draft worker."""

    science = run.attrs.get(_SCIENCE_ATTR)
    if not isinstance(science, Mapping) or validate_subject_mask_scientific_identity(
        science
    ):
        raise ValueError(f"{run.path} lacks a valid scientific identity.")
    rows = np.asarray(run["source_crop_row_ids"][:], dtype=np.int64)
    if rows.size == 0 or np.any(np.diff(rows) != 1):
        raise ValueError(f"{run.path} crop rows are not one contiguous interval.")
    return {
        "global_row_interval": {
            "start_row": int(rows[0]),
            "stop_row": int(rows[-1]) + 1,
        },
        "scientific_identity": dict(science),
    }


def preflight_referenced_raw_member(
    *,
    analysis_zarr: Path,
    draft_zarr: Path,
    crop_run: str,
    raw_draft_parent: str,
    raw_draft_names: Sequence[str],
    refined_draft_names: Sequence[str] | None,
    reference_raw_member: str,
    expected_manifest_payload_digest: str | None,
    new_member_run_ids: Mapping[str, str],
    bundle_id: str,
) -> dict[str, Any]:
    """Every check of a referenced raw member that needs no local work.

    In order, reading only metadata, the raw member's JSON sidecar and the
    refined drafts' attributes and crop row ids:

    1. the archive raw member (``preflight_referenced_subject_mask_member``):
       exists, complete, selector-ineligible and unselected, a coordinate
       v4/v5 raw core, carries the expected manifest digest, passes
       persisted-core validation, already belongs to a complete bundle of the
       archive's recording, its files match its import receipt inventory, its
       source-validation sidecar verifies; and the refined, quality, cache
       and bundle names this publication will create do not exist yet;
    2. the raw member is bound to this job's crop run and crop-v2 manifest;
    3. the sidecar's producer evidence is the producer identity the raw
       manifest binds and validates as a current recording assembly;
    4. the raw drafts the caller names are exactly that assembly's workers;
    5. every refined draft worker (the clip packages' refined runs) was
       finalized from the raw worker of that assembly covering the same rows,
       and together they cover every raw worker exactly once.

    ``draft_zarr`` supplies the crop run and the refined drafts.  A caller
    that has no refined drafts yet (the receipt-composed publisher, before it
    extracts its clip packages) passes ``refined_draft_names=None`` to run
    checks 1-4 only; the recording publisher then runs all five.

    Returns the raw manifest and sidecar the publication then uses in place
    of a locally materialized raw member.
    """

    started = time.perf_counter()
    target = analysis_zarr.expanduser().resolve()
    member = preflight_referenced_subject_mask_member(
        target,
        run_id=reference_raw_member,
        expected_manifest_payload_digest=expected_manifest_payload_digest,
        new_member_run_ids=new_member_run_ids,
        bundle_id=bundle_id,
    )
    manifest = member["manifest"]
    receipt = member["source_validation_receipt"]
    label = f"Referenced raw member {member['run_path']}"
    payload = manifest["payload"]  # type: ignore[index]
    draft = open_zarr_root(draft_zarr.expanduser().resolve(), mode="r")
    crop = draft[f"crop_runs/{crop_run}"]
    crop_manifest = crop.attrs.get(CROP_RUN_MANIFEST_ATTRIBUTE)
    dependencies = payload.get("coordinate_dependencies")
    document = (
        dependencies.get("document") if isinstance(dependencies, Mapping) else None
    )
    raw_crop = document.get("crop") if isinstance(document, Mapping) else None
    if (
        not isinstance(crop_manifest, Mapping)
        or not isinstance(raw_crop, Mapping)
        or raw_crop.get("run_path") != f"crop_runs/{crop_run}"
        or raw_crop.get("manifest_payload_digest")
        != crop_manifest.get("payload_digest")
    ):
        raise RuntimeError(
            f"{label} is bound to another crop run or crop manifest than "
            f"crop_runs/{crop_run}."
        )
    source = payload["source"]
    evidence = receipt["payload"].get("producer_evidence")  # type: ignore[index]
    producer = source["manifest"]["payload"].get("producer_identity")
    if (
        not isinstance(evidence, Mapping)
        or not isinstance(producer, Mapping)
        or canonical_json_sha256(evidence) != producer.get("digest")
    ):
        raise RuntimeError(
            f"{label} sidecar producer evidence differs from the producer "
            "identity its manifest binds."
        )
    dimensions = payload["logical_schema"]["dimensions"]
    try:
        validated = validate_recording_subject_mask_assembly_identity(
            evidence,
            kind="raw_probability_uint8",
            stage_kind="raw_subject_mask",
            source_run_path=str(source["run_path"]),
            n_rois=int(dimensions["n_rois"]),
            n_frames=int(dimensions["n_frames"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{label} producer evidence is not a valid recording assembly: {exc}"
        ) from exc
    raw_workers = list(validated["workers"])
    worker_paths = [str(worker["run_path"]) for worker in raw_workers]
    named = sorted(f"{raw_draft_parent}/{name}" for name in raw_draft_names)
    if named != sorted(worker_paths):
        raise RuntimeError(
            f"{label} was assembled from workers {sorted(worker_paths)!r}, not "
            f"the raw drafts named {named!r}."
        )
    by_interval = {
        (
            int(worker["global_row_interval"]["start_row"]),
            int(worker["global_row_interval"]["stop_row"]),
        ): worker
        for worker in raw_workers
    }
    matched: set[tuple[int, int]] = set()
    for name in refined_draft_names or ():
        run = draft[f"refined_subject_masks_runs/{name}"]
        refined_worker = _refined_draft_worker(run)
        interval = (
            refined_worker["global_row_interval"]["start_row"],
            refined_worker["global_row_interval"]["stop_row"],
        )
        raw_worker = by_interval.get(interval)
        if raw_worker is None or interval in matched:
            raise RuntimeError(
                f"Refined draft {name!r} covers rows {list(interval)}, which no "
                f"single worker of {label} covers."
            )
        try:
            validate_refined_worker_binds_raw_worker(refined_worker, raw_worker)
        except ValueError as exc:
            raise RuntimeError(
                f"Refined draft {name!r} was not finalized from {label}: {exc}"
            ) from exc
        matched.add(interval)
    if refined_draft_names is not None and matched != set(by_interval):
        raise RuntimeError(
            f"The refined drafts do not cover every worker of {label}."
        )
    return {
        "policy": REFERENCED_RAW_PREFLIGHT_POLICY,
        "recording_identity": member["recording_identity"],
        "raw_run_id": member["run_id"],
        "raw_run_path": member["run_path"],
        "manifest": manifest,
        "manifest_payload_digest": member["manifest_payload_digest"],
        "logical_content_digest": member["logical_content_digest"],
        "owner_bundle_ids": list(member["owner_bundle_ids"]),  # type: ignore[call-overload]
        "physical_verification": member["physical_verification"],
        "source_validation_receipt": receipt,
        "source_run_path": str(source["run_path"]),
        "raw_worker_count": len(raw_workers),
        "refined_drafts_checked": refined_draft_names is not None,
        "elapsed_seconds": float(time.perf_counter() - started),
    }


def publish_recording_subject_mask_bundle(
    *,
    analysis_zarr: Path,
    draft_zarr: Path,
    crop_run: str,
    raw_draft_parent: str = "subject_mask_runs",
    raw_draft_run: str,
    raw_draft_runs: Sequence[str] | None = None,
    refined_draft_run: str,
    raw_run: str | None = None,
    refined_run: str,
    quality_run: str,
    bundle_id: str,
    local_output_root: Path,
    quality_scratch_root: Path,
    quality_compute_workers: int = 1,
    quality_partition_roots: Sequence[Path] | None = None,
    require_worker_quality: bool = False,
    quality_partition_producer_commit: str | None = None,
    cache_run: str | None = None,
    activate: bool = False,
    refined_draft_runs: Sequence[str] | None = None,
    cache_source_compute_block_bytes: int = DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
    cache_compute_workers: int = 1,
    core_physical_unit_workers: int = 1,
    core_validation_mode: SubjectMaskCoreValidationMode | str = (
        SubjectMaskCoreValidationMode.PRODUCTION_STREAMING
    ),
    raw_final_layout_unit_packages: Sequence[Path] | None = None,
    refined_final_layout_unit_packages: Sequence[Path] | None = None,
    require_complete_final_layout_units: bool = False,
    sampled_contour_worker_receipts: Sequence[Path] | None = None,
    require_worker_sampled_contours: bool = False,
    sampled_contour_producer_commit: str | None = None,
    coordinate_contract_policy: str = "require_crop_v2",
    allow_signed_hybrid_crop_rebase: bool = False,
    expected_work_units: Sequence[Mapping[str, Any]] | None = None,
    copy_backend: str = "python",
    quality_recipe: str | None = None,
    reference_raw_member: str | None = None,
    reference_raw_manifest_payload_digest: str | None = None,
    referenced_raw_content_verification: str = (
        SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED
    ),
) -> dict[str, object]:
    """Publish one inactive recording subject-mask bundle.

    ``reference_raw_member`` (reference mode) names a raw member already
    published in ``analysis_zarr`` as a member of a complete bundle of the
    same recording.  The bundle then references that member (bundle manifest
    v6) instead of importing a freshly materialized raw copy: no raw core is
    assembled or written locally, its manifest and source-validation sidecar
    are read from the archive, and a quality recipe that reads raw reads the
    archive member.  Every check that needs no local work
    (``preflight_referenced_raw_member``) runs before anything is written.
    ``reference_raw_manifest_payload_digest`` optionally pins the member's
    manifest payload digest; ``referenced_raw_content_verification`` is
    passed to the bundle publisher (default: every array decoded and
    rehashed).  Without ``reference_raw_member`` behaviour is unchanged and
    ``raw_run`` is required.
    """

    # Resolve the opt-in quality recipe before any work.  ``None`` (or the
    # default recipe named explicitly) keeps every existing call and byte.
    quality_recipe = selected_subject_mask_quality_recipe_name(quality_recipe)
    selected_quality_recipe = (
        subject_mask_quality_recipe_by_name(quality_recipe)
        if quality_recipe is not None
        else None
    )
    quality_raw_bound = bool(
        selected_quality_recipe is not None
        and selected_quality_recipe.required_extra_inputs
    )
    if quality_raw_bound and cache_run is None:
        raise ValueError(
            "A quality recipe that reads the raw member requires --cache-run "
            "(raw-bound quality publishes only as the four-member bundle v5)."
        )
    if type(core_physical_unit_workers) is not int or core_physical_unit_workers <= 0:
        raise ValueError("core_physical_unit_workers must be a positive integer.")
    if type(quality_compute_workers) is not int or quality_compute_workers <= 0:
        raise ValueError("quality_compute_workers must be a positive integer.")
    if copy_backend not in {"python", "rsync"}:
        raise ValueError("copy_backend must be 'python' or 'rsync'.")
    resolved_core_validation_mode = SubjectMaskCoreValidationMode(core_validation_mode)
    contour_receipt_paths = tuple(sampled_contour_worker_receipts or ())
    quality_roots = tuple(quality_partition_roots or ())
    if require_worker_quality and not quality_roots:
        raise ValueError("Current subject-mask publication requires worker quality.")
    if quality_roots and not str(quality_partition_producer_commit or "").strip():
        raise ValueError("Worker quality requires its exact producer commit.")
    if require_worker_sampled_contours and not contour_receipt_paths:
        raise ValueError(
            "Current subject-mask publication requires worker sampled contours."
        )
    if contour_receipt_paths and cache_run is None:
        raise ValueError(
            "Worker sampled-contour receipts require a recording cache run id."
        )
    if contour_receipt_paths and not str(sampled_contour_producer_commit or "").strip():
        raise ValueError(
            "Worker sampled-contour receipts require their exact producer commit."
        )
    reference: dict[str, Any] | None = None
    if reference_raw_member is None:
        if raw_run is None:
            raise ValueError("raw_run is required unless a raw member is referenced.")
        if reference_raw_manifest_payload_digest is not None:
            raise ValueError(
                "reference_raw_manifest_payload_digest requires reference_raw_member."
            )
    else:
        if raw_run is not None and raw_run != reference_raw_member:
            raise ValueError(
                "A referenced raw member is the bundle's raw run; raw_run must be "
                "omitted or equal reference_raw_member."
            )
        raw_run = reference_raw_member
        if cache_run is None:
            raise ValueError(
                "A referenced raw member requires --cache-run (bundle v6 has four "
                "members)."
            )
        if str(coordinate_contract_policy).strip() != "require_crop_v2":
            raise ValueError(
                "A referenced raw member requires the crop-v2 coordinate contract."
            )
        if raw_final_layout_unit_packages:
            raise ValueError(
                "A referenced raw member is not materialized; raw final-layout "
                "packages must not be supplied."
            )
        if (
            referenced_raw_content_verification
            not in SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS
        ):
            raise ValueError(
                "referenced_raw_content_verification must be one of "
                f"{list(SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS)}."
            )
    target = analysis_zarr.expanduser().resolve()
    draft_path = draft_zarr.expanduser().resolve()
    output = local_output_root.expanduser().resolve()
    if reference_raw_member is not None:
        # Before any local output: everything about the referenced raw member
        # and the refined drafts' raw binding that needs no local work.
        reference = preflight_referenced_raw_member(
            analysis_zarr=target,
            draft_zarr=draft_path,
            crop_run=crop_run,
            raw_draft_parent=raw_draft_parent,
            raw_draft_names=tuple(
                dict.fromkeys(
                    str(value)
                    for value in (raw_draft_runs or (raw_draft_run,))
                    if str(value).strip()
                )
            ),
            refined_draft_names=tuple(
                dict.fromkeys(
                    str(value)
                    for value in (refined_draft_runs or (refined_draft_run,))
                    if str(value).strip()
                )
            ),
            reference_raw_member=reference_raw_member,
            expected_manifest_payload_digest=reference_raw_manifest_payload_digest,
            new_member_run_ids={
                "refined": refined_run,
                "quality": quality_run,
                "presentation_cache": str(cache_run),
            },
            bundle_id=bundle_id,
        )
    output.mkdir(parents=True, exist_ok=True)
    draft = open_zarr_root(draft_path, mode="r")
    crop = draft[f"crop_runs/{crop_run}"]
    policy = str(coordinate_contract_policy).strip()
    if policy not in {"require_crop_v2", "legacy_allow_missing"}:
        raise ValueError("Unsupported coordinate_contract_policy.")
    crop_manifest_value = crop.attrs.get(CROP_RUN_MANIFEST_ATTRIBUTE)
    crop_manifest: dict[str, Any] | None = None
    if isinstance(crop_manifest_value, Mapping):
        crop_errors = validate_crop_run_manifest(crop_manifest_value)
        if crop_errors:
            raise ValueError("Invalid crop run manifest: " + "; ".join(crop_errors))
        if (
            crop_manifest_value.get("schema_version")
            != CROP_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
        ):
            raise ValueError("Recording subject-mask publication requires crop v2.")
        crop_manifest = dict(crop_manifest_value)
    elif policy == "require_crop_v2":
        raise ValueError(
            "Recording subject-mask publication requires a persisted crop-v2 "
            "coordinate manifest."
        )
    if crop_manifest is not None and expected_work_units is None:
        raise ValueError(
            "Coordinate-aware recording publication requires the authoritative "
            "work-unit plan, including zero-row windows."
        )
    if raw_draft_parent not in {"subject_mask_runs", "subject_mask_shard_runs"}:
        raise ValueError("raw_draft_parent must name a canonical or shard raw parent.")
    raw_names = tuple(
        dict.fromkeys(
            str(value)
            for value in (raw_draft_runs or (raw_draft_run,))
            if str(value).strip()
        )
    )
    if not raw_names:
        raise ValueError("At least one raw draft run is required.")
    if reference is None:
        raw_drafts = [draft[f"{raw_draft_parent}/{name}"] for name in raw_names]
        raw_draft = raw_drafts[0]
    refined_names = tuple(
        dict.fromkeys(
            str(value)
            for value in (refined_draft_runs or (refined_draft_run,))
            if str(value).strip()
        )
    )
    if not refined_names:
        raise ValueError("At least one refined draft run is required.")
    refined_drafts = [
        draft[f"refined_subject_masks_runs/{name}"] for name in refined_names
    ]
    refined_draft = refined_drafts[0]
    n_frames = int(crop["frame_row_offsets"].shape[0]) - 1
    # Normalize the immutable crop placement once per recording operation.
    # Raw/refined assembly and both coordinate/core publishers then consume the
    # same in-memory view instead of rereading and renormalizing the full rowset.
    source_crop_arrays = _crop_arrays(crop)
    crop_frames = np.asarray(
        source_crop_arrays["source_acquisition_frame_index"][:], dtype=np.int64
    )
    raw_labels = (
        tuple(str(value) for value in raw_draft.attrs["mask_labels"])
        if reference is None
        else tuple(
            str(value)
            for value in reference["manifest"]["payload"]["logical_schema"][
                "components"
            ]["labels"]
        )
    )
    refined_labels = tuple(str(value) for value in refined_draft.attrs["mask_labels"])
    raw_components = SubjectMaskComponentRegistry(raw_labels)
    refined_components = SubjectMaskComponentRegistry(refined_labels)
    if reference is None:
        if len(raw_drafts) == 1:
            raw_arrays = _raw_arrays(
                raw_draft,
                crop,
                n_frames=n_frames,
                source_crop_arrays=source_crop_arrays,
            )
            raw_workers = [_worker_evidence(draft_path, raw_draft)]
            raw_source_path = f"{raw_draft_parent}/{raw_names[0]}"
        else:
            if raw_draft_parent != "subject_mask_shard_runs":
                raise ValueError("Multiple raw drafts must be immutable shard runs.")
            raw_arrays, raw_workers = _raw_shard_collection(
                raw_drafts,
                crop,
                n_frames=n_frames,
                archive=draft_path,
                source_crop_arrays=source_crop_arrays,
                crop_frames=crop_frames,
            )
            raw_source_path = f"subject_mask_shard_collections/{raw_run}"
    if len(refined_drafts) == 1:
        refined_arrays = _refined_arrays(
            refined_draft,
            crop,
            n_frames=n_frames,
            source_crop_arrays=source_crop_arrays,
            crop_frames=crop_frames,
        )
        refined_workers: list[dict[str, Any]] | None = None
        refined_source_path = f"refined_subject_masks_runs/{refined_names[0]}"
        refined_source_attrs = _strict_attrs(
            refined_draft.attrs,
            (
                "mask_labels",
                "assignment_keypoint_group",
                "assignment_keypoints_run",
                "assignment_keypoint_run",
                "source_crop_xywh_normalization",
                _SCIENCE_ATTR,
                _ATTEMPT_ATTR,
                _WORKER_RECEIPT_ATTR,
            ),
        )
    else:
        refined_arrays, refined_workers = _refined_shard_collection(
            refined_drafts,
            crop,
            n_frames=n_frames,
            archive=draft_path,
            source_crop_arrays=source_crop_arrays,
            crop_frames=crop_frames,
        )
        refined_source_path = f"refined_subject_mask_shard_collections/{refined_run}"
        refined_source_attrs = _consistent_refined_source_attrs(
            refined_drafts,
            labels=refined_labels,
        )
    if reference is None:
        raw_dimensions = SubjectMaskDimensions(
            n_frames=n_frames,
            n_rois=int(raw_arrays["mask_probs_roi"].shape[0]),
            n_channels=int(raw_arrays["mask_probs_roi"].shape[1]),
            roi_height=int(raw_arrays["mask_probs_roi"].shape[2]),
            roi_width=int(raw_arrays["mask_probs_roi"].shape[3]),
        )
    else:
        # The referenced member's own dimensions; its frame domain must be
        # this crop's.
        referenced_dimensions = reference["manifest"]["payload"]["logical_schema"][
            "dimensions"
        ]
        raw_dimensions = SubjectMaskDimensions(
            n_frames=int(referenced_dimensions["n_frames"]),
            n_rois=int(referenced_dimensions["n_rois"]),
            n_channels=int(referenced_dimensions["n_channels"]),
            roi_height=int(referenced_dimensions["roi_height"]),
            roi_width=int(referenced_dimensions["roi_width"]),
        )
    refined_dimensions = SubjectMaskDimensions(
        n_frames=n_frames,
        n_rois=int(refined_arrays["masks_roi"].shape[0]),
        n_channels=int(refined_arrays["masks_roi"].shape[1]),
        roi_height=int(refined_arrays["masks_roi"].shape[2]),
        roi_width=int(refined_arrays["masks_roi"].shape[3]),
    )
    for name in ("n_frames", "n_rois", "roi_height", "roi_width"):
        if getattr(raw_dimensions, name) != getattr(refined_dimensions, name):
            raise ValueError(
                "Raw and refined subject-mask row/pixel domains differ for "
                f"{name!r}."
            )
    if reference is None:
        threshold = float(raw_draft.attrs.get("mask_probability_threshold", 0.5))
        raw_documents = _prebuilt_source_documents(
            draft_path,
            raw_draft,
            kind="raw_probability_uint8",
            source_run_path=raw_source_path,
            schema=RAW_SUBJECT_MASK_UINT8_SCHEMA_V1,
            arrays=raw_arrays,
            dimensions=raw_dimensions,
            components=raw_components,
            threshold=threshold,
        )
        raw_source_manifest, raw_receipt = raw_documents or (
            build_recording_subject_mask_source_receipt(
                kind="raw_probability_uint8",
                stage_kind="raw_subject_mask",
                source_run_path=raw_source_path,
                schema=RAW_SUBJECT_MASK_UINT8_SCHEMA_V1,
                arrays=raw_arrays,
                dimensions=raw_dimensions,
                components=raw_components,
                threshold=threshold,
                workers=raw_workers,
                expected_work_units=expected_work_units,
            )
        )
        raw_coordinate_dependencies = (
            build_subject_mask_core_coordinate_dependencies(
                kind="raw_probability_uint8",
                crop_run_path=f"crop_runs/{crop_run}",
                crop_manifest=crop_manifest,
                source_crop_arrays=source_crop_arrays,
                source_run_path=raw_source_path,
                source_validation_receipt=raw_receipt,
                n_rois=raw_dimensions.n_rois,
                allow_signed_hybrid_crop_rebase=allow_signed_hybrid_crop_rebase,
            )
            if crop_manifest is not None
            else None
        )
        raw_store: Path | None = output / "raw.zarr"
        raw_publication = publish_selector_ineligible_subject_mask_core_snapshot(
            raw_arrays,
            source_crop_arrays=source_crop_arrays,
            source_manifest=raw_source_manifest,
            n_frames=n_frames,
            components=raw_components,
            destination=raw_store,
            run_id=raw_run,
            kind="raw_probability_uint8",
            source_run_path=raw_source_path,
            source_attributes=(
                _strict_attrs(
                    raw_draft.attrs,
                    (
                        "mask_labels",
                        _SCIENCE_ATTR,
                        _ATTEMPT_ATTR,
                        _WORKER_RECEIPT_ATTR,
                    ),
                )
                if len(raw_drafts) == 1
                else {"mask_labels": list(raw_labels)}
            ),
            threshold=threshold,
            validation_mode=resolved_core_validation_mode,
            source_validation_receipt=raw_receipt,
            coordinate_dependencies=raw_coordinate_dependencies,
            created_by="publish_recording_subject_mask_bundle",
            physical_unit_workers=core_physical_unit_workers,
            final_layout_unit_packages=tuple(raw_final_layout_unit_packages or ()),
            require_complete_final_layout_units=require_complete_final_layout_units,
        )
        raw_manifest = raw_publication.manifest
    else:
        # Reference mode: nothing raw is assembled, validated or written
        # locally.  The archive member's manifest and its verified
        # source-validation sidecar take the place of the local snapshot's.
        raw_manifest = reference["manifest"]
        raw_receipt = reference["source_validation_receipt"]
        raw_source_path = reference["source_run_path"]
        raw_store = None
    refined_documents = (
        _prebuilt_source_documents(
            draft_path,
            refined_draft,
            kind="refined_dense_core",
            source_run_path=refined_source_path,
            schema=REFINED_SUBJECT_MASK_CORE_SCHEMA_V1,
            arrays=refined_arrays,
            dimensions=refined_dimensions,
            components=refined_components,
            threshold=None,
        )
        if len(refined_drafts) == 1
        else None
    )
    refined_source_manifest, refined_receipt = refined_documents or (
        build_recording_subject_mask_source_receipt(
            kind="refined_dense_core",
            stage_kind="refined_subject_mask",
            source_run_path=refined_source_path,
            schema=REFINED_SUBJECT_MASK_CORE_SCHEMA_V1,
            arrays=refined_arrays,
            dimensions=refined_dimensions,
            components=refined_components,
            threshold=None,
            workers=(
                refined_workers
                if refined_workers is not None
                else [_worker_evidence(draft_path, refined_draft)]
            ),
            assembly_context={
                "source_raw_publication_manifest_digest": (
                    raw_manifest["payload_digest"]
                )
            },
            expected_work_units=expected_work_units,
            source_producer_evidence=raw_receipt["payload"]["producer_evidence"],
            source_producer_run_path=raw_source_path,
        )
    )
    refined_coordinate_dependencies = (
        build_subject_mask_core_coordinate_dependencies(
            kind="refined_dense_core",
            crop_run_path=f"crop_runs/{crop_run}",
            crop_manifest=crop_manifest,
            source_crop_arrays=source_crop_arrays,
            source_run_path=refined_source_path,
            source_validation_receipt=refined_receipt,
            n_rois=refined_dimensions.n_rois,
            raw_core_manifest=raw_manifest,
            allow_signed_hybrid_crop_rebase=allow_signed_hybrid_crop_rebase,
        )
        if crop_manifest is not None
        else None
    )
    refined_store = output / "refined.zarr"
    refined_publication = publish_selector_ineligible_subject_mask_core_snapshot(
        refined_arrays,
        source_crop_arrays=source_crop_arrays,
        source_manifest=refined_source_manifest,
        n_frames=n_frames,
        components=refined_components,
        destination=refined_store,
        run_id=refined_run,
        kind="refined_dense_core",
        source_run_path=refined_source_path,
        source_attributes=refined_source_attrs,
        validation_mode=resolved_core_validation_mode,
        source_validation_receipt=refined_receipt,
        coordinate_dependencies=refined_coordinate_dependencies,
        created_by="publish_recording_subject_mask_bundle",
        physical_unit_workers=core_physical_unit_workers,
        final_layout_unit_packages=tuple(refined_final_layout_unit_packages or ()),
        require_complete_final_layout_units=require_complete_final_layout_units,
    )
    precomputed_contour_arrays = None
    sampled_contour_assembly = None
    if contour_receipt_paths:
        producer_evidence = refined_receipt["payload"].get("producer_evidence")
        if not isinstance(producer_evidence, Mapping):
            raise ValueError(
                "Refined source receipt lacks worker evidence for sampled contours."
            )
        precomputed_contour_arrays, sampled_contour_assembly = (
            _sampled_contour_worker_inputs(
                refined_drafts,
                contour_receipt_paths,
                source_producer_evidence=producer_evidence,
                dimensions=refined_dimensions,
                components=refined_components,
                producer_commit=str(sampled_contour_producer_commit),
            )
        )
    cache_store = output / "cache.zarr"
    refined_root = open_zarr_root(refined_store, mode="r")
    refined_published_run = refined_root[f"refined_subject_masks_runs/{refined_run}"]
    refined_docs = refined_publication.manifest["payload"]["logical_content"][
        "document"
    ]["arrays"]
    quality_source_paths = (
        "masks_roi",
        "instance_key",
        "source_crop_row_ids",
        "source_acquisition_frame_index",
        "frame_row_offsets",
        "available_channels",
    )
    quality_identity = {path: dict(refined_docs[path]) for path in quality_source_paths}
    if (
        refined_docs["masks_roi"].get("digest_algorithm")
        == SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
    ):
        quality_source: (
            SubjectMaskQualitySourceReference
            | SubjectMaskQualityComposableSourceExpectation
        ) = SubjectMaskQualityComposableSourceExpectation(
            run_name=refined_run,
            manifest_digest=canonical_json_sha256(refined_publication.manifest),
            component_registry_digest=canonical_json_sha256(
                refined_components.as_manifest()
            ),
            source_array_logical_identities=quality_identity,
        )
    else:
        quality_source = SubjectMaskQualitySourceReference(
            run_name=refined_run,
            manifest_digest=canonical_json_sha256(refined_publication.manifest),
            dense_array_values_sha256=str(refined_docs["masks_roi"]["sha256"]),
            component_registry_digest=canonical_json_sha256(
                refined_components.as_manifest()
            ),
            source_array_values_sha256={
                path: str(refined_docs[path]["sha256"]) for path in quality_source_paths
            },
        )
    quality_store = output / "quality.zarr"
    precomputed_quality_arrays = None
    quality_partition_assembly = None
    if quality_roots:
        producer_evidence = refined_receipt["payload"].get("producer_evidence")
        if not isinstance(producer_evidence, Mapping):
            raise ValueError(
                "Refined source receipt lacks worker evidence for quality partitions."
            )
        raw_producer_evidence = (
            raw_receipt["payload"].get("producer_evidence")
            if quality_raw_bound
            else None
        )
        if quality_raw_bound and not isinstance(raw_producer_evidence, Mapping):
            raise ValueError(
                "Raw source receipt lacks worker evidence for raw-bound quality."
            )
        precomputed_quality_arrays, quality_partition_assembly = (
            _quality_partition_inputs(
                refined_drafts,
                quality_roots,
                source_producer_evidence=producer_evidence,
                n_rois=refined_dimensions.n_rois,
                producer_commit=str(quality_partition_producer_commit),
                **(
                    {"raw_source_producer_evidence": raw_producer_evidence}
                    if quality_raw_bound
                    else {}
                ),
            )
        )
    quality_recipe_kwargs: dict[str, Any] = {}
    if selected_quality_recipe is not None:
        quality_recipe_kwargs["policy"] = selected_quality_recipe.default_policy()
    if quality_raw_bound:
        # The raw member the bundle will bind: the local snapshot, or in
        # reference mode the archive member itself (read-only, direct
        # metadata; a complete immutable member), through the same
        # raw-source arrays and manifest the recipe's raw binding checks.
        raw_published_run = (
            open_zarr_root(raw_store, mode="r")[f"subject_mask_runs/{raw_run}"]
            if raw_store is not None
            else open_zarr_root(target, mode="r")[f"subject_mask_runs/{raw_run}"]
        )
        quality_recipe_kwargs.update(
            {
                "raw_source_arrays": {
                    path: raw_published_run[path]
                    for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
                },
                "raw_source_manifest": raw_manifest,
            }
        )
    quality_publication = publish_selector_ineligible_subject_mask_quality_snapshot(
        {
            path: refined_published_run[path]
            for path in (
                "masks_roi",
                "instance_key",
                "source_crop_row_ids",
                "source_acquisition_frame_index",
                "frame_row_offsets",
                "available_channels",
            )
        },
        n_frames=n_frames,
        components=refined_components,
        source=quality_source,
        source_manifest=refined_publication.manifest,
        destination=quality_store,
        run_id=quality_run,
        shadow_root=output,
        scratch_root=quality_scratch_root,
        compute_workers=quality_compute_workers,
        precomputed_arrays=precomputed_quality_arrays,
        worker_assembly=quality_partition_assembly,
        created_by="publish_recording_subject_mask_bundle",
        **quality_recipe_kwargs,
    )
    cache_publication = None
    if cache_run is not None:
        cache_publication = publish_selector_ineligible_subject_mask_sampled_contours(
            refined_snapshot_root=refined_store,
            refined_run_id=refined_run,
            destination=cache_store,
            cache_run_id=cache_run,
            source_compute_block_bytes=cache_source_compute_block_bytes,
            compute_workers=cache_compute_workers,
            precomputed_arrays=precomputed_contour_arrays,
            worker_assembly=sampled_contour_assembly,
            verified_dense_array_values_sha256=(
                quality_publication.source.dense_array_values_sha256
                if isinstance(
                    quality_publication.source, SubjectMaskQualitySourceReference
                )
                else None
            ),
            created_by="publish_recording_subject_mask_bundle",
        )
    recording_identity = str(
        open_zarr_root(target, mode="r").attrs.get("recording_id") or ""
    )
    if reference is not None and reference["recording_identity"] != recording_identity:
        raise RuntimeError(
            "The archive recording identity changed during reference-mode "
            "publication."
        )
    bundle = publish_subject_mask_bundle_candidate(
        analysis_zarr=target,
        recording_identity=recording_identity,
        raw_snapshot_root=raw_store,
        raw_run_id=str(raw_run),
        refined_snapshot_root=refined_store,
        refined_run_id=refined_run,
        quality_snapshot_root=quality_store,
        quality_run_id=quality_run,
        bundle_id=bundle_id,
        cache_snapshot_root=(cache_store if cache_publication is not None else None),
        cache_run_id=(
            cache_publication.run_id if cache_publication is not None else None
        ),
        copy_backend=copy_backend,
        # Passed only in reference mode so the default call is unchanged.
        **(
            {
                "referenced_members": {"raw": reference["manifest_payload_digest"]},
                "referenced_member_content_verification": (
                    referenced_raw_content_verification
                ),
            }
            if reference is not None
            else {}
        ),
    )
    authority = (
        activate_subject_mask_bundle(analysis_zarr=target, bundle_id=bundle_id)
        if activate
        else None
    )
    result: dict[str, object] = {
        "status": "complete",
        "recording_identity": recording_identity,
        "n_frames": n_frames,
        "n_rois": raw_dimensions.n_rois,
        "raw_manifest_digest": raw_manifest["payload_digest"],
        "refined_manifest_digest": refined_publication.manifest["payload_digest"],
        "quality_manifest_digest": quality_publication.manifest["payload_digest"],
        "cache_manifest_digest": (
            cache_publication.manifest["payload_digest"]
            if cache_publication is not None
            else None
        ),
        "publication_execution": {
            "core_physical_unit_workers_requested": int(core_physical_unit_workers),
            "quality_compute_workers_requested": int(quality_compute_workers),
            "quality_compute_workers_effective": int(
                quality_publication.write_receipt["source_compute_workers_effective"]
            ),
            "core_validation_mode": resolved_core_validation_mode.value,
            "bundle_copy_backend": str(copy_backend),
            "coordinate_worker_binding_mode": (
                "signed_hybrid_provider_to_crop_v2_exact_rebase_v1"
                if allow_signed_hybrid_crop_rebase
                else "direct_crop_v2_manifest_v1"
            ),
            "parallel_write_policy": (
                "single_writer_v1_future_workers_require_disjoint_whole_shards"
                if int(core_physical_unit_workers) == 1
                else "bounded_threaded_disjoint_whole_physical_row_bands_v1"
            ),
            "raw_same_layout_stored_unit_copies": (
                dict(raw_publication.same_layout_stored_unit_copies or {})
                if reference is None
                else None
            ),
            "refined_same_layout_stored_unit_copies": dict(
                refined_publication.same_layout_stored_unit_copies or {}
            ),
            "raw_phase_seconds": (
                dict(raw_publication.phase_seconds) if reference is None else None
            ),
            "refined_phase_seconds": dict(refined_publication.phase_seconds),
            "quality_phase_seconds": dict(quality_publication.phase_seconds),
            "quality_source_mode": (
                "receipt_bound_worker_partitions"
                if quality_partition_assembly is not None
                else "recording_finalizer_dense_compute"
            ),
            "sampled_contour_source_mode": (
                "receipt_bound_worker_arrays"
                if sampled_contour_assembly is not None
                else (
                    "dense_authority_recompute"
                    if cache_publication is not None
                    else "not_published"
                )
            ),
            "sampled_contour_phase_seconds": (
                dict(cache_publication.phase_seconds)
                if cache_publication is not None
                else {}
            ),
            "raw_final_layout_unit_adoption": (
                dict(
                    open_zarr_root(raw_store, mode="r")[
                        f"subject_mask_runs/{raw_run}"
                    ].attrs["final_layout_unit_adoption"]
                )
                if raw_store is not None
                else None
            ),
            "refined_final_layout_unit_adoption": dict(
                open_zarr_root(refined_store, mode="r")[
                    f"refined_subject_masks_runs/{refined_run}"
                ].attrs["final_layout_unit_adoption"]
            ),
        },
        "bundle": bundle,
        "authority": authority,
    }
    if reference is not None:
        # Present only in reference mode: the raw member was referenced, not
        # materialized or imported, and which complete bundles vouched for it.
        result["raw_member_acquisition"] = "referenced"
        result["raw_reference"] = {
            "policy": reference["policy"],
            "raw_run_id": reference["raw_run_id"],
            "raw_run_path": reference["raw_run_path"],
            "manifest_payload_digest": reference["manifest_payload_digest"],
            "logical_content_digest": reference["logical_content_digest"],
            "source_run_path": reference["source_run_path"],
            "owner_bundle_ids": list(reference["owner_bundle_ids"]),
            "raw_worker_count": reference["raw_worker_count"],
            "physical_verification": dict(reference["physical_verification"]),
            "content_verification": referenced_raw_content_verification,
            "manifest_digest_pinned_by_caller": (
                reference_raw_manifest_payload_digest is not None
            ),
            "preflight_seconds": reference["elapsed_seconds"],
            "local_raw_materialized": False,
            "raw_imported": False,
        }
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-zarr", required=True, type=Path)
    parser.add_argument("--draft-zarr", required=True, type=Path)
    parser.add_argument("--crop-run", required=True)
    parser.add_argument(
        "--raw-draft-parent",
        choices=("subject_mask_runs", "subject_mask_shard_runs"),
        default="subject_mask_runs",
    )
    parser.add_argument("--raw-draft-run", action="append", required=True)
    parser.add_argument("--refined-draft-run", action="append", required=True)
    parser.add_argument(
        "--raw-run",
        help=(
            "Raw member run id to materialize and import. Required unless "
            "--reference-raw-member is given (then omit it or repeat that id)."
        ),
    )
    parser.add_argument("--refined-run", required=True)
    parser.add_argument("--quality-run", required=True)
    parser.add_argument(
        "--cache-run",
        help=(
            "Immutable sampled-contour cache run for the current four-member "
            "bundle-v3 profile. Omit only for legacy three-member compatibility."
        ),
    )
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--local-output-root", required=True, type=Path)
    parser.add_argument("--quality-scratch-root", required=True, type=Path)
    parser.add_argument(
        "--quality-compute-workers",
        type=int,
        default=1,
        help=(
            "Bounded row-local QC compute threads. Source reads, hashes, and "
            "scratch/output writes remain ordered and single-owner (default: 1)."
        ),
    )
    parser.add_argument(
        "--quality-partition-root",
        action="append",
        default=[],
        type=Path,
        help=(
            "Sealed observation-local quality partition; repeat once per "
            "refined worker. Publication validates and concatenates these arrays."
        ),
    )
    parser.add_argument(
        "--require-worker-quality",
        action="store_true",
        help=(
            "Fail rather than recompute subject-mask quality from the complete "
            "recording-level dense authority."
        ),
    )
    parser.add_argument(
        "--quality-partition-producer-commit",
        help="Exact Palette commit recorded by every quality partition receipt.",
    )
    parser.add_argument(
        "--quality-recipe",
        choices=subject_mask_quality_recipe_names(),
        default=None,
        help=(
            "Opt-in subject-mask quality recipe. Omit for the default recipe "
            f"({subject_mask_quality_recipe_names()[0]}); a recipe that reads "
            "the raw member also binds it (quality manifest v4, bundle v5)."
        ),
    )
    parser.add_argument(
        "--expected-work-units-manifest",
        type=Path,
        help=(
            "Strict JSON document containing the authoritative recording work-unit "
            "table, including zero-row windows. Required for crop-v2 publication."
        ),
    )
    parser.add_argument(
        "--cache-source-compute-block-bytes",
        type=int,
        default=DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
    )
    parser.add_argument(
        "--cache-compute-workers",
        type=int,
        default=1,
        help=(
            "Parallel dense-row contour extraction workers. Zarr publication "
            "remains single-owner (default: 1)."
        ),
    )
    parser.add_argument(
        "--core-physical-unit-workers",
        type=int,
        default=1,
        help=(
            "Bounded raw/refined physical row-band writer threads. Each thread "
            "owns complete, non-overlapping chunks or shards (default: 1)."
        ),
    )
    parser.add_argument(
        "--core-validation-mode",
        choices=tuple(mode.value for mode in SubjectMaskCoreValidationMode),
        default=SubjectMaskCoreValidationMode.PRODUCTION_STREAMING.value,
        help=(
            "Core logical-validation contract. Composable mode requires current "
            "receipt-bound final-layout packages (default: production streaming)."
        ),
    )
    parser.add_argument(
        "--raw-final-layout-unit-package",
        action="append",
        default=[],
        type=Path,
        help="Sealed raw payload final-layout package; repeat once per worker.",
    )
    parser.add_argument(
        "--refined-final-layout-unit-package",
        action="append",
        default=[],
        type=Path,
        help="Sealed refined payload final-layout package; repeat once per worker.",
    )
    parser.add_argument(
        "--require-complete-final-layout-units",
        action="store_true",
        help=(
            "Fail unless every worker-owned complete final-layout unit is sealed; "
            "cross-worker boundary units are still deterministically rebuilt."
        ),
    )
    parser.add_argument(
        "--sampled-contour-worker-receipt",
        action="append",
        default=[],
        type=Path,
        help=(
            "Sealed refinement-worker sampled-contour receipt; repeat once per "
            "nonempty worker."
        ),
    )
    parser.add_argument(
        "--require-worker-sampled-contours",
        action="store_true",
        help=(
            "Fail rather than recompute sampled contours from the recording-level "
            "dense authority."
        ),
    )
    parser.add_argument(
        "--sampled-contour-producer-commit",
        help="Exact Palette commit recorded by every sampled-contour worker receipt.",
    )
    parser.add_argument(
        "--allow-signed-hybrid-crop-rebase",
        action="store_true",
        help=(
            "Recovery-only: accept sealed workers bound to the exact signed hybrid "
            "provider named by a crop-v2 explicit-origin authority. Row identity, "
            "placement, and provider signatures remain fail-closed."
        ),
    )
    parser.add_argument(
        "--copy-backend",
        choices=("python", "rsync"),
        default="python",
        help="Atomic bundle-member transfer backend (default: python).",
    )
    parser.add_argument(
        "--reference-raw-member",
        metavar="RUN",
        help=(
            "Reference mode: bind the existing archive raw member "
            "subject_mask_runs/RUN (a member of a complete bundle of this "
            "recording) instead of materializing and importing raw; publishes "
            "bundle manifest v6. Every metadata check runs before local work."
        ),
    )
    parser.add_argument(
        "--reference-raw-manifest-digest",
        metavar="SHA256",
        help=(
            "Reference mode: refuse unless the referenced raw member's manifest "
            "payload digest is exactly this value."
        ),
    )
    parser.add_argument(
        "--referenced-raw-content-verification",
        choices=SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS,
        default=SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED,
        help=(
            "Reference mode: decode and rehash every array of the referenced "
            "raw member before import (default), or compare its bounded "
            "samples only; the bundle manifest records which."
        ),
    )
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cap_subject_mask_driver_opencv_threads()
    expected_work_units = None
    if args.expected_work_units_manifest is not None:
        document = json.loads(
            args.expected_work_units_manifest.expanduser().read_text(encoding="utf-8")
        )
        if not isinstance(document, Mapping) or set(document) != {
            "schema_id",
            "schema_version",
            "units",
            "units_digest",
        }:
            raise ValueError("Expected-work-unit manifest fields are not exact.")
        units = document.get("units")
        if (
            document.get("schema_id") != "palette.subject_mask.expected_work_units"
            or document.get("schema_version") != 1
            or not isinstance(units, list)
            or document.get("units_digest") != canonical_json_sha256(units)
        ):
            raise ValueError("Expected-work-unit manifest is unsupported or stale.")
        expected_work_units = units
    result = publish_recording_subject_mask_bundle(
        analysis_zarr=args.analysis_zarr,
        draft_zarr=args.draft_zarr,
        crop_run=args.crop_run,
        raw_draft_parent=args.raw_draft_parent,
        raw_draft_run=args.raw_draft_run[0],
        raw_draft_runs=args.raw_draft_run,
        refined_draft_run=args.refined_draft_run[0],
        refined_draft_runs=args.refined_draft_run,
        raw_run=args.raw_run,
        refined_run=args.refined_run,
        quality_run=args.quality_run,
        cache_run=args.cache_run,
        bundle_id=args.bundle_id,
        local_output_root=args.local_output_root,
        quality_scratch_root=args.quality_scratch_root,
        quality_compute_workers=args.quality_compute_workers,
        quality_partition_roots=args.quality_partition_root,
        require_worker_quality=bool(args.require_worker_quality),
        quality_partition_producer_commit=args.quality_partition_producer_commit,
        cache_source_compute_block_bytes=args.cache_source_compute_block_bytes,
        cache_compute_workers=args.cache_compute_workers,
        core_physical_unit_workers=args.core_physical_unit_workers,
        core_validation_mode=args.core_validation_mode,
        raw_final_layout_unit_packages=args.raw_final_layout_unit_package,
        refined_final_layout_unit_packages=args.refined_final_layout_unit_package,
        require_complete_final_layout_units=bool(
            args.require_complete_final_layout_units
        ),
        sampled_contour_worker_receipts=args.sampled_contour_worker_receipt,
        require_worker_sampled_contours=bool(args.require_worker_sampled_contours),
        sampled_contour_producer_commit=args.sampled_contour_producer_commit,
        allow_signed_hybrid_crop_rebase=bool(args.allow_signed_hybrid_crop_rebase),
        activate=bool(args.activate),
        expected_work_units=expected_work_units,
        copy_backend=args.copy_backend,
        # Passed only when selected so the default call is unchanged.
        **(
            {"quality_recipe": args.quality_recipe}
            if args.quality_recipe is not None
            else {}
        ),
        **(
            {
                "reference_raw_member": args.reference_raw_member,
                "reference_raw_manifest_payload_digest": (
                    args.reference_raw_manifest_digest
                ),
                "referenced_raw_content_verification": (
                    args.referenced_raw_content_verification
                ),
            }
            if args.reference_raw_member is not None
            or args.reference_raw_manifest_digest is not None
            else {}
        ),
    )
    print(json.dumps(result, indent=None if args.json else 2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "REFERENCED_RAW_PREFLIGHT_POLICY",
    "main",
    "preflight_referenced_raw_member",
    "publish_recording_subject_mask_bundle",
]
