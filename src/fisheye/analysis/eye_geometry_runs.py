"""Producer of ``analysis/eye_geometry_runs/<run>`` (darkness-weighted eye ellipses).

For every row of a recording's refined subject-mask run this measures the
``eye_left`` and ``eye_right`` ellipses with a registered recipe from
:mod:`fisheye.shared.mask_geometry` (recipe C), from the refined binary eye
masks and the crop pixels those masks were predicted from.  The persisted
layout, records and validator belong to
:mod:`fisheye.shared.eye_geometry_run_contract`; this module only computes and
writes through that contract's writer sequence.  Runs are selector-ineligible
candidates; nothing here touches ``latest``/``latest_complete``/
``authoritative_run``.  A failed row is NaN with its stored reason; there is no
fallback to another estimator.

Execution model
---------------
* The driver resolves the refined run (by name, or through a named subject-mask
  bundle) read-only, creates the run, and walks rows in write blocks of
  ``eye_geometry_write_row_block(N)`` rows: one whole shard of every array.
* Each write block is split into compute blocks of at most ``compute_rows``
  rows.  The driver reads each compute block's pixels from the pixel provider
  in ascending row order (and hashes them), then measures it in-process
  (``workers == 1``) or in a spawned worker process.  A worker reads only that
  block's two eye-mask channels from the read-only source archive and returns
  small per-row results; workers never write.
* The driver assembles one write block's results in memory (about 200 bytes per
  row) and writes every array of that block in one whole-shard write.  Memory
  is bounded by ``(in-flight blocks) x compute_rows x H x W`` plus one write
  block of results, independent of the total row count, except for the
  ``[N, 2]`` float64 offsets and the three ``[N]`` row-identity arrays the
  contract's writer and coordinate binding take whole (24-40 bytes per row).
* Rows are pure functions of their inputs, so arrays are byte-identical for
  any ``compute_rows`` and worker count.

Standalone output
-----------------
With ``output_zarr_path`` distinct from the source archive, masks are read from
the recording archive opened read-only and the run is written to a separate
store at the same relative path ``analysis/eye_geometry_runs/<run>``.  The
contract's sealer and validator take ``source_root=`` (the recording archive)
for the refined run, mask runs, crop runs and receipts, so a standalone run
validates with ``validate_eye_geometry_run(output_root, name,
source_root=recording_root)``; see :func:`validate_standalone_eye_geometry_run`.

Pixels
------
By default pixels come from the verified CPU reader
(:func:`fisheye.shared.eye_geometry_pixel_source.eye_geometry_pixel_reader_provider_factory`),
optionally from explicit flat ROI cache manifests.  Policy for this version:
if any row's pixels cannot be served (``row_availability`` from metadata), the
run is refused at plan time and nothing is written.  The producer's
``available=False`` path (``pixels_unavailable`` rows) stays for in-memory
providers.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence
import uuid

import cv2
import numpy as np

from ..shared.eye_geometry_pixel_provider import (
    EyeGeometryPixelBindingInputs,
    EyeGeometryPixelProvider,
    EyeGeometryPixelSourceContext,
    require_comparison_row_ranges,
    require_pixel_block,
)
from ..shared.eye_geometry_pixel_source import (
    DEFAULT_MAX_BLOCK_ROWS,
    PIXELS_UNAVAILABLE_POLICY,
    eye_geometry_pixel_reader_provider_factory,
    open_eye_geometry_pixel_reader,
    require_all_rows_servable,
)
from ..shared.eye_geometry_run_contract import (
    EYE_GEOMETRY_ARRAY_SPECS,
    EYE_GEOMETRY_COMPONENT_ORDER,
    EYE_GEOMETRY_RUNS_PARENT,
    build_coordinates_binding,
    build_eye_geometry_execution_record,
    build_eye_geometry_scientific_identity,
    build_pixel_source_binding,
    build_refined_source_binding,
    build_row_identity_binding,
    create_eye_geometry_run_group,
    encode_eye_geometry_reasons,
    eye_geometry_run_path,
    eye_geometry_write_row_block,
    is_valid_eye_geometry_run_name,
    seal_eye_geometry_run,
    validate_eye_geometry_run,
    write_eye_geometry_row_identity,
)
from ..shared.mask_geometry import (
    DarknessWeightedEyeGeometryRecipe,
    measure_mask_ellipse_darkness_weighted,
    registered_eye_geometry_recipe,
)
from ..shared.mask_store import MaskStore, open_mask_store
from ..shared.refined_subject_mask_coordinate_publication import (
    load_persisted_refined_subject_mask_coordinate_surfaces,
)
from ..shared.run_provenance import build_writer_run_provenance, fisheye_version, git_identity
from ..shared.subject_shape_coordinate_publication import (
    project_subject_shape_ellipses,
    require_translation_only_refined_placement,
)
from ..shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    validate_subject_mask_core_run_manifest,
)
from ..shared.zarr.subject_shape_bundle_source import load_subject_shape_bundle_source
from ..shared.zarr_io import open_zarr_root
from ..shared.zarr_run_completion import mark_run_failed

__all__ = [
    "DEFAULT_COMPUTE_ROWS",
    "EyeGeometryProducerError",
    "ResolvedEyeGeometrySource",
    "main",
    "measure_eye_geometry_block",
    "plan_eye_geometry_run",
    "apply_eye_geometry_run",
    "default_pixel_reader_options",
    "resolve_eye_geometry_producer_source",
    "validate_standalone_eye_geometry_run",
    "write_eye_geometry_run",
]

DEFAULT_COMPUTE_ROWS = 1024
REFINED_RUNS_PARENT = "refined_subject_masks_runs"
# Per row: instance_key + two int64 lineage arrays, then per eye params (20),
# success (1), reasons (64), two float32 and two int32 QC values (16).
_ROW_IDENTITY_BYTES = 8 + 8 + 8
_COMPONENT_BYTES_PER_ROW = 20 + 1 + 64 + 4 + 4 + 4 + 4
_COMPONENT_ARRAY_NAMES = (
    "ellipse_params",
    "ellipse_success",
    "failure_reason_bytes",
    "reference_level",
    "weight_sum",
    "positive_weight_pixel_count",
    "reference_pixel_count",
)


class EyeGeometryProducerError(ValueError):
    """The producer refused its inputs or aborted before sealing."""


# ---------------------------------------------------------------------------
# Source resolution (read-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedEyeGeometrySource:
    """Everything the producer reads, resolved once from the source archive.

    ``source_root`` must be opened read-only.  ``source_camera_offsets_xy`` are
    the exact float64 ``[N, 2]`` translation offsets from the refined run's
    coordinate authority (``require_translation_only_refined_placement`` or the
    bundle source's ``translation_offsets()``).
    """

    source_root: Any
    source_zarr_path: Path | None
    refined_run_name: str
    subject_mask_bundle_id: str | None
    row_count: int
    roi_shape_hw: tuple[int, int]
    mask_encoding: str
    eye_channel_indices: tuple[int, int]
    source_camera_offsets_xy: np.ndarray
    refined_binding: Mapping[str, Any]

    @property
    def refined_run_path(self) -> str:
        return f"{REFINED_RUNS_PARENT}/{self.refined_run_name}"


def _open_eye_mask_store(refined_group: Any, refined_run_path: str) -> MaskStore:
    # Dense masks_roi is the refined edit/measurement authority (AGENTS.md).
    return open_mask_store(refined_group, source_path=refined_run_path, prefer="dense")


def _eye_channel_indices(mask_store: MaskStore) -> tuple[int, int]:
    try:
        return tuple(mask_store.component_index(name) for name in EYE_GEOMETRY_COMPONENT_ORDER)  # type: ignore[return-value]
    except Exception as exc:
        raise EyeGeometryProducerError(
            f"Refined run {mask_store.source_path!r} lacks an eye component: {exc}"
        ) from exc


def _require_core_manifest(refined_group: Any, refined_run_path: str) -> None:
    manifest = dict(refined_group.attrs).get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise EyeGeometryProducerError(
            f"{refined_run_path} has no core run_manifest; the eye-geometry contract refuses it."
        )
    errors = validate_subject_mask_core_run_manifest(manifest)
    if errors:
        raise EyeGeometryProducerError(
            f"{refined_run_path} core run_manifest is invalid: {'; '.join(errors)}"
        )


def resolve_eye_geometry_producer_source(
    source_root: Any,
    *,
    source_zarr_path: str | Path | None,
    refined_run: str | None = None,
    subject_mask_bundle_id: str | None = None,
    allow_inactive_subject_mask_bundle: bool = False,
    assignment_keypoint_rebinding_run_id: str | None = None,
) -> ResolvedEyeGeometrySource:
    """Resolve the refined run, its eye channels and offsets; read-only.

    Exactly one of ``refined_run`` (an explicit child name; no selector
    inference) or ``subject_mask_bundle_id`` selects the run.  The bundle path
    reuses ``load_subject_shape_bundle_source``; the named path reuses
    ``load_persisted_refined_subject_mask_coordinate_surfaces`` and
    ``require_translation_only_refined_placement``.  Both then require the
    refined run's core ``run_manifest`` to validate.
    """

    if (refined_run is None) == (subject_mask_bundle_id is None):
        raise EyeGeometryProducerError(
            "Name exactly one of refined_run or subject_mask_bundle_id."
        )
    if allow_inactive_subject_mask_bundle and subject_mask_bundle_id is None:
        raise EyeGeometryProducerError("allow_inactive_subject_mask_bundle needs a bundle id.")
    path = Path(source_zarr_path).expanduser().resolve() if source_zarr_path is not None else None
    if subject_mask_bundle_id is not None:
        if path is None:
            raise EyeGeometryProducerError("Bundle resolution needs a filesystem source archive.")
        bundle = load_subject_shape_bundle_source(
            path,
            bundle_id=str(subject_mask_bundle_id),
            allow_inactive=bool(allow_inactive_subject_mask_bundle),
            assignment_keypoint_rebinding_run_id=assignment_keypoint_rebinding_run_id,
        )
        refined_run_path = str(bundle.authority.refined_run_path)
        prefix = f"{REFINED_RUNS_PARENT}/"
        name = refined_run_path[len(prefix):]
        if not refined_run_path.startswith(prefix) or not name or "/" in name:
            raise EyeGeometryProducerError(f"Bundle refined member path {refined_run_path!r} is invalid.")
        offsets = np.asarray(bundle.translation_offsets(), dtype=np.float64)
        bundle_id: str | None = str(bundle.bundle_id)
    else:
        name = str(refined_run)
        if not name or "/" in name or name.strip().lower() == "latest":
            raise EyeGeometryProducerError("refined_run must be one explicit child name.")
        refined_run_path = f"{REFINED_RUNS_PARENT}/{name}"
        surfaces = load_persisted_refined_subject_mask_coordinate_surfaces(source_root, refined_run_path)
        offsets, _edge = require_translation_only_refined_placement(surfaces)
        bundle_id = None
    refined_group = source_root.get(refined_run_path)
    if refined_group is None or not hasattr(refined_group, "group_keys"):
        raise EyeGeometryProducerError(f"{refined_run_path} does not exist.")
    _require_core_manifest(refined_group, refined_run_path)
    mask_store = _open_eye_mask_store(refined_group, refined_run_path)
    row_count = int(mask_store.n_rows)
    if row_count < 1:
        raise EyeGeometryProducerError(f"{refined_run_path} has no rows.")
    offsets = np.ascontiguousarray(offsets, dtype=np.float64)
    if offsets.shape != (row_count, 2) or not np.isfinite(offsets).all():
        raise EyeGeometryProducerError(
            f"Translation offsets {offsets.shape} do not align with {row_count} refined rows."
        )
    try:
        refined_binding = build_refined_source_binding(source_root, name, bundle_id=bundle_id)
    except ValueError as exc:
        raise EyeGeometryProducerError(f"Refined run cannot be bound: {exc}") from exc
    return ResolvedEyeGeometrySource(
        source_root=source_root,
        source_zarr_path=path,
        refined_run_name=name,
        subject_mask_bundle_id=bundle_id,
        row_count=row_count,
        roi_shape_hw=tuple(int(v) for v in mask_store.shape_hw),  # type: ignore[arg-type]
        mask_encoding=str(mask_store.encoding),
        eye_channel_indices=_eye_channel_indices(mask_store),
        source_camera_offsets_xy=offsets,
        refined_binding=refined_binding,
    )


# ---------------------------------------------------------------------------
# Standalone validation
# ---------------------------------------------------------------------------


def validate_standalone_eye_geometry_run(
    source_zarr_path: str | Path, output_zarr_path: str | Path, run_name: str
) -> tuple[Any, ...]:
    """Validate a standalone run against its read-only source archive."""

    source_root = open_zarr_root(source_zarr_path, mode="r")
    output_root = open_zarr_root(output_zarr_path, mode="r")
    return validate_eye_geometry_run(output_root, run_name, source_root=source_root)


# ---------------------------------------------------------------------------
# Measurement (pure; runs in the driver or a worker process)
# ---------------------------------------------------------------------------


def measure_eye_geometry_block(
    pixels: np.ndarray,
    in_frame: np.ndarray,
    available: np.ndarray,
    eye_masks: Sequence[np.ndarray],
    recipe: DarknessWeightedEyeGeometryRecipe,
) -> dict[str, dict[str, np.ndarray]]:
    """Measure both eyes for one block; ROI-local results per component.

    ``eye_masks`` holds the ``[n, H, W]`` binary masks in
    ``EYE_GEOMETRY_COMPONENT_ORDER``; each eye's other-eye mask is the other
    entry.  Calls ``measure_mask_ellipse_darkness_weighted`` once per row and
    eye; ``available[row] == False`` passes ``image=None``.
    """

    rows = int(pixels.shape[0])
    out: dict[str, dict[str, np.ndarray]] = {}
    for index, component in enumerate(EYE_GEOMETRY_COMPONENT_ORDER):
        mine = eye_masks[index]
        other = eye_masks[1 - index]
        params = np.full((rows, 5), np.nan, dtype=np.float32)
        success = np.zeros(rows, dtype=bool)
        reasons: list[str | None] = [None] * rows
        reference_level = np.full(rows, np.nan, dtype=np.float32)
        weight_sum = np.full(rows, np.nan, dtype=np.float32)
        positive = np.full(rows, -1, dtype=np.int32)
        reference_count = np.full(rows, -1, dtype=np.int32)
        for row in range(rows):
            result = measure_mask_ellipse_darkness_weighted(
                pixels[row] if bool(available[row]) else None,
                mine[row],
                other[row],
                in_frame[row],
                recipe,
            )
            success[row] = bool(result.success)
            if result.success:
                # Recipe C returns angles in [0, 180) (float32 wrap in the kernel).
                if not np.float32(0.0) <= result.ellipse[4] < np.float32(180.0):
                    raise EyeGeometryProducerError(
                        f"Recipe returned major-axis angle {result.ellipse[4]!r} outside [0, 180)."
                    )
                params[row] = result.ellipse
            else:
                reasons[row] = str(result.failure_reason)
            reference_level[row] = result.reference_level
            weight_sum[row] = result.weight_sum
            positive[row] = int(result.positive_weight_pixel_count)
            reference_count[row] = int(result.reference_pixel_count)
        out[component] = {
            "ellipse_params": params,
            "ellipse_success": success,
            "failure_reason_bytes": encode_eye_geometry_reasons(reasons),
            "reference_level": reference_level,
            "weight_sum": weight_sum,
            "positive_weight_pixel_count": positive,
            "reference_pixel_count": reference_count,
        }
    return out


def _read_eye_masks(
    mask_store: MaskStore, channels: tuple[int, int], start: int, stop: int
) -> list[np.ndarray]:
    rows = np.arange(int(start), int(stop), dtype=np.int64)
    return [
        np.asarray(mask_store.read_dense(rows=rows, channels=[int(channel)])[:, 0], dtype=np.uint8)
        for channel in channels
    ]


# Process-local worker context (set once by the pool initializer).
_WORKER: dict[str, Any] = {}


def _init_worker(
    source_zarr_path: str,
    refined_run_path: str,
    channels: tuple[int, int],
    expected_shape: tuple[int, int, int],
    mask_encoding: str,
    recipe_id: str,
    native_threads: int,
) -> None:
    cv2.setNumThreads(max(1, int(native_threads)))
    root = open_zarr_root(source_zarr_path, mode="r")
    store = _open_eye_mask_store(root[refined_run_path], refined_run_path)
    if (int(store.n_rows), *store.shape_hw) != tuple(expected_shape) or store.encoding != mask_encoding:
        raise EyeGeometryProducerError("Worker opened a different refined mask store than the driver.")
    _WORKER.clear()
    _WORKER.update(
        {"store": store, "channels": tuple(channels), "recipe": registered_eye_geometry_recipe(recipe_id)}
    )


def _measure_in_worker(
    start: int, stop: int, pixels: np.ndarray, in_frame: np.ndarray, available: np.ndarray
) -> tuple[int, int, dict[str, dict[str, np.ndarray]]]:
    masks = _read_eye_masks(_WORKER["store"], _WORKER["channels"], start, stop)
    return start, stop, measure_eye_geometry_block(pixels, in_frame, available, masks, _WORKER["recipe"])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


class _RangeHasher:
    """SHA-256 of received pixel rows over the provider's comparison ranges."""

    def __init__(self, ranges: Sequence[tuple[int, int]]) -> None:
        self._ranges = tuple(ranges)
        self._index = 0
        self._hasher = hashlib.sha256()
        self.digests: list[str] = []

    def update(self, start: int, pixels: np.ndarray) -> None:
        position = int(start)
        stop = position + int(pixels.shape[0])
        while position < stop:
            range_stop = self._ranges[self._index][1]
            take = min(stop, range_stop)
            self._hasher.update(np.ascontiguousarray(pixels[position - start : take - start]).data)
            position = take
            if position == range_stop:
                self.digests.append(self._hasher.hexdigest())
                self._hasher = hashlib.sha256()
                self._index += 1


class _WriteBlock:
    """Per-row results of one whole-shard write block, assembled in row order."""

    def __init__(self, start: int, stop: int) -> None:
        self.start = int(start)
        self.stop = int(stop)
        self.pending = 0
        self.submitted_all = False
        rows = self.stop - self.start
        self.values: dict[str, dict[str, np.ndarray]] = {}
        for component in EYE_GEOMETRY_COMPONENT_ORDER:
            self.values[component] = {}
        specs = {spec.relative_path: spec for spec in EYE_GEOMETRY_ARRAY_SPECS}
        for component in EYE_GEOMETRY_COMPONENT_ORDER:
            for name in _COMPONENT_ARRAY_NAMES:
                spec = specs[f"components/{component}/{name}"]
                self.values[component][name] = np.full(
                    (rows, *spec.trailing_shape), spec.fill_value, dtype=spec.dtype
                )

    def fill(self, start: int, stop: int, result: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        lo, hi = int(start) - self.start, int(stop) - self.start
        for component, arrays in result.items():
            for name, values in arrays.items():
                self.values[component][name][lo:hi] = values


def _write_block(run: Any, block: _WriteBlock, offsets: np.ndarray) -> None:
    """Translate centres and write every array of one write block (whole shard)."""

    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        values = dict(block.values[component])
        values["ellipse_params"] = project_subject_shape_ellipses(
            values["ellipse_params"], offsets[block.start : block.stop], values["ellipse_success"]
        )
        for name in _COMPONENT_ARRAY_NAMES:
            run[f"components/{component}/{name}"][block.start : block.stop] = values[name]


def _require_provider(provider: Any) -> EyeGeometryPixelProvider:
    if not isinstance(provider, EyeGeometryPixelProvider):
        raise EyeGeometryProducerError(
            "pixel_provider must implement comparison_row_ranges, read_rows and pixel_binding_inputs."
        )
    return provider


def _check_consumed_digests(
    inputs: EyeGeometryPixelBindingInputs,
    ranges: Sequence[tuple[int, int]],
    received: Sequence[str],
) -> None:
    if not isinstance(inputs, EyeGeometryPixelBindingInputs):
        raise EyeGeometryProducerError("pixel_binding_inputs must return EyeGeometryPixelBindingInputs.")
    observed = [(int(item["row_start"]), int(item["row_stop"])) for item in inputs.comparisons]
    if observed != list(ranges):
        raise EyeGeometryProducerError(
            f"Provider comparisons {observed} differ from its declared ranges {list(ranges)}."
        )
    for item, digest in zip(inputs.comparisons, received):
        if item["consumed_pixels_sha256"] != digest:
            raise EyeGeometryProducerError(
                "Provider's consumed_pixels_sha256 for rows "
                f"[{item['row_start']}, {item['row_stop']}) differs from the pixels it returned."
            )


def _producing_code_identity() -> tuple[str, bool]:
    identity = git_identity()
    sha = identity.get("git_sha")
    dirty = identity.get("git_dirty")
    if not isinstance(sha, str) or len(sha) != 40 or type(dirty) is not bool:
        raise EyeGeometryProducerError(
            "The producing commit and its dirty state must be known to seal an eye-geometry run."
        )
    return sha, dirty


def _require_new_run(output_root: Any, run_name: str) -> None:
    if not is_valid_eye_geometry_run_name(run_name):
        raise EyeGeometryProducerError(f"Eye-geometry run name {run_name!r} is not canonical.")
    existing = None
    try:
        existing = output_root.get(eye_geometry_run_path(run_name))
    except Exception:
        existing = None
    if existing is not None:
        raise EyeGeometryProducerError(f"{eye_geometry_run_path(run_name)} already exists.")


def write_eye_geometry_run(
    source: ResolvedEyeGeometrySource,
    *,
    output_root: Any,
    pixel_provider: Any,
    recipe_id: str,
    run_name: str,
    workers: int = 1,
    compute_rows: int = DEFAULT_COMPUTE_ROWS,
    native_threads: int = 1,
    command: str | None = None,
    output_zarr_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute, write and seal one eye-geometry run; returns a summary.

    ``output_root`` is the writable source archive (in-archive) or a separate
    store (standalone).  ``workers > 1`` needs a filesystem source archive.
    On any failure after the run group exists the run is marked ``failed``
    (never sealed) and the error is re-raised.
    """

    recipe = registered_eye_geometry_recipe(recipe_id)
    if type(workers) is not int or workers < 1:
        raise EyeGeometryProducerError("workers must be a positive integer.")
    if type(compute_rows) is not int or compute_rows < 1:
        raise EyeGeometryProducerError("compute_rows must be a positive integer.")
    if workers > 1 and source.source_zarr_path is None:
        raise EyeGeometryProducerError("workers > 1 needs a filesystem source archive path.")
    provider = _require_provider(pixel_provider)
    _require_new_run(output_root, run_name)
    row_count = int(source.row_count)
    ranges = require_comparison_row_ranges(provider.comparison_row_ranges(), row_count=row_count)
    standalone = output_root is not source.source_root
    refined_group = source.source_root[source.refined_run_path]
    mask_store = _open_eye_mask_store(refined_group, source.refined_run_path)
    if (int(mask_store.n_rows), *mask_store.shape_hw) != (row_count, *source.roi_shape_hw):
        raise EyeGeometryProducerError("Refined mask store changed since resolution.")
    offsets = np.ascontiguousarray(source.source_camera_offsets_xy, dtype=np.float64)
    identity_rows = {
        name: np.asarray(refined_group[name][:])
        for name in ("instance_key", "source_crop_row_ids", "source_acquisition_frame_index")
    }
    producing_commit, producing_dirty = _producing_code_identity()
    write_rows = eye_geometry_write_row_block(row_count)

    owner = uuid.uuid4().hex
    run = create_eye_geometry_run_group(
        output_root,
        run_name,
        row_count=row_count,
        owner_uuid=owner,
        refined_run_name=source.refined_run_name,
        recipe=recipe,
    )
    started = time.perf_counter()
    timings = {"pixel_read_seconds": 0.0, "measure_seconds": 0.0, "write_seconds": 0.0}
    try:
        write_eye_geometry_row_identity(run, **identity_rows)
        hasher = _RangeHasher(ranges)
        blocks: dict[int, _WriteBlock] = {}
        written_blocks: list[tuple[int, int]] = []

        def finish(block: _WriteBlock) -> None:
            if block.submitted_all and block.pending == 0:
                write_start = time.perf_counter()
                _write_block(run, block, offsets)
                timings["write_seconds"] += time.perf_counter() - write_start
                written_blocks.append((block.start, block.stop))
                del blocks[block.start]

        def compute_blocks():
            for block_start in range(0, row_count, write_rows):
                block_stop = min(row_count, block_start + write_rows)
                block = _WriteBlock(block_start, block_stop)
                blocks[block_start] = block
                for start in range(block_start, block_stop, compute_rows):
                    stop = min(block_stop, start + compute_rows)
                    read_start = time.perf_counter()
                    pixels, in_frame, available = require_pixel_block(
                        provider.read_rows(start, stop),
                        row_count=stop - start,
                        shape_hw=source.roi_shape_hw,
                    )
                    hasher.update(start, pixels)
                    timings["pixel_read_seconds"] += time.perf_counter() - read_start
                    block.pending += 1
                    if stop == block_stop:
                        block.submitted_all = True
                    yield block, start, stop, pixels, in_frame, available

        if workers == 1:
            previous_threads = int(cv2.getNumThreads())
            cv2.setNumThreads(max(1, int(native_threads)))
            try:
                for block, start, stop, pixels, in_frame, available in compute_blocks():
                    measure_start = time.perf_counter()
                    masks = _read_eye_masks(mask_store, source.eye_channel_indices, start, stop)
                    block.fill(
                        start, stop, measure_eye_geometry_block(pixels, in_frame, available, masks, recipe)
                    )
                    timings["measure_seconds"] += time.perf_counter() - measure_start
                    block.pending -= 1
                    finish(block)
            finally:
                cv2.setNumThreads(previous_threads)
        else:
            max_in_flight = 2 * workers
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(
                    str(source.source_zarr_path),
                    source.refined_run_path,
                    tuple(source.eye_channel_indices),
                    (row_count, *source.roi_shape_hw),
                    source.mask_encoding,
                    recipe.recipe_id,
                    int(native_threads),
                ),
            ) as pool:
                in_flight: dict[Future, _WriteBlock] = {}

                def drain(return_when: str) -> None:
                    done, _ = wait(tuple(in_flight), return_when=return_when)
                    for future in done:
                        block = in_flight.pop(future)
                        start, stop, result = future.result()
                        block.fill(start, stop, result)
                        block.pending -= 1
                        finish(block)

                measure_start = time.perf_counter()
                for block, start, stop, pixels, in_frame, available in compute_blocks():
                    in_flight[pool.submit(_measure_in_worker, start, stop, pixels, in_frame, available)] = block
                    if len(in_flight) >= max_in_flight:
                        drain(FIRST_COMPLETED)
                while in_flight:
                    drain(FIRST_COMPLETED)
                timings["measure_seconds"] = time.perf_counter() - measure_start
        if blocks:
            raise EyeGeometryProducerError("Internal error: some write blocks were never written.")

        inputs = provider.pixel_binding_inputs()
        _check_consumed_digests(inputs, ranges, hasher.digests)
        try:
            pixel_source = build_pixel_source_binding(
                pixel_contract_name=inputs.pixel_contract_name,
                crop_run_reference=inputs.crop_run_reference,
                comparisons=list(inputs.comparisons),
                unverified_reason=inputs.unverified_reason,
                decode_backend=inputs.decode_backend,
            )
        except ValueError as exc:
            raise EyeGeometryProducerError(f"Pixel binding refused: {exc}") from exc
        refined_now = build_refined_source_binding(
            source.source_root, source.refined_run_name, bundle_id=source.subject_mask_bundle_id
        )
        if refined_now != dict(source.refined_binding):
            raise EyeGeometryProducerError("Refined run digests changed while the run was computed.")
        identity = build_eye_geometry_scientific_identity(
            recipe=recipe,
            refined_source=refined_now,
            pixel_source=pixel_source,
            row_identity=build_row_identity_binding(run, output_root, source_root=source.source_root),
            coordinates=build_coordinates_binding(offsets),
        )
        version = fisheye_version()
        params = {
            "recipe_id": recipe.recipe_id,
            "recipe_sha256": recipe.digest,
            "output_mode": "standalone_output_store" if standalone else "in_archive",
            "source_archive": str(source.source_zarr_path) if source.source_zarr_path else None,
            "output_archive": str(Path(output_zarr_path).expanduser().resolve()) if output_zarr_path else None,
            "subject_mask_bundle_id": source.subject_mask_bundle_id,
            "compute_rows": int(compute_rows),
            "write_row_block": int(write_rows),
            "workers": int(workers),
            "native_threads": int(native_threads),
            "mask_encoding": source.mask_encoding,
            "decode_backend": pixel_source["decode_backend"],
        }
        run_provenance = build_writer_run_provenance(
            command=command or (" ".join(sys.argv) if sys.argv else "eye_geometry_runs"),
            params=params,
            input_run_ids={REFINED_RUNS_PARENT: source.refined_run_name},
        )
        manifest_digest = seal_eye_geometry_run(
            output_root,
            run_name,
            source_root=source.source_root,
            scientific_identity=identity,
            execution=build_eye_geometry_execution_record(
                producing_commit=producing_commit,
                producing_commit_dirty=producing_dirty,
                fisheye_version=version,
            ),
            run_provenance=run_provenance,
        )
        # The sealer ran the full validator before marking completion; only
        # the completion transition itself is left to confirm.
        status = dict(output_root[eye_geometry_run_path(run_name)].attrs).get("palette_run_completion_status")
        if status != "complete":
            raise EyeGeometryProducerError(f"Sealed run reports status {status!r}.")
    except BaseException as exc:
        try:
            # Re-resolve: Zarr v3 attrs are a per-handle snapshot, and the
            # sealer stamped records through its own handle.
            mark_run_failed(
                output_root[eye_geometry_run_path(run_name)],
                parent_group=None,
                run_name=run_name,
                error=f"eye-geometry producer aborted: {exc}",
            )
        except Exception:
            pass
        raise
    duration = time.perf_counter() - started
    run = output_root[eye_geometry_run_path(run_name)]
    success_counts = {
        component: int(np.count_nonzero(run[f"components/{component}/ellipse_success"][:]))
        for component in EYE_GEOMETRY_COMPONENT_ORDER
    }
    return {
        "status": "complete",
        "run_path": eye_geometry_run_path(run_name),
        "run_name": run_name,
        "row_count": row_count,
        "candidate_status": dict(run.attrs).get("eye_geometry_candidate_status"),
        "pixels_verified": bool(pixel_source["pixels_verified"]),
        "manifest_sha256": manifest_digest,
        "success_rows": success_counts,
        "write_blocks": written_blocks,
        "duration_seconds": duration,
        "rows_per_second": row_count / duration if duration > 0 else None,
        "timings": timings,
        **params,
    }


# ---------------------------------------------------------------------------
# Plan / apply
# ---------------------------------------------------------------------------


def _same_store(source_zarr_path: Path, output_zarr_path: Path | None) -> bool:
    if output_zarr_path is None:
        return True
    return Path(output_zarr_path).expanduser().resolve() == Path(source_zarr_path).expanduser().resolve()


def plan_eye_geometry_run(
    source_zarr_path: str | Path,
    *,
    custom_pixel_provider: bool = False,
    pixel_reader_options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Resolve everything read-only and estimate the run; writes nothing.

    Keyword arguments are those of :func:`apply_eye_geometry_run` without the
    provider and execution options.  Unless ``custom_pixel_provider`` (apply
    will be given its own ``pixel_provider_factory``), the plan also opens the
    verified pixel reader from metadata and refuses a run with any row whose
    pixels cannot be served.
    """

    if custom_pixel_provider and pixel_reader_options is not None:
        raise EyeGeometryProducerError("pixel_reader_options apply only to the default reader provider.")
    options = None if custom_pixel_provider else dict(pixel_reader_options or default_pixel_reader_options())
    return _plan(source_zarr_path, pixel_reader_options=options, **kwargs)[0]


def _plan(
    source_zarr_path: str | Path,
    *,
    run_name: str,
    recipe_id: str,
    refined_run: str | None = None,
    subject_mask_bundle_id: str | None = None,
    allow_inactive_subject_mask_bundle: bool = False,
    assignment_keypoint_rebinding_run_id: str | None = None,
    output_zarr_path: str | Path | None = None,
    in_archive: bool = False,
    compute_rows: int = DEFAULT_COMPUTE_ROWS,
    workers: int = 1,
    pixel_reader_options: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ResolvedEyeGeometrySource]:
    """Resolve and estimate.  With ``pixel_reader_options`` (the default reader
    provider), also open the verified pixel reader from metadata (no pixels,
    no cache payload hash) and refuse a run with any unservable row."""

    source_path = Path(source_zarr_path).expanduser().resolve()
    output_path = Path(output_zarr_path).expanduser().resolve() if output_zarr_path is not None else None
    if in_archive == (output_path is not None):
        raise EyeGeometryProducerError("Choose exactly one of in_archive or output_zarr_path.")
    if output_path is not None and _same_store(source_path, output_path):
        raise EyeGeometryProducerError("output_zarr_path is the source archive; use in_archive instead.")
    recipe = registered_eye_geometry_recipe(recipe_id)
    if not is_valid_eye_geometry_run_name(run_name):
        raise EyeGeometryProducerError(f"Eye-geometry run name {run_name!r} is not canonical.")
    source_root = open_zarr_root(source_path, mode="r")
    source = resolve_eye_geometry_producer_source(
        source_root,
        source_zarr_path=source_path,
        refined_run=refined_run,
        subject_mask_bundle_id=subject_mask_bundle_id,
        allow_inactive_subject_mask_bundle=allow_inactive_subject_mask_bundle,
        assignment_keypoint_rebinding_run_id=assignment_keypoint_rebinding_run_id,
    )
    if in_archive:
        _require_new_run(source_root, run_name)
        output_exists = True
    else:
        output_exists = output_path.exists()
        if output_exists:
            _require_new_run(open_zarr_root(output_path, mode="r"), run_name)
    rows = source.row_count
    write_rows = eye_geometry_write_row_block(rows)
    height, width = source.roi_shape_hw
    plan = {
        "status": "planned",
        "mutates_archive": False,
        "source_archive": str(source_path),
        "output_mode": "in_archive" if in_archive else "standalone_output_store",
        "output_archive": str(source_path if in_archive else output_path),
        "output_archive_exists": bool(output_exists),
        "run_path": eye_geometry_run_path(run_name),
        "refined_run_path": source.refined_run_path,
        "subject_mask_bundle_id": source.subject_mask_bundle_id,
        "recipe_id": recipe.recipe_id,
        "recipe_sha256": recipe.digest,
        "row_count": rows,
        "roi_shape_hw": [height, width],
        "mask_encoding": source.mask_encoding,
        "eye_channel_indices": list(source.eye_channel_indices),
        "write_row_block": write_rows,
        "write_block_count": -(-rows // write_rows),
        "compute_rows": int(compute_rows),
        "workers": int(workers),
        "estimated_output_bytes_uncompressed": int(
            rows * (_ROW_IDENTITY_BYTES + len(EYE_GEOMETRY_COMPONENT_ORDER) * _COMPONENT_BYTES_PER_ROW)
        ),
        "pixel_bytes_to_read": int(rows * height * width),
        "eye_mask_bytes_to_read_dense": int(rows * height * width * len(EYE_GEOMETRY_COMPONENT_ORDER)),
        "refined_binding": dict(source.refined_binding),
        "pixel_provider": "custom" if pixel_reader_options is None else "verified_cpu_pixel_reader",
        "pixels_unavailable_policy": PIXELS_UNAVAILABLE_POLICY,
    }
    if pixel_reader_options is not None:
        reader = open_eye_geometry_pixel_reader(
            _provider_context(source),
            **{**dict(pixel_reader_options), "verify_cache_payload": False},
        )
        try:
            description = reader.describe()
            plan["pixel_source"] = {
                key: description[key]
                for key in (
                    "pixel_crop_run",
                    "pixel_contract_name",
                    "crop_run_reference",
                    "pixel_source_kind",
                    "decode_backend",
                    "unavailable_reason",
                    "unverified_reason",
                    "flat_roi_cache_manifest",
                    "frame_shape_hw",
                )
            }
            plan["pixel_source"]["digest_scope_count"] = len(description["scopes"])
            plan["pixel_source"]["digest_scopes"] = [
                {
                    key: scope[key]
                    for key in ("row_start", "row_stop", "mask_run_path", "recorded_pixels_sha256", "trace", "traced")
                }
                for scope in description["scopes"]
            ]
            plan["pixels_verifiable"] = description["unverified_reason"] is None
            if reader.row_count != source.row_count or tuple(reader.roi_shape) != tuple(source.roi_shape_hw):
                raise EyeGeometryProducerError("The pixel reader's rows or ROI shape differ from the refined run's.")
            require_all_rows_servable(reader)
        finally:
            reader.close()
    return plan, source


def _provider_context(source: ResolvedEyeGeometrySource) -> EyeGeometryPixelSourceContext:
    return EyeGeometryPixelSourceContext(
        source_zarr_path=source.source_zarr_path,
        refined_run_name=source.refined_run_name,
        refined_run_path=source.refined_run_path,
        subject_mask_bundle_id=source.subject_mask_bundle_id,
        row_count=source.row_count,
        roi_shape_hw=source.roi_shape_hw,
    )


def _load_provider_factory(spec: str) -> Any:
    module_name, _, attribute = str(spec).partition(":")
    if not module_name or not attribute:
        raise EyeGeometryProducerError("--pixel-provider must be 'module:factory'.")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise EyeGeometryProducerError(f"{spec!r} is not a callable provider factory.")
    return factory


def default_pixel_reader_options(
    *,
    flat_roi_cache_manifests: Sequence[str | Path] = (),
    discover_inference_caches: bool = True,
    decoder_threads: int = 2,
    max_block_rows: int = DEFAULT_MAX_BLOCK_ROWS,
) -> dict[str, Any]:
    """Options of the verified CPU pixel reader used when no provider is given."""

    return {
        "flat_roi_cache_manifests": tuple(Path(p).expanduser().resolve() for p in flat_roi_cache_manifests),
        "discover_inference_caches": bool(discover_inference_caches),
        "decoder_threads": int(decoder_threads),
        "max_block_rows": int(max_block_rows),
    }


def apply_eye_geometry_run(
    source_zarr_path: str | Path,
    *,
    run_name: str,
    recipe_id: str,
    pixel_provider_factory: Any = None,
    pixel_reader_options: Mapping[str, Any] | None = None,
    refined_run: str | None = None,
    subject_mask_bundle_id: str | None = None,
    allow_inactive_subject_mask_bundle: bool = False,
    assignment_keypoint_rebinding_run_id: str | None = None,
    output_zarr_path: str | Path | None = None,
    in_archive: bool = False,
    compute_rows: int = DEFAULT_COMPUTE_ROWS,
    workers: int = 1,
    native_threads: int = 1,
    command: str | None = None,
) -> dict[str, Any]:
    """Plan, then write the run (into a standalone store or the source archive).

    Without ``pixel_provider_factory`` the verified CPU pixel reader is used
    (``pixel_reader_options``, see :func:`default_pixel_reader_options`), and a
    run with any unservable row is refused at plan time.  The provider is
    built before the output store is opened, so a refusal writes nothing.
    """

    if pixel_provider_factory is not None and pixel_reader_options is not None:
        raise EyeGeometryProducerError("pixel_reader_options apply only to the default reader provider.")
    if pixel_provider_factory is None:
        options = dict(pixel_reader_options or default_pixel_reader_options())
        pixel_provider_factory = eye_geometry_pixel_reader_provider_factory(**options)
    else:
        options = None
    plan, source = _plan(
        source_zarr_path,
        run_name=run_name,
        recipe_id=recipe_id,
        refined_run=refined_run,
        subject_mask_bundle_id=subject_mask_bundle_id,
        allow_inactive_subject_mask_bundle=allow_inactive_subject_mask_bundle,
        assignment_keypoint_rebinding_run_id=assignment_keypoint_rebinding_run_id,
        output_zarr_path=output_zarr_path,
        in_archive=in_archive,
        compute_rows=compute_rows,
        workers=workers,
        pixel_reader_options=options,
    )
    source_path = Path(plan["source_archive"])
    provider = pixel_provider_factory(_provider_context(source))
    try:
        if in_archive:
            output_root = open_zarr_root(source_path, mode="a")
            # The contract resolves the run and its sources through one root.
            source = replace(source, source_root=output_root)
        else:
            output_root = open_zarr_root(Path(plan["output_archive"]), mode="a")
        summary = write_eye_geometry_run(
            source,
            output_root=output_root,
            pixel_provider=provider,
            recipe_id=recipe_id,
            run_name=run_name,
            workers=workers,
            compute_rows=compute_rows,
            native_threads=native_threads,
            command=command,
            output_zarr_path=plan["output_archive"],
        )
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    return {"plan": plan, **summary}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fisheye.analysis.eye_geometry_runs",
        description=(
            "Plan, apply or validate analysis/eye_geometry_runs/<run> (darkness-weighted "
            "eye ellipses from refined eye masks and crop pixels). Runs are "
            "selector-ineligible candidates."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("zarr_path", type=Path, help="Source recording analysis archive (read-only).")
        selection = sub.add_mutually_exclusive_group(required=True)
        selection.add_argument("--refined-run", help="Explicit refined_subject_masks_runs/<run>.")
        selection.add_argument("--subject-mask-bundle-id", help="Resolve the refined run through this bundle.")
        sub.add_argument("--allow-inactive-subject-mask-bundle", action="store_true")
        sub.add_argument("--assignment-keypoint-rebinding-run")
        sub.add_argument("--run-name", required=True, help="eye_geometry_YYYY-MM-DD_HH-MM-SS[_<8 hex>]")
        sub.add_argument("--recipe-id", required=True, help="A registered eye-geometry recipe id.")
        output = sub.add_mutually_exclusive_group(required=True)
        output.add_argument("--output-zarr", type=Path, help="Standalone output store (created if absent).")
        output.add_argument("--in-archive", action="store_true", help="Write into the source archive.")
        sub.add_argument("--compute-rows", type=int, default=DEFAULT_COMPUTE_ROWS)
        sub.add_argument("--workers", type=int, default=1)
        sub.add_argument("--json", action="store_true")
        sub.add_argument(
            "--pixel-provider",
            help=(
                "module:factory returning a pixel provider.  Default: the verified CPU "
                "pixel reader (flat ROI cache, else the acquisition crop video via PyAV)."
            ),
        )
        sub.add_argument(
            "--flat-roi-cache-manifest",
            action="append",
            default=[],
            type=Path,
            help="Explicit flat ROI cache manifest of the pixel crop run (repeatable; default reader only).",
        )
        sub.add_argument(
            "--no-discover-inference-caches",
            action="store_true",
            help="Do not use flat ROI caches recorded on the mask runs (default reader only).",
        )
        sub.add_argument("--decoder-threads", type=int, default=2, help="PyAV decoder threads (default reader only).")

    common(commands.add_parser("plan", help="Resolve and estimate; writes nothing."))
    apply = commands.add_parser("apply", help="Write and seal the run.")
    common(apply)
    apply.add_argument("--native-threads", type=int, default=1)
    validate = commands.add_parser("validate", help="Validate a run (standalone: with its source).")
    validate.add_argument("zarr_path", type=Path)
    validate.add_argument("--run-name", required=True)
    validate.add_argument("--output-zarr", type=Path)
    validate.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "validate":
        if args.output_zarr is not None:
            issues = validate_standalone_eye_geometry_run(args.zarr_path, args.output_zarr, args.run_name)
        else:
            issues = validate_eye_geometry_run(open_zarr_root(args.zarr_path, mode="r"), args.run_name)
        result: dict[str, Any] = {
            "run_name": args.run_name,
            "valid": not issues,
            "issues": [issue.as_manifest() for issue in issues],
        }
        print(json.dumps(result, indent=None if args.json else 2, sort_keys=True))
        return 0 if not issues else 1
    selection = {
        "refined_run": args.refined_run,
        "subject_mask_bundle_id": args.subject_mask_bundle_id,
        "allow_inactive_subject_mask_bundle": bool(args.allow_inactive_subject_mask_bundle),
        "assignment_keypoint_rebinding_run_id": args.assignment_keypoint_rebinding_run,
        "output_zarr_path": args.output_zarr,
        "in_archive": bool(args.in_archive),
        "run_name": args.run_name,
        "recipe_id": args.recipe_id,
        "compute_rows": int(args.compute_rows),
        "workers": int(args.workers),
    }
    reader_flags = bool(args.flat_roi_cache_manifest or args.no_discover_inference_caches)
    if args.pixel_provider is not None and reader_flags:
        raise EyeGeometryProducerError("Flat ROI cache options apply only to the default pixel reader.")
    reader_options = (
        None
        if args.pixel_provider is not None
        else default_pixel_reader_options(
            flat_roi_cache_manifests=args.flat_roi_cache_manifest,
            discover_inference_caches=not args.no_discover_inference_caches,
            decoder_threads=int(args.decoder_threads),
        )
    )
    if args.command == "plan":
        result = plan_eye_geometry_run(
            args.zarr_path,
            custom_pixel_provider=args.pixel_provider is not None,
            pixel_reader_options=reader_options,
            **selection,
        )
    else:
        result = apply_eye_geometry_run(
            args.zarr_path,
            pixel_provider_factory=(
                None if args.pixel_provider is None else _load_provider_factory(args.pixel_provider)
            ),
            pixel_reader_options=reader_options,
            native_threads=int(args.native_threads),
            command=" ".join(["eye_geometry_runs", *(argv if argv is not None else sys.argv[1:])]),
            **selection,
        )
    print(json.dumps(result, indent=None if args.json else 2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
