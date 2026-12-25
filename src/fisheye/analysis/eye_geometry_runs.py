"""Producer of ``analysis/eye_geometry_runs/<run>`` (moment-equivalent eye ellipses).

For every row of a recording's refined subject-mask run this measures the
``eye_left`` and ``eye_right`` moment-equivalent ellipses with a registered
recipe from :mod:`fisheye.shared.mask_geometry` (recipe C), from the refined
binary eye masks and the crop pixels those masks were predicted from: the
ellipse with the same darkness-weighted second-order image moments as the
mask's pixels (weighted centroid, 4 * sqrt(eigenvalue) axis lengths, principal
axis angle).  Nothing is fitted to an outline, and the lengths describe the
spread of the weighted pixels, not the eye's extent.  The persisted
layout, records and validator belong to
:mod:`fisheye.shared.eye_geometry_run_contract`; this module only computes and
writes through that contract's writer sequence.  Runs are selector-ineligible
candidates; nothing here touches ``latest``/``latest_complete``/
``authoritative_run``.  A failed row is NaN with its stored reason; there is no
fallback to another estimator.

Supported route (one recording)
-------------------------------
1. ``verify-pixels`` (optional, read-only): open the pixel reader exactly as
   apply would and serve every row once, reporting each digest scope's
   recorded and consumed digest; writes nothing but an optional JSON report
   outside any store.
2. ``plan`` then ``apply``: produce the run into a STANDALONE output store
   (never the recording archive); masks and pixels are read from the
   recording read-only.
3. ``validate --output-zarr``: validate the standalone run against the
   recording.
4. ``import`` (dry description) then ``import --apply``: re-validate the
   standalone run fully against the recording, then publish it into the
   recording archive as an immutable, selector-ineligible candidate through
   :func:`fisheye.shared.atomic_run_publisher.atomic_publish_run_group`
   (archive publication lock, hidden sibling copy verified by SHA-256,
   atomic rename, root consolidation as the final visibility step, then
   validation of the imported run from the archive root alone in both the
   direct and the consolidated metadata view).  No selector, ``latest`` or
   registry entry is touched.  Eye angles v7 then reads the imported run.

The refined run is selected only through a subject-mask bundle
(``--subject-mask-bundle-id``): a published refined run is a bundle member
(selector-ineligible, core ``run_manifest``, no canonical refined coordinate
publication owner), and the canonical refined coordinate loader a by-name
route would need accepts only selector-eligible canonical runs, which never
carry a core ``run_manifest``.  There is no in-archive write mode.

Execution model
---------------
* The driver resolves the refined run (through a named subject-mask
  bundle) read-only, creates the run, and walks rows in write blocks of
  ``eye_geometry_write_row_block(N)`` rows: one whole shard of every array.
* ``workers == 1`` (``pixel_read_mode`` ``serial``): each write block is split
  into compute blocks of at most ``compute_rows`` rows; the driver reads each
  compute block's pixels from the pixel provider in ascending row order (and
  hashes them) and measures it in-process.
* ``workers > 1`` with the verified pixel reader and more than one digest
  scope (``digest_scope_workers``; a clipped recording has one scope per
  clip): the unit of parallel work is one digest scope.  Each scope is read
  by exactly one spawned worker process, which opens its own reader for that
  scope (``open_scope_reader``: its own decoder, archive read-only), serves
  and hashes the scope's rows in order, reads their two eye-mask channels,
  measures them in compute blocks and returns only the small per-row results
  and the scope's verification outcome.  At most ``workers`` scopes run at
  once.  The driver merges outcomes in scope (row) order into its own reader
  (``adopt_scope_outcome``: same digest rule, same binding) and is the only
  writer: it writes whole write blocks in row order, because scope
  boundaries do not align with write blocks (``docs/dask_zarr_write_safety.md``).
* Shared GPU requirement: in ``digest_scope_workers`` mode with the PyNvVC
  decoder (acquisition crop videos), every worker opens its own NVIDIA
  hardware decoder on the same GPU, which works only when that GPU is in the
  ``Default`` (shared) compute mode.  In ``Exclusive_Process`` (the cluster's
  default for a GPU job) the second worker fails with
  ``CUDA_ERROR_DEVICE_UNAVAILABLE``.  Request a shared-mode GPU (LSF:
  ``bsub -gpu "num=1:mode=shared:j_exclusive=yes"``) or run with
  ``--workers 1``.  ``plan`` and ``apply`` probe the compute mode with
  ``nvidia-smi`` (:mod:`fisheye.shared.gpu_compute_mode`; the devices named
  by ``CUDA_VISIBLE_DEVICES``, else every GPU) and report it in
  ``parallelism.gpu_shared_mode``; ``apply`` refuses before creating any
  output when a considered GPU is not in ``Default`` mode, and proceeds,
  recording ``unknown``, when the probe cannot tell.  A worker that still
  dies or reports an unavailable CUDA device is re-raised with this cause and
  both remedies.  Flat-ROI-cache reads, ``serial`` and
  ``driver_reads_workers_measure`` open at most one decoder and are never
  refused.  The observation is execution provenance in the report only; it
  is not stored in the run and changes no array, digest or identity.
* ``workers > 1`` otherwise (``driver_reads_workers_measure``: a custom
  provider, or a single digest scope): the driver reads and hashes pixels
  serially as in ``serial`` and spawned workers only measure.  A single
  digest scope is never split (no seek-based splitting inside a scope), so
  its decode stays serial; ``plan`` reports the scope count and the effective
  parallelism.
* Workers never write.  The driver assembles one write block's results in
  memory (about 200 bytes per row) and writes every array of that block in one
  whole-shard write.  Memory is bounded by ``(in-flight blocks) x compute_rows
  x H x W`` plus one write block of results (serial and driver-read modes) or
  by ``2 x workers`` scopes of per-row results plus each worker's
  ``compute_rows x H x W`` pixels (scope mode), independent of the total row
  count, except for the ``[N, 2]`` float64 offsets and the three ``[N]``
  row-identity arrays the contract's writer and coordinate binding take whole
  (24-40 bytes per row).
* Rows are pure functions of their inputs, so arrays, the scientific identity
  and the candidate status are identical for any ``compute_rows``, worker
  count and mode; only execution records (workers, mode, timings) differ.

Standalone output
-----------------
The output store must be distinct from the source archive; masks are read
from the recording archive opened read-only and the run is written to the
separate store at the same relative path ``analysis/eye_geometry_runs/<run>``.
An interrupted apply leaves an unsealed (``running`` or ``failed``) run there;
the refusal of a rerun under that name says how to remove it.  The
contract's sealer and validator take ``source_root=`` (the recording archive)
for the refined run, mask runs, crop runs and receipts, so a standalone run
validates with ``validate_eye_geometry_run(output_root, name,
source_root=recording_root)``; see :func:`validate_standalone_eye_geometry_run`.

Pixels
------
By default pixels come from the verified pixel reader
(:func:`fisheye.shared.eye_geometry_pixel_source.eye_geometry_pixel_reader_provider_factory`):
a flat ROI cache bound to the pixel crop run (optionally explicit
manifests), else the acquisition crop video decoded by ``CropImageSource``'s
own sequential PyNvVideoCodec luma reader on the GPU (the decoder mask
inference uses; ``decode_backend`` ``pynvvc_luma_sequential_v1``).  ``plan``
creates no decoder.  Policy for this version:
if any row's pixels cannot be served (``row_availability`` from metadata), the
run is refused at plan time and nothing is written.  The producer's
``available=False`` path (``pixels_unavailable`` rows) stays for in-memory
providers.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
import hashlib
from concurrent.futures.process import BrokenProcessPool
import importlib
import json
import multiprocessing
import os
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
from ..shared.atomic_run_publisher import (
    AtomicRunPublishSpec,
    atomic_publish_run_group,
    tree_inventory,
)
from ..shared.eye_geometry_pixel_source import (
    DEFAULT_MAX_BLOCK_ROWS,
    PIXELS_UNAVAILABLE_POLICY,
    EyeGeometryPixelReader,
    EyeGeometryPixelReaderProvider,
    EyeGeometryPixelVerificationError,
    eye_geometry_pixel_reader_provider_factory,
    open_eye_geometry_pixel_reader,
    open_scope_reader,
    require_all_rows_servable,
)
from ..shared.eye_geometry_run_contract import (
    DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA,
    EYE_GEOMETRY_ARRAY_SPECS,
    EYE_GEOMETRY_COMPONENT_ORDER,
    EYE_GEOMETRY_OWNER_ATTR,
    EYE_GEOMETRY_RUNS_PARENT,
    PIXEL_PROVIDER_FACTORY_PYTHON_CALLABLE,
    PIXEL_PROVIDER_KIND_CUSTOM,
    PIXEL_PROVIDER_KIND_VERIFIED_READER,
    EyeGeometryRunContractError,
    archive_path_of,
    build_coordinates_binding,
    build_eye_geometry_run_authority,
    build_eye_geometry_execution_record,
    build_eye_geometry_scientific_identity,
    build_pixel_provider_record,
    build_pixel_source_binding,
    build_refined_source_binding,
    build_row_identity_binding,
    create_eye_geometry_run_group,
    encode_eye_geometry_reasons,
    eye_geometry_run_path,
    eye_geometry_write_row_block,
    is_valid_eye_geometry_run_name,
    require_eye_geometry_runs_parent,
    seal_eye_geometry_run,
    validate_eye_geometry_run,
    write_eye_geometry_row_identity,
)
from ..shared.gpu_compute_mode import (
    GPU_COMPUTE_MODE_NOT_SHARED,
    GPU_COMPUTE_MODE_SHARED,
    probe_gpu_compute_mode,
    unknown_gpu_compute_mode,
)
from ..shared.mask_geometry import (
    DarknessWeightedEyeGeometryRecipe,
    eye_geometry_recipe_kernel,
    registered_eye_geometry_recipe,
)
from ..shared.mask_store import MaskStore, open_mask_store
from ..shared.run_provenance import (
    PRODUCING_CODE_GIT_TIMEOUT_SECONDS,
    build_writer_run_provenance,
    describe_unknown_git_identity,
    fisheye_version,
    git_identity,
    known_commit_and_dirty,
)
from ..shared.subject_shape_coordinate_publication import project_subject_shape_ellipses
from ..shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    validate_subject_mask_core_run_manifest,
)
from ..shared.zarr.metadata_equivalence import validate_direct_consolidated_subtree
from ..shared.zarr.subject_shape_bundle_source import load_subject_shape_bundle_source
from ..shared.zarr_helpers import (
    archive_metadata_publication_lock,
    archive_metadata_publication_lock_path,
    consolidate_metadata_capture_expected_warnings,
)
from ..shared.zarr_io import open_zarr_root
from ..shared.zarr_run_completion import (
    AUTHORITATIVE_RUN_ATTR,
    COMPLETION_EPOCH_ATTR,
    PALETTE_STORE_EPOCH_ATTR,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_LATEST_COMPLETE_ATTR,
    RUN_STATUS_COMPLETE,
    mark_run_failed,
)

__all__ = [
    "DEFAULT_COMPUTE_ROWS",
    "EYE_GEOMETRY_IMPORT_PUBLISH_SCHEMA_ID",
    "EyeGeometryImportError",
    "EyeGeometryProducerError",
    "ResolvedEyeGeometrySource",
    "main",
    "measure_eye_geometry_block",
    "plan_eye_geometry_run",
    "plan_eye_geometry_run_import",
    "apply_eye_geometry_run",
    "default_pixel_reader_options",
    "import_eye_geometry_run",
    "resolve_eye_geometry_producer_source",
    "validate_standalone_eye_geometry_run",
    "verify_eye_geometry_pixels",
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


class EyeGeometryImportError(EyeGeometryProducerError):
    """An import of a standalone run into a recording archive was refused."""


EYE_GEOMETRY_IMPORT_PUBLISH_SCHEMA_ID = "palette.eye_geometry_run_import.v1"
_IMPORT_LOCK_SUFFIX = "eye-geometry-import"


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
    subject_mask_bundle_id: str,
    allow_inactive_subject_mask_bundle: bool = False,
    assignment_keypoint_rebinding_run_id: str | None = None,
) -> ResolvedEyeGeometrySource:
    """Resolve the refined run, its eye channels and offsets; read-only.

    The refined run is the refined member of the named subject-mask bundle
    (``load_subject_shape_bundle_source``, which also supplies the
    translation offsets); its core ``run_manifest`` must validate.  There is
    no by-name route: a published refined run is a bundle member
    (selector-ineligible, no canonical refined coordinate publication owner),
    which the canonical refined coordinate loader refuses by design, and the
    selector-eligible canonical runs that loader accepts never carry a core
    ``run_manifest`` (see the module docstring).
    """

    if not isinstance(subject_mask_bundle_id, str) or not subject_mask_bundle_id.strip():
        raise EyeGeometryProducerError(
            "Name the refined run through its subject-mask bundle (subject_mask_bundle_id)."
        )
    path = Path(source_zarr_path).expanduser().resolve() if source_zarr_path is not None else None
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
    bundle_id = str(bundle.bundle_id)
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
    entry.  Calls the recipe's kernel (``eye_geometry_recipe_kernel``:
    ``measure_mask_ellipse_darkness_weighted`` for v1, its ``_edge`` variant
    for v2) once per row and eye; ``available[row] == False`` passes
    ``image=None``.
    """

    measure = eye_geometry_recipe_kernel(recipe)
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
            result = measure(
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


def _init_scope_worker(
    source_zarr_path: str,
    refined_run_path: str,
    channels: tuple[int, int],
    expected_shape: tuple[int, int, int],
    mask_encoding: str,
    recipe_id: str,
    native_threads: int,
    reader_spec: Mapping[str, Any],
    compute_rows: int,
) -> None:
    _init_worker(
        source_zarr_path, refined_run_path, channels, expected_shape, mask_encoding, recipe_id, native_threads
    )
    _WORKER.update(
        {
            "reader_spec": dict(reader_spec),
            "compute_rows": int(compute_rows),
            "row_count": int(expected_shape[0]),
            "roi_shape_hw": (int(expected_shape[1]), int(expected_shape[2])),
        }
    )


def _concat_results(parts: Sequence[Mapping[str, Mapping[str, np.ndarray]]]) -> dict[str, dict[str, np.ndarray]]:
    return {
        component: {
            name: np.concatenate([part[component][name] for part in parts]) for name in _COMPONENT_ARRAY_NAMES
        }
        for component in EYE_GEOMETRY_COMPONENT_ORDER
    }


def _slice_results(
    values: Mapping[str, Mapping[str, np.ndarray]], lo: int, hi: int
) -> dict[str, dict[str, np.ndarray]]:
    return {component: {name: arrays[name][lo:hi] for name in arrays} for component, arrays in values.items()}


def _measure_scope_in_worker(index: int) -> dict[str, Any]:
    """Read, hash and measure every row of digest scope ``index``; write nothing.

    Opens its own reader (``open_scope_reader``: same pixel source and scopes
    as the driver's, else refused), serves the scope's rows once in order in
    compute blocks, and returns the per-row results, the SHA-256 of the
    pixels it measured, and the reader's scope outcome.  A digest mismatch,
    unservable rows or any other error raises here and is re-raised by the
    driver.
    """

    spec = _WORKER["reader_spec"]
    scope = spec["scopes"][int(index)]
    compute_rows = int(_WORKER["compute_rows"])
    timings = {"pixel_read_seconds": 0.0, "measure_seconds": 0.0}
    reader = open_scope_reader(spec)
    try:
        provider = EyeGeometryPixelReaderProvider(
            reader, row_count=_WORKER["row_count"], roi_shape_hw=_WORKER["roi_shape_hw"]
        )
        hasher = hashlib.sha256()
        parts: list[dict[str, dict[str, np.ndarray]]] = []
        for start in range(scope.row_start, scope.row_stop, compute_rows):
            stop = min(scope.row_stop, start + compute_rows)
            read_start = time.perf_counter()
            pixels, in_frame, available = require_pixel_block(
                provider.read_rows(start, stop), row_count=stop - start, shape_hw=_WORKER["roi_shape_hw"]
            )
            hasher.update(np.ascontiguousarray(pixels).data)
            timings["pixel_read_seconds"] += time.perf_counter() - read_start
            measure_start = time.perf_counter()
            masks = _read_eye_masks(_WORKER["store"], _WORKER["channels"], start, stop)
            parts.append(measure_eye_geometry_block(pixels, in_frame, available, masks, _WORKER["recipe"]))
            timings["measure_seconds"] += time.perf_counter() - measure_start
        outcome = reader.scope_outcome(int(index))
    finally:
        reader.close()
    return {
        "index": int(index),
        "row_start": int(scope.row_start),
        "row_stop": int(scope.row_stop),
        "values": _concat_results(parts),
        "received_pixels_sha256": hasher.hexdigest(),
        "reader_outcome": outcome,
        "timings": timings,
        "pid": os.getpid(),
    }


PIXEL_READ_MODE_SERIAL = "serial"
PIXEL_READ_MODE_DRIVER_READS = "driver_reads_workers_measure"
PIXEL_READ_MODE_DIGEST_SCOPE_WORKERS = "digest_scope_workers"


def _pixel_read_parallelism(workers: int, scope_count: int | None, scope_workers_supported: bool) -> dict[str, Any]:
    """How apply will read pixels for ``workers`` and ``scope_count`` digest scopes."""

    if workers > 1 and scope_workers_supported and scope_count is not None and scope_count > 1:
        mode = PIXEL_READ_MODE_DIGEST_SCOPE_WORKERS
        processes = min(int(workers), int(scope_count))
        note = (
            f"{processes} worker processes each read whole digest scopes (one decoder each); "
            "the driver writes."
        )
    elif workers > 1:
        mode = PIXEL_READ_MODE_DRIVER_READS
        processes = 1
        note = (
            "The driver reads all pixels serially and workers only measure: "
            + (
                "a single digest scope is never split (no seek-based splitting inside a scope)."
                if scope_count == 1
                else "the pixel provider cannot be reopened per digest scope."
            )
        )
    else:
        mode = PIXEL_READ_MODE_SERIAL
        processes = 1
        note = "One process reads and measures every row in order."
    return {
        "unit": "digest_scope",
        "workers": int(workers),
        "digest_scope_count": scope_count,
        "pixel_read_mode": mode,
        "effective_pixel_read_processes": processes,
        "note": note,
    }


# Decode backends whose readers open an NVIDIA hardware video decoder (a CUDA
# context) per process.  Scope workers reading through one of these need the
# GPU in the Default (shared) compute mode.
GPU_DECODER_BACKENDS = frozenset({DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA})
SHARED_GPU_LSF_REQUEST = '-gpu "num=1:mode=shared:j_exclusive=yes"'
_GPU_SHARED_MODE_REMEDIES = (
    "Either request a GPU in the shared (Default) compute mode (on LSF: "
    f"bsub {SHARED_GPU_LSF_REQUEST}), or run with one worker (--workers 1), "
    "which reads every digest scope through a single decoder."
)
_CUDA_DEVICE_UNAVAILABLE_MARKERS = (
    "cuda_error_device_unavailable",
    "cudaerrordevicesunavailable",
    "busy or unavailable",
)


def _observe_gpu_compute_mode(probe: Any) -> dict[str, Any]:
    """Run ``probe`` (default :func:`probe_gpu_compute_mode`); a failing probe is ``unknown``."""

    try:
        observation = (probe or probe_gpu_compute_mode)()
    except Exception as exc:  # noqa: BLE001 - best effort; the reason is recorded
        return unknown_gpu_compute_mode(
            f"GPU compute-mode probe failed: {type(exc).__name__}: {exc}",
            method="injected" if probe is not None else "nvidia-smi",
        )
    if not isinstance(observation, Mapping) or "status" not in observation:
        return unknown_gpu_compute_mode(f"GPU compute-mode probe returned {observation!r}.")
    return dict(observation)


def _memoized_gpu_probe(probe: Any) -> Any:
    """One observation per apply: plan, the pre-flight and the writer see the same record."""

    cache: list[dict[str, Any]] = []

    def observe() -> dict[str, Any]:
        if not cache:
            cache.append(_observe_gpu_compute_mode(probe))
        return cache[0]

    return observe


def _provider_parallelism(provider: Any, workers: int, scope_count: int) -> dict[str, Any]:
    """``_pixel_read_parallelism`` for ``provider`` (scope workers need its reopen hooks)."""

    return _pixel_read_parallelism(
        workers,
        scope_count,
        callable(getattr(provider, "scope_worker_spec", None))
        and callable(getattr(provider, "adopt_scope_outcome", None)),
    )


def _provider_decode_backend(provider: Any) -> str | None:
    describe = getattr(provider, "describe", None)
    if not callable(describe):
        return None
    value = describe().get("decode_backend")
    return None if value is None else str(value)


def _gpu_shared_mode_preflight(
    parallelism: Mapping[str, Any], decode_backend: str | None, probe: Any
) -> dict[str, Any]:
    """Whether scope workers need a shared-mode GPU, what the probe saw, and the decision.

    ``decision`` is ``not_required`` (at most one decoder, or a backend that
    opens no GPU decoder), ``proceed`` (shared, or unknown: recorded) or
    ``refuse`` (the GPU is in a non-shared compute mode).  An undeclared
    decode backend in scope-worker mode is treated as a GPU decoder.  This is
    an execution-resource record; it is never part of the run's scientific
    identity, recipe or stored provenance parameters.
    """

    mode = parallelism["pixel_read_mode"]
    base = {"requirement": "Default (shared) GPU compute mode for per-scope decoders", "decode_backend": decode_backend}
    if mode != PIXEL_READ_MODE_DIGEST_SCOPE_WORKERS:
        return {
            **base,
            "required": False,
            "decision": "not_required",
            "reason": f"pixel_read_mode {mode!r} opens at most one pixel decoder.",
            "observation": None,
            "message": None,
        }
    if decode_backend is not None and decode_backend not in GPU_DECODER_BACKENDS:
        return {
            **base,
            "required": False,
            "decision": "not_required",
            "reason": f"Decode backend {decode_backend!r} opens no GPU video decoder.",
            "observation": None,
            "message": None,
        }
    observation = _observe_gpu_compute_mode(probe)
    processes = int(parallelism["effective_pixel_read_processes"])
    if observation.get("status") == GPU_COMPUTE_MODE_NOT_SHARED:
        modes = ", ".join(
            f"GPU {device.get('index')} ({device.get('uuid')}) is in {device.get('compute_mode')} mode"
            for device in observation.get("not_shared_devices", [])
        ) or "a visible GPU is not in the Default compute mode"
        message = (
            f"Refusing parallel apply before writing anything: pixel_read_mode 'digest_scope_workers' "
            f"would open one NVIDIA hardware video decoder in each of {processes} worker processes on "
            "the same GPU, which needs the GPU in the Default (shared) compute mode, but "
            f"{modes} (observed with {observation.get('method')}). In a non-shared mode only one "
            "process may use the GPU and the other workers fail with CUDA_ERROR_DEVICE_UNAVAILABLE. "
            + (
                "CUDA_VISIBLE_DEVICES is not set, so every GPU on this host was checked "
                "(conservative); if the GPU this apply uses is in Default mode, set "
                "CUDA_VISIBLE_DEVICES to that GPU so only it is checked. "
                if "cuda_visible_devices" in observation and observation["cuda_visible_devices"] is None
                else ""
            )
            + _GPU_SHARED_MODE_REMEDIES
        )
        decision, reason = "refuse", "The GPU is not in the Default (shared) compute mode."
    elif observation.get("status") == GPU_COMPUTE_MODE_SHARED:
        message, decision, reason = None, "proceed", "The GPU is in the Default (shared) compute mode."
    else:
        message, decision = None, "proceed"
        reason = (
            "The GPU compute mode is unknown, so apply proceeds; if a worker fails with "
            "CUDA_ERROR_DEVICE_UNAVAILABLE the GPU is not in shared mode. "
            f"Probe: {observation.get('unknown_reason')}"
        )
    return {
        **base,
        "required": True,
        "decision": decision,
        "reason": reason,
        "observation": observation,
        "message": message,
    }


def _looks_like_cuda_device_unavailable(exc: BaseException) -> bool:
    """True if ``exc`` or its chain (incl. a worker's remote traceback) names an unavailable CUDA device."""

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = f"{type(current).__name__}: {current}".lower()
        if any(marker in text for marker in _CUDA_DEVICE_UNAVAILABLE_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False


class _OrderedBlockWriter:
    """Driver-side writer of contiguous row results in whole write blocks, in row order."""

    def __init__(self, row_count: int, write_rows: int, on_write: Any) -> None:
        self._row_count = int(row_count)
        self._write_rows = int(write_rows)
        self._on_write = on_write
        self.next_row = 0
        self._block: _WriteBlock | None = None

    def add(self, start: int, stop: int, values: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        if int(start) != self.next_row or not int(start) < int(stop) <= self._row_count:
            raise EyeGeometryProducerError(
                f"Internal error: results for rows [{start}, {stop}) arrived out of row order "
                f"(next row {self.next_row})."
            )
        position = int(start)
        while position < stop:
            if self._block is None:
                self._block = _WriteBlock(position, min(self._row_count, position + self._write_rows))
            take = min(int(stop), self._block.stop)
            self._block.fill(position, take, _slice_results(values, position - start, take - start))
            position = take
            if take == self._block.stop:
                self._on_write(self._block)
                self._block = None
        self.next_row = int(stop)

    def finish(self) -> None:
        if self.next_row != self._row_count or self._block is not None:
            raise EyeGeometryProducerError("Internal error: some write blocks were never written.")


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
    """The commit and dirty state sealed in the run's execution record.

    Each git call is bounded by ``PRODUCING_CODE_GIT_TIMEOUT_SECONDS`` (the
    2 s default is too short for a first ``git status`` on a cold network
    worktree); an unknown identity is refused with git's reason.
    """

    identity = git_identity(git_timeout_seconds=PRODUCING_CODE_GIT_TIMEOUT_SECONDS)
    known = known_commit_and_dirty(identity)
    if known is None:
        raise EyeGeometryProducerError(
            "The producing commit and its dirty state must be known to seal an "
            "eye-geometry run ("
            + describe_unknown_git_identity(
                identity, git_timeout_seconds=PRODUCING_CODE_GIT_TIMEOUT_SECONDS
            )
            + ")."
        )
    return known


def _require_standalone_output(source: ResolvedEyeGeometrySource, output_root: Any) -> None:
    """Refuse writing into the recording archive (no in-archive write mode)."""

    source_paths = {
        Path(path).expanduser().resolve()
        for path in (source.source_zarr_path, archive_path_of(source.source_root))
        if path is not None
    }
    output_path = archive_path_of(output_root)
    if output_root is source.source_root or (output_path is not None and output_path in source_paths):
        raise EyeGeometryProducerError(
            "The eye-geometry producer writes only into a standalone output store, never "
            "into the recording archive; publish a validated standalone run into the "
            "recording with `import`."
        )


def _provider_padding_record(provider: Any) -> dict[str, Any] | None:
    """The verified reader's padding report (None for a provider without one)."""

    record = getattr(provider, "padding_record", None)
    return dict(record()) if callable(record) else None


def _provider_cache_authentication(provider: Any) -> list[dict[str, Any]] | None:
    describe = getattr(provider, "describe", None)
    if not callable(describe):
        return None
    value = describe().get("cache_payload_authentication")
    return [dict(item) for item in value] if isinstance(value, (list, tuple)) else None


def _require_new_run(output_root: Any, run_name: str) -> None:
    if not is_valid_eye_geometry_run_name(run_name):
        raise EyeGeometryProducerError(f"Eye-geometry run name {run_name!r} is not canonical.")
    existing = None
    try:
        existing = output_root.get(eye_geometry_run_path(run_name))
    except Exception:
        existing = None
    if existing is not None:
        status = dict(getattr(existing, "attrs", {})).get(RUN_COMPLETION_STATUS_ATTR)
        message = f"{eye_geometry_run_path(run_name)} already exists (status {status!r})."
        if status != RUN_STATUS_COMPLETE:
            store = archive_path_of(output_root)
            location = (
                str(store.joinpath(*eye_geometry_run_path(run_name).split("/")))
                if store is not None
                else eye_geometry_run_path(run_name)
            )
            message += (
                " It is an unsealed run left by an interrupted or failed apply. This "
                "producer writes only standalone output stores, so it is not inside a "
                f"recording archive: remove the directory {location} by hand (for "
                "example `rm -r` on that path) and rerun, or choose a new run name."
            )
        raise EyeGeometryProducerError(message)


def write_eye_geometry_run(
    source: ResolvedEyeGeometrySource,
    *,
    output_root: Any,
    pixel_provider: Any,
    pixel_provider_record: Mapping[str, Any],
    recipe_id: str,
    run_name: str,
    workers: int = 1,
    compute_rows: int = DEFAULT_COMPUTE_ROWS,
    native_threads: int = 1,
    command: str | None = None,
    output_zarr_path: str | Path | None = None,
    gpu_compute_mode_probe: Any = None,
) -> dict[str, Any]:
    """Compute, write and seal one eye-geometry run; returns a summary.

    ``output_root`` is a standalone output store, never the recording archive
    (publish into the recording with :func:`import_eye_geometry_run`).
    ``pixel_provider_record`` (``build_pixel_provider_record``) states which
    provider the caller actually used and is sealed in the scientific
    identity; :func:`apply_eye_geometry_run` builds it from how it obtained
    the provider.  A ``verified_pixel_reader`` record is refused unless
    ``pixel_provider`` is exactly an ``EyeGeometryPixelReaderProvider`` (not a
    subclass) whose ``reader`` is exactly an ``EyeGeometryPixelReader``.
    ``workers > 1`` needs a filesystem source archive.  With a provider that
    offers ``scope_worker_spec`` (the verified pixel reader) and more than one
    digest scope, ``workers > 1`` reads each digest scope in its own worker
    process (see the module docstring); otherwise the driver reads pixels and
    workers only measure.  On any failure after the run group exists,
    including a digest mismatch in any scope or a worker process that dies,
    the run is marked ``failed`` (never sealed) and the error is re-raised.

    Scope workers reading through a GPU decoder (``GPU_DECODER_BACKENDS``)
    need the GPU in the Default (shared) compute mode: when
    ``gpu_compute_mode_probe`` (default :func:`probe_gpu_compute_mode`)
    reports another mode, the run is refused before its group is created;
    an unknown mode proceeds and is recorded in the summary's
    ``parallelism.gpu_shared_mode`` (never in the stored run).
    """

    recipe = registered_eye_geometry_recipe(recipe_id)
    if type(workers) is not int or workers < 1:
        raise EyeGeometryProducerError("workers must be a positive integer.")
    if type(compute_rows) is not int or compute_rows < 1:
        raise EyeGeometryProducerError("compute_rows must be a positive integer.")
    if workers > 1 and source.source_zarr_path is None:
        raise EyeGeometryProducerError("workers > 1 needs a filesystem source archive path.")
    provider = _require_provider(pixel_provider)
    try:
        provider_record = build_pixel_provider_record(
            pixel_provider_record.get("kind") if isinstance(pixel_provider_record, Mapping) else None,
            pixel_provider_record.get("factory") if isinstance(pixel_provider_record, Mapping) else None,
        )
    except ValueError as exc:
        raise EyeGeometryProducerError(f"pixel_provider_record refused: {exc}") from exc
    if not isinstance(pixel_provider_record, Mapping) or dict(pixel_provider_record) != provider_record:
        raise EyeGeometryProducerError("pixel_provider_record must be exactly {'kind', 'factory'}.")
    # Exact types, not isinstance: a subclass, or the real provider wrapped
    # around another reader, is not the verified pixel reader.
    if provider_record["kind"] == PIXEL_PROVIDER_KIND_VERIFIED_READER and (
        type(provider) is not EyeGeometryPixelReaderProvider
        or type(getattr(provider, "reader", None)) is not EyeGeometryPixelReader
    ):
        raise EyeGeometryProducerError(
            "A verified_pixel_reader record needs the verified pixel reader provider "
            "(exactly EyeGeometryPixelReaderProvider over an EyeGeometryPixelReader)."
        )
    _require_standalone_output(source, output_root)
    _require_new_run(output_root, run_name)
    row_count = int(source.row_count)
    ranges = require_comparison_row_ranges(provider.comparison_row_ranges(), row_count=row_count)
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
    parallelism = _provider_parallelism(provider, workers, len(ranges))
    gpu_shared_mode = _gpu_shared_mode_preflight(
        parallelism, _provider_decode_backend(provider), gpu_compute_mode_probe
    )
    if gpu_shared_mode["decision"] == "refuse":
        raise EyeGeometryProducerError(gpu_shared_mode["message"])
    mode = parallelism["pixel_read_mode"]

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

        def _record_write(block: _WriteBlock) -> None:
            write_start = time.perf_counter()
            _write_block(run, block, offsets)
            timings["write_seconds"] += time.perf_counter() - write_start
            written_blocks.append((block.start, block.stop))

        def finish(block: _WriteBlock) -> None:
            if block.submitted_all and block.pending == 0:
                _record_write(block)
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

        received_digests: list[str] | None = None
        if mode == PIXEL_READ_MODE_DIGEST_SCOPE_WORKERS:
            received_digests = _write_scope_parallel(
                provider,
                source,
                ranges=ranges,
                processes=int(parallelism["effective_pixel_read_processes"]),
                recipe_id=recipe.recipe_id,
                compute_rows=compute_rows,
                native_threads=native_threads,
                writer=_OrderedBlockWriter(row_count, write_rows, _record_write),
                timings=timings,
                gpu_decoders=bool(gpu_shared_mode["required"]),
            )
        elif workers == 1:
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
        _check_consumed_digests(inputs, ranges, hasher.digests if received_digests is None else received_digests)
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
            pixel_provider=provider_record,
        )
        version = fisheye_version()
        params = {
            "recipe_id": recipe.recipe_id,
            "recipe_sha256": recipe.digest,
            "output_mode": "standalone_output_store",
            "source_archive": str(source.source_zarr_path) if source.source_zarr_path else None,
            "output_archive": str(Path(output_zarr_path).expanduser().resolve()) if output_zarr_path else None,
            "subject_mask_bundle_id": source.subject_mask_bundle_id,
            "compute_rows": int(compute_rows),
            "write_row_block": int(write_rows),
            "workers": int(workers),
            "pixel_read_mode": mode,
            "pixel_read_processes": int(parallelism["effective_pixel_read_processes"]),
            "native_threads": int(native_threads),
            "mask_encoding": source.mask_encoding,
            "decode_backend": pixel_source["decode_backend"],
            # How the bytes of any flat ROI cache the rows came from were
            # authenticated (payload SHA-256, or the digest scope when the
            # cache manifest records none); see eye_geometry_pixel_source.
            "pixel_cache_payload_authentication": _provider_cache_authentication(provider),
            # Execution / pixel-source provenance, report only: rows whose
            # out-of-frame (geometric) padding decoded non-zero.  Not part of
            # the scientific identity or the recipe; nothing is refused on it.
            "pixel_padding": _provider_padding_record(provider),
        }
        run_provenance = build_writer_run_provenance(
            command=command or (" ".join(sys.argv) if sys.argv else "eye_geometry_runs"),
            params=params,
            input_run_ids={REFINED_RUNS_PARENT: source.refined_run_name},
            git_timeout_seconds=PRODUCING_CODE_GIT_TIMEOUT_SECONDS,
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
        "pixel_provider_record": dict(provider_record),
        "manifest_sha256": manifest_digest,
        "success_rows": success_counts,
        "write_blocks": written_blocks,
        "duration_seconds": duration,
        "rows_per_second": row_count / duration if duration > 0 else None,
        "timings": timings,
        # Report only: execution-resource facts, not stored in the run.
        "parallelism": {**parallelism, "gpu_shared_mode": gpu_shared_mode},
        **params,
    }


def _write_scope_parallel(
    provider: Any,
    source: ResolvedEyeGeometrySource,
    *,
    ranges: Sequence[tuple[int, int]],
    processes: int,
    recipe_id: str,
    compute_rows: int,
    native_threads: int,
    writer: _OrderedBlockWriter,
    timings: dict[str, float],
    gpu_decoders: bool = False,
) -> list[str]:
    """Read and measure each digest scope in its own worker; write in row order.

    Returns the per-scope SHA-256 of the pixels the workers measured, in
    scope order, for ``_check_consumed_digests``.  Scopes are submitted in
    row order and at most ``2 x processes`` are submitted or held unmerged
    at once; outcomes are merged (``adopt_scope_outcome``) and written in
    scope order.  The first failure raises; scopes not yet started are
    cancelled.  A worker failing with an unavailable-CUDA-device error, or
    (with ``gpu_decoders``: each worker opens a GPU decoder) a worker process
    that dies, is re-raised as :class:`EyeGeometryProducerError` naming the
    likely cause (a GPU not in the shared compute mode) and its remedies, the
    original exception chained.
    """

    gpu_hint = (
        " Likely cause: the GPU is not in the Default (shared) compute mode, so only one "
        "worker process could open a decoder on it (CUDA_ERROR_DEVICE_UNAVAILABLE). "
        + _GPU_SHARED_MODE_REMEDIES
    )

    spec = provider.scope_worker_spec()
    scopes = tuple(spec["scopes"])
    if [(int(scope.row_start), int(scope.row_stop)) for scope in scopes] != [tuple(r) for r in ranges]:
        raise EyeGeometryProducerError("The provider's worker scopes differ from its comparison ranges.")
    window = 2 * int(processes)
    received: list[str] = []
    started = time.perf_counter()
    pool = ProcessPoolExecutor(
        max_workers=int(processes),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_scope_worker,
        initargs=(
            str(source.source_zarr_path),
            source.refined_run_path,
            tuple(source.eye_channel_indices),
            (int(source.row_count), *source.roi_shape_hw),
            source.mask_encoding,
            recipe_id,
            int(native_threads),
            spec,
            int(compute_rows),
        ),
    )
    try:
        submitted: dict[int, Future] = {}
        ready: dict[int, dict[str, Any]] = {}
        next_submit = next_merge = 0
        while next_merge < len(scopes):
            while next_submit < len(scopes) and next_submit - next_merge < window:
                submitted[next_submit] = pool.submit(_measure_scope_in_worker, next_submit)
                next_submit += 1
            done, _ = wait(tuple(submitted.values()), return_when=FIRST_COMPLETED)
            for index in [index for index, future in submitted.items() if future in done]:
                try:
                    ready[index] = submitted.pop(index).result()
                except BrokenProcessPool as exc:
                    raise EyeGeometryProducerError(
                        f"A pixel worker process died while digest scope {index} was in flight; "
                        "no scope it held was verified." + (gpu_hint if gpu_decoders else "")
                    ) from exc
                except Exception as exc:
                    if _looks_like_cuda_device_unavailable(exc):
                        raise EyeGeometryProducerError(
                            f"A pixel worker could not use the GPU while reading digest scope {index} "
                            f"({type(exc).__name__}: {exc})." + gpu_hint
                        ) from exc
                    raise
            while next_merge in ready:
                outcome = ready.pop(next_merge)
                scope = scopes[next_merge]
                if (outcome["index"], outcome["row_start"], outcome["row_stop"]) != (
                    next_merge,
                    int(scope.row_start),
                    int(scope.row_stop),
                ):
                    raise EyeGeometryProducerError(f"Worker returned another scope for scope {next_merge}.")
                provider.adopt_scope_outcome(outcome["reader_outcome"])
                received.append(str(outcome["received_pixels_sha256"]))
                for key in ("pixel_read_seconds", "measure_seconds"):
                    timings[key] += float(outcome["timings"][key])
                writer.add(outcome["row_start"], outcome["row_stop"], outcome["values"])
                next_merge += 1
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    writer.finish()
    timings["scope_workers_wall_seconds"] = time.perf_counter() - started
    return received


# ---------------------------------------------------------------------------
# Plan / apply
# ---------------------------------------------------------------------------


def _paths_overlap(left: Path, right: Path) -> bool:
    left, right = Path(left).expanduser().resolve(), Path(right).expanduser().resolve()
    return left == right or left in right.parents or right in left.parents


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
    subject_mask_bundle_id: str,
    output_zarr_path: str | Path,
    allow_inactive_subject_mask_bundle: bool = False,
    assignment_keypoint_rebinding_run_id: str | None = None,
    compute_rows: int = DEFAULT_COMPUTE_ROWS,
    workers: int = 1,
    pixel_reader_options: Mapping[str, Any] | None = None,
    gpu_compute_mode_probe: Any = None,
) -> tuple[dict[str, Any], ResolvedEyeGeometrySource]:
    """Resolve and estimate.  With ``pixel_reader_options`` (the default reader
    provider), also open the verified pixel reader from metadata (no pixels,
    no cache payload hash; whether each cache manifest records a payload
    SHA-256 is read, so plan and apply agree) and refuse a run with any
    unservable row.  ``plan["parallelism"]["gpu_shared_mode"]`` reports
    whether per-scope workers need a shared-mode GPU, what
    ``gpu_compute_mode_probe`` observed and the decision apply will take."""

    source_path = Path(source_zarr_path).expanduser().resolve()
    if output_zarr_path is None:
        raise EyeGeometryProducerError(
            "output_zarr_path (a standalone output store) is required; the producer never "
            "writes into the recording archive (publish with `import`)."
        )
    output_path = Path(output_zarr_path).expanduser().resolve()
    if _paths_overlap(source_path, output_path):
        raise EyeGeometryProducerError(
            "output_zarr_path must be a standalone store outside the source archive (and not "
            "contain it); publish into the recording with `import`."
        )
    recipe = registered_eye_geometry_recipe(recipe_id)
    if not is_valid_eye_geometry_run_name(run_name):
        raise EyeGeometryProducerError(f"Eye-geometry run name {run_name!r} is not canonical.")
    source_root = open_zarr_root(source_path, mode="r")
    source = resolve_eye_geometry_producer_source(
        source_root,
        source_zarr_path=source_path,
        subject_mask_bundle_id=subject_mask_bundle_id,
        allow_inactive_subject_mask_bundle=allow_inactive_subject_mask_bundle,
        assignment_keypoint_rebinding_run_id=assignment_keypoint_rebinding_run_id,
    )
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
        "output_mode": "standalone_output_store",
        "output_archive": str(output_path),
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
        "pixel_provider": "custom" if pixel_reader_options is None else "verified_pixel_reader",
        "pixels_unavailable_policy": PIXELS_UNAVAILABLE_POLICY,
    }
    if pixel_reader_options is None:
        plan["parallelism"] = {
            **_pixel_read_parallelism(int(workers), None, False),
            "note": (
                "Custom pixel provider: apply reads per digest scope only if the provider offers "
                "scope_worker_spec; otherwise the driver reads and workers only measure."
            ),
            "gpu_shared_mode": {
                "requirement": "Default (shared) GPU compute mode for per-scope decoders",
                "required": None,
                "decision": "evaluated_at_apply",
                "reason": "The pixel read mode of a custom provider is known only at apply.",
                "observation": None,
                "message": None,
            },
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
                    "cache_payload_authentication",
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
            # Geometry only (plan reads no pixels): the rows on which apply and
            # verify-pixels count non-zero decoded padding.
            plan["pixel_source"]["rows_with_out_of_frame_padding"] = (
                reader.rows_with_out_of_frame_padding()
            )
            plan["pixel_source"]["largest_digest_scope_rows"] = max(
                int(scope["row_stop"]) - int(scope["row_start"]) for scope in description["scopes"]
            )
            parallelism = _pixel_read_parallelism(int(workers), len(description["scopes"]), True)
            # Reported, not refused, here: apply refuses (before creating any
            # output) when the decision is "refuse".
            parallelism["gpu_shared_mode"] = _gpu_shared_mode_preflight(
                parallelism, description["decode_backend"], gpu_compute_mode_probe
            )
            plan["parallelism"] = parallelism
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
    acquisition_crop_reader_factory: Any = None,
    max_block_rows: int = DEFAULT_MAX_BLOCK_ROWS,
) -> dict[str, Any]:
    """Options of the verified pixel reader used when no provider is given.

    ``acquisition_crop_reader_factory`` None is ``CropImageSource``'s own
    PyNvVC reader (production).  An injected factory (tests) must declare its
    ``decode_backend`` and, for ``workers > 1``, be importable by name so
    spawned workers can open it.
    """

    return {
        "flat_roi_cache_manifests": tuple(Path(p).expanduser().resolve() for p in flat_roi_cache_manifests),
        "discover_inference_caches": bool(discover_inference_caches),
        "acquisition_crop_reader_factory": acquisition_crop_reader_factory,
        "max_block_rows": int(max_block_rows),
    }


def apply_eye_geometry_run(
    source_zarr_path: str | Path,
    *,
    run_name: str,
    recipe_id: str,
    subject_mask_bundle_id: str,
    output_zarr_path: str | Path,
    pixel_provider_factory: Any = None,
    pixel_reader_options: Mapping[str, Any] | None = None,
    allow_inactive_subject_mask_bundle: bool = False,
    assignment_keypoint_rebinding_run_id: str | None = None,
    compute_rows: int = DEFAULT_COMPUTE_ROWS,
    workers: int = 1,
    native_threads: int = 1,
    command: str | None = None,
    gpu_compute_mode_probe: Any = None,
) -> dict[str, Any]:
    """Plan, then write the run into a standalone output store.

    ``pixel_provider_factory`` is a callable or a ``"module:factory"`` string
    (the command line's ``--pixel-provider``), which apply loads itself.  The
    run's sealed ``pixel_provider`` record states what apply used: the
    verified pixel reader it built itself, or a custom factory named by its
    ``module:factory`` string (or, for a callable, the stated placeholder
    ``python_callable_not_named``).

    Without ``pixel_provider_factory`` the verified pixel reader is used
    (``pixel_reader_options``, see :func:`default_pixel_reader_options`), and a
    run with any unservable row is refused at plan time.  The provider is
    built before the output store is opened, so a refusal writes nothing.
    Publish the validated run into the recording with
    :func:`import_eye_geometry_run`.

    Pre-flight: when per-scope workers would each open a GPU decoder
    (``digest_scope_workers`` with a GPU decode backend) and
    ``gpu_compute_mode_probe`` (default :func:`probe_gpu_compute_mode`, run
    at most once per apply) reports a GPU not in the Default (shared)
    compute mode, apply refuses before the output store is opened.  An
    unknown mode proceeds; the observation is in the report's
    ``parallelism.gpu_shared_mode``.
    """

    probe = _memoized_gpu_probe(gpu_compute_mode_probe)

    if pixel_provider_factory is not None and pixel_reader_options is not None:
        raise EyeGeometryProducerError("pixel_reader_options apply only to the default reader provider.")
    if pixel_provider_factory is None:
        options = dict(pixel_reader_options or default_pixel_reader_options())
        pixel_provider_factory = eye_geometry_pixel_reader_provider_factory(**options)
        provider_record = build_pixel_provider_record(PIXEL_PROVIDER_KIND_VERIFIED_READER)
    elif isinstance(pixel_provider_factory, str):
        options = None
        spec = pixel_provider_factory
        pixel_provider_factory = _load_provider_factory(spec)
        try:
            provider_record = build_pixel_provider_record(PIXEL_PROVIDER_KIND_CUSTOM, spec)
        except ValueError as exc:
            raise EyeGeometryProducerError(f"--pixel-provider {spec!r} refused: {exc}") from exc
    else:
        options = None
        provider_record = build_pixel_provider_record(
            PIXEL_PROVIDER_KIND_CUSTOM, PIXEL_PROVIDER_FACTORY_PYTHON_CALLABLE
        )
    plan, source = _plan(
        source_zarr_path,
        run_name=run_name,
        recipe_id=recipe_id,
        subject_mask_bundle_id=subject_mask_bundle_id,
        allow_inactive_subject_mask_bundle=allow_inactive_subject_mask_bundle,
        assignment_keypoint_rebinding_run_id=assignment_keypoint_rebinding_run_id,
        output_zarr_path=output_zarr_path,
        compute_rows=compute_rows,
        workers=workers,
        pixel_reader_options=options,
        gpu_compute_mode_probe=probe,
    )
    provider = pixel_provider_factory(_provider_context(source))
    try:
        ranges = require_comparison_row_ranges(
            _require_provider(provider).comparison_row_ranges(), row_count=int(source.row_count)
        )
        parallelism = _provider_parallelism(provider, workers, len(ranges))
        gpu_shared_mode = _gpu_shared_mode_preflight(parallelism, _provider_decode_backend(provider), probe)
        plan["parallelism"] = {**plan.get("parallelism", {}), **parallelism, "gpu_shared_mode": gpu_shared_mode}
        if gpu_shared_mode["decision"] == "refuse":
            raise EyeGeometryProducerError(gpu_shared_mode["message"])
        output_root = open_zarr_root(Path(plan["output_archive"]), mode="a")
        summary = write_eye_geometry_run(
            source,
            output_root=output_root,
            pixel_provider=provider,
            pixel_provider_record=provider_record,
            recipe_id=recipe_id,
            run_name=run_name,
            workers=workers,
            compute_rows=compute_rows,
            native_threads=native_threads,
            command=command,
            output_zarr_path=plan["output_archive"],
            gpu_compute_mode_probe=probe,
        )
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    return {"plan": plan, **summary}


# ---------------------------------------------------------------------------
# verify-pixels: serve every row through the reader, write nothing
# ---------------------------------------------------------------------------


def _require_report_path_outside_stores(report_path: Path, *stores: Path) -> Path:
    path = Path(report_path).expanduser().resolve()
    for store in stores:
        if _paths_overlap(path, store):
            raise EyeGeometryProducerError(f"Report path {path} is inside or contains store {store}.")
    for ancestor in (path, *path.parents):
        if ancestor.suffix == ".zarr" or (ancestor != path and (ancestor / "zarr.json").is_file()):
            raise EyeGeometryProducerError(f"Report path {path} is inside a Zarr store ({ancestor}).")
    return path


def _write_report(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def verify_eye_geometry_pixels(
    source_zarr_path: str | Path,
    *,
    subject_mask_bundle_id: str,
    allow_inactive_subject_mask_bundle: bool = False,
    assignment_keypoint_rebinding_run_id: str | None = None,
    pixel_reader_options: Mapping[str, Any] | None = None,
    block_rows: int | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Serve every row through the verified pixel reader; write nothing.

    Opens the reader exactly as apply does (same factory and options,
    payload SHA-256 of every cache that records one verified), serves each
    digest scope's rows once in order, and reports per scope the recorded
    and consumed digest, whether they match, and the time taken.  A mismatch
    in one scope is reported and the next scope is still read.  Nothing is
    written except, when ``report_path`` is given, a JSON report at a path
    outside any Zarr store.  Use it before a long apply when one digest scope
    covers all rows, where a decode mismatch would otherwise surface only
    after the whole run is measured.
    """

    source_path = Path(source_zarr_path).expanduser().resolve()
    report = None
    if report_path is not None:
        report = _require_report_path_outside_stores(Path(report_path), source_path)
    options = dict(pixel_reader_options or default_pixel_reader_options())
    source_root = open_zarr_root(source_path, mode="r")
    source = resolve_eye_geometry_producer_source(
        source_root,
        source_zarr_path=source_path,
        subject_mask_bundle_id=subject_mask_bundle_id,
        allow_inactive_subject_mask_bundle=allow_inactive_subject_mask_bundle,
        assignment_keypoint_rebinding_run_id=assignment_keypoint_rebinding_run_id,
    )
    provider = eye_geometry_pixel_reader_provider_factory(**options)(_provider_context(source))
    reader = provider.reader
    started = time.perf_counter()
    try:
        block = min(int(block_rows or reader.max_block_rows), reader.max_block_rows)
        if block < 1:
            raise EyeGeometryProducerError("block_rows must be a positive integer.")
        description = reader.describe()
        scopes: list[dict[str, Any]] = []
        for position, scope in enumerate(reader.scopes):
            scope_started = time.perf_counter()
            error: str | None = None
            try:
                for start in range(scope.row_start, scope.row_stop, block):
                    reader.read_rows(start, min(scope.row_stop, start + block))
            except EyeGeometryPixelVerificationError as exc:
                error = f"{type(exc).__name__}: {exc}"
            seconds = time.perf_counter() - scope_started
            status = reader.scope_status()[position]
            scopes.append(
                {
                    **status,
                    "trace": scope.trace,
                    "traced": scope.traced,
                    "seconds": seconds,
                    "rows_per_second": (status["rows_served"] / seconds) if seconds > 0 else None,
                    "error": error,
                }
            )
        padding = reader.padding_record()
    finally:
        provider.close()
    failed = [scope for scope in scopes if scope["error"] is not None or scope["matches"] is False]
    unverifiable = [scope for scope in scopes if scope["recorded_pixels_sha256"] is None]
    result = {
        "status": "mismatch" if failed else ("unverifiable_scopes" if unverifiable else "verified"),
        "writes": [str(report)] if report is not None else [],
        "source_archive": str(source_path),
        "refined_run_path": source.refined_run_path,
        "subject_mask_bundle_id": source.subject_mask_bundle_id,
        "row_count": int(reader.row_count),
        "block_rows": int(block),
        "pixel_source": {
            key: description[key]
            for key in (
                "pixel_crop_run",
                "pixel_contract_name",
                "pixel_source_kind",
                "decode_backend",
                "unverified_reason",
                "flat_roi_cache_manifest",
                "cache_payload_authentication",
            )
        },
        "scopes": scopes,
        "failed_scope_count": len(failed),
        "unverifiable_scope_count": len(unverifiable),
        # Report only: rows whose out-of-frame (geometric) padding decoded non-zero.
        "pixel_padding": padding,
        "total_seconds": time.perf_counter() - started,
    }
    if report is not None:
        _write_report(report, result)
    return result


# ---------------------------------------------------------------------------
# import: publish a validated standalone run into the recording archive
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ImportPaths:
    source: Path
    standalone: Path
    run_name: str
    run_path: str
    local_run: Path
    target_run: Path


def _import_paths(source_zarr_path: str | Path, standalone_zarr_path: str | Path, run_name: str) -> _ImportPaths:
    if not is_valid_eye_geometry_run_name(run_name):
        raise EyeGeometryImportError(f"Eye-geometry run name {run_name!r} is not canonical.")
    source = Path(source_zarr_path).expanduser().resolve()
    standalone = Path(standalone_zarr_path).expanduser().resolve()
    for label, path in (("Recording archive", source), ("Standalone store", standalone)):
        if not path.is_dir():
            raise FileNotFoundError(f"{label} not found: {path}")
    if _paths_overlap(source, standalone):
        raise EyeGeometryImportError(
            "The standalone store and the recording archive must be distinct, non-nested stores."
        )
    run_path = eye_geometry_run_path(run_name)
    local_run = standalone.joinpath(*run_path.split("/"))
    if not local_run.is_dir() or local_run.is_symlink():
        raise EyeGeometryImportError(f"Standalone run {local_run} does not exist.")
    links = [path for path in local_run.rglob("*") if path.is_symlink()]
    if links:
        raise EyeGeometryImportError(f"Standalone run {local_run} contains symbolic links: {links[:3]}.")
    return _ImportPaths(
        source=source,
        standalone=standalone,
        run_name=run_name,
        run_path=run_path,
        local_run=local_run,
        target_run=source.joinpath(*run_path.split("/")),
    )


def _target_presence(paths: _ImportPaths) -> list[str]:
    """Where the target run name is already present (disk, direct or consolidated view)."""

    found: list[str] = []
    if paths.target_run.exists() or paths.target_run.is_symlink():
        found.append(f"directory {paths.target_run}")
    for consolidated in (False, True):
        try:
            root = open_zarr_root(paths.source, mode="r", use_consolidated=consolidated)
        except Exception:
            if consolidated:
                continue  # no consolidated metadata generation yet
            raise
        try:
            node = root.get(paths.run_path)
        except Exception:
            node = None
        if node is not None:
            found.append("consolidated metadata" if consolidated else "direct metadata")
    return found


def _validate_standalone_for_import(paths: _ImportPaths) -> tuple[tuple[Any, ...], Any, dict[str, Any] | None]:
    """Full validation of the standalone run against the recording, bytes pinned.

    Returns ``(issues, inventory, authority)``; the inventory (every file's
    path, size and SHA-256) is taken before and after the validation and
    must not change in between.
    """

    before = tree_inventory(paths.local_run, hash_content=True)
    source_root = open_zarr_root(paths.source, mode="r")
    standalone_root = open_zarr_root(paths.standalone, mode="r")
    issues: tuple[Any, ...] = ()
    authority: dict[str, Any] | None = None
    try:
        authority = build_eye_geometry_run_authority(
            standalone_root, paths.run_name, source_root=source_root
        )
    except EyeGeometryRunContractError as exc:
        issues = tuple(exc.issues)
    after = tree_inventory(paths.local_run, hash_content=True)
    if before != after:
        raise EyeGeometryImportError("The standalone run changed while it was being validated.")
    return issues, before, authority


def _issue_summary(issues: Sequence[Any]) -> str:
    codes = sorted({str(getattr(issue, "code", issue)) for issue in issues})
    first = getattr(issues[0], "message", "") if issues else ""
    return f"{', '.join(codes)} (first: {first})"


def plan_eye_geometry_run_import(
    source_zarr_path: str | Path,
    *,
    standalone_zarr_path: str | Path,
    run_name: str,
) -> dict[str, Any]:
    """Describe the import of a standalone run into a recording; writes nothing.

    Fully validates the standalone run against the recording (as apply will
    before copying) and refuses an existing target name.
    """

    paths = _import_paths(source_zarr_path, standalone_zarr_path, run_name)
    present = _target_presence(paths)
    if present:
        raise EyeGeometryImportError(
            f"{paths.run_path} already exists in {paths.source} ({', '.join(present)}); an "
            "import never replaces a run. Choose another run name."
        )
    issues, inventory, authority = _validate_standalone_for_import(paths)
    if issues or authority is None:
        raise EyeGeometryImportError(
            f"Standalone run {paths.local_run} does not validate against recording "
            f"{paths.source}: {_issue_summary(issues)}."
        )
    direct = open_zarr_root(paths.source, mode="r")
    missing_parents = [
        path for path in ("analysis", EYE_GEOMETRY_RUNS_PARENT) if direct.get(path) is None
    ]
    execution = authority["source_contract_attrs"]["eye_geometry_execution"]
    return {
        "status": "import_planned",
        "mutates_archive": False,
        "source_archive": str(paths.source),
        "standalone_archive": str(paths.standalone),
        "run_name": paths.run_name,
        "run_path": paths.run_path,
        "standalone_run_path": str(paths.local_run),
        "target_run_path": str(paths.target_run),
        "file_count": len(inventory.files),
        "physical_bytes": inventory.physical_bytes,
        "content_sha256": inventory.content_sha256,
        "candidate_status": authority["candidate_status"],
        "pixels_verified": authority["pixels_verified"],
        "pixel_provider": dict(authority["pixel_provider"]),
        "run_manifest_sha256": authority["run_manifest"]["record_sha256"],
        "authority_sha256": authority["record_sha256"],
        "producing_commit": execution["producing_commit"],
        "producing_commit_dirty": execution["producing_commit_dirty"],
        "parent_groups_to_create": missing_parents,
        "apply_writes": [
            *[f"{path} (empty runs-parent group)" for path in missing_parents],
            f"{paths.run_path} (byte-identical SHA-256-verified copy, published by atomic rename)",
            "zarr.json at the archive root (consolidated metadata; final visibility step)",
        ],
        "selectors_touched": [],
        "registry_touched": False,
        "publication_lock": str(archive_metadata_publication_lock_path(paths.source)),
    }


def _remove_created_empty_parents(source: Path, created: Sequence[str]) -> list[str]:
    """Undo runs-parent groups this import created, when nothing else is in them."""

    allowed_attrs = {COMPLETION_EPOCH_ATTR, PALETTE_STORE_EPOCH_ATTR}
    removed: list[str] = []
    with archive_metadata_publication_lock(source):
        for relative in sorted(created, key=lambda item: item.count("/"), reverse=True):
            directory = source.joinpath(*relative.split("/"))
            if not directory.is_dir() or sorted(p.name for p in directory.iterdir()) != ["zarr.json"]:
                continue
            try:
                document = json.loads((directory / "zarr.json").read_text())
            except (OSError, ValueError):
                continue
            if document.get("node_type") != "group" or not set(document.get("attributes") or {}) <= allowed_attrs:
                continue
            (directory / "zarr.json").unlink()
            directory.rmdir()
            removed.append(relative)
    return removed


def import_eye_geometry_run(
    source_zarr_path: str | Path,
    *,
    standalone_zarr_path: str | Path,
    run_name: str,
    copy_backend: str = "python",
) -> dict[str, Any]:
    """Publish one validated standalone run into the recording archive.

    The run becomes an immutable, selector-ineligible candidate at
    ``analysis/eye_geometry_runs/<run_name>``; no ``latest``, selector or
    registry entry is touched.  Through :func:`atomic_publish_run_group`,
    under the archive metadata publication lock:

    1. the standalone run is fully re-validated against the recording
       (``source_root`` = the recording) and its bytes are pinned by SHA-256;
    2. the target name must not exist; the run is copied to a hidden sibling
       and every file's SHA-256 is compared with the standalone run's; the
       hidden copy must be byte-identical to the validated bytes;
    3. an atomic rename makes it a child of ``analysis/eye_geometry_runs``;
    4. the archive root is consolidated (the final visibility step), the
       subtree's direct and consolidated declarations are compared, and the
       imported run is validated from the archive root alone in both views;
       both authorities must equal the standalone run's.

    A failure before the rename leaves the archive unchanged (runs-parent
    groups this call created are removed again).  A failure after it leaves
    the publisher's failed, selector-ineligible tombstone at the target name
    (consistent in both metadata views); the contract validator refuses it
    and a new run name is required.
    """

    paths = _import_paths(source_zarr_path, standalone_zarr_path, run_name)
    present = _target_presence(paths)
    if present:
        raise EyeGeometryImportError(
            f"{paths.run_path} already exists in {paths.source} ({', '.join(present)}); an "
            "import never replaces a run. Choose another run name."
        )
    direct_before = open_zarr_root(paths.source, mode="r")
    created_parents = [
        path for path in ("analysis", EYE_GEOMETRY_RUNS_PARENT) if direct_before.get(path) is None
    ]
    state: dict[str, Any] = {}
    selector_names = ("latest", RUN_LATEST_COMPLETE_ATTR, AUTHORITATIVE_RUN_ATTR)

    def byte_identical(path: Path) -> dict[str, Any]:
        inventory = tree_inventory(path, hash_content=True)
        expected = state.get("inventory")
        same = (
            expected is not None
            and inventory.files == expected.files
            and inventory.content_sha256 == expected.content_sha256
        )
        return {
            "valid": bool(same),
            "check": "byte_identical_to_validated_standalone_run",
            "content_sha256": inventory.content_sha256,
            "file_count": len(inventory.files),
        }

    def validate_run(path: Path) -> dict[str, Any]:
        path = Path(path)
        if path.resolve() == paths.local_run.resolve():
            issues, inventory, authority = _validate_standalone_for_import(paths)
            state.update(inventory=inventory, authority=authority, local_issues=issues)
            return {
                "valid": not issues and authority is not None,
                "check": "full_contract_validation_against_recording",
                "issues": [issue.as_manifest() for issue in issues],
                "content_sha256": inventory.content_sha256,
                "authority_sha256": None if authority is None else authority["record_sha256"],
            }
        # The hidden sibling and the renamed target: the bytes must be the
        # validated standalone bytes (nothing is written into the run after
        # the copy).  The full validation from the archive root follows the
        # root consolidation (finalize_visibility).
        return byte_identical(path)

    def prepare_parents(root: Any) -> tuple[Any, ...]:
        parent = require_eye_geometry_runs_parent(root)
        if "parent_attrs" not in state:
            state["parent_attrs"] = json.loads(json.dumps(dict(parent.attrs), default=str))
        return (parent,)

    def require_parent_unchanged(parent: Any, label: str) -> None:
        attrs = json.loads(json.dumps(dict(parent.attrs), default=str))
        if attrs != state["parent_attrs"] or any(attrs.get(name) == paths.run_name for name in selector_names):
            raise RuntimeError(f"{label} analysis/eye_geometry_runs selectors or attrs changed during import.")

    def complete_run(_root: Any, parent: Any, run: Any) -> None:
        # The run was sealed complete in the standalone store; nothing is written.
        attrs = dict(run.attrs)
        if attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE or attrs.get("stage_selector_eligible") is not False:
            raise RuntimeError("Imported eye-geometry run is not a complete selector-ineligible candidate.")
        require_parent_unchanged(parent, "Direct")

    def verify_pointers(root: Any) -> None:
        require_parent_unchanged(root[EYE_GEOMETRY_RUNS_PARENT], "Direct")

    def finalize_visibility(_root: Any, _parent: Any, _run: Any) -> None:
        consolidate_metadata_capture_expected_warnings(paths.source)
        receipt = validate_direct_consolidated_subtree(paths.source, subtree_path=paths.run_path)
        authorities: dict[str, Any] = {}
        for label, consolidated in (("direct", False), ("consolidated", True)):
            view = open_zarr_root(paths.source, mode="r", use_consolidated=consolidated)
            require_parent_unchanged(view[EYE_GEOMETRY_RUNS_PARENT], label.capitalize())
            try:
                # The archive root alone: the run and its sources in one root.
                authorities[label] = build_eye_geometry_run_authority(view, paths.run_name)
            except EyeGeometryRunContractError as exc:
                raise RuntimeError(
                    f"Imported run does not validate from the archive root ({label} view): "
                    f"{_issue_summary(exc.issues)}."
                ) from exc
        if authorities["direct"] != authorities["consolidated"]:
            raise RuntimeError("Imported run's direct and consolidated authorities differ.")
        if authorities["direct"] != state.get("authority"):
            raise RuntimeError("Imported run's authority differs from the validated standalone run's.")
        state["metadata_receipt"] = receipt
        state["archive_authority"] = authorities["direct"]

    def repair_failed_publication_visibility(target_run_path: Path) -> None:
        if Path(target_run_path).resolve() != paths.target_run.resolve():
            raise RuntimeError("Eye-geometry import repair received an unexpected target.")
        consolidate_metadata_capture_expected_warnings(paths.source)

    try:
        publication = atomic_publish_run_group(
            AtomicRunPublishSpec(
                source_zarr=paths.source,
                local_run_path=paths.local_run,
                target_run_path=paths.target_run,
                run_name=paths.run_name,
                lock_suffix=_IMPORT_LOCK_SUFFIX,
                publish_schema_id=EYE_GEOMETRY_IMPORT_PUBLISH_SCHEMA_ID,
                policy=(
                    "validated_standalone_run_sha256_verified_copy_atomic_rename_"
                    "then_root_consolidation_then_archive_root_validation"
                ),
                rollback_policy="retain_failed_public_tombstone_leave_parent_selectors_untouched",
                content_checksum=True,
                # The sealed run's attrs are a closed inventory: the operational
                # receipt is returned, never written into the run.
                persist_run_receipt=False,
                publication_owner_attr=EYE_GEOMETRY_OWNER_ATTR,
            ),
            copy_backend=copy_backend,
            validate_run=validate_run,
            prepare_parents=prepare_parents,
            complete_run=complete_run,
            verify_pointers=verify_pointers,
            activate_run=finalize_visibility,
            repair_failed_publication_visibility=repair_failed_publication_visibility,
            accept_persisted_activation_on_callback_error=False,
            payload_metadata={"standalone_archive": str(paths.standalone)},
        )
    except BaseException as exc:
        if not (paths.target_run.exists() or paths.target_run.is_symlink()) and created_parents:
            _remove_created_empty_parents(paths.source, created_parents)
        if state.get("local_issues") or ("inventory" in state and state.get("authority") is None):
            raise EyeGeometryImportError(
                f"Standalone run {paths.local_run} does not validate against recording "
                f"{paths.source}: {_issue_summary(state.get('local_issues') or ())}."
            ) from exc
        raise
    final = byte_identical(paths.target_run)
    if not final["valid"]:
        raise EyeGeometryImportError("Imported run bytes differ from the validated standalone run.")
    authority = state["archive_authority"]
    receipt = state["metadata_receipt"]
    return {
        "status": "imported",
        "source_archive": str(paths.source),
        "standalone_archive": str(paths.standalone),
        "run_name": paths.run_name,
        "run_path": paths.run_path,
        "target_run_path": str(paths.target_run),
        "content_sha256": final["content_sha256"],
        "file_count": final["file_count"],
        "candidate_status": authority["candidate_status"],
        "pixels_verified": authority["pixels_verified"],
        "pixel_provider": dict(authority["pixel_provider"]),
        "authority_sha256": authority["record_sha256"],
        "selector_eligible": False,
        "selectors_touched": [],
        "registry_touched": False,
        "direct_consolidated_metadata": {
            "array_count": receipt.array_count,
            "declarations_sha256": receipt.declarations_sha256,
        },
        "publication": publication,
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fisheye.analysis.eye_geometry_runs",
        description=(
            "Verify pixels, plan, apply (into a standalone store), validate or import "
            "analysis/eye_geometry_runs/<run> (moment-equivalent eye ellipses: darkness-weighted "
            "second-order image moments of refined eye-mask pixels, not a fit to the outline). "
            "Runs are selector-ineligible candidates."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def selection(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("zarr_path", type=Path, help="Source recording analysis archive (read-only).")
        sub.add_argument(
            "--subject-mask-bundle-id",
            required=True,
            help="Resolve the refined run through this subject-mask bundle (the only route).",
        )
        sub.add_argument("--allow-inactive-subject-mask-bundle", action="store_true")
        sub.add_argument("--assignment-keypoint-rebinding-run")
        sub.add_argument("--json", action="store_true")

    def reader(sub: argparse.ArgumentParser) -> None:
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

    def common(sub: argparse.ArgumentParser) -> None:
        selection(sub)
        sub.add_argument("--run-name", required=True, help="eye_geometry_YYYY-MM-DD_HH-MM-SS[_<8 hex>]")
        sub.add_argument("--recipe-id", required=True, help="A registered eye-geometry recipe id.")
        sub.add_argument(
            "--output-zarr",
            type=Path,
            required=True,
            help="Standalone output store (created if absent; never the recording archive).",
        )
        sub.add_argument("--compute-rows", type=int, default=DEFAULT_COMPUTE_ROWS)
        sub.add_argument(
            "--workers",
            type=int,
            default=1,
            help=(
                "Worker processes.  With the default reader and several digest scopes (one per "
                "clip) each worker reads whole scopes with its own GPU decoder; a single scope "
                "is read serially by the driver and workers only measure.  Per-scope GPU "
                "decoders need the GPU in the Default (shared) compute mode (LSF: "
                f"bsub {SHARED_GPU_LSF_REQUEST}); apply refuses on a GPU observed in another "
                "mode, so use --workers 1 there."
            ),
        )
        sub.add_argument(
            "--pixel-provider",
            help=(
                "module:factory returning a pixel provider.  Default: the verified pixel reader "
                "(flat ROI cache, else the acquisition crop video decoded by CropImageSource's "
                "PyNvVideoCodec luma reader).  The run records a custom provider and this "
                "module:factory string; eye angles v7 refuses such a run unless "
                "--allow-custom-eye-geometry-pixel-provider is given."
            ),
        )
        reader(sub)

    verify = commands.add_parser(
        "verify-pixels",
        help="Read-only: serve every row through the pixel reader and compare each scope's digest.",
    )
    selection(verify)
    reader(verify)
    verify.add_argument("--block-rows", type=int, default=None)
    verify.add_argument("--report", type=Path, help="Optional JSON report path (outside any store).")
    common(commands.add_parser("plan", help="Resolve and estimate; writes nothing."))
    apply = commands.add_parser("apply", help="Write and seal the run into the standalone output store.")
    common(apply)
    apply.add_argument("--native-threads", type=int, default=1)
    validate = commands.add_parser("validate", help="Validate a run (standalone: with its source).")
    validate.add_argument("zarr_path", type=Path)
    validate.add_argument("--run-name", required=True)
    validate.add_argument("--output-zarr", type=Path)
    validate.add_argument("--json", action="store_true")
    importer = commands.add_parser(
        "import",
        help=(
            "Describe (default) or, with --apply, publish a validated standalone run into the "
            "recording archive as a selector-ineligible candidate."
        ),
    )
    importer.add_argument("zarr_path", type=Path, help="Recording analysis archive (the import target).")
    importer.add_argument("--output-zarr", type=Path, required=True, help="Standalone store holding the run.")
    importer.add_argument("--run-name", required=True)
    importer.add_argument("--apply", action="store_true", help="Publish; without it nothing is written.")
    importer.add_argument("--copy-backend", choices=("python", "rsync"), default="python")
    importer.add_argument("--json", action="store_true")
    return parser


def _reader_options(args: argparse.Namespace) -> dict[str, Any]:
    return default_pixel_reader_options(
        flat_roi_cache_manifests=args.flat_roi_cache_manifest,
        discover_inference_caches=not args.no_discover_inference_caches,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    def emit(result: Any) -> None:
        print(json.dumps(result, indent=None if args.json else 2, sort_keys=True, default=str))

    if args.command == "validate":
        if args.output_zarr is not None:
            issues = validate_standalone_eye_geometry_run(args.zarr_path, args.output_zarr, args.run_name)
        else:
            # An imported (published, immutable) run: read the consolidated view.
            issues = validate_eye_geometry_run(
                open_zarr_root(args.zarr_path, mode="r", use_consolidated=True), args.run_name
            )
        emit(
            {
                "run_name": args.run_name,
                "valid": not issues,
                "metadata_view": "standalone_direct" if args.output_zarr is not None else "consolidated",
                "issues": [issue.as_manifest() for issue in issues],
            }
        )
        return 0 if not issues else 1
    if args.command == "import":
        if args.apply:
            result = import_eye_geometry_run(
                args.zarr_path,
                standalone_zarr_path=args.output_zarr,
                run_name=args.run_name,
                copy_backend=args.copy_backend,
            )
        else:
            result = plan_eye_geometry_run_import(
                args.zarr_path, standalone_zarr_path=args.output_zarr, run_name=args.run_name
            )
        emit(result)
        return 0
    bundle = {
        "subject_mask_bundle_id": args.subject_mask_bundle_id,
        "allow_inactive_subject_mask_bundle": bool(args.allow_inactive_subject_mask_bundle),
        "assignment_keypoint_rebinding_run_id": args.assignment_keypoint_rebinding_run,
    }
    if args.command == "verify-pixels":
        result = verify_eye_geometry_pixels(
            args.zarr_path,
            pixel_reader_options=_reader_options(args),
            block_rows=args.block_rows,
            report_path=args.report,
            **bundle,
        )
        emit(result)
        return 0 if result["status"] != "mismatch" else 1
    selection = {
        **bundle,
        "output_zarr_path": args.output_zarr,
        "run_name": args.run_name,
        "recipe_id": args.recipe_id,
        "compute_rows": int(args.compute_rows),
        "workers": int(args.workers),
    }
    reader_flags = bool(args.flat_roi_cache_manifest or args.no_discover_inference_caches)
    if args.pixel_provider is not None and reader_flags:
        raise EyeGeometryProducerError("Flat ROI cache options apply only to the default pixel reader.")
    reader_options = None if args.pixel_provider is not None else _reader_options(args)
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
            # The string itself: apply loads it and records it in the run.
            pixel_provider_factory=args.pixel_provider,
            pixel_reader_options=reader_options,
            native_threads=int(args.native_threads),
            command=" ".join(["eye_geometry_runs", *(argv if argv is not None else sys.argv[1:])]),
            **selection,
        )
    emit(result)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
