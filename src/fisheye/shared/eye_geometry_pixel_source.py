"""Verified CPU pixel reader for ``analysis/eye_geometry_runs``.

The eye-geometry stage weights refined eye-mask pixels by image darkness, so
it needs, for every row of a refined subject-mask run, the exact uint8 ROI the
segmentation network consumed, plus an ``in_frame`` mask marking real camera
pixels (``False`` is zero padding outside the source frame).

Proof.  Mask inference hashes the decoded ROI rows it consumes, in its own
row order, as raw SHA-256 over concatenated uint8 C-order rows, and records
the digest on the inference run (``subject_mask_scientific_identity`` payload
``pixels.decoded_pixels_sha256`` and attr ``source_roi_pixels_sha256``).  One
inference run is one digest scope: a whole-recording work unit, or one clip
shard of a clipped recording.  This reader:

* traces each refined-run row interval to the inference run it came from
  (the refined run's scientific identity ``source_input_binding``, else the
  per-worker intervals of its receipt-bound source-validation receipt, else
  the historical ``source_subject_mask_shard_run_paths`` /
  ``source_subject_mask_run`` attrs) and proves the trace by exact
  ``instance_key`` equality;
* serves pixels only through Palette's sanctioned ``CropImageSource`` paths:
  a flat ROI cache bound to the pixel crop run (manifest, crop-run reference
  and payload SHA-256 verified), or the acquisition crop video read on CPU
  through ``acquisition_crop_reader_factory`` with hybrid supplemental rows
  served from the crop run's own contract-checked supplemental flat cache.
  Full-frame camera video (GPU decode) is never used: such rows are reported
  unavailable, never substituted;
* re-hashes served rows per scope in the inference grammar and compares with
  the recorded digest at the end of each scope.  A mismatch raises.  Rows
  served out of order, twice, or with a gap inside a scope raise.

The luma plane is read as stored (full-range mono8), never range-stretched.
Nothing here writes to any store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from fisheye.shared.crop_image_source import CropImageSource
from fisheye.shared.eye_geometry_run_contract import (
    ADMITTED_PIXEL_CONTRACT_NAMES,
    UNVERIFIED_MASK_RUN_DIGEST_SCOPE_NOT_TRACED,
    UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
    build_pixel_source_binding,
    mask_run_recorded_pixels_sha256,
)
from fisheye.shared.flat_roi_cache import (
    load_flat_roi_cache_manifest,
    verify_flat_roi_cache_payload,
)
from fisheye.shared.hybrid_crop_provider import resolve_hybrid_crop_source_frame_shape
from fisheye.shared.zarr.crop_consumer import (
    authoritative_crop_roi_pixel_contract,
    build_crop_run_reference,
    strict_crop_source_frame_shape,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    validate_subject_mask_bundle_manifest,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    read_persisted_subject_mask_core_source_receipt,
)

REFINED_RUNS_PARENT = "refined_subject_masks_runs"
SUBJECT_MASK_BUNDLE_RUNS_PARENT = "subject_mask_bundle_runs"
SCIENTIFIC_IDENTITY_ATTR = "subject_mask_scientific_identity"
GEOMETRY_CROP_REBASE_ATTR = "source_geometry_crop_rebase"

# How a digest scope was traced onto refined-run rows.
TRACE_REFINED_IDENTITY = "refined_scientific_identity_source_input_binding_v1"
TRACE_REFINED_RECEIPT_WORKERS = "refined_source_validation_receipt_worker_intervals_v1"
TRACE_RAW_RECEIPT_WORKERS = "raw_source_validation_receipt_worker_intervals_v1"
TRACE_SHARD_RUN_PATHS_ATTR = "refined_attr_source_subject_mask_shard_run_paths_v1"
TRACE_SOURCE_RUN_ATTR = "refined_attr_source_subject_mask_run_v1"

# Pixel source actually used for one pixel crop run.
PIXEL_SOURCE_FLAT_ROI_CACHE = "flat_roi_cache"
PIXEL_SOURCE_ACQUISITION_CROP_VIDEO_CPU = "acquisition_crop_video_cpu_luma"
PIXEL_SOURCE_UNAVAILABLE = "unavailable"

UNAVAILABLE_FULL_FRAME_GPU_ONLY = "pixel_source_requires_full_frame_gpu_decode"
UNAVAILABLE_SOURCE_OPEN_FAILED = "pixel_source_open_failed"

DEFAULT_MAX_BLOCK_ROWS = 4096

_CACHE_PATH_ATTRS = ("source_roi_cache_canonical_path", "source_roi_cache_alias_manifest")
# 8-bit planar/semi-planar layouts whose plane 0 is the luma (Y) plane.
_LUMA_PLANE_FORMATS = frozenset(
    {
        "gray",
        "nv12",
        "nv21",
        "yuv410p",
        "yuv411p",
        "yuv420p",
        "yuv422p",
        "yuv440p",
        "yuv444p",
        "yuvj420p",
        "yuvj422p",
        "yuvj440p",
        "yuvj444p",
    }
)


class EyeGeometryPixelSourceError(ValueError):
    """The refined run's pixels cannot be resolved or served as bound."""


class EyeGeometryPixelVerificationError(RuntimeError):
    """A digest scope cannot be verified (order, gaps, duplicates, gaps in availability)."""


class EyeGeometryPixelDigestMismatchError(EyeGeometryPixelVerificationError):
    """Served pixels differ from the digest mask inference recorded.  Never 'unverified'."""


# ---------------------------------------------------------------------------
# CPU luma decode (the only new decode site; used through the sanctioned
# CropImageSource ``acquisition_crop_reader_factory`` hook)
# ---------------------------------------------------------------------------


class PyAvLumaFrameReader:
    """Sequential CPU reader returning plane 0 (luma) of each decoded frame.

    Frames are counted in decode-output order from 0, as the PyNvVC reader
    counts them.  Plane bytes are copied as stored: no colour conversion and no
    limited/full range remap, so 'tv'-tagged streams are not stretched.  A
    request behind the current position reopens the file and decodes forward.
    """

    def __init__(self, video_path: str | Path, *, thread_count: int = 2) -> None:
        self.video_path = Path(video_path)
        self.thread_count = int(thread_count)
        self._container: Any = None
        self._frames: Iterator[Any] | None = None
        self._next_frame_index = 0
        self.frames_decoded = 0

    def _open(self) -> None:
        import av

        if not self.video_path.is_file():
            raise FileNotFoundError(f"Acquisition crop video not found: {self.video_path}")
        self._container = av.open(str(self.video_path))
        stream = self._container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = max(0, self.thread_count)
        self._frames = iter(self._container.decode(stream))
        self._next_frame_index = 0

    def read_frame(self, frame_idx: int) -> np.ndarray:
        target = int(frame_idx)
        if target < 0:
            raise IndexError(f"Negative acquisition crop-video frame index: {target}")
        if self._frames is None or target < self._next_frame_index:
            self.close()
            self._open()
        assert self._frames is not None
        while True:
            try:
                frame = next(self._frames)
            except StopIteration as exc:
                raise RuntimeError(
                    f"Acquisition crop video ended before frame {target}: {self.video_path}"
                ) from exc
            current = self._next_frame_index
            self._next_frame_index += 1
            self.frames_decoded += 1
            if current == target:
                return _luma_plane_copy(frame)

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
        self._container = None
        self._frames = None
        self._next_frame_index = 0


def _luma_plane_copy(frame: Any) -> np.ndarray:
    name = str(frame.format.name)
    if name not in _LUMA_PLANE_FORMATS:
        raise ValueError(
            f"Decoded pixel format {name!r} has no 8-bit luma plane 0; refusing to convert."
        )
    plane = frame.planes[0]
    height, width, stride = int(plane.height), int(plane.width), int(plane.line_size)
    if (height, width) != (int(frame.height), int(frame.width)):
        raise ValueError("Luma plane dimensions differ from the frame dimensions.")
    rows = np.frombuffer(plane, dtype=np.uint8, count=height * stride).reshape(height, stride)
    return np.ascontiguousarray(rows[:, :width]).copy()


# ---------------------------------------------------------------------------
# in_frame (the zero-padding convention of CropImageSource._crop_from_top_left)
# ---------------------------------------------------------------------------


def roi_in_frame_mask(
    roi_top_left_xy: np.ndarray,
    roi_shape: tuple[int, int],
    frame_shape: tuple[int, int],
) -> np.ndarray:
    """Return ``bool [n, H, W]``: True where the ROI pixel is a real camera pixel.

    ROI pixel ``(r, c)`` of a row whose ``roi_coordinates_full`` top-left is
    ``(x0, y0)`` samples source pixel ``(x0 + c, y0 + r)``; it is in frame iff
    ``0 <= x0 + c < frame_width`` and ``0 <= y0 + r < frame_height``.  Every
    other ROI pixel is the contract's zero padding.
    """

    origins = np.asarray(roi_top_left_xy, dtype=np.int64).reshape(-1, 2)
    roi_h, roi_w = (int(roi_shape[0]), int(roi_shape[1]))
    frame_h, frame_w = (int(frame_shape[0]), int(frame_shape[1]))
    ys = origins[:, 1, None] + np.arange(roi_h, dtype=np.int64)[None, :]
    xs = origins[:, 0, None] + np.arange(roi_w, dtype=np.int64)[None, :]
    row_ok = (ys >= 0) & (ys < frame_h)
    col_ok = (xs >= 0) & (xs < frame_w)
    mask = np.empty((origins.shape[0], roi_h, roi_w), dtype=bool)
    inside = row_ok.all(axis=1) & col_ok.all(axis=1)
    mask[inside] = True
    edge = np.flatnonzero(~inside)
    if edge.size:
        mask[edge] = row_ok[edge, :, None] & col_ok[edge, None, :]
    return mask


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PixelDigestScope:
    """One recorded digest (one inference run) mapped onto refined rows."""

    index: int
    row_start: int
    row_stop: int
    mask_run_path: str
    recorded_pixels_sha256: str | None
    traced: bool
    trace: str
    trace_detail: str | None
    pixel_crop_run: str

    @property
    def row_count(self) -> int:
        return self.row_stop - self.row_start


@dataclass
class _PixelCrop:
    name: str
    group: Any
    roi_shape: tuple[int, int]
    frame_shape: tuple[int, int]
    origins: np.ndarray
    sorted_keys: np.ndarray
    key_order: np.ndarray
    source: CropImageSource | None = None
    source_kind: str = PIXEL_SOURCE_UNAVAILABLE
    unavailable_reason: str | None = None
    cache_manifest_path: str | None = None
    cache_payload_verification: dict[str, Any] | None = None
    supplemental_payload_verification: dict[str, Any] | None = None


@dataclass
class _ScopeState:
    scope: PixelDigestScope
    cursor: int = 0
    hasher: Any = field(default_factory=hashlib.sha256)
    consumed: str | None = None
    failure: str | None = None


@dataclass(frozen=True)
class PixelRows:
    """Pixels for refined rows ``[row_start, row_stop)`` in refined-run order."""

    row_start: int
    row_stop: int
    pixels: np.ndarray
    in_frame: np.ndarray
    available: np.ndarray
    unavailable_reason: tuple[str | None, ...]


@dataclass(frozen=True)
class EyeGeometryPixelReaderResult:
    """Exactly the keyword arguments of ``build_pixel_source_binding``."""

    pixel_contract_name: str
    crop_run_reference: dict[str, Any]
    comparisons: tuple[dict[str, Any], ...]
    unverified_reason: str | None


def _get(root: Any, path: str) -> Any:
    try:
        return root[path]
    except (KeyError, FileNotFoundError):
        return None


def _is_group(node: Any) -> bool:
    return node is not None and hasattr(node, "attrs") and not hasattr(node, "dtype")


def _identity_payload(value: Any, *, where: str) -> tuple[Mapping[str, Any], str]:
    if not isinstance(value, Mapping):
        raise EyeGeometryPixelSourceError(f"{where} lacks its scientific identity.")
    payload = value.get("payload")
    digest = value.get("digest")
    if not isinstance(payload, Mapping) or canonical_json_sha256(payload) != digest:
        raise EyeGeometryPixelSourceError(f"{where} scientific identity digest is invalid.")
    return payload, str(digest)


def _source_input_binding(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    pixels = payload.get("pixels")
    binding = pixels.get("source_input_binding") if isinstance(pixels, Mapping) else None
    if isinstance(binding, Mapping) and isinstance(binding.get("run_path"), str):
        return binding
    return None


def _receipt_workers(root: Any, archive_path: Path, run_group: Any, *, where: str) -> list[Mapping[str, Any]] | None:
    manifest = run_group.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        return None
    payload = manifest.get("payload")
    if not isinstance(payload, Mapping) or canonical_json_sha256(payload) != manifest.get("payload_digest"):
        raise EyeGeometryPixelSourceError(f"{where} core run_manifest digest is invalid.")
    source = payload.get("source")
    if not isinstance(source, Mapping) or not isinstance(source.get("validation_receipt"), Mapping):
        return None
    try:
        receipt = read_persisted_subject_mask_core_source_receipt(archive_path, manifest)
    except (OSError, ValueError) as exc:
        raise EyeGeometryPixelSourceError(f"{where} source receipt is unusable: {exc}") from exc
    evidence = receipt["payload"].get("producer_evidence")
    workers = evidence.get("workers") if isinstance(evidence, Mapping) else None
    if not isinstance(workers, list) or not workers:
        return None
    return workers


def _worker_candidates(workers: Sequence[Mapping[str, Any]], *, offset: int, refined: bool) -> list[tuple[int, int, str, str | None, str]]:
    """Map receipt workers to (start, stop, mask_run_path, identity digest, trace)."""

    candidates = []
    for worker in workers:
        interval = worker.get("global_row_interval")
        if not isinstance(interval, Mapping):
            raise EyeGeometryPixelSourceError("Receipt worker lacks global_row_interval.")
        payload, digest = _identity_payload(worker.get("scientific_identity"), where="Receipt worker")
        if refined:
            binding = _source_input_binding(payload)
            if binding is None:
                raise EyeGeometryPixelSourceError("Refined receipt worker lacks source_input_binding.")
            run_path, expected = str(binding["run_path"]), binding.get("scientific_identity_digest")
            trace = TRACE_REFINED_RECEIPT_WORKERS
        else:
            run_path, expected, trace = str(worker.get("run_path") or ""), digest, TRACE_RAW_RECEIPT_WORKERS
        candidates.append(
            (
                offset + int(interval["start_row"]),
                offset + int(interval["stop_row"]),
                run_path,
                None if expected is None else str(expected),
                trace,
            )
        )
    return candidates


def _require_tiled(candidates: Sequence[tuple[int, int, str, str | None, str]], start: int, stop: int) -> None:
    cursor = start
    for item in candidates:
        if item[0] != cursor or item[1] <= item[0]:
            raise EyeGeometryPixelSourceError("Digest scopes do not tile the refined rows in order.")
        cursor = item[1]
    if cursor != stop:
        raise EyeGeometryPixelSourceError(f"Digest scopes end at row {cursor}, not {stop}.")


def resolve_refined_run_from_bundle(root: Any, bundle_id: str) -> str:
    """Return the refined run name a validated subject-mask bundle manifest binds."""

    bundle = _get(root, f"{SUBJECT_MASK_BUNDLE_RUNS_PARENT}/{bundle_id}")
    if not _is_group(bundle):
        raise EyeGeometryPixelSourceError(f"Subject-mask bundle {bundle_id!r} does not exist.")
    manifest = bundle.attrs.get("run_manifest")
    errors = validate_subject_mask_bundle_manifest(manifest) if isinstance(manifest, Mapping) else ("absent",)
    if errors:
        raise EyeGeometryPixelSourceError(f"Bundle manifest is invalid: {'; '.join(errors)}")
    member = manifest["payload"]["members"].get("refined")
    run_path = str(member.get("run_path") or "") if isinstance(member, Mapping) else ""
    prefix = f"{REFINED_RUNS_PARENT}/"
    name = run_path[len(prefix):]
    if not run_path.startswith(prefix) or not name or "/" in name:
        raise EyeGeometryPixelSourceError("Bundle refined member is not one refined run.")
    refined = _get(root, run_path)
    refined_manifest = refined.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE) if _is_group(refined) else None
    if not isinstance(refined_manifest, Mapping) or refined_manifest.get("payload_digest") != member.get(
        "manifest_payload_digest"
    ):
        raise EyeGeometryPixelSourceError("Bundle refined member differs from the persisted refined run.")
    return name


class EyeGeometryPixelReader:
    """Serve and verify the crop pixels a refined subject-mask run was predicted from.

    Construct with :meth:`open`.  Read contiguous refined-row intervals with
    :meth:`read_rows` (or :meth:`iter_blocks`) in ascending order; after every
    row has been served once, :meth:`result` returns the arguments of the
    contract's ``build_pixel_source_binding`` (and :meth:`pixel_source_binding`
    builds it).  The reader holds O(rows) int64 index metadata, never more
    than one requested block of pixels, and writes nothing.
    """

    def __init__(
        self,
        *,
        refined_run_name: str,
        refined_group: Any,
        row_count: int,
        roi_shape: tuple[int, int],
        scopes: Sequence[PixelDigestScope],
        scope_pixel_rows: Sequence[np.ndarray],
        pixel_crop: _PixelCrop,
        pixel_contract_name: str,
        max_block_rows: int,
    ) -> None:
        self.refined_run_name = refined_run_name
        self._refined = refined_group
        self.row_count = int(row_count)
        self.roi_shape = roi_shape
        self.scopes = tuple(scopes)
        self._pixel_rows = np.concatenate(list(scope_pixel_rows)) if scope_pixel_rows else np.zeros(0, np.int64)
        self._crop = pixel_crop
        self.pixel_contract_name = pixel_contract_name
        self.crop_run_reference = build_crop_run_reference(pixel_crop.group, run_id=pixel_crop.name)
        self.max_block_rows = int(max_block_rows)
        self._states = [_ScopeState(scope) for scope in self.scopes]
        self._scope_starts = np.asarray([scope.row_start for scope in self.scopes], dtype=np.int64)
        self.padding_nonzero_rows = 0

    # -- construction -------------------------------------------------------

    @classmethod
    def open(
        cls,
        root: Any,
        *,
        archive_path: str | Path,
        refined_run_name: str | None = None,
        bundle_id: str | None = None,
        flat_roi_cache_manifests: Sequence[str | Path] = (),
        discover_inference_caches: bool = True,
        verify_cache_payload: bool = True,
        acquisition_crop_reader_factory: Callable[[Path], Any] = PyAvLumaFrameReader,
        max_block_rows: int = DEFAULT_MAX_BLOCK_ROWS,
    ) -> "EyeGeometryPixelReader":
        """Resolve digest scopes and open the CPU pixel source; reads no pixels."""

        if (refined_run_name is None) == (bundle_id is None):
            raise ValueError("Pass exactly one of refined_run_name or bundle_id.")
        if refined_run_name is None:
            refined_run_name = resolve_refined_run_from_bundle(root, str(bundle_id))
        if not refined_run_name or "/" in refined_run_name:
            raise ValueError("refined_run_name must be one exact run name.")
        archive = Path(archive_path).expanduser().resolve()
        refined = _get(root, f"{REFINED_RUNS_PARENT}/{refined_run_name}")
        if not _is_group(refined):
            raise EyeGeometryPixelSourceError(f"Refined run {refined_run_name!r} does not exist.")
        refined_keys = np.asarray(refined["instance_key"][:], dtype=np.uint64).reshape(-1)
        row_count = int(refined_keys.size)
        masks = refined.get("masks_roi") if hasattr(refined, "get") else None
        roi_shape_masks = tuple(int(v) for v in masks.shape[-2:]) if masks is not None else None

        candidates = _scope_candidates(root, archive, refined, row_count)
        _require_tiled(candidates, 0, row_count)
        candidates = _expand_assembled_raw_candidates(root, archive, candidates)

        crops: dict[str, _PixelCrop] = {}
        scopes: list[PixelDigestScope] = []
        scope_rows: list[np.ndarray] = []
        contract_names: set[str] = set()
        for index, (start, stop, mask_path, expected_identity, trace) in enumerate(candidates):
            mask = _get(root, mask_path)
            if not _is_group(mask):
                raise EyeGeometryPixelSourceError(
                    f"Mask run {mask_path!r} that consumed rows [{start}, {stop}) is absent."
                )
            scope, rows, contract_name = _resolve_scope(
                root,
                index=index,
                start=start,
                stop=stop,
                mask_path=mask_path,
                mask=mask,
                expected_identity=expected_identity,
                trace=trace,
                refined_keys=refined_keys[start:stop],
                crops=crops,
            )
            scopes.append(scope)
            scope_rows.append(rows)
            contract_names.add(contract_name)
        if len(crops) != 1 or len(contract_names) != 1:
            raise EyeGeometryPixelSourceError(
                "Digest scopes read pixels from more than one crop run or pixel contract; "
                "the pixel binding carries exactly one of each."
            )
        crop = next(iter(crops.values()))
        if roi_shape_masks is not None and roi_shape_masks != crop.roi_shape:
            raise EyeGeometryPixelSourceError("Refined mask ROI shape differs from the pixel crop ROI shape.")
        # (path, explicit): an explicit cache of another crop run is refused;
        # a cache path recorded by inference is used only if it is this crop's.
        cache_paths = [(Path(path), True) for path in flat_roi_cache_manifests]
        if discover_inference_caches:
            for scope in scopes:
                attrs = _get(root, scope.mask_run_path).attrs
                for attr in _CACHE_PATH_ATTRS:
                    value = attrs.get(attr)
                    if isinstance(value, str) and value and Path(value).is_file():
                        cache_paths.append((Path(value), False))
        _open_pixel_source(
            root,
            archive,
            crop,
            cache_paths=cache_paths,
            verify_cache_payload=verify_cache_payload,
            reader_factory=acquisition_crop_reader_factory,
        )
        return cls(
            refined_run_name=refined_run_name,
            refined_group=refined,
            row_count=row_count,
            roi_shape=crop.roi_shape,
            scopes=scopes,
            scope_pixel_rows=scope_rows,
            pixel_crop=crop,
            pixel_contract_name=next(iter(contract_names)),
            max_block_rows=max_block_rows,
        )

    # -- introspection ------------------------------------------------------

    @property
    def pixel_crop_run(self) -> str:
        return self._crop.name

    @property
    def pixel_source_kind(self) -> str:
        return self._crop.source_kind

    @property
    def unavailable_reason(self) -> str | None:
        return self._crop.unavailable_reason

    @property
    def frame_shape(self) -> tuple[int, int]:
        return self._crop.frame_shape

    def describe(self) -> dict[str, Any]:
        """JSON-ready account of the resolution (for receipts and reports)."""

        return {
            "refined_run": self.refined_run_name,
            "row_count": self.row_count,
            "roi_shape_hw": list(self.roi_shape),
            "frame_shape_hw": list(self._crop.frame_shape),
            "pixel_crop_run": self._crop.name,
            "pixel_contract_name": self.pixel_contract_name,
            "crop_run_reference": dict(self.crop_run_reference),
            "pixel_source_kind": self._crop.source_kind,
            "unavailable_reason": self._crop.unavailable_reason,
            "flat_roi_cache_manifest": self._crop.cache_manifest_path,
            "flat_roi_cache_payload_verification": self._crop.cache_payload_verification,
            "supplemental_cache_payload_verification": self._crop.supplemental_payload_verification,
            "scopes": [
                {
                    "row_start": s.row_start,
                    "row_stop": s.row_stop,
                    "mask_run_path": s.mask_run_path,
                    "recorded_pixels_sha256": s.recorded_pixels_sha256,
                    "traced": s.traced,
                    "trace": s.trace,
                    "trace_detail": s.trace_detail,
                }
                for s in self.scopes
            ],
        }

    def row_availability(self, row_start: int, row_stop: int) -> np.ndarray:
        """``bool [n]``: which rows the CPU source can serve (without reading pixels)."""

        self._check_interval(row_start, row_stop, bounded=False)
        return np.full(row_stop - row_start, self._crop.source is not None, dtype=bool)

    # -- reading ------------------------------------------------------------

    def _check_interval(self, row_start: int, row_stop: int, *, bounded: bool) -> None:
        if not (0 <= int(row_start) <= int(row_stop) <= self.row_count):
            raise IndexError(f"Rows [{row_start}, {row_stop}) outside [0, {self.row_count}).")
        if bounded and row_stop - row_start > self.max_block_rows:
            raise ValueError(f"Block of {row_stop - row_start} rows exceeds max_block_rows={self.max_block_rows}.")

    def read_rows(self, row_start: int, row_stop: int) -> PixelRows:
        """Return pixels and ``in_frame`` for refined rows ``[row_start, row_stop)``.

        Unavailable rows are zero with ``available`` False and a reason; they
        are never substituted.  Every served row advances its scope's digest.
        """

        row_start, row_stop = int(row_start), int(row_stop)
        self._check_interval(row_start, row_stop, bounded=True)
        n = row_stop - row_start
        roi_h, roi_w = self.roi_shape
        pixel_rows = self._pixel_rows[row_start:row_stop]
        origins = self._crop.origins[pixel_rows]
        self._check_placement(row_start, row_stop, origins)
        in_frame = roi_in_frame_mask(origins, self.roi_shape, self._crop.frame_shape)
        if self._crop.source is None:
            pixels = np.zeros((n, roi_h, roi_w), dtype=np.uint8)
            available = np.zeros(n, dtype=bool)
            reasons: tuple[str | None, ...] = (self._crop.unavailable_reason,) * n
        else:
            pixels = np.ascontiguousarray(self._crop.source.read_indices(pixel_rows), dtype=np.uint8)
            if pixels.shape != (n, roi_h, roi_w):
                raise EyeGeometryPixelSourceError(f"Pixel source returned shape {pixels.shape}.")
            available = np.ones(n, dtype=bool)
            reasons = (None,) * n
            frame_h, frame_w = self._crop.frame_shape
            edge = np.flatnonzero(
                (origins[:, 0] < 0)
                | (origins[:, 1] < 0)
                | (origins[:, 0] + roi_w > frame_w)
                | (origins[:, 1] + roi_h > frame_h)
            )
            if edge.size:
                outside = (pixels[edge] != 0) & ~in_frame[edge]
                self.padding_nonzero_rows += int(np.count_nonzero(outside.any(axis=(1, 2))))
        self._advance(row_start, row_stop, pixels, available)
        return PixelRows(row_start, row_stop, pixels, in_frame, available, reasons)

    def iter_blocks(self, row_start: int, row_stop: int, block_rows: int) -> Iterator[PixelRows]:
        block = max(1, min(int(block_rows), self.max_block_rows))
        for start in range(int(row_start), int(row_stop), block):
            yield self.read_rows(start, min(int(row_stop), start + block))

    def _check_placement(self, row_start: int, row_stop: int, origins: np.ndarray) -> None:
        refined_xywh = self._refined.get("source_crop_xywh") if hasattr(self._refined, "get") else None
        if refined_xywh is None:
            return
        # Same rule CropImageSource.bind_geometry_crop applies to strict placement.
        placed = np.asarray(refined_xywh[row_start:row_stop])[:, :2].astype(np.int32)
        if not np.array_equal(placed.astype(np.int64), origins):
            raise EyeGeometryPixelSourceError(
                "Pixel crop ROI origins differ from the refined run's source_crop_xywh placement."
            )

    def _advance(self, row_start: int, row_stop: int, pixels: np.ndarray, available: np.ndarray) -> None:
        first = int(np.searchsorted(self._scope_starts, row_start, side="right")) - 1
        for state in self._states[max(first, 0):]:
            scope = state.scope
            if scope.row_start >= row_stop:
                break
            start, stop = max(row_start, scope.row_start), min(row_stop, scope.row_stop)
            if start >= stop:
                continue
            relative = start - scope.row_start
            if state.failure is None:
                if state.consumed is not None:
                    state.failure = f"rows [{start}, {stop}) served again after the scope completed"
                elif relative < state.cursor:
                    state.failure = f"rows [{start}, {stop}) served out of order or twice"
                elif relative > state.cursor:
                    state.failure = f"gap: rows [{scope.row_start + state.cursor}, {start}) never served"
                elif not bool(np.all(available[start - row_start : stop - row_start])):
                    state.failure = f"rows in [{start}, {stop}) are unavailable ({self._crop.unavailable_reason})"
                    continue
                else:
                    state.hasher.update(pixels[start - row_start : stop - row_start])
                    state.cursor += stop - start
                    if state.cursor == scope.row_count:
                        state.consumed = state.hasher.hexdigest()
                        recorded = scope.recorded_pixels_sha256
                        if recorded is not None and state.consumed != recorded:
                            state.failure = "digest mismatch"
                            raise EyeGeometryPixelDigestMismatchError(
                                f"Rows [{scope.row_start}, {scope.row_stop}) hash to {state.consumed}; "
                                f"{scope.mask_run_path} recorded {recorded}."
                            )
                    continue
                raise EyeGeometryPixelVerificationError(
                    f"Digest scope {scope.mask_run_path}: {state.failure}."
                )

    # -- verification result ------------------------------------------------

    def result(self) -> EyeGeometryPixelReaderResult:
        """Return the binding arguments; raises unless every scope was verified or labelled."""

        problems = [
            f"{s.scope.mask_run_path} [{s.scope.row_start}, {s.scope.row_stop}): "
            + (s.failure or f"only {s.cursor}/{s.scope.row_count} rows served")
            for s in self._states
            if s.failure is not None or s.consumed is None
        ]
        if problems:
            raise EyeGeometryPixelVerificationError("Pixel digest scopes incomplete: " + "; ".join(problems))
        comparisons = tuple(
            {
                "row_start": s.scope.row_start,
                "row_stop": s.scope.row_stop,
                "mask_run_path": s.scope.mask_run_path,
                "mask_run_recorded_pixels_sha256": s.scope.recorded_pixels_sha256,
                "consumed_pixels_sha256": s.consumed,
            }
            for s in self._states
        )
        reason = None
        if any(not s.traced for s in self.scopes):
            reason = UNVERIFIED_MASK_RUN_DIGEST_SCOPE_NOT_TRACED
        elif any(s.recorded_pixels_sha256 is None for s in self.scopes):
            reason = UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST
        return EyeGeometryPixelReaderResult(
            pixel_contract_name=self.pixel_contract_name,
            crop_run_reference=dict(self.crop_run_reference),
            comparisons=comparisons,
            unverified_reason=reason,
        )

    def pixel_source_binding(self) -> dict[str, Any]:
        result = self.result()
        return build_pixel_source_binding(
            pixel_contract_name=result.pixel_contract_name,
            crop_run_reference=result.crop_run_reference,
            comparisons=list(result.comparisons),
            unverified_reason=result.unverified_reason,
        )

    def close(self) -> None:
        if self._crop.source is not None:
            self._crop.source.close()

    def __enter__(self) -> "EyeGeometryPixelReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------


def _scope_candidates(root: Any, archive: Path, refined: Any, row_count: int) -> list[tuple[int, int, str, str | None, str]]:
    identity = refined.attrs.get(SCIENTIFIC_IDENTITY_ATTR)
    if identity is not None:
        payload, _digest = _identity_payload(identity, where="Refined run")
        binding = _source_input_binding(payload)
        if binding is not None:
            expected = binding.get("scientific_identity_digest")
            return [(0, row_count, str(binding["run_path"]), None if expected is None else str(expected), TRACE_REFINED_IDENTITY)]
    workers = _receipt_workers(root, archive, refined, where="Refined run")
    if workers is not None:
        return _worker_candidates(workers, offset=0, refined=True)
    shard_paths = refined.attrs.get("source_subject_mask_shard_run_paths")
    if isinstance(shard_paths, list) and shard_paths:
        return _shard_list_candidates(root, refined, [str(p) for p in shard_paths])
    source_run = refined.attrs.get("source_subject_mask_run")
    if isinstance(source_run, str) and source_run:
        return [(0, row_count, f"subject_mask_runs/{source_run}", None, TRACE_SOURCE_RUN_ATTR)]
    raise EyeGeometryPixelSourceError("Refined run records no traceable raw subject-mask source.")


def _expand_assembled_raw_candidates(
    root: Any, archive: Path, candidates: Sequence[tuple[int, int, str, str | None, str]]
) -> list[tuple[int, int, str, str | None, str]]:
    """Replace an assembled raw run that records no digest by its receipt workers.

    A recording-assembled raw run keeps the per-shard pixel digests only in the
    worker entries of its receipt-bound source-validation receipt; each worker
    names its inference run and that run's interval in raw-row space.
    """

    expanded: list[tuple[int, int, str, str | None, str]] = []
    for item in candidates:
        start, stop, path, _expected, _trace = item
        mask = _get(root, path)
        if not _is_group(mask) or mask.attrs.get(SCIENTIFIC_IDENTITY_ATTR) is not None:
            expanded.append(item)
            continue
        workers = _receipt_workers(root, archive, mask, where=f"Mask run {path!r}")
        if workers is None:
            expanded.append(item)
            continue
        parts = _worker_candidates(workers, offset=start, refined=False)
        _require_tiled(parts, start, stop)
        expanded.extend(parts)
    return expanded


def _shard_list_candidates(root: Any, refined: Any, shard_paths: Sequence[str]) -> list[tuple[int, int, str, str | None, str]]:
    """Place each historical shard by locating its instance keys in refined order."""

    refined_keys = np.asarray(refined["instance_key"][:], dtype=np.uint64)
    order = np.argsort(refined_keys, kind="stable")
    sorted_keys = refined_keys[order]
    placed = []
    for path in shard_paths:
        shard = _get(root, path)
        if not _is_group(shard):
            raise EyeGeometryPixelSourceError(f"Shard run {path!r} is absent.")
        keys = np.asarray(shard["instance_key"][:], dtype=np.uint64)
        positions = np.searchsorted(sorted_keys, keys)
        if keys.size == 0 or np.any(positions >= sorted_keys.size) or not np.array_equal(sorted_keys[positions], keys):
            raise EyeGeometryPixelSourceError(f"Shard run {path!r} rows are not all in the refined run.")
        rows = order[positions]
        start = int(rows[0])
        if not np.array_equal(rows, np.arange(start, start + rows.size)):
            raise EyeGeometryPixelSourceError(f"Shard run {path!r} rows are not one contiguous refined interval.")
        placed.append((start, start + int(rows.size), path, None, TRACE_SHARD_RUN_PATHS_ATTR))
    return sorted(placed)


def _resolve_scope(
    root: Any,
    *,
    index: int,
    start: int,
    stop: int,
    mask_path: str,
    mask: Any,
    expected_identity: str | None,
    trace: str,
    refined_keys: np.ndarray,
    crops: dict[str, _PixelCrop],
) -> tuple[PixelDigestScope, np.ndarray, str]:
    attrs = mask.attrs
    identity = attrs.get(SCIENTIFIC_IDENTITY_ATTR)
    payload: Mapping[str, Any] = {}
    if identity is not None:
        payload, digest = _identity_payload(identity, where=f"Mask run {mask_path!r}")
        if expected_identity is not None and digest != expected_identity:
            raise EyeGeometryPixelSourceError(
                f"Mask run {mask_path!r} identity {digest} is not the bound source {expected_identity}."
            )
    elif expected_identity is not None:
        raise EyeGeometryPixelSourceError(f"Mask run {mask_path!r} lacks the bound scientific identity.")
    try:
        recorded = mask_run_recorded_pixels_sha256(mask)
    except ValueError as exc:
        raise EyeGeometryPixelSourceError(f"Mask run {mask_path!r}: {exc}") from exc
    pixels = payload.get("pixels") if isinstance(payload.get("pixels"), Mapping) else {}
    contract = pixels.get("pixel_contract")
    recorded_contract = (
        contract.get("name") if isinstance(contract, Mapping) else attrs.get("source_roi_pixel_contract_name")
    )
    identity_crop = payload.get("crop") if isinstance(payload.get("crop"), Mapping) else {}
    geometry_crop = str(identity_crop.get("run_id") or "") if payload else _legacy_mask_source_crop_run(attrs)
    pixel_crop_name = str(attrs.get("source_pixel_crop_run") or geometry_crop)
    if not pixel_crop_name:
        raise EyeGeometryPixelSourceError(f"Mask run {mask_path!r} records no source crop run.")
    crop = crops.get(pixel_crop_name) or _load_pixel_crop(root, pixel_crop_name, geometry_crop)
    crops[pixel_crop_name] = crop
    required = authoritative_crop_roi_pixel_contract(crop.group, run_id=crop.name)
    contract_name = None if required is None else required.get("name")
    # A mask run that predates contract recording inherits its crop's authority;
    # a recorded contract must equal it.
    if contract_name not in ADMITTED_PIXEL_CONTRACT_NAMES or (
        recorded_contract is not None and recorded_contract != contract_name
    ):
        raise EyeGeometryPixelSourceError(
            f"Mask run {mask_path!r} pixel contract {recorded_contract!r} and crop "
            f"{crop.name!r} authority {contract_name!r} are not one admitted contract."
        )
    # Pixel crop rows for the refined rows, by exact instance key.
    positions = np.searchsorted(crop.sorted_keys, refined_keys)
    if np.any(positions >= crop.sorted_keys.size) or not np.array_equal(crop.sorted_keys[positions], refined_keys):
        raise EyeGeometryPixelSourceError(f"Pixel crop {crop.name!r} lacks rows of refined interval [{start}, {stop}).")
    pixel_rows = np.asarray(crop.key_order[positions], dtype=np.int64)
    detail = _trace_detail(mask, mask_path, refined_keys, pixel_rows, crop.name, geometry_crop, pixels)
    scope = PixelDigestScope(
        index=index,
        row_start=start,
        row_stop=stop,
        mask_run_path=mask_path,
        recorded_pixels_sha256=recorded if detail is None else None,
        traced=detail is None,
        trace=trace,
        trace_detail=detail,
        pixel_crop_run=crop.name,
    )
    return scope, pixel_rows, str(contract_name)


def _legacy_mask_source_crop_run(attrs: Mapping[str, Any]) -> str:
    """Crop run of a mask run that predates its scientific identity (and pixel digest).

    Runs with an identity bind the crop run digest-verified in ``crop.run_id``;
    only identity-less historical runs fall back to this lineage attr.
    """

    return str(attrs.get("source_crop_run") or "")


def _trace_detail(
    mask: Any,
    mask_path: str,
    refined_keys: np.ndarray,
    pixel_rows: np.ndarray,
    pixel_crop: str,
    geometry_crop: str,
    pixels: Mapping[str, Any],
) -> str | None:
    """Return None when the recorded digest provably covers these rows in this order."""

    if "instance_key" not in mask or "source_crop_row_ids" not in mask:
        return "mask run lacks instance_key/source_crop_row_ids"
    mask_keys = np.asarray(mask["instance_key"][:], dtype=np.uint64)
    if not np.array_equal(mask_keys, refined_keys):
        return "mask run rows differ from the refined interval by instance_key"
    decoded_shape = pixels.get("decoded_shape")
    if isinstance(decoded_shape, list) and decoded_shape and int(decoded_shape[0]) != refined_keys.size:
        return "recorded decoded_shape row count differs from the interval"
    mask_crop_rows = np.asarray(mask["source_crop_row_ids"][:], dtype=np.int64)
    if pixel_crop == geometry_crop:
        if not np.array_equal(mask_crop_rows, pixel_rows):
            return "mask source_crop_row_ids differ from the pixel crop rows"
        return None
    rebase = mask.attrs.get(GEOMETRY_CROP_REBASE_ATTR)
    if not isinstance(rebase, Mapping) or (
        rebase.get("pixel_source_crop_run") != pixel_crop
        or rebase.get("geometry_crop_run") != geometry_crop
        or rebase.get("row_count") != int(refined_keys.size)
    ):
        return "geometry rebase evidence is absent or binds other crops"
    mapping = np.ascontiguousarray(np.column_stack((pixel_rows, mask_crop_rows)).astype("<i8", copy=False))
    if hashlib.sha256(mapping.view(np.uint8)).hexdigest() != rebase.get("row_mapping_sha256"):
        return "geometry rebase row mapping differs from the instance-key mapping"
    return None


def _load_pixel_crop(root: Any, name: str, geometry_crop: str) -> _PixelCrop:
    group = _get(root, f"crop_runs/{name}")
    if not _is_group(group):
        raise EyeGeometryPixelSourceError(f"Pixel crop run {name!r} is absent.")
    roi_size = group.attrs.get("roi_size")
    if not isinstance(roi_size, (list, tuple)) or len(roi_size) != 2:
        raise EyeGeometryPixelSourceError(f"Pixel crop run {name!r} lacks roi_size.")
    shapes = {
        shape
        for shape in (
            resolve_hybrid_crop_source_frame_shape(group, run_id=name),
            strict_crop_source_frame_shape(group, run_id=name),
            _strict_geometry_frame_shape(root, geometry_crop) if geometry_crop != name else None,
        )
        if shape is not None
    }
    if len(shapes) != 1:
        raise EyeGeometryPixelSourceError(
            f"Pixel crop run {name!r} has {'no' if not shapes else 'conflicting'} signed source-frame shape."
        )
    keys = np.asarray(group["instance_key"][:], dtype=np.uint64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    if sorted_keys.size and np.any(sorted_keys[1:] == sorted_keys[:-1]):
        raise EyeGeometryPixelSourceError(f"Pixel crop run {name!r} instance keys are not unique.")
    return _PixelCrop(
        name=name,
        group=group,
        roi_shape=(int(roi_size[0]), int(roi_size[1])),
        frame_shape=tuple(int(v) for v in next(iter(shapes))),  # type: ignore[arg-type]
        origins=np.asarray(group["roi_coordinates_full"][:], dtype=np.int64),
        sorted_keys=sorted_keys,
        key_order=order,
    )


def _strict_geometry_frame_shape(root: Any, geometry_crop: str) -> tuple[int, int] | None:
    group = _get(root, f"crop_runs/{geometry_crop}") if geometry_crop else None
    return strict_crop_source_frame_shape(group, run_id=geometry_crop) if _is_group(group) else None


def _open_pixel_source(
    root: Any,
    archive: Path,
    crop: _PixelCrop,
    *,
    cache_paths: Sequence[tuple[Path, bool]],
    verify_cache_payload: bool,
    reader_factory: Callable[[Path], Any],
) -> None:
    """Priority: (a) a bound flat ROI cache; (b) the acquisition crop video on CPU."""

    reference = build_crop_run_reference(crop.group, run_id=crop.name)
    seen: set[Path] = set()
    for path, explicit in cache_paths:
        resolved = path.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        manifest = load_flat_roi_cache_manifest(resolved)
        source = manifest.get("source") if isinstance(manifest.get("source"), Mapping) else {}
        if source.get("crop_run_name") != crop.name:
            if explicit:
                raise EyeGeometryPixelSourceError(
                    f"Flat ROI cache {resolved} holds crop run {source.get('crop_run_name')!r}, "
                    f"not the pixel crop {crop.name!r}."
                )
            continue
        if source.get("crop_run_reference") != reference:
            raise EyeGeometryPixelSourceError(
                f"Flat ROI cache {resolved} does not bind crop run reference {reference}."
            )
        verification = verify_flat_roi_cache_payload(resolved) if verify_cache_payload else None
        crop.source = CropImageSource.open(
            root,
            crop_run=crop.name,
            zarr_path=archive,
            roi_cache_policy="never",
            roi_cache_manifest=resolved,
            roi_cache_expected_archive_path=archive,
            acquisition_crop_reader_factory=reader_factory,
        )
        crop.source_kind = PIXEL_SOURCE_FLAT_ROI_CACHE
        crop.cache_manifest_path = str(resolved)
        crop.cache_payload_verification = verification
        return
    if "source_crop_video_frame_indices" not in crop.group:
        crop.unavailable_reason = UNAVAILABLE_FULL_FRAME_GPU_ONLY
        return
    supplemental = crop.group.attrs.get("supplemental_roi_cache_manifest")
    try:
        if verify_cache_payload and isinstance(supplemental, str) and supplemental:
            # A missing supplement makes rows unavailable; a changed one is refused.
            crop.supplemental_payload_verification = verify_flat_roi_cache_payload(supplemental)
    except FileNotFoundError as exc:
        crop.unavailable_reason = f"{UNAVAILABLE_SOURCE_OPEN_FAILED}: {type(exc).__name__}: {exc}"
        return
    try:
        crop.source = CropImageSource.open(
            root,
            crop_run=crop.name,
            zarr_path=archive,
            roi_cache_policy="never",
            acquisition_crop_reader_factory=reader_factory,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        crop.source = None
        crop.unavailable_reason = f"{UNAVAILABLE_SOURCE_OPEN_FAILED}: {type(exc).__name__}: {exc}"
        return
    if crop.source.frame_source_kind != "acquisition_crop_video":
        crop.source.close()
        crop.source = None
        crop.unavailable_reason = UNAVAILABLE_FULL_FRAME_GPU_ONLY
        return
    crop.source_kind = PIXEL_SOURCE_ACQUISITION_CROP_VIDEO_CPU


__all__ = [
    "DEFAULT_MAX_BLOCK_ROWS",
    "EyeGeometryPixelDigestMismatchError",
    "EyeGeometryPixelReader",
    "EyeGeometryPixelReaderResult",
    "EyeGeometryPixelSourceError",
    "EyeGeometryPixelVerificationError",
    "PIXEL_SOURCE_ACQUISITION_CROP_VIDEO_CPU",
    "PIXEL_SOURCE_FLAT_ROI_CACHE",
    "PIXEL_SOURCE_UNAVAILABLE",
    "PixelDigestScope",
    "PixelRows",
    "PyAvLumaFrameReader",
    "TRACE_RAW_RECEIPT_WORKERS",
    "TRACE_REFINED_IDENTITY",
    "TRACE_REFINED_RECEIPT_WORKERS",
    "TRACE_SHARD_RUN_PATHS_ATTR",
    "TRACE_SOURCE_RUN_ATTR",
    "UNAVAILABLE_FULL_FRAME_GPU_ONLY",
    "UNAVAILABLE_SOURCE_OPEN_FAILED",
    "resolve_refined_run_from_bundle",
    "roi_in_frame_mask",
]
