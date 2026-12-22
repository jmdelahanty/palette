"""Verified pixel reader for ``analysis/eye_geometry_runs``.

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

* maps refined-run rows onto recorded digests with the eye-geometry
  contract's :func:`~fisheye.shared.eye_geometry_run_contract.trace_pixel_digest_scopes`,
  the same function the run validator re-runs, so the reader and the
  validator agree on what counts as proof;
* serves pixels only through Palette's sanctioned ``CropImageSource`` paths:
  a flat ROI cache bound to the pixel crop run (manifest, crop-run reference
  and payload SHA-256 verified), or the acquisition crop video decoded by
  ``CropImageSource``'s own sequential PyNvVideoCodec luma reader (the
  decoder mask inference uses under the ``orange_mono_pynvvc_luma*`` pixel
  contracts), with hybrid supplemental rows served from the crop run's own
  contract-checked supplemental flat cache.  Full-frame camera video is never
  used: such rows are reported unavailable, never substituted.  A cache
  manifest without a payload SHA-256 is accepted: its rows are proven by
  their digest scope when that scope has a recorded digest and are recorded
  as unproven otherwise (``cache_payload_authentication``);
* re-hashes served rows per scope in the inference grammar and compares with
  the recorded digest at the end of each scope.  A mismatch raises.  Rows
  served out of order, twice, or with a gap inside a scope raise.

Decode backend.  The recorded ``decode_backend`` always names what produced
the bytes.  Without an ``acquisition_crop_reader_factory`` the reader uses
``CropImageSource``'s default reader and records
:data:`~fisheye.shared.eye_geometry_run_contract.DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA`.
An injected factory (tests) must carry a ``decode_backend`` attribute from
:data:`~fisheye.shared.eye_geometry_run_contract.INJECTED_FRAME_READER_DECODE_BACKENDS`;
an undeclared factory, or one claiming the PyNvVC or flat-cache name, is
refused.  Opening the reader (and so ``plan``) creates no decoder: the
default reader opens its PyNvVC decoder on the first frame read.

Each digest scope can be read by its own reader (:meth:`EyeGeometryPixelReader.open`
in another process with the same options, rows of that scope only); the
driver then merges each scope's outcome into its own reader with
:meth:`EyeGeometryPixelReader.adopt_scope_outcome`, which applies the same
digest rule, so the binding is the one a single reader would build.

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
from fisheye.shared.eye_geometry_pixel_provider import (
    EyeGeometryPixelBindingInputs,
    EyeGeometryPixelBlock,
    EyeGeometryPixelSourceContext,
)
from fisheye.shared.eye_geometry_run_contract import (
    DECODE_BACKEND_FLAT_ROI_CACHE,
    DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA,
    INJECTED_FRAME_READER_DECODE_BACKENDS,
    TRACE_RAW_RECEIPT_WORKERS,
    TRACE_REFINED_IDENTITY,
    TRACE_REFINED_RAW_CORE_MEMBER,
    TRACE_REFINED_RECEIPT_WORKERS,
    TRACE_SHARD_RUN_PATHS_ATTR,
    TRACE_SOURCE_RUN_ATTR,
    EyeGeometryPixelTraceError,
    PixelDigestScope,
    build_pixel_source_binding,
    trace_pixel_digest_scopes,
)
from fisheye.shared.flat_roi_cache import (
    load_flat_roi_cache_manifest,
    verify_flat_roi_cache_payload,
)
from fisheye.shared.hybrid_crop_provider import resolve_hybrid_crop_source_frame_shape
from fisheye.shared.zarr.crop_consumer import (
    build_crop_run_reference,
    strict_crop_fixed_roi_shape,
    strict_crop_source_frame_shape,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    validate_subject_mask_bundle_manifest,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
)
from fisheye.shared.zarr_io import open_zarr_root

REFINED_RUNS_PARENT = "refined_subject_masks_runs"
SUBJECT_MASK_BUNDLE_RUNS_PARENT = "subject_mask_bundle_runs"

# Pixel source actually used for one pixel crop run.
PIXEL_SOURCE_FLAT_ROI_CACHE = "flat_roi_cache"
PIXEL_SOURCE_ACQUISITION_CROP_VIDEO = "acquisition_crop_video"
PIXEL_SOURCE_UNAVAILABLE = "unavailable"

UNAVAILABLE_FULL_FRAME_GPU_ONLY = "pixel_source_requires_full_frame_gpu_decode"
UNAVAILABLE_SOURCE_OPEN_FAILED = "pixel_source_open_failed"

# How the payload bytes of a flat ROI cache the reader serves rows from are
# authenticated (one entry per cache, ``cache_payload_authentication``).
CACHE_ROLE_WHOLE_RUN = "flat_roi_cache"
CACHE_ROLE_HYBRID_SUPPLEMENT = "hybrid_supplemental_flat_roi_cache"
# The manifest records array.sha256: apply hashes the payload before use (a
# mismatch raises); the plan reads metadata only and reports it as pending.
CACHE_PAYLOAD_SHA256_VERIFIED = "payload_sha256_verified"
CACHE_PAYLOAD_SHA256_PENDING = "payload_sha256_recorded_verified_when_opened_for_apply"
# The manifest records no array.sha256 (the supplement inference wrote for the
# 10-17 walkthrough recording does this).  Not fatal: the rows it serves are
# still hashed into their digest scope.
CACHE_PAYLOAD_SHA256_ABSENT_NO_ROWS = "payload_sha256_absent_no_rows_served"
# Every digest scope holding rows served from the cache has a recorded
# inference digest, so the scope comparison proves those bytes.
CACHE_PAYLOAD_SHA256_ABSENT_COVERED = "payload_sha256_absent_rows_covered_by_recorded_scope_digest"
# Some digest scope holding such rows has no recorded digest: those bytes are
# unproven.  The run is already labelled unverified by that scope; this note
# says that the cache payload itself was not authenticated either.
CACHE_PAYLOAD_SHA256_ABSENT_UNPROVEN = "payload_sha256_absent_rows_unproven_scope_has_no_recorded_digest"

DEFAULT_MAX_BLOCK_ROWS = 4096

_CACHE_PATH_ATTRS = ("source_roi_cache_canonical_path", "source_roi_cache_alias_manifest")


class EyeGeometryPixelSourceError(ValueError):
    """The refined run's pixels cannot be resolved or served as bound."""


class EyeGeometryPixelVerificationError(RuntimeError):
    """A digest scope cannot be verified (order, gaps, duplicates, gaps in availability)."""


class EyeGeometryPixelDigestMismatchError(EyeGeometryPixelVerificationError):
    """Served pixels differ from the digest mask inference recorded.  Never 'unverified'."""


# ---------------------------------------------------------------------------
# in_frame (the zero-padding convention of CropImageSource._crop_from_top_left)
# ---------------------------------------------------------------------------


PIXEL_PADDING_IN_FRAME_DERIVATION = (
    "geometry_roi_top_left_and_roi_shape_against_camera_frame_shape_not_pixel_values"
)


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


@dataclass
class _PixelCrop:
    name: str
    group: Any
    roi_shape: tuple[int, int]
    frame_shape: tuple[int, int]
    origins: np.ndarray
    source: CropImageSource | None = None
    source_kind: str = PIXEL_SOURCE_UNAVAILABLE
    unavailable_reason: str | None = None
    cache_manifest_path: str | None = None
    cache_payload_verification: dict[str, Any] | None = None
    cache_payload_sha256_recorded: bool | None = None
    supplemental_manifest_path: str | None = None
    supplemental_payload_sha256_recorded: bool | None = None
    supplemental_payload_verification: dict[str, Any] | None = None
    # The decode backend of the acquisition crop video reader (declared rule
    # in resolve_acquisition_decode_backend).
    acquisition_decode_backend: str = DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA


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
    decode_backend: str


def resolve_acquisition_decode_backend(factory: Callable[[Path], Any] | None) -> str:
    """The decode backend a run records for acquisition crop video rows.

    ``None`` is ``CropImageSource``'s own sequential PyNvVC luma reader.  An
    injected factory must declare its backend in a ``decode_backend``
    attribute, one of ``INJECTED_FRAME_READER_DECODE_BACKENDS``; an
    undeclared factory or one naming any other backend is refused, so a run
    read by an injected reader can never be recorded as PyNvVC.
    """

    if factory is None:
        return DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA
    declared = getattr(factory, "decode_backend", None)
    if declared not in INJECTED_FRAME_READER_DECODE_BACKENDS:
        raise EyeGeometryPixelSourceError(
            f"An injected acquisition_crop_reader_factory must declare decode_backend as one of "
            f"{sorted(INJECTED_FRAME_READER_DECODE_BACKENDS)}; {factory!r} declares {declared!r}. "
            "Omit the factory to use CropImageSource's PyNvVC reader."
        )
    return str(declared)


def _get(root: Any, path: str) -> Any:
    try:
        return root[path]
    except (KeyError, FileNotFoundError):
        return None


def _is_group(node: Any) -> bool:
    return node is not None and hasattr(node, "attrs") and not hasattr(node, "dtype")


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
        pixel_rows: np.ndarray,
        pixel_crop: _PixelCrop,
        pixel_contract_name: str,
        unverified_reason: str | None,
        max_block_rows: int,
        cache_payload_authentication: Sequence[Mapping[str, Any]] = (),
        open_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.refined_run_name = refined_run_name
        self.cache_payload_authentication = tuple(dict(item) for item in cache_payload_authentication)
        self._refined = refined_group
        self.row_count = int(row_count)
        self.roi_shape = roi_shape
        self.scopes = tuple(scopes)
        self._pixel_rows = np.asarray(pixel_rows, dtype=np.int64)
        self._crop = pixel_crop
        self.pixel_contract_name = pixel_contract_name
        self._unverified_reason = unverified_reason
        self.crop_run_reference = build_crop_run_reference(pixel_crop.group, run_id=pixel_crop.name)
        self.max_block_rows = int(max_block_rows)
        self._states = [_ScopeState(scope) for scope in self.scopes]
        self._scope_starts = np.asarray([scope.row_start for scope in self.scopes], dtype=np.int64)
        self.padding_nonzero_rows = 0
        # The keyword arguments of ``open`` (besides ``root``), so a worker
        # process can open an equal reader for one digest scope.
        self.open_options = dict(open_options or {})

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
        acquisition_crop_reader_factory: Callable[[Path], Any] | None = None,
        max_block_rows: int = DEFAULT_MAX_BLOCK_ROWS,
    ) -> "EyeGeometryPixelReader":
        """Resolve digest scopes and open the pixel source; reads no pixels.

        ``acquisition_crop_reader_factory`` None (the default) is
        ``CropImageSource``'s own PyNvVC reader, which opens its decoder only
        when the first frame is read; an injected factory must declare its
        ``decode_backend`` (see :func:`resolve_acquisition_decode_backend`).

        ``verify_cache_payload`` hashes the payload of every flat ROI cache
        whose manifest records ``array.sha256`` (a mismatch raises).  Whether a
        manifest records one is read from metadata in both modes, so a plan
        (``verify_cache_payload=False``) and an apply agree on acceptance; see
        ``cache_payload_authentication`` in :meth:`describe`.
        """

        if (refined_run_name is None) == (bundle_id is None):
            raise ValueError("Pass exactly one of refined_run_name or bundle_id.")
        acquisition_decode_backend = resolve_acquisition_decode_backend(acquisition_crop_reader_factory)
        if refined_run_name is None:
            refined_run_name = resolve_refined_run_from_bundle(root, str(bundle_id))
        if not refined_run_name or "/" in refined_run_name:
            raise ValueError("refined_run_name must be one exact run name.")
        archive = Path(archive_path).expanduser().resolve()
        refined = _get(root, f"{REFINED_RUNS_PARENT}/{refined_run_name}")
        if not _is_group(refined):
            raise EyeGeometryPixelSourceError(f"Refined run {refined_run_name!r} does not exist.")
        masks = refined.get("masks_roi") if hasattr(refined, "get") else None
        roi_shape_masks = tuple(int(v) for v in masks.shape[-2:]) if masks is not None else None
        try:
            trace = trace_pixel_digest_scopes(root, refined_run_name, archive_path=archive)
        except EyeGeometryPixelTraceError as exc:
            raise EyeGeometryPixelSourceError(str(exc)) from exc
        crop = _load_pixel_crop(
            root,
            trace.pixel_crop_run,
            sorted({scope.geometry_crop_run for scope in trace.scopes if scope.geometry_crop_run}),
        )
        crop.acquisition_decode_backend = acquisition_decode_backend
        if roi_shape_masks is not None and roi_shape_masks != crop.roi_shape:
            raise EyeGeometryPixelSourceError("Refined mask ROI shape differs from the pixel crop ROI shape.")
        # (path, explicit): an explicit cache of another crop run is refused;
        # a cache path recorded by inference is used only if it is this crop's.
        cache_paths = [(Path(path), True) for path in flat_roi_cache_manifests]
        if discover_inference_caches:
            for path in dict.fromkeys(scope.mask_run_path for scope in trace.scopes):
                attrs = _get(root, path).attrs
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
        authentication = _cache_payload_authentication(crop, trace)
        return cls(
            refined_run_name=refined_run_name,
            refined_group=refined,
            row_count=trace.row_count,
            roi_shape=crop.roi_shape,
            scopes=trace.scopes,
            pixel_rows=trace.pixel_rows,
            pixel_crop=crop,
            pixel_contract_name=trace.pixel_contract_name,
            unverified_reason=trace.unverified_reason,
            max_block_rows=max_block_rows,
            cache_payload_authentication=authentication,
            open_options={
                "archive_path": archive,
                "refined_run_name": refined_run_name,
                "flat_roi_cache_manifests": tuple(Path(path) for path in flat_roi_cache_manifests),
                "discover_inference_caches": bool(discover_inference_caches),
                "verify_cache_payload": bool(verify_cache_payload),
                "acquisition_crop_reader_factory": acquisition_crop_reader_factory,
                "max_block_rows": int(max_block_rows),
            },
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

    @property
    def decode_backend(self) -> str | None:
        """The contract's decode-backend name for the open pixel source (None: unavailable)."""

        return {
            PIXEL_SOURCE_FLAT_ROI_CACHE: DECODE_BACKEND_FLAT_ROI_CACHE,
            PIXEL_SOURCE_ACQUISITION_CROP_VIDEO: self._crop.acquisition_decode_backend,
        }.get(self._crop.source_kind)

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
            "decode_backend": self.decode_backend,
            "unavailable_reason": self._crop.unavailable_reason,
            "unverified_reason": self._unverified_reason,
            "flat_roi_cache_manifest": self._crop.cache_manifest_path,
            "supplemental_flat_roi_cache_manifest": self._crop.supplemental_manifest_path,
            "flat_roi_cache_payload_verification": self._crop.cache_payload_verification,
            "supplemental_cache_payload_verification": self._crop.supplemental_payload_verification,
            "cache_payload_authentication": [dict(item) for item in self.cache_payload_authentication],
            "scopes": [
                {
                    "row_start": s.row_start,
                    "row_stop": s.row_stop,
                    "mask_run_path": s.mask_run_path,
                    "mask_rows": [s.mask_row_start, s.mask_row_stop],
                    "recorded_pixels_sha256": s.recorded_pixels_sha256,
                    "digest_evidence": s.digest_evidence,
                    "source_run_path": s.source_run_path,
                    "traced": s.traced,
                    "trace": s.trace,
                    "trace_detail": s.trace_detail,
                }
                for s in self.scopes
            ],
        }

    def row_availability(self, row_start: int, row_stop: int) -> np.ndarray:
        """``bool [n]``: which rows the open source can serve (without reading pixels)."""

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
        if self.decode_backend is None:
            raise EyeGeometryPixelVerificationError("No pixel source is open; nothing was decoded.")
        return EyeGeometryPixelReaderResult(
            pixel_contract_name=self.pixel_contract_name,
            crop_run_reference=dict(self.crop_run_reference),
            comparisons=comparisons,
            unverified_reason=self._unverified_reason,
            decode_backend=self.decode_backend,
        )

    def scope_status(self) -> list[dict[str, Any]]:
        """Per digest scope: rows served so far, recorded and consumed digests, failure.

        Read-only progress report (``verify-pixels``); never raises for an
        unfinished scope.  ``matches`` is None until the scope is complete or
        when no digest was recorded.
        """

        report: list[dict[str, Any]] = []
        for state in self._states:
            scope = state.scope
            recorded = scope.recorded_pixels_sha256
            report.append(
                {
                    "row_start": scope.row_start,
                    "row_stop": scope.row_stop,
                    "mask_run_path": scope.mask_run_path,
                    "rows_served": int(state.cursor),
                    "recorded_pixels_sha256": recorded,
                    "consumed_pixels_sha256": state.consumed,
                    "matches": (
                        None
                        if recorded is None or state.consumed is None
                        else state.consumed == recorded
                    ),
                    "failure": state.failure,
                }
            )
        return report

    # -- one digest scope read by another reader (per-scope workers) ---------

    def rows_with_out_of_frame_padding(self) -> int:
        """Rows whose crop box crosses the camera frame edge (geometry only).

        These are the rows that have ``in_frame`` False pixels, i.e. the only
        rows on which :attr:`padding_nonzero_rows` can be counted.
        """

        origins = self._crop.origins[self._pixel_rows]
        roi_h, roi_w = self.roi_shape
        frame_h, frame_w = self._crop.frame_shape
        return int(
            np.count_nonzero(
                (origins[:, 0] < 0)
                | (origins[:, 1] < 0)
                | (origins[:, 0] + roi_w > frame_w)
                | (origins[:, 1] + roi_h > frame_h)
            )
        )

    def padding_record(self) -> dict[str, Any]:
        """Report of the zero-padding assumption behind ``in_frame`` (JSON-ready).

        ``in_frame`` is derived from geometry (the crop box against the camera
        frame), never from pixel values.  ``padding_nonzero_rows`` counts the
        served rows with at least one non-zero pixel where that geometry says
        out of frame (summed over adopted per-scope outcomes).  Report only:
        nothing is refused on it.
        """

        return {
            "in_frame_derivation": PIXEL_PADDING_IN_FRAME_DERIVATION,
            "rows_with_out_of_frame_padding": self.rows_with_out_of_frame_padding(),
            "padding_nonzero_rows": int(self.padding_nonzero_rows),
            "rows_counted": int(sum(state.cursor for state in self._states)),
        }

    def source_identity(self) -> dict[str, Any]:
        """What a second reader of this run must resolve identically (JSON-ready)."""

        return {
            "refined_run": self.refined_run_name,
            "row_count": self.row_count,
            "pixel_crop_run": self._crop.name,
            "pixel_contract_name": self.pixel_contract_name,
            "crop_run_reference": dict(self.crop_run_reference),
            "pixel_source_kind": self._crop.source_kind,
            "decode_backend": self.decode_backend,
            "flat_roi_cache_manifest": self._crop.cache_manifest_path,
            "supplemental_flat_roi_cache_manifest": self._crop.supplemental_manifest_path,
            "unverified_reason": self._unverified_reason,
        }

    def scope_outcome(self, index: int) -> dict[str, Any]:
        """The verification outcome of digest scope ``index`` (picklable, small).

        Taken by a reader that served exactly that scope's rows; merged into
        the driver's reader with :meth:`adopt_scope_outcome`.
        """

        state = self._states[int(index)]
        return {
            "index": int(index),
            "scope": state.scope,
            "rows_served": int(state.cursor),
            "consumed_pixels_sha256": state.consumed,
            "failure": state.failure,
            "padding_nonzero_rows": int(self.padding_nonzero_rows),
            "source_identity": self.source_identity(),
        }

    def adopt_scope_outcome(self, outcome: Mapping[str, Any]) -> None:
        """Record a digest scope that another reader of the same run served.

        Refused unless that reader resolved the same pixel source and the
        same scope, served every row of it exactly once, and this reader has
        not served any row of it.  The recorded-digest rule is the one
        :meth:`read_rows` applies: a mismatch raises
        :class:`EyeGeometryPixelDigestMismatchError`.  After every scope is
        adopted (or served), :meth:`result` returns the binding a single
        reader would have built.
        """

        index = int(outcome["index"])
        if not 0 <= index < len(self._states):
            raise EyeGeometryPixelVerificationError(f"No digest scope {index}.")
        state = self._states[index]
        scope = state.scope
        where = f"Digest scope {scope.mask_run_path} [{scope.row_start}, {scope.row_stop})"
        if outcome.get("source_identity") != self.source_identity():
            raise EyeGeometryPixelVerificationError(f"{where}: the worker's reader resolved another pixel source.")
        if outcome.get("scope") != scope:
            raise EyeGeometryPixelVerificationError(f"{where}: the worker's reader traced another scope.")
        if state.cursor or state.consumed is not None or state.failure is not None:
            raise EyeGeometryPixelVerificationError(f"{where}: rows were already served or adopted.")
        if outcome.get("failure") is not None:
            state.failure = str(outcome["failure"])
            raise EyeGeometryPixelVerificationError(f"{where}: {state.failure}.")
        consumed = outcome.get("consumed_pixels_sha256")
        if int(outcome.get("rows_served", -1)) != scope.row_count or not isinstance(consumed, str):
            raise EyeGeometryPixelVerificationError(
                f"{where}: only {outcome.get('rows_served')}/{scope.row_count} rows served."
            )
        state.cursor = scope.row_count
        state.consumed = consumed
        self.padding_nonzero_rows += int(outcome.get("padding_nonzero_rows", 0))
        recorded = scope.recorded_pixels_sha256
        if recorded is not None and consumed != recorded:
            state.failure = "digest mismatch"
            raise EyeGeometryPixelDigestMismatchError(
                f"Rows [{scope.row_start}, {scope.row_stop}) hash to {consumed}; "
                f"{scope.mask_run_path} recorded {recorded}."
            )

    def pixel_source_binding(self) -> dict[str, Any]:
        result = self.result()
        return build_pixel_source_binding(
            pixel_contract_name=result.pixel_contract_name,
            crop_run_reference=result.crop_run_reference,
            comparisons=list(result.comparisons),
            unverified_reason=result.unverified_reason,
            decode_backend=result.decode_backend,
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


def _load_pixel_crop(root: Any, name: str, geometry_crops: Sequence[str]) -> _PixelCrop:
    group = _get(root, f"crop_runs/{name}")
    if not _is_group(group):
        raise EyeGeometryPixelSourceError(f"Pixel crop run {name!r} is absent.")
    roi_size = group.attrs.get("roi_size")
    if roi_size is None:
        # Strict crop-v2 runs state their ROI shape in the fixed-size policy.
        roi_size = strict_crop_fixed_roi_shape(group, run_id=name)
    if not isinstance(roi_size, (list, tuple)) or len(roi_size) != 2:
        raise EyeGeometryPixelSourceError(f"Pixel crop run {name!r} lacks roi_size.")
    shapes = {
        shape
        for shape in (
            resolve_hybrid_crop_source_frame_shape(group, run_id=name),
            strict_crop_source_frame_shape(group, run_id=name),
            *(_strict_geometry_frame_shape(root, crop) for crop in geometry_crops if crop != name),
        )
        if shape is not None
    }
    if len(shapes) != 1:
        raise EyeGeometryPixelSourceError(
            f"Pixel crop run {name!r} has {'no' if not shapes else 'conflicting'} signed source-frame shape."
        )
    return _PixelCrop(
        name=name,
        group=group,
        roi_shape=(int(roi_size[0]), int(roi_size[1])),
        frame_shape=tuple(int(v) for v in next(iter(shapes))),  # type: ignore[arg-type]
        origins=np.asarray(group["roi_coordinates_full"][:], dtype=np.int64),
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
    reader_factory: Callable[[Path], Any] | None,
) -> None:
    """Priority: (a) a bound flat ROI cache; (b) the acquisition crop video.

    ``reader_factory`` None leaves ``CropImageSource`` its own PyNvVC reader.
    """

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
        recorded = _flat_cache_payload_sha256(resolved) is not None
        verification = (
            verify_flat_roi_cache_payload(resolved) if verify_cache_payload and recorded else None
        )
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
        crop.cache_payload_sha256_recorded = recorded
        return
    if "source_crop_video_frame_indices" not in crop.group:
        crop.unavailable_reason = UNAVAILABLE_FULL_FRAME_GPU_ONLY
        return
    # The attr names CropImageSource reads, in its order.
    supplemental = crop.group.attrs.get("supplemental_roi_cache_manifest") or crop.group.attrs.get(
        "supplemental_flat_roi_cache_manifest"
    )
    try:
        if isinstance(supplemental, str) and supplemental:
            # A missing supplement makes rows unavailable; a changed one is
            # refused; one without a recorded payload SHA-256 is accepted and
            # its rows are proven (or not) by their digest scopes.
            supplemental_path = Path(supplemental).expanduser().resolve()
            recorded = _flat_cache_payload_sha256(supplemental_path) is not None
            crop.supplemental_manifest_path = str(supplemental_path)
            crop.supplemental_payload_sha256_recorded = recorded
            if verify_cache_payload and recorded:
                crop.supplemental_payload_verification = verify_flat_roi_cache_payload(supplemental_path)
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
    crop.source_kind = PIXEL_SOURCE_ACQUISITION_CROP_VIDEO


def _flat_cache_payload_sha256(manifest_path: Path) -> str | None:
    """The payload SHA-256 a flat ROI cache manifest records; None when absent.

    Metadata only.  A present but malformed value is refused (by plan and
    apply alike); ``verify_flat_roi_cache_payload`` hashes the payload.
    """

    manifest = load_flat_roi_cache_manifest(manifest_path)
    array = manifest.get("array") if isinstance(manifest.get("array"), Mapping) else {}
    value = array.get("sha256")
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise EyeGeometryPixelSourceError(
            f"Flat ROI cache {manifest_path} records array.sha256 {value!r}, which is not "
            "lowercase hexadecimal SHA-256."
        )
    return value


def _cache_payload_authentication(crop: _PixelCrop, trace: Any) -> list[dict[str, Any]]:
    """Per flat ROI cache the open source serves rows from: how its bytes are proven.

    A cache whose manifest records ``array.sha256`` is hashed before use at
    apply.  A cache without one is accepted; the refined rows it serves are
    proven when every digest scope holding them has a recorded inference
    digest (the scope comparison then covers those bytes), and are recorded
    as unproven otherwise (the run is then unverified through that scope).
    """

    if crop.source_kind == PIXEL_SOURCE_FLAT_ROI_CACHE:
        role = CACHE_ROLE_WHOLE_RUN
        path = crop.cache_manifest_path
        recorded = crop.cache_payload_sha256_recorded
        verification = crop.cache_payload_verification
        served = np.ones(int(trace.row_count), dtype=bool)
    elif crop.source_kind == PIXEL_SOURCE_ACQUISITION_CROP_VIDEO and crop.supplemental_manifest_path:
        role = CACHE_ROLE_HYBRID_SUPPLEMENT
        path = crop.supplemental_manifest_path
        recorded = crop.supplemental_payload_sha256_recorded
        verification = crop.supplemental_payload_verification
        kinds = crop.group.get("source_pixel_kind_codes") if hasattr(crop.group, "get") else None
        if kinds is None:
            served = np.zeros(int(trace.row_count), dtype=bool)
        else:
            served = np.asarray(kinds[:], dtype=np.int64)[np.asarray(trace.pixel_rows, dtype=np.int64)] != 0
    else:
        return []
    holding = [scope for scope in trace.scopes if bool(served[scope.row_start : scope.row_stop].any())]
    without_digest = [scope for scope in holding if scope.recorded_pixels_sha256 is None]
    rows_served = int(np.count_nonzero(served))
    if recorded:
        status = CACHE_PAYLOAD_SHA256_VERIFIED if verification is not None else CACHE_PAYLOAD_SHA256_PENDING
    elif rows_served == 0:
        status = CACHE_PAYLOAD_SHA256_ABSENT_NO_ROWS
    elif without_digest:
        status = CACHE_PAYLOAD_SHA256_ABSENT_UNPROVEN
    else:
        status = CACHE_PAYLOAD_SHA256_ABSENT_COVERED
    return [
        {
            "cache_role": role,
            "manifest_path": str(path),
            "payload_sha256_recorded": bool(recorded),
            "payload_sha256_verified": verification is not None,
            "rows_served": rows_served,
            "digest_scopes_holding_rows": len(holding),
            "digest_scopes_holding_rows_without_recorded_digest": len(without_digest),
            "status": status,
        }
    ]


# ---------------------------------------------------------------------------
# The reader as the producer's pixel provider
# ---------------------------------------------------------------------------

PIXELS_UNAVAILABLE_POLICY = "refuse_run_when_any_row_cannot_be_served_v1"


class EyeGeometryPixelsUnavailableError(EyeGeometryPixelSourceError):
    """Some rows' pixels cannot be served; this version refuses the whole run."""


def require_all_rows_servable(reader: "EyeGeometryPixelReader") -> None:
    """Refuse, from metadata alone, a run with any row whose pixels cannot be served.

    The producer can store such rows as ``pixels_unavailable``, but the
    reader cannot bind a digest scope with unserved rows, so for this first
    version the run is refused before anything is written.
    """

    available = reader.row_availability(0, reader.row_count)
    missing = int(available.size - np.count_nonzero(available))
    if missing:
        raise EyeGeometryPixelsUnavailableError(
            f"{missing} of {reader.row_count} rows of {reader.refined_run_name!r} cannot be "
            f"served ({reader.unavailable_reason}); policy "
            f"{PIXELS_UNAVAILABLE_POLICY}: no eye-geometry run is produced."
        )


class EyeGeometryPixelReaderProvider:
    """:class:`~fisheye.shared.eye_geometry_pixel_provider.EyeGeometryPixelProvider` over the reader.

    ``comparison_row_ranges`` are the reader's digest scopes.  ``read_rows``
    serves any interval the producer asks for (split into reader blocks of at
    most ``max_block_rows``); the reader hashes what it serves per scope and
    the producer re-hashes what it receives, and the two digests must agree.
    Unavailable rows are refused at construction.
    """

    def __init__(self, reader: "EyeGeometryPixelReader", *, row_count: int, roi_shape_hw: tuple[int, int]) -> None:
        if reader.row_count != int(row_count) or tuple(reader.roi_shape) != tuple(int(v) for v in roi_shape_hw):
            raise EyeGeometryPixelSourceError(
                f"Reader serves {reader.row_count} rows of {reader.roi_shape}; the producer "
                f"expects {row_count} rows of {tuple(roi_shape_hw)}."
            )
        require_all_rows_servable(reader)
        self.reader = reader

    def comparison_row_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((scope.row_start, scope.row_stop) for scope in self.reader.scopes)

    def read_rows(self, row_start: int, row_stop: int) -> EyeGeometryPixelBlock:
        parts = list(self.reader.iter_blocks(int(row_start), int(row_stop), self.reader.max_block_rows))
        if not parts:
            raise EyeGeometryPixelSourceError(f"Empty interval [{row_start}, {row_stop}).")
        available = np.concatenate([part.available for part in parts])
        if not bool(available.all()):
            raise EyeGeometryPixelsUnavailableError(
                f"Rows in [{row_start}, {row_stop}) became unavailable while reading."
            )
        return EyeGeometryPixelBlock(
            pixels=np.concatenate([part.pixels for part in parts]),
            in_frame=np.concatenate([part.in_frame for part in parts]),
            available=available,
        )

    def pixel_binding_inputs(self) -> EyeGeometryPixelBindingInputs:
        result = self.reader.result()
        return EyeGeometryPixelBindingInputs(
            pixel_contract_name=result.pixel_contract_name,
            crop_run_reference=dict(result.crop_run_reference),
            comparisons=tuple(dict(item) for item in result.comparisons),
            unverified_reason=result.unverified_reason,
            decode_backend=result.decode_backend,
        )

    def describe(self) -> dict[str, Any]:
        return {**self.reader.describe(), "pixels_unavailable_policy": PIXELS_UNAVAILABLE_POLICY}

    # -- per-scope workers --------------------------------------------------

    def scope_worker_spec(self) -> dict[str, Any]:
        """Picklable description from which a worker opens an equal reader.

        See :func:`open_scope_reader`.  The worker serves one digest scope;
        the driver merges its outcome with :meth:`adopt_scope_outcome`.
        """

        return {
            "open_options": dict(self.reader.open_options),
            "source_identity": self.reader.source_identity(),
            "scopes": tuple(self.reader.scopes),
        }

    def adopt_scope_outcome(self, outcome: Mapping[str, Any]) -> None:
        self.reader.adopt_scope_outcome(outcome)

    def padding_record(self) -> dict[str, Any]:
        return self.reader.padding_record()

    def close(self) -> None:
        self.reader.close()


def open_eye_geometry_pixel_reader(
    context: EyeGeometryPixelSourceContext,
    *,
    flat_roi_cache_manifests: Sequence[str | Path] = (),
    discover_inference_caches: bool = True,
    verify_cache_payload: bool = True,
    acquisition_crop_reader_factory: Callable[[Path], Any] | None = None,
    max_block_rows: int = DEFAULT_MAX_BLOCK_ROWS,
) -> "EyeGeometryPixelReader":
    """Open the reader for the producer's refined run, read-only.

    ``acquisition_crop_reader_factory`` None is ``CropImageSource``'s own
    PyNvVC reader; no decoder is created until a frame is read.
    """

    if context.source_zarr_path is None:
        raise EyeGeometryPixelSourceError("The verified pixel reader needs a filesystem source archive.")
    root = open_zarr_root(context.source_zarr_path, mode="r")
    return EyeGeometryPixelReader.open(
        root,
        archive_path=context.source_zarr_path,
        refined_run_name=context.refined_run_name,
        flat_roi_cache_manifests=tuple(flat_roi_cache_manifests),
        discover_inference_caches=discover_inference_caches,
        verify_cache_payload=verify_cache_payload,
        acquisition_crop_reader_factory=acquisition_crop_reader_factory,
        max_block_rows=max_block_rows,
    )


def open_scope_reader(spec: Mapping[str, Any]) -> "EyeGeometryPixelReader":
    """Open, in a worker process, a reader equal to the one ``spec`` describes.

    ``spec`` is :meth:`EyeGeometryPixelReaderProvider.scope_worker_spec`.  The
    archive is opened read-only.  Flat ROI cache payloads are not hashed again
    (the driver verified them when it opened its reader; a cache without a
    recorded payload SHA-256 is proven by the scope digest as before).  The
    reader is refused unless it resolves the same pixel source and the same
    digest scopes as the driver's.
    """

    options = dict(spec["open_options"])
    options["verify_cache_payload"] = False
    archive = Path(options.pop("archive_path"))
    reader = EyeGeometryPixelReader.open(open_zarr_root(archive, mode="r"), archive_path=archive, **options)
    try:
        if reader.source_identity() != spec["source_identity"] or tuple(reader.scopes) != tuple(spec["scopes"]):
            raise EyeGeometryPixelVerificationError(
                "A worker's pixel reader resolved another pixel source or other digest scopes than the driver's."
            )
    except BaseException:
        reader.close()
        raise
    return reader


def eye_geometry_pixel_reader_provider_factory(
    *,
    flat_roi_cache_manifests: Sequence[str | Path] = (),
    discover_inference_caches: bool = True,
    verify_cache_payload: bool = True,
    acquisition_crop_reader_factory: Callable[[Path], Any] | None = None,
    max_block_rows: int = DEFAULT_MAX_BLOCK_ROWS,
) -> Callable[[EyeGeometryPixelSourceContext], EyeGeometryPixelReaderProvider]:
    """Producer pixel-provider factory backed by :class:`EyeGeometryPixelReader`."""

    def factory(context: EyeGeometryPixelSourceContext) -> EyeGeometryPixelReaderProvider:
        reader = open_eye_geometry_pixel_reader(
            context,
            flat_roi_cache_manifests=flat_roi_cache_manifests,
            discover_inference_caches=discover_inference_caches,
            verify_cache_payload=verify_cache_payload,
            acquisition_crop_reader_factory=acquisition_crop_reader_factory,
            max_block_rows=max_block_rows,
        )
        try:
            return EyeGeometryPixelReaderProvider(
                reader, row_count=context.row_count, roi_shape_hw=context.roi_shape_hw
            )
        except BaseException:
            reader.close()
            raise

    return factory


__all__ = [
    "PIXEL_PADDING_IN_FRAME_DERIVATION",
    "CACHE_PAYLOAD_SHA256_ABSENT_COVERED",
    "CACHE_PAYLOAD_SHA256_ABSENT_NO_ROWS",
    "CACHE_PAYLOAD_SHA256_ABSENT_UNPROVEN",
    "CACHE_PAYLOAD_SHA256_PENDING",
    "CACHE_PAYLOAD_SHA256_VERIFIED",
    "CACHE_ROLE_HYBRID_SUPPLEMENT",
    "CACHE_ROLE_WHOLE_RUN",
    "DEFAULT_MAX_BLOCK_ROWS",
    "EyeGeometryPixelDigestMismatchError",
    "EyeGeometryPixelReader",
    "EyeGeometryPixelReaderProvider",
    "EyeGeometryPixelsUnavailableError",
    "PIXELS_UNAVAILABLE_POLICY",
    "EyeGeometryPixelReaderResult",
    "EyeGeometryPixelSourceError",
    "EyeGeometryPixelVerificationError",
    "PIXEL_SOURCE_ACQUISITION_CROP_VIDEO",
    "PIXEL_SOURCE_FLAT_ROI_CACHE",
    "PIXEL_SOURCE_UNAVAILABLE",
    "PixelDigestScope",
    "PixelRows",
    "TRACE_RAW_RECEIPT_WORKERS",
    "TRACE_REFINED_IDENTITY",
    "TRACE_REFINED_RAW_CORE_MEMBER",
    "TRACE_REFINED_RECEIPT_WORKERS",
    "TRACE_SHARD_RUN_PATHS_ATTR",
    "TRACE_SOURCE_RUN_ATTR",
    "UNAVAILABLE_FULL_FRAME_GPU_ONLY",
    "UNAVAILABLE_SOURCE_OPEN_FAILED",
    "eye_geometry_pixel_reader_provider_factory",
    "open_eye_geometry_pixel_reader",
    "open_scope_reader",
    "resolve_acquisition_decode_backend",
    "require_all_rows_servable",
    "resolve_refined_run_from_bundle",
    "roi_in_frame_mask",
]
