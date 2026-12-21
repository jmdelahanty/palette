"""Pixel-provider interface the eye-geometry producer reads crop pixels through.

The producer of ``analysis/eye_geometry_runs`` (``fisheye.analysis.eye_geometry_runs``)
needs, for every refined-mask row, the uint8 grey crop the masks were
predicted from and a boolean ``in_frame`` mask (True on real camera pixels,
False on zero padding outside the camera frame).  It gets them only through an
:class:`EyeGeometryPixelProvider`.  After the last row it asks the provider for
the inputs of the contract's pixel binding
(:func:`fisheye.shared.eye_geometry_run_contract.build_pixel_source_binding`).

Call protocol (what the producer guarantees to a provider):

1. ``comparison_row_ranges()`` is called once, before any read.
2. ``read_rows(start, stop)`` is called from one thread of the driver process,
   in strictly ascending, gap-free intervals that tile ``[0, row_count)``:
   the first call starts at 0 and each later call starts where the previous
   one stopped.  Each row is requested exactly once.  Intervals never exceed
   the producer's compute block (``--compute-rows``), so a provider never has
   to hold more than one block.
3. ``pixel_binding_inputs()`` is called once, after the last ``read_rows``.

What a provider must guarantee:

* ``read_rows`` returns exactly ``stop - start`` rows in refined-run row order:
  ``pixels`` uint8 ``[n, H, W]`` and ``in_frame`` bool ``[n, H, W]`` with the
  refined run's ROI shape, and optionally ``available`` bool ``[n]``.  A row
  with ``available=False`` is measured as ``pixels_unavailable``; its pixel
  bytes are still part of the consumed digest, so they must be deterministic
  (zeros are conventional).  Values are the decoded pixels with no range
  stretch (``identity_no_range_stretch``).
* ``comparison_row_ranges()`` returns the ``(row_start, row_stop)`` of every
  comparison the binding will carry, in order, tiling ``[0, row_count)``.
  They are known before reading because the producer hashes the bytes it
  receives over exactly these ranges.
* ``pixel_binding_inputs().comparisons`` has one entry per range, in the same
  order, each ``{row_start, row_stop, mask_run_path,
  mask_run_recorded_pixels_sha256 (str or None), consumed_pixels_sha256}``.
  ``consumed_pixels_sha256`` is the SHA-256 of the concatenated C-order bytes
  of the ``pixels`` rows it returned for that range
  (:data:`~fisheye.shared.eye_geometry_run_contract.PIXEL_DIGEST_GRAMMAR`).
  The producer recomputes it from what it received and refuses the run when
  the two differ.  ``mask_run_path`` names a mask run in the SOURCE archive
  whose recorded digest is ``mask_run_recorded_pixels_sha256`` (None when the
  mask run records none).  A recorded digest that differs from the consumed
  one is a mismatch: the contract refuses it and the producer leaves the run
  unsealed.
* ``unverified_reason`` is None when every comparison carries a recorded
  digest, otherwise one of
  :data:`~fisheye.shared.eye_geometry_run_contract.PIXELS_UNVERIFIED_REASONS`.
* ``pixel_contract_name`` is one of the contract's admitted pixel contracts,
  ``crop_run_reference`` the reference of the crop run whose pixels were read,
  and ``decode_backend`` one of the contract's
  :data:`~fisheye.shared.eye_geometry_run_contract.PIXEL_DECODE_BACKENDS`.
* The comparisons must be exactly the digest scopes the contract traces from
  the refined run (``trace_pixel_digest_scopes``); the validator re-traces
  them from the source archive.

The verified implementation is
:class:`fisheye.shared.eye_geometry_pixel_source.EyeGeometryPixelReaderProvider`
(factory ``eye_geometry_pixel_reader_provider_factory``), the command line's
default.

A provider factory (:data:`EyeGeometryPixelProviderFactory`) receives an
:class:`EyeGeometryPixelSourceContext` naming the source archive and refined
run; the command-line entry point imports one by ``module:attribute``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from fisheye.shared.eye_geometry_run_contract import DECODE_BACKEND_CALLER_ARRAYS

__all__ = [
    "EyeGeometryPixelBindingInputs",
    "EyeGeometryPixelBlock",
    "EyeGeometryPixelProvider",
    "EyeGeometryPixelProviderError",
    "EyeGeometryPixelProviderFactory",
    "EyeGeometryPixelSourceContext",
    "InMemoryEyeGeometryPixelProvider",
    "require_comparison_row_ranges",
    "require_pixel_block",
]


class EyeGeometryPixelProviderError(ValueError):
    """A provider broke the call protocol or returned malformed pixels."""


@dataclass(frozen=True)
class EyeGeometryPixelSourceContext:
    """What a provider factory is told about the run it serves."""

    source_zarr_path: Path | None
    refined_run_name: str
    refined_run_path: str
    subject_mask_bundle_id: str | None
    row_count: int
    roi_shape_hw: tuple[int, int]


@dataclass(frozen=True)
class EyeGeometryPixelBlock:
    """Pixels for one contiguous row interval, in refined-run row order."""

    pixels: np.ndarray
    in_frame: np.ndarray
    available: np.ndarray | None = None


@dataclass(frozen=True)
class EyeGeometryPixelBindingInputs:
    """Inputs of ``build_pixel_source_binding`` once every row was read."""

    pixel_contract_name: str
    crop_run_reference: Mapping[str, Any]
    comparisons: tuple[Mapping[str, Any], ...]
    unverified_reason: str | None = None
    decode_backend: str | None = None


@runtime_checkable
class EyeGeometryPixelProvider(Protocol):
    def comparison_row_ranges(self) -> Sequence[tuple[int, int]]:
        ...

    def read_rows(self, row_start: int, row_stop: int) -> EyeGeometryPixelBlock:
        ...

    def pixel_binding_inputs(self) -> EyeGeometryPixelBindingInputs:
        ...


EyeGeometryPixelProviderFactory = Callable[
    [EyeGeometryPixelSourceContext], EyeGeometryPixelProvider
]


def require_comparison_row_ranges(
    ranges: Sequence[Sequence[int]], *, row_count: int
) -> tuple[tuple[int, int], ...]:
    """Return ranges as int pairs after proving they tile ``[0, row_count)``."""

    out: list[tuple[int, int]] = []
    cursor = 0
    for item in ranges:
        start, stop = (int(value) for value in item)
        if start != cursor or stop <= start:
            raise EyeGeometryPixelProviderError(
                f"Comparison row ranges must tile [0, {row_count}) in order; got {list(ranges)!r}."
            )
        out.append((start, stop))
        cursor = stop
    if cursor != int(row_count) or not out:
        raise EyeGeometryPixelProviderError(
            f"Comparison row ranges end at {cursor}, not {row_count}."
        )
    return tuple(out)


def require_pixel_block(
    block: Any, *, row_count: int, shape_hw: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate one block; return C-contiguous ``(pixels, in_frame, available)``."""

    if not isinstance(block, EyeGeometryPixelBlock):
        raise EyeGeometryPixelProviderError("read_rows must return an EyeGeometryPixelBlock.")
    expected = (int(row_count), int(shape_hw[0]), int(shape_hw[1]))
    pixels = np.asarray(block.pixels)
    in_frame = np.asarray(block.in_frame)
    if pixels.dtype != np.uint8 or pixels.shape != expected:
        raise EyeGeometryPixelProviderError(
            f"pixels must be uint8 {expected}; got {pixels.dtype} {pixels.shape}."
        )
    if in_frame.dtype != np.bool_ or in_frame.shape != expected:
        raise EyeGeometryPixelProviderError(
            f"in_frame must be bool {expected}; got {in_frame.dtype} {in_frame.shape}."
        )
    if block.available is None:
        available = np.ones(expected[0], dtype=bool)
    else:
        available = np.asarray(block.available)
        if available.dtype != np.bool_ or available.shape != (expected[0],):
            raise EyeGeometryPixelProviderError(
                f"available must be bool [{expected[0]}]; got {available.dtype} {available.shape}."
            )
    return (
        np.ascontiguousarray(pixels),
        np.ascontiguousarray(in_frame),
        np.ascontiguousarray(available),
    )


@dataclass
class InMemoryEyeGeometryPixelProvider:
    """Reference provider over arrays held in memory (tests, small canaries).

    ``comparisons`` lists ``{row_start, row_stop, mask_run_path,
    mask_run_recorded_pixels_sha256}``; ``consumed_pixels_sha256`` is computed
    from the rows actually returned.  ``consumed_digest_override`` (by
    comparison index) makes the provider claim another consumed digest, to
    test the producer's own recomputation.  ``reads`` records every
    ``(start, stop)`` served.
    """

    pixels: np.ndarray
    comparisons: Sequence[Mapping[str, Any]]
    pixel_contract_name: str
    crop_run_reference: Mapping[str, Any]
    in_frame: np.ndarray | None = None
    available: np.ndarray | None = None
    unverified_reason: str | None = None
    consumed_digest_override: Mapping[int, str] | None = None
    decode_backend: str = DECODE_BACKEND_CALLER_ARRAYS
    reads: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pixels = np.ascontiguousarray(self.pixels)
        if self.pixels.dtype != np.uint8 or self.pixels.ndim != 3:
            raise EyeGeometryPixelProviderError("pixels must be uint8 [rows, H, W].")
        rows = int(self.pixels.shape[0])
        self._ranges = require_comparison_row_ranges(
            [(item["row_start"], item["row_stop"]) for item in self.comparisons], row_count=rows
        )
        self._cursor = 0
        self._range_index = 0
        self._hasher = hashlib.sha256()
        self._consumed: list[str] = []

    def comparison_row_ranges(self) -> tuple[tuple[int, int], ...]:
        return self._ranges

    def read_rows(self, row_start: int, row_stop: int) -> EyeGeometryPixelBlock:
        start, stop = int(row_start), int(row_stop)
        if start != self._cursor or stop <= start or stop > self.pixels.shape[0]:
            raise EyeGeometryPixelProviderError(
                f"read_rows({start}, {stop}) breaks the ascending gap-free protocol at {self._cursor}."
            )
        self.reads.append((start, stop))
        pixels = self.pixels[start:stop]
        position = start
        while position < stop:
            range_stop = self._ranges[self._range_index][1]
            take = min(stop, range_stop)
            self._hasher.update(np.ascontiguousarray(self.pixels[position:take]).data)
            position = take
            if position == range_stop:
                self._consumed.append(self._hasher.hexdigest())
                self._hasher = hashlib.sha256()
                self._range_index += 1
        self._cursor = stop
        in_frame = (
            np.ones(pixels.shape, dtype=bool)
            if self.in_frame is None
            else np.asarray(self.in_frame[start:stop], dtype=bool)
        )
        available = None if self.available is None else np.asarray(self.available[start:stop], dtype=bool)
        return EyeGeometryPixelBlock(pixels=pixels, in_frame=in_frame, available=available)

    def pixel_binding_inputs(self) -> EyeGeometryPixelBindingInputs:
        if self._cursor != self.pixels.shape[0]:
            raise EyeGeometryPixelProviderError("pixel_binding_inputs called before every row was read.")
        overrides = dict(self.consumed_digest_override or {})
        comparisons = tuple(
            {
                "row_start": int(item["row_start"]),
                "row_stop": int(item["row_stop"]),
                "mask_run_path": str(item["mask_run_path"]),
                "mask_run_recorded_pixels_sha256": item.get("mask_run_recorded_pixels_sha256"),
                "consumed_pixels_sha256": overrides.get(index, self._consumed[index]),
            }
            for index, item in enumerate(self.comparisons)
        )
        return EyeGeometryPixelBindingInputs(
            pixel_contract_name=self.pixel_contract_name,
            crop_run_reference=dict(self.crop_run_reference),
            comparisons=comparisons,
            unverified_reason=self.unverified_reason,
            decode_backend=self.decode_backend,
        )
