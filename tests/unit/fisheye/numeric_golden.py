"""Machine-independent numerical preservation goldens.

A sha256 over the raw bytes of float arrays is a machine-dependent golden:
NumPy dispatches transcendental kernels by CPU (for example SVML on AVX-512
runners) and those differ from the libm/AVX2 kernels in the last bit.  The
preservation tests therefore keep two separate claims:

* provenance (exact, machine independent): the stored golden arrays, fed
  through the test's original digest, reproduce the digest captured at the
  pre-change commit, so the stored arrays *are* the captured outputs;
* preservation (live): the arrays computed now equal the stored arrays exactly
  for integer, boolean and byte arrays and in NaN/inf pattern, and within an
  explicit absolute tolerance for finite float values.

Stored arrays live in ``tests/fixtures/eye_angle_numeric_goldens/<name>.npz``.
They are written only when ``PALETTE_WRITE_NUMERIC_GOLDENS=1`` is set, and the
provenance assertion refuses any written file that does not reproduce the
historical digest.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "eye_angle_numeric_goldens"
WRITE_ENV = "PALETTE_WRITE_NUMERIC_GOLDENS"

# Degrees, and pixels (all fixture coordinates are < 200 px).  A one-ulp
# float32 perturbation of every input of ``_process_chunk`` moves outputs by at
# most 8.0e-5 deg and 1.5e-5 px; 5e-4 leaves a 6x margin and still rejects a
# 1e-3 deg change.
ANGLE_OR_PIXEL_ATOL = 5e-4
# Unit vectors and ratios (observed one-ulp movement <= 4.5e-7).
UNITLESS_ATOL = 5e-6

Tolerance = Union[float, np.ndarray]
# Returns (atol, wrap_period) for one array; either may be per-column arrays.
TolerancePolicy = Callable[[str, np.ndarray], tuple[Tolerance, Optional[Tolerance]]]


def default_policy(name: str, array: np.ndarray) -> tuple[Tolerance, Optional[Tolerance]]:
    lowered = name.lower()
    if any(
        token in lowered
        for token in ("axis_xy", "gaze_xy", "ratio", "roi_vectors", "unit")
    ):
        return UNITLESS_ATOL, None
    if "deg" in lowered:
        return ANGLE_OR_PIXEL_ATOL, 360.0
    return ANGLE_OR_PIXEL_ATOL, None


def is_numeric(value: Any) -> bool:
    return isinstance(value, np.ndarray) and value.dtype.kind in "biufc"


def _path(name: str) -> Path:
    return GOLDEN_DIR / f"{name}.npz"


def load_or_write(name: str, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the stored arrays (write them first only in explicit write mode)."""

    path = _path(name)
    if os.environ.get(WRITE_ENV) == "1":
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        order = np.asarray(list(arrays), dtype="U")
        np.savez_compressed(
            path,
            __order__=order,
            **{f"a{index}": np.asarray(value) for index, value in enumerate(arrays.values())},
        )
    with np.load(path, allow_pickle=False) as stored:
        order = [str(item) for item in stored["__order__"]]
        return {key: stored[f"a{index}"] for index, key in enumerate(order)}


def substitute(
    arrays: Mapping[str, np.ndarray], golden: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Return ``arrays`` with every value replaced by its stored golden.

    Keys, order, dtype and shape must match exactly.
    """

    if list(arrays) != list(golden):
        raise AssertionError(
            f"numeric golden keys differ: {list(arrays)!r} != {list(golden)!r}"
        )
    for key, value in arrays.items():
        stored = golden[key]
        if value.dtype != stored.dtype or value.shape != stored.shape:
            raise AssertionError(
                f"{key}: dtype/shape {value.dtype}{value.shape} != "
                f"{stored.dtype}{stored.shape}"
            )
    return dict(golden)


def _broadcast(value: Tolerance, array: np.ndarray) -> np.ndarray:
    # A scalar, or one value per trailing column (packed channel blocks).
    return np.broadcast_to(np.asarray(value, dtype=np.float64), array.shape)


def assert_matches(
    arrays: Mapping[str, np.ndarray],
    golden: Mapping[str, np.ndarray],
    *,
    policy: TolerancePolicy = default_policy,
) -> None:
    substitute(arrays, golden)
    for key, value in arrays.items():
        stored = golden[key]
        if value.dtype.kind != "f":
            np.testing.assert_array_equal(value, stored, err_msg=key)
            continue
        np.testing.assert_array_equal(np.isnan(value), np.isnan(stored), err_msg=f"{key}: NaN pattern")
        finite = np.isfinite(stored)
        np.testing.assert_array_equal(np.isfinite(value), finite, err_msg=f"{key}: inf pattern")
        np.testing.assert_array_equal(value[np.isinf(stored)], stored[np.isinf(stored)], err_msg=key)
        atol, period = policy(key, value)
        limit = _broadcast(atol, value)
        reference = stored.astype(np.float64)
        delta = np.abs(value.astype(np.float64) - reference)
        if period is not None:
            # A wrapped angle may land on the other side of its seam (179.9999
            # vs -180.0, or 359.9999 vs 0.0).  Only that is forgiven: the raw
            # difference must be one period and the golden must sit on a seam,
            # so a changed range convention (+360 mid-range) still fails.
            wrap = _broadcast(period, value)
            with np.errstate(invalid="ignore"):
                on_seam = (
                    (np.abs(np.abs(reference) - wrap / 2.0) <= limit)
                    | (np.abs(reference) <= limit)
                    | (np.abs(reference - wrap) <= limit)
                )
                one_period = np.abs(delta - wrap) <= limit
                delta = np.where(
                    np.isfinite(wrap) & on_seam & one_period, np.abs(delta - wrap), delta
                )
        bad = finite & ~(delta <= limit)
        if bad.any():
            index = tuple(np.argwhere(bad)[0])
            raise AssertionError(
                f"{key}: {int(bad.sum())} value(s) beyond tolerance; first at {index}: "
                f"{value[index]!r} vs golden {stored[index]!r} (atol {limit[index]})"
            )


def numeric_entries(entries: Sequence[tuple[str, Any]]) -> dict[str, np.ndarray]:
    return {key: value for key, value in entries if is_numeric(value)}


def with_numeric(
    entries: Sequence[tuple[str, Any]], numeric: Mapping[str, np.ndarray]
) -> list[tuple[str, Any]]:
    return [(key, numeric[key] if is_numeric(value) else value) for key, value in entries]
