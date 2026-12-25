"""The digest of one row's mask pixels in chosen channels.

``ROW_PIXEL_DIGEST_RULE`` (``palette.mask_derivation_row_pixels.v1``) is
defined here and nowhere else. It is the digest of one row's pixels in one
mask run, restricted to named channels: sha256 over a canonical JSON header
naming this rule, the channels (in the order given), the (channels, height,
width) shape and dtype, then a newline, then the pixels as C-ordered uint8
bytes. A new rule needs a new id.

``fisheye.training.mask_derivation_currency`` uses it to say whether a
mask-derived keypoint version is still current with its masks, and records
it in mask re-approval records. It lives in ``fisheye.shared`` so that code
below the training layer can compute the same digest.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

ROW_PIXEL_DIGEST_RULE = "palette.mask_derivation_row_pixels.v1"
KNOWN_ROW_PIXEL_DIGEST_RULES = frozenset({ROW_PIXEL_DIGEST_RULE})


class MaskRowPixelsError(ValueError):
    """A row's pixels cannot be digested under ``ROW_PIXEL_DIGEST_RULE``."""


def row_pixel_digest(pixels: Any, channels: tuple[str, ...]) -> str:
    """``ROW_PIXEL_DIGEST_RULE`` applied to one row's ``(channels, H, W)`` pixels."""
    values = np.asarray(pixels)
    if values.ndim != 3 or values.shape[0] != len(channels):
        raise MaskRowPixelsError(
            f"row pixels of shape {values.shape} do not hold the channels {list(channels)}"
        )
    if values.dtype != np.uint8:
        cast = values.astype(np.uint8)
        if not np.array_equal(cast, values):
            raise MaskRowPixelsError(f"mask pixels of dtype {values.dtype} are not uint8 values")
        values = cast
    header = json.dumps(
        {
            "rule": ROW_PIXEL_DIGEST_RULE,
            "channels": list(channels),
            "shape": [int(n) for n in values.shape],
            "dtype": "uint8",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(header.encode("utf-8") + b"\n")
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def read_row_pixel_digests(masks: Any, labels: tuple[str, ...], channels, rows) -> dict[int, str]:
    """Digests of ``rows`` in one run, reading each touched row chunk once.

    For each physical row chunk holding a requested row, reads the span from
    the first to the last requested row in that chunk, the named channels
    only (orthogonal selection), so no chunk is decoded twice.
    """
    indices = [labels.index(channel) for channel in channels]
    chunk = max(1, int(masks.chunks[0]))
    by_chunk: dict[int, list[int]] = {}
    for row in sorted(set(rows)):
        by_chunk.setdefault(row // chunk, []).append(row)
    out = {}
    for members in by_chunk.values():
        start, stop = members[0], members[-1] + 1
        block = np.asarray(masks.oindex[start:stop, indices])
        for row in members:
            out[row] = row_pixel_digest(block[row - start], channels)
        del block
    return out


__all__ = [
    "KNOWN_ROW_PIXEL_DIGEST_RULES",
    "MaskRowPixelsError",
    "ROW_PIXEL_DIGEST_RULE",
    "read_row_pixel_digests",
    "row_pixel_digest",
]
