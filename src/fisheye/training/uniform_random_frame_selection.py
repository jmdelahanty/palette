"""Choose training frames uniformly at random over a whole video.

For a recording with nothing to weight the choice by: no crop metadata, no
detection, no behaviour runs. Every frame of the video is equally likely, and
no frame is taken twice.

The result is a ``palette.sampled_training_frame_list`` document (version 2),
the same form the motion-weighted selector writes and the base publisher
reads. Its ``selection`` block records the seed and the count, so the list can
be made again from them.

The draw is written out here and uses nothing whose output may change
between library versions:

1. draw ``k`` (starting at 0) is the first 8 bytes, big endian, of
   ``SHA-256("palette.uniform_random_frames.v1" 0x00 <seed> 0x00 <k>)``, with
   the seed and ``k`` in decimal;
2. a draw at or above the largest multiple of the frame count that fits in
   64 bits is discarded, so every frame is equally likely;
3. the frame is the draw modulo the frame count; a frame already chosen is
   discarded;
4. draws continue until the count is reached, and the frames are sorted.
"""

from __future__ import annotations

import hashlib
from typing import Any

from fisheye.shared.sampled_training_frame_list import (
    sampled_training_frame_list_document,
    validate_sampled_training_frame_list,
)

UNIFORM_RANDOM_SELECTION_METHOD_ID = "palette.uniform_random_frames"
UNIFORM_RANDOM_SELECTION_METHOD_VERSION = 1
_DRAW_DOMAIN = b"palette.uniform_random_frames.v1"
_DRAW_SPACE = 1 << 64


def _whole(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number; found {value!r}.")
    return int(value)


def select_uniform_random_frames(
    *, source_frame_count: int, count: int, seed: int
) -> list[int]:
    """``count`` distinct frames of ``0 .. source_frame_count - 1``, sorted."""

    total = _whole(source_frame_count, name="source_frame_count")
    wanted = _whole(count, name="count")
    seed = _whole(seed, name="seed")
    if total <= 0:
        raise ValueError("source_frame_count must be positive.")
    if seed < 0:
        raise ValueError("seed must not be negative.")
    if wanted <= 0:
        raise ValueError("The number of random frames must be positive.")
    if wanted > total:
        raise ValueError(
            f"{wanted} random frames were asked for, but the video has {total} frames."
        )
    limit = _DRAW_SPACE - (_DRAW_SPACE % total)
    prefix = _DRAW_DOMAIN + b"\x00" + str(seed).encode("ascii") + b"\x00"
    chosen: set[int] = set()
    draw = 0
    while len(chosen) < wanted:
        value = int.from_bytes(
            hashlib.sha256(prefix + str(draw).encode("ascii")).digest()[:8], "big"
        )
        draw += 1
        if value >= limit:
            continue
        chosen.add(value % total)
    return sorted(chosen)


def build_uniform_random_frame_list(
    *, source_frame_count: int, count: int, seed: int
) -> dict[str, Any]:
    """The frame-list document for a seeded uniform random choice of frames."""

    frames = select_uniform_random_frames(
        source_frame_count=source_frame_count, count=count, seed=seed
    )
    # Refuse here what the publisher would refuse later.
    validate_sampled_training_frame_list(
        frames, source_frame_count=int(source_frame_count), skip_tail_frames=0
    )
    return sampled_training_frame_list_document(
        frames,
        selection={
            "method_id": UNIFORM_RANDOM_SELECTION_METHOD_ID,
            "method_version": UNIFORM_RANDOM_SELECTION_METHOD_VERSION,
            "source_frame_count": int(source_frame_count),
            "parameters": {"count": int(count), "seed": int(seed)},
            "sampling": "uniform_without_replacement_over_every_frame",
            "counts": {"selected": len(frames)},
        },
    )


__all__ = [
    "UNIFORM_RANDOM_SELECTION_METHOD_ID",
    "UNIFORM_RANDOM_SELECTION_METHOD_VERSION",
    "build_uniform_random_frame_list",
    "select_uniform_random_frames",
]
