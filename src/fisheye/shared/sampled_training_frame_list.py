"""The explicit frame list a sampled training base can be built from.

A sampled training base normally takes every ``frame_step``-th frame of its
source video. When the frames were chosen some other way (picked for review,
or ranked by a labeling-priority signal) the publisher takes the chosen
source frame indices as a list instead. Everything else about the base is the
same: the decoder, the stored arrays, the recorded image transform.

The list is a small JSON document so that the file a publication consumed can
be named and hashed in its publication record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID = "palette.sampled_training_frame_list"
SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION = 1

FRAME_SELECTION_FIXED_STEP = "fixed_step"
FRAME_SELECTION_EXPLICIT_FRAME_LIST = "explicit_frame_list"

_INT32_MAX = int(np.iinfo(np.int32).max)


def validate_sampled_training_frame_list(
    frame_indices: Sequence[Any],
    *,
    source_frame_count: int,
    skip_tail_frames: int,
) -> np.ndarray:
    """Return the list as the exact ``int32`` array a base stores, or refuse.

    The list must be non-empty, whole numbers, strictly increasing, and inside
    the part of the video a fixed step could also have reached: frames
    ``0 .. source_frame_count - skip_tail_frames - 1``.
    """

    if source_frame_count <= 0:
        raise ValueError("source_frame_count must be positive.")
    if skip_tail_frames < 0 or skip_tail_frames >= source_frame_count:
        raise ValueError(
            "skip_tail_frames must be nonnegative and less than source_frame_count."
        )
    values = list(frame_indices)
    if not values:
        raise ValueError("The frame list is empty.")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(
                f"The frame list must hold whole numbers; found {value!r}."
            )
    last_allowed = int(source_frame_count) - int(skip_tail_frames) - 1
    previous = -1
    for value in values:
        frame = int(value)
        if frame < 0:
            raise ValueError(f"The frame list holds a negative frame index: {frame}.")
        if frame <= previous:
            raise ValueError(
                "The frame list must be strictly increasing with no repeats; "
                f"{frame} follows {previous}."
            )
        previous = frame
    if previous > last_allowed:
        raise ValueError(
            f"The frame list asks for frame {previous}, but the last frame that "
            f"may be selected is {last_allowed} (source_frame_count="
            f"{int(source_frame_count)}, skip_tail_frames={int(skip_tail_frames)})."
        )
    if previous > _INT32_MAX:
        raise ValueError("The frame list holds an index too large for int32.")
    return np.asarray([int(value) for value in values], dtype=np.int32)


def read_sampled_training_frame_list(path: str | Path) -> list[int]:
    """Read a frame-list document and return its source frame indices.

    Only the document's shape is checked here. Whether the indices fit a
    particular video is checked by ``validate_sampled_training_frame_list``.
    """

    source = Path(path).expanduser().resolve()
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Frame list {source} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"Frame list {source} must be a JSON object.")
    if document.get("schema_id") != SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID:
        raise ValueError(
            f"Frame list {source} must declare schema_id "
            f"{SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID!r}."
        )
    if document.get("schema_version") != SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION:
        raise ValueError(
            f"Frame list {source} must declare schema_version "
            f"{SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION}."
        )
    unknown = sorted(
        set(document) - {"schema_id", "schema_version", "source_frame_indices"}
    )
    if unknown:
        raise ValueError(f"Frame list {source} has unknown fields: {unknown}.")
    indices = document.get("source_frame_indices")
    if not isinstance(indices, list):
        raise ValueError(
            f"Frame list {source} must hold source_frame_indices as a JSON array."
        )
    for value in indices:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"Frame list {source} must hold whole numbers; found {value!r}."
            )
    return [int(value) for value in indices]


__all__ = [
    "FRAME_SELECTION_EXPLICIT_FRAME_LIST",
    "FRAME_SELECTION_FIXED_STEP",
    "SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID",
    "SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION",
    "read_sampled_training_frame_list",
    "validate_sampled_training_frame_list",
]
