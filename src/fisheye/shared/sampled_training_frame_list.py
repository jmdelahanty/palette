"""The explicit frame list a sampled training base can be built from.

A sampled training base normally takes every ``frame_step``-th frame of its
source video. When the frames were chosen some other way (picked for review,
or ranked by a labeling-priority signal) the publisher takes the chosen
source frame indices as a list instead. Everything else about the base is the
same: the decoder, the stored arrays, the recorded image transform.

The list is a small JSON document so that the file a publication consumed can
be named and hashed in its publication record.

Version 1 holds the frame indices alone: a list picked by hand. Version 2 adds
a ``selection`` block written by the tool that chose the frames: which method,
which version of it, and whatever that method records about its inputs,
parameters and result. The publisher copies the block into the base's
publication record, so a base says how its frames were chosen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID = "palette.sampled_training_frame_list"
SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION = 1
SAMPLED_TRAINING_FRAME_LIST_SELECTION_SCHEMA_VERSION = 2
_SCHEMA_VERSIONS = (
    SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION,
    SAMPLED_TRAINING_FRAME_LIST_SELECTION_SCHEMA_VERSION,
)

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


@dataclass(frozen=True)
class SampledTrainingFrameListDocument:
    """One frame-list document: the indices, and how they were chosen if stated."""

    schema_version: int
    source_frame_indices: tuple[int, ...]
    selection: dict[str, Any] | None


def _validated_selection(selection: Any, *, label: str) -> dict[str, Any]:
    """The ``selection`` block of a version 2 list, or refuse.

    Only the two fields every method must state are checked here. The rest of
    the block belongs to the method that wrote it.
    """

    if not isinstance(selection, dict):
        raise ValueError(f"{label} must hold selection as a JSON object.")
    method_id = selection.get("method_id")
    if not isinstance(method_id, str) or not method_id.strip():
        raise ValueError(f"{label} selection must name its method_id.")
    method_version = selection.get("method_version")
    if (
        isinstance(method_version, bool)
        or not isinstance(method_version, int)
        or method_version < 1
    ):
        raise ValueError(
            f"{label} selection must state method_version as a whole number "
            "of at least 1."
        )
    return selection


def sampled_training_frame_list_document(
    source_frame_indices: Sequence[int],
    *,
    selection: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON document for a frame list.

    Without ``selection`` this is a version 1 document. With it, version 2.
    """

    indices = [int(value) for value in source_frame_indices]
    if selection is None:
        return {
            "schema_id": SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID,
            "schema_version": SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION,
            "source_frame_indices": indices,
        }
    block = _validated_selection(
        json.loads(json.dumps(dict(selection), allow_nan=False)),
        label="A frame list",
    )
    return {
        "schema_id": SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID,
        "schema_version": SAMPLED_TRAINING_FRAME_LIST_SELECTION_SCHEMA_VERSION,
        "source_frame_indices": indices,
        "selection": block,
    }


def read_sampled_training_frame_list_document(
    path: str | Path,
) -> SampledTrainingFrameListDocument:
    """Read a frame-list document of either version.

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
    schema_version = document.get("schema_version")
    if isinstance(schema_version, bool) or schema_version not in _SCHEMA_VERSIONS:
        raise ValueError(
            f"Frame list {source} must declare schema_version "
            f"{SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION} or "
            f"{SAMPLED_TRAINING_FRAME_LIST_SELECTION_SCHEMA_VERSION}."
        )
    allowed = {"schema_id", "schema_version", "source_frame_indices"}
    has_selection = (
        schema_version == SAMPLED_TRAINING_FRAME_LIST_SELECTION_SCHEMA_VERSION
    )
    if has_selection:
        allowed.add("selection")
    unknown = sorted(set(document) - allowed)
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
    selection: dict[str, Any] | None = None
    if has_selection:
        if "selection" not in document:
            raise ValueError(
                f"Frame list {source} declares schema_version "
                f"{SAMPLED_TRAINING_FRAME_LIST_SELECTION_SCHEMA_VERSION} and so "
                "must say how its frames were chosen (selection)."
            )
        selection = _validated_selection(
            document["selection"], label=f"Frame list {source}"
        )
    return SampledTrainingFrameListDocument(
        schema_version=int(schema_version),
        source_frame_indices=tuple(int(value) for value in indices),
        selection=selection,
    )


def read_sampled_training_frame_list(path: str | Path) -> list[int]:
    """Read a frame-list document and return its source frame indices."""

    return list(read_sampled_training_frame_list_document(path).source_frame_indices)


__all__ = [
    "FRAME_SELECTION_EXPLICIT_FRAME_LIST",
    "FRAME_SELECTION_FIXED_STEP",
    "SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID",
    "SAMPLED_TRAINING_FRAME_LIST_SCHEMA_VERSION",
    "SAMPLED_TRAINING_FRAME_LIST_SELECTION_SCHEMA_VERSION",
    "SampledTrainingFrameListDocument",
    "read_sampled_training_frame_list",
    "read_sampled_training_frame_list_document",
    "sampled_training_frame_list_document",
    "validate_sampled_training_frame_list",
]
