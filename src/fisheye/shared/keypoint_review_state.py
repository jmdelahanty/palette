"""The one vocabulary for keypoint run review, and the one writer of it.

A refined keypoint run carries ``attrs["keypoint_review_status"]``, a mapping
whose ``state`` says how a person (or an algorithmic policy) judged the whole
run. Rows inside a run are judged separately by the ``usable_keypoints``
array, which export and training read; this module does not cover rows.

States:

``pending``
    Nobody has looked at the run yet. A run with no review status at all is
    in the same position; older runs were never stamped.
``needs_review``
    Something (a person or an automatic check) asks for a person to look.
``approved``
    The run was reviewed and may be used for its ``intended_use``.
``rejected``
    A reviewer or admin flagged the run as unusable.

Only ``approved`` lets a run into training. Detection and subject-mask review
use the same four words, with ``pending`` written when a run is created.

``scripts/check_keypoint_review_vocabulary.py`` keeps writes of the status
attribute inside this module and stops new copies of the state list.

Crop anchoring
--------------

What the keypoint editor allows depends on one property of the data: whether
the run's crops are *anchored*, meaning each crop row has a full-frame
position and the archive declares its full-frame size. ``crop_anchoring``
decides this in one place; no behaviour may branch on a schema id, a skeleton
or a point count instead.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import numpy as np

KEYPOINT_REVIEW_STATUS_ATTR = "keypoint_review_status"

PENDING = "pending"
NEEDS_REVIEW = "needs_review"
APPROVED = "approved"
REJECTED = "rejected"

KEYPOINT_REVIEW_STATES: tuple[str, ...] = (APPROVED, PENDING, REJECTED, NEEDS_REVIEW)


class KeypointReviewStateError(ValueError):
    """A keypoint review state outside the allowed vocabulary."""


def require_keypoint_review_state(state: object) -> str:
    """Return ``state`` if it may be written, else raise."""

    if isinstance(state, str) and state in KEYPOINT_REVIEW_STATES:
        return state
    raise KeypointReviewStateError(
        f"Unsupported keypoint review state {state!r}; expected one of "
        f"{', '.join(KEYPOINT_REVIEW_STATES)}."
    )


def write_keypoint_review_status(
    attrs: MutableMapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate ``payload["state"]`` and store ``payload`` in ``attrs``.

    ``attrs`` may be a zarr attributes object or a plain dict that the caller
    later writes back with ``attrs.put``. Returns the stored mapping.
    """

    if not isinstance(payload, Mapping):
        raise KeypointReviewStateError(
            f"Keypoint review status must be a mapping, got {type(payload).__name__}."
        )
    require_keypoint_review_state(payload.get("state"))
    stored = dict(payload)
    attrs[KEYPOINT_REVIEW_STATUS_ATTR] = stored
    return stored


ANCHORED = "anchored"
UNANCHORED = "unanchored"
CROP_ANCHORINGS: tuple[str, ...] = (ANCHORED, UNANCHORED)

# Crop ``frame_index_domain`` values whose frame indices are not acquisition
# frames. Rows in such a crop cannot be placed in a camera frame.
NON_ACQUISITION_FRAME_INDEX_DOMAINS = frozenset({"legacy_training_sample_row"})

_ROOT_WIDTH_ATTRS = (
    "width",
    "video_width",
    "palette_video_width",
    "source_full_width",
    "source_video_width",
)
_ROOT_HEIGHT_ATTRS = (
    "height",
    "video_height",
    "palette_video_height",
    "source_full_height",
    "source_video_height",
)


def _positive_int(value: object) -> int | None:
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _first_positive_attr(attrs: Mapping[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        number = _positive_int(attrs.get(name))
        if number is not None:
            return number
    return None


def declared_full_frame_size_parts(root: Any) -> tuple[int | None, int | None]:
    """Return the archive's declared full-frame ``(height, width)``; None where undeclared.

    The sources, in order: ``raw_video/images_full``; the root size attributes;
    ``raw_video`` ``original_resolution``; ``raw_video/images_ds``.
    """

    raw = root.get("raw_video")
    if raw is not None and "images_full" in raw:
        full = raw["images_full"]
        return int(full.shape[1]), int(full.shape[2])

    width = _first_positive_attr(root.attrs, _ROOT_WIDTH_ATTRS)
    height = _first_positive_attr(root.attrs, _ROOT_HEIGHT_ATTRS)
    if raw is not None:
        resolution = raw.attrs.get("original_resolution")
        if isinstance(resolution, (list, tuple, np.ndarray)) and len(resolution) == 2:
            if height is None:
                height = _positive_int(resolution[0])
            if width is None:
                width = _positive_int(resolution[1])
        if "images_ds" in raw and (height is None or width is None):
            images_ds = raw["images_ds"]
            if height is None:
                height = _positive_int(images_ds.shape[1])
            if width is None:
                width = _positive_int(images_ds.shape[2])
    return height, width


def declared_full_frame_dimensions(root: Any) -> tuple[int, int] | None:
    """Return the declared full-frame ``(height, width)``, or None unless both are declared."""

    height, width = declared_full_frame_size_parts(root)
    if height is None or width is None:
        return None
    return int(height), int(width)


def crop_anchoring_gaps(root: Any, crop: Any) -> tuple[str, ...]:
    """Return why ``crop`` is not anchored; empty when it is anchored."""

    gaps: list[str] = []
    if "roi_coordinates_full" not in crop:
        gaps.append("missing roi_coordinates_full")
    elif "frame_indices" not in crop:
        gaps.append("missing frame_indices")
    else:
        rows = int(crop["frame_indices"].shape[0])
        shape = tuple(crop["roi_coordinates_full"].shape)
        # One xy origin per row: (n, 2) in every stored run; (n, K, 2) per-point
        # origins are accepted because the editor broadcasts either form.
        if len(shape) not in (2, 3) or shape[0] != rows or shape[-1] != 2:
            gaps.append(
                f"roi_coordinates_full shape {shape} does not give one xy origin"
                f" for each of {rows} rows"
            )
    domain = crop.attrs.get("frame_index_domain")
    if domain in NON_ACQUISITION_FRAME_INDEX_DOMAINS:
        gaps.append(f"frame_index_domain {domain!r} is not acquisition frames")
    if declared_full_frame_dimensions(root) is None:
        gaps.append("archive declares no full-frame size")
    return tuple(gaps)


def crop_anchoring(root: Any, crop: Any) -> str:
    """Return ``"anchored"`` or ``"unanchored"`` for a crop run.

    A crop is anchored when it has ``roi_coordinates_full`` with an xy origin
    for each of its n rows (shape (n, 2)),
    its frame indices are acquisition frames, and the archive declares its
    full-frame size. Everything else is unanchored.
    """

    return UNANCHORED if crop_anchoring_gaps(root, crop) else ANCHORED
