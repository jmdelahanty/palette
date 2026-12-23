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

Review records; selection is separate
-------------------------------------

Setting a review state records how a person judged one run. Selecting the run
a recording uses (``authoritative_run``, the ``keypoint_review_status_latest``
slot) is a second job. A training zarr may hold several approved runs, one per
skeleton, so a review in a training zarr records the review and sets no
selector (``review_selects_recording_run``). Analysis zarrs keep their single
selected run.

Mask re-approval
----------------

An approved mask-derived tail version may carry a ``mask_reapproval`` record
in its status (``write_keypoint_mask_reapproval``): rows approved again
against corrected masks, each with its own reviewer and time. It is not a review state; any ordinary status write
drops it.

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
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

KEYPOINT_REVIEW_STATUS_ATTR = "keypoint_review_status"
# Single slot on ``refined_keypoints_runs`` naming the run reviewed last.
KEYPOINT_REVIEW_STATUS_LATEST_ATTR = "keypoint_review_status_latest"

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


# Mask re-approval
# ----------------
#
# A mask-derived tail version whose masks were corrected in some rows may keep
# its labels when a reviewer approves those rows again against the corrected
# masks. The record of that lives under ``MASK_REAPPROVAL_KEY`` inside the
# approved status. Ordinary status writes rebuild the status from scratch and
# so drop it: any later review-state change withdraws the re-approval.
# ``fisheye.training.mask_derivation_currency`` owns the digests in the record
# and decides what export accepts; this module owns the record's shape and is
# its only writer.

MASK_REAPPROVAL_KEY = "mask_reapproval"
MASK_REAPPROVAL_SCHEMA_ID = "palette.keypoint_review.mask_reapproval"
MASK_REAPPROVAL_SCHEMA_VERSION = 1
_MASK_REAPPROVAL_FIELDS = frozenset(
    {
        "schema_id",
        "schema_version",
        "digest_rule",
        "head_source",
        "channels",
        "sealed_mask_run",
        "rows",
    }
)
# Each row names who re-approved it and when: rows carried from an earlier
# re-approval keep their own reviewer, so no one is credited with another's rows.
_MASK_REAPPROVAL_ROW_FIELDS = frozenset(
    {"roi_idx", "runs", "reapproved_by", "reapproved_at_utc"}
)
_SEALED_MASK_PARENT = "subject_mask_runs/"
_HEX = frozenset("0123456789abcdef")


def _nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _utc_iso_time(value: object) -> bool:
    try:
        parsed = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return False
    return parsed is not None and parsed.utcoffset() == timedelta(0)


def _mask_reapproval_row_problems(index: int, row: object) -> list[str]:
    if not isinstance(row, Mapping):
        return [f"rows[{index}] is not a mapping"]
    problems = []
    if set(map(str, row)) != _MASK_REAPPROVAL_ROW_FIELDS:
        problems.append(
            f"rows[{index}] fields {sorted(map(str, row))} are not "
            f"{sorted(_MASK_REAPPROVAL_ROW_FIELDS)}"
        )
    roi = row.get("roi_idx")
    if isinstance(roi, bool) or not isinstance(roi, int) or roi < 0:
        problems.append(f"rows[{index}].roi_idx {roi!r} is not a row index")
    runs = row.get("runs")
    if not isinstance(runs, Mapping) or not runs:
        problems.append(f"rows[{index}].runs is not a non-empty mapping")
    elif not all(_nonempty_text(k) and _sha256_hex(v) for k, v in runs.items()):
        problems.append(f"rows[{index}].runs must map run paths to sha256 hex digests")
    if not _nonempty_text(row.get("reapproved_by")):
        problems.append(f"rows[{index}].reapproved_by is not a non-empty string")
    stamp = row.get("reapproved_at_utc")
    if not _utc_iso_time(stamp):
        problems.append(f"rows[{index}].reapproved_at_utc {stamp!r} is not an ISO time in UTC")
    return problems


def mask_reapproval_record_problems(record: object) -> tuple[str, ...]:
    """Why ``record`` is not a well-formed mask re-approval; empty when it is.

    Checks the shape of schema version 1 only: an unknown schema id or version
    is a problem. Whether the digest rule is known and the digests still match
    is decided by ``fisheye.training.mask_derivation_currency``.
    """

    if not isinstance(record, Mapping):
        return (f"the record is a {type(record).__name__}, not a mapping",)
    problems: list[str] = []
    fields = set(map(str, record))
    if fields != _MASK_REAPPROVAL_FIELDS:
        missing = sorted(_MASK_REAPPROVAL_FIELDS - fields)
        extra = sorted(fields - _MASK_REAPPROVAL_FIELDS)
        problems.append(f"fields differ (missing {missing}, unexpected {extra})")
    if record.get("schema_id") != MASK_REAPPROVAL_SCHEMA_ID:
        problems.append(f"unknown schema_id {record.get('schema_id')!r}")
    version = record.get("schema_version")
    if isinstance(version, bool) or version != MASK_REAPPROVAL_SCHEMA_VERSION:
        problems.append(f"unknown schema_version {version!r}")
    for name in ("digest_rule", "head_source"):
        if not _nonempty_text(record.get(name)):
            problems.append(f"{name} is not a non-empty string")
    channels = record.get("channels")
    if (
        not isinstance(channels, (list, tuple))
        or not channels
        or not all(_nonempty_text(name) for name in channels)
        or len(set(channels)) != len(channels)
    ):
        problems.append("channels is not a non-empty list of distinct names")
    sealed = record.get("sealed_mask_run")
    if not (
        isinstance(sealed, str)
        and sealed.startswith(_SEALED_MASK_PARENT)
        and len(sealed) > len(_SEALED_MASK_PARENT)
    ):
        problems.append(
            f"sealed_mask_run {sealed!r} is not a {_SEALED_MASK_PARENT}<run> path"
        )
    rows = record.get("rows")
    if not isinstance(rows, (list, tuple)) or not rows:
        problems.append("rows is not a non-empty list")
    else:
        for index, row in enumerate(rows):
            problems.extend(_mask_reapproval_row_problems(index, row))
        indices = [repr(row.get("roi_idx")) for row in rows if isinstance(row, Mapping)]
        if len(set(indices)) != len(indices):
            problems.append("rows lists a roi_idx more than once")
    return tuple(problems)


def write_keypoint_mask_reapproval(
    attrs: MutableMapping[str, Any], record: Mapping[str, Any]
) -> dict[str, Any]:
    """Add a mask re-approval ``record`` to an approved run's review status.

    Refuses unless the current state is ``approved`` (a re-approval keeps an
    approval; it does not create one) and the record is well formed. Every
    existing status field is kept unchanged; ``MASK_REAPPROVAL_KEY`` is set,
    replacing an earlier record. Returns the stored status.
    """

    status = attrs.get(KEYPOINT_REVIEW_STATUS_ATTR)
    state = status.get("state") if isinstance(status, Mapping) else None
    if state != APPROVED:
        raise KeypointReviewStateError(
            "A mask re-approval keeps an existing approval; the run's review state "
            f"is {state!r}, not {APPROVED!r}."
        )
    problems = mask_reapproval_record_problems(record)
    if problems:
        raise KeypointReviewStateError(
            "Malformed mask re-approval record: " + "; ".join(problems) + "."
        )
    stored_record = {
        **dict(record),
        "channels": [str(name) for name in record["channels"]],
        "rows": [
            {
                "roi_idx": int(row["roi_idx"]),
                "runs": {str(k): str(v) for k, v in row["runs"].items()},
                "reapproved_by": str(row["reapproved_by"]),
                "reapproved_at_utc": str(row["reapproved_at_utc"]),
            }
            for row in record["rows"]
        ],
    }
    return write_keypoint_review_status(
        attrs, {**dict(status), MASK_REAPPROVAL_KEY: stored_record}
    )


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


ZARR_USES = ("analysis", "training")


def infer_zarr_use(root: Any, zarr_path: object = None) -> str | None:
    """Return ``"analysis"``, ``"training"`` or None for an archive.

    The root's ``zarr_use`` or ``zarr_purpose`` attribute decides; otherwise
    the file name (``*_analysis.zarr``, ``*_training.zarr``).
    """

    attrs = getattr(root, "attrs", None) or {}
    for key in ("zarr_use", "zarr_purpose"):
        value = attrs.get(key)
        text = str(value).strip().lower() if value is not None else ""
        if text in ZARR_USES:
            return text
    if zarr_path is not None:
        name = Path(str(zarr_path)).name.lower()
        if name.endswith("_analysis.zarr"):
            return "analysis"
        if name.endswith("_training.zarr"):
            return "training"
    return None


def review_selects_recording_run(root: Any, zarr_path: object = None) -> bool:
    """Whether a review of a run in this archive may set a single-run selector.

    False for training zarrs: they may hold several approved runs (one per
    skeleton), and consumers choose by skeleton and review state, not by slot.
    """

    return infer_zarr_use(root, zarr_path) != "training"


def record_keypoint_review_status_latest(
    parent_attrs: MutableMapping[str, Any],
    run_name: str,
    *,
    root: Any,
    zarr_path: object = None,
) -> bool:
    """Point ``keypoint_review_status_latest`` at ``run_name`` unless the archive is a training zarr.

    Returns True when the slot was written. ``parent_attrs`` may be the zarr
    attributes or a dict the caller writes back.
    """

    if not review_selects_recording_run(root, zarr_path):
        return False
    parent_attrs[KEYPOINT_REVIEW_STATUS_LATEST_ATTR] = str(run_name)
    return True
