"""What a training store's frame base holds, for either kind of base.

A training store has one frame base under ``raw_video``. Two kinds exist:

- the **sampled training base** (``palette.sampled_training_base_publication``):
  frames decoded from the recording's video, with the camera frames
  (``images_full``), the downsampled frames (``images_ds``) and the camera
  frame number of every stored frame;
- the **recovered training frame base** (``palette.recovered_training_frame_base``):
  the downsampled frames of a recording whose video no longer exists, copied
  from a recovered merged training set. It has no camera frames, no camera
  frame numbers and no pixel contract, and says so.

Tools that only need the frame count, the camera frame size, each frame's
index and the downsampled frames read them here and work on both kinds. Tools
that read camera pixels call ``require_camera_frames`` and refuse the second
kind by name.

Design: ``docs/design/2026-12-22-recovered-store-frame-base/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

SAMPLED_BASE_PUBLICATION_ATTR = "sampled_training_base_publication"
RECOVERED_BASE_PUBLICATION_ATTR = "recovered_training_frame_base_publication"
RECOVERED_BASE_SCHEMA_ID = "palette.recovered_training_frame_base"
RECOVERED_BASE_SCHEMA_VERSION = 1

BASE_KIND_SAMPLED = "sampled_training_base"
BASE_KIND_RECOVERED = "recovered_training_frame_base"

# ``raw_video/original_frame_indices`` of a sampled base are camera frames.
FRAME_INDEX_DOMAIN_CAMERA_FRAME = "acquisition_camera_frame"
# A recovered base only knows each frame's row in the deleted training store
# its merged set was exported from. The value is Palette's existing name for
# that meaning (``fisheye.shared.keypoint_review_state``).
FRAME_INDEX_DOMAIN_LEGACY_ROW = "legacy_training_sample_row"
FRAME_INDEX_DOMAIN_ATTR = "frame_index_domain"

RECOVERED_BASE_PIXEL_PROVENANCE = "legacy_merged_export"

NOT_A_PUBLISHED_BASE = (
    "The archive is not a published sampled training base; publish one "
    "with fisheye.utils.publish_sampled_training_base first."
)


class TrainingBaseFramesError(ValueError):
    """The store's frame base is absent, incomplete or inconsistent."""


@dataclass(frozen=True)
class TrainingBaseFrames:
    """The frame facts of one published base."""

    kind: str
    frame_count: int
    # Camera frame size as (height, width), whether or not camera frames are stored.
    source_frame_shape_hw: tuple[int, int]
    # One strictly increasing index per stored frame, in ``frame_index_domain``.
    source_frames: np.ndarray
    frame_index_domain: str
    camera_frames_available: bool
    pixel_surfaces: tuple[str, ...]


def _complete(record: Any) -> bool:
    return isinstance(record, Mapping) and record.get("publication_status") == "complete"


def training_base_kind(root: Any) -> str:
    """Which kind of published base the store holds, or refuse."""

    if str(root.attrs.get("zarr_purpose") or "") != "training":
        raise TrainingBaseFramesError(NOT_A_PUBLISHED_BASE)
    sampled = root.attrs.get(SAMPLED_BASE_PUBLICATION_ATTR)
    recovered = root.attrs.get(RECOVERED_BASE_PUBLICATION_ATTR)
    if sampled is not None and recovered is not None:
        raise TrainingBaseFramesError(
            "The archive declares both a sampled training base and a recovered "
            "training frame base; a store has one base."
        )
    if _complete(sampled):
        return BASE_KIND_SAMPLED
    if _complete(recovered):
        if (
            recovered.get("schema_id") != RECOVERED_BASE_SCHEMA_ID
            or recovered.get("schema_version") != RECOVERED_BASE_SCHEMA_VERSION
        ):
            raise TrainingBaseFramesError(
                "The archive's recovered training frame base record is not "
                f"{RECOVERED_BASE_SCHEMA_ID} version {RECOVERED_BASE_SCHEMA_VERSION}."
            )
        return BASE_KIND_RECOVERED
    raise TrainingBaseFramesError(NOT_A_PUBLISHED_BASE)


def _increasing_frames(raw: Any, frame_count: int) -> np.ndarray:
    source_frames = np.asarray(raw["original_frame_indices"][:], dtype=np.int64)
    if source_frames.shape != (frame_count,) or np.any(np.diff(source_frames) <= 0):
        raise TrainingBaseFramesError(
            "raw_video/original_frame_indices is not one increasing source frame "
            "per stored frame."
        )
    return source_frames


def _sampled_frames(root: Any) -> TrainingBaseFrames:
    raw = root.get("raw_video")
    if raw is None or any(
        name not in raw for name in ("images_full", "images_ds", "original_frame_indices")
    ):
        raise TrainingBaseFramesError(
            "The archive is missing raw_video/images_full, images_ds or "
            "original_frame_indices."
        )
    frame_count = int(raw["images_full"].shape[0])
    frame_hw = [int(value) for value in raw["images_full"].shape[1:3]]
    declared = raw.attrs.get("original_resolution")
    if declared is not None and [int(value) for value in list(declared)[:2]] != frame_hw:
        raise TrainingBaseFramesError(
            "raw_video/images_full and raw_video original_resolution disagree on "
            "the camera frame size."
        )
    return TrainingBaseFrames(
        kind=BASE_KIND_SAMPLED,
        frame_count=frame_count,
        source_frame_shape_hw=(frame_hw[0], frame_hw[1]),
        source_frames=_increasing_frames(raw, frame_count),
        frame_index_domain=FRAME_INDEX_DOMAIN_CAMERA_FRAME,
        camera_frames_available=True,
        pixel_surfaces=("images_full", "images_ds"),
    )


def _recovered_frames(root: Any) -> TrainingBaseFrames:
    record = root.attrs[RECOVERED_BASE_PUBLICATION_ATTR]
    raw = root.get("raw_video")
    if raw is None or any(name not in raw for name in ("images_ds", "original_frame_indices")):
        raise TrainingBaseFramesError(
            "The archive is missing raw_video/images_ds or original_frame_indices."
        )
    # The record and the store must say the same thing about camera frames: a
    # recovered base that grew camera frames is no longer what it declares.
    if (
        "images_full" in raw
        or record.get("camera_frames_available") is not False
        or list(record.get("frames_available") or []) != ["images_ds"]
        or record.get("pixel_contract") is not None
        or record.get("pixel_provenance") != RECOVERED_BASE_PIXEL_PROVENANCE
    ):
        raise TrainingBaseFramesError(
            "The recovered training frame base does not hold exactly the "
            "downsampled frames it declares (no camera frames, no pixel contract)."
        )
    if raw.attrs.get(FRAME_INDEX_DOMAIN_ATTR) != FRAME_INDEX_DOMAIN_LEGACY_ROW:
        raise TrainingBaseFramesError(
            "The recovered training frame base must declare raw_video "
            f"{FRAME_INDEX_DOMAIN_ATTR}={FRAME_INDEX_DOMAIN_LEGACY_ROW!r}."
        )
    images = raw["images_ds"]
    if images.ndim != 3:
        raise TrainingBaseFramesError("raw_video/images_ds must be [frame, height, width].")
    declared = raw.attrs.get("original_resolution")
    values = list(declared) if isinstance(declared, (list, tuple)) else []
    if len(values) != 2 or any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values
    ):
        raise TrainingBaseFramesError(
            "The recovered training frame base must declare raw_video "
            "original_resolution as [height, width] of the camera frame."
        )
    frame_count = int(images.shape[0])
    return TrainingBaseFrames(
        kind=BASE_KIND_RECOVERED,
        frame_count=frame_count,
        source_frame_shape_hw=(int(values[0]), int(values[1])),
        source_frames=_increasing_frames(raw, frame_count),
        frame_index_domain=FRAME_INDEX_DOMAIN_LEGACY_ROW,
        camera_frames_available=False,
        pixel_surfaces=("images_ds",),
    )


def read_training_base_frames(root: Any, *, kind: str | None = None) -> TrainingBaseFrames:
    """The frame facts of the store's published base, or refuse.

    ``kind`` is the result of an earlier ``training_base_kind`` call on the
    same store, for a caller that has checks to make between the two.
    """

    resolved = kind or training_base_kind(root)
    if resolved == BASE_KIND_SAMPLED:
        return _sampled_frames(root)
    if resolved == BASE_KIND_RECOVERED:
        return _recovered_frames(root)
    raise TrainingBaseFramesError(f"Unknown training base kind {resolved!r}.")


def require_camera_frames(root: Any, *, consumer: str) -> None:
    """Refuse a store whose base has no camera frames, saying why.

    For tools that read camera pixels (crops, a detector run on the full
    frame). A store that declares no recovered base is left to the caller's
    own checks, so nothing about a standard store changes.
    """

    record = root.attrs.get(RECOVERED_BASE_PUBLICATION_ATTR)
    if record is None:
        return
    raise TrainingBaseFramesError(
        f"{consumer} needs camera frames, and this store's base has none: it is "
        "a recovered training frame base, holding only the downsampled frames "
        "of a recording whose video no longer exists."
    )


__all__ = [
    "BASE_KIND_RECOVERED",
    "BASE_KIND_SAMPLED",
    "FRAME_INDEX_DOMAIN_ATTR",
    "FRAME_INDEX_DOMAIN_CAMERA_FRAME",
    "FRAME_INDEX_DOMAIN_LEGACY_ROW",
    "NOT_A_PUBLISHED_BASE",
    "RECOVERED_BASE_PIXEL_PROVENANCE",
    "RECOVERED_BASE_PUBLICATION_ATTR",
    "RECOVERED_BASE_SCHEMA_ID",
    "RECOVERED_BASE_SCHEMA_VERSION",
    "SAMPLED_BASE_PUBLICATION_ATTR",
    "TrainingBaseFrames",
    "TrainingBaseFramesError",
    "read_training_base_frames",
    "require_camera_frames",
    "training_base_kind",
]
