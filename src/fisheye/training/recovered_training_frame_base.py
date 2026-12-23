"""Publish a recovered training frame base inside a recovered training store.

A recovered store (``<recording>_recovered_training.zarr``) holds what a merged
training set kept of a recording whose video no longer exists: downsampled
frames, reviewed boxes and reviewed pose crops, under ``recovered_sources``.
The box tools work on a store's frame base under ``raw_video``. This module
adds that base to the same store, so the recording keeps one training store.

The base is a declared second kind (``palette.recovered_training_frame_base``),
never mistaken for a base decoded from video:

- ``raw_video/images_ds``: the recovered frames, pixel for pixel, in one-frame
  chunks. Its digest is checked against the digest the recovery recorded.
- ``raw_video/original_frame_indices``: each frame's row in the deleted
  training store, declared as ``legacy_training_sample_row``. The camera frame
  number of a recovered frame is not known and is not claimed.
- ``raw_video`` ``original_resolution``: the camera frame size. It is not
  recorded in the recovered data, so the caller states it and this module
  checks it against the pose crops (camera scale) wherever the store has them.
- no ``images_full``, no resize method, no pixel contract.

Nothing the store already holds is changed: the recovery's array digests are
recomputed before and after. The store's consolidated metadata is refreshed as
the last step, so its newest groups are visible to every reader.

Design: ``docs/design/2026-12-22-recovered-store-frame-base/README.md``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr.training_base_frames import (
    BASE_KIND_RECOVERED,
    FRAME_INDEX_DOMAIN_ATTR,
    FRAME_INDEX_DOMAIN_LEGACY_ROW,
    RECOVERED_BASE_PIXEL_PROVENANCE,
    RECOVERED_BASE_PUBLICATION_ATTR,
    RECOVERED_BASE_SCHEMA_ID,
    RECOVERED_BASE_SCHEMA_VERSION,
    SAMPLED_BASE_PUBLICATION_ATTR,
    read_training_base_frames,
    training_base_kind,
)
from fisheye.shared.zarr.training_image_storage import (
    SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
    sampled_training_image_chunk_shape,
)
from fisheye.shared.zarr_helpers import (
    archive_metadata_publication_lock,
    consolidate_metadata_capture_expected_warnings,
    open_zarr_group_direct,
)
from fisheye.training.recover_merged_training_recording import (
    SOURCE_ONLY_SCHEMA_ID,
    _sha256_array,
    validate_recovered_recording,
)
from fisheye.training.recovered_pose_placement import (
    LEGACY_CROP_ORIGIN_RULE,
    LEGACY_CROP_ORIGIN_SOURCE,
    check_row_placement,
    legacy_crop_origins,
    summarize_placements,
)

TOOL_NAME = "publish_recovered_training_frame_base"
SOURCE_IMAGES = "recovered_sources/detect/images_ds"
SOURCE_FRAME_INDICES = "recovered_sources/detect/source_frame_idx"
BUILD_STATE_ATTR = "recovered_training_frame_base_build"
_COPY_BATCH = 16
# raw_video attributes a recovered base must not carry: each would claim
# something about how the frames were made that the recovery does not know.
UNCLAIMED_RAW_ATTRS = (
    "downsample_method",
    "downsample_transform",
    "downsample_recipe_id",
    "decode_backend",
    "pixel_contract_name",
)


class RecoveredFrameBaseError(ValueError):
    """The store cannot take, or does not hold, a valid recovered frame base."""


def _camera_frame_hw(value: Sequence[int]) -> tuple[int, int]:
    values = list(value)
    if len(values) != 2 or any(
        not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in values
    ):
        raise RecoveredFrameBaseError(
            "State the camera frame size as two positive whole numbers: height width."
        )
    return int(values[0]), int(values[1])


def _recovered_source(zarr_path: Path) -> dict[str, Any]:
    """The recovery's own validation (content digests and row bindings)."""

    try:
        attrs = validate_recovered_recording(zarr_path, require_source_only=True)
    except (ValueError, KeyError, OSError) as exc:
        raise RecoveredFrameBaseError(
            f"The archive is not a valid recovered training store: {exc}"
        ) from exc
    if attrs.get("schema_id") != SOURCE_ONLY_SCHEMA_ID:
        raise RecoveredFrameBaseError(
            f"Only {SOURCE_ONLY_SCHEMA_ID} stores take a recovered frame base."
        )
    if str(attrs.get("zarr_purpose") or "") != "training":
        raise RecoveredFrameBaseError("The recovered store must declare zarr_purpose='training'.")
    return attrs


def _camera_size_evidence(root: Any, *, camera_frame_hw: tuple[int, int]) -> dict[str, Any]:
    """Check the stated camera frame size against the store's pose crops.

    The crops are at camera scale and the frames are not, so the crops only
    land where the crop rule puts them if the stated size is the real one.
    """

    sources = root["recovered_sources"]
    if "pose" not in sources:
        return {
            "kind": "stated_by_caller",
            "checked_against_pose_crops": False,
            "reason": "the store holds no pose crops",
        }
    detect, pose = sources["detect"], sources["pose"]
    frames = np.asarray(detect["images_ds"][:])
    crops = np.asarray(pose["roi_images"][:])
    rows = np.asarray(pose["detect_local_row"][:], dtype=np.int64)
    origins = legacy_crop_origins(
        np.asarray(pose["crop_bbox_norm_coords"][:]),
        frame_hw=camera_frame_hw,
        crop_hw=(int(crops.shape[1]), int(crops.shape[2])),
    )
    nan = (float("nan"), float("nan"))
    placements = [
        check_row_placement(
            crop=crops[row], frame=frames[rows[row]],
            origin_xy=(int(origins[row, 0]), int(origins[row, 1])),
            anchor_xy_in_crop=nan, frame_hw=camera_frame_hw,
        )
        for row in range(int(crops.shape[0]))
    ]
    summary = summarize_placements(placements)
    failed = [index for index, row in enumerate(placements) if not row.place_passed]
    if failed:
        raise RecoveredFrameBaseError(
            f"The stated camera frame size {camera_frame_hw[0]}x{camera_frame_hw[1]} "
            f"(height x width) does not put {len(failed)} of {len(placements)} pose crops "
            f"where their frames show them, starting with pose rows {failed[:5]}."
        )
    return {
        "kind": "stated_by_caller",
        "checked_against_pose_crops": True,
        "crop_origin_rule": LEGACY_CROP_ORIGIN_RULE,
        "crop_origin_rule_source": LEGACY_CROP_ORIGIN_SOURCE,
        "rows_checked": summary["rows_checked"],
        "largest_place_error_stored_px": summary["largest_place_error_stored_px"],
        "lowest_place_match": summary["lowest_place_match"],
        "place_tolerance_stored_px": summary["place_tolerance_stored_px"],
        "place_min_match": summary["place_min_match"],
    }


def plan_recovered_training_frame_base(
    zarr_path: Path, *, camera_frame_hw: Sequence[int]
) -> dict[str, Any]:
    """Check that the store can take the base. Writes nothing."""

    zarr_path = Path(zarr_path).expanduser().resolve()
    frame_hw = _camera_frame_hw(camera_frame_hw)
    attrs = _recovered_source(zarr_path)
    root = open_zarr_group_direct(zarr_path, mode="r")
    if attrs.get("stage_selector_eligible") is not False:
        raise RecoveredFrameBaseError("The recovered store must be selector-ineligible.")
    if root.attrs.get(SAMPLED_BASE_PUBLICATION_ATTR) is not None:
        raise RecoveredFrameBaseError("The store already holds a sampled training base.")
    if root.attrs.get(RECOVERED_BASE_PUBLICATION_ATTR) is not None:
        raise RecoveredFrameBaseError("The store already holds a recovered training frame base.")
    raw = root.get("raw_video")
    leftover = raw is not None and raw.attrs.get(BUILD_STATE_ATTR) == "in_progress"
    if raw is not None and not leftover:
        raise RecoveredFrameBaseError(
            "The store already holds raw_video that this tool did not start."
        )
    images = root[SOURCE_IMAGES]
    if images.ndim != 3 or images.dtype != np.dtype("uint8") or int(images.shape[0]) <= 0:
        raise RecoveredFrameBaseError(f"{SOURCE_IMAGES} must be uint8 [frame, height, width].")
    stored_hw = (int(images.shape[1]), int(images.shape[2]))
    # A plain resize keeps the aspect ratio; anything else was never declared.
    if stored_hw[0] * frame_hw[1] != stored_hw[1] * frame_hw[0]:
        raise RecoveredFrameBaseError(
            f"The stored frames are {stored_hw[0]}x{stored_hw[1]} and the stated camera "
            f"frame is {frame_hw[0]}x{frame_hw[1]}: the aspect ratios differ."
        )
    indices = np.asarray(root[SOURCE_FRAME_INDICES][:], dtype=np.int64)
    if (
        indices.shape != (int(images.shape[0]),)
        or indices.min() < 0
        or indices.max() > np.iinfo(np.int32).max
        or np.any(np.diff(indices) <= 0)
    ):
        raise RecoveredFrameBaseError(
            f"{SOURCE_FRAME_INDICES} is not one increasing non-negative row per frame."
        )
    hashes = dict(attrs["array_sha256"])
    return {
        "zarr_path": str(zarr_path),
        "recording_id": str(attrs.get("recording_id") or ""),
        "frames": int(images.shape[0]),
        "stored_frame_shape_hw": [stored_hw[0], stored_hw[1]],
        "camera_frame_shape_hw": [frame_hw[0], frame_hw[1]],
        "camera_frame_size_evidence": _camera_size_evidence(root, camera_frame_hw=frame_hw),
        "source_images_sha256": str(hashes[SOURCE_IMAGES]),
        "source_frame_indices_sha256": str(hashes[SOURCE_FRAME_INDICES]),
        "leftover_unfinished_build": bool(leftover),
        "_source_detect": dict(attrs.get("source_detect") or {}),
        "_recovery_schema_id": str(attrs.get("schema_id")),
        "_indices": indices,
    }


def validate_recovered_training_frame_base(zarr_path: Path) -> dict[str, Any]:
    """Validate a published recovered frame base, including its pixels."""

    zarr_path = Path(zarr_path).expanduser().resolve()
    root = open_zarr_group_direct(zarr_path, mode="r")
    if training_base_kind(root) != BASE_KIND_RECOVERED:
        raise RecoveredFrameBaseError("The store's base is not a recovered training frame base.")
    frames = read_training_base_frames(root, kind=BASE_KIND_RECOVERED)
    record = dict(root.attrs[RECOVERED_BASE_PUBLICATION_ATTR])
    raw = root["raw_video"]
    if raw.attrs.get(BUILD_STATE_ATTR) != "complete":
        raise RecoveredFrameBaseError("raw_video was not finished by the base publisher.")
    if root.attrs.get("stage_selector_eligible") is not False or (
        record.get("stage_selector_eligible") is not False
    ):
        raise RecoveredFrameBaseError("A recovered frame base must be selector-ineligible.")
    claimed = [name for name in UNCLAIMED_RAW_ATTRS if name in raw.attrs]
    if claimed:
        raise RecoveredFrameBaseError(
            f"raw_video claims {claimed}, which a recovered frame base does not know."
        )
    images = raw["images_ds"]
    indices = raw["original_frame_indices"]
    if images.dtype != np.dtype("uint8") or indices.dtype != np.dtype("int32"):
        raise RecoveredFrameBaseError(
            "raw_video/images_ds must be uint8 and original_frame_indices int32."
        )
    if (
        tuple(int(value) for value in images.chunks) != sampled_training_image_chunk_shape(images.shape)
        or str(images.attrs.get("storage_contract_schema_id") or "")
        != SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID
    ):
        raise RecoveredFrameBaseError(
            "raw_video/images_ds must use one-frame chunks and declare the sampled "
            "training image storage contract."
        )
    source = record.get("source")
    if not isinstance(source, dict):
        raise RecoveredFrameBaseError("The publication record names no source.")
    recorded = root.attrs.get("array_sha256")
    if not isinstance(recorded, dict) or (
        source.get("images_sha256") != recorded.get(SOURCE_IMAGES)
        or source.get("frame_indices_sha256") != recorded.get(SOURCE_FRAME_INDICES)
    ):
        raise RecoveredFrameBaseError(
            "The publication record's source digests are not the recovery's digests."
        )
    if _sha256_array(np.asarray(images[:])) != source["images_sha256"]:
        raise RecoveredFrameBaseError(
            "raw_video/images_ds is not pixel for pixel the recovered frames."
        )
    if not np.array_equal(
        frames.source_frames, np.asarray(root[SOURCE_FRAME_INDICES][:], dtype=np.int64)
    ):
        raise RecoveredFrameBaseError(
            "raw_video/original_frame_indices differs from the recovered frame rows."
        )
    if (
        record.get("frame_count") != frames.frame_count
        or list(record.get("camera_frame_shape_hw") or []) != list(frames.source_frame_shape_hw)
        or list(record.get("stored_frame_shape_hw") or [])
        != [int(images.shape[1]), int(images.shape[2])]
        or record.get(FRAME_INDEX_DOMAIN_ATTR) != FRAME_INDEX_DOMAIN_LEGACY_ROW
    ):
        raise RecoveredFrameBaseError("The publication record disagrees with raw_video.")
    return {
        "valid": True,
        "kind": frames.kind,
        "frames": frames.frame_count,
        "stored_frame_shape_hw": [int(images.shape[1]), int(images.shape[2])],
        "camera_frame_shape_hw": list(frames.source_frame_shape_hw),
        "frame_index_domain": frames.frame_index_domain,
        "images_sha256": source["images_sha256"],
        "frame_indices_sha256": source["frame_indices_sha256"],
        "camera_frames_available": False,
    }


def publish_recovered_training_frame_base(
    zarr_path: Path, *, camera_frame_hw: Sequence[int], apply: bool = False
) -> dict[str, Any]:
    """Add the recovered frame base to a recovered store. Default is a dry run."""

    zarr_path = Path(zarr_path).expanduser().resolve()
    plan = plan_recovered_training_frame_base(zarr_path, camera_frame_hw=camera_frame_hw)
    indices = plan.pop("_indices")
    source_detect = plan.pop("_source_detect")
    recovery_schema_id = plan.pop("_recovery_schema_id")
    if not apply:
        return {**plan, "status": "would_write"}

    root = open_zarr_group_direct(zarr_path, mode="r+")
    if "raw_video" in root:
        # Only an unfinished build of this tool reaches here (see the plan).
        del root["raw_video"]
    frame_count = plan["frames"]
    stored_h, stored_w = plan["stored_frame_shape_hw"]
    raw = root.create_group("raw_video")
    raw.attrs[BUILD_STATE_ATTR] = "in_progress"
    try:
        images = raw.create_array(
            "images_ds",
            shape=(frame_count, stored_h, stored_w),
            chunks=sampled_training_image_chunk_shape((frame_count, stored_h, stored_w)),
            dtype="uint8",
            fill_value=0,
            compressors=[],
        )
        images.attrs.update(
            {
                "format": "gray",
                "resolution": [stored_h, stored_w],
                "storage_contract_schema_id": SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
                "access_unit": "complete_sampled_frame",
            }
        )
        source_images = root[SOURCE_IMAGES]
        for start in range(0, frame_count, _COPY_BATCH):
            stop = min(start + _COPY_BATCH, frame_count)
            images[start:stop] = np.asarray(source_images[start:stop])
        if _sha256_array(np.asarray(images[:])) != plan["source_images_sha256"]:
            raise RecoveredFrameBaseError(
                "The copied frames are not pixel for pixel the recovered frames."
            )
        raw.create_array(
            "original_frame_indices",
            data=indices.astype(np.int32),
            chunks=(min(1000, frame_count),),
        )
        created_at_utc = datetime.now(timezone.utc).isoformat()
        raw.attrs.update(
            {
                "total_frames": frame_count,
                "imported_frame_count": frame_count,
                "original_resolution": list(plan["camera_frame_shape_hw"]),
                "downsampled_resolution": [stored_h, stored_w],
                "downsample_formats": ["gray"],
                "has_full_resolution": False,
                "has_downsampled": True,
                FRAME_INDEX_DOMAIN_ATTR: FRAME_INDEX_DOMAIN_LEGACY_ROW,
                "import_timestamp": created_at_utc,
                BUILD_STATE_ATTR: "complete",
            }
        )
        record = {
            "schema_id": RECOVERED_BASE_SCHEMA_ID,
            "schema_version": RECOVERED_BASE_SCHEMA_VERSION,
            "publication_status": "complete",
            "frames_available": ["images_ds"],
            "camera_frames_available": False,
            "pixel_provenance": RECOVERED_BASE_PIXEL_PROVENANCE,
            "pixel_contract": None,
            FRAME_INDEX_DOMAIN_ATTR: FRAME_INDEX_DOMAIN_LEGACY_ROW,
            "frame_count": frame_count,
            "stored_frame_shape_hw": [stored_h, stored_w],
            "camera_frame_shape_hw": list(plan["camera_frame_shape_hw"]),
            "camera_frame_size_evidence": plan["camera_frame_size_evidence"],
            "source": {
                "recovery_schema_id": recovery_schema_id,
                "images": SOURCE_IMAGES,
                "images_sha256": plan["source_images_sha256"],
                "frame_indices": SOURCE_FRAME_INDICES,
                "frame_indices_sha256": plan["source_frame_indices_sha256"],
                "source_detect": source_detect,
            },
            "stage_selector_eligible": False,
            "metadata_mode": "consolidated_refreshed_after_write",
            "created_at_utc": created_at_utc,
            "run_provenance": build_writer_run_provenance(
                command=TOOL_NAME,
                params={
                    "camera_frame_shape_hw": list(plan["camera_frame_shape_hw"]),
                    "frame_count": frame_count,
                },
                input_artifacts=[
                    {"role": "recovered_frames", "path": SOURCE_IMAGES,
                     "sha256": plan["source_images_sha256"]},
                    {"role": "recovered_frame_rows", "path": SOURCE_FRAME_INDICES,
                     "sha256": plan["source_frame_indices_sha256"]},
                ],
            ),
        }
        root.attrs[RECOVERED_BASE_PUBLICATION_ATTR] = record
    except Exception:
        # A failed publication leaves no partial base behind.
        if RECOVERED_BASE_PUBLICATION_ATTR in root.attrs:
            del root.attrs[RECOVERED_BASE_PUBLICATION_ATTR]
        del root["raw_video"]
        raise

    refresh_recovered_store_metadata(zarr_path)
    validation = validate_recovered_training_frame_base(zarr_path)
    # The recovery's own arrays, read through the refreshed consolidated view.
    _recovered_source(zarr_path)
    return {**plan, "status": "written", "validation": validation}


def refresh_recovered_store_metadata(zarr_path: Path) -> None:
    """Refresh the store's consolidated metadata after a group was added.

    The recovered stores are published with consolidated metadata, and their
    readers use it. A writer that adds a group refreshes it as its last step.
    """

    with archive_metadata_publication_lock(zarr_path):
        consolidate_metadata_capture_expected_warnings(zarr_path)


__all__ = [
    "RecoveredFrameBaseError",
    "TOOL_NAME",
    "plan_recovered_training_frame_base",
    "publish_recovered_training_frame_base",
    "refresh_recovered_store_metadata",
    "validate_recovered_training_frame_base",
]
