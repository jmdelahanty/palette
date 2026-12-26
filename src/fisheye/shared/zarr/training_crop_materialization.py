"""Strict source binding for self-contained training crop pixels.

The geometry-only crop contract remains the authority for observation identity
and coordinate semantics.  This module binds a copied ``roi_images`` surface
to that authority without pretending the training archive owns a second
crop-v2 authority.  Pixel payloads are deliberately not re-hashed when a
consumer opens a multi-gigabyte training store; publication is responsible for
physical-copy checksums, while this binding revalidates the small identity
columns that join inference output back to the source observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import zarr

from fisheye.shared.orange_crop_compression import (
    CQP_GOP1_PROFILE,
    CQP_TUNING,
    CROP_SOURCE_COMPRESSION_ATTR,
    CropCompressionRefusal,
    LOSSLESS_PROFILE,
    recorded_crop_compression,
)
from fisheye.shared.roi_pixel_contract import (
    CropRunDeclaredStateRefusal,
    ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
    SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
    normalize_pixel_contract,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.crop_schema import (
    CROP_GEOMETRY_SCHEMA_V1,
    derive_crop_placement_geometry,
)
from fisheye.shared.zarr.detection_schema import (
    derive_canonical_detection_geometry,
)
from fisheye.shared.zarr.manifest_digest import (
    CANONICAL_JSON_DIGEST_ALGORITHM,
    canonical_json_sha256,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct

TRAINING_CROP_MATERIALIZATION_SCHEMA_ID = "palette.training_crop_materialization.v1"
TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE = (
    "training_crop_materialization_binding"
)
TRAINING_CROP_MATERIALIZATION_BINDING_SCHEMA_ID = (
    "palette.training_crop_materialization_binding"
)
TRAINING_CROP_MATERIALIZATION_BINDING_SCHEMA_VERSION = 1
SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER = "sampled_training_images_full"
SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER = (
    "sampled_acquisition_crop_video_hybrid"
)
SAMPLED_TRAINING_CROP_GEOMETRY_SCHEMA_ID = "palette.sampled_training_crop_geometry"
SAMPLED_TRAINING_CROP_GEOMETRY_SCHEMA_VERSION = 1
# Per-row pixel source code maps of the acquisition-hybrid provider.  The
# codes mean the same in every version: 0 = the row's pixels came from the
# acquisition crop video, 1 = from the full-frame fallback.  Version 1 labels
# code 0 "acquisition_crop_video_lossless"; that label is historical and says
# nothing reliable about compression (it would be wrong on a constant-QP run).
# Version 2 (2026-12-23) names only where the pixels came from; the
# compression is stated by ``source_crop_compression``.  Runs written before
# version 2 carry the v1 map and no version attr; they are not rewritten.
ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V1 = {
    "0": "acquisition_crop_video_lossless",
    "1": "sampled_images_full_fallback",
}
ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V2 = {
    "0": "acquisition_crop_video",
    "1": "sampled_images_full_fallback",
}
ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAPS = {
    1: ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V1,
    2: ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V2,
}
ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR = "pixel_source_code_map_version"
# The version new runs write.
ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION = 2
# The historical name, kept for importers: the v1 map.
ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP = ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V1
ACQUISITION_HYBRID_FALLBACK_PIXEL_SOURCE_CODE = 1
ACQUISITION_HYBRID_FALLBACK_REASON_CODE_MAP = {
    "0": "none",
    "1": "missing_crop_metadata",
    "2": "blank_crop_frame",
    "3": "crop_has_no_detection",
    "4": "invalid_crop_geometry",
    "5": "reviewed_bbox_outside_recorded_crop",
}
ACQUISITION_HYBRID_CROP_VIDEO_PIXEL_SOURCE_CODE = 0
# ``source_pixels`` values the acquisition-hybrid writer stamps: the frozen
# lossless crop encoder, or palette.orange_crop_cqp_gop1.v1 (constant QP).
SAMPLED_ACQUISITION_CROP_HYBRID_LOSSLESS_SOURCE_PIXELS = (
    "lossless_acquisition_crop_or_explicit_full_frame_fallback"
)
SAMPLED_ACQUISITION_CROP_HYBRID_CQP_SOURCE_PIXELS = (
    "cqp_acquisition_crop_or_explicit_full_frame_fallback"
)
# The only ``decode_backend`` values decode_acquisition_crop_frames_exact
# records when it decoded crop-video rows: the PyNvVideoCodec NV12 Y plane,
# copied to the host through torch or CuPy (the same bytes either way).
SAMPLED_ACQUISITION_CROP_HYBRID_PYNVVC_LUMA_DECODE_BACKENDS = frozenset(
    {
        "pynvvc_luma_exact_gop1_seek_torch",
        "pynvvc_luma_exact_gop1_seek_cupy",
    }
)
TRAINING_CROP_MATERIALIZATION_PROVIDERS = (
    "source_video_pynvvc_luma",
    "verified_flat_roi_cache",
    "crop_image_source_v1",
    SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER,
    SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER,
)

_BASE_IDENTITY_ARRAYS = (
    *CROP_GEOMETRY_SCHEMA_V1.binding_paths,
    "source_frame_indices",
)
_SOURCE_CROP_IDENTITY_ARRAYS = ("source_crop_row_ids",)
_OPTIONAL_CLIPPED_IDENTITY_ARRAYS = (
    "source_clip_local_frame_indices",
    "source_clip_indices",
)
_ACQUISITION_HYBRID_IDENTITY_ARRAYS = (
    "source_training_row_indices",
    "source_crop_meta_row_indices",
    "source_crop_video_frame_indices",
    "source_crop_local_frame_ids",
    "pixel_source_codes",
    "fallback_reason_codes",
)


# What each row of an acquisition-hybrid run records beside its pixel source
# code: why it fell back (0 = it did not) and where in the crop video it came
# from (-1 = nowhere).  Array name and exact dtype, one entry per stored row.
ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS = (
    ("fallback_reason_codes", np.dtype(np.uint8)),
    ("source_crop_meta_row_indices", np.dtype(np.int64)),
    ("source_crop_video_frame_indices", np.dtype(np.int64)),
    ("source_crop_local_frame_ids", np.dtype(np.int64)),
)
ACQUISITION_HYBRID_NO_FALLBACK_REASON_CODE = 0
# Reasons a row of a run with fallback rows is unnamed on its own evidence
# (crop_consumer.crop_run_row_pixel_sources).  The two array-level reasons are
# followed by ":" and the array names, comma-separated, in the order above.
ROW_EVIDENCE_CONFLICT = "row_evidence_conflict"
ROW_EVIDENCE_MISSING = "row_evidence_missing"
ROW_EVIDENCE_MALFORMED = "row_evidence_malformed"


class TrainingCropMaterializationError(RuntimeError):
    """Raised when training pixels are not exactly bound to crop geometry."""


class PixelSourceCodeMapError(ValueError):
    """A run's per-row pixel source code map is not a known version."""


def declared_pixel_source_code_map(attrs: Mapping[str, Any]) -> tuple[int, dict[str, str]]:
    """Return ``(version, map)`` of an acquisition-hybrid run's code map.

    A run without ``pixel_source_code_map_version`` was written before version
    2 and must carry exactly the v1 map.  A run that declares a version must
    carry exactly that version's map.  An unknown version, a version that is
    not an integer, or a map that differs from its version's map is refused by
    name.  The labels are returned as declared; the compression is never read
    from them (use ``source_crop_compression``).
    """

    declared = attrs.get(ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR)
    if declared is None:
        version = 1
    elif type(declared) is int and declared in ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAPS:
        version = declared
    else:
        raise PixelSourceCodeMapError(
            f"{ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR} {declared!r} is not a "
            f"known pixel source code map version "
            f"({sorted(ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAPS)})."
        )
    observed = attrs.get("pixel_source_code_map")
    expected = ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAPS[version]
    if not isinstance(observed, Mapping) or dict(observed) != expected:
        raise PixelSourceCodeMapError(
            f"pixel_source_code_map differs from the version {version} map "
            f"({'declared' if declared is not None else 'implied by no version attr'})."
        )
    return version, dict(expected)


@dataclass(frozen=True)
class BoundTrainingCropMaterialization:
    archive_path: Path
    run_id: str
    run_path: str
    run_group: zarr.Group
    roi_images: zarr.Array
    instance_key: zarr.Array
    source_frame_indices: zarr.Array
    binding: Mapping[str, Any]

    @property
    def row_count(self) -> int:
        return int(self.roi_images.shape[0])

    @property
    def roi_shape(self) -> tuple[int, int]:
        return (int(self.roi_images.shape[1]), int(self.roi_images.shape[2]))


def _crop_video_row_evidence(
    reason_codes: np.ndarray,
    meta_rows: np.ndarray,
    video_rows: np.ndarray,
    local_crop_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per row, what a crop-video row must record: ``(no fallback reason, crop-video lineage)``.

    A row whose pixels came from the acquisition crop video records fallback
    reason 0 and a nonnegative crop metadata row, crop-video frame index and
    recorder-local crop frame id.  The publication validator requires both of
    every crop-video row, and the by-row pixel naming names a crop-video row
    only when both hold; this is the one statement of the two conditions.
    """

    no_fallback_reason = reason_codes == ACQUISITION_HYBRID_NO_FALLBACK_REASON_CODE
    lineage = (meta_rows >= 0) & (video_rows >= 0) & (local_crop_rows >= 0)
    return no_fallback_reason, lineage


def _array_declaration(array: Any) -> dict[str, Any]:
    return {
        "dtype": np.dtype(array.dtype).str,
        "shape": [int(value) for value in array.shape],
    }


def _identity_digest(array: Any) -> str:
    return sha256_array(np.asarray(array[:]))


def _exact_array(
    run: zarr.Group,
    name: str,
    *,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
) -> np.ndarray:
    node = run[name]
    if np.dtype(node.dtype) != dtype or tuple(int(v) for v in node.shape) != shape:
        raise TrainingCropMaterializationError(
            f"{name} must have exact {dtype} shape {shape}; "
            f"got dtype={node.dtype}, shape={node.shape}."
        )
    return np.asarray(node[:], dtype=dtype)


def validate_sampled_training_images_full_materialization(
    run: zarr.Group,
) -> None:
    """Require the explicit local-frame/acquisition-frame sampled geometry.

    Recording crop-v1 uses the complete acquisition frame axis. A sampled
    training artifact instead owns a compact local image axis and maps it to
    acquisition frames. This validator freezes that distinction rather than
    weakening or falsely relabelling the recording-level crop contract.
    """

    raw_shape = run.attrs.get("source_images_shape")
    if (
        not isinstance(raw_shape, list)
        or len(raw_shape) != 3
        or any(type(value) is not int or value <= 0 for value in raw_shape)
    ):
        raise TrainingCropMaterializationError(
            "sampled images_full provider requires source_images_shape=[F,H,W]."
        )
    frame_count, source_height, source_width = (int(v) for v in raw_shape)
    if run.attrs.get("source_images_path") != "raw_video/images_full":
        raise TrainingCropMaterializationError(
            "sampled provider source_images_path must be raw_video/images_full."
        )
    if str(run.attrs.get("source_images_dtype") or "") not in {"uint8", "|u1"}:
        raise TrainingCropMaterializationError(
            "sampled images_full provider requires exact uint8 source pixels."
        )
    if (
        int(run.attrs.get("height") or 0) != source_height
        or int(run.attrs.get("width") or 0) != source_width
    ):
        raise TrainingCropMaterializationError(
            "sampled provider source dimensions differ from source_images_shape."
        )
    source_refined_run = str(run.attrs.get("source_refined_detect_run") or "").strip()
    if not source_refined_run or "/" in source_refined_run:
        raise TrainingCropMaterializationError(
            "sampled provider requires one safe source refined-detect run name."
        )
    if run.attrs.get("source_frame_decision_path") != (
        f"detect_frame_decision_runs/{source_refined_run}"
    ):
        raise TrainingCropMaterializationError(
            "source frame-decision path must bind the selected refined run."
        )
    row_count = int(run["roi_images"].shape[0])
    keys = _exact_array(
        run,
        "instance_key",
        dtype=np.dtype(np.uint64),
        shape=(row_count,),
    )
    if np.unique(keys).shape[0] != row_count:
        raise TrainingCropMaterializationError("instance_key values must be unique.")
    local_frames = _exact_array(
        run,
        "frame_indices",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    acquisition_frames = _exact_array(
        run,
        "source_acquisition_frame_index",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    source_frames = _exact_array(
        run,
        "source_frame_indices",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    if not np.array_equal(source_frames, acquisition_frames):
        raise TrainingCropMaterializationError(
            "source_frame_indices must equal source acquisition-frame identity."
        )
    if row_count and (
        int(local_frames.min()) < 0
        or int(local_frames.max()) >= frame_count
        or np.any(local_frames[1:] < local_frames[:-1])
    ):
        raise TrainingCropMaterializationError(
            "frame_indices must be sorted within the sampled images_full axis."
        )
    if np.any(acquisition_frames < 0):
        raise TrainingCropMaterializationError(
            "source acquisition-frame identities must be nonnegative."
        )
    expected_offsets = np.zeros(frame_count + 1, dtype=np.int64)
    expected_offsets[1:] = np.cumsum(
        np.bincount(local_frames, minlength=frame_count), dtype=np.int64
    )
    offsets = _exact_array(
        run,
        "frame_row_offsets",
        dtype=np.dtype(np.int64),
        shape=(frame_count + 1,),
    )
    if not np.array_equal(offsets, expected_offsets):
        raise TrainingCropMaterializationError(
            "frame_row_offsets does not exactly index sampled local frames."
        )

    bbox_norm = _exact_array(
        run,
        "bbox_norm_coords",
        dtype=np.dtype(np.float32),
        shape=(row_count, 4),
    )
    if row_count:
        half = np.float32(0.5)
        if (
            not np.isfinite(bbox_norm).all()
            or np.any(bbox_norm[:, 2:] <= 0)
            or np.any(bbox_norm[:, :2] - bbox_norm[:, 2:] * half < 0)
            or np.any(bbox_norm[:, :2] + bbox_norm[:, 2:] * half > 1)
        ):
            raise TrainingCropMaterializationError(
                "bbox_norm_coords must be finite, positive-area, and contained."
            )
    expected_bbox_img, expected_centers = derive_canonical_detection_geometry(
        bbox_norm,
        source_width=source_width,
        source_height=source_height,
    )
    bbox_img = _exact_array(
        run,
        "bbox_img_xyxy",
        dtype=np.dtype(np.float32),
        shape=(row_count, 4),
    )
    centers = _exact_array(
        run,
        "centers_img_xy",
        dtype=np.dtype(np.float32),
        shape=(row_count, 2),
    )
    if not np.array_equal(bbox_img, expected_bbox_img) or not np.array_equal(
        centers, expected_centers
    ):
        raise TrainingCropMaterializationError(
            "Sampled crop pixel geometry is not the exact float32 bbox projection."
        )
    sizes = _exact_array(
        run,
        "roi_sizes_full",
        dtype=np.dtype(np.int32),
        shape=(row_count, 2),
    )
    if np.any(sizes <= 0):
        raise TrainingCropMaterializationError("roi_sizes_full must be positive.")
    expected_coordinates, expected_source_crop, expected_bbox_roi = (
        derive_crop_placement_geometry(centers, bbox_img, sizes)
    )
    for name, expected, dtype in (
        ("roi_coordinates_full", expected_coordinates, np.dtype(np.int32)),
        ("source_crop_xywh", expected_source_crop, np.dtype(np.float32)),
        ("bbox_roi_xyxy", expected_bbox_roi, np.dtype(np.float32)),
    ):
        observed = _exact_array(
            run,
            name,
            dtype=dtype,
            shape=tuple(int(v) for v in expected.shape),
        )
        if not np.array_equal(observed, expected):
            raise TrainingCropMaterializationError(
                f"{name} differs from the sampled crop placement rule."
            )
    roi_images = run["roi_images"]
    if np.dtype(roi_images.dtype) != np.dtype(np.uint8) or len(roi_images.shape) != 3:
        raise TrainingCropMaterializationError(
            "roi_images must be one rank-3 uint8 crop payload."
        )
    roi_height, roi_width = (int(v) for v in roi_images.shape[1:])
    if row_count and not np.array_equal(
        sizes,
        np.repeat(
            np.asarray([[roi_width, roi_height]], dtype=np.int32),
            row_count,
            axis=0,
        ),
    ):
        raise TrainingCropMaterializationError(
            "roi_images extent must equal every persisted roi_sizes_full row."
        )
    _exact_array(
        run,
        "source_refined_row_ids",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    _exact_array(
        run,
        "source_row_signature",
        dtype=np.dtype(np.uint8),
        shape=(row_count, 32),
    )
    digest = str(run.attrs.get("source_frame_decision_digest") or "")
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise TrainingCropMaterializationError(
            "source_frame_decision_digest must be one lowercase SHA-256."
        )
    if run.attrs.get("padding_mode") != "zero_outside_source_frame":
        raise TrainingCropMaterializationError(
            "sampled images_full crops require explicit zero padding semantics."
        )
    if run.attrs.get("pixel_verification") != (
        "all_rows_byte_equal_to_source_window_v1"
    ):
        raise TrainingCropMaterializationError(
            "sampled images_full publication requires all-row pixel verification."
        )


def validate_sampled_acquisition_crop_hybrid_materialization(
    run: zarr.Group,
) -> None:
    """Validate explicit acquisition-video versus full-frame fallback rows."""

    raw_shape = run.attrs.get("source_images_shape")
    if (
        not isinstance(raw_shape, list)
        or len(raw_shape) != 3
        or any(type(value) is not int or value <= 0 for value in raw_shape)
    ):
        raise TrainingCropMaterializationError(
            "acquisition hybrid provider requires source_images_shape=[F,H,W]."
        )
    frame_count, source_height, source_width = (int(v) for v in raw_shape)
    if run.attrs.get("source_images_path") != "raw_video/images_full":
        raise TrainingCropMaterializationError(
            "acquisition hybrid fallback must bind raw_video/images_full."
        )
    row_count = int(run["roi_images"].shape[0])
    roi_images = run["roi_images"]
    if np.dtype(roi_images.dtype) != np.dtype(np.uint8) or len(roi_images.shape) != 3:
        raise TrainingCropMaterializationError(
            "roi_images must be one rank-3 uint8 crop payload."
        )
    roi_height, roi_width = (int(value) for value in roi_images.shape[1:])
    declared_shape = run.attrs.get("acquisition_crop_shape")
    if declared_shape != [roi_height, roi_width]:
        raise TrainingCropMaterializationError(
            "acquisition_crop_shape must equal the persisted roi_images extent."
        )
    if (
        int(run.attrs.get("height") or 0) != source_height
        or int(run.attrs.get("width") or 0) != source_width
    ):
        raise TrainingCropMaterializationError(
            "acquisition hybrid source dimensions differ from source_images_shape."
        )

    local_frames = _exact_array(
        run, "frame_indices", dtype=np.dtype(np.int64), shape=(row_count,)
    )
    acquisition_frames = _exact_array(
        run,
        "source_acquisition_frame_index",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    source_frames = _exact_array(
        run, "source_frame_indices", dtype=np.dtype(np.int64), shape=(row_count,)
    )
    if not np.array_equal(source_frames, acquisition_frames):
        raise TrainingCropMaterializationError(
            "source_frame_indices must equal source acquisition-frame identity."
        )
    if row_count and (
        int(local_frames.min()) < 0
        or int(local_frames.max()) >= frame_count
        or np.any(local_frames[1:] < local_frames[:-1])
    ):
        raise TrainingCropMaterializationError(
            "frame_indices must be sorted within the sampled full-frame axis."
        )
    expected_offsets = np.zeros(frame_count + 1, dtype=np.int64)
    expected_offsets[1:] = np.cumsum(
        np.bincount(local_frames, minlength=frame_count), dtype=np.int64
    )
    offsets = _exact_array(
        run,
        "frame_row_offsets",
        dtype=np.dtype(np.int64),
        shape=(frame_count + 1,),
    )
    if not np.array_equal(offsets, expected_offsets):
        raise TrainingCropMaterializationError(
            "frame_row_offsets does not exactly index sampled local frames."
        )

    keys = _exact_array(
        run, "instance_key", dtype=np.dtype(np.uint64), shape=(row_count,)
    )
    if np.unique(keys).shape[0] != row_count:
        raise TrainingCropMaterializationError("instance_key values must be unique.")
    _exact_array(
        run,
        "source_refined_row_ids",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    source_training_rows = _exact_array(
        run,
        "source_training_row_indices",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    if not np.array_equal(source_training_rows, local_frames):
        raise TrainingCropMaterializationError(
            "source_training_row_indices must equal the compact sampled frame index."
        )
    meta_rows = _exact_array(
        run,
        "source_crop_meta_row_indices",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    video_rows = _exact_array(
        run,
        "source_crop_video_frame_indices",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    local_crop_rows = _exact_array(
        run,
        "source_crop_local_frame_ids",
        dtype=np.dtype(np.int64),
        shape=(row_count,),
    )
    source_codes = _exact_array(
        run, "pixel_source_codes", dtype=np.dtype(np.uint8), shape=(row_count,)
    )
    reason_codes = _exact_array(
        run, "fallback_reason_codes", dtype=np.dtype(np.uint8), shape=(row_count,)
    )
    if np.any(source_codes > 1) or np.any(reason_codes > 5):
        raise TrainingCropMaterializationError(
            "Acquisition hybrid source/reason codes are outside the v1 registries."
        )
    acquisition = source_codes == 0
    fallback = source_codes == 1
    no_fallback_reason, crop_video_lineage = _crop_video_row_evidence(
        reason_codes, meta_rows, video_rows, local_crop_rows
    )
    if np.any(acquisition & ~no_fallback_reason) or np.any(
        fallback & (reason_codes == 0)
    ):
        raise TrainingCropMaterializationError(
            "Acquisition rows require reason 0 and fallback rows require a reason."
        )
    if np.any(acquisition & ~crop_video_lineage):
        raise TrainingCropMaterializationError(
            "Acquisition rows require exact nonnegative crop-video lineage."
        )
    if np.any(
        fallback & ((meta_rows != -1) | (video_rows != -1) | (local_crop_rows != -1))
    ):
        raise TrainingCropMaterializationError(
            "Fallback rows must use -1 for unavailable crop-video lineage."
        )

    bbox_norm = _exact_array(
        run, "bbox_norm_coords", dtype=np.dtype(np.float32), shape=(row_count, 4)
    )
    expected_bbox_img, expected_centers = derive_canonical_detection_geometry(
        bbox_norm, source_width=source_width, source_height=source_height
    )
    bbox_img = _exact_array(
        run, "bbox_img_xyxy", dtype=np.dtype(np.float32), shape=(row_count, 4)
    )
    centers = _exact_array(
        run, "centers_img_xy", dtype=np.dtype(np.float32), shape=(row_count, 2)
    )
    if not np.array_equal(bbox_img, expected_bbox_img) or not np.array_equal(
        centers, expected_centers
    ):
        raise TrainingCropMaterializationError(
            "Acquisition hybrid detection projections differ from their authority."
        )
    sizes = _exact_array(
        run, "roi_sizes_full", dtype=np.dtype(np.int32), shape=(row_count, 2)
    )
    expected_sizes = np.repeat(
        np.asarray([[roi_width, roi_height]], dtype=np.int32), row_count, axis=0
    )
    if not np.array_equal(sizes, expected_sizes):
        raise TrainingCropMaterializationError(
            "Every acquisition hybrid row must use the native crop-video extent."
        )
    coordinates = _exact_array(
        run,
        "roi_coordinates_full",
        dtype=np.dtype(np.int32),
        shape=(row_count, 2),
    )
    source_crop = _exact_array(
        run, "source_crop_xywh", dtype=np.dtype(np.float32), shape=(row_count, 4)
    )
    expected_source_crop = np.concatenate(
        (coordinates.astype(np.float32), sizes.astype(np.float32)), axis=1
    )
    if not np.array_equal(source_crop, expected_source_crop):
        raise TrainingCropMaterializationError(
            "source_crop_xywh must exactly describe persisted placement and extent."
        )
    bbox_roi = _exact_array(
        run, "bbox_roi_xyxy", dtype=np.dtype(np.float32), shape=(row_count, 4)
    )
    expected_bbox_roi = bbox_img - np.concatenate(
        (coordinates.astype(np.float32), coordinates.astype(np.float32)), axis=1
    )
    if not np.array_equal(bbox_roi, expected_bbox_roi):
        raise TrainingCropMaterializationError(
            "bbox_roi_xyxy must translate authoritative source-camera boxes."
        )
    if row_count and (
        np.any(bbox_roi[:, :2] < 0)
        or np.any(bbox_roi[:, 2] > roi_width)
        or np.any(bbox_roi[:, 3] > roi_height)
    ):
        raise TrainingCropMaterializationError(
            "Every reviewed box must be fully represented by its persisted pixels."
        )
    _exact_array(
        run,
        "source_row_signature",
        dtype=np.dtype(np.uint8),
        shape=(row_count, 32),
    )
    if run.attrs.get("pixel_verification") != (
        "all_rows_byte_equal_to_declared_provider_v1"
    ):
        raise TrainingCropMaterializationError(
            "Acquisition hybrid publication requires all-row pixel verification."
        )
    if run.attrs.get("fallback_policy") != "sampled_images_full_zero_padded_v1":
        raise TrainingCropMaterializationError(
            "Acquisition hybrid fallback policy is missing or ambiguous."
        )
    try:
        declared_pixel_source_code_map(run.attrs)
    except PixelSourceCodeMapError as exc:
        raise TrainingCropMaterializationError(
            f"Acquisition hybrid code registries differ from the frozen maps: {exc}"
        ) from exc
    if run.attrs.get("fallback_reason_code_map") != (
        ACQUISITION_HYBRID_FALLBACK_REASON_CODE_MAP
    ):
        raise TrainingCropMaterializationError(
            "Acquisition hybrid code registries differ from the frozen v1 maps."
        )


ACQUISITION_CROP_PIXEL_CONTRACT_EVIDENCE_SCHEMA_ID = (
    "palette.acquisition_crop_pixel_contract_evidence"
)
# Version 2 (2026-12-23): admitted constant-QP sources are named; the
# ``lossy_source`` verdict became ``compression_not_admitted``.
ACQUISITION_CROP_PIXEL_CONTRACT_EVIDENCE_SCHEMA_VERSION = 2
# Verdicts, in the order a run's reasons are listed.  ``named`` is the only
# verdict that names the run's pixels.
EVIDENCE_VERDICT_NAMED = "named"
EVIDENCE_VERDICT_NOT_THIS_PROVIDER = "not_this_provider"
EVIDENCE_VERDICT_COMPRESSION_NOT_ADMITTED = "compression_not_admitted"
EVIDENCE_VERDICT_EVIDENCE_MISSING = "evidence_missing"
EVIDENCE_VERDICT_EVIDENCE_CONFLICTING = "evidence_conflicting"
EVIDENCE_VERDICT_FALLBACK_ROW = "fallback_row"
EVIDENCE_STATUS_PRESENT = "present"
EVIDENCE_STATUS_MISSING = "missing"
EVIDENCE_STATUS_CONFLICTING = "conflicting"
SOURCE_COMPRESSION_LOSSLESS = "lossless"
SOURCE_COMPRESSION_CONSTANT_QP = "constant_qp"
SOURCE_COMPRESSION_UNKNOWN = "unknown"

_ABSENT = object()

# Encoder fields every admitted crop stream shares, lossless or constant QP.
_CROP_ENCODER_EVIDENCE = {
    "codec": "hevc",
    "resolved_gop_length": 1,
    "source_format": "mono8",
    "resize_enabled": False,
}
# Encoder fields that differ by admitted compression rule.
_LOSSLESS_ENCODER_RULE_EVIDENCE = {
    "tuning": "lossless",
    "rate_control_strategy": "lossless",
    "profile_name": LOSSLESS_PROFILE,
    "qp": 0,
}
_CROP_SOURCE_PIXEL_CONTRACT_EVIDENCE = {
    "id": "orange.crop.mono8.v1",
    "dtype": "uint8",
    "value_range": "0_255",
    "pixel_format": "mono8",
}


def _exactly(observed: object, expected: object) -> bool:
    """Equality that does not let ``True``/``False`` stand in for 1/0."""

    return type(observed) is type(expected) and observed == expected


def _jsonable(value: object) -> object:
    if value is _ABSENT:
        return None
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _piece(observed: object, *, ok: bool, expected: object) -> dict[str, Any]:
    if observed is _ABSENT or observed is None:
        status = EVIDENCE_STATUS_MISSING
    else:
        status = EVIDENCE_STATUS_PRESENT if ok else EVIDENCE_STATUS_CONFLICTING
    return {"status": status, "observed": _jsonable(observed), "expected": _jsonable(expected)}


def _get(mapping: object, key: str) -> object:
    return mapping.get(key, _ABSENT) if isinstance(mapping, Mapping) else _ABSENT


def acquisition_crop_pixel_contract_evidence(run: Any) -> dict[str, Any]:
    """Report, piece by piece, whether an acquisition-hybrid run's pixels are named.

    Every piece of evidence the pixel-contract rule relies on is listed as
    ``present`` (as required), ``missing`` or ``conflicting``, with the value
    read and the value required.  ``unnamed_reasons`` lists every reason the
    run is unnamed, in a fixed order (``compression_not_admitted``,
    ``evidence_missing``, ``evidence_conflicting``, ``fallback_row``), and
    ``verdict`` is the first of them, or ``named``.  The compression is
    re-checked by its owner (``orange_crop_compression.recorded_crop_compression``):
    the lossless encoder and ``palette.orange_crop_cqp_gop1.v1`` are both
    admitted and both named; ``source_compression``, ``compression`` and
    ``constant_qp`` keep them apart.  The run is only read.
    """

    return _acquisition_crop_evidence_and_row_codes(run)[0]


def _acquisition_crop_evidence_and_row_codes(
    run: Any,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """The evidence report and the per-row codes it was computed from.

    The codes are returned, in stored row order, only when ``pixel_source_codes``
    is one known ``uint8`` code per ``roi_images`` row (the report's
    ``pixel_source_codes`` piece is ``present``); otherwise ``None``.
    """

    attrs = run.attrs
    provider = attrs.get("training_materialization_provider", _ABSENT)
    report: dict[str, Any] = {
        "schema_id": ACQUISITION_CROP_PIXEL_CONTRACT_EVIDENCE_SCHEMA_ID,
        "schema_version": ACQUISITION_CROP_PIXEL_CONTRACT_EVIDENCE_SCHEMA_VERSION,
        "provider": _jsonable(provider),
    }
    if provider != SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER:
        report.update(
            {
                "verdict": EVIDENCE_VERDICT_NOT_THIS_PROVIDER,
                "unnamed_reasons": [EVIDENCE_VERDICT_NOT_THIS_PROVIDER],
                "pieces": {},
                "source_compression": SOURCE_COMPRESSION_UNKNOWN,
                "row_count": None,
                "fallback_row_count": None,
                "contract_name": None,
            }
        )
        return report, None

    pieces: dict[str, dict[str, Any]] = {}

    def add(name: str, observed: object, expected: object, ok: bool | None = None) -> None:
        pieces[name] = _piece(
            observed,
            ok=_exactly(observed, expected) if ok is None else ok,
            expected=expected,
        )

    add("training_materialization_provider", provider, provider)
    add(
        "training_materialization_schema",
        attrs.get("training_materialization_schema", _ABSENT),
        TRAINING_CROP_MATERIALIZATION_SCHEMA_ID,
    )
    add(
        "artifact_class",
        attrs.get("artifact_class", _ABSENT),
        "sampled_training_materialized_crops",
    )
    add("crop_storage_mode", attrs.get("crop_storage_mode", _ABSENT), "materialized")
    pieces["roi_images"] = {
        "status": EVIDENCE_STATUS_PRESENT if "roi_images" in run else EVIDENCE_STATUS_MISSING,
        "observed": "roi_images" in run,
        "expected": True,
    }
    source_pixels = attrs.get("source_pixels", _ABSENT)
    add("source_pixel_range", attrs.get("source_pixel_range", _ABSENT), "0_255")
    backend = attrs.get("decode_backend", _ABSENT)
    add(
        "decode_backend",
        backend,
        sorted(SAMPLED_ACQUISITION_CROP_HYBRID_PYNVVC_LUMA_DECODE_BACKENDS),
        ok=backend in SAMPLED_ACQUISITION_CROP_HYBRID_PYNVVC_LUMA_DECODE_BACKENDS,
    )
    evidence_backend = _get(attrs.get("decode_evidence"), "backend")
    add(
        "decode_evidence.backend",
        evidence_backend,
        "equal to decode_backend",
        # Judged against decode_backend only when that is recorded; a missing
        # decode_backend is reported under its own name.
        ok=backend is _ABSENT or evidence_backend == backend,
    )
    encoder_contract = attrs.get("acquisition_encoder_contract", _ABSENT)
    add(
        "acquisition_encoder_contract.schema_id",
        _get(encoder_contract, "schema_id"),
        "palette.orange_acquisition_crop_encoder_binding",
    )
    add(
        "acquisition_encoder_contract.schema_version",
        _get(encoder_contract, "schema_version"),
        1,
    )
    crop_compression = _get(encoder_contract, "crop_compression")
    encoder = _get(encoder_contract, "encoder")
    # The compression rule, re-checked by its owner against what the run
    # records: the lossless encoder, or palette.orange_crop_cqp_gop1.v1.
    compression: dict[str, Any] | None = None
    compression_refusal: str | None = None
    if encoder is _ABSENT:
        pieces["compression"] = {"status": EVIDENCE_STATUS_MISSING, "observed": None,
                                 "expected": "an admitted crop compression rule"}
    else:
        try:
            compression = recorded_crop_compression(
                encoder if isinstance(encoder, Mapping) else None,
                None if crop_compression is _ABSENT else crop_compression,
            )
        except CropCompressionRefusal as exc:
            compression_refusal = str(exc)
        pieces["compression"] = {
            "status": EVIDENCE_STATUS_PRESENT if compression else EVIDENCE_STATUS_CONFLICTING,
            "observed": compression if compression else compression_refusal,
            "expected": "an admitted crop compression rule",
        }
    constant_qp = compression is not None and compression["lossless"] is False
    for key, expected in _CROP_ENCODER_EVIDENCE.items():
        add(f"acquisition_encoder_contract.encoder.{key}", _get(encoder, key), expected)
    # Per-rule fields: the rule the run's own crop_compression names, else lossless.
    rule_fields = (
        {"tuning": CQP_TUNING, "rate_control_strategy": "cqp",
         "profile_name": CQP_GOP1_PROFILE, "qp": _get(crop_compression, "qp")}
        if crop_compression is not _ABSENT
        else _LOSSLESS_ENCODER_RULE_EVIDENCE
    )
    for key, expected in rule_fields.items():
        add(f"acquisition_encoder_contract.encoder.{key}", _get(encoder, key), expected)
    # source_pixels names the same compression the encoder contract records.
    add(
        "source_pixels",
        source_pixels,
        SAMPLED_ACQUISITION_CROP_HYBRID_CQP_SOURCE_PIXELS
        if crop_compression is not _ABSENT
        else SAMPLED_ACQUISITION_CROP_HYBRID_LOSSLESS_SOURCE_PIXELS,
    )
    # A stamped compression record must be the one the encoder contract implies.
    stamped = attrs.get(CROP_SOURCE_COMPRESSION_ATTR, _ABSENT)
    if stamped is not _ABSENT:
        stamped_core = (
            {k: v for k, v in stamped.items() if k not in ("summary_path", "summary_sha256")}
            if isinstance(stamped, Mapping)
            else stamped
        )
        stamped_summary_ok = isinstance(stamped, Mapping) and (
            stamped.get("summary_path") == attrs.get("acquisition_crop_summary_path")
            and stamped.get("summary_sha256") == attrs.get("acquisition_crop_summary_sha256")
        )
        add(
            CROP_SOURCE_COMPRESSION_ATTR,
            stamped,
            "the compression the encoder contract records, with the run's summary path and SHA-256",
            ok=compression is not None and stamped_core == compression and stamped_summary_ok,
        )
    pixel = _get(encoder_contract, "source_pixel_contract")
    for key, expected in _CROP_SOURCE_PIXEL_CONTRACT_EVIDENCE.items():
        add(
            f"acquisition_encoder_contract.source_pixel_contract.{key}",
            _get(pixel, key),
            expected,
        )
    add(
        "pixel_verification",
        attrs.get("pixel_verification", _ABSENT),
        "all_rows_byte_equal_to_declared_provider_v1",
    )
    code_map = attrs.get("pixel_source_code_map", _ABSENT)
    code_map_version: int | None = None
    code_map_refusal: str | None = None
    try:
        code_map_version, _ = declared_pixel_source_code_map(attrs)
    except PixelSourceCodeMapError as exc:
        code_map_refusal = str(exc)
    add(
        "pixel_source_code_map",
        code_map,
        "the map of its declared version (v1 when no version is declared)",
        ok=code_map_version is not None,
    )
    if ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR in attrs:
        declared_version = attrs.get(ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR)
        add(
            ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR,
            declared_version,
            sorted(ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAPS),
            ok=type(declared_version) is int
            and declared_version in ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAPS,
        )

    row_count: int | None = None
    fallback_rows: int | None = None
    row_codes: np.ndarray | None = None
    if "pixel_source_codes" not in run:
        add("pixel_source_codes", _ABSENT, "uint8, one code per roi_images row")
    else:
        codes_array = run["pixel_source_codes"]
        shape = [int(value) for value in codes_array.shape]
        expected_rows = int(run["roi_images"].shape[0]) if "roi_images" in run else None
        well_formed = (
            np.dtype(codes_array.dtype) == np.dtype(np.uint8)
            and expected_rows is not None
            and expected_rows >= 1
            and shape == [expected_rows]
        )
        pieces["pixel_source_codes"] = {
            "status": EVIDENCE_STATUS_PRESENT if well_formed else EVIDENCE_STATUS_CONFLICTING,
            "observed": {"dtype": str(np.dtype(codes_array.dtype)), "shape": shape},
            "expected": {"dtype": "uint8", "shape": [expected_rows]},
        }
        if well_formed:
            codes = np.asarray(codes_array[:], dtype=np.uint8)
            # The code numbers are the same in every map version.
            known = np.asarray([int(code) for code in ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V2])
            if not np.isin(codes, known).all():
                pieces["pixel_source_codes"]["status"] = EVIDENCE_STATUS_CONFLICTING
                pieces["pixel_source_codes"]["observed"]["unknown_codes"] = sorted(
                    int(code) for code in np.unique(codes[~np.isin(codes, known)])
                )
            else:
                row_codes = codes
                row_count = int(codes.shape[0])
                fallback_rows = int(
                    np.count_nonzero(
                        codes != ACQUISITION_HYBRID_CROP_VIDEO_PIXEL_SOURCE_CODE
                    )
                )

    if compression is None:
        source_compression = SOURCE_COMPRESSION_UNKNOWN
    elif constant_qp:
        source_compression = SOURCE_COMPRESSION_CONSTANT_QP
    else:
        source_compression = SOURCE_COMPRESSION_LOSSLESS

    statuses = {name: piece["status"] for name, piece in pieces.items()}
    reasons: list[str] = []
    if pieces["compression"]["status"] == EVIDENCE_STATUS_CONFLICTING:
        reasons.append(EVIDENCE_VERDICT_COMPRESSION_NOT_ADMITTED)
    if any(status == EVIDENCE_STATUS_MISSING for status in statuses.values()):
        reasons.append(EVIDENCE_VERDICT_EVIDENCE_MISSING)
    if any(status == EVIDENCE_STATUS_CONFLICTING for status in statuses.values()):
        reasons.append(EVIDENCE_VERDICT_EVIDENCE_CONFLICTING)
    if fallback_rows:
        # A mixed crop-video / full-frame run.  The hybrid contract
        # (orange_mono_pynvvc_luma_hybrid_uint8_v1) routes rows through
        # ``source_pixel_kind_codes`` with another kind map, so it does not
        # describe this run either; it stays unnamed.
        reasons.append(EVIDENCE_VERDICT_FALLBACK_ROW)
    named = not reasons
    if named and compression is None:  # pragma: no cover
        raise AssertionError("A named acquisition crop run must record an admitted compression.")
    report.update(
        {
            "verdict": EVIDENCE_VERDICT_NAMED if named else reasons[0],
            "unnamed_reasons": reasons,
            "missing": sorted(n for n, s in statuses.items() if s == EVIDENCE_STATUS_MISSING),
            "conflicting": sorted(
                n for n, s in statuses.items() if s == EVIDENCE_STATUS_CONFLICTING
            ),
            "pieces": pieces,
            "source_compression": source_compression,
            "compression": compression,
            "compression_refusal": compression_refusal,
            "constant_qp": compression["qp"] if constant_qp else None,
            "pixel_source_code_map_version": code_map_version,
            "pixel_source_code_map_refusal": code_map_refusal,
            "row_count": row_count,
            "fallback_row_count": fallback_rows,
            # Recorded by the writer from the recorder summary's
            # encoded_color_range; reported only, not part of the rule.
            "declared_container_color_range": _jsonable(
                _get(encoder_contract, "container_color_range")
            ),
            "contract_name": ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME if named else None,
        }
    )
    return report, row_codes


def _describe_unnamed(report: Mapping[str, Any]) -> str:
    detail = [f"verdict {report['verdict']}"]
    if report.get("missing"):
        detail.append("missing " + ", ".join(report["missing"]))
    if report.get("conflicting"):
        detail.append("conflicting " + ", ".join(report["conflicting"]))
    if report.get("fallback_row_count"):
        detail.append(f"{report['fallback_row_count']} full-frame fallback row(s)")
    return "; ".join(detail)


def sampled_acquisition_crop_row_pixel_contract(run: Any) -> dict[str, Any] | None:
    """What an acquisition-hybrid training crop run's evidence names, by run and by row.

    The one implementation of the pixel-contract rule for this provider;
    :func:`sampled_acquisition_crop_roi_pixel_contract` returns its
    ``run_contract``.  Runs of any other provider return ``None``.  Otherwise:

    - ``run_contract``: the canonical acquisition crop-video contract
      (``orange_mono_pynvvc_luma_uint8_v1``) when
      :func:`acquisition_crop_pixel_contract_evidence` returns the ``named``
      verdict (an admitted compression, every piece of evidence present, and
      no full-frame fallback row), else ``None``.
    - ``row_contract``: that same contract when every condition holds except
      the every-row one, that is, when the evidence report lists no reason
      other than ``fallback_row`` (maintainer decision 2026-12-24: rows from
      the crop video carry the shared name, fallback rows stay unnamed), else
      ``None``.  It can be the contract only of rows ``crop_video_rows`` marks.
    - ``crop_video_rows``: one bool per stored row, in ``roi_images`` row
      order, true where ``pixel_source_codes`` is the crop-video code; ``None``
      when ``row_contract`` is ``None``.  The code alone does not name a row
      of a run with fallback rows: :func:`sampled_acquisition_crop_named_rows`
      also requires the row's own fallback reason and crop-video lineage.
    - ``other_row_sources``: the count of rows of every other code, keyed by
      the label the run's own code map gives that code
      (``sampled_images_full_fallback``); empty when ``row_contract`` is
      ``None`` or every row is crop video.
    - ``unnamed_reasons``: the evidence report's ``unnamed_reasons``.

    A declared ``roi_pixel_contract`` or ``roi_pixel_contract_name`` speaks for
    the whole run: it must equal ``run_contract``, and a declaration the
    evidence does not support for every row (a run with a fallback row
    included) is refused with the reason.
    """

    report, row_codes = _acquisition_crop_evidence_and_row_codes(run)
    if report["verdict"] == EVIDENCE_VERDICT_NOT_THIS_PROVIDER:
        return None
    attrs = run.attrs
    other_reasons = [
        reason for reason in report["unnamed_reasons"] if reason != EVIDENCE_VERDICT_FALLBACK_ROW
    ]
    row_contract = (
        orange_mono_pynvvc_luma_pixel_contract(
            source_pixels=SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
        )
        if not other_reasons
        else None
    )
    expected = row_contract if report["verdict"] == EVIDENCE_VERDICT_NAMED else None
    raw_contract = attrs.get("roi_pixel_contract")
    raw_name = attrs.get("roi_pixel_contract_name")
    if expected is None:
        if raw_contract is not None or raw_name is not None:
            raise CropRunDeclaredStateRefusal(
                "Acquisition-hybrid training crop run declares a pixel contract "
                f"its evidence does not establish ({_describe_unnamed(report)})."
            )
    else:
        if raw_contract is not None and normalize_pixel_contract(raw_contract) != expected:
            raise CropRunDeclaredStateRefusal(
                "Acquisition-hybrid training crop run declares roi_pixel_contract "
                "that differs from the crop-video PyNvVC luma contract its "
                "evidence establishes."
            )
        if raw_name is not None and raw_name != expected["name"]:
            raise CropRunDeclaredStateRefusal(
                "Acquisition-hybrid training crop run declares roi_pixel_contract_name "
                f"{raw_name!r}, which differs from the crop-video PyNvVC luma "
                "contract its evidence establishes."
            )
    crop_video_rows: np.ndarray | None = None
    other_row_sources: dict[str, int] = {}
    if row_contract is not None:
        if row_codes is None:  # pragma: no cover
            raise AssertionError("Complete acquisition crop evidence must include the row codes.")
        _, code_map = declared_pixel_source_code_map(attrs)
        crop_video_rows = row_codes == ACQUISITION_HYBRID_CROP_VIDEO_PIXEL_SOURCE_CODE
        for code in np.unique(row_codes[~crop_video_rows]).tolist():
            other_row_sources[code_map[str(int(code))]] = int(np.count_nonzero(row_codes == code))
    return {
        "run_contract": expected,
        "row_contract": row_contract,
        "crop_video_rows": crop_video_rows,
        "other_row_sources": other_row_sources,
        "unnamed_reasons": list(report["unnamed_reasons"]),
    }


def sampled_acquisition_crop_named_rows(
    run: Any,
    crop_video_rows: np.ndarray,
) -> dict[str, Any]:
    """Which crop-video rows of a run with fallback rows their own evidence supports.

    ``crop_video_rows`` is :func:`sampled_acquisition_crop_row_pixel_contract`'s
    mask of the rows whose ``pixel_source_codes`` entry is the crop-video code.
    A row is named on more than its code: it must also record what the
    publication validator
    (:func:`validate_sampled_acquisition_crop_hybrid_materialization`) requires
    of a crop-video row, through the same check (``_crop_video_row_evidence``):
    ``fallback_reason_codes`` 0, and ``source_crop_meta_row_indices``,
    ``source_crop_video_frame_indices`` and ``source_crop_local_frame_ids`` all
    nonnegative.  Returns:

    - ``named_rows``: one bool per stored row, true for a crop-video row that
      meets both conditions; ``None`` when ``refusal`` is set;
    - ``conflict_row_count``: crop-video rows that fail either condition.  They
      are unnamed (``row_evidence_conflict``), never named and never raised on;
    - ``refusal``: ``None``, or why no row can be judged:
      ``row_evidence_missing:<arrays>`` when any of the four arrays is absent,
      else ``row_evidence_malformed:<arrays>`` when any is not its exact dtype
      with one entry per stored row.

    A published run always passes: the validator refuses a run in any of these
    states.  Only the four arrays are read.
    """

    row_count = int(crop_video_rows.shape[0])
    missing = [name for name, _ in ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS if name not in run]
    if missing:
        return {
            "named_rows": None,
            "conflict_row_count": 0,
            "refusal": f"{ROW_EVIDENCE_MISSING}:{','.join(missing)}",
        }
    malformed = [
        name
        for name, dtype in ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS
        if getattr(run[name], "dtype", None) is None
        or np.dtype(run[name].dtype) != dtype
        or tuple(int(value) for value in run[name].shape) != (row_count,)
    ]
    if malformed:
        return {
            "named_rows": None,
            "conflict_row_count": 0,
            "refusal": f"{ROW_EVIDENCE_MALFORMED}:{','.join(malformed)}",
        }
    no_fallback_reason, crop_video_lineage = _crop_video_row_evidence(
        *(np.asarray(run[name][:], dtype=dtype) for name, dtype in ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS)
    )
    named_rows = crop_video_rows & no_fallback_reason & crop_video_lineage
    return {
        "named_rows": named_rows,
        "conflict_row_count": int(np.count_nonzero(crop_video_rows & ~named_rows)),
        "refusal": None,
    }


def sampled_acquisition_crop_roi_pixel_contract(run: Any) -> dict[str, Any] | None:
    """Return the pixel contract of an acquisition-hybrid training crop run.

    A run of this provider is named the canonical acquisition crop-video
    contract (``orange_mono_pynvvc_luma_uint8_v1``) only when
    :func:`acquisition_crop_pixel_contract_evidence` returns the ``named``
    verdict: an admitted compression (lossless or
    ``palette.orange_crop_cqp_gop1.v1``, maintainer decision 2026-12-23), every
    piece of evidence present, and no full-frame fallback row.  The name
    describes the pixel representation; the compression is separate provenance,
    read with ``orange_crop_compression.crop_run_source_compression`` (new
    consumers use ``crop_consumer.crop_run_pixel_source``, which returns both).
    Otherwise the run is unnamed (``None``); the evidence report says why.  A
    declared ``roi_pixel_contract`` or ``roi_pixel_contract_name`` must equal
    what the evidence establishes, and a declaration the evidence does not
    support is refused with the reason.  Runs of any other provider return
    ``None``.

    A run with fallback rows is unnamed as a run; its crop-video rows are named
    by row (:func:`sampled_acquisition_crop_row_pixel_contract`, the one
    implementation this function also returns from).
    """

    by_row = sampled_acquisition_crop_row_pixel_contract(run)
    return None if by_row is None else by_row["run_contract"]


def build_training_crop_materialization_binding(
    run: zarr.Group,
) -> dict[str, Any]:
    """Build the exact persisted binding after all pixels have been written."""

    provider = str(run.attrs.get("training_materialization_provider") or "")
    if provider not in TRAINING_CROP_MATERIALIZATION_PROVIDERS:
        raise TrainingCropMaterializationError(
            f"Unsupported training materialization provider: {provider!r}."
        )
    if run.attrs.get("training_materialization_schema") != (
        TRAINING_CROP_MATERIALIZATION_SCHEMA_ID
    ):
        raise TrainingCropMaterializationError(
            "Training crop materialization schema identity is missing or wrong."
        )
    if provider == SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER:
        required_identity_arrays = _BASE_IDENTITY_ARRAYS
    elif provider == SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER:
        required_identity_arrays = (
            *_BASE_IDENTITY_ARRAYS,
            *_ACQUISITION_HYBRID_IDENTITY_ARRAYS,
        )
    else:
        required_identity_arrays = (
            *_BASE_IDENTITY_ARRAYS,
            *_SOURCE_CROP_IDENTITY_ARRAYS,
        )
    missing = [
        name for name in (*required_identity_arrays, "roi_images") if name not in run
    ]
    if missing:
        raise TrainingCropMaterializationError(
            f"Training crop materialization is missing required arrays: {missing}."
        )

    roi_images = run["roi_images"]
    if np.dtype(roi_images.dtype) != np.dtype(np.uint8) or len(roi_images.shape) != 3:
        raise TrainingCropMaterializationError(
            "roi_images must be a rank-3 uint8 array."
        )
    if provider == SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER:
        validate_sampled_training_images_full_materialization(run)
    elif provider == SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER:
        validate_sampled_acquisition_crop_hybrid_materialization(run)
    row_count = int(roi_images.shape[0])
    declarations: dict[str, dict[str, Any]] = {}
    identity_sha256: dict[str, str] = {}
    for name in (
        *_BASE_IDENTITY_ARRAYS,
        *_SOURCE_CROP_IDENTITY_ARRAYS,
        *_OPTIONAL_CLIPPED_IDENTITY_ARRAYS,
        *_ACQUISITION_HYBRID_IDENTITY_ARRAYS,
    ):
        if name not in run:
            continue
        array = run[name]
        if int(array.shape[0]) != row_count and name != "frame_row_offsets":
            raise TrainingCropMaterializationError(
                f"{name} first-axis length differs from roi_images."
            )
        declarations[name] = _array_declaration(array)
        identity_sha256[name] = _identity_digest(array)
    declarations["roi_images"] = _array_declaration(roi_images)

    source_binding = run.attrs.get("source_crop_manifest_binding")
    if not isinstance(source_binding, Mapping):
        raise TrainingCropMaterializationError(
            "Training crop materialization lacks source_crop_manifest_binding."
        )
    provider_evidence: dict[str, Any]
    if provider == "crop_image_source_v1":
        source_provider = run.attrs.get("source_pixel_provider")
        checksum = run.attrs.get("source_pixel_copy_sha256")
        if (not isinstance(source_provider, Mapping) or not source_provider.get("pixel_contract")
                or not isinstance(checksum, str) or len(checksum) != 64
                or run.attrs.get("pixel_verification") != "all_rows_byte_equal_to_declared_provider_v1"):
            raise TrainingCropMaterializationError("CropImageSource copy lacks pixel verification evidence.")
        provider_evidence = {
            "source_pixel_provider": dict(source_provider),
            "source_pixel_copy_sha256": checksum,
            "pixel_verification": run.attrs["pixel_verification"],
        }
    elif provider == "verified_flat_roi_cache":
        provider_evidence = {
            "manifest_path": run.attrs.get("source_roi_cache_manifest"),
            "manifest_sha256": run.attrs.get("source_roi_cache_manifest_sha256"),
            "payload_sha256": run.attrs.get("source_roi_cache_payload_sha256"),
            "verified": run.attrs.get("source_roi_cache_verified"),
            "runtime_dependency": run.attrs.get("source_roi_cache_independence"),
        }
    elif provider == SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER:
        provider_evidence = {
            "source_images_path": run.attrs.get("source_images_path"),
            "source_images_dtype": run.attrs.get("source_images_dtype"),
            "source_images_shape": run.attrs.get("source_images_shape"),
            "source_refined_detect_run": run.attrs.get("source_refined_detect_run"),
            "source_frame_decision_path": run.attrs.get("source_frame_decision_path"),
            "source_frame_decision_digest": run.attrs.get(
                "source_frame_decision_digest"
            ),
            "padding_mode": run.attrs.get("padding_mode"),
            "pixel_verification": run.attrs.get("pixel_verification"),
        }
    elif provider == SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER:
        provider_evidence = {
            "source_images_path": run.attrs.get("source_images_path"),
            "source_images_shape": run.attrs.get("source_images_shape"),
            "source_refined_detect_run": run.attrs.get("source_refined_detect_run"),
            "source_frame_decision_path": run.attrs.get("source_frame_decision_path"),
            "source_frame_decision_digest": run.attrs.get(
                "source_frame_decision_digest"
            ),
            "acquisition_crop_video_path": run.attrs.get("acquisition_crop_video_path"),
            "acquisition_crop_video_stat": run.attrs.get("acquisition_crop_video_stat"),
            "acquisition_crop_meta_path": run.attrs.get("acquisition_crop_meta_path"),
            "acquisition_crop_meta_sha256": run.attrs.get(
                "acquisition_crop_meta_sha256"
            ),
            "acquisition_crop_summary_path": run.attrs.get(
                "acquisition_crop_summary_path"
            ),
            "acquisition_crop_summary_sha256": run.attrs.get(
                "acquisition_crop_summary_sha256"
            ),
            "acquisition_encoder_contract": run.attrs.get(
                "acquisition_encoder_contract"
            ),
            "pixel_source_code_map": run.attrs.get("pixel_source_code_map"),
            "fallback_reason_code_map": run.attrs.get("fallback_reason_code_map"),
            "fallback_policy": run.attrs.get("fallback_policy"),
            "decode_backend": run.attrs.get("decode_backend"),
            "pixel_verification": run.attrs.get("pixel_verification"),
        }
    else:
        provider_evidence = {
            "source_video_path": run.attrs.get("source_video_path"),
            "decode_backend": run.attrs.get("decode_backend"),
            "pixel_contract_name": run.attrs.get("roi_pixel_contract_name"),
        }

    payload = {
        "schema_id": TRAINING_CROP_MATERIALIZATION_BINDING_SCHEMA_ID,
        "schema_version": TRAINING_CROP_MATERIALIZATION_BINDING_SCHEMA_VERSION,
        "provider": provider,
        "stage_selector_eligible": False,
        "source": {
            "archive_path": str(run.attrs.get("source_crop_archive_path") or ""),
            "crop_run": str(run.attrs.get("source_crop_run") or ""),
            "crop_path": str(run.attrs.get("source_crop_path") or ""),
            "crop_manifest": dict(source_binding),
        },
        "dimensions": {
            "row_count": row_count,
            "roi_shape": [int(roi_images.shape[1]), int(roi_images.shape[2])],
            "source_height": int(run.attrs.get("height") or 0),
            "source_width": int(run.attrs.get("width") or 0),
        },
        "array_declarations": declarations,
        "identity_array_sha256": identity_sha256,
        "provider_evidence": provider_evidence,
        "pixel_payload_validation": (
            "physical_publication_checksum_plus_provider_evidence_v1"
        ),
    }
    return {
        "payload": payload,
        "payload_digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
        "payload_digest": canonical_json_sha256(payload),
    }


def _parse_binding(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "payload",
        "payload_digest_algorithm",
        "payload_digest",
    }:
        raise TrainingCropMaterializationError(
            "Training crop binding envelope has an unexpected field set."
        )
    payload = value.get("payload")
    if not isinstance(payload, Mapping):
        raise TrainingCropMaterializationError(
            "Training crop binding payload must be an object."
        )
    if value.get("payload_digest_algorithm") != CANONICAL_JSON_DIGEST_ALGORITHM:
        raise TrainingCropMaterializationError(
            "Training crop binding digest algorithm mismatch."
        )
    if value.get("payload_digest") != canonical_json_sha256(payload):
        raise TrainingCropMaterializationError(
            "Training crop binding payload digest mismatch."
        )
    return value


def bind_training_crop_materialization(
    archive_path: str | Path,
    *,
    run_id: str,
    require_consolidated: bool = True,
) -> BoundTrainingCropMaterialization:
    """Open one candidate input for keypoint or subject-mask inference."""

    path = Path(archive_path).expanduser().resolve()
    root = open_zarr_group_direct(path, mode="r")
    if str(root.attrs.get("zarr_purpose") or "").strip().lower() != "training":
        raise TrainingCropMaterializationError(
            "Training crop materialization requires a training-purpose Zarr."
        )
    parent = root.get("crop_runs")
    if parent is None or str(run_id) not in parent:
        raise TrainingCropMaterializationError(
            f"Training crop run not found: {run_id!r}."
        )
    run = parent[str(run_id)]
    if run.attrs.get("status") != "completed":
        raise TrainingCropMaterializationError(
            "Training crop materialization is not completed."
        )
    if run.attrs.get("stage_selector_eligible") is not False:
        raise TrainingCropMaterializationError(
            "Training crop materialization must remain selector-ineligible."
        )
    persisted = _parse_binding(
        run.attrs.get(TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE)
    )
    recomputed = build_training_crop_materialization_binding(run)
    if dict(persisted) != recomputed:
        raise TrainingCropMaterializationError(
            "Training crop materialization binding differs from decoded arrays or attrs."
        )
    if require_consolidated:
        try:
            consolidated_root = zarr.open_group(
                str(path), mode="r", zarr_format=3, use_consolidated=True
            )
            consolidated_run = consolidated_root[f"crop_runs/{run_id}"]
        except Exception as exc:
            raise TrainingCropMaterializationError(
                f"Published training crop lacks readable consolidated metadata: {exc}"
            ) from exc
        if (
            consolidated_run.attrs.get(TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE)
            != persisted
        ):
            raise TrainingCropMaterializationError(
                "Direct and consolidated training crop bindings differ."
            )
        for name, expected in persisted["payload"]["array_declarations"].items():
            observed = _array_declaration(consolidated_run[name])
            if observed != expected:
                raise TrainingCropMaterializationError(
                    f"Direct and consolidated declaration differ for {name}."
                )
    payload = persisted["payload"]
    if payload.get("stage_selector_eligible") is not False:
        raise TrainingCropMaterializationError(
            "Training crop binding is not selector-ineligible."
        )
    keys = np.asarray(run["instance_key"][:], dtype=np.uint64).reshape(-1)
    if int(np.unique(keys).shape[0]) != int(keys.shape[0]):
        raise TrainingCropMaterializationError(
            "Training crop instance_key values are not unique."
        )
    return BoundTrainingCropMaterialization(
        archive_path=path,
        run_id=str(run_id),
        run_path=f"crop_runs/{run_id}",
        run_group=run,
        roi_images=run["roi_images"],
        instance_key=run["instance_key"],
        source_frame_indices=run["source_frame_indices"],
        binding=persisted,
    )


__all__ = [
    "ACQUISITION_HYBRID_FALLBACK_PIXEL_SOURCE_CODE",
    "ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAPS",
    "ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V1",
    "ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V2",
    "ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION",
    "ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_VERSION_ATTR",
    "PixelSourceCodeMapError",
    "declared_pixel_source_code_map",
    "ACQUISITION_CROP_PIXEL_CONTRACT_EVIDENCE_SCHEMA_ID",
    "ACQUISITION_CROP_PIXEL_CONTRACT_EVIDENCE_SCHEMA_VERSION",
    "ACQUISITION_HYBRID_CROP_VIDEO_PIXEL_SOURCE_CODE",
    "EVIDENCE_STATUS_CONFLICTING",
    "EVIDENCE_STATUS_MISSING",
    "EVIDENCE_STATUS_PRESENT",
    "EVIDENCE_VERDICT_EVIDENCE_CONFLICTING",
    "EVIDENCE_VERDICT_EVIDENCE_MISSING",
    "EVIDENCE_VERDICT_FALLBACK_ROW",
    "EVIDENCE_VERDICT_COMPRESSION_NOT_ADMITTED",
    "EVIDENCE_VERDICT_NAMED",
    "EVIDENCE_VERDICT_NOT_THIS_PROVIDER",
    "SOURCE_COMPRESSION_CONSTANT_QP",
    "SOURCE_COMPRESSION_LOSSLESS",
    "SOURCE_COMPRESSION_UNKNOWN",
    "ACQUISITION_HYBRID_FALLBACK_REASON_CODE_MAP",
    "ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP",
    "SAMPLED_ACQUISITION_CROP_HYBRID_CQP_SOURCE_PIXELS",
    "SAMPLED_ACQUISITION_CROP_HYBRID_LOSSLESS_SOURCE_PIXELS",
    "SAMPLED_ACQUISITION_CROP_HYBRID_PYNVVC_LUMA_DECODE_BACKENDS",
    "acquisition_crop_pixel_contract_evidence",
    "sampled_acquisition_crop_named_rows",
    "sampled_acquisition_crop_roi_pixel_contract",
    "sampled_acquisition_crop_row_pixel_contract",
    "ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS",
    "ROW_EVIDENCE_CONFLICT",
    "ROW_EVIDENCE_MALFORMED",
    "ROW_EVIDENCE_MISSING",
    "TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE",
    "TRAINING_CROP_MATERIALIZATION_BINDING_SCHEMA_ID",
    "TRAINING_CROP_MATERIALIZATION_BINDING_SCHEMA_VERSION",
    "TRAINING_CROP_MATERIALIZATION_PROVIDERS",
    "TRAINING_CROP_MATERIALIZATION_SCHEMA_ID",
    "SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER",
    "SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER",
    "SAMPLED_TRAINING_CROP_GEOMETRY_SCHEMA_ID",
    "SAMPLED_TRAINING_CROP_GEOMETRY_SCHEMA_VERSION",
    "BoundTrainingCropMaterialization",
    "TrainingCropMaterializationError",
    "bind_training_crop_materialization",
    "build_training_crop_materialization_binding",
    "validate_sampled_training_images_full_materialization",
    "validate_sampled_acquisition_crop_hybrid_materialization",
]
