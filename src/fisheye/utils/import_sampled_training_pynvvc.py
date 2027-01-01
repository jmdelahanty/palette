#!/usr/bin/env python3
"""Low-level scratch construction for sampled PyNvVideoCodec training pixels.

Use ``fisheye.utils.publish_sampled_training_base`` for publication.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import zarr

from fisheye.diagnostics.video.container import video_track_sync_samples
from fisheye.shared.acquisition_frame_clock import import_acquisition_frame_clock
from fisheye.shared.recording_preflight import preflight_gate_reason, read_manifest_payload
from fisheye.shared.recording_manifest_context import validate_recording_manifest_context
from fisheye.shared.pynvvc_exact_seek import (
    EXACT_SEEK_DECODER_FUNCTION,
    EXACT_SEEK_DECODER_VERSION,
    EXACT_SEEK_DEFAULT_MAX_PACKETS_PER_SEEK,
    EXACT_SEEK_FRAME_INDEX_CHECK,
    EXACT_SEEK_FRAME_PROOF,
    EXACT_SEEK_NATIVE_DECODER_LATENCY_PACKETS,
    EXACT_SEEK_RETURNED_FRAME_PTS_CHECK,
    ExactSeekError,
    ExactSeekFrameExpectation,
    PynvvcExactSeekSource,
    check_exact_seek_proof,
    plan_container_verified_exact_seek,
)
from fisheye.shared.pynvvc_luma_rgb import PynvvcLumaRgbReader
from fisheye.shared.import_profile_contract import (
    IMPORT_PROFILE_SCHEMA_ID,
    PROFILE_SAMPLED_TRAINING_PYNVVC_LUMA,
)
from fisheye.shared.import_source_fingerprint import (
    optional_source_stat_fingerprint_attrs,
)
from fisheye.shared.import_video_metadata import probe_video_colorimetry_attrs
from fisheye.shared.roi_pixel_contract import (
    APPLIED_RANGE_SEMANTICS_ORANGE_MONO_FULL_RANGE,
    CENTER_ROUNDING_NP_ROUND,
    DECODE_BACKEND_PYNVVC_LUMA,
    ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
    SOURCE_PIXELS_RAW_CAMERA_VIDEO,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.sampled_training_frame_list import (
    FRAME_SELECTION_EXPLICIT_FRAME_LIST,
    FRAME_SELECTION_FIXED_STEP,
    validate_sampled_training_frame_list,
)
from fisheye.shared.zarr.training_image_storage import (
    SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
    TRAINING_IMAGE_RECIPES,
    apply_training_image_transform,
    compute_letterbox_dimensions,
    require_proven_training_image_recipe,
    sampled_training_downsample_transform,
    sampled_training_image_chunk_shape,
    training_image_transform_v2,
)


PYNVVC_LUMA_DECODE_BACKEND = "pynvvc_luma"
RAW_VIDEO_PIXEL_CONTRACT_SCHEMA = "palette_raw_video_pixel_contract_v1"

# How the selected frames are reached. Both modes use the same decoder and
# store the same NV12 Y plane; ``decode_backend`` does not change with the mode.
# ``sequential`` decodes from frame 0 through the last selected frame and adds
# no attribute. ``exact_seek`` decodes each selected frame from its preceding
# keyframe and records how on ``raw_video``.
DECODE_MODE_SEQUENTIAL = "sequential"
DECODE_MODE_EXACT_SEEK = "exact_seek"
DECODE_MODES = (DECODE_MODE_SEQUENTIAL, DECODE_MODE_EXACT_SEEK)
EXACT_SEEK_DECODE_RECORD_SCHEMA_ID = "palette.sampled_training_exact_seek_decode"
EXACT_SEEK_DECODE_RECORD_SCHEMA_VERSION = 1
# The returned-picture checks a published exact-seek base may name.
EXACT_SEEK_RETURNED_FRAME_PTS_CHECKS = (EXACT_SEEK_RETURNED_FRAME_PTS_CHECK,)


class ExactSeekDecodeRefused(ValueError):
    """This video cannot be read by exact seek; sequential mode can read it."""


def _refuse_exact_seek(video_path: Path, reason: object) -> ExactSeekDecodeRefused:
    return ExactSeekDecodeRefused(
        f"{video_path.name}: exact_seek decode refused: {reason}. "
        f"Use --decode-mode {DECODE_MODE_SEQUENTIAL} for this video ({video_path})."
    )


def _plan_exact_seek(
    video_path: Path, frame_indices: Sequence[int], *, max_packets_per_seek: int
) -> tuple[list[ExactSeekFrameExpectation], dict[str, Any]]:
    """Check from the MP4 index that seeking reaches the frames sequential order names.

    Reads only the container index, so a video that cannot be read this way is
    refused before a decoder opens or any store path exists. That includes a
    selected frame too far from its keyframe: the distance is held to the
    packet limit less the packets reserved for the decoder's documented
    latency (``EXACT_SEEK_NATIVE_DECODER_LATENCY_PACKETS``), so only a decoder
    that holds frames longer than documented can still meet the limit during
    the decode. A track with no sync-sample table is planned as every frame a
    keyframe (the MP4 rule); whether such a stream really is all intra-coded
    is not checked here.
    """

    try:
        # Refuses composition offsets (B-frames / reordered presentation
        # times), a non-identity edit list, and anything that is not one
        # plain MP4 video track.
        index = video_track_sync_samples(video_path)
        expectations = plan_container_verified_exact_seek(
            frame_indices=frame_indices,
            sync_sample_indices=index.sync_sample_indices,
            sample_count=index.sample_count,
            uniform_sample_delta=index.uniform_sample_delta,
            max_packets_per_seek=int(max_packets_per_seek),
            reserved_latency_packets=EXACT_SEEK_NATIVE_DECODER_LATENCY_PACKETS,
            # An identity edit shorter than the track trims its tail.
            presentation_end_pts=index.edit_end_pts,
        )
    except (ValueError, ExactSeekError) as exc:
        raise _refuse_exact_seek(video_path, exc) from exc
    keyframes = index.sync_sample_indices
    intervals = [later - earlier for earlier, later in zip(keyframes, keyframes[1:])]
    intervals.append(int(index.sample_count) - int(keyframes[-1]))
    return expectations, {
        "timescale": int(index.timescale),
        "sample_delta": int(index.uniform_sample_delta or 0),
        "sample_count": int(index.sample_count),
        "sync_sample_count": len(keyframes),
        "max_sync_sample_interval": int(max(intervals)),
    }


@dataclass(frozen=True)
class SampledTrainingImportResult:
    zarr_path: Path
    source_video_path: Path
    imported_frame_count: int
    source_frame_count: int
    # None when the frames came from an explicit list.
    frame_step: int | None
    skip_tail_frames: int
    original_resolution: tuple[int, int]
    downsampled_resolution: tuple[int, int] | None
    decode_backend: str
    duration_s: float
    frame_selection: str = FRAME_SELECTION_FIXED_STEP
    decode_mode: str = DECODE_MODE_SEQUENTIAL


def _compute_frame_indices(
    total_frames: int, frame_step: int, *, skip_tail_frames: int
) -> list[int]:
    if total_frames <= 0:
        raise ValueError(f"source_frame_count must be positive, got {total_frames}")
    if frame_step < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step}")
    if skip_tail_frames < 0:
        raise ValueError(f"skip_tail_frames must be >= 0, got {skip_tail_frames}")
    effective_total = int(total_frames) - int(skip_tail_frames)
    if effective_total <= 0:
        raise ValueError(
            f"source_frame_count ({total_frames}) must be greater than skip_tail_frames ({skip_tail_frames})"
        )
    return list(range(0, effective_total, int(frame_step)))


def _load_import_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    return payload if isinstance(payload, dict) else {}


def _downsample_config(
    config: dict[str, Any],
) -> tuple[bool, tuple[int, int], str, bool]:
    import_cfg = config.get("import") if isinstance(config.get("import"), dict) else {}
    down_cfg = (
        import_cfg.get("downsampled")
        if isinstance(import_cfg.get("downsampled"), dict)
        else {}
    )
    resolutions = str(import_cfg.get("resolutions", "both"))
    create_downsampled = resolutions in {"both", "downsampled"}
    raw_size = down_cfg.get("size", [640, 640])
    if not isinstance(raw_size, (list, tuple)) or len(raw_size) != 2:
        raw_size = [640, 640]
    target_hw = (int(raw_size[0]), int(raw_size[1]))
    method = str(down_cfg.get("method", "area"))
    preserve_aspect = bool(down_cfg.get("preserve_aspect", False))
    return create_downsampled, target_hw, method, preserve_aspect


def _downsample_recipe(config: dict[str, Any]) -> str | None:
    """Return the registered recipe ``import.downsampled.recipe`` names, if any.

    A recipe fixes the interpolation and the letterbox, so a config that also
    sets a different ``method`` or turns ``preserve_aspect`` off contradicts
    itself and is refused before any decode.
    """

    import_cfg = config.get("import") if isinstance(config.get("import"), dict) else {}
    down_cfg = (
        import_cfg.get("downsampled")
        if isinstance(import_cfg.get("downsampled"), dict)
        else {}
    )
    raw_recipe = down_cfg.get("recipe")
    if raw_recipe is None:
        return None
    recipe_id = str(raw_recipe).strip()
    recipe = TRAINING_IMAGE_RECIPES.get(recipe_id)
    if recipe is None:
        raise ValueError(
            f"import.downsampled.recipe names unknown training image recipe "
            f"{recipe_id!r}; registered: {', '.join(sorted(TRAINING_IMAGE_RECIPES))}."
        )
    if "method" in down_cfg and str(down_cfg["method"]) != recipe.interpolation:
        raise ValueError(
            f"import.downsampled.method={down_cfg['method']!r} contradicts recipe "
            f"{recipe_id!r}, which uses {recipe.interpolation!r}. Remove method."
        )
    if "preserve_aspect" in down_cfg and not bool(down_cfg["preserve_aspect"]):
        raise ValueError(
            f"import.downsampled.preserve_aspect=false contradicts recipe "
            f"{recipe_id!r}, which is a letterbox. Remove preserve_aspect."
        )
    return recipe_id


def _downsample_transform(
    *,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
    method: str,
    preserve_aspect: bool,
    recipe_id: str | None,
) -> dict[str, Any]:
    """The persisted source-to-``images_ds`` transform: v2 for a recipe, else v1."""

    if recipe_id is not None:
        return training_image_transform_v2(
            source_hw=source_hw, target_hw=target_hw, recipe_id=recipe_id
        )
    return sampled_training_downsample_transform(
        source_hw=source_hw,
        target_hw=target_hw,
        method=method,
        preserve_aspect=preserve_aspect,
    )


def _write_batch_size(config: dict[str, Any]) -> int:
    import_cfg = config.get("import") if isinstance(config.get("import"), dict) else {}
    return max(1, int(import_cfg.get("batch_size", 1)))


def _validate_legacy_chunk_assertions(config: dict[str, Any]) -> None:
    """Fail before decode when an old config contradicts the fixed contract."""

    import_cfg = config.get("import") if isinstance(config.get("import"), dict) else {}
    down_cfg = (
        import_cfg.get("downsampled")
        if isinstance(import_cfg.get("downsampled"), dict)
        else {}
    )
    declared = {
        "import.chunk_size": import_cfg.get("chunk_size"),
        "import.downsampled.chunk_size": down_cfg.get("chunk_size"),
    }
    invalid = {
        name: int(value)
        for name, value in declared.items()
        if value is not None and int(value) != 1
    }
    if invalid:
        detail = ", ".join(f"{name}={value}" for name, value in invalid.items())
        raise ValueError(
            "Sampled training image chunks are fixed to complete single frames "
            f"(1, H, W); conflicting legacy settings: {detail}. Remove those "
            "settings or set them to 1, and use import.batch_size to control "
            "decode/write batching."
        )


def _resize_luma(
    luma_hw: torch.Tensor,
    *,
    target_hw: tuple[int, int],
    method: str,
    preserve_aspect: bool,
) -> torch.Tensor:
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    mode = str(method)
    align_corners = False if mode in {"bilinear", "bicubic"} else None
    batch = luma_hw.unsqueeze(0).unsqueeze(0).to(dtype=torch.float32)
    if preserve_aspect:
        source_h, source_w = int(luma_hw.shape[-2]), int(luma_hw.shape[-1])
        resized_h, resized_w, pad_top, pad_bottom, pad_left, pad_right = (
            compute_letterbox_dimensions(
                source_h,
                source_w,
                target_h,
                target_w,
            )
        )
        resized = F.interpolate(
            batch, size=(resized_h, resized_w), mode=mode, align_corners=align_corners
        )
        if any((pad_top, pad_bottom, pad_left, pad_right)):
            resized = F.pad(
                resized,
                (pad_left, pad_right, pad_top, pad_bottom),
                mode="constant",
                value=0,
            )
    else:
        resized = F.interpolate(
            batch, size=(target_h, target_w), mode=mode, align_corners=align_corners
        )
    return (
        resized.squeeze(0).squeeze(0).clamp(0, 255).to(dtype=torch.uint8).contiguous()
    )


def _raw_video_pixel_contract() -> dict[str, Any]:
    roi_contract = orange_mono_pynvvc_luma_pixel_contract()
    return {
        "schema": RAW_VIDEO_PIXEL_CONTRACT_SCHEMA,
        "name": ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
        "image_representation": "uint8_luma_frame_v1",
        "shape": "[frame, height, width]",
        "dtype": "uint8",
        "order": "C",
        "source_frame_representation": roi_contract.get("source_frame_representation"),
        "color_conversion": roi_contract.get("color_conversion"),
        "production_status": "canonical_orange_acquisition_training_path",
        "source_pixels": SOURCE_PIXELS_RAW_CAMERA_VIDEO,
        "decode_backend": DECODE_BACKEND_PYNVVC_LUMA,
        "applied_range_semantics": APPLIED_RANGE_SEMANTICS_ORANGE_MONO_FULL_RANGE,
        "container_color_range_handling": roi_contract.get(
            "container_color_range_handling"
        ),
    }


def _json_attr(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _manifest_recording_attrs(recording_dir: Path | None) -> dict[str, Any]:
    if recording_dir is None:
        return {}
    reason = preflight_gate_reason(recording_dir)
    if reason is not None:
        raise ValueError(reason)
    manifest = read_manifest_payload(recording_dir)
    if manifest is None:
        return {}
    validate_recording_manifest_context(manifest)

    keys = (
        "recording_id",
        "session_uuid",
        "session_id",
        "recording_name",
        "recording_type",
        "recording_subtype",
        "behavior_mode",
        "artifact_schema_id",
        "session_start_iso8601_utc",
        "rig_id",
        "arena_id",
        "camera_id",
        "canvas_name",
        "protocol_name",
        "protocol_name_from_definition",
        "dish_design",
    )
    attrs: dict[str, Any] = {}
    for key in keys:
        value = manifest.get(key)
        if value is None:
            continue
        text = str(value).strip() if not isinstance(value, (dict, list)) else ""
        if text:
            attrs[key] = value
    attrs["recording_manifest_path"] = str(
        (recording_dir / "recording_manifest.json").resolve()
    )
    return attrs


def _observed_container_color_range(
    source_video_colorimetry_attrs: dict[str, Any] | None,
) -> str:
    if not source_video_colorimetry_attrs:
        return "unknown"
    value = source_video_colorimetry_attrs.get("video_color_range")
    if value in (None, ""):
        return "unknown"
    text = str(value).strip().lower()
    return text or "unknown"


def _safe_replace_temp(temp_path: Path, output_path: Path, *, overwrite: bool) -> None:
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output Zarr already exists: {output_path}")
        shutil.rmtree(output_path)
    temp_path.rename(output_path)


def _write_attrs(
    root: Any,
    raw: Any,
    *,
    source_video_path: Path,
    source_frame_count: int,
    frame_indices: list[int],
    frame_step: int | None,
    skip_tail_frames: int,
    original_hw: tuple[int, int],
    downsampled_hw: tuple[int, int] | None,
    downsample_method: str,
    downsample_preserve_aspect: bool,
    downsample_recipe_id: str | None,
    camera_id: str | None,
    recording_dir: Path | None,
    h5_path: Path | None,
    source_video_colorimetry_attrs: dict[str, Any] | None,
    gpu_id: int,
    created_at_utc: str,
    duration_s: float | None = None,
) -> None:
    raw_contract = _raw_video_pixel_contract()
    roi_contract = orange_mono_pynvvc_luma_pixel_contract()
    observed_container_color_range = _observed_container_color_range(
        source_video_colorimetry_attrs
    )
    # A fixed-step base records its step, exactly as before. A base built from
    # an explicit frame list has no step; it says so instead. The chosen
    # frames themselves are raw_video/original_frame_indices in both cases.
    frame_plan_attrs: dict[str, Any] = (
        {"frame_step": int(frame_step)}
        if frame_step is not None
        else {
            "frame_selection": FRAME_SELECTION_EXPLICIT_FRAME_LIST,
            "selected_frame_count": len(frame_indices),
        }
    )
    source_video_fingerprint_attrs = optional_source_stat_fingerprint_attrs(
        source_video_path,
        attr_prefix="source_video",
        extra={
            "width": int(original_hw[1]),
            "height": int(original_hw[0]),
            "frame_count": int(source_frame_count),
            **frame_plan_attrs,
            "skip_tail_frames": int(skip_tail_frames),
            "decode_backend": PYNVVC_LUMA_DECODE_BACKEND,
        },
    )
    source_h5_fingerprint_attrs = optional_source_stat_fingerprint_attrs(
        h5_path,
        attr_prefix="source_h5",
    )
    root_attrs = {
        "import_profile_schema_id": IMPORT_PROFILE_SCHEMA_ID,
        "import_profile": PROFILE_SAMPLED_TRAINING_PYNVVC_LUMA,
        "zarr_purpose": "training",
        "zarr_use": "training",
        "created_at_utc": created_at_utc,
        "source_video_path": str(source_video_path),
        "source_video_width": int(original_hw[1]),
        "source_video_height": int(original_hw[0]),
        "video_width": int(original_hw[1]),
        "video_height": int(original_hw[0]),
    }
    root_attrs.update(source_video_fingerprint_attrs)
    root_attrs.update(_manifest_recording_attrs(recording_dir))
    if h5_path is not None:
        root_attrs["source_h5"] = h5_path.name
        root_attrs["source_h5_path"] = str(h5_path)
        root_attrs.update(source_h5_fingerprint_attrs)
    if source_video_colorimetry_attrs:
        root_attrs.update(source_video_colorimetry_attrs)
    root.attrs.update(root_attrs)
    raw_attrs: dict[str, Any] = {
        "import_profile_schema_id": IMPORT_PROFILE_SCHEMA_ID,
        "import_profile": PROFILE_SAMPLED_TRAINING_PYNVVC_LUMA,
        "import_method": "pynvvc_luma_sampled_training",
        "import_stage": "complete",
        "import_mode": "sampled",
        "import_purpose": "training_data",
        "device": f"cuda:{int(gpu_id)}",
        "decode_backend": PYNVVC_LUMA_DECODE_BACKEND,
        "decode_backend_family": "PyNvVideoCodec",
        "decode_contract_status": "canonical_orange_mono_pynvvc_luma",
        "source_decode_surface": "nv12_y_plane_uint8",
        "source_pixels": SOURCE_PIXELS_RAW_CAMERA_VIDEO,
        "source_pixel_contract": "orange.camera.mono8.full_frame.v1",
        "source_pixel_range": "0_255",
        "applied_range_semantics": APPLIED_RANGE_SEMANTICS_ORANGE_MONO_FULL_RANGE,
        "container_color_range_observed": observed_container_color_range,
        "container_color_range_handling": roi_contract.get(
            "container_color_range_handling"
        ),
        "center_rounding": CENTER_ROUNDING_NP_ROUND,
        "pixel_contract_name": ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
        "pixel_contract": _json_attr(raw_contract),
        "roi_pixel_contract_name": ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
        "roi_pixel_contract": _json_attr(roi_contract),
        "color_range": f"source_full_range_0_255_container_observed_{observed_container_color_range}",
        "color_space": "bt709_or_source_unspecified_monochrome_luma",
        "color_matrix": "source_encoded_nv12_y_plane",
        "color_transfer": "source_encoded",
        "color_primaries": "source_encoded",
        "stored_luma_transform": "raw_nv12_y_plane_no_rgb_reconstruction",
        "stored_luma_color_range": "source_full_range_0_255_y_plane",
        "source_video": source_video_path.name,
        "source_path": str(source_video_path.resolve()),
        "source_video_path": str(source_video_path),
        "source_video_width": int(original_hw[1]),
        "source_video_height": int(original_hw[0]),
        "video_width": int(original_hw[1]),
        "video_height": int(original_hw[0]),
        "source_frame_count": int(source_frame_count),
        "original_video_length": int(source_frame_count),
        "effective_video_length": int(source_frame_count) - int(skip_tail_frames),
        "skip_tail_frames": int(skip_tail_frames),
        **(
            {"frame_step": int(frame_step)}
            if frame_step is not None
            else {"frame_selection": FRAME_SELECTION_EXPLICIT_FRAME_LIST}
        ),
        "total_frames": len(frame_indices),
        "imported_frame_count": len(frame_indices),
        "original_resolution": [int(original_hw[0]), int(original_hw[1])],
        "has_full_resolution": True,
        "has_downsampled": downsampled_hw is not None,
        "import_timestamp": created_at_utc,
    }
    raw_attrs.update(source_video_fingerprint_attrs)
    if source_video_colorimetry_attrs:
        raw_attrs.update(source_video_colorimetry_attrs)
    if downsampled_hw is not None:
        downsample_transform = _downsample_transform(
            source_hw=original_hw,
            target_hw=downsampled_hw,
            method=downsample_method,
            preserve_aspect=downsample_preserve_aspect,
            recipe_id=downsample_recipe_id,
        )
        raw_attrs.update(
            {
                "downsampled_resolution": [
                    int(downsampled_hw[0]),
                    int(downsampled_hw[1]),
                ],
                "downsample_method": str(downsample_method),
                "downsample_preserve_aspect": bool(downsample_preserve_aspect),
                "downsample_formats": ["gray"],
                "downsampled_shapes": {
                    "images_ds": [int(downsampled_hw[0]), int(downsampled_hw[1])]
                },
                "downsample_transform": downsample_transform,
            }
        )
        if downsample_recipe_id is not None:
            raw_attrs["downsample_recipe_id"] = str(downsample_recipe_id)
    if camera_id:
        raw_attrs["camera_id"] = str(camera_id)
    if recording_dir is not None:
        raw_attrs["recording_dir"] = str(recording_dir)
    if h5_path is not None:
        raw_attrs["source_h5_path"] = str(h5_path)
        raw_attrs["source_h5"] = h5_path.name
        raw_attrs.update(source_h5_fingerprint_attrs)
    if duration_s is not None:
        raw_attrs["import_duration_seconds"] = float(duration_s)
    raw.attrs.update(raw_attrs)


def import_sampled_training_pynvvc(
    *,
    video_path: Path,
    zarr_path: Path,
    source_frame_count: int,
    frame_step: int | None = None,
    skip_tail_frames: int = 0,
    config_path: Path | None = None,
    overwrite: bool = False,
    camera_id: str | None = None,
    recording_dir: Path | None = None,
    h5_path: Path | None = None,
    gpu_id: int = 0,
    require_cuda: bool = True,
    reader_factory: Callable[..., Any] = PynvvcLumaRgbReader,
    allow_unproven_recipe: bool = False,
    frame_list: Sequence[int] | None = None,
    decode_mode: str = DECODE_MODE_SEQUENTIAL,
    exact_seek_source_factory: Callable[..., Any] = PynvvcExactSeekSource,
) -> SampledTrainingImportResult:
    """Construct a sampled training Zarr using PyNvVC luma decode.

    This is an internal construction primitive for bounded local scratch. The
    public publisher performs checked copy and atomic destination visibility.
    The local path is created by renaming a sibling temp Zarr only after decode
    and writes complete, avoiding partial scratch artifacts on GPU failures.

    The frames are chosen by exactly one of ``frame_step`` (every Nth frame)
    or ``frame_list`` (the given source frame indices, strictly increasing).

    ``decode_mode`` says how they are reached. ``sequential`` (the default)
    decodes from frame 0 through the last selected frame. ``exact_seek``
    decodes each selected frame from its preceding keyframe with
    ``fisheye.shared.pynvvc_exact_seek``; it stores the same Y plane, refuses a
    video it cannot prove frame numbers for rather than falling back, and
    records the mode and the seek facts on ``raw_video``. Every picture the
    decoder returns must itself report the presentation time of the frame it
    is stored as; a decoder that gives another time, or none, is refused.

    Sequential mode numbers frames by the order the decoder returns them and
    does not read their times. That is its long-standing contract and is not
    changed here.
    """

    if (frame_step is None) == (frame_list is None):
        raise ValueError(
            "Give exactly one of frame_step or frame_list to choose the frames."
        )
    if decode_mode not in DECODE_MODES:
        raise ValueError(
            f"decode_mode must be one of {', '.join(DECODE_MODES)}; got {decode_mode!r}."
        )

    video_path = video_path.expanduser().resolve()
    zarr_path = zarr_path.expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if zarr_path.exists() and not overwrite:
        raise FileExistsError(f"Output Zarr already exists: {zarr_path}")
    # A genuinely absent manifest is permitted by this sampled-training
    # product; a present failed or malformed declaration is not absence.
    _manifest_recording_attrs(recording_dir)
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "PyNvVC sampled training import requires CUDA-enabled torch; "
            "current environment reports torch.cuda.is_available() == False."
        )
    source_video_colorimetry_attrs = probe_video_colorimetry_attrs(video_path)
    config = _load_import_config(config_path)
    _validate_legacy_chunk_assertions(config)
    down_recipe = _downsample_recipe(config)
    if down_recipe is not None and not allow_unproven_recipe:
        require_proven_training_image_recipe(
            down_recipe, writer="The sampled training importer"
        )

    if frame_list is not None:
        frame_indices = [
            int(value)
            for value in validate_sampled_training_frame_list(
                frame_list,
                source_frame_count=int(source_frame_count),
                skip_tail_frames=int(skip_tail_frames),
            )
        ]
        frame_selection = FRAME_SELECTION_EXPLICIT_FRAME_LIST
    else:
        frame_indices = _compute_frame_indices(
            int(source_frame_count),
            int(frame_step),
            skip_tail_frames=int(skip_tail_frames),
        )
        frame_selection = FRAME_SELECTION_FIXED_STEP
    if not frame_indices:
        raise ValueError("No sampled frames selected")

    exact_seek_plan: list[ExactSeekFrameExpectation] | None = None
    exact_seek_container: dict[str, Any] = {}
    max_packets_per_seek = EXACT_SEEK_DEFAULT_MAX_PACKETS_PER_SEEK
    if decode_mode == DECODE_MODE_EXACT_SEEK:
        exact_seek_plan, exact_seek_container = _plan_exact_seek(
            video_path, frame_indices, max_packets_per_seek=max_packets_per_seek
        )

    # Fail fast on PyNvVC/NVDEC before creating any Zarr paths.
    if exact_seek_plan is not None:
        reader = exact_seek_source_factory(video_path, gpu_id=int(gpu_id))
    else:
        reader = reader_factory(video_path, start_frame=0, gpu_id=int(gpu_id))
    source_h = int(reader.source_height)
    source_w = int(reader.source_width)
    original_hw = (source_h, source_w)
    write_batch_size = _write_batch_size(config)
    create_downsampled, down_hw, down_method, down_preserve = _downsample_config(config)
    downsampled_hw = down_hw if create_downsampled else None
    recipe_transform: dict[str, Any] | None = None
    if down_recipe is not None:
        # The recipe decides the interpolation and that the frame is letterboxed.
        down_method = TRAINING_IMAGE_RECIPES[down_recipe].interpolation
        down_preserve = True
        if downsampled_hw is not None:
            recipe_transform = training_image_transform_v2(
                source_hw=original_hw, target_hw=downsampled_hw, recipe_id=down_recipe
            )

    temp_path = zarr_path.with_name(f"{zarr_path.name}.__pynvvc_tmp_{os.getpid()}")
    if temp_path.exists():
        shutil.rmtree(temp_path)
    if zarr_path.exists() and overwrite:
        # Do not remove the final output until the temp output has been built.
        pass

    start = time.perf_counter()
    created_at = datetime.now(timezone.utc).isoformat()
    selected = set(frame_indices)
    next_max = max(frame_indices)
    out_row = 0
    batch_start = 0
    full_batch: list[np.ndarray] = []
    ds_batch: list[np.ndarray] = []

    try:
        root = zarr.open_group(str(temp_path), mode="w", zarr_format=3)
        raw = root.create_group("raw_video", overwrite=True)
        images_full = raw.create_array(
            "images_full",
            shape=(len(frame_indices), source_h, source_w),
            chunks=sampled_training_image_chunk_shape(
                (len(frame_indices), source_h, source_w)
            ),
            dtype="uint8",
            fill_value=0,
            compressors=[],
            overwrite=True,
        )
        images_full.attrs.update(
            {
                "format": "gray",
                "resolution": [source_h, source_w],
                "storage_contract_schema_id": SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
                "access_unit": "complete_sampled_frame",
            }
        )
        images_ds = None
        if downsampled_hw is not None:
            ds_h, ds_w = downsampled_hw
            images_ds = raw.create_array(
                "images_ds",
                shape=(len(frame_indices), ds_h, ds_w),
                chunks=sampled_training_image_chunk_shape(
                    (len(frame_indices), ds_h, ds_w)
                ),
                dtype="uint8",
                fill_value=0,
                compressors=[],
                overwrite=True,
            )
            images_ds.attrs.update(
                {
                    "format": "gray",
                    "resolution": [ds_h, ds_w],
                    "storage_contract_schema_id": SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
                    "access_unit": "complete_sampled_frame",
                    "source_to_stored_transform": _downsample_transform(
                        source_hw=original_hw,
                        target_hw=downsampled_hw,
                        method=down_method,
                        preserve_aspect=down_preserve,
                        recipe_id=down_recipe,
                    ),
                }
            )
        raw.create_array(
            "original_frame_indices",
            data=np.asarray(frame_indices, dtype=np.int32),
            chunks=(min(1000, len(frame_indices)),),
            overwrite=True,
        )
        _write_attrs(
            root,
            raw,
            source_video_path=video_path,
            source_frame_count=int(source_frame_count),
            frame_indices=frame_indices,
            frame_step=int(frame_step) if frame_step is not None else None,
            skip_tail_frames=int(skip_tail_frames),
            original_hw=original_hw,
            downsampled_hw=downsampled_hw,
            downsample_method=down_method,
            downsample_preserve_aspect=down_preserve,
            downsample_recipe_id=down_recipe,
            camera_id=camera_id,
            recording_dir=recording_dir,
            h5_path=h5_path,
            source_video_colorimetry_attrs=source_video_colorimetry_attrs,
            gpu_id=int(gpu_id),
            created_at_utc=created_at,
        )
        clock = None
        if recording_dir is not None and camera_id:
            clock = import_acquisition_frame_clock(
                root,
                recording_dir=recording_dir,
                camera_id=str(camera_id),
                video_path=video_path,
                expected_frame_count=int(source_frame_count),
            )
        else:
            root.attrs.update(
                {
                    "acquisition_frame_clock_available": False,
                    "acquisition_frame_clock_status": (
                        "unavailable_missing_recording_or_camera_context"
                    ),
                }
            )
        if clock is None:
            raw.attrs.update(
                {
                    "source_acquisition_frame_clock_available": False,
                    "source_acquisition_frame_clock_status": root.attrs.get(
                        "acquisition_frame_clock_status"
                    ),
                }
            )
        else:
            raw.attrs.update(
                {
                    "source_acquisition_frame_clock_available": True,
                    "source_acquisition_frame_clock_ref": clock.group_path,
                    "source_acquisition_frame_clock_sha256": clock.record_sha256,
                    "source_acquisition_frame_clock_join": (
                        "raw_video/original_frame_indices -> parent_frame_index"
                    ),
                }
            )

        def flush() -> None:
            nonlocal batch_start, full_batch, ds_batch
            if not full_batch:
                return
            stop = batch_start + len(full_batch)
            images_full[batch_start:stop] = np.stack(full_batch, axis=0)
            if images_ds is not None:
                images_ds[batch_start:stop] = np.stack(ds_batch, axis=0)
            batch_start = stop
            full_batch = []
            ds_batch = []

        def frame_arrays(frame: Any) -> tuple[np.ndarray, np.ndarray | None]:
            """Copy one decoded NV12 surface's Y plane, and its downsampled form."""

            luma = frame[:source_h, :source_w].contiguous()
            full = luma.to("cpu").numpy().copy()
            if images_ds is not None and recipe_transform is not None:
                # A registered recipe has exactly one implementation.
                return full, apply_training_image_transform(full, recipe_transform)
            if images_ds is not None:
                ds = _resize_luma(
                    luma,
                    target_hw=downsampled_hw or (source_h, source_w),
                    method=down_method,
                    preserve_aspect=down_preserve,
                )
                return full, ds.to("cpu").numpy().copy()
            return full, None

        def keep(full: np.ndarray, ds: np.ndarray | None) -> None:
            nonlocal out_row
            full_batch.append(full)
            if ds is not None:
                ds_batch.append(ds)
            out_row += 1
            if len(full_batch) >= write_batch_size:
                flush()

        seek_proofs: list[dict[str, Any]] = []
        with torch.no_grad():
            if exact_seek_plan is None:
                for frame_idx, frame in enumerate(reader.iter_frames()):
                    if frame_idx > next_max:
                        break
                    if frame_idx not in selected:
                        continue
                    keep(*frame_arrays(frame))
            else:
                for expectation in exact_seek_plan:
                    try:
                        arrays, proof = reader.decode_frame(
                            expectation.frame_index,
                            # The surface is copied here, before the decoder
                            # that owns it is released.
                            materialize_frame=lambda surface: frame_arrays(
                                torch.from_dlpack(surface)
                            ),
                            max_packets_per_seek=max_packets_per_seek,
                            flush_at_end_of_stream=True,
                            # The returned picture must say it is this
                            # frame's: its own time, not its place in line.
                            require_returned_frame_pts=True,
                        )
                        check_exact_seek_proof(
                            expectation, proof, require_returned_frame_pts=True
                        )
                    except ExactSeekError as exc:
                        raise _refuse_exact_seek(video_path, exc) from exc
                    seek_proofs.append(proof)
                    keep(*arrays)
            flush()
        if out_row != len(frame_indices):
            raise RuntimeError(
                f"Decoded {out_row} selected frames, expected {len(frame_indices)}. "
                f"Video ended before frame {next_max}."
            )
        duration = time.perf_counter() - start
        _write_attrs(
            root,
            raw,
            source_video_path=video_path,
            source_frame_count=int(source_frame_count),
            frame_indices=frame_indices,
            frame_step=int(frame_step) if frame_step is not None else None,
            skip_tail_frames=int(skip_tail_frames),
            original_hw=original_hw,
            downsampled_hw=downsampled_hw,
            downsample_method=down_method,
            downsample_preserve_aspect=down_preserve,
            downsample_recipe_id=down_recipe,
            camera_id=camera_id,
            recording_dir=recording_dir,
            h5_path=h5_path,
            source_video_colorimetry_attrs=source_video_colorimetry_attrs,
            gpu_id=int(gpu_id),
            created_at_utc=created_at,
            duration_s=duration,
        )
        if exact_seek_plan is not None:
            packets = [
                int(proof["packets_submitted_through_target_output"])
                for proof in seek_proofs
            ]
            raw.attrs.update(
                {
                    "decode_mode_requested": str(decode_mode),
                    "decode_mode_effective": DECODE_MODE_EXACT_SEEK,
                    "exact_seek_decode": {
                        "schema_id": EXACT_SEEK_DECODE_RECORD_SCHEMA_ID,
                        "schema_version": EXACT_SEEK_DECODE_RECORD_SCHEMA_VERSION,
                        "decoder_function": EXACT_SEEK_DECODER_FUNCTION,
                        "decoder_version": EXACT_SEEK_DECODER_VERSION,
                        "exact_frame_proof": EXACT_SEEK_FRAME_PROOF,
                        "frame_index_check": EXACT_SEEK_FRAME_INDEX_CHECK,
                        "returned_frame_pts_check": (
                            EXACT_SEEK_RETURNED_FRAME_PTS_CHECK
                        ),
                        "decoder_per_frame": "new_decoder_for_every_frame",
                        "max_packets_per_seek": int(max_packets_per_seek),
                        "decoder_latency_packets_reserved": (
                            EXACT_SEEK_NATIVE_DECODER_LATENCY_PACKETS
                        ),
                        "seek_count": len(seek_proofs),
                        "packets_decoded_total": int(sum(packets)),
                        "packets_decoded_max_for_one_frame": int(max(packets)),
                        "target_packet_number_max": max(
                            int(proof["target_packet_number"]) for proof in seek_proofs
                        ),
                        "decoder_latency_packets_max": max(
                            int(proof["packets_after_target_for_decoder_latency"])
                            for proof in seek_proofs
                        ),
                        "end_of_stream_flush_count": sum(
                            1 for proof in seek_proofs if proof.get("end_of_stream_flush")
                        ),
                        "container": exact_seek_container,
                    },
                }
            )
        reader.close()
        _safe_replace_temp(temp_path, zarr_path, overwrite=overwrite)
        return SampledTrainingImportResult(
            zarr_path=zarr_path,
            source_video_path=video_path,
            imported_frame_count=len(frame_indices),
            source_frame_count=int(source_frame_count),
            frame_step=int(frame_step) if frame_step is not None else None,
            skip_tail_frames=int(skip_tail_frames),
            original_resolution=original_hw,
            downsampled_resolution=downsampled_hw,
            decode_backend=PYNVVC_LUMA_DECODE_BACKEND,
            duration_s=duration,
            frame_selection=frame_selection,
            decode_mode=str(decode_mode),
        )
    except Exception:
        try:
            reader.close()
        finally:
            if temp_path.exists():
                shutil.rmtree(temp_path, ignore_errors=True)
        raise


def main(argv: Optional[list[str]] = None) -> int:
    del argv
    print(
        "Direct sampled-training writes are retired. Use "
        "fisheye.utils.publish_sampled_training_base with bounded local scratch; "
        "the import_sampled_training_pynvvc library function is internal to that "
        "atomic publisher.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
