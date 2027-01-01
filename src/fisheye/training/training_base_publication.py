"""Node-local construction and atomic publication of sampled training bases."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import os
import shutil
import tempfile
from typing import Any, Sequence
import uuid

import numpy as np

from fisheye.shared.atomic_run_publisher import (
    tree_inventory,
)
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.recording_preflight import preflight_gate_reason
from fisheye.shared.sampled_training_frame_list import (
    FRAME_SELECTION_EXPLICIT_FRAME_LIST,
    FRAME_SELECTION_FIXED_STEP,
    read_sampled_training_frame_list_document,
    validate_sampled_training_frame_list,
)
from fisheye.shared.zarr_helpers import (
    archive_metadata_publication_lock,
    open_zarr_group_direct,
)
from fisheye.shared.zarr.training_image_storage import (
    SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
    TRAINING_IMAGE_RECIPES,
    require_proven_training_image_recipe,
    sampled_training_downsample_transform,
    sampled_training_image_chunk_shape,
    training_image_transform_v2,
)
from fisheye.utils.import_sampled_training_pynvvc import (
    DECODE_MODE_EXACT_SEEK,
    DECODE_MODE_SEQUENTIAL,
    DECODE_MODES,
    EXACT_SEEK_DECODE_RECORD_SCHEMA_ID,
    EXACT_SEEK_RETURNED_FRAME_PTS_CHECKS,
    SampledTrainingImportResult,
    import_sampled_training_pynvvc,
)


SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_ID = (
    "palette.sampled_training_base_publication"
)
SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_VERSION = 1
SAMPLED_TRAINING_BASE_PUBLICATION_POLICY = (
    "node_local_build_checked_copy_hidden_sibling_rename_v1"
)


def _require_node_local_scratch(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Sampled training scratch root not found: {resolved}")
    if resolved in {
        Path("/").resolve(),
        Path("/tmp").resolve(),
        Path("/scratch").resolve(),
    } or str(resolved).startswith(("/groups/", "/nrs/")):
        raise ValueError(
            "Sampled training scratch must be a bounded node-local directory."
        )
    return resolved


def _expected_frame_indices(
    *,
    source_frame_count: int,
    frame_step: int | None,
    skip_tail_frames: int,
    frame_list: Sequence[int] | None = None,
) -> np.ndarray:
    if (frame_step is None) == (frame_list is None):
        raise ValueError(
            "Give exactly one of frame_step or frame_list to choose the frames."
        )
    if frame_list is not None:
        return validate_sampled_training_frame_list(
            frame_list,
            source_frame_count=int(source_frame_count),
            skip_tail_frames=int(skip_tail_frames),
        )
    if source_frame_count <= 0:
        raise ValueError("source_frame_count must be positive.")
    if frame_step <= 0:
        raise ValueError("frame_step must be positive.")
    if skip_tail_frames < 0 or skip_tail_frames >= source_frame_count:
        raise ValueError(
            "skip_tail_frames must be nonnegative and less than source_frame_count."
        )
    return np.arange(
        0,
        source_frame_count - skip_tail_frames,
        frame_step,
        dtype=np.int32,
    )


def validate_sampled_training_base(
    path: str | Path,
    *,
    source_frame_count: int,
    frame_step: int | None,
    skip_tail_frames: int,
    allow_unproven_recipe: bool = False,
    frame_list: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Validate the exact mutable base surface and its physical access units.

    The caller states the frame plan the base must hold: either ``frame_step``
    (pass ``frame_list=None``) or an explicit ``frame_list`` (pass
    ``frame_step=None``). The stored ``original_frame_indices`` must equal it.

    ``allow_unproven_recipe`` exists for scratch checks of a recipe that has
    not yet reproduced its producer's fixture. Publication never sets it.
    """

    archive = Path(path).expanduser().resolve()
    root = open_zarr_group_direct(archive, mode="r")
    if str(root.attrs.get("zarr_purpose") or "") != "training":
        raise ValueError("Sampled base must declare zarr_purpose='training'.")
    raw = root["raw_video"]
    full = raw["images_full"]
    downsampled = raw["images_ds"]
    indices = raw["original_frame_indices"]
    expected = _expected_frame_indices(
        source_frame_count=int(source_frame_count),
        frame_step=int(frame_step) if frame_step is not None else None,
        skip_tail_frames=int(skip_tail_frames),
        frame_list=frame_list,
    )
    row_count = int(expected.shape[0])
    frame_selection = (
        FRAME_SELECTION_EXPLICIT_FRAME_LIST
        if frame_list is not None
        else FRAME_SELECTION_FIXED_STEP
    )
    declared_selection = raw.attrs.get("frame_selection")
    if frame_list is not None:
        # A list-built base says so and records no step.
        if (
            declared_selection != FRAME_SELECTION_EXPLICIT_FRAME_LIST
            or raw.attrs.get("frame_step") is not None
        ):
            raise ValueError(
                "A base built from an explicit frame list must declare "
                "raw_video frame_selection='explicit_frame_list' and no frame_step."
            )
    elif declared_selection is not None:
        raise ValueError(
            "A fixed-step base must not declare raw_video frame_selection; "
            f"found {declared_selection!r}."
        )
    if full.ndim != 3 or downsampled.ndim != 3:
        raise ValueError("Training images_full and images_ds must be rank three.")
    if full.dtype != np.dtype("uint8") or downsampled.dtype != np.dtype("uint8"):
        raise TypeError("Training image arrays must use exact uint8 dtype.")
    if indices.dtype != np.dtype("int32") or indices.shape != (row_count,):
        raise TypeError(
            "raw_video/original_frame_indices must be exact int32 with sampled-row shape."
        )
    if full.shape[0] != row_count or downsampled.shape[0] != row_count:
        raise ValueError("Training image arrays must share the sampled-row axis.")
    expected_full_chunks = sampled_training_image_chunk_shape(full.shape)
    expected_downsampled_chunks = sampled_training_image_chunk_shape(downsampled.shape)
    if (
        tuple(int(value) for value in full.chunks) != expected_full_chunks
        or tuple(int(value) for value in downsampled.chunks)
        != expected_downsampled_chunks
    ):
        raise ValueError(
            "Sampled base image arrays must use complete one-frame physical "
            "chunks shaped (1, height, width)."
        )
    for label, array in (("images_full", full), ("images_ds", downsampled)):
        if (
            str(array.attrs.get("storage_contract_schema_id") or "")
            != SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID
        ):
            raise ValueError(
                f"raw_video/{label} is missing the sampled training image "
                "storage contract declaration."
            )
    downsample_method = str(raw.attrs.get("downsample_method") or "").strip()
    if not downsample_method:
        raise ValueError("raw_video/downsample_method must be declared.")
    if "downsample_preserve_aspect" not in raw.attrs:
        raise ValueError("raw_video/downsample_preserve_aspect must be declared.")
    recipe_id = raw.attrs.get("downsample_recipe_id")
    if recipe_id is not None:
        # A registered recipe: the transform is the recipe's own v2 document
        # for these shapes, and a published base needs a proven recipe.
        if str(recipe_id) not in TRAINING_IMAGE_RECIPES:
            raise ValueError(f"Unknown training image recipe {recipe_id!r}.")
        if not allow_unproven_recipe:
            require_proven_training_image_recipe(
                str(recipe_id), writer="Sampled training base publication"
            )
        recipe = TRAINING_IMAGE_RECIPES[str(recipe_id)]
        if downsample_method != recipe.interpolation or not bool(
            raw.attrs.get("downsample_preserve_aspect")
        ):
            raise ValueError(
                "raw_video downsample_method/downsample_preserve_aspect do not "
                f"match training image recipe {recipe_id!r}."
            )
        expected_transform = training_image_transform_v2(
            source_hw=full.shape[1:],
            target_hw=downsampled.shape[1:],
            recipe_id=str(recipe_id),
        )
    else:
        expected_transform = sampled_training_downsample_transform(
            source_hw=full.shape[1:],
            target_hw=downsampled.shape[1:],
            method=downsample_method,
            preserve_aspect=bool(raw.attrs.get("downsample_preserve_aspect")),
        )
    if raw.attrs.get("downsample_transform") != expected_transform:
        raise ValueError(
            "raw_video/downsample_transform does not match the persisted image shapes."
        )
    if downsampled.attrs.get("source_to_stored_transform") != expected_transform:
        raise ValueError(
            "raw_video/images_ds source_to_stored_transform does not match the "
            "persisted image shapes."
        )
    actual = np.asarray(indices[:], dtype=np.int32)
    if not np.array_equal(actual, expected):
        raise ValueError(
            "original_frame_indices does not equal the declared sampling plan."
        )
    _validate_decode_mode_record(raw.attrs, row_count=row_count)
    return {
        "valid": True,
        "row_count": row_count,
        "full_shape": [int(value) for value in full.shape],
        "full_chunks": [int(value) for value in full.chunks],
        "downsampled_shape": [int(value) for value in downsampled.shape],
        "downsampled_chunks": [int(value) for value in downsampled.chunks],
        "index_shape": [int(value) for value in indices.shape],
        "index_chunks": [int(value) for value in indices.chunks],
        "image_storage_contract_schema_id": SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
        "downsample_transform": expected_transform,
        "frame_selection": frame_selection,
        "first_source_frame": int(actual[0]),
        "last_source_frame": int(actual[-1]),
    }


def _validate_decode_mode_record(raw_attrs: Any, *, row_count: int) -> None:
    """Hold a base that declares how its frames were reached to that record.

    A base decoded sequentially declares nothing, as every base did before
    the decode mode existed. A base decoded by exact seek declares the mode
    it asked for and got, and one seek per stored row.
    """

    requested = raw_attrs.get("decode_mode_requested")
    effective = raw_attrs.get("decode_mode_effective")
    record = raw_attrs.get("exact_seek_decode")
    if requested is None and effective is None and record is None:
        return
    if effective not in DECODE_MODES or requested != effective:
        raise ValueError(
            "raw_video decode_mode_requested and decode_mode_effective must "
            f"name the same known decode mode; found {requested!r} and "
            f"{effective!r}."
        )
    if effective != DECODE_MODE_EXACT_SEEK:
        if record is not None:
            raise ValueError(
                "raw_video/exact_seek_decode is only valid on a base decoded "
                "by exact seek."
            )
        return
    if (
        not isinstance(record, dict)
        or record.get("schema_id") != EXACT_SEEK_DECODE_RECORD_SCHEMA_ID
        or record.get("seek_count") != int(row_count)
    ):
        raise ValueError(
            "A base decoded by exact seek must carry raw_video/exact_seek_decode "
            "with one seek per stored frame."
        )
    if record.get("returned_frame_pts_check") not in EXACT_SEEK_RETURNED_FRAME_PTS_CHECKS:
        raise ValueError(
            "raw_video/exact_seek_decode must name the check that tied every "
            "returned picture to its frame (returned_frame_pts_check)."
        )


def _result_payload(result: SampledTrainingImportResult) -> dict[str, Any]:
    return {
        "zarr_path": str(result.zarr_path),
        "source_video_path": str(result.source_video_path),
        "imported_frame_count": int(result.imported_frame_count),
        "source_frame_count": int(result.source_frame_count),
        "frame_step": (
            int(result.frame_step) if result.frame_step is not None else None
        ),
        "frame_selection": str(result.frame_selection),
        "skip_tail_frames": int(result.skip_tail_frames),
        "original_resolution": [int(value) for value in result.original_resolution],
        "downsampled_resolution": (
            [int(value) for value in result.downsampled_resolution]
            if result.downsampled_resolution is not None
            else None
        ),
        "decode_backend": str(result.decode_backend),
        "duration_s": float(result.duration_s),
        # Reported only when it is not the long-standing sequential read.
        **(
            {"decode_mode": str(result.decode_mode)}
            if str(result.decode_mode) != DECODE_MODE_SEQUENTIAL
            else {}
        ),
    }


def publish_sampled_training_base(
    *,
    destination: str | Path,
    scratch_root: str | Path,
    video_path: str | Path,
    source_frame_count: int,
    frame_step: int | None,
    skip_tail_frames: int,
    config_path: str | Path | None,
    camera_id: str | None,
    recording_dir: str | Path,
    h5_path: str | Path | None,
    gpu_id: int = 0,
    require_cuda: bool = True,
    frame_list_path: str | Path | None = None,
    decode_mode: str = DECODE_MODE_SEQUENTIAL,
) -> dict[str, Any]:
    """Build one mutable review base locally and publish it atomically.

    The published base is intentionally not consolidated because detection and
    review stages will add groups to it.  It is also selector-ineligible and is
    not registered by this function.

    The frames are chosen by exactly one of ``frame_step`` or
    ``frame_list_path`` (a ``palette.sampled_training_frame_list`` document).
    The list file is named and hashed in the publication record. A version 2
    list also says how its frames were chosen; that ``selection`` block is
    copied into the record's parameters as ``frame_list_selection``.

    ``decode_mode`` is ``sequential`` (decode from frame 0 through the last
    selected frame; the default, and the record is exactly what it was before
    the option existed) or ``exact_seek`` (decode each selected frame from its
    preceding keyframe; the mode is added to the record's parameters and the
    seek facts to ``raw_video``). There is no automatic choice and no fallback:
    a video exact seek cannot read is refused.
    """

    if (frame_step is None) == (frame_list_path is None):
        raise ValueError(
            "Give exactly one of frame_step or frame_list_path to choose the frames."
        )
    if decode_mode not in DECODE_MODES:
        raise ValueError(
            f"decode_mode must be one of {', '.join(DECODE_MODES)}; got {decode_mode!r}."
        )

    target = Path(destination).expanduser().resolve()
    scratch = _require_node_local_scratch(Path(scratch_root))
    source_video = Path(video_path).expanduser().resolve()
    recording = Path(recording_dir).expanduser().resolve()
    reason = preflight_gate_reason(recording)
    if reason is not None:
        raise ValueError(reason)
    source_h5 = Path(h5_path).expanduser().resolve() if h5_path is not None else None
    config = (
        Path(config_path).expanduser().resolve() if config_path is not None else None
    )
    frame_list_file = (
        Path(frame_list_path).expanduser().resolve()
        if frame_list_path is not None
        else None
    )
    for label, source in (
        ("video", source_video),
        ("recording", recording),
    ):
        if not source.exists():
            raise FileNotFoundError(
                f"Sampled training {label} input not found: {source}"
            )
    for label, source in (
        ("H5", source_h5),
        ("config", config),
        ("frame list", frame_list_file),
    ):
        if source is not None and not source.exists():
            raise FileNotFoundError(
                f"Sampled training {label} input not found: {source}"
            )
    if target.exists():
        raise FileExistsError(f"Sampled training destination exists: {target}")
    frame_list: list[int] | None = None
    frame_list_sha256: str | None = None
    frame_list_selection: dict[str, Any] | None = None
    if frame_list_file is not None:
        # Read once and refuse a bad list before any decode starts. The same
        # bytes are hashed for the publication record.
        frame_list_sha256 = hashlib.sha256(frame_list_file.read_bytes()).hexdigest()
        frame_list_document = read_sampled_training_frame_list_document(
            frame_list_file
        )
        frame_list = list(frame_list_document.source_frame_indices)
        frame_list_selection = frame_list_document.selection
        validate_sampled_training_frame_list(
            frame_list,
            source_frame_count=int(source_frame_count),
            skip_tail_frames=int(skip_tail_frames),
        )
    plan: dict[str, Any] = {
        "source_frame_count": int(source_frame_count),
        "frame_step": int(frame_step) if frame_step is not None else None,
        "skip_tail_frames": int(skip_tail_frames),
        "frame_list": frame_list,
    }
    # Fixed-step records keep their exact earlier parameters. A list-built
    # base records that it has no step and how many frames were asked for.
    plan_params: dict[str, Any] = (
        {"frame_step": int(frame_step)}
        if frame_step is not None
        else {
            "frame_selection": FRAME_SELECTION_EXPLICIT_FRAME_LIST,
            "selected_frame_count": len(frame_list or []),
        }
    )
    if frame_list_selection is not None:
        # A version 2 list says how its frames were chosen; the base keeps it.
        plan_params["frame_list_selection"] = frame_list_selection
    if decode_mode != DECODE_MODE_SEQUENTIAL:
        plan_params["decode_mode"] = str(decode_mode)

    with tempfile.TemporaryDirectory(
        prefix="palette-sampled-training-base-", dir=str(scratch)
    ) as temporary:
        local_archive = Path(temporary) / "training_base.zarr"
        imported = import_sampled_training_pynvvc(
            video_path=source_video,
            zarr_path=local_archive,
            source_frame_count=int(source_frame_count),
            frame_step=int(frame_step) if frame_step is not None else None,
            frame_list=frame_list,
            skip_tail_frames=int(skip_tail_frames),
            config_path=config,
            overwrite=False,
            camera_id=str(camera_id) if camera_id is not None else None,
            recording_dir=recording,
            h5_path=source_h5,
            gpu_id=int(gpu_id),
            require_cuda=bool(require_cuda),
            decode_mode=str(decode_mode),
        )
        if str(imported.decode_mode) != str(decode_mode):
            raise RuntimeError(
                f"Sampled training base was decoded in {imported.decode_mode!r} "
                f"mode, not the requested {decode_mode!r}."
            )
        construction_validation = validate_sampled_training_base(
            local_archive, **plan
        )
        local_root = open_zarr_group_direct(local_archive, mode="a")
        publication = {
            "schema_id": SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_ID,
            "schema_version": SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_VERSION,
            "policy": SAMPLED_TRAINING_BASE_PUBLICATION_POLICY,
            "publication_status": "complete",
            "training_artifact_status": "awaiting_detection_review",
            "stage_selector_eligible": False,
            "registry_activation": "deferred",
            "metadata_mode": "direct_mutable",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_provenance": build_writer_run_provenance(
                command="fisheye.training.training_base_publication",
                params={
                    "source_frame_count": int(source_frame_count),
                    **plan_params,
                    "skip_tail_frames": int(skip_tail_frames),
                    "config_path": str(config) if config is not None else None,
                    "gpu_id": int(gpu_id),
                    "image_storage_contract_schema_id": construction_validation[
                        "image_storage_contract_schema_id"
                    ],
                    "full_chunks": construction_validation["full_chunks"],
                    "downsampled_chunks": construction_validation["downsampled_chunks"],
                    "downsample_transform": construction_validation[
                        "downsample_transform"
                    ],
                },
                input_artifacts=(
                    [{"role": "source_video", "path": str(source_video)}]
                    + (
                        [{"role": "source_h5", "path": str(source_h5)}]
                        if source_h5 is not None
                        else []
                    )
                    + (
                        [
                            {
                                "role": "import_config",
                                "path": str(config),
                                "sha256": hashlib.sha256(
                                    config.read_bytes()
                                ).hexdigest(),
                            }
                        ]
                        if config is not None
                        else []
                    )
                    + (
                        [
                            {
                                "role": "frame_list",
                                "path": str(frame_list_file),
                                "sha256": frame_list_sha256,
                            }
                        ]
                        if frame_list_file is not None
                        else []
                    )
                ),
            ),
        }
        local_root.attrs.update(
            {
                "training_artifact_status": "awaiting_detection_review",
                "stage_selector_eligible": False,
                "registry_activation": "deferred",
                "sampled_training_base_publication": publication,
            }
        )
        # Revalidate after lifecycle attrs are committed. Do not consolidate:
        # this artifact is explicitly mutable until review is accepted.
        validate_sampled_training_base(local_archive, **plan)
        local_inventory = tree_inventory(local_archive, hash_content=True)

        target.parent.mkdir(parents=True, exist_ok=True)
        hidden = target.with_name(
            f".{target.name}.publish_tmp.{os.getpid()}.{uuid.uuid4().hex}"
        )
        with archive_metadata_publication_lock(target):
            if target.exists() or hidden.exists():
                raise FileExistsError(
                    f"Sampled training publication target became occupied: {target}"
                )
            try:
                shutil.copytree(local_archive, hidden)
                hidden_inventory = tree_inventory(hidden, hash_content=True)
                if hidden_inventory != local_inventory:
                    raise RuntimeError(
                        "Sampled training physical copy differs from node-local source."
                    )
                validate_sampled_training_base(hidden, **plan)
                os.replace(hidden, target)
            except Exception:
                if hidden.exists():
                    shutil.rmtree(hidden)
                raise

    final_validation = validate_sampled_training_base(target, **plan)
    return {
        "schema_id": SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_ID,
        "schema_version": SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_VERSION,
        "status": "complete",
        "destination": str(target),
        "training_artifact_status": "awaiting_detection_review",
        "stage_selector_eligible": False,
        "registry_activation": "deferred",
        "metadata_mode": "direct_mutable",
        "import": _result_payload(imported),
        "validation": final_validation,
        "physical_inventory": local_inventory.to_json(),
    }


__all__ = [
    "SAMPLED_TRAINING_BASE_PUBLICATION_POLICY",
    "SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_ID",
    "SAMPLED_TRAINING_BASE_PUBLICATION_SCHEMA_VERSION",
    "publish_sampled_training_base",
    "validate_sampled_training_base",
]
