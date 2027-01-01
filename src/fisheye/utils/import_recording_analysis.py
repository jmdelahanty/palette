#!/usr/bin/env python3
"""Single-recording analysis import helpers (create archive + metadata/stimulus import).

This module intentionally excludes detect/refine orchestration. Use
`fisheye.utils.run_recording_analysis_pipeline` for the full pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import stat
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional

import h5py
import zarr

from fisheye.registry.recording_identity_authority import (
    collect_regular_source_recording_identity,
)
from fisheye.shared.acquisition_frame_clock import (
    import_acquisition_frame_clock,
    publish_clipped_acquisition_frame_clock,
)
from fisheye.shared.acquisition_video_streams import (
    resolve_acquisition_manifest_file,
    validate_acquisition_video_stream_inventory,
    write_acquisition_video_stream_inventory,
)
from fisheye.shared.acquisition_crop_stream_ledger import (
    validate_current_acquisition_crop_stream_ledger,
)
from fisheye.shared.acquisition_publication_status import (
    ACQUISITION_AUTHORITY_PUBLISHED,
    ACQUISITION_AUTHORITY_STATUS_ATTR,
    load_acquisition_authority_publication_status,
)
from fisheye.shared.experiment_setup import (
    build_experiment_setup_record,
    publish_experiment_setup,
)
from fisheye.shared.import_source_fingerprint import optional_source_stat_fingerprint_attrs
from fisheye.shared.pixel_frame_authority import load_persisted_acquisition_camera_authority
from fisheye.shared.zarr_helpers import consolidate_metadata_capture_expected_warnings
from fisheye.shared.import_video_metadata import (
    probe_video_metadata,
    publish_external_video_acquisition_authority,
    publish_clipped_video_collection_acquisition_authority,
    write_video_metadata,
)
from fisheye.shared.clipped_video_collection import (
    SOURCE_VIDEO_COLLECTION_LAYOUT,
    build_clipped_video_collection_metadata,
)
from fisheye.shared.recording_manifest_seal import is_sealed_recording_manifest
from fisheye.shared.recording_preflight import preflight_gate_reason
from fisheye.shared.recording_manifest_context import (
    manifest_context_attrs,
    validate_recording_manifest_context,
)
from fisheye.shared.recording_import_receipt import (
    CURRENT_RECORDING_IMPORT_PRODUCER_ID,
    RecordingImportReceipt,
    RecordingImportReceiptError,
    publish_recording_import_receipt,
    recording_import_receipt_paths,
)
from fisheye.shared.run_provenance import git_identity
from fisheye.shared.unified_h5 import PROFILE as UNIFIED_H5_PROFILE
from fisheye.shared.unified_h5 import UnifiedH5ContractError, declared_unified_profile
from fisheye.shared.unified_h5.citrus_subject_snapshot import SNAPSHOT_PATH as CITRUS_SNAPSHOT_PATH
from fisheye.shared.unified_h5.citrus_subject_snapshot import (
    admit_subject_snapshot,
    check_usage_link_recording_ref,
    subject_attributes,
)
from fisheye.shared.unified_h5.metadata import string_attributes
from fisheye.shared.unified_h5.schema import contract as unified_contract
from fisheye.shared.unified_h5.reference import new_native_run_name, open_unified_source
from fisheye.shared.source_recording_identity import (
    SOURCE_ANALYSIS_CLASSIFICATION,
    SOURCE_RECORDING_IDENTITY_PROFILE,
    SOURCE_RECORDING_IDENTITY_PROFILE_ATTR,
    SourceRecordingIdentity,
    SourceRecordingIdentityError,
    load_source_recording_identity,
    load_source_recording_identity_profile,
    load_strict_json_object,
)
from fisheye.shared.subject_fields import from_orange_reference
from fisheye.shared.subject_metadata import (
    MissingSubjectMetadataError,
    normalize_subject_metadata,
    publish_subject_metadata,
    read_h5_subject_metadata,
    resolve_subject_metadata,
)
from fisheye.shared.orange_start_declaration import (
    check_declared_files,
    parse_document,
    stated_blank,
    validate_confirmation_v2,
)
from fisheye.shared.zebrobot_subject_reference import resolve_subject_reference
from fisheye.shared.zarr_run_completion import (
    PALETTE_STORE_EPOCH_ATTR,
    PALETTE_STORE_EPOCH_FAIL_CLOSED_COMPLETION,
    is_run_complete_in_parent,
    resolve_latest_complete_run_name,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256


@dataclass
class RecordingAnalysisPlan:
    recording_dir: Path
    h5_path: Optional[Path]
    cam_video: Path | None
    zarr_path: Path
    recording_layout: str = "single_video"
    # External Citrus finalization receipt for a unified experimental H5. It is
    # required to import a unified H5 and never inferred from the H5 location.
    finalization_receipt_path: Path | None = None


@dataclass
class RecordingImportOptions:
    import_video_metadata: bool
    video_metadata_overwrite: bool
    import_stimulus: bool
    stimulus_always: bool
    stimulus_run_name: Optional[str]
    stimulus_overwrite: bool
    stimulus_quiet: bool
    stimulus_metadata_and_calibration_only: bool = False


@dataclass
class RecordingImportResult:
    ok: bool
    failed_step: Optional[str] = None
    error: Optional[str] = None
    returncode: Optional[int] = None
    receipt: RecordingImportReceipt | None = None
    receipt_path: Path | None = None


# Backward-compatible aliases during refactor window.
RecordingAnalysisOptions = RecordingImportOptions
RecordingAnalysisResult = RecordingImportResult


EventLogger = Callable[[str], None]
RECORDING_IMPORT_CONFIG_SCHEMA_ID = "palette.recording_import_config.v1"


def _load_recording_manifest(recording_dir: Path) -> dict[str, object]:
    return load_strict_json_object(recording_dir / "recording_manifest.json")


def _manifest_text(manifest: dict[str, object], *keys: str) -> Optional[str]:
    nested_meta = manifest.get("meta")
    candidates: list[object] = []
    for key in keys:
        candidates.append(manifest.get(key))
        if isinstance(nested_meta, dict):
            candidates.append(nested_meta.get(key))
    for value in candidates:
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8", "ignore")
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _manifest_full_video(recording_dir: Path) -> Optional[Path]:
    manifest = _load_recording_manifest(recording_dir)
    video_streams = manifest.get("video_streams")
    if video_streams is None:
        return None
    if not isinstance(video_streams, Mapping):
        raise ValueError("manifest video_streams must be an object")
    streams = video_streams.get("streams")
    if not isinstance(streams, Mapping):
        raise ValueError("manifest video_streams.streams must be an object")
    full = streams.get("full")
    if not isinstance(full, Mapping):
        return None
    raw_path = full.get("video")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    candidate = Path(raw_path.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = recording_dir / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise ValueError(f"manifest full video is missing: {candidate}")
    return candidate


def _manifest_recording_layout(manifest: Mapping[str, Any]) -> str:
    if (
        "rolling_clip_streams" in manifest
        or manifest.get("source_layout") == "rolling_clips"
    ):
        if manifest.get("video_streams") is not None:
            raise ValueError(
                "current intake cannot declare both single-video and rolling streams"
            )
        if manifest.get("source_layout") != "rolling_clips" or not isinstance(
            manifest.get("rolling_clip_streams"), Mapping
        ):
            raise ValueError(
                "clipped intake requires explicit rolling_clip_streams and source_layout=rolling_clips"
            )
        return SOURCE_VIDEO_COLLECTION_LAYOUT
    return "single_video"


def _clipped_source_indexes(
    recording_dir: Path, manifest: Mapping[str, Any]
) -> dict[str, Path]:
    if _manifest_recording_layout(manifest) != SOURCE_VIDEO_COLLECTION_LAYOUT:
        raise ValueError("clipped source indexes require a declared clipped recording")
    rolling = manifest["rolling_clip_streams"]
    return {
        field: resolve_acquisition_manifest_file(
            recording_dir, rolling.get(field), label=field
        )
        for field in (
            "recording_clip_index",
            "recording_frame_index",
            "recording_frame_index_manifest",
        )
    }


def _producer_video_metadata(plan: RecordingAnalysisPlan) -> dict[str, Any]:
    """Return the organizer's producer-declared full-video fields, when present."""

    manifest = _load_recording_manifest(plan.recording_dir)
    video_streams = manifest.get("video_streams")
    if video_streams is None:
        return {}
    if not isinstance(video_streams, Mapping):
        raise ValueError("manifest video_streams must be an object")
    streams = video_streams.get("streams")
    if not isinstance(streams, Mapping):
        raise ValueError("manifest video_streams.streams must be an object")
    selected_key: str | None = None
    selected: Mapping[str, Any] | None = None
    wanted = plan.cam_video.expanduser().resolve()
    for key, candidate in streams.items():
        if not isinstance(key, str) or not key or not isinstance(candidate, Mapping):
            raise ValueError("manifest video stream declaration is malformed")
        raw_video = candidate.get("video")
        if isinstance(raw_video, str) and raw_video.strip():
            path = Path(raw_video)
            if not path.is_absolute():
                path = plan.recording_dir / path
            if path.expanduser().resolve() == wanted:
                if selected is not None:
                    raise ValueError("selected source video matches multiple manifest streams")
                selected_key, selected = key, candidate
    if selected is None or selected_key is None:
        raise ValueError("selected source video is not a declared manifest stream")
    if selected_key != "full":
        raise ValueError("selected source video must be the declared full-frame stream")
    source_prefix = f"recording_manifest.video_streams.streams.{selected_key}"
    producer: dict[str, Any] = {
        "_source": source_prefix,
        "total_frames": selected.get("frame_count"),
        "fps": selected.get("frame_rate"),
        "width": selected.get("width"),
        "height": selected.get("height"),
        "codec": selected.get("codec"),
    }
    return {key: value for key, value in producer.items() if value is not None}


def _stimulus_runs(zarr_path: Path) -> tuple[Any, Any] | None:
    try:
        root = zarr.open(str(zarr_path), mode="r")
    except Exception:
        return None
    analysis = root.get("analysis")
    if analysis is None:
        return None
    stim = analysis.get("stimulus_runs")
    if stim is None:
        return None
    return root, stim


def admitted_unified_native_run(zarr_path: Path) -> str | None:
    """Newest sealed unified reference run that is complete and openable."""

    found = _stimulus_runs(zarr_path)
    if found is None:
        return None
    root, stim = found
    for name in sorted(stim.group_keys(), reverse=True):
        run = stim.get(name)
        if run is not None and run.attrs.get("source_profile") == UNIFIED_H5_PROFILE and is_run_complete_in_parent(
            stim, run, legacy_default=False
        ):
            try:
                open_unified_source(root, run_name=name)
            except (UnifiedH5ContractError, KeyError, ValueError):
                continue
            return name
    return None


def stimulus_runs_present(zarr_path: Path) -> bool:
    found = _stimulus_runs(zarr_path)
    if found is None:
        return False
    _root, stim = found
    # Only the maintained completion contract can justify reuse. Historical
    # group presence is not an ingestion completion signal.
    if resolve_latest_complete_run_name(stim, legacy_default=False) is not None:
        return True
    # A sealed unified reference run is complete but deliberately not selector
    # eligible (no adapter yet), so it never becomes "latest". Its completion
    # and an openable reference still satisfy the intake contract.
    return admitted_unified_native_run(zarr_path) is not None


_REALTIME_RECORDS: dict[tuple[str, str], Optional[dict]] = {}


def realtime_products_record(recording_dir: Path, manifest: Mapping[str, Any]) -> Optional[dict]:
    """Orange realtime products validated for this recording (memoized per process).

    Preflight and archive writing both need it; the event logs are scanned once.
    """

    from fisheye.shared.acquisition_realtime_products import build_realtime_products_record

    key = (
        str(Path(recording_dir).resolve()),
        hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest(),
    )
    if key not in _REALTIME_RECORDS:
        _REALTIME_RECORDS[key] = build_realtime_products_record(Path(recording_dir), manifest)
    return _REALTIME_RECORDS[key]


def validate_recording_import_plan(
    plan: RecordingAnalysisPlan,
) -> tuple[dict[str, Any], SourceRecordingIdentity]:
    """Refuse unsupported source identity/selection before intake or replay."""

    manifest, identity = load_source_recording_identity(
        plan.recording_dir / "recording_manifest.json"
    )
    validate_recording_manifest_context(manifest)
    reason = preflight_gate_reason(plan.recording_dir)
    if reason is not None:
        raise ValueError(reason)
    layout = _manifest_recording_layout(manifest)
    if plan.recording_layout != layout:
        raise ValueError("recording plan layout differs from its manifest")
    if layout == SOURCE_VIDEO_COLLECTION_LAYOUT:
        if plan.cam_video is not None:
            raise ValueError(
                "clipped recording plans cannot use a single-video or first-clip stand-in"
            )
        _clipped_source_indexes(plan.recording_dir, manifest)
        validate_acquisition_video_stream_inventory(plan.recording_dir, manifest)
        declared_h5 = (
            resolve_acquisition_manifest_file(
                plan.recording_dir,
                manifest["h5_relative_path"],
                label="h5_relative_path",
            )
            if "h5_relative_path" in manifest
            else None
        )
        if (
            plan.h5_path.resolve() if plan.h5_path is not None else None
        ) != declared_h5:
            raise ValueError(
                "clipped H5 source differs from its explicit manifest binding"
            )
    else:
        if plan.cam_video is None:
            raise ValueError("single-video recording plan requires its source video")
        _producer_video_metadata(plan)
    require_transfer_v2_h5_is_unified(plan, manifest)
    # Orange's realtime-products declaration and event logs (refuses on contradiction).
    realtime_products_record(plan.recording_dir, manifest)
    try:
        plan.zarr_path.resolve().relative_to(plan.recording_dir.resolve())
    except ValueError as exc:
        raise SourceRecordingIdentityError(
            "analysis Zarr must be inside its recording directory"
        ) from exc
    if plan.zarr_path.exists():
        if (
            load_source_recording_identity_profile(plan.zarr_path)
            != SOURCE_RECORDING_IDENTITY_PROFILE
        ):
            raise SourceRecordingIdentityError("legacy intake is forbidden")
    return manifest, identity


def require_transfer_v2_h5_is_unified(
    plan: RecordingAnalysisPlan, manifest: Mapping[str, Any]
) -> None:
    """Refuse a sealed transfer-v2 parent whose H5 would take the legacy route.

    New transfer-v2 deliveries carry a sealed unified H5 or no H5 (intake
    single-writer decision 1, 2026-10-07). The organizer already refuses a
    legacy H5 while planning; this re-checks the organized parent before any
    analysis-Zarr write, so a legacy H5 can never reach the legacy stimulus or
    subject import through new intake. Full unified admission (receipt and
    byte digest) stays with the native importer. Parents without the
    transfer-v2 seal, and legacy H5 imports outside intake, are unaffected.
    """

    if plan.h5_path is None or not is_sealed_recording_manifest(manifest):
        return
    profile = stimulus_h5_unified_profile(plan.h5_path)
    if profile is None:
        raise ValueError(
            "legacy_h5_refused_for_transfer_v2: a new transfer-v2 recording needs "
            f"a sealed unified H5 or no H5; {plan.h5_path} declares no unified profile"
        )
    if profile != UNIFIED_H5_PROFILE:
        raise ValueError(f"unsupported_unified_h5_profile:{profile}")
    if (
        plan.finalization_receipt_path is None
        and _manifest_finalization_receipt(plan.recording_dir) is None
    ):
        raise ValueError(
            "unified_h5_requires_finalization_receipt: the transfer-v2 parent "
            "manifest declares no H5 finalization receipt"
        )


def ensure_analysis_archive(plan: RecordingAnalysisPlan) -> Optional[dict[str, object]]:
    archive_exists = plan.zarr_path.exists()
    # New intake never uses the historical unprofiled writer path, including
    # when a directory was pre-created. Validate before opening a write handle.
    manifest, identity = validate_recording_import_plan(plan)
    if archive_exists:
        existing = zarr.open_group(str(plan.zarr_path), mode="r", use_consolidated=False)
        conflicts = [
            field for field, value in identity.analysis_root_fields().items()
            if existing.attrs.get(field) != value
        ]
        context_attrs = manifest_context_attrs(manifest)
        conflicts.extend(
            field
            for field in ("recording_type", "recording_subtype", "behavior_mode")
            if existing.attrs.get(field) != context_attrs.get(field)
        )
        if conflicts:
            raise SourceRecordingIdentityError(
                "existing analysis root must match its current-profile manifest; "
                "legacy intake is forbidden: " + ", ".join(conflicts)
            )

    plan.zarr_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if archive_exists else "w"
    root = zarr.open_group(
        str(plan.zarr_path),
        mode=mode,
        zarr_format=3,
        use_consolidated=False,
    )
    attrs = dict(root.attrs)
    recording_id = identity.recording_id
    if not archive_exists:
        attrs[PALETTE_STORE_EPOCH_ATTR] = PALETTE_STORE_EPOCH_FAIL_CLOSED_COMPLETION
        attrs.update(identity.analysis_root_fields())
    attrs.setdefault("recording_name", _manifest_text(manifest, "recording_name") or recording_id)
    attrs.setdefault("recording_path", str(plan.recording_dir))
    for field, value in manifest_context_attrs(manifest).items():
        attrs.setdefault(field, value)
    attrs.setdefault("artifact_schema_id", "recording_analysis_v1")
    for key in (
        "camera_id",
        "rig_id",
        "arena_id",
        "canvas_name",
        "protocol_name",
        "protocol_name_from_definition",
        "dish_design",
        "genotype",
        "dpf_at_acquisition",
        "num_dishes",
        "fish_per_dish",
        "session_start_iso8601_utc",
    ):
        value = _manifest_text(manifest, key)
        if value:
            if key == "camera_id":
                existing = attrs.get(key)
                if existing not in (None, "", value):
                    raise ValueError(
                        "Existing archive camera_id conflicts with recording_manifest.json."
                    )
            attrs.setdefault(key, value)
    organizer_recording_id = _manifest_text(manifest, "organizer_recording_id")
    if organizer_recording_id:
        attrs.setdefault("organizer_recording_id", organizer_recording_id)
    if manifest:
        attrs.setdefault("recording_manifest_path", str(plan.recording_dir / "recording_manifest.json"))
    if plan.recording_layout == SOURCE_VIDEO_COLLECTION_LAYOUT:
        indexes = _clipped_source_indexes(plan.recording_dir, manifest)
        attrs.setdefault("source_layout", "rolling_clips")
        attrs.setdefault("source_frame_index_path", str(indexes["recording_frame_index"]))
        attrs.setdefault("source_recording_frame_index_path", str(indexes["recording_frame_index"]))
        # The registry projects datasets.source_frame_index_schema from this
        # attribute; take it from the manifest the index builder wrote.
        index_manifest = load_strict_json_object(indexes["recording_frame_index_manifest"])
        index_schema = index_manifest.get("frame_index_schema_version")
        if not isinstance(index_schema, str) or not index_schema.strip():
            raise ValueError("recording frame index manifest declares no frame_index_schema_version")
        attrs.setdefault("source_frame_index_schema", index_schema)
    else:
        assert plan.cam_video is not None
        attrs.setdefault("source_video", plan.cam_video.name)
        attrs.setdefault("source_video_path", str(plan.cam_video))
        attrs.setdefault("source_path", str(plan.cam_video))
    if plan.h5_path is None:
        attrs["experiment_context_status"] = "absent"
        attrs["experiment_context_source"] = "none"
        attrs["stimulus_runs_available"] = False
        attrs["experiment_context_status_detail"] = (
            "No H5/protocol source was provided; stimulus-dependent analyses are unavailable."
        )
    else:
        attrs["experiment_context_status"] = "present"
        attrs["experiment_context_source"] = "h5"
        attrs["source_h5"] = plan.h5_path.name
        attrs["source_h5_path"] = str(plan.h5_path)
        attrs.pop("experiment_context_status_detail", None)
    root.attrs.put(attrs)
    inventory = write_acquisition_video_stream_inventory(root, plan.recording_dir, manifest)
    record = realtime_products_record(plan.recording_dir, manifest)
    if record is not None:
        from fisheye.shared.acquisition_realtime_products import write_realtime_products_record

        write_realtime_products_record(root, record)
    return inventory


def apply_video_metadata(
    plan: RecordingAnalysisPlan,
    *,
    overwrite: bool,
    container_metadata: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Write the source video's metadata and publish its acquisition authority.

    ``container_metadata`` is for a single video only: the container reading
    the caller already judged the file by, written here in place of a second
    probe (``probe_video_metadata``). Without it nothing changes.
    """

    if plan.recording_layout == SOURCE_VIDEO_COLLECTION_LAYOUT:
        if container_metadata is not None:
            raise ValueError("container_metadata applies to a single source video only")
        return _apply_clipped_video_metadata(plan, overwrite=overwrite)
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    raw = root.get("raw_video")
    marked = ACQUISITION_AUTHORITY_STATUS_ATTR in root.attrs or (
        raw is not None and ACQUISITION_AUTHORITY_STATUS_ATTR in raw.attrs
    )
    authority_published = False
    if marked:
        publication = load_acquisition_authority_publication_status(root)
        authority_published = publication.status == ACQUISITION_AUTHORITY_PUBLISHED
    meta = probe_video_metadata(
        plan.cam_video,
        producer_metadata=_producer_video_metadata(plan),
        container_metadata=container_metadata,
    )
    updates = write_video_metadata(
        root,
        meta,
        overwrite=bool(overwrite or not authority_published),
        import_purpose="analysis",
        recording_path=plan.recording_dir,
    )
    authority = publish_external_video_acquisition_authority(root)
    h5_updates = _write_source_h5_fingerprint(root, plan.h5_path, overwrite=overwrite)
    return {
        "root_attrs_updated": len(updates.get("root", {})) + h5_updates["root_attrs_updated"],
        "raw_video_attrs_updated": len(updates.get("raw_video", {})) + h5_updates["raw_video_attrs_updated"],
        **authority,
    }


def _apply_clipped_video_metadata(
    plan: RecordingAnalysisPlan, *, overwrite: bool
) -> dict[str, object]:
    """Use the canonical collection owner; never the single-video metadata writer."""

    manifest, identity = validate_recording_import_plan(plan)
    indexes = _clipped_source_indexes(plan.recording_dir, manifest)
    metadata = build_clipped_video_collection_metadata(
        plan.recording_dir,
        clip_index_path=indexes["recording_clip_index"],
        frame_index_path=indexes["recording_frame_index"],
        frame_manifest_path=indexes["recording_frame_index_manifest"],
    )
    if metadata["camera_id"] != identity.camera_id:
        raise ValueError("clipped source camera differs from the recording manifest")
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    existing_metadata = root.attrs.get("source_video_metadata")
    if existing_metadata is not None and existing_metadata != metadata:
        raise ValueError(
            "existing clipped acquisition metadata differs from the current source; rebinding is forbidden"
        )
    if any(
        root.attrs.get(field) is not None
        for field in ("source_video", "source_video_path", "source_path")
    ):
        raise ValueError(
            "clipped source archive cannot retain single-video locator aliases"
        )
    raw = root.require_group("raw_video")
    if any(name in raw for name in ("images_full", "images_ds", "images_ds_rgb")):
        raise ValueError(
            "clipped metadata import cannot authorize preexisting materialized pixels"
        )
    root_updates = {
        "source_video_metadata": metadata,
        "has_raw_video": False,
        "raw_video_storage": "external_clips",
    }
    raw_updates = {
        "storage_mode": "external_clips",
        "has_images_full": False,
        "has_images_ds": False,
        "frame_index_source": indexes["recording_frame_index"]
        .relative_to(plan.recording_dir.resolve())
        .as_posix(),
    }
    root.attrs.update(root_updates)
    raw.attrs.update(raw_updates)
    authority = publish_clipped_video_collection_acquisition_authority(root)
    h5_updates = _write_source_h5_fingerprint(root, plan.h5_path, overwrite=overwrite)
    return {
        "root_attrs_updated": len(root_updates) + h5_updates["root_attrs_updated"],
        "raw_video_attrs_updated": len(raw_updates)
        + h5_updates["raw_video_attrs_updated"],
        **authority,
    }


def apply_acquisition_frame_clock(plan: RecordingAnalysisPlan) -> dict[str, object]:
    """Publish the full recording clock when Orange timing metadata exists."""

    root = zarr.open_group(str(plan.zarr_path), mode="r+", zarr_format=3, use_consolidated=False)
    camera_id = str(root.attrs.get("camera_id") or "").strip()
    if not camera_id:
        raise ValueError(
            "Acquisition frame-clock import requires camera_id recording context."
        )
    _ownership, frame = load_persisted_acquisition_camera_authority(
        root, expected_camera_id=camera_id,
    )
    if plan.recording_layout == SOURCE_VIDEO_COLLECTION_LAYOUT:
        resolved = publish_clipped_acquisition_frame_clock(
            root, recording_dir=plan.recording_dir, camera_id=camera_id,
            acquisition_record=frame.record,
        )
    else:
        resolved = import_acquisition_frame_clock(
            root, recording_dir=plan.recording_dir, camera_id=camera_id,
            video_path=plan.cam_video,
            expected_frame_count=frame.record.source_total_frames,
        )
    if resolved is None:
        return {
            "available": False,
            "status": "unavailable_no_camera_clock_source",
        }
    return {
        "available": True,
        "status": "complete",
        "run_name": resolved.run_name,
        "group_path": resolved.group_path,
        "record_sha256": resolved.record_sha256,
        "row_count": resolved.row_count,
        "camera_id": resolved.camera_id,
    }


def _set_attr_if_needed(attrs: object, key: str, value: object, *, overwrite: bool) -> bool:
    if value is None:
        return False
    try:
        current = attrs.get(key)  # type: ignore[attr-defined]
    except Exception:
        current = None
    if overwrite or current in (None, ""):
        attrs[key] = value  # type: ignore[index]
        return True
    return False


def _write_source_h5_fingerprint(
    root: zarr.Group,
    h5_path: Path | None,
    *,
    overwrite: bool,
) -> dict[str, int]:
    if h5_path is None:
        return {"root_attrs_updated": 0, "raw_video_attrs_updated": 0}
    raw = root.require_group("raw_video")
    payload = {
        "source_h5": h5_path.name,
        "source_h5_path": str(h5_path),
        **optional_source_stat_fingerprint_attrs(h5_path, attr_prefix="source_h5"),
    }
    root_updated = 0
    raw_updated = 0
    for key, value in payload.items():
        if _set_attr_if_needed(root.attrs, key, value, overwrite=overwrite):
            root_updated += 1
        if _set_attr_if_needed(raw.attrs, key, value, overwrite=overwrite):
            raw_updated += 1
    return {"root_attrs_updated": root_updated, "raw_video_attrs_updated": raw_updated}


def import_experiment_setup(plan: RecordingAnalysisPlan) -> Optional[dict[str, Any]]:
    """Publish canonical subject metadata and experiment setup from the H5."""

    if plan.h5_path is None:
        return None
    subject_metadata = read_h5_subject_metadata(plan.h5_path)
    if not subject_metadata:
        return None
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    return _publish_subject_and_setup(
        root, subject_metadata, source_h5_path=plan.h5_path, translator="h5_attributes"
    )


def import_zebrobot_subject_reference(
    plan: RecordingAnalysisPlan, *, fetch=None
) -> Optional[dict[str, Any]]:
    """Resolve Orange's sealed Zebrobot reference for this parent at intake.

    A declared absence is recorded on the archive root; a collected reference
    is fetched, verified and published as subject metadata only when no subject
    record exists or the existing one is a declared absence. Any other record
    (an H5 one, with or without a dish) stays authoritative; Orange is then a
    cross-check: a differing ``dish_uuid`` refuses. ``ZebrobotUnavailable``
    propagates so the import fails and can be retried, never finalized empty.
    """

    manifest = _load_recording_manifest(plan.recording_dir)
    reference = manifest.get("zebrobot_subject_reference")
    if reference is None:
        return None
    resolved = resolve_subject_reference(
        reference,
        camera=str(manifest.get("camera_id")),
        **({"fetch": fetch} if fetch is not None else {}),
    )
    declaration = _start_declaration(plan.recording_dir, manifest, reference)
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    if declaration is not None:
        root.attrs["orange_start_declaration"] = declaration
    # Orange's declared reference status, distinct from whether subject metadata
    # exists: a stimulus session's subject record comes from the Citrus H5.
    root.attrs["orange_subject_reference_status"] = resolved.status
    root.attrs["orange_subject_reference_reason"] = resolved.reason
    try:
        existing = resolve_subject_metadata(root, allow_legacy=False)
    except MissingSubjectMetadataError:
        existing = None
    if resolved.status != "collected":
        if existing is None:  # a declared absence is recorded, never filled in
            publish_subject_metadata(
                root,
                {"subject_lookup_status": resolved.status, "subject_lookup_reason": resolved.reason},
                source_artifact=resolved.source,
                translator="declared_absence",
            )
        return {"status": resolved.status, "reason": resolved.reason}
    if existing is not None and existing.record.get("subject_translator") != "declared_absence":
        # A declared subject record is authoritative, with or without a dish
        # (a legacy or pre-contract H5 can carry ids and subject_count only).
        # Orange is a cross-check when there is a dish to compare.
        if existing.subject.get("dish_uuid") or existing.subject.get("dish_id"):
            origin = _orange_reference_origin(plan.recording_dir, manifest, reference)
            checked = _cross_check_h5_subject(
                existing.subject, resolved.metadata, origin=origin["orange_reference_origin"]
            )
            root.attrs["orange_subject_reference_origin"] = origin
            if "dish_disagreement" in checked:
                root.attrs["orange_subject_reference_dish_disagreement"] = checked["dish_disagreement"]
            return {"status": "collected", "published": False, **checked, **origin,
                    **resolved.source}
        return {"status": "collected", "published": False, "cross_checked": None,
                **resolved.source}
    # No subject record, or a declared absence (a Citrus v3 session without a
    # dish): Orange's reference supplies the subject.
    if "subject_count" in resolved.metadata:
        setup = _publish_subject_and_setup(
            root, resolved.metadata, source_artifact=resolved.source,
            translator="orange_reference",
        )
        return {"status": "collected", "published": True,
                "experiment_setup": True, **setup, **resolved.source}
    authority = publish_subject_metadata(
        root, resolved.metadata, source_artifact=resolved.source, translator="orange_reference",
    )
    root.attrs["experiment_setup_status"] = "subject_count_not_declared"
    return {"status": "collected", "published": True, "experiment_setup": False,
            "subject_metadata_run": authority.run_name, **resolved.source}


ORANGE_REFERENCE_FROM_APP_CONFIG_DEFAULT = "app_config_default"
# Orange reference versions whose GUI could set only a rig-wide default dish.
# A later version records per-entry provenance, so every entry must agree again.
_DEFAULT_PLACEHOLDER_REFERENCE_VERSIONS = frozenset({2})
# Written by Orange GUI recordings from 3b9a754 on, with the per-camera panel.
ORANGE_SUBJECT_CONFIRMATION = "subject_confirmation.json"
ORANGE_SUBJECT_CONFIRMATION_SCHEMA_ID = "orange.recording_subject_confirmation"
# confirmed_by -> origin label. "gui_operator": a person pressed Confirm in the
# Subject panel (always, for schema v1). "local_control" (v2, Orange 8d8ef2d+):
# a remote start whose request carried its own per-camera declaration.
# "run_spec" (v2, Orange 86d02fc+): a headless orange_client start whose
# experiment spec carries fixed.declaration.
_CONFIRMATION_ORIGINS = {"gui_operator": "operator_confirmed",
                         "local_control": "local_control_declared",
                         "run_spec": "spec_declared"}
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_RUN_STAMP = re.compile(r"[0-9]{8}_[0-9]{6}")


def sealed_empty_background_inputs(
    recording_dir: Path,
) -> Optional[tuple[Path, str, Mapping[str, Any]]]:
    """Where a parent's sealed empty-dish capture is read from, or None.

    Returns the acquisition folder, the parent's camera serial and the sealed
    start snapshot (digest re-checked against the sealed inventory). None means
    the recording was sealed without a start snapshot and predates the capture.
    """

    from fisheye.shared.acquisition_realtime_products import sealed_parent_files

    manifest = _load_recording_manifest(recording_dir)
    item = (sealed_parent_files(manifest) or {}).get("recording_snapshot_start.json")
    if item is None:
        return None
    snapshot, _ = _sealed_json(recording_dir, item, name="recording_snapshot_start.json")
    if not isinstance(snapshot, Mapping):
        return None
    return (
        (Path(recording_dir) / item["relative_path"]).parent,
        str(manifest.get("camera_id")),
        snapshot,
    )


def import_empty_background(plan: RecordingAnalysisPlan) -> Optional[dict[str, Any]]:
    """Store Orange's sealed empty-dish background as this parent's background run.

    A recording without a sealed start snapshot predates the capture and is
    left untouched. The record is also written to the archive root. A capture
    that breaks its contract is recorded as refused and does not fail the import.
    """

    from fisheye.preprocessing.orange_empty_background_import import (
        import_orange_empty_background,
    )

    inputs = sealed_empty_background_inputs(plan.recording_dir)
    if inputs is None:
        return None
    acquisition_dir, camera_serial, snapshot = inputs
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    return import_orange_empty_background(
        root,
        acquisition_dir=acquisition_dir,
        camera_serial=camera_serial,
        start_snapshot=snapshot,
    )


def import_video_keyframe_median_background(plan: RecordingAnalysisPlan) -> Optional[dict[str, Any]]:
    """Store a background computed from the recording's own full-frame video.

    The median of keyframes spread over the whole recording, at the native
    raster and at 640 x 640. A recording without an external-recorder video and
    keyframe list is left untouched. Written after Orange's empty-dish capture,
    so it is the run ``latest`` selects.
    """

    from fisheye.preprocessing.video_keyframe_median_background import (
        full_frame_video_inputs,
        import_recording_background,
    )

    if full_frame_video_inputs(plan.recording_dir) is None:
        return None
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    return import_recording_background(root, plan.recording_dir, zarr_path=plan.zarr_path)


def _sealed_spec_copy(recording_dir: Path, sealed: Mapping[str, dict], requester: Mapping[str, Any]) -> str | None:
    """The organized path of the sealed run_spec copy, or None if it is not proven.

    Orange copies the spec bytes it ran to ``run_spec/<spec_sha256>.json`` in
    the recording folder; the sealer's inventory covers it, so it is the
    authority for ``spec_sha256`` (Jeremy, 2026-11-14).
    """

    sha = requester["spec_sha256"]
    source_path = f"run_spec/{sha}.json"
    item = sealed.get(source_path)
    if requester.get("spec_copy_relative_path") != source_path or item is None or item["sha256"] != sha:
        return None
    path = Path(recording_dir) / item["relative_path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha or len(data) != item["size_bytes"]:
        raise ValueError(f"{source_path} differs from the sealed inventory: {path}")
    return item["relative_path"]


def _declaring_requester(
    confirmed_by: str, requester: Mapping[str, Any], *, recording_dir: Path, sealed: Mapping[str, dict]
) -> dict[str, Any] | None:
    """Recorded requester fields for a declared start, or None if malformed."""

    def nullable_str(value: Any) -> bool:
        return isinstance(value, (str, type(None)))

    if confirmed_by == "local_control":
        peer = requester.get("peer")
        if requester.get("transport") != "local_control_socket" or not (
            peer is None or (isinstance(peer, Mapping) and "user" in peer and nullable_str(peer["user"]))
        ):
            return None
        # peer.user is the OS account that sent it (null when the uid has no
        # passwd entry); peer itself is null when the kernel reported none
        # (agent-contracts #138: Orange cb4b65ee does not refuse that start).
        recorded = {"orange_requester_user": None if peer is None else peer["user"]}
        # agent-contracts #142 R6: a local_control orchard start has no run_spec
        # copy; the sealed run_plan/ copies and this requester bind it, so the
        # requester is recorded as provenance (claims, except SO_PEERCRED).
        for field in ("uid", "gid", "pid"):
            recorded[f"orange_requester_{field}"] = None if peer is None else peer.get(field)
        for field in ("request_id", "operation_id", "command_source", "received_at_utc"):
            recorded[f"orange_{field}"] = requester.get(field)
        return recorded
    stamp = requester.get("run_stamp")
    sha = requester.get("spec_sha256")
    if (requester.get("transport") != "run_spec"
            or not isinstance(requester.get("spec_path"), str)
            or not (isinstance(sha, str) and _SHA256_HEX.fullmatch(sha))
            or not (stamp is None or (isinstance(stamp, str) and _RUN_STAMP.fullmatch(stamp)))
            or not isinstance(requester.get("experiment_id"), str)
            or "user" not in requester or not nullable_str(requester["user"])):
        return None
    spec_copy = _sealed_spec_copy(recording_dir, sealed, requester)
    if spec_copy is None:
        return None
    # spec_path names the experiment_specs/ file orange_client read (provenance);
    # the sealed copy proves spec_sha256.
    return {
        "orange_requester_user": requester["user"],
        "orange_spec_path": requester["spec_path"],
        "orange_spec_sha256": sha,
        "orange_spec_copy_path": spec_copy,
        "orange_run_stamp": stamp,
        "orange_experiment_id": requester["experiment_id"],
    }


def _sealed_bytes(recording_dir: Path, item: Mapping[str, Any], *, name: str) -> tuple[bytes, str]:
    path = Path(recording_dir) / item["relative_path"]
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != item["sha256"] or len(data) != item["size_bytes"]:
        raise ValueError(f"{name} differs from the sealed inventory: {path}")
    return data, digest


def _sealed_json(recording_dir: Path, item: Mapping[str, Any], *, name: str) -> tuple[Any, str]:
    data, digest = _sealed_bytes(recording_dir, item, name=name)
    return json.loads(data), digest


def _subject_confirmation_origin(recording_dir: Path, sealed: Mapping[str, dict]) -> dict[str, Any]:
    """Origin of a sealed ``subject_confirmation.json``: who confirmed, and how.

    Either way each camera's reference is a per-camera claim, so the caller's
    strict cross-check is unchanged; only the recorded label differs.
    """

    data, digest = _sealed_bytes(
        recording_dir, sealed[ORANGE_SUBJECT_CONFIRMATION], name=ORANGE_SUBJECT_CONFIRMATION
    )
    confirmation = json.loads(data)
    if not isinstance(confirmation, Mapping) or (
        confirmation.get("schema_id") != ORANGE_SUBJECT_CONFIRMATION_SCHEMA_ID
    ):
        raise ValueError(f"{ORANGE_SUBJECT_CONFIRMATION} is not {ORANGE_SUBJECT_CONFIRMATION_SCHEMA_ID}")
    version = confirmation.get("schema_version")
    confirmed_by = confirmation.get("confirmed_by")
    allowed = {1: {"gui_operator"}, 2: set(_CONFIRMATION_ORIGINS)}.get(version)
    if allowed is None or confirmed_by not in allowed:
        raise ValueError(
            f"{ORANGE_SUBJECT_CONFIRMATION}: unsupported schema_version {version!r} "
            f"or confirmed_by {confirmed_by!r}"
        )
    if version == 2:
        # agent-contracts #138: the pinned schemas and rules T1, R1-R3, R5, C1-C3.
        validate_confirmation_v2(parse_document(data, label=ORANGE_SUBJECT_CONFIRMATION))
    origin = {
        "orange_reference_origin": _CONFIRMATION_ORIGINS[confirmed_by],
        "orange_confirmed_by": confirmed_by,
        "orange_subject_confirmation_sha256": digest,
    }
    if confirmed_by != "gui_operator":
        declaration = confirmation.get("declaration")
        requester = confirmation.get("requester")
        recorded = _declaring_requester(
            confirmed_by, requester if isinstance(requester, Mapping) else {},
            recording_dir=recording_dir, sealed=sealed,
        )
        if not (isinstance(declaration, Mapping)
                and isinstance(declaration.get("declared_by"), str) and recorded is not None):
            raise ValueError(
                f"{ORANGE_SUBJECT_CONFIRMATION}: a {confirmed_by} confirmation needs "
                "declaration.declared_by and a well-formed requester"
            )
        # declared_by is the declaration's claim, not a verified identity.
        origin["orange_declared_by"] = declaration["declared_by"]
        origin.update(recorded)
    if version == 2:
        def read_sealed(source_path: str) -> bytes | None:
            item = sealed.get(source_path)
            return None if item is None else _sealed_bytes(recording_dir, item, name=source_path)[0]

        # The sealed run_spec and run_plan/ copies the declaration names; its
        # source is recorded verbatim as a claim.
        origin.update(check_declared_files(confirmation, read_sealed))
    return origin


def _start_declaration(
    recording_dir: Path, manifest: Mapping[str, Any], reference: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The sealed ``subject_confirmation.json`` for this parent, checked and
    recorded whatever the camera's reference status, or None without one.

    A v2 declaration's stated blank (``{"blank": true}``) must be this camera's
    ``not_collected`` / ``declared_blank`` reference and nothing else must be;
    the confirmation's ``cameras`` view cannot tell a blank from undeclared.
    """

    from fisheye.shared.acquisition_realtime_products import sealed_parent_files

    sealed = sealed_parent_files(manifest) or {}
    if ORANGE_SUBJECT_CONFIRMATION not in sealed:
        return None
    origin = _subject_confirmation_origin(recording_dir, sealed)
    confirmation, _ = _sealed_json(
        recording_dir, sealed[ORANGE_SUBJECT_CONFIRMATION], name=ORANGE_SUBJECT_CONFIRMATION
    )
    if confirmation.get("schema_version") == 2:
        camera = str(manifest.get("camera_id") or "")
        if camera not in confirmation["cameras"]:
            raise ValueError(f"{ORANGE_SUBJECT_CONFIRMATION}: camera {camera!r} is not confirmed")
        declared_blank = reference.get("reason") == "declared_blank"
        if stated_blank(confirmation, camera) != declared_blank:
            raise ValueError(
                f"{ORANGE_SUBJECT_CONFIRMATION}: camera {camera!r} stated blank "
                f"{stated_blank(confirmation, camera)} but its reference reason is "
                f"{reference.get('reason')!r}"
            )
    return origin


def _orange_reference_origin(
    recording_dir: Path, manifest: Mapping[str, Any], reference: Mapping[str, Any]
) -> dict[str, Any]:
    """Whether Orange's reference for this camera came from its app_config default.

    Orange resolves ``recording.subject_references`` per camera: an entry under
    ``cameras.<serial>`` wins, otherwise ``default``. Before per-entry
    provenance (reference v2), the GUI edited only the default, so a default is
    a rig-wide configuration placeholder, not an observation of this arena.
    That is proven only from the sealed ``recording_snapshot_start.json``
    (digest re-checked against the sealed inventory): the loaded app_config has
    no entry for this camera, its default names the reference's ``dish_id``,
    and the start snapshot's own reference for the camera equals the manifest's.
    A sealed ``subject_confirmation.json`` means each camera's dish was
    confirmed in the panel or declared by a remote start, so nothing is a
    placeholder. Anything else keeps the strict cross-check.
    """

    from fisheye.shared.acquisition_realtime_products import sealed_parent_files

    unproven = {"orange_reference_origin": "unproven"}
    if reference.get("schema_version") not in _DEFAULT_PLACEHOLDER_REFERENCE_VERSIONS:
        return unproven
    camera = str(manifest.get("camera_id") or "")
    sealed = sealed_parent_files(manifest) or {}
    if ORANGE_SUBJECT_CONFIRMATION in sealed:
        # Orange 3b9a754+: every camera's dish was confirmed or declared at
        # start (a blank camera row deliberately follows the default), so it
        # is an observation that must agree.
        return _subject_confirmation_origin(recording_dir, sealed)
    item = sealed.get("recording_snapshot_start.json")
    if item is None:
        return unproven
    snapshot, _ = _sealed_json(recording_dir, item, name="recording_snapshot_start.json")
    session = snapshot.get("session") if isinstance(snapshot.get("session"), Mapping) else {}
    declared = (session.get("subject_references") or {}).get(camera)
    if declared is not None and declared != reference:
        return unproven
    app_config = (session.get("effective_configuration") or {}).get("app_config") or {}
    if app_config.get("status") != "loaded":
        return unproven
    configured = ((app_config.get("contents") or {}).get("recording") or {}).get("subject_references")
    if not isinstance(configured, Mapping):
        return unproven
    cameras = configured.get("cameras") or {}
    default = configured.get("default")
    dish = reference.get("dish") if isinstance(reference.get("dish"), Mapping) else {}
    if (
        camera in cameras
        or not isinstance(default, Mapping)
        or default.get("dish_id") != dish.get("dish_id")
    ):
        return unproven
    return {
        "orange_reference_origin": ORANGE_REFERENCE_FROM_APP_CONFIG_DEFAULT,
        "orange_app_config_sha256": _orange_app_config_sha256_token(app_config.get("sha256")),
    }


def _orange_app_config_sha256_token(value: Any) -> Optional[str]:
    """Orange's app_config digest as a ``sha256:<64 hex>`` token, or None.

    Orange start snapshots before 2026-11-17 record a bare 64-hex digest and
    later ones a ``sha256:`` token; both name the same bytes, so Palette stores
    one form. Anything else is recorded as unknown rather than guessed at.
    """

    from fisheye.shared.canonical_onnx_model_manifest import sha256_token

    if not isinstance(value, str):
        return None
    try:
        return sha256_token(value)
    except ValueError:
        return None


def _cross_check_h5_subject(
    h5: Mapping[str, Any], orange: Mapping[str, Any], *, origin: str = "unproven"
) -> dict[str, Any]:
    """Orange's reference against the H5 subject (authoritative for bound sessions).

    The dish must match: ``dish_uuid`` when the H5 has one, else the declared
    ``dish_id`` (a Citrus lookup can fail and still record it). Sex and
    genotype must match too, unless MetaZebrobot shows the dish was edited
    since recording (then Orange's intake copy may legitimately differ).
    A reference proven to be Orange's v2 app_config default is a placeholder:
    a differing dish is returned as a recorded disagreement, not refused, and
    its biology is not compared (it describes another dish).
    """

    if h5.get("dish_uuid"):
        field = "dish_uuid"
    else:
        field = "dish_id"
    if str(h5[field]) != str(orange.get(field)):
        if origin == ORANGE_REFERENCE_FROM_APP_CONFIG_DEFAULT:
            return {
                "cross_checked": field,
                "dish_disagreement": {
                    "field": field,
                    "h5": str(h5[field]),
                    "orange": None if orange.get(field) is None else str(orange.get(field)),
                    "orange_dish_id": orange.get("dish_id"),
                    "resolution": "h5_authoritative_orange_reference_is_app_config_default",
                },
            }
        raise ValueError(
            f"zebrobot_dish_mismatch: Orange declared {field} "
            f"{orange.get(field)!r} but the H5 records {h5[field]!r}"
        )
    canonical = from_orange_reference(orange)
    differing = [
        name for name in ("sex", "genotype")
        if h5.get(name) and canonical.get(name) and h5[name] != canonical[name]
    ]
    if differing and not orange.get("dish_changed_since_recording"):
        raise ValueError(
            "zebrobot_subject_mismatch: "
            + ", ".join(f"{name} H5={h5[name]!r} Zebrobot={canonical[name]!r}" for name in differing)
            + " for an unchanged dish"
        )
    return {"cross_checked": field, "biology_differs_after_dish_edit": differing}


def require_unified_source_matches_recording(
    plan: RecordingAnalysisPlan, run_name: str
) -> None:
    """Refuse a unified H5 whose acquisition binding names another recording.

    The recording's identity (Orange acquisition session, camera serial) comes
    from transfer intake; the H5's comes from its validated acquisition
    binding. Both must agree, or the stimulus data belongs to someone else.
    """

    root = zarr.open_group(str(plan.zarr_path), mode="r", use_consolidated=False)
    admission = open_unified_source(
        zarr.open_group(str(plan.zarr_path), mode="r", use_consolidated=True),
        run_name=run_name,
    ).admission
    recording = (root.attrs.get("session_uuid"), root.attrs.get("camera_id"))
    bound = (admission.get("recording_id"), admission.get("camera_serial"))
    if recording != bound:
        raise ValueError(
            "unified_h5_recording_mismatch: recording (session, camera)="
            f"{recording!r} but the H5 is bound to {bound!r}"
        )


def project_unified_subject_metadata(
    plan: RecordingAnalysisPlan, run_name: str
) -> Optional[dict[str, Any]]:
    """Publish subject metadata and setup from an admitted unified source.

    Reads ``/metadata/subject`` through the sealed reference's verified
    attribute snapshot (not by reopening the raw H5 unchecked) and publishes it through the same subject/setup owners as legacy import,
    to the same locations. Missing fields such as ``subject_count`` refuse;
    nothing is inferred. ``subject_id`` is the Citrus-local identity in
    snapshot v3 and the MetaZebrobot fish UUID for a v4 individual; legacy
    ``fish_id`` is its alias, and a source carrying both refuses.
    """

    read_root = zarr.open_group(str(plan.zarr_path), mode="r", use_consolidated=True)
    source_reader = open_unified_source(read_root, run_name=run_name)
    run_path = f"analysis/stimulus_runs/{run_name}"
    try:
        descriptors = source_reader.typed_attributes("/metadata/subject")
    except UnifiedH5ContractError:
        # No /metadata/subject node was admitted: absent, as in legacy.
        descriptors = {}
    attributes = subject_attributes(descriptors)
    try:
        snapshot = source_reader.read_json(CITRUS_SNAPSHOT_PATH)
    except UnifiedH5ContractError as exc:
        if "unified_dataset_not_admitted" not in str(exc):
            raise
        snapshot = None
    snapshot_admission = admit_subject_snapshot(snapshot, attributes)
    if snapshot_admission.get("citrus_snapshot_schema_version") == 4:
        check_usage_link_recording_ref(snapshot, **_sealed_recording_refs(source_reader))
    if snapshot_admission["citrus_snapshot_status"] == "admitted" and "subject_type" not in attributes:
        # v3/v4 write /metadata/subject in every session; with no dish declared it
        # holds only lookup statuses (declared absence). A v4 dish_group declares
        # a dish and a count but no subject_id, so it is not an absence. Publish them as a
        # statuses-only record with no experiment setup; an Orange reference for
        # the camera can still supply the dish (import_zebrobot_subject_reference).
        root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
        publish_subject_metadata(
            root, attributes, translator="declared_absence",
            source_artifact={**snapshot_admission, "kind": "unified_native_subject_metadata",
                             "group_path": "/metadata/subject", "native_run_path": run_path,
                             "unified_reference_sha256": str(source_reader.reference_sha256),
                             "source_profile": UNIFIED_H5_PROFILE},
        )
        return None
    member_fish_ids = _snapshot_member_fish_ids(snapshot, snapshot_admission)
    if member_fish_ids:
        # The members are snapshot-only (no attr carries them). Publish them
        # with the subject so intake can refuse one fish in two arenas and
        # consumers can key a group's recordings on its fish.
        attributes = {**attributes, "member_fish_ids": member_fish_ids}
        snapshot_admission = {
            **snapshot_admission,
            "member_fish_ids_source": f"{CITRUS_SNAPSHOT_PATH}#members",
        }
    subject_metadata = normalize_subject_metadata(attributes)
    if not subject_metadata:
        return None
    source = {
        **snapshot_admission,
        "kind": "unified_native_subject_metadata",
        "group_path": "/metadata/subject",
        "count_field": "subject_count",
        "native_run_path": run_path,
        "unified_reference_sha256": str(source_reader.reference_sha256),
        "source_profile": UNIFIED_H5_PROFILE,
    }
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    return _publish_subject_and_setup(
        root, subject_metadata, source_artifact=source, translator="h5_attributes"
    )


def _snapshot_member_fish_ids(
    snapshot: Any, snapshot_admission: Mapping[str, Any]
) -> list[str]:
    """Sorted member fish ids of an admitted snapshot v4 dish group, else ``[]``.

    Admission has already checked the list (schema, no repeat, and a non-empty
    list naming exactly ``subject_count`` fish), so nothing is re-judged here.
    """

    if (
        snapshot_admission.get("citrus_snapshot_status") != "admitted"
        or snapshot_admission.get("citrus_snapshot_schema_version") != 4
        or not isinstance(snapshot, Mapping)
    ):
        return []
    return sorted(str(member["mzb_fish_id"]) for member in snapshot.get("members") or [])


def _sealed_recording_refs(source_reader: Any) -> dict[str, Optional[str]]:
    """The file's own recording refs: its bound observation context (from the
    digest-covered association claims; None when unbound) and Citrus session."""

    claims_path = unified_contract("experimental_h5_identity_claims_v1.json")["component"]["claims_path"]
    try:
        claims = source_reader.read_json(claims_path)
    except UnifiedH5ContractError as exc:
        if "unified_dataset_not_admitted" not in str(exc):
            raise
        claims = None
    session = source_reader.typed_attributes("/metadata/session")
    uuid = session.get("session_uuid")
    return {
        "observation_context_id": None if claims is None else claims.get("observation_context_id"),
        "session_uuid": None if uuid is None else string_attributes({"session_uuid": uuid})["session_uuid"],
    }


def _publish_subject_and_setup(
    root: Any,
    subject_metadata: Mapping[str, Any],
    *,
    source_h5_path: Path | None = None,
    source_artifact: Mapping[str, Any] | None = None,
    translator: str | None = None,
) -> dict[str, Any]:
    subject_authority = publish_subject_metadata(
        root,
        subject_metadata,
        source_h5_path=source_h5_path,
        source_artifact=source_artifact,
        translator=translator,
    )
    record = build_experiment_setup_record(
        subject_metadata,
        source_h5_path=source_h5_path,
        source=source_artifact,
        subject_metadata_sha256=subject_authority.record_sha256,
        subject_metadata_ref=subject_authority.group_path,
    )
    resolved = publish_experiment_setup(
        root,
        record,
        source_h5_path=source_h5_path,
        source_artifact=source_artifact,
    )
    return {
        "run_name": resolved.run_name,
        "group_path": resolved.group_path,
        "record_sha256": resolved.record_sha256,
        "expected_subject_count": resolved.expected_subject_count,
        "assigned_subject_count": resolved.assigned_subject_count,
        "subject_metadata_run": subject_authority.run_name,
        "subject_metadata_path": subject_authority.group_path,
        "subject_metadata_sha256": subject_authority.record_sha256,
    }


def _log(logger: Optional[Callable[..., None]], event: str, **fields: object) -> None:
    if logger is not None:
        logger(event, **fields)


def _mint_recording_import_receipt(
    plan: RecordingAnalysisPlan,
    opts: RecordingImportOptions,
    acquisition_authority: Mapping[str, object],
    *,
    producer_code: Mapping[str, object],
) -> tuple[RecordingImportReceipt, Path]:
    """Mint the small import witness after every publication step succeeds."""

    identity_claim = collect_regular_source_recording_identity(plan.zarr_path)
    if collect_regular_source_recording_identity(plan.zarr_path) != identity_claim:
        raise SourceRecordingIdentityError(
            "source-recording identity changed while the receipt was minted"
        )
    code = _clean_importer_code_identity()
    if code != dict(producer_code):
        raise ValueError(
            "Palette producer identity changed during recording import"
        )
    config = {
        "schema_id": RECORDING_IMPORT_CONFIG_SCHEMA_ID,
        "import_video_metadata": opts.import_video_metadata,
        "video_metadata_overwrite": opts.video_metadata_overwrite,
        "import_stimulus": opts.import_stimulus,
        "stimulus_always": opts.stimulus_always,
        "stimulus_run_name": opts.stimulus_run_name,
        "stimulus_overwrite": opts.stimulus_overwrite,
        "stimulus_quiet": opts.stimulus_quiet,
        "allow_preflight_failures": False,  # Reserved v1 digest field; overrides are forbidden.
        "stimulus_metadata_and_calibration_only": (
            opts.stimulus_metadata_and_calibration_only
        ),
    }
    try:
        target_relative_path = plan.zarr_path.resolve().relative_to(
            plan.recording_dir.resolve()
        ).as_posix()
    except ValueError as exc:
        raise ValueError("analysis Zarr must be inside its recording directory") from exc
    receipt = RecordingImportReceipt.create(
        producer_id=CURRENT_RECORDING_IMPORT_PRODUCER_ID,
        producer_git_sha=code.get("git_sha"),
        producer_git_dirty=code.get("git_dirty"),
        config_sha256=canonical_json_sha256(config),
        target_relative_path=target_relative_path,
        identity_claim=identity_claim,
        acquisition_ownership_ref=acquisition_authority.get(
            "ownership_record_ref"
        ),
        acquisition_ownership_sha256=acquisition_authority.get(
            "ownership_record_sha256"
        ),
        acquisition_frame_ref=acquisition_authority.get("frame_record_ref"),
        acquisition_frame_sha256=acquisition_authority.get(
            "frame_record_sha256"
        ),
    )
    return receipt, publish_recording_import_receipt(plan.zarr_path, receipt)


def _clean_importer_code_identity() -> dict[str, object]:
    code = git_identity(cwd=Path(__file__).resolve().parents[3])
    sha = code.get("git_sha")
    if (
        type(sha) is not str
        or len(sha) != 40
        or any(char not in "0123456789abcdef" for char in sha)
        or code.get("git_dirty") is not False
    ):
        raise ValueError(
            "current recording imports require a clean commit-pinned Palette checkout"
        )
    return {"git_sha": sha, "git_dirty": False}


def _consolidate_current_source_publication(
    plan: RecordingAnalysisPlan,
    *,
    crop_ledger_sha256: str | None,
) -> None:
    """Publish and verify one current source archive's metadata generation."""

    consolidate_metadata_capture_expected_warnings(plan.zarr_path)
    consolidated = zarr.open_group(
        str(plan.zarr_path),
        mode="r",
        use_consolidated=True,
    )
    _manifest, manifest_identity = load_source_recording_identity(
        plan.recording_dir / "recording_manifest.json"
    )
    root_attributes = dict(consolidated.attrs)
    consolidated_identity = SourceRecordingIdentity.from_mapping(root_attributes)
    if consolidated_identity != manifest_identity:
        raise SourceRecordingIdentityError(
            "consolidated source identity differs from the recording manifest"
        )
    for field, expected in SOURCE_ANALYSIS_CLASSIFICATION.items():
        if root_attributes.get(field) != expected:
            raise SourceRecordingIdentityError(
                f"consolidated source root requires exact {field}={expected!r}"
            )
    if crop_ledger_sha256 is not None:
        validate_current_acquisition_crop_stream_ledger(
            consolidated,
            expected_record_sha256=crop_ledger_sha256,
        )


def _stimulus_import_lease_fds() -> tuple[int, ...]:
    """Keep an explicitly inherited workflow lease alive in the stimulus writer."""
    variable = "PALETTE_RECORDING_IMPORT_LEASE_FD"
    value = os.environ.get(variable)
    if value is None:
        return ()
    if not value or not value.isascii() or not value.isdecimal():
        raise ValueError(f"{variable} must be a decimal nonnegative file descriptor")
    try:
        descriptor = int(value)
        metadata = os.fstat(descriptor)
    except (OSError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{variable} must name an open regular-file descriptor"
        ) from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{variable} must name an open regular-file descriptor")
    return (descriptor,)


def stimulus_h5_unified_profile(h5_path: Path | None) -> str | None:
    """Unified artifact profile declared by the stimulus H5, or None for legacy.

    An absent or unreadable file is left to the importer, which re-detects a
    unified H5 itself and refuses it without an explicit profile.
    """

    if h5_path is None or not Path(h5_path).is_file():
        return None
    try:
        with h5py.File(h5_path, "r") as h5:
            return declared_unified_profile(h5)
    except OSError:
        return None


def _manifest_finalization_receipt(recording_dir: Path) -> Path | None:
    """Receipt declared by transfer intake in the recording manifest, if any."""

    manifest_path = Path(recording_dir) / "recording_manifest.json"
    if not manifest_path.is_file():
        return None
    relative = _load_recording_manifest(Path(recording_dir)).get(
        "h5_finalization_receipt_relative_path"
    )
    if relative is None:
        return None
    return resolve_acquisition_manifest_file(
        Path(recording_dir), relative, label="h5_finalization_receipt_relative_path"
    )


def run_stimulus_import(
    plan: RecordingAnalysisPlan, opts: RecordingImportOptions
) -> tuple[bool, int, List[str]]:
    if plan.h5_path is None:
        return False, 2, ["missing_h5_for_stimulus_import"]
    unified_profile = stimulus_h5_unified_profile(plan.h5_path)
    receipt_path = plan.finalization_receipt_path
    if unified_profile is not None:
        if unified_profile != UNIFIED_H5_PROFILE:
            return False, 2, [f"unsupported_unified_h5_profile:{unified_profile}"]
        if receipt_path is None:
            receipt_path = _manifest_finalization_receipt(plan.recording_dir)
        if receipt_path is None:
            return False, 2, ["unified_h5_requires_finalization_receipt"]
        if opts.stimulus_overwrite:
            return False, 2, ["unified_h5_import_is_immutable_no_overwrite"]
        if opts.stimulus_metadata_and_calibration_only:
            return False, 2, ["unified_h5_has_no_metadata_only_import"]
    lease_fds = _stimulus_import_lease_fds()
    cmd = [
        sys.executable,
        "-m",
        "fisheye.analysis.import_stimulus_to_zarr",
        str(plan.h5_path),
        str(plan.zarr_path),
    ]
    if unified_profile is not None:
        cmd.extend(
            [
                "--source-profile",
                unified_profile,
                "--finalization-receipt",
                str(receipt_path),
            ]
        )
    if opts.stimulus_run_name:
        cmd.extend(["--run-name", opts.stimulus_run_name])
    if opts.stimulus_overwrite:
        cmd.append("--overwrite")
    if opts.stimulus_quiet:
        cmd.append("--quiet")
    if opts.stimulus_metadata_and_calibration_only:
        cmd.append("--metadata-and-calibration-only")
    print(f"Running: {' '.join(cmd)}")
    subprocess_options: dict[str, Any] = {"check": False}
    if lease_fds:
        subprocess_options["pass_fds"] = lease_fds
    result = subprocess.run(cmd, **subprocess_options)
    return result.returncode == 0, result.returncode, cmd


def process_recording_import(
    plan: RecordingAnalysisPlan,
    opts: RecordingImportOptions,
    *,
    logger: Optional[Callable[..., None]] = None,
) -> RecordingImportResult:
    gate_reason = preflight_gate_reason(
        plan.recording_dir,
    )
    if gate_reason is not None:
        _log(
            logger,
            "preflight_gate_blocked",
            recording_dir=str(plan.recording_dir),
            reason=gate_reason,
        )
        return RecordingImportResult(ok=False, failed_step="preflight_gate", error=gate_reason)

    if opts.import_stimulus and plan.h5_path is None:
        return RecordingImportResult(
            ok=False, failed_step="import_stimulus_to_zarr", returncode=2,
            error="stimulus import requested but no H5/protocol source is available",
        )

    try:
        validate_recording_import_plan(plan)
    except Exception as exc:
        return RecordingImportResult(
            ok=False, failed_step="recording_import_preflight", error=str(exc),
        )
    if not opts.import_video_metadata:
        return RecordingImportResult(
            ok=False,
            failed_step="recording_import_preflight",
            error=(
                "current source imports require video metadata and a published "
                "acquisition authority"
            ),
        )

    if plan.zarr_path.exists():
        try:
            profile = load_source_recording_identity_profile(plan.zarr_path)
            if profile != SOURCE_RECORDING_IDENTITY_PROFILE:
                raise SourceRecordingIdentityError("legacy intake is forbidden")
            receipt_paths = recording_import_receipt_paths(plan.zarr_path)
        except (SourceRecordingIdentityError, RecordingImportReceiptError) as exc:
            return RecordingImportResult(
                ok=False,
                failed_step="recording_import_preflight",
                error=str(exc),
            )
        if receipt_paths:
            return RecordingImportResult(
                ok=False,
                failed_step="recording_import_sealed",
                error=(
                    "current source import already has immutable receipt evidence; "
                    "use receipt-bound registry refresh instead of re-importing"
                ),
            )

    producer_code: Mapping[str, object] | None = None
    if opts.import_video_metadata:
        try:
            producer_code = _clean_importer_code_identity()
        except Exception as exc:
            return RecordingImportResult(
                ok=False,
                failed_step="recording_import_preflight",
                error=str(exc),
            )

    try:
        stream_inventory = ensure_analysis_archive(plan)
    except Exception as exc:
        return RecordingImportResult(ok=False, failed_step="ensure_analysis_archive", error=str(exc))
    if isinstance(stream_inventory, dict):
        _log(
            logger,
            "acquisition_video_streams_imported",
            recording_dir=str(plan.recording_dir),
            zarr_path=str(plan.zarr_path),
            stream_count=stream_inventory.get("stream_count"),
            stream_keys=stream_inventory.get("stream_keys"),
            crop_stream_available=stream_inventory.get("crop_stream_available"),
            inventory_status=stream_inventory.get("inventory_status"),
        )

    acquisition_authority: Mapping[str, object] | None = None
    if opts.import_video_metadata:
        try:
            updates = apply_video_metadata(plan, overwrite=bool(opts.video_metadata_overwrite))
        except Exception as exc:
            return RecordingImportResult(ok=False, failed_step="import_video_metadata", error=str(exc))
        acquisition_authority = updates
        _log(
            logger,
            "video_metadata_imported",
            recording_dir=str(plan.recording_dir),
            zarr_path=str(plan.zarr_path),
            root_attrs_updated=updates["root_attrs_updated"],
            raw_video_attrs_updated=updates["raw_video_attrs_updated"],
            overwrite=bool(opts.video_metadata_overwrite),
        )

    try:
        frame_clock = apply_acquisition_frame_clock(plan)
    except Exception as exc:
        return RecordingImportResult(
            ok=False,
            failed_step="import_acquisition_frame_clock",
            error=str(exc),
        )
    _log(
        logger,
        "acquisition_frame_clock_imported",
        recording_dir=str(plan.recording_dir),
        zarr_path=str(plan.zarr_path),
        **frame_clock,
    )

    unified_h5 = plan.h5_path is not None and bool(
        stimulus_h5_unified_profile(plan.h5_path)
    )
    if unified_h5:
        # Subject metadata is projected after the native import admits the H5;
        # without that import there is no verified copy to project from.
        if not opts.import_stimulus:
            _log(
                logger,
                "experiment_setup_not_projected",
                recording_dir=str(plan.recording_dir),
                zarr_path=str(plan.zarr_path),
                reason="unified_h5_metadata_requires_native_import",
            )
    elif plan.h5_path is not None:
        try:
            setup = import_experiment_setup(plan)
        except Exception as exc:
            return RecordingImportResult(ok=False, failed_step="import_experiment_setup", error=str(exc))
        if setup is not None:
            _log(
                logger,
                "experiment_setup_imported",
                recording_dir=str(plan.recording_dir),
                zarr_path=str(plan.zarr_path),
                **setup,
            )

    if opts.import_stimulus:
        if plan.h5_path is None:
            return RecordingImportResult(
                ok=False,
                failed_step="import_stimulus_to_zarr",
                returncode=2,
                error="stimulus import requested but no H5/protocol source is available",
            )
        stim_present = stimulus_runs_present(plan.zarr_path)
        if stim_present and not opts.stimulus_always:
            _log(
                logger,
                "stimulus_skipped",
                recording_dir=str(plan.recording_dir),
                zarr_path=str(plan.zarr_path),
                reason="stimulus_runs already present",
            )
            # A retry after a sealed native import still projects the subject
            # from that run, exactly as the first attempt would have.
            native_run = admitted_unified_native_run(plan.zarr_path) if unified_h5 else None
            if unified_h5 and native_run is None:
                return RecordingImportResult(
                    ok=False, failed_step="import_experiment_setup",
                    error="unified H5 intake found no admitted native run to project the subject from",
                )
        else:
            stim_opts = opts
            if unified_h5:
                stim_opts = replace(
                    opts,
                    stimulus_run_name=opts.stimulus_run_name or new_native_run_name(),
                )
            stim_ok, stim_rc, stim_cmd = run_stimulus_import(plan, stim_opts)
            _log(
                logger,
                "stimulus_result",
                recording_dir=str(plan.recording_dir),
                zarr_path=str(plan.zarr_path),
                returncode=int(stim_rc),
                cmd=stim_cmd,
            )
            if not stim_ok:
                return RecordingImportResult(
                    ok=False,
                    failed_step="import_stimulus_to_zarr",
                    returncode=int(stim_rc),
                    error=(
                        f"stimulus import refused: {stim_cmd[0]}"
                        if len(stim_cmd) == 1
                        else "stimulus import failed"
                    ),
                )
            native_run = str(stim_opts.stimulus_run_name) if unified_h5 else None
        if native_run is not None:
            try:
                require_unified_source_matches_recording(plan, native_run)
            except Exception as exc:
                return RecordingImportResult(
                    ok=False, failed_step="unified_h5_recording_identity", error=str(exc)
                )
            try:
                setup = project_unified_subject_metadata(plan, native_run)
            except Exception as exc:
                return RecordingImportResult(
                    ok=False, failed_step="import_experiment_setup", error=str(exc)
                )
            _log(
                logger,
                "experiment_setup_imported" if setup else "subject_metadata_absent",
                recording_dir=str(plan.recording_dir),
                zarr_path=str(plan.zarr_path),
                source="unified_native_candidate",
                native_run=native_run,
                **(setup or {}),
            )

    try:
        subject_reference = import_zebrobot_subject_reference(plan)
    except Exception as exc:
        return RecordingImportResult(
            ok=False, failed_step="zebrobot_subject_reference", error=str(exc)
        )
    if subject_reference is not None:
        _log(
            logger,
            "zebrobot_subject_reference_imported",
            recording_dir=str(plan.recording_dir),
            zarr_path=str(plan.zarr_path),
            **subject_reference,
        )

    try:
        empty_background = import_empty_background(plan)
    except Exception as exc:
        return RecordingImportResult(
            ok=False, failed_step="import_empty_background", error=str(exc)
        )
    if empty_background is not None:
        _log(
            logger,
            "empty_background_imported",
            recording_dir=str(plan.recording_dir),
            zarr_path=str(plan.zarr_path),
            **empty_background,
        )

    try:
        video_background = import_video_keyframe_median_background(plan)
    except Exception as exc:
        return RecordingImportResult(
            ok=False, failed_step="import_video_keyframe_median_background", error=str(exc)
        )
    if video_background is not None:
        _log(
            logger,
            "video_keyframe_median_background_imported",
            recording_dir=str(plan.recording_dir),
            zarr_path=str(plan.zarr_path),
            **video_background,
        )

    crop_ledger = (
        stream_inventory.get("streams", {}).get("crop", {}).get("canonical_ledger", {})
        if isinstance(stream_inventory, dict)
        else {}
    )
    try:
        expected_digest = (
            str(crop_ledger["canonical_ledger_record_sha256"])
            if crop_ledger
            else None
        )
        _consolidate_current_source_publication(
            plan,
            crop_ledger_sha256=expected_digest,
        )
    except Exception as exc:
        return RecordingImportResult(
            ok=False,
            failed_step="consolidate_current_source_publication",
            error=str(exc),
        )
    _log(
        logger,
        "current_source_publication_consolidated",
        recording_dir=str(plan.recording_dir),
        zarr_path=str(plan.zarr_path),
        record_sha256=expected_digest,
    )

    assert acquisition_authority is not None
    try:
        receipt, receipt_path = _mint_recording_import_receipt(
            plan,
            opts,
            acquisition_authority,
            producer_code=producer_code or {},
        )
    except Exception as exc:
        return RecordingImportResult(
            ok=False,
            failed_step="recording_import_receipt",
            error=str(exc),
        )
    _log(
        logger,
        "recording_import_receipt_published",
        recording_dir=str(plan.recording_dir),
        zarr_path=str(plan.zarr_path),
        receipt_path=str(receipt_path),
        receipt_sha256=receipt.receipt_sha256,
    )
    return RecordingImportResult(
        ok=True,
        receipt=receipt,
        receipt_path=receipt_path,
    )


# Backward-compatible alias name.
process_recording_analysis = process_recording_import


def resolve_single_recording_plan(
    *,
    recording_dir: Path,
    video: Optional[Path] = None,
    h5: Optional[Path] = None,
    output: Optional[Path] = None,
    require_h5: bool = True,
) -> RecordingAnalysisPlan:
    rec_dir = recording_dir.expanduser().resolve()
    if not rec_dir.exists() or not rec_dir.is_dir():
        raise ValueError(f"recording_dir not found: {rec_dir}")

    # Preserve single-video path diagnostics when no manifest exists; the final
    # current-profile validation still requires it before any intake write.
    manifest = _load_recording_manifest(rec_dir) if (rec_dir / "recording_manifest.json").exists() else {}
    layout = _manifest_recording_layout(manifest)
    if layout == SOURCE_VIDEO_COLLECTION_LAYOUT:
        if video is not None:
            raise ValueError("clipped recordings bind a frame index, not an explicit video")
        cam_video = None
    elif video is None:
        cams_dir = rec_dir / "cams"
        mp4s = sorted(cams_dir.glob("*.mp4"))
        if not mp4s:
            raise ValueError(f"no .mp4 files found under {cams_dir}")
        if len(mp4s) > 1:
            manifest_video = _manifest_full_video(rec_dir)
            if manifest_video is None or manifest_video not in {
                candidate.resolve() for candidate in mp4s
            }:
                raise ValueError(
                    f"multiple .mp4 files found under {cams_dir} and no live "
                    "recording_manifest.video_streams.streams.full.video disambiguates "
                    "them; pass --video explicitly for single-recording mode"
                )
            cam_video = manifest_video
        else:
            cam_video = mp4s[0].resolve()
    else:
        cam_video = video.expanduser().resolve()
        if not cam_video.exists() or not cam_video.is_file():
            raise ValueError(f"video not found: {cam_video}")

    if layout == SOURCE_VIDEO_COLLECTION_LAYOUT:
        h5_path = (
            resolve_acquisition_manifest_file(rec_dir, manifest["h5_relative_path"], label="h5_relative_path")
            if "h5_relative_path" in manifest else None
        )
        if h5 is not None and h5.expanduser().resolve() != h5_path:
            raise ValueError("clipped H5 override differs from the explicit manifest binding")
        if require_h5 and h5_path is None:
            raise ValueError("clipped recording has no manifest-declared H5 source")
    elif h5 is None:
        raw_dir = rec_dir / "raw"
        h5s = sorted(raw_dir.glob("*.h5"))
        if not h5s:
            if require_h5:
                raise ValueError(f"no .h5 files found under {raw_dir}")
            h5_path = None
        if len(h5s) > 1:
            raise ValueError(
                f"multiple .h5 files found under {raw_dir}; pass --h5 explicitly for single-recording mode"
            )
        elif h5s:
            h5_path = h5s[0].resolve()
    else:
        h5_path = h5.expanduser().resolve()
        if not h5_path.exists() or not h5_path.is_file():
            raise ValueError(f"h5 not found: {h5_path}")

    if output is None:
        zarr_path = (rec_dir / "zarr" / f"{rec_dir.name}_analysis.zarr").resolve()
    else:
        zarr_path = output.expanduser().resolve()

    plan = RecordingAnalysisPlan(
        recording_dir=rec_dir,
        h5_path=h5_path,
        cam_video=cam_video,
        zarr_path=zarr_path,
        recording_layout=layout,
    )
    validate_recording_import_plan(plan)
    return plan


def _build_options(args: argparse.Namespace) -> RecordingImportOptions:
    return RecordingImportOptions(
        import_video_metadata=bool(args.import_video_metadata),
        video_metadata_overwrite=bool(args.video_metadata_overwrite),
        import_stimulus=bool(args.import_stimulus),
        stimulus_always=bool(args.stimulus_always),
        stimulus_run_name=args.stimulus_run_name,
        stimulus_overwrite=bool(args.stimulus_overwrite),
        stimulus_quiet=bool(args.stimulus_quiet),
        stimulus_metadata_and_calibration_only=bool(
            args.stimulus_metadata_and_calibration_only
        ),
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import/create analysis zarr for one recording (archive + metadata + optional stimulus).",
    )
    parser.add_argument("--recording-dir", type=Path, required=True, help="Recording directory to process.")
    parser.add_argument("--video", type=Path, help="Optional explicit camera video path.")
    parser.add_argument("--h5", type=Path, help="Optional explicit stimulus H5 path.")
    parser.add_argument(
        "--finalization-receipt",
        type=Path,
        help="External Citrus finalization receipt; required when the H5 is a unified experimental H5.",
    )
    parser.add_argument("--output", type=Path, help="Optional explicit analysis zarr output path.")

    parser.add_argument("--apply", action="store_true", help="Execute import steps.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved plan only.")

    parser.add_argument(
        "--import-video-metadata",
        dest="import_video_metadata",
        action="store_true",
        help="Import source-video metadata into root/raw_video attrs (default).",
    )
    parser.add_argument(
        "--video-metadata-overwrite",
        action="store_true",
        help="Overwrite existing source-video metadata attrs when importing.",
    )

    parser.add_argument(
        "--import-stimulus",
        dest="import_stimulus",
        action="store_true",
        help="Import H5 stimulus metadata into analysis/stimulus_runs (default).",
    )
    parser.add_argument(
        "--no-import-stimulus",
        dest="import_stimulus",
        action="store_false",
        help="Skip stimulus import.",
    )
    parser.add_argument(
        "--recording-only",
        action="store_true",
        help="Process a camera-video-only recording without requiring an H5/protocol source.",
    )
    parser.set_defaults(import_stimulus=True, import_video_metadata=True)
    parser.add_argument("--stimulus-always", action="store_true", help="Run stimulus import even if runs exist.")
    parser.add_argument("--stimulus-run-name", type=str, help="Optional stimulus run name.")
    parser.add_argument("--stimulus-overwrite", action="store_true", help="Overwrite existing stimulus run name.")
    parser.add_argument("--stimulus-quiet", action="store_true", help="Suppress verbose stimulus import output.")
    parser.add_argument(
        "--stimulus-metadata-and-calibration-only",
        action="store_true",
        help=(
            "Import stimulus events, protocol metadata, and selected calibration "
            "while omitting H5 coordinate surfaces without canonical array-level "
            "identity."
        ),
    )

    args = parser.parse_args(argv)
    if args.recording_only:
        args.import_stimulus = False
    if not args.apply:
        args.dry_run = True

    try:
        plan = resolve_single_recording_plan(
            recording_dir=args.recording_dir,
            video=args.video,
            h5=args.h5,
            output=args.output,
            require_h5=bool(args.import_stimulus),
        )
    except ValueError as exc:
        print(f"Plan resolution failed: {exc}")
        return 1
    if args.finalization_receipt is not None:
        plan = replace(
            plan,
            finalization_receipt_path=args.finalization_receipt.expanduser().resolve(),
        )

    print("Single recording import plan")
    print(f"  recording_dir: {plan.recording_dir}")
    print(f"  video: {plan.cam_video}")
    print(f"  h5: {plan.h5_path if plan.h5_path is not None else 'none (recording-only)'}")
    print(f"  output: {plan.zarr_path}")
    print(f"  import_video_metadata: {bool(args.import_video_metadata)}")
    print(f"  import_stimulus: {bool(args.import_stimulus)}")
    if args.dry_run:
        print("Dry run: no changes were made.")
        return 0

    opts = _build_options(args)
    result = process_recording_import(plan, opts, logger=None)

    if not result.ok:
        print(
            f"Failed: step={result.failed_step or 'unknown'}"
            + (f" returncode={result.returncode}" if result.returncode is not None else "")
            + (f" error={result.error}" if result.error else "")
        )
        return 1

    print("Success: analysis import completed.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
