"""Canonical, immutable acquisition crop-stream ledger publication.

The Orange CSV remains the producer artifact.  This module mirrors its complete
row coverage into a producer-neutral Zarr contract so consumers do not need to
parse Orange-specific CSV files.  Publication is pointer-last: a partially
written ledger run is never made current.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from importlib.resources import files as resource_files
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import zarr

from fisheye.shared.import_source_fingerprint import source_stat_fingerprint_attrs
from fisheye.shared.orange_frame_identity import crop_meta_stream_frame_field
from fisheye.shared.zarr.chunk_profiles import (
    create_geometry_preload_array,
    stamp_geometry_preload_attrs,
)


ACQUISITION_CROP_LEDGER_SCHEMA_ID = "palette.acquisition_crop_stream_ledger.v1"
ACQUISITION_CROP_LEDGER_SCHEMA_VERSION = 1
ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_ID = (
    "palette.acquisition_crop_stream_ledger.collection.v1"
)
# Version 2 adds the crop video facts probed at intake (codec, frame rate and
# colorimetry) to the collection contract; version-1 runs remain valid.
ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_VERSION = 2
CROP_VIDEO_COLORIMETRY_FIELDS = ("color_range", "color_space", "color_transfer", "color_primaries")
ACQUISITION_CROP_LEDGER_RUNS_GROUP = "ledger_runs"
ACQUISITION_CROP_SOURCE_PROFILE_SINGLE = "single_video_v1"
ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION = "rolling_clip_collection_v1"

_REQUIRED_COLUMNS = frozenset(
    {
        "recording_frame_id",
        "has_detection",
        "blank_frame",
        "crop_x",
        "crop_y",
        "crop_w",
        "crop_h",
    }
)
_CATEGORICAL_COLUMNS = (
    "crop_state",
    "crop_rect_coordinate_space",
    "crop_rect_layout",
    "crop_rect_semantics",
    "detection_rect_coordinate_space",
    "detection_rect_layout",
    "detection_rect_semantics",
    "detection_source",
    "selection_policy",
)
# Camera timestamps are deliberately absent: rows join the published
# acquisition frame clock through source_recording_frame_ids. Ledgers published
# before 2026-10-11 also carry source_timestamp_ns/_sys_ns; nothing reads them.
_ARRAY_NAMES = (
    "source_crop_meta_row_indices",
    "source_recording_frame_ids",
    "source_recording_frame_indices",
    "source_crop_video_frame_indices",
    "source_session_crop_video_frame_indices",
    "source_crop_local_frame_ids",
    "source_camera_frame_ids",
    "has_detection",
    "blank_frame",
    "source_crop_xywh",
    "source_detection_xywh",
    "source_detection_confidence",
    "crop_rect_valid",
    "detection_rect_valid",
    *(f"{name}_codes" for name in _CATEGORICAL_COLUMNS),
)
_COLLECTION_ARRAY_NAMES = (
    "source_clip_indices",
    "source_crop_video_member_indices",
    "source_full_video_member_indices",
)


@dataclass(frozen=True)
class AcquisitionCropLedgerPublication:
    status: str
    run_name: str
    group_path: str
    record_sha256: str
    source_metadata_sha256: str
    source_video_fingerprint: str
    row_count: int
    detected_row_count: int
    blank_row_count: int
    imported_at_utc: str
    source_profile: str = ACQUISITION_CROP_SOURCE_PROFILE_SINGLE
    idempotent: bool = False

    def attrs(self) -> dict[str, Any]:
        return {
            "canonical_ledger_status": self.status,
            "canonical_ledger_run": self.run_name,
            "canonical_ledger_path": self.group_path,
            "canonical_ledger_record_sha256": self.record_sha256,
            "canonical_ledger_source_metadata_sha256": self.source_metadata_sha256,
            "canonical_ledger_source_video_fingerprint": self.source_video_fingerprint,
            "canonical_ledger_row_count": self.row_count,
            "canonical_ledger_detected_row_count": self.detected_row_count,
            "canonical_ledger_blank_row_count": self.blank_row_count,
            "canonical_ledger_imported_at_utc": self.imported_at_utc,
            "canonical_ledger_source_profile": self.source_profile,
            "canonical_ledger_idempotent": self.idempotent,
        }


@dataclass(frozen=True)
class _ParsedLedger:
    fieldnames: tuple[str, ...]
    arrays: dict[str, np.ndarray]
    code_maps: dict[str, dict[str, int]]
    row_count: int
    detected_row_count: int
    blank_row_count: int


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def acquisition_crop_ledger_record_sha256(record: Mapping[str, Any]) -> str:
    """Recompute a ledger run's ``record_sha256`` from its sealed ``record``.

    The persisted grammar is SHA-256 of sorted, compact, ASCII-escaped JSON
    (the same bytes both ledger publishers hash).
    """

    return hashlib.sha256(_canonical_json(dict(record)).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _compact_utc_timestamp(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"imported_at_utc must be an ISO-8601 timestamp: {value!r}"
        ) from exc
    if parsed.tzinfo is None:
        raise ValueError("imported_at_utc must include an explicit timezone.")
    return parsed.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _resolve_relative(recording_dir: Path, value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Crop stream contract is missing {label}.")
    path = Path(value)
    return path if path.is_absolute() else recording_dir / path


def _source_sidecar_identities(
    recording_dir: Path,
    crop: Mapping[str, Any],
    *,
    metadata_sha256: str,
) -> dict[str, dict[str, Any]]:
    declared: dict[str, str] = {}
    for name in ("metadata", "keyframes", "summary", "status"):
        value = crop.get(name)
        if isinstance(value, str) and value.strip():
            declared[name] = value
    if "status" not in declared and declared.get("summary", "").endswith(
        "_summary.json"
    ):
        declared["status"] = (
            declared["summary"][: -len("_summary.json")] + "_status.json"
        )

    identities: dict[str, dict[str, Any]] = {}
    for name, declared_path in sorted(declared.items()):
        path = _resolve_relative(recording_dir, declared_path, label=name)
        if not path.is_file():
            if name == "status" and crop.get("status") is None:
                continue
            raise ValueError(f"Declared crop {name} sidecar does not exist: {path}")
        identities[name] = {
            "path": declared_path,
            "size_bytes": int(path.stat().st_size),
            "sha256": metadata_sha256 if name == "metadata" else _sha256_file(path),
        }
    return identities


def _strict_int(value: Any, *, column: str, row_number: int) -> int:
    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError(f"Crop metadata row {row_number} has an empty {column}.")
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(
            f"Crop metadata row {row_number} has non-integer {column}={text!r}."
        ) from exc
    return parsed


def _optional_int(value: Any, *, column: str, row_number: int, default: int) -> int:
    text = "" if value is None else str(value).strip()
    if not text:
        return int(default)
    return _strict_int(text, column=column, row_number=row_number)


def _strict_float(value: Any, *, column: str, row_number: int) -> float:
    text = "" if value is None else str(value).strip()
    if not text:
        return math.nan
    try:
        parsed = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Crop metadata row {row_number} has non-numeric {column}={text!r}."
        ) from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Crop metadata row {row_number} has non-finite {column}.")
    return parsed


def _strict_bool(value: Any, *, column: str, row_number: int) -> bool:
    text = "" if value is None else str(value).strip().lower()
    if text in {"1", "true"}:
        return True
    if text in {"0", "false"}:
        return False
    raise ValueError(
        f"Crop metadata row {row_number} has invalid boolean {column}={value!r}."
    )


def _categorical_codes(values: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    vocabulary = sorted(set(values))
    mapping = {value: index for index, value in enumerate(vocabulary)}
    return np.asarray([mapping[value] for value in values], dtype=np.int16), mapping


def _parse_crop_metadata(
    path: Path,
    *,
    width: int,
    height: int,
    expected_first_frame_id: int = 1,
) -> _ParsedLedger:
    columns: dict[str, list[Any]] = {
        "source_crop_meta_row_indices": [],
        "source_recording_frame_ids": [],
        "source_recording_frame_indices": [],
        "source_crop_video_frame_indices": [],
        "source_session_crop_video_frame_indices": [],
        "source_crop_local_frame_ids": [],
        "source_camera_frame_ids": [],
        "has_detection": [],
        "blank_frame": [],
        "source_crop_xywh": [],
        "source_detection_xywh": [],
        "source_detection_confidence": [],
        "crop_rect_valid": [],
        "detection_rect_valid": [],
    }
    categorical: dict[str, list[str]] = {name: [] for name in _CATEGORICAL_COLUMNS}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing = sorted(_REQUIRED_COLUMNS - set(fieldnames))
        if missing:
            raise ValueError(f"Crop metadata is missing required columns: {missing}")
        # frame_identity_v1: stream_frame_id (adopted) or local_frame_id (before).
        stream_field = crop_meta_stream_frame_field(fieldnames, label=str(path))
        previous_frame_id = int(expected_first_frame_id) - 1
        for row_index, row in enumerate(reader):
            row_number = row_index + 2
            frame_id = _strict_int(
                row.get("recording_frame_id"),
                column="recording_frame_id",
                row_number=row_number,
            )
            if frame_id != previous_frame_id + 1:
                raise ValueError(
                    "Crop metadata recording_frame_id must be contiguous and one-based; "
                    f"row {row_number} expected {previous_frame_id + 1}, found {frame_id}."
                )
            previous_frame_id = frame_id
            has_detection = _strict_bool(
                row.get("has_detection"), column="has_detection", row_number=row_number
            )
            blank_frame = _strict_bool(
                row.get("blank_frame"), column="blank_frame", row_number=row_number
            )
            if blank_frame == has_detection:
                raise ValueError(
                    f"Crop metadata row {row_number} must encode exactly one of detection or blank."
                )
            crop_xywh = tuple(
                _strict_float(row.get(name), column=name, row_number=row_number)
                for name in ("crop_x", "crop_y", "crop_w", "crop_h")
            )
            detection_xywh = tuple(
                _strict_float(row.get(name), column=name, row_number=row_number)
                for name in ("detection_x", "detection_y", "detection_w", "detection_h")
            )
            crop_valid_default = has_detection and not blank_frame
            crop_rect_valid = (
                _strict_bool(
                    row.get("crop_rect_valid"),
                    column="crop_rect_valid",
                    row_number=row_number,
                )
                if str(row.get("crop_rect_valid") or "").strip()
                else crop_valid_default
            )
            detection_rect_valid = (
                _strict_bool(
                    row.get("detection_rect_valid"),
                    column="detection_rect_valid",
                    row_number=row_number,
                )
                if str(row.get("detection_rect_valid") or "").strip()
                else crop_valid_default
            )
            if (
                crop_rect_valid != crop_valid_default
                or detection_rect_valid != crop_valid_default
            ):
                raise ValueError(
                    f"Crop metadata row {row_number} validity flags disagree with detection/blank state."
                )
            if crop_rect_valid:
                if not all(math.isfinite(value) for value in crop_xywh):
                    raise ValueError(
                        f"Crop metadata row {row_number} has non-finite crop geometry."
                    )
                if crop_xywh[2:] != (float(width), float(height)):
                    raise ValueError(
                        f"Crop metadata row {row_number} crop size {crop_xywh[2:]} does not match "
                        f"declared crop video size {(width, height)}."
                    )
                if crop_xywh[0] < 0 or crop_xywh[1] < 0:
                    raise ValueError(
                        f"Crop metadata row {row_number} has a negative crop origin."
                    )
                if not all(math.isfinite(value) for value in detection_xywh):
                    raise ValueError(
                        f"Crop metadata row {row_number} has non-finite detection geometry."
                    )
                if detection_xywh[2] <= 0 or detection_xywh[3] <= 0:
                    raise ValueError(
                        f"Crop metadata row {row_number} has a non-positive detection size."
                    )

            columns["source_crop_meta_row_indices"].append(row_index)
            columns["source_recording_frame_ids"].append(frame_id)
            columns["source_recording_frame_indices"].append(frame_id - 1)
            crop_video_frame_index = _optional_int(
                row.get("crop_video_frame_index"),
                column="crop_video_frame_index",
                row_number=row_number,
                default=row_index,
            )
            if crop_video_frame_index != row_index:
                raise ValueError(
                    f"Crop metadata row {row_number} has crop_video_frame_index "
                    f"{crop_video_frame_index}; expected ordered frame {row_index}."
                )
            columns["source_crop_video_frame_indices"].append(crop_video_frame_index)
            columns["source_session_crop_video_frame_indices"].append(
                _optional_int(
                    row.get("session_crop_video_frame_index"),
                    column="session_crop_video_frame_index",
                    row_number=row_number,
                    default=row_index,
                )
            )
            columns["source_crop_local_frame_ids"].append(
                _optional_int(
                    row.get(stream_field) if stream_field else None,
                    column=stream_field or "local_frame_id",
                    row_number=row_number,
                    default=-1,
                )
            )
            columns["source_camera_frame_ids"].append(
                _optional_int(
                    row.get("camera_frame_id"),
                    column="camera_frame_id",
                    row_number=row_number,
                    default=-1,
                )
            )
            columns["has_detection"].append(has_detection)
            columns["blank_frame"].append(blank_frame)
            columns["source_crop_xywh"].append(crop_xywh)
            columns["source_detection_xywh"].append(detection_xywh)
            detection_confidence = _strict_float(
                row.get("detection_confidence"),
                column="detection_confidence",
                row_number=row_number,
            )
            columns["source_detection_confidence"].append(detection_confidence)
            columns["crop_rect_valid"].append(crop_rect_valid)
            columns["detection_rect_valid"].append(detection_rect_valid)
            for name in _CATEGORICAL_COLUMNS:
                categorical[name].append(str(row.get(name) or ""))

    row_count = len(columns["source_recording_frame_ids"])
    arrays = {
        "source_crop_meta_row_indices": np.asarray(
            columns["source_crop_meta_row_indices"], dtype=np.int64
        ),
        "source_recording_frame_ids": np.asarray(
            columns["source_recording_frame_ids"], dtype=np.int64
        ),
        "source_recording_frame_indices": np.asarray(
            columns["source_recording_frame_indices"], dtype=np.int64
        ),
        "source_crop_video_frame_indices": np.asarray(
            columns["source_crop_video_frame_indices"], dtype=np.int64
        ),
        "source_session_crop_video_frame_indices": np.asarray(
            columns["source_session_crop_video_frame_indices"], dtype=np.int64
        ),
        "source_crop_local_frame_ids": np.asarray(
            columns["source_crop_local_frame_ids"], dtype=np.int64
        ),
        "source_camera_frame_ids": np.asarray(
            columns["source_camera_frame_ids"], dtype=np.int64
        ),
        "has_detection": np.asarray(columns["has_detection"], dtype=bool),
        "blank_frame": np.asarray(columns["blank_frame"], dtype=bool),
        "source_crop_xywh": np.asarray(
            columns["source_crop_xywh"], dtype=np.float64
        ).reshape(-1, 4),
        "source_detection_xywh": np.asarray(
            columns["source_detection_xywh"], dtype=np.float64
        ).reshape(-1, 4),
        "source_detection_confidence": np.asarray(
            columns["source_detection_confidence"], dtype=np.float64
        ),
        "crop_rect_valid": np.asarray(columns["crop_rect_valid"], dtype=bool),
        "detection_rect_valid": np.asarray(columns["detection_rect_valid"], dtype=bool),
    }
    code_maps: dict[str, dict[str, int]] = {}
    for name, values in categorical.items():
        arrays[f"{name}_codes"], code_maps[name] = _categorical_codes(values)
    return _ParsedLedger(
        fieldnames=fieldnames,
        arrays=arrays,
        code_maps=code_maps,
        row_count=row_count,
        detected_row_count=int(np.count_nonzero(arrays["has_detection"])),
        blank_row_count=int(np.count_nonzero(arrays["blank_frame"])),
    )


def _read_json_object(path: Path, *, label: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Unable to read {label} JSON {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} JSON must contain an object: {path}")
    return payload


def _collection_media_identity(
    path: Path,
    *,
    recording_dir: Path,
    role: str,
    member_index: int,
) -> dict[str, Any]:
    attrs = source_stat_fingerprint_attrs(
        path,
        attr_prefix="media",
        extra={"role": role, "member_index": int(member_index)},
    )
    try:
        declared_path = str(path.resolve().relative_to(recording_dir.resolve()))
    except ValueError:
        declared_path = str(path.resolve())
    return {
        "path": declared_path,
        "resolved_path": str(path.resolve()),
        "strategy": attrs["media_fingerprint_strategy"],
        "fingerprint": attrs["media_fingerprint"],
        "size_bytes": attrs["media_size_bytes"],
        "mtime_ns": attrs["media_mtime_ns"],
    }


# Orange's output-descriptor and sealed crop-configuration grammars, byte-
# identical to Orange e11e841 docs/schemas/ (see contracts/README.md).
_ORANGE_SCHEMAS = {
    "recording_output": (
        "orange_recording_output_v1.schema.json",
        "4db5c324cb041a2e31f3c9f96189c5d630fa94a7c352f447b5d9a62a7655d147",
    ),
    "recording_crop_output": (
        "orange_recording_crop_output_v1.schema.json",
        "6a67811e9162116bb318694275eeca1e9d82ab09ff3b424dca957f67236c8894",
    ),
}


@lru_cache(maxsize=None)
def _orange_validator(name: str):
    from jsonschema import Draft202012Validator

    file_name, digest = _ORANGE_SCHEMAS[name]
    data = (
        resource_files("fisheye.shared").joinpath("contracts").joinpath(file_name).read_bytes()
    )
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("packaged_contract_drift:" + file_name)
    return Draft202012Validator(json.loads(data))


def _require_orange_schema(name: str, document: Any, *, label: str) -> None:
    from jsonschema.exceptions import best_match

    error = best_match(_orange_validator(name).iter_errors(document))
    if error is not None:
        raise ValueError(f"{label} violates orange.{name}.v1: {error.message}")


def _declared_crop_video_size(
    crop: Mapping[str, Any], *, clip_index: int
) -> tuple[int, int] | None:
    """The encoded crop video's (width, height) if the clip manifest declares it.

    A descriptor that declares a size must be a valid Orange output descriptor
    (orange.recording_output.v1). One without a size predates the declaration.
    """

    if crop.get("width") is None and crop.get("height") is None:
        return None
    _require_orange_schema(
        "recording_output", dict(crop), label=f"Clip {clip_index} crop output"
    )
    return crop["width"], crop["height"]


TRANSFER_CLIP_PROJECTION_SCHEMA_ID = "palette.transfer_organized_clip_projection.v1"


def _bound_producer_document(
    clip_manifest: Mapping[str, Any],
    binding_key: str,
    *,
    recording_dir: Path,
    clip_index: int,
    label: str,
) -> Mapping[str, Any]:
    """Read a producer document the projection binds by path and sha256."""

    original = clip_manifest.get(binding_key)
    transfer = clip_manifest.get("source_transfer")
    organized = (
        transfer.get("source_to_organized_paths") if isinstance(transfer, Mapping) else None
    )
    if not isinstance(original, Mapping) or not isinstance(organized, Mapping):
        raise ValueError(f"Clip {clip_index} projection does not bind its {label}.")
    path = _resolve_relative(recording_dir, organized.get(original.get("path")), label=label)
    if _sha256_file(path) != original.get("sha256"):
        raise ValueError(f"Clip {clip_index} {label} bytes changed.")
    return _read_json_object(path, label=label)


def _camera_crop(outputs: Any, camera_id: str) -> Mapping[str, Any] | None:
    camera_outputs = outputs.get(camera_id) if isinstance(outputs, Mapping) else None
    crop = camera_outputs.get("crop") if isinstance(camera_outputs, Mapping) else None
    return crop if isinstance(crop, Mapping) else None


def _producer_crop_descriptor(
    clip_manifest: Mapping[str, Any],
    crop: Mapping[str, Any],
    *,
    recording_dir: Path,
    camera_id: str,
    clip_index: int,
) -> Mapping[str, Any]:
    """Orange's own crop output descriptor for this clip.

    Transfer-v2 intake indexes Palette projections, which keep only the paths
    and frame range. The projection binds Orange's original clip manifest
    (rolling clips) and recording_session.json by path and sha256; read the
    descriptor there, after checking those bytes. A single-clip recording has
    no clip manifest, so its descriptor comes from recording_session.json:
    clips[<index>].recording_outputs, else the top-level recording_outputs.
    """

    if clip_manifest.get("schema_id") != TRANSFER_CLIP_PROJECTION_SCHEMA_ID:
        return crop  # an Orange clip manifest read directly
    if clip_manifest.get("original_clip_manifest") is not None:
        original = _bound_producer_document(
            clip_manifest, "original_clip_manifest",
            recording_dir=recording_dir, clip_index=clip_index, label="original clip manifest",
        )
        producer = _camera_crop(original.get("recording_outputs"), camera_id)
        if producer is None:
            raise ValueError(f"Clip {clip_index} original clip manifest has no crop output.")
        return producer
    if clip_manifest.get("original_recording_session") is None:
        # No producer document to read: use the descriptor as given (no size
        # means the row inference).
        return crop
    session = _bound_producer_document(
        clip_manifest, "original_recording_session",
        recording_dir=recording_dir, clip_index=clip_index, label="original recording session",
    )
    clips = session.get("clips")
    declared = [
        clip for clip in clips if isinstance(clip, Mapping) and clip.get("clip_index") == clip_index
    ] if isinstance(clips, list) else []
    producer = (
        _camera_crop(declared[0].get("recording_outputs"), camera_id) if len(declared) == 1 else None
    )
    if producer is None:
        producer = _camera_crop(session.get("recording_outputs"), camera_id)
    return producer if producer is not None else crop


def _sealed_crop_video_size(
    recording_dir: Path, manifest: Mapping[str, Any], camera_id: str
) -> tuple[int, int] | None:
    """The crop size Orange sealed at record start, when the parent carries it.

    The transfer-v2 parent manifest names where the organizer placed the start
    snapshot; its crop_outputs.<camera> (orange.recording_crop_output.v1) is the
    configuration the produced crop video must agree with.
    """

    transfer = manifest.get("source_transfer")
    files = transfer.get("source_to_parent_files") if isinstance(transfer, Mapping) else None
    if not isinstance(files, list):
        return None
    placed = [
        item.get("relative_path")
        for item in files
        if isinstance(item, Mapping)
        and isinstance(item.get("source"), Mapping)
        and item["source"].get("path") == "recording_snapshot_start.json"
    ]
    if not placed:
        return None
    snapshot = _read_json_object(
        _resolve_relative(recording_dir, placed[0], label="recording start snapshot"),
        label="recording start snapshot",
    )
    crop_outputs = snapshot.get("crop_outputs")
    declaration = crop_outputs.get(camera_id) if isinstance(crop_outputs, Mapping) else None
    if declaration is None:
        return None
    _require_orange_schema(
        "recording_crop_output", declaration, label=f"Sealed crop_outputs.{camera_id}"
    )
    runtime = declaration["runtime"]
    side = runtime["crop_size_px"]
    if (runtime["width"], runtime["height"]) != (side, side):
        raise ValueError(
            f"Sealed crop_outputs.{camera_id} crop_size_px {side} disagrees with "
            f"its runtime size {(runtime['width'], runtime['height'])}."
        )
    return side, side


def _crop_collection_video_facts(
    members: list[dict[str, Any]],
    descriptors: list[Mapping[str, Any]],
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Codec, frame rate and colorimetry of the crop clips, probed once at intake.

    Each clip's crop video is probed with ffprobe and must have the crop size
    and its declared frame count, and agree with the codec and frame rate
    Orange declares for it. All clips must share one codec, frame rate and
    color range: one recording, one color range, as for the full stream.
    """

    from fisheye.shared.import_video_metadata import probe_ffprobe_video_metadata

    observed: list[dict[str, Any]] = []
    for member, descriptor in zip(members, descriptors, strict=True):
        clip = member["clip_index"]
        probed = probe_ffprobe_video_metadata(member["crop_video_path"])
        if (probed.get("width"), probed.get("height")) != (width, height):
            raise ValueError(
                f"Clip {clip} crop video is {probed.get('width')}x{probed.get('height')}, "
                f"not the declared {width}x{height}."
            )
        total = probed.get("total_frames")
        if total is not None and int(total) != member["frame_count"]:
            raise ValueError(
                f"Clip {clip} crop video has {total} frames, not its declared {member['frame_count']}."
            )
        codec = probed.get("codec")
        fps = probed.get("fps")
        if codec in (None, "") or fps is None:
            raise ValueError(f"Clip {clip} crop video codec or frame rate could not be probed.")
        declared_codec = descriptor.get("codec")
        if declared_codec not in (None, "") and str(declared_codec) != str(codec):
            raise ValueError(
                f"Clip {clip} crop video codec {codec!r} differs from Orange's declared {declared_codec!r}."
            )
        declared_rate = descriptor.get("frame_rate")
        if declared_rate is not None and not math.isclose(
            float(declared_rate), float(fps), rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError(
                f"Clip {clip} crop video frame rate {fps} differs from Orange's declared {declared_rate}."
            )
        observed.append(
            {
                "codec": str(codec),
                "frame_rate": float(fps),
                **{name: probed.get(f"video_{name}") for name in CROP_VIDEO_COLORIMETRY_FIELDS},
            }
        )
    facts: dict[str, Any] = {"video_facts_source": "ffprobe_each_crop_clip_at_intake"}
    for name in ("codec", "color_range"):
        values = {item[name] for item in observed}
        if len(values) != 1:
            raise ValueError(
                f"Rolling crop clips have different {name.replace('_', ' ')}s: "
                f"{sorted(map(str, values))}."
            )
        facts[name] = values.pop()
    first_rate = observed[0]["frame_rate"]
    if any(
        not math.isclose(item["frame_rate"], first_rate, rel_tol=0.0, abs_tol=1e-6)
        for item in observed
    ):
        raise ValueError("Rolling crop clips have different frame rates.")
    facts["frame_rate"] = first_rate
    for name in CROP_VIDEO_COLORIMETRY_FIELDS[1:]:
        values = {item[name] for item in observed}
        facts[name] = values.pop() if len(values) == 1 else None
    return facts


def _infer_collection_crop_shape(metadata_paths: list[Path]) -> tuple[int, int]:
    for path in metadata_paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_number, row in enumerate(reader, start=2):
                has_detection = _strict_bool(
                    row.get("has_detection"),
                    column="has_detection",
                    row_number=row_number,
                )
                blank_frame = _strict_bool(
                    row.get("blank_frame"),
                    column="blank_frame",
                    row_number=row_number,
                )
                if not has_detection or blank_frame:
                    continue
                width = _strict_int(
                    row.get("crop_w"), column="crop_w", row_number=row_number
                )
                height = _strict_int(
                    row.get("crop_h"), column="crop_h", row_number=row_number
                )
                if width <= 0 or height <= 0:
                    raise ValueError(
                        f"Crop metadata row {row_number} has a non-positive crop size."
                    )
                return width, height
    raise ValueError(
        "Rolling crop collection contains no row with valid crop geometry."
    )


def _merge_collection_ledgers(
    parsed_members: list[_ParsedLedger],
    *,
    member_row_counts: list[int],
) -> _ParsedLedger:
    if not parsed_members:
        raise ValueError("Rolling crop collection contains no members.")
    fieldnames = parsed_members[0].fieldnames
    for member in parsed_members[1:]:
        if member.fieldnames != fieldnames:
            raise ValueError(
                "Rolling crop metadata members do not have one exact CSV column contract."
            )

    code_maps: dict[str, dict[str, int]] = {}
    arrays: dict[str, np.ndarray] = {}
    categorical_arrays = {f"{name}_codes" for name in _CATEGORICAL_COLUMNS}
    for name in _CATEGORICAL_COLUMNS:
        vocabulary = sorted(
            {value for member in parsed_members for value in member.code_maps[name]}
        )
        global_map = {value: index for index, value in enumerate(vocabulary)}
        recoded: list[np.ndarray] = []
        for member in parsed_members:
            inverse = {code: value for value, code in member.code_maps[name].items()}
            local_codes = np.asarray(member.arrays[f"{name}_codes"], dtype=np.int16)
            lookup = np.asarray(
                [global_map[inverse[index]] for index in range(len(inverse))],
                dtype=np.int16,
            )
            recoded.append(lookup[local_codes])
        arrays[f"{name}_codes"] = np.concatenate(recoded)
        code_maps[name] = global_map

    for name in _ARRAY_NAMES:
        if name in categorical_arrays:
            continue
        arrays[name] = np.concatenate(
            [np.asarray(member.arrays[name]) for member in parsed_members], axis=0
        )

    arrays["source_clip_indices"] = np.concatenate(
        [
            np.full(row_count, member_index, dtype=np.int32)
            for member_index, row_count in enumerate(member_row_counts)
        ]
    )
    arrays["source_crop_video_member_indices"] = np.asarray(
        arrays["source_clip_indices"], dtype=np.int32
    ).copy()
    arrays["source_full_video_member_indices"] = np.asarray(
        arrays["source_clip_indices"], dtype=np.int32
    ).copy()
    return _ParsedLedger(
        fieldnames=fieldnames,
        arrays=arrays,
        code_maps=code_maps,
        row_count=int(sum(member_row_counts)),
        detected_row_count=int(sum(item.detected_row_count for item in parsed_members)),
        blank_row_count=int(sum(item.blank_row_count for item in parsed_members)),
    )


def _validated_collection_contract(
    recording_dir: Path,
    manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], _ParsedLedger]:
    profile = manifest.get("rolling_clip_streams")
    if not isinstance(profile, Mapping):
        raise ValueError("Recording manifest has no rolling_clip_streams contract.")
    if profile.get("schema_id") != "palette.orange_rolling_clip_streams.v1":
        raise ValueError("Unsupported rolling_clip_streams schema.")
    if profile.get("frame_clock") != "recording_frame_id":
        raise ValueError(
            "Rolling crop collection requires recording_frame_id frame clock."
        )

    index_value = profile.get("recording_clip_index") or manifest.get(
        "recording_clip_index"
    )
    index_path = _resolve_relative(
        recording_dir, index_value, label="recording_clip_index"
    )
    if not index_path.is_file():
        raise ValueError(f"Recording clip index does not exist: {index_path}")
    index = _read_json_object(index_path, label="recording clip index")
    if index.get("schema_id") != "palette.orange_external_ipc_recording_clip_index.v1":
        raise ValueError("Unsupported recording clip index schema.")
    if index.get("mode") != "rolling_clips":
        raise ValueError("Recording clip index does not declare rolling_clips mode.")
    camera_id = str(manifest.get("camera_id") or "").strip()
    if not camera_id:
        raise ValueError(
            "Rolling crop collection requires recording_manifest camera_id."
        )
    raw_rows = index.get("rows")
    if not isinstance(raw_rows, list):
        raise ValueError("Recording clip index has no rows array.")
    camera_rows = [
        row
        for row in raw_rows
        if isinstance(row, Mapping)
        and str(row.get("camera_serial") or "").strip() == camera_id
    ]
    camera_rows.sort(key=lambda row: int(row.get("clip_index", -1)))
    if not camera_rows:
        raise ValueError(f"Recording clip index has no rows for camera {camera_id}.")

    unresolved_members: list[dict[str, Any]] = []
    declared_sizes: list[tuple[int, int] | None] = []
    producer_descriptors: list[Mapping[str, Any]] = []
    expected_first = 1
    for expected_member_index, row in enumerate(camera_rows):
        clip_index = int(row.get("clip_index", -1))
        if clip_index != expected_member_index:
            raise ValueError(
                "Rolling crop collection clip_index values must be contiguous and zero-based."
            )
        first_frame_id = int(row.get("first_recording_frame_id", -1))
        last_frame_id = int(row.get("last_recording_frame_id", -1))
        frame_count = int(row.get("frame_count", -1))
        if (
            first_frame_id != expected_first
            or last_frame_id - first_frame_id + 1 != frame_count
        ):
            raise ValueError(
                f"Clip {clip_index} has a non-contiguous recording-frame interval."
            )
        expected_first = last_frame_id + 1
        clip_manifest_value = row.get("clip_manifest_path")
        clip_manifest_path = _resolve_relative(
            recording_dir, clip_manifest_value, label="clip_manifest_path"
        )
        clip_manifest = _read_json_object(clip_manifest_path, label="clip manifest")
        if int(clip_manifest.get("clip_index", -1)) != clip_index:
            raise ValueError(f"Clip manifest index mismatch for clip {clip_index}.")
        outputs = clip_manifest.get("recording_outputs")
        camera_outputs = (
            outputs.get(camera_id) if isinstance(outputs, Mapping) else None
        )
        if not isinstance(camera_outputs, Mapping):
            raise ValueError(
                f"Clip {clip_index} has no outputs for camera {camera_id}."
            )
        crop = camera_outputs.get("crop")
        full = camera_outputs.get("full")
        if not isinstance(crop, Mapping) or not isinstance(full, Mapping):
            raise ValueError(f"Clip {clip_index} lacks crop or full video output.")
        producer = _producer_crop_descriptor(
            clip_manifest, crop, recording_dir=recording_dir,
            camera_id=camera_id, clip_index=clip_index,
        )
        producer_descriptors.append(producer)
        declared_sizes.append(_declared_crop_video_size(producer, clip_index=clip_index))
        for role, output in (("crop", crop), ("full", full)):
            if int(output.get("first_recording_frame_id", -1)) != first_frame_id:
                raise ValueError(
                    f"Clip {clip_index} {role} first frame differs from index."
                )
            if int(output.get("last_recording_frame_id", -1)) != last_frame_id:
                raise ValueError(
                    f"Clip {clip_index} {role} last frame differs from index."
                )
            if int(output.get("frame_count", -1)) != frame_count:
                raise ValueError(
                    f"Clip {clip_index} {role} frame count differs from index."
                )
        crop_video = _resolve_relative(
            recording_dir, crop.get("video"), label="crop video"
        )
        crop_metadata = _resolve_relative(
            recording_dir, crop.get("metadata"), label="crop metadata"
        )
        full_video = _resolve_relative(
            recording_dir, full.get("video"), label="full video"
        )
        for label, path in (
            ("crop video", crop_video),
            ("crop metadata", crop_metadata),
            ("full video", full_video),
        ):
            if not path.is_file():
                raise ValueError(f"Clip {clip_index} {label} does not exist: {path}")
        unresolved_members.append(
            {
                "member_index": expected_member_index,
                "clip_index": clip_index,
                "clip_id": str(
                    row.get("clip_id") or clip_manifest.get("clip_id") or ""
                ),
                "first_recording_frame_id": first_frame_id,
                "last_recording_frame_id": last_frame_id,
                "frame_count": frame_count,
                "clip_manifest_path": clip_manifest_path,
                "crop_video_path": crop_video,
                "crop_metadata_path": crop_metadata,
                "full_video_path": full_video,
            }
        )

    if any(size is not None for size in declared_sizes):
        # The encoded crop video's size as the clip manifests declare it. Rows
        # are checked against it below, so a stream with no detection all
        # session (every row blank) is admitted rather than left with no row
        # to infer a size from.
        if None in declared_sizes or len(set(declared_sizes)) != 1:
            raise ValueError(
                f"Rolling crop clips declare inconsistent crop video sizes: {declared_sizes}."
            )
        crop_width, crop_height = declared_sizes[0]
        sealed = _sealed_crop_video_size(recording_dir, manifest, camera_id)
        if sealed is not None and sealed != (crop_width, crop_height):
            raise ValueError(
                f"Produced crop video size {(crop_width, crop_height)} disagrees with "
                f"the size sealed at record start {sealed}."
            )
    else:
        # Clip manifests that predate the declaration: infer from detected rows.
        crop_width, crop_height = _infer_collection_crop_shape(
            [member["crop_metadata_path"] for member in unresolved_members]
        )
    video_facts = _crop_collection_video_facts(
        unresolved_members, producer_descriptors, width=crop_width, height=crop_height
    )
    parsed_members: list[_ParsedLedger] = []
    members: list[dict[str, Any]] = []
    for member in unresolved_members:
        parsed = _parse_crop_metadata(
            member["crop_metadata_path"],
            width=crop_width,
            height=crop_height,
            expected_first_frame_id=member["first_recording_frame_id"],
        )
        if parsed.row_count != member["frame_count"]:
            raise ValueError(
                f"Clip {member['clip_index']} crop metadata row count differs from its frame count."
            )
        expected_session_indices = np.arange(
            member["first_recording_frame_id"] - 1,
            member["last_recording_frame_id"],
            dtype=np.int64,
        )
        if not np.array_equal(
            parsed.arrays["source_session_crop_video_frame_indices"],
            expected_session_indices,
        ):
            raise ValueError(
                f"Clip {member['clip_index']} session crop frame indices do not match the recording frame clock."
            )
        parsed_members.append(parsed)
        members.append(
            {
                "member_index": member["member_index"],
                "clip_index": member["clip_index"],
                "clip_id": member["clip_id"],
                "first_recording_frame_id": member["first_recording_frame_id"],
                "last_recording_frame_id": member["last_recording_frame_id"],
                "frame_count": member["frame_count"],
                "clip_manifest_path": str(member["clip_manifest_path"]),
                "clip_manifest_sha256": _sha256_file(member["clip_manifest_path"]),
                "crop_metadata_path": str(member["crop_metadata_path"]),
                "crop_metadata_sha256": _sha256_file(member["crop_metadata_path"]),
                "crop_video": _collection_media_identity(
                    member["crop_video_path"],
                    recording_dir=recording_dir,
                    role="crop",
                    member_index=member["member_index"],
                ),
                "full_video": _collection_media_identity(
                    member["full_video_path"],
                    recording_dir=recording_dir,
                    role="full",
                    member_index=member["member_index"],
                ),
            }
        )
    parsed = _merge_collection_ledgers(
        parsed_members,
        member_row_counts=[member["frame_count"] for member in unresolved_members],
    )
    collection_contract = {
        "source_profile": ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION,
        "camera_id": camera_id,
        "frame_clock": "recording_frame_id",
        "video_pixel_coordinate_space": "crop_frame_pixels",
        "source_geometry_coordinate_space": "full_frame_pixels",
        "width": crop_width,
        "height": crop_height,
        **video_facts,
        "frame_count": parsed.row_count,
        "member_count": len(members),
        "recording_clip_index_path": str(index_path),
        "recording_clip_index_sha256": _sha256_file(index_path),
        "recording_clip_index_schema_id": index.get("schema_id"),
    }
    return collection_contract, members, parsed


def _validated_contract(
    recording_dir: Path,
    manifest: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Path, Path, int, int]:
    video_streams = manifest.get("video_streams")
    if not isinstance(video_streams, Mapping):
        raise ValueError("Recording manifest has no video_streams object.")
    if video_streams.get("schema_id") != "orange_runtime_video_streams_v1":
        raise ValueError("Crop ledger import requires orange_runtime_video_streams_v1.")
    if video_streams.get("frame_clock") != "recording_frame_id":
        raise ValueError(
            "Crop ledger import requires recording_frame_id as the frame clock."
        )
    streams = video_streams.get("streams")
    crop = streams.get("crop") if isinstance(streams, Mapping) else None
    if not isinstance(crop, Mapping) or crop.get("output_kind") != "crop":
        raise ValueError("Recording manifest has no valid crop output stream.")
    if crop.get("frame_clock") != "recording_frame_id":
        raise ValueError("Crop stream frame clock must be recording_frame_id.")
    if crop.get("video_pixel_coordinate_space") != "crop_frame_pixels":
        raise ValueError("Crop stream video pixels must use crop_frame_pixels.")
    if crop.get("source_geometry_coordinate_space") != "full_frame_pixels":
        raise ValueError("Crop stream source geometry must use full_frame_pixels.")
    manifest_camera = str(manifest.get("camera_id") or "").strip()
    crop_camera = str(crop.get("camera_id") or "").strip()
    if not manifest_camera or not crop_camera or manifest_camera != crop_camera:
        raise ValueError(
            "Crop stream camera_id must exactly match recording_manifest camera_id."
        )
    try:
        width = int(crop.get("width"))
        height = int(crop.get("height"))
        frame_count = int(crop.get("frame_count"))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Crop stream width, height, and frame_count must be integers."
        ) from exc
    if width <= 0 or height <= 0 or frame_count < 0:
        raise ValueError(
            "Crop stream width/height must be positive and frame_count non-negative."
        )
    metadata_path = _resolve_relative(
        recording_dir, crop.get("metadata"), label="metadata"
    )
    video_path = _resolve_relative(recording_dir, crop.get("video"), label="video")
    if not metadata_path.is_file():
        raise ValueError(f"Crop metadata does not exist: {metadata_path}")
    if not video_path.is_file():
        raise ValueError(f"Crop video does not exist: {video_path}")
    return crop, metadata_path, video_path, width, height


def _validate_current_run(
    stream_group: Any, publication: AcquisitionCropLedgerPublication
) -> None:
    runs = stream_group.get(ACQUISITION_CROP_LEDGER_RUNS_GROUP)
    if runs is None or publication.run_name not in runs:
        raise ValueError("Current crop ledger pointer names a missing immutable run.")
    run = runs[publication.run_name]
    attrs = dict(run.attrs)
    if attrs.get("publication_status") != "complete":
        raise ValueError("Current crop ledger run is not complete.")
    if attrs.get("record_sha256") != publication.record_sha256:
        raise ValueError("Current crop ledger digest does not match its immutable run.")
    for name in _ARRAY_NAMES:
        if name not in run or int(run[name].shape[0]) != publication.row_count:
            raise ValueError(
                f"Current crop ledger array {name!r} is missing or incomplete."
            )
    if publication.source_profile == ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION:
        for name in _COLLECTION_ARRAY_NAMES:
            if name not in run or int(run[name].shape[0]) != publication.row_count:
                raise ValueError(
                    f"Current collection crop ledger array {name!r} is missing or incomplete."
                )
        members = run.attrs.get("source_media_members")
        if not isinstance(members, list) or not members:
            raise ValueError(
                "Current collection crop ledger has no source member table."
            )


def publish_acquisition_crop_stream_ledger(
    stream_group: Any,
    recording_dir: Path,
    manifest: Mapping[str, Any],
    *,
    imported_at_utc: str | None = None,
) -> AcquisitionCropLedgerPublication:
    """Publish and pointer-link the complete crop ledger for one recording."""

    try:
        stream_group = zarr.open_group(
            store=stream_group.store_path.store,
            path=str(stream_group.path),
            mode="r+",
            use_consolidated=False,
        )
    except (AttributeError, TypeError):
        # In-memory/fake groups used by deterministic unit tests have no Zarr
        # store path. Their mappings are already the direct authority.
        pass

    crop, metadata_path, video_path, width, height = _validated_contract(
        Path(recording_dir), manifest
    )
    parsed = _parse_crop_metadata(metadata_path, width=width, height=height)
    expected_rows = int(crop["frame_count"])
    if parsed.row_count != expected_rows:
        raise ValueError(
            f"Crop metadata row count {parsed.row_count} does not match frame_count {expected_rows}."
        )
    video_fingerprint_attrs = source_stat_fingerprint_attrs(
        video_path,
        attr_prefix="source_video",
        extra={
            "stream_id": crop.get("stream_id"),
            "frame_count": expected_rows,
            "width": width,
            "height": height,
        },
    )
    metadata_sha256 = _sha256_file(metadata_path)
    sidecar_identities = _source_sidecar_identities(
        Path(recording_dir), crop, metadata_sha256=metadata_sha256
    )
    record = {
        "schema_id": ACQUISITION_CROP_LEDGER_SCHEMA_ID,
        "schema_version": ACQUISITION_CROP_LEDGER_SCHEMA_VERSION,
        "source_metadata_sha256": metadata_sha256,
        "source_sidecar_identities": sidecar_identities,
        "source_video_fingerprint": video_fingerprint_attrs["source_video_fingerprint"],
        "source_stream_contract": dict(crop),
        "source_columns": list(parsed.fieldnames),
        "row_count": parsed.row_count,
    }
    record_sha256 = hashlib.sha256(_canonical_json(record).encode("utf-8")).hexdigest()
    now = imported_at_utc or datetime.now(timezone.utc).isoformat()

    current_digest = str(stream_group.attrs.get("canonical_ledger_record_sha256") or "")
    current_run = str(stream_group.attrs.get("canonical_ledger_run") or "")
    if current_digest or current_run:
        if current_digest != record_sha256 or not current_run:
            raise ValueError(
                "Crop stream already has a different immutable canonical ledger; "
                "refusing to replace recording authority."
            )
        existing = AcquisitionCropLedgerPublication(
            status="complete",
            run_name=current_run,
            group_path=f"{ACQUISITION_CROP_LEDGER_RUNS_GROUP}/{current_run}",
            record_sha256=record_sha256,
            source_metadata_sha256=metadata_sha256,
            source_video_fingerprint=str(
                video_fingerprint_attrs["source_video_fingerprint"]
            ),
            row_count=parsed.row_count,
            detected_row_count=parsed.detected_row_count,
            blank_row_count=parsed.blank_row_count,
            imported_at_utc=str(
                stream_group.attrs.get("canonical_ledger_imported_at_utc") or now
            ),
            source_profile=ACQUISITION_CROP_SOURCE_PROFILE_SINGLE,
            idempotent=True,
        )
        _validate_current_run(stream_group, existing)
        return existing

    compact_time = _compact_utc_timestamp(now)
    run_name = f"crop_ledger_{compact_time}_{record_sha256[:12]}"
    runs = stream_group.require_group(ACQUISITION_CROP_LEDGER_RUNS_GROUP)
    if run_name in runs:
        raise ValueError(f"Crop ledger run collision: {run_name}")
    run = runs.create_group(run_name)
    run.attrs.update(
        {
            "schema_id": ACQUISITION_CROP_LEDGER_SCHEMA_ID,
            "schema_version": ACQUISITION_CROP_LEDGER_SCHEMA_VERSION,
            "publication_status": "publishing",
            "selector_eligible": False,
            "record_sha256": record_sha256,
            "source_metadata_sha256": metadata_sha256,
            "source_metadata_path": str(metadata_path),
            "source_video_path": str(video_path),
            "source_columns": list(parsed.fieldnames),
            "source_sidecar_identities": sidecar_identities,
            "source_stream_contract": dict(crop),
            "row_count": parsed.row_count,
            "created_at_utc": now,
            **video_fingerprint_attrs,
        }
    )
    stamp_geometry_preload_attrs(run)
    try:
        for name, values in parsed.arrays.items():
            create_geometry_preload_array(
                run,
                name,
                data=values,
                overwrite=False,
                attrs={"row_axis_semantics": "ordered_acquisition_crop_video_frame"},
            )
        run.attrs.update(
            {
                "categorical_code_maps": parsed.code_maps,
                "record": record,
                "detected_row_count": parsed.detected_row_count,
                "blank_row_count": parsed.blank_row_count,
                "publication_status": "complete",
                "completed_at_utc": now,
            }
        )
    except Exception as exc:
        run.attrs.update(
            {
                "publication_status": "failed",
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "failure": str(exc),
            }
        )
        raise

    publication = AcquisitionCropLedgerPublication(
        status="complete",
        run_name=run_name,
        group_path=f"{ACQUISITION_CROP_LEDGER_RUNS_GROUP}/{run_name}",
        record_sha256=record_sha256,
        source_metadata_sha256=metadata_sha256,
        source_video_fingerprint=str(
            video_fingerprint_attrs["source_video_fingerprint"]
        ),
        row_count=parsed.row_count,
        detected_row_count=parsed.detected_row_count,
        blank_row_count=parsed.blank_row_count,
        imported_at_utc=now,
        source_profile=ACQUISITION_CROP_SOURCE_PROFILE_SINGLE,
    )
    # Pointer-last publication: readers ignore every run not named here.
    stream_group.attrs.update(publication.attrs())
    return publication


def publish_acquisition_crop_stream_collection_ledger(
    stream_group: Any,
    recording_dir: Path,
    manifest: Mapping[str, Any],
    *,
    imported_at_utc: str | None = None,
) -> AcquisitionCropLedgerPublication:
    """Publish one immutable recording-level ledger for an ordered clip collection."""

    try:
        stream_group = zarr.open_group(
            store=stream_group.store_path.store,
            path=str(stream_group.path),
            mode="r+",
            use_consolidated=False,
        )
    except (AttributeError, TypeError):
        pass

    recording_path = Path(recording_dir)
    contract, members, parsed = _validated_collection_contract(recording_path, manifest)
    metadata_digest = hashlib.sha256(
        _canonical_json([member["crop_metadata_sha256"] for member in members]).encode(
            "utf-8"
        )
    ).hexdigest()
    media_digest = hashlib.sha256(
        _canonical_json(
            [
                {
                    "member_index": member["member_index"],
                    "crop": member["crop_video"],
                    "full": member["full_video"],
                }
                for member in members
            ]
        ).encode("utf-8")
    ).hexdigest()
    record = {
        "schema_id": ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_ID,
        "schema_version": ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_VERSION,
        "source_profile": ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION,
        "source_metadata_sha256": metadata_digest,
        "source_video_fingerprint": media_digest,
        "source_stream_contract": contract,
        "source_media_members": members,
        "source_columns": list(parsed.fieldnames),
        "row_count": parsed.row_count,
    }
    record_sha256 = hashlib.sha256(_canonical_json(record).encode("utf-8")).hexdigest()
    now = imported_at_utc or datetime.now(timezone.utc).isoformat()

    current_digest = str(stream_group.attrs.get("canonical_ledger_record_sha256") or "")
    current_run = str(stream_group.attrs.get("canonical_ledger_run") or "")
    if current_digest or current_run:
        if current_digest != record_sha256 or not current_run:
            raise ValueError(
                "Crop stream already has a different immutable canonical ledger; "
                "refusing to replace recording authority."
            )
        existing = AcquisitionCropLedgerPublication(
            status="complete",
            run_name=current_run,
            group_path=f"{ACQUISITION_CROP_LEDGER_RUNS_GROUP}/{current_run}",
            record_sha256=record_sha256,
            source_metadata_sha256=metadata_digest,
            source_video_fingerprint=media_digest,
            row_count=parsed.row_count,
            detected_row_count=parsed.detected_row_count,
            blank_row_count=parsed.blank_row_count,
            imported_at_utc=str(
                stream_group.attrs.get("canonical_ledger_imported_at_utc") or now
            ),
            source_profile=ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION,
            idempotent=True,
        )
        _validate_current_run(stream_group, existing)
        return existing

    compact_time = _compact_utc_timestamp(now)
    run_name = f"crop_collection_ledger_{compact_time}_{record_sha256[:12]}"
    runs = stream_group.require_group(ACQUISITION_CROP_LEDGER_RUNS_GROUP)
    if run_name in runs:
        raise ValueError(f"Crop collection ledger run collision: {run_name}")
    run = runs.create_group(run_name)
    run.attrs.update(
        {
            "schema_id": ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_ID,
            "schema_version": ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_VERSION,
            "publication_status": "publishing",
            "selector_eligible": False,
            "record_sha256": record_sha256,
            "source_profile": ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION,
            "source_metadata_sha256": metadata_digest,
            "source_video_fingerprint": media_digest,
            "source_columns": list(parsed.fieldnames),
            "source_stream_contract": contract,
            "source_media_members": members,
            "source_media_member_count": len(members),
            "row_count": parsed.row_count,
            "created_at_utc": now,
        }
    )
    stamp_geometry_preload_attrs(run)
    try:
        for name, values in parsed.arrays.items():
            create_geometry_preload_array(
                run,
                name,
                data=values,
                overwrite=False,
                attrs={
                    "row_axis_semantics": (
                        "ordered_recording_frame_across_acquisition_clip_members"
                    )
                },
            )
        run.attrs.update(
            {
                "categorical_code_maps": parsed.code_maps,
                "record": record,
                "detected_row_count": parsed.detected_row_count,
                "blank_row_count": parsed.blank_row_count,
                "publication_status": "complete",
                "completed_at_utc": now,
            }
        )
    except Exception as exc:
        run.attrs.update(
            {
                "publication_status": "failed",
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "failure": str(exc),
            }
        )
        raise

    publication = AcquisitionCropLedgerPublication(
        status="complete",
        run_name=run_name,
        group_path=f"{ACQUISITION_CROP_LEDGER_RUNS_GROUP}/{run_name}",
        record_sha256=record_sha256,
        source_metadata_sha256=metadata_digest,
        source_video_fingerprint=media_digest,
        row_count=parsed.row_count,
        detected_row_count=parsed.detected_row_count,
        blank_row_count=parsed.blank_row_count,
        imported_at_utc=now,
        source_profile=ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION,
    )
    stream_group.attrs.update(publication.attrs())
    return publication


def validate_current_acquisition_crop_stream_ledger(
    root: Any,
    *,
    expected_record_sha256: str | None = None,
) -> AcquisitionCropLedgerPublication:
    """Validate the pointer-selected ledger through the supplied metadata view."""

    analysis = root.get("analysis")
    parent = analysis.get("acquisition_video_streams") if analysis is not None else None
    streams = parent.get("streams") if parent is not None else None
    stream = streams.get("crop") if streams is not None else None
    if stream is None:
        raise ValueError("Analysis Zarr has no acquisition crop stream.")
    attrs = dict(stream.attrs)
    if attrs.get("canonical_ledger_status") != "complete":
        raise ValueError("Acquisition crop stream has no complete canonical ledger.")
    record_sha256 = str(attrs.get("canonical_ledger_record_sha256") or "")
    if expected_record_sha256 is not None and record_sha256 != expected_record_sha256:
        raise ValueError(
            "Canonical crop ledger digest differs from the expected publication."
        )
    publication = AcquisitionCropLedgerPublication(
        status="complete",
        run_name=str(attrs.get("canonical_ledger_run") or ""),
        group_path=str(attrs.get("canonical_ledger_path") or ""),
        record_sha256=record_sha256,
        source_metadata_sha256=str(
            attrs.get("canonical_ledger_source_metadata_sha256") or ""
        ),
        source_video_fingerprint=str(
            attrs.get("canonical_ledger_source_video_fingerprint") or ""
        ),
        row_count=int(attrs.get("canonical_ledger_row_count")),
        detected_row_count=int(attrs.get("canonical_ledger_detected_row_count")),
        blank_row_count=int(attrs.get("canonical_ledger_blank_row_count")),
        imported_at_utc=str(attrs.get("canonical_ledger_imported_at_utc") or ""),
        source_profile=str(
            attrs.get("canonical_ledger_source_profile")
            or ACQUISITION_CROP_SOURCE_PROFILE_SINGLE
        ),
    )
    if not publication.run_name or not publication.record_sha256:
        raise ValueError("Canonical crop ledger pointer identity is incomplete.")
    _validate_current_run(stream, publication)
    return publication


__all__ = [
    "ACQUISITION_CROP_LEDGER_RUNS_GROUP",
    "ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_ID",
    "ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_VERSION",
    "ACQUISITION_CROP_LEDGER_SCHEMA_ID",
    "ACQUISITION_CROP_LEDGER_SCHEMA_VERSION",
    "ACQUISITION_CROP_SOURCE_PROFILE_COLLECTION",
    "ACQUISITION_CROP_SOURCE_PROFILE_SINGLE",
    "AcquisitionCropLedgerPublication",
    "acquisition_crop_ledger_record_sha256",
    "publish_acquisition_crop_stream_collection_ledger",
    "publish_acquisition_crop_stream_ledger",
    "validate_current_acquisition_crop_stream_ledger",
]
