"""Camera settings for the registry ``provenance`` camera columns.

Legacy imports store camera settings in ``analysis_metadata.camera_metadata``;
Orange-native recordings never get that group (they are not converted to the
legacy layout). Their camera settings are in Orange's recording snapshot at
``camera_runtime.<serial>.runtime`` (``orange.camera.config``), with the same
key names the legacy blob uses: ``device_model_name``,
``device_serial_number``, ``exposure`` (configured exposure in microseconds,
agent-contracts orange-palette/camera_exposure_host_clock_v1 §2), ``gain``
(raw sensor gain), ``frame_rate`` and ``pixel_format``. Both sources map to the
same columns and units through :func:`camera_provenance_fields`; nothing is
converted. The snapshot records no binning, so ``binning`` stays NULL for
snapshot recordings. Encoder settings are not camera settings; they are owned
by the ``acquisition_video_stream_encoders`` table, not by this module.

Snapshot sources, in order:

1. the sealed ``recording_snapshot_start.json`` (unified v2 recordings), whose
   bytes must match the digest and size the transfer sealed;
2. the snapshot the manifest names in ``recording_snapshot`` (earlier Orange
   external-IPC recordings, which sealed no digest).

No snapshot, or a snapshot without this camera, returns None. An unsupported
camera config version, a serial that is not this camera, a sealed digest or
size mismatch, or an unreadable or non-JSON snapshot is refused with
:class:`SnapshotCameraError`, which aborts the registry projection.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from fisheye.shared.acquisition_realtime_products import sealed_parent_files
from fisheye.shared.acquisition_video_streams import resolve_acquisition_manifest_file
from fisheye.shared.source_recording_identity import load_strict_json_object
from fisheye.shared.type_conversions import as_float

CAMERA_CONFIG_SCHEMA_ID = "orange.camera.config"
CAMERA_CONFIG_SCHEMA_VERSIONS = frozenset({4})
SEALED_START_SNAPSHOT = "recording_snapshot_start.json"
MANIFEST_NAME = "recording_manifest.json"
MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024


class SnapshotCameraError(ValueError):
    """The recording snapshot's camera settings cannot be trusted as given."""


def _first_value(payload: Mapping[str, Any], keys: tuple[str, ...]) -> Optional[Any]:
    return next((payload[key] for key in keys if payload.get(key) is not None), None)


def _text(value: Any) -> Optional[str]:
    return str(value) if value is not None else None


def camera_provenance_fields(camera_meta: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``provenance`` camera columns for one camera-settings mapping."""

    exposure = as_float(_first_value(camera_meta, ("exposure", "exposure_ms", "exposure_us")))
    return {
        "exposure": exposure,
        "exposure_unit": "us" if exposure is not None else None,
        "gain": as_float(_first_value(camera_meta, ("gain", "camera_gain"))),
        "frame_rate": as_float(_first_value(camera_meta, ("frame_rate", "fps", "framerate"))),
        "pixel_format": _text(_first_value(camera_meta, ("pixel_format", "pixelFormat"))),
        "binning": _text(_first_value(camera_meta, ("bin", "binning"))),
        "adc": _text(_first_value(camera_meta, ("adc", "bit_depth"))),
        "camera_model": _text(_first_value(camera_meta, ("device_model_name", "camera_model"))),
        "camera_serial": _text(
            _first_value(camera_meta, ("device_serial_number", "serial_number", "camera_id"))
        ),
        "camera_metadata_json": json.dumps(camera_meta, sort_keys=True) if camera_meta else None,
    }


def _snapshot(recording_dir: Path, manifest: Mapping[str, Any]) -> Optional[tuple[Any, str]]:
    sealed = (sealed_parent_files(manifest) or {}).get(SEALED_START_SNAPSHOT)
    if sealed is not None:
        relative = sealed["relative_path"]
        try:
            path = resolve_acquisition_manifest_file(recording_dir, relative, label=SEALED_START_SNAPSHOT)
            data = path.read_bytes()
        except (OSError, ValueError) as exc:
            raise SnapshotCameraError(f"sealed {SEALED_START_SNAPSHOT} is unreadable: {exc}") from exc
        digest = hashlib.sha256(data).hexdigest()
        if digest != sealed.get("sha256") or len(data) != sealed.get("size_bytes"):
            raise SnapshotCameraError(
                f"{relative} (sha256 {digest}, {len(data)} bytes) differs from the sealed inventory"
            )
        try:
            return json.loads(data), relative
        except ValueError as exc:
            raise SnapshotCameraError(f"{relative} is not JSON: {exc}") from exc
    named = manifest.get("recording_snapshot")
    if named is None:
        return None
    try:
        path = resolve_acquisition_manifest_file(recording_dir, named, label="recording_snapshot")
        return load_strict_json_object(path, max_bytes=MAX_SNAPSHOT_BYTES), named
    except ValueError as exc:
        raise SnapshotCameraError(f"manifest recording_snapshot is unusable: {exc}") from exc


def snapshot_camera_metadata(recording_dir: Path | str, camera_id: Any) -> Optional[Dict[str, Any]]:
    """The camera's ``orange.camera.config`` runtime scalars, or None."""

    if camera_id in (None, ""):
        return None
    recording_dir = Path(recording_dir)
    found = _snapshot(recording_dir, load_strict_json_object(recording_dir / MANIFEST_NAME))
    if found is None:
        return None
    snapshot, relative = found
    runtimes = snapshot.get("camera_runtime") if isinstance(snapshot, Mapping) else None
    entry = runtimes.get(str(camera_id)) if isinstance(runtimes, Mapping) else None
    runtime = entry.get("runtime") if isinstance(entry, Mapping) else None
    if not isinstance(runtime, Mapping):
        return None
    version = runtime.get("schema_version")
    if (
        runtime.get("schema_id") != CAMERA_CONFIG_SCHEMA_ID
        or type(version) is not int
        or version not in CAMERA_CONFIG_SCHEMA_VERSIONS
    ):
        raise SnapshotCameraError(
            f"{relative} camera_runtime.{camera_id}.runtime must be {CAMERA_CONFIG_SCHEMA_ID!r} "
            f"version {sorted(CAMERA_CONFIG_SCHEMA_VERSIONS)}, not {runtime.get('schema_id')!r} {version!r}"
        )
    if str(runtime.get("device_serial_number")) != str(camera_id):
        raise SnapshotCameraError(
            f"{relative} camera_runtime.{camera_id}.runtime.device_serial_number is "
            f"{runtime.get('device_serial_number')!r}"
        )
    return {key: value for key, value in runtime.items() if not isinstance(value, (Mapping, list))}


__all__ = [
    "SnapshotCameraError",
    "camera_provenance_fields",
    "snapshot_camera_metadata",
]
