"""Registry ``provenance`` camera columns from Orange's recording snapshot.

Current-source (unified v2) recordings have no ``analysis_metadata`` group, so
their camera columns come from the sealed start snapshot (or the manifest's
unsealed ``recording_snapshot``). Legacy recordings keep reading the zarr blob.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import zarr

from fisheye.registry.db import Registry
from fisheye.registry.extractors.snapshot_camera import SnapshotCameraError
from tests.unit.fisheye.test_recording_import_authority_integration import (
    _publish_current_import,
)

CAMERA = "2010093"
SNAPSHOT_RELATIVE = "raw/acquisition/recording_snapshot_start.json"
CAMERA_COLUMNS = (
    "exposure",
    "exposure_unit",
    "gain",
    "frame_rate",
    "pixel_format",
    "binning",
    "adc",
    "camera_model",
    "camera_serial",
    "camera_metadata_json",
)


def _runtime(**overrides: Any) -> dict[str, Any]:
    runtime: dict[str, Any] = {
        "schema_id": "orange.camera.config",
        "schema_version": 4,
        "device_model_name": "HB-20000SBM",
        "device_serial_number": CAMERA,
        "exposure": 100,
        "gain": 256,
        "frame_rate": 100.0,
        "pixel_format": "Mono8",
        "roi": {"width": 4512, "height": 4512},
    }
    runtime.update(overrides)
    return runtime


def _snapshot_bytes(runtime: dict[str, Any]) -> bytes:
    snapshot = {
        "camera_runtime": {
            CAMERA: {"runtime": runtime, "coordinate_frame": {"origin": "top_left"}},
            "2010094": {"runtime": _runtime(device_serial_number="2010094", exposure=999)},
        }
    }
    return json.dumps(snapshot, sort_keys=True).encode("utf-8")


def _sealed(runtime: dict[str, Any]):
    def extra(recording_dir: Path) -> dict[str, object]:
        data = _snapshot_bytes(runtime)
        path = recording_dir / SNAPSHOT_RELATIVE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return {
            "source_transfer": {
                "source_to_parent_files": [
                    {
                        "relative_path": SNAPSHOT_RELATIVE,
                        "source": {
                            "path": "recording_snapshot_start.json",
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "size_bytes": len(data),
                        },
                    }
                ]
            }
        }

    return extra


def _named(runtime: dict[str, Any]):
    def extra(recording_dir: Path) -> dict[str, object]:
        path = recording_dir / "recording_snapshot.json"
        path.write_bytes(_snapshot_bytes(runtime))
        return {"recording_snapshot": "recording_snapshot.json"}

    return extra


def _camera_row(registry: Registry, dataset_id: str) -> dict[str, Any]:
    row = registry.conn.execute(
        f"SELECT {', '.join(CAMERA_COLUMNS)} FROM provenance WHERE dataset_id = ?;",
        (dataset_id,),
    ).fetchone()
    return dict(zip(CAMERA_COLUMNS, tuple(row)))


def _finalize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra):
    plan, receipt = _publish_current_import(tmp_path, monkeypatch, manifest_extra=extra)
    registry = Registry(tmp_path / "registry.sqlite")
    return plan, receipt, registry


EXPECTED_V2 = {
    "exposure": 100.0,
    "exposure_unit": "us",
    "gain": 256.0,
    "frame_rate": 100.0,
    "pixel_format": "Mono8",
    "binning": None,
    "adc": None,
    "camera_model": "HB-20000SBM",
    "camera_serial": CAMERA,
}


@pytest.mark.parametrize("source", ["sealed", "manifest_recording_snapshot"])
def test_current_source_import_fills_camera_columns_from_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    extra = _sealed(_runtime()) if source == "sealed" else _named(_runtime())
    plan, receipt, registry = _finalize(tmp_path, monkeypatch, extra)
    try:
        finalized = registry.finalize_current_source_import(
            zarr_path=plan.zarr_path, decided_by="pytest", receipt=receipt
        )
        dataset_id = finalized.identity.dataset_id
        row = _camera_row(registry, dataset_id)
        assert {k: row[k] for k in EXPECTED_V2} == EXPECTED_V2
        # Only this camera's flat runtime scalars; nested blocks are dropped.
        blob = json.loads(row["camera_metadata_json"])
        assert blob["exposure"] == 100 and "roi" not in blob
        # A receipt-bound refresh reproduces the same row.
        registry.refresh_bound_current_source_import(zarr_path=plan.zarr_path)
        assert _camera_row(registry, dataset_id) == row
    finally:
        registry.close()


def test_current_source_without_snapshot_leaves_camera_columns_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, receipt, registry = _finalize(tmp_path, monkeypatch, None)
    try:
        finalized = registry.finalize_current_source_import(
            zarr_path=plan.zarr_path, decided_by="pytest", receipt=receipt
        )
        row = _camera_row(registry, finalized.identity.dataset_id)
        assert row == {column: None for column in CAMERA_COLUMNS}
    finally:
        registry.close()


@pytest.mark.parametrize(
    "runtime, message",
    [
        (_runtime(schema_version=5), "version"),
        (_runtime(schema_version=4.0), "version"),
        (_runtime(schema_id="orange.camera.other"), "version"),
        (_runtime(device_serial_number="2010094"), "device_serial_number"),
    ],
    ids=["version_5", "version_float", "schema_id", "serial_mismatch"],
)
def test_current_source_import_refuses_untrusted_camera_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime: dict[str, Any], message: str
) -> None:
    plan, receipt, registry = _finalize(tmp_path, monkeypatch, _sealed(runtime))
    try:
        with pytest.raises(SnapshotCameraError, match=message):
            registry.finalize_current_source_import(
                zarr_path=plan.zarr_path, decided_by="pytest", receipt=receipt
            )
        assert registry.conn.execute("SELECT COUNT(*) FROM provenance;").fetchone()[0] == 0
        assert registry.conn.execute("SELECT COUNT(*) FROM datasets;").fetchone()[0] == 0
    finally:
        registry.close()


def test_bound_refresh_refuses_tampered_sealed_snapshot_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, receipt, registry = _finalize(tmp_path, monkeypatch, _sealed(_runtime()))
    try:
        finalized = registry.finalize_current_source_import(
            zarr_path=plan.zarr_path, decided_by="pytest", receipt=receipt
        )
        dataset_id = finalized.identity.dataset_id
        before = _camera_row(registry, dataset_id)
        path = plan.recording_dir / SNAPSHOT_RELATIVE
        tampered = _snapshot_bytes(_runtime(exposure=200))
        assert len(tampered) == path.stat().st_size
        path.write_bytes(tampered)
        with pytest.raises(SnapshotCameraError, match="differs from the sealed inventory"):
            registry.refresh_bound_current_source_import(zarr_path=plan.zarr_path)
        assert _camera_row(registry, dataset_id) == before
    finally:
        registry.close()


LEGACY_CAMERA_METADATA = {
    "device_model_name": "HB-20000SBM",
    "device_serial_number": 2010093,
    "exposure_us": "100",
    "camera_gain": 256,
    "fps": 100,
    "pixelFormat": "Mono8",
    "binning": 1,
    "bit_depth": 8,
    "nested": {"kept": True},
}
# Values the pre-change ``_extract_acquisition`` produced for the blob above.
LEGACY_EXPECTED = {
    "exposure": 100.0,
    "exposure_unit": "us",
    "gain": 256.0,
    "frame_rate": 100.0,
    "pixel_format": "Mono8",
    "binning": "1",
    "adc": "8",
    "camera_model": "HB-20000SBM",
    "camera_serial": "2010093",
    "camera_metadata_json": json.dumps(LEGACY_CAMERA_METADATA, sort_keys=True),
}


def test_legacy_registration_camera_columns_unchanged_and_never_read_snapshot(
    tmp_path: Path,
) -> None:
    recording_dir = tmp_path / "recordings" / "legacy"
    zarr_path = recording_dir / "zarr" / "analysis.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    root.attrs.update(
        {
            "recording_id": "legacy-recording",
            "session_uuid": "legacy-session",
            "zarr_purpose": "analysis",
        }
    )
    analysis = root.create_group("analysis_metadata")
    analysis.attrs["camera_metadata"] = json.dumps(LEGACY_CAMERA_METADATA)
    # A snapshot beside a legacy recording is not read by generic registration.
    (recording_dir / "recording_snapshot.json").write_bytes(
        _snapshot_bytes(_runtime(schema_version=99))
    )
    (recording_dir / "recording_manifest.json").write_text(
        json.dumps({"recording_snapshot": "recording_snapshot.json"}), encoding="utf-8"
    )
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        dataset_id = registry.register_from_root(root, zarr_path)
        assert _camera_row(registry, dataset_id) == LEGACY_EXPECTED
    finally:
        registry.close()


def test_legacy_registration_without_camera_metadata_stays_null(tmp_path: Path) -> None:
    zarr_path = tmp_path / "recordings" / "legacy" / "zarr" / "analysis.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    root.attrs.update({"recording_id": "legacy-recording", "session_uuid": "legacy-session"})
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        dataset_id = registry.register_from_root(root, zarr_path)
        assert _camera_row(registry, dataset_id) == {column: None for column in CAMERA_COLUMNS}
    finally:
        registry.close()
