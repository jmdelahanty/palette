"""Read-only resolution of the sealed live-acquisition detection sources.

One analysis Zarr supplies three immutable records that a live-acquisition
canonical detect run binds:

* the acquisition camera-frame record (frame domain, native pixel extent,
  camera serial), resolved exactly as native detection resolves it;
* the pointer-selected acquisition crop ledger run, selected by the caller's
  ``record_sha256`` and recomputed from its sealed ``record``;
* the realtime-products record, selected by the caller's ``record_sha256``,
  which names the detector engine that ran on the rig.

Everything here opens the archive read-only through direct (unconsolidated)
metadata and never writes.  Refusals are
:class:`~fisheye.detection.acquisition_live_binding.AcquisitionLiveDetectionRefusal`
with stable codes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import zarr

from fisheye.cluster.native_detection_authority import load_native_archive_authority
from fisheye.detection.acquisition_live_binding import (
    LEDGER_BINDING_ARRAYS,
    AcquisitionCropLedgerRows,
    AcquisitionLiveDetectionRefusal,
)
from fisheye.shared.acquisition_crop_stream_ledger import (
    ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_ID,
    ACQUISITION_CROP_LEDGER_SCHEMA_ID,
    acquisition_crop_ledger_record_sha256,
    validate_current_acquisition_crop_stream_ledger,
)
from fisheye.shared.acquisition_realtime_products import (
    REALTIME_PRODUCTS_GROUP,
    read_realtime_products_record,
)


METADATA_READ_MODE = "direct_unconsolidated"
CROP_STREAM_GROUP = "analysis/acquisition_video_streams/streams/crop"
_SHA256_CHARS = frozenset("0123456789abcdef")
_MODEL_ARTIFACT_KIND_BY_BACKEND = {"tensorrt": "tensorrt_engine"}


def _refuse(code: str, message: str) -> None:
    raise AcquisitionLiveDetectionRefusal(code, message)


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _SHA256_CHARS


@dataclass(frozen=True)
class _Target:
    recording_id: str
    analysis_zarr: Path


@dataclass(frozen=True)
class AcquisitionLiveDetectionSources:
    """Every sealed source a live canonical detect run binds, read-only."""

    analysis_zarr: Path
    recording_identity: str
    camera_serial: str
    n_frames: int
    source_width: int
    source_height: int
    source_frame_authority: Mapping[str, str]
    source_pixel_authority: Mapping[str, str]
    ledger: AcquisitionCropLedgerRows = field(repr=False)
    ledger_binding: Mapping[str, object]
    realtime_binding: Mapping[str, object]
    realtime_products_schema: Mapping[str, object]
    model_artifact: Mapping[str, object]
    realtime_rows_by_status: Mapping[str, object] | None
    metadata_read_mode: str = METADATA_READ_MODE


def open_archive_read_only(analysis_zarr: Path) -> Any:
    archive = Path(analysis_zarr).expanduser().resolve()
    if not archive.is_dir() or archive.suffix != ".zarr":
        _refuse("analysis_zarr_missing", f"analysis Zarr not found: {archive}")
    return zarr.open_group(str(archive), mode="r", use_consolidated=False)


def _load_ledger(
    root: Any,
    *,
    camera_serial: str,
    ledger_record_sha256: str,
) -> tuple[AcquisitionCropLedgerRows, dict[str, object]]:
    try:
        stream = root[CROP_STREAM_GROUP]
    except KeyError:
        _refuse("ledger_missing", "analysis Zarr has no acquisition crop stream")
    pointer = str(stream.attrs.get("canonical_ledger_record_sha256") or "")
    if pointer != ledger_record_sha256:
        _refuse(
            "ledger_record_digest_mismatch",
            f"the crop stream selects ledger record {pointer or None!r}, not "
            f"{ledger_record_sha256!r}",
        )
    try:
        publication = validate_current_acquisition_crop_stream_ledger(
            root, expected_record_sha256=ledger_record_sha256
        )
    except (KeyError, TypeError, ValueError) as exc:
        _refuse("ledger_invalid", str(exc))
    run = stream["ledger_runs"][publication.run_name]
    attrs = dict(run.attrs)
    record = attrs.get("record")
    if not isinstance(record, Mapping):
        _refuse("ledger_record_stale", "ledger run has no sealed record")
    if acquisition_crop_ledger_record_sha256(record) != ledger_record_sha256:
        _refuse(
            "ledger_record_stale",
            "the ledger run's sealed record no longer hashes to its record_sha256",
        )
    schema_id = str(record.get("schema_id") or "")
    if schema_id not in {
        ACQUISITION_CROP_LEDGER_SCHEMA_ID,
        ACQUISITION_CROP_COLLECTION_LEDGER_SCHEMA_ID,
    } or attrs.get("schema_id") != schema_id:
        _refuse("ledger_schema_unsupported", f"ledger schema {schema_id!r} is unsupported")
    schema_version = record.get("schema_version")
    if type(schema_version) is not int or schema_version != attrs.get("schema_version"):
        _refuse("ledger_schema_unsupported", "ledger schema_version is inconsistent")
    row_count = record.get("row_count")
    if type(row_count) is not int or row_count != publication.row_count:
        _refuse("ledger_record_stale", "ledger record row_count differs from its pointer")
    contract = record.get("source_stream_contract")
    if not isinstance(contract, Mapping):
        _refuse("ledger_contract_missing", "ledger record has no source stream contract")
    if str(contract.get("camera_id") or "") != camera_serial:
        _refuse(
            "camera_mismatch",
            f"ledger stream camera {contract.get('camera_id')!r} differs from "
            f"the acquisition camera {camera_serial!r}",
        )
    if contract.get("source_geometry_coordinate_space") != "full_frame_pixels":
        _refuse(
            "coordinate_space_unsupported",
            "ledger stream source geometry is not full_frame_pixels",
        )
    if contract.get("frame_clock") != "recording_frame_id":
        _refuse("frame_clock_unsupported", "ledger stream frame clock is not recording_frame_id")
    code_maps = attrs.get("categorical_code_maps")
    if not isinstance(code_maps, Mapping):
        _refuse("ledger_code_map_missing", "ledger run has no categorical code maps")
    arrays: dict[str, np.ndarray] = {}
    for name in LEDGER_BINDING_ARRAYS:
        if name not in run:
            _refuse("ledger_array_missing", f"ledger run lacks {name!r}")
        arrays[name] = np.asarray(run[name][...])
    rows = AcquisitionCropLedgerRows(
        run_name=publication.run_name,
        record_sha256=ledger_record_sha256,
        schema_id=schema_id,
        schema_version=int(schema_version),
        camera_serial=str(contract.get("camera_id")),
        row_count=int(publication.row_count),
        detected_row_count=int(publication.detected_row_count),
        blank_row_count=int(publication.blank_row_count),
        code_maps={str(k): dict(v) for k, v in code_maps.items()},
        arrays=arrays,
    )
    binding: dict[str, object] = {
        "record_ref": f"/{CROP_STREAM_GROUP}/ledger_runs/{publication.run_name}@record",
        "record_sha256": ledger_record_sha256,
        "run_name": publication.run_name,
        "schema_id": schema_id,
        "schema_version": int(schema_version),
        "row_count": int(publication.row_count),
        "detected_row_count": int(publication.detected_row_count),
        "blank_row_count": int(publication.blank_row_count),
    }
    return rows, binding


def _load_realtime(
    root: Any,
    *,
    camera_serial: str,
    n_frames: int,
    realtime_products_record_sha256: str,
) -> tuple[dict[str, object], dict[str, object], dict[str, object], Any]:
    try:
        record = read_realtime_products_record(root)
    except Exception as exc:  # RealtimeProductsError and malformed attrs
        _refuse("realtime_products_invalid", str(exc))
    if record is None:
        _refuse("realtime_products_missing", f"analysis Zarr has no {REALTIME_PRODUCTS_GROUP}")
    if record.get("record_sha256") != realtime_products_record_sha256:
        _refuse(
            "realtime_products_digest_mismatch",
            f"the archive holds realtime-products record "
            f"{record.get('record_sha256')!r}, not {realtime_products_record_sha256!r}",
        )
    if str(record.get("camera_id") or "") != camera_serial:
        _refuse(
            "camera_mismatch",
            f"realtime-products camera {record.get('camera_id')!r} differs from "
            f"the acquisition camera {camera_serial!r}",
        )
    if record.get("declared") is not True:
        _refuse("realtime_products_undeclared", "the rig declared no realtime products")
    products = record.get("products")
    detections = products.get("detections") if isinstance(products, Mapping) else None
    if not isinstance(detections, Mapping) or detections.get("status") != "present":
        _refuse("realtime_detections_absent", "realtime detections are not present")
    first = detections.get("first_recording_frame_id")
    last = detections.get("last_recording_frame_id")
    if first != 1 or last != n_frames:
        _refuse(
            "realtime_frame_coverage_mismatch",
            f"realtime detections cover recording frames {first!r}..{last!r}; the "
            f"camera-frame record declares 1..{n_frames}",
        )
    model = detections.get("model")
    model_ref = detections.get("model_ref")
    if not isinstance(model, Mapping) or not isinstance(model_ref, Mapping):
        _refuse("model_identity_incomplete", "realtime detections name no model")
    engine = model.get("engine_sha256")
    for name in ("engine_sha256", "weights_sha256", "onnx_sha256"):
        if not _is_sha256(model.get(name)):
            _refuse("model_identity_incomplete", f"realtime detect model lacks {name}")
    if not str(model.get("model_id") or "").strip():
        _refuse("model_identity_incomplete", "realtime detect model lacks model_id")
    if model_ref.get("engine_sha256") != engine or (
        model_ref.get("weights_sha256") not in (None, model.get("weights_sha256"))
    ):
        _refuse(
            "model_identity_inconsistent",
            "realtime model_ref and the start-snapshot model block disagree",
        )
    kind = _MODEL_ARTIFACT_KIND_BY_BACKEND.get(str(model.get("backend") or ""))
    if kind is None:
        _refuse(
            "model_backend_unsupported",
            f"realtime detect backend {model.get('backend')!r} has no declared "
            "artifact kind",
        )
    line_schema = detections.get("line_schema")
    if not isinstance(line_schema, Mapping):
        _refuse("realtime_products_invalid", "realtime detections lack a line schema")
    producer_schema = record.get("producer_schema")
    if not isinstance(producer_schema, Mapping):
        _refuse("realtime_products_invalid", "realtime record lacks its producer schema")
    binding: dict[str, object] = {
        "record_ref": f"/{REALTIME_PRODUCTS_GROUP}@record",
        "record_sha256": realtime_products_record_sha256,
        "event_line_schema": {
            "schema_id": str(line_schema.get("schema_id")),
            "schema_version": line_schema.get("schema_version"),
        },
        "frame_identity_key": str(detections.get("frame_identity_key") or ""),
        "first_recording_frame_id": first,
        "last_recording_frame_id": last,
        "row_count": detections.get("row_count"),
    }
    model_artifact: dict[str, object] = {
        "artifact_kind": kind,
        "sha256": engine,
        "model_id": str(model.get("model_id")),
        "weights_sha256": model.get("weights_sha256"),
        "onnx_sha256": model.get("onnx_sha256"),
    }
    schema = {
        "schema_id": str(producer_schema.get("schema_id")),
        "schema_version": producer_schema.get("schema_version"),
    }
    return binding, model_artifact, schema, detections.get("rows_by_status")


def load_acquisition_live_detection_sources(
    analysis_zarr: Path,
    *,
    recording_identity: str,
    ledger_record_sha256: str,
    realtime_products_record_sha256: str,
) -> AcquisitionLiveDetectionSources:
    """Resolve and cross-check every live source, without writing anything."""

    archive = Path(analysis_zarr).expanduser().resolve()
    identity = str(recording_identity).strip()
    for name, value in (
        ("ledger_record_sha256", ledger_record_sha256),
        ("realtime_products_record_sha256", realtime_products_record_sha256),
    ):
        if not _is_sha256(value):
            _refuse("argument_invalid", f"{name} must be a lowercase SHA-256 digest")
    root = open_archive_read_only(archive)
    archive_identity = str(root.attrs.get("recording_id") or "").strip()
    if not identity or archive_identity != identity:
        _refuse(
            "recording_identity_mismatch",
            f"archive recording_id {archive_identity!r} differs from {identity!r}",
        )
    try:
        authority = load_native_archive_authority(_Target(identity, archive))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        _refuse("acquisition_authority_invalid", str(exc))
    root_camera = str(root.attrs.get("camera_id") or "").strip()
    if root_camera and root_camera != authority.camera_serial:
        _refuse(
            "camera_mismatch",
            f"archive camera_id {root_camera!r} differs from the acquisition "
            f"camera {authority.camera_serial!r}",
        )
    ledger, ledger_binding = _load_ledger(
        root,
        camera_serial=authority.camera_serial,
        ledger_record_sha256=ledger_record_sha256,
    )
    if ledger.row_count != authority.n_frames:
        _refuse(
            "ledger_row_count_mismatch",
            f"ledger has {ledger.row_count} rows; the camera-frame record "
            f"declares {authority.n_frames} frames",
        )
    realtime_binding, model_artifact, schema, rows_by_status = _load_realtime(
        root,
        camera_serial=authority.camera_serial,
        n_frames=authority.n_frames,
        realtime_products_record_sha256=realtime_products_record_sha256,
    )
    pointer = {
        "record_ref": authority.frame.record_ref,
        "record_sha256": authority.frame.record_sha256,
    }
    return AcquisitionLiveDetectionSources(
        analysis_zarr=archive,
        recording_identity=identity,
        camera_serial=authority.camera_serial,
        n_frames=authority.n_frames,
        source_width=authority.source_width,
        source_height=authority.source_height,
        source_frame_authority=dict(pointer),
        source_pixel_authority={
            "record_ref": authority.pixel.record_ref,
            "record_sha256": authority.pixel.record_sha256,
        },
        ledger=ledger,
        ledger_binding=ledger_binding,
        realtime_binding=realtime_binding,
        realtime_products_schema=schema,
        model_artifact=model_artifact,
        realtime_rows_by_status=(
            dict(rows_by_status) if isinstance(rows_by_status, Mapping) else None
        ),
    )


def inspect_detect_family(root: Any) -> dict[str, object]:
    """Report the detect family's runs and every selector/authority attr."""

    from fisheye.analysis_workflows.native_canonical_detection_publication import (
        active_detection_family_attrs,
    )

    if "detect_runs" not in root:
        return {"present": False, "runs": [], "active_attrs": {}, "active": False}
    family = root["detect_runs"]
    active = active_detection_family_attrs(dict(family.attrs))
    return {
        "present": True,
        "runs": sorted(str(name) for name in family.group_keys()),
        "active_attrs": active,
        "active": bool(active),
    }


__all__ = [
    "AcquisitionLiveDetectionSources",
    "METADATA_READ_MODE",
    "inspect_detect_family",
    "load_acquisition_live_detection_sources",
    "open_archive_read_only",
]
