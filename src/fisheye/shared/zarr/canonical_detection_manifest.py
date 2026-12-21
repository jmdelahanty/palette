"""Exact persisted manifest and source evidence for canonical detections.

Run-manifest v1 binds a legacy-to-canonical conversion; run-manifest v2 binds a
native detector publication.  Both carry the same canonical logical array
schema v1 and remain selector-ineligible until a separate activation gate.
Run-manifest v3 adds the coordinate catalog and an explicit
``source_evidence_kind``: ``legacy_conversion``, ``native_detection``, or the
additive ``acquisition_live_detection`` (the rig's live detector as selected by
the acquisition crop ledger; v3 only).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from fisheye.shared.zarr.array_factory import (
    validate_array_metadata_declaration_from_plan,
)
from fisheye.shared.zarr.benchmark_runtime import sha256_array, sha256_file
from fisheye.shared.zarr.coordinate_manifest import (
    build_coordinate_catalog_envelope,
    validate_coordinate_catalog_envelope,
)
from fisheye.shared.zarr.detection_schema import (
    CANONICAL_DETECTION_SCHEMA_V1,
    CanonicalDetectionDimensions,
)
from fisheye.shared.zarr.detection_storage import (
    CanonicalDetectionStoragePlanSet,
    plan_canonical_detection_storage,
)
from fisheye.shared.zarr.manifest_digest import (
    CANONICAL_JSON_DIGEST_ALGORITHM,
    canonical_json_bytes,
    canonical_json_sha256,
    metadata_without_empty_group_consolidation,
)
from fisheye.shared.zarr.storage_profiles import storage_profile_from_manifest


CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_ID = "palette.canonical_detection.run_manifest"
CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_VERSION = 1
CANONICAL_DETECTION_NATIVE_RUN_MANIFEST_SCHEMA_VERSION = 2
CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION = 3
CANONICAL_DETECTION_RUN_MANIFEST_ATTRIBUTE = "run_manifest"
CANONICAL_DETECTION_RUN_MANIFEST_PERSISTED_PATH = (
    "detect_runs/<run>/zarr.json.attributes.run_manifest"
)
CANONICAL_DETECTION_AUTHORITY_CONTRACT_ATTR = (
    "canonical_detection_authority_contract"
)
CANONICAL_DETECTION_AUTHORITY_DIGEST_ATTR = (
    "canonical_detection_manifest_digest"
)
CANONICAL_DETECTION_AUTHORITY_CONTRACT_V3 = (
    "palette.canonical_detection.run_manifest.v3"
)
CANONICAL_DETECTION_LOGICAL_CONTENT_SCHEMA_ID = (
    "palette.canonical_detection.logical_content"
)
CANONICAL_DETECTION_LOGICAL_CONTENT_SCHEMA_VERSION = 1
CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID = (
    "palette.canonical_detection.legacy_source_evidence"
)
CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_VERSION = 1
CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_ID = (
    "palette.canonical_detection.native_source_evidence"
)
CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_VERSION = 1
CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_ID = (
    "palette.canonical_detection.acquisition_live_source_evidence"
)
CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_VERSION = 1
# Run-manifest v3 source kinds.  ``acquisition_live_detection`` is additive:
# the rig's live detector, as selected by the acquisition crop ledger, bound
# to the realtime-products model record.  It exists only in v3 manifests.
CANONICAL_DETECTION_SOURCE_KIND_LEGACY = "legacy_conversion"
CANONICAL_DETECTION_SOURCE_KIND_NATIVE = "native_detection"
CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE = "acquisition_live_detection"
CANONICAL_DETECTION_V3_SOURCE_EVIDENCE_KINDS = (
    CANONICAL_DETECTION_SOURCE_KIND_LEGACY,
    CANONICAL_DETECTION_SOURCE_KIND_NATIVE,
    CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE,
)
ACQUISITION_LIVE_SOURCE_KIND = "acquisition_live_detector"
ACQUISITION_LIVE_PRODUCER_ID = "orange_live_acquisition"
ACQUISITION_LIVE_LEDGER_RECORD_DIGEST_ALGORITHM = (
    "sha256_sorted_compact_ascii_json_v1"
)
ACQUISITION_LIVE_REALTIME_RECORD_DIGEST_ALGORITHM = (
    "sha256_sorted_compact_ascii_json_excluding_record_sha256_v1"
)
ACQUISITION_LIVE_COORDINATE_CONVENTION = {
    "declared_coordinate_space": "full_frame_pixels",
    "declared_layout": "xywh_top_left",
    "declared_semantics": "selected_postprocessed_model_detection",
    "conversion": (
        "full_frame_pixels_xywh_top_left_to_canonical_cxcywh_normalized_v1"
    ),
    "correction_applied": "none",
}
ACQUISITION_LIVE_ROW_SELECTION_POLICY = (
    "acquisition_ledger_selected_detection_one_row_per_detected_frame_v1"
)
ACQUISITION_LIVE_FAILED_CROP_POLICY = "no_detection_row_for_blank_frame_v1"
ACQUISITION_LIVE_SELECTION_POLICIES = frozenset({"largest_detection_by_confidence"})
ACQUISITION_LIVE_MODEL_ARTIFACT_KINDS = frozenset({"tensorrt_engine"})
CANONICAL_DETECTION_METADATA_DECLARATIONS_SCHEMA_ID = (
    "palette.canonical_detection.metadata_declarations"
)
CANONICAL_DETECTION_METADATA_DECLARATIONS_SCHEMA_VERSION = 1
CANONICAL_DETECTION_ARRAY_DIGEST_ALGORITHM = "sha256_c_contiguous_bytes_v1"
CANONICAL_DETECTION_METADATA_DIGEST_SCOPE = (
    "normalized_group_and_array_declarations_excluding_attributes"
)
NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_ID = (
    "palette.native_canonical_detection.production_publication"
)
NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_VERSION = 1
CLIPPED_NATIVE_DETECTION_ASSEMBLY_SCHEMA_ID = (
    "palette.clipped_detection.native_assembly"
)
CLIPPED_NATIVE_DETECTION_ASSEMBLY_SCHEMA_VERSION = 1
_LEGACY_NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_ID = (
    "palette.native_canonical_detection_publication"
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LEGACY_SOURCE_ARRAY_PATHS = (
    "frame_indices",
    "bbox_norm_coords",
    "scores",
    "class_ids",
)


def _require_sha256(value: object, *, name: str) -> str:
    normalized = str(value).strip().lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
    return normalized


def _require_text(value: object, *, name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{name} cannot be empty.")
    return normalized


def _require_run_id(value: object, *, name: str = "run_id") -> str:
    normalized = _require_text(value, name=name)
    if "/" in normalized:
        raise ValueError(f"{name} must be one path-safe group name.")
    return normalized


def _array_values(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    try:
        return np.asarray(value[...])
    except (IndexError, KeyError, TypeError):
        return np.asarray(value)


def canonical_detection_logical_content_document(
    arrays: Mapping[str, Any],
    *,
    dimensions: CanonicalDetectionDimensions,
) -> dict[str, object]:
    """Describe every decoded canonical array with an exact content digest."""

    CANONICAL_DETECTION_SCHEMA_V1.require(arrays, dimensions=dimensions)
    expected = set(CANONICAL_DETECTION_SCHEMA_V1.binding_paths)
    if set(arrays) != expected:
        raise ValueError("Canonical logical content requires the exact array set.")
    declarations: dict[str, object] = {}
    for path in CANONICAL_DETECTION_SCHEMA_V1.binding_paths:
        values = _array_values(arrays[path])
        declarations[path] = {
            "shape": list(values.shape),
            "dtype": str(values.dtype),
            "digest_algorithm": CANONICAL_DETECTION_ARRAY_DIGEST_ALGORITHM,
            "sha256": sha256_array(values),
        }
    document: dict[str, object] = {
        "schema_id": CANONICAL_DETECTION_LOGICAL_CONTENT_SCHEMA_ID,
        "schema_version": CANONICAL_DETECTION_LOGICAL_CONTENT_SCHEMA_VERSION,
        "logical_schema": {
            "id": CANONICAL_DETECTION_SCHEMA_V1.schema_id,
            "version": CANONICAL_DETECTION_SCHEMA_V1.schema_version,
        },
        "dimensions": dimensions.as_manifest(),
        "arrays": declarations,
    }
    canonical_json_bytes(document)
    return document


def canonical_detection_logical_content_digest(
    arrays: Mapping[str, Any],
    *,
    dimensions: CanonicalDetectionDimensions,
) -> str:
    return canonical_json_sha256(
        canonical_detection_logical_content_document(
            arrays,
            dimensions=dimensions,
        )
    )


def build_legacy_detection_source_evidence(
    source_group: Any,
    *,
    source_group_path: Path,
    source_run_id: str,
    recording_identity: str,
) -> dict[str, object]:
    """Bind a read-only legacy source before canonical conversion."""

    resolved_path = source_group_path.expanduser().resolve()
    metadata_path = resolved_path / "zarr.json"
    if not metadata_path.is_file():
        raise ValueError(f"Legacy source lacks direct metadata: {resolved_path}")
    arrays: dict[str, object] = {}
    for path in _LEGACY_SOURCE_ARRAY_PATHS:
        try:
            values = _array_values(source_group[path])
        except KeyError as exc:
            raise ValueError(f"Legacy source lacks {path!r}.") from exc
        arrays[path] = {
            "shape": list(values.shape),
            "dtype": str(values.dtype),
            "digest_algorithm": CANONICAL_DETECTION_ARRAY_DIGEST_ALGORITHM,
            "sha256": sha256_array(values),
        }
    evidence: dict[str, object] = {
        "schema_id": CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID,
        "schema_version": CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_VERSION,
        "source_open_mode": "read_only_direct_metadata",
        "source_group_path": str(resolved_path),
        "source_run_id": _require_run_id(source_run_id, name="source_run_id"),
        "recording_identity": _require_text(
            recording_identity,
            name="recording_identity",
        ),
        "source_group_metadata_sha256": sha256_file(metadata_path),
        "source_arrays_digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
        "source_arrays_digest": canonical_json_sha256(arrays),
        "source_arrays": arrays,
        "conversion": "legacy_sparse_detection_to_canonical_detection_v1",
    }
    validate_legacy_detection_source_evidence(evidence)
    return evidence


def validate_legacy_detection_source_evidence(
    evidence: Mapping[str, Any],
) -> tuple[str, ...]:
    errors: list[str] = []
    expected_fields = {
        "schema_id",
        "schema_version",
        "source_open_mode",
        "source_group_path",
        "source_run_id",
        "recording_identity",
        "source_group_metadata_sha256",
        "source_arrays_digest_algorithm",
        "source_arrays_digest",
        "source_arrays",
        "conversion",
    }
    if set(evidence) != expected_fields:
        errors.append("legacy source evidence has an unexpected field set")
    if evidence.get("schema_id") != CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID:
        errors.append("legacy source evidence schema_id mismatch")
    if (
        evidence.get("schema_version")
        != CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_VERSION
    ):
        errors.append("legacy source evidence schema_version mismatch")
    if evidence.get("source_open_mode") != "read_only_direct_metadata":
        errors.append("legacy source evidence open mode mismatch")
    if evidence.get("conversion") != (
        "legacy_sparse_detection_to_canonical_detection_v1"
    ):
        errors.append("legacy source evidence conversion mismatch")
    for name in ("source_group_path", "source_run_id", "recording_identity"):
        try:
            _require_text(evidence.get(name), name=name)
        except ValueError as exc:
            errors.append(str(exc))
    try:
        _require_run_id(evidence.get("source_run_id"), name="source_run_id")
        _require_sha256(
            evidence.get("source_group_metadata_sha256"),
            name="source_group_metadata_sha256",
        )
    except ValueError as exc:
        errors.append(str(exc))
    arrays = evidence.get("source_arrays")
    if not isinstance(arrays, Mapping) or set(arrays) != set(
        _LEGACY_SOURCE_ARRAY_PATHS
    ):
        errors.append("legacy source evidence array declarations are not exact")
    else:
        for path in _LEGACY_SOURCE_ARRAY_PATHS:
            item = arrays[path]
            if not isinstance(item, Mapping) or set(item) != {
                "shape",
                "dtype",
                "digest_algorithm",
                "sha256",
            }:
                errors.append(f"legacy source declaration is invalid at {path!r}")
                continue
            if item.get("digest_algorithm") != (
                CANONICAL_DETECTION_ARRAY_DIGEST_ALGORITHM
            ):
                errors.append(f"legacy source digest algorithm mismatch at {path!r}")
            if not isinstance(item.get("shape"), list) or not all(
                type(value) is int and value >= 0 for value in item.get("shape", [])
            ):
                errors.append(f"legacy source shape is invalid at {path!r}")
            if not str(item.get("dtype") or "").strip():
                errors.append(f"legacy source dtype is invalid at {path!r}")
            try:
                _require_sha256(item.get("sha256"), name=f"{path} sha256")
            except ValueError as exc:
                errors.append(str(exc))
        if evidence.get("source_arrays_digest_algorithm") != (
            CANONICAL_JSON_DIGEST_ALGORITHM
        ):
            errors.append("legacy source array digest algorithm mismatch")
        if evidence.get("source_arrays_digest") != canonical_json_sha256(arrays):
            errors.append("legacy source array digest mismatch")
    try:
        canonical_json_bytes(evidence)
    except (TypeError, ValueError) as exc:
        errors.append(f"legacy source evidence is not strict JSON: {exc}")
    return tuple(dict.fromkeys(errors))


def _native_authority_record(
    value: Mapping[str, Any],
    *,
    name: str,
) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {"record_ref", "record_sha256"}:
        raise ValueError(
            f"{name} must contain exact record_ref and record_sha256 fields."
        )
    return {
        "record_ref": _require_text(value.get("record_ref"), name=f"{name}.record_ref"),
        "record_sha256": _require_sha256(
            value.get("record_sha256"),
            name=f"{name}.record_sha256",
        ),
    }


def build_native_detection_source_evidence(
    *,
    dimensions: CanonicalDetectionDimensions,
    recording_identity: str,
    producer_id: str,
    producer_version: str,
    source_frame_authority: Mapping[str, Any],
    source_pixel_authority: Mapping[str, Any],
    model_artifact_sha256: str,
    run_provenance: Mapping[str, Any],
) -> dict[str, object]:
    """Build exact source evidence for a native canonical detector publication."""

    canonical_json_bytes(run_provenance)
    source_dimensions = {
        "n_frames": dimensions.n_frames,
        "source_width": dimensions.source_width,
        "source_height": dimensions.source_height,
    }
    evidence: dict[str, object] = {
        "schema_id": CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_ID,
        "schema_version": CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_VERSION,
        "source_kind": "native_detector",
        "recording_identity": _require_text(
            recording_identity,
            name="recording_identity",
        ),
        "source_dimensions": source_dimensions,
        "source_frame_authority": _native_authority_record(
            source_frame_authority,
            name="source_frame_authority",
        ),
        "source_pixel_authority": _native_authority_record(
            source_pixel_authority,
            name="source_pixel_authority",
        ),
        "model_artifact": {
            "role": "detect_model",
            "sha256": _require_sha256(
                model_artifact_sha256,
                name="model_artifact_sha256",
            ),
        },
        "producer": {
            "id": _require_text(producer_id, name="producer_id"),
            "version": _require_text(producer_version, name="producer_version"),
        },
        "run_provenance": {
            "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
            "digest": canonical_json_sha256(run_provenance),
            "document": dict(run_provenance),
        },
    }
    errors = validate_native_detection_source_evidence(
        evidence,
        dimensions=dimensions,
    )
    if errors:
        raise ValueError(
            "Invalid native detection source evidence: " + "; ".join(errors)
        )
    return evidence


def validate_native_detection_source_evidence(
    evidence: Mapping[str, Any],
    *,
    dimensions: CanonicalDetectionDimensions | None = None,
) -> tuple[str, ...]:
    """Validate native detector evidence independently of writer implementation."""

    errors: list[str] = []
    expected_fields = {
        "schema_id",
        "schema_version",
        "source_kind",
        "recording_identity",
        "source_dimensions",
        "source_frame_authority",
        "source_pixel_authority",
        "model_artifact",
        "producer",
        "run_provenance",
    }
    if set(evidence) != expected_fields:
        errors.append("native source evidence has an unexpected field set")
    if evidence.get("schema_id") != CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_ID:
        errors.append("native source evidence schema_id mismatch")
    if evidence.get("schema_version") != (
        CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_VERSION
    ):
        errors.append("native source evidence schema_version mismatch")
    if evidence.get("source_kind") != "native_detector":
        errors.append("native source evidence source_kind mismatch")
    try:
        _require_text(evidence.get("recording_identity"), name="recording_identity")
    except ValueError as exc:
        errors.append(str(exc))

    source_dimensions = evidence.get("source_dimensions")
    expected_dimension_fields = {"n_frames", "source_width", "source_height"}
    if not isinstance(source_dimensions, Mapping) or set(source_dimensions) != (
        expected_dimension_fields
    ):
        errors.append("native source dimensions are not exact")
    else:
        for name in sorted(expected_dimension_fields):
            value = source_dimensions.get(name)
            if type(value) is not int or value <= 0:
                errors.append(f"native source dimension {name} must be positive")
        if dimensions is not None and dict(source_dimensions) != {
            "n_frames": dimensions.n_frames,
            "source_width": dimensions.source_width,
            "source_height": dimensions.source_height,
        }:
            errors.append("native source dimensions differ from the logical schema")

    for name in ("source_frame_authority", "source_pixel_authority"):
        value = evidence.get(name)
        try:
            normalized = _native_authority_record(value, name=name)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        else:
            if dict(value) != normalized:
                errors.append(f"{name} is not in canonical form")

    model = evidence.get("model_artifact")
    if not isinstance(model, Mapping) or set(model) != {"role", "sha256"}:
        errors.append("native model artifact is not exact")
    else:
        if model.get("role") != "detect_model":
            errors.append("native model artifact role mismatch")
        try:
            _require_sha256(model.get("sha256"), name="model_artifact.sha256")
        except ValueError as exc:
            errors.append(str(exc))

    producer = evidence.get("producer")
    if not isinstance(producer, Mapping) or set(producer) != {"id", "version"}:
        errors.append("native producer identity is not exact")
    else:
        for name in ("id", "version"):
            try:
                _require_text(producer.get(name), name=f"producer.{name}")
            except ValueError as exc:
                errors.append(str(exc))

    provenance = evidence.get("run_provenance")
    if not isinstance(provenance, Mapping) or set(provenance) != {
        "digest_algorithm",
        "digest",
        "document",
    }:
        errors.append("native run provenance envelope is not exact")
    else:
        document = provenance.get("document")
        if provenance.get("digest_algorithm") != CANONICAL_JSON_DIGEST_ALGORITHM:
            errors.append("native run provenance digest algorithm mismatch")
        if not isinstance(document, Mapping):
            errors.append("native run provenance document must be an object")
        else:
            try:
                expected_digest = canonical_json_sha256(document)
            except (TypeError, ValueError) as exc:
                errors.append(f"native run provenance is not strict JSON: {exc}")
            else:
                if provenance.get("digest") != expected_digest:
                    errors.append("native run provenance digest mismatch")
    try:
        canonical_json_bytes(evidence)
    except (TypeError, ValueError) as exc:
        errors.append(f"native source evidence is not strict JSON: {exc}")
    return tuple(dict.fromkeys(errors))


_ACQUISITION_LIVE_EVIDENCE_FIELDS = frozenset(
    {
        "schema_id",
        "schema_version",
        "source_kind",
        "recording_identity",
        "camera_serial",
        "source_dimensions",
        "source_frame_authority",
        "source_pixel_authority",
        "acquisition_crop_ledger",
        "realtime_products",
        "model_artifact",
        "producer",
        "coordinate_convention",
        "row_selection",
        "run_provenance",
    }
)
_ACQUISITION_LIVE_LEDGER_FIELDS = frozenset(
    {
        "record_ref",
        "record_sha256",
        "record_digest_algorithm",
        "run_name",
        "schema_id",
        "schema_version",
        "row_count",
        "detected_row_count",
        "blank_row_count",
    }
)
_ACQUISITION_LIVE_REALTIME_FIELDS = frozenset(
    {
        "record_ref",
        "record_sha256",
        "record_digest_algorithm",
        "product",
        "event_line_schema",
        "frame_identity_key",
        "first_recording_frame_id",
        "last_recording_frame_id",
        "row_count",
    }
)
_ACQUISITION_LIVE_MODEL_FIELDS = frozenset(
    {
        "role",
        "artifact_kind",
        "sha256",
        "model_id",
        "weights_sha256",
        "onnx_sha256",
    }
)
_ACQUISITION_LIVE_ROW_SELECTION_FIELDS = frozenset(
    {
        "policy",
        "ledger_selection_policies",
        "class_id_policy",
        "failed_crop_policy",
        "failed_crop_frame_count",
    }
)
ACQUISITION_LIVE_CLASS_ID_POLICY = "single_class_detector_label_0_v1"


def _exact_int(value: object, *, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def build_acquisition_live_detection_source_evidence(
    *,
    dimensions: CanonicalDetectionDimensions,
    recording_identity: str,
    camera_serial: str,
    source_frame_authority: Mapping[str, Any],
    source_pixel_authority: Mapping[str, Any],
    acquisition_crop_ledger: Mapping[str, Any],
    realtime_products: Mapping[str, Any],
    model_artifact: Mapping[str, Any],
    realtime_products_schema: Mapping[str, Any],
    ledger_selection_policies: list[str],
    failed_crop_frame_count: int,
    run_provenance: Mapping[str, Any],
) -> dict[str, object]:
    """Build exact source evidence for a live acquisition detection run.

    The rows are the acquisition crop ledger's selected live detection per
    frame; the model identity is the engine the rig declared in its sealed
    realtime-products record.  The rig's declared full-frame ``xywh`` boxes
    are converted without any correction.
    """

    canonical_json_bytes(run_provenance)
    evidence: dict[str, object] = {
        "schema_id": CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_ID,
        "schema_version": CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_VERSION,
        "source_kind": ACQUISITION_LIVE_SOURCE_KIND,
        "recording_identity": _require_text(
            recording_identity, name="recording_identity"
        ),
        "camera_serial": _require_text(camera_serial, name="camera_serial"),
        "source_dimensions": {
            "n_frames": dimensions.n_frames,
            "source_width": dimensions.source_width,
            "source_height": dimensions.source_height,
        },
        "source_frame_authority": _native_authority_record(
            source_frame_authority, name="source_frame_authority"
        ),
        "source_pixel_authority": _native_authority_record(
            source_pixel_authority, name="source_pixel_authority"
        ),
        "acquisition_crop_ledger": {
            **dict(acquisition_crop_ledger),
            "record_digest_algorithm": ACQUISITION_LIVE_LEDGER_RECORD_DIGEST_ALGORITHM,
        },
        "realtime_products": {
            **dict(realtime_products),
            "record_digest_algorithm": (
                ACQUISITION_LIVE_REALTIME_RECORD_DIGEST_ALGORITHM
            ),
            "product": "detections",
        },
        "model_artifact": {**dict(model_artifact), "role": "detect_model"},
        "producer": {
            "id": ACQUISITION_LIVE_PRODUCER_ID,
            "realtime_products_schema": dict(realtime_products_schema),
        },
        "coordinate_convention": dict(ACQUISITION_LIVE_COORDINATE_CONVENTION),
        "row_selection": {
            "policy": ACQUISITION_LIVE_ROW_SELECTION_POLICY,
            "ledger_selection_policies": sorted(
                str(item) for item in ledger_selection_policies
            ),
            "class_id_policy": ACQUISITION_LIVE_CLASS_ID_POLICY,
            "failed_crop_policy": ACQUISITION_LIVE_FAILED_CROP_POLICY,
            "failed_crop_frame_count": failed_crop_frame_count,
        },
        "run_provenance": {
            "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
            "digest": canonical_json_sha256(run_provenance),
            "document": dict(run_provenance),
        },
    }
    errors = validate_acquisition_live_detection_source_evidence(
        evidence,
        dimensions=dimensions,
    )
    if errors:
        raise ValueError(
            "Invalid acquisition live detection source evidence: "
            + "; ".join(errors)
        )
    return evidence


def validate_acquisition_live_detection_source_evidence(
    evidence: Mapping[str, Any],
    *,
    dimensions: CanonicalDetectionDimensions | None = None,
) -> tuple[str, ...]:
    """Validate live acquisition detection evidence independently of its writer."""

    errors: list[str] = []
    if not isinstance(evidence, Mapping):
        return ("acquisition live source evidence must be an object",)
    if set(evidence) != _ACQUISITION_LIVE_EVIDENCE_FIELDS:
        errors.append("acquisition live source evidence has an unexpected field set")
    if evidence.get("schema_id") != CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_ID:
        errors.append("acquisition live source evidence schema_id mismatch")
    if evidence.get("schema_version") != (
        CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_VERSION
    ):
        errors.append("acquisition live source evidence schema_version mismatch")
    if evidence.get("source_kind") != ACQUISITION_LIVE_SOURCE_KIND:
        errors.append("acquisition live source evidence source_kind mismatch")
    for name in ("recording_identity", "camera_serial"):
        try:
            _require_text(evidence.get(name), name=name)
        except ValueError as exc:
            errors.append(str(exc))

    source_dimensions = evidence.get("source_dimensions")
    dimension_fields = {"n_frames", "source_width", "source_height"}
    if not isinstance(source_dimensions, Mapping) or set(source_dimensions) != (
        dimension_fields
    ):
        errors.append("acquisition live source dimensions are not exact")
        source_dimensions = None
    else:
        for name in sorted(dimension_fields):
            if not _exact_int(source_dimensions.get(name), minimum=1):
                errors.append(
                    f"acquisition live source dimension {name} must be positive"
                )
        if dimensions is not None and dict(source_dimensions) != {
            "n_frames": dimensions.n_frames,
            "source_width": dimensions.source_width,
            "source_height": dimensions.source_height,
        }:
            errors.append(
                "acquisition live source dimensions differ from the logical schema"
            )

    for name in ("source_frame_authority", "source_pixel_authority"):
        value = evidence.get(name)
        try:
            normalized = _native_authority_record(value, name=name)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        else:
            if dict(value) != normalized:
                errors.append(f"{name} is not in canonical form")

    ledger = evidence.get("acquisition_crop_ledger")
    ledger_counts: tuple[int, int, int] | None = None
    if not isinstance(ledger, Mapping) or set(ledger) != (
        _ACQUISITION_LIVE_LEDGER_FIELDS
    ):
        errors.append("acquisition crop ledger binding is not exact")
    else:
        if ledger.get("record_digest_algorithm") != (
            ACQUISITION_LIVE_LEDGER_RECORD_DIGEST_ALGORITHM
        ):
            errors.append("acquisition crop ledger digest algorithm mismatch")
        try:
            _require_sha256(
                ledger.get("record_sha256"), name="acquisition_crop_ledger.record_sha256"
            )
            _require_run_id(ledger.get("run_name"), name="acquisition_crop_ledger.run_name")
            for name in ("record_ref", "schema_id"):
                _require_text(ledger.get(name), name=f"acquisition_crop_ledger.{name}")
        except ValueError as exc:
            errors.append(str(exc))
        record_ref = str(ledger.get("record_ref") or "")
        expected_ref = (
            "/analysis/acquisition_video_streams/streams/crop/ledger_runs/"
            f"{ledger.get('run_name')}@record"
        )
        if record_ref != expected_ref:
            errors.append("acquisition crop ledger record_ref is not the ledger run")
        if not _exact_int(ledger.get("schema_version"), minimum=1):
            errors.append("acquisition crop ledger schema_version must be positive")
        counts = tuple(
            ledger.get(name)
            for name in ("row_count", "detected_row_count", "blank_row_count")
        )
        if not all(_exact_int(value, minimum=0) for value in counts):
            errors.append("acquisition crop ledger counts must be exact integers")
        elif counts[1] + counts[2] != counts[0]:
            errors.append("acquisition crop ledger detected plus blank rows differ")
        else:
            ledger_counts = counts  # type: ignore[assignment]
            if source_dimensions is not None and counts[0] != source_dimensions.get(
                "n_frames"
            ):
                errors.append(
                    "acquisition crop ledger row_count differs from n_frames"
                )
            if dimensions is not None and counts[1] != dimensions.n_instances:
                errors.append(
                    "acquisition crop ledger detected rows differ from n_instances"
                )

    realtime = evidence.get("realtime_products")
    if not isinstance(realtime, Mapping) or set(realtime) != (
        _ACQUISITION_LIVE_REALTIME_FIELDS
    ):
        errors.append("realtime-products binding is not exact")
    else:
        if realtime.get("record_ref") != "/analysis/acquisition_realtime_products@record":
            errors.append("realtime-products record_ref mismatch")
        if realtime.get("record_digest_algorithm") != (
            ACQUISITION_LIVE_REALTIME_RECORD_DIGEST_ALGORITHM
        ):
            errors.append("realtime-products digest algorithm mismatch")
        if realtime.get("product") != "detections":
            errors.append("realtime-products product must be detections")
        try:
            _require_sha256(
                realtime.get("record_sha256"), name="realtime_products.record_sha256"
            )
            _require_text(
                realtime.get("frame_identity_key"),
                name="realtime_products.frame_identity_key",
            )
        except ValueError as exc:
            errors.append(str(exc))
        line_schema = realtime.get("event_line_schema")
        if not isinstance(line_schema, Mapping) or set(line_schema) != {
            "schema_id",
            "schema_version",
        }:
            errors.append("realtime-products event line schema is not exact")
        first = realtime.get("first_recording_frame_id")
        last = realtime.get("last_recording_frame_id")
        if not _exact_int(first, minimum=0) or not _exact_int(last, minimum=0):
            errors.append("realtime-products frame coverage must be exact integers")
        elif source_dimensions is not None and (
            first != 1 or last != source_dimensions.get("n_frames")
        ):
            errors.append(
                "realtime-products detections do not cover the recording frames"
            )
        if not _exact_int(realtime.get("row_count"), minimum=0):
            errors.append("realtime-products row_count must be an exact integer")

    model = evidence.get("model_artifact")
    if not isinstance(model, Mapping) or set(model) != _ACQUISITION_LIVE_MODEL_FIELDS:
        errors.append("acquisition live model artifact is not exact")
    else:
        if model.get("role") != "detect_model":
            errors.append("acquisition live model artifact role mismatch")
        if model.get("artifact_kind") not in ACQUISITION_LIVE_MODEL_ARTIFACT_KINDS:
            errors.append("acquisition live model artifact kind is unsupported")
        try:
            for name in ("sha256", "weights_sha256", "onnx_sha256"):
                _require_sha256(model.get(name), name=f"model_artifact.{name}")
            _require_text(model.get("model_id"), name="model_artifact.model_id")
        except ValueError as exc:
            errors.append(str(exc))

    producer = evidence.get("producer")
    if not isinstance(producer, Mapping) or set(producer) != {
        "id",
        "realtime_products_schema",
    }:
        errors.append("acquisition live producer identity is not exact")
    else:
        if producer.get("id") != ACQUISITION_LIVE_PRODUCER_ID:
            errors.append("acquisition live producer id mismatch")
        schema = producer.get("realtime_products_schema")
        if not isinstance(schema, Mapping) or set(schema) != {
            "schema_id",
            "schema_version",
        }:
            errors.append("acquisition live producer schema is not exact")

    if evidence.get("coordinate_convention") != ACQUISITION_LIVE_COORDINATE_CONVENTION:
        errors.append("acquisition live coordinate convention mismatch")

    selection = evidence.get("row_selection")
    if not isinstance(selection, Mapping) or set(selection) != (
        _ACQUISITION_LIVE_ROW_SELECTION_FIELDS
    ):
        errors.append("acquisition live row selection is not exact")
    else:
        if selection.get("policy") != ACQUISITION_LIVE_ROW_SELECTION_POLICY:
            errors.append("acquisition live row selection policy mismatch")
        if selection.get("class_id_policy") != ACQUISITION_LIVE_CLASS_ID_POLICY:
            errors.append("acquisition live class id policy mismatch")
        if selection.get("failed_crop_policy") != ACQUISITION_LIVE_FAILED_CROP_POLICY:
            errors.append("acquisition live failed-crop policy mismatch")
        policies = selection.get("ledger_selection_policies")
        if (
            not isinstance(policies, list)
            or policies != sorted(set(policies))
            or not set(policies).issubset(ACQUISITION_LIVE_SELECTION_POLICIES)
        ):
            errors.append("acquisition live ledger selection policies are unsupported")
        failed = selection.get("failed_crop_frame_count")
        if not _exact_int(failed, minimum=0):
            errors.append("acquisition live failed_crop_frame_count must be an integer")
        elif ledger_counts is not None and failed != ledger_counts[2]:
            errors.append(
                "acquisition live failed_crop_frame_count differs from blank rows"
            )

    provenance = evidence.get("run_provenance")
    if not isinstance(provenance, Mapping) or set(provenance) != {
        "digest_algorithm",
        "digest",
        "document",
    }:
        errors.append("acquisition live run provenance envelope is not exact")
    else:
        document = provenance.get("document")
        if provenance.get("digest_algorithm") != CANONICAL_JSON_DIGEST_ALGORITHM:
            errors.append("acquisition live run provenance digest algorithm mismatch")
        if not isinstance(document, Mapping):
            errors.append("acquisition live run provenance document must be an object")
        else:
            try:
                expected_digest = canonical_json_sha256(document)
            except (TypeError, ValueError) as exc:
                errors.append(
                    f"acquisition live run provenance is not strict JSON: {exc}"
                )
            else:
                if provenance.get("digest") != expected_digest:
                    errors.append("acquisition live run provenance digest mismatch")
    try:
        canonical_json_bytes(evidence)
    except (TypeError, ValueError) as exc:
        errors.append(f"acquisition live source evidence is not strict JSON: {exc}")
    return tuple(dict.fromkeys(errors))


def normalize_canonical_detection_metadata_declarations(
    direct_metadata_by_path: Mapping[str, Mapping[str, Any]],
    *,
    consolidated_metadata_by_path: Mapping[str, Mapping[str, Any]],
    dimensions: CanonicalDetectionDimensions,
) -> dict[str, object]:
    """Normalize the exact run-relative Zarr-v3 declaration tree."""

    array_paths = CANONICAL_DETECTION_SCHEMA_V1.binding_paths
    group_paths = ("", "instances")
    expected_paths = {*group_paths, *array_paths}
    if set(direct_metadata_by_path) != expected_paths:
        raise ValueError("Canonical direct metadata declaration paths are not exact.")
    if set(consolidated_metadata_by_path) != expected_paths:
        raise ValueError(
            "Canonical consolidated metadata declaration paths are not exact."
        )
    direct: dict[str, Mapping[str, Any]] = {}
    for path in sorted(expected_paths):
        declaration = direct_metadata_by_path[path]
        candidate = consolidated_metadata_by_path[path]
        if not isinstance(declaration, Mapping) or not isinstance(candidate, Mapping):
            raise TypeError(f"Zarr metadata declaration {path!r} must be an object.")
        canonical_json_bytes(declaration)
        canonical_json_bytes(candidate)
        if metadata_without_empty_group_consolidation(
            declaration,
            path=path,
        ) != metadata_without_empty_group_consolidation(
            candidate,
            path=path,
        ):
            raise ValueError(f"Direct and consolidated metadata differ at {path!r}.")
        direct[path] = declaration

    normalized: dict[str, dict[str, Any]] = {}
    for path in sorted(expected_paths):
        declaration = dict(direct[path])
        if declaration.get("zarr_format") != 3:
            raise ValueError(f"Zarr declaration {path!r} must use format 3.")
        if not isinstance(declaration.get("attributes"), Mapping):
            raise ValueError(f"Zarr declaration {path!r} requires attributes.")
        if path in group_paths:
            required = {"zarr_format", "node_type", "attributes"}
            optional = {"consolidated_metadata"}
            if not required.issubset(declaration) or not set(declaration).issubset(
                required | optional
            ):
                raise ValueError(f"Zarr group {path!r} has unexpected fields.")
            if declaration.get("node_type") != "group":
                raise ValueError(f"Zarr declaration {path!r} must be a group.")
            if declaration.get("consolidated_metadata") is not None and not isinstance(
                declaration["consolidated_metadata"], Mapping
            ):
                raise ValueError(f"Zarr group {path!r} has invalid consolidation.")
        else:
            required = {
                "zarr_format",
                "node_type",
                "shape",
                "data_type",
                "chunk_grid",
                "chunk_key_encoding",
                "fill_value",
                "codecs",
                "attributes",
                "storage_transformers",
            }
            optional = {"dimension_names"}
            if not required.issubset(declaration) or not set(declaration).issubset(
                required | optional
            ):
                raise ValueError(f"Zarr array {path!r} has unexpected fields.")
            if declaration.get("node_type") != "array":
                raise ValueError(f"Zarr declaration {path!r} must be an array.")
        declaration.pop("attributes")
        declaration.pop("consolidated_metadata", None)
        normalized[path] = declaration

    document: dict[str, object] = {
        "schema_id": CANONICAL_DETECTION_METADATA_DECLARATIONS_SCHEMA_ID,
        "schema_version": CANONICAL_DETECTION_METADATA_DECLARATIONS_SCHEMA_VERSION,
        "path_basis": "relative_to_detect_run_group_empty_string_is_root",
        "included_nodes": "exact_run_root_groups_and_schema_arrays",
        "excluded_fields": ["attributes", "consolidated_metadata"],
        "dimensions": dimensions.as_manifest(),
        "declarations": normalized,
    }
    canonical_json_bytes(document)
    return document


def canonical_detection_metadata_declarations_digest(
    direct_metadata_by_path: Mapping[str, Mapping[str, Any]],
    *,
    consolidated_metadata_by_path: Mapping[str, Mapping[str, Any]],
    dimensions: CanonicalDetectionDimensions,
) -> str:
    return canonical_json_sha256(
        normalize_canonical_detection_metadata_declarations(
            direct_metadata_by_path,
            consolidated_metadata_by_path=consolidated_metadata_by_path,
            dimensions=dimensions,
        )
    )


def _build_canonical_detection_run_manifest(
    *,
    run_id: str,
    dimensions: CanonicalDetectionDimensions,
    storage_plan: CanonicalDetectionStoragePlanSet,
    arrays: Mapping[str, Any],
    source_evidence: Mapping[str, Any],
    direct_metadata_declarations: Mapping[str, Mapping[str, Any]],
    consolidated_metadata_declarations: Mapping[str, Mapping[str, Any]],
    manifest_schema_version: int,
    source_evidence_kind: str | None = None,
    include_coordinate_catalog: bool = False,
    selector_eligible: bool = False,
) -> dict[str, object]:
    """Build one exact persisted canonical detection run-manifest version."""

    resolved_run_id = _require_run_id(run_id)
    if storage_plan.dimensions != dimensions:
        raise ValueError("Canonical storage plan dimensions do not match.")
    logical_content = canonical_detection_logical_content_document(
        arrays,
        dimensions=dimensions,
    )
    metadata_digest = canonical_detection_metadata_declarations_digest(
        direct_metadata_declarations,
        consolidated_metadata_by_path=consolidated_metadata_declarations,
        dimensions=dimensions,
    )
    payload: dict[str, object] = {
        "run_id": resolved_run_id,
        "stage": "detect",
        "publication": {
            "completion_contract": "palette.zarr_run_completion.v1",
            "completion_status": "complete",
            "stage_selector_eligible": bool(selector_eligible),
            "metadata_state": "direct_and_consolidated_validated",
            "metadata_declarations_digest_scope": (
                CANONICAL_DETECTION_METADATA_DIGEST_SCOPE
            ),
            "metadata_declarations_digest_algorithm": (CANONICAL_JSON_DIGEST_ALGORITHM),
            "metadata_declarations_digest": metadata_digest,
        },
        "logical_schema": CANONICAL_DETECTION_SCHEMA_V1.as_manifest(
            dimensions=dimensions
        ),
        "storage_plan": storage_plan.as_manifest(),
        "logical_content": {
            "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
            "digest": canonical_json_sha256(logical_content),
            "document": logical_content,
        },
        "source_evidence": dict(source_evidence),
    }
    if include_coordinate_catalog:
        if manifest_schema_version != (
            CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
        ):
            raise ValueError("Canonical coordinate catalogs require run-manifest v3.")
        if source_evidence_kind not in CANONICAL_DETECTION_V3_SOURCE_EVIDENCE_KINDS:
            raise ValueError(
                "Canonical run-manifest v3 requires an exact source_evidence_kind."
            )
        payload["source_evidence_kind"] = source_evidence_kind
        payload["coordinate_contract"] = build_coordinate_catalog_envelope(
            CANONICAL_DETECTION_SCHEMA_V1.coordinate_contract_manifest()
        )
    elif source_evidence_kind is not None:
        raise ValueError(
            "source_evidence_kind is reserved for coordinate-catalog manifests."
        )
    envelope: dict[str, object] = {
        "schema_id": CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_ID,
        "schema_version": manifest_schema_version,
        "persisted_attribute": CANONICAL_DETECTION_RUN_MANIFEST_ATTRIBUTE,
        "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
        "payload_digest": canonical_json_sha256(payload),
        "payload": payload,
    }
    canonical_json_bytes(envelope)
    return envelope


def build_canonical_detection_run_manifest(
    *,
    run_id: str,
    dimensions: CanonicalDetectionDimensions,
    storage_plan: CanonicalDetectionStoragePlanSet,
    arrays: Mapping[str, Any],
    source_evidence: Mapping[str, Any],
    direct_metadata_declarations: Mapping[str, Mapping[str, Any]],
    consolidated_metadata_declarations: Mapping[str, Mapping[str, Any]],
    selector_eligible: bool = False,
) -> dict[str, object]:
    """Build the frozen v1 manifest for a legacy-to-canonical conversion."""

    source_errors = validate_legacy_detection_source_evidence(source_evidence)
    if source_errors:
        raise ValueError("Invalid legacy source evidence: " + "; ".join(source_errors))
    return _build_canonical_detection_run_manifest(
        run_id=run_id,
        dimensions=dimensions,
        storage_plan=storage_plan,
        arrays=arrays,
        source_evidence=source_evidence,
        direct_metadata_declarations=direct_metadata_declarations,
        consolidated_metadata_declarations=consolidated_metadata_declarations,
        manifest_schema_version=CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_VERSION,
        selector_eligible=selector_eligible,
    )


def build_native_canonical_detection_run_manifest(
    *,
    run_id: str,
    dimensions: CanonicalDetectionDimensions,
    storage_plan: CanonicalDetectionStoragePlanSet,
    arrays: Mapping[str, Any],
    source_evidence: Mapping[str, Any],
    direct_metadata_declarations: Mapping[str, Mapping[str, Any]],
    consolidated_metadata_declarations: Mapping[str, Mapping[str, Any]],
    selector_eligible: bool = False,
) -> dict[str, object]:
    """Build the v2 manifest for a native canonical detector publication."""

    source_errors = validate_native_detection_source_evidence(
        source_evidence,
        dimensions=dimensions,
    )
    if source_errors:
        raise ValueError("Invalid native source evidence: " + "; ".join(source_errors))
    return _build_canonical_detection_run_manifest(
        run_id=run_id,
        dimensions=dimensions,
        storage_plan=storage_plan,
        arrays=arrays,
        source_evidence=source_evidence,
        direct_metadata_declarations=direct_metadata_declarations,
        consolidated_metadata_declarations=consolidated_metadata_declarations,
        manifest_schema_version=(
            CANONICAL_DETECTION_NATIVE_RUN_MANIFEST_SCHEMA_VERSION
        ),
        selector_eligible=selector_eligible,
    )


def build_coordinate_canonical_detection_run_manifest(
    *,
    run_id: str,
    dimensions: CanonicalDetectionDimensions,
    storage_plan: CanonicalDetectionStoragePlanSet,
    arrays: Mapping[str, Any],
    source_evidence: Mapping[str, Any],
    direct_metadata_declarations: Mapping[str, Mapping[str, Any]],
    consolidated_metadata_declarations: Mapping[str, Mapping[str, Any]],
    source_evidence_kind: str,
    selector_eligible: bool = False,
) -> dict[str, object]:
    """Build opt-in v3 with an exact persisted coordinate catalog."""

    if source_evidence_kind == "legacy_conversion":
        source_errors = validate_legacy_detection_source_evidence(source_evidence)
    elif source_evidence_kind == "native_detection":
        source_errors = validate_native_detection_source_evidence(
            source_evidence,
            dimensions=dimensions,
        )
    elif source_evidence_kind == CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE:
        source_errors = validate_acquisition_live_detection_source_evidence(
            source_evidence,
            dimensions=dimensions,
        )
    else:
        raise ValueError(
            "source_evidence_kind must be legacy_conversion, native_detection, "
            "or acquisition_live_detection."
        )
    if source_errors:
        raise ValueError(
            "Invalid canonical source evidence: " + "; ".join(source_errors)
        )
    return _build_canonical_detection_run_manifest(
        run_id=run_id,
        dimensions=dimensions,
        storage_plan=storage_plan,
        arrays=arrays,
        source_evidence=source_evidence,
        direct_metadata_declarations=direct_metadata_declarations,
        consolidated_metadata_declarations=consolidated_metadata_declarations,
        manifest_schema_version=(
            CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
        ),
        source_evidence_kind=source_evidence_kind,
        include_coordinate_catalog=True,
        selector_eligible=selector_eligible,
    )


def _dimensions_from_manifest(
    logical: Mapping[str, Any],
) -> CanonicalDetectionDimensions:
    raw = logical.get("dimensions")
    if not isinstance(raw, Mapping) or set(raw) != {
        "n_frames",
        "n_instances",
        "n_frame_boundaries",
        "source_width",
        "source_height",
    }:
        raise ValueError("Canonical logical dimensions are not exact.")
    dimensions = CanonicalDetectionDimensions(
        n_frames=raw.get("n_frames"),
        n_instances=raw.get("n_instances"),
        source_width=raw.get("source_width"),
        source_height=raw.get("source_height"),
    )
    if raw.get("n_frame_boundaries") != dimensions.n_frames + 1:
        raise ValueError("n_frame_boundaries must equal n_frames + 1.")
    return dimensions


def canonical_detection_dimensions_from_manifest(
    manifest: Mapping[str, Any],
) -> CanonicalDetectionDimensions:
    """Return exact dimensions from one deeply valid canonical manifest."""

    errors = validate_canonical_detection_run_manifest(manifest)
    if errors:
        raise ValueError("Invalid canonical detection manifest: " + "; ".join(errors))
    payload = manifest.get("payload")
    logical = payload.get("logical_schema") if isinstance(payload, Mapping) else None
    if not isinstance(logical, Mapping):  # pragma: no cover - validator guarantees it
        raise ValueError("Canonical detection manifest lacks logical_schema.")
    return _dimensions_from_manifest(logical)


def validate_canonical_detection_run_manifest(
    manifest: Mapping[str, Any],
) -> tuple[str, ...]:
    """Validate the complete persisted envelope without reopening arrays."""

    errors: list[str] = []
    if set(manifest) != {
        "schema_id",
        "schema_version",
        "persisted_attribute",
        "digest_algorithm",
        "payload_digest",
        "payload",
    }:
        errors.append("canonical run manifest envelope has unexpected fields")
    if manifest.get("schema_id") != CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_ID:
        errors.append("canonical run manifest schema_id mismatch")
    manifest_schema_version = manifest.get("schema_version")
    if manifest_schema_version not in {
        CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_VERSION,
        CANONICAL_DETECTION_NATIVE_RUN_MANIFEST_SCHEMA_VERSION,
        CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
    }:
        errors.append("canonical run manifest schema_version mismatch")
    if manifest.get("persisted_attribute") != (
        CANONICAL_DETECTION_RUN_MANIFEST_ATTRIBUTE
    ):
        errors.append("canonical run manifest persisted_attribute mismatch")
    if manifest.get("digest_algorithm") != CANONICAL_JSON_DIGEST_ALGORITHM:
        errors.append("canonical run manifest digest_algorithm mismatch")
    payload = manifest.get("payload")
    if not isinstance(payload, Mapping):
        return (*errors, "canonical run manifest payload must be an object")
    try:
        expected_digest = canonical_json_sha256(payload)
    except (TypeError, ValueError) as exc:
        return (*errors, f"canonical run manifest is not strict JSON: {exc}")
    if manifest.get("payload_digest") != expected_digest:
        errors.append("canonical run manifest payload_digest mismatch")
    expected_payload_fields = {
        "run_id",
        "stage",
        "publication",
        "logical_schema",
        "storage_plan",
        "logical_content",
        "source_evidence",
    }
    if manifest_schema_version == (
        CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
    ):
        expected_payload_fields.update({"source_evidence_kind", "coordinate_contract"})
    if set(payload) != expected_payload_fields:
        errors.append("canonical run manifest payload has unexpected fields")
    if payload.get("stage") != "detect":
        errors.append("canonical run manifest stage mismatch")
    try:
        _require_run_id(payload.get("run_id"))
    except ValueError as exc:
        errors.append(str(exc))

    publication = payload.get("publication")
    if not isinstance(publication, Mapping):
        errors.append("canonical publication must be an object")
    else:
        expected_publication = {
            "completion_contract": "palette.zarr_run_completion.v1",
            "completion_status": "complete",
            "stage_selector_eligible": publication.get("stage_selector_eligible"),
            "metadata_state": "direct_and_consolidated_validated",
            "metadata_declarations_digest_scope": (
                CANONICAL_DETECTION_METADATA_DIGEST_SCOPE
            ),
            "metadata_declarations_digest_algorithm": (CANONICAL_JSON_DIGEST_ALGORITHM),
            "metadata_declarations_digest": publication.get(
                "metadata_declarations_digest"
            ),
        }
        if dict(publication) != expected_publication:
            errors.append("canonical publication is not in exact persisted form")
        if type(publication.get("stage_selector_eligible")) is not bool:
            errors.append("canonical selector eligibility must be boolean")
        try:
            _require_sha256(
                publication.get("metadata_declarations_digest"),
                name="metadata_declarations_digest",
            )
        except ValueError as exc:
            errors.append(str(exc))

    logical = payload.get("logical_schema")
    dimensions: CanonicalDetectionDimensions | None = None
    if not isinstance(logical, Mapping):
        errors.append("canonical logical_schema must be an object")
    else:
        try:
            dimensions = _dimensions_from_manifest(logical)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        if dimensions is not None and dict(logical) != (
            CANONICAL_DETECTION_SCHEMA_V1.as_manifest(dimensions=dimensions)
        ):
            errors.append("canonical logical_schema differs from frozen builder")

    if manifest_schema_version == (
        CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
    ):
        errors.extend(
            validate_coordinate_catalog_envelope(
                payload.get("coordinate_contract"),
                expected_document=(
                    CANONICAL_DETECTION_SCHEMA_V1.coordinate_contract_manifest()
                ),
            )
        )

    storage = payload.get("storage_plan")
    if not isinstance(storage, Mapping):
        errors.append("canonical storage_plan must be an object")
    elif dimensions is not None:
        raw_profile = storage.get("storage_profile")
        if not isinstance(raw_profile, Mapping):
            errors.append("canonical storage_plan storage_profile must be an object")
        else:
            try:
                profile = storage_profile_from_manifest(raw_profile)
                expected_storage = plan_canonical_detection_storage(
                    dimensions,
                    profile=profile,
                ).as_manifest()
            except (TypeError, ValueError) as exc:
                errors.append(f"cannot reconstruct canonical storage_plan: {exc}")
            else:
                if dict(storage) != expected_storage:
                    errors.append(
                        "canonical storage_plan differs from byte planner output"
                    )

    content = payload.get("logical_content")
    if not isinstance(content, Mapping) or set(content) != {
        "digest_algorithm",
        "digest",
        "document",
    }:
        errors.append("canonical logical_content envelope is invalid")
    else:
        if content.get("digest_algorithm") != CANONICAL_JSON_DIGEST_ALGORITHM:
            errors.append("canonical logical_content digest algorithm mismatch")
        document = content.get("document")
        if not isinstance(document, Mapping):
            errors.append("canonical logical_content document is invalid")
        elif content.get("digest") != canonical_json_sha256(document):
            errors.append("canonical logical_content digest mismatch")
        if dimensions is not None and isinstance(document, Mapping):
            expected_content_fields = {
                "schema_id",
                "schema_version",
                "logical_schema",
                "dimensions",
                "arrays",
            }
            if set(document) != expected_content_fields:
                errors.append(
                    "canonical logical_content document has unexpected fields"
                )
            if document.get("schema_id") != (
                CANONICAL_DETECTION_LOGICAL_CONTENT_SCHEMA_ID
            ) or document.get("schema_version") != (
                CANONICAL_DETECTION_LOGICAL_CONTENT_SCHEMA_VERSION
            ):
                errors.append("canonical logical_content schema identity mismatch")
            if document.get("logical_schema") != {
                "id": CANONICAL_DETECTION_SCHEMA_V1.schema_id,
                "version": CANONICAL_DETECTION_SCHEMA_V1.schema_version,
            }:
                errors.append("canonical logical_content logical schema mismatch")
            if document.get("dimensions") != dimensions.as_manifest():
                errors.append("canonical logical_content dimensions mismatch")
            arrays = document.get("arrays")
            if not isinstance(arrays, Mapping) or set(arrays) != set(
                CANONICAL_DETECTION_SCHEMA_V1.binding_paths
            ):
                errors.append("canonical logical_content array declarations mismatch")
            else:
                binding_by_path = {
                    binding.path: binding
                    for binding in CANONICAL_DETECTION_SCHEMA_V1.bindings
                }
                for path in CANONICAL_DETECTION_SCHEMA_V1.binding_paths:
                    item = arrays[path]
                    if not isinstance(item, Mapping) or set(item) != {
                        "shape",
                        "dtype",
                        "digest_algorithm",
                        "sha256",
                    }:
                        errors.append(
                            f"canonical logical_content declaration invalid at {path!r}"
                        )
                        continue
                    binding = binding_by_path[path]
                    contract = CANONICAL_DETECTION_SCHEMA_V1.contracts.resolve(
                        binding.contract_id,
                        binding.contract_version,
                    )
                    expected_shape = [
                        (
                            dimension
                            if isinstance(dimension, int)
                            else dimensions.contract_dimensions[dimension]
                        )
                        for dimension in contract.shape_template
                    ]
                    expected_dtype = str(contract.dtype.numpy_dtype)
                    if item.get("shape") != expected_shape:
                        errors.append(
                            f"canonical logical_content shape mismatch at {path!r}"
                        )
                    if item.get("dtype") != expected_dtype:
                        errors.append(
                            f"canonical logical_content dtype mismatch at {path!r}"
                        )
                    if item.get("digest_algorithm") != (
                        CANONICAL_DETECTION_ARRAY_DIGEST_ALGORITHM
                    ):
                        errors.append(
                            f"canonical logical_content digest algorithm mismatch at {path!r}"
                        )
                    try:
                        _require_sha256(
                            item.get("sha256"),
                            name=f"logical_content {path} sha256",
                        )
                    except ValueError as exc:
                        errors.append(str(exc))

    source = payload.get("source_evidence")
    if not isinstance(source, Mapping):
        errors.append("canonical source_evidence must be an object")
    elif manifest_schema_version == CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_VERSION:
        errors.extend(validate_legacy_detection_source_evidence(source))
    elif manifest_schema_version == (
        CANONICAL_DETECTION_NATIVE_RUN_MANIFEST_SCHEMA_VERSION
    ):
        errors.extend(
            validate_native_detection_source_evidence(
                source,
                dimensions=dimensions,
            )
        )
    elif manifest_schema_version == (
        CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
    ):
        source_kind = payload.get("source_evidence_kind")
        if source_kind == "legacy_conversion":
            errors.extend(validate_legacy_detection_source_evidence(source))
        elif source_kind == "native_detection":
            errors.extend(
                validate_native_detection_source_evidence(
                    source,
                    dimensions=dimensions,
                )
            )
        elif source_kind == CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE:
            errors.extend(
                validate_acquisition_live_detection_source_evidence(
                    source,
                    dimensions=dimensions,
                )
            )
        else:
            errors.append("canonical v3 source_evidence_kind mismatch")
    return tuple(dict.fromkeys(errors))


def validate_canonical_detection_publication(
    manifest: Mapping[str, Any],
    *,
    direct_metadata_declarations: Mapping[str, Mapping[str, Any]],
    consolidated_metadata_declarations: Mapping[str, Mapping[str, Any]],
    arrays: Mapping[str, Any],
) -> tuple[str, ...]:
    """Recompute array, metadata, and manifest evidence before acceptance."""

    errors = list(validate_canonical_detection_run_manifest(manifest))
    payload = manifest.get("payload")
    logical = payload.get("logical_schema") if isinstance(payload, Mapping) else None
    if not isinstance(logical, Mapping):
        return (*errors, "canonical publication lacks logical_schema")
    try:
        dimensions = _dimensions_from_manifest(logical)
    except (TypeError, ValueError) as exc:
        return (*errors, f"canonical publication dimensions are invalid: {exc}")
    try:
        observed_content = canonical_detection_logical_content_document(
            arrays,
            dimensions=dimensions,
        )
    except (TypeError, ValueError) as exc:
        errors.append(f"canonical logical array validation failed: {exc}")
    else:
        content = payload.get("logical_content")
        expected_document = (
            content.get("document") if isinstance(content, Mapping) else None
        )
        if observed_content != expected_document:
            errors.append("canonical logical_content differs from decoded arrays")
    try:
        observed_metadata = canonical_detection_metadata_declarations_digest(
            direct_metadata_declarations,
            consolidated_metadata_by_path=consolidated_metadata_declarations,
            dimensions=dimensions,
        )
    except (TypeError, ValueError) as exc:
        errors.append(f"canonical metadata declaration validation failed: {exc}")
    else:
        publication = payload.get("publication")
        expected_metadata = (
            publication.get("metadata_declarations_digest")
            if isinstance(publication, Mapping)
            else None
        )
        if observed_metadata != expected_metadata:
            errors.append("canonical metadata declaration digest mismatch")
    storage = payload.get("storage_plan")
    raw_profile = (
        storage.get("storage_profile") if isinstance(storage, Mapping) else None
    )
    try:
        if not isinstance(raw_profile, Mapping):
            raise ValueError("canonical storage profile is missing")
        profile = storage_profile_from_manifest(raw_profile)
        plans = plan_canonical_detection_storage(dimensions, profile=profile)
    except (TypeError, ValueError) as exc:
        errors.append(f"cannot reconstruct canonical physical plan: {exc}")
        return tuple(dict.fromkeys(errors))
    binding_by_path = {
        binding.path: binding for binding in CANONICAL_DETECTION_SCHEMA_V1.bindings
    }
    for entry in plans.entries:
        declaration = direct_metadata_declarations.get(entry.rule.path)
        if not isinstance(declaration, Mapping):
            continue
        binding = binding_by_path[entry.rule.path]
        contract = CANONICAL_DETECTION_SCHEMA_V1.contracts.resolve(
            binding.contract_id,
            binding.contract_version,
        )
        physical_errors = validate_array_metadata_declaration_from_plan(
            declaration,
            contract=contract,
            plan=entry.plan,
            fill_value=0,
        )
        errors.extend(
            f"canonical physical metadata at {entry.rule.path}: {error}"
            for error in physical_errors
        )
    return tuple(dict.fromkeys(errors))


def refined_source_identity_from_canonical_manifest(manifest: Mapping[str, Any]):
    """Return the exact refined-v1 source binding after manifest validation."""

    errors = validate_canonical_detection_run_manifest(manifest)
    if errors:
        raise ValueError("Invalid canonical source manifest: " + "; ".join(errors))
    payload = manifest["payload"]
    content = payload["logical_content"]
    from fisheye.shared.zarr.refined_detection_manifest import (  # local cycle guard
        RefinedDetectionSourceIdentity,
    )

    return RefinedDetectionSourceIdentity(
        run_id=payload["run_id"],
        run_manifest_digest=manifest["payload_digest"],
        logical_content_digest=content["digest"],
    )


def require_active_coordinate_canonical_detection(
    root: Any,
    *,
    group_path: str,
    expected_manifest_digest: str | None = None,
) -> Mapping[str, Any]:
    """Require one exact selected canonical-v3 detection authority."""

    parts = tuple(part for part in str(group_path).strip("/").split("/") if part)
    if len(parts) != 2 or parts[0] != "detect_runs":
        raise ValueError(
            "Active canonical detection must be addressed as detect_runs/<run>."
        )
    run_id = parts[1]
    parent = root["detect_runs"]
    if run_id not in parent:
        raise ValueError(f"Canonical detection run is missing: {group_path}")
    run = parent[run_id]
    if parent.attrs.get("latest") != run_id:
        raise ValueError("Canonical detection run is not the latest selector.")
    if parent.attrs.get("latest_complete") != run_id:
        raise ValueError("Canonical detection run is not latest_complete.")
    if parent.attrs.get(CANONICAL_DETECTION_AUTHORITY_CONTRACT_ATTR) != (
        CANONICAL_DETECTION_AUTHORITY_CONTRACT_V3
    ):
        raise ValueError("Detection family lacks canonical-v3 authority policy.")
    if run.attrs.get("palette_run_completion_status") != "complete":
        raise ValueError("Canonical detection run is not complete.")
    if run.attrs.get("stage_selector_eligible") is not True:
        raise ValueError("Canonical detection run is not selector eligible.")
    manifest = run.attrs.get(CANONICAL_DETECTION_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise ValueError("Canonical detection run lacks its manifest.")
    errors = validate_canonical_detection_run_manifest(manifest)
    if errors:
        raise ValueError("Canonical detection manifest is invalid: " + "; ".join(errors))
    if manifest.get("schema_version") != (
        CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError("Canonical detection run manifest is not v3.")
    payload = manifest["payload"]
    if payload.get("run_id") != run_id:
        raise ValueError("Canonical detection manifest run id differs.")
    if payload["publication"].get("stage_selector_eligible") is not True:
        raise ValueError("Canonical detection manifest is not selector eligible.")
    if parent.attrs.get(CANONICAL_DETECTION_AUTHORITY_DIGEST_ATTR) != manifest.get(
        "payload_digest"
    ):
        raise ValueError("Detection family canonical manifest digest is stale.")
    if expected_manifest_digest is not None:
        expected = _require_sha256(
            expected_manifest_digest,
            name="expected_manifest_digest",
        )
        if manifest.get("payload_digest") != expected:
            raise ValueError(
                "Active canonical detection manifest digest differs from the "
                "planner-bound expectation."
            )
    return manifest


def canonical_detection_manifest_digest_from_publication_payload(
    payload: Mapping[str, Any],
    *,
    expected_group_path: str,
) -> str:
    """Resolve one canonical-v3 digest from a direct or clipped publication."""

    expected_path = str(expected_group_path).strip().strip("/")
    parts = tuple(part for part in expected_path.split("/") if part)
    if len(parts) != 2 or parts[0] != "detect_runs":
        raise ValueError(
            "Expected canonical detection group must be detect_runs/<run>."
        )
    receipt: Mapping[str, Any] = payload
    clipped_candidate: Mapping[str, Any] | None = None
    if payload.get("schema_id") == CLIPPED_NATIVE_DETECTION_ASSEMBLY_SCHEMA_ID:
        publication = payload.get("publication")
        candidate = payload.get("candidate")
        if (
            payload.get("schema_version")
            != CLIPPED_NATIVE_DETECTION_ASSEMBLY_SCHEMA_VERSION
            or payload.get("status") != "complete"
            or payload.get("canonical_group_path") != expected_path
            or payload.get("native_run_manifest_schema_version")
            != CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
            or payload.get("selector_eligible") is not True
            or not isinstance(publication, Mapping)
            or not isinstance(candidate, Mapping)
            or candidate.get("status") != "complete"
            or candidate.get("run_id") != parts[1]
            or candidate.get("native_run_manifest_schema_version")
            != CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
            or candidate.get("publication_selector_eligible") is not True
        ):
            raise ValueError(
                "Clipped canonical detection assembly receipt is not one complete, "
                "active canonical-v3 publication for the expected source."
            )
        receipt = publication
        clipped_candidate = candidate

    if (
        receipt.get("schema_id")
        not in {
            NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_ID,
            _LEGACY_NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_ID,
        }
        or receipt.get("schema_version")
        != NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_VERSION
        or receipt.get("status") != "complete"
        or receipt.get("group_path") != expected_path
        or receipt.get("run_id") != parts[1]
        or receipt.get("native_run_manifest_schema_version")
        != CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
        or receipt.get("selector_eligible") is not True
        or receipt.get("selector_activation") != "complete"
    ):
        raise ValueError(
            "Canonical detection publication receipt is not one complete, active "
            "canonical-v3 publication for the expected source."
        )
    digest = _require_sha256(
        receipt.get("run_manifest_digest"),
        name="publication receipt run_manifest_digest",
    )
    if clipped_candidate is not None and clipped_candidate.get(
        "run_manifest_digest"
    ) != digest:
        raise ValueError(
            "Clipped detection candidate and canonical publication digests differ."
        )
    return digest


def canonical_detection_manifest_digest_from_publication_receipt(
    receipt_path: str | Path,
    *,
    expected_group_path: str,
) -> str:
    """Resolve one finished native-publication digest from an immutable receipt."""

    path = Path(receipt_path).expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Canonical detection publication receipt is unreadable: {path}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise ValueError("Canonical detection publication receipt must be an object.")
    return canonical_detection_manifest_digest_from_publication_payload(
        payload,
        expected_group_path=expected_group_path,
    )


def resolve_expected_canonical_detection_manifest_digest(
    *,
    expected_group_path: str,
    expected_manifest_digest: str | None = None,
    publication_receipt_path: str | Path | None = None,
) -> str:
    """Resolve exactly one planner-bound canonical source expectation."""

    direct = str(expected_manifest_digest or "").strip() or None
    receipt = publication_receipt_path
    if (direct is None) == (receipt is None):
        raise ValueError(
            "Canonical detection source requires exactly one expected manifest "
            "digest or publication receipt."
        )
    if direct is not None:
        return _require_sha256(direct, name="expected_manifest_digest")
    assert receipt is not None
    return canonical_detection_manifest_digest_from_publication_receipt(
        receipt,
        expected_group_path=expected_group_path,
    )


__all__ = [
    "ACQUISITION_LIVE_CLASS_ID_POLICY",
    "ACQUISITION_LIVE_COORDINATE_CONVENTION",
    "ACQUISITION_LIVE_PRODUCER_ID",
    "CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_ID",
    "CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_VERSION",
    "CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE",
    "CANONICAL_DETECTION_V3_SOURCE_EVIDENCE_KINDS",
    "build_acquisition_live_detection_source_evidence",
    "validate_acquisition_live_detection_source_evidence",
    "CANONICAL_DETECTION_AUTHORITY_CONTRACT_ATTR",
    "CANONICAL_DETECTION_AUTHORITY_CONTRACT_V3",
    "CANONICAL_DETECTION_AUTHORITY_DIGEST_ATTR",
    "CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION",
    "CANONICAL_DETECTION_ARRAY_DIGEST_ALGORITHM",
    "CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID",
    "CANONICAL_DETECTION_NATIVE_RUN_MANIFEST_SCHEMA_VERSION",
    "CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_ID",
    "CANONICAL_DETECTION_NATIVE_SOURCE_SCHEMA_VERSION",
    "CANONICAL_DETECTION_LOGICAL_CONTENT_SCHEMA_ID",
    "CANONICAL_DETECTION_METADATA_DIGEST_SCOPE",
    "CANONICAL_DETECTION_RUN_MANIFEST_ATTRIBUTE",
    "CANONICAL_DETECTION_RUN_MANIFEST_PERSISTED_PATH",
    "CLIPPED_NATIVE_DETECTION_ASSEMBLY_SCHEMA_ID",
    "CLIPPED_NATIVE_DETECTION_ASSEMBLY_SCHEMA_VERSION",
    "NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_ID",
    "NATIVE_CANONICAL_DETECTION_PUBLICATION_SCHEMA_VERSION",
    "canonical_detection_manifest_digest_from_publication_payload",
    "canonical_detection_manifest_digest_from_publication_receipt",
    "CANONICAL_DETECTION_RUN_MANIFEST_SCHEMA_ID",
    "build_canonical_detection_run_manifest",
    "build_coordinate_canonical_detection_run_manifest",
    "build_legacy_detection_source_evidence",
    "build_native_canonical_detection_run_manifest",
    "build_native_detection_source_evidence",
    "canonical_detection_logical_content_digest",
    "canonical_detection_dimensions_from_manifest",
    "canonical_detection_logical_content_document",
    "canonical_detection_metadata_declarations_digest",
    "normalize_canonical_detection_metadata_declarations",
    "require_active_coordinate_canonical_detection",
    "resolve_expected_canonical_detection_manifest_digest",
    "refined_source_identity_from_canonical_manifest",
    "validate_canonical_detection_publication",
    "validate_canonical_detection_run_manifest",
    "validate_legacy_detection_source_evidence",
    "validate_native_detection_source_evidence",
]
