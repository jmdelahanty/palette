"""Bind the live acquisition crop ledger to canonical recording-level arrays.

The rig's acquisition crop ledger carries, for every recording frame, either
the one live detection the crop controller selected (``has_detection``) or a
failed crop (``blank_frame``).  This module turns those row-aligned ledger
arrays into the frozen canonical-detection v1 logical array set:

* one canonical row per frame with a live detection, none for a failed crop;
* canonical frame index ``recording_frame_id - 1`` (the ledger's dense
  one-based recording clock);
* the rig's declared full-frame ``xywh`` top-left pixel box converted to
  normalized ``cx, cy, w, h`` with no correction;
* the default detect-time instance key and the shared geometry derivation.

It is deliberately independent of Zarr I/O and publication.  Reading the
sealed ledger, binding the model record, manifest construction, atomic
publication, selectors, and registry state are separate boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from fisheye.shared.instance_keys import (
    INSTANCE_KEY_ALGORITHM,
    mint_detection_instance_keys,
)
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.canonical_detection_manifest import (
    ACQUISITION_LIVE_CLASS_ID_POLICY,
    ACQUISITION_LIVE_COORDINATE_CONVENTION,
    ACQUISITION_LIVE_FAILED_CROP_POLICY,
    ACQUISITION_LIVE_ROW_SELECTION_POLICY,
    ACQUISITION_LIVE_SELECTION_POLICIES,
)
from fisheye.shared.zarr.detection_schema import (
    CANONICAL_DETECTION_SCHEMA_V1,
    CanonicalDetectionDimensions,
    derive_canonical_detection_geometry,
)
from fisheye.shared.zarr.manifest_digest import (
    CANONICAL_JSON_DIGEST_ALGORITHM,
    canonical_json_bytes,
    canonical_json_sha256,
)


ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_ID = (
    "palette.acquisition_live_detection.binding"
)
ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_VERSION = 1
ACQUISITION_LIVE_CLASS_ID = 0

# Ledger arrays the binder consumes, with their exact dtypes and ranks.
LEDGER_BINDING_ARRAYS: Mapping[str, tuple[np.dtype[Any], int]] = MappingProxyType(
    {
        "source_recording_frame_ids": (np.dtype(np.int64), 1),
        "source_recording_frame_indices": (np.dtype(np.int64), 1),
        "has_detection": (np.dtype(np.bool_), 1),
        "blank_frame": (np.dtype(np.bool_), 1),
        "detection_rect_valid": (np.dtype(np.bool_), 1),
        "source_detection_xywh": (np.dtype(np.float64), 2),
        "source_detection_confidence": (np.dtype(np.float64), 1),
        "crop_state_codes": (np.dtype(np.int16), 1),
        "detection_rect_coordinate_space_codes": (np.dtype(np.int16), 1),
        "detection_rect_layout_codes": (np.dtype(np.int16), 1),
        "detection_rect_semantics_codes": (np.dtype(np.int16), 1),
        "detection_source_codes": (np.dtype(np.int16), 1),
        "selection_policy_codes": (np.dtype(np.int16), 1),
    }
)
_CODED_COLUMNS = (
    "crop_state",
    "detection_rect_coordinate_space",
    "detection_rect_layout",
    "detection_rect_semantics",
    "detection_source",
    "selection_policy",
)
# Required decoded value on every detected row, with the refusal code.
_DETECTED_ROW_DECLARATIONS = (
    (
        "detection_rect_coordinate_space",
        ACQUISITION_LIVE_COORDINATE_CONVENTION["declared_coordinate_space"],
        "coordinate_space_unsupported",
    ),
    (
        "detection_rect_layout",
        ACQUISITION_LIVE_COORDINATE_CONVENTION["declared_layout"],
        "layout_unsupported",
    ),
    (
        "detection_rect_semantics",
        ACQUISITION_LIVE_COORDINATE_CONVENTION["declared_semantics"],
        "semantics_unsupported",
    ),
    ("detection_source", "model", "detection_source_unsupported"),
    ("crop_state", "detected_crop", "crop_state_unsupported"),
)


class AcquisitionLiveDetectionRefusal(ValueError):
    """A deterministic refusal with a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.detail = message


def _refuse(code: str, message: str) -> None:
    raise AcquisitionLiveDetectionRefusal(code, message)


@dataclass(frozen=True)
class AcquisitionCropLedgerRows:
    """The exact ledger rows read from one sealed ledger run."""

    run_name: str
    record_sha256: str
    schema_id: str
    schema_version: int
    camera_serial: str
    row_count: int
    detected_row_count: int
    blank_row_count: int
    code_maps: Mapping[str, Mapping[str, int]]
    arrays: Mapping[str, np.ndarray] = field(repr=False)


@dataclass(frozen=True)
class BoundAcquisitionLiveDetection:
    """Canonical-v1 logical arrays plus immutable live binding evidence."""

    dimensions: CanonicalDetectionDimensions
    arrays: Mapping[str, np.ndarray]
    binding_evidence: Mapping[str, object]
    failed_crop_frame_count: int
    detected_frame_count: int
    ledger_selection_policies: tuple[str, ...]

    def __post_init__(self) -> None:
        if tuple(self.arrays) != CANONICAL_DETECTION_SCHEMA_V1.binding_paths:
            raise ValueError(
                "Bound arrays must follow the exact canonical detection binding order."
            )
        copied: dict[str, np.ndarray] = {}
        for path in CANONICAL_DETECTION_SCHEMA_V1.binding_paths:
            values = np.array(self.arrays[path], copy=True, order="C")
            values.setflags(write=False)
            copied[path] = values
        CANONICAL_DETECTION_SCHEMA_V1.require(copied, dimensions=self.dimensions)
        canonical_json_bytes(self.binding_evidence)
        object.__setattr__(self, "arrays", MappingProxyType(copied))
        object.__setattr__(
            self, "binding_evidence", MappingProxyType(dict(self.binding_evidence))
        )


def _sha256_int64(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(values, dtype=np.int64)
    return hashlib.sha256(canonical.view(np.uint8)).hexdigest()


def _ledger_arrays(ledger: AcquisitionCropLedgerRows) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    n = int(ledger.row_count)
    for name, (dtype, rank) in LEDGER_BINDING_ARRAYS.items():
        if name not in ledger.arrays:
            _refuse("ledger_array_missing", f"ledger lacks {name!r}")
        values = np.asarray(ledger.arrays[name])
        expected_shape = (n,) if rank == 1 else (n, 4)
        if values.dtype != dtype or values.shape != expected_shape:
            _refuse(
                "ledger_array_shape_mismatch",
                f"{name} must be {dtype} {expected_shape}, observed "
                f"{values.dtype} {values.shape}",
            )
        arrays[name] = np.ascontiguousarray(values)
    return arrays


def _decode(
    ledger: AcquisitionCropLedgerRows,
    arrays: Mapping[str, np.ndarray],
    name: str,
) -> np.ndarray:
    """Decode one categorical column to an object array of declared values."""

    mapping = ledger.code_maps.get(name)
    if not isinstance(mapping, Mapping):
        _refuse("ledger_code_map_missing", f"ledger has no code map for {name!r}")
    inverse: dict[int, str] = {}
    for value, code in mapping.items():
        if type(code) is not int or code in inverse:
            _refuse("ledger_code_map_invalid", f"{name} code map is not one-to-one")
        inverse[code] = str(value)
    codes = arrays[f"{name}_codes"].astype(np.int64)
    unique = np.unique(codes)
    unmapped = [int(code) for code in unique if int(code) not in inverse]
    if unmapped:
        _refuse(
            "ledger_code_unmapped",
            f"{name} uses codes absent from its code map: {unmapped}",
        )
    if not codes.size:
        return np.empty(0, dtype=object)
    lookup = np.empty(int(unique.max()) + 1, dtype=object)
    for code in unique.tolist():
        lookup[code] = inverse[code]
    return lookup[codes]


def bind_acquisition_live_detections(
    ledger: AcquisitionCropLedgerRows,
    *,
    recording_identity: str,
    camera_serial: str,
    n_frames: int,
    source_width: int,
    source_height: int,
) -> BoundAcquisitionLiveDetection:
    """Return exact canonical-v1 arrays for one complete live crop ledger."""

    recording = str(recording_identity).strip()
    if not recording:
        raise ValueError("recording_identity cannot be empty.")
    for name, value in (
        ("n_frames", n_frames),
        ("source_width", source_width),
        ("source_height", source_height),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive exact integer.")
    if n_frames > int(np.iinfo(np.int32).max):
        raise ValueError("n_frames exceeds the canonical int32 frame domain.")
    if str(ledger.camera_serial) != str(camera_serial):
        _refuse(
            "camera_mismatch",
            f"ledger camera {ledger.camera_serial!r} differs from the "
            f"acquisition camera {camera_serial!r}",
        )
    if int(ledger.row_count) != int(n_frames):
        _refuse(
            "ledger_row_count_mismatch",
            f"ledger has {ledger.row_count} rows; the camera-frame record "
            f"declares {n_frames} frames",
        )
    arrays = _ledger_arrays(ledger)

    frame_ids = arrays["source_recording_frame_ids"]
    if not np.array_equal(frame_ids, np.arange(1, n_frames + 1, dtype=np.int64)):
        _refuse(
            "frame_identity_not_dense",
            "source_recording_frame_ids must be the dense one-based recording clock",
        )
    frame_indices_all = frame_ids - 1
    if not np.array_equal(arrays["source_recording_frame_indices"], frame_indices_all):
        _refuse(
            "frame_index_not_id_minus_one",
            "source_recording_frame_indices must equal recording_frame_id - 1",
        )
    has = arrays["has_detection"]
    blank = arrays["blank_frame"]
    if np.any(has == blank):
        _refuse(
            "detection_blank_state_inconsistent",
            "every ledger row must be exactly one of detection or blank",
        )
    detected_count = int(np.count_nonzero(has))
    blank_count = int(np.count_nonzero(blank))
    if (
        detected_count != int(ledger.detected_row_count)
        or blank_count != int(ledger.blank_row_count)
    ):
        _refuse(
            "ledger_declared_counts_mismatch",
            "ledger detected/blank counts differ from its arrays",
        )

    decoded = {name: _decode(ledger, arrays, name) for name in _CODED_COLUMNS}
    xywh = arrays["source_detection_xywh"]
    confidence = arrays["source_detection_confidence"]
    valid = arrays["detection_rect_valid"]

    # Failed crops carry no detection: zero geometry and confidence, no valid rect.
    if np.any(valid[blank]):
        _refuse("blank_row_valid_rect", "a blank frame declares a valid detection rect")
    if np.any(xywh[blank] != 0.0) or np.any(confidence[blank] != 0.0):
        _refuse(
            "blank_row_nonzero_box",
            "a blank frame carries a nonzero detection box or confidence",
        )

    if detected_count:
        if not np.all(valid[has]):
            _refuse(
                "detected_row_invalid_rect",
                "a detected frame declares an invalid detection rect",
            )
        for column, required, code in _DETECTED_ROW_DECLARATIONS:
            observed = sorted(set(decoded[column][has].tolist()))
            if observed != [required]:
                _refuse(
                    code,
                    f"detected rows declare {column}={observed!r}; only "
                    f"{required!r} is supported",
                )
        policies = sorted(set(decoded["selection_policy"][has].tolist()))
        unsupported = [item for item in policies if item not in ACQUISITION_LIVE_SELECTION_POLICIES]
        if unsupported:
            _refuse(
                "selection_policy_unsupported",
                f"ledger selection policies {unsupported!r} are not supported",
            )
    else:
        policies = []

    boxes = xywh[has]
    scores64 = confidence[has]
    if boxes.size and (
        not np.isfinite(boxes).all() or np.any(boxes[:, 2] <= 0) or np.any(boxes[:, 3] <= 0)
    ):
        _refuse(
            "box_nonfinite_or_nonpositive",
            "a detected frame has a non-finite or non-positive detection box",
        )
    if boxes.size and (
        np.any(boxes[:, 0] < 0)
        or np.any(boxes[:, 1] < 0)
        or np.any(boxes[:, 0] + boxes[:, 2] > float(source_width))
        or np.any(boxes[:, 1] + boxes[:, 3] > float(source_height))
    ):
        _refuse(
            "box_outside_native_extent",
            f"a detection box lies outside the {source_width}x{source_height} "
            "native camera extent",
        )
    if scores64.size and (
        not np.isfinite(scores64).all() or np.any(scores64 < 0) or np.any(scores64 > 1)
    ):
        _refuse("confidence_invalid", "a live detection confidence is not in [0, 1]")

    # Declared full-frame xywh top-left pixels -> canonical normalized cx,cy,w,h.
    width_f = float(source_width)
    height_f = float(source_height)
    bbox_norm64 = np.column_stack(
        (
            (boxes[:, 0] + boxes[:, 2] * 0.5) / width_f,
            (boxes[:, 1] + boxes[:, 3] * 0.5) / height_f,
            boxes[:, 2] / width_f,
            boxes[:, 3] / height_f,
        )
    ) if boxes.size else np.empty((0, 4), dtype=np.float64)
    bbox_norm = np.ascontiguousarray(bbox_norm64, dtype=np.float32)
    canonical_frames_i64 = np.ascontiguousarray(frame_indices_all[has], dtype=np.int64)
    frame_indices = canonical_frames_i64.astype(np.int32)
    scores = np.ascontiguousarray(scores64, dtype=np.float32)
    class_ids = np.full(frame_indices.shape[0], ACQUISITION_LIVE_CLASS_ID, dtype=np.int32)
    instance_keys = mint_detection_instance_keys(
        recording_identity=recording,
        frame_indices=frame_indices,
        bbox_norm_coords=bbox_norm,
        class_ids=class_ids,
    )
    bbox_img, centers_img = derive_canonical_detection_geometry(
        bbox_norm,
        source_width=source_width,
        source_height=source_height,
    )
    offsets = np.zeros(n_frames + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(has.astype(np.int64), dtype=np.int64)
    dimensions = CanonicalDetectionDimensions(
        n_frames=n_frames,
        n_instances=int(frame_indices.shape[0]),
        source_width=source_width,
        source_height=source_height,
    )
    canonical: dict[str, np.ndarray] = {
        "instances/frame_indices": np.ascontiguousarray(frame_indices),
        "instances/source_acquisition_frame_index": canonical_frames_i64,
        "instances/instance_key": np.ascontiguousarray(instance_keys),
        "instances/bbox_norm_coords": bbox_norm,
        "instances/bbox_img_xyxy": np.ascontiguousarray(bbox_img),
        "instances/centers_img_xy": np.ascontiguousarray(centers_img),
        "instances/scores": scores,
        "instances/class_ids": class_ids,
        "instances/frame_row_offsets": offsets,
    }
    try:
        CANONICAL_DETECTION_SCHEMA_V1.require(canonical, dimensions=dimensions)
    except (TypeError, ValueError) as exc:
        _refuse("canonical_schema_violation", str(exc))

    failed_frames = frame_indices_all[blank]
    payload: dict[str, object] = {
        "schema_id": ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_ID,
        "schema_version": ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_VERSION,
        "recording_identity": recording,
        "camera_serial": str(camera_serial),
        "dimensions": dimensions.as_manifest(),
        "ledger": {
            "run_name": str(ledger.run_name),
            "record_sha256": str(ledger.record_sha256),
            "schema_id": str(ledger.schema_id),
            "schema_version": int(ledger.schema_version),
            "row_count": int(ledger.row_count),
            "detected_row_count": detected_count,
            "blank_row_count": blank_count,
            "categorical_code_maps": {
                name: {str(k): int(v) for k, v in sorted(ledger.code_maps[name].items())}
                for name in _CODED_COLUMNS
            },
            "source_arrays": {
                "digest_algorithm": "sha256_c_contiguous_bytes_v1",
                "sha256": {name: sha256_array(arrays[name]) for name in LEDGER_BINDING_ARRAYS},
            },
        },
        "row_selection": {
            "policy": ACQUISITION_LIVE_ROW_SELECTION_POLICY,
            "ledger_selection_policies": list(policies),
            "class_id_policy": ACQUISITION_LIVE_CLASS_ID_POLICY,
            "class_id": ACQUISITION_LIVE_CLASS_ID,
        },
        "frame_mapping": {
            "domain": "zero_based_recording_parent_frame_index",
            "rule": "recording_frame_id_minus_one",
            "coverage": "every_ledger_row_exactly_once",
        },
        "coordinate_convention": dict(ACQUISITION_LIVE_COORDINATE_CONVENTION),
        "failed_crop_frames": {
            "policy": ACQUISITION_LIVE_FAILED_CROP_POLICY,
            "count": blank_count,
            "frame_indices_sha256_int64": _sha256_int64(failed_frames),
        },
        "canonical_contract": {
            "schema_id": CANONICAL_DETECTION_SCHEMA_V1.schema_id,
            "schema_version": CANONICAL_DETECTION_SCHEMA_V1.schema_version,
            "instance_key_algorithm": INSTANCE_KEY_ALGORITHM,
            "row_order": "canonical_frame_order_one_row_per_detected_frame",
        },
        "canonical_arrays": {
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": {path: sha256_array(values) for path, values in canonical.items()},
        },
    }
    evidence: dict[str, object] = {
        "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
        "digest": canonical_json_sha256(payload),
        "document": payload,
    }
    canonical_json_bytes(evidence)
    return BoundAcquisitionLiveDetection(
        dimensions=dimensions,
        arrays=canonical,
        binding_evidence=evidence,
        failed_crop_frame_count=blank_count,
        detected_frame_count=detected_count,
        ledger_selection_policies=tuple(policies),
    )


__all__ = [
    "ACQUISITION_LIVE_CLASS_ID",
    "ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_ID",
    "ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_VERSION",
    "LEDGER_BINDING_ARRAYS",
    "AcquisitionCropLedgerRows",
    "AcquisitionLiveDetectionRefusal",
    "BoundAcquisitionLiveDetection",
    "bind_acquisition_live_detections",
]
