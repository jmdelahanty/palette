"""Raw-member source binding for quality recipes that read raw ``eyes_union``.

A quality run made with a recipe that needs the raw network foreground binds a
second immutable source beside its refined dense-mask source: the raw member
(``subject_mask_runs/<run>``) of the same recording.  The binding records the
raw manifest digests, the sealed probability encoding and threshold the raw
member declares, the raw channel the recipe reads, and the raw member's exact
row-identity, crop-box and probability-array identities.

The raw channel is not a free choice: it is the channel the recipe's declared
extra input reads (``raw_eyes_union_foreground`` reads ``eyes_union``), and a
binding naming any other channel is refused.

Row identity between raw and refined is verified, never assumed from run
names or row counts: the instance keys, crop row ids, acquisition frames and
frame offsets must have digests equal to the refined quality source's, the
crop boxes (``source_crop_xywh``, the pixel grid each ROI was cut from) must
equal the refined source manifest's crop-box identity wherever that manifest
is supplied (publication, manifest build, publication validation and bundle
cross-binding; a manifest-only check has no refined manifest to compare), and
the ROI geometry and frame domain must agree.

Nothing here changes the existing quality grammar: a run whose recipe needs no
extra input never carries this snapshot (see the version dispatch in
``subject_mask_quality_manifest``).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from fisheye.shared.mask_probability_encoding import (
    VALID_PROBABILITY_ENCODINGS,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    validate_subject_mask_core_run_manifest,
)
from fisheye.shared.zarr.subject_mask_final_layout_units import (
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    RAW_EYES_UNION_FOREGROUND_INPUT,
    raw_eyes_union_foreground_from_probabilities,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_MASK_QUALITY_EXTRA_INPUT_RAW_CHANNELS,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SubjectMaskQualityAnySourceReference,
    SubjectMaskQualityComposableSourceReference,
    SubjectMaskQualityDimensions,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from fisheye.shared.zarr.subject_mask_validation_receipt import (
    SUBJECT_MASK_ARRAY_DIGEST_ALGORITHM,
)

SUBJECT_MASK_QUALITY_RAW_SOURCE_SNAPSHOT_SCHEMA_ID = (
    "palette.subject_mask_quality.raw_source_snapshot"
)
SUBJECT_MASK_QUALITY_RAW_SOURCE_SNAPSHOT_SCHEMA_VERSION = 1
# The one extra input this snapshot grammar binds, and the raw channel that
# input reads.  No other channel can be recorded or admitted.
SUBJECT_MASK_QUALITY_RAW_SOURCE_INPUT = RAW_EYES_UNION_FOREGROUND_INPUT
SUBJECT_MASK_QUALITY_RAW_SOURCE_CHANNEL = SUBJECT_MASK_QUALITY_EXTRA_INPUT_RAW_CHANNELS[
    SUBJECT_MASK_QUALITY_RAW_SOURCE_INPUT
]
SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS = (
    "mask_probs_roi",
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_row_offsets",
    "available_channels",
    "source_crop_xywh",
)
# Arrays whose exact values must be identical in the raw and refined members:
# together they fix which detection instance every row is, in which order, and
# the pixel grid (crop box) each row's ROI was cut from.
SUBJECT_MASK_QUALITY_RAW_ROW_IDENTITY_PATHS = (
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_row_offsets",
    "source_crop_xywh",
)
# Row-identity arrays the refined quality source itself binds, and those
# compared with the refined source manifest's logical array identities.
_REFINED_QUALITY_SOURCE_ROW_IDENTITY_PATHS = (
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_row_offsets",
)
_REFINED_MANIFEST_ROW_IDENTITY_PATHS = ("source_crop_xywh",)
RAW_SOURCE_ROW_IDENTITY_POLICY = (
    "raw_identity_and_crop_box_digests_equal_refined_source_v2"
)
RAW_SOURCE_VALUE_VERIFICATION = (
    "every_raw_probability_row_read_and_compared_to_bound_identity_v1"
)
_RAW_KIND = "raw_probability_uint8"
_RAW_FAMILY = "subject_mask_runs"


def _is_sha256(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _narrow_record_errors(path: str, record: Any) -> list[str]:
    if (
        not isinstance(record, Mapping)
        or set(record) != {"shape", "dtype", "digest_algorithm", "sha256"}
        or record.get("digest_algorithm") != SUBJECT_MASK_ARRAY_DIGEST_ALGORITHM
        or not _is_sha256(record.get("sha256"))
        or not isinstance(record.get("shape"), list)
    ):
        return [f"raw source identity for {path!r} is not an exact array digest"]
    return []


def _probability_record_errors(record: Any) -> list[str]:
    if not isinstance(record, Mapping):
        return ["raw source mask_probs_roi identity is absent"]
    shape = record.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or any(type(value) is not int or value <= 0 for value in shape)
        or record.get("dtype") != "uint8"
    ):
        return ["raw source mask_probs_roi identity must be uint8[N,C,H,W]"]
    if set(record) == {"shape", "dtype", "digest_algorithm", "sha256"}:
        if record.get(
            "digest_algorithm"
        ) != SUBJECT_MASK_ARRAY_DIGEST_ALGORITHM or not _is_sha256(
            record.get("sha256")
        ):
            return ["raw source mask_probs_roi whole-array identity is invalid"]
        return []
    units = record.get("units")
    if (
        record.get("digest_algorithm")
        != SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
        or not isinstance(units, list)
        or not units
        or record.get("unit_count") != len(units)
        or record.get("units_digest") != canonical_json_sha256(units)
    ):
        return ["raw source mask_probs_roi unit identity is invalid"]
    return []


@dataclass(frozen=True)
class SubjectMaskQualityRawSourceReference:
    """One immutable raw member bound by a raw-agreement quality run."""

    run_name: str
    manifest_digest: str
    manifest_payload_digest: str
    manifest_schema_version: int
    logical_schema_id: str
    logical_schema_version: int
    component_labels: tuple[str, ...]
    raw_channel: str
    probability_encoding: str
    threshold: float
    source_array_identities: Mapping[str, Mapping[str, Any]]
    producer_evidence_digest: str | None

    def __post_init__(self) -> None:
        run_name = str(self.run_name).strip()
        if not run_name or "/" in run_name:
            raise ValueError("Raw source run_name must be one archive group name.")
        object.__setattr__(self, "run_name", run_name)
        for name in ("manifest_digest", "manifest_payload_digest"):
            if not _is_sha256(getattr(self, name)):
                raise ValueError(f"Raw source {name} must be lowercase SHA-256.")
        if (
            type(self.manifest_schema_version) is not int
            or type(self.logical_schema_version) is not int
            or not str(self.logical_schema_id).strip()
        ):
            raise ValueError("Raw source schema identity is invalid.")
        labels = tuple(str(label) for label in self.component_labels)
        SubjectMaskComponentRegistry(labels)
        object.__setattr__(self, "component_labels", labels)
        if self.raw_channel != SUBJECT_MASK_QUALITY_RAW_SOURCE_CHANNEL:
            raise ValueError(
                f"Raw source channel {self.raw_channel!r} is not the channel the "
                f"recipe's {SUBJECT_MASK_QUALITY_RAW_SOURCE_INPUT!r} input reads "
                f"({SUBJECT_MASK_QUALITY_RAW_SOURCE_CHANNEL!r})."
            )
        if self.raw_channel not in labels:
            raise ValueError(
                f"Raw source component registry lacks {self.raw_channel!r}."
            )
        if self.probability_encoding not in VALID_PROBABILITY_ENCODINGS:
            raise ValueError("Raw source probability encoding is not recognised.")
        if (
            type(self.threshold) is not float
            or not math.isfinite(self.threshold)
            or not 0.0 <= self.threshold <= 1.0
        ):
            raise ValueError("Raw source threshold must be a finite float in [0, 1].")
        if self.producer_evidence_digest is not None and not _is_sha256(
            self.producer_evidence_digest
        ):
            raise ValueError("Raw source producer evidence digest is invalid.")
        identities = {
            str(path): dict(record)
            for path, record in self.source_array_identities.items()
        }
        if set(identities) != set(SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS):
            raise ValueError(
                "Raw source identities must bind every exact raw source array."
            )
        errors = _probability_record_errors(identities["mask_probs_roi"])
        for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS[1:]:
            errors.extend(_narrow_record_errors(path, identities[path]))
        if errors:
            raise ValueError("; ".join(errors))
        shape = identities["mask_probs_roi"]["shape"]
        if shape[1] != len(labels):
            raise ValueError("Raw source channel axis differs from its registry.")
        if identities["available_channels"]["shape"] != [len(labels)]:
            raise ValueError("Raw source available_channels shape differs.")
        for path in ("instance_key", "source_crop_row_ids"):
            if identities[path]["shape"] != [shape[0]]:
                raise ValueError(f"Raw source {path} row count differs.")
        if identities["source_crop_xywh"]["shape"] != [shape[0], 4]:
            raise ValueError("Raw source source_crop_xywh must be [N,4].")
        object.__setattr__(
            self,
            "source_array_identities",
            MappingProxyType(
                {
                    path: MappingProxyType(dict(identities[path]))
                    for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
                }
            ),
        )

    @property
    def raw_channel_index(self) -> int:
        return self.component_labels.index(self.raw_channel)

    @property
    def n_rois(self) -> int:
        return int(self.source_array_identities["mask_probs_roi"]["shape"][0])

    @property
    def roi_shape(self) -> tuple[int, int]:
        shape = self.source_array_identities["mask_probs_roi"]["shape"]
        return int(shape[2]), int(shape[3])

    def as_manifest(self) -> dict[str, object]:
        return {
            "schema_id": SUBJECT_MASK_QUALITY_RAW_SOURCE_SNAPSHOT_SCHEMA_ID,
            "schema_version": SUBJECT_MASK_QUALITY_RAW_SOURCE_SNAPSHOT_SCHEMA_VERSION,
            "stage": "raw_subject_mask",
            "kind": _RAW_KIND,
            "run_name": self.run_name,
            "run_path": f"{_RAW_FAMILY}/{self.run_name}",
            "manifest_digest": self.manifest_digest,
            "manifest_payload_digest": self.manifest_payload_digest,
            "manifest_schema_version": self.manifest_schema_version,
            "logical_schema_id": self.logical_schema_id,
            "logical_schema_version": self.logical_schema_version,
            "component_labels": list(self.component_labels),
            "component_registry_digest": canonical_json_sha256(
                SubjectMaskComponentRegistry(self.component_labels).as_manifest()
            ),
            "raw_channel": self.raw_channel,
            "raw_channel_index": self.raw_channel_index,
            "probability_encoding": self.probability_encoding,
            "threshold": self.threshold,
            "threshold_source": "raw_member_manifest_logical_schema_threshold",
            "binarisation": "decoded_probability_greater_equal_sealed_threshold",
            "source_array_identities": {
                path: dict(record)
                for path, record in self.source_array_identities.items()
            },
            "producer_evidence_digest": self.producer_evidence_digest,
            "row_identity_paths": list(SUBJECT_MASK_QUALITY_RAW_ROW_IDENTITY_PATHS),
            "row_identity_policy": RAW_SOURCE_ROW_IDENTITY_POLICY,
            "coverage": "every_source_row_exactly_once_in_source_order",
        }


def build_subject_mask_quality_raw_source_reference(
    raw_manifest: Mapping[str, Any],
    *,
    raw_channel: str = SUBJECT_MASK_QUALITY_RAW_SOURCE_CHANNEL,
) -> SubjectMaskQualityRawSourceReference:
    """Bind one validated raw core manifest, reading only its sealed metadata.

    ``raw_channel`` must be the channel the recipe requires (see
    ``subject_mask_quality_recipe_raw_channel``); any other is refused.
    """

    if raw_channel != SUBJECT_MASK_QUALITY_RAW_SOURCE_CHANNEL:
        raise ValueError(
            f"Raw source channel {raw_channel!r} is not the channel the recipe's "
            f"{SUBJECT_MASK_QUALITY_RAW_SOURCE_INPUT!r} input reads "
            f"({SUBJECT_MASK_QUALITY_RAW_SOURCE_CHANNEL!r})."
        )

    errors = validate_subject_mask_core_run_manifest(raw_manifest)
    if errors:
        raise ValueError(
            "Raw source manifest is not a valid raw core manifest: " + "; ".join(errors)
        )
    payload = raw_manifest["payload"]
    if payload.get("kind") != _RAW_KIND or payload.get("stage_family") != _RAW_FAMILY:
        raise ValueError("Raw source manifest is not a raw probability core.")
    logical = payload["logical_schema"]
    threshold = logical.get("threshold")
    if type(threshold) not in (int, float) or isinstance(threshold, bool):
        raise ValueError("Raw source manifest threshold is not sealed.")
    labels = tuple(str(label) for label in logical["components"]["labels"])
    if raw_channel not in labels:
        raise ValueError(
            f"Raw source component registry lacks {raw_channel!r}: {list(labels)!r}."
        )
    arrays = payload["logical_content"]["document"]["arrays"]
    missing = [
        path
        for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
        if path not in arrays
    ]
    if missing:
        raise ValueError(f"Raw source manifest lacks array identities {missing!r}.")
    dependencies = payload.get("coordinate_dependencies")
    document = (
        dependencies.get("document") if isinstance(dependencies, Mapping) else None
    )
    assembly = (
        document.get("recording_assembly") if isinstance(document, Mapping) else None
    )
    producer_evidence_digest = (
        assembly.get("producer_evidence_digest")
        if isinstance(assembly, Mapping)
        else None
    )
    return SubjectMaskQualityRawSourceReference(
        run_name=str(payload["run_id"]),
        manifest_digest=canonical_json_sha256(raw_manifest),
        manifest_payload_digest=str(raw_manifest["payload_digest"]),
        manifest_schema_version=int(raw_manifest["schema_version"]),
        logical_schema_id=str(logical["schema_id"]),
        logical_schema_version=int(logical["schema_version"]),
        component_labels=labels,
        raw_channel=raw_channel,
        probability_encoding=str(logical["probability_encoding"]),
        threshold=float(threshold),
        source_array_identities={
            path: dict(arrays[path])
            for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
        },
        producer_evidence_digest=producer_evidence_digest,
    )


def quality_raw_source_from_manifest(
    value: Mapping[str, Any],
) -> SubjectMaskQualityRawSourceReference:
    """Parse and canonically re-render one persisted raw-source snapshot."""

    expected = {
        "schema_id",
        "schema_version",
        "stage",
        "kind",
        "run_name",
        "run_path",
        "manifest_digest",
        "manifest_payload_digest",
        "manifest_schema_version",
        "logical_schema_id",
        "logical_schema_version",
        "component_labels",
        "component_registry_digest",
        "raw_channel",
        "raw_channel_index",
        "probability_encoding",
        "threshold",
        "threshold_source",
        "binarisation",
        "source_array_identities",
        "producer_evidence_digest",
        "row_identity_paths",
        "row_identity_policy",
        "coverage",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("Quality raw-source snapshot has an unexpected field set.")
    labels = value.get("component_labels")
    identities = value.get("source_array_identities")
    if not isinstance(labels, list) or not isinstance(identities, Mapping):
        raise ValueError("Quality raw-source snapshot fields are malformed.")
    source = SubjectMaskQualityRawSourceReference(
        run_name=value.get("run_name"),
        manifest_digest=value.get("manifest_digest"),
        manifest_payload_digest=value.get("manifest_payload_digest"),
        manifest_schema_version=value.get("manifest_schema_version"),
        logical_schema_id=value.get("logical_schema_id"),
        logical_schema_version=value.get("logical_schema_version"),
        component_labels=tuple(labels),
        raw_channel=value.get("raw_channel"),
        probability_encoding=value.get("probability_encoding"),
        threshold=value.get("threshold"),
        source_array_identities=identities,
        producer_evidence_digest=value.get("producer_evidence_digest"),
    )
    if dict(value) != source.as_manifest():
        raise ValueError("Quality raw-source snapshot is not canonical.")
    return source


def refined_source_narrow_digests(
    source: SubjectMaskQualityAnySourceReference,
) -> dict[str, str]:
    """Exact narrow identity digests a refined quality source binds."""

    if isinstance(source, SubjectMaskQualityComposableSourceReference):
        return {
            path: str(record["sha256"])
            for path, record in source.source_array_logical_identities.items()
            if path != "masks_roi"
        }
    return {
        path: str(value)
        for path, value in source.source_array_values_sha256.items()
        if path != "masks_roi"
    }


def refined_manifest_array_identity(
    refined_manifest: Mapping[str, Any], path: str
) -> Mapping[str, Any]:
    """One exact logical array identity a refined core manifest declares."""

    payload = refined_manifest.get("payload")
    logical = payload.get("logical_content") if isinstance(payload, Mapping) else None
    document = logical.get("document") if isinstance(logical, Mapping) else None
    arrays = document.get("arrays") if isinstance(document, Mapping) else None
    record = arrays.get(path) if isinstance(arrays, Mapping) else None
    if not isinstance(record, Mapping):
        raise ValueError(f"Refined source manifest lacks the {path!r} identity.")
    return record


def require_raw_source_row_identity(
    raw_source: SubjectMaskQualityRawSourceReference,
    *,
    refined_source: SubjectMaskQualityAnySourceReference,
    dimensions: SubjectMaskQualityDimensions | None = None,
    refined_source_manifest: Mapping[str, Any] | None = None,
) -> None:
    """Refuse unless raw and refined bind the same rows in the same order.

    With ``refined_source_manifest`` (which must be the manifest the refined
    source binds) the raw crop boxes are also compared with the refined
    member's, so both members index the same pixel grid.
    """

    refined = refined_source_narrow_digests(refined_source)
    for path in _REFINED_QUALITY_SOURCE_ROW_IDENTITY_PATHS:
        if raw_source.source_array_identities[path]["sha256"] != refined.get(path):
            raise ValueError(
                f"Raw and refined quality sources differ in row identity at {path!r}."
            )
    if refined_source_manifest is not None:
        if canonical_json_sha256(refined_source_manifest) != (
            refined_source.manifest_digest
        ):
            raise ValueError(
                "Refined source manifest differs from the refined quality source."
            )
        for path in _REFINED_MANIFEST_ROW_IDENTITY_PATHS:
            record = refined_manifest_array_identity(refined_source_manifest, path)
            raw_record = raw_source.source_array_identities[path]
            if (
                record.get("sha256") != raw_record["sha256"]
                or record.get("shape") != raw_record["shape"]
                or record.get("dtype") != raw_record["dtype"]
            ):
                raise ValueError(
                    "Raw and refined quality sources differ in row identity at "
                    f"{path!r}."
                )
    if dimensions is not None:
        if raw_source.n_rois != dimensions.n_rois:
            raise ValueError("Raw and refined quality sources differ in row count.")
        if raw_source.roi_shape != (dimensions.roi_height, dimensions.roi_width):
            raise ValueError("Raw and refined quality sources differ in ROI shape.")
        if raw_source.source_array_identities["frame_row_offsets"]["shape"] != [
            dimensions.n_frames + 1
        ]:
            raise ValueError("Raw and refined quality sources differ in frame domain.")


class RawProbabilityIdentityVerifier:
    """Verify ordered contiguous raw probability reads against the raw manifest.

    Whole-array identities are re-hashed in row order; unit identities
    (composable raw cores) are verified per unit.  Either way every byte of
    every raw row the recipe reads is compared with the sealed identity.
    """

    def __init__(self, record: Mapping[str, Any]) -> None:
        errors = _probability_record_errors(record)
        if errors:
            raise ValueError("; ".join(errors))
        self._shape = tuple(int(value) for value in record["shape"])
        self._cursor = 0
        self._whole: str | None = None
        self._unit_verifier: Any = None
        if "sha256" in record:
            self._whole = str(record["sha256"])
            self._digest = hashlib.sha256()
        else:
            from fisheye.shared.zarr.subject_mask_quality_partition import (
                _DenseWorkerValueVerifier,
            )

            self._unit_verifier = _DenseWorkerValueVerifier(
                {
                    "dense_array_units": list(record["units"]),
                    "dense_array_shape": list(record["shape"]),
                }
            )

    def append(self, start_row: int, values: np.ndarray) -> None:
        block = np.asarray(values)
        if (
            block.dtype != np.dtype(np.uint8)
            or tuple(block.shape[1:]) != self._shape[1:]
        ):
            raise ValueError("Raw probability read differs from its bound shape/dtype.")
        if int(start_row) != self._cursor:
            raise ValueError("Raw probability reads are not ordered and contiguous.")
        if self._unit_verifier is not None:
            try:
                self._unit_verifier.append(start_row, block)
            except ValueError as exc:
                raise ValueError(
                    "Raw probabilities differ from the bound raw source identity."
                ) from exc
        else:
            self._digest.update(np.ascontiguousarray(block).view(np.uint8))
        self._cursor += int(block.shape[0])

    def finish(self) -> None:
        if self._cursor != self._shape[0]:
            raise ValueError("Raw probability verification coverage is incomplete.")
        if self._unit_verifier is not None:
            self._unit_verifier.finish()
        elif self._digest.hexdigest() != self._whole:
            raise ValueError(
                "Raw probabilities differ from the bound raw source identity."
            )


def require_raw_narrow_arrays_match(
    raw_source: SubjectMaskQualityRawSourceReference,
    raw_arrays: Mapping[str, Any],
) -> np.ndarray:
    """Hash the live raw identity/availability arrays; return availability."""

    for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS[1:]:
        if path not in raw_arrays:
            raise ValueError(f"Raw source arrays lack {path!r}.")
        values = np.ascontiguousarray(np.asarray(raw_arrays[path][...]))
        record = raw_source.source_array_identities[path]
        if (
            list(values.shape) != record["shape"]
            or str(values.dtype) != record["dtype"]
            or hashlib.sha256(values.view(np.uint8)).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Live raw array {path!r} differs from its raw manifest.")
    probabilities = raw_arrays.get("mask_probs_roi")
    if probabilities is None:
        raise ValueError("Raw source arrays lack 'mask_probs_roi'.")
    if (
        list(int(value) for value in probabilities.shape)
        != (raw_source.source_array_identities["mask_probs_roi"]["shape"])
        or str(np.dtype(probabilities.dtype)) != "uint8"
    ):
        raise ValueError("Live raw mask_probs_roi differs from its raw manifest.")
    return np.asarray(raw_arrays["available_channels"][...], dtype=bool)


def raw_eyes_union_block_foreground(
    probabilities: np.ndarray,
    *,
    raw_source: SubjectMaskQualityRawSourceReference,
    raw_available: np.ndarray,
) -> np.ndarray | None:
    """Plain sealed-threshold foreground of the bound raw channel, or ``None``."""

    index = raw_source.raw_channel_index
    if not bool(np.asarray(raw_available, dtype=bool)[index]):
        return None
    return raw_eyes_union_foreground_from_probabilities(
        np.asarray(probabilities)[:, index],
        encoding=raw_source.probability_encoding,
        threshold=raw_source.threshold,
        source_path=f"{_RAW_FAMILY}/{raw_source.run_name}/mask_probs_roi",
    )


__all__ = [
    "RAW_SOURCE_ROW_IDENTITY_POLICY",
    "RAW_SOURCE_VALUE_VERIFICATION",
    "RawProbabilityIdentityVerifier",
    "SUBJECT_MASK_QUALITY_RAW_ROW_IDENTITY_PATHS",
    "SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS",
    "SUBJECT_MASK_QUALITY_RAW_SOURCE_CHANNEL",
    "SUBJECT_MASK_QUALITY_RAW_SOURCE_INPUT",
    "SUBJECT_MASK_QUALITY_RAW_SOURCE_SNAPSHOT_SCHEMA_ID",
    "SUBJECT_MASK_QUALITY_RAW_SOURCE_SNAPSHOT_SCHEMA_VERSION",
    "SubjectMaskQualityRawSourceReference",
    "build_subject_mask_quality_raw_source_reference",
    "quality_raw_source_from_manifest",
    "raw_eyes_union_block_foreground",
    "refined_manifest_array_identity",
    "refined_source_narrow_digests",
    "require_raw_narrow_arrays_match",
    "require_raw_source_row_identity",
]
