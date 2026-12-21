"""Recording-level subject-mask bundle publication and atomic activation.

Raw probabilities, refined dense authority, and quality diagnostics are
materialized and validated independently.  This module imports those complete
selector-ineligible children into one recording archive, proves their exact
cross-run identity, seals one bundle candidate, and optionally activates only
that bundle through a single root authority envelope.
"""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

import numpy as np
import zarr

from fisheye.shared.atomic_run_publisher import (
    AtomicRunPublishSpec,
    TreeFile,
    atomic_publish_run_group,
    physical_inventory_digest,
    tree_inventory,
)
from fisheye.shared.refined_subject_eye_geometry import EYE_COMPONENTS
from fisheye.shared.subject_mask_worker_receipt import (
    recording_common_authority_eye_assignment_policies,
    validate_recording_subject_mask_assembly_identity,
    validate_recording_subject_mask_refined_source_join,
)
from fisheye.shared.zarr.benchmark_runtime import utc_now
from fisheye.shared.zarr.manifest_digest import (
    CANONICAL_JSON_DIGEST_ALGORITHM,
    canonical_json_bytes,
    canonical_json_sha256,
    metadata_without_empty_group_consolidation,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_COMPOSABLE_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_CORE_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    persisted_subject_mask_core_logical_content_errors,
    read_persisted_subject_mask_core_source_receipt,
    validate_persisted_subject_mask_core_publication,
    validate_receipt_bound_persisted_subject_mask_core_publication,
    validate_subject_mask_core_run_manifest,
)
from fisheye.shared.zarr.subject_mask_cache_publication import (
    SUBJECT_MASK_CACHE_FAMILY,
    SUBJECT_MASK_CACHE_RUN_MANIFEST_ATTRIBUTE,
    validate_persisted_subject_mask_cache_publication,
    validate_receipt_bound_persisted_subject_mask_cache_publication,
    validate_subject_mask_cache_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE,
    quality_policy_from_manifest,
    validate_receipt_bound_subject_mask_quality_publication,
    validate_subject_mask_quality_publication,
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    subject_mask_quality_metadata_declaration_maps,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    build_subject_mask_quality_raw_source_reference,
    quality_raw_source_from_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    subject_mask_quality_recipe_for_policy,
    subject_mask_quality_recipe_raw_channel,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
)
from fisheye.shared.zarr_helpers import (
    archive_metadata_publication_lock,
    consolidate_metadata_capture_expected_warnings,
)
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.shared.zarr_run_completion import (
    COMPLETION_EPOCH_STRICT,
    RUN_COMPLETED_AT_ATTR,
    RUN_COMPLETION_CONTRACT,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
    mark_run_complete,
    mark_run_failed,
    mark_run_started,
    require_runs_parent,
)

SUBJECT_MASK_BUNDLE_FAMILY = "subject_mask_bundle_runs"
SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE = "run_manifest"
SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_ID = "palette.subject_mask.bundle_manifest"
SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_VERSION = 4
SUBJECT_MASK_BUNDLE_MANIFEST_SUPPORTED_VERSIONS = (1, 2, 3, 4)
# A bundle whose quality member binds the raw member (raw-agreement recipe,
# quality manifest v4).  Its cross-binding additionally proves that the
# quality run's raw reference is the bundle's own raw member and the refined
# member's raw core.  Versions 1-4 keep their exact cross-binding bytes and
# refuse a raw-bound quality member.
SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION = 5
# A four-member bundle in which a member may be referenced (already published
# in this archive as a member of a complete bundle of the same recording, and
# bound by run id, path, manifest digests and logical content) instead of
# imported as a fresh copy.  The grammar is per role (``member_acquisition``);
# only the raw role may be referenced.  Import receipt digests cover exactly
# the imported roles, every v6 bundle carries a derivation summary (an index,
# never an authority), and ``quality_raw_source`` is present exactly when the
# quality member is raw-bound, so raw-bound quality composes with v6 instead
# of needing another version.  Versions 1-5 refuse all of these fields.
SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION = 6
_ALL_SUPPORTED_BUNDLE_VERSIONS = (
    *SUBJECT_MASK_BUNDLE_MANIFEST_SUPPORTED_VERSIONS,
    SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION,
)
SUBJECT_MASK_BUNDLE_MEMBER_IMPORTED = "imported"
SUBJECT_MASK_BUNDLE_MEMBER_REFERENCED = "referenced"
SUBJECT_MASK_BUNDLE_REFERENCEABLE_ROLES = ("raw",)
SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_ID = (
    "palette.subject_mask.bundle_derivation_summary"
)
SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_VERSION = 1
SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_POLICY = (
    "index_copied_from_verified_member_manifests_and_refined_sidecar_"
    "not_authority_v1"
)
# Present only in the activation lease of a v6 bundle: every readiness path
# that activation writes, mapped to the state it held before (absent, true or
# false).  Recovery repairs exactly those paths, restores the recorded prior
# state on a path that another complete bundle also binds (a shared member),
# and never rewrites a referenced member whose flag was already set.
SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD = "readiness_prior_states"
SUBJECT_MASK_BUNDLE_READINESS_ABSENT = "absent"
# A v6 bundle duplicates an existing complete bundle exactly when both bind
# the same referenced raw member, their refined members have the same logical
# content, and those refined members have the same derivation identity
# (``SUBJECT_MASK_BUNDLE_DERIVATION_IDENTITY_FIELDS`` of the derivation
# summary, read from each refined member's verified sidecar): the same
# finalization method, per-eye assignment method and parameters, recording
# common scientific authority, and producer evidence.  The producer evidence
# is compared without its ``source_run_path``, the publication's own assembly
# path, which is named after the new refined run and so differs for every
# publication; what remains binds the producing workers (attempts, worker
# runs, per-worker scientific identities and output unit hashes) and the raw
# producer they joined.  ``producer_identity_digest`` (the manifest's digest,
# which includes that path) is therefore not part of the identity.
SUBJECT_MASK_BUNDLE_DUPLICATE_RULE = (
    "same_raw_reference_refined_logical_content_and_derivation_identity_v1"
)
SUBJECT_MASK_BUNDLE_DERIVATION_IDENTITY_FIELDS = (
    "finalization_method",
    "eye_assignment",
    "common_scientific_authority_digest",
    "producer_evidence_digest_without_run_path",
)
# What publication proved about each referenced member before importing.
SUBJECT_MASK_BUNDLE_REFERENCE_VERIFICATION_POLICY = (
    "referenced_member_preimport_verification_v1"
)
# The member's own import receipt (``cluster_output_staging.physical_copy``)
# records an inventory digest over every (path, size) of the imported tree.
# The run-root ``zarr.json`` was rewritten after that inventory was taken, so
# its size is reconstructed from the recorded total and the digest is then
# recomputed: every other file's name and size, and the file count, match.
SUBJECT_MASK_BUNDLE_REFERENCED_INVENTORY_LEVEL = (
    "import_receipt_inventory_all_files_except_run_root_metadata_v1"
)
# Content: either every declared array is decoded and rehashed against the
# member manifest's logical identity, or only the bounded first/last row-band
# samples of the persisted-core validator were compared.
SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED = (
    "decoded_manifest_logical_identity_v1"
)
SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED = "skipped_bounded_samples_only_v1"
SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS = (
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED,
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED,
)
SUBJECT_MASK_BUNDLE_PUBLICATION_SCHEMA_ID = "palette.subject_mask.bundle_publication"
SUBJECT_MASK_BUNDLE_PUBLICATION_SCHEMA_VERSION = 1
SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR = "subject_mask_authority"
SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR = "subject_mask_authority_generation"
SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR = "subject_mask_authority_lease"
SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR = "subject_mask_bundle_selector_eligible"
SUBJECT_MASK_BUNDLE_METADATA_DIGEST_SCOPE = (
    "exact_bundle_group_declaration_redacting_manifest_lifecycle_and_bundle_"
    "eligibility"
)
SUBJECT_MASK_BUNDLE_PUBLICATION_POLICY = (
    "independent_node_local_materialization_then_atomic_run_import_v1"
)
SUBJECT_MASK_BUNDLE_ROLLBACK_POLICY = (
    "retain_imported_complete_selector_ineligible_candidates_v1"
)
SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY = (
    "bundle_members_ready_then_single_root_authority_commit_v1"
)

_MEMBER_SPECS = {
    "raw": ("subject_mask_runs", "raw_probability_uint8"),
    "refined": ("refined_subject_masks_runs", "refined_dense_core"),
    "quality": ("subject_mask_quality_runs", "subject_mask_quality"),
}
_V3_MEMBER_SPECS = {
    **_MEMBER_SPECS,
    "presentation_cache": (
        SUBJECT_MASK_CACHE_FAMILY,
        "sampled_contour_display_cache",
    ),
}
_IDENTITY_PATHS = (
    "source_crop_row_ids",
    "instance_key",
    "source_acquisition_frame_index",
    "frame_row_offsets",
    "source_crop_xywh",
)
_LEGACY_V1_IDENTITY_PATHS = (*_IDENTITY_PATHS, "available_channels")
_FAMILY_SELECTOR_ATTRS = (
    "latest",
    "latest_complete",
    "latest_pending",
    "authoritative_run",
)
_COORDINATE_CORE_MANIFEST_VERSIONS = {
    SUBJECT_MASK_CORE_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_CORE_COMPOSABLE_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
}


def _member_specs_for_version(version: int) -> Mapping[str, tuple[str, str]]:
    if version in (1, 2):
        return _MEMBER_SPECS
    if version in (
        3,
        4,
        SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION,
        SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION,
    ):
        return _V3_MEMBER_SPECS
    raise ValueError(f"Unsupported subject-mask bundle schema version: {version}.")


def _quality_is_raw_bound(quality_manifest: Mapping[str, Any]) -> bool:
    return (
        quality_manifest.get("schema_version")
        == SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION
    )


def _quality_raw_cross_binding(
    *,
    raw_manifest: Mapping[str, Any],
    refined_manifest: Mapping[str, Any],
    quality_manifest: Mapping[str, Any],
) -> dict[str, object]:
    """Prove the quality run's raw reference is the bundle's raw member."""

    quality_payload = quality_manifest.get("payload")
    snapshot_value = (
        quality_payload.get("source_raw_subject_mask_snapshot")
        if isinstance(quality_payload, Mapping)
        else None
    )
    if not isinstance(snapshot_value, Mapping):
        raise ValueError("Raw-bound quality member lacks its raw-source binding.")
    policy_value = (
        quality_payload.get("policy") if isinstance(quality_payload, Mapping) else None
    )
    if not isinstance(policy_value, Mapping):
        raise ValueError("Raw-bound quality member lacks its quality policy.")
    # The channel is the one the quality run's recipe reads, never the
    # snapshot's own declaration.
    required_channel = subject_mask_quality_recipe_raw_channel(
        subject_mask_quality_recipe_for_policy(
            quality_policy_from_manifest(policy_value)
        )
    )
    snapshot = quality_raw_source_from_manifest(snapshot_value)
    if snapshot.raw_channel != required_channel:
        raise ValueError(
            "Quality raw-source channel differs from the channel its recipe reads."
        )
    raw_payload = raw_manifest.get("payload")
    if (
        not isinstance(raw_payload, Mapping)
        or snapshot.run_name != raw_payload.get("run_id")
        or snapshot.manifest_payload_digest != raw_manifest.get("payload_digest")
        or snapshot.manifest_digest != canonical_json_sha256(raw_manifest)
    ):
        raise ValueError("Quality member binds another raw run than the bundle's.")
    if (
        build_subject_mask_quality_raw_source_reference(
            raw_manifest, raw_channel=required_channel
        )
        != snapshot
    ):
        raise ValueError("Quality raw-source binding differs from the raw member.")
    refined_crop_boxes = _manifest_array_document(refined_manifest).get(
        "source_crop_xywh"
    )
    raw_crop_boxes = snapshot.source_array_identities["source_crop_xywh"]
    if not isinstance(refined_crop_boxes, Mapping) or any(
        refined_crop_boxes.get(name) != raw_crop_boxes[name]
        for name in ("shape", "dtype", "sha256")
    ):
        raise ValueError(
            "Quality raw-source crop boxes differ from the refined member's."
        )
    refined_payload = refined_manifest.get("payload")
    dependencies = (
        refined_payload.get("coordinate_dependencies")
        if isinstance(refined_payload, Mapping)
        else None
    )
    document = dependencies.get("document") if isinstance(dependencies, Mapping) else None
    refined_raw_core = document.get("raw_core") if isinstance(document, Mapping) else None
    if refined_raw_core is not None and (
        not isinstance(refined_raw_core, Mapping)
        or refined_raw_core.get("run_id") != snapshot.run_name
        or refined_raw_core.get("manifest_payload_digest")
        != snapshot.manifest_payload_digest
    ):
        raise ValueError("Quality raw source differs from the refined member's raw core.")
    return {
        "raw_run_id": snapshot.run_name,
        "raw_manifest_payload_digest": snapshot.manifest_payload_digest,
        "raw_manifest_document_digest": snapshot.manifest_digest,
        "raw_source_snapshot_digest": canonical_json_sha256(snapshot.as_manifest()),
        "raw_channel": snapshot.raw_channel,
        "probability_encoding": snapshot.probability_encoding,
        "threshold": snapshot.threshold,
        "refined_raw_core_bound": refined_raw_core is not None,
        "binding_policy": (
            "quality_raw_snapshot_equals_bundle_raw_member_and_refined_raw_core_v1"
        ),
    }


def _strict_json(path: Path) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError(f"Non-finite JSON token is forbidden: {value}")

    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError(f"Expected one JSON object at {path}.")
    return value


def _require_run_id(value: str, *, name: str) -> str:
    resolved = str(value).strip()
    if (
        not resolved
        or "/" in resolved
        or resolved in {".", ".."}
        or any(character.isspace() for character in resolved)
    ):
        raise ValueError(f"{name} must be one safe nonempty run id.")
    return resolved


def _manifest_array_document(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = manifest.get("payload")
    logical = payload.get("logical_content") if isinstance(payload, Mapping) else None
    document = logical.get("document") if isinstance(logical, Mapping) else None
    arrays = document.get("arrays") if isinstance(document, Mapping) else None
    if not isinstance(arrays, Mapping) or not arrays:
        raise ValueError("Run manifest lacks its exact logical array inventory.")
    return arrays


def _manifest_dimensions(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = manifest.get("payload")
    logical = payload.get("logical_schema") if isinstance(payload, Mapping) else None
    dimensions = logical.get("dimensions") if isinstance(logical, Mapping) else None
    if not isinstance(dimensions, Mapping):
        raise ValueError("Run manifest lacks exact dimensions.")
    return dimensions


def _manifest_components(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = manifest.get("payload")
    logical = payload.get("logical_schema") if isinstance(payload, Mapping) else None
    components = logical.get("components") if isinstance(logical, Mapping) else None
    if not isinstance(components, Mapping):
        raise ValueError("Run manifest lacks an exact component registry.")
    return components


def _array_metadata_errors(
    run: Any,
    declarations: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    for path, declaration in declarations.items():
        if not isinstance(declaration, Mapping):
            errors.append(f"array declaration is invalid at {path}")
            continue
        try:
            array = run[str(path)]
        except (KeyError, FileNotFoundError):
            errors.append(f"array is absent at {path}")
            continue
        if list(array.shape) != declaration.get("shape"):
            errors.append(f"array shape differs at {path}")
        if str(np.dtype(array.dtype)) != declaration.get("dtype"):
            errors.append(f"array dtype differs at {path}")
    return errors


def _validate_local_core_tree(
    run_path: Path,
    *,
    family: str,
    run_id: str,
    kind: str,
) -> dict[str, object]:
    errors: list[str] = []
    try:
        run = zarr.open_group(str(run_path), mode="r", use_consolidated=False)
        manifest = run.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
        if not isinstance(manifest, Mapping):
            return {"valid": False, "errors": ["core run_manifest is absent"]}
        errors.extend(validate_subject_mask_core_run_manifest(manifest))
        payload = manifest.get("payload")
        if not isinstance(payload, Mapping):
            errors.append("core manifest payload is absent")
        else:
            if (
                payload.get("run_id") != run_id
                or payload.get("stage_family") != family
                or payload.get("kind") != kind
            ):
                errors.append("core manifest path/kind binding differs")
            errors.extend(
                _array_metadata_errors(run, _manifest_array_document(manifest))
            )
        if run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
            errors.append("core run is not complete")
        if run.attrs.get("stage_selector_eligible") is not False:
            errors.append("core run is not selector-ineligible")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    return {"valid": not errors, "errors": errors}


def _validate_local_quality_tree(
    run_path: Path,
    *,
    run_id: str,
) -> dict[str, object]:
    errors: list[str] = []
    try:
        run = zarr.open_group(str(run_path), mode="r", use_consolidated=False)
        manifest = run.attrs.get(SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE)
        if not isinstance(manifest, Mapping):
            return {"valid": False, "errors": ["quality run_manifest is absent"]}
        errors.extend(validate_subject_mask_quality_run_manifest(manifest))
        payload = manifest.get("payload")
        if not isinstance(payload, Mapping) or payload.get("run_id") != run_id:
            errors.append("quality manifest path binding differs")
        errors.extend(_array_metadata_errors(run, _manifest_array_document(manifest)))
        if run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
            errors.append("quality run is not complete")
        if run.attrs.get("stage_selector_eligible") is not False:
            errors.append("quality run is not selector-ineligible")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    return {"valid": not errors, "errors": errors}


def _validate_local_cache_tree(
    run_path: Path,
    *,
    run_id: str,
) -> dict[str, object]:
    errors: list[str] = []
    try:
        run = zarr.open_group(str(run_path), mode="r", use_consolidated=False)
        manifest = run.attrs.get(SUBJECT_MASK_CACHE_RUN_MANIFEST_ATTRIBUTE)
        if not isinstance(manifest, Mapping):
            return {"valid": False, "errors": ["cache run_manifest is absent"]}
        errors.extend(validate_subject_mask_cache_run_manifest(manifest))
        payload = manifest.get("payload")
        if not isinstance(payload, Mapping) or payload.get("run_id") != run_id:
            errors.append("cache manifest path binding differs")
        else:
            errors.extend(
                _array_metadata_errors(run, _manifest_array_document(manifest))
            )
        if run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
            errors.append("cache run is not complete")
        if run.attrs.get("stage_selector_eligible") is not False:
            errors.append("cache run is not selector-ineligible")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    return {"valid": not errors, "errors": errors}


def _member_reference(
    *, role: str, family: str, run_id: str, manifest: Mapping[str, Any]
) -> dict[str, object]:
    payload = manifest["payload"]
    logical = payload["logical_content"]
    return {
        "role": role,
        "family": family,
        "run_id": run_id,
        "run_path": f"{family}/{run_id}",
        "manifest_schema_id": manifest["schema_id"],
        "manifest_schema_version": manifest["schema_version"],
        "manifest_payload_digest": manifest["payload_digest"],
        "manifest_document_digest": canonical_json_sha256(manifest),
        "logical_content_digest": logical["digest"],
    }


def _bundle_cross_binding(
    *,
    raw_manifest: Mapping[str, Any],
    refined_manifest: Mapping[str, Any],
    quality_manifest: Mapping[str, Any],
    refined_run_id: str,
    cache_manifest: Mapping[str, Any] | None = None,
    schema_version: int = SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_VERSION,
) -> dict[str, object]:
    version = int(schema_version)
    if version not in _ALL_SUPPORTED_BUNDLE_VERSIONS:
        raise ValueError(f"Unsupported subject-mask bundle schema version: {version}.")
    raw_bound_bundle = (
        version == SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION
    )
    shared_member_bundle = (
        version == SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
    )
    quality_raw_bound = _quality_is_raw_bound(quality_manifest)
    if quality_raw_bound and not (raw_bound_bundle or shared_member_bundle):
        raise ValueError(
            f"A raw-bound quality member requires bundle v5, not bundle v{version}."
        )
    if raw_bound_bundle and not quality_raw_bound:
        raise ValueError(
            "Bundle v5 requires a raw-bound quality member; this quality member "
            "binds no raw source."
        )
    raw_dimensions = dict(_manifest_dimensions(raw_manifest))
    refined_dimensions = dict(_manifest_dimensions(refined_manifest))
    raw_components = dict(_manifest_components(raw_manifest))
    refined_components = dict(_manifest_components(refined_manifest))
    if version == 1:
        if raw_dimensions != refined_dimensions:
            raise ValueError("Raw and refined subject-mask dimensions differ.")
        if raw_components != refined_components:
            raise ValueError(
                "Raw and refined subject-mask component registries differ."
            )
        identity_paths = _LEGACY_V1_IDENTITY_PATHS
    else:
        for name in ("n_frames", "n_rois", "roi_height", "roi_width"):
            if raw_dimensions.get(name) != refined_dimensions.get(name):
                raise ValueError(
                    "Raw and refined subject-mask row/pixel domains differ for "
                    f"{name!r}."
                )
        identity_paths = _IDENTITY_PATHS
    raw_arrays = _manifest_array_document(raw_manifest)
    refined_arrays = _manifest_array_document(refined_manifest)
    identity: dict[str, str] = {}
    for path in identity_paths:
        raw_declaration = raw_arrays.get(path)
        refined_declaration = refined_arrays.get(path)
        if not isinstance(raw_declaration, Mapping) or not isinstance(
            refined_declaration, Mapping
        ):
            raise ValueError(f"Bundle identity array {path!r} is absent.")
        raw_hash = raw_declaration.get("sha256")
        refined_hash = refined_declaration.get("sha256")
        if raw_hash != refined_hash:
            raise ValueError(f"Raw/refined identity differs at {path!r}.")
        identity[path] = str(raw_hash)

    quality_payload = quality_manifest.get("payload")
    quality_source = (
        quality_payload.get("source_refined_subject_mask_snapshot")
        if isinstance(quality_payload, Mapping)
        else None
    )
    if not isinstance(quality_source, Mapping):
        raise ValueError("Quality manifest lacks its refined-source binding.")
    quality_source_hashes = quality_source.get("source_array_values_sha256")
    quality_source_identities = quality_source.get("source_array_logical_identities")
    quality_source_paths = (
        "masks_roi",
        "instance_key",
        "source_crop_row_ids",
        "source_acquisition_frame_index",
        "frame_row_offsets",
        "available_channels",
    )
    composable_quality = quality_source.get("source_identity_kind") == (
        "composable_logical_arrays_v1"
    )
    if composable_quality:
        if not isinstance(quality_source_identities, Mapping) or set(
            quality_source_identities
        ) != set(quality_source_paths):
            raise ValueError("Composable quality source identities are not exact.")
        expected_source_hashes = {
            path: str(quality_source_identities[path]["sha256"])
            for path in quality_source_paths[1:]
        }
        if dict(quality_source_identities["masks_roi"]) != dict(
            refined_arrays["masks_roi"]
        ):
            raise ValueError("Quality/refined composable dense identity differs.")
    else:
        if not isinstance(quality_source_hashes, Mapping) or set(
            quality_source_hashes
        ) != set(quality_source_paths):
            raise ValueError("Quality manifest source-array identities are not exact.")
        expected_source_hashes = {
            path: str(quality_source_hashes[path]) for path in quality_source_paths
        }
    for path in quality_source_paths[1:]:
        if expected_source_hashes[path] != refined_arrays[path].get("sha256"):
            raise ValueError(
                f"Quality/refined narrow source identity differs at {path!r}."
            )
    expected_quality_source: dict[str, object] = {
        "run_name": refined_run_id,
        "run_path": f"refined_subject_masks_runs/{refined_run_id}",
        "manifest_digest": canonical_json_sha256(refined_manifest),
        "component_registry_digest": canonical_json_sha256(refined_components),
    }
    if composable_quality:
        expected_quality_source.update(
            {
                "source_identity_kind": "composable_logical_arrays_v1",
                "dense_array_logical_identity_digest": canonical_json_sha256(
                    refined_arrays["masks_roi"]
                ),
                "source_array_logical_identities": {
                    path: dict(refined_arrays[path]) for path in quality_source_paths
                },
            }
        )
    else:
        expected_quality_source.update(
            {
                "dense_array_values_sha256": expected_source_hashes["masks_roi"],
                "source_array_values_sha256": expected_source_hashes,
            }
        )
    for name, expected in expected_quality_source.items():
        if quality_source.get(name) != expected:
            raise ValueError(f"Quality/refined source binding differs for {name!r}.")
    quality_dimensions = _manifest_dimensions(quality_manifest)
    for name in ("n_frames", "n_rois", "n_channels", "roi_height", "roi_width"):
        if quality_dimensions.get(name) != refined_dimensions.get(name):
            raise ValueError(f"Quality/refined dimensions differ for {name!r}.")
    cross_binding: dict[str, object] = {
        "dimensions": refined_dimensions,
        "components": refined_components,
        "component_registry_digest": canonical_json_sha256(refined_components),
        "raw_refined_identity_array_values_sha256": identity,
        "quality_source_identity": (
            {
                "kind": "composable_logical_arrays_v1",
                "dense_array_logical_identity_digest": canonical_json_sha256(
                    refined_arrays["masks_roi"]
                ),
                "source_array_logical_identities_digest": canonical_json_sha256(
                    {path: dict(refined_arrays[path]) for path in quality_source_paths}
                ),
            }
            if composable_quality
            else {
                "kind": "whole_array_sha256_v1",
                "source_array_values_sha256": expected_source_hashes,
            }
        ),
        "quality_source_manifest_digest": canonical_json_sha256(refined_manifest),
        "identity_policy": (
            "exact_logical_array_hash_equality_v1"
            if "sha256" in refined_arrays["masks_roi"]
            else (
                "manifest_bound_composable_dense_identity_v2"
                if composable_quality
                else "manifest_bound_composable_dense_identity_plus_quality_sha_v1"
            )
        ),
    }
    if version >= 2:
        cross_binding.update(
            {
                "raw_dimensions": raw_dimensions,
                "raw_components": raw_components,
                "raw_component_registry_digest": canonical_json_sha256(raw_components),
                "component_registry_policy": "raw_and_refined_bound_independently_v1",
            }
        )
    raw_coordinate = raw_manifest.get("schema_version") in (
        _COORDINATE_CORE_MANIFEST_VERSIONS
    )
    refined_coordinate = refined_manifest.get("schema_version") in (
        _COORDINATE_CORE_MANIFEST_VERSIONS
    )
    if raw_coordinate is not refined_coordinate:
        raise ValueError(
            "Raw and refined bundle members must both carry coordinate-v4/v5 or "
            "both remain legacy."
        )
    if raw_coordinate and raw_manifest.get("schema_version") != (
        refined_manifest.get("schema_version")
    ):
        raise ValueError("Raw and refined coordinate core versions differ.")
    if shared_member_bundle and not raw_coordinate:
        # Sharing a member is safe only through the refined core's exact
        # raw_core binding, which legacy cores do not carry.
        raise ValueError(
            "Bundle v6 requires coordinate-v4/v5 raw and refined cores; legacy "
            "cores carry no raw-core binding."
        )
    if raw_coordinate:
        raw_payload = raw_manifest["payload"]
        refined_payload = refined_manifest["payload"]
        raw_catalog = raw_payload["coordinate_contract"]
        refined_catalog = refined_payload["coordinate_contract"]
        raw_dependencies = raw_payload["coordinate_dependencies"]["document"]
        refined_dependencies = refined_payload["coordinate_dependencies"]["document"]
        raw_core_binding = refined_dependencies.get("raw_core")
        if raw_dependencies.get("crop") != refined_dependencies.get("crop"):
            raise ValueError("Raw and refined coordinate crop authorities differ.")
        expected_raw_binding = {
            "run_id": raw_payload["run_id"],
            "manifest_payload_digest": raw_manifest["payload_digest"],
            "coordinate_catalog_digest": raw_catalog["digest"],
        }
        if raw_core_binding != expected_raw_binding:
            raise ValueError("Refined coordinate member binds another raw core.")
        cross_binding["coordinate_contract"] = {
            "crop": dict(raw_dependencies["crop"]),
            "raw_coordinate_catalog_digest": raw_catalog["digest"],
            "refined_coordinate_catalog_digest": refined_catalog["digest"],
            "raw_recording_assembly": dict(raw_dependencies["recording_assembly"]),
            "refined_recording_assembly": dict(
                refined_dependencies["recording_assembly"]
            ),
            "refined_raw_core_binding": dict(raw_core_binding),
            "binding_policy": (
                "crop_v2_raw_core_v5_refined_core_v5_exact_v1"
                if raw_manifest.get("schema_version")
                == SUBJECT_MASK_CORE_COMPOSABLE_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
                else "crop_v2_raw_core_v4_refined_core_v4_exact_v1"
            ),
        }
    if version >= 3:
        if not isinstance(cache_manifest, Mapping):
            raise ValueError("Bundle v3 requires a sampled-contour cache manifest.")
        cache_payload = cache_manifest.get("payload")
        cache_source = (
            cache_payload.get("source_refined_subject_mask_snapshot")
            if isinstance(cache_payload, Mapping)
            else None
        )
        if not isinstance(cache_source, Mapping):
            raise ValueError("Presentation cache lacks its refined-source binding.")
        expected_cache_source: dict[str, object] = {
            "run_name": refined_run_id,
            "run_path": f"refined_subject_masks_runs/{refined_run_id}",
            "manifest_payload_digest": refined_manifest["payload_digest"],
            "manifest_document_digest": canonical_json_sha256(refined_manifest),
            "component_registry_digest": canonical_json_sha256(refined_components),
            "row_identity_array_values_sha256": {
                path: refined_arrays[path]["sha256"] for path in _IDENTITY_PATHS
            },
        }
        if composable_quality:
            expected_cache_source.update(
                {
                    "dense_identity_kind": "composable_logical_units_v1",
                    "dense_array_logical_identity_digest": canonical_json_sha256(
                        refined_arrays["masks_roi"]
                    ),
                    "dense_array_logical_identity": dict(refined_arrays["masks_roi"]),
                }
            )
        else:
            expected_cache_source["dense_array_values_sha256"] = expected_source_hashes[
                "masks_roi"
            ]
        for name, expected in expected_cache_source.items():
            if cache_source.get(name) != expected:
                raise ValueError(
                    f"Presentation-cache/refined source binding differs for {name!r}."
                )
        cache_dimensions = cache_payload.get("dimensions")
        cache_components = cache_payload.get("components")
        if cache_dimensions != refined_dimensions:
            raise ValueError("Presentation-cache/refined dimensions differ.")
        if cache_components != refined_components:
            raise ValueError("Presentation-cache/refined components differ.")
        cache_extension = cache_payload.get("cache_extension")
        if not isinstance(cache_extension, Mapping):
            raise ValueError("Presentation cache lacks its closed-world extension.")
        presentation_binding: dict[str, object] = {
            "source_refined_run_id": refined_run_id,
            "source_refined_manifest_digest": canonical_json_sha256(refined_manifest),
            "source_component_registry_digest": canonical_json_sha256(
                refined_components
            ),
            "source_row_identity_array_values_sha256": {
                path: refined_arrays[path]["sha256"] for path in _IDENTITY_PATHS
            },
            "cache_extension_receipts_digest": cache_extension.get("receipts_digest"),
            "binding_policy": (
                "manifest_composable_dense_identity_and_row_identity_v2"
                if composable_quality
                else "exact_dense_authority_and_row_identity_v1"
            ),
        }
        if composable_quality:
            presentation_binding["source_dense_array_logical_identity_digest"] = (
                canonical_json_sha256(refined_arrays["masks_roi"])
            )
        else:
            presentation_binding["source_dense_array_values_sha256"] = (
                expected_source_hashes["masks_roi"]
            )
        cross_binding["presentation_cache"] = presentation_binding
    if raw_bound_bundle or (shared_member_bundle and quality_raw_bound):
        cross_binding["quality_raw_source"] = _quality_raw_cross_binding(
            raw_manifest=raw_manifest,
            refined_manifest=refined_manifest,
            quality_manifest=quality_manifest,
        )
    return cross_binding


def _normalized_bundle_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    normalized = metadata_without_empty_group_consolidation(value, path="")
    attributes = normalized.get("attributes")
    if not isinstance(attributes, Mapping):
        raise ValueError("Bundle group metadata attributes are absent.")
    redacted = dict(attributes)
    for name in (
        SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE,
        "status",
        RUN_COMPLETION_STATUS_ATTR,
        RUN_COMPLETED_AT_ATTR,
        SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    ):
        redacted.pop(name, None)
    normalized["attributes"] = redacted
    return normalized


def _bundle_metadata_digest(
    archive: Path,
    *,
    bundle_id: str,
    archive_root_metadata: Mapping[str, Any] | None = None,
) -> str:
    run_path = archive / SUBJECT_MASK_BUNDLE_FAMILY / bundle_id
    direct = _strict_json(run_path / "zarr.json")
    root = (
        archive_root_metadata
        if archive_root_metadata is not None
        else _strict_json(archive / "zarr.json")
    )
    envelope = root.get("consolidated_metadata")
    flattened = envelope.get("metadata") if isinstance(envelope, Mapping) else None
    full_path = f"{SUBJECT_MASK_BUNDLE_FAMILY}/{bundle_id}"
    consolidated = flattened.get(full_path) if isinstance(flattened, Mapping) else None
    if not isinstance(consolidated, Mapping):
        raise ValueError("Consolidated metadata lacks the subject-mask bundle.")
    direct_normalized = _normalized_bundle_metadata(direct)
    consolidated_normalized = _normalized_bundle_metadata(consolidated)
    if direct_normalized != consolidated_normalized:
        raise ValueError("Direct and consolidated bundle metadata differ.")
    return canonical_json_sha256(direct_normalized)


def _is_sha256_text(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _worker_assembly_producer_commit(
    manifest: Mapping[str, Any], *, role: str
) -> str | None:
    """Return the producer commit a member manifest's worker assembly binds.

    Quality and presentation-cache members built from worker receipts (the
    clip finalization step) carry the producing commit inside their
    manifest-bound worker assembly; members computed by the recording
    publisher itself carry none.
    """

    payload = manifest.get("payload")
    receipt = payload.get("write_receipt") if isinstance(payload, Mapping) else None
    assembly = receipt.get("worker_assembly") if isinstance(receipt, Mapping) else None
    if assembly is None:
        return None
    if not isinstance(assembly, Mapping):
        raise ValueError(f"The {role} member's worker assembly is malformed.")
    document = assembly.get("payload") if role == "quality" else assembly
    commit = document.get("producer_commit") if isinstance(document, Mapping) else None
    if not isinstance(commit, str) or not commit.strip():
        raise ValueError(f"The {role} member's worker assembly lacks its commit.")
    return commit


def _derivation_summary_manifest_fields(
    manifests: Mapping[str, Mapping[str, Any]],
    *,
    refined_only: bool = False,
) -> dict[str, object]:
    """Summary fields copied directly from the sealed member manifests.

    ``refined_only`` returns just the ``refined`` fields (the other members
    are not read).
    """

    raw = manifests["raw"]
    refined = manifests["refined"]
    refined_payload = refined["payload"]
    source = refined_payload.get("source")
    receipt_binding = (
        source.get("validation_receipt") if isinstance(source, Mapping) else None
    )
    source_manifest = source.get("manifest") if isinstance(source, Mapping) else None
    source_payload = (
        source_manifest.get("payload") if isinstance(source_manifest, Mapping) else None
    )
    producer = (
        source_payload.get("producer_identity")
        if isinstance(source_payload, Mapping)
        else None
    )
    if not isinstance(receipt_binding, Mapping) or not isinstance(producer, Mapping):
        raise ValueError(
            "Refined member lacks the source-receipt binding a derivation summary "
            "indexes."
        )
    refined_fields = {
        "refined_run_id": refined_payload["run_id"],
        "refined_manifest_payload_digest": refined["payload_digest"],
        "refined_logical_content_digest": refined_payload["logical_content"]["digest"],
        "source_validation_receipt_payload_digest": receipt_binding.get(
            "payload_digest"
        ),
        "producer_identity_digest": producer.get("digest"),
    }
    if refined_only:
        return {"refined": refined_fields}
    return {
        "prediction_set": {
            "raw_run_id": raw["payload"]["run_id"],
            "raw_manifest_payload_digest": raw["payload_digest"],
            "raw_logical_content_digest": raw["payload"]["logical_content"]["digest"],
        },
        "refined": refined_fields,
        "worker_producer_commits": {
            role: _worker_assembly_producer_commit(manifests[role], role=role)
            for role in ("quality", "presentation_cache")
        },
    }


def _derivation_summary_sidecar_fields(
    archive: Path,
    refined_manifest: Mapping[str, Any],
) -> dict[str, object]:
    """Derivation fields read from the refined member's verified sidecar.

    The sidecar is bound to the refined manifest by its document and payload
    digests; its producer evidence must equal the manifest's producer
    identity and pass the recording-assembly validator before any value is
    copied from its recording-common scientific authority.
    """

    payload = refined_manifest["payload"]
    source_payload = payload["source"]["manifest"]["payload"]
    receipt = read_persisted_subject_mask_core_source_receipt(
        archive, refined_manifest
    )
    evidence = receipt["payload"].get("producer_evidence")
    producer = source_payload.get("producer_identity")
    if (
        not isinstance(evidence, Mapping)
        or not isinstance(producer, Mapping)
        or canonical_json_sha256(evidence) != producer.get("digest")
    ):
        raise ValueError(
            "Refined sidecar producer evidence differs from the refined manifest's "
            "producer identity."
        )
    dimensions = source_payload["dimensions"]
    validated = validate_recording_subject_mask_assembly_identity(
        evidence,
        kind=str(source_payload["kind"]),
        stage_kind="refined_subject_mask",
        source_run_path=str(source_payload["run_path"]),
        n_rois=int(dimensions["n_rois"]),
        n_frames=int(dimensions["n_frames"]),
    )
    authority = validated["common_scientific_authority"]
    try:
        policies = recording_common_authority_eye_assignment_policies(
            authority, components=EYE_COMPONENTS
        )
    except ValueError as exc:
        raise ValueError(f"Refined derivation is unreadable: {exc}") from exc
    eye_assignment: dict[str, dict[str, object]] = {
        component: {
            "assignment_method": method,
            "assignment_parameters_digest": (
                None if parameters is None else canonical_json_sha256(parameters)
            ),
        }
        for component, (method, parameters) in policies.items()
    }
    method = authority["inference_contract"].get("method")
    if method is not None and not isinstance(method, str):
        raise ValueError("Refined finalization method is not text.")
    return {
        "common_scientific_authority_digest": canonical_json_sha256(authority),
        "producer_evidence_digest_without_run_path": canonical_json_sha256(
            {
                name: value
                for name, value in evidence.items()
                if name != "source_run_path"
            }
        ),
        "finalization_method": method,
        "eye_assignment": eye_assignment,
    }


def _bundle_derivation_summary(
    archive: Path,
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, object]:
    """Build the v6 derivation summary from verified member sources.

    ``archive`` is the root against which the refined manifest's sidecar path
    resolves (a local snapshot before import, the archive afterwards).
    """

    fields = _derivation_summary_manifest_fields(manifests)
    fields["refined"].update(  # type: ignore[union-attr]
        _derivation_summary_sidecar_fields(archive, manifests["refined"])
    )
    return {
        "schema_id": SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_ID,
        "schema_version": SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_VERSION,
        "policy": SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_POLICY,
        **fields,
    }


def _derivation_summary_errors(
    summary: object,
    members: Mapping[str, Any],
) -> list[str]:
    """Structural and member-reference checks; needs no archive reads."""

    if not isinstance(summary, Mapping) or set(summary) != {
        "schema_id",
        "schema_version",
        "policy",
        "prediction_set",
        "refined",
        "worker_producer_commits",
    }:
        return ["subject-mask bundle derivation summary fields are not exact"]
    errors: list[str] = []
    if (
        summary.get("schema_id") != SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_ID
        or summary.get("schema_version")
        != SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_VERSION
        or summary.get("policy") != SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_POLICY
    ):
        errors.append("subject-mask bundle derivation summary header differs")
    prediction = summary.get("prediction_set")
    refined = summary.get("refined")
    commits = summary.get("worker_producer_commits")
    raw_member = members.get("raw") if isinstance(members, Mapping) else None
    refined_member = members.get("refined") if isinstance(members, Mapping) else None
    if (
        not isinstance(prediction, Mapping)
        or not isinstance(raw_member, Mapping)
        or dict(prediction)
        != {
            "raw_run_id": raw_member.get("run_id"),
            "raw_manifest_payload_digest": raw_member.get("manifest_payload_digest"),
            "raw_logical_content_digest": raw_member.get("logical_content_digest"),
        }
    ):
        errors.append(
            "subject-mask bundle derivation summary differs from its raw member"
        )
    refined_fields = {
        "refined_run_id",
        "refined_manifest_payload_digest",
        "refined_logical_content_digest",
        "source_validation_receipt_payload_digest",
        "producer_identity_digest",
        "producer_evidence_digest_without_run_path",
        "common_scientific_authority_digest",
        "finalization_method",
        "eye_assignment",
    }
    if not isinstance(refined, Mapping) or set(refined) != refined_fields:
        errors.append("subject-mask bundle derivation summary refined fields differ")
    else:
        if not isinstance(refined_member, Mapping) or (
            refined.get("refined_run_id") != refined_member.get("run_id")
            or refined.get("refined_manifest_payload_digest")
            != refined_member.get("manifest_payload_digest")
            or refined.get("refined_logical_content_digest")
            != refined_member.get("logical_content_digest")
        ):
            errors.append(
                "subject-mask bundle derivation summary differs from its refined "
                "member"
            )
        if not all(
            _is_sha256_text(refined.get(name))
            for name in (
                "source_validation_receipt_payload_digest",
                "producer_identity_digest",
                "producer_evidence_digest_without_run_path",
                "common_scientific_authority_digest",
            )
        ):
            errors.append("subject-mask bundle derivation summary digests are invalid")
        method = refined.get("finalization_method")
        eyes = refined.get("eye_assignment")
        if method is not None and not isinstance(method, str):
            errors.append("subject-mask bundle derivation method is not text")
        if not isinstance(eyes, Mapping) or set(eyes) != set(EYE_COMPONENTS):
            errors.append("subject-mask bundle derivation eye assignment is invalid")
        else:
            for value in eyes.values():
                if (
                    not isinstance(value, Mapping)
                    or set(value)
                    != {"assignment_method", "assignment_parameters_digest"}
                    or not (
                        value.get("assignment_method") is None
                        or isinstance(value.get("assignment_method"), str)
                    )
                    or not (
                        value.get("assignment_parameters_digest") is None
                        or _is_sha256_text(value.get("assignment_parameters_digest"))
                    )
                ):
                    errors.append(
                        "subject-mask bundle derivation eye assignment is invalid"
                    )
                    break
    if (
        not isinstance(commits, Mapping)
        or set(commits) != {"quality", "presentation_cache"}
        or not all(
            value is None or (isinstance(value, str) and value.strip())
            for value in commits.values()
        )
    ):
        errors.append("subject-mask bundle derivation producer commits are invalid")
    return errors


def _require_derivation_summary_matches_manifests(
    summary: Mapping[str, Any],
    manifests: Mapping[str, Mapping[str, Any]],
) -> None:
    """Receipt-bound admission: compare every manifest-copied summary field."""

    expected = _derivation_summary_manifest_fields(manifests)
    refined = dict(summary["refined"])
    observed = {
        "prediction_set": dict(summary["prediction_set"]),
        "refined": {name: refined[name] for name in expected["refined"]},  # type: ignore[union-attr]
        "worker_producer_commits": dict(summary["worker_producer_commits"]),
    }
    if observed != expected:
        raise RuntimeError(
            "Subject-mask bundle derivation summary differs from its member "
            "manifests."
        )


def _derivation_identity(summary_refined: Mapping[str, Any]) -> dict[str, object]:
    """The derivation-identity projection of a summary's refined fields."""

    return {
        name: copy.deepcopy(summary_refined[name])
        for name in SUBJECT_MASK_BUNDLE_DERIVATION_IDENTITY_FIELDS
    }


def _persisted_refined_derivation_identity(
    archive: Path,
    root: Any,
    reference: Mapping[str, Any],
) -> dict[str, object] | None:
    """Derivation identity of an existing bundle's refined member, or None.

    Read the way the deep validator reads it: the persisted refined manifest
    (which must still carry the digest the bundle binds) and its verified
    sidecar.  Any bundle version is read this way, so a bundle written before
    v6 (which carries no derivation summary) is compared on the same fields.
    ``None`` means the derivation cannot be read, which is never treated as
    the same derivation.
    """

    try:
        manifest = root[str(reference["run_path"])].attrs.get(
            SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE
        )
        if not isinstance(manifest, Mapping) or manifest.get("payload_digest") != (
            reference.get("manifest_payload_digest")
        ):
            return None
        fields = _derivation_summary_manifest_fields(
            {"raw": {}, "refined": manifest, "quality": {}, "presentation_cache": {}},
            refined_only=True,
        )
        refined = dict(fields["refined"])  # type: ignore[arg-type]
        refined.update(_derivation_summary_sidecar_fields(archive, manifest))
        return _derivation_identity(refined)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        return None


def _reference_verification_errors(
    value: object,
    *,
    acquisition: object,
) -> list[str]:
    """Grammar of the v6 record of what publication proved before import."""

    if not isinstance(value, Mapping) or set(value) != {
        "policy",
        "duplicate_rule",
        "members",
    }:
        return ["subject-mask bundle reference verification fields are not exact"]
    errors: list[str] = []
    if (
        value.get("policy") != SUBJECT_MASK_BUNDLE_REFERENCE_VERIFICATION_POLICY
        or value.get("duplicate_rule") != SUBJECT_MASK_BUNDLE_DUPLICATE_RULE
    ):
        errors.append("subject-mask bundle reference verification header differs")
    referenced_roles = (
        {
            role
            for role, kind in acquisition.items()
            if kind == SUBJECT_MASK_BUNDLE_MEMBER_REFERENCED
        }
        if isinstance(acquisition, Mapping)
        else set()
    )
    members = value.get("members")
    if not isinstance(members, Mapping) or set(members) != referenced_roles:
        errors.append(
            "subject-mask bundle reference verification members differ from its "
            "referenced members"
        )
        return errors
    for role, record in members.items():
        if (
            not isinstance(record, Mapping)
            or set(record)
            != {
                "physical_inventory",
                "receipt_file_count",
                "receipt_inventory_sha256",
                "content",
            }
            or record.get("physical_inventory")
            != SUBJECT_MASK_BUNDLE_REFERENCED_INVENTORY_LEVEL
            or type(record.get("receipt_file_count")) is not int
            or record.get("receipt_file_count") <= 0
            or not _is_sha256_text(record.get("receipt_inventory_sha256"))
            or record.get("content")
            not in SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS
        ):
            errors.append(
                f"subject-mask bundle reference verification is invalid for {role}"
            )
    return errors


def _member_acquisition_errors(
    acquisition: object,
    *,
    member_roles: Sequence[str] | set[str],
) -> list[str]:
    if not isinstance(acquisition, Mapping) or set(acquisition) != set(member_roles):
        return ["subject-mask bundle member_acquisition roles are not exact"]
    errors: list[str] = []
    for role, value in acquisition.items():
        if value not in {
            SUBJECT_MASK_BUNDLE_MEMBER_IMPORTED,
            SUBJECT_MASK_BUNDLE_MEMBER_REFERENCED,
        }:
            errors.append(f"subject-mask bundle member_acquisition is invalid for {role}")
        elif (
            value == SUBJECT_MASK_BUNDLE_MEMBER_REFERENCED
            and role not in SUBJECT_MASK_BUNDLE_REFERENCEABLE_ROLES
        ):
            errors.append(f"subject-mask bundle role {role} cannot be referenced")
    if not errors and SUBJECT_MASK_BUNDLE_MEMBER_REFERENCED not in set(
        acquisition.values()
    ):
        errors.append("subject-mask bundle v6 references no member")
    return errors


def _imported_roles(acquisition: Mapping[str, str]) -> set[str]:
    return {
        role
        for role, value in acquisition.items()
        if value == SUBJECT_MASK_BUNDLE_MEMBER_IMPORTED
    }


def build_subject_mask_bundle_manifest(
    *,
    bundle_id: str,
    recording_identity: str,
    members: Mapping[str, Mapping[str, Any]],
    cross_binding: Mapping[str, Any],
    import_receipt_digests: Mapping[str, str],
    metadata_digest: str,
    schema_version: int | None = None,
    member_acquisition: Mapping[str, str] | None = None,
    derivation_summary: Mapping[str, Any] | None = None,
    reference_verification: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    resolved_id = _require_run_id(bundle_id, name="bundle_id")
    identity = str(recording_identity).strip()
    if not identity:
        raise ValueError("recording_identity cannot be empty.")
    member_roles = set(members)
    if member_roles == set(_MEMBER_SPECS):
        resolved_version = 2 if schema_version is None else int(schema_version)
    elif member_roles == set(_V3_MEMBER_SPECS):
        resolved_version = 3 if schema_version is None else int(schema_version)
    else:
        raise ValueError("Subject-mask bundle member roles are not exact.")
    member_specs = _member_specs_for_version(resolved_version)
    shared_member_bundle = (
        resolved_version == SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
    )
    if shared_member_bundle:
        if (
            member_acquisition is None
            or derivation_summary is None
            or reference_verification is None
        ):
            raise ValueError(
                "Subject-mask bundle v6 requires member_acquisition, a "
                "derivation_summary and a reference_verification."
            )
        acquisition_errors = _member_acquisition_errors(
            member_acquisition, member_roles=set(member_specs)
        ) or _reference_verification_errors(
            reference_verification, acquisition=member_acquisition
        )
        if acquisition_errors:
            raise ValueError("; ".join(acquisition_errors))
        expected_receipt_roles = _imported_roles(member_acquisition)
    else:
        if (
            member_acquisition is not None
            or derivation_summary is not None
            or reference_verification is not None
        ):
            raise ValueError(
                "Only subject-mask bundle v6 carries member_acquisition, a "
                "derivation_summary and a reference_verification."
            )
        expected_receipt_roles = set(member_specs)
    if set(import_receipt_digests) != expected_receipt_roles:
        raise ValueError("Subject-mask bundle import receipt roles are not exact.")
    payload: dict[str, object] = {
        "bundle_id": resolved_id,
        "recording_identity": identity,
        "publication": {
            "completion_contract": RUN_COMPLETION_CONTRACT,
            "completion_status": RUN_STATUS_COMPLETE,
            "stage_selector_eligible": False,
            "bundle_selector_eligible": False,
            "metadata_state": "direct_and_consolidated_validated",
            "metadata_digest_scope": SUBJECT_MASK_BUNDLE_METADATA_DIGEST_SCOPE,
            "metadata_digest": str(metadata_digest),
            "activation_policy": SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
            "activation_state": "deferred",
        },
        "members": {role: dict(members[role]) for role in sorted(members)},
        "cross_binding": dict(cross_binding),
        "import_receipt_digests": {
            role: str(import_receipt_digests[role])
            for role in sorted(import_receipt_digests)
        },
    }
    if shared_member_bundle:
        payload["member_acquisition"] = {
            role: str(member_acquisition[role])  # type: ignore[index]
            for role in sorted(member_specs)
        }
        payload["derivation_summary"] = copy.deepcopy(dict(derivation_summary))  # type: ignore[arg-type]
        payload["reference_verification"] = copy.deepcopy(
            dict(reference_verification)  # type: ignore[arg-type]
        )
    envelope = {
        "schema_id": SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_ID,
        "schema_version": resolved_version,
        "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
        "payload_digest": canonical_json_sha256(payload),
        "payload": payload,
    }
    canonical_json_bytes(envelope)
    return envelope


def validate_subject_mask_bundle_manifest(
    manifest: Mapping[str, Any],
) -> tuple[str, ...]:
    errors: list[str] = []
    if set(manifest) != {
        "schema_id",
        "schema_version",
        "digest_algorithm",
        "payload_digest",
        "payload",
    }:
        errors.append("subject-mask bundle manifest fields are not exact")
    payload = manifest.get("payload")
    raw_version = manifest.get("schema_version")
    if (
        manifest.get("schema_id") != SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_ID
        or manifest.get("schema_version") not in _ALL_SUPPORTED_BUNDLE_VERSIONS
        or manifest.get("digest_algorithm") != CANONICAL_JSON_DIGEST_ALGORITHM
        or not isinstance(payload, Mapping)
    ):
        errors.append("subject-mask bundle manifest envelope mismatch")
        return tuple(errors)
    try:
        if manifest.get("payload_digest") != canonical_json_sha256(payload):
            errors.append("subject-mask bundle payload digest mismatch")
    except (TypeError, ValueError) as exc:
        errors.append(f"subject-mask bundle is not strict JSON: {exc}")
    shared_member_bundle = (
        raw_version == SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
    )
    shared_member_fields = {
        "member_acquisition",
        "derivation_summary",
        "reference_verification",
    }
    expected_payload_fields = {
        "bundle_id",
        "recording_identity",
        "publication",
        "members",
        "cross_binding",
        "import_receipt_digests",
    }
    if shared_member_bundle:
        expected_payload_fields |= shared_member_fields
        for name in sorted(shared_member_fields - set(payload)):
            errors.append(f"subject-mask bundle v6 lacks {name}")
    else:
        for name in sorted(shared_member_fields & set(payload)):
            errors.append(f"subject-mask bundle version before v6 cannot carry {name}")
    if set(payload) != expected_payload_fields:
        errors.append("subject-mask bundle payload fields are not exact")
    try:
        _require_run_id(str(payload.get("bundle_id") or ""), name="bundle_id")
    except ValueError as exc:
        errors.append(str(exc))
    if not str(payload.get("recording_identity") or "").strip():
        errors.append("subject-mask bundle recording identity is absent")
    try:
        member_specs = _member_specs_for_version(int(raw_version))
    except (TypeError, ValueError):
        member_specs = _MEMBER_SPECS
    publication = payload.get("publication")
    expected_publication = {
        "completion_contract": RUN_COMPLETION_CONTRACT,
        "completion_status": RUN_STATUS_COMPLETE,
        "stage_selector_eligible": False,
        "bundle_selector_eligible": False,
        "metadata_state": "direct_and_consolidated_validated",
        "metadata_digest_scope": SUBJECT_MASK_BUNDLE_METADATA_DIGEST_SCOPE,
        "metadata_digest": (
            publication.get("metadata_digest")
            if isinstance(publication, Mapping)
            else None
        ),
        "activation_policy": SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
        "activation_state": "deferred",
    }
    if (
        not isinstance(publication, Mapping)
        or dict(publication) != expected_publication
    ):
        errors.append("subject-mask bundle publication declaration differs")
    members = payload.get("members")
    if not isinstance(members, Mapping) or set(members) != set(member_specs):
        errors.append("subject-mask bundle members are not exact")
    else:
        for role, (family, _kind) in member_specs.items():
            member = members.get(role)
            if (
                not isinstance(member, Mapping)
                or member.get("role") != role
                or member.get("family") != family
                or member.get("run_path") != f"{family}/{member.get('run_id')}"
            ):
                errors.append(f"subject-mask bundle member differs for {role}")
    expected_receipt_roles = set(member_specs)
    if shared_member_bundle and "member_acquisition" in payload:
        acquisition = payload.get("member_acquisition")
        acquisition_errors = _member_acquisition_errors(
            acquisition, member_roles=set(member_specs)
        )
        errors.extend(acquisition_errors)
        if not acquisition_errors:
            expected_receipt_roles = _imported_roles(acquisition)  # type: ignore[arg-type]
    if shared_member_bundle and "derivation_summary" in payload:
        errors.extend(
            _derivation_summary_errors(
                payload.get("derivation_summary"),
                members if isinstance(members, Mapping) else {},
            )
        )
    if shared_member_bundle and "reference_verification" in payload:
        errors.extend(
            _reference_verification_errors(
                payload.get("reference_verification"),
                acquisition=payload.get("member_acquisition"),
            )
        )
    receipts = payload.get("import_receipt_digests")
    if not isinstance(receipts, Mapping) or set(receipts) != expected_receipt_roles:
        errors.append("subject-mask bundle import receipt digests are not exact")
    # Bundle v5 always binds the quality member's raw source; bundle v6 binds
    # it exactly when its quality member is raw-bound; versions 1-4 never.
    cross_binding = payload.get("cross_binding")
    carries_raw_source = (
        isinstance(cross_binding, Mapping) and "quality_raw_source" in cross_binding
    )
    if raw_version == SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION:
        if not carries_raw_source or not isinstance(
            cross_binding.get("quality_raw_source"), Mapping
        ):
            errors.append(
                "subject-mask bundle v5 cross_binding lacks quality_raw_source"
            )
    elif shared_member_bundle:
        quality_member = members.get("quality") if isinstance(members, Mapping) else None
        quality_raw_bound = isinstance(quality_member, Mapping) and (
            quality_member.get("manifest_schema_version")
            == SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION
        )
        if quality_raw_bound and not (
            carries_raw_source
            and isinstance(cross_binding.get("quality_raw_source"), Mapping)
        ):
            errors.append(
                "subject-mask bundle v6 with a raw-bound quality member lacks "
                "quality_raw_source"
            )
        if carries_raw_source and not quality_raw_bound:
            errors.append(
                "subject-mask bundle v6 carries quality_raw_source without a "
                "raw-bound quality member"
            )
        if not (
            isinstance(cross_binding, Mapping)
            and isinstance(cross_binding.get("coordinate_contract"), Mapping)
        ):
            errors.append("subject-mask bundle v6 lacks its coordinate cross-binding")
    elif carries_raw_source:
        errors.append(
            "subject-mask bundle version before v5 cannot carry quality_raw_source"
        )
    return tuple(errors)


def _require_unselected(root: Any, *, family: str, run_id: str) -> None:
    parent = root[family]
    selected = [
        name for name in _FAMILY_SELECTOR_ATTRS if parent.attrs.get(name) == run_id
    ]
    if selected:
        raise RuntimeError(
            f"Selector-ineligible subject-mask run {run_id!r} is selected by {selected!r}."
        )
    if parent[run_id].attrs.get("stage_selector_eligible") is not False:
        raise RuntimeError(f"Subject-mask run {run_id!r} became selector-eligible.")


def _require_family_parent(root: Any, family: str) -> Any:
    """Return a subject-mask family parent, stamping one this call creates.

    A post-cutover store refuses any runs-parent without a completion epoch.
    The first publication into a store that never held mask runs creates the
    family parents, so they are stamped here; members are imported already
    marked complete, which is what the strict epoch requires. An existing
    parent is returned unchanged.
    """

    return require_runs_parent(
        root, family, completion_epoch=COMPLETION_EPOCH_STRICT
    )


def _atomic_import_member(
    *,
    archive: Path,
    local_run_path: Path,
    family: str,
    run_id: str,
    role: str,
    kind: str,
    copy_backend: str,
) -> dict[str, Any]:
    target = archive / family / run_id
    if target.exists():
        raise FileExistsError(f"Immutable subject-mask member exists: {target}")

    def validate(path: Path) -> Mapping[str, Any]:
        if role == "quality":
            return _validate_local_quality_tree(path, run_id=run_id)
        if role == "presentation_cache":
            return _validate_local_cache_tree(path, run_id=run_id)
        return _validate_local_core_tree(
            path,
            family=family,
            run_id=run_id,
            kind=kind,
        )

    def prepare(root: Any) -> Sequence[Any]:
        return (_require_family_parent(root, family),)

    def complete(_root: Any, _parent: Any, run: Any) -> None:
        if (
            run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE
            or run.attrs.get("stage_selector_eligible") is not False
        ):
            raise RuntimeError(
                "Imported subject-mask member is not complete/ineligible."
            )

    return atomic_publish_run_group(
        AtomicRunPublishSpec(
            source_zarr=archive,
            local_run_path=local_run_path,
            target_run_path=target,
            run_name=run_id,
            lock_suffix="subject_mask_bundle_publication",
            publish_schema_id=SUBJECT_MASK_BUNDLE_PUBLICATION_SCHEMA_ID,
            policy=SUBJECT_MASK_BUNDLE_PUBLICATION_POLICY,
            rollback_policy=SUBJECT_MASK_BUNDLE_ROLLBACK_POLICY,
            content_checksum=True,
        ),
        copy_backend=copy_backend,
        validate_run=validate,
        prepare_parents=prepare,
        complete_run=complete,
        verify_pointers=lambda root: _require_unselected(
            root, family=family, run_id=run_id
        ),
        payload_metadata={
            "bundle_member_role": role,
            "selector_activation": "deferred_bundle_only",
        },
    )


def _preflight_immutable_targets(
    root: Any,
    *,
    ids: Mapping[str, str],
    bundle_id: str,
    member_specs: Mapping[str, tuple[str, str]] = _MEMBER_SPECS,
) -> None:
    existing: list[str] = []
    for role, (family, _kind) in member_specs.items():
        if family in root and ids[role] in root[family]:
            existing.append(f"{family}/{ids[role]}")
    if (
        SUBJECT_MASK_BUNDLE_FAMILY in root
        and bundle_id in root[SUBJECT_MASK_BUNDLE_FAMILY]
    ):
        existing.append(f"{SUBJECT_MASK_BUNDLE_FAMILY}/{bundle_id}")
    if existing:
        raise FileExistsError(
            "Immutable subject-mask publication targets already exist: "
            + ", ".join(sorted(existing))
        )


def _referenced_member_state_errors(
    root: Any,
    *,
    role: str,
    family: str,
    run_id: str,
) -> tuple[Any | None, list[str]]:
    """Existence, completion, and selector state of one referenced member."""

    label = f"Referenced {role} member {family}/{run_id}"
    if family not in root or run_id not in root[family]:
        return None, [f"{label} does not exist in this archive."]
    run = root[f"{family}/{run_id}"]
    errors: list[str] = []
    if run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        errors.append(f"{label} is not complete.")
    if run.attrs.get("stage_selector_eligible") is not False:
        errors.append(f"{label} is selector-eligible at stage level.")
    selected = [
        name
        for name in _FAMILY_SELECTOR_ATTRS
        if root[family].attrs.get(name) == run_id
    ]
    if selected:
        errors.append(f"{label} is selected by family selectors {selected!r}.")
    return run, errors


def _complete_bundles_binding_member(
    root: Any,
    *,
    role: str,
    reference: Mapping[str, Any],
    recording_identity: str,
) -> list[tuple[str, Mapping[str, Any]]]:
    """Complete, grammar-valid bundles of this recording that bind the member."""

    if SUBJECT_MASK_BUNDLE_FAMILY not in root:
        return []
    family = root[SUBJECT_MASK_BUNDLE_FAMILY]
    found: list[tuple[str, Mapping[str, Any]]] = []
    for bundle_id in sorted(family.group_keys()):
        bundle = family[bundle_id]
        manifest = bundle.attrs.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE)
        if (
            bundle.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE
            or not isinstance(manifest, Mapping)
            or validate_subject_mask_bundle_manifest(manifest)
        ):
            continue
        payload = manifest["payload"]
        if (
            payload.get("bundle_id") != bundle_id
            or payload.get("recording_identity") != recording_identity
        ):
            continue
        if dict(payload["members"].get(role) or {}) == dict(reference):
            found.append((bundle_id, manifest))
    return found


def _verify_referenced_member_physical_inventory(
    archive: Path,
    run: Any,
    *,
    family: str,
    run_id: str,
    label: str,
) -> dict[str, object]:
    """Compare a referenced member's files with its own import receipt.

    The atomic importer records, in the member's ``cluster_output_staging``
    attribute, the physical inventory of the tree it copied: file count,
    total bytes, an inventory digest over every (relative path, size) and,
    when it hashed content, one whole-tree content digest.  The importer then
    stamped the run-root ``zarr.json`` (owner, receipt), so that one file's
    size and bytes no longer match.  Its size is reconstructed as the recorded
    total minus every other current file, and the inventory digest is then
    recomputed: equality proves the file count and every other file's name and
    size.  The whole-tree content digest also covers the stamped ``zarr.json``
    bytes, which no longer exist, so it cannot be recomputed and is not used.
    """

    staging = run.attrs.get("cluster_output_staging")
    physical = (
        staging.get("physical_copy") if isinstance(staging, Mapping) else None
    )
    if not isinstance(physical, Mapping):
        raise RuntimeError(f"{label} lacks its import receipt physical inventory.")
    file_count = physical.get("file_count")
    total_bytes = physical.get("physical_bytes")
    recorded = physical.get("inventory_sha256")
    if (
        type(file_count) is not int
        or type(total_bytes) is not int
        or not _is_sha256_text(recorded)
    ):
        raise RuntimeError(f"{label} import receipt physical inventory is malformed.")
    current = tree_inventory(archive / family / run_id, hash_content=False)
    others = [item for item in current.files if item.relative_path != "zarr.json"]
    root_size = total_bytes - sum(item.size_bytes for item in others)
    if (
        len(current.files) != file_count
        or len(others) != file_count - 1
        or root_size <= 0
        or physical_inventory_digest(
            sorted(
                (*others, TreeFile(relative_path="zarr.json", size_bytes=root_size)),
                key=lambda item: item.relative_path,
            )
        )
        != recorded
    ):
        raise RuntimeError(
            f"{label} files differ from the physical inventory its import "
            "receipt recorded."
        )
    return {
        "physical_inventory": SUBJECT_MASK_BUNDLE_REFERENCED_INVENTORY_LEVEL,
        "receipt_file_count": file_count,
        "receipt_inventory_sha256": recorded,
    }


def _require_referenceable_member(
    archive: Path,
    root: Any,
    *,
    role: str,
    run_id: str,
    expected_manifest_payload_digest: str,
    recording_identity: str,
    archive_root_metadata: Mapping[str, Any],
    content_verification: str,
) -> tuple[
    Mapping[str, Any],
    list[tuple[str, Mapping[str, Any]]],
    dict[str, object],
]:
    """Prove one already-published member may be bound by reference.

    Nothing in the member is written.  Returns its persisted manifest, the
    complete bundles of this recording that already bind it, and the record
    of the physical and content verification performed.
    """

    family, kind = _V3_MEMBER_SPECS[role]
    label = f"Referenced {role} member {family}/{run_id}"
    run, errors = _referenced_member_state_errors(
        root, role=role, family=family, run_id=run_id
    )
    if errors:
        raise RuntimeError(" ".join(errors))
    manifest = run.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise RuntimeError(f"{label} lacks its run_manifest.")
    if manifest.get("schema_version") not in _COORDINATE_CORE_MANIFEST_VERSIONS:
        raise RuntimeError(
            f"{label} is not a coordinate-v4/v5 core; legacy cores carry no "
            "raw-core binding and cannot be shared."
        )
    payload = manifest.get("payload")
    if (
        not isinstance(payload, Mapping)
        or payload.get("run_id") != run_id
        or payload.get("stage_family") != family
        or payload.get("kind") != kind
    ):
        raise RuntimeError(f"{label} manifest names another run or kind.")
    if manifest.get("payload_digest") != expected_manifest_payload_digest:
        raise RuntimeError(
            f"{label} manifest payload digest differs from the digest the caller "
            "supplied."
        )
    persisted_errors = validate_persisted_subject_mask_core_publication(
        archive,
        family=family,
        run_id=run_id,
        archive_root_metadata=archive_root_metadata,
    )
    if persisted_errors:
        raise RuntimeError(
            f"{label} failed persisted-core validation: {list(persisted_errors)}"
        )
    reference = _member_reference(
        role=role, family=family, run_id=run_id, manifest=manifest
    )
    containing = _complete_bundles_binding_member(
        root,
        role=role,
        reference=reference,
        recording_identity=recording_identity,
    )
    if not containing:
        raise RuntimeError(
            f"{label} belongs to no complete subject-mask bundle of this recording."
        )
    verification = _verify_referenced_member_physical_inventory(
        archive, run, family=family, run_id=run_id, label=label
    )
    if content_verification == SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED:
        content_errors = persisted_subject_mask_core_logical_content_errors(
            archive, family=family, run_id=run_id, manifest=manifest
        )
        if content_errors:
            raise RuntimeError(
                f"{label} failed decoded logical-content verification: "
                f"{list(content_errors)}"
            )
    verification["content"] = content_verification
    return manifest, containing, verification


def preflight_referenced_subject_mask_member(
    analysis_zarr: Path,
    *,
    run_id: str,
    role: str = "raw",
    expected_manifest_payload_digest: str | None = None,
    new_member_run_ids: Mapping[str, str] | None = None,
    bundle_id: str | None = None,
) -> dict[str, object]:
    """Metadata-level checks a referenced member must pass, for an early gate.

    A caller that will publish a bundle referencing ``run_id`` runs this
    before any local work so that a doomed job fails in seconds.  It applies
    every pre-import check ``publish_subject_mask_bundle_candidate`` applies
    to a referenced member except the decoded content scan (which needs every
    array read, and which publication repeats): existence, completion,
    selector state, coordinate-core version, kind and run id, the expected
    manifest payload digest (the member's own digest when none is given),
    persisted-core validation (exact metadata and bounded samples), that a
    complete bundle of the archive's recording already binds it, and that its
    files match the physical inventory its own import receipt recorded.  Its
    source-validation sidecar is then read and verified against the manifest
    binding.  ``new_member_run_ids`` (role to run id) and ``bundle_id`` name
    the immutable targets the publication will create; any that already
    exists is refused here as publication would refuse it after local work.

    Nothing is written.  Publication repeats every check; this is not a
    substitute for it.
    """

    if role not in SUBJECT_MASK_BUNDLE_REFERENCEABLE_ROLES:
        raise ValueError(f"Only the raw member may be referenced, not {role!r}.")
    archive = Path(analysis_zarr).expanduser().resolve()
    if not archive.is_dir():
        raise FileNotFoundError(f"Analysis Zarr not found: {archive}")
    resolved_run = _require_run_id(run_id, name="run_id")
    root = open_zarr_root(archive, mode="r")
    identity = str(root.attrs.get("recording_id") or "").strip()
    if not identity:
        raise ValueError("Analysis Zarr root lacks its recording_id.")
    family = _V3_MEMBER_SPECS[role][0]
    digest = expected_manifest_payload_digest
    if digest is None:
        existing = (
            root[f"{family}/{resolved_run}"].attrs.get(
                SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE
            )
            if family in root and resolved_run in root[family]
            else None
        )
        digest = (
            str(existing.get("payload_digest") or "")
            if isinstance(existing, Mapping)
            else ""
        )
    elif not _is_sha256_text(digest):
        raise ValueError(
            f"Referenced {role} member needs its exact manifest payload digest."
        )
    manifest, containing, verification = _require_referenceable_member(
        archive,
        root,
        role=role,
        run_id=resolved_run,
        expected_manifest_payload_digest=str(digest),
        recording_identity=identity,
        archive_root_metadata=_strict_json(archive / "zarr.json"),
        content_verification=SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED,
    )
    del verification["content"]
    try:
        receipt = read_persisted_subject_mask_core_source_receipt(archive, manifest)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise RuntimeError(
            f"Referenced {role} member {family}/{resolved_run} source-validation "
            f"sidecar failed verification: {type(exc).__name__}: {exc}"
        ) from exc
    if new_member_run_ids is not None or bundle_id is not None:
        targets = {
            str(name): _require_run_id(value, name=f"{name}_run_id")
            for name, value in (new_member_run_ids or {}).items()
        }
        unknown = sorted(set(targets) - set(_V3_MEMBER_SPECS))
        if unknown or role in targets:
            raise ValueError(f"Unsupported new member roles: {unknown or [role]}.")
        _preflight_immutable_targets(
            root,
            ids=targets,
            bundle_id=_require_run_id(str(bundle_id or ""), name="bundle_id"),
            member_specs={name: _V3_MEMBER_SPECS[name] for name in targets},
        )
    return {
        "recording_identity": identity,
        "role": role,
        "family": family,
        "run_id": resolved_run,
        "run_path": f"{family}/{resolved_run}",
        "manifest": manifest,
        "manifest_payload_digest": str(manifest["payload_digest"]),
        "logical_content_digest": str(
            manifest["payload"]["logical_content"]["digest"]
        ),
        "owner_bundle_ids": [bundle for bundle, _manifest in containing],
        "physical_verification": verification,
        "source_validation_receipt": receipt,
    }


def read_subject_mask_refined_derivation_from_sidecar(
    analysis_zarr: Path,
    refined_manifest: Mapping[str, Any],
) -> dict[str, object]:
    """The derivation fields of one refined member, read from its sidecar.

    The same fields a v6 bundle's derivation summary records for its refined
    member (finalization method, per-eye assignment method and parameters
    digest, common scientific authority digest, producer evidence digest
    without its run path), read the way publication reads them: from the
    refined member's source-validation sidecar, verified against the manifest
    binding and its producer identity.  For bundles written before v6, which
    carry no summary.  A JSON sidecar read; no array is read.
    """

    return _derivation_summary_sidecar_fields(
        Path(analysis_zarr).expanduser().resolve(), refined_manifest
    )


def _require_not_duplicate_bundle(
    archive: Path,
    root: Any,
    containing: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    refined_logical_content_digest: str,
    derivation_identity: Mapping[str, Any],
) -> None:
    """Refuse a bundle that repeats an existing refinement of the shared raw.

    Rule ``SUBJECT_MASK_BUNDLE_DUPLICATE_RULE``.  Every bundle in
    ``containing`` binds the same referenced raw member.  A new bundle is a
    duplicate of one of them only when its refined member also has the same
    logical content and the same derivation identity (finalization method,
    per-eye assignment method and parameters, common scientific authority and
    producer evidence without its run path), so it would store another copy of
    an existing refinement.  Identical masks derived differently are a new derivation and
    are not refused.  An existing refined member whose derivation cannot be
    read is not provably the same, so it never makes a duplicate.
    """

    for bundle_id, manifest in containing:
        refined = manifest["payload"]["members"]["refined"]
        if refined.get("logical_content_digest") != refined_logical_content_digest:
            continue
        existing = _persisted_refined_derivation_identity(archive, root, refined)
        if existing is not None and existing == dict(derivation_identity):
            raise RuntimeError(
                f"Subject-mask bundle would duplicate existing bundle {bundle_id!r} "
                f"(rule {SUBJECT_MASK_BUNDLE_DUPLICATE_RULE}): same referenced raw "
                "member, same refined logical content and same refined derivation "
                "(finalization method, per-eye assignment, common scientific "
                "authority and producer evidence).  A bundle that differs only in "
                "its quality or presentation-cache member is a duplicate until a "
                "refined member can be referenced."
            )


def _persisted_manifests(
    root: Any,
    *,
    raw_run_id: str,
    refined_run_id: str,
    quality_run_id: str,
    cache_run_id: str | None = None,
) -> dict[str, Mapping[str, Any]]:
    locations = {
        "raw": (
            "subject_mask_runs",
            raw_run_id,
            SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
        ),
        "refined": (
            "refined_subject_masks_runs",
            refined_run_id,
            SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
        ),
        "quality": (
            "subject_mask_quality_runs",
            quality_run_id,
            SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE,
        ),
    }
    if cache_run_id is not None:
        locations["presentation_cache"] = (
            SUBJECT_MASK_CACHE_FAMILY,
            cache_run_id,
            SUBJECT_MASK_CACHE_RUN_MANIFEST_ATTRIBUTE,
        )
    result: dict[str, Mapping[str, Any]] = {}
    for role, (family, run_id, attribute) in locations.items():
        manifest = root[f"{family}/{run_id}"].attrs.get(attribute)
        if not isinstance(manifest, Mapping):
            raise RuntimeError(f"Published {role} member lacks its run_manifest.")
        result[role] = manifest
    return result


def _persisted_core_producer_evidence(
    archive: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    receipt = read_persisted_subject_mask_core_source_receipt(archive, manifest)
    evidence = receipt["payload"].get("producer_evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Coordinate core producer evidence is absent.")
    return evidence


SubjectMaskQualityMemberValidator = Callable[
    [
        Mapping[str, Any],
        Mapping[str, Mapping[str, Any]],
        Mapping[str, Mapping[str, Any]],
        Mapping[str, Any],
        Mapping[str, Any],
        Mapping[str, Any] | None,
    ],
    tuple[str, ...],
]


def _validate_persisted_members_with_quality_validator(
    archive: Path,
    *,
    raw_run_id: str,
    refined_run_id: str,
    quality_run_id: str,
    refined_manifest: Mapping[str, Any],
    quality_validator: SubjectMaskQualityMemberValidator,
    cache_run_id: str | None = None,
    archive_root_metadata: Mapping[str, Any] | None = None,
    member_manifest_payload_digests: Mapping[str, str] | None = None,
) -> None:
    if member_manifest_payload_digests is None:
        raw_errors = validate_persisted_subject_mask_core_publication(
            archive,
            family="subject_mask_runs",
            run_id=raw_run_id,
            archive_root_metadata=archive_root_metadata,
        )
        refined_errors = validate_persisted_subject_mask_core_publication(
            archive,
            family="refined_subject_masks_runs",
            run_id=refined_run_id,
            archive_root_metadata=archive_root_metadata,
        )
    else:
        raw_errors = validate_receipt_bound_persisted_subject_mask_core_publication(
            archive,
            family="subject_mask_runs",
            run_id=raw_run_id,
            expected_manifest_payload_digest=member_manifest_payload_digests["raw"],
            archive_root_metadata=archive_root_metadata,
        )
        refined_errors = (
            validate_receipt_bound_persisted_subject_mask_core_publication(
                archive,
                family="refined_subject_masks_runs",
                run_id=refined_run_id,
                expected_manifest_payload_digest=member_manifest_payload_digests[
                    "refined"
                ],
                archive_root_metadata=archive_root_metadata,
            )
        )
    quality_run = zarr.open_group(
        str(archive / "subject_mask_quality_runs" / quality_run_id),
        mode="r",
        use_consolidated=False,
    )
    quality_manifest = quality_run.attrs.get(
        SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE
    )
    quality_errors: tuple[str, ...]
    if not isinstance(quality_manifest, Mapping):
        quality_errors = ("quality run_manifest is absent",)
    else:
        payload = quality_manifest.get("payload")
        storage_plan = (
            payload.get("storage_plan") if isinstance(payload, Mapping) else None
        )
        plans = (
            storage_plan.get("arrays") if isinstance(storage_plan, Mapping) else None
        )
        if not isinstance(plans, list):
            quality_errors = ("quality storage plan is absent",)
        else:

            class _Plans:
                entries = tuple(
                    type(
                        "_Entry",
                        (),
                        {"rule": type("_Rule", (), {"path": item["path"]})()},
                    )()
                    for item in plans
                )

            direct, consolidated = subject_mask_quality_metadata_declaration_maps(
                archive,
                run_id=quality_run_id,
                plans=_Plans(),
                archive_root_metadata=archive_root_metadata,
            )
            arrays = {
                path: quality_run[path]
                for path in SUBJECT_MASK_QUALITY_SCHEMA_V1.binding_paths
            }
            # A raw-bound quality run is validated against the bundle's own
            # raw member manifest (metadata only); any other run gets None,
            # exactly as before.
            raw_source_manifest = None
            if _quality_is_raw_bound(quality_manifest):
                raw_source_manifest = zarr.open_group(
                    str(archive / "subject_mask_runs" / raw_run_id),
                    mode="r",
                    use_consolidated=False,
                ).attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
            quality_errors = quality_validator(
                quality_manifest,
                direct,
                consolidated,
                arrays,
                refined_manifest,
                raw_source_manifest,
            )
            if quality_run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
                quality_errors = (*quality_errors, "quality run is not complete")
            if quality_run.attrs.get("stage_selector_eligible") is not False:
                quality_errors = (
                    *quality_errors,
                    "quality run is not selector-ineligible",
                )
    cache_errors: tuple[str, ...] = ()
    if cache_run_id is not None:
        if member_manifest_payload_digests is None:
            cache_errors = validate_persisted_subject_mask_cache_publication(
                archive,
                run_id=cache_run_id,
                source_manifest=refined_manifest,
                archive_root_metadata=archive_root_metadata,
            )
        else:
            cache_errors = (
                validate_receipt_bound_persisted_subject_mask_cache_publication(
                    archive,
                    run_id=cache_run_id,
                    expected_manifest_payload_digest=(
                        member_manifest_payload_digests["presentation_cache"]
                    ),
                    source_manifest=refined_manifest,
                    archive_root_metadata=archive_root_metadata,
                )
            )
    if raw_errors or refined_errors or quality_errors or cache_errors:
        raise RuntimeError(
            "Persisted subject-mask bundle member validation failed: "
            f"raw={list(raw_errors)}, refined={list(refined_errors)}, "
            f"quality={list(quality_errors)}, cache={list(cache_errors)}"
        )


def _validate_producer_join(
    *,
    raw_root: Path,
    raw_manifest: Mapping[str, Any],
    refined_root: Path,
    refined_manifest: Mapping[str, Any],
) -> None:
    """Join raw and refined producer evidence read from their verified sidecars.

    Each sidecar resolves against its own root: the archive for a persisted
    member, the local snapshot root for a refined member not yet imported.
    """

    raw_evidence = _persisted_core_producer_evidence(raw_root, raw_manifest)
    refined_evidence = _persisted_core_producer_evidence(refined_root, refined_manifest)
    dimensions = refined_manifest["payload"]["logical_schema"]["dimensions"]
    validate_recording_subject_mask_refined_source_join(
        raw_producer_evidence=raw_evidence,
        refined_producer_evidence=refined_evidence,
        raw_source_run_path=raw_manifest["payload"]["source"]["run_path"],
        refined_source_run_path=refined_manifest["payload"]["source"]["run_path"],
        n_frames=dimensions["n_frames"],
        n_rois=dimensions["n_rois"],
    )


def _require_preimport_referenced_producer_join(
    archive: Path,
    *,
    label: str,
    raw_manifest: Mapping[str, Any],
    refined_snapshot_root: Path,
    refined_manifest: Mapping[str, Any],
) -> None:
    """Before import: the referenced raw's sidecar and the producer join.

    Reads the referenced raw member's source-validation sidecar from the
    archive and the refined member's from its local snapshot, so a missing,
    edited or unjoinable raw sidecar is refused before anything is imported.
    """

    try:
        _validate_producer_join(
            raw_root=archive,
            raw_manifest=raw_manifest,
            refined_root=refined_snapshot_root,
            refined_manifest=refined_manifest,
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise RuntimeError(
            f"{label} failed its source-receipt producer join before import: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _deep_validate_persisted_producer_join(
    archive: Path,
    *,
    raw_run_id: str,
    refined_manifest: Mapping[str, Any],
) -> None:
    """Replay the large worker-evidence join only for an explicit deep audit."""

    if refined_manifest.get("schema_version") not in _COORDINATE_CORE_MANIFEST_VERSIONS:
        return
    try:
        root = open_zarr_root(archive, mode="r")
        raw_manifest = root[f"subject_mask_runs/{raw_run_id}"].attrs.get(
            SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE
        )
        if not isinstance(raw_manifest, Mapping):
            raise ValueError("Raw coordinate core manifest is absent.")
        _validate_producer_join(
            raw_root=archive,
            raw_manifest=raw_manifest,
            refined_root=archive,
            refined_manifest=refined_manifest,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "Persisted subject-mask bundle producer join failed deep validation: "
            f"{exc}"
        ) from exc


def _validate_persisted_members(
    archive: Path,
    *,
    raw_run_id: str,
    refined_run_id: str,
    quality_run_id: str,
    refined_manifest: Mapping[str, Any],
    cache_run_id: str | None = None,
    archive_root_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Run the explicit decoded member audit used by publication/finalization."""

    def validate_quality(
        manifest: Mapping[str, Any],
        direct: Mapping[str, Mapping[str, Any]],
        consolidated: Mapping[str, Mapping[str, Any]],
        arrays: Mapping[str, Any],
        source_manifest: Mapping[str, Any],
        raw_source_manifest: Mapping[str, Any] | None,
    ) -> tuple[str, ...]:
        return validate_subject_mask_quality_publication(
            manifest,
            direct_metadata_declarations=direct,
            consolidated_metadata_declarations=consolidated,
            arrays=arrays,
            source_manifest=source_manifest,
            raw_source_manifest=raw_source_manifest,
        )

    _validate_persisted_members_with_quality_validator(
        archive,
        raw_run_id=raw_run_id,
        refined_run_id=refined_run_id,
        quality_run_id=quality_run_id,
        refined_manifest=refined_manifest,
        quality_validator=validate_quality,
        cache_run_id=cache_run_id,
        archive_root_metadata=archive_root_metadata,
    )
    _deep_validate_persisted_producer_join(
        archive,
        raw_run_id=raw_run_id,
        refined_manifest=refined_manifest,
    )


def _validate_receipt_bound_persisted_members(
    archive: Path,
    *,
    raw_run_id: str,
    refined_run_id: str,
    quality_run_id: str,
    refined_manifest: Mapping[str, Any],
    quality_manifest_payload_digest: str,
    member_manifest_payload_digests: Mapping[str, str],
    cache_run_id: str | None = None,
    archive_root_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Admit immutable members using the enclosing bundle's sealed receipts."""

    def validate_quality(
        manifest: Mapping[str, Any],
        direct: Mapping[str, Mapping[str, Any]],
        consolidated: Mapping[str, Mapping[str, Any]],
        arrays: Mapping[str, Any],
        source_manifest: Mapping[str, Any],
        raw_source_manifest: Mapping[str, Any] | None,
    ) -> tuple[str, ...]:
        return validate_receipt_bound_subject_mask_quality_publication(
            manifest,
            expected_manifest_payload_digest=quality_manifest_payload_digest,
            direct_metadata_declarations=direct,
            consolidated_metadata_declarations=consolidated,
            arrays=arrays,
            source_manifest=source_manifest,
            raw_source_manifest=raw_source_manifest,
        )

    _validate_persisted_members_with_quality_validator(
        archive,
        raw_run_id=raw_run_id,
        refined_run_id=refined_run_id,
        quality_run_id=quality_run_id,
        refined_manifest=refined_manifest,
        quality_validator=validate_quality,
        cache_run_id=cache_run_id,
        archive_root_metadata=archive_root_metadata,
        member_manifest_payload_digests=member_manifest_payload_digests,
    )


def _require_referenced_members_at_seal(
    archive: Path,
    *,
    members: Mapping[str, Mapping[str, Any]],
    referenced_roles: set[str],
    recording_identity: str,
    refined_logical_content_digest: str,
    derivation_identity: Mapping[str, Any],
) -> None:
    """Repeat the vouching and duplicate checks at seal (caller holds the lock).

    The bundle being sealed is still ``running``, so it never vouches for or
    duplicates itself.
    """

    root = open_zarr_root(archive, mode="r")
    for role in sorted(referenced_roles):
        containing = _complete_bundles_binding_member(
            root,
            role=role,
            reference=members[role],
            recording_identity=recording_identity,
        )
        if not containing:
            raise RuntimeError(
                f"Referenced {role} member {members[role]['run_path']} no longer "
                "belongs to a complete subject-mask bundle of this recording."
            )
        if role == "raw":
            _require_not_duplicate_bundle(
                archive,
                root,
                containing,
                refined_logical_content_digest=refined_logical_content_digest,
                derivation_identity=derivation_identity,
            )


def publish_subject_mask_bundle_candidate(
    *,
    analysis_zarr: Path,
    recording_identity: str,
    raw_snapshot_root: Path | None,
    raw_run_id: str,
    refined_snapshot_root: Path,
    refined_run_id: str,
    quality_snapshot_root: Path,
    quality_run_id: str,
    bundle_id: str,
    cache_snapshot_root: Path | None = None,
    cache_run_id: str | None = None,
    copy_backend: str = "python",
    referenced_members: Mapping[str, str] | None = None,
    referenced_member_content_verification: str = (
        SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED
    ),
) -> dict[str, object]:
    """Import and seal one complete selector-ineligible subject-mask bundle.

    Omitting both cache arguments preserves the read-compatible three-member
    bundle-v2 contract. Providing both creates a viewer-complete bundle-v3
    compatibility candidate or bundle-v4 composable candidate with one
    independently regenerable sampled-contour cache.

    ``referenced_members`` maps a role to the manifest payload digest of an
    already-published member that the new bundle binds instead of importing
    (bundle v6; only ``raw`` may be referenced, and its snapshot root must be
    ``None``).  Before anything is imported the referenced member must exist,
    be complete, selector-ineligible and unselected, be a coordinate core that
    passes persisted-core validation, carry exactly the supplied digest, and
    already belong to a complete bundle of this recording, its files must
    match the physical inventory its own import receipt recorded, its
    source-validation sidecar must verify and join the imported refined
    member's producer evidence, the new bundle must not duplicate an existing
    one (``SUBJECT_MASK_BUNDLE_DUPLICATE_RULE``, checked again at seal under
    the archive publication lock), and the imported refined member must bind
    exactly that raw core.  ``referenced_member_content_verification`` selects
    whether every array of a referenced member is decoded and rehashed against
    its manifest's logical identity (the default) or only its bounded samples
    are compared (``SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED``, for
    speed); the v6 manifest records which was done.  Nothing in a referenced
    member is written.
    """

    started = time.perf_counter()
    phase_seconds: dict[str, float] = {}
    archive = analysis_zarr.expanduser().resolve()
    if not archive.is_dir():
        raise FileNotFoundError(f"Analysis Zarr not found: {archive}")
    if copy_backend not in {"python", "rsync"}:
        raise ValueError("copy_backend must be 'python' or 'rsync'.")
    referenced = {
        str(role): str(digest) for role, digest in (referenced_members or {}).items()
    }
    unsupported = sorted(set(referenced) - set(SUBJECT_MASK_BUNDLE_REFERENCEABLE_ROLES))
    if unsupported:
        raise ValueError(
            f"Only the raw member may be referenced; refused roles: {unsupported}."
        )
    for role, digest in referenced.items():
        if not _is_sha256_text(digest):
            raise ValueError(
                f"Referenced {role} member needs its exact manifest payload digest."
            )
    if referenced and (
        referenced_member_content_verification
        not in SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS
    ):
        raise ValueError(
            "referenced_member_content_verification must be one of "
            f"{list(SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS)}."
        )
    if "raw" in referenced and raw_snapshot_root is not None:
        raise ValueError("A referenced raw member takes no local raw snapshot root.")
    if "raw" not in referenced and raw_snapshot_root is None:
        raise ValueError("raw_snapshot_root is required for an imported raw member.")
    if referenced and cache_run_id is None:
        raise ValueError(
            "A referenced member requires the four-member bundle v6, which needs "
            "a presentation cache."
        )
    identity = str(recording_identity).strip()
    if not identity:
        raise ValueError("recording_identity cannot be empty.")
    root = open_zarr_root(archive, mode="r")
    if str(root.attrs.get("recording_id") or "").strip() != identity:
        raise ValueError("Requested recording identity differs from the archive root.")
    if (cache_snapshot_root is None) != (cache_run_id is None):
        raise ValueError(
            "cache_snapshot_root and cache_run_id must be provided together."
        )
    bundle_schema_version = 3 if cache_run_id is not None else 2
    if referenced:
        bundle_schema_version = SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
    member_specs = _member_specs_for_version(bundle_schema_version)
    ids = {
        "raw": _require_run_id(raw_run_id, name="raw_run_id"),
        "refined": _require_run_id(refined_run_id, name="refined_run_id"),
        "quality": _require_run_id(quality_run_id, name="quality_run_id"),
    }
    if cache_run_id is not None:
        ids["presentation_cache"] = _require_run_id(cache_run_id, name="cache_run_id")
    resolved_bundle = _require_run_id(bundle_id, name="bundle_id")
    member_acquisition = {
        role: (
            SUBJECT_MASK_BUNDLE_MEMBER_REFERENCED
            if role in referenced
            else SUBJECT_MASK_BUNDLE_MEMBER_IMPORTED
        )
        for role in member_specs
    }
    imported_specs = {
        role: spec for role, spec in member_specs.items() if role not in referenced
    }
    snapshot_roots = {
        "raw": raw_snapshot_root,
        "refined": refined_snapshot_root,
        "quality": quality_snapshot_root,
        "presentation_cache": cache_snapshot_root,
    }
    local_paths = {
        role: Path(snapshot_roots[role]).expanduser().resolve()  # type: ignore[arg-type]
        / family
        / ids[role]
        for role, (family, _kind) in imported_specs.items()
    }
    local_validators = {
        "raw": lambda path: _validate_local_core_tree(
            path,
            family="subject_mask_runs",
            run_id=ids["raw"],
            kind="raw_probability_uint8",
        ),
        "refined": lambda path: _validate_local_core_tree(
            path,
            family="refined_subject_masks_runs",
            run_id=ids["refined"],
            kind="refined_dense_core",
        ),
        "quality": lambda path: _validate_local_quality_tree(
            path, run_id=ids["quality"]
        ),
        "presentation_cache": lambda path: _validate_local_cache_tree(
            path,
            run_id=ids["presentation_cache"],
        ),
    }
    local_validations = {
        role: local_validators[role](local_paths[role]) for role in imported_specs
    }
    invalid = {
        role: value for role, value in local_validations.items() if not value["valid"]
    }
    if invalid:
        raise RuntimeError(f"Local subject-mask bundle members are invalid: {invalid}")

    local_manifest_attributes = {
        "raw": SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
        "refined": SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
        "quality": SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE,
        "presentation_cache": SUBJECT_MASK_CACHE_RUN_MANIFEST_ATTRIBUTE,
    }
    local_manifests: dict[str, Mapping[str, Any]] = {}
    for role in imported_specs:
        local_run = zarr.open_group(
            str(local_paths[role]), mode="r", use_consolidated=False
        )
        local_manifest = local_run.attrs.get(local_manifest_attributes[role])
        if not isinstance(local_manifest, Mapping):
            raise RuntimeError(f"Local {role} member lacks its run_manifest.")
        local_manifests[role] = local_manifest
    if not referenced:
        if (
            cache_run_id is not None
            and local_manifests["quality"].get("schema_version") == 3
            and local_manifests["presentation_cache"].get("schema_version") == 3
        ):
            bundle_schema_version = 4
        if _quality_is_raw_bound(local_manifests["quality"]):
            if cache_run_id is None:
                raise ValueError(
                    "A raw-bound quality member requires the four-member bundle v5."
                )
            bundle_schema_version = (
                SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION
            )
    # Prove every referenced member before anything is imported.  The
    # candidate manifests mix the persisted referenced members with the local
    # imported ones, so the cross-binding below already proves that the
    # imported refined member binds exactly the referenced raw core.
    referenced_manifests: dict[str, Mapping[str, Any]] = {}
    containing_bundles: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
    verification_records: dict[str, dict[str, object]] = {}
    if referenced:
        preflight_root_metadata = _strict_json(archive / "zarr.json")
        for role, digest in referenced.items():
            (
                referenced_manifests[role],
                containing_bundles[role],
                verification_records[role],
            ) = _require_referenceable_member(
                archive,
                root,
                role=role,
                run_id=ids[role],
                expected_manifest_payload_digest=digest,
                recording_identity=identity,
                archive_root_metadata=preflight_root_metadata,
                content_verification=referenced_member_content_verification,
            )
    candidate_manifests = {**local_manifests, **referenced_manifests}
    # Prove all cross-member identities before copying the first immutable
    # member into the destination archive.  A source-binding error therefore
    # cannot leave an otherwise-valid but unrelated imported cache orphan.
    _bundle_cross_binding(
        raw_manifest=candidate_manifests["raw"],
        refined_manifest=candidate_manifests["refined"],
        quality_manifest=candidate_manifests["quality"],
        refined_run_id=ids["refined"],
        cache_manifest=candidate_manifests.get("presentation_cache"),
        schema_version=bundle_schema_version,
    )
    candidate_derivation_summary: dict[str, object] | None = None
    reference_verification: dict[str, object] | None = None
    refined_logical_content_digest = ""
    if referenced:
        refined_logical_content_digest = str(
            candidate_manifests["refined"]["payload"]["logical_content"]["digest"]
        )
        # The refined sidecar resolves against the refined snapshot root;
        # the referenced raw's sidecar against the archive.  Both, and their
        # producer join, are proven before the first import.
        refined_root = Path(refined_snapshot_root).expanduser().resolve()
        _require_preimport_referenced_producer_join(
            archive,
            label=f"Referenced raw member subject_mask_runs/{ids['raw']}",
            raw_manifest=candidate_manifests["raw"],
            refined_snapshot_root=refined_root,
            refined_manifest=candidate_manifests["refined"],
        )
        candidate_derivation_summary = _bundle_derivation_summary(
            refined_root, candidate_manifests
        )
        _require_not_duplicate_bundle(
            archive,
            root,
            containing_bundles["raw"],
            refined_logical_content_digest=refined_logical_content_digest,
            derivation_identity=_derivation_identity(
                candidate_derivation_summary["refined"]  # type: ignore[arg-type]
            ),
        )
        reference_verification = {
            "policy": SUBJECT_MASK_BUNDLE_REFERENCE_VERIFICATION_POLICY,
            "duplicate_rule": SUBJECT_MASK_BUNDLE_DUPLICATE_RULE,
            "members": {
                role: verification_records[role]
                for role in sorted(verification_records)
            },
        }

    # Detect every predictable immutable-name collision before importing the
    # first member.  A failed retry must not leave a new orphan merely because
    # a later member or the bundle id was already occupied.  Referenced
    # members must already exist and are proven above instead.
    _preflight_immutable_targets(
        root,
        ids=ids,
        bundle_id=resolved_bundle,
        member_specs=imported_specs,
    )

    import_receipts: dict[str, dict[str, Any]] = {}
    member_import_seconds: dict[str, float] = {}
    for role in imported_specs:
        family, kind = imported_specs[role]
        phase_started = time.perf_counter()
        import_receipts[role] = _atomic_import_member(
            archive=archive,
            local_run_path=local_paths[role],
            family=family,
            run_id=ids[role],
            role=role,
            kind=kind,
            copy_backend=copy_backend,
        )
        member_import_seconds[role] = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    consolidate_metadata_capture_expected_warnings(archive)
    phase_seconds["post_import_consolidation"] = time.perf_counter() - phase_started
    post_import_root_metadata = _strict_json(archive / "zarr.json")
    root = open_zarr_root(archive, mode="a")
    manifests = _persisted_manifests(
        root,
        raw_run_id=ids["raw"],
        refined_run_id=ids["refined"],
        quality_run_id=ids["quality"],
        cache_run_id=ids.get("presentation_cache"),
    )
    for role, digest in referenced.items():
        family = member_specs[role][0]
        _run, state_errors = _referenced_member_state_errors(
            root, role=role, family=family, run_id=ids[role]
        )
        if state_errors or manifests[role].get("payload_digest") != digest:
            raise RuntimeError(
                f"Referenced {role} member {family}/{ids[role]} changed during "
                "publication: " + " ".join(state_errors)
            )
    cross_binding = _bundle_cross_binding(
        raw_manifest=manifests["raw"],
        refined_manifest=manifests["refined"],
        quality_manifest=manifests["quality"],
        refined_run_id=ids["refined"],
        cache_manifest=manifests.get("presentation_cache"),
        schema_version=bundle_schema_version,
    )
    member_manifest_payload_digests = {
        role: str(manifest["payload_digest"]) for role, manifest in manifests.items()
    }
    phase_started = time.perf_counter()
    _validate_receipt_bound_persisted_members(
        archive,
        raw_run_id=ids["raw"],
        refined_run_id=ids["refined"],
        quality_run_id=ids["quality"],
        refined_manifest=manifests["refined"],
        quality_manifest_payload_digest=member_manifest_payload_digests["quality"],
        member_manifest_payload_digests=member_manifest_payload_digests,
        cache_run_id=ids.get("presentation_cache"),
        archive_root_metadata=post_import_root_metadata,
    )
    derivation_summary: dict[str, object] | None = None
    if referenced:
        derivation_summary = _bundle_derivation_summary(archive, manifests)
        if derivation_summary != candidate_derivation_summary:
            raise RuntimeError(
                "Subject-mask bundle derivation summary changed during import."
            )
    phase_seconds["post_import_receipt_bound_member_gate"] = (
        time.perf_counter() - phase_started
    )

    family = _require_family_parent(root, SUBJECT_MASK_BUNDLE_FAMILY)
    if resolved_bundle in family:
        raise FileExistsError(
            f"Immutable subject-mask bundle exists: {resolved_bundle}"
        )
    bundle = family.create_group(resolved_bundle)
    mark_run_started(
        bundle,
        run_name=resolved_bundle,
        stage="subject_mask_bundle",
    )
    bundle.attrs.update(
        {
            "schema_id": SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_ID,
            "schema_version": bundle_schema_version,
            "status": "running",
            "stage_selector_eligible": False,
            SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR: False,
            "recording_identity": identity,
            "member_run_paths": {
                role: f"{member_specs[role][0]}/{ids[role]}" for role in sorted(ids)
            },
        }
    )
    try:
        phase_started = time.perf_counter()
        consolidate_metadata_capture_expected_warnings(archive)
        phase_seconds["running_bundle_consolidation"] = (
            time.perf_counter() - phase_started
        )
        running_root_metadata = _strict_json(archive / "zarr.json")
        phase_started = time.perf_counter()
        metadata_digest = _bundle_metadata_digest(
            archive,
            bundle_id=resolved_bundle,
            archive_root_metadata=running_root_metadata,
        )
        members = {
            role: _member_reference(
                role=role,
                family=member_specs[role][0],
                run_id=ids[role],
                manifest=manifests[role],
            )
            for role in sorted(ids)
        }
        import_digests = {
            role: canonical_json_sha256(import_receipts[role])
            for role in sorted(import_receipts)
        }
        manifest = build_subject_mask_bundle_manifest(
            bundle_id=resolved_bundle,
            recording_identity=identity,
            members=members,
            cross_binding=cross_binding,
            import_receipt_digests=import_digests,
            metadata_digest=metadata_digest,
            schema_version=bundle_schema_version,
            **(
                {
                    "member_acquisition": member_acquisition,
                    "derivation_summary": derivation_summary,
                    "reference_verification": reference_verification,
                }
                if referenced
                else {}
            ),
        )
        manifest_errors = validate_subject_mask_bundle_manifest(manifest)
        if manifest_errors:
            raise RuntimeError("; ".join(manifest_errors))
        bundle.attrs[SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE] = manifest
        if (
            _bundle_metadata_digest(
                archive,
                bundle_id=resolved_bundle,
                archive_root_metadata=running_root_metadata,
            )
            != metadata_digest
        ):
            raise RuntimeError(
                "Bundle metadata digest changed after manifest insertion."
            )
        phase_seconds["bundle_manifest_and_metadata_gate"] = (
            time.perf_counter() - phase_started
        )
        phase_started = time.perf_counter()
        _validate_persisted_members(
            archive,
            raw_run_id=ids["raw"],
            refined_run_id=ids["refined"],
            quality_run_id=ids["quality"],
            refined_manifest=manifests["refined"],
            cache_run_id=ids.get("presentation_cache"),
            archive_root_metadata=running_root_metadata,
        )
        phase_seconds["final_decoded_member_gate"] = time.perf_counter() - phase_started
        # A v6 bundle is sealed under the archive publication lock, which every
        # import, consolidation and activation of this archive also takes.  The
        # vouching and duplicate checks run again under it, so of two
        # overlapping publications of the same refinement only the first to
        # seal completes; the other is marked failed below.
        seal_lock = (
            archive_metadata_publication_lock(archive)
            if referenced
            else contextlib.nullcontext()
        )
        with seal_lock:
            if referenced:
                _require_referenced_members_at_seal(
                    archive,
                    members=members,
                    referenced_roles=set(referenced),
                    recording_identity=identity,
                    refined_logical_content_digest=refined_logical_content_digest,
                    derivation_identity=_derivation_identity(
                        derivation_summary["refined"]  # type: ignore[index]
                    ),
                )
            writable = zarr.open_group(
                str(archive / SUBJECT_MASK_BUNDLE_FAMILY / resolved_bundle),
                mode="a",
                use_consolidated=False,
            )
            writable.attrs["status"] = "complete"
            mark_run_complete(writable, run_name=resolved_bundle)
            phase_started = time.perf_counter()
            consolidate_metadata_capture_expected_warnings(archive)
            phase_seconds["completion_consolidation"] = (
                time.perf_counter() - phase_started
            )
            phase_started = time.perf_counter()
            if (
                _bundle_metadata_digest(archive, bundle_id=resolved_bundle)
                != metadata_digest
            ):
                raise RuntimeError("Bundle metadata digest changed during completion.")
            reopened = zarr.open_group(
                str(archive / SUBJECT_MASK_BUNDLE_FAMILY / resolved_bundle),
                mode="r",
                use_consolidated=False,
            )
            if (
                reopened.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE
                or reopened.attrs.get("stage_selector_eligible") is not False
                or reopened.attrs.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR)
                is not False
                or reopened.attrs.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE)
                != manifest
            ):
                raise RuntimeError(
                    "Completed subject-mask bundle did not reopen exactly."
                )
            phase_seconds["completion_metadata_and_reopen_gate"] = (
                time.perf_counter() - phase_started
            )
    except BaseException as exc:
        failed = zarr.open_group(
            str(archive / SUBJECT_MASK_BUNDLE_FAMILY / resolved_bundle),
            mode="a",
            use_consolidated=False,
        )
        failed.attrs["stage_selector_eligible"] = False
        failed.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = False
        failed.attrs["status"] = "failed"
        mark_run_failed(failed, run_name=resolved_bundle, error=str(exc))
        consolidate_metadata_capture_expected_warnings(archive)
        raise
    result: dict[str, object] = {
        "schema_id": SUBJECT_MASK_BUNDLE_PUBLICATION_SCHEMA_ID,
        "schema_version": SUBJECT_MASK_BUNDLE_PUBLICATION_SCHEMA_VERSION,
        "status": "complete",
        "analysis_zarr": str(archive),
        "recording_identity": identity,
        "bundle_id": resolved_bundle,
        "bundle_path": f"{SUBJECT_MASK_BUNDLE_FAMILY}/{resolved_bundle}",
        "bundle_manifest_digest": manifest["payload_digest"],
        "members": members,
        "import_receipt_digests": import_digests,
        "import_receipts": import_receipts,
        "publication_phase_seconds": phase_seconds,
        "member_import_seconds": member_import_seconds,
        "selector_eligible": False,
        "activation_state": "deferred",
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    if referenced:
        result["bundle_schema_version"] = bundle_schema_version
        result["member_acquisition"] = dict(member_acquisition)
        result["derivation_summary"] = derivation_summary
        result["reference_verification"] = reference_verification
    return result


def _validate_live_bundle_envelope(archive: Path, *, bundle_id: str) -> tuple[
    dict[str, Any],
    dict[str, Mapping[str, Any]],
    dict[str, str],
    Mapping[str, Any],
    Mapping[str, Any],
]:
    archive_root_metadata = _strict_json(archive / "zarr.json")
    root = open_zarr_root(archive, mode="r")
    bundle = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/{bundle_id}"]
    manifest = bundle.attrs.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise RuntimeError("Subject-mask bundle manifest is absent.")
    errors = validate_subject_mask_bundle_manifest(manifest)
    if errors:
        raise RuntimeError("Invalid subject-mask bundle: " + "; ".join(errors))
    if bundle.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        raise RuntimeError("Subject-mask bundle is not complete.")
    if bundle.attrs.get("stage_selector_eligible") is not False:
        raise RuntimeError("Subject-mask bundle is individually selector-eligible.")
    payload = manifest["payload"]
    if payload["recording_identity"] != root.attrs.get("recording_id"):
        raise RuntimeError("Subject-mask bundle recording identity changed.")
    members = payload["members"]
    member_specs = _member_specs_for_version(int(manifest["schema_version"]))
    member_ids = {role: str(members[role]["run_id"]) for role in member_specs}
    manifests = _persisted_manifests(
        root,
        raw_run_id=member_ids["raw"],
        refined_run_id=member_ids["refined"],
        quality_run_id=member_ids["quality"],
        cache_run_id=member_ids.get("presentation_cache"),
    )
    observed_cross = _bundle_cross_binding(
        raw_manifest=manifests["raw"],
        refined_manifest=manifests["refined"],
        quality_manifest=manifests["quality"],
        refined_run_id=member_ids["refined"],
        cache_manifest=manifests.get("presentation_cache"),
        schema_version=int(manifest["schema_version"]),
    )
    if observed_cross != payload["cross_binding"]:
        raise RuntimeError("Subject-mask bundle cross-binding changed.")
    for role in member_specs:
        expected = _member_reference(
            role=role,
            family=member_specs[role][0],
            run_id=member_ids[role],
            manifest=manifests[role],
        )
        if expected != members[role]:
            raise RuntimeError(f"Subject-mask bundle member changed for {role}.")
    if manifest["schema_version"] == (
        SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
    ):
        # Every summary field copied from a member manifest must still match;
        # the sidecar-derived fields are rechecked by the deep validator.
        _require_derivation_summary_matches_manifests(
            payload["derivation_summary"], manifests
        )
    return dict(manifest), manifests, member_ids, members, archive_root_metadata


def _validate_live_bundle(
    archive: Path, *, bundle_id: str
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]]:
    (
        manifest,
        manifests,
        member_ids,
        _members,
        archive_root_metadata,
    ) = _validate_live_bundle_envelope(archive, bundle_id=bundle_id)
    _validate_persisted_members(
        archive,
        raw_run_id=member_ids["raw"],
        refined_run_id=member_ids["refined"],
        quality_run_id=member_ids["quality"],
        refined_manifest=manifests["refined"],
        cache_run_id=member_ids.get("presentation_cache"),
        archive_root_metadata=archive_root_metadata,
    )
    if manifest["schema_version"] == (
        SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
    ) and _bundle_derivation_summary(archive, manifests) != (
        manifest["payload"]["derivation_summary"]
    ):
        raise RuntimeError(
            "Subject-mask bundle derivation summary differs from its verified "
            "member sources."
        )
    if (
        _bundle_metadata_digest(
            archive,
            bundle_id=bundle_id,
            archive_root_metadata=archive_root_metadata,
        )
        != manifest["payload"]["publication"]["metadata_digest"]
    ):
        raise RuntimeError("Subject-mask bundle metadata digest changed.")
    return dict(manifest), manifests


def _validate_receipt_bound_live_bundle(
    archive: Path, *, bundle_id: str
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]]:
    (
        manifest,
        manifests,
        member_ids,
        members,
        archive_root_metadata,
    ) = _validate_live_bundle_envelope(archive, bundle_id=bundle_id)
    quality_member = members["quality"]
    expected_quality_digest = quality_member.get("manifest_payload_digest")
    if not isinstance(expected_quality_digest, str):
        raise RuntimeError(
            "Subject-mask bundle lacks its quality-member receipt digest."
        )
    _validate_receipt_bound_persisted_members(
        archive,
        raw_run_id=member_ids["raw"],
        refined_run_id=member_ids["refined"],
        quality_run_id=member_ids["quality"],
        refined_manifest=manifests["refined"],
        quality_manifest_payload_digest=expected_quality_digest,
        member_manifest_payload_digests={
            role: str(reference["manifest_payload_digest"])
            for role, reference in members.items()
        },
        cache_run_id=member_ids.get("presentation_cache"),
        archive_root_metadata=archive_root_metadata,
    )
    if (
        _bundle_metadata_digest(
            archive,
            bundle_id=bundle_id,
            archive_root_metadata=archive_root_metadata,
        )
        != manifest["payload"]["publication"]["metadata_digest"]
    ):
        raise RuntimeError("Subject-mask bundle metadata digest changed.")
    return dict(manifest), manifests


def validate_subject_mask_bundle_candidate(
    *, analysis_zarr: Path, bundle_id: str
) -> dict[str, object]:
    """Reopen and deeply validate one complete inactive bundle candidate."""

    archive = analysis_zarr.expanduser().resolve()
    resolved_bundle = _require_run_id(bundle_id, name="bundle_id")
    manifest, manifests = _validate_live_bundle(archive, bundle_id=resolved_bundle)
    return {
        "status": "valid",
        "analysis_zarr": str(archive),
        "bundle_id": resolved_bundle,
        "bundle_manifest_digest": str(manifest["payload_digest"]),
        "member_manifest_digests": {
            role: str(value["payload_digest"])
            for role, value in sorted(manifests.items())
        },
        "selector_eligible": False,
    }


def validate_subject_mask_bundle_admission(
    *, analysis_zarr: Path, bundle_id: str
) -> dict[str, object]:
    """Admit one immutable bundle through its sealed member receipts.

    This is the normal downstream-consumer gate.  The explicit candidate
    validator above remains the decoded audit and publication-finalization
    surface.
    """

    archive = analysis_zarr.expanduser().resolve()
    resolved_bundle = _require_run_id(bundle_id, name="bundle_id")
    manifest, manifests = _validate_receipt_bound_live_bundle(
        archive,
        bundle_id=resolved_bundle,
    )
    return {
        "status": "admitted",
        "validation_profile": "sealed_member_receipts_v1",
        "analysis_zarr": str(archive),
        "bundle_id": resolved_bundle,
        "bundle_manifest_digest": str(manifest["payload_digest"]),
        "member_manifest_digests": {
            role: str(value["payload_digest"])
            for role, value in sorted(manifests.items())
        },
        "selector_eligible": False,
    }


def _is_readiness_prior_state(value: object) -> bool:
    return value is True or value is False or value == (
        SUBJECT_MASK_BUNDLE_READINESS_ABSENT
    )


def _member_paths_of_other_complete_bundles(root: Any, *, bundle_id: str) -> set[str]:
    """Member run paths bound by any other complete, grammar-valid bundle."""

    if SUBJECT_MASK_BUNDLE_FAMILY not in root:
        return set()
    family = root[SUBJECT_MASK_BUNDLE_FAMILY]
    paths: set[str] = set()
    for other_id in sorted(family.group_keys()):
        if other_id == bundle_id:
            continue
        bundle = family[other_id]
        manifest = bundle.attrs.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE)
        if (
            bundle.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE
            or not isinstance(manifest, Mapping)
            or validate_subject_mask_bundle_manifest(manifest)
        ):
            continue
        paths.update(
            str(member["run_path"])
            for member in manifest["payload"]["members"].values()
        )
    return paths


def _recover_stale_activation_lease(archive: Path) -> None:
    """Repair an interrupted pre-commit activation while holding its file lock."""

    root = open_zarr_root(archive, mode="r")
    lease = root.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR)
    if lease is None:
        return
    required = {
        "owner_uuid",
        "bundle_id",
        "bundle_manifest_digest",
        "next_generation",
        "policy",
    }
    extended = required | {SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD}
    if not isinstance(lease, Mapping) or set(lease) not in (required, extended):
        raise RuntimeError("Subject-mask activation has a malformed stale lease.")
    if lease.get("policy") != SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY:
        raise RuntimeError("Subject-mask activation has an unknown stale lease policy.")
    bundle_id = _require_run_id(
        str(lease.get("bundle_id") or ""), name="lease bundle_id"
    )
    bundle = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/{bundle_id}"]
    manifest = bundle.attrs.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise RuntimeError(
            "Subject-mask activation stale lease has no bundle manifest."
        )
    manifest_errors = validate_subject_mask_bundle_manifest(manifest)
    if manifest_errors:
        raise RuntimeError(
            "Subject-mask activation stale lease has an invalid bundle: "
            + "; ".join(manifest_errors)
        )
    if bundle.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        raise RuntimeError("Subject-mask activation stale lease bundle is incomplete.")
    if manifest.get("payload_digest") != lease.get("bundle_manifest_digest"):
        raise RuntimeError("Subject-mask activation stale lease binding changed.")
    # Only a v6 activation records which readiness paths it wrote and their
    # prior states; earlier versions keep their exact lease grammar.
    records_written_paths = SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD in lease
    if records_written_paths != (
        manifest.get("schema_version")
        == SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
    ):
        raise RuntimeError(
            "Subject-mask activation stale lease grammar differs from its bundle "
            "version."
        )

    authority = root.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR)
    active_paths: set[str] = set()
    if isinstance(authority, Mapping):
        bundle_path = authority.get("bundle_path")
        members = authority.get("members")
        if not isinstance(bundle_path, str) or not isinstance(members, Mapping):
            raise RuntimeError("Existing subject-mask authority is malformed.")
        active_paths.add(bundle_path)
        for role, member in members.items():
            if not isinstance(member, Mapping) or not isinstance(
                member.get("run_path"), str
            ):
                raise RuntimeError(
                    "Existing subject-mask authority members are malformed."
                )
            active_paths.add(str(member["run_path"]))

    target_paths = {
        f"{SUBJECT_MASK_BUNDLE_FAMILY}/{bundle_id}",
        *(
            str(member["run_path"])
            for member in manifest["payload"]["members"].values()
        ),
    }
    # path -> expected readiness after repair; ``absent`` removes the flag.
    expected_states: dict[str, object] = {
        path: path in active_paths for path in target_paths
    }
    if records_written_paths:
        prior_states = lease.get(SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD)
        if (
            not isinstance(prior_states, Mapping)
            or not set(prior_states) <= target_paths
            or not all(
                isinstance(path, str) and _is_readiness_prior_state(state)
                for path, state in prior_states.items()
            )
        ):
            raise RuntimeError("Subject-mask activation has a malformed stale lease.")
        # A path the interrupted activation did not write (a referenced
        # member already marked ready) is left exactly as it is.  A written
        # path that another complete bundle also binds (a shared member) gets
        # back exactly the state it had before, unless it is active.
        shared_paths = _member_paths_of_other_complete_bundles(
            root, bundle_id=bundle_id
        )
        expected_states = {
            path: (
                prior_states[path]
                if path in shared_paths and path not in active_paths
                else path in active_paths
            )
            for path in prior_states
        }
    writable = open_zarr_root(archive, mode="a")
    for path, expected in expected_states.items():
        group = writable[path]
        if expected == SUBJECT_MASK_BUNDLE_READINESS_ABSENT:
            if SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR in group.attrs:
                del group.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR]
        # Skip a no-op write so a member already at its value is not rewritten.
        elif (
            group.attrs.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR) is not expected
        ):
            group.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = expected
    attrs = copy.deepcopy(dict(writable.attrs))
    attrs.pop(SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR, None)
    writable.attrs.put(attrs)
    consolidate_metadata_capture_expected_warnings(archive)

    reopened = open_zarr_root(archive, mode="r")
    if SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR in reopened.attrs:
        raise RuntimeError("Subject-mask stale activation lease was not cleared.")
    for path, expected in expected_states.items():
        attributes = reopened[path].attrs
        if (
            SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR in attributes
            if expected == SUBJECT_MASK_BUNDLE_READINESS_ABSENT
            else attributes.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR)
            is not expected
        ):
            raise RuntimeError(
                "Subject-mask stale activation readiness was not repaired."
            )
    _validate_live_bundle(archive, bundle_id=bundle_id)


def activate_subject_mask_bundle(
    *, analysis_zarr: Path, bundle_id: str
) -> dict[str, object]:
    """Atomically select one validated bundle without touching family selectors."""

    archive = analysis_zarr.expanduser().resolve()
    resolved_bundle = _require_run_id(bundle_id, name="bundle_id")
    owner = str(uuid4())
    with archive_metadata_publication_lock(archive):
        _recover_stale_activation_lease(archive)
        manifest, _manifests = _validate_live_bundle(archive, bundle_id=resolved_bundle)
        root = open_zarr_root(archive, mode="a")
        if root.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR) is not None:
            raise RuntimeError("Another subject-mask bundle activation owns the lease.")
        root_attrs_before = copy.deepcopy(dict(root.attrs))
        generation = int(
            root.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR, 0)
        )
        next_generation = generation + 1
        member_paths = tuple(
            manifest["payload"]["members"][role]["run_path"]
            for role in sorted(manifest["payload"]["members"])
        )
        ready_paths = (
            f"{SUBJECT_MASK_BUNDLE_FAMILY}/{resolved_bundle}",
            *member_paths,
        )
        # A path already marked ready is not rewritten: a referenced member
        # can belong to the production bundle and its metadata stays intact.
        paths_to_mark = tuple(
            path
            for path in ready_paths
            if root[path].attrs.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR)
            is not True
        )
        lease: dict[str, Any] = {
            "owner_uuid": owner,
            "bundle_id": resolved_bundle,
            "bundle_manifest_digest": manifest["payload_digest"],
            "next_generation": next_generation,
            "policy": SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
        }
        if manifest["schema_version"] == (
            SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION
        ):
            prior_states: dict[str, object] = {}
            for path in paths_to_mark:
                attributes = root[path].attrs
                if SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR not in attributes:
                    prior_states[path] = SUBJECT_MASK_BUNDLE_READINESS_ABSENT
                    continue
                prior = attributes.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR)
                if prior is not False:
                    raise RuntimeError(
                        f"Subject-mask readiness of {path} is neither absent nor "
                        "boolean; a v6 activation cannot record its prior state."
                    )
                prior_states[path] = False
            lease[SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD] = prior_states
        root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR] = lease

        def require_exact_committed_authority(
            expected_authority: Mapping[str, Any],
        ) -> None:
            direct_root = open_zarr_root(archive, mode="r")
            consolidated_root = zarr.open_group(
                str(archive),
                mode="r",
                zarr_format=3,
                use_consolidated=True,
            )
            for label, checked_root in (
                ("direct", direct_root),
                ("consolidated", consolidated_root),
            ):
                if checked_root.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR) != dict(
                    expected_authority
                ):
                    raise RuntimeError(
                        f"Subject-mask {label} authority did not persist exactly."
                    )
                if (
                    checked_root.attrs.get(
                        SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR
                    )
                    != next_generation
                    or SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR in checked_root.attrs
                ):
                    raise RuntimeError(
                        f"Subject-mask {label} authority state is incomplete."
                    )
                for path in ready_paths:
                    if (
                        checked_root[path].attrs.get(
                            SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR
                        )
                        is not True
                    ):
                        raise RuntimeError(
                            f"Subject-mask {label} readiness is incomplete for {path}."
                        )

        prior_ready: dict[str, tuple[bool, Any]] = {}
        committed = False
        committed_authority: dict[str, Any] | None = None
        try:
            for path in paths_to_mark:
                group = root[path]
                prior_ready[path] = (
                    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR in group.attrs,
                    copy.deepcopy(
                        group.attrs.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR)
                    ),
                )
                group.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = True
            consolidate_metadata_capture_expected_warnings(archive)
            _validate_live_bundle(archive, bundle_id=resolved_bundle)
            check = open_zarr_root(archive, mode="r")
            if check.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR) != lease:
                raise RuntimeError("Subject-mask activation lease changed.")
            committed_authority = {
                "schema_id": "palette.subject_mask.bundle_authority",
                "schema_version": 1,
                "generation": next_generation,
                "bundle_id": resolved_bundle,
                "bundle_path": f"{SUBJECT_MASK_BUNDLE_FAMILY}/{resolved_bundle}",
                "bundle_manifest_digest": manifest["payload_digest"],
                "members": {
                    role: dict(manifest["payload"]["members"][role])
                    for role in sorted(manifest["payload"]["members"])
                },
                "activated_at_utc": utc_now(),
                "activation_owner_uuid": owner,
                "activation_policy": SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
            }
            final_root = open_zarr_root(archive, mode="a")
            final_attrs = copy.deepcopy(dict(final_root.attrs))
            if final_attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR) != lease:
                raise RuntimeError("Subject-mask activation lease was replaced.")
            final_attrs.pop(SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR, None)
            final_attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR] = next_generation
            final_attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR] = committed_authority
            # This attrs.put is the sole authority/selection commit.  No
            # scientific or selector metadata is mutated after it. The root
            # write may replace its inline envelope, so rebuild that envelope
            # before acknowledging the committed authority.
            final_root.attrs.put(final_attrs)
            consolidate_metadata_capture_expected_warnings(archive)
            require_exact_committed_authority(committed_authority)
            committed = True
            return committed_authority
        finally:
            if not committed:
                observed = open_zarr_root(archive, mode="r")
                observed_authority = observed.attrs.get(
                    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR
                )
                if (
                    isinstance(observed_authority, Mapping)
                    and committed_authority is not None
                    and dict(observed_authority) == committed_authority
                    and observed.attrs.get(
                        SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR
                    )
                    == next_generation
                    and SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in observed.attrs
                ):
                    consolidate_metadata_capture_expected_warnings(archive)
                    require_exact_committed_authority(committed_authority)
                    committed = True
                    return committed_authority
                else:
                    rollback = open_zarr_root(archive, mode="a")
                    for path, (present, value) in prior_ready.items():
                        group = rollback[path]
                        if present:
                            group.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = (
                                value
                            )
                        elif SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR in group.attrs:
                            del group.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR]
                    rollback.attrs.put(root_attrs_before)
                    consolidate_metadata_capture_expected_warnings(archive)
    raise RuntimeError("Subject-mask bundle activation ended without a result.")


__all__ = [
    "SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR",
    "SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR",
    "SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR",
    "SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_POLICY",
    "SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_ID",
    "SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_VERSION",
    "SUBJECT_MASK_BUNDLE_FAMILY",
    "SUBJECT_MASK_BUNDLE_DERIVATION_IDENTITY_FIELDS",
    "SUBJECT_MASK_BUNDLE_DUPLICATE_RULE",
    "SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD",
    "SUBJECT_MASK_BUNDLE_READINESS_ABSENT",
    "SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED",
    "SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_LEVELS",
    "SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED",
    "SUBJECT_MASK_BUNDLE_REFERENCED_INVENTORY_LEVEL",
    "SUBJECT_MASK_BUNDLE_REFERENCE_VERIFICATION_POLICY",
    "SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE",
    "SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_ID",
    "SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_VERSION",
    "SUBJECT_MASK_BUNDLE_MANIFEST_SUPPORTED_VERSIONS",
    "SUBJECT_MASK_BUNDLE_MEMBER_IMPORTED",
    "SUBJECT_MASK_BUNDLE_MEMBER_REFERENCED",
    "SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION",
    "SUBJECT_MASK_BUNDLE_REFERENCEABLE_ROLES",
    "SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR",
    "SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION",
    "activate_subject_mask_bundle",
    "build_subject_mask_bundle_manifest",
    "preflight_referenced_subject_mask_member",
    "publish_subject_mask_bundle_candidate",
    "read_subject_mask_refined_derivation_from_sidecar",
    "validate_subject_mask_bundle_admission",
    "validate_subject_mask_bundle_candidate",
    "validate_subject_mask_bundle_manifest",
]
