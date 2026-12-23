"""Byte-preservation goldens for subject-mask quality profile v1.

Every value here was captured on unmodified source before the quality profile
registry existed.  A persisted quality run is valid only when current code
rebuilds its metric, profile, policy and logical-schema dictionaries exactly,
so any change to these digests would invalidate every existing quality run and
every bundle that admits one.  Change a golden only through an explicit,
versioned compatibility decision; never to make a refactor pass.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fisheye.shared.zarr.array_contracts import SUBJECT_MASK_QUALITY_ARRAY_CONTRACTS
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    subject_mask_quality_logical_content_document,
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    compute_subject_mask_quality_partition,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
    SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION,
    SUBJECT_V1_LR_COMPONENTS,
    SUBJECT_V1_LR_QUALITY_PROFILE_ID,
    SubjectV1LrObservationQualityPolicy,
    compute_subject_mask_quality_block,
    compute_subject_mask_quality_block_reference,
    prepare_in_memory_observation_local_subject_mask_quality,
    quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_mask_quality_storage import (
    plan_subject_mask_quality_storage,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from fisheye.shared.zarr.subject_mask_validation_receipt import (
    subject_mask_array_unit_document,
)

FROZEN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "subject_mask_quality_preservation"
)

GOLDEN_POLICY_DIGEST = (
    "e9ccaa4678c9d7b4f1c2f56bef0900081886e65ef7ae2dbd718559e8857d99d1"
)
GOLDEN_POLICY_MANIFEST_DIGEST = (
    "229fb3f79246c89907ebfff8883d704275bed0cfdcd28ccaa02be94cd96f7941"
)
GOLDEN_PROFILE_DIGEST = (
    "15858811a51e78a91acd12a1d6a88f5e870efa9527698be858ba988732e8346e"
)
GOLDEN_PROFILE_MANIFEST_DIGEST = (
    "0640d36a20e17ebccccb1aab7fa47ea75caecc4c493ca06e7c37674d43f32aa3"
)
GOLDEN_LOGICAL_SCHEMA_DIGEST = (
    "477a36101f06fe7296a77bbed9ea0e90415c2720104a837662cc2e7076c41e6c"
)
GOLDEN_ARRAY_CONTRACT_CATALOGUE_DIGEST = (
    "b09b05a49445239036772a5e7dc826f0568a99337401b643094a17c8b369dab3"
)
GOLDEN_LOGICAL_CONTENT_DIGEST = (
    "0321c039aa3d898aae7e574245abf76c1cd9e19b60534016f1db2c9455cfb1c9"
)
GOLDEN_STORAGE_PLAN_DIGEST = (
    "a0900cece126ac1fc67efe43bd41ac2fdc7115a85ca8e7caab3b74c2a523783c"
)
GOLDEN_PARTITION_INVARIANT_DIGEST = (
    "0cc31b57e27f12307e35f3467998c37f6f7cf1b7558f85bb40a904789a9864b3"
)
GOLDEN_PARTITION_ARRAY_DOCUMENT_DIGEST = (
    "26e58b721fcf332a8e1cd081b44c4fa7bff00692b6f82976efd4e07cc2fdd1d4"
)
GOLDEN_FROZEN_LOGICAL_CONTENT_DIGESTS = {
    2: "6f4af713d81a78b13abe697484aaa4cf66078a60446d66c1301b4e7a139a413a",
    3: "9524cb77841e5b3d0a2267e27aaaa68afea5d5d0bdb61917c703132bad8547c9",
}

# sha256 over dtype string, shape and C-order bytes of each kernel output.
GOLDEN_KERNEL_ARRAY_DIGESTS = {
    "component_metric_values": (
        "d0202b334fbfcae9ceb0d1b083c0557b3d2cbffe5595fa8fdcfbbb7c7e5f9b23"
    ),
    "component_metric_valid": (
        "0fc3c57480f83897568090d8a600ffaf27a4538aece56170b23d4a7ba90ba49c"
    ),
    "observation_metric_values": (
        "96e82a92a1ccabc698b52dbc6956926a951cf4501df4b09d470c73280e3e55f0"
    ),
    "observation_metric_valid": (
        "3a7819bd4e3ec2110798ebb6c9c2caecfabd9b80ef2842a9865f4df1dbd8a3b1"
    ),
    "component_quality_flags": (
        "c93eb5fea921a9c1a3ce3207ca77726913a01397909df6f9e3ec4ea5d2fbf152"
    ),
    "observation_quality_flags": (
        "ea6ac16e8e229acad49c44604cf29cf50bd6a78788d651ba9b66b94924c12aae"
    ),
    "proposed_component_usable": (
        "f8e0e1c10c718c49a66c3433ae76bf6d0704454302bbea1d2b9b27b924808c68"
    ),
    "proposed_observation_usable": (
        "a351975e08463a9769cca5789604e437e2e873b35888a70a27db20ad611b040f"
    ),
}


def _array_digest(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}|{array.shape}|".encode())
    digest.update(array.view(np.uint8).tobytes())
    return digest.hexdigest()


def _components() -> SubjectMaskComponentRegistry:
    return SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS)


def _source_reference() -> SubjectMaskQualitySourceReference:
    return SubjectMaskQualitySourceReference(
        run_name="refined_subject_masks_001",
        manifest_digest="11" * 32,
        dense_array_values_sha256="22" * 32,
        component_registry_digest=canonical_json_sha256(_components().as_manifest()),
        source_array_values_sha256={
            "masks_roi": "22" * 32,
            "instance_key": "23" * 32,
            "source_crop_row_ids": "24" * 32,
            "source_acquisition_frame_index": "25" * 32,
            "frame_row_offsets": "26" * 32,
            "available_channels": "27" * 32,
        },
    )


def _source_arrays() -> dict[str, np.ndarray]:
    """The existing four-row producer fixture, copied byte for byte."""

    masks = np.zeros((4, 4, 8, 8), dtype=np.uint8)
    body, left, right, bladder = range(4)
    masks[:, body, 1:7, 1:7] = 1
    masks[0, left, 2, 2] = 1
    masks[0, right, 2, 5] = 1
    masks[0, bladder, 5, 3] = 1
    masks[1, left, 0, 0] = 1
    masks[1, right, 3, 3] = 1
    masks[1, bladder, 3, 3] = 1
    masks[2, left, 2, 2] = 1
    masks[2, right, 2, 2] = 1
    masks[2, bladder, 5, 3] = 1
    masks[3, left, 2, 2] = 1
    masks[3, bladder, 5, 3] = 1
    return {
        "masks_roi": masks,
        "instance_key": np.asarray([101, 102, 201, 301], dtype=np.uint64),
        "source_acquisition_frame_index": np.asarray([0, 0, 2, 3], dtype=np.int64),
        "available_channels": np.ones((4,), dtype=bool),
    }


def test_existing_policy_and_profile_bytes_are_frozen() -> None:
    policy = SubjectV1LrObservationQualityPolicy()
    profile = quality_profile_for_policy(policy)

    assert SUBJECT_V1_LR_QUALITY_PROFILE_ID == "subject_v1_lr_observation_local"
    assert (
        SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID == "palette.subject_mask_quality.policy"
    )
    assert SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION == 1
    assert policy.policy_digest == GOLDEN_POLICY_DIGEST
    assert canonical_json_sha256(policy.payload()) == GOLDEN_POLICY_DIGEST
    assert canonical_json_sha256(policy.as_manifest()) == GOLDEN_POLICY_MANIFEST_DIGEST
    assert profile.profile_id == SUBJECT_V1_LR_QUALITY_PROFILE_ID
    assert profile.profile_version == 1
    assert profile.policy_digest == GOLDEN_POLICY_DIGEST
    assert profile.profile_digest == GOLDEN_PROFILE_DIGEST
    assert (
        canonical_json_sha256(profile.as_manifest()) == GOLDEN_PROFILE_MANIFEST_DIGEST
    )
    assert [metric.metric_id for metric in profile.component_metrics] == [
        "foreground_area_fraction_roi",
        "connected_component_count_8",
        "largest_component_fraction_of_foreground",
        "hole_count_8",
        "hole_area_fraction_of_filled_area",
        "largest_external_contour_solidity",
        "foreground_roi_border_fraction",
        "largest_external_contour_isoperimetric_ratio",
    ]
    assert [metric.metric_id for metric in profile.observation_metrics] == [
        "required_component_present_fraction",
        "eye_left_outside_subject_body_fraction",
        "eye_right_outside_subject_body_fraction",
        "swim_bladder_outside_subject_body_fraction",
        "eye_pair_intersection_over_smaller_area",
        "eye_left_swim_bladder_intersection_over_smaller_area",
        "eye_right_swim_bladder_intersection_over_smaller_area",
    ]
    assert dict(profile.component_flag_map) == {
        1: "source_component_unavailable",
        2: "missing_component",
        4: "multiple_components",
        8: "holes_present",
        16: "touches_roi_border",
    }
    assert dict(profile.observation_flag_map) == {
        1: "missing_required_component",
        2: "eye_left_outside_subject_body",
        4: "eye_right_outside_subject_body",
        8: "swim_bladder_outside_subject_body",
        16: "eye_pair_overlap",
        32: "eye_left_swim_bladder_overlap",
        64: "eye_right_swim_bladder_overlap",
    }


@pytest.mark.parametrize(
    "kernel",
    (compute_subject_mask_quality_block, compute_subject_mask_quality_block_reference),
)
def test_existing_kernel_outputs_on_fixture_are_frozen(kernel) -> None:  # noqa: ANN001
    source = _source_arrays()
    payload = kernel(
        source["masks_roi"],
        available_channels=source["available_channels"],
        components=_components(),
    )

    assert {
        path: _array_digest(values) for path, values in payload.as_arrays().items()
    } == GOLDEN_KERNEL_ARRAY_DIGESTS


def test_existing_logical_schema_catalogue_content_and_storage_are_frozen() -> None:
    prepared = prepare_in_memory_observation_local_subject_mask_quality(
        _source_arrays(),
        n_frames=4,
        components=_components(),
        source=_source_reference(),
    )
    logical_schema = SUBJECT_MASK_QUALITY_SCHEMA_V1.as_manifest(
        dimensions=prepared.dimensions,
        components=prepared.components,
        profile=prepared.profile,
        source=prepared.source,
    )
    content = subject_mask_quality_logical_content_document(
        prepared.arrays,
        dimensions=prepared.dimensions,
        components=prepared.components,
        profile=prepared.profile,
        source=prepared.source,
        source_arrays=prepared.source_arrays,
        validate_logical_arrays=True,
    )

    assert prepared.profile.profile_digest == GOLDEN_PROFILE_DIGEST
    assert canonical_json_sha256(logical_schema) == GOLDEN_LOGICAL_SCHEMA_DIGEST
    assert (
        canonical_json_sha256(SUBJECT_MASK_QUALITY_ARRAY_CONTRACTS.as_manifest())
        == GOLDEN_ARRAY_CONTRACT_CATALOGUE_DIGEST
    )
    assert canonical_json_sha256(content) == GOLDEN_LOGICAL_CONTENT_DIGEST
    assert (
        canonical_json_sha256(
            plan_subject_mask_quality_storage(prepared.dimensions).as_manifest()
        )
        == GOLDEN_STORAGE_PLAN_DIGEST
    )


class _Run(dict[str, np.ndarray]):
    def __init__(self, arrays: dict[str, np.ndarray], *, path: str) -> None:
        super().__init__(arrays)
        self.path = path
        self.attrs = {"mask_labels": list(SUBJECT_V1_LR_COMPONENTS)}


def test_existing_partition_receipt_invariant_fields_are_frozen(
    tmp_path: Path,
) -> None:
    masks = np.zeros((4, 4, 8, 8), dtype=np.uint8)
    masks[:, 0, 1:7, 1:7] = 1
    masks[:, 1, 2, 2] = 1
    masks[:, 2, 2, 5] = 1
    masks[:, 3, 5, 3] = 1
    masks[1, 1, 0, 0] = 1
    run_path = "refined_subject_masks_runs/refined_worker_000"
    run = _Run(
        {
            "masks_roi": masks,
            "instance_key": np.asarray([101, 102, 201, 301], dtype=np.uint64),
            "available_channels": np.ones((4,), dtype=bool),
        },
        path=run_path,
    )
    dense = subject_mask_array_unit_document(
        {"masks_roi": masks}, ("masks_roi",), unit_rows=2
    )["masks_roi"]
    worker_payload = {
        "stage_kind": "refined_subject_mask",
        "run_path": run_path,
        "arrays": {"masks_roi": dense},
    }
    worker_receipt = {
        "digest_algorithm": "sha256_canonical_json_v1",
        "payload_digest": canonical_json_sha256(worker_payload),
        "payload": worker_payload,
    }
    receipt = compute_subject_mask_quality_partition(
        run,
        source_acquisition_frame_index=np.asarray([0, 0, 2, 3], dtype=np.int64),
        global_start_row=0,
        global_frame_start=0,
        global_frame_stop=4,
        work_unit_id="fixture:window_000",
        work_unit_index=0,
        source_worker_receipt=worker_receipt,
        producer_commit="a" * 40,
        destination=tmp_path / "partition",
        compute_workers=1,
        source_compute_block_bytes=512,
        receipt_unit_rows=1024,
    )
    payload = receipt["payload"]
    # Declared invariant fields only: execution and producer commit may change.
    invariants = {
        name: payload[name]
        for name in (
            "kind",
            "local_row_count",
            "source_run_path",
            "source_dense_worker",
            "source_dense_verification",
            "component_registry",
            "quality_profile",
            "quality_policy",
            "arrays",
            "array_document_digest",
        )
    }

    assert payload["quality_policy"]["policy_digest"] == GOLDEN_POLICY_DIGEST
    assert payload["quality_profile"]["profile_digest"] == GOLDEN_PROFILE_DIGEST
    assert payload["array_document_digest"] == GOLDEN_PARTITION_ARRAY_DOCUMENT_DIGEST
    assert canonical_json_sha256(invariants) == GOLDEN_PARTITION_INVARIANT_DIGEST


@pytest.mark.parametrize("version", (2, 3))
def test_frozen_persisted_quality_manifests_keep_validating(version: int) -> None:
    manifest = json.loads(
        (FROZEN_DIR / f"quality_run_manifest_v{version}.json").read_text(
            encoding="utf-8"
        )
    )
    payload = manifest["payload"]
    profile = payload["logical_schema"]["profile"]

    assert manifest["schema_version"] == version
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    assert payload["policy"]["policy_digest"] == GOLDEN_POLICY_DIGEST
    assert profile["profile_digest"] == GOLDEN_PROFILE_DIGEST
    assert payload["logical_content"]["document"]["profile_digest"] == (
        GOLDEN_PROFILE_DIGEST
    )
    assert (
        canonical_json_sha256(payload["logical_schema"]["array_contracts"])
        == GOLDEN_ARRAY_CONTRACT_CATALOGUE_DIGEST
    )
    assert payload["logical_content"]["digest"] == (
        GOLDEN_FROZEN_LOGICAL_CONTENT_DIGESTS[version]
    )
    assert payload["logical_content"]["digest"] == canonical_json_sha256(
        payload["logical_content"]["document"]
    )


def test_frozen_manifest_refuses_a_one_character_policy_edit() -> None:
    manifest = json.loads(
        (FROZEN_DIR / "quality_run_manifest_v2.json").read_text(encoding="utf-8")
    )
    manifest["payload"]["policy"]["automatic_pixel_mutation"] = "forbiddeN"
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])

    assert validate_subject_mask_quality_run_manifest(manifest) != ()
