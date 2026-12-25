"""Component-generic verdict records of a named subject-mask quality run.

Also pins the eye-verdict record (schema v2) the eye-angle gate seals: the
component-generic API must leave its bytes exactly as they are.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    SubjectV1LrEyePairConnectivityQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_verdicts import (
    build_subject_mask_quality_eye_verdict_record,
    resolve_subject_mask_quality_eye_verdicts,
    validate_live_subject_mask_quality_eye_verdict_record,
    validate_subject_mask_quality_eye_verdict_record,
)
from tests.unit.fisheye import test_subject_mask_quality_body_containment as body
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

RUN = "quality_verdicts_001"

# The eye-verdict record fields that do not depend on where or when the
# fixture was published (manifest digests carry publication paths and are
# re-derived below instead).
GOLDEN_EYE_RECORD_STABLE_FIELDS = {
    "schema_id": "palette.subject_mask_quality_eye_verdict_record",
    "schema_version": 2,
    "run_name": RUN,
    "run_path": f"subject_mask_quality_runs/{RUN}",
    "run_completion_status": "complete",
    "manifest_schema_version": 2,
    "profile_id": "subject_v1_lr_eye_pair_connectivity_observation_local",
    "profile_version": 1,
    "profile_digest": "ef1cd4a74d12d89875202435fe1609a37ddf8597c95d1917f01b2a7c39c43397",
    "policy_digest": "00f38496bb11f31ec84eb2df45781c260ef0a698459332abf12f279c5bffc345",
    "raw_source": None,
    "row_count": 4,
    "component_labels": ["subject_body", "eye_left", "eye_right", "swim_bladder"],
    "eye_component_columns": {"eye_left": 1, "eye_right": 2},
    "arrays": {
        "proposed_component_usable": {
            "shape": [4, 4],
            "dtype": "bool",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "aba1cd38bbcf9cc96d56c0fcd17b9c9d7db3073e8dffede7918500da32f92330",
        },
        "instance_key": {
            "shape": [4],
            "dtype": "uint64",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "82984661133dca6209847ea4e962bfef00fbe5515b6da6dd56686dfb8a2c9742",
        },
        "source_acquisition_frame_index": {
            "shape": [4],
            "dtype": "int64",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "de2d8c6eb853dba0d58a47dfa57fdfdb14d9b66480736121877203a13e1cbfd2",
        },
        "source_mask_row_ids": {
            "shape": [4],
            "dtype": "int64",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "a1e03200f1f82ad2c1cec8795c271aaecf98f5aa2d151d2229ec5fa0c177cf77",
        },
    },
    "eye_unusable_row_counts": {
        "eye_left": 1,
        "eye_right": 1,
        "either_eye": 1,
        "both_eyes": 1,
    },
    "validation": (
        "validate_subject_mask_quality_publication: manifest envelope, decoded array "
        "digests, refined and raw source manifests, direct and consolidated metadata, "
        "physical storage plan"
    ),
    "refined_source_arrays_verified": [
        "instance_key",
        "source_crop_row_ids",
        "source_acquisition_frame_index",
        "frame_row_offsets",
        "available_channels",
    ],
    "refined_dense_digest_comparison": {
        "quality_source_digest_algorithm": "sha256_c_contiguous_bytes_v1",
        "quality_source_digest": (
            "a391aee238632d69d6ae885c2aab4b20f8432d8fae86aafaf652c1966c0efabf"
        ),
        "refined_manifest_digest_algorithm": "sha256_c_contiguous_bytes_v1",
        "refined_manifest_digest": (
            "a391aee238632d69d6ae885c2aab4b20f8432d8fae86aafaf652c1966c0efabf"
        ),
        "outcome": "equal",
        "masks_roi_rehashed": False,
    },
}


def _quality_fixture(tmp_path: Path, policy: Any) -> tuple[Any, Any, Any]:
    """(recording root, quality publication, refined publication)."""

    refined = rb._publish_refined(tmp_path / "recordings")  # noqa: SLF001
    quality = body._publish(tmp_path, refined, RUN, policy)  # noqa: SLF001
    root = zarr.open_group(str(refined.output_path), mode="r", use_consolidated=False)
    return root, quality, refined


def test_eye_verdict_record_bytes_are_pinned(tmp_path: Path) -> None:
    root, quality, _refined = _quality_fixture(
        tmp_path, SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    record = build_subject_mask_quality_eye_verdict_record(
        root, RUN, quality_store=quality.output_path
    )
    quality_group = zarr.open_group(
        str(quality.output_path / "subject_mask_quality_runs" / RUN),
        mode="r",
        use_consolidated=False,
    )
    quality_manifest = dict(quality_group.attrs["run_manifest"])
    refined_manifest = dict(
        root["refined_subject_masks_runs/refined_001"].attrs[
            SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE
        ]
    )
    expected_body = {
        **GOLDEN_EYE_RECORD_STABLE_FIELDS,
        "manifest_payload_digest": quality_manifest["payload_digest"],
        "manifest_sha256": canonical_json_sha256(quality_manifest),
        "refined_source": {
            "run_name": "refined_001",
            "run_path": "refined_subject_masks_runs/refined_001",
            "manifest_sha256": canonical_json_sha256(refined_manifest),
            "manifest_payload_digest": refined_manifest["payload_digest"],
        },
        "quality_store": str(quality.output_path.resolve()),
    }
    assert {key: value for key, value in record.items() if key != "record_sha256"} == (
        expected_body
    )
    # Field order is part of the record bytes the gate seals.
    assert list(record) == [
        "schema_id",
        "schema_version",
        "run_name",
        "run_path",
        "run_completion_status",
        "manifest_schema_version",
        "manifest_payload_digest",
        "manifest_sha256",
        "profile_id",
        "profile_version",
        "profile_digest",
        "policy_digest",
        "refined_source",
        "raw_source",
        "row_count",
        "component_labels",
        "eye_component_columns",
        "arrays",
        "eye_unusable_row_counts",
        "validation",
        "quality_store",
        "refined_source_arrays_verified",
        "refined_dense_digest_comparison",
        "record_sha256",
    ]
    assert record["record_sha256"] == canonical_json_sha256(expected_body)
    assert validate_subject_mask_quality_eye_verdict_record(record) == record
    assert validate_live_subject_mask_quality_eye_verdict_record(root, record) == record
    reopened = resolve_subject_mask_quality_eye_verdicts(
        root, RUN, sealed_record=record, quality_store=quality.output_path
    )
    assert reopened.record == record
    assert reopened.eye_usable(0, 4).tolist() == [
        [True, True],
        [False, False],
        [True, True],
        [True, True],
    ]
