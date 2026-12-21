"""Preservation golden for bundle v5 in its production shape.

``bundle_v5.json`` freezes a v5 bundle built from legacy cores.  Production
v5 bundles bind coordinate cores (raw and refined core manifest v5), a
raw-bound quality member (quality manifest v4) and a composable presentation
cache (cache manifest v3), so their cross-binding also carries the
coordinate contract.  ``bundle_v5_coordinate_raw_bound.json`` was produced by
a real recording publication on branch head ``ddb3b54be`` (the commit that
introduced bundle v6, before any of its follow-up changes touched a code
path), and that unmodified tree reproduces every assertion below.  Change it
only through an explicit, versioned compatibility decision.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import fisheye.shared.zarr.subject_mask_bundle_publication as bundle_publication
from fisheye.shared.zarr.manifest_digest import (
    canonical_json_bytes,
    canonical_json_sha256,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    build_subject_mask_bundle_manifest,
    validate_subject_mask_bundle_manifest,
)

FROZEN = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "subject_mask_bundle_preservation"
    / "bundle_v5_coordinate_raw_bound.json"
)
# sha256 of canonical_json_bytes(manifest), its payload digest, and
# canonical_json_sha256 of its cross_binding.
GOLDEN_MANIFEST_BYTES_SHA256 = (
    "452e789d89f8600c21bbcec6c1e44f0cac8da87e00602f004beb40bda544c8c1"
)
GOLDEN_PAYLOAD_DIGEST = (
    "a598ef71c28343a03c4f8e42dded5c98da4e28f07cdf92dd3b0a35bcbc44875a"
)
GOLDEN_CROSS_BINDING_DIGEST = (
    "e4aa76892e87e2454bd191e16600eae1600016a0b7f49cb7e95f1ee701648fb9"
)


def _frozen() -> dict[str, Any]:
    return json.loads(FROZEN.read_text(encoding="utf-8"))


def test_frozen_shape_is_the_production_shape() -> None:
    document = _frozen()
    manifest = document["bundle_manifest"]
    assert manifest["schema_version"] == 5
    assert {
        role: value["schema_version"]
        for role, value in document["member_manifests"].items()
    } == {"raw": 5, "refined": 5, "quality": 4, "presentation_cache": 3}
    cross_binding = manifest["payload"]["cross_binding"]
    assert "coordinate_contract" in cross_binding
    assert cross_binding["quality_raw_source"]["refined_raw_core_bound"] is True


def test_frozen_manifest_bytes_and_validation_are_preserved() -> None:
    manifest = _frozen()["bundle_manifest"]
    assert (
        hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
        == GOLDEN_MANIFEST_BYTES_SHA256
    )
    assert manifest["payload_digest"] == GOLDEN_PAYLOAD_DIGEST
    assert (
        canonical_json_sha256(manifest["payload"]["cross_binding"])
        == GOLDEN_CROSS_BINDING_DIGEST
    )
    assert validate_subject_mask_bundle_manifest(manifest) == ()


def test_cross_binding_and_builder_reproduce_frozen_bytes() -> None:
    document = _frozen()
    manifest = document["bundle_manifest"]
    payload = manifest["payload"]
    members = document["member_manifests"]
    cross_binding = bundle_publication._bundle_cross_binding(  # noqa: SLF001
        raw_manifest=members["raw"],
        refined_manifest=members["refined"],
        quality_manifest=members["quality"],
        refined_run_id=payload["members"]["refined"]["run_id"],
        cache_manifest=members["presentation_cache"],
        schema_version=5,
    )
    assert cross_binding == payload["cross_binding"]
    rebuilt = build_subject_mask_bundle_manifest(
        bundle_id=payload["bundle_id"],
        recording_identity=payload["recording_identity"],
        members=payload["members"],
        cross_binding=cross_binding,
        import_receipt_digests=payload["import_receipt_digests"],
        metadata_digest=payload["publication"]["metadata_digest"],
        schema_version=5,
    )
    assert canonical_json_bytes(rebuilt) == canonical_json_bytes(manifest)


def test_member_references_reproduce_frozen_members() -> None:
    document = _frozen()
    for role, reference in document["bundle_manifest"]["payload"]["members"].items():
        assert (
            bundle_publication._member_reference(  # noqa: SLF001
                role=role,
                family=reference["family"],
                run_id=reference["run_id"],
                manifest=document["member_manifests"][role],
            )
            == reference
        )
