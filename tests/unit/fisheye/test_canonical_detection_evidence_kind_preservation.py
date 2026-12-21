"""Preservation tests for the canonical detection run-manifest evidence kinds.

The golden digests below were captured from the code at a15b81cce, before the
additive ``acquisition_live_detection`` kind existed.  Existing native (v2,
v3) and legacy (v1, v3) manifests built from the same fixed inputs must keep
byte-identical payload digests, and every reader that switches on the
evidence kind must keep its historical answer for the historical kinds.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from fisheye.detection.clipped_native_binding import (
    ClippedDetectionArtifactMember,
    bind_clipped_detection_artifacts,
)
from fisheye.detection.native_canonical_candidate import (
    write_native_clipped_detection_candidate,
)
from fisheye.shared.zarr.canonical_detection_manifest import (
    CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID,
    build_canonical_detection_run_manifest,
    build_coordinate_canonical_detection_run_manifest,
    validate_canonical_detection_run_manifest,
)
from fisheye.shared.zarr.canonical_detection_shadow import (
    canonical_detection_metadata_declaration_maps,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256


RECORDING = "recording:evidence-kind-preservation"

# Captured at a15b81cce (pre-change).  Do not regenerate to make a test pass.
GOLDEN_NATIVE_V2 = "4da77850c2dbd28f9c4a3207718934205c007756a52dd94b17d2c24c07c822b4"
GOLDEN_NATIVE_V3 = "3199e36ea6369072eb1559c712856f8d89be357d36d49b552687f7a5a2812f48"
GOLDEN_LEGACY_V1 = "dd289f95faf2ab33bf188ce93cdfe71b416feef58c93372123985b3640b165bd"
GOLDEN_LEGACY_V3 = "e09462d652b053bdb81685827ee0fe86bec7324d09ea592476a32d656130f36b"
GOLDEN_LOGICAL_CONTENT = "7239ba2bc948b01bd40078446ae458a5f877b95b473284024a9f421e9c74f1bf"


def _bound():
    counts = np.asarray([1, 0, 2], dtype=np.int32)
    member = ClippedDetectionArtifactMember(
        work_unit_id="clip_work_0",
        artifact_run_id="artifact_0",
        clip_id="clip_000000",
        clip_index=0,
        camera_serial="2010093",
        source_width=640,
        source_height=480,
        artifact_manifest_sha256="a" * 64,
        run_group_tree_sha256="b" * 64,
        parent_frame_indices=np.arange(3, dtype=np.int64),
        frame_indices=np.asarray([0, 2, 2], dtype=np.int32),
        bbox_norm_coords=np.asarray(
            [
                [0.25, 0.25, 0.1, 0.1],
                [0.75, 0.75, 0.1, 0.1],
                [0.5, 0.5, 0.2, 0.2],
            ],
            dtype=np.float64,
        ),
        scores=np.asarray([0.9, 0.8, 0.4], dtype=np.float32),
        class_ids=np.asarray([0, 0, 0], dtype=np.int32),
        artifact_row_id=np.arange(3, dtype=np.uint64),
        frame_counts=counts,
        n_detections=counts.copy(),
    )
    return bind_clipped_detection_artifacts(
        [member],
        recording_identity=RECORDING,
        n_frames=3,
        source_width=640,
        source_height=480,
    )


def _provenance() -> dict[str, object]:
    return {
        "schema": "palette.run_provenance.v1",
        "git_sha": "4" * 40,
        "config_hash": "5" * 64,
        "params": {"conf_threshold": 0.5},
        "input_run_ids": {},
        "input_artifacts": [{"role": "detect_model", "sha256": "3" * 64}],
        "command": "fisheye.detection.clipped_native_binding",
        "fisheye_version": None,
    }


def _candidate(tmp_path: Path, *, v3: bool):
    return write_native_clipped_detection_candidate(
        _bound(),
        destination=tmp_path / ("native-v3.zarr" if v3 else "native-v2.zarr"),
        run_id="detect_native_preservation",
        recording_identity=RECORDING,
        producer_id="fisheye.detection.detect_yolo",
        producer_version="e3936b9a",
        source_frame_authority={
            "record_ref": "/analysis/acquisition_camera_frames/2010093@acquisition_camera_frame",
            "record_sha256": "1" * 64,
        },
        source_pixel_authority={
            "record_ref": "/analysis/acquisition_camera_frames/2010093@acquisition_camera_frame",
            "record_sha256": "1" * 64,
        },
        model_artifact_sha256="3" * 64,
        run_provenance=_provenance(),
        coordinate_catalog=v3,
        publication_selector_eligible=v3,
    )


def _legacy_evidence(arrays_digest_source) -> dict[str, object]:
    arrays: dict[str, object] = {}
    for path in ("frame_indices", "bbox_norm_coords", "scores", "class_ids"):
        arrays[path] = {
            "shape": [3] if path != "bbox_norm_coords" else [3, 4],
            "dtype": "float64" if path == "bbox_norm_coords" else "int32",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "9" * 64,
        }
    return {
        "schema_id": CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID,
        "schema_version": 1,
        "source_open_mode": "read_only_direct_metadata",
        "source_group_path": "/fixture/recording_analysis.zarr/detect_runs/detect_legacy",
        "source_run_id": "detect_legacy",
        "recording_identity": RECORDING,
        "source_group_metadata_sha256": "8" * 64,
        "source_arrays_digest_algorithm": "sha256_canonical_json_v1",
        "source_arrays_digest": canonical_json_sha256(arrays),
        "source_arrays": arrays,
        "conversion": "legacy_sparse_detection_to_canonical_detection_v1",
    }


def _legacy_manifests(candidate):
    direct, consolidated = canonical_detection_metadata_declaration_maps(
        candidate.output_path,
        run_id=candidate.run_id,
        plans=candidate.plans,
    )
    evidence = _legacy_evidence(candidate)
    common = dict(
        run_id="detect_legacy_successor",
        dimensions=_bound().dimensions,
        storage_plan=candidate.plans,
        arrays=candidate.arrays,
        source_evidence=evidence,
        direct_metadata_declarations=direct,
        consolidated_metadata_declarations=consolidated,
    )
    v1 = build_canonical_detection_run_manifest(**common, selector_eligible=False)
    v3 = build_coordinate_canonical_detection_run_manifest(
        **common,
        source_evidence_kind="legacy_conversion",
        selector_eligible=True,
    )
    return v1, v3


def test_existing_manifest_digests_are_byte_identical(tmp_path: Path) -> None:
    native_v2 = _candidate(tmp_path, v3=False)
    native_v3 = _candidate(tmp_path, v3=True)
    legacy_v1, legacy_v3 = _legacy_manifests(native_v2)

    observed = {
        "native_v2": native_v2.manifest["payload_digest"],
        "native_v3": native_v3.manifest["payload_digest"],
        "legacy_v1": legacy_v1["payload_digest"],
        "legacy_v3": legacy_v3["payload_digest"],
        "logical": native_v2.manifest["payload"]["logical_content"]["digest"],
    }
    assert observed == {
        "native_v2": GOLDEN_NATIVE_V2,
        "native_v3": GOLDEN_NATIVE_V3,
        "legacy_v1": GOLDEN_LEGACY_V1,
        "legacy_v3": GOLDEN_LEGACY_V3,
        "logical": GOLDEN_LOGICAL_CONTENT,
    }
    for manifest in (native_v2.manifest, native_v3.manifest, legacy_v1, legacy_v3):
        assert validate_canonical_detection_run_manifest(manifest) == ()


def test_unknown_evidence_kind_is_still_rejected(tmp_path: Path) -> None:
    native_v3 = _candidate(tmp_path, v3=True)
    for kind in ("unknown_kind", "native_detector", "", None):
        tampered = copy.deepcopy(dict(native_v3.manifest))
        tampered["payload"]["source_evidence_kind"] = kind
        tampered["payload_digest"] = canonical_json_sha256(tampered["payload"])
        assert "canonical v3 source_evidence_kind mismatch" in (
            validate_canonical_detection_run_manifest(tampered)
        )
    direct, consolidated = canonical_detection_metadata_declaration_maps(
        native_v3.output_path,
        run_id=native_v3.run_id,
        plans=native_v3.plans,
    )
    with pytest.raises(ValueError, match="source_evidence_kind must be"):
        build_coordinate_canonical_detection_run_manifest(
            run_id="detect_bad_kind",
            dimensions=_bound().dimensions,
            storage_plan=native_v3.plans,
            arrays=native_v3.arrays,
            source_evidence=native_v3.manifest["payload"]["source_evidence"],
            source_evidence_kind="unknown_kind",
            direct_metadata_declarations=direct,
            consolidated_metadata_declarations=consolidated,
        )


def test_native_evidence_cannot_masquerade_under_another_kind(
    tmp_path: Path,
) -> None:
    native_v3 = _candidate(tmp_path, v3=True)
    tampered = copy.deepcopy(dict(native_v3.manifest))
    tampered["payload"]["source_evidence_kind"] = "legacy_conversion"
    tampered["payload_digest"] = canonical_json_sha256(tampered["payload"])
    errors = validate_canonical_detection_run_manifest(tampered)
    assert any("legacy source evidence" in error for error in errors)


# --- Readers that switch on source_evidence_kind --------------------------
#
# Inventory (a15b81cce): canonical_detection_manifest (builders + validator),
# shared/subject_position_detection_source (_require_manifest_binding),
# shared/zarr/canonical_detection_activation (legacy-successor lineage),
# shared/zarr/detection_snapshot_publication (legacy-successor comparison
# and activation), utils/finalize_crimson_canonical_v3_companion (native-only
# benchmark companion), and the canonical_detection_shadow writer.


def _position_manifest(kind: str) -> dict[str, object]:
    return {
        "schema_version": 3,
        "payload_digest": "a" * 64,
        "payload": {
            "run_id": "canonical_v1",
            "source_evidence_kind": kind,
            "publication": {
                "completion_status": "complete",
                "stage_selector_eligible": True,
                "metadata_state": "direct_and_consolidated_validated",
                "metadata_declarations_digest": "b" * 64,
            },
            "logical_content": {"digest": "c" * 64},
        },
    }


@pytest.mark.parametrize("kind", ["legacy_conversion", "native_detection"])
def test_subject_position_reader_keeps_historical_kinds(kind: str) -> None:
    from fisheye.shared import subject_position_detection_source as source

    observed, evidence = source._require_manifest_binding(  # noqa: SLF001
        _position_manifest(kind), run_path="detect_runs/canonical_v1"
    )
    assert observed == kind
    assert evidence["manifest_digest"] == "a" * 64


def test_subject_position_reader_still_rejects_unknown_kinds() -> None:
    from fisheye.shared import subject_position_detection_source as source

    with pytest.raises(Exception, match="source_evidence_kind is unsupported"):
        source._require_manifest_binding(  # noqa: SLF001
            _position_manifest("unknown_kind"), run_path="detect_runs/canonical_v1"
        )


def test_native_v3_run_is_never_a_legacy_successor(tmp_path: Path) -> None:
    import zarr

    from fisheye.shared.zarr.canonical_detection_activation import (
        canonical_detection_lineage_equivalent_runs,
    )

    native_v3 = _candidate(tmp_path, v3=True)
    archive = tmp_path / "lineage.zarr"
    root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    root.attrs["recording_id"] = RECORDING
    family = root.create_group("detect_runs")
    run = family.create_group(native_v3.run_id)
    run.attrs.update(
        {
            "run_manifest": dict(native_v3.manifest),
            "stage_selector_eligible": True,
            "palette_run_completion_status": "complete",
            "production_selector_activation": "complete",
        }
    )
    assert canonical_detection_lineage_equivalent_runs(
        archive, native_v3.run_id
    ) == frozenset({native_v3.run_id})
