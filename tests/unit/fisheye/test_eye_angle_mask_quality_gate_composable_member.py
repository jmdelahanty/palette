"""The eye-mask quality gate over a refined member with per-row-unit identity.

Production refined members declare ``masks_roi`` in per-256-row units
(``sha256_c_contiguous_global_row_units_v1``), and the refined-member quality
driver now seals a composable source over them.  This module runs that path
end to end on the gate module's synthetic recording (``gate.build_e2e_source``)
whose refined member is replaced by one published with the core publisher's
production composable mode (``PRODUCTION_COMPOSABLE`` with a receipt-bound
final-layout unit package), so its ``run_manifest`` is a real composable core
manifest that the driver's own core-publication validation admits.

Everything after the member's publication is unpatched production code: the
quality driver's ``apply`` (git identity pinned, as in the gate module), its
``import --apply``, the eye-angle writer (v6 and v7), the materializer and
runtime verification.  The old-form run (whole-array source) is made by the
driver with the composable seal turned off, as the driver's import test does.
The forged composable run removes the publisher's own binding check, as the
driver test does, to obtain a run the publisher would refuse.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pytest
import zarr

from fisheye.analysis import eye_angle_analysis as eye_writer
from fisheye.shared.subject_mask_attempt import (
    build_subject_mask_attempt,
    build_subject_mask_scientific_identity,
)
from fisheye.shared.subject_mask_worker_receipt import (
    RAW_SUBJECT_MASK_WORKER_OUTPUT_PATHS,
    REFINED_SUBJECT_MASK_WORKER_OUTPUT_PATHS,
    build_recording_subject_mask_source_receipt,
    build_subject_mask_worker_semantic_receipt,
)
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SubjectMaskCoreValidationMode,
    publish_selector_ineligible_subject_mask_core_snapshot,
)
from fisheye.shared.zarr.subject_mask_final_layout_units import (
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS,
    build_subject_mask_final_layout_unit_package,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
)
from fisheye.shared.zarr.subject_mask_quality_verdicts import (
    QUALITY_STORE_RECORDING_ARCHIVE,
    REFINED_DENSE_DIGEST_EQUAL,
    build_subject_mask_quality_eye_verdict_record,
    validate_live_subject_mask_quality_eye_verdict_record,
    validate_subject_mask_quality_eye_verdict_record,
)
from fisheye.shared.zarr.subject_mask_schema import (
    RAW_SUBJECT_MASK_UINT8_SCHEMA_V1,
    REFINED_SUBJECT_MASK_CORE_SCHEMA_V1,
    SubjectMaskComponentRegistry,
    SubjectMaskDimensions,
    derive_subject_mask_metrics,
)
from fisheye.shared.zarr.subject_mask_validation_receipt import (
    subject_mask_array_unit_document,
)
from tests.unit.fisheye import test_eye_angle_mask_quality_gate as gate
from tests.unit.fisheye import test_eye_angle_materializer as tm
from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6
from tests.unit.fisheye import test_eye_angle_method_v7 as tv7
from tests.unit.fisheye import test_subject_mask_core_publication as core

V6, V7 = gate.V6, gate.V7
ROWS = gate.ROWS
REFINED_RUN = gate.REFINED_RUN
RUN = gate.E2E_QUALITY_RUN
RUN_PATH = gate.QUALITY_RUN_PATH
FORGED_RUN = "quality_conn_forged_001"
RULES_DIFFER = "cannot be shown to be the refined member's without re-hashing"
REMAKE_GENERAL = (
    "Make the quality run again with a producer that seals the refined member's "
    "own digest rule."
)
REMAKE_DRIVER = (
    "re-make it with the current driver (publish_refined_member_quality) under a "
    "new run name"
)
RULES_DIFFER_REMAKE = RULES_DIFFER + ".*re-make it with the current driver"
DIGESTS_DIFFER = "masks_roi digest.*differs from the refined"
_NARROW = gate._NARROW
_no_registry = gate._no_registry


# ---------------------------------------------------------------------------
# A refined core member with per-row-unit (composable) masks_roi identity,
# published by the core publisher's production composable mode over the gate
# module's 11-row end-to-end masks.  The source documents follow
# test_subject_mask_core_publication._recording_documents, sized to this
# member (rows, ROI and frame window).
# ---------------------------------------------------------------------------


def _array_reference(value: np.ndarray) -> dict[str, Any]:
    return {
        "shape": [int(item) for item in value.shape],
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest(),
    }


def _partition_contract(rows: int, frames: int) -> dict[str, Any]:
    contract = copy.deepcopy(core._collection_partition_contract())
    payload = contract["payload"]
    payload["frame_window"]["end_frame_exclusive"] = frames
    payload["frame_window"]["frame_count"] = frames
    payload["crop_rows"].update(stop=rows, count=rows, source_crop_total_rows=rows)
    contract["payload_digest"] = canonical_json_sha256(payload)
    return contract


def _source_documents(
    kind: str,
    arrays: dict[str, np.ndarray],
    dimensions: SubjectMaskDimensions,
    components: SubjectMaskComponentRegistry,
    *,
    producer_evidence: dict[str, Any] | None = None,
    producer_run_path: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    raw = kind == "raw_probability_uint8"
    rows, height, width = dimensions.n_rois, dimensions.roi_height, dimensions.roi_width
    stage = "raw_subject_mask" if raw else "refined_subject_mask"
    schema = RAW_SUBJECT_MASK_UINT8_SCHEMA_V1 if raw else REFINED_SUBJECT_MASK_CORE_SCHEMA_V1
    worker_paths = (
        RAW_SUBJECT_MASK_WORKER_OUTPUT_PATHS if raw else REFINED_SUBJECT_MASK_WORKER_OUTPUT_PATHS
    )
    worker_path = (
        "subject_mask_shard_runs/worker_001" if raw else "refined_subject_masks_runs/worker_001"
    )
    source_path = (
        "subject_mask_shard_collections/recording_001"
        if raw
        else "refined_subject_mask_shard_collections/recording_001"
    )
    if raw:
        crop_manifest = core._coordinate_crop_manifest()
        science = build_subject_mask_scientific_identity(
            stage_kind=stage,
            model={
                "artifact_role": "subject_mask_checkpoint",
                "artifact_sha256": "a" * 64,
                "artifact_size_bytes": 1024,
                "registry_set_id": "pytest_models",
                "registry_run_id": "pytest_raw",
                "label_schema_id": "pytest_subject_masks",
            },
            crop={
                "run_id": "crop_coordinate_shadow",
                "run_group_path": "crop_runs/crop_coordinate_shadow",
                "run_manifest": {
                    "schema_id": crop_manifest["schema_id"],
                    "schema_version": crop_manifest["schema_version"],
                    "payload_digest": crop_manifest["payload_digest"],
                },
                "storage_mode": "geometry_only",
                "roi_shape_hw": [height, width],
                "roi_coordinates_full": _array_reference(
                    arrays["source_crop_xywh"][:, :2].astype(np.int32)
                ),
                "source_collection_id": "pytest_collection",
                "source_clip_id": "whole_recording",
                "source_clip_index": 0,
                "source_work_unit_id": "pytest_collection:whole_recording",
                "source_shard_id": "whole_recording",
                "collection_partition_contract": _partition_contract(
                    rows, dimensions.n_frames
                ),
            },
            pixels={
                "profile": "pytest_pixels",
                "decoded_shape": [rows, height, width],
                "decoded_dtype": "uint8",
                "decoded_order": "C",
                "decoded_pixels_sha256": "b" * 64,
                "declared_pixels_sha256": "b" * 64,
                "cache_key": "pytest_cache",
                "pixel_materialization_id": "pytest_pixels",
                "pixel_contract": {"schema": "palette_roi_pixel_contract_v1"},
                "work_package_role": "complete_collection_partition",
            },
            row_identity={
                "row_count": rows,
                "arrays": {
                    name: _array_reference(arrays[name])
                    for name in (
                        "source_crop_row_ids",
                        "instance_key",
                        "source_acquisition_frame_index",
                    )
                },
            },
            inference_contract={
                "segmenter": "unet",
                "label_schema_id": "pytest_subject_masks",
                "mask_labels": list(components.labels),
                "model_input_transform": {
                    "name": "identity",
                    "native_shape_hw": [height, width],
                    "model_shape_hw": [height, width],
                    "pad_top": 0,
                    "pad_bottom": 0,
                    "pad_left": 0,
                    "pad_right": 0,
                    "coordinate_mapping": "native_xy = model_xy - [pad_left, pad_top]",
                },
                "probability_semantics": "sigmoid_multilabel_logits",
                "probability_dtype": "uint8",
                "probability_encoding": "linear_uint8_0_255",
                "mask_probability_threshold": 0.5,
                "overlap_policy": "independent_sigmoid",
            },
        )
    else:
        assert producer_evidence is not None
        raw_worker = producer_evidence["workers"][0]
        raw_receipt = raw_worker["worker_receipt"]
        input_binding = {
            "run_path": raw_worker["run_path"],
            "run_manifest": None,
            "scientific_identity_digest": raw_worker["scientific_identity_digest"],
            "worker_semantic_receipt_binding": {
                "schema_id": raw_receipt["schema_id"],
                "schema_version": raw_receipt["schema_version"],
                "payload_digest": raw_receipt["payload_digest"],
                "relative_path": "pytest/raw_worker_semantic_receipt.json",
                "document_sha256": canonical_json_sha256(raw_receipt),
                "storage": "strict_json_sidecar_v1",
            },
        }
        method = "smart_finalize_subject_masks_v1"
        science = build_subject_mask_scientific_identity(
            stage_kind=stage,
            model={
                "role": "deterministic_refinement_policy",
                "method": method,
                "source_input_binding": input_binding,
            },
            crop={
                "run_id": "crop_coordinate_shadow",
                "source_crop_snapshot": {},
                "roi_shape_hw": [height, width],
            },
            pixels={
                "semantic_input": "raw_subject_mask_surface",
                "surface_kind": "probability",
                "surface_path": "mask_probs_roi",
                "probability_encoding": "linear_uint8_0_255",
                "source_input_binding": input_binding,
            },
            row_identity={
                "row_count": rows,
                "arrays": {
                    name: _array_reference(arrays[name])
                    for name in (
                        "source_crop_row_ids",
                        "instance_key",
                        "source_acquisition_frame_index",
                        "source_crop_xywh",
                        "available_channels",
                    )
                },
            },
            inference_contract={
                "method": method,
                "finalization_semantics": "smart_probability_to_refined_candidate",
                "output_component_order": list(components.labels),
                "component_sources_and_policies": {
                    label: {"source": "pytest"} for label in components.labels
                },
                "eye_assignment_contract": None,
                "authoritative_output": "dense_uint8_masks_roi",
                "derived_cache_policy": "bitpacked_rle_metrics_contours_non_authoritative",
            },
        )
    attempt = build_subject_mask_attempt(
        scientific_identity=science,
        run_path=worker_path,
        attempt_id=str(uuid5(NAMESPACE_URL, f"pytest:{kind}")),
    )
    receipt = build_subject_mask_worker_semantic_receipt(
        stage_kind=stage,
        run_path=worker_path,
        scientific_identity=science,
        attempt=attempt,
        scope={"recording": "crop_manifest_test"},
        row_count=rows,
        array_document=subject_mask_array_unit_document(
            {path: arrays[path] for path in worker_paths}, worker_paths, unit_rows=2
        ),
        required_paths=worker_paths,
        roi_aligned_paths=tuple(path for path in worker_paths if path != "available_channels"),
    )
    manifest, source_receipt = build_recording_subject_mask_source_receipt(
        kind=kind,
        stage_kind=stage,
        source_run_path=source_path,
        schema=schema,
        arrays=arrays,
        dimensions=dimensions,
        components=components,
        threshold=0.5 if raw else None,
        workers=(
            {
                "global_start_row": 0,
                "scientific_identity": science,
                "attempt": attempt,
                "receipt": receipt,
            },
        ),
        identity_unit_rows=2,
        expected_work_units=(
            {
                "work_unit_id": "pytest_collection:whole_recording",
                "work_unit_index": 0,
                "source_clip_id": "whole_recording",
                "source_clip_index": 0,
                "frame_start": 0,
                "frame_stop": dimensions.n_frames,
                "row_start": 0,
                "row_stop": rows,
            },
        ),
        source_producer_evidence=producer_evidence,
        source_producer_run_path=producer_run_path,
    )
    return manifest, source_receipt, source_path


def publish_composable_refined(root: Path, *, masks: np.ndarray | None = None, **_: Any):
    """Drop-in for ``gate.publish_refined``: the same member, composable identity."""

    if masks is None:
        masks = gate._e2e_masks()
    frames = gate.FRAMES
    components = SubjectMaskComponentRegistry(gate.SUBJECT_V1_LR_COMPONENTS)
    dimensions = SubjectMaskDimensions(
        n_frames=ROWS, n_rois=ROWS, n_channels=4, roi_height=gate.H, roi_width=gate.W
    )
    metrics = {
        f"metrics/{name}": value for name, value in derive_subject_mask_metrics(masks).items()
    }
    refined = {**gate._common(4, gate.KEYS, frames), **metrics, "masks_roi": masks}
    probabilities = masks * np.uint8(255)
    raw = {
        **gate._common(4, gate.KEYS, frames),
        **metrics,
        "mask_probs_roi": probabilities,
        "metrics/prob_max": np.max(
            probabilities.astype(np.float32) / np.float32(255.0), axis=(2, 3)
        ).astype(np.float32),
    }
    _raw_manifest, raw_receipt, raw_path = _source_documents(
        "raw_probability_uint8", raw, dimensions, components
    )
    source_manifest, receipt, source_path = _source_documents(
        "refined_dense_core",
        refined,
        dimensions,
        components,
        producer_evidence=raw_receipt["payload"]["producer_evidence"],
        producer_run_path=raw_path,
    )
    worker = receipt["payload"]["producer_evidence"]["workers"][0]
    package = root / "refined_final_layout_unit"
    build_subject_mask_final_layout_unit_package(
        source_array=masks,
        source_crop_row_ids=refined["source_crop_row_ids"],
        destination=package,
        kind="refined_dense_core",
        dimensions=dimensions,
        global_start_row=0,
        source_run_path=str(worker["run_path"]),
        worker_receipt_payload_digest=str(worker["worker_receipt_payload_digest"]),
        producer_commit="a" * 40,
        worker_array_validation_record=worker["worker_receipt"]["payload"]["arrays"][
            "masks_roi"
        ],
    )
    return publish_selector_ineligible_subject_mask_core_snapshot(
        refined,
        source_crop_arrays=gate._crop(gate.KEYS, frames),
        source_manifest=source_manifest,
        n_frames=ROWS,
        components=components,
        destination=root / f"{REFINED_RUN}.zarr",
        run_id=REFINED_RUN,
        kind="refined_dense_core",
        source_run_path=source_path,
        validation_mode=SubjectMaskCoreValidationMode.PRODUCTION_COMPOSABLE,
        source_validation_receipt=receipt,
        final_layout_unit_packages=(package,),
        require_complete_final_layout_units=True,
        created_by="pytest",
    )


def _old_form_driver(monkeypatch) -> None:
    """The driver as it was before the composable seal (the option off)."""

    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver

    real = driver.publish_selector_ineligible_subject_mask_quality_snapshot

    def old_publisher(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("seal_verified_composable_source")
        return real(*args, **kwargs)

    monkeypatch.setattr(
        driver, "publish_selector_ineligible_subject_mask_quality_snapshot", old_publisher
    )


def build_source(
    tmp_path: Path,
    monkeypatch,
    method: str,
    *,
    old_form: bool = False,
    forge: tuple[tuple[str, str], ...] = (),
):
    """``gate.build_e2e_source`` (driver apply, then ``import --apply``) over
    the composable member.  ``old_form`` makes the driver seal a whole-array
    source, as every driver run made before the composable seal does.
    ``forge`` lists (output run, output root directory name) of forged
    composable runs to publish right after the import, while the member is
    still the pristine core publication (the v7 fixture writer later adds
    fixture attributes to it, after which the driver's plan refuses it).
    Returns (recording, standalone store, {output run: forged publication})."""

    monkeypatch.setattr(gate, "publish_refined", publish_composable_refined)
    if old_form:
        _old_form_driver(monkeypatch)
    forged: dict[str, Any] = {}
    real_import = gate.import_e2e_quality_run

    def import_then_forge(tmp: Path, source: Path) -> None:
        real_import(tmp, source)
        for run, root_name in forge:
            forged[run] = publish_forged_composable_run(
                tmp, monkeypatch, source, output_run=run, output_root=tmp / root_name
            )

    monkeypatch.setattr(gate, "import_e2e_quality_run", import_then_forge)
    source, store = gate.build_e2e_source(tmp_path, monkeypatch, method, import_quality=True)
    zarr.consolidate_metadata(str(source))
    if forge:
        return source, store, forged
    return source, store


def _member(source: Path) -> zarr.Group:
    return zarr.open_group(
        str(source / "refined_subject_masks_runs" / REFINED_RUN), mode="r", use_consolidated=False
    )


def _member_declaration(source: Path) -> dict[str, Any]:
    manifest = dict(_member(source).attrs["run_manifest"])
    return dict(manifest["payload"]["logical_content"]["document"]["arrays"]["masks_roi"])


def _quality_snapshot(archive: Path, run: str = RUN) -> dict[str, Any]:
    group = zarr.open_group(
        str(archive / "subject_mask_quality_runs" / run), mode="r", use_consolidated=False
    )
    return dict(group.attrs["run_manifest"])


def _materialize(source: Path, tmp_path: Path, method: str, run_name: str, **extra: Any):
    return tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / f"scratch_{run_name}",
        run_name=run_name,
        eye_angle_method_version=method,
        mask_quality_run=extra.pop("mask_quality_run", RUN),
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **tmv6._MATERIALIZE_ARGS,
        **extra,
    )


def _plan(source: Path, tmp_path: Path, method: str, **extra: Any):
    from fisheye.analysis_workflows.materializers import eye_angles as mod

    return mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch_plan",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **tmv6._MATERIALIZE_ARGS,
        **extra,
    )


def _expected_comparison(source: Path) -> dict[str, Any]:
    digest = canonical_json_sha256(_member_declaration(source))
    return {
        "quality_source_digest_algorithm": SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
        "quality_source_digest": digest,
        "refined_manifest_digest_algorithm": SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
        "refined_manifest_digest": digest,
        "outcome": REFINED_DENSE_DIGEST_EQUAL,
        "masks_roi_rehashed": False,
    }


# ---------------------------------------------------------------------------
# (1) The new-form (composable) driver run gates v6 and v7, direct and
#     materialized, and verifies at runtime.
# ---------------------------------------------------------------------------


def test_fixture_member_is_a_per_row_unit_core_member(tmp_path, monkeypatch) -> None:
    source, store = build_source(tmp_path, monkeypatch, V6)
    declaration = _member_declaration(source)
    assert declaration["digest_algorithm"] == SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
    assert declaration["identity_unit_rows"] == SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS
    assert "sha256" not in declaration
    # The units are the member's own pixels.
    masks = np.asarray(_member(source)["masks_roi"][...])
    assert [unit["sha256"] for unit in declaration["units"]] == [sha256_array(masks)]
    np.testing.assert_array_equal(masks, gate._e2e_masks())
    # The driver sealed a composable source binding that declaration, in the
    # standalone store and (imported) in the recording.
    for archive in (store, source):
        manifest = _quality_snapshot(archive)
        snapshot = manifest["payload"]["source_refined_subject_mask_snapshot"]
        assert manifest["schema_version"] == 3
        assert snapshot["source_identity_kind"] == "composable_logical_arrays_v1"
        assert snapshot["source_array_logical_identities"]["masks_roi"] == declaration
        assert snapshot["dense_array_logical_identity_digest"] == canonical_json_sha256(
            declaration
        )


@pytest.mark.parametrize("method", [V6, V7])
def test_composable_driver_run_gates_direct_and_materialized_runs(
    tmp_path, monkeypatch, method
) -> None:
    source, _store = build_source(tmp_path, monkeypatch, method)
    plain = gate.run_writer(source, "eye_plain", method)
    gated = gate.run_writer(source, "eye_gated", method, "--mask-quality-run", RUN)
    attrs = dict(gated.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    assert attrs["stage_selector_eligible"] is False
    block = attrs["eye_angle_source_contracts"]["mask_quality"]
    assert block["admitted_recipe"] == [
        gate.CONNECTIVITY_ID,
        1,
        gate.CONNECTIVITY_POLICY_DIGEST,
    ]
    record = block["quality_run"]
    assert validate_subject_mask_quality_eye_verdict_record(record) == record
    assert record["quality_store"] == QUALITY_STORE_RECORDING_ARCHIVE
    assert record["run_path"] == RUN_PATH
    assert record["manifest_schema_version"] == 3
    assert record["raw_source"] is None
    comparison = record["refined_dense_digest_comparison"]
    assert comparison == _expected_comparison(source)
    assert comparison["quality_source_digest"] == comparison["refined_manifest_digest"]
    # The refined row-identity arrays the composable source binds by their
    # whole-array sha256 are re-hashed from the recording's member, as for a
    # whole-array source.
    assert record["refined_source_arrays_verified"] == list(_NARROW)

    # Fused row: both eyes gated, every mask-derived family NaN, row invalid;
    # the one-eye-empty row gates its left eye only.  Gated rows take the
    # keypoint body frame (the fallback bit) and every other row is the
    # ungated run's.
    gate._assert_fused_row_gated(gated)
    g = gate._decoded(gated)
    reasons = g["roi_qa/reason_codes"].astype(np.uint16)
    assert reasons[gate.E2E_EMPTY_LEFT] & gate.LEFT_BIT
    assert not reasons[gate.E2E_EMPTY_LEFT] & gate.RIGHT_BIT
    assert reasons[gate.E2E_FUSED] & gate.FALLBACK_BIT == gate.FALLBACK_BIT == 64
    counts = gate._assert_gated_rows_use_keypoint_frame(
        source, method, gated, plain, sorted([gate.E2E_FUSED, gate.E2E_EMPTY_LEFT])
    )
    assert sum(counts.values()) == 2

    # The materializer, plan then apply, from the recording's own run.
    plan = _plan(source, tmp_path, method, mask_quality_run=RUN)
    assert plan.mask_quality_store is None
    assert plan.mask_quality_physical_files == ()
    staged = {
        item.relative_path
        for item in plan.physical_files
        if item.relative_path.startswith("subject_mask_quality_runs/")
    }
    verdict_prefix = f"{RUN_PATH}/{eye_writer.SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY}/"
    assert "subject_mask_quality_runs/zarr.json" in staged
    assert f"{RUN_PATH}/zarr.json" in staged
    assert any(path.startswith(verdict_prefix) for path in staged)
    assert plan.source_contracts["mask_quality"]["quality_run"] == record
    result = _materialize(source, tmp_path, method, "eye_gated_m")
    assert result["status"] == "complete"
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    materialized = root["analysis/eye_angle_runs/eye_gated_m"]
    assert materialized.attrs["eye_angle_source_contracts"]["mask_quality"] == block
    m_out = gate._decoded(materialized)
    for name, values in g.items():
        np.testing.assert_array_equal(m_out[name], values, err_msg=name)
    gate._assert_fused_row_gated(materialized)

    # Runtime verification of both finished gated runs passes.
    zarr.consolidate_metadata(str(source))
    for run_name in ("eye_gated", "eye_gated_m"):
        verified = gate._verify_gated(source, run_name)
        assert verified.available is True, verified.reason
    live = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert validate_live_subject_mask_quality_eye_verdict_record(live, record) == record


def test_composable_standalone_store_and_imported_run_give_the_same_gate(
    tmp_path, monkeypatch
) -> None:
    source, store = build_source(tmp_path, monkeypatch, V6)
    imported = gate.run_writer(source, "eye_imported", V6, "--mask-quality-run", RUN)
    standalone = gate.run_writer(
        source,
        "eye_standalone",
        V6,
        "--mask-quality-run",
        RUN,
        "--mask-quality-store",
        str(store),
    )
    i_out, s_out = gate._decoded(imported), gate._decoded(standalone)
    for name, values in s_out.items():
        np.testing.assert_array_equal(i_out[name], values, err_msg=name)
    i_record = imported.attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"]
    s_record = standalone.attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"]
    assert s_record["quality_store"] == str(store.resolve())
    assert {key for key in i_record if i_record[key] != s_record[key]} == {
        "quality_store",
        "record_sha256",
    }
    assert s_record["refined_dense_digest_comparison"] == _expected_comparison(source)


def test_composable_member_narrow_array_changed_in_place_is_refused(
    tmp_path, monkeypatch
) -> None:
    """A row-identity array of the member rewritten after the quality run
    (its manifest untouched) is refused, as for a whole-array source."""

    source, _store = build_source(tmp_path, monkeypatch, V6)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    group = root[f"refined_subject_masks_runs/{REFINED_RUN}"]
    values = np.asarray(group["source_crop_row_ids"][:])
    group["source_crop_row_ids"][:] = values[::-1].copy()
    with pytest.raises(ValueError, match="source_crop_row_ids digest"):
        build_subject_mask_quality_eye_verdict_record(
            zarr.open_group(str(source), mode="r", use_consolidated=False), RUN
        )
    with pytest.raises(ValueError, match="source_crop_row_ids digest"):
        gate._resolve(source, V6, mask_quality_run=RUN)


def test_record_must_list_every_verified_refined_array(tmp_path, monkeypatch) -> None:
    """The admission re-hashes every refined row-identity array for either
    source kind; a resealed composable record listing fewer (the list a
    composable admission once sealed: none) is refused by the grammar."""

    source, _store = build_source(tmp_path, monkeypatch, V6)
    record = build_subject_mask_quality_eye_verdict_record(
        zarr.open_group(str(source), mode="r", use_consolidated=False), RUN
    )
    assert record["refined_source_arrays_verified"] == list(_NARROW)
    for listed in ([], list(_NARROW[:-1]), list(reversed(_NARROW))):
        body = {key: value for key, value in record.items() if key != "record_sha256"}
        body["refined_source_arrays_verified"] = listed
        with pytest.raises(ValueError, match="verified refined array list"):
            validate_subject_mask_quality_eye_verdict_record(
                {**body, "record_sha256": canonical_json_sha256(body)}
            )


# ---------------------------------------------------------------------------
# (2) An old-form driver run (whole-array source over the per-row-unit
#     member) is refused at admission, before any output is written.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", [V6, V7])
def test_old_form_run_over_composable_member_is_refused_before_output(
    tmp_path, monkeypatch, method
) -> None:
    source, store = build_source(tmp_path, monkeypatch, method, old_form=True)
    # It is the old form: a whole-array source, imported by the real import.
    for archive in (store, source):
        manifest = _quality_snapshot(archive)
        snapshot = manifest["payload"]["source_refined_subject_mask_snapshot"]
        assert manifest["schema_version"] == 2
        assert "source_identity_kind" not in snapshot
        assert snapshot["dense_array_values_sha256"] == sha256_array(
            np.asarray(_member(source)["masks_roi"][...])
        )
    assert _member_declaration(source)["digest_algorithm"] == (
        SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
    )
    before = gate._file_digests(source)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match=RULES_DIFFER) as refused:
        build_subject_mask_quality_eye_verdict_record(root, RUN)
    assert SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM in str(refused.value)
    assert SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM in str(refused.value)
    # It tells the operator what to do: make the run again with the current
    # driver, under a new run name.
    assert REMAKE_GENERAL in str(refused.value)
    assert REMAKE_DRIVER in str(refused.value)
    assert "from before the per-unit seal" in str(refused.value)
    with pytest.raises(ValueError, match=RULES_DIFFER_REMAKE):
        gate._resolve(source, method, mask_quality_run=RUN)
    with pytest.raises(ValueError, match=RULES_DIFFER_REMAKE):
        gate.run_writer(source, "eye_gated_old", method, "--mask-quality-run", RUN)
    with pytest.raises(ValueError, match=RULES_DIFFER_REMAKE):
        gate.run_writer(
            source,
            "eye_gated_old_store",
            method,
            "--mask-quality-run",
            RUN,
            "--mask-quality-store",
            str(store),
        )
    with pytest.raises(ValueError, match=RULES_DIFFER_REMAKE):
        _plan(source, tmp_path, method, mask_quality_run=RUN)
    # Nothing was written to the recording.
    assert gate._file_digests(source) == before
    assert not (source / "analysis" / "eye_angle_runs" / "eye_gated_old").exists()
    # The ungated writer is unaffected by the run's presence.
    plain = gate.run_writer(source, "eye_plain", method)
    assert "mask_quality" not in plain.attrs["eye_angle_source_contracts"]


def test_rules_differ_message_for_each_pairing() -> None:
    """Both pairings say to make the run again; only a whole-array source over
    a per-row-unit member names the pre-seal driver and its re-make."""

    from fisheye.shared.zarr import subject_mask_quality_verdicts as verdicts_mod
    from tests.unit.fisheye import test_eye_angle_mask_quality_dense_digest as dd

    masks = dd._masks(1)
    compare = verdicts_mod._refined_dense_digest_comparison
    with pytest.raises(ValueError) as whole_over_units:
        compare(dd._whole_source(masks), dd._manifest(dd._composable_declaration(masks)))
    with pytest.raises(ValueError) as units_over_whole:
        compare(dd._composable_source(masks), dd._manifest(dd._whole_declaration(masks)))
    for refused in (whole_over_units, units_over_whole):
        text = str(refused.value)
        assert "cannot be shown to be the refined member's without re-hashing" in text
        assert REMAKE_GENERAL in text
    assert REMAKE_DRIVER in str(whole_over_units.value)
    assert "publish_refined_member_quality" not in str(units_over_whole.value)
    assert "per-unit seal" not in str(units_over_whole.value)


# ---------------------------------------------------------------------------
# (3) A composable-source run whose masks_roi identity is not the member's.
# ---------------------------------------------------------------------------


def publish_forged_composable_run(
    tmp_path: Path, monkeypatch, source: Path, *, output_run: str, output_root: Path
):
    """A composable-source run computed over other pixels while naming the
    member (its manifest digest and narrow identities are the member's; its
    masks_roi units are the other pixels').  The publisher refuses such an
    expectation; its binding check is removed here, as the driver test does."""

    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
    from fisheye.shared import run_provenance
    from fisheye.shared.zarr import subject_mask_quality_publication as publication

    scratch = tmp_path / f"scratch_{output_run}"
    scratch.mkdir()
    options = dict(
        analysis_zarr=source,
        refined_run=REFINED_RUN,
        quality_recipe=gate.CONNECTIVITY_ID,
        quality_recipe_version=None,
        output_run=output_run,
        output_root=output_root,
        scratch_root=scratch,
    )
    with monkeypatch.context() as patched:
        identity = lambda *_a, **_k: dict(gate.E2E_PRODUCER_IDENTITY)  # noqa: E731
        patched.setattr(driver, "git_identity", identity)
        patched.setattr(run_provenance, "git_identity", identity)
        plan = driver.plan_refined_member_quality(**options)
        member = _member(source)
        arrays = {path: np.asarray(member[path][...]) for path in driver.QUALITY_SOURCE_PATHS}
        masks = arrays["masks_roi"].copy()
        # The fused row's eyes made whole: other pixels, other verdicts.
        masks[gate.E2E_FUSED, 1] = gate.rb._plane(gate.rb.BLOB_A)
        masks[gate.E2E_FUSED, 2] = gate.rb._plane(gate.rb.BLOB_B)
        arrays["masks_roi"] = masks
        identities = {
            path: dict(record) for path, record in plan.source.source_array_logical_identities.items()
        }
        units = [
            {
                "start_row": 0,
                "stop_row": ROWS,
                "decoded_bytes": int(masks.nbytes),
                "sha256": sha256_array(masks),
            }
        ]
        identities["masks_roi"] = {
            **identities["masks_roi"],
            "units": units,
            "units_digest": canonical_json_sha256(units),
        }
        forged = publication.SubjectMaskQualityComposableSourceExpectation(
            run_name=plan.source.run_name,
            manifest_digest=plan.source.manifest_digest,
            component_registry_digest=plan.source.component_registry_digest,
            source_array_logical_identities=identities,
        )
        patched.setattr(
            publication, "_composable_expectation_is_manifest_declaration", lambda *_a: True
        )
        result = publication.publish_selector_ineligible_subject_mask_quality_snapshot(
            arrays,
            n_frames=plan.dimensions.n_frames,
            components=plan.components,
            source=forged,
            source_manifest=plan.source_manifest,
            destination=plan.destination,
            run_id=plan.output_run,
            shadow_root=plan.output_root,
            scratch_root=plan.scratch_root,
            policy=plan.policy,
            source_compute_block_bytes=plan.source_compute_block_bytes,
            created_by=driver.CREATED_BY,
            run_provenance=driver.build_quality_run_provenance(plan),
            seal_verified_composable_source=True,
        )
    snapshot = _quality_snapshot(result.output_path, output_run)["payload"][
        "source_refined_subject_mask_snapshot"
    ]
    assert snapshot["source_identity_kind"] == "composable_logical_arrays_v1"
    assert snapshot["manifest_digest"] == canonical_json_sha256(
        dict(_member(source).attrs["run_manifest"])
    )
    assert snapshot["source_array_logical_identities"]["masks_roi"] != _member_declaration(source)
    return result


@pytest.mark.parametrize("method", [V6, V7])
def test_forged_composable_identity_is_refused(tmp_path, monkeypatch, method) -> None:
    source, _store, forged = build_source(
        tmp_path, monkeypatch, method, forge=((FORGED_RUN, "forged"),)
    )
    forged = forged[FORGED_RUN]
    forged_store = str(forged.output_path)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match=DIGESTS_DIFFER):
        build_subject_mask_quality_eye_verdict_record(root, FORGED_RUN, quality_store=forged_store)
    before = gate._file_digests(source)
    with pytest.raises(ValueError, match=DIGESTS_DIFFER):
        gate.run_writer(
            source,
            "eye_forged",
            method,
            "--mask-quality-run",
            FORGED_RUN,
            "--mask-quality-store",
            forged_store,
        )
    with pytest.raises(ValueError, match=DIGESTS_DIFFER):
        _plan(source, tmp_path, method, mask_quality_run=FORGED_RUN, mask_quality_store=forged_store)
    assert gate._file_digests(source) == before
    # Copied into the recording (the real import refuses it: see below), the
    # gate refuses it there too.
    gate.copy_quality_into(source, forged)
    with pytest.raises(ValueError, match=DIGESTS_DIFFER):
        gate.run_writer(source, "eye_forged_in", method, "--mask-quality-run", FORGED_RUN)
    with pytest.raises(ValueError, match=DIGESTS_DIFFER):
        _plan(source, tmp_path, method, mask_quality_run=FORGED_RUN)
    assert not (source / "analysis" / "eye_angle_runs" / "eye_forged_in").exists()


def test_forged_composable_run_is_refused_by_the_driver_too(tmp_path, monkeypatch) -> None:
    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver

    source, _store = build_source(tmp_path, monkeypatch, V6)
    publish_forged_composable_run(
        tmp_path, monkeypatch, source, output_run=FORGED_RUN, output_root=tmp_path / "forged"
    )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="differ from refined member"):
        driver.validate_refined_member_quality(
            analysis_zarr=source,
            refined_run=REFINED_RUN,
            quality_recipe=None,
            quality_recipe_version=None,
            output_run=FORGED_RUN,
            output_root=tmp_path / "forged",
        )


# ---------------------------------------------------------------------------
# (4) Runtime verification of a finished gated v7 run re-checks the run.
# ---------------------------------------------------------------------------


def test_runtime_verification_refuses_a_replaced_composable_run(tmp_path, monkeypatch) -> None:
    source, _store, forged = build_source(
        tmp_path, monkeypatch, V7, forge=((RUN, "forged"),)
    )
    gated = gate.run_writer(source, "eye_gated", V7, "--mask-quality-run", RUN)
    record = dict(gated.attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"])
    zarr.consolidate_metadata(str(source))
    accepted = gate._verify_gated(source)
    assert accepted.available is True, accepted.reason
    run_dir = source / RUN_PATH
    backup = tmp_path / "quality_backup"
    gate._replace_tree(backup, run_dir)

    def restore() -> None:
        gate._replace_tree(run_dir, backup)
        zarr.consolidate_metadata(str(source))
        restored = gate._verify_gated(source)
        assert restored.available is True, restored.reason

    stale = f"{V7} sealed eye-mask quality run {RUN_PATH} is not current"

    # Replaced under its name by the forged composable run (same run name,
    # masks_roi identity not the member's).
    gate._replace_tree(run_dir, forged[RUN].output_path / RUN_PATH)
    zarr.consolidate_metadata(str(source))
    gate._assert_refused(source, stale, "eye-mask quality run manifest changed")
    live = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match="eye-mask quality run manifest changed"):
        validate_live_subject_mask_quality_eye_verdict_record(live, record)
    restore()

    # A resealed record whose comparison block claims other (grammar-valid,
    # equal) composable digests: only the live comparison catches it.
    forged_record = copy.deepcopy(record)
    forged_record["refined_dense_digest_comparison"].update(
        quality_source_digest="c" * 64, refined_manifest_digest="c" * 64
    )
    body = {key: value for key, value in forged_record.items() if key != "record_sha256"}
    forged_record = {**body, "record_sha256": canonical_json_sha256(body)}
    assert validate_subject_mask_quality_eye_verdict_record(forged_record) == forged_record
    live = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match="dense digest comparison differs from the sealed"):
        validate_live_subject_mask_quality_eye_verdict_record(live, forged_record)
    assert validate_live_subject_mask_quality_eye_verdict_record(live, record) == record
