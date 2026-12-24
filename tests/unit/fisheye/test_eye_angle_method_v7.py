"""eye_angle_analysis.v7: v6 with ellipses from an analysis/eye_geometry_runs run.

v7 reads the per-eye ``ellipse_params``/``ellipse_success`` from an explicitly
named eye-geometry run (darkness-weighted second moments inside the refined
eye masks) and everything else exactly as v6: the subject-shape body frame
with keypoint fallback, the stored median arrays, the reason bits.

Fixture: the shared v6 materializer source (``tmv6.build_v6_source``) plus an
eye-geometry run written through the contract module's own writer sequence
(the same sequence as ``eye_geometry_run_fixture``) into the same archive,
derived from the same refined run and rows as the subject-shape run.  The
refined run carries a stub core ``run_manifest``; the published
source-validation chain behind v6's version-2 refined eye-assignment evidence
is exercised in ``test_refined_eye_assignment_published_evidence`` and is
replaced here by a seam that returns the same evidence fields
(``_published_refined_eye_assignment``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.analysis import eye_angle_analysis as eye_writer
from fisheye.analysis.eye_angle_io import (
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    EyeAngleIOError,
)
from fisheye.analysis_workflows.materializers import eye_angles as mod
from fisheye.analytics_exports import validated_behavior_cohort as cohort
from fisheye.analytics_exports.eye_trace_samples import bind_eye_trace_source
from fisheye.shared import eye_geometry_source as egs
from fisheye.shared.eye_geometry_run_contract import (
    DECODE_BACKEND_CALLER_ARRAYS,
    EYE_GEOMETRY_COMPONENT_ORDER,
    EYE_GEOMETRY_ELLIPSE_DESCRIPTOR,
    EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR,
    EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT,
    UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
    build_coordinates_binding,
    build_eye_geometry_execution_record,
    build_eye_geometry_run_authority,
    build_eye_geometry_scientific_identity,
    build_pixel_provider_record,
    build_pixel_source_binding,
    build_refined_source_binding,
    build_row_identity_binding,
    create_eye_geometry_run_group,
    eye_geometry_run_path,
    seal_eye_geometry_run,
    stamp_eye_geometry_run_manifest,
    write_eye_geometry_row_identity,
)
from fisheye.shared.mask_geometry import DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
from fisheye.shared.roi_pixel_contract import ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
from fisheye.shared.subject_mask_attempt import build_subject_mask_scientific_identity
from fisheye.shared.subject_shape_coordinate_publication import (
    project_subject_shape_ellipses,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
)
from tests.unit.fisheye import test_eye_angle_materializer as tm
from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6
from tests.unit.fisheye.eye_geometry_run_fixture import (
    PRE_RELEASE_ELLIPSE_DESCRIPTOR,
    _synthetic_eye_rows,
    restamp_record,
    write_fixture_mask_rows,
    write_fixture_pixel_crop,
)

V5 = eye_writer.EYE_ANGLE_METHOD_VERSION_V5
V6 = eye_writer.EYE_ANGLE_METHOD_VERSION_V6
V7 = eye_writer.EYE_ANGLE_METHOD_VERSION_V7
COMPONENT_METHOD = tmv6.COMPONENT_METHOD
REFINED_RUN = "refined_masks_1"
GEOMETRY_RUN = "eye_geometry_2026-12-21_00-00-00"
GEOMETRY_PATH = f"analysis/eye_geometry_runs/{GEOMETRY_RUN}"
RAW_RUN_PATH = "subject_mask_runs/raw_v7_fixture"
ROWS = 11
LEFT_INVALID = int(eye_writer.REASON_LEFT_ELLIPSE_INVALID)
RIGHT_INVALID = int(eye_writer.REASON_RIGHT_ELLIPSE_INVALID)


@pytest.fixture(autouse=True)
def _no_registry(monkeypatch):
    monkeypatch.setattr(
        eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False
    )
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *a, **k: pytest.fail("a v7 publication emitted a registry update"),
    )


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def install_published_evidence_seam(monkeypatch, *, digest_override: str | None = None):
    """Version-2 refined eye-assignment evidence read from the stub manifest."""

    def published(group, *, run_name, path, manifest):
        del group, run_name, path
        return {
            "method": COMPONENT_METHOD,
            "parameters": {"minimum_pair_area_ratio": 0.3},
            "run_manifest_payload_digest": digest_override or str(manifest["payload_digest"]),
            "source_validation_receipt_payload_digest": "e" * 64,
            "source_validation_receipt_document_sha256": "e" * 64,
            "producer_identity_digest": "e" * 64,
        }

    monkeypatch.setattr(egs, "_published_refined_eye_assignment", published)


def _publish_refined_run(root, refined_run: str, *, rows: int, instance_key, record_pixel_digest: bool, pixels_sha256: str) -> None:
    raw = root.require_group(RAW_RUN_PATH)
    raw_identity = build_subject_mask_scientific_identity(
        stage_kind="raw_subject_mask",
        model={"role": "fixture"},
        crop={"run_id": "crop_fixture"},
        pixels=(
            {"decoded_pixels_sha256": pixels_sha256, "decoded_dtype": "uint8"}
            if record_pixel_digest
            else {"decoded_dtype": "uint8"}
        ),
        row_identity={"row_count": rows},
        inference_contract={"segmenter": "fixture"},
        schema_version=1,
    )
    raw.attrs["subject_mask_scientific_identity"] = raw_identity
    if record_pixel_digest:
        raw.attrs["source_roi_pixels_sha256"] = pixels_sha256
    write_fixture_mask_rows(raw, np.asarray(instance_key, dtype=np.uint64))
    refined = root.require_group(f"refined_subject_masks_runs/{refined_run}")
    row_arrays = {
        "instance_key": np.asarray(instance_key, dtype=np.uint64),
        "source_crop_row_ids": np.arange(rows, dtype=np.int64),
        "source_acquisition_frame_index": np.arange(rows, dtype=np.int64),
        "frame_row_offsets": np.arange(rows + 1, dtype=np.int64),
    }
    for name, values in row_arrays.items():
        if name in refined:
            del refined[name]
        refined.create_array(name, data=values, chunks=values.shape)
    payload = {
        "run_id": refined_run,
        "arrays": {
            name: canonical_json_sha256(values.tolist())
            for name, values in row_arrays.items()
        },
    }
    refined.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = {
        "schema_id": SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
        "schema_version": 5,
        "payload": payload,
        "payload_digest": canonical_json_sha256(payload),
    }
    refined.attrs["eyes_union_assignment_summary"] = {
        "assignment_method": COMPONENT_METHOD,
        "assignment_parameters": {"minimum_pair_area_ratio": 0.3},
    }
    refined.attrs["subject_mask_scientific_identity"] = build_subject_mask_scientific_identity(
        stage_kind="refined_subject_mask",
        model={"role": "deterministic_refinement_policy"},
        crop={"run_id": "crop_fixture"},
        pixels={
            "semantic_input": "raw_subject_mask_surface",
            "source_input_binding": {
                "run_path": RAW_RUN_PATH,
                "scientific_identity_digest": raw_identity["digest"],
            },
        },
        row_identity={"row_count": rows},
        inference_contract={
            "method": "fixture",
            "component_sources_and_policies": {
                "eye_left": {"assignment_method": COMPONENT_METHOD},
                "eye_right": {"assignment_method": COMPONENT_METHOD},
            },
        },
        schema_version=1,
    )


def write_eye_geometry_run(
    root,
    *,
    rows: int = ROWS,
    refined_run: str = REFINED_RUN,
    instance_key=None,
    record_pixel_digest: bool = True,
    run_name: str = GEOMETRY_RUN,
    producing_commit_dirty: bool = False,
    pixel_provider: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Write a valid eye-geometry run (contract writer sequence) into ``root``.

    It stands in for a verified-pixel-reader run (the standard provider)
    unless ``pixel_provider`` says otherwise; the producer's own recording of
    the provider is tested in test_eye_geometry_end_to_end.
    """

    keys = (
        np.arange(1, rows + 1, dtype=np.uint64)
        if instance_key is None
        else np.asarray(instance_key, dtype=np.uint64)
    )
    pixels = np.random.default_rng(0).integers(0, 256, size=(rows, 8, 8), dtype=np.uint8)
    pixels_sha256 = hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()
    _publish_refined_run(
        root,
        refined_run,
        rows=rows,
        instance_key=keys,
        record_pixel_digest=record_pixel_digest,
        pixels_sha256=pixels_sha256,
    )
    recipe = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
    run = create_eye_geometry_run_group(
        root,
        run_name,
        row_count=rows,
        owner_uuid="0123456789abcdef0123456789abcdef",
        refined_run_name=refined_run,
        recipe=recipe,
    )
    write_eye_geometry_row_identity(
        run,
        instance_key=keys,
        source_crop_row_ids=np.arange(rows, dtype=np.int64),
        source_acquisition_frame_index=np.arange(rows, dtype=np.int64),
    )
    offsets = np.stack(
        [100.0 + np.arange(rows), 200.0 + 2.0 * np.arange(rows)], axis=1
    ).astype(np.float64)
    written: dict[str, np.ndarray] = {}
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        values = _synthetic_eye_rows(rows, component)
        values["ellipse_params"] = project_subject_shape_ellipses(
            values["ellipse_params"], offsets, values["ellipse_success"]
        )
        for name, array in values.items():
            run[f"components/{component}/{name}"][...] = array
            written[f"components/{component}/{name}"] = array
    crop_reference = write_fixture_pixel_crop(root, keys)
    pixel_source = build_pixel_source_binding(
        pixel_contract_name=ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
        crop_run_reference=crop_reference,
        decode_backend=DECODE_BACKEND_CALLER_ARRAYS,
        comparisons=[
            {
                "row_start": 0,
                "row_stop": rows,
                "mask_run_path": RAW_RUN_PATH,
                "mask_run_recorded_pixels_sha256": (
                    pixels_sha256 if record_pixel_digest else None
                ),
                "consumed_pixels_sha256": pixels_sha256,
            }
        ],
        unverified_reason=(
            None if record_pixel_digest else UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST
        ),
    )
    identity = build_eye_geometry_scientific_identity(
        recipe=recipe,
        refined_source=build_refined_source_binding(root, refined_run),
        pixel_source=pixel_source,
        row_identity=build_row_identity_binding(run, root),
        coordinates=build_coordinates_binding(offsets),
        pixel_provider=(
            build_pixel_provider_record("verified_pixel_reader")
            if pixel_provider is None
            else pixel_provider
        ),
    )
    seal_eye_geometry_run(
        root,
        run_name,
        scientific_identity=identity,
        execution=build_eye_geometry_execution_record(
            producing_commit="f" * 40,
            producing_commit_dirty=producing_commit_dirty,
            fisheye_version=None,
        ),
        run_provenance={
            "git_sha": "f" * 40,
            "config_hash": "b" * 64,
            "params": {"recipe_id": recipe.recipe_id},
            "input_run_ids": {"refined_subject_masks_runs": refined_run},
            "command": "eye-geometry-v7-test",
            "fisheye_version": None,
        },
    )
    return written


def build_v7_source(monkeypatch, source: Path, *, rows: int = ROWS, **kwargs) -> dict[str, np.ndarray]:
    tmv6.build_v6_source(monkeypatch, source, rows=rows)
    install_published_evidence_seam(monkeypatch)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    written = write_eye_geometry_run(root, **kwargs)
    zarr.consolidate_metadata(str(source))
    return written


def _plan(source: Path, tmp_path: Path, *, run_name: str = "eye_v7", **kwargs):
    arguments = dict(tmv6._MATERIALIZE_ARGS)
    arguments.update(kwargs)
    return mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / f"scratch_{run_name}",
        run_name=run_name,
        **{"eye_angle_method_version": V7, "eye_geometry_run": GEOMETRY_RUN, **arguments},
    )


def _resolve(root, method_version: str, **kwargs):
    return eye_writer._resolve_eye_angle_inputs(
        root,
        subject_shape_run="shape_1",
        refined_subject_run=None,
        keypoint_run="kp_raw_1",
        method_version=method_version,
        **kwargs,
    )


def _resign(record: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    return {**body, "record_sha256": canonical_json_sha256(body)}


def _open(source: Path, mode: str = "r"):
    return zarr.open_group(str(source), mode=mode, use_consolidated=False)


# ---------------------------------------------------------------------------
# (a) Selection: v7 needs an eye-geometry run; no other method takes one.
# ---------------------------------------------------------------------------


def test_v7_requires_an_eye_geometry_run_and_other_methods_refuse_one(
    tmp_path, monkeypatch
) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    root = _open(source)
    with pytest.raises(ValueError, match="v7 requires an explicit eye-geometry run"):
        _resolve(root, V7)
    for method in (V5, V6):
        with pytest.raises(ValueError, match="applies only to eye_angle_analysis.v7"):
            _resolve(root, method, eye_geometry_run=GEOMETRY_RUN)
    with pytest.raises(ValueError, match="v7 requires an explicit --eye-geometry-run"):
        _plan(source, tmp_path, eye_geometry_run=None)
    with pytest.raises(ValueError, match="applies only to eye_angle_analysis.v7"):
        _plan(source, tmp_path, eye_angle_method_version=V6)
    # The writer CLI exposes the selection; the latest selector is never used.
    args = eye_writer.build_parser().parse_args(
        [str(source), "--eye-angle-method-version", V7, "--eye-geometry-run", GEOMETRY_RUN]
    )
    assert (args.eye_angle_method_version, args.eye_geometry_run) == (V7, GEOMETRY_RUN)
    with pytest.raises(ValueError, match="no latest selector|not one exact canonical"):
        _resolve(root, V7, eye_geometry_run="latest")
    # Accepted spelled as the full parent path too.
    context = _resolve(root, V7, eye_geometry_run=GEOMETRY_PATH)
    assert context.ellipse_source.run_name == GEOMETRY_RUN


def test_writer_eligibility_never_admits_v7() -> None:
    assert (
        eye_writer._is_selector_eligible_eye_angle_output(
            diagnostic_output=False,
            staged_input_integrity_receipt=None,
            output_layout=eye_writer.EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2,
            storage_candidate=False,
            method_version=V7,
        )
        is False
    )


# ---------------------------------------------------------------------------
# (b) Plan, receipt v3 and the sealed source/algorithm contracts.
# ---------------------------------------------------------------------------


def test_v7_plan_seals_eye_geometry_authority_contract_and_receipt_v3(
    tmp_path, monkeypatch
) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    plan = _plan(source, tmp_path)
    payload = plan.to_receipt_payload()
    assert payload["eye_angle_method_version"] == V7
    assert payload["eye_geometry_run"] == GEOMETRY_RUN
    receipt = plan.staged_input_integrity_receipt
    assert receipt["schema_version"] == 3
    assert receipt["eye_angle_method_version"] == V7
    assert all(chunk["schema_version"] == 3 for chunk in receipt["chunks"])
    live_authority = build_eye_geometry_run_authority(_open(source), GEOMETRY_RUN)
    assert receipt["eye_geometry_run_authority"] == live_authority
    assert receipt["eye_geometry_run_authority_sha256"] == live_authority["record_sha256"]
    # The subject-shape authority is the unchanged v6 body-frame version.
    assert receipt["subject_shape_authority"]["schema_version"] == 3
    # Ellipse inputs come from the eye-geometry run; body frame from subject shape.
    specs = receipt["logical_inputs"]
    assert specs["ellipse_params"]["source_array_refs"] == [
        f"{GEOMETRY_PATH}/components/eye_left/ellipse_params",
        f"{GEOMETRY_PATH}/components/eye_right/ellipse_params",
    ]
    assert specs["body_frame_axis_valid"]["source_array_refs"] == [
        "analysis/subject_shape_runs/shape_1/body_frame/axis_valid"
    ]
    for path in live_authority["allowed_arrays"].values():
        assert path["array_ref"][1:] in plan.selected_arrays

    contract = plan.source_contracts["ellipse_source"]
    assert contract["run_name"] == GEOMETRY_RUN
    assert contract["recipe_id"] == "darkness_weighted_second_moments_in_refined_mask_v1"
    assert contract["recipe_sha256"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.digest
    assert contract["pixels_verified"] is True
    assert contract["candidate_status"] == "pixels_verified_candidate"
    assert contract["selector_eligible"] is False
    assert contract["ellipse_descriptor"] == live_authority["ellipse_descriptor"]
    assert contract["ellipse_descriptor"] == EYE_GEOMETRY_ELLIPSE_DESCRIPTOR
    assert contract["source_authority"] == live_authority
    assert "4 * sqrt(eigenvalue)" in contract["ellipse_axis_definition"]
    assert contract["ellipse_axis_definition"].startswith("moment-equivalent ellipse, not fitted")
    assert contract["subject_shape_shared_layout_fields"] == sorted(
        EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT
    )
    for component in contract["components"]:
        assert component["ellipse_source_contract"]["ellipse_descriptor"] == EYE_GEOMETRY_ELLIPSE_DESCRIPTOR
    assert contract["circularity_gate"]["threshold"] == 0.95
    admission = contract["admission"]
    assert admission["refined_run_path"] == f"refined_subject_masks_runs/{REFINED_RUN}"
    assert admission["row_count"] == ROWS
    assert admission["row_identity_sha256"] == live_authority["row_identity"]["record_sha256"]
    for component in contract["components"]:
        assert component["ellipse_source_contract"]["ellipse_method"] == (
            "darkness_weighted_second_moments_in_refined_mask_v1"
        )
    # v6 parts are present and unchanged in kind.
    assert plan.source_contracts["body_frame"]["source_eye_assignment"][
        "eyes_union_assignment_method"
    ] == COMPONENT_METHOD
    # Round trip; the method and run cannot be re-spelled or dropped.
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan
    for forged, match in (
        ({**payload, "eye_angle_method_version": V5}, "unsupported method version"),
        ({**payload, "eye_angle_method_version": V6}, "fields are not exact"),
        ({k: v for k, v in payload.items() if k != "eye_geometry_run"}, "one exact eye-geometry run"),
        ({**payload, "eye_geometry_run": "eye_geometry_2026-12-21_00-00-01"}, "method version differs"),
    ):
        with pytest.raises(ValueError, match=match):
            mod.EyeAngleMaterializationPlan.from_json(forged)


def test_v7_algorithm_contract_restates_the_ellipse_estimator(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    context = _resolve(_open(source), V7, eye_geometry_run=GEOMETRY_RUN)
    v6_context = _resolve(_open(source), V6)
    kwargs = dict(
        fps=100.0,
        fps_source="cli_override",
        smoothing_window_requested=3,
        smoothing_window_source="cli_override",
        detection_smoothing_window=3,
        frame_smoothing_window=3,
    )
    v7 = eye_writer._eye_angle_algorithm_contract(context, **kwargs)
    v6 = eye_writer._eye_angle_algorithm_contract(v6_context, **kwargs)
    assert v7["method_version"] == V7 and v6["method_version"] == V6
    # Only the ellipse_input block differs.
    assert {k: v for k, v in v7.items() if k not in {"method_version", "ellipse_input"}} == {
        k: v for k, v in v6.items() if k not in {"method_version", "ellipse_input"}
    }
    ellipse = v7["ellipse_input"]
    assert "cv2.fitEllipse" not in ellipse["parameter_normalization"]
    assert "4 * sqrt(eigenvalue)" in ellipse["parameter_normalization"]
    assert ellipse["ellipse_kind"] == "moment_equivalent_not_fitted"
    assert "not fitted" in ellipse["estimator"]
    assert "not the eye's extent" in ellipse["axis_length_definition"]
    assert "ellipse_kind" not in v6["ellipse_input"]
    assert ellipse["circularity_threshold"] == v6["ellipse_input"]["circularity_threshold"] == 0.95
    assert "not retuned" in ellipse["circularity_gate_statement"]
    assert ellipse["component_sources"] == context.ellipse_source_contract["components"]
    assert "cv2.fitEllipse" in v6["ellipse_input"]["parameter_normalization"]


# ---------------------------------------------------------------------------
# (c) Values: equal to v6 fed the same ellipses; failed rows are invalid.
# ---------------------------------------------------------------------------


def build_v6_twin_with_ellipses(monkeypatch, source: Path, written: dict[str, np.ndarray]) -> None:
    """The v6 source with its subject-shape ellipses replaced, before the
    synthetic publication is sealed, by the eye-geometry run's ellipses."""

    tm._build_source(source, rows=ROWS)
    root = _open(source, "a")
    tmv6.add_body_frame_and_refined_run(root, rows=ROWS)
    for component in ("eye_left", "eye_right"):
        for name in ("ellipse_params", "ellipse_success"):
            node = root[f"{tm._SHAPE_RUN_PATH}/components/{component}/{name}"]
            node[...] = written[f"components/{component}/{name}"]
    tmv6.accept_v6_publication(monkeypatch, source)
    zarr.consolidate_metadata(str(source))


def _all_arrays(run) -> dict[str, np.ndarray]:
    from tests.unit.fisheye.test_eye_angle_method_v6 import _arrays

    return _arrays(run)


def test_v7_output_equals_v6_fed_the_same_ellipses(tmp_path, monkeypatch) -> None:
    source = tmp_path / "v7" / "source.zarr"
    written = build_v7_source(monkeypatch, source)
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "v7" / "scratch",
        run_name="eye_v7",
        eye_angle_method_version=V7,
        eye_geometry_run=GEOMETRY_RUN,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"

    twin = tmp_path / "v6" / "source.zarr"
    monkeypatch.setattr(mod, "emit_eye_angle_stage_completion", lambda *a, **k: True)
    build_v6_twin_with_ellipses(monkeypatch, twin, written)
    twin_result = tm._apply_receipt_bound_eye_angles(
        twin,
        scratch_root=tmp_path / "v6" / "scratch",
        run_name="eye_v6",
        eye_angle_method_version=V6,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert twin_result["status"] == "complete"

    v7_run = _open(source)["analysis/eye_angle_runs/eye_v7"]
    v6_run = _open(twin)["analysis/eye_angle_runs/eye_v6"]
    v7_arrays = _all_arrays(v7_run)
    v6_arrays = _all_arrays(v6_run)
    assert list(v7_arrays) == list(v6_arrays)
    for name, values in v6_arrays.items():
        np.testing.assert_array_equal(v7_arrays[name], values, err_msg=name)
        assert v7_arrays[name].tobytes() == values.tobytes(), name
    # Medians are computed exactly as v6 (same stored contract).
    assert v7_run.attrs["eye_angle_median_filter"] == v6_run.attrs["eye_angle_median_filter"]

    # Kernel level: the same rows through _process_chunk_v6 directly.
    root = _open(source)
    params = np.stack(
        [written["components/eye_left/ellipse_params"], written["components/eye_right/ellipse_params"]],
        axis=1,
    )
    success = np.stack(
        [written["components/eye_left/ellipse_success"], written["components/eye_right/ellipse_success"]],
        axis=1,
    )
    shape = root[tm._SHAPE_RUN_PATH]
    expected, _source_kind = eye_writer._process_chunk_v6(
        params,
        success,
        np.asarray(root["keypoints_runs/kp_raw_1/keypoints_roi"][:]),
        np.asarray(root["keypoints_runs/kp_raw_1/detection_success"][:], dtype=bool),
        keypoint_indices={"swim_bladder": 0, "eye_left": 1, "eye_right": 2},
        body_frame_forward_axis_xy=np.asarray(shape["body_frame/forward_axis_xy"][:], dtype=np.float32),
        body_frame_left_axis_xy=np.asarray(shape["body_frame/left_axis_xy"][:], dtype=np.float32),
        body_frame_axis_valid=np.asarray(shape["body_frame/axis_valid"][:], dtype=bool),
    )
    decoded = tmv6._decoded_outputs(v7_run)
    for field in ("left_major_signed_deg", "right_major_signed_deg"):
        assert decoded[f"roi_angles/{field}"].tobytes() == np.asarray(
            getattr(expected, field), dtype=np.float32
        ).tobytes(), field
    # Rows whose eye-geometry ellipse failed are invalid with the ellipse bits.
    reasons = np.asarray(decoded["roi_qa/reason_codes"]).astype(np.int64)
    left_failed = ~written["components/eye_left/ellipse_success"]
    right_failed = ~written["components/eye_right/ellipse_success"]
    assert left_failed.any() and right_failed.any()
    assert ((reasons & LEFT_INVALID) != 0).tolist() == left_failed.tolist()
    assert ((reasons & RIGHT_INVALID) != 0).tolist() == right_failed.tolist()
    valid = np.asarray(decoded["roi_qa/valid_frame"]).astype(bool)
    assert not valid[left_failed | right_failed].any()


# ---------------------------------------------------------------------------
# (d) Publication: always selector-ineligible; production consumers refuse it.
# ---------------------------------------------------------------------------


def test_v7_publishes_selector_ineligible_and_never_moves_latest(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v7",
        eye_angle_method_version=V7,
        eye_geometry_run=GEOMETRY_RUN,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    assert result["publish"]["registry_updated"] is False
    assert result["publish"]["promotion_policy"] == (
        "immutable_named_candidate_no_pointer_or_registry_activation"
    )
    for consolidated in (False, True):
        root = zarr.open_group(str(source), mode="r", use_consolidated=consolidated)
        parent = root["analysis/eye_angle_runs"]
        assert parent.attrs.get("latest") is None
        assert parent.attrs.get("latest_complete") is None
        run = parent["eye_v7"]
        assert run.attrs["stage_selector_eligible"] is False
        assert run.attrs["palette_run_completion_status"] == "complete"
        assert run.attrs["method_version"] == V7
    attrs = dict(_open(source)["analysis/eye_angle_runs/eye_v7"].attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    assert attrs["eye_angle_source_contracts"]["ellipse_source"]["run_name"] == GEOMETRY_RUN
    # A v7 contract cannot be re-labelled v6 (or the reverse).
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(
        dict(attrs, method_version=V6)
    )
    # Production (selector-eligible) eye-trace binding refuses the candidate.
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    with pytest.raises(EyeAngleIOError):
        bind_eye_trace_source(
            root,
            zarr_path=source,
            eye_angle_run="eye_v7",
            authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
        )
    canary = bind_eye_trace_source(
        root,
        zarr_path=source,
        eye_angle_run="eye_v7",
        authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    )
    assert canary["source_method_version"] == V7
    assert canary["completion_snapshot"]["selector_eligible"] is False


def test_v7_direct_writer_run_is_ineligible_and_matches_the_materializer(
    tmp_path, monkeypatch
) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    args = eye_writer.build_parser().parse_args(
        [
            str(source),
            "--subject-shape-run",
            "shape_1",
            "--keypoint-run",
            "kp_raw_1",
            "--run-name",
            "eye_direct",
            "--fps",
            "100",
            "--chunk-size",
            "3",
            "--smoothing-window",
            "3",
            "--quiet",
            "--eye-angle-method-version",
            V7,
            "--eye-geometry-run",
            GEOMETRY_RUN,
        ]
    )
    eye_writer.run(args)
    root = _open(source)
    parent = root["analysis/eye_angle_runs"]
    assert parent.attrs.get("latest") is None
    direct = parent["eye_direct"]
    assert direct.attrs["stage_selector_eligible"] is False
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(dict(direct.attrs)) == ()

    tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v7",
        eye_angle_method_version=V7,
        eye_geometry_run=GEOMETRY_RUN,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    root = _open(source)
    materialized = tmv6._decoded_outputs(root["analysis/eye_angle_runs/eye_v7"])
    for name, values in tmv6._decoded_outputs(direct).items():
        np.testing.assert_array_equal(materialized[name], values, err_msg=name)
    assert (
        direct.attrs["eye_angle_source_contracts"]["ellipse_source"]
        == root["analysis/eye_angle_runs/eye_v7"].attrs["eye_angle_source_contracts"][
            "ellipse_source"
        ]
    )


def test_mixed_v7_cohorts_are_refused_by_default(tmp_path) -> None:
    from tests.unit.fisheye import test_eye_angle_v6_eligibility as te

    for index, versions in enumerate(([V5, V7], [V6, V7])):
        base = tmp_path / str(index)
        membership, bundle_set = te._cohort_inputs(base, versions)
        with pytest.raises(cohort.ValidatedBehaviorExportError) as excinfo:
            te._plan(base, membership, bundle_set)
        assert "mix eye-angle method versions" in str(excinfo.value)
        assert V7 in str(excinfo.value)


# ---------------------------------------------------------------------------
# (e) Admission refusals.
# ---------------------------------------------------------------------------


UNVERIFIED_FLAG = "--allow-unverified-eye-geometry-pixels"
_DIRECT_ARGV = (
    "--subject-shape-run", "shape_1", "--keypoint-run", "kp_raw_1",
    "--fps", "100", "--chunk-size", "3", "--smoothing-window", "3", "--quiet",
    "--eye-angle-method-version", V7, "--eye-geometry-run", GEOMETRY_RUN,
)


def test_verified_run_is_admitted_by_default_and_records_the_default(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    plan = _plan(source, tmp_path)
    contract = plan.source_contracts["ellipse_source"]
    assert contract["pixels_verified"] is True
    assert contract["admission"]["pixels_verified_required"] is True
    assert contract["admission"]["allow_unverified_eye_geometry_pixels"] is False
    assert "allow_unverified_eye_geometry_pixels" not in plan.to_json()
    # The standard provider is admitted by default and recorded.
    assert contract["pixel_provider"] == {"kind": "verified_pixel_reader", "factory": None}
    assert contract["admission"]["pixel_provider_standard_required"] is True
    assert contract["admission"]["allow_custom_eye_geometry_pixel_provider"] is False
    assert "allow_custom_eye_geometry_pixel_provider" not in plan.to_json()
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    assert mod.apply_eye_angle_materialization_plan(
        receipt, copy_backend="python", check_capacity=False
    )["status"] == "complete"
    attrs = dict(_open(source)["analysis/eye_angle_runs/eye_v7"].attrs)
    pixels = attrs["eye_angle_algorithm_contract"]["ellipse_input"]["eye_geometry_pixels"]
    assert pixels["pixels_verified"] is True
    assert pixels["pixels_verified_required"] is True
    assert pixels["allow_unverified_eye_geometry_pixels"] is False
    assert pixels["candidate_status"] == "pixels_verified_candidate"
    assert pixels["pixel_provider"] == {"kind": "verified_pixel_reader", "factory": None}
    assert pixels["pixel_provider_standard_required"] is True
    assert pixels["allow_custom_eye_geometry_pixel_provider"] is False
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()


def test_unverified_pixels_run_is_refused_by_default(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source, record_pixel_digest=False)
    message = r"'pixels_unverified_candidate' eye-geometry run.*--allow-unverified-eye-geometry-pixels"
    # Materializer plan.
    with pytest.raises(ValueError, match=message):
        _plan(source, tmp_path)
    # Direct writer.
    with pytest.raises(ValueError, match=message):
        eye_writer.run(
            eye_writer.build_parser().parse_args(
                [str(source), "--run-name", "eye_direct", *_DIRECT_ARGV]
            )
        )
    assert "eye_direct" not in (_open(source).get("analysis/eye_angle_runs") or {})
    # The opt-in is v7-only.
    for version in (V5, V6):
        with pytest.raises(ValueError, match="applies only to"):
            mod.build_eye_angle_materialization_plan(
                source,
                scratch_root=tmp_path / f"scratch_{version}",
                run_name="eye_other",
                eye_angle_method_version=version,
                allow_unverified_eye_geometry_pixels=True,
                **tmv6._MATERIALIZE_ARGS,
            )


def test_unverified_pixels_opt_in_admits_and_records_it(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source, record_pixel_digest=False)
    plan = _plan(source, tmp_path, allow_unverified_eye_geometry_pixels=True)
    contract = plan.source_contracts["ellipse_source"]
    assert contract["pixels_verified"] is False
    assert contract["candidate_status"] == "pixels_unverified_candidate"
    assert contract["source_authority"]["pixels_verified"] is False
    assert contract["admission"]["pixels_verified_required"] is False
    assert contract["admission"]["allow_unverified_eye_geometry_pixels"] is True
    payload = plan.to_receipt_payload()
    assert payload["allow_unverified_eye_geometry_pixels"] is True
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan

    # Plan reuse cannot drop or add the opt-in.
    with pytest.raises(ValueError, match="pixel admission|admitted with"):
        mod.EyeAngleMaterializationPlan.from_json(
            {k: v for k, v in payload.items() if k != "allow_unverified_eye_geometry_pixels"}
        )
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    with pytest.raises(ValueError, match="allow_unverified_eye_geometry_pixels differs"):
        mod.materialize_eye_angles(
            source,
            scratch_root=tmp_path / "scratch_eye_v7",
            run_name="eye_v7",
            apply=True,
            admission_receipt=receipt,
            copy_backend="python",
            check_capacity=False,
            eye_angle_method_version=V7,
            eye_geometry_run=GEOMETRY_RUN,
            **tmv6._MATERIALIZE_ARGS,
        )
    # Staged apply under the sealed opt-in records it in the run.
    assert mod.apply_eye_angle_materialization_plan(
        receipt, copy_backend="python", check_capacity=False
    )["status"] == "complete"
    attrs = dict(_open(source)["analysis/eye_angle_runs/eye_v7"].attrs)
    sealed = attrs["eye_angle_source_contracts"]["ellipse_source"]
    assert sealed["admission"]["allow_unverified_eye_geometry_pixels"] is True
    pixels = attrs["eye_angle_algorithm_contract"]["ellipse_input"]["eye_geometry_pixels"]
    assert pixels == {
        "pixels_verified": False,
        "candidate_status": "pixels_unverified_candidate",
        "pixels_verified_required": False,
        "allow_unverified_eye_geometry_pixels": True,
        "rule": (
            "an eye-geometry run whose crop pixels were not verified against the "
            "digest mask inference recorded is refused unless "
            "--allow-unverified-eye-geometry-pixels is given"
        ),
        # The provider admission (independent opt-in; standard provider here).
        "pixel_provider": {"kind": "verified_pixel_reader", "factory": None},
        "pixel_provider_standard_required": True,
        "allow_custom_eye_geometry_pixel_provider": False,
        "pixel_provider_rule": (
            "an eye-geometry run whose pixels came from a custom pixel provider (not "
            "the verified pixel reader the producer builds itself) is refused unless "
            "--allow-custom-eye-geometry-pixel-provider is given"
        ),
    }
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    # Staged resolution of a sealed receipt without the opt-in refuses.
    staged_plan = _plan(
        source, tmp_path, run_name="eye_staged", allow_unverified_eye_geometry_pixels=True
    )
    mod.stage_eye_angle_sources(staged_plan, copy_backend="python", check_capacity=False)
    staged = dict(
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        staged_input_integrity_receipt=staged_plan.staged_input_integrity_receipt,
        source_physical_profile=mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET,
        verify_staged_payload=False,
        method_version=V7,
        eye_geometry_run=GEOMETRY_RUN,
    )
    with pytest.raises(ValueError, match="pixels_unverified_candidate"):
        mod._resolve_source_plan(staged_plan.staged_zarr, **staged)
    mod._resolve_source_plan(
        staged_plan.staged_zarr, allow_unverified_eye_geometry_pixels=True, **staged
    )
    # The direct writer with the opt-in admits and records it too.
    eye_writer.run(
        eye_writer.build_parser().parse_args(
            [str(source), "--run-name", "eye_direct", *_DIRECT_ARGV, UNVERIFIED_FLAG]
        )
    )
    direct = dict(_open(source)["analysis/eye_angle_runs/eye_direct"].attrs)
    assert direct["eye_angle_source_contracts"]["ellipse_source"]["admission"] == sealed["admission"]


# ---------------------------------------------------------------------------
# (e2) Pixel provider admission: a custom provider's in-frame map is unchecked.
# ---------------------------------------------------------------------------

CUSTOM_PROVIDER_FLAG = "--allow-custom-eye-geometry-pixel-provider"
CUSTOM_PROVIDER = {"kind": "custom", "factory": "tests.unit.fisheye.some_module:make_provider"}
CUSTOM_REFUSAL = r"custom pixel provider .*--allow-custom-eye-geometry-pixel-provider"
_DASK_DIRECT_ARGV = ("--execution-backend", "dask_worker_chunks")


def test_custom_provider_run_with_matching_digests_is_refused_by_default(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source, pixel_provider=dict(CUSTOM_PROVIDER))
    # Its pixel digests match: only the provider is non-standard.
    authority = build_eye_geometry_run_authority(_open(source), GEOMETRY_RUN)
    assert authority["pixels_verified"] is True
    assert authority["pixel_provider"] == CUSTOM_PROVIDER
    # Materializer plan.
    with pytest.raises(ValueError, match=CUSTOM_REFUSAL):
        _plan(source, tmp_path)
    # The unverified-pixels opt-in does not admit it.
    with pytest.raises(ValueError, match=CUSTOM_REFUSAL):
        _plan(source, tmp_path, allow_unverified_eye_geometry_pixels=True)
    # Direct writer, serial driver and per-chunk workers.
    for extra in ((), _DASK_DIRECT_ARGV):
        with pytest.raises(ValueError, match=CUSTOM_REFUSAL):
            eye_writer.run(
                eye_writer.build_parser().parse_args(
                    [str(source), "--run-name", "eye_direct", *_DIRECT_ARGV, *extra]
                )
            )
    assert "eye_direct" not in (_open(source).get("analysis/eye_angle_runs") or {})
    # The opt-in is v7-only and exact-bool.
    for version in (V5, V6):
        with pytest.raises(ValueError, match="applies only to"):
            mod.build_eye_angle_materialization_plan(
                source,
                scratch_root=tmp_path / f"scratch_{version}",
                run_name="eye_other",
                eye_angle_method_version=version,
                allow_custom_eye_geometry_pixel_provider=True,
                **tmv6._MATERIALIZE_ARGS,
            )
    with pytest.raises(ValueError, match="exact bool"):
        _plan(source, tmp_path, allow_custom_eye_geometry_pixel_provider=1)


def test_custom_provider_opt_in_admits_and_records_it(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source, pixel_provider=dict(CUSTOM_PROVIDER))
    # Verified digests: the custom-provider opt-in alone admits it.
    plan = _plan(source, tmp_path, allow_custom_eye_geometry_pixel_provider=True)
    contract = plan.source_contracts["ellipse_source"]
    assert contract["pixels_verified"] is True
    assert contract["pixel_provider"] == CUSTOM_PROVIDER
    assert contract["source_authority"]["pixel_provider"] == CUSTOM_PROVIDER
    assert contract["admission"]["pixel_provider_standard_required"] is False
    assert contract["admission"]["allow_custom_eye_geometry_pixel_provider"] is True
    assert contract["admission"]["pixels_verified_required"] is True
    assert contract["admission"]["allow_unverified_eye_geometry_pixels"] is False
    payload = plan.to_receipt_payload()
    assert payload["allow_custom_eye_geometry_pixel_provider"] is True
    assert "allow_unverified_eye_geometry_pixels" not in payload
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan
    # Plan reuse cannot drop or add the opt-in.
    with pytest.raises(ValueError, match="admitted with --allow-custom-eye-geometry-pixel-provider"):
        mod.EyeAngleMaterializationPlan.from_json(
            {k: v for k, v in payload.items() if k != "allow_custom_eye_geometry_pixel_provider"}
        )
    with pytest.raises(ValueError, match="not one v7 opt-in"):
        mod.EyeAngleMaterializationPlan.from_json(
            {**payload, "allow_custom_eye_geometry_pixel_provider": False}
        )
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    with pytest.raises(ValueError, match="allow_custom_eye_geometry_pixel_provider differs"):
        mod.materialize_eye_angles(
            source,
            scratch_root=tmp_path / "scratch_eye_v7",
            run_name="eye_v7",
            apply=True,
            admission_receipt=receipt,
            copy_backend="python",
            check_capacity=False,
            eye_angle_method_version=V7,
            eye_geometry_run=GEOMETRY_RUN,
            **tmv6._MATERIALIZE_ARGS,
        )
    # Staged apply (writer argv, per-chunk workers) under the sealed opt-in.
    assert mod.apply_eye_angle_materialization_plan(
        receipt, copy_backend="python", check_capacity=False
    )["status"] == "complete"
    attrs = dict(_open(source)["analysis/eye_angle_runs/eye_v7"].attrs)
    sealed = attrs["eye_angle_source_contracts"]["ellipse_source"]
    assert sealed["pixel_provider"] == CUSTOM_PROVIDER
    assert sealed["admission"]["allow_custom_eye_geometry_pixel_provider"] is True
    pixels = attrs["eye_angle_algorithm_contract"]["ellipse_input"]["eye_geometry_pixels"]
    assert pixels["pixel_provider"] == CUSTOM_PROVIDER
    assert pixels["pixel_provider_standard_required"] is False
    assert pixels["allow_custom_eye_geometry_pixel_provider"] is True
    assert pixels["pixels_verified_required"] is True
    assert pixels == eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(attrs)[
        "ellipse_input"
    ]["eye_geometry_pixels"]
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    # The run's algorithm contract cannot claim a different admission.
    forged = {
        **attrs,
        "eye_angle_source_contracts": {
            **attrs["eye_angle_source_contracts"],
            "ellipse_source": {
                **sealed,
                "admission": {
                    **sealed["admission"],
                    "pixel_provider_standard_required": True,
                    "allow_custom_eye_geometry_pixel_provider": False,
                },
            },
        },
    }
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(forged) != ()
    # Staged resolution of the sealed receipt without the opt-in refuses.
    staged_plan = _plan(
        source, tmp_path, run_name="eye_staged", allow_custom_eye_geometry_pixel_provider=True
    )
    mod.stage_eye_angle_sources(staged_plan, copy_backend="python", check_capacity=False)
    staged = dict(
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        staged_input_integrity_receipt=staged_plan.staged_input_integrity_receipt,
        source_physical_profile=mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET,
        verify_staged_payload=False,
        method_version=V7,
        eye_geometry_run=GEOMETRY_RUN,
    )
    with pytest.raises(ValueError, match=CUSTOM_REFUSAL):
        mod._resolve_source_plan(staged_plan.staged_zarr, **staged)
    mod._resolve_source_plan(
        staged_plan.staged_zarr, allow_custom_eye_geometry_pixel_provider=True, **staged
    )
    # The direct writer with the opt-in (serial and per-chunk workers) records it too.
    for name, extra in (("eye_direct", ()), ("eye_direct_dask", _DASK_DIRECT_ARGV)):
        eye_writer.run(
            eye_writer.build_parser().parse_args(
                [str(source), "--run-name", name, *_DIRECT_ARGV, *extra, CUSTOM_PROVIDER_FLAG]
            )
        )
        direct = dict(_open(source)[f"analysis/eye_angle_runs/{name}"].attrs)
        assert direct["eye_angle_source_contracts"]["ellipse_source"]["admission"] == sealed["admission"]
        assert direct["eye_angle_source_contracts"]["ellipse_source"]["pixel_provider"] == CUSTOM_PROVIDER


def test_custom_provider_with_unverified_pixels_needs_both_opt_ins(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(
        monkeypatch, source, record_pixel_digest=False, pixel_provider=dict(CUSTOM_PROVIDER)
    )
    with pytest.raises(ValueError, match="pixels_unverified_candidate"):
        _plan(source, tmp_path, allow_custom_eye_geometry_pixel_provider=True)
    with pytest.raises(ValueError, match=CUSTOM_REFUSAL):
        _plan(source, tmp_path, allow_unverified_eye_geometry_pixels=True)
    plan = _plan(
        source,
        tmp_path,
        allow_unverified_eye_geometry_pixels=True,
        allow_custom_eye_geometry_pixel_provider=True,
    )
    admission = plan.source_contracts["ellipse_source"]["admission"]
    assert admission["allow_unverified_eye_geometry_pixels"] is True
    assert admission["allow_custom_eye_geometry_pixel_provider"] is True
    payload = plan.to_receipt_payload()
    assert payload["allow_unverified_eye_geometry_pixels"] is True
    assert payload["allow_custom_eye_geometry_pixel_provider"] is True
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan


def _strip_pixel_provider(source: Path) -> None:
    """Rewrite the eye-geometry run as the code before the provider record wrote it."""

    root = _open(source, "a")
    run = root[GEOMETRY_PATH]
    identity = dict(run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR])
    del identity["pixel_provider"]
    restamp_record(run, EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR, identity)
    stamp_eye_geometry_run_manifest(run)
    zarr.consolidate_metadata(str(source))


NO_PROVIDER_RECORD = "records no pixel provider: it was written before"


def test_eye_geometry_run_without_provider_record_is_refused_by_name(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    plan = _plan(source, tmp_path)
    old_authority = {
        k: v
        for k, v in plan.staged_input_integrity_receipt["eye_geometry_run_authority"].items()
        if k != "pixel_provider"
    }
    _strip_pixel_provider(source)
    # The run itself (live plan) and both opt-ins together: refused by name.
    for kwargs in (
        {},
        {"allow_custom_eye_geometry_pixel_provider": True, "allow_unverified_eye_geometry_pixels": True},
    ):
        with pytest.raises(ValueError, match=NO_PROVIDER_RECORD):
            _plan(source, tmp_path, **kwargs)
    with pytest.raises(ValueError, match=NO_PROVIDER_RECORD):
        eye_writer.run(
            eye_writer.build_parser().parse_args(
                [str(source), "--run-name", "eye_direct", *_DIRECT_ARGV]
            )
        )
    # An authority sealed from such a run (resigned, no provider field).
    with pytest.raises(ValueError, match=NO_PROVIDER_RECORD):
        egs.validate_live_eye_geometry_run_authority(_open(source), _resign(old_authority))
    # v7 admission itself names the cause for an authority with no record.
    with pytest.raises(ValueError, match=NO_PROVIDER_RECORD):
        eye_writer._admit_v7_ellipse_source(
            eye_geometry=None,
            body_frame_supplier={},
            ellipse_source=dataclasses.make_dataclass("Source", ["source_authority"])(old_authority),
            row_count=ROWS,
            allow_custom_eye_geometry_pixel_provider=True,
        )


def test_edited_provider_record_is_refused(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source, pixel_provider=dict(CUSTOM_PROVIDER))
    root = _open(source, "a")
    run = root[GEOMETRY_PATH]
    original = dict(run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR])
    # Relabelled as the standard provider without resealing: the identity
    # digest no longer reproduces.
    run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR] = {
        **original,
        "pixel_provider": {"kind": "verified_pixel_reader", "factory": None},
    }
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError, match="scientific_identity_digest_mismatch"):
        _plan(source, tmp_path)
    # Resealed outside the closed vocabulary: refused as an invalid record.
    for forged in (
        {"kind": "reader", "factory": None},
        {"kind": "custom", "factory": "not a factory"},
        {"kind": "verified_pixel_reader", "factory": "m:f"},
        {"kind": "custom", "factory": "m:f", "decode_backend": "x"},
    ):
        restamp_record(run, EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR, {**original, "pixel_provider": forged})
        stamp_eye_geometry_run_manifest(run)
        zarr.consolidate_metadata(str(source))
        with pytest.raises(ValueError, match="pixel_provider_invalid"):
            _plan(source, tmp_path, allow_custom_eye_geometry_pixel_provider=True)


def test_v7_run_without_the_pixel_admission_records_is_refused_by_name(tmp_path, monkeypatch) -> None:
    source = _materialize_v7(tmp_path, monkeypatch)
    attrs = dict(_open(source)["analysis/eye_angle_runs/eye_v7"].attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    contracts = attrs["eye_angle_source_contracts"]
    ellipse_source = contracts["ellipse_source"]

    def with_source(**changes: Any) -> dict[str, Any]:
        admission_drop = changes.pop("admission_drop", ())
        source_drop = changes.pop("source_drop", ())
        block = {k: v for k, v in ellipse_source.items() if k not in source_drop}
        block["admission"] = {
            k: v for k, v in ellipse_source["admission"].items() if k not in admission_drop
        }
        return {**attrs, "eye_angle_source_contracts": {**contracts, "ellipse_source": block}}

    # Made before 7411e4a9e: no pixel admission at all.
    before_pixels = with_source(
        admission_drop=("pixels_verified_required", "allow_unverified_eye_geometry_pixels"),
        source_drop=("pixel_provider",),
    )
    message = "written before v7 recorded its eye-geometry pixel admission and must be re-made"
    with pytest.raises(ValueError, match=message):
        eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(before_pixels)
    assert any(message in error for error in eye_writer.validate_eye_angle_persisted_contract_manifests(before_pixels))
    # Made before this change: a pixel admission but no provider admission.
    before_provider = with_source(
        admission_drop=("pixel_provider_standard_required", "allow_custom_eye_geometry_pixel_provider"),
        source_drop=("pixel_provider",),
    )
    message = "written before v7 recorded which pixel provider made its eye-geometry run"
    with pytest.raises(ValueError, match=message):
        eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(before_provider)
    with pytest.raises(ValueError, match=message):
        eye_writer.require_eye_geometry_pixels_admission(before_provider["eye_angle_source_contracts"]["ellipse_source"])


def test_incomplete_eye_geometry_run_is_refused(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    _open(source, "a")[GEOMETRY_PATH].attrs["palette_run_completion_status"] = "running"
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError, match="not a complete, valid eye-geometry run: .*run_incomplete"):
        _plan(source, tmp_path)


def test_unregistered_recipe_is_refused(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    run = _open(source, "a")[GEOMETRY_PATH]
    identity = dict(run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR])
    identity["recipe"] = {**identity["recipe"], "recipe_id": "unregistered_recipe_v9"}
    restamp_record(run, EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR, identity)
    stamp_eye_geometry_run_manifest(run)
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError, match="recipe_unregistered"):
        _plan(source, tmp_path)


def test_registered_but_not_admitted_recipe_is_refused(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    monkeypatch.setattr(
        eye_writer, "EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS", frozenset({"other_v1"})
    )
    with pytest.raises(ValueError, match="does not admit eye-geometry recipe"):
        _plan(source, tmp_path)


def test_refined_run_mismatch_is_refused(tmp_path, monkeypatch) -> None:
    # (i) The eye-geometry run derives from another refined run.
    source = tmp_path / "a" / "source.zarr"
    build_v7_source(monkeypatch, source, refined_run="refined_other")
    with pytest.raises(ValueError, match="do not derive from the same refined mask run"):
        _plan(source, tmp_path / "a")
    # (ii) Same refined run name, but the subject-shape side reads another
    # refined run-manifest payload digest (like-with-like digest comparison).
    source = tmp_path / "b" / "source.zarr"
    build_v7_source(monkeypatch, source)
    install_published_evidence_seam(monkeypatch, digest_override="9" * 64)
    with pytest.raises(ValueError, match="run-manifest payload digest"):
        _plan(source, tmp_path / "b")
    # (iii) A bundle-sourced subject shape sealed another refined digest.
    install_published_evidence_seam(monkeypatch)
    root = _open(source, "a")
    shape = root[tm._SHAPE_RUN_PATH]
    binding = {
        "authorities": {
            "refined_run_path": f"refined_subject_masks_runs/{REFINED_RUN}",
            "refined_manifest_payload_digest": "8" * 64,
        }
    }
    shape.attrs["subject_shape_source_binding"] = binding
    shape.attrs["subject_shape_source_binding_sha256"] = canonical_json_sha256(binding)
    zarr.consolidate_metadata(str(source))
    context_error = pytest.raises(ValueError, match="bundle-sourced subject-shape run")
    with context_error:
        _resolve(_open(source), V7, eye_geometry_run=GEOMETRY_RUN)


def test_public_subject_shape_refined_binding_reads_returns_none_and_refuses(
    tmp_path, monkeypatch
) -> None:
    """Pin the public binding reader on the v7 fixture's subject-shape run."""

    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    shape = _open(source, "a")[tm._SHAPE_RUN_PATH]
    # None: the fixture's subject shape is not bundle-sourced.
    assert eye_writer.SUBJECT_SHAPE_SOURCE_BINDING_ATTR not in shape.attrs
    assert eye_writer.subject_shape_refined_binding(shape) is None

    # Returns the sealed authorities as stored (leading "/" kept).
    binding = {
        "authorities": {
            "refined_run_path": f"/refined_subject_masks_runs/{REFINED_RUN}",
            "refined_manifest_payload_digest": "8" * 64,
            "other": "ignored",
        }
    }
    shape.attrs["subject_shape_source_binding"] = binding
    shape.attrs["subject_shape_source_binding_sha256"] = canonical_json_sha256(binding)
    assert eye_writer.subject_shape_refined_binding(shape) == {
        "refined_run_path": f"/refined_subject_masks_runs/{REFINED_RUN}",
        "refined_manifest_payload_digest": "8" * 64,
    }

    # Refuses: the record does not reproduce its digest.
    shape.attrs["subject_shape_source_binding_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not reproduce its digest"):
        eye_writer.subject_shape_refined_binding(shape)

    # Refuses: the digest matches but the record names no authorities mapping.
    unbound = {"authorities": None}
    shape.attrs["subject_shape_source_binding"] = unbound
    shape.attrs["subject_shape_source_binding_sha256"] = canonical_json_sha256(unbound)
    with pytest.raises(ValueError, match="names no refined-run authority"):
        eye_writer.subject_shape_refined_binding(shape)


def test_refined_path_mismatch_is_refused_even_when_digests_agree(tmp_path, monkeypatch) -> None:
    """The refined-run path is compared on its own, not only through the digest."""

    import dataclasses

    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    context = _resolve(_open(source), V7, eye_geometry_run=GEOMETRY_RUN)
    authority = dict(context.ellipse_source.source_authority)
    authority["refined_source"] = {
        **authority["refined_source"],
        "run_path": "refined_subject_masks_runs/refined_other",
    }
    renamed = dataclasses.replace(context.ellipse_source, source_authority=authority)
    with pytest.raises(ValueError, match="refined run 'refined_subject_masks_runs/refined_other'"):
        eye_writer._admit_v7_ellipse_source(
            eye_geometry=context.eye_geometry,
            body_frame_supplier=context.body_frame_supplier,
            ellipse_source=renamed,
            row_count=ROWS,
        )


def test_v7_records_the_producer_and_refuses_a_dirty_one(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source, producing_commit_dirty=True)
    context = _resolve(_open(source), V7, eye_geometry_run=GEOMETRY_RUN)
    assert context.ellipse_source_contract["producer"] == {
        "producing_commit": "f" * 40,
        "producing_commit_dirty": True,
        "fisheye_version": None,
    }
    with pytest.raises(ValueError, match="produced from a dirty tree"):
        _plan(source, tmp_path)
    plan = _plan(source, tmp_path, allow_dirty_eye_geometry_producer=True)
    assert plan.to_json()["allow_dirty_eye_geometry_producer"] is True
    # The direct writer applies the same gate.
    argv = [
        str(source), "--subject-shape-run", "shape_1", "--keypoint-run", "kp_raw_1",
        "--run-name", "eye_direct", "--fps", "100", "--chunk-size", "3",
        "--smoothing-window", "3", "--quiet", "--eye-angle-method-version", V7,
        "--eye-geometry-run", GEOMETRY_RUN,
    ]
    with pytest.raises(ValueError, match="produced from a dirty tree"):
        eye_writer.run(eye_writer.build_parser().parse_args(argv))
    eye_writer.run(eye_writer.build_parser().parse_args([*argv, "--allow-dirty-eye-geometry-producer"]))
    direct = _open(source)["analysis/eye_angle_runs/eye_direct"]
    assert direct.attrs["eye_angle_source_contracts"]["ellipse_source"]["producer"]["producing_commit_dirty"] is True


def test_default_plan_bytes_carry_no_override_and_v5_v6_refuse_it(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    plan = _plan(source, tmp_path)
    assert "allow_dirty_eye_geometry_producer" not in plan.to_json()
    assert plan.source_contracts["ellipse_source"]["producer"]["producing_commit_dirty"] is False
    for version in (V5, V6):
        with pytest.raises(ValueError, match="applies only to"):
            mod.build_eye_angle_materialization_plan(
                source,
                scratch_root=tmp_path / f"scratch_{version}",
                run_name="eye_other",
                eye_angle_method_version=version,
                allow_dirty_eye_geometry_producer=True,
                **tmv6._MATERIALIZE_ARGS,
            )


def test_row_identity_and_row_count_mismatch_are_refused(tmp_path, monkeypatch) -> None:
    source = tmp_path / "a" / "source.zarr"
    build_v7_source(monkeypatch, source, instance_key=np.arange(101, 101 + ROWS))
    with pytest.raises(ValueError, match="row-identity digest"):
        _plan(source, tmp_path / "a")
    source = tmp_path / "b" / "source.zarr"
    tmv6.build_v6_source(monkeypatch, source, rows=ROWS)
    install_published_evidence_seam(monkeypatch)
    write_eye_geometry_run(_open(source, "a"), rows=ROWS - 1)
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError, match=f"has {ROWS - 1} rows"):
        _plan(source, tmp_path / "b")


def test_subject_shape_authorities_cannot_stand_in_for_the_eye_geometry_run(
    tmp_path, monkeypatch
) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    v7_plan = _plan(source, tmp_path)
    v5_plan = mod.build_eye_angle_materialization_plan(
        source, scratch_root=tmp_path / "scratch_v5", run_name="eye_v5", **tmv6._MATERIALIZE_ARGS
    )
    v1 = v5_plan.staged_input_integrity_receipt["subject_shape_authority"]
    v3 = v7_plan.staged_input_integrity_receipt["subject_shape_authority"]
    assert (v1["schema_version"], v3["schema_version"]) == (1, 3)
    v2 = _resign({**v1, "schema_version": 2})
    v4 = _resign({**v3, "schema_version": 4})
    mod.stage_eye_angle_sources(v7_plan, copy_backend="python", check_capacity=False)
    staged = _open(v7_plan.staged_zarr)
    receipt = v7_plan.staged_input_integrity_receipt
    for authority in (v1, v2, v3, v4):
        with pytest.raises(ValueError, match="invalid or tampered: authority_invalid"):
            egs.resolve_eye_geometry_run_ellipse_source(
                staged,
                eye_geometry_run=GEOMETRY_RUN,
                _staged_eye_geometry_run_authority=authority,
            )
        forged = _resign(
            {
                **receipt,
                "eye_geometry_run_authority": authority,
                "eye_geometry_run_authority_sha256": authority["record_sha256"],
            }
        )
        with pytest.raises(ValueError, match="Nested eye-geometry run authority is invalid"):
            eye_writer._canonical_staged_input_integrity_receipt(forged)


def test_v7_admission_requires_the_exact_eye_geometry_descriptor(tmp_path, monkeypatch) -> None:
    """Admission compares the sealed descriptor with the eye-geometry one exactly
    and refuses a pre-release one by name (staged and direct)."""

    import dataclasses

    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    live = egs.resolve_eye_geometry_run_ellipse_source(_open(source), eye_geometry_run=GEOMETRY_RUN)

    def admit(descriptor):
        authority = {**live.source_authority, "ellipse_descriptor": descriptor}
        return eye_writer._admit_v7_ellipse_source(
            eye_geometry=None,
            body_frame_supplier={},
            ellipse_source=dataclasses.replace(live, source_authority=authority),
            row_count=ROWS,
        )

    with pytest.raises(ValueError, match="pre-release eye-geometry descriptor.*must be re-made"):
        admit(dict(PRE_RELEASE_ELLIPSE_DESCRIPTOR))
    with pytest.raises(ValueError, match="not the eye-geometry moment-equivalent descriptor"):
        admit({**EYE_GEOMETRY_ELLIPSE_DESCRIPTOR, "ellipse_kind": "fitted_to_outline"})
    with pytest.raises(ValueError, match="not the eye-geometry moment-equivalent descriptor"):
        admit({**EYE_GEOMETRY_ELLIPSE_DESCRIPTOR, "profile_id": "roi_local_px.top_left_y_down.v1"})

    # A staged authority sealed from a pre-release run (descriptor and
    # component attrs) is refused by name before any array is compared.
    plan = _plan(source, tmp_path)
    mod.stage_eye_angle_sources(plan, copy_backend="python", check_capacity=False)
    authority = plan.staged_input_integrity_receipt["eye_geometry_run_authority"]
    old_components = {
        name: {**attrs, "ellipse_descriptor": dict(PRE_RELEASE_ELLIPSE_DESCRIPTOR)}
        for name, attrs in authority["component_attrs"].items()
    }
    old = _resign(
        {
            **authority,
            "ellipse_descriptor": dict(PRE_RELEASE_ELLIPSE_DESCRIPTOR),
            "component_attrs": old_components,
        }
    )
    with pytest.raises(ValueError, match="pre-release eye-geometry descriptor"):
        egs.resolve_eye_geometry_run_ellipse_source(
            _open(plan.staged_zarr),
            eye_geometry_run=GEOMETRY_RUN,
            _staged_eye_geometry_run_authority=old,
        )
    with pytest.raises(ValueError, match="pre-release eye-geometry descriptor"):
        egs.validate_live_eye_geometry_run_authority(_open(source), old)


def test_tampered_eye_geometry_authority_is_refused(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    plan = _plan(source, tmp_path)
    mod.stage_eye_angle_sources(plan, copy_backend="python", check_capacity=False)
    staged = _open(plan.staged_zarr)
    authority = plan.staged_input_integrity_receipt["eye_geometry_run_authority"]
    resolve = lambda record, verify=True: egs.resolve_eye_geometry_run_ellipse_source(  # noqa: E731
        staged,
        eye_geometry_run=GEOMETRY_RUN,
        _staged_eye_geometry_run_authority=record,
        _verify_staged_payload=verify,
    )
    assert resolve(authority).source_authority == authority
    # Edited without resealing: the self-digest no longer reproduces.
    with pytest.raises(ValueError, match="authority_digest_mismatch"):
        resolve({**authority, "pixels_verified": False})
    # Resealed with a forged array digest: the staged payload disagrees.
    allowed = {
        **authority["allowed_arrays"],
        "components/eye_left/ellipse_params": {
            **authority["allowed_arrays"]["components/eye_left/ellipse_params"],
            "content_sha256": "0" * 64,
        },
    }
    with pytest.raises(ValueError, match="allowed_arrays content digest"):
        resolve(_resign({**authority, "allowed_arrays": allowed}))
    # Resealed with forged attrs: the staged run attrs disagree.
    attrs = {**authority["source_contract_attrs"], "eye_geometry_candidate_status": "x"}
    with pytest.raises(ValueError, match="attrs differ from its authority"):
        resolve(_resign({**authority, "source_contract_attrs": attrs}))
    # A staged payload edit is caught against the sealed digest.
    root = _open(plan.staged_zarr, "a")
    node = root[f"{GEOMETRY_PATH}/components/eye_right/ellipse_params"]
    values = np.asarray(node[:])
    values[0, 4] = 1.0
    node[...] = values
    with pytest.raises(ValueError, match="allowed_arrays content digest"):
        resolve(authority)


def test_stale_eye_geometry_authority_is_refused_at_apply(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    plan = _plan(source, tmp_path)
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    root = _open(source, "a")
    run = root[GEOMETRY_PATH]
    node = run["components/eye_left/ellipse_params"]
    values = np.asarray(node[:])
    values[0, 4] = (float(values[0, 4]) + 1.0) % 180.0
    node[...] = values
    stamp_eye_geometry_run_manifest(run)
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError, match="authority_stale"):
        egs.validate_live_eye_geometry_run_authority(
            _open(source), plan.staged_input_integrity_receipt["eye_geometry_run_authority"]
        )
    with pytest.raises(RuntimeError, match="eye-geometry run authority is stale or invalid"):
        mod.apply_eye_angle_materialization_plan(
            receipt, copy_backend="python", check_capacity=False
        )
    assert "eye_angle_runs" not in _open(source).get("analysis", {})


# ---------------------------------------------------------------------------
# (f) Receipt and plan reuse across methods.
# ---------------------------------------------------------------------------


def test_v6_and_v7_receipts_and_plans_are_not_interchangeable(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    root = _open(source)
    v6_context = _resolve(root, V6)
    v7_context = _resolve(root, V7, eye_geometry_run=GEOMETRY_RUN)
    v2 = eye_writer._build_staged_eye_angle_input_integrity_receipt(
        v6_context, chunk_rows=3, fps=100.0, fps_source="cli_override"
    )
    v3 = eye_writer._build_staged_eye_angle_input_integrity_receipt(
        v7_context, chunk_rows=3, fps=100.0, fps_source="cli_override"
    )
    assert (v2["schema_version"], v3["schema_version"]) == (2, 3)
    eye_writer._validate_staged_eye_angle_input_integrity_receipt(v7_context, v3, verify_payload=True)
    with pytest.raises(ValueError, match="version 2 cannot drive eye_angle_analysis.v7"):
        eye_writer._validate_staged_eye_angle_input_integrity_receipt(
            v7_context, v2, verify_payload=False
        )
    with pytest.raises(ValueError, match="version 3 cannot drive eye_angle_analysis.v6"):
        eye_writer._validate_staged_eye_angle_input_integrity_receipt(
            v6_context, v3, verify_payload=False
        )
    # Relabelling a v3 receipt as v2 (or the reverse) is refused.
    relabelled = {
        k: v
        for k, v in v3.items()
        if k not in {"eye_geometry_run_authority", "eye_geometry_run_authority_sha256"}
    }
    with pytest.raises(ValueError):
        eye_writer._canonical_staged_input_integrity_receipt(
            _resign({**relabelled, "eye_angle_method_version": V6, "schema_version": 2})
        )
    with pytest.raises(ValueError, match="v3 receipt must name eye_angle_analysis.v7"):
        eye_writer._canonical_staged_input_integrity_receipt(
            _resign({**v3, "eye_angle_method_version": V6})
        )
    # The v7 worker snapshot reads the eye-geometry ellipses: a v2 chunk with
    # the same inventory but subject-shape payloads does not attest it.
    snapshot = eye_writer._load_eye_angle_chunk_input_snapshot(v7_context, start_row=0, stop_row=3)
    with pytest.raises(ValueError, match="ellipse_params: payload changed"):
        eye_writer._validate_chunk_snapshot_against_receipt(snapshot, v2["chunks"][0])

    # Plans: a v6 admission receipt cannot be applied as v7 and vice versa.
    v7_plan = _plan(source, tmp_path)
    v6_plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch_v6",
        run_name="eye_v6",
        eye_angle_method_version=V6,
        **tmv6._MATERIALIZE_ARGS,
    )
    common = dict(tmv6._MATERIALIZE_ARGS)
    common.pop("subject_shape_run")
    common.pop("keypoint_run")
    request = dict(
        source_zarr=source,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        subject_shape_candidate_owner=None,
        storage_profile=v7_plan.storage_profile_id,
        native_threads=v7_plan.native_threads,
        **common,
    )
    with pytest.raises(ValueError, match="eye_angle_method_version differs"):
        mod._validate_reused_plan_request(
            v6_plan,
            scratch_root=v6_plan.scratch_root,
            run_name="eye_v6",
            eye_angle_method_version=V7,
            eye_geometry_run=GEOMETRY_RUN,
            **request,
        )
    with pytest.raises(ValueError, match="eye_angle_method_version differs"):
        mod._validate_reused_plan_request(
            v7_plan,
            scratch_root=v7_plan.scratch_root,
            run_name="eye_v7",
            eye_angle_method_version=V6,
            **request,
        )
    with pytest.raises(ValueError, match="eye_geometry_run differs"):
        mod._validate_reused_plan_request(
            v7_plan,
            scratch_root=v7_plan.scratch_root,
            run_name="eye_v7",
            eye_angle_method_version=V7,
            eye_geometry_run="eye_geometry_2026-12-21_00-00-01",
            **request,
        )
    with pytest.raises(ValueError, match="eye_geometry_run differs"):
        mod._validate_reused_plan_request(
            v6_plan,
            scratch_root=v6_plan.scratch_root,
            run_name="eye_v6",
            eye_angle_method_version=V6,
            eye_geometry_run=GEOMETRY_RUN,
            **request,
        )


def test_full_payload_source_audit_replays_the_planned_method(tmp_path, monkeypatch) -> None:
    """The diagnostic full-payload audit resolves with the plan's method (and,
    for v7, its eye-geometry run).  Before v7 it always resolved as v5, so a
    v6 plan was reported as changed; both are now current."""

    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    v7_plan = _plan(source, tmp_path)
    v6_plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch_v6",
        run_name="eye_v6",
        eye_angle_method_version=V6,
        **tmv6._MATERIALIZE_ARGS,
    )
    for plan in (v7_plan, v6_plan):
        audit = mod.audit_eye_angle_source_revision_full_payload(plan)
        assert audit["status"] == "current", audit["errors"]


# ---------------------------------------------------------------------------
# (g) Flat source attrs: on v7 they name the eye-geometry run that supplied the
# ellipses; v5/v6 keep naming the subject-shape run.  Readers and the runtime
# verifier refuse the pre-release v7 form (flat attrs naming subject shape).
# ---------------------------------------------------------------------------

_FLAT_SOURCE_ATTRS = (
    "source_eye_geometry_stage",
    "source_eye_geometry_run",
    "source_geometry_kind",
    "source_subject_shape_run",
    "source_refined_eye_run",
    "source_refined_subject_masks_run",
)


def _materialize_v7(tmp_path: Path, monkeypatch, *, run_name: str = "eye_v7") -> Path:
    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name=run_name,
        eye_angle_method_version=V7,
        eye_geometry_run=GEOMETRY_RUN,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    return source


def _old_form(attrs: dict[str, Any]) -> dict[str, Any]:
    """The pre-release v7 flat attrs: the subject-shape run as the source."""

    return {
        **attrs,
        "source_eye_geometry_stage": "analysis/subject_shape_runs",
        "source_eye_geometry_run": "shape_1",
        "source_geometry_kind": "subject_shape_eye_geometry",
    }


def test_v7_flat_source_attrs_name_the_eye_geometry_run(tmp_path, monkeypatch) -> None:
    from fisheye.shared.run_lineage_fingerprint import (
        build_best_effort_run_lineage_payload,
    )

    source = _materialize_v7(tmp_path, monkeypatch)
    run = _open(source)["analysis/eye_angle_runs/eye_v7"]
    attrs = dict(run.attrs)
    assert {name: attrs[name] for name in _FLAT_SOURCE_ATTRS} == {
        "source_eye_geometry_stage": "analysis/eye_geometry_runs",
        "source_eye_geometry_run": GEOMETRY_RUN,
        "source_geometry_kind": "eye_geometry_run_eye_geometry",
        "source_subject_shape_run": "shape_1",
        "source_refined_eye_run": None,
        "source_refined_subject_masks_run": attrs["eye_angle_source_contracts"][
            "eye_geometry"
        ]["source_refined_subject_masks_run"],
    }
    assert eye_writer.EYE_ANGLE_V7_SOURCE_GEOMETRY_KIND == "eye_geometry_run_eye_geometry"
    assert eye_writer.v7_ellipse_eye_geometry_run_from_attrs(attrs) == GEOMETRY_RUN
    # The sealed contract records are unchanged in shape: eye_geometry is the
    # subject-shape supplier, ellipse_source the eye-geometry run.
    contracts = attrs["eye_angle_source_contracts"]
    assert contracts["eye_geometry"]["run_name"] == "shape_1"
    assert contracts["eye_geometry"]["geometry_kind"] == "subject_shape_eye_geometry"
    assert contracts["ellipse_source"]["run_name"] == GEOMETRY_RUN
    # Provenance arguments and the manifest input ids are deliberately unchanged.
    assert attrs["provenance"]["arguments"]["eye_geometry_run"] == "shape_1"
    assert attrs["provenance"]["arguments"]["ellipse_eye_geometry_run"] == GEOMETRY_RUN
    # The best-effort lineage source refs now carry the true ellipse source.
    refs = build_best_effort_run_lineage_payload("eye_angle_run", run)["source_refs"]
    assert refs["source_eye_geometry_run"] == GEOMETRY_RUN
    assert refs["source_subject_shape_run"] == "shape_1"


def test_v7_direct_writer_flat_source_attrs_match_the_materializer(
    tmp_path, monkeypatch
) -> None:
    source = _materialize_v7(tmp_path, monkeypatch)
    args = eye_writer.build_parser().parse_args(
        [
            str(source), "--subject-shape-run", "shape_1", "--keypoint-run", "kp_raw_1",
            "--run-name", "eye_direct", "--fps", "100", "--chunk-size", "3",
            "--smoothing-window", "3", "--quiet", "--eye-angle-method-version", V7,
            "--eye-geometry-run", GEOMETRY_RUN,
        ]
    )
    eye_writer.run(args)
    parent = _open(source)["analysis/eye_angle_runs"]
    direct = dict(parent["eye_direct"].attrs)
    materialized = dict(parent["eye_v7"].attrs)
    assert {name: direct[name] for name in _FLAT_SOURCE_ATTRS} == {
        name: materialized[name] for name in _FLAT_SOURCE_ATTRS
    }
    assert direct["source_eye_geometry_run"] == GEOMETRY_RUN


def test_v6_flat_source_attrs_still_name_the_subject_shape_run(tmp_path, monkeypatch) -> None:
    """v6 (and v5, same branch) write the flat attrs exactly as before v7."""

    from fisheye.shared.run_lineage_fingerprint import (
        build_best_effort_run_lineage_payload,
    )

    source = tmp_path / "source.zarr"
    build_v7_source(monkeypatch, source)
    monkeypatch.setattr(mod, "emit_eye_angle_stage_completion", lambda *a, **k: True)
    for version, run_name in ((V6, "eye_v6"), (V5, "eye_v5")):
        result = tm._apply_receipt_bound_eye_angles(
            source,
            scratch_root=tmp_path / f"scratch_{run_name}",
            run_name=run_name,
            eye_angle_method_version=version,
            copy_backend="python",
            apply=True,
            check_capacity=False,
            **tmv6._MATERIALIZE_ARGS,
        )
        assert result["status"] == "complete"
        run = _open(source)[f"analysis/eye_angle_runs/{run_name}"]
        attrs = dict(run.attrs)
        geometry = attrs["eye_angle_source_contracts"]["eye_geometry"]
        # The pre-change expressions: the subject-shape source names itself.
        expected = {
            "source_eye_geometry_stage": geometry["stage_group"],
            "source_eye_geometry_run": geometry["run_name"],
            "source_geometry_kind": geometry["geometry_kind"],
            "source_subject_shape_run": geometry["source_subject_shape_run"],
        }
        assert {name: attrs[name] for name in expected} == expected
        assert expected == {
            "source_eye_geometry_stage": "analysis/subject_shape_runs",
            "source_eye_geometry_run": "shape_1",
            "source_geometry_kind": "subject_shape_eye_geometry",
            "source_subject_shape_run": "shape_1",
        }
        refs = build_best_effort_run_lineage_payload("eye_angle_run", run)["source_refs"]
        assert {name: refs[name] for name in expected} == expected
        with pytest.raises(ValueError, match="Only eye_angle_analysis.v7"):
            eye_writer.v7_ellipse_eye_geometry_run_from_attrs(attrs)


def test_v7_eye_angle_run_sealed_from_a_pre_release_eye_geometry_run_is_refused(
    tmp_path, monkeypatch
) -> None:
    """Readers of a v7 run's flat attrs (runtime verifier, cohort export,
    overlays) refuse one whose sealed ellipse source carries the pre-release
    eye-geometry descriptor."""

    source = _materialize_v7(tmp_path, monkeypatch)
    attrs = dict(_open(source)["analysis/eye_angle_runs/eye_v7"].attrs)
    assert eye_writer.v7_ellipse_eye_geometry_run_from_attrs(attrs) == GEOMETRY_RUN
    contracts = attrs["eye_angle_source_contracts"]
    old = {
        **attrs,
        "eye_angle_source_contracts": {
            **contracts,
            "ellipse_source": {
                **contracts["ellipse_source"],
                "ellipse_descriptor": dict(PRE_RELEASE_ELLIPSE_DESCRIPTOR),
            },
        },
    }
    with pytest.raises(ValueError, match="pre-release eye-geometry descriptor.*re-make"):
        eye_writer.v7_ellipse_eye_geometry_run_from_attrs(old)
    _rewrite_run_attrs(source, "eye_v7", {"eye_angle_source_contracts": old["eye_angle_source_contracts"]})
    refused = _verify_v7(source)
    assert refused.available is False
    assert "pre-release eye-geometry descriptor" in (refused.reason or "")


def _rewrite_run_attrs(source: Path, run_name: str, updates: dict[str, Any]) -> None:
    root = _open(source, "a")
    root[f"analysis/eye_angle_runs/{run_name}"].attrs.update(updates)
    zarr.consolidate_metadata(str(source))


def _verify_v7(source: Path, subject_shape: str = "shape_1"):
    from fisheye.analysis_workflows.execution_profiles import (
        SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    from fisheye.analysis_workflows.runtime_verification import (
        verify_persisted_stage_output,
    )

    return verify_persisted_stage_output(
        source,
        "eye_angles",
        requested_run="eye_v7",
        dependency_runs={"subject_shape": subject_shape},
        execution_profile_id=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )


def test_runtime_verifier_binds_v7_flat_attrs_to_the_eye_geometry_run(
    tmp_path, monkeypatch
) -> None:
    source = _materialize_v7(tmp_path, monkeypatch)
    accepted = _verify_v7(source)
    assert accepted.available is True, accepted.reason

    wrong_shape = _verify_v7(source, subject_shape="another_shape")
    assert wrong_shape.available is False
    assert "planned subject-shape authority" in (wrong_shape.reason or "")

    attrs = dict(_open(source)["analysis/eye_angle_runs/eye_v7"].attrs)
    _rewrite_run_attrs(source, "eye_v7", _old_form(attrs))
    old_form = _verify_v7(source)
    assert old_form.available is False
    assert "pre-release eye_angle_analysis.v7 attribute form" in (old_form.reason or "")
    assert "re-made" in (old_form.reason or "")

    _rewrite_run_attrs(
        source,
        "eye_v7",
        {
            "source_eye_geometry_stage": "analysis/eye_geometry_runs",
            "source_eye_geometry_run": "eye_geometry_2026-12-21_99-99-99",
            "source_geometry_kind": "eye_geometry_run_eye_geometry",
        },
    )
    other_run = _verify_v7(source)
    assert other_run.available is False
    assert "do not name its sealed eye-geometry run" in (other_run.reason or "")

    # The subject-shape run in the eye-geometry attrs with a correct stage is
    # still refused (it is not the sealed eye-geometry run).
    _rewrite_run_attrs(
        source, "eye_v7", {"source_eye_geometry_run": "shape_1"}
    )
    shape_in_geometry_attr = _verify_v7(source)
    assert shape_in_geometry_attr.available is False

    _rewrite_run_attrs(
        source,
        "eye_v7",
        {name: attrs[name] for name in _FLAT_SOURCE_ATTRS},
    )
    assert _verify_v7(source).available is True


def test_overlay_and_gaze_review_refuse_v7_without_falling_back(tmp_path, monkeypatch) -> None:
    from fisheye.analysis import gaze_convention_validation as gaze
    from fisheye.visualization import visualize_eye_angle_overlays as overlays

    source = _materialize_v7(tmp_path, monkeypatch)
    root = _open(source)
    attrs = dict(root["analysis/eye_angle_runs/eye_v7"].attrs)

    with pytest.raises(RuntimeError, match="overlays are not supported") as excinfo:
        overlays._resolve_eye_angle_geometry_source(root, run_attrs=attrs)
    assert GEOMETRY_RUN in str(excinfo.value)
    with pytest.raises(ValueError, match="review overlays are not supported"):
        gaze._resolve_review_geometry(root, attrs, allow_ineligible_candidate=True)

    old = _old_form(attrs)
    with pytest.raises(ValueError, match="pre-release eye_angle_analysis.v7 attribute form"):
        overlays._resolve_eye_angle_geometry_source(root, run_attrs=old)
    with pytest.raises(ValueError, match="pre-release eye_angle_analysis.v7 attribute form"):
        gaze._resolve_review_geometry(root, old, allow_ineligible_candidate=True)

    # v6/v5 attrs pass the v7 guard untouched.
    assert overlays._refuse_v7_overlay(dict(attrs, method_version=V6)) is None


# ---------------------------------------------------------------------------
# (g) Array-schema text: v7 says moment-equivalent; v5/v6 bytes unchanged.
# ---------------------------------------------------------------------------

from fisheye.shared import eye_angle_schema as eas  # noqa: E402

_V7_SUPPORT_FILLS = {
    "support/ellipse_major": (
        "finite positive moment-equivalent major-axis length when available: "
        "4 * sqrt(largest eigenvalue) of the weighted position covariance of the "
        "eye-geometry run (a spread of the weighted pixels, not the eye's extent; "
        "not fitted); NaN is the only unavailable or invalid sentinel"
    ),
    "support/ellipse_minor": (
        "finite positive moment-equivalent minor-axis length when available: "
        "4 * sqrt(smallest eigenvalue) of the weighted position covariance of the "
        "eye-geometry run (a spread of the weighted pixels, not the eye's extent; "
        "not fitted); NaN is the only unavailable or invalid sentinel"
    ),
    "support/ellipse_ratio": (
        "finite moment-equivalent minor divided by moment-equivalent major when "
        "available; NaN is the only unavailable or invalid sentinel"
    ),
}
_V6_SUPPORT_FILLS = {
    "support/ellipse_major": (
        "finite positive fitted major-axis length when available; NaN is the only "
        "unavailable or invalid sentinel"
    ),
    "support/ellipse_minor": (
        "finite positive fitted minor-axis length when available; NaN is the only "
        "unavailable or invalid sentinel"
    ),
    "support/ellipse_ratio": (
        "finite minor divided by major when available; NaN is the only "
        "unavailable or invalid sentinel"
    ),
}
# canonical_exact_json_bytes SHA-256 of eye_angle_array_schema_manifest for 37
# rows, 11 frames, bundle width 16, captured before the v7 text change: the
# v5/v6 array-schema attribute bytes must never move.
_PINNED_ARRAY_SCHEMA_SHA256 = {
    ("eye_angle_analysis.v5", False): "f2e7804e70e439ce29b2296fe15d95f67af820bdf4a140e3b75053c7bf9bbb43",
    ("eye_angle_analysis.v5", True): "03709df059f039b301ebbfd5ab85b1cda419fd0ba262b148fff51c76696e97b1",
    ("eye_angle_analysis.v6", False): "8186532f69424a06f325371e282204f1871c71639637f0aa530ba41fecdc6028",
    ("eye_angle_analysis.v6", True): "a595b199924604b3e3f935100ff809cf261332b05ef9393f1296567f33e9ad5f",
    ("eye_angle_analysis.v7", False): "8a7dd7fa5737705158feecb8a84e8738b86a2f4e80d1e96d2ef51ede68f05a21",
    ("eye_angle_analysis.v7", True): "9aab6f2e038906c599aea3f58b40fb5966871973377c6d0867d1ca6aac7ebb1a",
}


def _dimensions_for(method_version: str) -> eas.EyeAngleDimensions:
    return eas.eye_angle_dimensions_from_run_attrs(
        {
            "method_version": method_version,
            "num_detections": 37,
            "num_frames": 11,
            "angle_column_order_contract": {"semantic_bundle_width": 16},
        }
    )


@pytest.mark.parametrize(("method_version", "adopted"), sorted(_PINNED_ARRAY_SCHEMA_SHA256))
def test_array_schema_bytes_are_pinned_per_method_version(method_version, adopted) -> None:
    manifest = eas.eye_angle_array_schema_manifest(
        _dimensions_for(method_version), byte_planner_adopted=adopted
    )
    digest = hashlib.sha256(eas.canonical_exact_json_bytes(manifest)).hexdigest()
    assert digest == _PINNED_ARRAY_SCHEMA_SHA256[(method_version, adopted)]


def test_v7_array_schema_says_moment_equivalent_and_only_that_differs() -> None:
    v6 = eas.eye_angle_array_schema_manifest(_dimensions_for(V6))
    v7 = eas.eye_angle_array_schema_manifest(_dimensions_for(V7))
    assert _dimensions_for(V7).moment_equivalent_ellipses is True
    assert _dimensions_for(V6).moment_equivalent_ellipses is False
    v6_arrays = {item["path"]: item for item in v6["arrays"]}
    v7_arrays = {item["path"]: item for item in v7["arrays"]}
    assert list(v6_arrays) == list(v7_arrays) and len(v7_arrays) == 47
    for path, fill in _V7_SUPPORT_FILLS.items():
        assert v7_arrays[path]["fill_semantics"] == fill
        assert v6_arrays[path]["fill_semantics"] == _V6_SUPPORT_FILLS[path]
        assert {k: v for k, v in v7_arrays[path].items() if k != "fill_semantics"} == {
            k: v for k, v in v6_arrays[path].items() if k != "fill_semantics"
        }
    for path in set(v7_arrays) - set(_V7_SUPPORT_FILLS):
        assert v7_arrays[path] == v6_arrays[path], path
    assert {k: v for k, v in v7.items() if k != "arrays"} == {
        k: v for k, v in v6.items() if k != "arrays"
    }
    assert "positive fitted" not in json.dumps(v7["arrays"])
    with pytest.raises(ValueError, match="median-filtered"):
        eas.EyeAngleDimensions(n_roi_rows=1, n_frames=1, moment_equivalent_ellipses=True)


def test_array_schema_text_is_refused_across_method_versions() -> None:
    v6_dims, v7_dims = _dimensions_for(V6), _dimensions_for(V7)

    def manifest_issues(dimensions, persisted):
        issues = eas.validate_eye_angle_compact_arrays(
            {}, dimensions=dimensions, persisted_manifest=persisted
        )
        return [i for i in issues if i.path == eas.EYE_ANGLE_ARRAY_SCHEMA_ATTR]

    # A v7 run carrying the v6 (fitted) text: the named pre-release refusal.
    for adopted in (False, True):
        issues = manifest_issues(
            v7_dims, eas.eye_angle_array_schema_manifest(v6_dims, byte_planner_adopted=adopted)
        )
        assert [i.code for i in issues] == [eas.EYE_ANGLE_PRE_RELEASE_V7_ARRAY_SCHEMA_ISSUE]
        assert "pre-release eye-angle array schema" in issues[0].message
        assert "must be re-made" in issues[0].message
    # A v6 run carrying the v7 text: refused as a mismatch.
    issues = manifest_issues(v6_dims, eas.eye_angle_array_schema_manifest(v7_dims))
    assert [i.code for i in issues] == ["array_schema_manifest_mismatch"]
    # Each version accepts its own.
    assert manifest_issues(v7_dims, eas.eye_angle_array_schema_manifest(v7_dims)) == []
    assert manifest_issues(v6_dims, eas.eye_angle_array_schema_manifest(v6_dims)) == []


def test_v7_run_persists_the_moment_equivalent_schema_and_readers_accept_it(
    tmp_path, monkeypatch
) -> None:
    from fisheye.analysis.eye_angle_schema import validate_eye_angle_compact_run

    source = _materialize_v7(tmp_path, monkeypatch)
    run = _open(source)["analysis/eye_angle_runs/eye_v7"]
    attrs = dict(run.attrs)
    persisted = attrs[eas.EYE_ANGLE_ARRAY_SCHEMA_ATTR]
    fills = {item["path"]: item["fill_semantics"] for item in persisted["arrays"]}
    for path, fill in _V7_SUPPORT_FILLS.items():
        assert fills[path] == fill
    assert validate_eye_angle_compact_run(run) == ()
    assert _verify_v7(source).available is True
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    canary = bind_eye_trace_source(
        root,
        zarr_path=source,
        eye_angle_run="eye_v7",
        authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    )
    assert canary["source_method_version"] == V7

    # The same run rewritten with the pre-release (v6, fitted) text is refused
    # by the validator, the runtime verifier and the eye-trace binding.
    pre_release = eas.eye_angle_array_schema_manifest(
        dataclasses.replace(
            eas.eye_angle_dimensions_from_run_attrs(attrs), moment_equivalent_ellipses=False
        ),
        byte_planner_adopted=persisted["byte_planner_adopted"],
    )
    _rewrite_run_attrs(source, "eye_v7", {eas.EYE_ANGLE_ARRAY_SCHEMA_ATTR: pre_release})
    run = _open(source)["analysis/eye_angle_runs/eye_v7"]
    codes = {i.code for i in validate_eye_angle_compact_run(run)}
    assert eas.EYE_ANGLE_PRE_RELEASE_V7_ARRAY_SCHEMA_ISSUE in codes
    assert "array_schema_manifest_mismatch" not in codes
    refused = _verify_v7(source)
    assert refused.available is False
    assert "pre-release eye-angle array schema" in (refused.reason or "")
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    with pytest.raises(EyeAngleIOError, match="pre-release eye-angle array schema"):
        bind_eye_trace_source(
            root,
            zarr_path=source,
            eye_angle_run="eye_v7",
            authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
        )


# ---------------------------------------------------------------------------
# (h) The refined-evidence digest comparison with the REAL published evidence.
#
# The tests above stub ``_published_refined_eye_assignment``.  Here a recording
# bundle is published through the real bundle and core publishers (refined run
# with a core run_manifest, source run manifest and on-disk source-validation
# sidecar carrying the producer evidence), the real
# ``build_refined_eye_assignment_evidence`` reads it, and the real v7 admission
# compares its run_manifest_payload_digest with the eye-geometry authority's.
# ---------------------------------------------------------------------------


def _real_published_evidence(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tests.unit.fisheye import test_refined_eye_assignment_published_evidence as tpe

    published = tpe._publish(
        tmp_path / "published",
        monkeypatch,
        eye_left=(tpe.COMPONENT_METHOD, tpe.COMPONENT_PARAMETERS),
    )
    published_root = zarr.open_group(str(published), mode="r", use_consolidated=False)
    # Not the stub: the real reader of the published chain.
    assert egs._published_refined_eye_assignment.__module__ == egs.__name__
    evidence = egs.build_refined_eye_assignment_evidence(published_root, tpe.RUN)
    manifest = dict(published_root[tpe.RUN_PATH].attrs["run_manifest"])
    # The real chain was read: version-2 evidence binding the manifest digest.
    assert evidence["evidence_source"] == egs.REFINED_EYE_ASSIGNMENT_EVIDENCE_PUBLISHED_RECEIPT_SOURCE
    assert evidence["run_manifest_payload_digest"] == manifest["payload_digest"]
    return SimpleNamespace, tpe, evidence, manifest


def _admit_against_real_evidence(tmp_path, monkeypatch, *, geometry_digest):
    SimpleNamespace, tpe, evidence, manifest = _real_published_evidence(tmp_path, monkeypatch)
    source = tmp_path / "v7" / "source.zarr"
    build_v7_source(monkeypatch, source)
    live = egs.resolve_eye_geometry_run_ellipse_source(_open(source), eye_geometry_run=GEOMETRY_RUN)
    authority = json.loads(json.dumps(live.source_authority))
    authority["refined_source"]["run_path"] = tpe.RUN_PATH
    authority["refined_source"]["run_manifest_payload_digest"] = (
        manifest["payload_digest"] if geometry_digest is None else geometry_digest
    )
    subject_shape = SimpleNamespace(
        source_refined_subject_run=tpe.RUN,
        group=SimpleNamespace(attrs={}),
        group_path="analysis/subject_shape_runs/shape_published",
        source_authority={
            "canonical_publication": {
                "row_identity_sha256": authority["row_identity"]["record_sha256"]
            }
        },
    )
    return eye_writer._admit_v7_ellipse_source(
        eye_geometry=subject_shape,
        body_frame_supplier={"source_eye_assignment": evidence},
        ellipse_source=dataclasses.replace(live, source_authority=authority),
        row_count=ROWS,
    ), manifest


def test_v7_admission_matches_real_published_refined_evidence(tmp_path, monkeypatch) -> None:
    contract, manifest = _admit_against_real_evidence(tmp_path, monkeypatch, geometry_digest=None)
    admission = contract["admission"]
    assert admission["refined_run_manifest_payload_digest"] == manifest["payload_digest"]
    assert admission["refined_digest_compared_with"] == [
        "subject_shape.refined_eye_assignment_evidence.run_manifest_payload_digest"
    ]


def test_v7_admission_refuses_a_digest_differing_from_real_published_evidence(
    tmp_path, monkeypatch
) -> None:
    with pytest.raises(
        ValueError,
        match=r"do not derive from the same refined mask run: refined run-manifest "
        r"payload digest 0{64} \(eye geometry\) vs [0-9a-f]{64} \(subject-shape refined evidence\)",
    ):
        _admit_against_real_evidence(tmp_path, monkeypatch, geometry_digest="0" * 64)
