"""eye_angle_analysis.v6 through the staged-input workflow materializer.

Section (a) pins the v5 materializer plan, staged subject-shape authority and
staged-input receipt to goldens captured at HEAD ad32a5e15, before the
body-frame staged authority existed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.analysis_workflows.materializers import eye_angles as mod
from tests.unit.fisheye import test_eye_angle_materializer as tm

# Captured at HEAD ad32a5e15 from the shared materializer fixture
# (``tm._admission_fixture``) with tmp paths replaced by "<TMP>" and the
# physical-store fields removed (see ``_normalized_plan_payload``).  The
# normalized payload itself is stored beside the digest so that a failure
# shows which field moved.
V5_PLAN_PAYLOAD_GOLDEN = "3ec44e40f3578a6a198d45ae442e34bbdbc2c3498ecd201abdd8e6475ec44566"
V5_PLAN_PAYLOAD_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "eye_angle_numeric_goldens"
    / "v5_materializer_plan_payload_ad32a5e15.json"
)
V5_AUTHORITY_GOLDEN = "c7b34bbb69d6d410cfddc0ddda495287692217107eb88e70c1bd7fa86a16b670"
V5_RECEIPT_GOLDEN = "d63e77b5f489cfa8d21516b70379dd2cb579d509927ae39afb0f659f47e556d5"

# Facts about the bytes the installed Zarr/numcodecs wrote for the fixture
# source (compressed chunk and zarr.json sizes, metadata-file content, the
# inventory digests over them, mtimes).  They are run- and library-specific:
# zarr 3.1.3 on ws1 and 3.1.6 on the CI runner write different bytes for the
# same logical source.  They stay bound by the plan, which the test checks by
# recomputing them from the plan's own file list and the source store.
_PHYSICAL_PLAN_FIELDS = (
    "source_bytes",
    "inventory_sha256",
    "revision_inventory_sha256",
    "source_metadata_sha256",
)


def _normalized_plan_payload(payload: object, tmp_path: Path) -> dict:
    payload = json.loads(json.dumps(payload, default=str))
    for name in _PHYSICAL_PLAN_FIELDS:
        payload.pop(name, None)
    payload["physical_files"] = [
        item["relative_path"] for item in payload.get("physical_files") or ()
    ]
    text = json.dumps(payload, sort_keys=True, default=str)
    text = text.replace(str(tmp_path.resolve()), "<TMP>").replace(str(tmp_path), "<TMP>")
    return json.loads(text)


def _payload_digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _assert_physical_fields_bind_the_source(plan, source: Path) -> None:
    payload = plan.to_receipt_payload()
    files = [mod.PhysicalFile(**item) for item in payload["physical_files"]]
    assert files and payload["physical_file_count"] == len(files)
    for item in files:
        stat = (source / item.relative_path).stat()
        assert (item.size_bytes, item.mtime_ns) == (stat.st_size, stat.st_mtime_ns)
    assert payload["source_bytes"] == sum(item.size_bytes for item in files)
    assert payload["inventory_sha256"] == mod._inventory_digest(files, include_mtime=False)
    assert payload["revision_inventory_sha256"] == mod._inventory_digest(
        files, include_mtime=True
    )
    assert payload["source_metadata_sha256"] == mod._metadata_content_digest(source, files)


def _v5_fingerprint(tmp_path: Path, monkeypatch) -> dict[str, object]:
    source, _scratch, plan, _receipt, _receipt_path = tm._admission_fixture(
        monkeypatch, tmp_path
    )
    _assert_physical_fields_bind_the_source(plan, source)
    authority = plan.staged_input_integrity_receipt["subject_shape_authority"]
    return {
        "plan": _normalized_plan_payload(plan.to_receipt_payload(), tmp_path),
        "authority": authority["record_sha256"],
        "receipt": plan.staged_input_integrity_receipt["record_sha256"],
        "authority_version": authority["schema_version"],
    }


def test_v5_plan_authority_and_receipt_are_preserved(tmp_path, monkeypatch) -> None:
    fingerprint = _v5_fingerprint(tmp_path, monkeypatch)
    stored = json.loads(V5_PLAN_PAYLOAD_FIXTURE.read_text())
    assert _payload_digest(stored) == V5_PLAN_PAYLOAD_GOLDEN
    assert fingerprint["plan"] == stored
    assert {key: value for key, value in fingerprint.items() if key != "plan"} == {
        "authority": V5_AUTHORITY_GOLDEN,
        "receipt": V5_RECEIPT_GOLDEN,
        "authority_version": 1,
    }


def test_v5_staged_subset_still_verifies(tmp_path, monkeypatch) -> None:
    _source, plan, staging = tm._stage_synthetic_source(monkeypatch, tmp_path)
    assert staging["status"] == "complete"
    context, *_rest = mod._resolve_source_plan(
        plan.staged_zarr,
        subject_shape_run=plan.subject_shape_run,
        keypoint_run=plan.keypoint_run,
        staged_input_integrity_receipt=plan.staged_input_integrity_receipt,
        source_physical_profile=mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET,
        verify_staged_payload=True,
    )
    assert context.method_version == "eye_angle_analysis.v5"
    assert context.eye_geometry.source_authority["schema_version"] == 1


# ---------------------------------------------------------------------------
# v6 fixtures: the shared synthetic canonical publication, extended with the
# subject-shape body frame (manifest entries + axis coordinate descriptors)
# and a refined run that records its eye-assignment method.
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from fisheye.shared.coordinate_descriptor import (  # noqa: E402
    CANONICAL_OVERLAY_NOT_SUITABLE,
    COORDINATE_DESCRIPTOR_ATTR,
    PIXEL_FRAME_AUTHORITY_RECORD_KIND,
    CanonicalFrameRecord,
    DigestBoundCoordinateRecordRef,
    build_canonical_coordinate_descriptor,
)
from fisheye.shared.coordinate_identity import (  # noqa: E402
    OBSERVATION_INSTANCE_DOMAIN,
    build_row_identity_contract,
)

V5 = "eye_angle_analysis.v5"
V6 = "eye_angle_analysis.v6"
COMPONENT_METHOD = "subject_eyes_union_component_assignment_v1"
KEYPOINT_METHOD = "subject_eyes_union_keypoint_assignment_v1"
_AXIS_PATHS = ("body_frame/forward_axis_xy", "body_frame/left_axis_xy")
_BODY_FRAME_MANIFEST_PATHS = (*_AXIS_PATHS, "body_frame/axis_valid")


def _axis_descriptor(rows: int):
    identity = build_row_identity_contract(
        domain=OBSERVATION_INSTANCE_DOMAIN,
        values=np.arange(1, rows + 1, dtype=np.uint64),
    )
    frame_ref = "/coordinate_frames/source_camera@pixel_frame_authority"
    frame_sha256 = "1" * 64
    return build_canonical_coordinate_descriptor(
        profile_id="source_camera_image_px.unit_vector_y_down.v1",
        geometry_type="vector_xy",
        components=("x", "y"),
        component_units=("unitless", "unitless"),
        reference_width=100,
        reference_height=80,
        reference_authority=DigestBoundCoordinateRecordRef(
            record_ref=frame_ref,
            record_sha256=frame_sha256,
        ),
        reference_selector="record",
        pixel_convention="not_applicable",
        row_identity_contract=identity,
        row_identity_record_ref=f"/{tm._SHAPE_RUN_PATH}@row_identity_contract",
        source_camera_overlay_status=CANONICAL_OVERLAY_NOT_SUITABLE,
        frame_record=CanonicalFrameRecord(
            kind=PIXEL_FRAME_AUTHORITY_RECORD_KIND,
            record_ref=frame_ref,
            record_sha256=frame_sha256,
        ),
    )


def add_body_frame_and_refined_run(
    root: zarr.Group,
    *,
    rows: int,
    method: str | None = COMPONENT_METHOD,
    invalid_rows: tuple[int, ...] = (2, 7),
    heading_deg: float = 10.0,
) -> None:
    from tests.unit.fisheye.test_eye_angle_method_v6 import (
        _add_refined_run,
        _add_subject_shape_body_frame,
    )

    valid = np.ones(rows, dtype=bool)
    valid[[row for row in invalid_rows if row < rows]] = False
    _add_subject_shape_body_frame(
        root[tm._SHAPE_RUN_PATH],
        rows=rows,
        valid=valid,
        heading_deg=heading_deg,
        coordinate_space="source_camera_image_px",
        use_axis_valid=True,
    )
    _add_refined_run(root, "refined_masks_1", method=method)


def accept_v6_publication(monkeypatch, source: Path) -> None:
    """Accept the synthetic publication with its body frame bound."""

    monkeypatch.setattr(
        tm, "_SHAPE_ARRAY_PATHS", tuple(tm._SHAPE_ARRAY_PATHS) + _BODY_FRAME_MANIFEST_PATHS
    )
    original = tm._fake_coordinate_publication

    def fake(root, shape, path, *, stamp_metadata=False, **kwargs):
        publication = original(root, shape, path, stamp_metadata=stamp_metadata, **kwargs)
        rows = int(shape["components/eye_left/ellipse_params"].shape[0])
        descriptor = _axis_descriptor(rows)
        for relative_ref in _AXIS_PATHS:
            node = shape[relative_ref]
            if stamp_metadata:
                node.attrs.update(descriptor.to_attrs())
                node.attrs[f"{COORDINATE_DESCRIPTOR_ATTR}_owner_dtype"] = np.dtype(
                    node.dtype
                ).str
            publication.descriptors[relative_ref] = SimpleNamespace(
                coordinate_node=node,
                descriptor=descriptor,
            )
        return publication

    monkeypatch.setattr(tm, "_fake_coordinate_publication", fake)
    tm._accept_synthetic_subject_shape_publication(monkeypatch, source)


def build_v6_source(
    monkeypatch,
    source: Path,
    *,
    rows: int = 11,
    method: str | None = COMPONENT_METHOD,
) -> None:
    tm._build_source(source, rows=rows)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    add_body_frame_and_refined_run(root, rows=rows, method=method)
    accept_v6_publication(monkeypatch, source)
    zarr.consolidate_metadata(str(source))


# ---------------------------------------------------------------------------
# (b) v6 through the real materializer entry points.
# ---------------------------------------------------------------------------

from fisheye.analysis import eye_angle_analysis as eye_writer  # noqa: E402
from fisheye.shared import eye_geometry_source as egs  # noqa: E402

_MATERIALIZE_ARGS = dict(
    subject_shape_run="shape_1",
    keypoint_run="kp_raw_1",
    chunk_rows=3,
    angle_chunk_rows=2,
    angle_chunk_columns=4,
    output_shard_rows=3,
    angle_shard_columns=4,
    execution_backend="dask_worker_chunks",
    scheduler="single-threaded",
    num_workers=1,
    shard_workers=1,
    fps=100.0,
    smoothing_window=3,
)


def _v6_plan(tmp_path: Path, monkeypatch, *, method=COMPONENT_METHOD, run_name="eye_v6"):
    source = tmp_path / "source.zarr"
    build_v6_source(monkeypatch, source, method=method)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch",
        run_name=run_name,
        eye_angle_method_version=V6,
        **_MATERIALIZE_ARGS,
    )
    return source, plan


def test_v6_plan_records_method_body_frame_and_evidence(tmp_path, monkeypatch) -> None:
    _source, plan = _v6_plan(tmp_path, monkeypatch)
    payload = plan.to_receipt_payload()
    assert payload["eye_angle_method_version"] == V6
    receipt = plan.staged_input_integrity_receipt
    assert receipt["schema_version"] == 2
    assert receipt["eye_angle_method_version"] == V6
    authority = receipt["subject_shape_authority"]
    assert authority["schema_version"] == 3
    assert set(authority["allowed_arrays"]) >= set(_BODY_FRAME_MANIFEST_PATHS)
    assert authority["body_frame_validity_array"] == "body_frame/axis_valid"
    evidence = authority["refined_eye_assignment_evidence"]
    assert evidence["eyes_union_assignment_method"] == COMPONENT_METHOD
    assert evidence["refined_subject_masks_run_ref"] == "/refined_subject_masks_runs/refined_masks_1"
    for path in _BODY_FRAME_MANIFEST_PATHS:
        assert f"analysis/subject_shape_runs/shape_1/{path}" in plan.selected_arrays
    # The serialized plan round-trips and the method cannot be re-spelled.
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan
    respelled = dict(payload, eye_angle_method_version=V5)
    with pytest.raises(ValueError, match="unsupported method version"):
        mod.EyeAngleMaterializationPlan.from_json(respelled)
    dropped = {k: v for k, v in payload.items() if k != "eye_angle_method_version"}
    with pytest.raises(ValueError, match="method version differs"):
        mod.EyeAngleMaterializationPlan.from_json(dropped)


def test_v6_staged_subset_carries_body_frame_and_verifies(tmp_path, monkeypatch) -> None:
    _source, plan = _v6_plan(tmp_path, monkeypatch)
    staging = mod.stage_eye_angle_sources(plan, copy_backend="python", check_capacity=False)
    assert staging["status"] == "complete"
    staged_root = zarr.open_group(str(plan.staged_zarr), mode="r", use_consolidated=False)
    staged_shape = staged_root[tm._SHAPE_RUN_PATH]
    for path in _BODY_FRAME_MANIFEST_PATHS:
        assert path in staged_shape
    assert "refined_subject_masks_runs" not in staged_root
    context, *_rest = mod._resolve_source_plan(
        plan.staged_zarr,
        subject_shape_run=plan.subject_shape_run,
        keypoint_run=plan.keypoint_run,
        staged_input_integrity_receipt=plan.staged_input_integrity_receipt,
        source_physical_profile=mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET,
        verify_staged_payload=True,
        method_version=V6,
    )
    assert context.method_version == V6
    assert context.eye_geometry.source_authority_mode == "digest_bound_staged_subset"
    assert (
        context.body_frame_supplier["source_eye_assignment"]["eyes_union_assignment_method"]
        == COMPONENT_METHOD
    )


def _decoded_outputs(run: zarr.Group) -> dict[str, np.ndarray]:
    """Decode every logical channel by name (physical column order depends on
    the planned angle block width)."""

    from fisheye.shared.detect_reason_codec import decode_reason_bytes

    out: dict[str, np.ndarray] = {}
    for table, index in (
        ("roi_angles", "angle_channel_index"),
        ("frame_angles", "angle_channel_index"),
        ("roi_qa", "qa_channel_index"),
        ("frame_qa", "qa_channel_index"),
        ("roi_vectors", "vector_channel_index"),
    ):
        names = list(decode_reason_bytes(run[f"{index}/name"][:]))
        values = np.asarray(run[table][:])
        for column, name in enumerate(names):
            if column < values.shape[1]:
                out[f"{table}/{name}"] = values[:, column]
    for name in ("origin_xy", "forward_axis_xy", "left_axis_xy", "heading_deg", "valid"):
        out[f"support/body_frame/{name}"] = np.asarray(run[f"support/body_frame/{name}"][:])
    return out


def test_v6_materialized_output_equals_direct_run(tmp_path, monkeypatch) -> None:
    registry_runs: list[str] = []

    def capture_registry(*_args, **kwargs):
        registry_runs.append(kwargs["run_name"])
        return True

    monkeypatch.setattr(mod, "emit_eye_angle_stage_completion", capture_registry)
    monkeypatch.setattr(eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False)
    source = tmp_path / "source.zarr"
    build_v6_source(monkeypatch, source)
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v6",
        eye_angle_method_version=V6,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **_MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    # v6 is an accepted method version: the production path activates it
    # exactly like v5 (selectors, eligibility, registry).
    assert result["publish"]["registry_updated"] is True
    assert registry_runs == ["eye_v6"]
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    published = parent["eye_v6"]
    assert published.attrs["method_version"] == V6
    assert published.attrs["stage_selector_eligible"] is True
    assert published.attrs["palette_run_completion_status"] == "complete"
    assert parent.attrs["latest"] == "eye_v6" and parent.attrs["latest_complete"] == "eye_v6"
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(dict(published.attrs)) == ()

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
            V6,
        ]
    )
    eye_writer.run(args)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    direct = root["analysis/eye_angle_runs/eye_direct"]
    materialized = _decoded_outputs(root["analysis/eye_angle_runs/eye_v6"])
    expected = _decoded_outputs(direct)
    for name, values in expected.items():
        np.testing.assert_array_equal(materialized[name], values, err_msg=name)
    reason = np.asarray(materialized["roi_qa/reason_codes"]).astype(np.int64)
    assert ((reason & (1 << 6)) != 0).tolist() == [row in (2, 7) for row in range(11)]
    # Same body-frame evidence in both runs; staged mode reads it from the authority.
    assert (
        direct.attrs["eye_angle_source_contracts"]["body_frame"]["source_eye_assignment"]
        == root["analysis/eye_angle_runs/eye_v6"].attrs["eye_angle_source_contracts"][
            "body_frame"
        ]["source_eye_assignment"]
    )


# ---------------------------------------------------------------------------
# (c) Refusals.
# ---------------------------------------------------------------------------


def test_v6_plan_refuses_keypoint_assigned_refined_masks(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="assigned with 'subject_eyes_union_keypoint_assignment_v1'"):
        _v6_plan(tmp_path, monkeypatch, method=KEYPOINT_METHOD)


def test_v6_apply_refuses_when_live_assignment_evidence_changed(tmp_path, monkeypatch) -> None:
    source, plan = _v6_plan(tmp_path, monkeypatch)
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    summary = dict(root["refined_subject_masks_runs/refined_masks_1"].attrs["eyes_union_assignment_summary"])
    summary["assignment_method"] = KEYPOINT_METHOD
    root["refined_subject_masks_runs/refined_masks_1"].attrs["eyes_union_assignment_summary"] = summary
    zarr.consolidate_metadata(str(source))
    with pytest.raises(RuntimeError, match="refined eye-assignment evidence changed"):
        mod.apply_eye_angle_materialization_plan(
            receipt, copy_backend="python", check_capacity=False
        )


def _staged(tmp_path: Path, monkeypatch, method_version: str):
    if method_version == V6:
        _source, plan = _v6_plan(tmp_path, monkeypatch)
    else:
        source = tmp_path / "source.zarr"
        build_v6_source(monkeypatch, source)
        plan = mod.build_eye_angle_materialization_plan(
            source, scratch_root=tmp_path / "scratch", run_name="eye_v5", **_MATERIALIZE_ARGS
        )
    mod.stage_eye_angle_sources(plan, copy_backend="python", check_capacity=False)
    return plan


def _resign(record: dict) -> dict:
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    return {**body, "record_sha256": egs._canonical_sha256(body)}


def _resolve_staged(plan, authority, method_version):
    root = zarr.open_group(str(plan.staged_zarr), mode="r", use_consolidated=False)
    return egs.resolve_eye_geometry_source(
        root,
        subject_shape_run="shape_1",
        _staged_subject_shape_authority=authority,
        _verify_staged_payload=True,
        _include_body_frame_authority=(method_version == V6),
    )


def test_staged_v6_subset_refuses_missing_evidence_and_tampered_body_frame(
    tmp_path, monkeypatch
) -> None:
    plan = _staged(tmp_path, monkeypatch, V6)
    authority = plan.staged_input_integrity_receipt["subject_shape_authority"]
    _resolve_staged(plan, authority, V6)  # verifies as sealed

    without_evidence = _resign(
        {k: v for k, v in authority.items() if k != "refined_eye_assignment_evidence"}
    )
    with pytest.raises(ValueError, match="fields are not exact"):
        _resolve_staged(plan, without_evidence, V6)

    forged = dict(authority)
    forged_evidence = dict(authority["refined_eye_assignment_evidence"])
    forged_evidence["refined_subject_masks_run_ref"] = "/refined_subject_masks_runs/other"
    forged["refined_eye_assignment_evidence"] = _resign(forged_evidence)
    with pytest.raises(ValueError, match="names another refined run"):
        _resolve_staged(plan, _resign(forged), V6)

    staged_root = zarr.open_group(str(plan.staged_zarr), mode="a", use_consolidated=False)
    forward = staged_root[f"{tm._SHAPE_RUN_PATH}/body_frame/forward_axis_xy"]
    values = np.asarray(forward[:])
    values[0] = [0.0, 1.0]
    forward[:] = values
    with pytest.raises(ValueError, match="body_frame/forward_axis_xy.*differs from its canonical payload"):
        _resolve_staged(plan, authority, V6)


def test_authority_versions_are_not_interchangeable(tmp_path, monkeypatch) -> None:
    v5_plan = _staged(tmp_path / "v5", monkeypatch, V5)
    v1_authority = v5_plan.staged_input_integrity_receipt["subject_shape_authority"]
    assert v1_authority["schema_version"] == 1
    with pytest.raises(ValueError, match="lacks the body-frame and eye-assignment evidence"):
        _resolve_staged(v5_plan, v1_authority, V6)

    v6_plan = _staged(tmp_path / "v6", monkeypatch, V6)
    v3_authority = v6_plan.staged_input_integrity_receipt["subject_shape_authority"]
    with pytest.raises(ValueError, match="cannot drive a request without body-frame inputs"):
        _resolve_staged(v6_plan, v3_authority, V5)
    # The staged-input receipt versions are bound to the method as well.
    with pytest.raises(ValueError):
        mod._resolve_source_plan(
            v6_plan.staged_zarr,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            staged_input_integrity_receipt=v6_plan.staged_input_integrity_receipt,
            source_physical_profile=mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET,
            verify_staged_payload=False,
            method_version=V5,
        )


def test_reused_receipt_refuses_a_different_method_request(tmp_path, monkeypatch) -> None:
    source, plan = _v6_plan(tmp_path, monkeypatch)
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    with pytest.raises(ValueError, match="eye_angle_method_version differs"):
        mod.materialize_eye_angles(
            source,
            scratch_root=tmp_path / "scratch",
            run_name="eye_v6",
            apply=True,
            admission_receipt=receipt,
            copy_backend="python",
            check_capacity=False,
            **_MATERIALIZE_ARGS,
        )
