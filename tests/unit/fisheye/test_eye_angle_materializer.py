from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.analysis.eye_angle_storage import (
    EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
)
from fisheye.shared import atomic_run_publisher as atomic_mod
from fisheye.shared import (
    subject_shape_coordinate_publication as subject_shape_publication_mod,
)
from fisheye.analysis_workflows.materializers import eye_angles as mod
from fisheye.analysis_workflows.runtime_verification import (
    verify_persisted_stage_output,
)
from fisheye.shared import eye_geometry_source as eye_geometry_source_mod
from fisheye.shared.coordinate_descriptor import (
    CANONICAL_OVERLAY_DIRECT,
    COORDINATE_DESCRIPTOR_ATTR,
    PIXEL_FRAME_AUTHORITY_RECORD_KIND,
    CanonicalFrameRecord,
    DigestBoundCoordinateRecordRef,
    build_canonical_coordinate_descriptor,
)
from fisheye.shared.coordinate_frame_record import (
    array_payload_sha256,
    array_values_sha256,
)
from fisheye.shared.coordinate_identity import (
    OBSERVATION_INSTANCE_DOMAIN,
    build_row_identity_contract,
)
from fisheye.shared.coordinate_record import coordinate_record_sha256
from fisheye.shared.keypoint_coordinate_publication import (
    KEYPOINT_LABEL_AUTHORITY_ATTR,
    KEYPOINT_LABEL_AUTHORITY_SCHEMA_ID,
    KEYPOINT_LABEL_AUTHORITY_SCHEMA_VERSION,
)
from fisheye.shared.subject_shape_coordinate_publication import (
    SUBJECT_SHAPE_MANIFEST_ATTR,
    SUBJECT_SHAPE_SCALAR_SURFACE_ATTR,
    SUBJECT_SHAPE_STORAGE_CANDIDATE_ATTR,
    SUBJECT_SHAPE_STORAGE_PROFILE_ID_ATTR,
)
from fisheye.shared.subject_shape_storage import (
    SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
)
from fisheye.shared.zarr.assignment_keypoint_rebinding import (
    ASSIGNMENT_KEYPOINT_SOURCE_DIRECT_PROFILE,
)

_REAL_SUBJECT_SHAPE_PUBLICATION_LOADER = (
    eye_geometry_source_mod.load_persisted_subject_shape_coordinate_publication
)
_SHAPE_RUN_PATH = "analysis/subject_shape_runs/shape_1"
_KEYPOINT_RUN_PATH = "keypoints_runs/kp_raw_1"
_KEYPOINT_LABELS = ("swim_bladder", "eye_left", "eye_right")
_SHAPE_ARRAY_PATHS = (
    "components/eye_left/ellipse_params",
    "components/eye_left/ellipse_success",
    "components/eye_right/ellipse_params",
    "components/eye_right/ellipse_success",
    "relations/eye_pair/separation_px",
)


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *args, **kwargs: False,
    )


def _fixture_keypoint_label_authority_record(
    *,
    row_identity_ref: str,
    row_identity_sha256: str,
    rows: int,
    labels: tuple[str, ...] = _KEYPOINT_LABELS,
) -> dict[str, object]:
    return {
        "schema_id": KEYPOINT_LABEL_AUTHORITY_SCHEMA_ID,
        "schema_version": KEYPOINT_LABEL_AUTHORITY_SCHEMA_VERSION,
        "axis0": {
            "role": "observation_instance",
            "row_identity_ref": row_identity_ref,
            "row_identity_sha256": row_identity_sha256,
        },
        "axis1": {
            "role": "keypoint",
            "cardinality": len(labels),
            "labels": list(labels),
        },
        "coordinate_component_axis": {
            "axis": 2,
            "components": ["x", "y"],
        },
        "arrays": {
            "keypoints_roi": {
                "array_ref": f"/{_KEYPOINT_RUN_PATH}/keypoints_roi",
                "shape": [int(rows), len(labels), 2],
                "dtype": np.dtype(np.float32).str,
                "keypoint_axis": 1,
            },
        },
    }


def _build_source(
    path: Path,
    *,
    rows: int = 4,
    keypoint_labels: tuple[str, ...] = _KEYPOINT_LABELS,
) -> None:
    if len(keypoint_labels) != 3:
        raise ValueError("Synthetic eye-angle fixtures require three keypoint labels.")
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "eye-angle-materializer-fixture"
    analysis = root.create_group("analysis")
    shape_parent = analysis.create_group("subject_shape_runs")
    shape_parent.attrs["latest"] = "shape_1"
    shape = shape_parent.create_group("shape_1")
    shape.attrs.update(
        {
            "schema_id": "analysis.subject_shape_runs",
            "schema_version": 3,
            "method": "subject_shape",
            "method_version": "subject_shape.v3",
            "palette_run_completion_status": "complete",
            "source_refined_subject_masks_run": "refined_masks_1",
            "source_keypoints_run": "kp_raw_1",
            "source_fingerprint": "shape-fixture-fingerprint",
        }
    )
    for component, center_y, angle in (
        ("eye_left", 1.0, 90.0),
        ("eye_right", -1.0, 90.0),
    ):
        group = shape.create_group(f"components/{component}")
        group.attrs.update(
            {
                "ellipse_method": "cv2.fitEllipse_component_contour_v1",
                "geometry_schema_id": "subject_shape.eye_ellipse.v1",
            }
        )
        ellipse = np.tile(
            np.asarray([1.0, center_y, 4.0, 2.0, angle], dtype=np.float32),
            (rows, 1),
        )
        group.create_array("ellipse_params", data=ellipse, chunks=(2, 5))
        group.create_array(
            "ellipse_success",
            data=np.ones(rows, dtype=bool),
            chunks=(2,),
        )
    pair = shape.create_group("relations/eye_pair")
    pair.create_array(
        "separation_px",
        data=np.full(rows, 2.0, dtype=np.float32),
        chunks=(2,),
    )
    # A real subject-shape publication contains scientific surfaces beyond the
    # five eye-angle inputs. Keep one representative full-publication array in
    # the fixture so live-source resolution cannot accidentally reuse the
    # closed-topology staged-subset grammar.
    shape.create_array(
        "instance_key",
        data=np.arange(1, rows + 1, dtype=np.uint64),
        chunks=(2,),
    )

    refined_parent = root.create_group("refined_keypoints_runs")
    refined_parent.attrs["latest"] = "kp_refined_1"
    refined = refined_parent.create_group("kp_refined_1")
    refined.attrs.update(
        {
            "schema_id": "refined_keypoints",
            "schema_version": 4,
            "method": "manual_plus_model_refinement",
            "method_version": "refined_keypoints.v4",
            "palette_run_completion_status": "complete",
            "source_keypoints_run": "kp_raw_1",
            "source_lineage_hash": "refined-keypoint-lineage",
            "keypoint_labels": list(keypoint_labels),
            "stage_selector_eligible": False,
            "coordinate_contract": (
                "palette.refined_keypoints.legacy_unverified_nonselector.v1"
            ),
            "legacy_unverified_diagnostic_output": True,
            "publication_scope": "historical_diagnostic_only",
        }
    )
    keypoints = np.tile(
        np.asarray(
            [[0.0, 0.0], [1.0, 1.0], [1.0, -1.0]],
            dtype=np.float32,
        ),
        (rows, 1, 1),
    )
    refined.create_array("keypoints_roi", data=keypoints, chunks=(2, 3, 2))
    refined.create_array(
        "heading",
        data=np.zeros(rows, dtype=np.float32),
        chunks=(2,),
    )
    refined.create_array(
        "refined_success",
        data=np.ones(rows, dtype=bool),
        chunks=(2,),
    )
    refined.create_array(
        "instance_key",
        data=np.arange(1, rows + 1, dtype=np.uint64),
        chunks=(2,),
    )
    refined.create_array(
        "frame_indices",
        data=np.arange(rows, dtype=np.int64),
        chunks=(2,),
    )

    raw_parent = root.create_group("keypoints_runs")
    raw_parent.attrs["latest"] = "kp_raw_1"
    raw = raw_parent.create_group("kp_raw_1")
    raw.attrs.update(
        {
            "schema_id": "keypoints",
            "schema_version": 2,
            "method": "yolo_pose",
            "method_version": "detector.v2",
            "palette_run_completion_status": "complete",
            "lineage_hash": "raw-keypoint-lineage",
            "keypoint_labels": list(keypoint_labels),
        }
    )
    raw.create_array("keypoints_roi", data=keypoints, chunks=(2, 3, 2))
    raw.create_array(
        "detection_success",
        data=np.ones(rows, dtype=bool),
        chunks=(2,),
    )
    raw.create_array(
        "instance_key",
        data=np.arange(1, rows + 1, dtype=np.uint64),
        chunks=(2,),
    )
    raw.create_array(
        "source_acquisition_frame_index",
        data=np.arange(rows, dtype=np.int64),
        chunks=(2,),
    )
    raw_identity = build_row_identity_contract(
        domain=OBSERVATION_INSTANCE_DOMAIN,
        values=np.arange(1, rows + 1, dtype=np.uint64),
    )
    label_authority = _fixture_keypoint_label_authority_record(
        row_identity_ref=f"/{_KEYPOINT_RUN_PATH}@row_identity_contract",
        row_identity_sha256=raw_identity.digest(),
        rows=rows,
        labels=keypoint_labels,
    )
    raw.attrs.update(
        {
            KEYPOINT_LABEL_AUTHORITY_ATTR: label_authority,
            f"{KEYPOINT_LABEL_AUTHORITY_ATTR}_sha256": (
                coordinate_record_sha256(label_authority)
            ),
        }
    )


def _fixture_ellipse_descriptor(*, rows: int):
    identity = build_row_identity_contract(
        domain=OBSERVATION_INSTANCE_DOMAIN,
        values=np.arange(1, rows + 1, dtype=np.uint64),
    )
    frame_ref = "/coordinate_frames/source_camera@pixel_frame_authority"
    frame_sha256 = "1" * 64
    return build_canonical_coordinate_descriptor(
        profile_id="source_camera_image_px.top_left_y_down.v1",
        geometry_type="ellipse_cxcy_wh_angle",
        components=("center_x", "center_y", "width", "height", "angle"),
        component_units=("px", "px", "px", "px", "deg"),
        reference_width=100,
        reference_height=80,
        reference_authority=DigestBoundCoordinateRecordRef(
            record_ref=frame_ref,
            record_sha256=frame_sha256,
        ),
        reference_selector="record",
        pixel_convention="continuous",
        row_identity_contract=identity,
        row_identity_record_ref=f"/{_SHAPE_RUN_PATH}@row_identity_contract",
        source_camera_overlay_status=CANONICAL_OVERLAY_DIRECT,
        frame_record=CanonicalFrameRecord(
            kind=PIXEL_FRAME_AUTHORITY_RECORD_KIND,
            record_ref=frame_ref,
            record_sha256=frame_sha256,
        ),
    )


def _fixture_bound_row_identity(
    values: np.ndarray,
    *,
    record_ref: str,
) -> SimpleNamespace:
    contract = build_row_identity_contract(
        domain=OBSERVATION_INSTANCE_DOMAIN,
        values=np.asarray(values, dtype=np.uint64),
    )
    return SimpleNamespace(
        contract=contract,
        leading_dimension=contract.leading_dimension,
        record_ref=record_ref,
        record_sha256=contract.digest(),
    )


def _fixture_temporal_authority(
    frame_indices: np.ndarray,
    *,
    row_identity: SimpleNamespace,
    record_ref: str,
) -> SimpleNamespace:
    values = np.asarray(frame_indices, dtype=np.int64)
    frame_record = SimpleNamespace(
        dtype=np.dtype(values.dtype).str,
        shape=tuple(int(value) for value in values.shape),
        content_sha256=array_values_sha256(values),
    )
    record = SimpleNamespace(
        recording_id="eye-angle-materializer-fixture",
        camera_id="camera_0",
        source_total_frames=(max(1, int(values.max()) + 1) if values.size else 1),
        source_identity_domain=row_identity.contract.domain,
        source_identity_mode=row_identity.contract.mode,
        source_leading_dimension=row_identity.contract.leading_dimension,
        source_acquisition_frame_index=frame_record,
    )
    digest_payload = {
        "recording_id": record.recording_id,
        "camera_id": record.camera_id,
        "source_total_frames": record.source_total_frames,
        "source_identity_domain": record.source_identity_domain,
        "source_identity_mode": record.source_identity_mode,
        "source_leading_dimension": record.source_leading_dimension,
        "frame_index_dtype": frame_record.dtype,
        "frame_index_shape": list(frame_record.shape),
        "frame_index_content_sha256": frame_record.content_sha256,
    }
    return SimpleNamespace(
        record=record,
        record_ref=record_ref,
        record_sha256=coordinate_record_sha256(digest_payload),
    )


def _fixture_bound_record(*, record_ref: str, seed: str) -> SimpleNamespace:
    return SimpleNamespace(
        record_ref=record_ref,
        record_sha256=hashlib.sha256(seed.encode("utf-8")).hexdigest(),
    )


def _fake_keypoint_coordinate_surfaces(
    root: zarr.Group,
    path: str,
) -> SimpleNamespace:
    assert path == _KEYPOINT_RUN_PATH
    group = root[path]
    instance_key = np.asarray(group["instance_key"][:], dtype=np.uint64)
    frame_indices = np.asarray(
        group["source_acquisition_frame_index"][:],
        dtype=np.int64,
    )
    row_identity = _fixture_bound_row_identity(
        instance_key,
        record_ref=f"/{path}@row_identity_contract",
    )
    temporal_authority = _fixture_temporal_authority(
        frame_indices,
        row_identity=row_identity,
        record_ref=f"/{path}@source_row_temporal_authority",
    )
    descriptor_sha256 = hashlib.sha256(
        ("fixture-keypoints-roi-descriptor:" + row_identity.record_sha256).encode(
            "utf-8"
        )
    ).hexdigest()
    label_authority_record = dict(group.attrs[KEYPOINT_LABEL_AUTHORITY_ATTR])
    label_authority_sha256 = str(group.attrs[f"{KEYPOINT_LABEL_AUTHORITY_ATTR}_sha256"])
    exact_labels = tuple(group.attrs["keypoint_labels"])
    assert label_authority_sha256 == coordinate_record_sha256(label_authority_record)
    assert tuple(label_authority_record["axis1"]["labels"]) == exact_labels
    return SimpleNamespace(
        context=SimpleNamespace(
            run_path=path,
            _run_group=group,
            row_identity=row_identity,
            temporal_authority=temporal_authority,
            keypoint_labels=exact_labels,
            context_record=_fixture_bound_record(
                record_ref=f"/{path}@coordinate_context",
                seed=f"{path}:coordinate-context:{row_identity.record_sha256}",
            ),
            keypoint_label_authority=SimpleNamespace(
                record=label_authority_record,
                record_ref=f"/{path}@keypoint_label_authority",
                record_sha256=label_authority_sha256,
            ),
        ),
        derivation=_fixture_bound_record(
            record_ref=f"/{path}@coordinate_derivation",
            seed=f"{path}:coordinate-derivation:{descriptor_sha256}",
        ),
        keypoints_roi=SimpleNamespace(
            coordinate_node=group["keypoints_roi"],
            descriptor=SimpleNamespace(
                digest=lambda digest=descriptor_sha256: digest,
            ),
        ),
    )


def _fake_assignment_keypoint_authority(
    surfaces: SimpleNamespace,
) -> SimpleNamespace:
    group = surfaces.context._run_group
    record = {
        "schema_id": "palette.refined_subject_mask_assignment_keypoint_authority",
        "schema_version": 1,
        "status": "used",
        "selection_policy": "exact_full_raw_keypoint_rowset_no_fallback_v1",
        "keypoint_run_path": surfaces.context.run_path,
        "keypoint_labels": list(surfaces.context.keypoint_labels),
        "keypoints_roi": {
            "payload": {
                "array_values_sha256": array_values_sha256(group["keypoints_roi"]),
            },
        },
        "success": {
            "dataset": "detection_success",
            "payload": {
                "array_values_sha256": array_values_sha256(group["detection_success"]),
            },
        },
        "row_identity": {
            "record_ref": surfaces.context.row_identity.record_ref,
            "record_sha256": surfaces.context.row_identity.record_sha256,
        },
    }
    return SimpleNamespace(
        record=record,
        record_ref=(
            "/refined_subject_masks_runs/refined_masks_1"
            "@refined_subject_mask_assignment_keypoint_authority"
        ),
        record_sha256=coordinate_record_sha256(record),
    )


def _fake_coordinate_publication(
    root: zarr.Group,
    shape: zarr.Group,
    path: str,
    *,
    stamp_metadata: bool = False,
    selector_eligible: bool = True,
    publication_owner: str = "f" * 32,
):
    assert path == _SHAPE_RUN_PATH
    rows = int(shape["components/eye_left/ellipse_params"].shape[0])
    descriptor = _fixture_ellipse_descriptor(rows=rows)
    subject_instance_key = np.arange(1, rows + 1, dtype=np.uint64)
    subject_frame_indices = np.arange(rows, dtype=np.int64)
    row_identity = _fixture_bound_row_identity(
        subject_instance_key,
        record_ref=f"/{path}@row_identity_contract",
    )
    temporal_authority = _fixture_temporal_authority(
        subject_frame_indices,
        row_identity=row_identity,
        record_ref=f"/{path}@source_row_temporal_authority",
    )
    assignment_surfaces = _fake_keypoint_coordinate_surfaces(
        root,
        _KEYPOINT_RUN_PATH,
    )
    assignment_authority = _fake_assignment_keypoint_authority(assignment_surfaces)
    descriptors: dict[str, object] = {}
    arrays: dict[str, dict[str, object]] = {}
    for relative_ref in _SHAPE_ARRAY_PATHS:
        node = shape[relative_ref]
        arrays[relative_ref] = {
            "array_ref": f"/{path}/{relative_ref}",
            "relative_ref": relative_ref,
            "dtype": np.dtype(node.dtype).str,
            "shape": [int(value) for value in node.shape],
            "content_sha256": array_payload_sha256(node),
            "canonicalization": "numpy_dtype_shape_c_order_bytes_v1",
        }
        if relative_ref.endswith("ellipse_params"):
            if stamp_metadata:
                node.attrs.update(descriptor.to_attrs())
                node.attrs[f"{COORDINATE_DESCRIPTOR_ATTR}_owner_dtype"] = np.dtype(
                    node.dtype
                ).str
            descriptors[relative_ref] = SimpleNamespace(
                coordinate_node=node,
                descriptor=descriptor,
            )

    separation = shape["relations/eye_pair/separation_px"]
    separation_record = {
        "schema_id": "palette.subject_shape_scalar_surface",
        "schema_version": 1,
        "relative_ref": "relations/eye_pair/separation_px",
        "quantity": "eye_centroid_separation",
        "units": "px",
        "surface_kind": "row_scalar",
        "row_identity": {
            "record_ref": f"/{path}@row_identity_contract",
            "record_sha256": descriptor.row_identity.record_sha256,
        },
    }
    separation_sha256 = coordinate_record_sha256(separation_record)
    if stamp_metadata:
        separation.attrs[SUBJECT_SHAPE_SCALAR_SURFACE_ATTR] = separation_record
        separation.attrs[f"{SUBJECT_SHAPE_SCALAR_SURFACE_ATTR}_sha256"] = (
            separation_sha256
        )

    manifest_record = {
        "schema_id": "palette.subject_shape_coordinate_publication_manifest",
        "schema_version": 1,
        "run_ref": f"/{path}",
        "arrays": arrays,
    }
    manifest_sha256 = hashlib.sha256(
        json.dumps(
            manifest_record,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if stamp_metadata:
        shape.attrs.update(
            {
                "stage_selector_eligible": selector_eligible,
                "coordinate_contract": "canonical_v2",
                "coordinate_binding_status": "bound_canonical_v2",
                "subject_shape_publication_owner_uuid": publication_owner,
                "publication_manifest_sha256": manifest_sha256,
                "component_names": ["eye_left", "eye_right"],
                "relation_names": ["eye_pair"],
            }
        )
    semantics = SimpleNamespace(
        record_ref=(
            f"/{path}/relations/eye_pair/separation_px"
            f"@{SUBJECT_SHAPE_SCALAR_SURFACE_ATTR}"
        ),
        record_sha256=separation_sha256,
    )

    def require_scalar_surface(relative_ref, *, units=None, surface_kind=None):
        assert relative_ref == "relations/eye_pair/separation_px"
        assert units == "px"
        assert surface_kind == "row_scalar"
        return SimpleNamespace(array_node=separation, semantics=semantics)

    return SimpleNamespace(
        run_path=path,
        manifest=SimpleNamespace(
            record=manifest_record,
            record_ref=f"/{path}@{SUBJECT_SHAPE_MANIFEST_ATTR}",
            record_sha256=manifest_sha256,
        ),
        source=SimpleNamespace(
            context=SimpleNamespace(
                assignment_keypoint_surfaces=assignment_surfaces,
                assignment_keypoint_authority=assignment_authority,
            ),
        ),
        row_identity=row_identity,
        temporal_authority=temporal_authority,
        descriptors=descriptors,
        selector_eligible=selector_eligible,
        publication_owner=publication_owner,
        require_scalar_surface=require_scalar_surface,
    )


def _accept_synthetic_subject_shape_publication(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
) -> None:
    monkeypatch.setattr(
        mod,
        "git_identity",
        lambda **_kwargs: {
            "git_sha": "a" * 40,
            "git_short_sha": "a" * 8,
            "git_dirty": False,
        },
    )
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    _fake_coordinate_publication(
        root,
        root[_SHAPE_RUN_PATH],
        _SHAPE_RUN_PATH,
        stamp_metadata=True,
    )

    def _load(root: zarr.Group, path: str) -> object:
        return _fake_coordinate_publication(root, root[path], path)

    def _validate_metadata(
        root: zarr.Group,
        path: str,
        *,
        expected_selector_eligible: bool,
        expected_publication_owner: str,
        payload_run_path: str | Path | None = None,
    ) -> object:
        del payload_run_path
        publication = _fake_coordinate_publication(root, root[path], path)
        return subject_shape_publication_mod.SealedSubjectShapePublicationMetadataProof(
            _verification_seal=(
                subject_shape_publication_mod._METADATA_PUBLICATION_SEAL
            ),
            run_path=path,
            manifest=publication.manifest,
            row_count=publication.row_identity.leading_dimension,
            selector_eligible=expected_selector_eligible,
            publication_owner=expected_publication_owner,
        )

    monkeypatch.setattr(
        eye_geometry_source_mod,
        "load_persisted_subject_shape_coordinate_publication",
        _load,
    )
    monkeypatch.setattr(
        eye_geometry_source_mod,
        "validate_sealed_subject_shape_publication_metadata",
        _validate_metadata,
    )
    monkeypatch.setattr(
        mod.eye_writer,
        "load_persisted_keypoint_coordinate_surfaces",
        _fake_keypoint_coordinate_surfaces,
    )


def _apply_receipt_bound_eye_angles(
    source_zarr: Path,
    **kwargs: object,
) -> dict[str, object]:
    """Exercise the only production apply path: plan, seal, then consume."""

    parameters = dict(kwargs)
    if parameters.pop("apply", True) is not True:
        raise AssertionError("Receipt-bound test helper is apply-only.")
    copy_backend = str(parameters.pop("copy_backend", "python"))
    keep_scratch = bool(parameters.pop("keep_scratch", False))
    check_capacity = bool(parameters.pop("check_capacity", False))
    stage_command = parameters.pop("stage_command", None)
    execution_binding = parameters.pop("execution_binding", None)
    expected_source_logical_hashes = parameters.pop(
        "expected_source_logical_hashes", None
    )
    publication_acceptance_validator = parameters.pop(
        "publication_acceptance_validator", None
    )
    # Receipt-backed production admits only a published immutable metadata
    # generation. Synthetic fixtures must model that lifecycle boundary too.
    zarr.consolidate_metadata(str(source_zarr))
    plan = mod.build_eye_angle_materialization_plan(source_zarr, **parameters)
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    return mod.apply_eye_angle_materialization_plan(
        receipt,
        copy_backend=copy_backend,
        keep_scratch=keep_scratch,
        check_capacity=check_capacity,
        stage_command=stage_command,
        execution_binding=execution_binding,
        expected_source_logical_hashes=expected_source_logical_hashes,
        publication_acceptance_validator=publication_acceptance_validator,
    )


def _direct_bundle_coordinate_publication(
    root: zarr.Group,
    path: str,
    *,
    stamp_metadata: bool = False,
) -> tuple[SimpleNamespace, dict[str, str]]:
    publication = _fake_coordinate_publication(
        root,
        root[path],
        path,
        stamp_metadata=stamp_metadata,
    )
    source_record = {
        "schema_id": "palette.subject_shape.recording_mask_bundle_source",
        "schema_version": 1,
        "assignment_keypoints": {
            "status": "used",
            "keypoint_run_path": _KEYPOINT_RUN_PATH,
        },
    }
    source_binding = SimpleNamespace(
        record=source_record,
        record_ref=(
            f"/{path}/coordinate_records/source_binding" "@subject_shape_source_binding"
        ),
        record_sha256=coordinate_record_sha256(source_record),
    )
    publication.source_binding = source_binding
    publication.source = SimpleNamespace(
        archive_path=Path("/unused/synthetic-direct-bundle.zarr"),
        authority=object(),
        source_record=source_record,
        assignment_keypoint_rebinding_run_id=None,
        assignment_keypoint_rebinding_manifest=None,
    )
    return publication, {
        "record_ref": source_binding.record_ref,
        "record_sha256": source_binding.record_sha256,
    }


def _accept_synthetic_direct_bundle_subject_shape_publication(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
) -> dict[str, str]:
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    publication, expected_pointer = _direct_bundle_coordinate_publication(
        root,
        _SHAPE_RUN_PATH,
        stamp_metadata=True,
    )
    raw = root[_KEYPOINT_RUN_PATH]
    raw.create_array(
        "pose_success",
        data=np.asarray(raw["detection_success"][:], dtype=bool),
        chunks=raw["detection_success"].chunks,
    )
    del raw["detection_success"]

    def _load(_root: zarr.Group, path: str) -> object:
        assert path == _SHAPE_RUN_PATH
        return publication

    def _load_assignment_source(
        _archive: Path,
        *,
        subject_mask_authority: object,
        rebinding_run_id: str | None,
        expected_rebinding_manifest: object,
    ) -> object:
        assert subject_mask_authority is not None
        assert rebinding_run_id is None
        assert expected_rebinding_manifest is None
        current_root = zarr.open_group(
            str(source),
            mode="r",
            use_consolidated=False,
        )
        group = current_root[_KEYPOINT_RUN_PATH]
        surfaces = _fake_keypoint_coordinate_surfaces(
            current_root,
            _KEYPOINT_RUN_PATH,
        )
        return SimpleNamespace(
            evidence_profile=ASSIGNMENT_KEYPOINT_SOURCE_DIRECT_PROFILE,
            keypoint_run_path=_KEYPOINT_RUN_PATH,
            keypoint_run_id="kp_raw_1",
            keypoints_dataset="keypoints_roi",
            success_dataset="pose_success",
            keypoint_labels=surfaces.context.keypoint_labels,
            coordinate_source=SimpleNamespace(
                run_path=_KEYPOINT_RUN_PATH,
                run_group=group,
                surfaces=surfaces,
            ),
            rebinding_run_id=None,
            rebinding_manifest=None,
        )

    monkeypatch.setattr(
        eye_geometry_source_mod,
        "load_persisted_subject_shape_coordinate_publication",
        _load,
    )
    monkeypatch.setattr(
        mod.eye_writer,
        "load_assignment_keypoint_source",
        _load_assignment_source,
    )
    return expected_pointer


def _accept_synthetic_completed_ineligible_subject_shape_candidate(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
    *,
    publication_owner: str = "e" * 32,
) -> str:
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    shape = root[_SHAPE_RUN_PATH]
    _fake_coordinate_publication(
        root,
        shape,
        _SHAPE_RUN_PATH,
        stamp_metadata=True,
        selector_eligible=False,
        publication_owner=publication_owner,
    )
    shape.attrs[SUBJECT_SHAPE_STORAGE_PROFILE_ID_ATTR] = (
        SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID
    )
    shape.attrs[SUBJECT_SHAPE_STORAGE_CANDIDATE_ATTR] = {
        "schema_id": "palette.subject_shape_storage_candidate",
        "schema_version": 1,
        "profile_id": SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
        "logical_profile_id": "fixture.logical.subject_shape.v1",
        "phase": "bound",
        "selector_eligible": False,
        "promotion_status": "unpromoted_candidate",
    }
    zarr.consolidate_metadata(str(source))

    def _load_candidate(
        root: zarr.Group,
        path: str,
        *,
        expected_publication_owner: str,
    ) -> object:
        if expected_publication_owner != publication_owner:
            raise ValueError("Subject-shape publication owner changed.")
        return _fake_coordinate_publication(
            root,
            root[path],
            path,
            selector_eligible=False,
            publication_owner=publication_owner,
        )

    monkeypatch.setattr(
        eye_geometry_source_mod,
        "load_completed_ineligible_subject_shape_coordinate_publication",
        _load_candidate,
    )
    monkeypatch.setattr(
        eye_geometry_source_mod,
        "validate_subject_shape_candidate_storage",
        lambda *_args, **_kwargs: (),
    )
    monkeypatch.setattr(
        mod.eye_writer,
        "load_persisted_keypoint_coordinate_surfaces",
        _fake_keypoint_coordinate_surfaces,
    )
    return publication_owner


def _stage_synthetic_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    source_name: str = "source.zarr",
    scratch_name: str = "scratch",
    run_name: str = "eye_1",
    chunk_rows: int = 2,
    keypoint_labels: tuple[str, ...] = _KEYPOINT_LABELS,
):
    source = tmp_path / source_name
    scratch = tmp_path / scratch_name
    _build_source(source, keypoint_labels=keypoint_labels)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name=run_name,
        chunk_rows=chunk_rows,
        fps=100.0,
    )
    staging = mod.stage_eye_angle_sources(
        plan,
        copy_backend="python",
        check_capacity=False,
    )
    return source, plan, staging


def _nested_subject_shape_authority(
    receipt: dict[str, object],
) -> dict[str, object]:
    return mod.eye_writer._staged_subject_shape_authority_from_input_receipt(receipt)


def _nested_keypoint_authority(
    receipt: dict[str, object],
) -> dict[str, object]:
    return mod.eye_writer._staged_keypoint_authority_from_input_receipt(receipt)


def _resign_integrity_record(record: dict[str, object]) -> dict[str, object]:
    body = copy.deepcopy(record)
    body.pop("record_sha256", None)
    return {
        **body,
        "record_sha256": mod.eye_writer._canonical_json_sha256(body),
    }


def _resign_receipt_with_keypoint_authority(
    plan: mod.EyeAngleMaterializationPlan,
    receipt: dict[str, object],
    authority: dict[str, object],
) -> dict[str, object]:
    updated = copy.deepcopy(receipt)
    updated["canonical_keypoint_authority"] = copy.deepcopy(authority)
    updated["canonical_keypoint_authority_sha256"] = authority["record_sha256"]
    source_contracts = copy.deepcopy(plan.source_contracts)
    source_contracts["keypoints"]["canonical_keypoint_authority"] = copy.deepcopy(
        authority
    )
    updated["source_contract_sha256"] = mod.eye_writer._canonical_json_sha256(
        source_contracts
    )
    return _resign_integrity_record(updated)


def _resolve_staged_context_from_receipt(
    plan: mod.EyeAngleMaterializationPlan,
    receipt: dict[str, object],
):
    canonical = mod.eye_writer._canonical_staged_input_integrity_receipt(receipt)
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="r",
        use_consolidated=False,
    )
    return mod.eye_writer._resolve_eye_angle_inputs(
        staged_root,
        subject_shape_run="shape_1",
        refined_subject_run=None,
        keypoint_run="kp_raw_1",
        _staged_subject_shape_authority=(
            mod.eye_writer._staged_subject_shape_authority_from_input_receipt(canonical)
        ),
        _staged_keypoint_authority=(
            mod.eye_writer._staged_keypoint_authority_from_input_receipt(canonical)
        ),
        _verify_staged_payload=False,
    )


def test_plan_rejects_unsealed_subject_shape_before_scratch_creation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)

    with pytest.raises(ValueError, match="not a canonical publication"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            fps=100.0,
            apply=False,
        )

    assert not scratch.exists()
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "eye_angle_runs" not in root["analysis"]


def test_direct_bundle_plan_to_staging_preserves_source_binding_authority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    expected_pointer = _accept_synthetic_direct_bundle_subject_shape_publication(
        monkeypatch,
        source,
    )

    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    receipt = plan.staged_input_integrity_receipt
    subject_pointer = receipt["subject_shape_authority"]["canonical_publication"][
        "assignment_keypoint_authority"
    ]
    keypoint_pointer = receipt["canonical_keypoint_authority"]["assignment_authority"]
    assert subject_pointer == expected_pointer
    assert keypoint_pointer == expected_pointer
    assert not scratch.exists()

    staging = mod.stage_eye_angle_sources(
        plan,
        copy_backend="python",
        check_capacity=False,
    )
    assert staging["status"] == "complete"
    staged = _resolve_staged_context_from_receipt(plan, receipt)
    assert staged.keypoint_source_mode == (
        mod.eye_writer.EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
    )
    assert (
        staged.canonical_keypoint_authority["assignment_authority"] == expected_pointer
    )


def test_plan_admits_only_exact_owner_bound_completed_ineligible_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    owner = _accept_synthetic_completed_ineligible_subject_shape_candidate(
        monkeypatch,
        source,
    )

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match="not a canonical publication"):
        eye_geometry_source_mod.resolve_eye_geometry_source(
            root,
            subject_shape_run="shape_1",
            prefer_subject_shape=True,
        )

    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        subject_shape_candidate_owner=owner,
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )

    admission = plan.subject_shape_candidate_admission
    assert admission is not None
    assert admission["expected_publication_owner"] == owner
    assert admission["source_stage_selector_eligible"] is False
    assert admission["normal_reader_authority"] is False
    assert admission["selector_activation"] is False
    assert admission["direct_consolidated_metadata"]["subtree_path"] == (
        _SHAPE_RUN_PATH
    )
    authority = plan.staged_input_integrity_receipt["subject_shape_authority"]
    assert authority["schema_version"] == (
        eye_geometry_source_mod.EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_CANDIDATE_AUTHORITY_SCHEMA_VERSION
    )
    assert authority["candidate_admission"] == admission
    assert not scratch.exists()

    mod.stage_eye_angle_sources(
        plan,
        copy_backend="python",
        check_capacity=False,
    )
    staged = _resolve_staged_context_from_receipt(
        plan,
        plan.staged_input_integrity_receipt,
    )
    assert staged.eye_geometry.source_authority_mode == "digest_bound_staged_subset"
    assert staged.eye_geometry.source_authority["candidate_admission"] == admission

    metadata_proof = SimpleNamespace(
        run_path=_SHAPE_RUN_PATH,
        manifest=SimpleNamespace(
            record_sha256=authority["canonical_publication"]["manifest_sha256"]
        ),
        row_count=authority["row_count"],
        selector_eligible=False,
        publication_owner=owner,
    )
    monkeypatch.setattr(
        eye_geometry_source_mod,
        "validate_sealed_subject_shape_publication_metadata",
        lambda *_args, **kwargs: (
            metadata_proof
            if kwargs["expected_selector_eligible"] is False
            else pytest.fail("candidate verification requested production lifecycle")
        ),
    )
    validated = (
        eye_geometry_source_mod.validate_staged_subject_shape_eye_geometry_authority(
            root,
            run_name="shape_1",
            authority=authority,
            expected_selector_eligible=False,
        )
    )
    assert validated["record_sha256"] == authority["record_sha256"]


def test_candidate_admission_rejects_wrong_owner_before_scratch_creation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_completed_ineligible_subject_shape_candidate(
        monkeypatch,
        source,
    )

    with pytest.raises(ValueError, match="publication owner changed"):
        mod.build_eye_angle_materialization_plan(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            subject_shape_candidate_owner="d" * 32,
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            fps=100.0,
        )

    assert not scratch.exists()


def test_candidate_admission_rejects_stale_consolidated_metadata_before_scratch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    owner = _accept_synthetic_completed_ineligible_subject_shape_candidate(
        monkeypatch,
        source,
    )
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root[_SHAPE_RUN_PATH].attrs["source_fingerprint"] = "changed-after-consolidation"

    with pytest.raises(RuntimeError, match="Direct/consolidated declaration differs"):
        mod.build_eye_angle_materialization_plan(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            subject_shape_candidate_owner=owner,
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            fps=100.0,
        )

    assert not scratch.exists()


def test_candidate_admission_rejects_wrong_storage_profile_before_scratch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    owner = _accept_synthetic_completed_ineligible_subject_shape_candidate(
        monkeypatch,
        source,
    )
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root[_SHAPE_RUN_PATH].attrs[
        SUBJECT_SHAPE_STORAGE_PROFILE_ID_ATTR
    ] = "unsupported_profile"
    zarr.consolidate_metadata(str(source))

    with pytest.raises(ValueError, match="differs from its exact admission receipt"):
        mod.build_eye_angle_materialization_plan(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            subject_shape_candidate_owner=owner,
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            fps=100.0,
        )

    assert not scratch.exists()


@pytest.mark.parametrize(
    ("relation", "through_symlink"),
    (
        pytest.param("equal", False, id="equal-direct"),
        pytest.param("equal", True, id="equal-symlink"),
        pytest.param("scratch_inside_source", False, id="scratch-child-direct"),
        pytest.param("scratch_inside_source", True, id="scratch-child-symlink"),
        pytest.param("source_inside_scratch", False, id="source-child-direct"),
        pytest.param("source_inside_scratch", True, id="source-child-symlink"),
    ),
)
def test_plan_rejects_all_resolved_source_scratch_overlap_before_open(
    tmp_path: Path,
    relation: str,
    through_symlink: bool,
) -> None:
    if relation == "equal":
        source = tmp_path / "source.zarr"
        source.mkdir()
        scratch_target = source
    elif relation == "scratch_inside_source":
        source = tmp_path / "source.zarr"
        scratch_target = source / "scratch"
        scratch_target.mkdir(parents=True)
    else:
        scratch_target = tmp_path / "scratch"
        source = scratch_target / "source.zarr"
        source.mkdir(parents=True)

    scratch_argument = scratch_target
    if through_symlink:
        scratch_argument = tmp_path / "scratch-alias"
        try:
            scratch_argument.symlink_to(scratch_target, target_is_directory=True)
        except OSError as exc:  # pragma: no cover - platform policy
            pytest.skip(f"symlink creation is unavailable: {exc}")

    with pytest.raises(
        ValueError,
        match="must be disjoint after resolving symlinks",
    ):
        mod.build_eye_angle_materialization_plan(
            source,
            scratch_root=scratch_argument,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            fps=100.0,
        )


def test_plan_rejects_reordered_same_count_instance_keys_before_scratch_creation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root["keypoints_runs/kp_raw_1/instance_key"][:] = np.asarray(
        [2, 1, 3, 4],
        dtype=np.uint64,
    )
    _accept_synthetic_subject_shape_publication(monkeypatch, source)

    with pytest.raises(ValueError, match="exact ordered instance_key identity"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            fps=100.0,
            apply=False,
        )

    assert not scratch.exists()
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "eye_angle_runs" not in root["analysis"]


def test_plan_rejects_refined_keypoint_assertion_before_scratch_creation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)

    with pytest.raises(
        ValueError,
        match="--keypoint-run differs from the exact base keypoint run sealed",
    ):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            # This argument is a canonical-base assertion, not a legacy-group
            # selector, even though a refined run with this name exists.
            keypoint_run="kp_refined_1",
            run_name="eye_1",
            fps=100.0,
            apply=False,
        )

    assert not scratch.exists()
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "eye_angle_runs" not in root["analysis"]


def test_plan_rejects_missing_fps_before_building_the_input_receipt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    receipt_builder_called = False

    def _unexpected_receipt_builder(*args: object, **kwargs: object) -> object:
        nonlocal receipt_builder_called
        receipt_builder_called = True
        raise AssertionError("receipt construction must not begin without FPS")

    monkeypatch.setattr(
        mod.eye_writer,
        "_build_staged_eye_angle_input_integrity_receipt",
        _unexpected_receipt_builder,
    )

    with pytest.raises(
        ValueError,
        match="requires a positive finite FPS",
    ):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run=None,
            run_name="eye_1",
            apply=False,
        )

    assert receipt_builder_called is False
    assert not scratch.exists()


def test_plan_binds_clipped_source_metadata_fps_as_authoritative(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    root = zarr.open_group(str(source), mode="r+", use_consolidated=False)
    root.attrs["source_video_metadata"] = {
        "schema_id": "palette.source_video_collection_metadata.v1",
        "layout": "clipped_video_collection",
        "fps": 30.0,
        "collection": {"members": [{"fps": 30.0}]},
    }

    result = mod.materialize_eye_angles(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run=None,
        run_name="eye_1",
        chunk_rows=2,
        apply=False,
    )

    plan = result["plan"]
    assert plan["fps"] == 30.0
    assert plan["fps_source"] == "authoritative_recording_metadata"
    assert plan["staged_input_integrity_receipt"]["scientific_parameters"] == {
        "fps": 30.0,
        "fps_source": "authoritative_recording_metadata",
    }
    assert not scratch.exists()


def test_plan_is_read_only_and_selects_only_resolved_geometry_and_keypoints(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)

    result = mod.materialize_eye_angles(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run=None,
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
        apply=False,
    )

    assert result["status"] == "planned"
    assert result["mutates_archive"] is False
    assert not scratch.exists()
    capture = result["runtime_telemetry"]["execution"]["plan_resolution"][
        "receipt_capture"
    ]
    assert capture["identity_policy"] == (
        "report_only_excluded_from_scientific_identity_and_payload_digests"
    )
    assert capture["receipt_chunk_count"] == 2
    assert capture["requested_read_workers"] == 4
    assert capture["effective_read_workers"] == 4
    assert capture["source_array_count"] == 8
    assert capture["source_read_count"] == 16
    assert capture["authority_only_not_worker_inputs"] == [
        "analysis/subject_shape_runs/shape_1/relations/eye_pair/separation_px"
    ]
    plan = result["plan"]
    assert plan["row_count"] == 4
    assert plan["frame_count"] == 4
    assert plan["angle_chunk_rows"] == 4096
    assert plan["angle_chunk_columns"] == 16
    assert plan["output_shard_rows"] == 131072
    assert plan["angle_shard_columns"] == 32
    assert plan["fps_source"] == "cli_override"
    assert plan["keypoint_run"] == "kp_raw_1"
    assert plan["source_keypoint_run"] == "kp_raw_1"
    receipt = plan["staged_input_integrity_receipt"]
    assert receipt["schema_id"] == (
        mod.eye_writer.EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_ID
    )
    assert receipt["integrity_scope"] == (
        mod.eye_writer.EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCOPE
    )
    assert receipt["closed_logical_input_inventory"] is True
    assert receipt["normal_reader_authority"] is False
    assert receipt["coordinate_authority"] is False
    assert receipt["scientific_parameters"] == {
        "fps": 100.0,
        "fps_source": "cli_override",
    }
    assert len(receipt["record_sha256"]) == 64
    assert plan["staged_input_integrity_receipt_sha256"] == (receipt["record_sha256"])

    authority = _nested_subject_shape_authority(receipt)
    assert authority["schema_id"] == (
        eye_geometry_source_mod.EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_AUTHORITY_SCHEMA_ID
    )
    assert authority["closed_array_inventory"] is True
    assert authority["normal_reader_authority"] is False
    assert len(authority["record_sha256"]) == 64
    assert set(authority["allowed_arrays"]) == set(_SHAPE_ARRAY_PATHS)
    assert receipt["subject_shape_authority_sha256"] == (authority["record_sha256"])
    assert plan["source_contracts"]["eye_geometry"]["source_authority"] == (authority)
    keypoint_authority = _nested_keypoint_authority(receipt)
    assert keypoint_authority["schema_id"] == (
        mod.eye_writer.EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_ID
    )
    assert keypoint_authority["keypoint_run_path"] == _KEYPOINT_RUN_PATH
    assert keypoint_authority["keypoint_labels"] == list(_KEYPOINT_LABELS)
    assert keypoint_authority["closed_array_inventory"] is True
    assert keypoint_authority["normal_reader_authority"] is False
    assert set(keypoint_authority["arrays"]) == {
        "keypoints_roi",
        "detection_success",
        "instance_key",
        "source_acquisition_frame_index",
    }
    assert keypoint_authority["ordered_row_alignment"]["policy"] == (
        "same_ordered_observation_instance_and_acquisition_time_v1"
    )
    assert receipt["canonical_keypoint_authority_sha256"] == (
        keypoint_authority["record_sha256"]
    )
    assert plan["source_contracts"]["keypoints"]["source_mode"] == (
        mod.eye_writer.EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
    )
    assert (
        plan["source_contracts"]["keypoints"]["canonical_keypoint_authority"]
        == keypoint_authority
    )
    expected_source_refs = {
        "ellipse_params": [
            "analysis/subject_shape_runs/shape_1/components/eye_left/ellipse_params",
            "analysis/subject_shape_runs/shape_1/components/eye_right/ellipse_params",
        ],
        "ellipse_success": [
            "analysis/subject_shape_runs/shape_1/components/eye_left/ellipse_success",
            "analysis/subject_shape_runs/shape_1/components/eye_right/ellipse_success",
        ],
        "keypoints_roi": ["keypoints_runs/kp_raw_1/keypoints_roi"],
        "detection_success": ["keypoints_runs/kp_raw_1/detection_success"],
        "instance_key": ["keypoints_runs/kp_raw_1/instance_key"],
        "source_acquisition_frame_index": [
            "keypoints_runs/kp_raw_1/source_acquisition_frame_index"
        ],
    }
    assert set(receipt["logical_inputs"]) == set(expected_source_refs)
    for role, refs in expected_source_refs.items():
        logical_input = receipt["logical_inputs"][role]
        assert logical_input["source_array_refs"] == refs
        assert logical_input["snapshot_shape"][0] == 4

    assert [
        (chunk["chunk_index"], chunk["start_row"], chunk["stop_row"])
        for chunk in receipt["chunks"]
    ] == [(0, 0, 2), (1, 2, 4)]
    for chunk in receipt["chunks"]:
        assert set(chunk["logical_inputs"]) == set(expected_source_refs)
        assert len(chunk["record_sha256"]) == 64
        for payload in chunk["logical_inputs"].values():
            assert payload["shape"][0] == (chunk["stop_row"] - chunk["start_row"])
            assert len(payload["content_sha256"]) == 64
    assert all("masks_roi" not in path for path in plan["selected_arrays"])
    assert all(not path.endswith("/heading") for path in plan["selected_arrays"])
    assert plan["selected_arrays"] == sorted(
        [
            "analysis/subject_shape_runs/shape_1/components/eye_left/ellipse_params",
            "analysis/subject_shape_runs/shape_1/components/eye_left/ellipse_success",
            "analysis/subject_shape_runs/shape_1/components/eye_right/ellipse_params",
            "analysis/subject_shape_runs/shape_1/components/eye_right/ellipse_success",
            "analysis/subject_shape_runs/shape_1/relations/eye_pair/separation_px",
            "keypoints_runs/kp_raw_1/detection_success",
            "keypoints_runs/kp_raw_1/instance_key",
            "keypoints_runs/kp_raw_1/keypoints_roi",
            "keypoints_runs/kp_raw_1/source_acquisition_frame_index",
        ]
    )
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "eye_angle_runs" not in root["analysis"]


def test_receipt_plan_preserves_manifest_without_changing_report_plan_schema(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)

    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )

    report_plan = plan.to_json()
    assert report_plan["schema_id"] == mod.MATERIALIZATION_SCHEMA_ID
    assert "schema_version" not in report_plan
    assert "planner_git_sha" not in report_plan
    assert "planner_git_dirty" not in report_plan
    assert "physical_files" not in report_plan
    serialized = plan.to_receipt_payload()
    assert serialized["schema_id"] == mod.MATERIALIZATION_PLAN_SCHEMA_ID
    assert serialized["schema_version"] == mod.MATERIALIZATION_PLAN_SCHEMA_VERSION
    assert serialized["physical_file_count"] == len(plan.physical_files)
    assert serialized["physical_files"] == [
        {
            "relative_path": item.relative_path,
            "size_bytes": item.size_bytes,
            "mtime_ns": item.mtime_ns,
        }
        for item in plan.physical_files
    ]
    assert serialized["physical_files"]
    assert [item["relative_path"] for item in serialized["physical_files"]] == sorted(
        item["relative_path"] for item in serialized["physical_files"]
    )
    assert not scratch.exists()


def test_admission_receipt_round_trip_preserves_complete_physical_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)

    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run=None,
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)

    assert receipt["schema_id"] == mod.MATERIALIZATION_ADMISSION_RECEIPT_SCHEMA_ID
    assert receipt["schema_version"] == (
        mod.MATERIALIZATION_ADMISSION_RECEIPT_SCHEMA_VERSION
    )
    assert receipt["payload_digest"] == mod.canonical_json_sha256(receipt["payload"])
    round_tripped = mod.EyeAngleMaterializationPlan.from_json(receipt["payload"])
    assert round_tripped.to_receipt_payload() == receipt["payload"]
    assert round_tripped.physical_files == plan.physical_files
    assert [item.to_json() for item in round_tripped.physical_files] == [
        item.to_json() for item in plan.physical_files
    ]
    assert not scratch.exists()


def test_admission_receipt_tamper_is_rejected_at_each_digest_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    monkeypatch.setattr(
        mod,
        "validate_direct_consolidated_subtree",
        lambda *_args, **_kwargs: SimpleNamespace(
            to_json=lambda: {
                "status": "equivalent",
                "subtree_path": _SHAPE_RUN_PATH,
            }
        ),
    )
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run=None,
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)

    outer_tampered = copy.deepcopy(receipt)
    outer_tampered["payload_digest"] = "0" * 64
    with pytest.raises(ValueError, match="payload digest differs"):
        mod.validate_eye_angle_materialization_admission_receipt(outer_tampered)

    payload_tampered = copy.deepcopy(receipt)
    payload_tampered["payload"]["run_name"] = "other_run"
    with pytest.raises(ValueError, match="payload digest differs"):
        mod.validate_eye_angle_materialization_admission_receipt(payload_tampered)

    nested_tampered = copy.deepcopy(receipt)
    nested_receipt = nested_tampered["payload"]["staged_input_integrity_receipt"]
    nested_receipt["record_sha256"] = "f" * 64
    nested_tampered["payload_digest"] = mod.canonical_json_sha256(
        nested_tampered["payload"]
    )
    with pytest.raises(ValueError, match="receipt is unsupported or stale"):
        mod.validate_eye_angle_materialization_admission_receipt(nested_tampered)

    dirty_planner = copy.deepcopy(receipt)
    dirty_planner["payload"]["planner_git_dirty"] = True
    dirty_planner["payload_digest"] = mod.canonical_json_sha256(
        dirty_planner["payload"]
    )
    with pytest.raises(ValueError, match="clean, full Git commit"):
        mod.validate_eye_angle_materialization_admission_receipt(dirty_planner)


@pytest.mark.parametrize("mutation", ("missing", "extra", "changed"))
def test_admission_receipt_rejects_physical_file_manifest_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutation: str,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run=None,
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    receipt = copy.deepcopy(mod.build_eye_angle_materialization_admission_receipt(plan))
    physical_files = receipt["payload"]["physical_files"]
    if mutation == "missing":
        physical_files.pop()
    elif mutation == "extra":
        last = dict(physical_files[-1])
        last["relative_path"] = "zz-extra-file"
        physical_files.append(last)
        receipt["payload"]["physical_file_count"] += 1
    else:
        physical_files[0]["size_bytes"] += 1
    receipt["payload_digest"] = mod.canonical_json_sha256(receipt["payload"])

    with pytest.raises(ValueError, match="physical file|physical inventory"):
        mod.validate_eye_angle_materialization_admission_receipt(receipt)


def test_admission_receipt_round_trip_is_strict_json_and_create_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run=None,
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    receipt_path = tmp_path / "admission.json"
    mod._write_admission_receipt_create_only(
        receipt_path,
        mod.build_eye_angle_materialization_admission_receipt(plan),
    )

    loaded = mod.load_eye_angle_materialization_admission_receipt(receipt_path)
    assert loaded == mod.build_eye_angle_materialization_admission_receipt(plan)
    loaded_plan = mod.EyeAngleMaterializationPlan.from_json(loaded["payload"])
    assert loaded_plan.to_json() == plan.to_json()
    assert loaded_plan.physical_files == plan.physical_files

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        mod._write_admission_receipt_create_only(
            receipt_path,
            mod.build_eye_angle_materialization_admission_receipt(plan),
        )
    assert not scratch.exists()


def _admission_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Path, Path, mod.EyeAngleMaterializationPlan, dict[str, object], Path]:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_canonical_admission_source(monkeypatch, source)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    receipt_path = tmp_path / "admission.json"
    mod._write_admission_receipt_create_only(receipt_path, receipt)
    return source, scratch, plan, receipt, receipt_path


def _build_canonical_admission_source(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
) -> None:
    """Create the shared immutable source fixture used by receipt consumers."""

    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    zarr.consolidate_metadata(str(source))


def _worker_results_for_receipt(
    receipt: dict[str, object],
) -> list[dict[str, object]]:
    chunks = receipt["chunks"]
    assert isinstance(chunks, list)
    return [
        {
            "chunk_timing": {"chunk_index": index},
            "staged_input_chunk_receipt_sha256": chunk["record_sha256"],
        }
        for index, chunk in enumerate(chunks)
    ]


def test_reused_receipt_validates_full_publication_without_proof_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, plan, _receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "instance_key" in root[_SHAPE_RUN_PATH]

    def _unexpected_full_reload_or_payload_hash(
        *_args: object,
        **_kwargs: object,
    ) -> object:
        raise AssertionError(
            "receipt reuse must not reload full publication proofs or hash payloads"
        )

    monkeypatch.setattr(
        mod,
        "_resolve_source_plan",
        _unexpected_full_reload_or_payload_hash,
    )
    monkeypatch.setattr(
        eye_geometry_source_mod,
        "load_persisted_subject_shape_coordinate_publication",
        _unexpected_full_reload_or_payload_hash,
    )
    monkeypatch.setattr(
        mod.eye_writer,
        "load_assignment_keypoint_source",
        _unexpected_full_reload_or_payload_hash,
    )
    monkeypatch.setattr(
        eye_geometry_source_mod,
        "array_payload_sha256",
        _unexpected_full_reload_or_payload_hash,
    )
    monkeypatch.setattr(
        mod.eye_writer,
        "array_values_sha256",
        _unexpected_full_reload_or_payload_hash,
    )

    freshness = mod._validate_reused_plan_source(plan)

    assert freshness["status"] == "current"
    assert freshness["row_count"] == plan.row_count
    assert freshness["selected_arrays"] == list(plan.selected_arrays)
    assert freshness["validation_mode"] == (
        "sealed_receipt_live_metadata_and_physical_revision_v1"
    )
    assert freshness["payload_rehash"] is False
    assert not scratch.exists()


def test_receipt_bound_staged_subset_keeps_closed_array_topology(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="a",
        use_consolidated=False,
    )
    staged_shape = staged_root[_SHAPE_RUN_PATH]
    staged_shape.create_array(
        "unexpected_full_publication_surface",
        data=np.ones(plan.row_count, dtype=np.float32),
        chunks=(2,),
    )

    with pytest.raises(
        ValueError,
        match="Staged subject-shape subset has a noncanonical array inventory",
    ):
        mod._resolve_source_plan(
            plan.staged_zarr,
            subject_shape_run=plan.subject_shape_run,
            keypoint_run=plan.keypoint_run,
            staged_input_integrity_receipt=plan.staged_input_integrity_receipt,
            source_physical_profile=(
                mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET
            ),
            verify_staged_payload=False,
        )


def test_streaming_array_digest_matches_canonical_array_digest() -> None:
    values = np.arange(60, dtype=np.float32).reshape(10, 3, 2)
    values[1, 0, 0] = np.nan
    values[2, 0, 0] = np.float32(-0.0)
    streaming = mod.eye_writer._StreamingArrayValuesSha256(
        dtype=values.dtype,
        shape=values.shape,
    )
    for chunk in (values[:3], values[3:8], values[8:]):
        streaming.update(chunk)
    assert streaming.hexdigest() == array_values_sha256(values)

    empty = np.empty((0, 3), dtype=np.uint64)
    empty_streaming = mod.eye_writer._StreamingArrayValuesSha256(
        dtype=empty.dtype,
        shape=empty.shape,
    )
    assert empty_streaming.hexdigest() == array_values_sha256(empty)


def test_plan_receipt_builder_reads_access_units_without_worker_chunk_rescans(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    snapshot_calls = 0
    receipt_verify_flags: list[object] = []
    root_open_calls = 0
    real_snapshot = mod.eye_writer._load_eye_angle_chunk_input_snapshot
    real_validate = mod.eye_writer._validate_staged_eye_angle_input_integrity_receipt
    real_open_root = mod.open_zarr_root

    def _record_snapshot(*args: object, **kwargs: object) -> object:
        nonlocal snapshot_calls
        snapshot_calls += 1
        return real_snapshot(*args, **kwargs)

    def _record_validate(*args: object, **kwargs: object) -> object:
        receipt_verify_flags.append(kwargs.get("verify_payload"))
        return real_validate(*args, **kwargs)

    def _unexpected_frame_rescan(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("planning must not rescan frame indices after sealing")

    def _record_open_root(*args: object, **kwargs: object) -> object:
        nonlocal root_open_calls
        root_open_calls += 1
        return real_open_root(*args, **kwargs)

    monkeypatch.setattr(
        mod.eye_writer,
        "_load_eye_angle_chunk_input_snapshot",
        _record_snapshot,
    )
    monkeypatch.setattr(
        mod.eye_writer,
        "_validate_staged_eye_angle_input_integrity_receipt",
        _record_validate,
    )
    monkeypatch.setattr(
        mod.eye_writer,
        "_load_validated_staged_frame_indices",
        _unexpected_frame_rescan,
    )
    monkeypatch.setattr(mod, "open_zarr_root", _record_open_root)
    capture_telemetry: dict[str, object] = {}

    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
        _receipt_capture_telemetry=capture_telemetry,
    )

    assert snapshot_calls == 0
    assert root_open_calls == 1
    assert receipt_verify_flags == [False]
    assert len(plan.staged_input_integrity_receipt["chunks"]) == 2
    assert capture_telemetry["scan_profile"] == "inner_chunk_single_read_v1"
    assert capture_telemetry["logical_worker_inputs"] == list(
        mod.eye_writer._EYE_ANGLE_WORKER_LOGICAL_INPUTS
    )
    assert capture_telemetry["authority_only_not_worker_inputs"] == [
        "analysis/subject_shape_runs/shape_1/relations/eye_pair/separation_px"
    ]


class _CountingReceiptArray:
    def __init__(
        self,
        values: np.ndarray,
        *,
        shards: tuple[int, ...] | None,
        chunks: tuple[int, ...],
    ) -> None:
        self._values = np.asarray(values)
        self.shape = self._values.shape
        self.dtype = self._values.dtype
        self.shards = shards
        self.chunks = chunks
        self.reads: list[tuple[int, int]] = []

    def __getitem__(self, key: object) -> np.ndarray:
        if not isinstance(key, slice):
            raise AssertionError("Receipt scanner must use row slices.")
        start = int(key.start or 0)
        stop = int(key.stop if key.stop is not None else self.shape[0])
        self.reads.append((start, stop))
        return np.asarray(self._values[key])


def test_access_aligned_direct_receipt_scan_reads_each_inner_chunk_once() -> None:
    values = np.arange(50, dtype=np.float32).reshape(25, 2)
    source = _CountingReceiptArray(
        values,
        shards=(10, 2),
        chunks=(4, 2),
    )
    accumulator = mod.eye_writer._LogicalInputReceiptAccumulator(
        dtype=values.dtype,
        shape=values.shape,
        chunk_rows=3,
    )
    telemetry: dict[str, object] = {}

    mod.eye_writer._scan_direct_receipt_input(
        source,
        array_ref="keypoints_runs/kp/keypoints_roi",
        accumulator=accumulator,
        telemetry=telemetry,
    )

    assert source.reads == [
        (0, 4),
        (4, 8),
        (8, 12),
        (12, 16),
        (16, 20),
        (20, 24),
        (24, 25),
    ]
    assert accumulator.full_digest() == array_values_sha256(values)
    for chunk_index, (start, stop) in enumerate(accumulator.ranges):
        payload = accumulator.chunk_payload(chunk_index)
        assert payload["content_sha256"] == array_values_sha256(values[start:stop])
    record = telemetry["keypoints_runs/kp/keypoints_roi"]
    assert record["storage_unit_kind"] == "inner_chunk"
    assert record["storage_shape"] == [4, 2]
    assert record["source_read_count"] == 7
    assert record["source_rows_read"] == 25


def test_access_aligned_stacked_scan_handles_misaligned_chunk_grids_once() -> None:
    left_values = np.arange(115, dtype=np.float32).reshape(23, 5)
    right_values = left_values + np.float32(1000.0)
    left = _CountingReceiptArray(
        left_values,
        shards=(10, 5),
        chunks=(5, 5),
    )
    right = _CountingReceiptArray(
        right_values,
        shards=(6, 5),
        chunks=(3, 5),
    )
    stacked = np.stack((left_values, right_values), axis=1)
    accumulator = mod.eye_writer._LogicalInputReceiptAccumulator(
        dtype=stacked.dtype,
        shape=stacked.shape,
        chunk_rows=4,
    )
    left_hash = mod.eye_writer._StreamingArrayValuesSha256(
        dtype=left_values.dtype,
        shape=left_values.shape,
    )
    right_hash = mod.eye_writer._StreamingArrayValuesSha256(
        dtype=right_values.dtype,
        shape=right_values.shape,
    )

    mod.eye_writer._scan_stacked_receipt_input(
        left,
        right,
        left_ref="shape/left",
        right_ref="shape/right",
        accumulator=accumulator,
        left_authority_hash=left_hash,
        right_authority_hash=right_hash,
    )

    assert left.reads == [(0, 5), (5, 10), (10, 15), (15, 20), (20, 23)]
    assert right.reads == [
        (0, 3),
        (3, 6),
        (6, 9),
        (9, 12),
        (12, 15),
        (15, 18),
        (18, 21),
        (21, 23),
    ]
    assert accumulator.full_digest() == array_values_sha256(stacked)
    assert left_hash.hexdigest() == array_values_sha256(left_values)
    assert right_hash.hexdigest() == array_values_sha256(right_values)


def test_access_aligned_receipt_matches_legacy_worker_chunk_snapshots(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    _build_source(source, rows=11)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    context, *_rest = mod._resolve_source_plan(
        source,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
    )

    receipt = mod.eye_writer._build_staged_eye_angle_input_integrity_receipt(
        context,
        chunk_rows=3,
        fps=100.0,
        fps_source="cli_override",
    )
    parallel_receipt = mod.eye_writer._build_staged_eye_angle_input_integrity_receipt(
        context,
        chunk_rows=3,
        fps=100.0,
        fps_source="cli_override",
        _read_workers=4,
    )
    legacy_chunks = []
    for chunk_index, (start_row, stop_row) in enumerate(
        mod.eye_writer._row_chunks(11, 3)
    ):
        snapshot = mod.eye_writer._load_eye_angle_chunk_input_snapshot(
            context,
            start_row=start_row,
            stop_row=stop_row,
        )
        legacy_chunks.append(
            mod.eye_writer._chunk_integrity_record(
                snapshot,
                chunk_index=chunk_index,
                start_row=start_row,
                stop_row=stop_row,
            )
        )
    expected = copy.deepcopy(receipt)
    expected["chunks"] = legacy_chunks
    expected = _resign_integrity_record(expected)

    assert receipt == expected
    assert parallel_receipt == expected


def test_complete_worker_input_attestation_binds_exact_receipt_chunk_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, _scratch, plan, _receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    integrity_receipt = plan.staged_input_integrity_receipt
    results = _worker_results_for_receipt(integrity_receipt)

    attestation = mod.eye_writer._complete_worker_input_attestation(
        integrity_receipt,
        list(reversed(results)),
    )

    assert (
        mod.eye_writer._canonical_worker_input_attestation(
            attestation,
            receipt=integrity_receipt,
        )
        == attestation
    )
    assert attestation["complete_worker_chunk_set"] is True
    assert attestation["chunk_count"] == len(results)
    assert attestation["staged_input_integrity_receipt_sha256"] == (
        integrity_receipt["record_sha256"]
    )


def test_worker_input_attestation_rejects_incomplete_or_misbound_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, _scratch, plan, _receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    integrity_receipt = plan.staged_input_integrity_receipt
    results = _worker_results_for_receipt(integrity_receipt)

    with pytest.raises(RuntimeError, match="complete receipt chunk index set"):
        mod.eye_writer._complete_worker_input_attestation(
            integrity_receipt,
            results[:-1],
        )

    with pytest.raises(RuntimeError, match="invalid or duplicate"):
        mod.eye_writer._complete_worker_input_attestation(
            integrity_receipt,
            [*results, copy.deepcopy(results[0])],
        )

    swapped = copy.deepcopy(results)
    swapped[0]["staged_input_chunk_receipt_sha256"] = results[1][
        "staged_input_chunk_receipt_sha256"
    ]
    with pytest.raises(RuntimeError, match="exact complete ordered"):
        mod.eye_writer._complete_worker_input_attestation(
            integrity_receipt,
            swapped,
        )


def test_receipt_bound_staging_defers_all_payload_checks_to_workers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, _scratch, plan, _receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    receipt_verify_flags: list[object] = []
    resolver_verify_flags: list[object] = []
    real_validate = mod.eye_writer._validate_staged_eye_angle_input_integrity_receipt
    real_resolve = mod.eye_writer._resolve_eye_angle_inputs

    def _record_validate(*args: object, **kwargs: object) -> object:
        receipt_verify_flags.append(kwargs.get("verify_payload"))
        return real_validate(*args, **kwargs)

    def _record_resolve(*args: object, **kwargs: object) -> object:
        if kwargs.get("_staged_subject_shape_authority") is not None:
            resolver_verify_flags.append(kwargs.get("_verify_staged_payload"))
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(
        mod.eye_writer,
        "_validate_staged_eye_angle_input_integrity_receipt",
        _record_validate,
    )
    monkeypatch.setattr(mod.eye_writer, "_resolve_eye_angle_inputs", _record_resolve)

    staging = mod.stage_eye_angle_sources(
        plan,
        copy_backend="python",
        check_capacity=False,
    )

    assert receipt_verify_flags and set(receipt_verify_flags) == {False}
    assert resolver_verify_flags and set(resolver_verify_flags) == {False}
    assert staging["staged_payload_verification"] == {
        "mode": "deferred_complete_worker_chunk_attestation_v1",
        "receipt_sha256": plan.staged_input_integrity_receipt["record_sha256"],
        "precompute_full_decoded_scan": False,
        "publication_requires_complete_worker_chunk_set": True,
    }
    source_audit = staging["source_revision_audit"]
    assert source_audit["payload_verification_mode"] == (
        "sealed_receipt_metadata_authority_inventory_v1"
    )
    assert source_audit["full_selected_scientific_input_content_hash"] is False


def test_apply_with_valid_admission_receipt_skips_plan_and_staged_receipt_rebuild(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, scratch, plan, receipt, receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    builder_called = False
    staged_receipt_builder_called = False
    stage_plans: list[mod.EyeAngleMaterializationPlan] = []

    def _unexpected_plan(*_args: object, **_kwargs: object) -> object:
        nonlocal builder_called
        builder_called = True
        raise AssertionError("valid admission receipt must bypass plan rebuilding")

    def _unexpected_staged_receipt(*_args: object, **_kwargs: object) -> object:
        nonlocal staged_receipt_builder_called
        staged_receipt_builder_called = True
        raise AssertionError("valid admission receipt must not rebuild staged receipt")

    def _stage(
        received_plan: mod.EyeAngleMaterializationPlan,
        **_kwargs: object,
    ) -> dict[str, object]:
        stage_plans.append(received_plan)
        return {"status": "complete"}

    class _StopAfterAdmission(RuntimeError):
        pass

    def _stop_writer(*_args: object, **_kwargs: object) -> None:
        raise _StopAfterAdmission("stop after receipt admission")

    monkeypatch.setattr(mod, "build_eye_angle_materialization_plan", _unexpected_plan)
    monkeypatch.setattr(
        mod.eye_writer,
        "_build_staged_eye_angle_input_integrity_receipt",
        _unexpected_staged_receipt,
    )
    monkeypatch.setattr(mod, "stage_eye_angle_sources", _stage)
    monkeypatch.setattr(mod.eye_writer, "main", _stop_writer)

    with pytest.raises(
        _StopAfterAdmission,
        match="stop after receipt admission",
    ) as stopped:
        mod.apply_eye_angle_materialization_plan(
            receipt_path,
            copy_backend="python",
            keep_scratch=True,
            check_capacity=False,
        )

    assert builder_called is False
    assert staged_receipt_builder_called is False
    assert stage_plans == [plan]
    assert not scratch.exists()
    telemetry = stopped.value.palette_runtime_telemetry
    resolution = telemetry["execution"]["plan_resolution"]
    assert resolution["mode"] == "admission_receipt_reuse"
    assert resolution["build_eye_angle_materialization_plan_calls"] == 0
    assert resolution["build_subject_shape_candidate_admission_calls"] == 0
    assert resolution["build_staged_input_integrity_receipt_calls"] == 0
    assert resolution["receipt_payload_digest"] == receipt["payload_digest"]


def test_same_size_payload_mutation_with_restored_mtime_fails_in_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    target = next(
        item
        for item in plan.physical_files
        if "ellipse_success/c/0" in item.relative_path
    )
    staged_verify_called = False
    payload_verify_flags: list[object] = []
    writer_called = False

    real_staged_verify = (
        mod.eye_writer._validate_staged_eye_angle_input_integrity_receipt
    )

    def _record_staged_verify(*args: object, **kwargs: object) -> object:
        nonlocal staged_verify_called
        staged_verify_called = True
        payload_verify_flags.append(kwargs.get("verify_payload"))
        return real_staged_verify(*args, **kwargs)

    real_writer = mod.eye_writer.main

    def _tamper_then_run_writer(*args: object, **kwargs: object) -> object:
        nonlocal writer_called
        writer_called = True
        staged_path = plan.staged_zarr / target.relative_path
        original_stat = staged_path.stat()
        staged_root = zarr.open_group(
            str(plan.staged_zarr),
            mode="a",
            use_consolidated=False,
        )
        staged_array = staged_root[
            "analysis/subject_shape_runs/shape_1/components/eye_left/ellipse_success"
        ]
        staged_array[0] = not bool(staged_array[0])
        os.utime(
            staged_path,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        assert staged_path.stat().st_size == target.size_bytes
        assert staged_path.stat().st_mtime_ns == target.mtime_ns
        return real_writer(*args, **kwargs)

    monkeypatch.setattr(
        mod.eye_writer,
        "_validate_staged_eye_angle_input_integrity_receipt",
        _record_staged_verify,
    )
    monkeypatch.setattr(mod.eye_writer, "main", _tamper_then_run_writer)

    with pytest.raises(
        (ValueError, RuntimeError), match="staged|integrity|payload|Zstd"
    ):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            copy_backend="python",
            admission_receipt=receipt,
            apply=True,
        )

    assert staged_verify_called is True
    assert payload_verify_flags
    assert set(payload_verify_flags) == {False}
    assert writer_called is True


def test_admission_receipt_request_conflicts_fail_before_scratch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, _plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )

    with pytest.raises(ValueError, match="run_name differs from request"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="different_run",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )
    assert not scratch.exists()

    with pytest.raises(ValueError, match="output is available only in plan mode"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            admission_receipt_output=tmp_path / "other.json",
            apply=True,
        )
    assert not scratch.exists()

    wrong_commit = copy.deepcopy(receipt)
    wrong_commit["payload"]["planner_git_sha"] = "b" * 40
    wrong_commit["payload_digest"] = mod.canonical_json_sha256(wrong_commit["payload"])
    with pytest.raises(ValueError, match="exact clean Git commit"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=wrong_commit,
            apply=True,
        )
    assert not scratch.exists()


def test_admission_receipt_cli_plan_writes_and_apply_reads_same_sealed_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_canonical_admission_source(monkeypatch, source)
    receipt_path = tmp_path / "admission.json"
    report_path = tmp_path / "plan.json"
    assert (
        mod.main(
            [
                str(source),
                "--subject-shape-run",
                "shape_1",
                "--keypoint-run",
                "kp_raw_1",
                "--run-name",
                "eye_1",
                "--scratch-root",
                str(scratch),
                "--chunk-size",
                "2",
                "--fps",
                "100",
                "--write-admission-receipt",
                str(receipt_path),
                "--report",
                str(report_path),
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    receipt = mod.load_eye_angle_materialization_admission_receipt(receipt_path)
    assert report["admission_receipt_path"] == str(receipt_path.resolve())
    assert report["admission_receipt_payload_digest"] == receipt["payload_digest"]
    assert "admission_receipt" not in report
    assert receipt["payload"]["physical_files"]
    assert not scratch.exists()

    class _StopAfterAdmission(RuntimeError):
        pass

    builder_called = False

    def _unexpected_plan(*_args: object, **_kwargs: object) -> object:
        nonlocal builder_called
        builder_called = True
        raise AssertionError("CLI receipt apply must bypass plan rebuilding")

    def _stop_stage(*_args: object, **_kwargs: object) -> object:
        raise _StopAfterAdmission("stop after CLI receipt admission")

    monkeypatch.setattr(mod, "build_eye_angle_materialization_plan", _unexpected_plan)
    monkeypatch.setattr(mod, "stage_eye_angle_sources", _stop_stage)
    with pytest.raises(_StopAfterAdmission, match="stop after CLI receipt admission"):
        mod.main(
            [
                str(source),
                "--subject-shape-run",
                "shape_1",
                "--keypoint-run",
                "kp_raw_1",
                "--run-name",
                "eye_1",
                "--scratch-root",
                str(scratch),
                "--chunk-size",
                "2",
                "--fps",
                "100",
                "--admission-receipt",
                str(receipt_path),
                "--apply",
                "--json",
            ]
        )
    assert builder_called is False
    assert not scratch.exists()


def test_preexisting_receipt_bound_scratch_blocks_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, _plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    scratch.mkdir()
    marker = scratch / "prior-attempt.marker"
    marker.write_text("prior attempt", encoding="utf-8")
    builder_called = False

    def _unexpected_plan(*_args: object, **_kwargs: object) -> object:
        nonlocal builder_called
        builder_called = True
        raise AssertionError("receipt apply must not fall back to live planning")

    monkeypatch.setattr(mod, "build_eye_angle_materialization_plan", _unexpected_plan)

    with pytest.raises(FileExistsError, match="existing scratch root"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )

    assert builder_called is False
    assert marker.read_text(encoding="utf-8") == "prior attempt"


@pytest.mark.parametrize("mutation", ("missing", "extra", "changed"))
def test_admission_apply_rejects_stale_physical_source_inventory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutation: str,
) -> None:
    source, scratch, plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    target = next(
        item
        for item in plan.physical_files
        if not item.relative_path.endswith("zarr.json")
    )
    target_path = source / target.relative_path
    if mutation == "missing":
        target_path.unlink()
    elif mutation == "changed":
        stat = target_path.stat()
        os.utime(target_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    else:
        extra = (
            source
            / "analysis/subject_shape_runs/shape_1/components/eye_left"
            / "ellipse_params"
            / "unexpected"
        )
        extra.write_bytes(b"extra")

    with pytest.raises(RuntimeError, match="freshness check failed"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )
    assert not scratch.exists()


def test_admission_apply_rejects_changed_lifecycle_evidence_before_scratch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, _plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    parent = root["analysis"].require_group("eye_angle_runs")
    parent.attrs["latest"] = "another_run"

    with pytest.raises(RuntimeError, match="source selectors changed"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )
    assert not scratch.exists()


def test_admission_apply_rejects_stale_canonical_consolidated_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, _plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )

    def _stale_metadata(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("stale canonical consolidated metadata")

    monkeypatch.setattr(
        mod,
        "validate_direct_consolidated_subtree",
        _stale_metadata,
    )
    with pytest.raises(RuntimeError, match="stale canonical consolidated metadata"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )
    assert not scratch.exists()


def test_admission_apply_rejects_selected_source_symlink_before_scratch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    selected = next(
        item
        for item in plan.physical_files
        if not item.relative_path.endswith("zarr.json")
    )
    selected_path = source / selected.relative_path
    replacement = tmp_path / "replacement-payload"
    shutil.copy2(selected_path, replacement)
    selected_path.unlink()
    selected_path.symlink_to(replacement)

    with pytest.raises(RuntimeError, match="freshness check failed"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )
    assert not scratch.exists()


def test_invalid_admission_receipt_never_falls_back_to_live_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, scratch, _plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    invalid = copy.deepcopy(receipt)
    invalid["payload_digest"] = "0" * 64
    builder_called = False

    def _unexpected_plan(*_args: object, **_kwargs: object) -> object:
        nonlocal builder_called
        builder_called = True
        raise AssertionError("invalid receipt must not fall back to live planning")

    monkeypatch.setattr(mod, "build_eye_angle_materialization_plan", _unexpected_plan)
    with pytest.raises(ValueError, match="payload digest differs"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=invalid,
            apply=True,
        )
    assert builder_called is False
    assert not scratch.exists()


def test_no_admission_receipt_keeps_live_plan_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    original = mod.build_eye_angle_materialization_plan
    calls = 0

    def _counting_plan(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mod, "build_eye_angle_materialization_plan", _counting_plan)
    result = mod.materialize_eye_angles(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run=None,
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
        apply=False,
    )
    assert result["status"] == "planned"
    assert calls == 1
    assert not scratch.exists()


def test_apply_without_admission_receipt_is_not_a_reachable_execution_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    planner_called = False

    def _unexpected_plan(*_args: object, **_kwargs: object) -> object:
        nonlocal planner_called
        planner_called = True
        raise AssertionError("unreceipted apply must stop before planning")

    monkeypatch.setattr(mod, "build_eye_angle_materialization_plan", _unexpected_plan)
    with pytest.raises(ValueError, match="requires an exact admission receipt"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            fps=100.0,
            apply=True,
        )

    assert planner_called is False
    assert not scratch.exists()


@pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is unavailable")
def test_rsync_staging_preserves_the_planned_physical_revision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        fps=100.0,
    )

    staging = mod.stage_eye_angle_sources(
        plan,
        copy_backend="rsync",
        check_capacity=False,
    )

    assert staging["status"] == "complete"
    assert staging["inventory"]["valid"] is True
    assert staging["inventory"]["mtime_mismatches"] == []
    assert staging["source_revision_audit"]["status"] == "current"
    assert staging["source_authority_mode"] == "digest_bound_staged_subset"
    assert staging["staged_input_integrity_receipt_sha256"] == (
        plan.staged_input_integrity_receipt["record_sha256"]
    )
    assert staging["staged_input_integrity_receipt"] == (
        plan.staged_input_integrity_receipt
    )


def test_staged_receipt_is_private_and_normal_reader_still_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="r",
        use_consolidated=False,
    )
    authority = _nested_subject_shape_authority(plan.staged_input_integrity_receipt)

    staged = eye_geometry_source_mod.resolve_eye_geometry_source(
        staged_root,
        subject_shape_run="shape_1",
        _staged_subject_shape_authority=authority,
        _verify_staged_payload=True,
    )

    assert staged.source_authority_mode == "digest_bound_staged_subset"
    assert staged.subject_shape_coordinate_publication is None
    assert staged.source_authority == authority

    monkeypatch.setattr(
        eye_geometry_source_mod,
        "load_persisted_subject_shape_coordinate_publication",
        _REAL_SUBJECT_SHAPE_PUBLICATION_LOADER,
    )
    with pytest.raises(ValueError, match="not a canonical publication"):
        eye_geometry_source_mod.resolve_eye_geometry_source(
            staged_root,
            subject_shape_run="shape_1",
        )
    with pytest.raises(ValueError, match="private to digest-bound staged"):
        eye_geometry_source_mod.resolve_eye_geometry_source(
            staged_root,
            subject_shape_run="shape_1",
            _verify_staged_payload=False,
        )


def test_staged_context_accepts_exact_alias_labels_and_normalizes_anatomy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    alias_labels = ("bladder", "left_eye", "right_eye")
    _source, plan, _staging = _stage_synthetic_source(
        monkeypatch,
        tmp_path,
        keypoint_labels=alias_labels,
    )
    receipt = plan.staged_input_integrity_receipt
    authority = receipt["canonical_keypoint_authority"]
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="r",
        use_consolidated=False,
    )
    staged_group = staged_root[_KEYPOINT_RUN_PATH]

    assert tuple(staged_group.attrs["keypoint_labels"]) == alias_labels
    assert (
        tuple(staged_group.attrs[KEYPOINT_LABEL_AUTHORITY_ATTR]["axis1"]["labels"])
        == alias_labels
    )
    assert tuple(authority["keypoint_labels"]) == alias_labels
    assert tuple(receipt["keypoint_axis"]["resolved_labels"]) == alias_labels
    assert (
        tuple(
            plan.source_contracts["keypoints"]["canonical_keypoint_authority"][
                "keypoint_labels"
            ]
        )
        == alias_labels
    )

    context = _resolve_staged_context_from_receipt(plan, receipt)

    assert context.keypoint_labels == alias_labels
    assert context.keypoint_indices == {
        "swim_bladder": 0,
        "eye_left": 1,
        "eye_right": 2,
    }


def test_staged_receipt_rejects_stale_digest_and_payload_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="a",
        use_consolidated=False,
    )
    authority = _nested_subject_shape_authority(plan.staged_input_integrity_receipt)
    stale = copy.deepcopy(authority)
    stale["row_count"] = int(stale["row_count"]) + 1
    with pytest.raises(ValueError, match="digest is missing or stale"):
        eye_geometry_source_mod.resolve_eye_geometry_source(
            staged_root,
            subject_shape_run="shape_1",
            _staged_subject_shape_authority=stale,
        )

    ellipse = staged_root[
        "analysis/subject_shape_runs/shape_1/" "components/eye_left/ellipse_params"
    ]
    changed = np.asarray(ellipse[:])
    changed[0, 0] += np.float32(5.0)
    ellipse[:] = changed

    lightweight = eye_geometry_source_mod.resolve_eye_geometry_source(
        staged_root,
        subject_shape_run="shape_1",
        _staged_subject_shape_authority=authority,
        _verify_staged_payload=False,
    )
    assert lightweight.source_authority_mode == "digest_bound_staged_subset"
    with pytest.raises(ValueError, match="differs from its canonical payload"):
        eye_geometry_source_mod.resolve_eye_geometry_source(
            staged_root,
            subject_shape_run="shape_1",
            _staged_subject_shape_authority=authority,
            _verify_staged_payload=True,
        )


def test_staged_receipt_rejects_another_source_revision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source_a, plan_a, _staging = _stage_synthetic_source(
        monkeypatch,
        tmp_path,
        source_name="source-a.zarr",
        scratch_name="scratch-a",
        run_name="eye_a",
    )
    source_b = tmp_path / "source-b.zarr"
    _build_source(source_b)
    root_b = zarr.open_group(str(source_b), mode="a", use_consolidated=False)
    ellipse_b = root_b[
        "analysis/subject_shape_runs/shape_1/" "components/eye_left/ellipse_params"
    ]
    changed_b = np.asarray(ellipse_b[:])
    changed_b[0, 0] += np.float32(9.0)
    ellipse_b[:] = changed_b
    _accept_synthetic_subject_shape_publication(monkeypatch, source_b)
    plan_b = mod.build_eye_angle_materialization_plan(
        source_b,
        scratch_root=tmp_path / "scratch-b",
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_b",
        fps=100.0,
    )
    staged_root_a = zarr.open_group(
        str(plan_a.staged_zarr),
        mode="r",
        use_consolidated=False,
    )

    with pytest.raises(
        ValueError,
        match="source contract attrs differ|canonical payload",
    ):
        eye_geometry_source_mod.resolve_eye_geometry_source(
            staged_root_a,
            subject_shape_run="shape_1",
            _staged_subject_shape_authority=(
                _nested_subject_shape_authority(plan_b.staged_input_integrity_receipt)
            ),
            _verify_staged_payload=True,
        )


def test_combined_receipt_rejects_stale_root_chunk_and_chunk_gap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="r",
        use_consolidated=False,
    )
    authority = _nested_subject_shape_authority(plan.staged_input_integrity_receipt)
    keypoint_authority = _nested_keypoint_authority(plan.staged_input_integrity_receipt)
    context = mod.eye_writer._resolve_eye_angle_inputs(
        staged_root,
        subject_shape_run="shape_1",
        refined_subject_run=None,
        keypoint_run="kp_raw_1",
        _staged_subject_shape_authority=authority,
        _staged_keypoint_authority=keypoint_authority,
        _verify_staged_payload=False,
    )

    stale_root = copy.deepcopy(plan.staged_input_integrity_receipt)
    stale_root["row_count"] = int(stale_root["row_count"]) + 1
    with pytest.raises(ValueError, match="unsupported or stale"):
        mod.eye_writer._validate_staged_eye_angle_input_integrity_receipt(
            context,
            stale_root,
            verify_payload=False,
        )

    stale_chunk = copy.deepcopy(plan.staged_input_integrity_receipt)
    stale_chunk["chunks"][0]["logical_inputs"]["keypoints_roi"]["content_sha256"] = (
        "0" * 64
    )
    stale_chunk = _resign_integrity_record(stale_chunk)
    with pytest.raises(ValueError, match="chunk receipt is unsupported or stale"):
        mod.eye_writer._validate_staged_eye_angle_input_integrity_receipt(
            context,
            stale_chunk,
            verify_payload=False,
        )

    gap = copy.deepcopy(plan.staged_input_integrity_receipt)
    gap_chunk = gap["chunks"][1]
    gap_chunk["start_row"] = 3
    for payload in gap_chunk["logical_inputs"].values():
        payload["shape"][0] = 1
    gap["chunks"][1] = _resign_integrity_record(gap_chunk)
    gap = _resign_integrity_record(gap)
    with pytest.raises(ValueError, match="gap, overlap, or wrong order"):
        mod.eye_writer._validate_staged_eye_angle_input_integrity_receipt(
            context,
            gap,
            verify_payload=False,
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "top_level_source_total_frames",
        "keypoint_temporal_source_total_frames",
    ],
)
def test_resigned_staged_keypoint_authority_rejects_temporal_cross_field_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutation: str,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    receipt = copy.deepcopy(plan.staged_input_integrity_receipt)
    authority = copy.deepcopy(receipt["canonical_keypoint_authority"])

    if mutation == "top_level_source_total_frames":
        authority["source_total_frames"] = int(authority["source_total_frames"]) + 1
    else:
        temporal = authority["ordered_row_alignment"]["keypoint_temporal_authority"]
        temporal["source_total_frames"] = int(temporal["source_total_frames"]) + 1

    authority = _resign_integrity_record(authority)
    receipt["canonical_keypoint_authority"] = authority
    receipt["canonical_keypoint_authority_sha256"] = authority["record_sha256"]
    receipt = _resign_integrity_record(receipt)

    with pytest.raises(ValueError):
        mod.eye_writer._canonical_staged_input_integrity_receipt(receipt)


def test_resigned_staged_keypoint_authority_rejects_swapped_ordered_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    receipt = copy.deepcopy(plan.staged_input_integrity_receipt)
    authority = copy.deepcopy(receipt["canonical_keypoint_authority"])

    swapped_labels = list(_KEYPOINT_LABELS)
    left_index = swapped_labels.index("eye_left")
    right_index = swapped_labels.index("eye_right")
    swapped_labels[left_index], swapped_labels[right_index] = (
        swapped_labels[right_index],
        swapped_labels[left_index],
    )
    authority["keypoint_labels"] = swapped_labels
    authority = _resign_integrity_record(authority)
    receipt["keypoint_axis"] = {
        "resolved_labels": swapped_labels,
        "resolved_head_keypoint_indices": {
            label: swapped_labels.index(label) for label in _KEYPOINT_LABELS
        },
    }
    receipt = _resign_receipt_with_keypoint_authority(
        plan,
        receipt,
        authority,
    )

    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="r",
        use_consolidated=False,
    )
    staged_group = staged_root[_KEYPOINT_RUN_PATH]
    assert tuple(staged_group.attrs["keypoint_labels"]) == _KEYPOINT_LABELS
    assert (
        tuple(staged_group.attrs[KEYPOINT_LABEL_AUTHORITY_ATTR]["axis1"]["labels"])
        == _KEYPOINT_LABELS
    )

    with pytest.raises(ValueError, match="keypoint labels differ"):
        _resolve_staged_context_from_receipt(plan, receipt)


def test_resigned_staged_keypoint_authority_rejects_noncanonical_identity_vocabulary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    receipt = copy.deepcopy(plan.staged_input_integrity_receipt)
    authority = copy.deepcopy(receipt["canonical_keypoint_authority"])
    alignment = authority["ordered_row_alignment"]

    for name in ("subject_shape_row_identity", "keypoint_row_identity"):
        identity = alignment[name]
        identity["domain"] = "legacy_observation_row"
        identity["mode"] = "legacy_row_key"
        identity["components"] = ["legacy_row_key"]
    for name in (
        "subject_shape_temporal_authority",
        "keypoint_temporal_authority",
    ):
        temporal = alignment[name]
        temporal["source_identity_domain"] = "legacy_observation_row"
        temporal["source_identity_mode"] = "legacy_row_key"

    authority = _resign_integrity_record(authority)
    receipt = _resign_receipt_with_keypoint_authority(
        plan,
        receipt,
        authority,
    )

    with pytest.raises(ValueError, match="row-identity evidence is invalid"):
        _resolve_staged_context_from_receipt(plan, receipt)


@pytest.mark.parametrize(
    ("relative_path", "index"),
    [
        ("keypoints_runs/kp_raw_1/keypoints_roi", (0, 0, 0)),
        ("keypoints_runs/kp_raw_1/detection_success", (0,)),
        ("keypoints_runs/kp_raw_1/instance_key", (0,)),
        (
            "keypoints_runs/kp_raw_1/source_acquisition_frame_index",
            (0,),
        ),
    ],
)
def test_combined_receipt_rejects_staged_keypoint_input_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    relative_path: str,
    index: tuple[int, ...],
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="a",
        use_consolidated=False,
    )
    node = staged_root[relative_path]
    changed = np.asarray(node[:])
    if np.issubdtype(changed.dtype, np.bool_):
        changed[index] = not bool(changed[index])
    elif np.issubdtype(changed.dtype, np.integer):
        changed[index] += 10
    else:
        changed[index] += np.asarray(5, dtype=changed.dtype)
    node[:] = changed

    array_name = relative_path.rsplit("/", 1)[-1]
    with pytest.raises(
        ValueError,
        match=(
            "Staged canonical keypoint array "
            f"keypoints_runs/kp_raw_1/{array_name} differs from its authority"
        ),
    ):
        mod._resolve_source_plan(
            plan.staged_zarr,
            subject_shape_run=plan.subject_shape_run,
            keypoint_run=plan.keypoint_run,
            staged_input_integrity_receipt=(plan.staged_input_integrity_receipt),
            source_physical_profile=(
                mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET
            ),
            verify_staged_payload=True,
        )


def test_combined_receipt_rejects_another_keypoint_source_revision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source_a, plan_a, _staging = _stage_synthetic_source(
        monkeypatch,
        tmp_path,
        source_name="source-a.zarr",
        scratch_name="scratch-a",
        run_name="eye_a",
    )
    source_b = tmp_path / "source-b.zarr"
    _build_source(source_b)
    root_b = zarr.open_group(str(source_b), mode="a", use_consolidated=False)
    keypoints_b = root_b["keypoints_runs/kp_raw_1/keypoints_roi"]
    changed_b = np.asarray(keypoints_b[:])
    changed_b[0, 0, 0] += np.float32(9.0)
    keypoints_b[:] = changed_b
    _accept_synthetic_subject_shape_publication(monkeypatch, source_b)
    plan_b = mod.build_eye_angle_materialization_plan(
        source_b,
        scratch_root=tmp_path / "scratch-b",
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_b",
        chunk_rows=2,
        fps=100.0,
    )

    with pytest.raises(
        ValueError,
        match=(
            "Staged canonical keypoint array "
            "keypoints_runs/kp_raw_1/keypoints_roi differs from its authority"
        ),
    ):
        mod._resolve_source_plan(
            plan_a.staged_zarr,
            subject_shape_run=plan_a.subject_shape_run,
            keypoint_run=plan_a.keypoint_run,
            staged_input_integrity_receipt=(plan_b.staged_input_integrity_receipt),
            source_physical_profile=(
                mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET
            ),
            verify_staged_payload=True,
        )


def test_worker_rejects_transient_snapshot_tamper_after_source_restore(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="a",
        use_consolidated=False,
    )
    authority = _nested_subject_shape_authority(plan.staged_input_integrity_receipt)
    keypoint_authority = _nested_keypoint_authority(plan.staged_input_integrity_receipt)
    context = mod.eye_writer._resolve_eye_angle_inputs(
        staged_root,
        subject_shape_run=plan.subject_shape_run,
        refined_subject_run=None,
        keypoint_run=plan.keypoint_run,
        _staged_subject_shape_authority=authority,
        _staged_keypoint_authority=keypoint_authority,
        _verify_staged_payload=False,
    )
    run_group = (
        staged_root["analysis"]
        .require_group("eye_angle_runs")
        .create_group("transient_snapshot_probe")
    )
    mod.eye_writer._prepare_base_output_arrays(
        run_group,
        total_detections=plan.row_count,
        chunk_len=plan.chunk_rows,
    )
    keypoints_node = context.kp_group["keypoints_roi"]
    original = np.asarray(keypoints_node[:])
    real_loader = mod.eye_writer._load_eye_angle_chunk_input_snapshot

    def load_while_source_is_transiently_changed(
        snapshot_context,
        *,
        start_row: int,
        stop_row: int,
    ):
        changed = original.copy()
        changed[start_row, 0, 0] += np.float32(7.0)
        keypoints_node[:] = changed
        try:
            return real_loader(
                snapshot_context,
                start_row=start_row,
                stop_row=stop_row,
            )
        finally:
            keypoints_node[:] = original

    monkeypatch.setattr(
        mod.eye_writer,
        "_load_eye_angle_chunk_input_snapshot",
        load_while_source_is_transiently_changed,
    )

    with pytest.raises(
        ValueError,
        match="worker input differs.*keypoints_roi: payload changed",
    ):
        mod.eye_writer._process_and_write_eye_angle_chunk_groups(
            context,
            run_group,
            start_row=0,
            stop_row=2,
            chunk_index=0,
            fps=100.0,
            execution_backend="serial_driver",
            _staged_input_integrity_chunk=(
                plan.staged_input_integrity_receipt["chunks"][0]
            ),
        )

    assert np.array_equal(np.asarray(keypoints_node[:]), original)


def test_subject_shape_receipt_alone_cannot_enter_writer_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    authority = _nested_subject_shape_authority(plan.staged_input_integrity_receipt)
    writer_argv = [
        str(plan.staged_zarr),
        "--subject-shape-run",
        plan.subject_shape_run,
        "--keypoint-run",
        plan.keypoint_run,
        "--run-name",
        "subject_only",
        "--chunk-size",
        str(plan.chunk_rows),
        "--execution-backend",
        "serial_driver",
        "--scheduler",
        "single-threaded",
        "--num-workers",
        "1",
        "--fps",
        "100.0",
        "--quiet",
    ]

    with pytest.raises(
        ValueError,
        match="input integrity receipt fields are not exact|unsupported",
    ):
        mod.eye_writer.main(
            writer_argv,
            _staged_input_integrity_receipt=authority,
        )

    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="r",
        use_consolidated=False,
    )
    assert staged_root["analysis"].get("eye_angle_runs") is None


def test_combined_receipt_rejects_a_different_runtime_fps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _source, plan, _staging = _stage_synthetic_source(monkeypatch, tmp_path)
    writer_argv = [
        str(plan.staged_zarr),
        "--subject-shape-run",
        plan.subject_shape_run,
        "--keypoint-run",
        plan.keypoint_run,
        "--run-name",
        "fps_mismatch",
        "--chunk-size",
        str(plan.chunk_rows),
        "--execution-backend",
        "serial_driver",
        "--scheduler",
        "single-threaded",
        "--num-workers",
        "1",
        "--fps",
        "99.0",
        "--quiet",
    ]

    with pytest.raises(
        ValueError,
        match="FPS differs from its sealed materialization plan",
    ):
        mod.eye_writer.main(
            writer_argv,
            _staged_input_integrity_receipt=(plan.staged_input_integrity_receipt),
        )

    staged_root = zarr.open_group(
        str(plan.staged_zarr),
        mode="r",
        use_consolidated=False,
    )
    assert staged_root["analysis"].get("eye_angle_runs") is None


def test_materializer_stages_computes_shards_and_publishes_with_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    # Start with a real but stale consolidated generation. The selector-visible
    # publisher must replace it only after its final eligibility write.
    zarr.consolidate_metadata(str(source))
    registry_events: list[dict[str, object]] = []

    def capture_registry(root, zarr_path, **kwargs):  # type: ignore[no-untyped-def]
        run = kwargs["run_group"]
        parent = root["analysis/eye_angle_runs"]
        assert run.attrs["palette_run_completion_status"] == "complete"
        assert run.attrs["stage_selector_eligible"] is True
        assert parent.attrs["latest"] == "eye_1"
        registry_events.append({"zarr_path": zarr_path, **kwargs})
        return True

    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        capture_registry,
    )

    result = _apply_receipt_bound_eye_angles(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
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
        copy_backend="python",
        apply=True,
        keep_scratch=True,
        check_capacity=False,
        stage_command="unit-test-eye-materializer",
    )

    assert result["status"] == "complete"
    assert result["publish"]["pre_pointer_validation"]["valid"] is True
    assert result["publish"]["final_validation"]["valid"] is True
    assert (
        result["local_materialization"]["regular_validation"]["exact_compact_v7_valid"]
        is True
    )
    assert (
        result["local_materialization"]["sharded_validation"]["exact_compact_v7_valid"]
        is True
    )
    for validation_name in (
        "local_validation",
        "temporary_validation",
        "pre_pointer_validation",
        "final_validation",
    ):
        assert result["publish"][validation_name]["exact_compact_v7_valid"] is True
    assert result["publish"]["source_revision_audit"]["status"] == "current"
    assert result["publish"]["registry_updated"] is True
    assert result["publish"]["archive_direct_consolidated_array_count"] == 41
    assert result["publish"]["metadata_visibility_policy"] == {
        "authoritative_root_consolidation": "after_final_selector_activation",
        "direct_consolidated_group_attrs_required": True,
        "direct_consolidated_array_declarations_required": 41,
        "consolidated_parent_selectors_must_select_published_run": True,
    }
    assert result["runtime_telemetry"]["materializer"] == "eye_angle_candidate"
    assert any(
        phase["name"] == "scientific_compute"
        for phase in result["runtime_telemetry"]["phases"]
    )
    assert len(registry_events) == 1
    assert registry_events[0]["run_name"] == "eye_1"
    assert registry_events[0]["source"] == "eye_angle_atomic_materializer"

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    run = parent["eye_1"]
    from fisheye.analysis.eye_angle_io import load_eye_angle_run_tables

    strict_tables = load_eye_angle_run_tables(root, run_name="eye_1")
    assert strict_tables.schema_version == 7
    consolidated_root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    consolidated_tables = load_eye_angle_run_tables(consolidated_root)
    assert consolidated_tables.run_name == "eye_1"
    assert consolidated_tables.schema_version == 7
    consolidated_parent = consolidated_root["analysis/eye_angle_runs"]
    assert consolidated_parent.attrs["latest"] == "eye_1"
    assert consolidated_parent.attrs["latest_complete"] == "eye_1"
    assert consolidated_parent["eye_1"].attrs["stage_selector_eligible"] is True
    assert parent.attrs["latest"] == "eye_1"
    assert parent.attrs["latest_complete"] == "eye_1"
    assert run.attrs["stage_selector_eligible"] is True
    assert run.attrs["atomic_publication_owner_uuid"]
    assert "atomic_publication_tombstone" not in run.attrs
    assert run.attrs["schema_version"] == 7
    assert run.attrs["eye_angle_output_schema"]["schema_version"] == 9
    assert run.attrs["eye_angle_algorithm_contract"]["schema_version"] == 1
    assert run.attrs["keypoint_source_mode"] == (
        mod.eye_writer.EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
    )
    assert run.attrs["source_keypoints_run"] == "kp_raw_1"
    assert tuple(run["frame_angles"].chunks) == (2, 4)
    assert tuple(run["roi_angles"].chunks) == (2, 4)
    assert tuple(run["frame_angles"].shards) == (4, 4)
    assert tuple(run["roi_angles"].shards) == (4, 4)
    assert np.array_equal(
        np.asarray(run["support/instance_key"][:]),
        np.arange(1, 5, dtype=np.uint64),
    )
    assert np.array_equal(
        np.asarray(run["support/source_acquisition_frame_index"][:]),
        np.arange(4, dtype=np.int64),
    )
    assert np.array_equal(
        np.asarray(run["support/frame_indices"][:]),
        np.asarray(run["support/source_acquisition_frame_index"][:]),
    )
    assert run["support/instance_key"].attrs["identity_mode"] == "instance_key"
    assert run["support/frame_indices"].attrs["compatibility_alias_of"] == (
        "support/source_acquisition_frame_index"
    )
    assert "heading_deg" in run["support/body_frame"]

    local = run.attrs["node_local_materialization"]
    assert local["authoritative_source_zarr"] == str(source.resolve())
    assert local["source_staging"]["node_local_staged_zarr"] == str(
        (scratch / "eye-inputs-and-output.zarr").resolve()
    )
    assert local["source_staging"]["source_revision_audit"]["status"] == "current"
    assert local["source_staging"]["source_authority_mode"] == (
        "digest_bound_staged_subset"
    )
    receipt_sha256 = local["staged_input_integrity_receipt_sha256"]
    assert receipt_sha256 == (
        local["source_staging"]["staged_input_integrity_receipt_sha256"]
    )
    assert local["staged_input_integrity_receipt"] == (
        local["source_staging"]["staged_input_integrity_receipt"]
    )
    assert run.attrs["staged_input_integrity_receipt_sha256"] == receipt_sha256
    worker_attestation = run.attrs["staged_input_worker_attestation"]
    assert (
        mod.eye_writer._canonical_worker_input_attestation(
            worker_attestation,
            receipt=local["staged_input_integrity_receipt"],
        )
        == worker_attestation
    )
    assert local["staged_input_worker_attestation"] == worker_attestation
    assert local["input_payload_validation"] == {
        "mode": "complete_worker_chunk_attestation_v1",
        "precompute_full_decoded_scan": False,
        "closing_source_full_decoded_scan": False,
        "complete_worker_chunk_set": True,
    }
    assert local["source_staging"]["staged_payload_verification"] == {
        "mode": "deferred_complete_worker_chunk_attestation_v1",
        "receipt_sha256": receipt_sha256,
        "precompute_full_decoded_scan": False,
        "publication_requires_complete_worker_chunk_set": True,
    }
    assert (
        local["source_staging"]["source_revision_audit"]["payload_verification_mode"]
        == "sealed_receipt_metadata_authority_inventory_v1"
    )
    assert (
        local["source_staging"]["source_revision_audit"][
            "full_selected_scientific_input_content_hash"
        ]
        is False
    )
    assert (
        result["publish"]["source_revision_audit"][
            "full_selected_scientific_input_content_hash"
        ]
        is False
    )
    assert local["compute"]["writer"] == "fisheye.analysis.eye_angle_analysis"
    assert local["compute"]["angle_chunk_rows"] == 2
    assert local["compute"]["angle_chunk_columns"] == 4
    assert local["compute"]["angle_column_order_profile"] == ("semantic_bundles_v1")
    assert local["compute"]["stage_command"] == "unit-test-eye-materializer"
    assert local["algorithm_contract"]["sha256"]
    assert local["output_contract"]["sha256"]
    assert local["sharding"]["exact_decoded_validation"] is True
    layouts = {item["path"]: item for item in local["sharding"]["angle_array_layouts"]}
    assert tuple(layouts["frame_angles"]["inner_chunks"]) == (2, 4)
    assert tuple(layouts["frame_angles"]["outer_shards"]) == (4, 4)

    provenance = run.attrs["provenance"]
    assert provenance["materialization"]["authoritative_source_zarr"] == str(
        source.resolve()
    )
    assert provenance["materialization"]["selected_arrays"]
    assert all(
        not path.startswith("refined_keypoints_runs/") and not path.endswith("/heading")
        for path in provenance["materialization"]["selected_arrays"]
    )
    assert (
        provenance["execution"]["staged_input_integrity_receipt_sha256"]
        == receipt_sha256
    )
    assert (
        provenance["materialization"]["staged_input_integrity_receipt_sha256"]
        == receipt_sha256
    )
    assert provenance["execution"]["staged_input_worker_attestation"] == (
        worker_attestation
    )
    assert provenance["materialization"]["staged_input_worker_attestation"] == (
        worker_attestation
    )
    assert run.attrs["source_eye_geometry_authority_mode"] == (
        "digest_bound_staged_subset"
    )
    assert (
        run.attrs["eye_angle_source_contracts"]["eye_geometry"]["source_authority"][
            "record_sha256"
        ]
        == local["staged_input_integrity_receipt"]["subject_shape_authority_sha256"]
    )
    publication = run.attrs["cluster_output_staging"]
    assert publication["publisher_contract"] == {
        "schema_id": "palette.atomic_run_group_publisher",
        "schema_version": 1,
    }
    assert publication["promotion_policy"] == (
        "complete_ineligible_then_pointers_then_eligibility_final"
    )
    assert publication["physical_copy"]["verification"] == ("sha256_all_physical_files")
    workflow_verification = verify_persisted_stage_output(
        source,
        "eye_angles",
        requested_run="eye_1",
        dependency_runs={"subject_shape": "shape_1"},
    )
    assert workflow_verification.available is True
    wrong_shape_verification = verify_persisted_stage_output(
        source,
        "eye_angles",
        requested_run="eye_1",
        dependency_runs={"subject_shape": "another_shape"},
    )
    assert wrong_shape_verification.available is False
    assert "planned subject-shape authority" in (wrong_shape_verification.reason or "")


def test_selector_visible_consolidation_failure_tombstones_both_metadata_views(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    zarr.consolidate_metadata(str(source))
    real_consolidate = mod.consolidate_metadata_capture_expected_warnings
    failed_authoritative_consolidation = False
    registry_events: list[object] = []

    def fail_after_first_authoritative_consolidation(
        archive, *args, **kwargs  # type: ignore[no-untyped-def]
    ):
        nonlocal failed_authoritative_consolidation
        result = real_consolidate(archive, *args, **kwargs)
        if (
            Path(archive).resolve() == source.resolve()
            and not failed_authoritative_consolidation
        ):
            failed_authoritative_consolidation = True
            raise RuntimeError("injected selector-visible consolidation failure")
        return result

    monkeypatch.setattr(
        mod,
        "consolidate_metadata_capture_expected_warnings",
        fail_after_first_authoritative_consolidation,
    )
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *args, **kwargs: registry_events.append((args, kwargs)),
    )

    with pytest.raises(
        RuntimeError,
        match="selector-visible consolidation failure",
    ):
        _apply_receipt_bound_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_visibility_failure",
            chunk_rows=2,
            angle_chunk_rows=2,
            angle_chunk_columns=4,
            output_shard_rows=3,
            angle_shard_columns=4,
            execution_backend="serial_driver",
            scheduler="single-threaded",
            num_workers=1,
            shard_workers=1,
            fps=100.0,
            smoothing_window=3,
            copy_backend="python",
            apply=True,
            keep_scratch=True,
            check_capacity=False,
            stage_command="unit-test-eye-visibility-failure",
        )

    assert failed_authoritative_consolidation is True
    assert registry_events == []
    for consolidated in (False, True):
        root = zarr.open_group(str(source), mode="r", use_consolidated=consolidated)
        parent = root["analysis/eye_angle_runs"]
        assert parent.attrs["latest"] == "eye_visibility_failure"
        assert parent.attrs["latest_complete"] == "eye_visibility_failure"
        failed = parent["eye_visibility_failure"]
        assert failed.attrs["palette_run_completion_status"] == "failed"
        assert failed.attrs["stage_selector_eligible"] is False
        assert "palette_run_completed_at_utc" not in failed.attrs
        assert failed.attrs["atomic_publication_tombstone"]["schema_id"] == (
            "palette.atomic_publication_tombstone"
        )

    from fisheye.analysis.eye_angle_io import EyeAngleIOError, load_eye_angle_run_tables

    consolidated_root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    with pytest.raises(
        EyeAngleIOError,
        match="No stable complete selector-eligible eye-angle run",
    ):
        load_eye_angle_run_tables(consolidated_root)


def _seed_eye_angle_selectors(source: Path) -> None:
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    parent = root["analysis"].require_group("eye_angle_runs")
    parent.attrs["latest"] = "established_eye"
    parent.attrs["latest_complete"] = "established_eye"


def _materialize_storage_candidate(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
    scratch: Path,
    *,
    run_name: str = "eye_candidate",
) -> dict[str, object]:
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    return _apply_receipt_bound_eye_angles(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name=run_name,
        storage_profile=EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
        chunk_rows=2,
        execution_backend="serial_driver",
        scheduler="single-threaded",
        num_workers=1,
        shard_workers=1,
        fps=100.0,
        copy_backend="python",
        apply=True,
        keep_scratch=True,
        check_capacity=False,
        stage_command="unit-test-eye-candidate",
    )


def test_storage_candidate_is_atomic_ineligible_pointer_preserving_and_consolidated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_eye_angle_selectors(source)
    # Deliberately create a generation that cannot yet contain the candidate.
    # Publication must refresh it only after all publisher metadata is final.
    zarr.consolidate_metadata(str(source))

    result = _materialize_storage_candidate(monkeypatch, source, scratch)

    assert result["status"] == "complete"
    publication = result["publish"]
    assert publication["registry_updated"] is False
    assert publication["archive_direct_consolidated_array_count"] == 41
    assert publication["node_local_sharded_run"] is None
    assert publication["node_local_publication_run"].endswith(
        "eye-inputs-and-output.zarr/analysis/eye_angle_runs/eye_candidate"
    )
    assert publication["promotion_policy"] == (
        "immutable_named_candidate_no_pointer_or_registry_activation"
    )
    assert publication["metadata_visibility_policy"] == {
        "authoritative_root_consolidation": "after_final_publisher_metadata_write",
        "direct_consolidated_group_attrs_required": True,
        "direct_consolidated_array_declarations_required": 41,
        "consolidated_parent_selectors_must_match_publication_snapshot": True,
    }
    assert (
        result["local_materialization"]["local_direct_consolidated_array_count"] == 41
    )
    assert (
        result["local_materialization"]["final_physical_validation"][
            "candidate_storage_valid"
        ]
        is True
    )
    assert "sharded_validation" not in result["local_materialization"]
    assert "sharding" not in result["local_materialization"]
    assert not (scratch / "eye-angle-sharded-run").exists()

    direct = zarr.open_group(str(source), mode="r", use_consolidated=False)
    consolidated = zarr.open_group(str(source), mode="r", use_consolidated=True)
    for root in (direct, consolidated):
        parent = root["analysis/eye_angle_runs"]
        assert parent.attrs["latest"] == "established_eye"
        assert parent.attrs["latest_complete"] == "established_eye"
        candidate = parent["eye_candidate"]
        assert candidate.attrs["palette_run_completion_status"] == "complete"
        assert candidate.attrs["stage_selector_eligible"] is False
        assert (
            candidate.attrs["eye_angle_storage_candidate"]["activation_allowed"]
            is False
        )
        assert candidate.attrs["cluster_output_staging"]["promotion_policy"] == (
            "immutable_named_candidate_no_pointer_or_registry_activation"
        )
    assert (
        direct["analysis/eye_angle_runs/eye_candidate"].attrs["cluster_output_staging"]
        == consolidated["analysis/eye_angle_runs/eye_candidate"].attrs[
            "cluster_output_staging"
        ]
    )

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        mod.materialize_eye_angles(
            source,
            scratch_root=tmp_path / "other-scratch",
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_candidate",
            storage_profile=EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
            execution_backend="serial_driver",
            fps=100.0,
            apply=False,
        )


def test_storage_candidate_recovers_same_name_after_pre_rename_copy_interruption(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_eye_angle_selectors(source)
    real_copy = atomic_mod._copy_tree
    copy_attempts = 0

    def interrupt_first_copy(source_path, target_path, *, backend):  # type: ignore[no-untyped-def]
        nonlocal copy_attempts
        copy_attempts += 1
        if copy_attempts == 1:
            raise RuntimeError("injected pre-rename copy interruption")
        return real_copy(source_path, target_path, backend=backend)

    monkeypatch.setattr(atomic_mod, "_copy_tree", interrupt_first_copy)
    with pytest.raises(RuntimeError, match="pre-rename copy interruption"):
        _materialize_storage_candidate(monkeypatch, source, scratch)

    direct = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = direct["analysis/eye_angle_runs"]
    assert parent.attrs["latest"] == "established_eye"
    assert parent.attrs["latest_complete"] == "established_eye"
    assert parent.get("eye_candidate") is None
    assert not tuple(
        (source / "analysis" / "eye_angle_runs").glob(".eye_candidate.publish_tmp.*")
    )

    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_candidate",
        storage_profile=EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
        chunk_rows=2,
        execution_backend="serial_driver",
        scheduler="single-threaded",
        num_workers=1,
        shard_workers=1,
        fps=100.0,
    )
    local = zarr.open_group(str(plan.local_run_path), mode="r", use_consolidated=False)
    recovered = mod.publish_eye_angle_run(
        plan,
        materialization_payload=dict(local.attrs["node_local_materialization"]),
        copy_backend="python",
    )
    assert recovered["archive_direct_consolidated_array_count"] == 41
    direct = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert (
        direct["analysis/eye_angle_runs/eye_candidate"].attrs[
            "palette_run_completion_status"
        ]
        == "complete"
    )

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        mod.publish_eye_angle_run(
            plan,
            materialization_payload=dict(local.attrs["node_local_materialization"]),
            copy_backend="python",
        )


def test_storage_candidate_post_consolidation_failure_repairs_both_metadata_views(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_eye_angle_selectors(source)
    zarr.consolidate_metadata(str(source))
    real_equivalence = mod._require_candidate_direct_consolidated_equivalence
    equivalence_labels: list[str] = []

    def fail_after_authoritative_consolidation(
        direct_run,  # type: ignore[no-untyped-def]
        consolidated_run,  # type: ignore[no-untyped-def]
        *,
        dimensions,  # type: ignore[no-untyped-def]
        label: str,
    ) -> int:
        result = real_equivalence(
            direct_run,
            consolidated_run,
            dimensions=dimensions,
            label=label,
        )
        equivalence_labels.append(label)
        if label == "Authoritative":
            raise RuntimeError(
                "injected post-consolidation authoritative equivalence failure"
            )
        return result

    monkeypatch.setattr(
        mod,
        "_require_candidate_direct_consolidated_equivalence",
        fail_after_authoritative_consolidation,
    )
    with pytest.raises(
        RuntimeError,
        match="post-consolidation authoritative equivalence failure",
    ):
        _materialize_storage_candidate(monkeypatch, source, scratch)
    assert equivalence_labels == ["Node-local", "Authoritative"]

    direct = zarr.open_group(str(source), mode="r", use_consolidated=False)
    consolidated = zarr.open_group(str(source), mode="r", use_consolidated=True)
    direct_parent = direct["analysis/eye_angle_runs"]
    consolidated_parent = consolidated["analysis/eye_angle_runs"]
    for parent in (direct_parent, consolidated_parent):
        assert parent.attrs["latest"] == "established_eye"
        assert parent.attrs["latest_complete"] == "established_eye"
        failed = parent["eye_candidate"]
        assert failed.attrs["palette_run_completion_status"] == "failed"
        assert failed.attrs["stage_selector_eligible"] is False
        assert "palette_run_completed_at_utc" not in failed.attrs
        tombstone = failed.attrs["atomic_publication_tombstone"]
        assert tombstone["schema_id"] == "palette.atomic_publication_tombstone"
        assert tombstone["schema_version"] == 1
        assert set(tombstone) == {
            "schema_id",
            "schema_version",
            "failed_at_utc",
            "publication_owner_attr",
            "publication_owner_uuid",
            "run_name",
            "run_path",
            "public_path_retained",
            "selector_eligible",
            "retry_policy",
            "failure_type",
            "failure",
        }
        assert (
            failed.attrs[tombstone["publication_owner_attr"]]
            == tombstone["publication_owner_uuid"]
        )
        assert failed.attrs["palette_run_error"] == tombstone["failure"]
        assert tombstone["public_path_retained"] is True
        assert tombstone["selector_eligible"] is False
        assert tombstone["retry_policy"] == "new_immutable_run_name_required"
        assert (
            "post-consolidation authoritative equivalence failure"
            in tombstone["failure"]
        )
    assert dict(direct_parent["eye_candidate"].attrs) == dict(
        consolidated_parent["eye_candidate"].attrs
    )


@pytest.mark.parametrize(
    ("tamper_kind", "expected_error"),
    [
        pytest.param(
            "instance_key",
            "support/instance_key differs from sealed canonical source",
            id="instance-key-values",
        ),
        pytest.param(
            "coordinated_acquisition_frames",
            (
                "support/source_acquisition_frame_index differs from sealed "
                "canonical source"
            ),
            id="coordinated-acquisition-frame-values",
        ),
        pytest.param(
            "angle_index_metadata",
            "channel_index_content_mismatch:angle_channel_index/representation",
            id="exact-angle-index-metadata",
        ),
        pytest.param(
            "column_order_envelope",
            "column_order_contract_mismatch:angle_column_order_contract",
            id="exact-column-order-envelope",
        ),
        pytest.param(
            "output_schema_nested",
            "eye_angle_output_schema must exactly equal its executable contract",
            id="exact-output-schema-nested",
        ),
        pytest.param(
            "algorithm_contract_nested",
            (
                "eye_angle_algorithm_contract must exactly equal the reconstructed "
                "executable contract"
            ),
            id="exact-algorithm-contract-nested",
        ),
        pytest.param(
            "heading_alias",
            "heading_alias_mismatch:roi_angles/heading_deg",
            id="heading-alias-values",
        ),
        pytest.param(
            "frame_alias",
            "frame_alias_mismatch:support/frame_indices",
            id="frame-alias-values",
        ),
    ],
)
def test_publication_rejects_output_identity_that_differs_from_sealed_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tamper_kind: str,
    expected_error: str,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    real_publish = mod.publish_eye_angle_run
    tampered = False

    def tamper_then_publish(plan, *, materialization_payload, copy_backend):
        nonlocal tampered
        sharded = zarr.open_group(
            str(plan.sharded_run),
            mode="a",
            use_consolidated=False,
        )
        if tamper_kind == "instance_key":
            instance_key = np.asarray(sharded["support/instance_key"][:])
            instance_key[0] += np.uint64(100)
            sharded["support/instance_key"][:] = instance_key
        elif tamper_kind == "coordinated_acquisition_frames":
            acquisition = np.asarray(
                sharded["support/source_acquisition_frame_index"][:],
                dtype=np.int64,
            )
            acquisition[0] += np.int64(100)
            sharded["support/source_acquisition_frame_index"][:] = acquisition
            sharded["support/frame_indices"][:] = acquisition
            assert np.array_equal(
                np.asarray(
                    sharded["support/source_acquisition_frame_index"][:],
                    dtype=np.int64,
                ),
                np.asarray(
                    sharded["support/frame_indices"][:],
                    dtype=np.int64,
                ),
            )
        elif tamper_kind == "angle_index_metadata":
            representation = np.asarray(
                sharded["angle_channel_index/representation"][:],
                dtype=np.uint8,
            )
            representation[0, :] = 0
            sharded["angle_channel_index/representation"][:] = representation
        elif tamper_kind == "column_order_envelope":
            column_order = dict(sharded.attrs["angle_column_order_contract"])
            column_order["unexpected"] = True
            sharded.attrs["angle_column_order_contract"] = column_order
        elif tamper_kind == "output_schema_nested":
            output_schema = dict(sharded.attrs["eye_angle_output_schema"])
            output_schema["row_axes"] = {
                **output_schema["row_axes"],
                "roi": "tampered_rows",
            }
            sharded.attrs["eye_angle_output_schema"] = output_schema
        elif tamper_kind == "algorithm_contract_nested":
            algorithm = dict(sharded.attrs["eye_angle_algorithm_contract"])
            algorithm["delta"] = {
                **algorithm["delta"],
                "time_normalized": True,
            }
            sharded.attrs["eye_angle_algorithm_contract"] = algorithm
        elif tamper_kind == "heading_alias":
            roi_angles = np.asarray(sharded["roi_angles"][:])
            names = mod._decode_text_index(sharded["angle_channel_index/name"])
            roi_angles[0, names.index("heading_deg")] += np.float32(1.0)
            sharded["roi_angles"][:] = roi_angles
        else:
            frame_alias = np.asarray(sharded["support/frame_indices"][:])
            frame_alias[0] += np.int64(1)
            sharded["support/frame_indices"][:] = frame_alias
        tampered = True
        return real_publish(
            plan,
            materialization_payload=materialization_payload,
            copy_backend=copy_backend,
        )

    monkeypatch.setattr(mod, "publish_eye_angle_run", tamper_then_publish)

    with pytest.raises(
        RuntimeError,
        match=rf"^Local run validation failed: .*{expected_error}",
    ):
        _apply_receipt_bound_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            output_shard_rows=3,
            execution_backend="serial_driver",
            scheduler="single-threaded",
            num_workers=1,
            shard_workers=1,
            fps=100.0,
            copy_backend="python",
            apply=True,
            check_capacity=False,
        )

    assert tampered is True
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "eye_angle_runs" not in root["analysis"]


def test_post_read_staged_payload_mutation_does_not_invalidate_worker_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    real_process = mod.eye_writer._process_and_write_eye_angle_chunk_groups
    tampered = False

    def process_then_tamper(context, run_group, **kwargs):
        nonlocal tampered
        result = real_process(context, run_group, **kwargs)
        if not tampered:
            ellipse = context.eye_geometry.group["components/eye_left/ellipse_params"]
            changed = np.asarray(ellipse[:])
            changed[0, 0] += np.float32(3.0)
            ellipse[:] = changed
            tampered = True
        return result

    monkeypatch.setattr(
        mod.eye_writer,
        "_process_and_write_eye_angle_chunk_groups",
        process_then_tamper,
    )

    result = _apply_receipt_bound_eye_angles(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        output_shard_rows=3,
        execution_backend="serial_driver",
        scheduler="single-threaded",
        num_workers=1,
        shard_workers=1,
        fps=100.0,
        copy_backend="python",
        apply=True,
        check_capacity=False,
    )

    assert tampered is True
    assert result["status"] == "complete"
    assert not scratch.exists()
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    published = root["analysis/eye_angle_runs/eye_1"]
    assert published.attrs["palette_run_completion_status"] == "complete"
    assert (
        published.attrs["staged_input_worker_attestation"]["complete_worker_chunk_set"]
        is True
    )


def test_publication_rolls_back_when_source_revision_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    real_audit = mod.audit_eye_angle_source_revision
    call_count = 0

    def changing_audit(plan):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return real_audit(plan)
        return {
            "schema_id": mod.SOURCE_REVISION_AUDIT_SCHEMA_ID,
            "status": "changed",
            "errors": ["injected source revision change"],
        }

    monkeypatch.setattr(mod, "audit_eye_angle_source_revision", changing_audit)

    with pytest.raises(RuntimeError, match="inputs changed during materialization"):
        _apply_receipt_bound_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            output_shard_rows=3,
            execution_backend="serial_driver",
            scheduler="single-threaded",
            num_workers=1,
            shard_workers=1,
            fps=100.0,
            copy_backend="python",
            apply=True,
            check_capacity=False,
        )

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    failed = parent["eye_1"]
    assert failed.attrs["palette_run_completion_status"] == "failed"
    assert failed.attrs["stage_selector_eligible"] is False
    assert "palette_run_completed_at_utc" not in failed.attrs
    tombstone = failed.attrs["atomic_publication_tombstone"]
    assert tombstone["schema_id"] == "palette.atomic_publication_tombstone"
    assert tombstone["public_path_retained"] is True
    assert tombstone["selector_eligible"] is False
    assert tombstone["retry_policy"] == "new_immutable_run_name_required"
    assert "injected source revision change" in tombstone["failure"]
    assert parent.attrs.get("latest") != "eye_1"
    assert parent.attrs.get("latest_complete") != "eye_1"


def _materialize_established_eye_source(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
    scratch: Path,
) -> dict[str, object]:
    _accept_synthetic_subject_shape_publication(monkeypatch, source)
    return _apply_receipt_bound_eye_angles(
        source,
        scratch_root=scratch,
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_source",
        chunk_rows=2,
        output_shard_rows=3,
        execution_backend="serial_driver",
        scheduler="single-threaded",
        num_workers=1,
        shard_workers=1,
        fps=100.0,
        copy_backend="python",
        apply=True,
        keep_scratch=True,
        check_capacity=False,
        stage_command="unit-test-eye-source",
    )


def test_candidate_execution_binding_acceptance_and_post_return_tombstone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    _build_source(source)
    _materialize_established_eye_source(
        monkeypatch,
        source,
        tmp_path / "source-scratch",
    )
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    source_hashes = mod.compute_eye_angle_logical_hashes(
        root["analysis/eye_angle_runs/eye_source"]
    )
    binding = {
        "schema_id": "palette.analysis_candidate_execution_binding",
        "schema_version": 1,
        "execution_id": "eye-unit",
        "request_payload_digest": "a" * 64,
        "candidate_run_path": "analysis/eye_angle_runs/eye_candidate",
    }
    accepted: list[str] = []

    def accept(_root, _parent, candidate):  # type: ignore[no-untyped-def]
        assert candidate.attrs[mod.EXECUTION_BINDING_ATTR] == binding
        accepted.append("called")
        return {"accepted": True, "execution_binding": binding}

    result = _apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "candidate-scratch",
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_candidate",
        storage_profile=EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
        chunk_rows=2,
        execution_backend="serial_driver",
        scheduler="single-threaded",
        num_workers=1,
        shard_workers=1,
        native_threads=1,
        fps=100.0,
        copy_backend="python",
        apply=True,
        keep_scratch=True,
        check_capacity=False,
        execution_binding=binding,
        expected_source_logical_hashes=source_hashes,
        publication_acceptance_validator=accept,
    )

    assert accepted == ["called"]
    assert result["caller_acceptance"] == {
        "accepted": True,
        "execution_binding": binding,
    }
    assert (
        result["source_logical_manifest_sha256"]
        == result["published_logical_manifest_sha256"]
    )
    assert [phase["name"] for phase in result["runtime_telemetry"]["phases"]] == list(
        mod.EYE_ANGLE_EXECUTION_PHASE_ORDER
    )
    direct = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = direct["analysis/eye_angle_runs"]
    assert parent.attrs["latest"] == "eye_source"
    assert parent.attrs["latest_complete"] == "eye_source"
    assert parent["eye_candidate"].attrs["stage_selector_eligible"] is False

    tombstone = mod.tombstone_eye_angle_execution_candidate(
        source,
        run_name="eye_candidate",
        expected_execution_binding=binding,
        failure_phase="runner_receipt_assembly",
        error_type="RuntimeError",
        error_message="injected post-return failure",
    )
    assert tombstone["tombstoned"] is True
    for consolidated in (False, True):
        view = zarr.open_group(
            str(source),
            mode="r",
            use_consolidated=consolidated,
        )
        failed = view["analysis/eye_angle_runs/eye_candidate"]
        assert failed.attrs["palette_run_completion_status"] == "failed"
        assert failed.attrs["stage_selector_eligible"] is False
        assert (
            failed.attrs[mod.EXECUTION_FAILURE_TOMBSTONE_ATTR]["failure_phase"]
            == "runner_receipt_assembly"
        )


def test_candidate_atomic_acceptance_failure_is_failed_and_ineligible(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    _build_source(source)
    _materialize_established_eye_source(
        monkeypatch,
        source,
        tmp_path / "source-scratch",
    )
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    source_hashes = mod.compute_eye_angle_logical_hashes(
        root["analysis/eye_angle_runs/eye_source"]
    )
    binding = {
        "schema_id": "palette.analysis_candidate_execution_binding",
        "schema_version": 1,
        "execution_id": "eye-fail",
        "request_payload_digest": "b" * 64,
        "candidate_run_path": "analysis/eye_angle_runs/eye_candidate",
    }

    def reject(*_args):  # type: ignore[no-untyped-def]
        raise RuntimeError("injected atomic acceptance rejection")

    with pytest.raises(RuntimeError, match="atomic acceptance rejection") as error:
        _apply_receipt_bound_eye_angles(
            source,
            scratch_root=tmp_path / "candidate-scratch",
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_candidate",
            storage_profile=EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
            chunk_rows=2,
            execution_backend="serial_driver",
            scheduler="single-threaded",
            num_workers=1,
            shard_workers=1,
            native_threads=1,
            fps=100.0,
            copy_backend="python",
            apply=True,
            keep_scratch=True,
            check_capacity=False,
            execution_binding=binding,
            expected_source_logical_hashes=source_hashes,
            publication_acceptance_validator=reject,
        )
    assert isinstance(
        getattr(error.value, "palette_runtime_telemetry", None),
        dict,
    )
    direct = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = direct["analysis/eye_angle_runs"]
    failed = parent["eye_candidate"]
    assert failed.attrs["palette_run_completion_status"] == "failed"
    assert failed.attrs["stage_selector_eligible"] is False
    assert parent.attrs["latest"] == "eye_source"
    assert parent.attrs["latest_complete"] == "eye_source"


# ---------------------------------------------------------------------------
# Planner/apply code identity: the git bound and an unknown identity's reason
# ---------------------------------------------------------------------------


def test_admission_plan_and_apply_read_git_with_the_long_bound(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plan, the apply-time identity check and both completion run_provenance
    records ask git with the 60 s bound; the plan payload is unchanged."""

    from fisheye.shared import run_provenance

    source = tmp_path / "source.zarr"
    _build_canonical_admission_source(monkeypatch, source)
    bounds: dict[str, list[object]] = {"materializer": [], "run_provenance": []}

    def recorder(name: str):
        def identity(**kwargs: object) -> dict[str, object]:
            bounds[name].append(kwargs.get("git_timeout_seconds"))
            return {"git_sha": "a" * 40, "git_short_sha": "a" * 8, "git_dirty": False}

        return identity

    monkeypatch.setattr(mod, "git_identity", recorder("materializer"))
    monkeypatch.setattr(run_provenance, "git_identity", recorder("run_provenance"))
    assert mod.PRODUCING_CODE_GIT_TIMEOUT_SECONDS == 60.0
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch",
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    assert bounds["materializer"] == [60.0]
    assert (plan.planner_git_sha, plan.planner_git_dirty) == ("a" * 40, False)
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    result = mod.apply_eye_angle_materialization_plan(
        receipt, copy_backend="python", check_capacity=False
    )
    assert result["status"] == "complete"
    assert bounds["materializer"] == [60.0, 60.0]
    # The writer's and the materializer's completion provenance.
    assert bounds["run_provenance"] and set(bounds["run_provenance"]) == {60.0}


@pytest.mark.parametrize("failing_call", ["rev-parse", "status"])
def test_admission_apply_refuses_an_unknown_git_identity_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failing_call: str,
) -> None:
    """Real ``git_identity`` with git simulated: git that cannot report the
    commit or dirty state is refused as such, not as a different commit."""

    import subprocess

    from fisheye.shared import run_provenance

    source, scratch, _plan, receipt, _receipt_path = _admission_fixture(
        monkeypatch,
        tmp_path,
    )
    timeouts: list[object] = []

    def fake_run(command: list[str], **kwargs: object) -> object:
        timeouts.append(kwargs.get("timeout"))
        if command[1] == failing_call:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        stdout = "" if command[1] == "status" else "a" * 40
        if "--short" in command:
            stdout = "a" * 9
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(mod, "git_identity", run_provenance.git_identity)
    monkeypatch.setattr(
        run_provenance.system_metadata, "image_identity_for", lambda _cwd: None
    )
    monkeypatch.setattr(run_provenance.subprocess, "run", fake_run)
    if failing_call == "status":
        reason = (
            r"commit 'a{40}', dirty None; git_dirty_unavailable_reason: "
            r"Command .*status.* timed out after 60\.0 seconds"
        )
    else:
        reason = (
            r"commit None, dirty False; git_unavailable_reason: "
            r"Command .*rev-parse.* timed out after 60\.0 seconds"
        )
    with pytest.raises(
        ValueError,
        match=(
            r"^Eye-angle admission receipt cannot be checked against the running "
            r"code: git could not report the current commit or dirty state "
            rf"\({reason}; each git call is bounded by 60 s\)\.$"
        ),
    ):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )
    assert timeouts == [60.0, 60.0, 60.0]
    assert not scratch.exists()

    # A known identity that differs keeps the existing refusal.
    monkeypatch.setattr(
        mod,
        "git_identity",
        lambda **_kwargs: {"git_sha": "a" * 40, "git_dirty": True},
    )
    with pytest.raises(ValueError, match="^Eye-angle admission receipt was not planned by this exact clean Git commit\\.$"):
        mod.materialize_eye_angles(
            source,
            scratch_root=scratch,
            subject_shape_run="shape_1",
            keypoint_run="kp_raw_1",
            run_name="eye_1",
            chunk_rows=2,
            fps=100.0,
            admission_receipt=receipt,
            apply=True,
        )
    assert not scratch.exists()


def test_a_plan_with_an_unknown_planner_identity_cannot_be_sealed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plan still stores an unknown identity as None (payload unchanged); such a
    plan cannot become an admission receipt, so it can never be applied."""

    source = tmp_path / "source.zarr"
    _build_canonical_admission_source(monkeypatch, source)
    monkeypatch.setattr(
        mod,
        "git_identity",
        lambda **_kwargs: {"git_sha": "a" * 40, "git_dirty": None},
    )
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch",
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    assert (plan.planner_git_sha, plan.planner_git_dirty) == ("a" * 40, None)
    with pytest.raises(ValueError, match="one clean, full Git commit identity"):
        mod.build_eye_angle_materialization_admission_receipt(plan)
