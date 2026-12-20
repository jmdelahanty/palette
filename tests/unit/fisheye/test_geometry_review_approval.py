from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import fisheye.registry.geometry_review_approval as approval
import fisheye.utils.apply_geometry_review_approval as apply_approval
import fisheye.utils.submit_geometry_review_approval as submit_approval
from fisheye.cluster.geometry_review_approval import (
    build_geometry_review_approval_workflow,
)
from fisheye.registry.geometry_review import (
    GeometryReviewQueueItem,
    GeometryStageState,
)
from fisheye.shared.zarr.detection_schema import (
    CanonicalDetectionDimensions,
    derive_canonical_detection_geometry,
)


class _Root:
    def __init__(self, *, attrs: dict[str, object] | None = None) -> None:
        self.attrs = dict(attrs or {})


class _Group(dict[str, object]):
    def __init__(self, values: dict[str, object], *, attrs: dict[str, object]) -> None:
        super().__init__(values)
        self.attrs = attrs


def _modern_detection_group() -> _Group:
    instance_keys = np.asarray([11, 12, 13], dtype=np.uint64)
    source_frames = np.asarray([0, 2, 4], dtype=np.int64)
    row_count = int(instance_keys.shape[0])
    bbox_norm = np.tile(
        np.asarray([[0.5, 0.5, 0.1, 0.1]], dtype=np.float32),
        (row_count, 1),
    )
    bbox_img, centers_img = derive_canonical_detection_geometry(
        bbox_norm,
        source_width=4512,
        source_height=4512,
    )
    group_path = "detect_runs/raw-modern"
    temporal = {
        "schema_id": "palette.source_row_temporal_authority",
        "schema_version": 1,
        "acquisition_camera_frame": {
            "record_ref": "/analysis/acquisition_camera_frames/camera-1@acquisition_camera_frame",
            "record_sha256": "a" * 64,
        },
        "recording_id": "recording-1",
        "camera_id": "camera-1",
        "source_total_frames": 5,
        "source_rowset_ref": f"/{group_path}",
        "source_row_identity": {
            "record_ref": f"/{group_path}@row_identity_contract",
            "record_sha256": "b" * 64,
        },
        "source_identity_domain": "observation_instance",
        "source_identity_mode": "instance_key",
        "source_leading_dimension": row_count,
        "source_acquisition_frame_index": {
            "ref": f"/{group_path}/instances/source_acquisition_frame_index",
            "dtype": "<i8",
            "shape": [row_count],
            "content_sha256": approval.array_values_sha256(source_frames),
        },
        "observation_instance_key": {
            "ref": f"/{group_path}/instances/instance_key",
            "dtype": "<u8",
            "shape": [row_count],
            "content_sha256": approval.array_values_sha256(instance_keys),
        },
    }
    attrs = {
        "palette_run_completion_status": "complete",
        "run_manifest": {
            "schema_id": "palette.canonical_detection.run_manifest",
            "schema_version": 3,
            "payload_digest": "e" * 64,
            "payload": {"run_id": "raw-modern"},
        },
        "validated_backend_result_count": 5,
        "source_row_temporal_authority": temporal,
        "source_row_temporal_authority_sha256": approval._sha256(temporal),
        "source_pixel_authority": {
            "record_ref": "/analysis/coordinate_frames/source_camera/camera-1/continuous@pixel_frame_authority",
            "record_sha256": "c" * 64,
        },
        "immutable_yolo_storage_validation": {
            "schema_id": "palette.immutable_yolo_storage_completion.v1",
            "status": "ok",
            "stage": "detect",
            "row_count": row_count,
            "frame_count": 5,
            "errors": [],
        },
    }
    instances = _Group(
        {
            "instance_key": instance_keys,
            "bbox_norm_coords": bbox_norm,
            "bbox_img_xyxy": bbox_img,
            "centers_img_xy": centers_img,
            "scores": np.ones(row_count, dtype=np.float32),
            "class_ids": np.zeros(row_count, dtype=np.int32),
            "frame_indices": np.asarray([0, 2, 4], dtype=np.int32),
            "source_acquisition_frame_index": source_frames,
            "frame_row_offsets": np.asarray([0, 1, 1, 2, 2, 3], dtype=np.int64),
        },
        attrs={},
    )
    return _Group(
        {"instances": instances},
        attrs=attrs,
    )


def _stub_canonical_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        approval,
        "canonical_detection_dimensions_from_manifest",
        lambda _manifest: CanonicalDetectionDimensions(
            n_frames=5,
            n_instances=3,
            source_width=4512,
            source_height=4512,
        ),
    )
    monkeypatch.setattr(
        approval,
        "require_active_coordinate_canonical_detection",
        lambda root, *, group_path, **_kwargs: root[group_path].attrs["run_manifest"],
    )


def _build_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    selected: str = "palette",
    gate_margin_mm: float | None = None,
    materialize_paths: bool = True,
) -> approval.GeometryReviewApprovalRequest:
    zarr_path = tmp_path / "recording_analysis.zarr"
    recording_dir = tmp_path / "recording"
    video = recording_dir / "camera.mp4"
    if materialize_paths:
        zarr_path.mkdir(exist_ok=True)
        recording_dir.mkdir(exist_ok=True)
        video.touch(exist_ok=True)
    root = _Root(
        attrs={
            "recording_id": "recording-1",
            "recording_path": str(recording_dir),
            "arena_id": "arena-1",
            "camera_id": "camera-1",
            "experiment_setup": {"expected_subject_count": 1},
        }
    )
    monkeypatch.setattr(approval, "open_zarr_root", lambda *_a, **_k: root)
    monkeypatch.setattr(
        approval,
        "_fit_review_binding",
        lambda _root, run: {
            "run_name": run,
            "review_record_sha256": "1" * 64,
            "camera_serial": "camera-1",
            "frame_count": 100,
            "video_path": str(video),
        },
    )
    monkeypatch.setattr(
        approval,
        "_candidate_binding",
        lambda _root, run: {
            "run_name": run,
            "candidate_kind": approval.ACQUISITION_CANDIDATE_KIND,
            "candidate_record_sha256": "2" * 64,
            "arena_binding": {"camera_serial": "camera-1"},
            "coordinate_binding": {
                "coordinate_space": "camera_native_pixels",
                "native_width_px": 4512,
                "native_height_px": 4512,
            },
        },
    )
    monkeypatch.setattr(
        approval,
        "detection_source_binding",
        lambda _root, path: {
            "group_path": path,
            "run_name": path.split("/")[-1],
            "row_count": 10,
            "frame_count": 100,
            "source_video_width": 4512,
            "source_video_height": 4512,
            "canonical_run_manifest_payload_digest": "5" * 64,
            "binding_sha256": "3" * 64,
        },
    )
    monkeypatch.setattr(
        approval,
        "plan_reviewed_palette_geometry_candidate",
        lambda **_kwargs: SimpleNamespace(
            candidate_id="arena-geometry-palette-reviewed",
            candidate_record_sha256="4" * 64,
        ),
    )
    return approval.build_geometry_review_approval_request(
        registry_path=tmp_path / "registry.sqlite",
        dataset_id="dataset-1",
        recording_id="recording-1",
        analysis_zarr=zarr_path,
        fit_review_run="fit-review-1",
        acquisition_candidate_run="acquisition-1",
        source_detection_group_path="detect_runs/raw-1",
        selected_candidate_kind=selected,
        semantic_compatibility="different_feature_confirmed",
        reviewer="operator@example.org",
        reviewed_at_utc="2026-08-14T12:00:00Z",
        decision_reason="Palette follows the visible operational boundary better.",
        palette_commit="a" * 40,
        **(
            {"registered_gate_margin_mm": gate_margin_mm}
            if gate_margin_mm is not None
            else {}
        ),
    )


def test_approval_request_is_content_addressed_and_freezes_exact_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _build_request(tmp_path, monkeypatch)
    second = _build_request(tmp_path, monkeypatch)

    assert first == second
    assert first.request_id.startswith("geometry_review_approval_")
    assert first.payload["identity"]["detection_source"] == {
        "binding_sha256": "3" * 64,
        "group_path": "detect_runs/raw-1",
        "row_count": 10,
        "run_name": "raw-1",
        "frame_count": 100,
        "source_video_width": 4512,
        "source_video_height": 4512,
        "canonical_run_manifest_payload_digest": "5" * 64,
    }
    assert first.payload["identity"]["decision"]["selected_candidate_kind"] == (
        "palette"
    )
    assert first.payload["pipeline"]["registered_gate_requirement"] == "required"
    assert approval.validate_geometry_review_approval_request(first.payload) == first


def test_approval_request_changes_when_operator_choice_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    palette = _build_request(tmp_path, monkeypatch, selected="palette")
    acquisition = _build_request(tmp_path, monkeypatch, selected="acquisition")

    assert palette.request_id != acquisition.request_id
    assert palette.gate_run != acquisition.gate_run


def test_detection_binding_uses_sealed_modern_frame_count_authorities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "detect_runs/raw-modern"
    group = _modern_detection_group()
    _stub_canonical_dimensions(monkeypatch)

    binding = approval.detection_source_binding({path: group}, path)

    assert binding["frame_count"] == 5
    assert binding["frame_count_authority"]["declarations"] == {
        "canonical_run_manifest": 5,
        "source_row_temporal_authority": 5,
        "immutable_yolo_storage_validation": 5,
        "validated_backend_result_count": 5,
        "array:frame_row_offsets": 5,
    }
    assert binding["frame_count_authority"][
        "source_row_temporal_authority_sha256"
    ] == group.attrs["source_row_temporal_authority_sha256"]


def test_detection_binding_rejects_disagreeing_modern_frame_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "detect_runs/raw-modern"
    group = _modern_detection_group()
    group.attrs["validated_backend_result_count"] = 6
    _stub_canonical_dimensions(monkeypatch)

    with pytest.raises(
        approval.GeometryReviewApprovalError,
        match="frame-count authorities disagree",
    ):
        approval.detection_source_binding({path: group}, path)


def test_detection_binding_rejects_stale_temporal_authority_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "detect_runs/raw-modern"
    group = _modern_detection_group()
    group.attrs["source_row_temporal_authority_sha256"] = "d" * 64
    _stub_canonical_dimensions(monkeypatch)

    with pytest.raises(
        approval.GeometryReviewApprovalError,
        match="temporal-authority digest is stale",
    ):
        approval.detection_source_binding({path: group}, path)


def test_detection_binding_rejects_flat_run_without_manifest() -> None:
    path = "detect_runs/raw-modern"
    group = _modern_detection_group()
    group.attrs.pop("run_manifest")

    with pytest.raises(
        approval.GeometryReviewApprovalError,
        match="active canonical-v3 authority",
    ):
        approval.detection_source_binding({path: group}, path)


def test_detection_binding_rejects_pre_coordinate_manifest() -> None:
    path = "detect_runs/raw-modern"
    group = _modern_detection_group()
    group.attrs["run_manifest"]["schema_version"] = 2

    with pytest.raises(
        approval.GeometryReviewApprovalError,
        match="active canonical-v3 authority",
    ):
        approval.detection_source_binding({path: group}, path)


def test_registry_precondition_requires_exact_actionable_pending_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_request(tmp_path, monkeypatch)
    fit_stage = GeometryStageState(
        step_name="arena_geometry_offline_fit",
        status="ok",
        run_name="fit-review-1",
        review_status={
            "state": "evidence_complete_review_pending",
            "runs": ["fit-review-1"],
        },
        details=None,
        source="test",
        updated_utc="2026-08-14T12:00:00Z",
    )
    item = GeometryReviewQueueItem(
        dataset_id="dataset-1",
        recording_id="recording-1",
        zarr_path=tmp_path / "recording_analysis.zarr",
        camera_serial="camera-1",
        arena_id="arena-1",
        geometry_state="fit_evidence_awaiting_review",
        actionable=True,
        stages=(fit_stage,),
        detection_run="raw-1",
        detection_manifest_digest="5" * 64,
    )
    monkeypatch.setattr(
        approval, "load_geometry_review_queue", lambda *_a, **_k: [item]
    )

    approval.verify_geometry_review_registry_precondition(request)

    monkeypatch.setattr(
        approval,
        "load_geometry_review_queue",
        lambda *_a, **_k: [
            GeometryReviewQueueItem(**{**item.__dict__, "actionable": False})
        ],
    )
    with pytest.raises(approval.GeometryReviewApprovalError, match="non-actionable"):
        approval.verify_geometry_review_registry_precondition(request)


def test_approval_workflow_is_commit_pinned_and_dependency_ordered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_request(tmp_path, monkeypatch)
    plan = build_geometry_review_approval_workflow(
        request,
        request_path=tmp_path / "request.json",
        palette_repo=tmp_path / "palette-deployment",
        run_root=tmp_path / "operations" / request.request_id,
    )

    ordered = plan.workflow.topological_jobs()
    assert [job.metadata["stage"] for job in ordered] == [
        "geometry_review_approval_publication",
        "detect_quality",
        "detect_refine",
        "geometry_review_registry_refresh",
    ]
    assert ordered[0].resources.ncores == 1
    assert ordered[0].resources.mem_gb == 8
    assert "--apply" in ordered[0].command
    refine_command = " ".join(ordered[2].command)
    registry_command = " ".join(ordered[-1].command)
    assert "--registered-gate-requirement" in refine_command
    assert "required" in refine_command
    assert "--reconcile-step-status" in registry_command
    assert "--safe-shadow-publish" in registry_command
    assert "--backup-path" in registry_command
    assert str(plan.registry_backup_path) in registry_command
    assert plan.workflow.metadata["palette_commit"] == "a" * 40
    assert plan.workflow.metadata["raw_detections_preserved"] is True
    assert plan.workflow.metadata["processing_scope"] == (
        "geometry_quality_refinement"
    )
    assert plan.workflow.metadata["crop_submission"] == "deferred"
    assert plan.workflow.metadata["registry_publication_mode"] == (
        "local_shadow_copy_atomic_replace"
    )


def test_submit_mode_requires_clean_ci_green_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kwargs = {
        "registry_path": tmp_path / "registry.sqlite",
        "dataset_id": "dataset-1",
        "recording_id": "recording-1",
        "analysis_zarr": tmp_path / "recording_analysis.zarr",
        "fit_review_run": "fit-review-1",
        "acquisition_candidate_run": "acquisition-1",
        "source_detection_group_path": "detect_runs/raw-1",
        "selected_candidate_kind": "palette",
        "semantic_compatibility": "different_feature_confirmed",
        "reviewer": "operator",
        "reviewed_at_utc": "2026-08-14T12:00:00Z",
        "decision_reason": "reviewed",
        "palette_repo": tmp_path / "palette",
        "approval_root": tmp_path / "operations",
        "submit": True,
    }
    monkeypatch.setattr(submit_approval, "_git_state", lambda _repo: ("a" * 40, False))
    with pytest.raises(RuntimeError, match="clean Palette deployment"):
        submit_approval.prepare_geometry_review_approval_submission(
            **kwargs, required_ci_success=True
        )

    monkeypatch.setattr(submit_approval, "_git_state", lambda _repo: ("a" * 40, True))
    with pytest.raises(RuntimeError, match="required-CI"):
        submit_approval.prepare_geometry_review_approval_submission(
            **kwargs, required_ci_success=False
        )


def test_approval_state_cannot_use_campaign_staging_or_analysis_zarr(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "recording" / "analysis.zarr"

    with pytest.raises(ValueError, match="outside staging"):
        submit_approval._durable_approval_root(
            tmp_path / "staging" / "geometry",
            analysis_zarr=archive,
        )
    with pytest.raises(ValueError, match="outside the canonical analysis Zarr"):
        submit_approval._durable_approval_root(
            archive / "operations",
            analysis_zarr=archive,
        )


def test_apply_sequence_preserves_raw_detection_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_request(tmp_path, monkeypatch)
    palette_plan = SimpleNamespace(
        candidate_id="arena-geometry-palette-reviewed",
        candidate_record_sha256="4" * 64,
    )
    comparison_plan = SimpleNamespace(
        comparison_id="comparison-1",
        comparison_record_sha256="5" * 64,
    )
    selection_plan = SimpleNamespace(
        selection_id="selection-1",
        selection_record_sha256="6" * 64,
    )
    gate_plan = SimpleNamespace(output_run=request.gate_run)
    calls: list[str] = []

    monkeypatch.setattr(apply_approval, "_git_commit", lambda _repo: "a" * 40)
    monkeypatch.setattr(
        apply_approval, "verify_geometry_review_registry_precondition", lambda _r: None
    )
    monkeypatch.setattr(
        apply_approval,
        "revalidate_geometry_review_approval_sources",
        lambda _r: palette_plan,
    )
    monkeypatch.setattr(
        apply_approval, "_conflicting_selection", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        apply_approval,
        "publish_arena_geometry_candidate",
        lambda *_a, **_k: calls.append("candidate") or {"status": "complete"},
    )
    monkeypatch.setattr(
        apply_approval,
        "build_arena_geometry_comparison_plan",
        lambda *_a, **_k: comparison_plan,
    )
    monkeypatch.setattr(
        apply_approval,
        "publish_arena_geometry_comparison",
        lambda *_a, **_k: calls.append("comparison") or {"status": "complete"},
    )
    monkeypatch.setattr(
        apply_approval,
        "build_arena_geometry_selection_plan",
        lambda *_a, **_k: selection_plan,
    )
    monkeypatch.setattr(
        apply_approval,
        "publish_arena_geometry_selection",
        lambda *_a, **_k: calls.append("selection") or {"status": "complete"},
    )
    monkeypatch.setattr(
        apply_approval,
        "build_registered_detection_gate_plan",
        lambda *_a, **_k: gate_plan,
    )
    monkeypatch.setattr(
        apply_approval,
        "publish_registered_detection_gate",
        lambda *_a, **_k: calls.append("gate") or {"status": "complete"},
    )
    monkeypatch.setattr(apply_approval, "open_zarr_root", lambda *_a, **_k: _Root())
    monkeypatch.setattr(
        apply_approval,
        "detection_source_binding",
        lambda *_a, **_k: request.payload["identity"]["detection_source"],
    )

    result = apply_approval.apply_geometry_review_approval(
        request,
        palette_repo=tmp_path / "palette",
        scratch_root=tmp_path / "scratch",
        apply=True,
    )

    assert calls == ["candidate", "comparison", "selection", "gate"]
    assert result["status"] == "complete"
    assert result["raw_detections_mutated"] is False
    assert result["source_detection_binding_unchanged"] is True


def test_gate_margin_request_is_versioned_and_changes_gate_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = _build_request(tmp_path, monkeypatch, selected="acquisition")
    margin = _build_request(
        tmp_path, monkeypatch, selected="acquisition", gate_margin_mm=1.5
    )

    assert plain.payload["schema_version"] == 1
    assert "registered_gate" not in plain.payload["identity"]
    assert "registered_gate_margin_mm" not in plain.payload["pipeline"]
    assert approval.request_gate_margin_mm(plain) is None
    assert margin.payload["schema_version"] == 2
    assert margin.payload["identity"]["registered_gate"]["margin_mm"] == 1.5
    assert margin.payload["identity"]["registered_gate"]["unit"] == "mm"
    assert margin.payload["pipeline"]["registered_gate_margin_mm"] == 1.5
    assert approval.request_gate_margin_mm(margin) == 1.5
    assert margin.gate_run != plain.gate_run
    assert margin.request_id != plain.request_id
    assert approval.validate_geometry_review_approval_request(margin.payload) == margin

    tampered = {
        **margin.payload,
        "pipeline": {**margin.payload["pipeline"], "registered_gate_margin_mm": 2.0},
    }
    with pytest.raises(approval.GeometryReviewApprovalError, match="pipeline"):
        approval.validate_geometry_review_approval_request(tampered)
    downgraded = {**margin.payload, "schema_version": 1}
    with pytest.raises(approval.GeometryReviewApprovalError, match="version-1"):
        approval.validate_geometry_review_approval_request(downgraded)
    with pytest.raises(approval.GeometryReviewApprovalError, match="acquisition"):
        _build_request(tmp_path, monkeypatch, selected="palette", gate_margin_mm=1.5)
    with pytest.raises(approval.GeometryReviewApprovalError, match="non-negative"):
        _build_request(
            tmp_path, monkeypatch, selected="acquisition", gate_margin_mm=-1.0
        )

    plan = build_geometry_review_approval_workflow(
        margin,
        request_path=tmp_path / "request.json",
        palette_repo=tmp_path / "palette-deployment",
        run_root=tmp_path / "operations" / margin.request_id,
    )
    assert plan.workflow.metadata["registered_gate_margin_mm"] == 1.5
    quality = [
        job for job in plan.workflow.jobs if job.metadata["stage"] == "detect_quality"
    ][0]
    index = quality.command.index("--registered-gate-run")
    assert quality.command[index + 1] == margin.gate_run
    plain_plan = build_geometry_review_approval_workflow(
        plain,
        request_path=tmp_path / "request.json",
        palette_repo=tmp_path / "palette-deployment",
        run_root=tmp_path / "operations" / plain.request_id,
    )
    assert "registered_gate_margin_mm" not in plain_plan.workflow.metadata


def test_apply_passes_the_frozen_margin_to_the_gate_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_request(
        tmp_path, monkeypatch, selected="acquisition", gate_margin_mm=1.5
    )
    seen: dict[str, object] = {}
    gate_plan = SimpleNamespace(
        output_run=request.gate_run, gate_margin={"margin_mm": 1.5}
    )
    monkeypatch.setattr(apply_approval, "_git_commit", lambda _repo: "a" * 40)
    monkeypatch.setattr(
        apply_approval, "verify_geometry_review_registry_precondition", lambda _r: None
    )
    monkeypatch.setattr(
        apply_approval,
        "revalidate_geometry_review_approval_sources",
        lambda _r: SimpleNamespace(
            candidate_id="arena-geometry-palette-reviewed",
            candidate_record_sha256="4" * 64,
        ),
    )
    monkeypatch.setattr(apply_approval, "_conflicting_selection", lambda *_a, **_k: None)
    for name in (
        "publish_arena_geometry_candidate",
        "publish_arena_geometry_comparison",
        "publish_arena_geometry_selection",
        "publish_registered_detection_gate",
    ):
        monkeypatch.setattr(apply_approval, name, lambda *_a, **_k: {"status": "ok"})
    monkeypatch.setattr(
        apply_approval,
        "build_arena_geometry_comparison_plan",
        lambda *_a, **_k: SimpleNamespace(
            comparison_id="comparison-1", comparison_record_sha256="5" * 64
        ),
    )
    monkeypatch.setattr(
        apply_approval,
        "build_arena_geometry_selection_plan",
        lambda *_a, **_k: SimpleNamespace(
            selection_id="selection-1", selection_record_sha256="6" * 64
        ),
    )

    def build_gate(*_a, **kwargs):
        seen.update(kwargs)
        return gate_plan

    monkeypatch.setattr(apply_approval, "build_registered_detection_gate_plan", build_gate)
    monkeypatch.setattr(apply_approval, "open_zarr_root", lambda *_a, **_k: _Root())
    monkeypatch.setattr(
        apply_approval,
        "detection_source_binding",
        lambda *_a, **_k: request.payload["identity"]["detection_source"],
    )
    result = apply_approval.apply_geometry_review_approval(
        request,
        palette_repo=tmp_path / "palette",
        scratch_root=tmp_path / "scratch",
        apply=True,
    )
    assert seen["margin_mm"] == 1.5
    assert seen["output_run"] == request.gate_run
    assert result["gate_margin_mm"] == 1.5
    assert result["gate_margin"] == {"margin_mm": 1.5}


def test_approval_registry_update_none_drops_only_the_registry_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_request(tmp_path, monkeypatch)
    common = dict(
        request_path=tmp_path / "request.json",
        palette_repo=tmp_path / "palette-deployment",
        run_root=tmp_path / "operations" / request.request_id,
    )
    default = build_geometry_review_approval_workflow(request, **common)
    explicit = build_geometry_review_approval_workflow(
        request, registry_update="job", **common
    )
    deferred = build_geometry_review_approval_workflow(
        request, registry_update="none", **common
    )

    # The request id hashes absolute fixture paths, so no stable golden exists;
    # default bytes were compared with the pre-option planner at a fixed path.
    assert explicit.to_json() == default.to_json()
    default_json = default.to_json()
    deferred_json = deferred.to_json()
    record = deferred_json.pop("deferred_registry_update")
    registry_key = f"geometry_review_registry_refresh:{request.request_id}"
    assert record["omitted_registry_job_keys"] == [registry_key]
    assert record["analysis_zarrs"] == [
        str(request.payload["identity"]["dataset"]["analysis_zarr"])
    ]
    default_workflow = default_json.pop("workflow")
    deferred_workflow = deferred_json.pop("workflow")
    assert deferred_json == default_json
    assert deferred_workflow["jobs"] == [
        job for job in default_workflow["jobs"] if job["job_key"] != registry_key
    ]
    assert deferred_workflow.pop("submission_order") == [
        key for key in default_workflow.pop("submission_order") if key != registry_key
    ]
    assert {k: v for k, v in deferred_workflow.items() if k != "jobs"} == {
        k: v for k, v in default_workflow.items() if k != "jobs"
    }
    assert [job.metadata["stage"] for job in deferred.workflow.topological_jobs()] == [
        "geometry_review_approval_publication",
        "detect_quality",
        "detect_refine",
    ]


# Fixed, never-created absolute paths: the request identity hashes resolved
# paths, so goldens need a path that does not depend on pytest's tmp_path.
_GOLDEN_BASE = Path("/palette-golden-fixture/geometry-review-approval")

# Request bytes and identities frozen on 2026-12-20 at d84b4c353, before the
# fit-only approval variant existed. They must never change.
_GOLDEN_REQUESTS = {
    ("palette", None): (
        "geometry_review_approval_3cab51a4551c9491f9ef0ec7",
        "5d3fecf1ec6a5c18d10065f141796841a20e76f2ce7f2206b5b30168b9c8f97b",
    ),
    ("acquisition", None): (
        "geometry_review_approval_ef5cc1ec116fe5974907f76a",
        "3015e79a335e659c448b5d749de8fb65a7db5e1b94bde4944a01eb730243eb06",
    ),
    ("acquisition", 1.5): (
        "geometry_review_approval_01b58d3097f5c728f3ed095d",
        "832197637d3d670ab938552d8b4c8117bdfdc4b008e4848cd273da6cca487914",
    ),
}


@pytest.mark.parametrize(
    ("selected", "gate_margin_mm"),
    sorted(_GOLDEN_REQUESTS, key=lambda key: (key[0], key[1] or 0.0)),
)
def test_version_1_and_2_request_identities_are_frozen(
    monkeypatch: pytest.MonkeyPatch,
    selected: str,
    gate_margin_mm: float | None,
) -> None:
    assert not _GOLDEN_BASE.exists()
    request = _build_request(
        _GOLDEN_BASE,
        monkeypatch,
        selected=selected,
        gate_margin_mm=gate_margin_mm,
        materialize_paths=False,
    )

    assert (request.request_id, request.request_sha256) == _GOLDEN_REQUESTS[
        (selected, gate_margin_mm)
    ]
    assert request.payload["schema_version"] == (1 if gate_margin_mm is None else 2)
    assert "variant" not in request.payload["identity"]
    revalidated = approval.validate_geometry_review_approval_request(request.payload)
    assert (revalidated.request_id, revalidated.request_sha256) == (
        request.request_id,
        request.request_sha256,
    )


_CORPUS_ENV = "PALETTE_GEOMETRY_APPROVAL_CORPUS_ROOT"
_CORPUS_DIGESTS = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "geometry_review_approval_corpus_2026_12_20"
    / "request_digests.json"
)


@pytest.mark.skipif(
    _CORPUS_ENV not in os.environ,
    reason=(
        f"opt-in read-only corpus check: set {_CORPUS_ENV} to the approval root "
        "that holds requests/"
    ),
)
def test_persisted_approval_request_corpus_still_validates() -> None:
    """Every persisted request re-derives its frozen id and digest (read-only)."""

    expected = json.loads(_CORPUS_DIGESTS.read_text(encoding="utf-8"))
    digests = expected["request_sha256_by_id"]
    assert len(digests) == expected["request_count"]
    requests_root = Path(os.environ[_CORPUS_ENV]).expanduser().resolve() / "requests"
    observed: dict[str, str] = {}
    failures: list[str] = []
    for path in sorted(requests_root.glob("*.json")):
        try:
            request = approval.load_geometry_review_approval_request(path)
        except approval.GeometryReviewApprovalError as exc:
            failures.append(f"{path.name}: {exc}")
            continue
        if path.stem != request.request_id:
            failures.append(f"{path.name}: file name differs from {request.request_id}")
        observed[request.request_id] = request.request_sha256
    assert failures == []
    missing = sorted(set(digests) - set(observed))
    assert missing == []
    changed = sorted(
        request_id
        for request_id, digest in digests.items()
        if observed[request_id] != digest
    )
    assert changed == []


# --- Fit-only approval (request version 3) ---------------------------------


def _fit_only_plan(
    *,
    arena: dict[str, object],
    width: int = 4512,
    source_mode: str | None = None,
    reveal: object = None,
) -> SimpleNamespace:
    fit_source: dict[str, object] = {"acquisition_reveal_binding": reveal}
    if source_mode is not None:
        fit_source["source_mode"] = source_mode
    return SimpleNamespace(
        candidate_id="arena-geometry-palette-fit-only",
        candidate_record_sha256="4" * 64,
        candidate_record={
            "arena_binding": dict(arena),
            "palette_fit_source": fit_source,
            "coordinate_binding": {
                "native_width_px": width,
                "native_height_px": 4512,
            },
        },
    )


def _stub_fit_only_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    root_attrs: dict[str, object] | None = None,
    acquisition_runs: tuple[str, ...] = (),
    plan_kwargs: dict[str, object] | None = None,
    bundle_kwargs: dict[str, object] | None = None,
) -> Path:
    from tests.unit.fisheye.test_recording_geometry import (
        write_dishless_recording_bundle,
    )

    recording_dir = tmp_path / "recording"
    zarr_path = recording_dir / "zarr" / "recording_analysis.zarr"
    zarr_path.mkdir(parents=True, exist_ok=True)
    video = recording_dir / "Cam2010093.mp4"
    video.touch(exist_ok=True)
    write_dishless_recording_bundle(recording_dir, **(bundle_kwargs or {}))
    root = _Root(
        attrs={
            "recording_id": "recording-1",
            "recording_path": str(recording_dir),
            "camera_id": "2010093",
            "rig_id": None,
            "canvas_name": None,
            "arena_id": None,
            "experiment_setup": {"expected_subject_count": 1},
            **(root_attrs or {}),
        }
    )
    monkeypatch.setattr(approval, "open_zarr_root", lambda *_a, **_k: root)
    monkeypatch.setattr(
        approval,
        "complete_acquisition_candidate_runs",
        lambda *_a, **_k: acquisition_runs,
    )
    monkeypatch.setattr(
        approval,
        "_fit_review_binding",
        lambda _root, run: {
            "run_name": run,
            "review_record_sha256": "1" * 64,
            "camera_serial": "2010093",
            "frame_count": 100,
            "video_path": str(video),
        },
    )
    detection = {
        "group_path": "detect_runs/raw-1",
        "run_name": "raw-1",
        "row_count": 10,
        "frame_count": 100,
        "source_video_width": 4512,
        "source_video_height": 4512,
        "canonical_run_manifest_payload_digest": "5" * 64,
        "binding_sha256": "3" * 64,
    }
    monkeypatch.setattr(
        approval, "detection_source_binding", lambda _root, _path: dict(detection)
    )
    planned: list[dict[str, object]] = []

    def _plan(**kwargs: object) -> SimpleNamespace:
        planned.append(dict(kwargs))
        return _fit_only_plan(arena=kwargs["arena_binding"], **(plan_kwargs or {}))

    monkeypatch.setattr(approval, "plan_reviewed_palette_geometry_candidate", _plan)
    return zarr_path


def _fit_only_kwargs(tmp_path: Path, zarr_path: Path) -> dict[str, object]:
    return {
        "registry_path": tmp_path / "registry.sqlite",
        "dataset_id": "dataset-1",
        "recording_id": "recording-1",
        "analysis_zarr": zarr_path,
        "fit_review_run": "fit-review-1",
        "acquisition_candidate_run": None,
        "source_detection_group_path": "detect_runs/raw-1",
        "selected_candidate_kind": approval.FIT_ONLY_CHOICE,
        "semantic_compatibility": None,
        "reviewer": "operator@example.org",
        "reviewed_at_utc": "2026-12-20T12:00:00Z",
        "decision_reason": "No rig dish; the Palette fit follows the inner rim.",
        "palette_commit": "a" * 40,
    }


def _build_fit_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **stub_kwargs: object
) -> approval.GeometryReviewApprovalRequest:
    zarr_path = _stub_fit_only_sources(tmp_path, monkeypatch, **stub_kwargs)
    return approval.build_geometry_review_approval_request(
        **_fit_only_kwargs(tmp_path, zarr_path)
    )


def _reseal(payload: dict[str, object]) -> dict[str, object]:
    identity = payload["identity"]
    digest = approval._sha256(identity)
    return {
        **payload,
        "request_id": f"geometry_review_approval_{digest[:24]}",
        "pipeline": approval._expected_pipeline(digest[:20], None),
    }


def test_fit_only_request_is_version_3_and_freezes_the_absence_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_fit_only(tmp_path, monkeypatch)
    payload = request.payload
    identity = payload["identity"]
    proof = identity["evidence"]["acquisition_candidate_absence"]

    assert payload["schema_version"] == 3
    assert identity["variant"] == {
        "acquisition_basis": "palette_fit_only",
        "source_layout": "single_video",
    }
    assert set(identity["evidence"]) == {
        "fit_review",
        "acquisition_candidate_absence",
        "planned_palette_candidate",
    }
    assert identity["decision"] == {
        "selected_candidate_kind": "palette",
        "reviewer": "operator@example.org",
        "reviewed_at_utc": "2026-12-20T12:00:00Z",
        "decision_reason": "No rig dish; the Palette fit follows the inner rim.",
        "decision_source": "manual_review",
    }
    assert "registered_gate" not in identity
    # Arena identity comes from the recording's own contract.
    assert identity["dataset"]["arena_id"] == "arena_1"
    assert proof["status"] == "no_rig_registered_dish"
    assert proof["arena_identity"] == {
        "rig_id": "omnifin0",
        "canvas_name": "shadow",
        "arena_id": "arena_1",
        "camera_serial": "2010093",
    }
    assert proof["registration_selection"] == {
        "registered_dish_status": "absent",
        "daily_registration_mode": "base_only",
        "daily_registration_status": "base_only",
        "physical_registration_status": "not_performed",
    }
    assert proof["complete_acquisition_candidate_runs"] == []
    assert len(proof["recording_geometry_contract"]["sha256"]) == 64
    assert payload["pipeline"]["selection_policy_id"] == "manual_review_only_v1"
    assert payload["pipeline"]["registered_gate_requirement"] == "required"
    assert approval.validate_geometry_review_approval_request(payload) == request
    assert approval.request_acquisition_basis(request) == "palette_fit_only"
    assert approval.revalidate_geometry_review_approval_sources(request).candidate_id
    assert _build_fit_only(tmp_path, monkeypatch) == request


def test_fit_only_refuses_comparison_inputs_and_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr_path = _stub_fit_only_sources(tmp_path, monkeypatch)
    kwargs = _fit_only_kwargs(tmp_path, zarr_path)

    with pytest.raises(approval.GeometryReviewApprovalError, match="cannot name an acquisition"):
        approval.build_geometry_review_approval_request(
            **{**kwargs, "acquisition_candidate_run": "acquisition-1"}
        )
    with pytest.raises(approval.GeometryReviewApprovalError, match="semantic"):
        approval.build_geometry_review_approval_request(
            **{**kwargs, "semantic_compatibility": "same_feature_confirmed"}
        )
    with pytest.raises(approval.GeometryReviewApprovalError, match="not implemented yet"):
        approval.build_geometry_review_approval_request(
            **kwargs, registered_gate_margin_mm=1.5
        )
    with pytest.raises(approval.GeometryReviewApprovalError, match="palette_fit_only"):
        approval.build_geometry_review_approval_request(
            **{**kwargs, "selected_candidate_kind": "fit"}
        )


@pytest.mark.parametrize(
    ("stub_kwargs", "message"),
    [
        ({"bundle_kwargs": {"daily_selected": True}}, "daily_registration_selected"),
        (
            {"bundle_kwargs": {"physical_status": "selected_resolved"}},
            "physical_registration_selected",
        ),
        ({"acquisition_runs": ("arena-geometry-acquisition-x",)}, "acquisition candidate exists"),
    ],
)
def test_fit_only_is_refused_when_a_rig_dish_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(approval.GeometryReviewApprovalError) as refused:
        _build_fit_only(tmp_path, monkeypatch, **stub_kwargs)

    assert message in str(refused.value)
    assert "--select palette" in str(refused.value)


def test_fit_only_refuses_inconsistent_recording_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(approval.GeometryReviewApprovalError, match="disagrees with"):
        _build_fit_only(tmp_path, monkeypatch, root_attrs={"arena_id": "arena_2"})
    with pytest.raises(approval.GeometryReviewApprovalError, match="recording folder"):
        _build_fit_only(
            tmp_path,
            monkeypatch,
            root_attrs={"recording_path": str(tmp_path / "elsewhere")},
        )
    with pytest.raises(approval.GeometryReviewApprovalError, match="verifiable geometry"):
        _build_fit_only(
            tmp_path / "unresolved",
            monkeypatch,
            bundle_kwargs={"camera_status": "error"},
        )
    # Root attributes that agree with the contract are accepted.
    agreeing = _build_fit_only(
        tmp_path / "agreeing",
        monkeypatch,
        root_attrs={"rig_id": "omnifin0", "canvas_name": "shadow", "arena_id": "arena_1"},
    )
    assert agreeing.payload["identity"]["dataset"]["arena_id"] == "arena_1"


@pytest.mark.parametrize(
    ("plan_kwargs", "message"),
    [
        ({"reveal": {"artifact": "reveal"}}, "binds an acquisition reveal"),
        ({"source_mode": "clipped_recording"}, "clipped-video-collection"),
        ({"width": 640}, "coordinate binding"),
    ],
)
def test_fit_only_refuses_fits_it_cannot_stand_behind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan_kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(approval.GeometryReviewApprovalError, match=message):
        _build_fit_only(tmp_path, monkeypatch, plan_kwargs=plan_kwargs)


def test_version_3_validator_refuses_unsupported_variants_and_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = json.loads(
        json.dumps(_build_fit_only(tmp_path, monkeypatch).payload)
    )

    def _refused(mutate, message: str) -> None:
        candidate = json.loads(json.dumps(payload))
        mutate(candidate["identity"])
        with pytest.raises(approval.GeometryReviewApprovalError, match=message):
            approval.validate_geometry_review_approval_request(_reseal(candidate))

    _refused(
        lambda i: i["variant"].update(acquisition_basis="compared"), "never 3"
    )
    _refused(
        lambda i: i["variant"].update(source_layout="clipped_video_collection"),
        "not implemented yet",
    )
    _refused(lambda i: i["variant"].update(extra="x"), "exactly variant")
    _refused(lambda i: i.pop("variant"), "exactly variant")
    _refused(
        lambda i: i.update(
            registered_gate={"margin_mm": 1.0, "unit": "mm"}
        ),
        "not implemented yet",
    )
    _refused(
        lambda i: i["decision"].update(semantic_compatibility="same_feature_confirmed"),
        "no comparison",
    )
    _refused(
        lambda i: i["evidence"].update(acquisition_candidate={"run_name": "x"}),
        "absence proof and the planned",
    )
    _refused(
        lambda i: i["evidence"]["acquisition_candidate_absence"].update(
            complete_acquisition_candidate_runs=["x"]
        ),
        "absence proof is invalid",
    )
    _refused(
        lambda i: i["evidence"]["acquisition_candidate_absence"][
            "registration_selection"
        ].update(registered_dish_status="daily_registration_selected"),
        "absence proof is invalid",
    )
    _refused(
        lambda i: i["dataset"].update(arena_id="arena_2"),
        "different camera or arena",
    )
    tampered_pipeline = {**payload, "pipeline": {**payload["pipeline"], "selection_policy_id": "x"}}
    with pytest.raises(approval.GeometryReviewApprovalError, match="pipeline"):
        approval.validate_geometry_review_approval_request(tampered_pipeline)


def test_version_1_and_2_requests_cannot_carry_fit_only_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = json.loads(json.dumps(_build_request(tmp_path, monkeypatch).payload))
    proof = {"status": "no_rig_registered_dish"}

    def _refused(mutate, message: str) -> None:
        candidate = json.loads(json.dumps(payload))
        mutate(candidate["identity"])
        with pytest.raises(approval.GeometryReviewApprovalError, match=message):
            approval.validate_geometry_review_approval_request(_reseal(candidate))

    _refused(
        lambda i: i.update(
            variant={"acquisition_basis": "compared", "source_layout": "single_video"}
        ),
        "Only a version-3",
    )
    _refused(
        lambda i: i["evidence"].update(acquisition_candidate_absence=proof),
        "cannot claim its absence",
    )
    _refused(
        lambda i: i["evidence"].pop("acquisition_candidate"),
        "compares an acquisition",
    )


def test_fit_only_revalidation_refuses_a_rig_dish_that_appeared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.fisheye.test_recording_geometry import (
        write_dishless_recording_bundle,
    )

    request = _build_fit_only(tmp_path, monkeypatch)
    recording_dir = tmp_path / "recording"

    write_dishless_recording_bundle(recording_dir, daily_selected=True)
    with pytest.raises(approval.GeometryReviewApprovalError, match="no longer proven"):
        approval.revalidate_geometry_review_approval_sources(request)

    write_dishless_recording_bundle(recording_dir, physical_status=None)
    with pytest.raises(approval.GeometryReviewApprovalError, match="proof changed"):
        approval.revalidate_geometry_review_approval_sources(request)

    write_dishless_recording_bundle(recording_dir)
    monkeypatch.setattr(
        approval,
        "complete_acquisition_candidate_runs",
        lambda *_a, **_k: ("arena-geometry-acquisition-late",),
    )
    with pytest.raises(approval.GeometryReviewApprovalError, match="no longer proven"):
        approval.revalidate_geometry_review_approval_sources(request)


def _stub_apply_publishers(
    monkeypatch: pytest.MonkeyPatch,
    request: approval.GeometryReviewApprovalRequest,
    calls: list[object],
) -> None:
    def _never(*_a: object, **_k: object) -> None:
        raise AssertionError("fit-only approval must not build or publish a comparison")

    monkeypatch.setattr(apply_approval, "_git_commit", lambda _repo: "a" * 40)
    monkeypatch.setattr(
        apply_approval, "verify_geometry_review_registry_precondition", lambda _r: None
    )
    monkeypatch.setattr(apply_approval, "build_arena_geometry_comparison_plan", _never)
    monkeypatch.setattr(apply_approval, "publish_arena_geometry_comparison", _never)
    monkeypatch.setattr(apply_approval, "_conflicting_selection", lambda *_a, **_k: None)
    monkeypatch.setattr(
        apply_approval,
        "publish_arena_geometry_candidate",
        lambda *_a, **_k: calls.append("candidate") or {"status": "complete"},
    )

    def _selection_plan(*_a: object, **kwargs: object) -> SimpleNamespace:
        calls.append(("selection_plan", kwargs))
        return SimpleNamespace(selection_id="selection-1", selection_record_sha256="6" * 64)

    monkeypatch.setattr(apply_approval, "build_arena_geometry_selection_plan", _selection_plan)
    monkeypatch.setattr(
        apply_approval,
        "publish_arena_geometry_selection",
        lambda *_a, **_k: calls.append("selection") or {"status": "complete"},
    )

    def _gate_plan(*_a: object, **kwargs: object) -> SimpleNamespace:
        calls.append(("gate_plan", kwargs))
        return SimpleNamespace(output_run=request.gate_run)

    monkeypatch.setattr(apply_approval, "build_registered_detection_gate_plan", _gate_plan)
    monkeypatch.setattr(
        apply_approval,
        "publish_registered_detection_gate",
        lambda *_a, **_k: calls.append("gate") or {"status": "complete"},
    )
    monkeypatch.setattr(apply_approval, "open_zarr_root", lambda *_a, **_k: _Root())
    monkeypatch.setattr(
        apply_approval,
        "detection_source_binding",
        lambda *_a, **_k: request.payload["identity"]["detection_source"],
    )


def test_fit_only_apply_sequence_never_compares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_fit_only(tmp_path, monkeypatch)
    calls: list[object] = []
    _stub_apply_publishers(monkeypatch, request, calls)

    dry = apply_approval.apply_geometry_review_approval(
        request,
        palette_repo=tmp_path / "palette",
        scratch_root=tmp_path / "scratch",
        apply=False,
    )
    assert dry["status"] == "dry_run_validated_prepublication"
    assert calls == []

    result = apply_approval.apply_geometry_review_approval(
        request,
        palette_repo=tmp_path / "palette",
        scratch_root=tmp_path / "scratch",
        apply=True,
    )

    names = [c if isinstance(c, str) else c[0] for c in calls]
    assert names == ["candidate", "selection_plan", "selection", "gate_plan", "gate"]
    selection_kwargs = calls[1][1]
    proof = request.payload["identity"]["evidence"]["acquisition_candidate_absence"]
    assert "comparison_run" not in selection_kwargs
    assert selection_kwargs["candidate_run"] == "arena-geometry-palette-fit-only"
    assert selection_kwargs["decision_source"] == "manual_review"
    assert selection_kwargs["acquisition_candidate_absence"] == {
        "status": "no_rig_registered_dish",
        "recording_geometry_contract_sha256": proof["recording_geometry_contract"]["sha256"],
    }
    assert "margin_mm" not in calls[3][1]
    assert result["status"] == "complete"
    assert result["acquisition_basis"] == "palette_fit_only"
    assert result["comparison_run"] is None
    assert result["acquisition_candidate_run"] is None
    assert "comparison_publication" not in result
    assert result["raw_detections_mutated"] is False


def test_fit_only_apply_refuses_when_absence_changed_after_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _build_fit_only(tmp_path, monkeypatch)
    calls: list[object] = []
    _stub_apply_publishers(monkeypatch, request, calls)
    frozen = request.payload["identity"]["evidence"]["acquisition_candidate_absence"]
    monkeypatch.setattr(
        apply_approval,
        "acquisition_candidate_absence_proof",
        lambda *_a, **_k: {**frozen, "camera_serial": "changed"},
    )

    with pytest.raises(approval.GeometryReviewApprovalError, match="absence changed"):
        apply_approval.apply_geometry_review_approval(
            request,
            palette_repo=tmp_path / "palette",
            scratch_root=tmp_path / "scratch",
            apply=True,
        )
    assert calls == ["candidate"]


def test_fit_only_workflow_keeps_the_job_list_and_records_its_basis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "compared").mkdir()
    compared = _build_request(tmp_path / "compared", monkeypatch)
    compared_plan = build_geometry_review_approval_workflow(
        compared,
        request_path=tmp_path / "compared.json",
        palette_repo=tmp_path / "palette-deployment",
        run_root=tmp_path / "operations" / compared.request_id,
    )
    request = _build_fit_only(tmp_path, monkeypatch)
    plan = build_geometry_review_approval_workflow(
        request,
        request_path=tmp_path / "request.json",
        palette_repo=tmp_path / "palette-deployment",
        run_root=tmp_path / "operations" / request.request_id,
    )

    stages = [job.metadata["stage"] for job in plan.workflow.topological_jobs()]
    assert stages == [
        job.metadata["stage"] for job in compared_plan.workflow.topological_jobs()
    ]
    assert stages == [
        "geometry_review_approval_publication",
        "detect_quality",
        "detect_refine",
        "geometry_review_registry_refresh",
    ]
    refine_command = " ".join(plan.workflow.topological_jobs()[2].command)
    assert "manual_review_only_v1" in refine_command
    assert request.gate_run in refine_command
    assert plan.workflow.metadata["approval_basis"] == "palette_fit_only"
    assert plan.workflow.metadata["selected_candidate_kind"] == "palette"
    assert "approval_basis" not in compared_plan.workflow.metadata
    assert "registered_gate_margin_mm" not in plan.workflow.metadata


_CLI_BASE = [
    "--registry", "r.sqlite",
    "--dataset-id", "d",
    "--recording-id", "rec",
    "--analysis-zarr", "a.zarr",
    "--fit-review-run", "fit",
    "--source-detection-group", "detect_runs/raw-1",
    "--reviewer", "operator",
    "--reviewed-at-utc", "2026-12-20T12:00:00Z",
    "--decision-reason", "reviewed",
    "--palette-repo", "repo",
    "--approval-root", "ops",
]


def test_submit_cli_adds_fit_only_without_loosening_existing_choices(
    capsys: pytest.CaptureFixture[str],
) -> None:
    compared = [
        "--acquisition-candidate-run", "acquisition-1",
        "--semantic-compatibility", "same_feature_confirmed",
    ]
    for select in ("palette", "acquisition"):
        args = submit_approval._parse_args([*_CLI_BASE, "--select", select, *compared])
        assert submit_approval.SELECT_CHOICES[args.select] == select
        for missing in (compared[:2], compared[2:]):
            with pytest.raises(SystemExit):
                submit_approval._parse_args([*_CLI_BASE, "--select", select, *missing])
            assert "the following arguments are required" in capsys.readouterr().err

    args = submit_approval._parse_args([*_CLI_BASE, "--select", "palette-fit-only"])
    assert submit_approval.SELECT_CHOICES[args.select] == "palette_fit_only"
    assert args.acquisition_candidate_run is None
    assert args.semantic_compatibility is None
    for extra in (compared[:2], compared[2:]):
        with pytest.raises(SystemExit):
            submit_approval._parse_args(
                [*_CLI_BASE, "--select", "palette-fit-only", *extra]
            )
        assert "not allowed with --select palette-fit-only" in capsys.readouterr().err


def test_fit_only_happy_path_publishes_selection_v3_and_a_consumable_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real analysis Zarr from request to gate consumption.

    Real: the dishless recording contract, the absence scan, the Palette
    candidate plan/publication, selection v3 publication, gate publication
    and the downstream consumption validator. Stubbed as in the neighbouring
    unit tests: the persisted pixel-frame/acquisition-camera authority
    loaders, the fit-review evidence loaders, the canonical detection
    manifest/dimension authority, the detection binding, git and the
    registry precondition.
    """

    import zarr

    from fisheye.analysis_workflows.materializers import (
        registered_detection_gate as gate,
    )
    from fisheye.shared.zarr_helpers import (
        consolidate_metadata_capture_expected_warnings,
    )
    from fisheye.shared.zarr_io import open_zarr_root
    from tests.unit.fisheye.test_arena_geometry_candidates import (
        _GOLDEN_FIT_REVIEW_RUN,
        _NO_ROOT_ARENA,
        _single_video_archive,
        _stub_embedded_fit_review,
    )
    from tests.unit.fisheye.test_arena_geometry_selection_gate import (
        _write_pixel_bound_detection_source,
    )
    from tests.unit.fisheye.test_recording_geometry import (
        write_dishless_recording_bundle,
    )

    _stub_embedded_fit_review(monkeypatch, tmp_path)
    archive = _single_video_archive(tmp_path, monkeypatch, root_arena=_NO_ROOT_ARENA)
    recording = archive.parent.parent
    contract_sha = write_dishless_recording_bundle(recording)
    video = recording / "Cam2010093_test.mp4"
    video.touch()
    zarr.open_group(str(archive), mode="a").attrs.update(
        {
            "recording_id": "recording-1",
            "recording_path": str(recording),
            "experiment_setup": {"expected_subject_count": 1},
        }
    )
    source_path = _write_pixel_bound_detection_source(archive)
    # A published archive carries consolidated metadata; the request builder
    # reads through it, the absence scan and revalidation read past it.
    consolidate_metadata_capture_expected_warnings(archive)
    monkeypatch.setattr(
        gate,
        "require_active_coordinate_canonical_detection",
        lambda root, *, group_path, **_k: root[group_path].attrs["run_manifest"],
    )
    monkeypatch.setattr(
        gate,
        "canonical_detection_dimensions_from_manifest",
        lambda _manifest: CanonicalDetectionDimensions(
            n_frames=10, n_instances=3, source_width=640, source_height=480
        ),
    )
    monkeypatch.setattr(
        approval,
        "_fit_review_binding",
        lambda _root, run: {
            "run_name": run,
            "review_record_sha256": "9" * 64,
            "camera_serial": "2010093",
            "frame_count": 10,
            "video_path": str(video),
        },
    )
    detection = {
        "group_path": source_path,
        "run_name": source_path.split("/")[-1],
        "row_count": 3,
        "frame_count": 10,
        "source_video_width": 640,
        "source_video_height": 480,
        "canonical_run_manifest_payload_digest": "f" * 64,
        "binding_sha256": "3" * 64,
    }
    for module in (approval, apply_approval):
        monkeypatch.setattr(
            module, "detection_source_binding", lambda _root, _path: dict(detection)
        )

    request = approval.build_geometry_review_approval_request(
        registry_path=tmp_path / "registry.sqlite",
        dataset_id="dataset-1",
        recording_id="recording-1",
        analysis_zarr=archive,
        fit_review_run=_GOLDEN_FIT_REVIEW_RUN,
        acquisition_candidate_run=None,
        source_detection_group_path=source_path,
        selected_candidate_kind="palette_fit_only",
        semantic_compatibility=None,
        reviewer="reviewer@example.org",
        reviewed_at_utc="2026-12-20T12:00:00Z",
        decision_reason="No rig dish; the Palette fit follows the inner rim.",
        palette_commit="a" * 40,
    )
    assert request.payload["identity"]["dataset"]["arena_id"] == "arena_1"

    def _never(*_a: object, **_k: object) -> None:
        raise AssertionError("fit-only approval must not build or publish a comparison")

    monkeypatch.setattr(apply_approval, "_git_commit", lambda _repo: "a" * 40)
    monkeypatch.setattr(
        apply_approval, "verify_geometry_review_registry_precondition", lambda _r: None
    )
    monkeypatch.setattr(apply_approval, "build_arena_geometry_comparison_plan", _never)
    monkeypatch.setattr(apply_approval, "publish_arena_geometry_comparison", _never)

    result = apply_approval.apply_geometry_review_approval(
        request,
        palette_repo=tmp_path / "palette",
        scratch_root=tmp_path / "scratch",
        apply=True,
    )

    assert result["status"] == "complete"
    root = open_zarr_root(archive, mode="r", use_consolidated=False)
    assert "analysis/arena_geometry_comparisons" not in root
    selection_attrs = dict(
        root[f"analysis/arena_geometry_selection/{result['selection_run']}"].attrs
    )
    record = selection_attrs["selection_record"]
    assert record["schema_version"] == 3
    assert record["decision"]["comparison_binding"] is None
    assert record["decision"]["acquisition_candidate_absence"] == {
        "status": "no_rig_registered_dish",
        "recording_geometry_contract_sha256": contract_sha,
    }
    assert record["selected_candidate"]["arena_binding"] == {
        "rig_id": "omnifin0",
        "canvas_name": "shadow",
        "arena_id": "arena_1",
        "camera_serial": "2010093",
    }
    consumed = gate.validate_registered_detection_gate_consumption(
        archive,
        source_group_path=source_path,
        gate_run=result["gate_run"],
        expected_instance_keys=np.asarray([10, 20, 30], dtype=np.uint64),
        require_modern_operational_selection=True,
    )
    assert consumed["source_detection_group_path"] == source_path

    # Re-applying the same frozen request is idempotent.
    again = apply_approval.apply_geometry_review_approval(
        request,
        palette_repo=tmp_path / "palette",
        scratch_root=tmp_path / "scratch-2",
        apply=True,
    )
    assert again["selection_run"] == result["selection_run"]
    assert again["gate_run"] == result["gate_run"]
