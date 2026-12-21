from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fisheye.cluster import clipped_inference as workflow
from fisheye.cluster import (
    clipped_inference_detect_quality_recovery as quality_recovery,
)
from fisheye.cluster import clipped_inference_import_recovery as import_recovery
from fisheye.cluster import clipped_inference_keypoint_recovery as recovery
from fisheye.cluster import refined_subject_mask_encoded_chunk_canary as encoded_canary
from fisheye.cluster.clipped_detection import (
    DetectionFragmentInputs,
    DetectionModelSpec,
    DetectionWorkUnitSpec,
    RawDetectionFragmentInputs,
    RawDetectionWorkUnitSpec,
    build_detection_fragment,
    build_raw_detection_fragment,
    compose_detection_workflow,
)
from fisheye.cluster.clipped_inference_cleanup import cleanup
from fisheye.cluster.clipped_inference import assignment_keypoint_binding
from fisheye.cluster.clipped_inference_validate import (
    REPORT_SCHEMA as VALIDATION_REPORT_SCHEMA,
    _cache_manifest_report,
    _cache_validation_mode,
    _instance_keys,
    _refined_instance_keys,
    _refined_clip_component_presence,
    _require_exact_instance_key_order,
    _require_exact_vector,
    _validate_run_frame_counts,
)
from fisheye.cluster.recording_layout import (
    clipped_recording_target,
    whole_video_recording_target,
)
from fisheye.shared.flat_roi_cache import FLAT_ROI_CACHE_LAYOUT, FLAT_ROI_CACHE_SCHEMA
from fisheye.shared.model_input_transform import resolve_model_input_transform
from fisheye.shared.pose_model_input_contract import PoseModelInputRuntimePlan


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_refined_detection_identity_uses_instances_subgroup() -> None:
    run = {
        "instance_key": np.asarray([999], dtype=np.uint64),
        "instances": {"instance_key": np.asarray([10, 11], dtype=np.uint64)},
    }

    report = _refined_instance_keys(run, label="refined_detect_runs/example")

    assert report == {"row_count": 2, "unique_count": 2, "dtype": "uint64"}


def test_clipped_validator_requires_exact_identity_order() -> None:
    with pytest.raises(RuntimeError, match="canonical lineage at row 0"):
        _require_exact_vector(
            np.asarray([11, 10], dtype=np.uint64),
            np.asarray([10, 11], dtype=np.uint64),
            label="refined_subject_masks/instance_key",
            dtype=np.uint64,
        )


def test_clipped_validator_resolves_canonical_and_historical_assignment() -> None:
    assert assignment_keypoint_binding(
        {
            "keypoint_run": "canonical",
            "assignment_keypoint_group": "keypoints_runs",
            "assignment_keypoints_run": "canonical",
        }
    ) == ("keypoints_runs", "canonical")
    assert assignment_keypoint_binding(
        {"keypoint_run": "canonical", "refined_keypoint_run": "historical"}
    ) == ("refined_keypoints_runs", "historical")

    with pytest.raises(RuntimeError, match="does not match keypoint_run"):
        assignment_keypoint_binding(
            {
                "keypoint_run": "canonical",
                "assignment_keypoint_group": "keypoints_runs",
                "assignment_keypoints_run": "wrong",
            }
        )


def test_clipped_validator_rejects_equal_sized_unrelated_identity_rowsets() -> None:
    with pytest.raises(RuntimeError, match="first mismatch at row 1"):
        _require_exact_instance_key_order(
            np.asarray([10, 99, 30], dtype=np.uint64),
            np.asarray([10, 20, 30], dtype=np.uint64),
            label="raw subject-mask shard",
        )


def test_cache_manifest_report_reads_canonical_instance_keys(tmp_path: Path) -> None:
    archive = tmp_path / "recording_analysis.zarr"
    archive.mkdir()
    manifest_path = tmp_path / "cache.json"
    payload_path = tmp_path / "cache.bin"
    row_path = tmp_path / "cache.rows.parquet"
    payload_path.write_bytes(bytes(12))
    pq.write_table(
        pa.table({"instance_key": pa.array([10, 20, 30], type=pa.uint64())}),
        row_path,
    )
    _write_json(
        manifest_path,
        {
            "schema": FLAT_ROI_CACHE_SCHEMA,
            "layout": FLAT_ROI_CACHE_LAYOUT,
            "cache_complete": True,
            "source": {
                "archive_path": str(archive),
                "collection_id": "collection_001",
                "selection": {"clip_ids": ["clip_000001"]},
            },
            "array": {
                "shape": [3, 2, 2],
                "bin_path": payload_path.name,
            },
            "row_index": {
                "path": row_path.name,
                "row_count": 3,
                "columns": ["instance_key"],
            },
        },
    )

    report, keys = _cache_manifest_report(
        manifest_path,
        zarr_path=archive.resolve(),
        collection_id="collection_001",
        clip_id="clip_000001",
    )

    assert report["instance_key"]["unique_count"] == 3
    np.testing.assert_array_equal(keys, np.asarray([10, 20, 30], dtype=np.uint64))


def test_clipped_validator_requires_recording_wide_exact_frame_counts() -> None:
    run = {
        "frame_indices": np.asarray([0, 2, 2, 4], dtype=np.int64),
        "frame_counts": np.asarray([1, 0, 2, 0, 1, 0], dtype=np.int32),
    }
    expected = np.asarray([1, 0, 2, 0, 1, 0], dtype=np.int64)

    report, observed = _validate_run_frame_counts(
        run,
        label="refined_subject_masks/example",
        expected_row_count=4,
        expected_counts=expected,
    )

    assert report["frame_count"] == 6
    assert report["sum"] == 4
    assert report["exact_bincount_match"] is True
    np.testing.assert_array_equal(observed, expected)

    run["frame_counts"] = np.asarray([1, 0, 2, 0, 0, 1], dtype=np.int32)
    with pytest.raises(RuntimeError, match="first mismatch at frame 4"):
        _validate_run_frame_counts(
            run,
            label="refined_subject_masks/example",
            expected_row_count=4,
            expected_counts=expected,
        )


def test_clipped_validator_post_cleanup_mode_requires_all_caches_absent() -> None:
    assert (
        _cache_validation_mode(cleaned_cache_count=0, clip_count=22) == "live_payloads"
    )
    assert _cache_validation_mode(cleaned_cache_count=22, clip_count=22) == (
        "post_cleanup_all_absent"
    )
    with pytest.raises(RuntimeError, match="partial cache set"):
        _cache_validation_mode(cleaned_cache_count=3, clip_count=22)


def test_clipped_validator_reports_required_refined_components_per_clip() -> None:
    class SlashGroup(dict):
        def get(self, key, default=None):  # noqa: ANN001, ANN201
            node = self
            for part in str(key).split("/"):
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return node

    run = SlashGroup(
        {
            "metrics": {
                "mask_present": np.asarray(
                    [
                        [True, True, True, False],
                        [True, True, True, False],
                        [True, True, True, True],
                        [True, True, True, True],
                    ],
                    dtype=bool,
                )
            }
        }
    )
    clips = [
        {"clip_id": "clip_000000", "crop_row_start": 0, "crop_row_stop": 2},
        {"clip_id": "clip_000001", "crop_row_start": 2, "crop_row_stop": 4},
    ]
    raw_reports = [
        {"clip_id": clip["clip_id"], "instance_key": {"row_count": 2}} for clip in clips
    ]
    schema = {
        "schema_id": "subject_v1_lr",
        "labels": ["subject_body", "eye_left", "eye_right", "swim_bladder"],
        "required_labels": [
            "subject_body",
            "eye_left",
            "eye_right",
            "swim_bladder",
        ],
    }

    reports = _refined_clip_component_presence(
        run,
        clips=clips,
        raw_mask_reports=raw_reports,
        component_schema=schema,
    )

    assert reports[0]["component_presence_policy"]["missing_required_components"] == [
        "swim_bladder"
    ]
    assert reports[0]["component_completeness"]["status"] == "failed"
    assert reports[0]["component_completeness"]["publication_blocking"] is False
    assert reports[1]["component_completeness"]["status"] == "passed"


def _target(
    tmp_path: Path,
    name: str = "sleepyfish_cam2010093",
    *,
    finalized_refined_detect_run: str | None = None,
) -> workflow.CampaignTarget:
    recording = tmp_path / "recordings" / name
    zarr = recording / "zarr" / f"{name}_analysis.zarr"
    _write_json(recording / "recording_clip_index.json", {"clips": []})
    _write_json(
        zarr / "zarr.json", {"zarr_format": 3, "node_type": "group", "attributes": {}}
    )
    return workflow.CampaignTarget(
        target_id=name,
        recording_id=f"{name}:zfixture",
        recording_dir=recording,
        analysis_zarr=zarr,
        finalized_refined_detect_run=finalized_refined_detect_run,
    )


def test_active_arena_geometry_selection_requires_matching_complete_selectors(
    tmp_path: Path,
) -> None:
    zarr = tmp_path / "analysis.zarr"
    parent = zarr / "analysis" / "arena_geometry_selection"
    selection = "arena_geometry_selection_fixture"
    _write_json(
        parent / "zarr.json",
        {"attributes": {"latest": selection, "latest_complete": selection}},
    )
    _write_json(
        parent / selection / "zarr.json",
        {
            "attributes": {
                "schema_id": "palette.arena_geometry_selection_run",
                "selection_id": selection,
            }
        },
    )

    assert workflow._active_arena_geometry_selection(zarr) == selection

    _write_json(
        parent / "zarr.json",
        {
            "attributes": {
                "latest": "arena_geometry_selection_unpublished",
                "latest_complete": selection,
            }
        },
    )
    with pytest.raises(ValueError, match="active complete selection"):
        workflow._active_arena_geometry_selection(zarr)


def test_full_scope_still_requires_downstream_model_identifiers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="subject_mask_run_id"):
        workflow.build_plan(
            targets=(_target(tmp_path),),
            run_label="full_missing_models",
            repo=tmp_path / "repo",
            registry_path=tmp_path / "registry.sqlite",
            run_root=tmp_path / "run",
            detection_set_id="detect_set",
            detection_run_id="detect_run",
        )


def _detection_plan(
    target: workflow.CampaignTarget, workflow_id: str, *, work_unit_count: int = 22
) -> dict[str, object]:
    work_units = []
    for index in range(work_unit_count):
        clip_id = f"clip_{index:06d}"
        camera = target.target_id.removeprefix("sleepyfish_cam")
        detect = f"detect_{workflow_id}_{clip_id}"
        refined = f"refined_detect_{workflow_id}_{clip_id}"
        work_units.append(
            {
                "clip_id": clip_id,
                "clip_index": index,
                "camera_serial": camera,
                "work_unit_id": f"{target.target_id}_{clip_id}",
                "source": {
                    "video_path": str(target.recording_dir / "clips" / f"{clip_id}.mp4")
                },
                "run_names": {
                    "detect": detect,
                    "detect_quality": f"quality_{workflow_id}_{clip_id}",
                    "refined_detect": refined,
                },
                "zarr_paths": {
                    "detection_artifact_family_path": f"clips/{clip_id}/cameras/{camera}/detection_artifact_runs",
                    "detection_artifact_target_group_path": f"clips/{clip_id}/cameras/{camera}/detection_artifact_runs/{detect}",
                    "detect_family_path": f"clips/{clip_id}/cameras/{camera}/detect_runs",
                    "detect_target_group_path": f"clips/{clip_id}/cameras/{camera}/detect_runs/{detect}",
                    "refined_group_path": f"clips/{clip_id}/cameras/{camera}/refined_detect_runs/{refined}",
                },
                "commands": {},
            }
        )
    return {"work_unit_count": work_unit_count, "work_units": work_units}


def _build_fixture_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    resume_existing_detections: bool = False,
    encoded_mask_packages: bool = False,
    target_count: int = 1,
    max_active_targets: int = 3,
    subject_mask_publication_profile: str = (
        workflow.SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED
    ),
    work_unit_count: int = 22,
    frame_index_work_unit_count: int | None = None,
    registered_gate_requirement: str = "off",
    registered_gate_run: str | None = None,
    workflow_scope: str = workflow.WORKFLOW_SCOPE_FULL,
    keypoint_publication_profile: str = (
        workflow.COMPATIBILITY_KEYPOINT_SHARD_AGGREGATE_PROFILE
    ),
    cleanup_nrs_after_success: bool = True,
) -> workflow.ClippedInferencePlan:
    indexed_work_unit_count = (
        work_unit_count
        if frame_index_work_unit_count is None
        else frame_index_work_unit_count
    )
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "py").write_text("#!/bin/sh\n", encoding="utf-8")
    (repo / "configs" / "fisheye").mkdir(parents=True)
    (repo / "configs" / "fisheye" / "yolo_detect_config.yaml").write_text(
        "{}\n", encoding="utf-8"
    )
    (repo / "configs" / "fisheye" / "default.yaml").write_text("{}\n", encoding="utf-8")
    targets = tuple(
        _target(
            tmp_path,
            f"sleepyfish_cam{2010093 + index}",
            finalized_refined_detect_run=(
                f"finalized_refined_cam{2010093 + index}"
                if workflow_scope == workflow.WORKFLOW_SCOPE_DOWNSTREAM
                else None
            ),
        )
        for index in range(target_count)
    )
    targets_by_recording = {
        target.recording_dir.resolve(): target for target in targets
    }
    model = tmp_path / "models" / "model.pt"
    model.parent.mkdir()
    model.write_bytes(b"model")
    pose_model_input_contract_path = tmp_path / "models" / "pose_input_contract.json"
    pose_model_input_contract_path.write_text("{}\n", encoding="utf-8")
    detect_binding = workflow.ModelBinding(
        "detect", "detect_set", "detect_run", model, "d" * 64
    )
    subject_binding = workflow.ModelBinding(
        "subject_masks", "mask_set", "mask_run", model, "m" * 64
    )

    monkeypatch.setattr(
        workflow, "validate_registered_analysis_zarr", lambda **_kwargs: None
    )
    monkeypatch.setattr(
        workflow, "_resolve_ranked_binding", lambda **_kwargs: detect_binding
    )
    monkeypatch.setattr(
        workflow, "_resolve_subject_binding", lambda **_kwargs: subject_binding
    )
    monkeypatch.setattr(workflow, "_verify_binding", lambda _binding: None)
    monkeypatch.setattr(
        workflow,
        "_resolve_pose_schema_binding_document",
        lambda **_kwargs: {
            "schema_id": "palette.pose_model_schema_binding",
            "schema_version": 1,
            "binding_sha256": "b" * 64,
            "pose_schema": {
                "keypoint_labels": [
                    "swim_bladder",
                    "eye_left",
                    "eye_right",
                    "snout_tip",
                    "tail_tip",
                ],
                "edges": [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [0, 4]],
            },
        },
    )
    model_input_runtime = PoseModelInputRuntimePlan(
        transform=resolve_model_input_transform(
            (512, 512), mode="identity", model_hw=(512, 512)
        ),
        network_shape_hw=(256, 256),
        model_stride=32,
        input_mode="numpy-list",
        profile_id="fixture_pose_runtime_v1",
        classification="training_source_geometry_exact",
        contract_path=pose_model_input_contract_path,
        contract_sha256="a" * 64,
        contract_payload_digest="b" * 64,
    )
    model_input_contract = SimpleNamespace(
        training_source_shape_hw=(512, 512),
        document={
            "schema_id": "palette.pose_model_input_contract",
            "schema_version": 1,
            "payload_digest": "b" * 64,
            "payload": {"fixture": True},
        },
        plan_for_native_shape=lambda _shape: model_input_runtime,
        to_json=lambda: {
            "path": str(pose_model_input_contract_path),
            "sha256": "a" * 64,
            "payload_digest": "b" * 64,
        },
    )
    monkeypatch.setattr(
        workflow,
        "load_pose_model_input_contract",
        lambda *_args, **_kwargs: model_input_contract,
    )
    monkeypatch.setattr(workflow, "_repo_commit", lambda _repo: "c" * 40)
    monkeypatch.setattr(
        workflow,
        "_active_arena_geometry_selection",
        lambda _zarr: "arena_geometry_selection_fixture",
    )
    monkeypatch.setattr(
        workflow,
        "load_native_archive_authority",
        lambda target: SimpleNamespace(
            recording_identity=target.recording_id,
            camera_serial=target.target_id.removeprefix("sleepyfish_cam"),
            n_frames=indexed_work_unit_count * 100,
            source_width=4512,
            source_height=4512,
            frame=SimpleNamespace(record_ref="/frame", record_sha256="f" * 64),
            pixel=SimpleNamespace(record_ref="/pixel", record_sha256="p" * 64),
            to_json=lambda: {
                "recording_identity": target.recording_id,
                "camera_serial": target.target_id.removeprefix("sleepyfish_cam"),
                "n_frames": indexed_work_unit_count * 100,
                "source_width": 4512,
                "source_height": 4512,
            },
        ),
    )
    # This fixture fakes the acquisition authority; resolve the indexes at the
    # legacy root, as the planner did before layout-neutral resolution. Real
    # sealed-record resolution is covered in test_clipped_inference_index_layout.
    monkeypatch.setattr(
        workflow,
        "resolve_clipped_recording_indexes",
        lambda target, *, recording_dir: SimpleNamespace(
            recording_clip_index=recording_dir / "recording_clip_index.json",
            recording_frame_index=recording_dir / "recording_frame_index.parquet",
            basis="location_probe",
            collection=None,
        ),
    )
    monkeypatch.setattr(
        workflow,
        "validate_recording_frame_index",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        workflow,
        "recording_frame_work_unit_intervals",
        lambda *_args, **_kwargs: {
            (index, f"clip_{index:06d}"): (index * 100, (index + 1) * 100)
            for index in range(indexed_work_unit_count)
        },
    )
    monkeypatch.setattr(
        workflow,
        "resolve_pose_model_binding",
        lambda **_kwargs: SimpleNamespace(
            set_id="pose_set",
            run_id="pose_run",
            model_path=model,
            model_sha256="p" * 64,
        ),
    )
    monkeypatch.setattr(
        workflow,
        "build_detection_plan",
        lambda recording_dir, **kwargs: _detection_plan(
            targets_by_recording[Path(recording_dir).resolve()],
            str(kwargs["workflow_id"]),
            work_unit_count=work_unit_count,
        ),
    )
    if workflow_scope == workflow.WORKFLOW_SCOPE_DOWNSTREAM:
        monkeypatch.setattr(
            workflow,
            "_clipped_layout_work_units",
            lambda target, **_kwargs: list(
                _detection_plan(
                    target,
                    "downstream_layout",
                    work_unit_count=work_unit_count,
                )["work_units"]
            ),
        )
        monkeypatch.setattr(
            workflow,
            "_refined_clip_crop_row_intervals",
            lambda **_kwargs: {
                (index, f"clip_{index:06d}"): (index * 100, (index + 1) * 100)
                for index in range(work_unit_count)
            },
        )
    if resume_existing_detections:
        monkeypatch.setattr(
            workflow,
            "_validate_existing_detection_for_resume",
            lambda **kwargs: {
                "status": "ok",
                "clip_id": str(kwargs["clip"]["clip_id"]),
                "target_group_path": str(kwargs["clip"]["detect_group_path"]),
            },
        )
    return workflow.build_plan(
        targets=targets,
        run_label="sleepyfish_full_20260714",
        repo=repo,
        registry_path=tmp_path / "registry.sqlite",
        run_root=tmp_path / "run",
        detection_set_id="detect_set",
        detection_run_id="detect_run",
        workflow_scope=workflow_scope,
        pose_set_id="pose_set",
        pose_run_id="pose_run",
        pose_model_input_contract_path=pose_model_input_contract_path,
        subject_mask_set_id="mask_set",
        subject_mask_run_id="mask_run",
        cache_root=tmp_path / "cache_root",
        package_root=tmp_path / "package_root",
        resume_existing_detections=resume_existing_detections,
        encoded_mask_packages=encoded_mask_packages,
        max_active_targets=max_active_targets,
        subject_mask_publication_profile=subject_mask_publication_profile,
        keypoint_publication_profile=keypoint_publication_profile,
        registered_gate_requirement=registered_gate_requirement,
        registered_gate_run=registered_gate_run,
        cleanup_nrs_after_success=cleanup_nrs_after_success,
    )


def test_full_clipped_plan_defaults_to_strict_v2_and_fails_closed_before_io(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="fails closed.*finalize_keypoint_shards"):
        workflow.build_plan(
            targets=(_target(tmp_path),),
            run_label="strict_v2_default",
            repo=tmp_path / "repo",
            registry_path=tmp_path / "registry.sqlite",
            run_root=tmp_path / "run",
            detection_set_id="detect_set",
            detection_run_id="detect_run",
            pose_set_id="pose_set",
            pose_run_id="pose_run",
            subject_mask_set_id="mask_set",
            subject_mask_run_id="mask_run",
        )


def test_canonical_keypoint_scope_uses_strict_v2_without_ordinary_finalizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        workflow_scope=workflow.WORKFLOW_SCOPE_KEYPOINTS,
        keypoint_publication_profile=workflow.STRICT_V2_KEYPOINT_PUBLICATION_PROFILE,
        work_unit_count=2,
    )
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    rendered_commands = "\n".join(" ".join(job.command) for job in jobs.values())

    assert plan.workflow_scope == workflow.WORKFLOW_SCOPE_KEYPOINTS
    assert plan.cleanup_nrs_after_success is False
    assert "nrs_cleanup" not in jobs
    assert plan.keypoint_publication_profile == (
        workflow.STRICT_V2_KEYPOINT_PUBLICATION_PROFILE
    )
    assert plan.keypoint_pose_schema_binding is not None
    assert plan.keypoint_preprocessing_manifest is not None
    assert "fisheye.utils.finalize_keypoint_shards" not in rendered_commands
    assert "fisheye.utils.finalize_clipped_keypoint_v2_bundle" in rendered_commands
    assert "fisheye.utils.create_clipped_collection_proxy_crop_run" not in (
        rendered_commands
    )
    assert f"subject_masks_array:{target_safe}" not in jobs
    assert f"keypoint_finalize:{target_safe}" not in jobs
    assert f"proxy:{target_safe}" not in jobs

    crop_job = jobs[f"recording_crop_v2_finalize:{target_safe}"]
    crop_command = " ".join(crop_job.command)
    assert "fisheye.utils.publish_crop_geometry_candidate" in crop_command
    assert "--roi-width 512" in crop_command
    assert "--roi-height 512" in crop_command
    package_array = jobs[f"keypoint_pixel_packages:{target_safe}"]
    package_task = next(iter(_execution_tasks(package_array).values()))
    assert "fisheye.utils.build_crop_pixel_work_package" in package_task.command
    assert "--bind-clipped-cache-to-crop-geometry" in package_task.command
    assert "--roi-cache-manifest" in package_task.command

    keypoint_array = jobs[f"keypoints_array:{target_safe}"]
    keypoint_task = next(iter(_execution_tasks(keypoint_array).values()))
    assert "--roi-work-package-manifest" in keypoint_task.command
    assert "--roi-cache-manifest" not in keypoint_task.command
    assert "--coordinate-contract-mode" in keypoint_task.command
    mode_index = keypoint_task.command.index("--coordinate-contract-mode")
    assert keypoint_task.command[mode_index + 1] == "legacy_noncanonical"
    imgsz_index = keypoint_task.command.index("--imgsz")
    model_size_index = keypoint_task.command.index("--model-input-size")
    assert keypoint_task.command[imgsz_index + 1] == "256"
    assert keypoint_task.command[model_size_index + 1] == "512"

    fragments = {
        fragment["fragment_id"]: fragment
        for fragment in plan.lsf_workflow.to_json()["metadata"]["fragments"]
    }
    strict_fragment = fragments[f"keypoint_v2_finalization:{target_safe}"]
    assert target["canonical_crop_geometry"]["crop_artifact_key"] in (
        strict_fragment["requires"]
    )
    assert plan.lsf_workflow.metadata["ordinary_shard_finalizer_permitted"] is False

    workflow.materialize_plan_bundle(plan)
    pose_path = plan.run_root / "contracts" / "keypoint_pose_schema_binding.json"
    preprocessing_path = plan.run_root / "contracts" / "keypoint_preprocessing.json"
    model_input_contract_path = (
        plan.run_root / "contracts" / "pose_model_input_contract.json"
    )
    assert json.loads(pose_path.read_text(encoding="utf-8")) == dict(
        plan.keypoint_pose_schema_binding
    )
    assert json.loads(preprocessing_path.read_text(encoding="utf-8")) == dict(
        plan.keypoint_preprocessing_manifest
    )
    assert json.loads(model_input_contract_path.read_text(encoding="utf-8")) == dict(
        plan.keypoint_model_input_contract_document
    )


def _execution_tasks(job: object) -> dict[str, object]:
    group = getattr(job, "execution_group", None)
    assert group is not None
    return {task.task_key: task for task in group.tasks}


def test_detection_work_units_allow_single_indexed_clip() -> None:
    work_unit = {"clip_index": 0, "clip_id": "only_clip"}

    ordered = workflow._order_detection_work_units_by_recording_frame(
        target_id="one_clip",
        work_units=(work_unit,),
        frame_intervals={(0, "only_clip"): (0, 100)},
    )

    assert ordered == [work_unit]


def test_downstream_clip_rows_bind_finalized_recording_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(
        tmp_path,
        finalized_refined_detect_run="finalized_refined_v1",
    )
    instances = {
        "frame_indices": np.asarray([0, 1, 2, 3], dtype=np.int32),
        "source_acquisition_frame_index": np.asarray([0, 1, 2, 3], dtype=np.int64),
    }
    bound = SimpleNamespace(
        run_id="finalized_refined_v1",
        run_group=SimpleNamespace(
            attrs={
                "status": "complete",
                "finalized_recording_authority": True,
                "immutable_snapshot": True,
                "registered_detection_gate_requirement": "required",
                "registered_detection_gate": {
                    "status": "applied",
                    "applied": True,
                    "ordered_instance_key_coverage_exact": True,
                },
            }
        ),
        instances_group=instances,
    )
    monkeypatch.setattr(
        workflow,
        "bind_refined_detection_crop_source",
        lambda *_args, **_kwargs: bound,
    )

    intervals = workflow._refined_clip_crop_row_intervals(
        target=target,
        refined_run_name="finalized_refined_v1",
        frame_intervals={
            (0, "clip_000000"): (0, 2),
            (1, "clip_000001"): (2, 4),
        },
    )

    assert intervals == {
        (0, "clip_000000"): (0, 2),
        (1, "clip_000001"): (2, 4),
    }


def test_detection_work_units_require_exact_once_only_index_coverage() -> None:
    intervals = {
        (0, "clip_000000"): (0, 100),
        (1, "clip_000001"): (100, 200),
    }
    with pytest.raises(ValueError, match="exactly cover.*missing"):
        workflow._order_detection_work_units_by_recording_frame(
            target_id="missing_clip",
            work_units=({"clip_index": 0, "clip_id": "clip_000000"},),
            frame_intervals=intervals,
        )
    with pytest.raises(ValueError, match="duplicate"):
        workflow._order_detection_work_units_by_recording_frame(
            target_id="duplicate_clip",
            work_units=(
                {"clip_index": 0, "clip_id": "clip_000000"},
                {"clip_index": 0, "clip_id": "clip_000000"},
            ),
            frame_intervals={(0, "clip_000000"): (0, 100)},
        )


def test_build_plan_supports_degenerate_one_clip_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=1,
    )
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}

    assert [(clip["frame_start"], clip["frame_stop"]) for clip in target["clips"]] == [
        (0, 100)
    ]
    assert len(_execution_tasks(jobs[f"detect_artifact_array:{target_safe}"])) == 1
    assert len(_execution_tasks(jobs[f"detect_refine_bundle:{target_safe}"])) == 1


def test_required_geometry_uses_canonical_refined_collection_without_legacy_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=2,
        registered_gate_requirement="required",
        registered_gate_run="gate_exact_v1",
    )
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    fragments = plan.lsf_workflow.to_json()["metadata"]["fragments"]
    fragment_ids = [fragment["fragment_id"] for fragment in fragments]

    assert f"detection_postprocess:{target_safe}" not in fragment_ids
    assert f"recording_detection_postprocess:{target_safe}" in fragment_ids
    assert f"registered_refined_collection:{target_safe}" in fragment_ids
    assert f"strict_clipped_detection_evidence:{target_safe}" not in fragment_ids
    assert f"clipped_storage_finalization:{target_safe}" not in fragment_ids
    assert f"detect_refine_bundle:{target_safe}" not in jobs
    assert f"detect_quality_source:{target_safe}" not in jobs
    collection = jobs[f"registered_refined_collection:{target_safe}"]
    rendered = " ".join(collection.command)
    assert "finalize_registered_clipped_refined_collection" in rendered
    assert "--registered-gate-requirement required" in rendered
    assert "--registered-gate-run gate_exact_v1" in rendered
    quality = jobs[f"recording_detect_quality:{target_safe}"]
    refine = jobs[f"recording_detect_refine:{target_safe}"]
    assert "--require-active-canonical-source" in quality.command
    assert " ".join(refine.command).count("--require-active-canonical-source") == 2
    cache = jobs[f"cache_array:{target_safe}"]
    assert cache.dependency.upstream_job_keys == (collection.job_key,)
    crop_fragment = next(
        fragment
        for fragment in fragments
        if fragment["fragment_id"] == f"crop_roi_cache:{target_safe}"
    )
    canonical_crop_fragment = next(
        fragment
        for fragment in fragments
        if fragment["fragment_id"] == f"crop_snapshot:{target_safe}"
    )
    assert crop_fragment["requires"] == [f"finalized_refined_detection:{target_safe}"]
    assert canonical_crop_fragment["requires"] == [
        f"finalized_refined_detection:{target_safe}"
    ]
    canonical_crop = jobs[f"crop_snapshot_publish:{target_safe}"]
    assert canonical_crop.dependency.upstream_job_keys == (collection.job_key,)
    assert "--registered-gate-requirement from_source" in " ".join(
        canonical_crop.command
    )
    masks = jobs[f"subject_masks_array:{target_safe}"]
    assert masks.dependency.upstream_job_keys == (
        f"proxy:{target_safe}",
        canonical_crop.job_key,
    )
    assert target["strict_detection_storage"] is None
    assert target["registered_dish_geometry"] == {
        "gate_requirement": "required",
        "selection_run": None,
        "gate_run": "gate_exact_v1",
        "gate_materialization_planned": False,
        "selection_policy_id": "manual_review_only_v1",
    }


def test_build_plan_has_parallel_keypoint_mask_branch_and_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _build_fixture_plan(tmp_path, monkeypatch)
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    clip_id = "clip_000000"

    assert len(plan.lsf_workflow.jobs) == 20
    assert plan.cleanup_nrs_after_success is True
    full_cleanup = jobs["nrs_cleanup"]
    assert full_cleanup.dependency.upstream_job_keys == ("registry_finalize",)
    assert jobs["registry_finalize"].dependency.upstream_job_keys == (
        f"validate:{target_safe}",
    )
    assert (
        "-- scripts/py -m fisheye.cluster.clipped_inference_cleanup "
        f"--plan {tmp_path / 'run' / 'plan.json'} "
        f"--cache-root {tmp_path / 'cache_root'} "
        f"--package-root {tmp_path / 'package_root'} "
        f"--apply --output-json {tmp_path / 'run' / 'cleanup' / 'nrs_cleanup.json'}"
    ) in " ".join(full_cleanup.command)
    keypoint_array = jobs[f"keypoints_array:{target_safe}"]
    subject_mask_array = jobs[f"subject_masks_array:{target_safe}"]
    package_array = jobs[f"mask_package_array:{target_safe}"]
    assert keypoint_array.dependency.upstream_job_keys == (f"proxy:{target_safe}",)
    assert subject_mask_array.dependency.upstream_job_keys == (f"proxy:{target_safe}",)
    assert package_array.dependency.upstream_job_keys == (
        f"subject_masks_array:{target_safe}",
        f"keypoint_finalize:{target_safe}",
    )
    assert f"keypoint_refine:{target_safe}" not in jobs
    compatibility_finalizer = jobs[f"keypoint_finalize:{target_safe}"]
    compatibility_command = " ".join(compatibility_finalizer.command)
    assert "fisheye.utils.finalize_keypoint_shards" in compatibility_command
    assert (
        "--publication-profile compatibility_ordinary_v1"
        in compatibility_command
    )
    assert plan.keypoint_publication_profile == (
        workflow.COMPATIBILITY_KEYPOINT_SHARD_AGGREGATE_PROFILE
    )
    assert f"keypoints:{target_safe}:{clip_id}" in _execution_tasks(keypoint_array)
    assert f"subject_masks:{target_safe}:{clip_id}" in _execution_tasks(
        subject_mask_array
    )
    subject_mask_task = _execution_tasks(subject_mask_array)[
        f"subject_masks:{target_safe}:{clip_id}"
    ]
    subject_mask_command = list(subject_mask_task.command)
    keypoint_command = list(
        _execution_tasks(keypoint_array)[f"keypoints:{target_safe}:{clip_id}"].command
    )
    coordinate_mode = keypoint_command.index("--coordinate-contract-mode") + 1
    assert keypoint_command[coordinate_mode] == "legacy_noncanonical"
    assert "fisheye.cluster.subject_masks.staged_inference" in subject_mask_command
    assert "--geometry-crop-run" in subject_mask_command
    geometry_index = subject_mask_command.index("--geometry-crop-run") + 1
    assert subject_mask_command[geometry_index] == target["geometry_crop_run"]
    assert "--roi-cache-staging-dir" in subject_mask_command
    assert "--worker-receipt-json" in subject_mask_command
    assert any(
        str(path).endswith(f"subject_masks_{target_safe}_{clip_id}.json")
        for path in subject_mask_task.expected_outputs
    )
    assert f"mask_package:{target_safe}:{clip_id}" in _execution_tasks(package_array)
    cache_job = jobs[f"cache_array:{target_safe}"]
    cache_tasks = _execution_tasks(cache_job)
    publish_job = jobs[f"mask_publish:{target_safe}"]
    validation_job = jobs[f"validate:{target_safe}"]
    assert "--run-direct" in cache_tasks[f"cache:{target_safe}:00"].command
    assert "bsub" not in cache_job.command
    assert f"mask_import:{target_safe}" not in jobs
    assert publish_job.dependency.upstream_job_keys == (package_array.job_key,)
    assert publish_job.command.count("--raw-draft-run") == len(target["clips"])
    assert "fisheye.cluster.subject_masks.publish_receipt_composed_bundle" in (
        publish_job.command
    )
    assert publish_job.command.count("--refined-package") == len(target["clips"])
    assert "--producer-commit" in publish_job.command
    assert publish_job.command[
        publish_job.command.index("--package-extract-workers") + 1
    ] == str(workflow.SUBJECT_MASK_PACKAGE_EXTRACT_WORKERS)
    assert publish_job.command[
        publish_job.command.index("--core-physical-unit-workers") + 1
    ] == str(workflow.SUBJECT_MASK_CORE_PHYSICAL_UNIT_WORKERS)
    assert publish_job.command[publish_job.command.index("--copy-backend") + 1] == (
        workflow.SUBJECT_MASK_BUNDLE_COPY_BACKEND
    )
    assert "--cache-run" in publish_job.command
    publish_crop_index = publish_job.command.index("--crop-run") + 1
    assert publish_job.command[publish_crop_index] == target["geometry_crop_run"]
    package_task = _execution_tasks(package_array)[
        f"mask_package:{target_safe}:{clip_id}"
    ]
    assignment_group = package_task.command.index("--assignment-keypoint-group") + 1
    assignment_run = package_task.command.index("--assignment-keypoints-run") + 1
    assert package_task.command[assignment_group] == "keypoints_runs"
    assert package_task.command[assignment_run] == target["keypoint_run"]
    target_crop_index = package_task.command.index("--target-crop-run") + 1
    assert package_task.command[target_crop_index] == target["geometry_crop_run"]
    assert target["assignment_keypoint_group"] == "keypoints_runs"
    assert target["assignment_keypoints_run"] == target["keypoint_run"]
    assert target["keypoint_refinement_mode"] == "canonical_passthrough_v1"
    assert "--publication-evidence-producer-commit" in package_task.command
    validation_mode = package_task.command.index("--mask-rle-validation-mode") + 1
    assert package_task.command[validation_mode] == "full"
    assert "--global-frame-start" in package_task.command
    assert "--global-frame-stop" in package_task.command
    assert validation_job.dependency.upstream_job_keys == (publish_job.job_key,)
    assert all(
        job.command[:2]
        == (
            "env",
            f"PYTHONPATH={plan.repo / 'src'}",
        )
        for job in jobs.values()
    )
    assert all(
        f"PYTHONPATH={plan.repo / 'src'}" in job.command
        and str(plan.repo / "scripts" / "py") in job.command
        for job in jobs.values()
    )
    quality_source = jobs[f"detect_quality_source:{target_safe}"]
    quality = jobs[f"detect_quality:{target_safe}"]
    refine_bundle = jobs[f"detect_refine_bundle:{target_safe}"]
    refine = _execution_tasks(refine_bundle)[f"detect_refine:{target_safe}:{clip_id}"]
    assert quality_source.dependency.upstream_job_keys == (
        f"detect_native_publish:{target_safe}",
    )
    assert quality.dependency.upstream_job_keys == (quality_source.job_key,)
    assert refine_bundle.dependency.upstream_job_keys == (quality.job_key,)
    assert "--quality-group-path" in " ".join(refine.command)
    native_array = jobs[f"detect_artifact_array:{target_safe}"]
    assert native_array.metadata["max_concurrent"] == 8
    assert keypoint_array.metadata["max_concurrent"] == 4
    assert subject_mask_array.metadata["max_concurrent"] == 4
    assert len(_execution_tasks(native_array)) == 22
    assert len(_execution_tasks(refine_bundle)) == 22
    assert len(cache_tasks) == 3
    first_cache_task = cache_tasks[f"cache:{target_safe}:00"]
    max_workers_index = first_cache_task.command.index("--max-workers")
    assert first_cache_task.command[max_workers_index + 1] == "8"
    assert refine_bundle.resources.ncores == 16
    assert refine_bundle.resources.mem_gb == 32
    assert refine_bundle.resources.queue == "short"
    assert refine_bundle.resources.walltime == "1:00"
    assert refine_bundle.resources.span_hosts == 1
    assert "OMP_NUM_THREADS=4" in refine_bundle.command

    fragments = plan.lsf_workflow.to_json()["metadata"]["fragments"]
    assert [fragment["fragment_id"] for fragment in fragments] == [
        f"native_detection:{target_safe}",
        f"detection_postprocess:{target_safe}",
        f"strict_clipped_detection_evidence:{target_safe}",
        f"clipped_storage_finalization:{target_safe}",
        f"crop_roi_cache:{target_safe}",
        f"keypoints:{target_safe}",
        f"subject_mask_inference:{target_safe}",
        f"subject_mask_refinement:{target_safe}",
        f"analysis_validation:{target_safe}",
        "campaign_finalize",
    ]
    detection_output = target["detection_module"]
    native_output = target["native_detection_module"]
    strict_output = target["strict_detection_storage"]
    assert detection_output["terminal_job_key"] == f"detect_collection:{target_safe}"
    assert fragments[0]["provides"] == [f"canonical_detection:{target_safe}"]
    assert fragments[1]["requires"] == [native_output["artifact_key"]]
    assert fragments[1]["provides"] == [detection_output["artifact_key"]]
    assert fragments[2]["requires"] == [detection_output["artifact_key"]]
    assert fragments[3]["requires"] == [strict_output["evidence"]["artifact_key"]]
    assert fragments[4]["requires"] == [strict_output["storage"]["crop_artifact_key"]]
    assert fragments[5]["requires"] == [f"crop_roi_cache:{target_safe}"]
    assert fragments[5]["provides"] == [f"canonical_keypoints:{target_safe}"]
    assert fragments[5]["metadata"]["canonical_dependency_eligible"] is False
    assert fragments[6]["requires"] == [
        f"crop_roi_cache:{target_safe}",
        strict_output["storage"]["crop_artifact_key"],
    ]
    assert fragments[7]["requires"] == [
        f"raw_subject_masks:{target_safe}",
        f"canonical_keypoints:{target_safe}",
    ]
    assert fragments[7]["metadata"]["terminal_job_key"] == publish_job.job_key
    assert fragments[8]["requires"] == [
        f"canonical_keypoints:{target_safe}",
        f"refined_subject_masks:{target_safe}",
    ]
    assert fragments[9]["provides"] == [
        "registry_reconciled",
        "nrs_cache_cleaned",
    ]


def test_build_plan_retains_explicit_subject_mask_streaming_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        subject_mask_publication_profile=(
            workflow.SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
        ),
    )
    target_safe = workflow.safe_component(
        str(plan.target_plans[0]["target_id"]), default="target", max_length=56
    )
    fragments = {
        fragment["fragment_id"]: fragment
        for fragment in plan.lsf_workflow.to_json()["metadata"]["fragments"]
    }
    assert (
        fragments[f"subject_mask_refinement:{target_safe}"]["metadata"][
            "terminal_job_key"
        ]
        == f"mask_publish:{target_safe}"
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    import_job = jobs[f"mask_import:{target_safe}"]
    publish_job = jobs[f"mask_publish:{target_safe}"]

    assert plan.subject_mask_publication_profile == (
        workflow.SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
    )
    assert "fisheye.utils.import_refined_subject_mask_clip_packages" in (
        import_job.command
    )
    assert publish_job.dependency.upstream_job_keys == (import_job.job_key,)
    assert "fisheye.cluster.subject_masks.publish_recording_bundle" in (
        publish_job.command
    )
    assert "--refined-draft-run" in publish_job.command
    assert "--refined-package" not in publish_job.command


def test_detection_module_composes_as_a_first_class_detection_only_workflow(
    tmp_path: Path,
) -> None:
    rows = tuple(
        {
            "clip_id": f"clip_{index:06d}",
            "clip_index": index,
            "camera_serial": "2010093",
            "work_unit_id": f"work_unit_{index}",
            "source": {"video_path": tmp_path / "clips" / f"clip_{index:06d}.mp4"},
        }
        for index in range(2)
    )
    target = clipped_recording_target(
        target_id="sleepyfish_cam2010093",
        recording_id="sleepyfish_cam2010093:zfixture",
        recording_dir=tmp_path / "recording",
        analysis_zarr=tmp_path / "analysis.zarr",
        work_units=rows,
    )
    units = tuple(
        DetectionWorkUnitSpec(
            work_unit=target.work_units[index],
            detect_run=f"detect_{index}",
            detect_group_path=f"clips/{index}/detect_runs/detect_{index}",
            refined_detect_run=f"refined_{index}",
            refined_detect_group_path=(
                f"clips/{index}/refined_detect_runs/refined_{index}"
            ),
        )
        for index in range(2)
    )
    module = build_detection_fragment(
        DetectionFragmentInputs(
            workflow_id="detection_only_fixture",
            family="clipped_inference",
            target_label="fixture_target",
            target=target,
            repo=tmp_path / "repo",
            run_root=tmp_path / "run",
            detection_plan_path=tmp_path / "run" / "detection_plan.json",
            collection_id="refined_detect_collection_fixture",
            quality_source_run="detect_quality_source_fixture",
            quality_run="detect_quality_fixture",
            work_units=units,
            model=DetectionModelSpec(
                set_id="detect_set",
                run_id="detect_run",
                path=tmp_path / "model.pt",
                sha256="a" * 64,
            ),
            detect_array_concurrency=2,
            refine_bundle_concurrency=2,
        )
    )
    detection_only = compose_detection_workflow(
        workflow_id="detection_only_fixture",
        family="clipped_inference",
        modules=(module,),
    )

    assert [job.job_key for job in detection_only.topological_jobs()] == [
        "detect_array:sleepyfish_cam2010093",
        "detect_quality_source:sleepyfish_cam2010093",
        "detect_quality:sleepyfish_cam2010093",
        "detect_refine_bundle:sleepyfish_cam2010093",
        "detect_collection:sleepyfish_cam2010093",
    ]
    assert module.outputs.collection_id == "refined_detect_collection_fixture"
    assert module.outputs.terminal_job_key == "detect_collection:sleepyfish_cam2010093"
    assert [fragment.fragment_id for fragment in module.fragments] == [
        "raw_detection:sleepyfish_cam2010093",
        "detection_postprocess:sleepyfish_cam2010093",
    ]
    assert module.fragments[1].requires == (module.raw_outputs.artifact_key,)
    assert detection_only.metadata["workflow_scope"] == "detection_only"
    assert len(_execution_tasks(detection_only.jobs[0])) == 2
    assert len(_execution_tasks(detection_only.jobs[3])) == 2


def test_whole_video_flat_raw_detection_recipe_is_retired(
    tmp_path: Path,
) -> None:
    target = whole_video_recording_target(
        target_id="batman_arena_1",
        recording_id="batman_arena_1:zfixture",
        recording_dir=tmp_path / "recording",
        analysis_zarr=tmp_path / "recording" / "zarr" / "analysis.zarr",
        video_path=tmp_path / "recording" / "cams" / "Cam2010093.mp4",
        camera_serial="2010093",
    )
    run_name = "detect_batman_fixture"
    with pytest.raises(ValueError, match="flat whole-video raw publisher is retired"):
        build_raw_detection_fragment(
            RawDetectionFragmentInputs(
                workflow_id="batman_raw_detect",
                family="production_inference",
                target_label="batman_arena_1",
                target=target,
                repo=tmp_path / "repo",
                run_root=tmp_path / "run",
                work_units=(
                    RawDetectionWorkUnitSpec(
                        work_unit=target.work_units[0],
                        detect_run=run_name,
                        detect_group_path=f"detect_runs/{run_name}",
                    ),
                ),
                model=DetectionModelSpec(
                    set_id="detect_set",
                    run_id="detect_run",
                    path=tmp_path / "model.pt",
                    sha256="a" * 64,
                ),
                registry_path=tmp_path / "palette_registry.sqlite",
            )
        )


def test_whole_video_raw_detection_fails_closed_on_noncanonical_binding(
    tmp_path: Path,
) -> None:
    target = whole_video_recording_target(
        target_id="whole",
        recording_id="whole:zfixture",
        recording_dir=tmp_path / "recording",
        analysis_zarr=tmp_path / "analysis.zarr",
        video_path=tmp_path / "video.mp4",
        camera_serial="2010093",
    )
    unit = RawDetectionWorkUnitSpec(
        work_unit=target.work_units[0],
        detect_run="detect_fixture",
        detect_group_path="clips/0/detect_runs/detect_fixture",
    )
    kwargs = {
        "workflow_id": "fixture",
        "family": "production_inference",
        "target_label": "whole",
        "target": target,
        "repo": tmp_path / "repo",
        "run_root": tmp_path / "run",
        "work_units": (unit,),
        "model": DetectionModelSpec(
            set_id="set",
            run_id="run",
            path=tmp_path / "model.pt",
            sha256="a" * 64,
        ),
        "registry_path": tmp_path / "registry.sqlite",
    }

    with pytest.raises(ValueError, match="must publish to"):
        RawDetectionFragmentInputs(**kwargs)

    canonical_unit = RawDetectionWorkUnitSpec(
        work_unit=target.work_units[0],
        detect_run="detect_fixture",
        detect_group_path="detect_runs/detect_fixture",
    )
    kwargs["work_units"] = (canonical_unit,)
    kwargs["registry_path"] = None
    with pytest.raises(ValueError, match="explicit registry"):
        RawDetectionFragmentInputs(**kwargs)

    kwargs["registry_path"] = tmp_path / "registry.sqlite"
    kwargs["resume_existing_detections"] = True
    with pytest.raises(ValueError, match="reuse needs a separate validation"):
        RawDetectionFragmentInputs(**kwargs)


def test_raw_detection_workflow_refuses_whole_target_legacy_adapter(
    tmp_path: Path,
) -> None:
    clipped_target = clipped_recording_target(
        target_id="clipped",
        recording_id="clipped:zfixture",
        recording_dir=tmp_path / "clipped",
        analysis_zarr=tmp_path / "clipped.zarr",
        work_units=(
            {
                "work_unit_id": "clip_0",
                "clip_id": "clip_000000",
                "clip_index": 0,
                "camera_serial": "2010093",
                "source": {"video_path": tmp_path / "clip.mp4"},
            },
        ),
    )
    whole_target = whole_video_recording_target(
        target_id="whole",
        recording_id="whole:zfixture",
        recording_dir=tmp_path / "whole",
        analysis_zarr=tmp_path / "whole.zarr",
        video_path=tmp_path / "whole.mp4",
        camera_serial="2010094",
    )
    model = DetectionModelSpec(
        set_id="set",
        run_id="run",
        path=tmp_path / "model.pt",
        sha256="a" * 64,
    )
    clipped_module = build_raw_detection_fragment(
        RawDetectionFragmentInputs(
            workflow_id="mixed",
            family="production_inference",
            target_label="clipped",
            target=clipped_target,
            repo=tmp_path / "repo",
            run_root=tmp_path / "run",
            work_units=(
                RawDetectionWorkUnitSpec(
                    work_unit=clipped_target.work_units[0],
                    detect_run="detect_clip",
                    detect_group_path="clips/0/detect_runs/detect_clip",
                ),
            ),
            model=model,
        )
    )
    with pytest.raises(ValueError, match="flat whole-video raw publisher is retired"):
        build_raw_detection_fragment(
            RawDetectionFragmentInputs(
                workflow_id="mixed",
                family="production_inference",
                target_label="whole",
                target=whole_target,
                repo=tmp_path / "repo",
                run_root=tmp_path / "run",
                work_units=(
                    RawDetectionWorkUnitSpec(
                        work_unit=whole_target.work_units[0],
                        detect_run="detect_whole",
                        detect_group_path="detect_runs/detect_whole",
                    ),
                ),
                model=model,
                registry_path=tmp_path / "registry.sqlite",
            )
        )

    assert clipped_module.fragment.metadata["recording_layout"] == (
        "clipped_collection"
    )


def test_detection_fragment_split_preserves_pre_split_job_contract() -> None:
    """Freeze commands/resources/dependencies/outputs from the pre-split builder."""

    rows = tuple(
        {
            "work_unit_id": f"work_{index}",
            "clip_id": f"clip_{index:06d}",
            "clip_index": index,
            "camera_serial": "2010093",
            "source": {"video_path": f"/fixture/clips/clip_{index:06d}.mp4"},
        }
        for index in range(2)
    )
    target = clipped_recording_target(
        target_id="target",
        recording_id="recording:z1",
        recording_dir=Path("/fixture/recording"),
        analysis_zarr=Path("/fixture/analysis.zarr"),
        work_units=rows,
    )
    units = tuple(
        DetectionWorkUnitSpec(
            work_unit=target.work_units[index],
            detect_run=f"detect_{index}",
            detect_group_path=f"clips/{index}/detect_runs/detect_{index}",
            refined_detect_run=f"refined_{index}",
            refined_detect_group_path=(
                f"clips/{index}/refined_detect_runs/refined_{index}"
            ),
        )
        for index in range(2)
    )
    module = build_detection_fragment(
        DetectionFragmentInputs(
            workflow_id="detection_fixture",
            family="clipped_inference",
            target_label="fixture_target",
            target=target,
            repo=Path("/fixture/repo"),
            run_root=Path("/fixture/run"),
            detection_plan_path=Path("/fixture/run/detection_plan.json"),
            collection_id="collection_fixture",
            quality_source_run="quality_source_fixture",
            quality_run="quality_fixture",
            work_units=units,
            model=DetectionModelSpec(
                set_id="set",
                run_id="run",
                path=Path("/fixture/model.pt"),
                sha256="a" * 64,
            ),
            detect_array_concurrency=2,
            refine_bundle_concurrency=2,
        )
    )
    payload = {
        "jobs": [job.to_json() for job in module.jobs],
        "outputs": module.outputs.to_json(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))

    # Captured from the monolithic builder immediately before the fragment
    # split. Fragment metadata is intentionally excluded; all executable job
    # commands, resources, dependencies, task envelopes, and outputs are in it.
    assert hashlib.sha256(encoded.encode("utf-8")).hexdigest() == (
        "183693e320e885eda3cf56293383797fce7b7e1411054c9b006275abbb1c9b85"
    )


def test_materialized_dry_run_is_immutable_and_has_no_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _build_fixture_plan(tmp_path, monkeypatch)
    first = workflow.materialize_plan_bundle(plan)
    second = workflow.materialize_plan_bundle(plan)

    assert first == second
    assert (plan.run_root / "plan.json").is_file()
    assert (plan.run_root / "lsf_plan.json").is_file()
    assert not (plan.run_root / "lsf_submission.json").exists()
    assert first["models"]["detection"]["run_id"] == "detect_run"
    assert first["models"]["pose"]["run_id"] == "pose_run"
    assert first["models"]["subject_masks"]["run_id"] == "mask_run"


def test_encoded_mask_packages_add_global_grid_and_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _build_fixture_plan(tmp_path, monkeypatch, encoded_mask_packages=True)
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    grid_key = f"mask_grid:{target_safe}"
    package_key = f"mask_package_array:{target_safe}"
    publish_key = f"mask_publish:{target_safe}"

    assert plan.encoded_mask_packages is True
    assert len(plan.lsf_workflow.jobs) == 21
    assert jobs[grid_key].dependency.upstream_job_keys == (
        f"keypoint_finalize:{target_safe}",
    )
    assert jobs[package_key].dependency.upstream_job_keys == (
        f"subject_masks_array:{target_safe}",
        f"keypoint_finalize:{target_safe}",
        grid_key,
    )
    package_task = _execution_tasks(jobs[package_key])[
        f"mask_package:{target_safe}:clip_000000"
    ]
    assert "--global-mask-grid-manifest" in package_task.command
    assert "--require-production-proof" in package_task.command
    assert f"mask_import:{target_safe}" not in jobs
    assert "--refined-package" in jobs[publish_key].command
    assert jobs[publish_key].dependency.upstream_job_keys == (package_key,)


def test_encoded_chunk_canary_serializes_prfs_ab_imports(tmp_path: Path) -> None:
    packages = [tmp_path / "clip_000000.tar.gz", tmp_path / "clip_000001.tar.gz"]
    for package in packages:
        package.write_bytes(b"package")
    plan = encoded_canary.build_plan(
        package_paths=packages,
        run_root=tmp_path / "canary_run",
        encoded_package_dir=tmp_path / "encoded_packages",
        canary_label="encoded_canary",
        repo=tmp_path / "repo",
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}

    assert len(plan.workflow.jobs) == 6
    assert jobs["baseline_import"].dependency.upstream_job_keys == ("prepare",)
    assert jobs["encoded_import"].dependency.upstream_job_keys == (
        "baseline_import",
        "convert:00",
        "convert:01",
    )
    assert jobs["validate"].dependency.upstream_job_keys == ("encoded_import",)
    assert jobs["baseline_import"].resources.queue == "local"
    assert jobs["encoded_import"].resources.queue == "local"
    assert "--encoded-copy-workers" in jobs["encoded_import"].command
    assert plan.workflow.family == encoded_canary.CANARY_FAMILY
    assert all(
        job.command[job.command.index("--family") + 1] == encoded_canary.CANARY_FAMILY
        for job in plan.workflow.jobs
    )


def test_resume_plan_revalidates_detections_on_cpu_and_preserves_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(tmp_path, monkeypatch, resume_existing_detections=True)
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    clip_id = "clip_000000"
    detect_array = jobs[f"detect_artifact_array:{target_safe}"]
    detect = _execution_tasks(detect_array)[f"detect_artifact:{target_safe}:{clip_id}"]
    refine_bundle = jobs[f"detect_refine_bundle:{target_safe}"]

    assert plan.resume_existing_detections is True
    assert len(target["detection_resume_preflight"]) == 22
    assert detect.metadata["stage"] == "detect_artifact_reuse"
    assert detect_array.resources.queue == "short"
    assert detect_array.resources.gpus == 0
    assert "--reuse-existing" in detect.command
    assert refine_bundle.dependency.upstream_job_keys == (
        f"detect_quality:{target_safe}",
    )


def test_same_dag_plans_multiple_recordings_with_bounded_target_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        target_count=2,
        max_active_targets=1,
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    first, second = plan.target_plans
    first_safe = workflow.safe_component(
        str(first["target_id"]), default="target", max_length=56
    )
    second_safe = workflow.safe_component(
        str(second["target_id"]), default="target", max_length=56
    )

    assert len(plan.targets) == 2
    assert len(plan.lsf_workflow.jobs) == 38
    assert jobs[f"detect_artifact_array:{first_safe}"].dependency is None
    assert jobs[
        f"detect_artifact_array:{second_safe}"
    ].dependency.upstream_job_keys == (f"validate:{first_safe}",)
    assert jobs["registry_finalize"].dependency.upstream_job_keys == (
        f"validate:{first_safe}",
        f"validate:{second_safe}",
    )
    fragments = {
        fragment["fragment_id"]: fragment
        for fragment in plan.lsf_workflow.to_json()["metadata"]["fragments"]
    }
    assert fragments[f"native_detection:{first_safe}"]["requires"] == []
    assert fragments[f"native_detection:{second_safe}"]["requires"] == [
        f"validated_analysis:{first_safe}"
    ]
    assert fragments[f"detection_postprocess:{first_safe}"]["requires"] == [
        f"canonical_detection:{first_safe}"
    ]
    assert fragments[f"detection_postprocess:{second_safe}"]["requires"] == [
        f"canonical_detection:{second_safe}"
    ]
    assert fragments["campaign_finalize"]["requires"] == [
        f"validated_analysis:{first_safe}",
        f"validated_analysis:{second_safe}",
    ]


def test_detection_scope_converges_on_canonical_recording_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        target_count=2,
        max_active_targets=1,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DETECTION,
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    first, second = plan.target_plans
    first_safe = workflow.safe_component(
        str(first["target_id"]), default="target", max_length=56
    )
    second_safe = workflow.safe_component(
        str(second["target_id"]), default="target", max_length=56
    )

    assert plan.workflow_scope == workflow.WORKFLOW_SCOPE_DETECTION
    assert set(plan.model_bindings) == {"detection"}
    assert plan.cleanup_nrs_after_success is False
    assert plan.lsf_workflow.metadata["workflow_scope"] == "detection_only"
    assert len(jobs) == 8
    assert "registry_finalize" not in jobs
    assert "nrs_cleanup" not in jobs
    assert not any(key.startswith("cache_array:") for key in jobs)
    assert not any(key.startswith("keypoints_array:") for key in jobs)
    assert not any(key.startswith("subject_masks_array:") for key in jobs)
    assert jobs[
        f"detect_artifact_array:{second_safe}"
    ].dependency.upstream_job_keys == (f"recording_detect_refine:{first_safe}",)
    fragments = {
        fragment["fragment_id"]: fragment
        for fragment in plan.lsf_workflow.to_json()["metadata"]["fragments"]
    }
    assert fragments[f"native_detection:{second_safe}"]["requires"] == [
        f"canonical_refined_detection:{first_safe}"
    ]
    assert plan.lsf_workflow.metadata["publication_authority"] == (
        "canonical_recording_refined_snapshot"
    )
    assert plan.lsf_workflow.metadata["clip_slice_indexes_published"] is False
    assert all(
        output["publication_partition"] == "complete_recording_snapshot"
        for output in plan.lsf_workflow.metadata["outputs"]
    )
    assert not any("collection" in key for key in jobs)


def test_detection_scope_ignores_outputs_owned_only_by_full_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full_scope_cache = (
        tmp_path / "cache_root" / "sleepyfish_full_20260714" / "sleepyfish_cam2010093"
    )
    full_scope_cache.mkdir(parents=True)

    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=1,
        workflow_scope=workflow.WORKFLOW_SCOPE_DETECTION,
    )

    assert plan.workflow_scope == workflow.WORKFLOW_SCOPE_DETECTION


def test_detection_scope_supports_required_registered_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DETECTION,
        registered_gate_requirement="required",
        registered_gate_run="gate_exact_v1",
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target_safe = workflow.safe_component(
        str(plan.target_plans[0]["target_id"]), default="target", max_length=56
    )

    assert set(jobs) == {
        f"detect_artifact_array:{target_safe}",
        f"detect_native_publish:{target_safe}",
        f"recording_detect_quality:{target_safe}",
        f"recording_detect_refine:{target_safe}",
    }
    assert "--registered-gate-run gate_exact_v1" in " ".join(
        jobs[f"recording_detect_refine:{target_safe}"].command
    )
    assert plan.target_plans[0]["detection_module"]["refined_group_path"].startswith(
        "refined_detect_runs/"
    )
    assert (
        plan.target_plans[0]["detection_module"]["clip_slice_index_published"] is False
    )


def test_detection_scope_materializes_required_gate_from_active_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DETECTION,
        registered_gate_requirement="required",
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    native_publish = jobs[f"detect_native_publish:{target_safe}"]
    gate = jobs[f"registered_detection_gate:{target_safe}"]
    quality = jobs[f"recording_detect_quality:{target_safe}"]

    assert gate.dependency.upstream_job_keys == (native_publish.job_key,)
    assert quality.dependency.upstream_job_keys == (gate.job_key,)
    assert "--selection-run arena_geometry_selection_fixture" in " ".join(gate.command)
    assert target["registered_dish_geometry"] == {
        "gate_requirement": "required",
        "selection_run": "arena_geometry_selection_fixture",
        "gate_run": (
            "registered_detection_gate_sleepyfish_full_20260714_sleepyfish_cam2010093"
        ),
        "gate_materialization_planned": True,
        "selection_policy_id": "manual_review_only_v1",
    }


def test_detection_scope_cli_does_not_require_downstream_model_arguments() -> None:
    args = workflow._parser().parse_args(
        [
            "--workflow-scope",
            "detection",
            "--manifest",
            "targets.json",
            "--run-label",
            "detect_only",
            "--run-root",
            "run",
            "--detection-set-id",
            "detect_set",
            "--detection-run-id",
            "detect_run",
            "--dry-run",
        ]
    )

    assert args.workflow_scope == workflow.WORKFLOW_SCOPE_DETECTION
    assert args.pose_set_id is None
    assert args.subject_mask_set_id is None


def test_downstream_scope_uses_one_recording_crop_provider_and_clip_row_arrays(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM,
    )
    target = plan.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}

    assert plan.workflow_scope == workflow.WORKFLOW_SCOPE_DOWNSTREAM
    assert plan.palette_commit == "c" * 40
    assert plan.to_json()["palette_commit"] == "c" * 40
    assert set(plan.model_bindings) == {"pose", "subject_masks"}
    assert plan.cleanup_nrs_after_success is True
    assert plan.to_json()["cleanup_nrs_after_success"] is True
    assert plan.lsf_workflow.metadata["workflow_scope"] == (
        "downstream_from_finalized_detection"
    )
    assert plan.lsf_workflow.metadata["selector_activation"] is False
    assert set(jobs) == {
        f"acquisition_crop_ledger:{target_safe}",
        f"hybrid_crop:{target_safe}",
        f"crop_snapshot_publish:{target_safe}",
        f"keypoint_finalize_preflight:{target_safe}",
        f"keypoints_array:{target_safe}",
        f"subject_masks_array:{target_safe}",
        f"keypoint_finalize:{target_safe}",
        f"mask_package_array:{target_safe}",
        f"mask_publish:{target_safe}",
        f"validate:{target_safe}",
        "nrs_cleanup",
    }
    # The downstream scope has no registry finalizer: its cleanup waits for the
    # target's terminal validation job and names only the package root.
    cleanup_job = jobs["nrs_cleanup"]
    assert plan.lsf_workflow.jobs[-1] is cleanup_job
    assert cleanup_job.dependency.upstream_job_keys == (f"validate:{target_safe}",)
    cleanup_command = " ".join(cleanup_job.command)
    assert (
        "-- scripts/py -m fisheye.cluster.clipped_inference_cleanup "
        f"--plan {tmp_path / 'run' / 'plan.json'} "
        f"--package-root {tmp_path / 'package_root'} "
        f"--apply --output-json {tmp_path / 'run' / 'cleanup' / 'nrs_cleanup.json'}"
    ) in cleanup_command
    assert "--cache-root" not in cleanup_job.command
    assert (
        f"--expected-output {tmp_path / 'run' / 'cleanup' / 'nrs_cleanup.json'}"
        in cleanup_command
    )
    assert plan.lsf_workflow.metadata["scheduler_submission_count"] == len(jobs)
    # No downstream job builds or reads a flat ROI cache, so the cache root is
    # not this plan's to clean.
    cache_dir = str(target["cache_dir"])
    for job in jobs.values():
        commands = [job.command]
        if job.execution_group is not None:
            commands.extend(task.command for task in job.execution_group.tasks)
        assert not any(cache_dir in str(arg) for cmd in commands for arg in cmd)
    cleanup_fragment = plan.lsf_workflow.to_json()["metadata"]["fragments"][-1]
    assert cleanup_fragment["fragment_id"] == "nrs_package_cleanup"
    assert cleanup_fragment["requires"] == [f"validated_analysis:{target_safe}"]
    assert cleanup_fragment["job_keys"] == ["nrs_cleanup"]
    assert cleanup_fragment["provides"] == ["nrs_packages_cleaned"]
    assert not any("detect_artifact" in key for key in jobs)
    assert not any(key.startswith("cache_array:") for key in jobs)
    assert not any(key.startswith("proxy:") for key in jobs)
    assert "registry_finalize" not in jobs
    assert jobs[f"keypoints_array:{target_safe}"].resources.queue == "gpu_t4"
    assert jobs[f"subject_masks_array:{target_safe}"].resources.queue == "gpu_l4"

    hybrid_run = str(target["hybrid_crop_run"])
    geometry_run = str(target["geometry_crop_run"])
    fragments = {
        fragment["fragment_id"]: fragment
        for fragment in plan.lsf_workflow.to_json()["metadata"]["fragments"]
    }
    keypoint_fragment = fragments[f"keypoints:{target_safe}"]
    assert keypoint_fragment["requires"] == [
        f"hybrid_crop_provider:{target_safe}",
        f"crop_snapshot:{target_safe}",
    ]
    assert keypoint_fragment["metadata"]["crop_run"] == geometry_run
    assert keypoint_fragment["metadata"]["geometry_crop_run"] == geometry_run
    assert keypoint_fragment["metadata"]["pixel_crop_run"] == hybrid_run
    assert keypoint_fragment["metadata"]["finalization_mapping_mode"] == (
        "identity_rebase"
    )
    hybrid_command = " ".join(jobs[f"hybrid_crop:{target_safe}"].command)
    assert "build_hybrid_acquisition_offline_crop_run" in hybrid_command
    assert f"--run-name {hybrid_run}" in hybrid_command
    assert "--refined-detect-run finalized_refined_cam2010093" in hybrid_command
    crop_snapshot = jobs[f"crop_snapshot_publish:{target_safe}"]
    crop_snapshot_command = " ".join(crop_snapshot.command)
    assert crop_snapshot.dependency.upstream_job_keys == (f"hybrid_crop:{target_safe}",)
    assert f"--run-id {geometry_run}" in crop_snapshot_command
    assert f"--geometry-origin-provider-run {hybrid_run}" in crop_snapshot_command
    assert "--roi-size-from-geometry-origin-provider" in crop_snapshot_command
    assert "--registered-gate-requirement from_source" in crop_snapshot_command

    preflight_key = f"keypoint_finalize_preflight:{target_safe}"
    preflight = " ".join(jobs[preflight_key].command)
    assert jobs[preflight_key].dependency.upstream_job_keys == (
        f"crop_snapshot_publish:{target_safe}",
    )
    assert jobs[f"keypoints_array:{target_safe}"].dependency.upstream_job_keys == (
        preflight_key,
    )
    assert "fisheye.utils.finalize_keypoint_shards" in preflight
    assert f"--target-crop-run {geometry_run}" in preflight
    assert "--preflight-target-only" in preflight
    assert "--expected-target-row-count 200" in preflight
    assert target["keypoint_finalization_mapping_mode"] == "identity_rebase"

    keypoint_tasks = _execution_tasks(jobs[f"keypoints_array:{target_safe}"])
    mask_tasks = _execution_tasks(jobs[f"subject_masks_array:{target_safe}"])
    for index, clip in enumerate(target["clips"]):
        clip_id = str(clip["clip_id"])
        keypoint = " ".join(
            keypoint_tasks[f"keypoints:{target_safe}:{clip_id}"].command
        )
        mask = " ".join(mask_tasks[f"subject_masks:{target_safe}:{clip_id}"].command)
        expected_range = (
            f"--source-crop-row-start {index * 100} "
            f"--source-crop-row-stop {(index + 1) * 100}"
        )
        assert f"--crop-run {hybrid_run}" in keypoint
        assert expected_range in keypoint
        assert "--coordinate-contract-mode legacy_noncanonical" in keypoint
        assert "--roi-cache-manifest" not in keypoint
        assert "--roi-cache-policy never" in keypoint
        assert f"--crop-run {hybrid_run}" in mask
        assert f"--geometry-crop-run {geometry_run}" in mask
        assert expected_range in mask
        assert "--direct-crop-provider" in mask
        assert "--roi-cache-staging-dir" not in mask

    assert jobs[f"subject_masks_array:{target_safe}"].dependency.upstream_job_keys == (
        f"crop_snapshot_publish:{target_safe}",
    )

    finalize = " ".join(jobs[f"keypoint_finalize:{target_safe}"].command)
    assert f"--target-crop-run {geometry_run}" in finalize
    assert "merge_clipped_proxy_crop_runs" not in finalize
    package = _execution_tasks(jobs[f"mask_package_array:{target_safe}"])[
        f"mask_package:{target_safe}:clip_000000"
    ]
    assert "--assignment-keypoint-group keypoints_runs" in " ".join(package.command)
    assert f"--assignment-keypoints-run {target['keypoint_run']}" in " ".join(
        package.command
    )
    assert f"--target-crop-run {geometry_run}" in " ".join(package.command)
    assert f"--crop-run {geometry_run}" in " ".join(
        jobs[f"mask_publish:{target_safe}"].command
    )


def test_downstream_scope_cleanup_waits_for_every_target_terminal_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        target_count=4,
        max_active_targets=2,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM,
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    validation_keys = tuple(
        "validate:"
        + workflow.safe_component(
            str(target["target_id"]), default="target", max_length=56
        )
        for target in plan.target_plans
    )

    assert len(validation_keys) == 4
    assert set(validation_keys) <= set(jobs)
    assert [key for key in jobs if key == "nrs_cleanup"] == ["nrs_cleanup"]
    assert jobs["nrs_cleanup"].dependency.upstream_job_keys == validation_keys
    cleanup_fragment = plan.lsf_workflow.to_json()["metadata"]["fragments"][-1]
    assert cleanup_fragment["requires"] == [
        key.replace("validate:", "validated_analysis:", 1) for key in validation_keys
    ]
    assert cleanup_fragment["metadata"]["target_count"] == 4


def test_downstream_scope_cleanup_opt_out_plans_the_pre_cleanup_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM,
        cleanup_nrs_after_success=False,
    )
    target_safe = workflow.safe_component(
        str(plan.target_plans[0]["target_id"]), default="target", max_length=56
    )
    jobs = [job.job_key for job in plan.lsf_workflow.jobs]

    assert plan.cleanup_nrs_after_success is False
    assert plan.to_json()["cleanup_nrs_after_success"] is False
    assert "nrs_cleanup" not in jobs
    assert jobs[-1] == f"validate:{target_safe}"
    assert len(jobs) == 10
    assert not any(
        fragment["fragment_id"] == "nrs_package_cleanup"
        for fragment in plan.lsf_workflow.to_json()["metadata"]["fragments"]
    )


def test_downstream_crop_row_partition_rejects_gap_before_job_planning() -> None:
    with pytest.raises(ValueError, match="starts at 101, expected 100"):
        workflow._planned_crop_row_count(
            [
                {
                    "clip_id": "clip_000000",
                    "crop_row_start": 0,
                    "crop_row_stop": 100,
                },
                {
                    "clip_id": "clip_000001",
                    "crop_row_start": 101,
                    "crop_row_stop": 200,
                },
            ]
        )


def test_downstream_scope_materializes_without_a_detection_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM,
    )

    payload = workflow.materialize_plan_bundle(plan)

    assert payload["workflow_scope"] == workflow.WORKFLOW_SCOPE_DOWNSTREAM
    evidence = json.loads(
        Path(plan.target_plans[0]["detection_plan_path"]).read_text(encoding="utf-8")
    )
    assert evidence["schema"] == "palette.clipped_downstream_layout_plan.v1"
    assert evidence["external_refined_detect_run"] == ("finalized_refined_cam2010093")


def test_downstream_scope_cli_does_not_require_detection_model_arguments() -> None:
    args = workflow._parser().parse_args(
        [
            "--workflow-scope",
            "downstream",
            "--manifest",
            "targets.json",
            "--run-label",
            "downstream_only",
            "--run-root",
            "run",
            "--pose-set-id",
            "pose_set",
            "--pose-run-id",
            "pose_run",
            "--subject-mask-set-id",
            "mask_set",
            "--subject-mask-run-id",
            "mask_run",
            "--dry-run",
        ]
    )

    assert args.workflow_scope == workflow.WORKFLOW_SCOPE_DOWNSTREAM
    assert args.detection_set_id is None
    assert args.detection_run_id is None
    assert args.no_cleanup_nrs_after_success is False


@pytest.mark.parametrize("opt_out", (False, True))
def test_downstream_scope_cli_passes_the_cleanup_opt_out_to_the_planner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opt_out: bool,
) -> None:
    captured: dict[str, object] = {}

    class _Planned(Exception):
        pass

    def fake_build_plan(**kwargs: object) -> None:
        captured.update(kwargs)
        raise _Planned

    monkeypatch.setattr(workflow, "load_target_manifest", lambda _path: ("target",))
    monkeypatch.setattr(workflow, "build_plan", fake_build_plan)
    argv = [
        "--workflow-scope",
        "downstream",
        "--manifest",
        str(tmp_path / "targets.json"),
        "--run-label",
        "downstream_only",
        "--run-root",
        str(tmp_path / "run"),
        "--pose-set-id",
        "pose_set",
        "--pose-run-id",
        "pose_run",
        "--subject-mask-set-id",
        "mask_set",
        "--subject-mask-run-id",
        "mask_run",
        "--dry-run",
    ]
    if opt_out:
        argv.append("--no-cleanup-nrs-after-success")

    with pytest.raises(_Planned):
        workflow.main(argv)

    assert captured["workflow_scope"] == workflow.WORKFLOW_SCOPE_DOWNSTREAM
    assert captured["cleanup_nrs_after_success"] is (not opt_out)


def test_keypoint_recovery_reuses_cache_and_raw_masks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        resume_existing_detections=True,
        subject_mask_publication_profile=(
            workflow.SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
        ),
    )
    source_plan = tmp_path / "source_plan.json"
    source_payload = source.to_json()
    source_keypoint_job = next(
        job
        for job in source_payload["lsf_workflow"]["jobs"]
        if job["job_key"].startswith("keypoints_array:")
    )
    legacy_command = source_keypoint_job["execution_group"]["tasks"][0]["command"]
    legacy_flag = legacy_command.index("--coordinate-contract-mode")
    del legacy_command[legacy_flag : legacy_flag + 2]
    _write_json(source_plan, source_payload)
    monkeypatch.setattr(
        recovery,
        "prepare_keypoint_recovery",
        lambda *_args, **_kwargs: {"status": "ok", "clip_count": 22},
    )
    monkeypatch.setattr(recovery, "_repo_commit", lambda _repo: "f" * 40)

    recovery_root = tmp_path / "recovery"
    plan = recovery.build_plan(
        source_plan_path=source_plan,
        run_root=recovery_root,
        recovery_label="sleepyfish_keypoint_recovery",
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}
    target = source.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    keypoint_key = f"keypoints_array:{target_safe}"
    finalize_key = f"keypoint_finalize:{target_safe}"
    package_key = f"mask_package_array:{target_safe}"

    assert len(plan.workflow.jobs) == 8
    assert jobs[keypoint_key].dependency.upstream_job_keys == (
        "prepare_keypoint_recovery",
    )
    assert jobs[package_key].dependency.upstream_job_keys == (finalize_key,)
    assert f"keypoint_refine:{target_safe}" not in jobs
    assert jobs["nrs_cleanup"].dependency.upstream_job_keys == ("registry_finalize",)
    assert jobs[f"mask_import:{target_safe}"].resources.queue == "local"
    assert {
        str(job.metadata["stage"])
        for job in plan.workflow.jobs
        if job.metadata is not None
    }.isdisjoint(
        {"detect", "detect_reuse", "detect_refine", "roi_cache", "subject_masks"}
    )
    keypoint_task = _execution_tasks(jobs[keypoint_key])[
        f"keypoints:{target_safe}:clip_000000"
    ]
    assert any(str(recovery_root) in value for value in keypoint_task.command)
    assert all(str(source.run_root) not in value for value in keypoint_task.command)
    coordinate_mode = keypoint_task.command.index("--coordinate-contract-mode") + 1
    assert keypoint_task.command[coordinate_mode] == "legacy_noncanonical"
    assert plan.payload["targets"] == source.to_json()["targets"]


def test_keypoint_recovery_preserves_historical_refined_assignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(tmp_path, monkeypatch)
    source_payload = source.to_json()
    target = source_payload["targets"][0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    for key in (
        "assignment_keypoint_group",
        "assignment_keypoints_run",
        "keypoint_refinement_mode",
    ):
        target.pop(key, None)

    jobs = source_payload["lsf_workflow"]["jobs"]
    finalize = next(
        job for job in jobs if job["job_key"] == f"keypoint_finalize:{target_safe}"
    )
    refiner = copy.deepcopy(finalize)
    refiner["job_key"] = f"keypoint_refine:{target_safe}"
    separator = refiner["command"].index("--")
    refiner["command"] = [
        *refiner["command"][: separator + 1],
        "scripts/py",
        "-m",
        "fisheye.refinement.refine_keypoints",
        str(target["analysis_zarr"]),
        "--keypoint-run",
        str(target["keypoint_run"]),
        "--run-name",
        str(target["refined_keypoint_run"]),
    ]
    jobs.append(refiner)
    package = next(
        job for job in jobs if job["job_key"] == f"mask_package_array:{target_safe}"
    )
    for task in package["execution_group"]["tasks"]:
        command = task["command"]
        group_index = command.index("--assignment-keypoint-group") + 1
        run_index = command.index("--assignment-keypoints-run") + 1
        command[group_index] = "refined_keypoints_runs"
        command[run_index] = str(target["refined_keypoint_run"])

    source_plan = tmp_path / "historical_source_plan.json"
    _write_json(source_plan, source_payload)
    monkeypatch.setattr(
        recovery,
        "prepare_keypoint_recovery",
        lambda *_args, **_kwargs: {"status": "ok", "clip_count": 22},
    )
    monkeypatch.setattr(recovery, "_repo_commit", lambda _repo: "f" * 40)

    plan = recovery.build_plan(
        source_plan_path=source_plan,
        run_root=tmp_path / "historical_recovery",
        recovery_label="historical_keypoint_recovery",
    )
    recovery_jobs = {job.job_key: job for job in plan.workflow.jobs}
    refine_key = f"keypoint_refine:{target_safe}"

    assert refine_key in recovery_jobs
    assert recovery_jobs[
        f"mask_package_array:{target_safe}"
    ].dependency.upstream_job_keys == (refine_key,)


def test_keypoint_recovery_rejects_canonical_collection_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(tmp_path, monkeypatch)
    source_payload = source.to_json()
    source_keypoint_job = next(
        job
        for job in source_payload["lsf_workflow"]["jobs"]
        if job["job_key"].startswith("keypoints_array:")
    )
    command = source_keypoint_job["execution_group"]["tasks"][0]["command"]
    coordinate_mode = command.index("--coordinate-contract-mode") + 1
    command[coordinate_mode] = "canonical"
    source_plan = tmp_path / "source_canonical_plan.json"
    _write_json(source_plan, source_payload)
    monkeypatch.setattr(
        recovery,
        "prepare_keypoint_recovery",
        lambda *_args, **_kwargs: {"status": "ok", "clip_count": 22},
    )
    monkeypatch.setattr(recovery, "_repo_commit", lambda _repo: "f" * 40)

    with pytest.raises(ValueError, match="incompatible coordinate contract"):
        recovery.build_plan(
            source_plan_path=source_plan,
            run_root=tmp_path / "canonical_recovery",
            recovery_label="canonical_keypoint_recovery",
        )


def test_keypoint_recovery_republishes_receipt_composed_mask_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(tmp_path, monkeypatch)
    source_target = source.target_plans[0]
    source_plan = tmp_path / "source_receipt_plan.json"
    _write_json(source_plan, source.to_json())
    monkeypatch.setattr(
        recovery,
        "prepare_keypoint_recovery",
        lambda *_args, **_kwargs: {
            "status": "ok",
            "clip_count": 22,
            "targets": [
                {
                    "target_id": source_target["target_id"],
                    "clips": [
                        {
                            "clip_id": "clip_000000",
                            "raw_subject_mask_action": ("remove_failed_and_rerun"),
                        }
                    ],
                }
            ],
        },
    )
    monkeypatch.setattr(recovery, "_repo_commit", lambda _repo: "f" * 40)

    plan = recovery.build_plan(
        source_plan_path=source_plan,
        run_root=tmp_path / "receipt_recovery",
        recovery_label="sleepyfish_receipt_keypoint_recovery",
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}
    target = source_target
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    package_key = f"mask_package_array:{target_safe}"
    publish_key = f"mask_publish:{target_safe}"
    mask_key = f"subject_masks_array:{target_safe}"
    finalize_key = f"keypoint_finalize:{target_safe}"

    assert f"mask_import:{target_safe}" not in jobs
    assert mask_key in jobs
    assert set(_execution_tasks(jobs[mask_key])) == {
        f"subject_masks:{target_safe}:clip_000000"
    }
    assert jobs[mask_key].dependency.upstream_job_keys == ("prepare_keypoint_recovery",)
    assert jobs[package_key].dependency.upstream_job_keys == (
        finalize_key,
        mask_key,
    )
    assert plan.workflow.metadata["recovered_raw_subject_mask_count"] == 1
    assert publish_key in jobs
    assert jobs[publish_key].dependency.upstream_job_keys == (package_key,)
    assert "fisheye.cluster.subject_masks.publish_receipt_composed_bundle" in (
        jobs[publish_key].command
    )
    assert jobs[publish_key].command[
        jobs[publish_key].command.index("--package-extract-workers") + 1
    ] == str(workflow.SUBJECT_MASK_PACKAGE_EXTRACT_WORKERS)
    assert jobs[publish_key].command[
        jobs[publish_key].command.index("--core-physical-unit-workers") + 1
    ] == str(workflow.SUBJECT_MASK_CORE_PHYSICAL_UNIT_WORKERS)
    assert (
        jobs[publish_key].command[jobs[publish_key].command.index("--copy-backend") + 1]
        == workflow.SUBJECT_MASK_BUNDLE_COPY_BACKEND
    )
    assert jobs[f"validate:{target_safe}"].dependency.upstream_job_keys == (
        publish_key,
    )


@pytest.mark.parametrize("source_cleanup", (False, True))
def test_keypoint_recovery_supports_downstream_plan_and_repo_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_cleanup: bool,
) -> None:
    source = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        work_unit_count=2,
        workflow_scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM,
        cleanup_nrs_after_success=source_cleanup,
    )
    source_plan = tmp_path / "source_downstream_plan.json"
    _write_json(source_plan, source.to_json())
    monkeypatch.setattr(
        recovery,
        "prepare_keypoint_recovery",
        lambda *_args, **_kwargs: {"status": "ok", "clip_count": 2},
    )
    deployment = tmp_path / "locked_deployment"
    deployment_commit = "d" * 40
    monkeypatch.setattr(recovery, "_repo_commit", lambda _repo: deployment_commit)

    with pytest.raises(ValueError, match="does not match the exact HEAD"):
        recovery.build_plan(
            source_plan_path=source_plan,
            run_root=tmp_path / "mismatched_recovery",
            recovery_label="sleepyfish_mismatched_recovery",
            repo=deployment,
            palette_commit="e" * 40,
        )

    plan = recovery.build_plan(
        source_plan_path=source_plan,
        run_root=tmp_path / "downstream_recovery",
        recovery_label="sleepyfish_downstream_keypoint_recovery",
        repo=deployment,
        palette_commit=deployment_commit,
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}

    target_safe = workflow.safe_component(
        str(source.target_plans[0]["target_id"]), default="target", max_length=56
    )
    assert "registry_finalize" not in jobs
    assert plan.payload["cleanup_nrs_after_success"] is source_cleanup
    if source_cleanup:
        # The recovery rebuilds and republishes the source plan's packages, so
        # it inherits their cleanup, gated on its own validation reports.
        assert len(jobs) == 7
        recovery_root = tmp_path / "downstream_recovery"
        assert jobs["nrs_cleanup"].dependency.upstream_job_keys == (
            f"validate:{target_safe}",
        )
        assert (
            "-- scripts/py -m fisheye.cluster.clipped_inference_cleanup "
            f"--plan {recovery_root / 'plan.json'} "
            f"--package-root {tmp_path / 'package_root'} "
            f"--apply --output-json {recovery_root / 'cleanup' / 'nrs_cleanup.json'}"
        ) in " ".join(jobs["nrs_cleanup"].command)
    else:
        assert len(jobs) == 6
        assert "nrs_cleanup" not in jobs
    assert plan.repo == deployment.resolve()
    assert plan.payload["repo"] == str(deployment.resolve())
    assert plan.payload["palette_commit"] == deployment_commit
    assert plan.workflow.metadata["palette_commit"] == deployment_commit
    assert all(str(deployment.resolve()) in job.command for job in jobs.values())


def test_detect_quality_recovery_reuses_source_and_clones_complete_dag_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        subject_mask_publication_profile=(
            workflow.SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
        ),
    )
    workflow.materialize_plan_bundle(source)
    source_plan = source.run_root / "plan.json"
    source_payload = json.loads(source_plan.read_text(encoding="utf-8"))
    for prior_job in source_payload["lsf_workflow"]["jobs"]:
        if str(prior_job["job_key"]).startswith("detect_refine_bundle:"):
            prior_job["resources"]["walltime"] = "2:00"
    _write_json(source_plan, source_payload)
    target = source.target_plans[0]
    source_metadata = (
        Path(str(target["analysis_zarr"]))
        / "detect_collection_sources"
        / str(target["detect_quality_source_run"])
        / "zarr.json"
    )
    _write_json(
        source_metadata,
        {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "schema_id": "palette.clipped_detect_quality_source.v1",
                "palette_run_completion_status": "complete",
            },
        },
    )

    recovery_root = tmp_path / "quality_recovery"
    plan = quality_recovery.build_plan(
        source_plan_path=source_plan,
        run_root=recovery_root,
        recovery_label="sleepyfish_quality_recovery",
        repo=source.repo,
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    repair_key = f"detect_quality_source_geometry_repair:{target_safe}"
    quality_key = f"detect_quality:{target_safe}"

    assert len(plan.workflow.jobs) == len(source.lsf_workflow.jobs) - 2
    assert f"detect_array:{target_safe}" not in jobs
    assert f"detect_quality_source:{target_safe}" not in jobs
    assert jobs[quality_key].dependency.upstream_job_keys == (repair_key,)
    assert jobs[f"detect_refine_bundle:{target_safe}"].dependency.upstream_job_keys == (
        quality_key,
    )
    assert jobs[f"detect_refine_bundle:{target_safe}"].resources.walltime == "1:00"
    assert jobs["nrs_cleanup"].dependency.upstream_job_keys == ("registry_finalize",)
    assert (
        plan.payload["detect_quality_recovery"]["source_array_payload_rewritten"]
        is False
    )
    assert (
        plan.payload["targets"][0]["detect_quality_source_run"]
        == target["detect_quality_source_run"]
    )
    quality_inner = quality_recovery._inner_command(jobs[quality_key].to_json())
    assert all(str(source.run_root) not in value for value in quality_inner)
    assert all(
        str(source.repo) not in value or str(plan.repo) in value
        for value in quality_inner
    )

    quality_recovery.materialize_plan(plan)
    assert plan.recovery_detection_plan.is_file()
    assert json.loads(
        plan.recovery_detection_plan.read_text(encoding="utf-8")
    ) == json.loads(plan.source_detection_plan.read_text(encoding="utf-8"))

    _write_json(
        source_metadata,
        {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "schema_id": "palette.clipped_detect_quality_source.v1",
                "palette_run_completion_status": "complete",
                "source_row_count": 4,
                "recording_frame_count": 6,
                "source_video_width": 4512,
                "source_video_height": 4512,
                "full_frame_geometry_repair": {"status": "complete"},
            },
        },
    )
    quality_path = Path(str(target["analysis_zarr"])) / str(
        target["detect_quality_group_path"]
    )
    _write_json(
        quality_path / "zarr.json",
        {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "palette_run_completion_status": "complete",
                "schema_id": "palette.detect_quality_collection.v2",
                "source_detection_group_path": target[
                    "detect_quality_source_group_path"
                ],
                "source_row_count": 4,
                "recording_frame_count": 6,
                "source_video_width": 4512,
                "source_video_height": 4512,
                "collection_quality_validation": {
                    "status": "complete",
                    "instance_key_exact": True,
                    "instance_key_unique": True,
                    "arrays_indexed_sharded": True,
                    "trace_ranges_complete_nonoverlapping": True,
                    "source_rows_canonical_frame_order": True,
                    "row_count": 4,
                    "recording_frame_count": 6,
                },
            },
        },
    )
    for name, shape, dtype in (
        ("instance_key", [4], "uint64"),
        ("detection_quality_labels", [4], "int8"),
        ("quality_flags", [6], "int8"),
    ):
        _write_json(
            quality_path / name / "zarr.json",
            {
                "zarr_format": 3,
                "node_type": "array",
                "shape": shape,
                "data_type": dtype,
            },
        )

    continuation = quality_recovery.build_plan(
        source_plan_path=source_plan,
        run_root=tmp_path / "quality_continuation",
        recovery_label="sleepyfish_quality_continuation",
        repo=source.repo,
        reuse_complete_quality=True,
    )
    continuation_jobs = {job.job_key: job for job in continuation.workflow.jobs}
    refine_key = f"detect_refine_bundle:{target_safe}"
    assert len(continuation.workflow.jobs) == len(source.lsf_workflow.jobs) - 4
    assert repair_key not in continuation_jobs
    assert quality_key not in continuation_jobs
    assert continuation_jobs[refine_key].dependency is None
    assert continuation_jobs[refine_key].resources.walltime == "1:00"
    assert (
        continuation.payload["detect_quality_recovery"]["reused_complete_quality"]
        is True
    )
    assert (
        continuation.payload["detect_quality_recovery"]["preflight"][
            "quality_validation"
        ]["instance_key_exact"]
        is True
    )


def test_import_recovery_reuses_packages_on_long_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        subject_mask_publication_profile=(
            workflow.SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
        ),
    )
    source_plan = tmp_path / "source_import_plan.json"
    _write_json(source_plan, source.to_json())
    monkeypatch.setattr(
        import_recovery,
        "_preflight",
        lambda _source: {"status": "ok", "target_count": 1},
    )

    recovery_root = tmp_path / "import_recovery"
    plan = import_recovery.build_plan(
        source_plan_path=source_plan,
        run_root=recovery_root,
        recovery_label="sleepyfish_import_recovery",
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}
    target = source.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    import_key = f"mask_import:{target_safe}"
    validation_key = f"validate:{target_safe}"

    assert len(plan.workflow.jobs) == 4
    assert jobs[import_key].dependency is None
    assert jobs[import_key].resources.queue == "local"
    assert jobs[import_key].resources.walltime == "3:00"
    assert "--overwrite" in jobs[import_key].command
    assert jobs[validation_key].dependency.upstream_job_keys == (import_key,)
    assert jobs["registry_finalize"].dependency.upstream_job_keys == (validation_key,)
    assert jobs["nrs_cleanup"].dependency.upstream_job_keys == ("registry_finalize",)


def test_import_recovery_can_resume_after_complete_import_validation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        subject_mask_publication_profile=(
            workflow.SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
        ),
    )
    source_plan = tmp_path / "source_complete_import_plan.json"
    _write_json(source_plan, source.to_json())
    monkeypatch.setattr(
        import_recovery,
        "_preflight",
        lambda _source, **_kwargs: {
            "status": "ok",
            "target_count": 1,
            "import_action": "reuse_complete_output",
        },
    )

    plan = import_recovery.build_plan(
        source_plan_path=source_plan,
        run_root=tmp_path / "validation_only_recovery",
        recovery_label="sleepyfish_validation_only_recovery",
        validate_existing_complete_import=True,
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}
    target_safe = workflow.safe_component(
        str(source.target_plans[0]["target_id"]), default="target", max_length=56
    )
    validation_key = f"validate:{target_safe}"

    assert len(plan.workflow.jobs) == 3
    assert f"mask_import:{target_safe}" not in jobs
    assert jobs[validation_key].dependency is None
    assert jobs["registry_finalize"].dependency.upstream_job_keys == (validation_key,)
    assert jobs["nrs_cleanup"].dependency.upstream_job_keys == ("registry_finalize",)
    assert plan.payload["import_recovery"]["validation_only_complete_import"] is True


def test_import_recovery_can_convert_v1_packages_to_encoded_v2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_fixture_plan(
        tmp_path,
        monkeypatch,
        subject_mask_publication_profile=(
            workflow.SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
        ),
    )
    source_plan = tmp_path / "source_import_plan.json"
    _write_json(source_plan, source.to_json())
    monkeypatch.setattr(
        import_recovery,
        "_preflight",
        lambda _source: {"status": "ok", "target_count": 1},
    )

    plan = import_recovery.build_plan(
        source_plan_path=source_plan,
        run_root=tmp_path / "encoded_recovery",
        recovery_label="sleepyfish_encoded_recovery",
        convert_packages_v2=True,
    )
    jobs = {job.job_key: job for job in plan.workflow.jobs}
    target = source.target_plans[0]
    target_safe = workflow.safe_component(
        str(target["target_id"]), default="target", max_length=56
    )
    grid_key = f"mask_grid:{target_safe}"
    conversion_key = f"mask_package_v2:{target_safe}:clip_000000"
    import_key = f"mask_import:{target_safe}"

    assert len(plan.workflow.jobs) == 27
    assert jobs[conversion_key].dependency.upstream_job_keys == (grid_key,)
    assert (
        jobs[import_key]
        .dependency.upstream_job_keys[0]
        .startswith(f"mask_package_v2:{target_safe}:")
    )
    assert len(jobs[import_key].dependency.upstream_job_keys) == 22
    assert "--encoded-copy-workers" in jobs[import_key].command
    assert all(
        "/encoded_v2/" in value
        for index, value in enumerate(jobs[import_key].command)
        if jobs[import_key].command[index - 1] == "--package"
    )


def test_existing_detection_resume_preflight_requires_exact_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _target(tmp_path)
    binding = workflow.ModelBinding(
        "detect",
        "detect_set",
        "detect_run",
        (tmp_path / "model.pt").resolve(),
        "a" * 64,
    )
    clip = _detection_plan(target, "campaign")["work_units"][0]
    planned_clip = {
        "clip_id": clip["clip_id"],
        "clip_index": clip["clip_index"],
        "camera_serial": clip["camera_serial"],
        "video_path": clip["source"]["video_path"],
        "detect_run": clip["run_names"]["detect"],
        "detect_group_path": clip["zarr_paths"]["detect_target_group_path"],
    }
    group_metadata = (
        target.analysis_zarr / planned_clip["detect_group_path"] / "zarr.json"
    )
    provenance = {
        "command": "fisheye.utils.run_detection_artifact",
        "params": {
            "run_name": planned_clip["detect_run"],
            "video_path": planned_clip["video_path"],
            "target_zarr": str(target.analysis_zarr),
            "model_path": str(binding.path),
            "model_sha256": binding.sha256,
            "model_registry_set_id": binding.set_id,
            "model_registry_run_id": binding.run_id,
            "clip_context": {
                "workflow_id": "campaign",
                "recording_id": target.recording_id,
                "clip_id": planned_clip["clip_id"],
                "clip_index": planned_clip["clip_index"],
                "camera_serial": planned_clip["camera_serial"],
            },
        },
        "input_run_ids": {
            "model_registry_set_id": binding.set_id,
            "model_registry_run_id": binding.run_id,
        },
        "input_artifacts": [
            {
                "role": "detect_model",
                "path": str(binding.path),
                "sha256": binding.sha256,
            }
        ],
    }
    _write_json(
        group_metadata,
        {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "palette_run_completion_status": "complete",
                "run_provenance": provenance,
            },
        },
    )
    monkeypatch.setattr(
        workflow,
        "validate_imported_run_group",
        lambda **_kwargs: {
            "status": "ok",
            "receipt_path": "/archive/.imports/detect_run.json",
        },
    )

    report = workflow._validate_existing_detection_for_resume(
        target=target,
        workflow_id="campaign",
        clip=planned_clip,
        binding=binding,
    )
    assert report["status"] == "ok"
    assert report["model_sha256"] == "a" * 64

    provenance["params"]["clip_context"]["workflow_id"] = "wrong_campaign"
    _write_json(
        group_metadata,
        {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "palette_run_completion_status": "complete",
                "run_provenance": provenance,
            },
        },
    )
    with pytest.raises(ValueError, match="provenance mismatch"):
        workflow._validate_existing_detection_for_resume(
            target=target,
            workflow_id="campaign",
            clip=planned_clip,
            binding=binding,
        )


def test_instance_key_validation_rejects_duplicates() -> None:
    run = {"instance_key": np.asarray([11, 12, 12], dtype=np.uint64)}
    with pytest.raises(RuntimeError, match="duplicate instance_key"):
        _instance_keys(run, label="fixture")


@pytest.mark.parametrize(
    "plan_schema",
    (workflow.LEGACY_PLAN_SCHEMA, workflow.PLAN_SCHEMA),
)
def test_cleanup_is_confined_and_requires_registry_success(
    tmp_path: Path,
    plan_schema: str,
) -> None:
    cache_root = tmp_path / "cache"
    package_root = tmp_path / "packages"
    cache_dir = cache_root / "campaign" / "target"
    package_dir = package_root / "campaign" / "target"
    cache_dir.mkdir(parents=True)
    package_dir.mkdir(parents=True)
    run_root = tmp_path / "run"
    plan_path = run_root / "plan.json"
    _write_json(
        plan_path,
        {
            "schema": plan_schema,
            "run_root": str(run_root),
            "targets": [
                {
                    "target_id": "target",
                    "cache_dir": str(cache_dir),
                    "package_dir": str(package_dir),
                }
            ],
        },
    )
    _write_json(
        run_root / "registry" / "reconcile.json",
        {"status": "ok", "registry_integrity": "ok", "target_count": 1},
    )

    report = cleanup(
        plan_path,
        apply=True,
        cache_root=cache_root,
        package_root=package_root,
    )
    assert report["removed_count"] == 2
    assert not cache_dir.exists()
    assert not package_dir.exists()
    assert list(report) == [
        "schema",
        "status",
        "apply",
        "plan_path",
        "registry_report",
        "planned_count",
        "removed_count",
        "planned",
        "removed",
        "finished_at_utc",
    ]
    assert report["registry_report"] == str(run_root / "registry" / "reconcile.json")
    assert [item["kind"] for item in report["removed"]] == ["cache_dir", "package_dir"]


def test_cleanup_refuses_allowed_root_itself(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    package_root = tmp_path / "packages"
    cache_root.mkdir()
    (package_root / "campaign").mkdir(parents=True)
    run_root = tmp_path / "run"
    plan_path = run_root / "plan.json"
    _write_json(
        plan_path,
        {
            "schema": workflow.PLAN_SCHEMA,
            "run_root": str(run_root),
            "targets": [
                {
                    "target_id": "target",
                    "cache_dir": str(cache_root),
                    "package_dir": str(package_root / "campaign"),
                }
            ],
        },
    )
    _write_json(
        run_root / "registry" / "reconcile.json",
        {"status": "ok", "registry_integrity": "ok", "target_count": 1},
    )
    with pytest.raises(ValueError, match="Refusing cache_dir cleanup"):
        cleanup(
            plan_path,
            apply=False,
            cache_root=cache_root,
            package_root=package_root,
        )


def _downstream_cleanup_fixture(
    tmp_path: Path,
    *,
    target_ids: tuple[str, ...] = ("target_a", "target_b"),
) -> dict[str, object]:
    """A materialized downstream plan whose targets all validated."""

    cache_root = tmp_path / "cache"
    package_root = tmp_path / "packages"
    run_root = tmp_path / "run"
    plan_path = run_root / "plan.json"
    targets = []
    for target_id in target_ids:
        package_dir = package_root / "campaign" / target_id
        package_dir.mkdir(parents=True)
        (package_dir / "clip_000000.tar.gz").write_bytes(b"package")
        targets.append(
            {
                "target_id": target_id,
                "cache_dir": str(cache_root / "campaign" / target_id),
                "package_dir": str(package_dir),
                "subject_mask_bundle_id": f"bundle_{target_id}",
            }
        )
        _write_json(
            run_root / "validation" / f"{target_id}.json",
            {
                "schema": VALIDATION_REPORT_SCHEMA,
                "status": "ok",
                "plan_path": str(plan_path.resolve()),
                "target_id": target_id,
                "subject_mask_bundle_id": f"bundle_{target_id}",
            },
        )
    plan = {
        "schema": workflow.PLAN_SCHEMA,
        "workflow_scope": workflow.WORKFLOW_SCOPE_DOWNSTREAM,
        "run_root": str(run_root),
        "target_count": len(targets),
        "targets": targets,
    }
    _write_json(plan_path, plan)
    return {
        "plan": plan,
        "plan_path": plan_path,
        "run_root": run_root,
        "cache_root": cache_root,
        "package_root": package_root,
        "package_dirs": [Path(str(target["package_dir"])) for target in targets],
    }


def _rewrite_validation(fixture: dict[str, object], report_name: str, /, **changes) -> None:
    path = Path(str(fixture["run_root"])) / "validation" / f"{report_name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(changes)
    _write_json(path, payload)


def test_downstream_cleanup_removes_exactly_the_plans_package_directories(
    tmp_path: Path,
) -> None:
    fixture = _downstream_cleanup_fixture(tmp_path)
    plan_path = Path(str(fixture["plan_path"]))
    cache_root = Path(str(fixture["cache_root"]))
    package_root = Path(str(fixture["package_root"]))
    package_dirs = list(fixture["package_dirs"])
    # The plan names a cache directory per target but the downstream scope
    # builds none; an existing one is not this plan's and must survive, as
    # must other campaigns' packages and stray files beside the targets.
    foreign_cache = cache_root / "campaign" / "target_a"
    foreign_cache.mkdir(parents=True)
    (foreign_cache / "rows.parquet").write_bytes(b"cache")
    other_campaign = package_root / "other_campaign" / "target_a"
    other_campaign.mkdir(parents=True)
    (other_campaign / "clip_000000.tar.gz").write_bytes(b"other")
    sibling = package_root / "campaign" / "target_c"
    sibling.mkdir()
    assert not (Path(str(fixture["run_root"])) / "registry").exists()

    dry_run = cleanup(
        plan_path, apply=False, cache_root=cache_root, package_root=package_root
    )
    assert dry_run["planned_count"] == 2
    assert dry_run["removed_count"] == 0
    assert all(path.is_dir() for path in package_dirs)

    report = cleanup(
        plan_path, apply=True, cache_root=cache_root, package_root=package_root
    )

    assert report["status"] == "ok"
    assert report["removed"] == [
        {"target_id": "target_a", "kind": "package_dir", "path": str(package_dirs[0])},
        {"target_id": "target_b", "kind": "package_dir", "path": str(package_dirs[1])},
    ]
    assert report["success_evidence"] == "target_validation_reports"
    assert report["validation_reports"] == [
        str(Path(str(fixture["run_root"])) / "validation" / f"{target_id}.json")
        for target_id in ("target_a", "target_b")
    ]
    assert "registry_report" not in report
    assert not any(path.exists() for path in package_dirs)
    assert (foreign_cache / "rows.parquet").read_bytes() == b"cache"
    assert (other_campaign / "clip_000000.tar.gz").read_bytes() == b"other"
    assert sibling.is_dir()
    assert (package_root / "campaign").is_dir()


@pytest.mark.parametrize(
    ("case", "error", "match"),
    (
        ("missing_report", FileNotFoundError, "validation report is missing"),
        ("status_failed", RuntimeError, "not an exact success"),
        ("status_absent", RuntimeError, "not an exact success"),
        ("other_target", RuntimeError, "not an exact success"),
        ("other_plan", RuntimeError, "not an exact success"),
        ("other_bundle", RuntimeError, "not an exact success"),
        ("plan_without_bundle", RuntimeError, "not an exact success"),
        ("older_schema", RuntimeError, "not an exact success"),
        ("report_not_object", RuntimeError, "not an exact success"),
        ("target_count_mismatch", RuntimeError, "target_count"),
        ("target_count_absent", RuntimeError, "target_count"),
        ("duplicate_target", ValueError, "Duplicate or empty target id"),
        ("missing_package_dir", FileNotFoundError, "cleanup directory is missing"),
    ),
)
def test_downstream_cleanup_refuses_without_exact_validation_of_every_target(
    tmp_path: Path,
    case: str,
    error: type[Exception],
    match: str,
) -> None:
    fixture = _downstream_cleanup_fixture(tmp_path)
    plan_path = Path(str(fixture["plan_path"]))
    run_root = Path(str(fixture["run_root"]))
    plan = copy.deepcopy(fixture["plan"])
    survivors = list(fixture["package_dirs"])
    if case == "missing_report":
        (run_root / "validation" / "target_b.json").unlink()
    elif case == "status_failed":
        _rewrite_validation(fixture, "target_b", status="failed")
    elif case == "status_absent":
        path = run_root / "validation" / "target_b.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        del payload["status"]
        _write_json(path, payload)
    elif case == "other_target":
        _rewrite_validation(fixture, "target_b", target_id="target_a")
    elif case == "other_plan":
        _rewrite_validation(
            fixture, "target_b", plan_path=str(tmp_path / "earlier_run" / "plan.json")
        )
    elif case == "other_bundle":
        _rewrite_validation(fixture, "target_b", subject_mask_bundle_id="bundle_other")
    elif case == "plan_without_bundle":
        del plan["targets"][1]["subject_mask_bundle_id"]
        _rewrite_validation(fixture, "target_b", subject_mask_bundle_id=None)
    elif case == "older_schema":
        _rewrite_validation(
            fixture,
            "target_b",
            schema="palette.clipped_inference_target_validation.v1",
        )
    elif case == "report_not_object":
        _write_json(run_root / "validation" / "target_b.json", ["ok"])
    elif case == "target_count_mismatch":
        plan["target_count"] = 3
    elif case == "target_count_absent":
        del plan["target_count"]
    elif case == "duplicate_target":
        plan["targets"].append(copy.deepcopy(plan["targets"][0]))
        plan["target_count"] = 3
    elif case == "missing_package_dir":
        (survivors.pop() / "clip_000000.tar.gz").unlink()
        Path(str(plan["targets"][1]["package_dir"])).rmdir()
    _write_json(plan_path, plan)
    # A registry success report is not this scope's evidence and must not
    # stand in for a missing or failed target validation.
    _write_json(
        run_root / "registry" / "reconcile.json",
        {"status": "ok", "registry_integrity": "ok", "target_count": 2},
    )

    with pytest.raises(error, match=match):
        cleanup(
            plan_path,
            apply=True,
            cache_root=Path(str(fixture["cache_root"])),
            package_root=Path(str(fixture["package_root"])),
        )

    assert survivors
    assert all((path / "clip_000000.tar.gz").is_file() for path in survivors)


@pytest.mark.parametrize(
    "workflow_scope",
    (
        workflow.WORKFLOW_SCOPE_FULL,
        workflow.WORKFLOW_SCOPE_KEYPOINTS,
        workflow.WORKFLOW_SCOPE_DETECTION,
        None,
    ),
)
def test_validation_reports_are_cleanup_evidence_only_for_the_downstream_scope(
    tmp_path: Path,
    workflow_scope: str | None,
) -> None:
    fixture = _downstream_cleanup_fixture(tmp_path)
    plan_path = Path(str(fixture["plan_path"]))
    plan = copy.deepcopy(fixture["plan"])
    if workflow_scope is None:
        del plan["workflow_scope"]
    else:
        plan["workflow_scope"] = workflow_scope
    for target in plan["targets"]:
        Path(str(target["cache_dir"])).mkdir(parents=True)
    _write_json(plan_path, plan)

    with pytest.raises(FileNotFoundError, match="Registry success report is missing"):
        cleanup(
            plan_path,
            apply=True,
            cache_root=Path(str(fixture["cache_root"])),
            package_root=Path(str(fixture["package_root"])),
        )

    assert all(path.is_dir() for path in fixture["package_dirs"])


@pytest.mark.parametrize(
    ("case", "match"),
    (
        ("outside_root", "Refusing package_dir cleanup outside"),
        ("root_itself", "Refusing package_dir cleanup outside"),
        ("symlink_within_root", "Refusing symlink cleanup for package_dir"),
        ("symlink_out_of_root", "Refusing package_dir cleanup outside"),
    ),
)
def test_downstream_cleanup_is_confined_to_the_package_root(
    tmp_path: Path,
    case: str,
    match: str,
) -> None:
    fixture = _downstream_cleanup_fixture(tmp_path)
    plan_path = Path(str(fixture["plan_path"]))
    package_root = Path(str(fixture["package_root"]))
    plan = copy.deepcopy(fixture["plan"])
    outside = tmp_path / "elsewhere" / "target_b"
    outside.mkdir(parents=True)
    (outside / "keep.bin").write_bytes(b"keep")
    if case == "outside_root":
        plan["targets"][1]["package_dir"] = str(outside)
    elif case == "root_itself":
        plan["targets"][1]["package_dir"] = str(package_root)
    else:
        link = package_root / "campaign" / "linked_target"
        link.symlink_to(
            fixture["package_dirs"][1] if case == "symlink_within_root" else outside,
            target_is_directory=True,
        )
        plan["targets"][1]["package_dir"] = str(link)
    _write_json(plan_path, plan)

    with pytest.raises(ValueError, match=match):
        cleanup(
            plan_path,
            apply=True,
            cache_root=Path(str(fixture["cache_root"])),
            package_root=package_root,
        )

    assert (outside / "keep.bin").read_bytes() == b"keep"
    assert all(
        (path / "clip_000000.tar.gz").is_file() for path in fixture["package_dirs"]
    )


def test_full_scope_cleanup_refuses_a_symlinked_cache_directory(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    package_root = tmp_path / "packages"
    real_cache = cache_root / "other_campaign" / "target"
    real_cache.mkdir(parents=True)
    (real_cache / "rows.parquet").write_bytes(b"cache")
    (cache_root / "campaign").mkdir()
    (cache_root / "campaign" / "target").symlink_to(real_cache, target_is_directory=True)
    package_dir = package_root / "campaign" / "target"
    package_dir.mkdir(parents=True)
    run_root = tmp_path / "run"
    plan_path = run_root / "plan.json"
    _write_json(
        plan_path,
        {
            "schema": workflow.PLAN_SCHEMA,
            "workflow_scope": workflow.WORKFLOW_SCOPE_FULL,
            "run_root": str(run_root),
            "targets": [
                {
                    "target_id": "target",
                    "cache_dir": str(cache_root / "campaign" / "target"),
                    "package_dir": str(package_dir),
                }
            ],
        },
    )
    _write_json(
        run_root / "registry" / "reconcile.json",
        {"status": "ok", "registry_integrity": "ok", "target_count": 1},
    )

    with pytest.raises(ValueError, match="Refusing symlink cleanup for cache_dir"):
        cleanup(
            plan_path, apply=True, cache_root=cache_root, package_root=package_root
        )

    assert (real_cache / "rows.parquet").read_bytes() == b"cache"
    assert package_dir.is_dir()


def test_ssh_runner_uses_poller_only_for_bsub(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(command, 0, "Job <123> is submitted", "")

    monkeypatch.setattr(workflow.subprocess, "run", fake_run)
    runner = workflow.build_ssh_bsub_runner("login1-citrus-poller")
    result = runner(
        ["bsub", "-J", "fixture", "scripts/py", "-m", "worker"],
        cwd="/groups/repo",
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert captured["command"][:4] == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "login1-citrus-poller",
    ]
    assert str(captured["command"][4]).startswith("cd /groups/repo && bsub ")
    with pytest.raises(ValueError, match="only bsub"):
        runner(["scripts/py", "-m", "worker"], cwd="/groups/repo")
