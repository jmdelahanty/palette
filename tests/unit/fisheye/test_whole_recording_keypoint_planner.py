from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fisheye.cluster.keypoints import common as common_mod
from fisheye.cluster.keypoints.common import KeypointInputCapability, PoseModelBinding
from fisheye.cluster.keypoints import registry_finalize as registry_finalize_mod
from fisheye.cluster.keypoints import whole_recording as planner
from fisheye.cluster import whole_recording_analysis as analysis_planner
from fisheye.cluster.lsf import LsfJob, LsfResources
from fisheye.shared.roi_pixel_contract import (
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.model_input_transform import resolve_model_input_transform
from fisheye.shared.pose_model_input_contract import PoseModelInputRuntimePlan


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_target(tmp_path: Path, name: str) -> dict[str, str]:
    recording_dir = tmp_path / "recordings" / name
    zarr_path = recording_dir / "zarr" / f"{name}_analysis.zarr"
    zarr_path.mkdir(parents=True, exist_ok=True)
    # The analysis planner reads the root keypoint bundle authority (none here).
    _write_json(
        zarr_path / "zarr.json",
        {"zarr_format": 3, "node_type": "group", "attributes": {}},
    )
    crop_path = zarr_path / "crop_runs" / "crop_001"
    _write_json(
        crop_path / "zarr.json",
        {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "palette_run_completion_status": "complete",
                "run_manifest": {
                    "schema_id": "palette.crop_geometry.run_manifest",
                    "schema_version": 2,
                    "payload": {
                        "run_id": "crop_001",
                        "logical_schema": {
                            "dimensions": {"n_frames": 4, "n_instances": 2}
                        },
                    },
                },
            },
        },
    )
    _write_json(
        crop_path / "frame_row_offsets" / "zarr.json",
        {"zarr_format": 3, "node_type": "array", "shape": [5]},
    )
    _write_json(
        crop_path / "instance_key" / "zarr.json",
        {"zarr_format": 3, "node_type": "array", "shape": [2]},
    )
    payload_path = tmp_path / "caches" / f"{name}.bin"
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 2 * 348 * 348
    payload_path.write_bytes(b"\x00" * total_bytes)
    manifest_path = tmp_path / "caches" / f"{name}.flat_roi_cache.json"
    _write_json(
        manifest_path,
        {
            "schema": "palette_roi_cache_flat_bin_v1",
            "layout": "flat_bin_v1",
            "cache_complete": True,
            "cache_key": f"cache-{name}",
            "source": {
                "archive_path": str(zarr_path.resolve()),
                "crop_run_name": "crop_001",
                "crop_signature": f"signature-{name}",
                "crop_revision": "revision-001",
            },
            "array": {
                "bin_path": payload_path.name,
                "dtype": "uint8",
                "shape": [2, 348, 348],
                "order": "C",
                "total_bytes": total_bytes,
                "sha256": f"sha-{name}",
            },
        },
    )
    return {
        "target_id": name,
        "recording_id": f"recording-{name}",
        "recording_dir": str(recording_dir),
        "analysis_zarr": str(zarr_path),
        "roi_cache_manifest": str(manifest_path),
        "crop_run": "crop_001",
    }


def _make_inputs(tmp_path: Path, *, target_count: int = 2) -> tuple[Path, Path, Path, Path]:
    repo = tmp_path / "repo"
    scripts_py = repo / "scripts" / "py"
    scripts_py.parent.mkdir(parents=True, exist_ok=True)
    scripts_py.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    registry = tmp_path / "registry.sqlite"
    registry.touch()
    targets = [_make_target(tmp_path, f"target_{index}") for index in range(target_count)]
    manifest = tmp_path / "targets.json"
    _write_json(
        manifest,
        {
            "schema": planner.TARGET_MANIFEST_SCHEMA,
            "expected_target_count": target_count,
            "targets": targets,
        },
    )
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    return manifest, repo, registry, model_path


def _build_plan(
    tmp_path: Path,
    monkeypatch,
    *,
    target_count: int = 2,
    keypoint_roi_shard_rows: int | None = common_mod.DEFAULT_KEYPOINT_ROI_SHARD_ROWS,
    keypoint_frame_shard_rows: int = common_mod.DEFAULT_KEYPOINT_FRAME_SHARD_ROWS,
    planned_caches: bool = False,
    shared_cache_bundle: bool = False,
    palette_commit: str = "a" * 40,
):
    manifest, repo, registry, model_path = _make_inputs(
        tmp_path,
        target_count=target_count,
    )
    monkeypatch.setattr(
        planner,
        "validate_registered_analysis_zarr",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(planner, "_repo_head_commit", lambda _repo: "a" * 40)

    def resolve_model(**kwargs):
        return PoseModelBinding(
            recording_id=kwargs["recording_id"],
            set_id="pose_set",
            run_id="pose_run",
            model_path=model_path,
            model_sha256="abc123",
            score=10.0,
            created_utc="2026-07-10T00:00:00Z",
        )

    monkeypatch.setattr(planner, "resolve_pose_model_binding", resolve_model)
    model_input_contract_path = tmp_path / "pose_model_input_contract.json"
    model_input_contract_path.write_text("{}\n", encoding="utf-8")
    contract = SimpleNamespace(
        path=model_input_contract_path,
        sha256="c" * 64,
        payload_digest="d" * 64,
        training_source_shape_hw=(512, 512),
        network_shape_hw=(256, 256),
        model_stride=32,
        input_mode="numpy-list",
        to_json=lambda: {
            "path": str(model_input_contract_path),
            "sha256": "c" * 64,
            "payload_digest": "d" * 64,
            "training_source_shape_hw": [512, 512],
            "network_shape_hw": [256, 256],
            "model_stride": 32,
            "input_mode": "numpy-list",
        },
    )

    def plan_for_native_shape(native_shape):
        transform = resolve_model_input_transform(
            native_shape,
            mode="pad_to_size",
            model_hw=(512, 512),
        )
        return PoseModelInputRuntimePlan(
            transform=transform,
            network_shape_hw=(256, 256),
            model_stride=32,
            input_mode="numpy-list",
            profile_id="scale_matched_center_pad_ultralytics_v1",
            classification="scale_matched_diagnostic_not_training_context",
            contract_path=model_input_contract_path,
            contract_sha256="c" * 64,
            contract_payload_digest="d" * 64,
        )

    contract.plan_for_native_shape = plan_for_native_shape
    monkeypatch.setattr(
        planner,
        "load_pose_model_input_contract",
        lambda *_args, **_kwargs: contract,
    )
    monkeypatch.setattr(
        planner,
        "validate_keypoint_input_dag",
        lambda *, cache, min_roi_size, **_kwargs: KeypointInputCapability(
            selected_source="flat_roi_cache",
            min_roi_size=min_roi_size,
            crop_run=cache.crop_run,
            crop_storage_mode="geometry_only",
            crop_shape=cache.shape,
            persisted_roi_images_available=False,
            persisted_roi_images_eligible=False,
            acquisition_crop_video_available=True,
            acquisition_crop_video_eligible=True,
            acquisition_crop_video_path=tmp_path / "crop.mp4",
            acquisition_crop_video_shape=(348, 348),
            acquisition_crop_video_probe_status="ok",
            flat_roi_cache_eligible=True,
            rejected_sources={"persisted_roi_images": "missing"},
        ),
    )
    monkeypatch.setattr(
        planner,
        "validate_crop_run_provider_record",
        lambda **_kwargs: None,
    )
    cache_bindings = None
    upstream_jobs: tuple[LsfJob, ...] = ()
    if planned_caches:
        cache_bindings = {}
        cache_jobs: list[LsfJob] = []
        for target in planner.load_target_manifest(manifest):
            existing_payload_name = json.loads(
                target.roi_cache_manifest.read_text(encoding="utf-8")
            )["array"]["bin_path"]
            (target.roi_cache_manifest.parent / existing_payload_name).unlink()
            target.roi_cache_manifest.unlink()
            producer_job_key = (
                "cache_bundle:000"
                if shared_cache_bundle
                else f"cache:{target.target_id}"
            )
            cache_bindings[target.target_id] = common_mod.FlatRoiCacheBinding(
                manifest_path=target.roi_cache_manifest,
                manifest_sha256=None,
                payload_path=target.roi_cache_manifest.with_suffix(".bin"),
                crop_run="crop_001",
                cache_key=None,
                crop_signature=f"signature-{target.target_id}",
                crop_revision="revision-001",
                shape=(2, 348, 348),
                total_bytes=2 * 348 * 348,
                payload_sha256=None,
                availability="planned",
                producer_job_key=producer_job_key,
            )
            if not any(job.job_key == producer_job_key for job in cache_jobs):
                cache_jobs.append(
                    LsfJob(
                        job_key=producer_job_key,
                        job_name=f"cache_{target.target_id}",
                        command=("true",),
                        resources=LsfResources(
                            queue="gpu_l4", ncores=4, mem_gb=64, gpus=1
                        ),
                        stdout_path=tmp_path / f"{target.target_id}.cache.out",
                        stderr_path=tmp_path / f"{target.target_id}.cache.err",
                    )
                )
        upstream_jobs = tuple(cache_jobs)
    plan = planner.build_plan(
        manifest_path=manifest,
        run_label="goodcopbadcop_20260710",
        repo=repo,
        palette_commit=palette_commit,
        registry=registry,
        run_root=tmp_path / "run",
        model_set_id="pose_set",
        model_run_id="pose_run",
        model_input_contract_path=model_input_contract_path,
        pose_schema="traditional_v2",
        min_roi_size=348,
        batch_size=256,
        device="0",
        input_mode="model-contract",
        model_input_stride=None,
        progress_every_batches=1,
        keypoint_roi_shard_rows=keypoint_roi_shard_rows,
        keypoint_frame_shard_rows=keypoint_frame_shard_rows,
        prediction_resources=LsfResources(
            queue="gpu_l4", ncores=4, mem_gb=32, gpus=1
        ),
        refinement_resources=LsfResources(
            queue="short", ncores=4, mem_gb=16, walltime="1:00"
        ),
        refine_chunk_size=2048,
        refine_scheduler="threads",
        refine_num_workers=4,
        refine_memory_limit=None,
        finalizer_resources=LsfResources(
            queue="short", ncores=1, mem_gb=8, walltime="1:00"
        ),
        cache_bindings=cache_bindings,
        upstream_jobs=upstream_jobs,
    )
    return plan


def test_whole_recording_plan_rejects_nonmatching_palette_commit(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with pytest.raises(
        ValueError,
        match="does not match the exact HEAD",
    ):
        _build_plan(tmp_path, monkeypatch, palette_commit="b" * 40)


def test_manifest_loader_requires_explicit_count_and_unique_targets(tmp_path: Path) -> None:
    target = _make_target(tmp_path, "target_a")
    manifest = tmp_path / "targets.json"
    _write_json(
        manifest,
        {
            "schema": planner.TARGET_MANIFEST_SCHEMA,
            "expected_target_count": 2,
            "targets": [target],
        },
    )
    with pytest.raises(ValueError, match="expected_target_count"):
        planner.load_target_manifest(manifest)

    _write_json(
        manifest,
        {
            "schema": planner.TARGET_MANIFEST_SCHEMA,
            "targets": [target, target],
        },
    )
    with pytest.raises(ValueError, match="target_id"):
        planner.load_target_manifest(manifest)


def test_manifest_loader_preserves_distinct_mask_geometry_crop(tmp_path: Path) -> None:
    target = _make_target(tmp_path, "target_a")
    target["geometry_crop_run"] = "crop_strict_geometry_v2"
    manifest = tmp_path / "targets.json"
    _write_json(
        manifest,
        {
            "schema": planner.TARGET_MANIFEST_SCHEMA,
            "expected_target_count": 1,
            "targets": [target],
        },
    )

    loaded = planner.load_target_manifest(manifest)[0]

    assert loaded.crop_run == "crop_001"
    assert loaded.geometry_crop_run == "crop_strict_geometry_v2"


def test_flat_cache_binding_rejects_small_zebrafish_surface(tmp_path: Path) -> None:
    target = _make_target(tmp_path, "small_cache")
    manifest_path = Path(target["roi_cache_manifest"])
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    small_bytes = 2 * 320 * 320
    payload["array"]["shape"] = [2, 320, 320]
    payload["array"]["total_bytes"] = small_bytes
    payload_path = manifest_path.parent / payload["array"]["bin_path"]
    payload_path.write_bytes(b"\x00" * small_bytes)
    _write_json(manifest_path, payload)

    with pytest.raises(ValueError, match="requires at least 348x348"):
        common_mod.validate_flat_roi_cache_binding(
            manifest_path=manifest_path,
            analysis_zarr=Path(target["analysis_zarr"]),
            crop_run="crop_001",
            min_roi_size=348,
        )


def test_flat_cache_binding_validates_metadata_without_memmap(
    tmp_path: Path,
    monkeypatch,
) -> None:
    target = _make_target(tmp_path, "metadata_only_cache")

    def reject_memmap(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("planner preflight must not memory-map the cache payload")

    import fisheye.shared.flat_roi_cache as flat_roi_cache_mod

    monkeypatch.setattr(flat_roi_cache_mod.np, "memmap", reject_memmap)
    binding = common_mod.validate_flat_roi_cache_binding(
        manifest_path=Path(target["roi_cache_manifest"]),
        analysis_zarr=Path(target["analysis_zarr"]),
        crop_run="crop_001",
        min_roi_size=348,
    )

    assert binding.shape == (2, 348, 348)
    assert binding.total_bytes == 2 * 348 * 348


def test_whole_recording_plan_builds_independent_chains_and_serial_fanin(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = _build_plan(tmp_path, monkeypatch)

    assert plan.to_json()["schema"] == planner.PLAN_SCHEMA
    assert plan.to_json()["palette_commit"] == "a" * 40
    assert len(plan.targets) == 2
    assert len(plan.targets[0].cache.manifest_sha256) == 64
    assert plan.targets[0].input_capability.selected_source == "flat_roi_cache"
    assert plan.targets[0].model_input_transform.to_attrs() == {
        "name": "pad_to_size",
        "native_shape_hw": [348, 348],
        "model_shape_hw": [512, 512],
        "pad_top": 82,
        "pad_bottom": 82,
        "pad_left": 82,
        "pad_right": 82,
        "coordinate_mapping": "native_xy = model_xy - [pad_left, pad_top]",
    }
    assert plan.targets[0].model_input_stride == 32
    assert plan.model_input_stride == 32
    assert plan.min_roi_size == 348
    assert plan.keypoint_storage["effective"]["keypoint_storage_layout"] == (
        "shared_byte_planned_indexed_sharding_v1"
    )
    assert plan.keypoint_storage["effective"]["storage_profile"]["profile_id"] == (
        "published_http_v1"
    )
    assert plan.keypoint_storage["effective"]["chunk_derivation"] == (
        "dtype_itemsize_times_per_row_shape_to_byte_budget"
    )
    assert plan.finalization_execution["effective"] == {
        "algorithm": "strict_keypoint_v2_chain_finalizer_v1",
        "write_ownership": "serial_whole_physical_units",
        "storage_planning": "shared_byte_planner_per_array",
        "publication": "atomic_per_run_then_single_root_consolidation",
        "selector_activation": False,
    }
    assert (
        plan.finalization_execution["requested_legacy_controls"]
        ["effect_on_v2_finalization"]
        == "none"
    )
    assert len(plan.lsf_workflow.jobs) == 5
    assert [job.job_key for job in plan.lsf_workflow.topological_jobs()] == [
        "predict:target_0",
        "predict:target_1",
        "refine:target_0",
        "refine:target_1",
        "registry_finalize",
    ]
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    assert jobs["refine:target_0"].dependency.upstream_job_keys == (
        "predict:target_0",
    )
    assert jobs["registry_finalize"].dependency.upstream_job_keys == (
        "refine:target_0",
        "refine:target_1",
    )

    prediction_command = jobs["predict:target_0"].command
    assert prediction_command[:3] == (
        str(plan.repo / "scripts" / "py"),
        "-m",
        "fisheye.cluster.lsf.runtime",
    )
    assert "PALETTE_DISABLE_REGISTRY_WRITES=1" in prediction_command
    assert "PALETTE_COMMIT=" + ("a" * 40) in prediction_command
    assert jobs["predict:target_0"].metadata["palette_commit"] == "a" * 40
    assert "fisheye.utils.run_whole_recording_keypoint_terminal" in prediction_command
    assert "--model-run-id" in prediction_command
    assert prediction_command[prediction_command.index("--model-run-id") + 1] == (
        "pose_run"
    )
    assert "--cache-manifest" in prediction_command
    assert prediction_command[prediction_command.index("--model-input-size") + 1] == (
        "512"
    )
    assert prediction_command[
        prediction_command.index("--network-input-size") + 1
    ] == "256"
    assert prediction_command[prediction_command.index("--input-mode") + 1] == (
        "numpy-list"
    )
    assert prediction_command[
        prediction_command.index("--model-input-transform-mode") + 1
    ] == "pad_to_size"
    assert prediction_command[
        prediction_command.index("--model-input-stride") + 1
    ] == "32"
    assert jobs["predict:target_0"].metadata["model_input_stride"] == 32
    assert "--keypoint-roi-shard-rows" not in prediction_command
    assert "--keypoint-frame-shard-rows" not in prediction_command
    assert "--expected-output" in prediction_command
    assert (
        "/scratch/__PALETTE_LSF_USER__/__PALETTE_LSF_JOBID__/"
        "palette_keypoint_terminal"
    ) in (
        prediction_command
    )
    assert all("<jobid>" not in arg and "<user>" not in arg for arg in prediction_command)
    refinement_command = jobs["refine:target_0"].command
    assert "fisheye.utils.finalize_whole_recording_keypoint_v2" in refinement_command
    assert "--raw-run" in refinement_command
    assert "--quality-run" in refinement_command
    assert "--body-frame-run" in refinement_command
    assert "keypoints_goodcopbadcop_20260710" in refinement_command
    assert "refined_keypoints_goodcopbadcop_20260710" in refinement_command
    assert "--apply" not in jobs["registry_finalize"].command
    assert jobs["registry_finalize"].metadata["registry_mutation"] is False


def test_whole_recording_analysis_plan_forks_inference_and_joins_finalization(
    tmp_path: Path,
    monkeypatch,
) -> None:
    keypoint_plan = _build_plan(tmp_path, monkeypatch, target_count=2)
    plan = analysis_planner.build_plan(
        keypoint_plan=keypoint_plan,
        run_root=tmp_path / "combined",
        mask_run_label="goodcopbadcop_masks_20260712",
        mask_inference_resources=LsfResources(
            queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
        ),
        mask_finalization_resources=LsfResources(
            queue="short", ncores=16, mem_gb=32
        ),
        handoff_package_dir=tmp_path / "handoff",
        cleanup_roi_caches=True,
        roi_cache_cleanup_allowed_root=tmp_path / "caches",
    )

    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    assert plan.to_json()["schema"] == analysis_planner.PLAN_SCHEMA
    assert jobs["predict:target_0"].dependency is None
    assert jobs["mask_infer:target_0"].dependency is None
    assert jobs["refine:target_0"].dependency.upstream_job_keys == (
        "predict:target_0",
    )
    assert jobs["keypoint_bundle_activation:target_0"].dependency.upstream_job_keys == (
        "refine:target_0",
        "mask_infer:target_0",
    )
    assert jobs[
        "keypoint_coordinate_successor:target_0"
    ].dependency.upstream_job_keys == ("keypoint_bundle_activation:target_0",)
    assert jobs["mask_finalize:target_0"].dependency.upstream_job_keys == (
        "mask_infer:target_0",
        "keypoint_coordinate_successor:target_0",
    )
    assert jobs["mask_publish:target_0"].dependency.upstream_job_keys == (
        "mask_finalize:target_0",
    )
    assert jobs["analysis_validate"].dependency.upstream_job_keys == (
        "mask_publish:target_0",
        "mask_publish:target_1",
    )
    # No registry job: the registry has one writer, on the workstation.
    assert "registry_finalize" not in jobs
    assert not any("registry_finalize" in str(part) for job in jobs.values() for part in job.command)
    assert plan.to_json()["deferred_registry_update"]["status"] == (
        "deferred_to_workstation_rescan"
    )
    assert jobs["roi_cache_cleanup"].dependency.upstream_job_keys == (
        "analysis_validate",
    )
    assert plan.roi_cache_cleanup_job_key == "roi_cache_cleanup"
    assert "fisheye.cluster.whole_recording_analysis_cache_cleanup" in (
        jobs["roi_cache_cleanup"].command
    )
    assert jobs["roi_cache_cleanup"].metadata["destructive_cleanup"] is True
    assert [job.job_key for job in plan.lsf_workflow.topological_jobs()][-2:] == [
        "analysis_validate",
        "roi_cache_cleanup",
    ]
    assert plan.analysis_validation_job_key == "analysis_validate"
    assert "fisheye.cluster.whole_recording_analysis_validate" in (
        jobs["analysis_validate"].command
    )

    inference_command = jobs["mask_infer:target_0"].command
    assert "inference" in inference_command
    assert "--refined-keypoint-run" not in inference_command
    assert "--roi-cache-manifest" in inference_command
    assert "--roi-cache-staging-dir" in inference_command
    assert "--raw-worker-run" in inference_command
    assert inference_command[inference_command.index("--pixel-crop-run") + 1] == (
        "crop_001"
    )
    assert inference_command[inference_command.index("--geometry-crop-run") + 1] == (
        "crop_001"
    )
    inference_manifest_index = (
        inference_command.index("--expected-work-units-manifest") + 1
    )
    cleanup_paths = [
        inference_command[index + 1]
        for index, argument in enumerate(inference_command)
        if argument == "--cleanup-path"
    ]
    assert cleanup_paths == [
        "/scratch/__PALETTE_LSF_USER__/__PALETTE_LSF_JOBID__/"
        "palette_subject_mask_roi_cache_stage",
        "/scratch/__PALETTE_LSF_USER__/__PALETTE_LSF_JOBID__/"
        "subject_mask_output_staging",
    ]
    assert all(
        path
        != "/scratch/__PALETTE_LSF_USER__/__PALETTE_LSF_JOBID__"
        for path in cleanup_paths
    )
    publication_command = jobs["mask_publish:target_0"].command
    manifest_index = publication_command.index("--expected-work-units-manifest") + 1
    expected_manifest = Path(publication_command[manifest_index])
    assert Path(inference_command[inference_manifest_index]) == expected_manifest
    assert expected_manifest == (
        tmp_path
        / "combined"
        / "manifests"
        / "target_0.subject_mask_expected_work_units.json"
    )
    analysis_planner.materialize_plan_bundle(plan)
    expected_document = json.loads(expected_manifest.read_text(encoding="utf-8"))
    assert expected_document["schema_id"] == "palette.subject_mask.expected_work_units"
    assert expected_document["schema_version"] == 1
    assert expected_document["units"] == [
        {
            "work_unit_id": "recording-target_0:whole_recording",
            "work_unit_index": 0,
            "source_clip_id": "recording-target_0",
            "source_clip_index": 0,
            "frame_start": 0,
            "frame_stop": 4,
            "row_start": 0,
            "row_stop": 2,
        }
    ]

    finalization_command = jobs["mask_finalize:target_0"].command
    assert "finalization" in finalization_command
    assert finalization_command[
        finalization_command.index("--geometry-crop-run") + 1
    ] == "crop_001"
    finalization_cleanup_paths = [
        finalization_command[index + 1]
        for index, argument in enumerate(finalization_command)
        if argument == "--cleanup-path"
    ]
    assert finalization_cleanup_paths == [
        "/scratch/__PALETTE_LSF_USER__/__PALETTE_LSF_JOBID__/"
        "subject_mask_output_staging"
    ]
    assert "--refined-keypoint-run" not in finalization_command
    group_index = finalization_command.index("--assignment-keypoint-group") + 1
    assert finalization_command[group_index] == "keypoints_runs"
    exact_index = finalization_command.index("--assignment-keypoints-run") + 1
    assert (
        finalization_command[exact_index]
        == "keypoints_coordinate_successor_goodcopbadcop_20260710"
    )
    assert all("latest" not in argument for argument in finalization_command)
    assert jobs["mask_finalize:target_0"].metadata[
        "sampled_component_contours_requested"
    ] is True
    assert jobs["mask_finalize:target_0"].metadata[
        "component_contours_requested"
    ] is False
    publication_command = jobs["mask_publish:target_0"].command
    assert "fisheye.cluster.subject_masks.publish_recording_bundle" in (
        publication_command
    )
    assert "--activate" not in publication_command
    assert publication_command[publication_command.index("--crop-run") + 1] == (
        "crop_001"
    )
    assert jobs["mask_publish:target_0"].metadata["selector_activation"] is False


def test_whole_recording_analysis_composes_cache_builds_into_both_inference_branches(
    tmp_path: Path,
    monkeypatch,
) -> None:
    keypoint_plan = _build_plan(
        tmp_path,
        monkeypatch,
        target_count=2,
        planned_caches=True,
    )
    plan = analysis_planner.build_plan(
        keypoint_plan=keypoint_plan,
        run_root=tmp_path / "combined",
        mask_run_label="masks_with_cache",
        mask_inference_resources=LsfResources(
            queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
        ),
        mask_finalization_resources=LsfResources(
            queue="short", ncores=16, mem_gb=32
        ),
        cleanup_roi_caches=True,
        roi_cache_cleanup_allowed_root=tmp_path / "caches",
    )

    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    assert jobs["predict:target_0"].dependency.upstream_job_keys == (
        "cache:target_0",
    )
    assert jobs["mask_infer:target_0"].dependency.upstream_job_keys == (
        "cache:target_0",
    )
    assert jobs["refine:target_0"].dependency.upstream_job_keys == (
        "predict:target_0",
    )
    assert jobs["keypoint_bundle_activation:target_0"].dependency.upstream_job_keys == (
        "refine:target_0",
        "mask_infer:target_0",
    )
    assert jobs[
        "keypoint_coordinate_successor:target_0"
    ].dependency.upstream_job_keys == ("keypoint_bundle_activation:target_0",)
    assert jobs["mask_finalize:target_0"].dependency.upstream_job_keys == (
        "mask_infer:target_0",
        "keypoint_coordinate_successor:target_0",
    )
    assert jobs["mask_publish:target_0"].dependency.upstream_job_keys == (
        "mask_finalize:target_0",
    )
    assert [
        fragment["fragment_id"]
        for fragment in plan.lsf_workflow.to_json()["metadata"]["fragments"]
    ] == [
        "roi_cache",
        "keypoints",
        "keypoint_authority",
        "subject_masks",
        "analysis_validation",
        "cache_cleanup",
    ]
    assert plan.targets[0].roi_cache_manifest_sha256 is None
    assert plan.targets[0].roi_cache_availability == "planned"
    assert plan.targets[0].roi_cache_producer_job_key == "cache:target_0"

    analysis_planner.materialize_plan_bundle(plan)
    contract_path = plan.run_root / "cache_contracts" / "target_0.json"
    assert json.loads(contract_path.read_text(encoding="utf-8")) == dict(
        plan.targets[0].roi_cache_contract
    )


def test_whole_recording_analysis_limits_active_targets_with_rolling_gate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    keypoint_plan = _build_plan(
        tmp_path,
        monkeypatch,
        target_count=10,
        planned_caches=True,
    )
    plan = analysis_planner.build_plan(
        keypoint_plan=keypoint_plan,
        run_root=tmp_path / "combined",
        mask_run_label="masks_with_concurrency_gate",
        mask_inference_resources=LsfResources(
            queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
        ),
        mask_finalization_resources=LsfResources(
            queue="short", ncores=16, mem_gb=32
        ),
        max_active_targets=8,
    )

    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    assert plan.max_active_targets == 8
    assert plan.targets[7].target_concurrency_gate_job_key is None
    assert plan.targets[8].target_concurrency_gate_job_key == "mask_publish:target_0"
    assert plan.targets[9].target_concurrency_gate_job_key == "mask_publish:target_1"
    assert jobs["cache:target_8"].dependency.upstream_job_keys == (
        "mask_publish:target_0",
    )
    assert jobs["cache:target_9"].dependency.upstream_job_keys == (
        "mask_publish:target_1",
    )
    assert jobs["predict:target_8"].dependency.upstream_job_keys == (
        "cache:target_8",
    )
    assert jobs["mask_infer:target_8"].dependency.upstream_job_keys == (
        "cache:target_8",
    )
    assert jobs["cache:target_8"].metadata["target_concurrency_gate_job_key"] == (
        "mask_publish:target_0"
    )
    assert plan.lsf_workflow.metadata["target_concurrency_contract"] == (
        "rolling_finalization_gate_v1"
    )


def test_rolling_gate_applies_after_shared_cache_bundle_without_cycle(
    tmp_path: Path,
    monkeypatch,
) -> None:
    keypoint_plan = _build_plan(
        tmp_path,
        monkeypatch,
        target_count=2,
        planned_caches=True,
        shared_cache_bundle=True,
    )
    plan = analysis_planner.build_plan(
        keypoint_plan=keypoint_plan,
        run_root=tmp_path / "combined",
        mask_run_label="masks_shared_cache_bundle",
        mask_inference_resources=LsfResources(
            queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
        ),
        mask_finalization_resources=LsfResources(
            queue="short", ncores=16, mem_gb=32
        ),
        max_active_targets=1,
    )

    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    assert jobs["cache_bundle:000"].dependency is None
    assert jobs["predict:target_1"].dependency.upstream_job_keys == (
        "cache_bundle:000",
        "mask_publish:target_0",
    )
    assert jobs["mask_infer:target_1"].dependency.upstream_job_keys == (
        "cache_bundle:000",
        "mask_publish:target_0",
    )
    assert [job.job_key for job in plan.lsf_workflow.topological_jobs()].index(
        "cache_bundle:000"
    ) < [job.job_key for job in plan.lsf_workflow.topological_jobs()].index(
        "mask_finalize:target_0"
    )


def test_whole_recording_v2_ignores_legacy_row_shard_override(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = _build_plan(
        tmp_path,
        monkeypatch,
        target_count=1,
        keypoint_roi_shard_rows=None,
    )
    prediction = next(
        job for job in plan.lsf_workflow.jobs if job.job_key == "predict:target_0"
    )

    assert plan.keypoint_storage["requested"]["legacy_keypoint_roi_shard_rows"] is None
    assert plan.keypoint_storage["requested"]["effect_on_v2_publication"] == "none"
    assert plan.keypoint_storage["effective"]["keypoint_storage_layout"] == (
        "shared_byte_planned_indexed_sharding_v1"
    )
    assert "--no-keypoint-sharding" not in prediction.command
    assert "--keypoint-roi-shard-rows" not in prediction.command


def test_plan_bundle_is_durable_and_apply_submits_only_through_shared_backend(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    payload = planner.materialize_plan_bundle(plan)

    assert payload["target_count"] == 1
    assert json.loads((plan.run_root / "plan.json").read_text(encoding="utf-8"))[
        "schema"
    ] == planner.PLAN_SCHEMA
    assert (plan.run_root / "zarr_paths.txt").read_text(encoding="utf-8").strip() == str(
        plan.targets[0].target.analysis_zarr
    )
    assert (plan.run_root / "status").is_dir()

    job_ids = iter(("101", "102", "103"))
    calls: list[list[str]] = []

    def fake_runner(argv, **_kwargs):
        calls.append(list(argv))
        return SimpleNamespace(
            returncode=0,
            stdout=f"Job <{next(job_ids)}> is submitted to queue <test>.",
            stderr="",
        )

    result = planner.apply_plan(plan, runner=fake_runner)

    assert result["status"] == "submitted"
    assert [call[call.index("-J") + 1] for call in calls] == [
        plan.lsf_workflow.topological_jobs()[0].job_name,
        plan.lsf_workflow.topological_jobs()[1].job_name,
        plan.lsf_workflow.topological_jobs()[2].job_name,
    ]
    assert calls[1][calls[1].index("-w") + 1] == "done(101)"
    assert calls[2][calls[2].index("-w") + 1] == "done(102)"


def test_plan_refuses_existing_deterministic_output(tmp_path: Path, monkeypatch) -> None:
    manifest, _repo, _registry, _model = _make_inputs(tmp_path, target_count=1)
    target = planner.load_target_manifest(manifest)[0]
    collision = (
        target.analysis_zarr
        / "keypoints_runs"
        / "keypoints_goodcopbadcop_20260710"
    )
    collision.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="Planned output already exists"):
        _build_plan(tmp_path, monkeypatch, target_count=1)


class _FakeGroup(dict):
    def __init__(self, **attrs: object) -> None:
        super().__init__()
        self.attrs = dict(attrs)


def test_keypoint_input_dag_accepts_large_cache_when_other_sources_are_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    crop = _FakeGroup(
        crop_storage_mode="geometry_only",
        roi_size=[348, 348],
        crop_signature="signature-a",
        crop_revision=0,
        source_pixels="acquisition_crop_video",
        source_crop_video_path=str(tmp_path / "missing_crop.mp4"),
    )
    crop["roi_coordinates_full"] = SimpleNamespace(shape=(2, 2))
    crop["frame_indices"] = SimpleNamespace(shape=(2,))
    crop_parent = _FakeGroup()
    crop_parent["crop_001"] = crop
    root = _FakeGroup()
    root["crop_runs"] = crop_parent
    monkeypatch.setattr(
        common_mod,
        "open_zarr_group_direct",
        lambda *_args, **_kwargs: root,
    )
    monkeypatch.setattr(
        common_mod,
        "is_run_complete_in_parent",
        lambda *_args, **_kwargs: True,
    )
    cache = common_mod.FlatRoiCacheBinding(
        manifest_path=tmp_path / "cache.json",
        manifest_sha256="a" * 64,
        payload_path=tmp_path / "cache.bin",
        crop_run="crop_001",
        cache_key="cache-a",
        crop_signature="signature-a",
        crop_revision=0,
        shape=(2, 348, 348),
        total_bytes=2 * 348 * 348,
        payload_sha256=None,
        pixel_contract=orange_mono_pynvvc_luma_pixel_contract(),
    )

    capability = common_mod.validate_keypoint_input_dag(
        analysis_zarr=tmp_path / "analysis.zarr",
        cache=cache,
        min_roi_size=348,
    )

    assert capability.selected_source == "flat_roi_cache"
    assert capability.flat_roi_cache_eligible is True
    assert capability.persisted_roi_images_eligible is False
    assert capability.acquisition_crop_video_eligible is False
    assert capability.acquisition_crop_video_probe_status == "not_available"
    assert capability.rejected_sources == {
        "persisted_roi_images": "missing",
        "acquisition_crop_video": "missing_video_file",
    }


def test_keypoint_input_dag_rejects_crop_below_zebrafish_minimum(
    tmp_path: Path,
    monkeypatch,
) -> None:
    crop = _FakeGroup(
        crop_storage_mode="geometry_only",
        roi_size=[320, 320],
        crop_signature="signature-a",
        crop_revision=0,
    )
    crop["roi_coordinates_full"] = SimpleNamespace(shape=(2, 2))
    crop["frame_indices"] = SimpleNamespace(shape=(2,))
    crop_parent = _FakeGroup()
    crop_parent["crop_001"] = crop
    root = _FakeGroup()
    root["crop_runs"] = crop_parent
    monkeypatch.setattr(
        common_mod,
        "open_zarr_group_direct",
        lambda *_args, **_kwargs: root,
    )
    monkeypatch.setattr(
        common_mod,
        "is_run_complete_in_parent",
        lambda *_args, **_kwargs: True,
    )
    cache = common_mod.FlatRoiCacheBinding(
        manifest_path=tmp_path / "cache.json",
        manifest_sha256="a" * 64,
        payload_path=tmp_path / "cache.bin",
        crop_run="crop_001",
        cache_key="cache-a",
        crop_signature="signature-a",
        crop_revision=0,
        shape=(2, 320, 320),
        total_bytes=2 * 320 * 320,
        payload_sha256=None,
    )

    with pytest.raises(ValueError, match="requires at least 348x348"):
        common_mod.validate_keypoint_input_dag(
            analysis_zarr=tmp_path / "analysis.zarr",
            cache=cache,
            min_roi_size=348,
        )


def test_registered_geometry_keypoint_guard_requires_exact_finalized_crop_lineage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    gate = {
        "requirement": "required",
        "status": "applied",
        "applied": True,
        "gate_run": "gate_001",
        "selection_digest": "a" * 64,
    }
    crop = _FakeGroup(
        source_refined_run_id="refined_final",
        source_refined_manifest_digest="b" * 64,
        source_registered_detection_gate_requirement="required",
        source_registered_detection_gate=gate,
    )
    crop_parent = _FakeGroup()
    crop_parent["crop_001"] = crop
    root = _FakeGroup()
    root["crop_runs"] = crop_parent
    source_run = SimpleNamespace(
        attrs={
            "finalized_recording_authority": True,
            "immutable_snapshot": True,
            "registered_detection_gate_requirement": "required",
            "registered_detection_gate": gate,
        }
    )
    monkeypatch.setattr(common_mod, "open_zarr_group_direct", lambda *_a, **_k: root)
    monkeypatch.setattr(
        common_mod,
        "is_run_complete_in_parent",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        common_mod,
        "bind_refined_detection_crop_source",
        lambda *_args, **_kwargs: SimpleNamespace(
            manifest={"payload_digest": "b" * 64},
            run_group=source_run,
        ),
    )

    result = common_mod.validate_registered_geometry_crop_authority(
        analysis_zarr=tmp_path / "analysis.zarr",
        crop_run="crop_001",
        registered_gate_requirement="required",
        registered_gate_run="gate_001",
    )
    assert result["source_refined_run"] == "refined_final"
    assert result["gate_applied"] is True

    with pytest.raises(ValueError, match="different registered gate"):
        common_mod.validate_registered_geometry_crop_authority(
            analysis_zarr=tmp_path / "analysis.zarr",
            crop_run="crop_001",
            registered_gate_requirement="required",
            registered_gate_run="gate_other",
        )


def test_candidate_validator_requires_all_four_v2_runs_in_plan(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    _write_json(
        run_root / "plan.json",
        {
            "schema": planner.PLAN_SCHEMA,
            "targets": [
                {
                    "target": {
                        "target_id": "target_a",
                        "recording_id": "recording_a",
                        "analysis_zarr": str(tmp_path / "recording_analysis.zarr"),
                    },
                    "run_names": {
                        "keypoint_run": "raw",
                        "refined_keypoint_run": "refined",
                    },
                    "model": {
                        "set_id": "pose_set",
                        "run_id": "pose_run",
                        "model_sha256": "a" * 64,
                    },
                    "cache": {"crop_run": "crop_001"},
                    "finalization_result": str(run_root / "finalization" / "a.json"),
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="incomplete"):
        registry_finalize_mod.finalize_registry(
            run_root,
            registry_path=tmp_path / "registry.sqlite",
            apply=False,
        )


def test_candidate_validator_forbids_registry_or_selector_activation(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="separate reviewed selector/registry"):
        registry_finalize_mod.finalize_registry(
            tmp_path / "run",
            registry_path=tmp_path / "registry.sqlite",
            apply=True,
        )


def _registry_update_plan(tmp_path: Path, monkeypatch, **kwargs):
    keypoint_plan = _build_plan(tmp_path, monkeypatch, target_count=2)
    return analysis_planner.build_plan(
        keypoint_plan=keypoint_plan,
        run_root=tmp_path / "combined",
        mask_run_label="registry_update_masks",
        mask_inference_resources=LsfResources(
            queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
        ),
        mask_finalization_resources=LsfResources(
            queue="short", ncores=16, mem_gb=32
        ),
        **kwargs,
    )


def test_analysis_plan_never_plans_a_registry_job(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _registry_update_plan(tmp_path, monkeypatch)
    document = plan.to_json()
    keys = [job["job_key"] for job in document["lsf_workflow"]["jobs"]]
    assert "registry_finalize" not in keys
    assert "analysis_validate" in keys
    record = document["deferred_registry_update"]
    assert record["registry_update"] == "none"
    assert record["status"] == "deferred_to_workstation_rescan"
    assert record["omitted_registry_job_keys"] == ["registry_finalize"]
    assert record["analysis_zarrs"] == [
        target["analysis_zarr"] for target in document["targets"]
    ]
    assert record["rescan_argv"][2] == "fisheye.utils.registry_rescan"
    assert "--reconcile-step-status" in record["rescan_argv"]
    # The option that used to choose between a cluster job and no job is gone.
    with pytest.raises(TypeError):
        _registry_update_plan(tmp_path, monkeypatch, registry_update="job")


def test_analysis_cache_cleanup_waits_on_the_plans_last_check(
    tmp_path: Path, monkeypatch
) -> None:
    def cleanup_job(**kwargs):
        plan = _registry_update_plan(
            tmp_path,
            monkeypatch,
            cleanup_roi_caches=True,
            roi_cache_cleanup_allowed_root=tmp_path / "caches",
            **kwargs,
        )
        jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
        return jobs, jobs["roi_cache_cleanup"]

    # Cleanup waits on the independent output validation; no registry job
    # is planned.
    jobs, cleanup = cleanup_job()
    assert "registry_finalize" not in jobs
    assert cleanup.dependency.upstream_job_keys == ("analysis_validate",)
    assert cleanup.metadata["gated_on_job_key"] == "analysis_validate"
    # Without the validation nothing would guard the deletion: refused.
    with pytest.raises(ValueError, match="ROI-cache cleanup waits on the analysis validation"):
        cleanup_job(validate_outputs=False)


def _publication_worker_flags(command) -> dict[str, str]:
    flags = (
        "--core-physical-unit-workers",
        "--quality-compute-workers",
        "--cache-compute-workers",
    )
    return {
        flag: command[command.index(flag) + 1] for flag in flags if flag in command
    }


def test_subject_mask_publication_gets_its_own_default_resources_and_workers(
    tmp_path: Path, monkeypatch
) -> None:
    validation = LsfResources(queue="short", ncores=1, mem_gb=16, walltime="1:00")
    plan = _registry_update_plan(
        tmp_path, monkeypatch, validation_resources=validation
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    default = analysis_planner.DEFAULT_SUBJECT_MASK_PUBLICATION_RESOURCES
    assert default == LsfResources(
        queue="short", ncores=8, mem_gb=3, walltime="1:00"
    )
    for key in ("mask_publish:target_0", "mask_publish:target_1"):
        job = jobs[key]
        # Publication no longer inherits the one-core validation resources.
        assert job.resources == default
        assert job.metadata["publication_workers"] == 8
        assert job.metadata["quality_compute_workers"] == 1
        assert _publication_worker_flags(job.command) == {
            "--core-physical-unit-workers": "8",
            "--quality-compute-workers": "1",
            "--cache-compute-workers": "8",
        }
    assert jobs["analysis_validate"].resources == validation


def test_subject_mask_publication_resources_change_only_publication_jobs(
    tmp_path: Path, monkeypatch
) -> None:
    custom = LsfResources(queue="local", ncores=3, mem_gb=20, walltime="3:30")
    default_plan = _registry_update_plan(tmp_path, monkeypatch).to_json()
    custom_plan = _registry_update_plan(
        tmp_path, monkeypatch, publication_resources=custom
    )
    custom_jobs = {job.job_key: job for job in custom_plan.lsf_workflow.jobs}
    for key in ("mask_publish:target_0", "mask_publish:target_1"):
        assert custom_jobs[key].resources == custom
        assert _publication_worker_flags(custom_jobs[key].command) == {
            "--core-physical-unit-workers": "3",
            "--quality-compute-workers": "1",
            "--cache-compute-workers": "3",
        }
    custom_json = custom_plan.to_json()
    default_jobs = default_plan.pop("lsf_workflow")["jobs"]
    changed_jobs = custom_json.pop("lsf_workflow")["jobs"]
    assert custom_json == default_plan
    assert [job["job_key"] for job in changed_jobs] == [
        job["job_key"] for job in default_jobs
    ]
    for before, after in zip(default_jobs, changed_jobs, strict=True):
        if before["job_key"].startswith("mask_publish:"):
            continue
        assert after == before


class _StopAfterBuildPlan(Exception):
    pass


def _cli_publication_resources(monkeypatch, extra: list[str]) -> dict:
    captured: dict = {}
    monkeypatch.setattr(
        analysis_planner.keypoints, "build_plan", lambda **kwargs: object()
    )

    def capture(**kwargs):
        captured.update(kwargs)
        raise _StopAfterBuildPlan

    monkeypatch.setattr(analysis_planner, "build_plan", capture)
    argv = [
        "--manifest", "m.json", "--run-label", "r", "--run-root", "root",
        "--model-set-id", "s", "--model-run-id", "m",
        "--model-input-contract", "c.json", "--palette-commit", "a" * 40,
        "--dry-run",
        *extra,
    ]
    with pytest.raises(_StopAfterBuildPlan):
        analysis_planner.main(argv)
    return captured


def test_subject_mask_publication_cli_resource_options(monkeypatch) -> None:
    defaults = _cli_publication_resources(monkeypatch, [])
    assert defaults["publication_resources"] == LsfResources(
        queue="short", ncores=8, mem_gb=3, walltime="1:00"
    )
    # The CLI's one-core validation job keeps its own resources.
    assert defaults["validation_resources"] == LsfResources(
        queue="short", ncores=1, mem_gb=16, walltime="1:00"
    )
    custom = _cli_publication_resources(
        monkeypatch,
        [
            "--publication-queue", "local",
            "--publication-ncores", "4",
            "--publication-mem-gb", "12",
            "--publication-walltime", "1:30",
        ],
    )
    assert custom["publication_resources"] == LsfResources(
        queue="local", ncores=4, mem_gb=12, walltime="1:30"
    )
    # Without --publication-mem-gb the per-slot memory follows the cores.
    derived = _cli_publication_resources(
        monkeypatch, ["--publication-ncores", "16"]
    )
    assert derived["publication_resources"].mem_gb == (
        analysis_planner.subject_mask_publication_memory_gb(16)[1]
    )


def _cli_gpu_job_resources(monkeypatch, extra: list[str]) -> dict:
    captured: dict = {}

    def capture_keypoints(**kwargs):
        captured["prediction_resources"] = kwargs["prediction_resources"]
        return object()

    def capture_analysis(**kwargs):
        captured["mask_inference_resources"] = kwargs["mask_inference_resources"]
        raise _StopAfterBuildPlan

    monkeypatch.setattr(analysis_planner.keypoints, "build_plan", capture_keypoints)
    monkeypatch.setattr(analysis_planner, "build_plan", capture_analysis)
    argv = [
        "--manifest", "m.json", "--run-label", "r", "--run-root", "root",
        "--model-set-id", "s", "--model-run-id", "m",
        "--model-input-contract", "c.json", "--palette-commit", "a" * 40,
        "--dry-run",
        *extra,
    ]
    with pytest.raises(_StopAfterBuildPlan):
        analysis_planner.main(argv)
    return captured


def test_gpu_job_run_limits_are_cli_options_and_unset_by_default(monkeypatch) -> None:
    defaults = _cli_gpu_job_resources(monkeypatch, [])
    assert defaults["prediction_resources"] == LsfResources(
        queue="gpu_l4", ncores=4, mem_gb=32, gpus=1
    )
    assert defaults["mask_inference_resources"] == LsfResources(
        queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
    )
    assert defaults["prediction_resources"].walltime is None
    assert defaults["mask_inference_resources"].walltime is None

    custom = _cli_gpu_job_resources(
        monkeypatch,
        ["--prediction-walltime", "3:00", "--mask-inference-walltime", "4:00"],
    )
    assert custom["prediction_resources"] == LsfResources(
        queue="gpu_l4", ncores=4, mem_gb=32, gpus=1, walltime="3:00"
    )
    assert custom["mask_inference_resources"] == LsfResources(
        queue="gpu_l4", ncores=8, mem_gb=48, gpus=1, walltime="4:00"
    )
    # Each option changes only its own job.
    only_masks = _cli_gpu_job_resources(
        monkeypatch, ["--mask-inference-walltime", "4:00"]
    )
    assert only_masks["prediction_resources"].walltime is None
    assert only_masks["mask_inference_resources"].walltime == "4:00"


def test_mask_inference_run_limit_reaches_the_bsub_command(
    tmp_path: Path,
    monkeypatch,
) -> None:
    keypoint_plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    resources = LsfResources(queue="short", ncores=1, mem_gb=8, walltime="1:00")
    walltimes: dict[str | None, str | None] = {}
    for walltime in (None, "4:00"):
        plan = analysis_planner.build_plan(
            keypoint_plan=keypoint_plan,
            run_root=tmp_path / f"analysis_{walltime}",
            mask_run_label="masks_test",
            mask_inference_resources=LsfResources(
                queue="gpu_l4", ncores=8, mem_gb=48, gpus=1, walltime=walltime
            ),
            mask_finalization_resources=resources,
        )
        inference = next(
            job
            for job in plan.lsf_workflow.jobs
            if job.job_key.startswith("mask_infer:")
        )
        bsub = analysis_planner.build_bsub_command(inference)
        walltimes[walltime] = bsub[bsub.index("-W") + 1] if "-W" in bsub else None
    assert walltimes == {None: None, "4:00": "4:00"}


def test_subject_mask_publication_memory_formula() -> None:
    # Workstation-measured driver peak (3.2 / 9.4 / 9.9 GB at 1 / 8 / 16
    # workers) plus 0.45 GB per spawned worker, x 1.25.
    estimate = analysis_planner.subject_mask_publication_memory_gb
    assert estimate(1) == (round((3.2 + 0.45) * 1.25, 2), 5)
    assert estimate(8) == (round((9.4 + 8 * 0.45) * 1.25, 2), 3)
    assert estimate(16) == (round((9.9 + 16 * 0.45) * 1.25, 2), 2)
    for cores in (1, 2, 4, 8, 12, 16, 24, 32, 48):
        total, per_slot = estimate(cores)
        assert per_slot * cores >= total


def test_subject_mask_finalization_memory_follows_the_measurement(
    monkeypatch,
) -> None:
    # Workstation-measured published-layout finalization: 1.2 GB of
    # non-worker processes plus 1.83 GB per worker (largest worker), x 1.25.
    estimate = analysis_planner.subject_mask_finalization_memory_gb
    assert estimate(16) == (round((1.2 + 16 * 1.83) * 1.25, 2), 3)
    for cores in (1, 2, 4, 8, 12, 16, 24, 32):
        total, per_slot = estimate(cores)
        assert per_slot * cores >= total
    defaults = _cli_publication_resources(monkeypatch, [])
    assert defaults["mask_finalization_resources"] == LsfResources(
        queue="short", ncores=16, mem_gb=estimate(16)[1]
    )
    assert defaults["mask_finalize_num_workers"] == 16


def test_mask_finalization_and_publication_pin_native_threads(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _registry_update_plan(tmp_path, monkeypatch)
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    expected = ["OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1"]
    checked = 0
    for key, job in jobs.items():
        if not key.startswith(("mask_publish:", "mask_finalize:")):
            continue
        command = list(job.command)
        separator = command.index("--")
        runtime_env = [
            command[index + 1]
            for index in range(separator)
            if command[index] == "--env"
        ]
        assert runtime_env == expected, key
        assert job.metadata["native_thread_environment"] == {
            item.split("=")[0]: "1" for item in expected
        }
        checked += 1
    assert checked >= 2
    publish = jobs["mask_publish:target_0"]
    assert publish.metadata["requested_resources"] == publish.resources.to_json()
    assert publish.metadata["estimated_memory_total_gb"] == (
        analysis_planner.subject_mask_publication_memory_gb(8)[0]
    )



def _set_root_attrs(zarr_path: Path, attributes: dict) -> None:
    _write_json(
        zarr_path / "zarr.json",
        {"zarr_format": 3, "node_type": "group", "attributes": attributes},
    )


def _active_authority(raw_run: str) -> dict:
    return {
        "schema_id": "palette.keypoint_v2.bundle_authority",
        "crop": {"run_id": "crop_001"},
        "members": {
            "raw_keypoints": {"run_id": raw_run},
            "keypoint_quality": {"run_id": "keypoint_quality_old"},
            "refined_keypoints": {"run_id": "refined_keypoints_old"},
            "body_frame": {"run_id": "body_frame_old"},
        },
    }


def _target_zarr(tmp_path: Path, index: int) -> Path:
    return (
        tmp_path
        / "recordings"
        / f"target_{index}"
        / "zarr"
        / f"target_{index}_analysis.zarr"
    )


def test_keypoint_authority_jobs_order_mask_finalization_after_the_successor(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _registry_update_plan(tmp_path, monkeypatch)
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    order = [job.job_key for job in plan.lsf_workflow.topological_jobs()]

    for index in range(2):
        target = f"target_{index}"
        activation = f"keypoint_bundle_activation:{target}"
        successor = f"keypoint_coordinate_successor:{target}"
        assert jobs[activation].dependency.upstream_job_keys == (
            f"refine:{target}",
            f"mask_infer:{target}",
        )
        assert jobs[successor].dependency.upstream_job_keys == (activation,)
        assert jobs[f"mask_finalize:{target}"].dependency.upstream_job_keys == (
            f"mask_infer:{target}",
            successor,
        )
        assert order.index(f"refine:{target}") < order.index(activation)
        assert order.index(activation) < order.index(successor)
        assert order.index(successor) < order.index(f"mask_finalize:{target}")

        # Mask inference keeps running beside keypoints: no keypoint job is
        # upstream of it, directly or transitively.
        upstream: set[str] = set()
        frontier = [f"mask_infer:{target}"]
        while frontier:
            dependency = jobs[frontier.pop()].dependency
            for key in dependency.upstream_job_keys if dependency else ():
                if key not in upstream:
                    upstream.add(key)
                    frontier.append(key)
        assert not any(
            key.split(":", 1)[0]
            in {
                "predict",
                "refine",
                "keypoint_bundle_activation",
                "keypoint_coordinate_successor",
            }
            for key in upstream
        )

    document = plan.to_json()
    metadata = document["lsf_workflow"]["metadata"]
    fragments = {item["fragment_id"]: item for item in metadata["fragments"]}
    assert fragments["keypoint_authority"]["provides"] == [
        "keypoint_coordinate_successor"
    ]
    assert "keypoint_coordinate_successor" in fragments["subject_masks"]["requires"]
    assert metadata["assignment_keypoint_source"] == {
        "group": "keypoints_runs",
        "run": "keypoint_coordinate_successor",
        "eye_angle_profile": "direct",
    }
    assert document["deferred_registry_update"]["status"] == (
        "deferred_to_workstation_rescan"
    )


def test_keypoint_authority_jobs_render_plan_then_apply_commands(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _registry_update_plan(tmp_path, monkeypatch)
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    keypoint_root = tmp_path / "run"
    zarr_path = _target_zarr(tmp_path, 0)
    target = plan.to_json()["targets"][0]
    assert target["keypoint_successor_run"] == (
        "keypoints_coordinate_successor_goodcopbadcop_20260710"
    )

    activation = jobs["keypoint_bundle_activation:target_0"]
    successor = jobs["keypoint_coordinate_successor:target_0"]
    assert activation.resources == analysis_planner.DEFAULT_KEYPOINT_ACTIVATION_RESOURCES
    assert successor.resources == analysis_planner.DEFAULT_KEYPOINT_SUCCESSOR_RESOURCES
    assert activation.resources.queue == successor.resources.queue == "short"
    assert activation.resources.walltime == successor.resources.walltime == "1:00"
    for job in (activation, successor):
        assert "PALETTE_DISABLE_REGISTRY_WRITES=1" in job.command
        assert "--registry" not in job.command
        assert job.metadata["registry_access"] == "none"
        assert job.metadata["prior_authority_at_plan"] is None
    assert activation.metadata["commits_root_keypoint_bundle_authority"] is True
    assert successor.metadata["commits_root_keypoint_bundle_authority"] is False

    def worker(job: LsfJob) -> list[str]:
        command = list(job.command)
        return command[command.index("--") + 1 :]

    def flag(argv: list[str], name: str) -> str:
        return argv[argv.index(name) + 1]

    argv = worker(activation)
    assert argv[1:5] == [
        "-m",
        "fisheye.cluster.keypoints.recording_authority",
        "activation",
        "--analysis-zarr",
    ]
    assert flag(argv, "--analysis-zarr") == str(zarr_path)
    assert flag(argv, "--crop-run") == "crop_001"
    assert flag(argv, "--raw-run") == "keypoints_goodcopbadcop_20260710"
    assert flag(argv, "--quality-run") == "keypoint_quality_goodcopbadcop_20260710"
    assert flag(argv, "--refined-run") == "refined_keypoints_goodcopbadcop_20260710"
    assert flag(argv, "--body-frame-run") == "body_frame_goodcopbadcop_20260710"
    assert flag(argv, "--plan-json") == str(
        keypoint_root / "activation" / "target_0.plan.json"
    )
    assert flag(argv, "--apply-json") == str(
        keypoint_root / "activation" / "target_0.apply.json"
    )
    assert flag(argv, "--job-json") == str(
        keypoint_root / "activation" / "target_0.job.json"
    )
    assert "--replace-active-raw-run" not in argv

    argv = worker(successor)
    assert argv[3] == "successor"
    assert flag(argv, "--successor-run") == (
        "keypoints_coordinate_successor_goodcopbadcop_20260710"
    )
    assert flag(argv, "--keypoint-model-path") == str(tmp_path / "model.pt")
    assert flag(argv, "--inspect-json") == str(
        keypoint_root / "successor" / "target_0.inspect.json"
    )
    assert flag(argv, "--job-json") == str(
        keypoint_root / "successor" / "target_0.job.json"
    )
    expected_outputs = [
        successor.command[index + 1]
        for index, part in enumerate(successor.command)
        if part == "--expected-output"
    ]
    assert str(
        zarr_path / "keypoints_runs" / "keypoints_coordinate_successor_goodcopbadcop_20260710"
    ) in expected_outputs


def test_keypoint_authority_plan_refuses_a_different_active_bundle_unless_named(
    tmp_path: Path, monkeypatch
) -> None:
    keypoint_plan = _build_plan(tmp_path, monkeypatch, target_count=2)
    _set_root_attrs(
        _target_zarr(tmp_path, 0),
        {
            "keypoint_bundle_authority": _active_authority("keypoints_old_label"),
            "keypoint_bundle_authority_generation": 3,
        },
    )

    def build(**kwargs):  # noqa: ANN003, ANN202
        return analysis_planner.build_plan(
            keypoint_plan=keypoint_plan,
            run_root=tmp_path / "combined",
            mask_run_label="replacement_masks",
            mask_inference_resources=LsfResources(
                queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
            ),
            mask_finalization_resources=LsfResources(
                queue="short", ncores=16, mem_gb=32
            ),
            **kwargs,
        )

    with pytest.raises(ValueError, match="'keypoints_old_label'"):
        build()
    with pytest.raises(ValueError, match="'keypoints_old_label'"):
        build(replace_active_keypoint_raw_runs=("keypoints_other",))

    plan = build(replace_active_keypoint_raw_runs=("keypoints_old_label",))

    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    activation = jobs["keypoint_bundle_activation:target_0"]
    command = list(activation.command)
    assert command[command.index("--replace-active-raw-run") + 1] == (
        "keypoints_old_label"
    )
    prior = activation.metadata["prior_authority_at_plan"]
    assert prior["raw_run"] == "keypoints_old_label"
    assert prior["generation"] == 3
    assert len(prior["authority_digest"]) == 64
    # The other recording has no authority and needs no flag.
    assert "--replace-active-raw-run" not in jobs[
        "keypoint_bundle_activation:target_1"
    ].command
    assert plan.to_json()["targets"][0]["keypoint_authority"][
        "replace_active_raw_run"
    ] == "keypoints_old_label"


def test_keypoint_authority_plan_refuses_unused_replacement_names(
    tmp_path: Path, monkeypatch
) -> None:
    with pytest.raises(ValueError, match="names no active keypoint bundle"):
        _registry_update_plan(
            tmp_path,
            monkeypatch,
            replace_active_keypoint_raw_runs=("keypoints_not_active",),
        )


def test_keypoint_authority_plan_refuses_a_lease_or_existing_successor(
    tmp_path: Path, monkeypatch
) -> None:
    keypoint_plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    zarr_path = _target_zarr(tmp_path, 0)

    def build():  # noqa: ANN202
        return analysis_planner.build_plan(
            keypoint_plan=keypoint_plan,
            run_root=tmp_path / "combined",
            mask_run_label="guard_masks",
            mask_inference_resources=LsfResources(
                queue="gpu_l4", ncores=8, mem_gb=48, gpus=1
            ),
            mask_finalization_resources=LsfResources(
                queue="short", ncores=16, mem_gb=32
            ),
        )

    _set_root_attrs(zarr_path, {"keypoint_bundle_authority_lease": {"owner": "x"}})
    with pytest.raises(ValueError, match="activation lease"):
        build()

    _set_root_attrs(zarr_path, {})
    successor = (
        zarr_path / "keypoints_runs" / "keypoints_coordinate_successor_goodcopbadcop_20260710"
    )
    successor.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="coordinate successor already exists"):
        build()
    assert successor.is_dir()

    successor.rmdir()
    (zarr_path / "zarr.json").unlink()
    with pytest.raises(ValueError, match="root metadata"):
        build()


def test_analysis_cli_accepts_repeated_replacement_names() -> None:
    parser = analysis_planner._build_parser()  # noqa: SLF001
    action = next(
        action
        for action in parser._actions  # noqa: SLF001
        if action.dest == "replace_active_keypoint_raw_run"
    )
    assert action.option_strings == ["--replace-active-keypoint-raw-run"]
    assert action.default == []
    namespace = SimpleNamespace()
    action(parser, namespace, "keypoints_a")
    action(parser, namespace, "keypoints_b")
    assert namespace.replace_active_keypoint_raw_run == ["keypoints_a", "keypoints_b"]
    assert action.default == []
