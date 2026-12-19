from __future__ import annotations

from pathlib import Path

import pytest

from fisheye.cluster.lsf import LsfExecutionMode, build_bsub_command
from fisheye.cluster.whole_video_detection import (
    AUTHORITATIVE_FULL_FRAME_ROLE,
    build_plan,
    discover_registry_whole_video_targets,
    materialize_plan_bundle,
)
from fisheye.cluster.clipped_detection import DetectionModelSpec
from fisheye.cluster.native_detection import NativeDetectionAuthoritySpec
from fisheye.cluster.native_detection_authority import NativeArchiveAuthority
from fisheye.registry.db import Registry


def _seed_recording(
    registry: Registry,
    root: Path,
    *,
    recording_id: str,
    camera_id: str,
    dataset_suffix: str = "",
    stream_role: str = AUTHORITATIVE_FULL_FRAME_ROLE,
) -> tuple[Path, Path]:
    recording_dir = root / recording_id
    zarr_path = recording_dir / "zarr" / f"{recording_id}{dataset_suffix}_analysis.zarr"
    video_path = recording_dir / "cams" / f"Cam{camera_id}_{recording_id}.mp4"
    zarr_path.mkdir(parents=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    (zarr_path / "zarr.json").write_text(
        '{"zarr_format":3,"node_type":"group","attributes":{}}\n',
        encoding="utf-8",
    )
    video_path.write_bytes(b"video")
    dataset_id = f"dataset_{recording_id}{dataset_suffix}"
    registry.upsert_dataset(
        dataset_id,
        session_uuid=f"session_{recording_id}",
        zarr_path=zarr_path,
        recording_id=recording_id,
        zarr_use="analysis",
        zarr_origin="recording_analysis",
    )
    registry.upsert_recording(
        recording_id=recording_id,
        session_uuid=f"session_{recording_id}",
        recording_name=recording_id,
        recording_path=str(recording_dir),
        recording_type="behavior",
        camera_id=camera_id,
    )
    registry.conn.execute(
        """
        INSERT INTO acquisition_video_streams (
            dataset_id, stream_key, recording_id, zarr_use, role, output_kind,
            camera_id, video_path, availability_status, inventory_status,
            video_exists, updated_utc
        ) VALUES (?, 'full', ?, 'analysis', ?, 'full', ?, ?, 'ok', 'complete', 1,
                  '2026-07-27T00:00:00Z')
        """,
        (dataset_id, recording_id, stream_role, camera_id, str(video_path)),
    )
    registry.conn.commit()
    return zarr_path, video_path


def _patch_native_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection._repo_commit",
        lambda _repo: "e" * 40,
    )

    def authority(target):
        camera = target.work_units[0].camera_serial
        pointer = NativeDetectionAuthoritySpec(
            record_ref=f"/analysis/acquisition_camera_frames/{camera}@record",
            record_sha256="a" * 64,
        )
        return NativeArchiveAuthority(
            recording_identity=target.recording_id,
            camera_serial=camera,
            n_frames=12,
            source_width=640,
            source_height=480,
            frame=pointer,
            pixel=pointer,
        )

    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection.load_native_archive_authority",
        authority,
    )


def test_registry_discovery_resolves_exact_authoritative_full_streams(
    tmp_path: Path,
) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        first_zarr, first_video = _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id="2026-07-21T19-38-32Z_arena_1_Batman",
            camera_id="2010093",
        )
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id="2026-07-21T19-38-32Z_arena_2_Batman",
            camera_id="2010094",
        )
        targets = discover_registry_whole_video_targets(
            registry,
            path_contains="Batman",
        )
    finally:
        registry.close()

    assert len(targets) == 2
    assert targets[0].target.analysis_zarr == first_zarr.resolve()
    assert targets[0].target.work_units[0].video_path == first_video.resolve()
    assert targets[0].target.work_units[0].frame_mapping.mode.value == "identity"
    assert targets[0].stream_role == AUTHORITATIVE_FULL_FRAME_ROLE


def test_registry_discovery_resolves_manifest_relative_full_video_path(
    tmp_path: Path,
) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        recording_id = "2026-08-10T17-20-55Z_arena_1_goodbatbadbat"
        _zarr_path, video_path = _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id=recording_id,
            camera_id="2010093",
        )
        registry.conn.execute(
            "UPDATE acquisition_video_streams SET video_path = ? WHERE recording_id = ?",
            (f"cams/{video_path.name}", recording_id),
        )
        registry.conn.commit()

        targets = discover_registry_whole_video_targets(
            registry,
            recording_ids=(recording_id,),
        )
    finally:
        registry.close()

    assert targets[0].target.work_units[0].video_path == video_path.resolve()


def test_registry_discovery_rejects_relative_full_video_escape(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        recording_id = "2026-08-10T17-20-55Z_arena_1_goodbatbadbat"
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id=recording_id,
            camera_id="2010093",
        )
        escaped = tmp_path / "recordings" / "outside.mp4"
        escaped.write_bytes(b"outside")
        registry.conn.execute(
            "UPDATE acquisition_video_streams SET video_path = '../outside.mp4' "
            "WHERE recording_id = ?",
            (recording_id,),
        )
        registry.conn.commit()

        with pytest.raises(ValueError, match="escapes the recording root"):
            discover_registry_whole_video_targets(
                registry,
                recording_ids=(recording_id,),
            )
    finally:
        registry.close()


def test_registry_discovery_fails_closed_on_ambiguous_analysis_dataset(
    tmp_path: Path,
) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        recording_id = "2026-07-21T19-38-32Z_arena_1_Batman"
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id=recording_id,
            camera_id="2010093",
        )
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id=recording_id,
            camera_id="2010093",
            dataset_suffix="_duplicate",
        )
        with pytest.raises(ValueError, match="one active analysis dataset"):
            discover_registry_whole_video_targets(
                registry,
                recording_ids=(recording_id,),
            )
    finally:
        registry.close()


def test_whole_video_cohort_is_one_bounded_atomic_detection_array(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry_path = tmp_path / "registry.sqlite"
    registry = Registry(registry_path)
    try:
        for index in range(3):
            _seed_recording(
                registry,
                tmp_path / "recordings",
                recording_id=f"2026-07-21T19-38-32Z_arena_{index + 1}_Batman",
                camera_id=str(2010093 + index),
            )
    finally:
        registry.close()

    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "py").write_text("#!/bin/sh\n", encoding="utf-8")
    model_path = tmp_path / "models" / "detect.pt"
    model_path.parent.mkdir()
    model_path.write_bytes(b"model")
    model = DetectionModelSpec(
        set_id="detect_set",
        run_id="detect_model_run",
        path=model_path,
        sha256="d" * 64,
    )
    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection.resolve_detection_model_for_targets",
        lambda *_args, **_kwargs: model,
    )
    _patch_native_authority(monkeypatch)

    run_root = tmp_path / "run"
    plan = build_plan(
        registry_path=registry_path,
        repo=repo,
        run_root=run_root,
        run_label="batman_detection_canary",
        detection_set_id=model.set_id,
        detection_run_id=model.run_id,
        path_contains="Batman",
        max_concurrent=2,
    )

    assert len(plan.targets) == 3
    assert len(plan.lsf_workflow.jobs) == 5
    job = plan.lsf_workflow.jobs[0]
    assert job.execution_group is not None
    assert job.execution_group.mode is LsfExecutionMode.ARRAY
    assert job.execution_group.max_concurrent == 2
    assert len(job.execution_group.tasks) == 3
    assert job.resources.gpus == 1
    assert job.resources.queue == "gpu_l4"
    assert build_bsub_command(job)[2].endswith("[1-3]%2")
    commands = [task.command for task in job.execution_group.tasks]
    assert all(
        "fisheye.utils.run_clipped_detection_work_unit" in command
        for command in commands
    )
    assert all("--frame-mapping-mode" in command for command in commands)
    assert all("identity" in command for command in commands)
    assert all("--model-sha256" in command for command in commands)
    assert len(
        {command[command.index("--target-zarr") + 1] for command in commands}
    ) == 3
    assert len({command[command.index("--video") + 1] for command in commands}) == 3
    assert all(
        publish.dependency.upstream_job_keys == (job.job_key,)
        for publish in plan.lsf_workflow.jobs[1:-1]
    )
    assert all(
        "fisheye.utils.assemble_clipped_native_detection"
        in " ".join(publish.command)
        for publish in plan.lsf_workflow.jobs[1:-1]
    )
    registry_job = plan.lsf_workflow.jobs[-1]
    assert registry_job.dependency.upstream_job_keys == tuple(
        publish.job_key for publish in plan.lsf_workflow.jobs[1:-1]
    )
    assert "fisheye.utils.registry_rescan" in registry_job.command
    assert plan.detect_run == "detect_batman_detection_canary_canonical_v3"
    assert plan.lsf_workflow.metadata is not None
    assert plan.lsf_workflow.metadata["target_count"] == 3

    first = materialize_plan_bundle(plan)
    second = materialize_plan_bundle(plan)
    assert first == second
    assert (run_root / "plan.json").is_file()
    assert (run_root / "lsf_plan.json").is_file()


def test_whole_video_registered_geometry_composes_canonical_postprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry_path = tmp_path / "registry.sqlite"
    registry = Registry(registry_path)
    try:
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id="2026-08-10T19-38-32Z_arena_1_goodbatbadbat",
            camera_id="2010093",
        )
    finally:
        registry.close()
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "py").write_text("#!/bin/sh\n", encoding="utf-8")
    model_path = tmp_path / "models" / "detect.pt"
    model_path.parent.mkdir()
    model_path.write_bytes(b"model")
    model = DetectionModelSpec(
        set_id="detect_set",
        run_id="detect_model_run",
        path=model_path,
        sha256="d" * 64,
    )
    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection.resolve_detection_model_for_targets",
        lambda *_args, **_kwargs: model,
    )
    _patch_native_authority(monkeypatch)

    plan = build_plan(
        registry_path=registry_path,
        repo=repo,
        run_root=tmp_path / "run",
        run_label="geometry_required",
        detection_set_id=model.set_id,
        detection_run_id=model.run_id,
        path_contains="goodbatbadbat",
        registered_gate_requirement="required",
        registered_gate_run="gate_exact_v1",
    )

    assert len(plan.lsf_workflow.jobs) == 6
    assert plan.quality_run == "detect_quality_geometry_required"
    assert plan.refined_run == "refined_detect_geometry_required"
    assert plan.crop_run == "crop_geometry_required"
    assert plan.registered_gate_requirement == "required"
    assert len(plan.postprocess_outputs) == 1
    publish, quality, refine, crop = plan.lsf_workflow.jobs[1:-1]
    assert publish.dependency.upstream_job_keys == (
        plan.lsf_workflow.jobs[0].job_key,
    )
    rendered_publish = " ".join(publish.command)
    assert "fisheye.utils.assemble_clipped_native_detection" in rendered_publish
    assert "--frame-mapping-mode identity" in rendered_publish
    assert "--run-id detect_geometry_required_canonical_v3" in rendered_publish
    assert quality.dependency.upstream_job_keys == (publish.job_key,)
    assert "detect_runs/detect_geometry_required_canonical_v3" in quality.command
    assert "--require-active-canonical-source" in quality.command
    rendered_refine = " ".join(refine.command)
    assert "--registered-gate-requirement required" in rendered_refine
    assert "--registered-gate-run gate_exact_v1" in rendered_refine
    assert "--detect-run detect_geometry_required_canonical_v3" in rendered_refine
    assert (
        "--canonical-detect-run detect_geometry_required_canonical_v3"
        in rendered_refine
    )
    assert rendered_refine.count("--require-active-canonical-source") == 2
    assert crop.dependency.upstream_job_keys == (refine.job_key,)
    rendered_crop = " ".join(crop.command)
    assert "--source-refined-run refined_detect_geometry_required" in rendered_crop
    assert "--registered-gate-requirement required" in rendered_crop
    assert "--registered-gate-run gate_exact_v1" in rendered_crop
    assert len(plan.crop_outputs) == 1
    registry_job = plan.lsf_workflow.jobs[-1]
    assert registry_job.dependency.upstream_job_keys == (crop.job_key,)
    assert plan.lsf_workflow.metadata["registered_dish_geometry"] == {
        "gate_requirement": "required",
        "gate_run": "gate_exact_v1",
        "selection_policy_id": "manual_review_only_v1",
    }


def test_whole_video_required_geometry_needs_exact_gate(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exact gate run"):
        build_plan(
            registry_path=tmp_path / "missing.sqlite",
            repo=tmp_path,
            run_root=tmp_path / "run",
            run_label="geometry_required",
            detection_set_id="set",
            detection_run_id="run",
            recording_ids=("recording",),
            registered_gate_requirement="required",
        )


def test_registry_video_query_filters_current_authority(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        recording_id = "2026-07-21T19-38-32Z_arena_1_Batman"
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id=recording_id,
            camera_id="2010093",
        )
        rows = registry.query_acquisition_video_streams_current(
            recording_id=recording_id,
            output_kind="full",
            role=AUTHORITATIVE_FULL_FRAME_ROLE,
            availability_status="ok",
            require_video=True,
        )
        missing = registry.query_acquisition_video_streams_current(
            recording_id=recording_id,
            output_kind="crop",
            require_video=True,
        )
    finally:
        registry.close()

    assert len(rows) == 1
    assert rows[0]["camera_id"] == "2010093"
    assert missing == []


# Preservation: digests of the materialized legacy plan bundle (plan.json and
# lsf_plan.json, temporary root normalized to "<TMP>") captured from origin/main
# 82e692ab, before registry clip-collection targets existed. Legacy role plus
# video_path streams must keep producing byte-identical plans.
LEGACY_PLAN_GOLDEN_SHA256 = {
    # 2026-12-19: detect array resources changed from 8 cores / 120 GB to
    # 2 cores / 30 GB (measured use). Only the resource request in the LSF
    # plan differs from the previous golden bytes.
    "raw": "3093b18f5a6004592b82c2b5c2ccc1a4ae1fbc6479c941c2d1a148d3882de537",
    # 2026-12-19: with a required exact gate the detect-quality command now
    # carries "--registered-gate-run gate_v1" so rows outside the gate are
    # excluded before per-frame counting. That argument is the only change;
    # the ungated "raw" variant is byte-identical. Previous digest:
    # a7afc1bcb2b07d99576ff2d86faaaa7d788836a3bb5d63ddcb6d62ce893d8691
    "geometry_required": "7ca80a1a297ae4b3e60471b2ec21624ef51268c793932bc23aaacdf3856c75af",
}


def _legacy_plan_bundle_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    variant: str,
    max_detections_per_frame: int | None = None,
    registry_update: str | None = None,
) -> str:
    import hashlib

    registry_path = tmp_path / "registry.sqlite"
    registry = Registry(registry_path)
    try:
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id="2026-08-10T19-38-32Z_arena_1_goodbatbadbat",
            camera_id="2010093",
        )
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id="2026-08-10T19-38-32Z_arena_2_goodbatbadbat",
            camera_id="2010094",
        )
    finally:
        registry.close()
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "py").write_text("#!/bin/sh\n", encoding="utf-8")
    model_path = tmp_path / "models" / "detect.pt"
    model_path.parent.mkdir()
    model_path.write_bytes(b"model")
    model = DetectionModelSpec(
        set_id="detect_set",
        run_id="detect_model_run",
        path=model_path,
        sha256="d" * 64,
    )
    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection.resolve_detection_model_for_targets",
        lambda *_args, **_kwargs: model,
    )
    _patch_native_authority(monkeypatch)
    gate = (
        {"registered_gate_requirement": "required", "registered_gate_run": "gate_v1"}
        if variant == "geometry_required"
        else {}
    )
    plan = build_plan(
        registry_path=registry_path,
        repo=repo,
        run_root=tmp_path / "run",
        run_label=f"legacy_{variant}",
        detection_set_id=model.set_id,
        detection_run_id=model.run_id,
        path_contains="goodbatbadbat",
        max_concurrent=4,
        **gate,
        **(
            {"max_detections_per_frame": max_detections_per_frame}
            if max_detections_per_frame is not None
            else {}
        ),
        **({"registry_update": registry_update} if registry_update is not None else {}),
    )
    materialize_plan_bundle(plan)
    digest = hashlib.sha256()
    for name in ("plan.json", "lsf_plan.json"):
        text = (tmp_path / "run" / name).read_text(encoding="utf-8")
        digest.update(text.replace(str(tmp_path.resolve()), "<TMP>").encode("utf-8"))
    return digest.hexdigest()


@pytest.mark.parametrize("variant", sorted(LEGACY_PLAN_GOLDEN_SHA256))
def test_legacy_whole_video_plan_bundle_bytes_are_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    assert (
        _legacy_plan_bundle_digest(tmp_path, monkeypatch, variant=variant)
        == LEGACY_PLAN_GOLDEN_SHA256[variant]
    )


def test_max_detections_per_frame_changes_only_the_detect_work_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    default_root = tmp_path / "default"
    several_root = tmp_path / "several"
    default_root.mkdir()
    several_root.mkdir()
    _legacy_plan_bundle_digest(default_root, monkeypatch, variant="raw")
    _legacy_plan_bundle_digest(
        several_root, monkeypatch, variant="raw", max_detections_per_frame=3
    )

    def load(root: Path, name: str) -> object:
        text = (root / "run" / name).read_text(encoding="utf-8")
        return json.loads(text.replace(str(root.resolve()), "<TMP>"))

    plan = load(several_root, "plan.json")
    assert plan.pop("max_detections_per_frame") == 3
    commands = [
        task["command"]
        for job in plan["lsf_workflow"]["jobs"]
        for task in (job.get("execution_group") or {}).get("tasks", [])
    ]
    assert commands and all(
        command[command.index("--max-det") + 1] == "3" for command in commands
    )

    def strip(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: strip(item)
                for key, item in value.items()
                if key != "max_detections_per_frame"
            }
        if isinstance(value, list):
            out = []
            skip = False
            for item in value:
                if skip:
                    skip = False
                    continue
                if item == "--max-det":
                    skip = True
                    continue
                out.append(strip(item))
            return out
        if isinstance(value, str) and " --max-det 3" in value:
            return value.replace(" --max-det 3", "")
        return value

    assert strip(plan) == load(default_root, "plan.json")
    assert strip(load(several_root, "lsf_plan.json")) == load(
        default_root, "lsf_plan.json"
    )
    with pytest.raises(ValueError, match="max_detections_per_frame"):
        _legacy_plan_bundle_digest(
            tmp_path / "bad", monkeypatch, variant="raw", max_detections_per_frame=0
        )


@pytest.mark.parametrize("variant", ["raw", "geometry_required"])
def test_registry_update_none_drops_only_the_registry_reconcile_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    import json

    roots = {name: tmp_path / name for name in ("default", "job", "none")}
    for root in roots.values():
        root.mkdir()
    digests = {
        "default": _legacy_plan_bundle_digest(
            roots["default"], monkeypatch, variant=variant
        ),
        "job": _legacy_plan_bundle_digest(
            roots["job"], monkeypatch, variant=variant, registry_update="job"
        ),
    }
    assert digests["default"] == digests["job"] == LEGACY_PLAN_GOLDEN_SHA256[variant]
    _legacy_plan_bundle_digest(
        roots["none"], monkeypatch, variant=variant, registry_update="none"
    )

    def load(root: Path, name: str) -> dict:
        text = (root / "run" / name).read_text(encoding="utf-8")
        return json.loads(text.replace(str(root.resolve()), "<TMP>"))

    default_plan = load(roots["default"], "plan.json")
    deferred_plan = load(roots["none"], "plan.json")
    record = deferred_plan.pop("deferred_registry_update")
    registry_key = f"registry_reconcile:{default_plan['workflow_id']}"
    assert record["omitted_registry_job_keys"] == [registry_key]
    assert record["analysis_zarrs"] == [
        target["analysis_zarr"] for target in default_plan["targets"]
    ]
    assert record["registry"] == "<TMP>/registry.sqlite"
    default_lsf = default_plan.pop("lsf_workflow")
    deferred_lsf = deferred_plan.pop("lsf_workflow")
    assert deferred_plan == default_plan
    assert [job["job_key"] for job in default_lsf["jobs"]][-1] == registry_key
    assert deferred_lsf["jobs"] == [
        job for job in default_lsf["jobs"] if job["job_key"] != registry_key
    ]
    assert load(roots["none"], "lsf_plan.json") == deferred_lsf
    with pytest.raises(ValueError, match="registry_update"):
        _legacy_plan_bundle_digest(
            tmp_path / "bad", monkeypatch, variant=variant, registry_update="skip"
        )
