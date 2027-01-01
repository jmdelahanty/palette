"""TailCycleNet as the keypoint producer of the whole-recording keypoint planner.

The Ultralytics plan is pinned separately, byte for byte, in
``test_whole_recording_keypoint_planner_preservation.py``.  These tests plan the
same synthetic targets with ``tailcyclenet`` and check the rendered terminal
job, the checks made before any job is planned, the refusals of mixed options,
and that everything downstream of the prediction job is planned as before.
Nothing is submitted: ``apply_plan`` runs only against a recording stand-in for
``bsub``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from fisheye.cluster.keypoints import common as common_mod
from fisheye.cluster.keypoints import registry_finalize as registry_finalize_mod
from fisheye.cluster.keypoints import tailcyclenet as tailcyclenet_mod
from fisheye.cluster.keypoints import whole_recording as planner
from fisheye.cluster.keypoints.tailcyclenet import (
    DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
    TailCycleNetProducerRequest,
)
from fisheye.cluster import flat_roi_cache as cache_planner
from fisheye.cluster.keypoints.common import FlatRoiCacheBinding
from fisheye.cluster.lsf import LsfJob, LsfResources, build_bsub_command
from fisheye.shared.pose_schema import schema_from_package
from fisheye.shared.tailcyclenet_terminal_adapter import (
    build_tailcyclenet_pose_model_binding,
    pose_schema_labels_and_edges,
)
from fisheye.utils import run_whole_recording_tailcyclenet_terminal as terminal_job
from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template
from tests.unit.fisheye.test_whole_recording_keypoint_planner import (
    _build_plan,
    _write_json,
)

POSE_SCHEMA = "head_tail11_fins_v2"
DATASET = "zebrafish-19pt-head-tail11-fins"
RUN_LABEL = "goodcopbadcop_20260710"
MODEL_BYTES = b"packaged tailcyclenet checkpoint"
MODEL_SHA256 = hashlib.sha256(MODEL_BYTES).hexdigest()
SCRATCH = (
    "/scratch/__PALETTE_LSF_USER__/__PALETTE_LSF_JOBID__/palette_keypoint_terminal"
)
ULTRALYTICS_ONLY_KEYS = {
    "model",
    "model_set_id",
    "model_run_id",
    "model_input_contract",
    "model_input_runtime",
    "model_input_transform",
    "model_input_stride",
}


def _environment(root: Path) -> Path:
    env = root / "envs" / "tailcyclenet" / "v0.6.3-6f390887d27f"
    for name in (
        "tcn",
        ".pixi/envs/default/bin/ffmpeg",
        ".pixi/envs/default/bin/python",
    ):
        path = env / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n", encoding="utf-8")
    _write_json(
        env / "IDENTITY.json",
        {
            "schema": "tailcyclenet.env_identity.v1",
            "path": str(env.resolve()),
            "repo": "https://example.invalid/tailcyclenet.git",
            "commit": "6f390887d27f",
            "version": "0.6.3",
            "pixi_lock_sha256": "f" * 64,
        },
    )
    return env


def _model(root: Path) -> Path:
    path = root / "models" / "pose_checkpoint_last_packaged.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MODEL_BYTES)
    return path


def _request(root: Path, **overrides) -> TailCycleNetProducerRequest:
    # Build the sound environment and model only when the caller supplies none:
    # writing them again would repair one a test has deliberately broken.
    values = dict(overrides)
    if "environment" not in values:
        values["environment"] = _environment(root)
    if "model_path" not in values:
        values["model_path"] = _model(root)
    values.setdefault("model_sha256", MODEL_SHA256)
    values.setdefault("dataset_name", DATASET)
    return TailCycleNetProducerRequest(**values)


def _refuse_ultralytics_resolution(*_args, **_kwargs):
    raise AssertionError("A TailCycleNet plan must not resolve a registered model.")


def _plans(tmp_path: Path, monkeypatch, *, target_count: int = 2, **overrides):
    """Plan the same targets with both producers; return (ultralytics, tailcyclenet).

    ``_build_plan`` writes the targets and installs the registry and crop-DAG
    stand-ins.  The registered-model resolvers are then replaced by refusals.
    """

    ultralytics = _build_plan(tmp_path, monkeypatch, target_count=target_count)
    monkeypatch.setattr(
        planner, "resolve_pose_model_binding", _refuse_ultralytics_resolution
    )
    monkeypatch.setattr(
        planner, "load_pose_model_input_contract", _refuse_ultralytics_resolution
    )
    recording_dir_checks: list[dict] = []
    monkeypatch.setattr(
        planner,
        "validate_registered_recording_dir",
        lambda **kwargs: recording_dir_checks.append(kwargs),
    )
    arguments = {
        "manifest_path": tmp_path / "targets.json",
        "run_label": RUN_LABEL,
        "repo": tmp_path / "repo",
        "palette_commit": "a" * 40,
        "registry": tmp_path / "registry.sqlite",
        "run_root": tmp_path / "run",
        "pose_schema": POSE_SCHEMA,
        "min_roi_size": 348,
        "prediction_resources": DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
        "refinement_resources": LsfResources(
            queue="short", ncores=4, mem_gb=16, walltime="1:00"
        ),
        "refine_chunk_size": 2048,
        "refine_scheduler": "threads",
        "refine_num_workers": 4,
        "refine_memory_limit": None,
        "finalizer_resources": LsfResources(
            queue="short", ncores=1, mem_gb=8, walltime="1:00"
        ),
        "tailcyclenet": _request(tmp_path),
    }
    arguments.update(overrides)
    tailcyclenet = planner.build_plan(**arguments)
    tailcyclenet_checks = SimpleNamespace(recording_dir=recording_dir_checks)
    return ultralytics, tailcyclenet, tailcyclenet_checks


def _jobs(plan) -> dict:
    return {job.job_key: job for job in plan.lsf_workflow.jobs}


def _split(command: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    separator = command.index("--")
    return command[:separator], command[separator + 1 :]


def test_tailcyclenet_prediction_job_is_the_terminal_job_in_the_shared_wrapper(
    tmp_path: Path, monkeypatch
) -> None:
    ultralytics, plan, _checks = _plans(tmp_path, monkeypatch)
    root = tmp_path.resolve()
    repo = root / "repo"
    run_root = root / "run"
    job = _jobs(plan)["predict:target_0"]
    wrapper, worker = _split(job.command)

    assert worker == (
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.utils.run_whole_recording_tailcyclenet_terminal",
        "--recording-id",
        "recording-target_0",
        "--recording-dir",
        str(root / "recordings" / "target_0"),
        "--analysis-zarr",
        str(root / "recordings" / "target_0" / "zarr" / "target_0_analysis.zarr"),
        "--crop-run",
        "crop_001",
        "--cache-manifest",
        str(root / "caches" / "target_0.flat_roi_cache.json"),
        "--tailcyclenet-env",
        str(root / "envs" / "tailcyclenet" / "v0.6.3-6f390887d27f"),
        "--tailcyclenet-dataset-name",
        DATASET,
        "--expected-model-path",
        str(root / "models" / "pose_checkpoint_last_packaged.pth"),
        "--expected-model-sha256",
        MODEL_SHA256,
        "--pose-schema",
        POSE_SCHEMA,
        "--terminal-run-id",
        f"keypoint_terminal_{RUN_LABEL}",
        "--terminal-output",
        str(run_root / "terminal" / "target_0.zarr"),
        "--scratch-root",
        SCRATCH,
        "--max-ram-gb",
        "48",
        "--frame-check-count",
        "16",
    )
    assert wrapper == (
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.cluster.lsf.runtime",
        "--status-json",
        str(run_root / "status" / "target_0.prediction.__PALETTE_LSF_JOBID__.json"),
        "--workflow-id",
        RUN_LABEL,
        "--family",
        "keypoints.whole_recording",
        "--job-key",
        "predict:target_0",
        "--stage",
        "keypoint_prediction",
        "--cwd",
        str(repo),
        "--env",
        "PALETTE_DISABLE_REGISTRY_WRITES=1",
        "--env",
        f"PALETTE_REPO={repo}",
        "--env",
        "PALETTE_COMMIT=" + "a" * 40,
        "--cleanup-path",
        SCRATCH,
        "--expected-output",
        str(run_root / "terminal" / "target_0.zarr" / "terminal_receipt.json"),
    )

    # The wrapper, names and log paths are those of the 5-point prediction job.
    reference = _jobs(ultralytics)["predict:target_0"]
    assert wrapper == _split(reference.command)[0]
    assert (job.job_key, job.job_name) == (reference.job_key, reference.job_name)
    assert (job.stdout_path, job.stderr_path) == (
        reference.stdout_path,
        reference.stderr_path,
    )
    assert job.dependency is None and reference.dependency is None

    # The job's own parser accepts exactly what the planner renders.
    parsed = terminal_job.build_parser().parse_args(list(worker[3:]))
    assert parsed.tailcyclenet_dataset_name == DATASET
    assert parsed.expected_model_sha256 == MODEL_SHA256
    assert (parsed.max_ram_gb, parsed.frame_check_count) == (48, 16)
    assert parsed.roi_provider_record_sha256 is None
    for absent in (
        "--registry",
        "--model-set-id",
        "--model-run-id",
        "--model-input-contract",
        "--batch-size",
        "--device",
        "--input-mode",
        "--model-input-stride",
        "--progress-jsonl",
    ):
        assert absent not in worker


def test_tailcyclenet_default_resources_reach_the_bsub_command(
    tmp_path: Path, monkeypatch
) -> None:
    _ultralytics, plan, _checks = _plans(tmp_path, monkeypatch, target_count=1)
    job = _jobs(plan)["predict:target_0"]
    bsub = build_bsub_command(job)

    assert job.resources == LsfResources(
        queue="gpu_l4", ncores=8, mem_gb=64, gpus=1, walltime="4:00"
    )
    assert bsub[bsub.index("-n") + 1] == "8"
    assert bsub[bsub.index("-W") + 1] == "4:00"
    assert bsub[bsub.index("-R") + 1] == "rusage[mem=64G]"
    assert bsub[bsub.index("-q") + 1] == "gpu_l4"
    assert bsub[bsub.index("-gpu") + 1] == "num=1"


def test_everything_after_the_prediction_job_is_planned_as_for_ultralytics(
    tmp_path: Path, monkeypatch
) -> None:
    ultralytics, plan, _checks = _plans(tmp_path, monkeypatch)
    reference = _jobs(ultralytics)
    jobs = _jobs(plan)

    assert [job.job_key for job in plan.lsf_workflow.topological_jobs()] == [
        job.job_key for job in ultralytics.lsf_workflow.topological_jobs()
    ]
    for key in ("refine:target_0", "refine:target_1", "registry_finalize"):
        assert jobs[key].to_json() == reference[key].to_json(), key
    assert jobs["refine:target_0"].dependency.upstream_job_keys == ("predict:target_0",)
    for planned, expected in zip(plan.targets, ultralytics.targets, strict=True):
        assert planned.run_names == expected.run_names
        assert planned.finalization_result == expected.finalization_result
        assert planned.expected_keypoint_group == expected.expected_keypoint_group
        assert planned.cache == expected.cache
        assert planned.input_capability == expected.input_capability


def test_tailcyclenet_records_state_the_producer_and_no_ultralytics_field(
    tmp_path: Path, monkeypatch
) -> None:
    _ultralytics, plan, _checks = _plans(tmp_path, monkeypatch)
    root = tmp_path.resolve()
    environment = root / "envs" / "tailcyclenet" / "v0.6.3-6f390887d27f"
    expected_binding = build_tailcyclenet_pose_model_binding(
        model_sha256=MODEL_SHA256,
        pose_schema=schema_from_package(POSE_SCHEMA),
        tailcyclenet_dataset_name=DATASET,
    )
    producer_record = {
        "producer": "tailcyclenet",
        "terminal_module": "fisheye.utils.run_whole_recording_tailcyclenet_terminal",
        "model": {
            "path": str(root / "models" / "pose_checkpoint_last_packaged.pth"),
            "sha256": MODEL_SHA256,
        },
        "environment": {
            "schema": "tailcyclenet.env_identity.v1",
            "repo": "https://example.invalid/tailcyclenet.git",
            "commit": "6f390887d27f",
            "version": "0.6.3",
            "pixi_lock_sha256": "f" * 64,
            "path": str(environment),
            "identity_sha256": hashlib.sha256(
                (environment / "IDENTITY.json").read_bytes()
            ).hexdigest(),
        },
        "dataset_name": DATASET,
        "pose_schema": POSE_SCHEMA,
        "pose_model_schema_binding_sha256": expected_binding["binding_sha256"],
        "max_ram_gb": 48,
        "frame_check_count": 16,
    }

    metadata = dict(_jobs(plan)["predict:target_0"].metadata)
    assert metadata["keypoint_producer"] == producer_record
    assert metadata["recording_id"] == "recording-target_0"
    assert metadata["publication_boundary"] == "strict_v2_finalizer_only"
    assert sorted(metadata) == [
        "analysis_zarr",
        "cache",
        "keypoint_producer",
        "palette_commit",
        "palette_repo",
        "publication_boundary",
        "recording_id",
        "roi_provider_record_sha256",
        "target_id",
        "terminal_output",
        "terminal_run",
    ]

    payload = plan.to_json()
    assert payload["schema"] == planner.PRODUCER_PLAN_SCHEMA
    assert payload["schema"] != planner.PLAN_SCHEMA
    assert payload["keypoint_producer"] == producer_record
    assert payload["pose_schema"] == POSE_SCHEMA
    assert not ULTRALYTICS_ONLY_KEYS & set(payload)
    for target in payload["targets"]:
        assert target["keypoint_producer"] == producer_record
        assert not ULTRALYTICS_ONLY_KEYS & set(target)
    workflow_metadata = payload["lsf_workflow"]["metadata"]
    assert workflow_metadata["plan_schema"] == planner.PRODUCER_PLAN_SCHEMA
    assert workflow_metadata["keypoint_producer"] == producer_record
    assert not ULTRALYTICS_ONLY_KEYS & set(workflow_metadata)
    assert plan.model_set_id is None and plan.model_input_contract is None
    assert plan.targets[0].model is None
    assert plan.keypoint_producer_name == "tailcyclenet"
    # A producer plan defers its registry update exactly as an Ultralytics plan does.
    record = payload["deferred_registry_update"]
    assert record["status"] == "deferred_to_workstation_rescan"
    assert record["analysis_zarrs"] == [
        target["target"]["analysis_zarr"] for target in payload["targets"]
    ]
    # Every value is plain JSON: nothing is stringified on the way to disk.
    assert json.loads(json.dumps(payload)) == payload


def test_tailcyclenet_keeps_the_target_checks_and_passes_the_provider_digest(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)
    manifest = tmp_path / "targets.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["targets"][0]["roi_provider_record_sha256"] = "e" * 64
    payload["targets"][0]["geometry_crop_run"] = "crop_strict_geometry_v2"
    _write_json(manifest, payload)
    seen: dict[str, dict] = {}

    def record(name: str, result=None):
        def stand_in(**kwargs):
            seen[name] = kwargs
            return result(kwargs) if callable(result) else result

        return stand_in

    capability = planner.validate_keypoint_input_dag
    monkeypatch.setattr(
        planner, "validate_registered_analysis_zarr", record("registered_zarr")
    )
    monkeypatch.setattr(
        planner,
        "validate_keypoint_input_dag",
        record("input_dag", lambda kwargs: capability(**kwargs)),
    )
    monkeypatch.setattr(
        planner,
        "validate_crop_run_provider_record",
        record("provider", {"record_sha256": "e" * 64}),
    )
    monkeypatch.setattr(
        planner, "validate_registered_geometry_crop_authority", record("gate")
    )
    # ``_plans`` would rewrite the manifest; plan directly so the edited one is used.
    monkeypatch.setattr(
        planner, "resolve_pose_model_binding", _refuse_ultralytics_resolution
    )
    monkeypatch.setattr(
        planner, "validate_registered_recording_dir", record("recording_dir")
    )
    plan = planner.build_plan(
        manifest_path=manifest,
        run_label=RUN_LABEL,
        repo=tmp_path / "repo",
        palette_commit="a" * 40,
        registry=tmp_path / "registry.sqlite",
        run_root=tmp_path / "run",
        pose_schema=POSE_SCHEMA,
        min_roi_size=348,
        prediction_resources=DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
        refinement_resources=LsfResources(queue="short", ncores=4, mem_gb=16),
        refine_chunk_size=2048,
        refine_scheduler="threads",
        refine_num_workers=4,
        refine_memory_limit=None,
        finalizer_resources=LsfResources(queue="short", ncores=1, mem_gb=8),
        registered_gate_requirement="required",
        registered_gate_run="gate_001",
        tailcyclenet=_request(tmp_path),
    )

    assert sorted(seen) == [
        "gate",
        "input_dag",
        "provider",
        "recording_dir",
        "registered_zarr",
    ]
    assert seen["recording_dir"] == {
        "registry_path": (tmp_path / "registry.sqlite").resolve(),
        "recording_id": "recording-target_0",
        "recording_dir": (tmp_path / "recordings" / "target_0").resolve(),
    }
    assert seen["provider"]["expected_record_sha256"] == "e" * 64
    assert seen["gate"]["registered_gate_run"] == "gate_001"
    jobs = _jobs(plan)
    worker = _split(jobs["predict:target_0"].command)[1]
    assert worker[-2:] == ("--roi-provider-record-sha256", "e" * 64)
    assert (
        terminal_job.build_parser()
        .parse_args(list(worker[3:]))
        .roi_provider_record_sha256
        == "e" * 64
    )
    refinement = jobs["refine:target_0"].command
    assert refinement[refinement.index("--crop-run") + 1] == "crop_strict_geometry_v2"
    assert refinement[refinement.index("--terminal-crop-run") + 1] == "crop_001"


def test_tailcyclenet_plan_refuses_an_existing_output(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)
    target = planner.load_target_manifest(tmp_path / "targets.json")[0]
    (target.analysis_zarr / "keypoints_runs" / f"keypoints_{RUN_LABEL}").mkdir(
        parents=True
    )
    monkeypatch.setattr(planner, "validate_registered_recording_dir", lambda **_k: None)

    with pytest.raises(FileExistsError, match="Planned output already exists"):
        planner.build_plan(
            manifest_path=tmp_path / "targets.json",
            run_label=RUN_LABEL,
            repo=tmp_path / "repo",
            palette_commit="a" * 40,
            registry=tmp_path / "registry.sqlite",
            run_root=tmp_path / "run",
            pose_schema=POSE_SCHEMA,
            min_roi_size=348,
            prediction_resources=DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
            refinement_resources=LsfResources(queue="short", ncores=4, mem_gb=16),
            refine_chunk_size=2048,
            refine_scheduler="threads",
            refine_num_workers=4,
            refine_memory_limit=None,
            finalizer_resources=LsfResources(queue="short", ncores=1, mem_gb=8),
            tailcyclenet=_request(tmp_path),
        )


def _corrupt_identity(root: Path, **changes) -> Path:
    env = _environment(root)
    identity = json.loads((env / "IDENTITY.json").read_text(encoding="utf-8"))
    identity.update(changes)
    _write_json(env / "IDENTITY.json", identity)
    return env


def _env_without(root: Path, name: str) -> Path:
    env = _environment(root)
    (env / name).unlink()
    return env


@pytest.mark.parametrize(
    ("make_request", "pose_schema", "error", "match"),
    [
        (
            lambda root: _request(root, model_sha256="0" * 64),
            POSE_SCHEMA,
            ValueError,
            "model bytes differ from the expected SHA-256",
        ),
        (
            lambda root: _request(root, model_sha256=MODEL_SHA256.upper()),
            POSE_SCHEMA,
            ValueError,
            "64 lower-case hexadecimal digits",
        ),
        (
            lambda root: _request(root, model_sha256=MODEL_SHA256[:12]),
            POSE_SCHEMA,
            ValueError,
            "64 lower-case hexadecimal digits",
        ),
        (
            lambda root: _request(root, model_path=root / "models" / "absent.pth"),
            POSE_SCHEMA,
            FileNotFoundError,
            "model file not found",
        ),
        (
            lambda root: _request(root, environment=root / "no_such_env"),
            POSE_SCHEMA,
            FileNotFoundError,
            "environment not found",
        ),
        (
            lambda root: _request(
                root, environment=_env_without(root, "IDENTITY.json")
            ),
            POSE_SCHEMA,
            FileNotFoundError,
            "IDENTITY.json",
        ),
        (
            lambda root: _request(
                root,
                environment=_corrupt_identity(
                    root, schema="tailcyclenet.env_identity.v0"
                ),
            ),
            POSE_SCHEMA,
            ValueError,
            "identity is missing or names another path",
        ),
        (
            lambda root: _request(
                root, environment=_corrupt_identity(root, path=str(root / "elsewhere"))
            ),
            POSE_SCHEMA,
            ValueError,
            "identity is missing or names another path",
        ),
        (
            lambda root: _request(root, environment=_env_without(root, "tcn")),
            POSE_SCHEMA,
            FileNotFoundError,
            "lacks tcn",
        ),
        (
            lambda root: _request(
                root, environment=_env_without(root, ".pixi/envs/default/bin/ffmpeg")
            ),
            POSE_SCHEMA,
            FileNotFoundError,
            "lacks .pixi/envs/default/bin/ffmpeg",
        ),
        (
            lambda root: _request(
                root, environment=_env_without(root, ".pixi/envs/default/bin/python")
            ),
            POSE_SCHEMA,
            FileNotFoundError,
            "lacks .pixi/envs/default/bin/python",
        ),
        (
            lambda root: _request(root),
            "no_such_pose_schema_v9",
            FileNotFoundError,
            "Pose schema 'no_such_pose_schema_v9' not found",
        ),
        (
            lambda root: _request(root, dataset_name="  "),
            POSE_SCHEMA,
            ValueError,
            "dataset name is required",
        ),
        (
            lambda root: _request(root, max_ram_gb=0),
            POSE_SCHEMA,
            ValueError,
            "max RAM must be a positive",
        ),
        (
            lambda root: _request(root, frame_check_count=0),
            POSE_SCHEMA,
            ValueError,
            "frame-check count must be a positive",
        ),
    ],
)
def test_tailcyclenet_producer_is_checked_before_any_target_is_read(
    tmp_path: Path, monkeypatch, make_request, pose_schema, error, match
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)

    def no_target_may_be_read(*_args, **_kwargs):
        raise AssertionError("A target was read before the producer was checked.")

    monkeypatch.setattr(planner, "load_target_manifest", no_target_may_be_read)
    monkeypatch.setattr(
        planner, "build_tailcyclenet_prediction_job", no_target_may_be_read
    )

    with pytest.raises(error, match=match):
        planner.build_plan(
            manifest_path=tmp_path / "targets.json",
            run_label=RUN_LABEL,
            repo=tmp_path / "repo",
            palette_commit="a" * 40,
            registry=tmp_path / "registry.sqlite",
            run_root=tmp_path / "run",
            pose_schema=pose_schema,
            min_roi_size=348,
            prediction_resources=DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
            refinement_resources=LsfResources(queue="short", ncores=4, mem_gb=16),
            refine_chunk_size=2048,
            refine_scheduler="threads",
            refine_num_workers=4,
            refine_memory_limit=None,
            finalizer_resources=LsfResources(queue="short", ncores=1, mem_gb=8),
            tailcyclenet=make_request(tmp_path),
        )
    assert not (tmp_path / "run").exists()


def _resize_cache(tmp_path: Path, *, shape: list[int], dtype: str = "uint8") -> None:
    manifest_path = tmp_path / "caches" / "target_0.flat_roi_cache.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    total = shape[0] * shape[1] * shape[2]
    payload["array"]["shape"] = shape
    payload["array"]["dtype"] = dtype
    payload["array"]["total_bytes"] = total
    (manifest_path.parent / payload["array"]["bin_path"]).write_bytes(b"\x00" * total)
    _write_json(manifest_path, payload)


def test_tailcyclenet_plan_refuses_odd_crop_dimensions(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)
    _resize_cache(tmp_path, shape=[2, 349, 350])
    monkeypatch.setattr(planner, "validate_registered_recording_dir", lambda **_k: None)
    monkeypatch.setattr(
        planner,
        "build_tailcyclenet_prediction_job",
        lambda **_k: pytest.fail("A job was built for a cache staging cannot take."),
    )

    with pytest.raises(ValueError, match="requires even crop dimensions, not 350x349"):
        planner.build_plan(
            manifest_path=tmp_path / "targets.json",
            run_label=RUN_LABEL,
            repo=tmp_path / "repo",
            palette_commit="a" * 40,
            registry=tmp_path / "registry.sqlite",
            run_root=tmp_path / "run",
            pose_schema=POSE_SCHEMA,
            min_roi_size=348,
            prediction_resources=DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
            refinement_resources=LsfResources(queue="short", ncores=4, mem_gb=16),
            refine_chunk_size=2048,
            refine_scheduler="threads",
            refine_num_workers=4,
            refine_memory_limit=None,
            finalizer_resources=LsfResources(queue="short", ncores=1, mem_gb=8),
            tailcyclenet=_request(tmp_path),
        )


def _cache_binding(tmp_path: Path, **overrides) -> common_mod.FlatRoiCacheBinding:
    manifest_path = tmp_path / "caches" / "target_0.flat_roi_cache.json"
    values = {
        "manifest_path": manifest_path,
        "manifest_sha256": "1" * 64,
        "payload_path": manifest_path.with_suffix(".bin"),
        "crop_run": "crop_001",
        "cache_key": "cache-target_0",
        "crop_signature": "signature-target_0",
        "crop_revision": "revision-001",
        "shape": (2, 348, 348),
        "total_bytes": 2 * 348 * 348,
        "payload_sha256": None,
    }
    values.update(overrides)
    return common_mod.FlatRoiCacheBinding(**values)


def test_tailcyclenet_cache_check_reads_the_pixel_type_from_the_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)

    tailcyclenet_mod.require_tailcyclenet_cache(
        _cache_binding(tmp_path), target_id="target_0"
    )

    with pytest.raises(ValueError, match="differs from its binding"):
        tailcyclenet_mod.require_tailcyclenet_cache(
            _cache_binding(tmp_path, shape=(2, 350, 350)), target_id="target_0"
        )
    # A cache still to be built has no manifest to read.  Without the plan's
    # own publisher job nothing states its pixel type, so it is refused; the
    # accepted case is in test_whole_recording_keypoint_planner_roi_cache.py.
    with pytest.raises(ValueError, match="cannot rely on the pixel type"):
        tailcyclenet_mod.require_tailcyclenet_cache(
            _cache_binding(
                tmp_path,
                manifest_sha256=None,
                availability="planned",
                producer_job_key="cache:target_0",
            ),
            target_id="target_0",
        )
    _resize_cache(tmp_path, shape=[2, 348, 348], dtype="uint16")
    with pytest.raises(
        ValueError, match="requires a uint8 flat ROI cache, not 'uint16'"
    ):
        tailcyclenet_mod.require_tailcyclenet_cache(
            _cache_binding(tmp_path), target_id="target_0"
        )


# --- a cache still to be built ------------------------------------------------


def _planned_cache_paths(tmp_path: Path) -> tuple[Path, Path]:
    manifest = (tmp_path / "caches" / "target_0.flat_roi_cache.json").resolve()
    return manifest, manifest.with_suffix(".bin")


def _planned_binding(tmp_path: Path, **overrides) -> FlatRoiCacheBinding:
    manifest, payload = _planned_cache_paths(tmp_path)
    values = {
        "manifest_path": manifest,
        "manifest_sha256": None,
        "payload_path": payload,
        "crop_run": "crop_001",
        "cache_key": None,
        "crop_signature": "signature-target_0",
        "crop_revision": "revision-001",
        "shape": (2, 348, 348),
        "total_bytes": 2 * 348 * 348,
        "payload_sha256": None,
        "availability": "planned",
        "producer_job_key": "cache_bundle:000",
    }
    values.update(overrides)
    return FlatRoiCacheBinding(**values)


def _publisher_job(tmp_path: Path, binding: FlatRoiCacheBinding) -> LsfJob:
    (bundle,) = cache_planner.plan_flat_roi_cache_bundles(
        [
            cache_planner.PlannedFlatRoiCacheTarget(
                target_id="target_0",
                analysis_zarr=tmp_path / "target_0_analysis.zarr",
                cache=binding,
            )
        ]
    )
    return cache_planner.build_flat_roi_cache_bundle_job(
        workflow_id=RUN_LABEL,
        bundle=bundle,
        repo=tmp_path / "repo",
        run_root=tmp_path / "run",
        resources=LsfResources(queue="gpu_l4", ncores=8, mem_gb=64, gpus=1),
    )


def test_tailcyclenet_accepts_a_planned_cache_the_plan_itself_guarantees(
    tmp_path: Path,
) -> None:
    require = tailcyclenet_mod.require_tailcyclenet_cache
    binding = _planned_binding(tmp_path)

    # A bundle task and a single cache job both run the shared publisher.
    require(
        binding, target_id="target_0", producer_job=_publisher_job(tmp_path, binding)
    )
    single = cache_planner.build_flat_roi_cache_job(
        workflow_id=RUN_LABEL,
        target_id="target_0",
        analysis_zarr=tmp_path / "target_0_analysis.zarr",
        cache=binding,
        repo=tmp_path / "repo",
        run_root=tmp_path / "run",
        resources=LsfResources(queue="gpu_l4", ncores=8, mem_gb=64, gpus=1),
    )
    require(binding, target_id="target_0", producer_job=single)


def test_tailcyclenet_refuses_a_planned_cache_nothing_guarantees(
    tmp_path: Path,
) -> None:
    require = tailcyclenet_mod.require_tailcyclenet_cache
    binding = _planned_binding(tmp_path)
    publisher = _publisher_job(tmp_path, binding)
    resources = LsfResources(queue="gpu_l4", ncores=8, mem_gb=64, gpus=1)

    def job(command: tuple[str, ...], key: str = "cache_bundle:000") -> LsfJob:
        return LsfJob(
            job_key=key,
            job_name="cache",
            command=command,
            resources=resources,
            stdout_path=tmp_path / "cache.out",
            stderr_path=tmp_path / "cache.err",
        )

    worker = ("scripts/py", "-m", "fisheye.cluster.flat_roi_cache")
    elsewhere = str(tmp_path / "caches" / "other.flat_roi_cache.json")
    not_guaranteed = {
        "no producer job": None,
        "another job's key": job(publisher.command, key="cache_bundle:001"),
        "not the publisher": job(("true",)),
        "another module": job(
            (
                "scripts/py",
                "-m",
                "some.other.builder",
                "--manifest-path",
                str(binding.manifest_path),
                "--expected-contract-json-file",
                "contract.json",
            )
        ),
        "another manifest": job(
            (
                *worker,
                "--manifest-path",
                elsewhere,
                "--expected-contract-json-file",
                "contract.json",
            )
        ),
        "no planned contract": job(
            (*worker, "--manifest-path", str(binding.manifest_path))
        ),
    }
    for reason, producer_job in not_guaranteed.items():
        with pytest.raises(ValueError, match="cannot rely on the pixel type"):
            require(binding, target_id="target_0", producer_job=producer_job)
            pytest.fail(reason)

    two_bytes_per_pixel = _planned_binding(tmp_path, total_bytes=2 * 2 * 348 * 348)
    with pytest.raises(
        ValueError, match="requires a uint8 flat ROI cache, but its planned"
    ):
        require(
            two_bytes_per_pixel,
            target_id="target_0",
            producer_job=_publisher_job(tmp_path, two_bytes_per_pixel),
        )
    odd = _planned_binding(tmp_path, shape=(2, 349, 350), total_bytes=2 * 349 * 350)
    with pytest.raises(ValueError, match="requires even crop dimensions, not 350x349"):
        require(odd, target_id="target_0", producer_job=_publisher_job(tmp_path, odd))


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("model_set_id", "pose_set"),
        ("model_run_id", "pose_run"),
        ("model_input_contract_path", Path("contract.json")),
        ("batch_size", 256),
        ("device", "0"),
        ("input_mode", "model-contract"),
        ("model_input_stride", 32),
        ("progress_every_batches", 1),
    ],
)
def test_build_plan_refuses_an_ultralytics_argument_with_tailcyclenet(
    tmp_path: Path, monkeypatch, argument: str, value
) -> None:
    with pytest.raises(
        ValueError, match=f"takes no Ultralytics model arguments; refusing {argument}"
    ):
        _plans(tmp_path, monkeypatch, target_count=1, **{argument: value})


def test_build_plan_requires_the_ultralytics_arguments_without_tailcyclenet(
    tmp_path: Path, monkeypatch
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Ultralytics producer requires batch_size, device, input_mode, "
            "model_input_contract_path, model_run_id, model_set_id, "
            "progress_every_batches"
        ),
    ):
        _plans(tmp_path, monkeypatch, target_count=1, tailcyclenet=None)


def test_planned_target_refuses_a_mix_of_producer_and_registered_model_fields(
    tmp_path: Path, monkeypatch
) -> None:
    ultralytics, plan, _checks = _plans(tmp_path, monkeypatch, target_count=1)

    with pytest.raises(ValueError, match="cannot also carry registered-model"):
        replace(plan.targets[0], model=ultralytics.targets[0].model)
    with pytest.raises(ValueError, match="requires its registered model"):
        replace(ultralytics.targets[0], model=None)


# --- the command line -------------------------------------------------------


def _cli_arguments(tmp_path: Path, *, run_root: str = "run_cli") -> list[str]:
    return [
        "--manifest",
        str(tmp_path / "targets.json"),
        "--run-label",
        RUN_LABEL,
        "--run-root",
        str(tmp_path / run_root),
        "--palette-repo",
        str(tmp_path / "repo"),
        "--palette-commit",
        "a" * 40,
        "--registry",
        str(tmp_path / "registry.sqlite"),
        "--min-roi-size",
        "348",
    ]


def _tailcyclenet_options(tmp_path: Path) -> dict[str, str]:
    return {
        "--tailcyclenet-env": str(_environment(tmp_path)),
        "--tailcyclenet-model-path": str(_model(tmp_path)),
        "--tailcyclenet-model-sha256": MODEL_SHA256,
        "--tailcyclenet-dataset-name": DATASET,
        "--pose-schema": POSE_SCHEMA,
    }


def _flatten(options: dict[str, str]) -> list[str]:
    return [part for item in options.items() for part in item]


def _prepare_cli(tmp_path: Path, monkeypatch) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)
    monkeypatch.setattr(planner, "validate_registered_recording_dir", lambda **_k: None)


def _run_cli(argv: list[str]) -> str:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        assert planner.main(argv) == 0
    return stream.getvalue()


def test_cli_plans_tailcyclenet_with_its_default_resources(
    tmp_path: Path, monkeypatch
) -> None:
    _prepare_cli(tmp_path, monkeypatch)
    monkeypatch.setattr(
        planner, "resolve_pose_model_binding", _refuse_ultralytics_resolution
    )
    argv = [
        *_cli_arguments(tmp_path),
        "--keypoint-producer",
        "tailcyclenet",
        *_flatten(_tailcyclenet_options(tmp_path)),
    ]

    payload = json.loads(_run_cli([*argv, "--dry-run", "--json"]))
    text = _run_cli([*argv, "--dry-run"])

    run_root = (tmp_path / "run_cli").resolve()
    assert payload["schema"] == planner.PRODUCER_PLAN_SCHEMA
    assert json.loads((run_root / "plan.json").read_text(encoding="utf-8")) == payload
    assert json.loads((run_root / "lsf_plan.json").read_text(encoding="utf-8")) == (
        payload["lsf_workflow"]
    )
    normalized = json.loads(
        (run_root / "targets.normalized.json").read_text(encoding="utf-8")
    )
    assert normalized["targets"] == payload["targets"]
    assert not (run_root / "lsf_submission.json").exists()
    jobs = {job["job_key"]: job for job in payload["lsf_workflow"]["jobs"]}
    assert jobs["predict:target_0"]["resources"] == {
        "queue": "gpu_l4",
        "ncores": 8,
        "mem_gb": 64,
        "gpus": 1,
        "walltime": "4:00",
        "span_hosts": None,
        "extra_lsf_args": [],
    }
    assert jobs["refine:target_0"]["resources"]["queue"] == "short"
    assert "  keypoint_producer: tailcyclenet" in text
    assert f"  model_sha256: {MODEL_SHA256}" in text
    assert "  tailcyclenet: version=0.6.3, commit=6f390887d27f" in text
    assert f"  tailcyclenet_dataset_name: {DATASET}" in text
    assert f"  pose_schema: {POSE_SCHEMA}" in text
    assert "model_input_contract" not in text
    assert "bsub -J kp_goodcopbadcop_20260710_target_0 -n 8 -W 4:00" in text
    assert "fisheye.utils.run_whole_recording_tailcyclenet_terminal" in text


def test_cli_prediction_resource_options_override_the_tailcyclenet_defaults(
    tmp_path: Path, monkeypatch
) -> None:
    _prepare_cli(tmp_path, monkeypatch)
    payload = json.loads(
        _run_cli(
            [
                *_cli_arguments(tmp_path),
                "--keypoint-producer",
                "tailcyclenet",
                *_flatten(_tailcyclenet_options(tmp_path)),
                "--prediction-queue",
                "gpu_a100",
                "--prediction-ncores",
                "12",
                "--prediction-mem-gb",
                "96",
                "--prediction-gpus",
                "2",
                "--prediction-walltime",
                "6:30",
                "--tailcyclenet-max-ram-gb",
                "80",
                "--tailcyclenet-frame-check-count",
                "32",
                "--dry-run",
                "--json",
            ]
        )
    )
    job = next(
        job
        for job in payload["lsf_workflow"]["jobs"]
        if job["job_key"] == "predict:target_0"
    )

    assert job["resources"] == {
        "queue": "gpu_a100",
        "ncores": 12,
        "mem_gb": 96,
        "gpus": 2,
        "walltime": "6:30",
        "span_hosts": None,
        "extra_lsf_args": [],
    }
    command = job["command"]
    assert command[command.index("--max-ram-gb") + 1] == "80"
    assert command[command.index("--frame-check-count") + 1] == "32"
    assert payload["keypoint_producer"]["max_ram_gb"] == 80
    assert payload["keypoint_producer"]["frame_check_count"] == 32


@pytest.mark.parametrize(
    "omitted",
    [
        "--tailcyclenet-env",
        "--tailcyclenet-model-path",
        "--tailcyclenet-model-sha256",
        "--tailcyclenet-dataset-name",
        "--pose-schema",
    ],
)
def test_cli_requires_each_tailcyclenet_option(
    tmp_path: Path, monkeypatch, capsys, omitted: str
) -> None:
    _prepare_cli(tmp_path, monkeypatch)
    options = _tailcyclenet_options(tmp_path)
    del options[omitted]

    with pytest.raises(SystemExit) as raised:
        planner.main(
            [
                *_cli_arguments(tmp_path),
                "--keypoint-producer",
                "tailcyclenet",
                *_flatten(options),
                "--dry-run",
            ]
        )

    assert raised.value.code == 2
    assert (
        "required with --keypoint-producer tailcyclenet: " + omitted
    ) in capsys.readouterr().err
    assert not (tmp_path / "run_cli").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--model-set-id", "pose_set"],
        ["--model-run-id", "pose_run"],
        ["--model-input-contract", "contract.json"],
        ["--batch-size-kp", "256"],
        ["--device", "0"],
        ["--input-mode", "model-contract"],
        ["--model-input-stride", "32"],
        ["--progress-every-batches", "1"],
    ],
)
def test_cli_refuses_an_ultralytics_option_with_tailcyclenet(
    tmp_path: Path, monkeypatch, capsys, extra: list[str]
) -> None:
    _prepare_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as raised:
        planner.main(
            [
                *_cli_arguments(tmp_path),
                "--keypoint-producer",
                "tailcyclenet",
                *_flatten(_tailcyclenet_options(tmp_path)),
                *extra,
                "--dry-run",
            ]
        )

    assert raised.value.code == 2
    assert (
        "does not take the Ultralytics-only options: " + extra[0]
    ) in capsys.readouterr().err
    assert not (tmp_path / "run_cli").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--tailcyclenet-env", "env"],
        ["--tailcyclenet-model-path", "model.pth"],
        ["--tailcyclenet-model-sha256", MODEL_SHA256],
        ["--tailcyclenet-dataset-name", DATASET],
        ["--tailcyclenet-max-ram-gb", "48"],
        ["--tailcyclenet-frame-check-count", "16"],
    ],
)
@pytest.mark.parametrize("producer", [[], ["--keypoint-producer", "ultralytics"]])
def test_cli_refuses_a_tailcyclenet_option_with_ultralytics(
    tmp_path: Path, monkeypatch, capsys, extra: list[str], producer: list[str]
) -> None:
    _prepare_cli(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as raised:
        planner.main(
            [
                *_cli_arguments(tmp_path),
                *producer,
                "--model-set-id",
                "pose_set",
                "--model-run-id",
                "pose_run",
                "--model-input-contract",
                str(tmp_path / "pose_model_input_contract.json"),
                *extra,
                "--dry-run",
            ]
        )

    assert raised.value.code == 2
    assert (
        "does not take the TailCycleNet options: " + extra[0]
    ) in capsys.readouterr().err
    assert not (tmp_path / "run_cli").exists()


@pytest.mark.parametrize(
    "omitted", ["--model-set-id", "--model-run-id", "--model-input-contract"]
)
def test_cli_still_requires_the_ultralytics_model_options(
    tmp_path: Path, monkeypatch, capsys, omitted: str
) -> None:
    _prepare_cli(tmp_path, monkeypatch)
    options = {
        "--model-set-id": "pose_set",
        "--model-run-id": "pose_run",
        "--model-input-contract": str(tmp_path / "pose_model_input_contract.json"),
    }
    del options[omitted]

    with pytest.raises(SystemExit) as raised:
        planner.main([*_cli_arguments(tmp_path), *_flatten(options), "--dry-run"])

    assert raised.value.code == 2
    assert (
        "the following arguments are required: " + omitted
    ) in capsys.readouterr().err


def test_explicit_ultralytics_producer_is_the_default_plan(
    tmp_path: Path, monkeypatch
) -> None:
    _prepare_cli(tmp_path, monkeypatch)
    model = [
        "--model-set-id",
        "pose_set",
        "--model-run-id",
        "pose_run",
        "--model-input-contract",
        str(tmp_path / "pose_model_input_contract.json"),
        "--dry-run",
        "--json",
    ]

    default = _run_cli([*_cli_arguments(tmp_path, run_root="run_default"), *model])
    explicit = _run_cli(
        [
            *_cli_arguments(tmp_path, run_root="run_default"),
            "--keypoint-producer",
            "ultralytics",
            *model,
        ]
    )

    assert explicit == default
    assert json.loads(default)["schema"] == planner.PLAN_SCHEMA


# --- the plan bundle, submission and candidate validation -------------------


def test_tailcyclenet_bundle_is_durable_and_apply_submits_through_the_shared_backend(
    tmp_path: Path, monkeypatch
) -> None:
    _ultralytics, plan, _checks = _plans(tmp_path, monkeypatch, target_count=1)
    payload = planner.materialize_plan_bundle(plan)

    assert payload == plan.to_json()
    assert (
        json.loads((plan.run_root / "plan.json").read_text(encoding="utf-8")) == payload
    )
    assert (plan.run_root / "zarr_paths.txt").read_text(
        encoding="utf-8"
    ).strip() == str(plan.targets[0].target.analysis_zarr)
    # The same plan may be written again; a different one may not replace it.
    planner.materialize_plan_bundle(plan)

    job_ids = iter(("201", "202", "203"))
    calls: list[list[str]] = []

    def stand_in_for_bsub(argv, **_kwargs):
        calls.append(list(argv))
        return SimpleNamespace(
            returncode=0,
            stdout=f"Job <{next(job_ids)}> is submitted to queue <test>.",
            stderr="",
        )

    result = planner.apply_plan(plan, runner=stand_in_for_bsub)

    assert result["status"] == "submitted"
    assert [call[0] for call in calls] == ["bsub", "bsub", "bsub"]
    assert "fisheye.utils.run_whole_recording_tailcyclenet_terminal" in calls[0]
    assert calls[0][calls[0].index("-n") + 1] == "8"
    assert calls[1][calls[1].index("-w") + 1] == "done(201)"
    assert calls[2][calls[2].index("-w") + 1] == "done(202)"
    assert "fisheye.cluster.keypoints.registry_finalize" in calls[2]
    assert "--registry" not in calls[2]


def test_a_run_root_cannot_change_producer(tmp_path: Path, monkeypatch) -> None:
    ultralytics, plan, _checks = _plans(tmp_path, monkeypatch, target_count=1)
    planner.materialize_plan_bundle(ultralytics)

    with pytest.raises(FileExistsError, match="already contains a different plan"):
        planner.materialize_plan_bundle(plan)


def test_candidate_validator_reads_the_model_a_tailcyclenet_plan_names(
    tmp_path: Path, monkeypatch
) -> None:
    ultralytics, plan, _checks = _plans(tmp_path, monkeypatch, target_count=1)
    expected_binding = build_tailcyclenet_pose_model_binding(
        model_sha256=MODEL_SHA256,
        pose_schema=schema_from_package(POSE_SCHEMA),
        tailcyclenet_dataset_name=DATASET,
    )

    (row,) = registry_finalize_mod._target_rows(plan.to_json())  # noqa: SLF001
    (reference,) = registry_finalize_mod._target_rows(
        ultralytics.to_json()
    )  # noqa: SLF001

    # The Ultralytics row keeps its keys and their order; ``finalizer_crop_run``
    # (the crop run the members must bind) was added beside ``crop_run``.
    assert list(reference) == [
        "target_id",
        "recording_id",
        "analysis_zarr",
        "crop_run",
        "finalizer_crop_run",
        "model_set_id",
        "model_run_id",
        "model_sha256",
        "raw_run",
        "quality_run",
        "refined_run",
        "body_frame_run",
        "finalization_result",
    ]
    assert (reference["model_set_id"], reference["model_run_id"]) == (
        "pose_set",
        "pose_run",
    )
    assert list(row) == [
        "target_id",
        "recording_id",
        "analysis_zarr",
        "crop_run",
        "finalizer_crop_run",
        "keypoint_producer",
        "model_sha256",
        "pose_model_schema_binding_sha256",
        "raw_run",
        "quality_run",
        "refined_run",
        "body_frame_run",
        "finalization_result",
    ]
    assert row["keypoint_producer"] == "tailcyclenet"
    assert row["model_sha256"] == MODEL_SHA256
    assert row["pose_model_schema_binding_sha256"] == expected_binding["binding_sha256"]
    for key in (
        "target_id",
        "crop_run",
        "raw_run",
        "refined_run",
        "finalization_result",
    ):
        assert row[key] == reference[key]

    # The binding the terminal job writes for this model, schema and dataset passes.
    require = registry_finalize_mod._require_planned_model  # noqa: SLF001
    require(expected_binding, row)

    schema = schema_from_package(POSE_SCHEMA)
    other_dataset = build_tailcyclenet_pose_model_binding(
        model_sha256=MODEL_SHA256,
        pose_schema=schema,
        tailcyclenet_dataset_name="another-dataset",
    )
    other_model = build_tailcyclenet_pose_model_binding(
        model_sha256="9" * 64,
        pose_schema=schema,
        tailcyclenet_dataset_name=DATASET,
    )
    other_schema = build_tailcyclenet_pose_model_binding(
        model_sha256=MODEL_SHA256,
        pose_schema=schema_from_package("traditional_v2"),
        tailcyclenet_dataset_name=DATASET,
    )
    registered_ids = {
        **expected_binding,
        "model": {**expected_binding["model"], "registry_set_id": "pose_set"},
    }
    for wrong in (other_dataset, other_model, other_schema, registered_ids):
        with pytest.raises(RuntimeError, match="different TailCycleNet model"):
            require(wrong, row)


def test_candidate_validator_model_check_is_unchanged_for_a_registered_model() -> None:
    require = registry_finalize_mod._require_planned_model  # noqa: SLF001
    target = {
        "model_set_id": "pose_set",
        "model_run_id": "pose_run",
        "model_sha256": "a" * 64,
    }
    binding = {
        "binding_kind": "registered_training_manifest_v1",
        "model": {
            "registry_set_id": "pose_set",
            "registry_run_id": "pose_run",
            "sha256": "a" * 64,
        },
    }

    require(binding, target)
    for field, value in (
        ("registry_set_id", "other_set"),
        ("registry_run_id", "other_run"),
        ("sha256", "b" * 64),
    ):
        wrong = {**binding, "model": {**binding["model"], field: value}}
        with pytest.raises(RuntimeError, match="binds a different exact model"):
            require(wrong, target)
    # An unregistered binding never satisfies a registered-model plan.
    explicit = {**binding, "model": {**binding["model"], "registry_set_id": None}}
    with pytest.raises(RuntimeError, match="binds a different exact model"):
        require(explicit, target)


def test_candidate_validator_accepts_a_tailcyclenet_plan_and_reports_per_target(
    tmp_path: Path, monkeypatch
) -> None:
    _ultralytics, plan, _checks = _plans(tmp_path, monkeypatch, target_count=1)
    planner.materialize_plan_bundle(plan)

    report = registry_finalize_mod.finalize_registry(plan.run_root, apply=False)

    # The plan is read; the target fails only because nothing was published.
    assert report["registry_access"] == "none"
    assert (
        report["deferred_registry_update"] == plan.to_json()["deferred_registry_update"]
    )
    assert report["target_count"] == 1 and report["validated_count"] == 0
    assert report["status"] == "error" and report["activation_performed"] is False
    assert report["errors"][0]["target_id"] == "target_0"
    assert "Unsupported" not in report["errors"][0]["error"]
    assert "incomplete" not in report["errors"][0]["error"]


def test_candidate_validator_refuses_an_unknown_producer_or_schema(
    tmp_path: Path, monkeypatch
) -> None:
    _ultralytics, plan, _checks = _plans(tmp_path, monkeypatch, target_count=1)
    payload = plan.to_json()
    payload["targets"][0]["keypoint_producer"]["producer"] = "another_model"
    with pytest.raises(
        ValueError, match="unsupported keypoint producer: 'another_model'"
    ):
        registry_finalize_mod._target_rows(payload)  # noqa: SLF001

    payload = plan.to_json()
    payload["targets"][0]["keypoint_producer"]["pose_model_schema_binding_sha256"] = ""
    with pytest.raises(ValueError, match="incomplete"):
        registry_finalize_mod._target_rows(payload)  # noqa: SLF001

    payload = plan.to_json()
    payload["schema"] = "palette.whole_recording_keypoint_bsub_plan.v7"
    _write_json(tmp_path / "other" / "plan.json", payload)
    with pytest.raises(ValueError, match="Unsupported whole-recording plan schema"):
        registry_finalize_mod.finalize_registry(tmp_path / "other", apply=False)


def test_pose_schema_used_here_has_the_19_tailcyclenet_points() -> None:
    labels, _edges = pose_schema_labels_and_edges(schema_from_package(POSE_SCHEMA))

    assert len(labels) == 19
    assert {"swim_bladder", "eye_left", "eye_right"} <= set(labels)


# --- the registered recording directory check both producers make -----------


def test_registered_recording_dir_check_reads_the_registry(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.sqlite"
    recording_dir = tmp_path / "recordings" / "rec_a"
    recording_dir.mkdir(parents=True)
    registry = registry_from_empty_template(registry_path)
    try:
        registry.upsert_recording(
            recording_id="rec_a", recording_path=str(recording_dir.resolve())
        )
        registry.conn.commit()
    finally:
        registry.close()

    common_mod.validate_registered_recording_dir(
        registry_path=registry_path, recording_id="rec_a", recording_dir=recording_dir
    )
    for check in (
        lambda **kwargs: common_mod.validate_registered_recording_dir(**kwargs),
        # The Ultralytics path makes the same check, first, while resolving its model.
        lambda **kwargs: common_mod.resolve_pose_model_binding(
            **kwargs, set_id="pose_set", run_id="pose_run"
        ),
    ):
        with pytest.raises(ValueError, match="Recording id is not registered: rec_b"):
            check(
                registry_path=registry_path,
                recording_id="rec_b",
                recording_dir=recording_dir,
            )
        with pytest.raises(ValueError, match="Recording path mismatch for rec_a"):
            check(
                registry_path=registry_path,
                recording_id="rec_a",
                recording_dir=tmp_path / "recordings" / "elsewhere",
            )


# --- where --apply sends bsub ------------------------------------------------


def _apply_through_the_command_line(
    tmp_path: Path, monkeypatch, *extra: str, environment_host: str | None = None
) -> dict:
    """Run ``main --apply`` with submission replaced; return what it was given.

    ``apply_plan`` is the planner's only submission path.  It is replaced here,
    so no plan is written and no command is run.
    """

    _prepare_cli(tmp_path, monkeypatch)
    if environment_host is None:
        monkeypatch.delenv("PALETTE_LSF_SUBMIT_HOST", raising=False)
    else:
        monkeypatch.setenv("PALETTE_LSF_SUBMIT_HOST", environment_host)
    seen: dict = {"hosts": []}

    def ssh_runner_for(host: str):
        seen["hosts"].append(host)
        return ("ssh runner", host)

    def record_apply(plan, *, runner):
        seen["runner"] = runner
        seen["plan"] = plan
        return {"status": "submitted"}

    monkeypatch.setattr(planner, "build_ssh_bsub_runner", ssh_runner_for)
    monkeypatch.setattr(planner, "apply_plan", record_apply)
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        assert (
            planner.main(
                [
                    *_cli_arguments(tmp_path),
                    "--model-set-id",
                    "pose_set",
                    "--model-run-id",
                    "pose_run",
                    "--model-input-contract",
                    str(tmp_path / "pose_model_input_contract.json"),
                    *extra,
                ]
            )
            == 0
        )
    seen["stdout"] = stream.getvalue()
    return seen


def test_apply_runs_bsub_on_this_machine_by_default(
    tmp_path: Path, monkeypatch
) -> None:
    seen = _apply_through_the_command_line(tmp_path, monkeypatch, "--apply")

    assert seen["runner"] is subprocess.run
    assert seen["hosts"] == []
    assert not (tmp_path / "run_cli").exists()


def test_apply_sends_bsub_through_the_submit_host(tmp_path: Path, monkeypatch) -> None:
    seen = _apply_through_the_command_line(
        tmp_path, monkeypatch, "--apply", "--submit-host", "login1-citrus-poller"
    )

    assert seen["runner"] == ("ssh runner", "login1-citrus-poller")
    assert seen["hosts"] == ["login1-citrus-poller"]
    assert seen["plan"].run_root == (tmp_path / "run_cli").resolve()


def test_submit_host_defaults_to_the_environment_and_the_option_wins(
    tmp_path: Path, monkeypatch
) -> None:
    from_environment = _apply_through_the_command_line(
        tmp_path / "a", monkeypatch, "--apply", environment_host="login1-citrus-poller"
    )
    overridden = _apply_through_the_command_line(
        tmp_path / "b",
        monkeypatch,
        "--apply",
        "--submit-host",
        "another-host",
        environment_host="login1-citrus-poller",
    )
    blank = _apply_through_the_command_line(
        tmp_path / "c", monkeypatch, "--apply", "--submit-host", "  "
    )

    assert from_environment["runner"] == ("ssh runner", "login1-citrus-poller")
    assert overridden["runner"] == ("ssh runner", "another-host")
    assert blank["runner"] is subprocess.run and blank["hosts"] == []


def test_submit_host_does_nothing_in_a_dry_run(tmp_path: Path, monkeypatch) -> None:
    seen = _apply_through_the_command_line(
        tmp_path, monkeypatch, "--dry-run", "--submit-host", "login1-citrus-poller"
    )

    assert "runner" not in seen and seen["hosts"] == []
    assert "bsub command templates (no jobs submitted)" in seen["stdout"]
    assert not (tmp_path / "run_cli" / "lsf_submission.json").exists()


def test_submit_host_is_the_crop_planners_option() -> None:
    """Same option, default and help as ``whole_recording_crop``."""

    from fisheye.cluster import whole_recording_crop as crop_planner

    def submit_host_action(parser):
        (action,) = [
            action
            for action in parser._actions  # noqa: SLF001
            if "--submit-host" in action.option_strings
        ]
        return action

    ours = submit_host_action(planner.build_parser())
    theirs = submit_host_action(crop_planner._build_parser())  # noqa: SLF001
    assert (ours.option_strings, ours.default, ours.help, ours.type, ours.nargs) == (
        theirs.option_strings,
        theirs.default,
        theirs.help,
        theirs.type,
        theirs.nargs,
    )
