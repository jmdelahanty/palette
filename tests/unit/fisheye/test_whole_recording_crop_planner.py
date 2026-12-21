from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from fisheye.cluster import whole_recording_crop as crop_planner
from fisheye.cluster.keypoints import whole_recording as keypoint_planner
from fisheye.cluster.lsf import LsfResources, build_bsub_command
from fisheye.cluster.lsf import runtime as lsf_runtime

COMMIT = "a" * 40
HYBRID_RUN = "crop_hybrid_test_v1"
GEOMETRY_RUN = "crop_geometry_test_v1"
REFINED_RUN = "refined_detect_geometry_review_test"
PROVIDER_SHA256 = "b" * 64


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_target(tmp_path: Path, name: str) -> dict[str, str]:
    recording_dir = tmp_path / "recordings" / name
    analysis_zarr = recording_dir / "zarr" / f"{name}_analysis.zarr"
    _write_json(
        analysis_zarr / "refined_detect_runs" / REFINED_RUN / "zarr.json",
        {"zarr_format": 3, "node_type": "group"},
    )
    return {
        "target_id": name,
        "recording_id": f"source_recording_{name}",
        "recording_dir": str(recording_dir),
        "analysis_zarr": str(analysis_zarr),
        "refined_detect_run": REFINED_RUN,
        "camera_id": "2010096",
        "roi_cache_manifest": str(
            tmp_path / "flat_roi_cache" / name / "flat_roi_cache.json"
        ),
    }


def _write_manifest(tmp_path: Path, targets: list[dict], **overrides) -> Path:
    payload = {
        "schema": crop_planner.TARGET_MANIFEST_SCHEMA,
        "expected_target_count": len(targets),
        "targets": targets,
        **overrides,
    }
    manifest = tmp_path / "crop_targets.json"
    _write_json(manifest, payload)
    return manifest


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "scripts" / "py").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    return repo


def _build_plan(tmp_path: Path, monkeypatch, *, target_count: int = 2, **kwargs):
    monkeypatch.setattr(
        crop_planner.keypoints, "_repo_head_commit", lambda _repo: COMMIT
    )
    if "manifest_path" not in kwargs:
        kwargs["manifest_path"] = _write_manifest(
            tmp_path,
            [_make_target(tmp_path, f"target_{index}") for index in range(target_count)],
        )
    arguments = {
        "run_label": "crop_test_20261219",
        "repo": _make_repo(tmp_path),
        "palette_commit": COMMIT,
        "run_root": tmp_path / "run",
        "hybrid_crop_run": HYBRID_RUN,
        "geometry_crop_run": GEOMETRY_RUN,
        **kwargs,
    }
    return crop_planner.build_plan(**arguments)


def _option(argv, flag: str) -> str:
    values = list(argv)
    return values[values.index(flag) + 1]


def _options(argv, flag: str) -> list[str]:
    values = list(argv)
    return [values[i + 1] for i, value in enumerate(values) if value == flag]


def _worker_shell(job) -> str:
    """The ``bash -lc`` text a stage job runs inside the runtime envelope."""

    command = list(job.command)
    tail = command[command.index("--") + 1 :]
    assert tail[:2] == ["bash", "-lc"] and len(tail) == 3
    return tail[2]


def test_plan_chains_hybrid_crop_then_geometry_then_one_targets_job(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _build_plan(tmp_path, monkeypatch, target_count=2)
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}

    assert list(jobs) == [
        "hybrid_crop:target_0",
        "crop_geometry:target_0",
        "hybrid_crop:target_1",
        "crop_geometry:target_1",
        "keypoint_mask_targets",
    ]
    assert jobs["hybrid_crop:target_0"].dependency is None
    assert jobs["crop_geometry:target_0"].dependency.upstream_job_keys == (
        "hybrid_crop:target_0",
    )
    assert jobs["crop_geometry:target_1"].dependency.upstream_job_keys == (
        "hybrid_crop:target_1",
    )
    assert jobs["keypoint_mask_targets"].dependency.upstream_job_keys == (
        "crop_geometry:target_0",
        "crop_geometry:target_1",
    )
    assert plan.lsf_workflow.family == "analysis.whole_recording_crop"

    payload = plan.to_json()
    assert payload["schema"] == crop_planner.PLAN_SCHEMA
    assert payload["target_count"] == 2
    assert payload["keypoint_mask_targets"] == str(
        plan.run_root / "keypoint_mask_targets.json"
    )
    first = payload["targets"][0]
    assert first["jobs"] == {
        "hybrid_crop": "hybrid_crop:target_0",
        "crop_geometry": "crop_geometry:target_0",
    }
    # Results, status and logs all live under the run root.
    assert first["results"] == {
        "hybrid_crop": str(plan.run_root / "results" / "target_0.hybrid_crop.json"),
        "crop_geometry": str(
            plan.run_root / "results" / "target_0.crop_geometry.json"
        ),
    }
    for job in jobs.values():
        assert job.stdout_path.parent == plan.run_root / "logs"
        assert Path(_option(job.command, "--status-json")).parent == (
            plan.run_root / "status"
        )
    # The supplemental cache goes beside the ROI cache manifest.
    assert first["supplemental_manifest"] == str(
        tmp_path / "flat_roi_cache" / "target_0" / "hybrid_supplement.manifest.json"
    )


def test_stage_jobs_run_the_walkthrough_commands_with_its_environment(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    repo = plan.repo
    target = plan.targets[0].target
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    hybrid = jobs["hybrid_crop:target_0"]
    geometry = jobs["crop_geometry:target_0"]
    scratch = (
        "/scratch/__PALETTE_LSF_USER__/__PALETTE_LSF_JOBID__/"
        "palette_whole_recording_crop"
    )
    registry_environment = (
        f"env PALETTE_REGISTRY_PATH={scratch}/unused_registry.sqlite "
        f"PALETTE_LABELING_STORE_PATH={scratch}/unused_labeling.sqlite "
    )

    assert _worker_shell(hybrid) == (
        f"mkdir -p {scratch} && {registry_environment}"
        f"{repo}/scripts/py -m fisheye.utils.build_hybrid_acquisition_offline_crop_run "
        f"{target.analysis_zarr} --refined-detect-run {REFINED_RUN} "
        f"--run-name {HYBRID_RUN} --recording-dir {target.recording_dir} "
        "--supplemental-manifest-path "
        f"{tmp_path}/flat_roi_cache/target_0/hybrid_supplement.manifest.json "
        f"--apply --output-json {plan.run_root}/results/target_0.hybrid_crop.json"
    )
    assert _worker_shell(geometry) == (
        f"mkdir -p {scratch}/crop_geometry_candidate && {registry_environment}"
        f"{repo}/scripts/py -m fisheye.utils.publish_crop_geometry_candidate "
        f"--analysis-zarr {target.analysis_zarr} --run-id {GEOMETRY_RUN} "
        "--purpose zebrafish_keypoints_and_subject_masks --camera-id 2010096 "
        f"--source-refined-run {REFINED_RUN} "
        "--registered-gate-requirement from_source "
        f"--geometry-origin-provider-run {HYBRID_RUN} "
        "--roi-size-from-geometry-origin-provider "
        f"--scratch-root {scratch}/crop_geometry_candidate "
        f"--result-json {plan.run_root}/results/target_0.crop_geometry.json"
    )

    for job, stage, run in (
        (hybrid, "hybrid_crop", HYBRID_RUN),
        (geometry, "crop_geometry", GEOMETRY_RUN),
    ):
        command = list(job.command)
        assert command[:5] == [
            "env",
            f"PYTHONPATH={repo}/src",
            f"{repo}/scripts/py",
            "-m",
            "fisheye.cluster.lsf.runtime",
        ]
        assert _option(command, "--job-key") == f"{stage}:target_0"
        assert _option(command, "--stage") == stage
        assert _option(command, "--cwd") == str(repo)
        assert _option(command, "--status-json") == str(
            plan.run_root / "status" / f"target_0.{stage}.__PALETTE_LSF_JOBID__.json"
        )
        assert sorted(_options(command, "--env")) == sorted(
            [
                f"PYTHONPATH={repo}/src",
                "PALETTE_DISABLE_REGISTRY_WRITES=1",
                "OMP_NUM_THREADS=2",
                "MKL_NUM_THREADS=2",
                "OPENBLAS_NUM_THREADS=2",
                "NUMEXPR_NUM_THREADS=2",
            ]
        )
        assert _options(command, "--cleanup-path") == [scratch]
        assert _options(command, "--expected-output") == [
            str(target.analysis_zarr / "crop_runs" / run / "zarr.json"),
            str(plan.run_root / "results" / f"target_0.{stage}.json"),
        ]

    # The runtime fills in the job id and user in the worker text; the scratch
    # paths resolve under this job's own scratch folder.
    expanded = lsf_runtime.expand_runtime_tokens(
        _worker_shell(geometry), {"USER": "tester", "LSB_JOBID": "4242"}
    )
    assert "__PALETTE_LSF" not in expanded
    assert (
        "PALETTE_REGISTRY_PATH=/scratch/tester/4242/palette_whole_recording_crop/"
        "unused_registry.sqlite"
    ) in expanded

    writer = jobs["keypoint_mask_targets"]
    writer_command = list(writer.command)
    assert writer_command[writer_command.index("--") + 1 :] == [
        f"{repo}/scripts/py",
        "-m",
        "fisheye.cluster.whole_recording_crop",
        "write-targets",
        "--plan",
        str(plan.run_root / "plan.json"),
        "--output-json",
        str(plan.run_root / "keypoint_mask_targets.json"),
    ]
    assert _options(writer_command, "--expected-output") == [
        str(plan.run_root / "keypoint_mask_targets.json")
    ]


def test_stage_worker_shell_creates_scratch_and_passes_environment(
    tmp_path: Path, monkeypatch
) -> None:
    """Run the geometry job's worker text against a stand-in ``scripts/py``."""

    plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    record = tmp_path / "worker_record.txt"
    stand_in = plan.repo / "scripts" / "py"
    stand_in.write_text(
        "#!/usr/bin/env bash\n"
        "{\n"
        '  printf \'%s\\n\' "$PALETTE_REGISTRY_PATH" "$PALETTE_LABELING_STORE_PATH"\n'
        '  printf \'%s\\n\' "$@"\n'
        f"}} > {record}\n",
        encoding="utf-8",
    )
    stand_in.chmod(0o755)
    geometry = next(
        job for job in plan.lsf_workflow.jobs if job.job_key == "crop_geometry:target_0"
    )
    shell = lsf_runtime.expand_runtime_tokens(
        _worker_shell(geometry), {"USER": "tester", "LSB_JOBID": "4242"}
    )
    # /scratch exists only on compute nodes; run under a temporary stand-in.
    local_scratch = tmp_path / "node_scratch"
    shell = shell.replace("/scratch/tester/4242", str(local_scratch))

    # ``-c`` instead of the job's ``-lc`` keeps the test off the login profile.
    subprocess.run(["bash", "-c", shell], check=True, cwd=plan.repo)

    stage_scratch = local_scratch / "palette_whole_recording_crop"
    assert (stage_scratch / "crop_geometry_candidate").is_dir()
    recorded = record.read_text(encoding="utf-8").splitlines()
    assert recorded[:2] == [
        str(stage_scratch / "unused_registry.sqlite"),
        str(stage_scratch / "unused_labeling.sqlite"),
    ]
    argv = recorded[2:]
    assert argv[:2] == ["-m", "fisheye.utils.publish_crop_geometry_candidate"]
    assert _option(argv, "--scratch-root") == str(
        stage_scratch / "crop_geometry_candidate"
    )
    assert argv[-2:] == [
        "--result-json",
        str(plan.run_root / "results" / "target_0.crop_geometry.json"),
    ]


def test_rendered_bsub_commands_for_one_target(tmp_path: Path, monkeypatch) -> None:
    plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    hybrid, geometry, writer = plan.lsf_workflow.topological_jobs()
    job_ids = {
        "hybrid_crop:target_0": "101",
        "crop_geometry:target_0": "102",
    }

    hybrid_bsub = build_bsub_command(hybrid, job_ids)
    assert hybrid_bsub[0] == "bsub"
    assert _option(hybrid_bsub, "-J") == "hc_crop_test_20261219_target_0"
    assert _option(hybrid_bsub, "-q") == "gpu_l4"
    assert _option(hybrid_bsub, "-n") == "2"
    assert _option(hybrid_bsub, "-W") == "1:00"
    assert _option(hybrid_bsub, "-gpu") == "num=1"
    assert _option(hybrid_bsub, "-R") == "rusage[mem=15G]"
    assert "-w" not in hybrid_bsub[: hybrid_bsub.index("env")]
    assert _option(hybrid_bsub, "-oo") == str(
        plan.run_root / "logs" / "hc_crop_test_20261219_target_0.%J.out"
    )

    geometry_bsub = build_bsub_command(geometry, job_ids)
    scheduler_part = geometry_bsub[: geometry_bsub.index("env")]
    assert _option(scheduler_part, "-J") == "cg_crop_test_20261219_target_0"
    assert _option(scheduler_part, "-q") == "short"
    assert _option(scheduler_part, "-n") == "2"
    assert _option(scheduler_part, "-W") == "0:30"
    assert _option(scheduler_part, "-w") == "done(101)"
    assert "-gpu" not in scheduler_part

    writer_bsub = build_bsub_command(writer, job_ids)
    scheduler_part = writer_bsub[: writer_bsub.index("env")]
    assert _option(scheduler_part, "-q") == "short"
    assert _option(scheduler_part, "-n") == "1"
    assert _option(scheduler_part, "-w") == "done(102)"
    assert "-gpu" not in scheduler_part


def test_resource_overrides_and_thread_caps_follow_the_stage(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _build_plan(
        tmp_path,
        monkeypatch,
        target_count=1,
        hybrid_crop_resources=LsfResources(
            queue="gpu_a100", ncores=4, mem_gb=20, gpus=1, walltime="2:00"
        ),
    )
    hybrid, geometry, _writer = plan.lsf_workflow.topological_jobs()
    hybrid_bsub = build_bsub_command(hybrid)
    assert _option(hybrid_bsub, "-q") == "gpu_a100"
    assert _option(hybrid_bsub, "-W") == "2:00"
    assert "OMP_NUM_THREADS=4" in _options(hybrid.command, "--env")
    assert "OMP_NUM_THREADS=2" in _options(geometry.command, "--env")

    # The short queue's run limit is enforced when the workflow is built.
    with pytest.raises(ValueError, match="run limit of queue 'short'"):
        _build_plan(
            tmp_path,
            monkeypatch,
            target_count=1,
            crop_geometry_resources=LsfResources(
                queue="short", ncores=2, mem_gb=15, walltime="2:00"
            ),
        )


def test_supplemental_cache_root_places_one_folder_per_recording(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "supplemental"
    plan = _build_plan(
        tmp_path, monkeypatch, target_count=2, supplemental_cache_root=root
    )
    assert [target.supplemental_manifest for target in plan.targets] == [
        root / "target_0" / "hybrid_supplement.manifest.json",
        root / "target_1" / "hybrid_supplement.manifest.json",
    ]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p.update(schema="palette.other.v1"), "Unsupported crop target"),
        (lambda p: p.pop("expected_target_count"), "missing field.*expected_target"),
        (lambda p: p.update(expected_target_count=3), "expected_target_count is 3"),
        (lambda p: p.update(expected_target_count="2"), "positive integer"),
        (lambda p: p.update(notes="x"), "unknown field.*notes"),
        (lambda p: p.update(targets=[]), "non-empty 'targets'"),
        (lambda p: p["targets"][0].pop("camera_id"), "missing field.*camera_id"),
        (
            lambda p: p["targets"][1].pop("refined_detect_run"),
            "target 2.*missing field.*refined_detect_run",
        ),
        (
            lambda p: p["targets"][0].update(crop_run="crop_001"),
            "unknown field.*crop_run",
        ),
        (lambda p: p["targets"][0].update(camera_id=2010096), "non-empty string"),
        (lambda p: p["targets"][0].update(recording_id=" "), "non-empty string"),
        (
            lambda p: p["targets"][0].update(analysis_zarr="relative/a.zarr"),
            "absolute path",
        ),
        (lambda p: p["targets"][0].update(target_id="bad id"), "target_id must be"),
        (
            lambda p: p["targets"][0].update(refined_detect_run="a/b"),
            "refined_detect_run must be",
        ),
        (
            lambda p: p["targets"][1].update(target_id=p["targets"][0]["target_id"]),
            "target_id values must be unique",
        ),
        (
            lambda p: p["targets"][1].update(
                recording_id=p["targets"][0]["recording_id"]
            ),
            "recording_id values must be unique",
        ),
        (
            lambda p: p["targets"][1].update(
                analysis_zarr=p["targets"][0]["analysis_zarr"]
            ),
            "analysis_zarr values must be unique",
        ),
        (
            lambda p: p["targets"][1].update(
                roi_cache_manifest=p["targets"][0]["roi_cache_manifest"]
            ),
            "roi_cache_manifest values must be unique",
        ),
    ],
)
def test_manifest_validation_refusals(tmp_path: Path, mutate, message: str) -> None:
    payload = {
        "schema": crop_planner.TARGET_MANIFEST_SCHEMA,
        "expected_target_count": 2,
        "targets": [_make_target(tmp_path, "a"), _make_target(tmp_path, "b")],
    }
    mutate(payload)
    manifest = tmp_path / "crop_targets.json"
    _write_json(manifest, payload)
    with pytest.raises(ValueError, match=message):
        crop_planner.load_crop_target_manifest(manifest)


def test_manifest_loader_keeps_the_roi_cache_manifest_as_written(
    tmp_path: Path,
) -> None:
    target = _make_target(tmp_path, "a")
    target["roi_cache_manifest"] = "/nrs/cache//a/./flat_roi_cache.json"
    loaded = crop_planner.load_crop_target_manifest(_write_manifest(tmp_path, [target]))
    assert loaded[0].roi_cache_manifest == "/nrs/cache//a/./flat_roi_cache.json"
    assert loaded[0].camera_id == "2010096"


@pytest.mark.parametrize("existing_run", [HYBRID_RUN, GEOMETRY_RUN])
def test_plan_refuses_an_existing_crop_run(
    tmp_path: Path, monkeypatch, existing_run: str
) -> None:
    target = _make_target(tmp_path, "target_0")
    _write_json(
        Path(target["analysis_zarr"]) / "crop_runs" / existing_run / "zarr.json",
        {"zarr_format": 3, "node_type": "group"},
    )
    manifest = _write_manifest(tmp_path, [target])
    with pytest.raises(FileExistsError, match=f"already exists.*{existing_run}"):
        _build_plan(tmp_path, monkeypatch, manifest_path=manifest)


def test_plan_refuses_an_existing_supplemental_cache(
    tmp_path: Path, monkeypatch
) -> None:
    target = _make_target(tmp_path, "target_0")
    _write_json(
        Path(target["roi_cache_manifest"]).parent / "hybrid_supplement.manifest.json",
        {},
    )
    manifest = _write_manifest(tmp_path, [target])
    with pytest.raises(FileExistsError, match="hybrid_supplement.manifest.json"):
        _build_plan(tmp_path, monkeypatch, manifest_path=manifest)


def test_plan_refuses_missing_store_refined_run_and_bad_arguments(
    tmp_path: Path, monkeypatch
) -> None:
    target = _make_target(tmp_path, "target_0")
    target["refined_detect_run"] = "refined_detect_not_there"
    with pytest.raises(FileNotFoundError, match="Refined detect run not found"):
        _build_plan(
            tmp_path, monkeypatch, manifest_path=_write_manifest(tmp_path, [target])
        )

    missing = _make_target(tmp_path, "target_1")
    missing["analysis_zarr"] = str(tmp_path / "recordings" / "target_1" / "no.zarr")
    with pytest.raises(FileNotFoundError, match="Analysis Zarr not found"):
        _build_plan(
            tmp_path, monkeypatch, manifest_path=_write_manifest(tmp_path, [missing])
        )

    with pytest.raises(ValueError, match="two different run names"):
        _build_plan(tmp_path, monkeypatch, geometry_crop_run=HYBRID_RUN)
    with pytest.raises(ValueError, match="hybrid_crop_run must be"):
        _build_plan(tmp_path, monkeypatch, hybrid_crop_run="crop/hybrid")
    with pytest.raises(ValueError, match="does not match the exact HEAD"):
        _build_plan(tmp_path, monkeypatch, palette_commit="c" * 40)
    with pytest.raises(ValueError, match="full 40-character"):
        _build_plan(tmp_path, monkeypatch, palette_commit="abc123")


def test_plan_bundle_is_durable_and_apply_submits_through_the_shared_backend(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    payload = crop_planner.materialize_plan_bundle(plan)
    assert json.loads((plan.run_root / "plan.json").read_text(encoding="utf-8")) == (
        json.loads(json.dumps(payload))
    )
    assert json.loads(
        (plan.run_root / "lsf_plan.json").read_text(encoding="utf-8")
    )["submission_order"] == [
        "hybrid_crop:target_0",
        "crop_geometry:target_0",
        "keypoint_mask_targets",
    ]
    for name in ("logs", "status", "results"):
        assert (plan.run_root / name).is_dir()

    job_ids = iter(("101", "102", "103"))
    calls: list[list[str]] = []

    def fake_runner(argv, **_kwargs):
        calls.append(list(argv))
        return SimpleNamespace(
            returncode=0,
            stdout=f"Job <{next(job_ids)}> is submitted to queue <test>.",
            stderr="",
        )

    result = crop_planner.apply_plan(plan, runner=fake_runner)
    assert result["status"] == "submitted"
    assert result["job_ids_by_key"] == {
        "hybrid_crop:target_0": "101",
        "crop_geometry:target_0": "102",
        "keypoint_mask_targets": "103",
    }
    assert [call[0] for call in calls] == ["bsub", "bsub", "bsub"]
    assert _option(calls[1], "-w") == "done(101)"
    assert _option(calls[2], "-w") == "done(102)"
    assert (plan.run_root / "lsf_submission.json").is_file()

    with pytest.raises(FileExistsError, match="Submission evidence already exists"):
        crop_planner.apply_plan(plan, runner=fake_runner)

    # A different plan cannot reuse the run root.
    other = _build_plan(
        tmp_path, monkeypatch, target_count=1, hybrid_crop_run="crop_hybrid_other"
    )
    with pytest.raises(FileExistsError, match="different plan"):
        crop_planner.materialize_plan_bundle(other)


def test_cli_dry_run_writes_the_plan_and_prints_bsub_commands(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        crop_planner.keypoints, "_repo_head_commit", lambda _repo: COMMIT
    )
    monkeypatch.setattr(
        crop_planner.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("a dry run must not run a command"),
    )
    manifest = _write_manifest(tmp_path, [_make_target(tmp_path, "target_0")])
    run_root = tmp_path / "run"
    argv = [
        "--manifest", str(manifest),
        "--run-label", "crop_cli",
        "--run-root", str(run_root),
        "--palette-repo", str(_make_repo(tmp_path)),
        "--palette-commit", COMMIT,
        "--hybrid-crop-run", HYBRID_RUN,
        "--geometry-crop-run", GEOMETRY_RUN,
        "--hybrid-walltime", "1:30",
        "--geometry-ncores", "4",
        "--dry-run",
    ]
    assert crop_planner.main(argv) == 0
    printed = capsys.readouterr().out
    assert printed.count("bsub -J") == 3
    plan = json.loads((run_root / "plan.json").read_text(encoding="utf-8"))
    resources = {
        job["job_key"]: job["resources"] for job in plan["lsf_workflow"]["jobs"]
    }
    assert resources["hybrid_crop:target_0"] == {
        "queue": "gpu_l4",
        "ncores": 2,
        "mem_gb": 15,
        "gpus": 1,
        "walltime": "1:30",
        "span_hosts": None,
        "extra_lsf_args": [],
    }
    assert resources["crop_geometry:target_0"]["ncores"] == 4
    assert resources["crop_geometry:target_0"]["walltime"] == "0:30"
    assert not (run_root / "lsf_submission.json").exists()


def _finished_plan(tmp_path: Path, monkeypatch, *, target_count: int = 2) -> Path:
    """Materialize a plan and write the result files its two stages would."""

    plan = _build_plan(tmp_path, monkeypatch, target_count=target_count)
    crop_planner.materialize_plan_bundle(plan)
    for index, planned in enumerate(plan.targets):
        provider = f"{index:x}" * 64
        _write_json(
            planned.hybrid_result,
            {
                "status": "ok",
                "applied": True,
                "target_crop_run": HYBRID_RUN,
                "zarr_path": str(planned.target.analysis_zarr.resolve()),
                "refined_detect_run": REFINED_RUN,
                "provider_record_sha256": provider,
            },
        )
        _write_json(
            planned.geometry_result,
            {
                "status": "complete",
                "run_id": GEOMETRY_RUN,
                "analysis_zarr": str(planned.target.analysis_zarr),
                "geometry_origin_binding": {
                    "run_id": HYBRID_RUN,
                    "provider_record_sha256": provider,
                },
            },
        )
    return plan.run_root / "plan.json"


def _edit_json(path: Path, **updates) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(updates)
    _write_json(path, payload)


def test_targets_writer_output_is_accepted_by_the_keypoint_mask_loader(
    tmp_path: Path, monkeypatch
) -> None:
    plan_path = _finished_plan(tmp_path, monkeypatch, target_count=2)
    output = plan_path.parent / "keypoint_mask_targets.json"

    assert crop_planner.main(["write-targets", "--plan", str(plan_path)]) == 0

    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["schema"] == "palette.whole_recording_keypoint_targets.v1"
    assert written["expected_target_count"] == 2
    recording_dir = tmp_path / "recordings" / "target_1"
    assert written["targets"][1] == {
        "target_id": "target_1",
        "recording_id": "source_recording_target_1",
        "recording_dir": str(recording_dir),
        "analysis_zarr": str(recording_dir / "zarr" / "target_1_analysis.zarr"),
        "roi_cache_manifest": str(
            tmp_path / "flat_roi_cache" / "target_1" / "flat_roi_cache.json"
        ),
        "crop_run": HYBRID_RUN,
        "roi_provider_record_sha256": "1" * 64,
        "geometry_crop_run": GEOMETRY_RUN,
    }

    loaded = keypoint_planner.load_target_manifest(output)
    assert [target.target_id for target in loaded] == ["target_0", "target_1"]
    assert loaded[0].crop_run == HYBRID_RUN
    assert loaded[0].geometry_crop_run == GEOMETRY_RUN
    assert loaded[0].roi_provider_record_sha256 == "0" * 64
    assert loaded[1].analysis_zarr == (
        recording_dir / "zarr" / "target_1_analysis.zarr"
    ).resolve()
    assert loaded[1].roi_cache_manifest == (
        tmp_path / "flat_roi_cache" / "target_1" / "flat_roi_cache.json"
    ).resolve()

    # Writing the same content again is accepted; different content is not.
    crop_planner.write_keypoint_mask_targets(plan_path)
    _edit_json(output, expected_target_count=1)
    with pytest.raises(FileExistsError, match="different keypoint-and-mask targets"):
        crop_planner.write_keypoint_mask_targets(plan_path)


@pytest.mark.parametrize(
    ("result", "updates", "message"),
    [
        ("hybrid_crop", None, "Hybrid crop result is missing"),
        ("crop_geometry", None, "Crop geometry result is missing"),
        ("hybrid_crop", {"status": "planned"}, "status 'ok'"),
        ("hybrid_crop", {"applied": False}, "applied run"),
        ("hybrid_crop", {"target_crop_run": "crop_other"}, "names run 'crop_other'"),
        ("hybrid_crop", {"zarr_path": "/other/store.zarr"}, "names store"),
        (
            "hybrid_crop",
            {"refined_detect_run": "refined_other"},
            "names refined detect run",
        ),
        ("hybrid_crop", {"provider_record_sha256": None}, "provider_record_sha256"),
        ("hybrid_crop", {"provider_record_sha256": "f" * 64}, "not bound to"),
        ("crop_geometry", {"status": "failed"}, "status is 'failed'"),
        ("crop_geometry", {"run_id": "crop_other"}, "names run 'crop_other'"),
        ("crop_geometry", {"analysis_zarr": "/other/store.zarr"}, "names store"),
        ("crop_geometry", {"geometry_origin_binding": None}, "not bound to"),
    ],
)
def test_targets_writer_refuses_unfinished_or_mismatched_results(
    tmp_path: Path, monkeypatch, result: str, updates, message: str
) -> None:
    plan_path = _finished_plan(tmp_path, monkeypatch, target_count=2)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    result_path = Path(plan["targets"][1]["results"][result])
    if updates is None:
        result_path.unlink()
    else:
        _edit_json(result_path, **updates)

    with pytest.raises(ValueError, match=message) as refusal:
        crop_planner.write_keypoint_mask_targets(plan_path)
    assert "1 of 2 targets are not ready" in str(refusal.value)
    assert "target_1:" in str(refusal.value)
    assert not (plan_path.parent / "keypoint_mask_targets.json").exists()


def test_targets_writer_leaves_no_file_the_keypoint_mask_loader_refuses(
    tmp_path: Path, monkeypatch
) -> None:
    plan_path = _finished_plan(tmp_path, monkeypatch, target_count=1)

    def refuse(_path):
        raise ValueError("Target manifest recording_id values must be unique.")

    monkeypatch.setattr(crop_planner.keypoints, "load_target_manifest", refuse)
    with pytest.raises(ValueError, match="recording_id values must be unique"):
        crop_planner.write_keypoint_mask_targets(plan_path)
    assert not (plan_path.parent / "keypoint_mask_targets.json").exists()


def test_targets_writer_refuses_a_plan_of_another_kind(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    _write_json(plan_path, {"schema": "palette.whole_recording_analysis_bsub_plan.v1"})
    with pytest.raises(ValueError, match="Not a palette.whole_recording_crop_bsub"):
        crop_planner.write_keypoint_mask_targets(plan_path)
