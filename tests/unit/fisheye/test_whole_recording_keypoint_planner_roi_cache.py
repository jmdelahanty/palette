"""Cache builds and cache cleanup in the keypoints-only whole-recording planner.

By default the planner requires every target's flat ROI cache to exist, and the
two plan goldens pin that plan (``test_whole_recording_keypoint_planner_preservation``).
With ``build_missing`` it plans a cache build for each target whose cache is
missing and, when asked, a last job that deletes those caches again.

The rule these tests guard hardest: a cache that existed before the plan is
never built over, never listed for cleanup and never deleted.

Nothing here runs a cache build or a scheduler.  The crop run of each synthetic
target is a stand-in read by the shared cache planner; a "published" cache is
written by the test in the layout the shared publisher uses.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fisheye.cluster import flat_roi_cache as cache_planner
from fisheye.cluster import whole_recording_analysis as analysis_planner
from fisheye.cluster.keypoints import registry_finalize as validator
from fisheye.cluster.keypoints import roi_cache as roi_cache_mod
from fisheye.cluster.keypoints import roi_cache_cleanup as cleanup_mod
from fisheye.cluster.keypoints import whole_recording as planner
from fisheye.cluster.keypoints.common import FlatRoiCacheBinding
from fisheye.cluster.keypoints.roi_cache import RoiCacheBuildOptions
from fisheye.cluster.keypoints.tailcyclenet import (
    DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
)
from fisheye.cluster.lsf import LsfDependency, LsfJob, LsfResources, build_bsub_command
from tests.unit.fisheye.test_flat_roi_cache_workflow import _FakeGroup
from tests.unit.fisheye.test_whole_recording_keypoint_planner import (
    _build_plan,
    _write_json,
)
from tests.unit.fisheye.test_whole_recording_keypoint_planner_tailcyclenet import (
    POSE_SCHEMA,
    _cli_arguments,
    _planned_binding,
    _publisher_job,
    _request,
    _run_cli,
)

RUN_LABEL = "goodcopbadcop_20260710"
PRODUCERS = ("ultralytics", "tailcyclenet")
ROWS, HEIGHT, WIDTH = 2, 348, 348


def _install_crop_dag(monkeypatch, *, roi_size=(HEIGHT, WIDTH), nvdec=()) -> None:
    """Stand in for the live crop runs the shared cache planner reads."""

    def crop_root(analysis_zarr, *_args, **_kwargs):
        name = Path(analysis_zarr).parent.parent.name
        attrs = {
            "roi_size": list(roi_size),
            "crop_signature": f"signature-{name}",
            "crop_revision": "revision-001",
        }
        root_attrs = {}
        if name in nvdec:
            attrs.update(
                {
                    "crop_storage_mode": "geometry_only",
                    "source_video_path": f"/groups/recording/{name}.mp4",
                }
            )
            root_attrs = {"video_width": 4512, "video_height": 4512}
        crop = _FakeGroup(
            {
                "roi_coordinates_full": SimpleNamespace(shape=(ROWS, 4)),
                "frame_indices": SimpleNamespace(shape=(ROWS,)),
            },
            attrs=attrs,
        )
        return _FakeGroup(
            {"crop_runs": _FakeGroup({"crop_001": crop})}, attrs=root_attrs
        )

    monkeypatch.setattr(cache_planner, "open_zarr_group_direct", crop_root)
    monkeypatch.setattr(
        cache_planner, "is_run_complete_in_parent", lambda *_a, **_k: True
    )


def _cache_paths(tmp_path: Path, name: str) -> tuple[Path, Path]:
    manifest = (tmp_path / "caches" / f"{name}.flat_roi_cache.json").resolve()
    return manifest, manifest.with_suffix(".bin")


def _remove_cache(tmp_path: Path, name: str) -> None:
    manifest, _payload = _cache_paths(tmp_path, name)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    (manifest.parent / document["array"]["bin_path"]).unlink()
    manifest.unlink()


def _publish_cache(tmp_path: Path, name: str, **changes) -> None:
    """Write the cache a build job would publish: payload first, manifest last."""

    manifest, payload = _cache_paths(tmp_path, name)
    total = ROWS * HEIGHT * WIDTH
    payload.write_bytes(b"\x00" * total)
    source = {
        "archive_path": str(
            (
                tmp_path / "recordings" / name / "zarr" / f"{name}_analysis.zarr"
            ).resolve()
        ),
        "crop_run_name": "crop_001",
        "crop_signature": f"signature-{name}",
        "crop_revision": "revision-001",
    }
    source.update(changes)
    _write_json(
        manifest,
        {
            "schema": "palette_roi_cache_flat_bin_v1",
            "layout": "flat_bin_v1",
            "cache_complete": True,
            "cache_key": f"cache-{name}",
            "source": source,
            "array": {
                "bin_path": payload.name,
                "dtype": "uint8",
                "shape": [ROWS, HEIGHT, WIDTH],
                "order": "C",
                "total_bytes": total,
                "sha256": f"sha-{name}",
            },
        },
    )


def _arguments(tmp_path: Path, producer: str) -> dict:
    shared = {
        "manifest_path": tmp_path / "targets.json",
        "run_label": RUN_LABEL,
        "repo": tmp_path / "repo",
        "palette_commit": "a" * 40,
        "registry": tmp_path / "registry.sqlite",
        "run_root": tmp_path / "run",
        "min_roi_size": 348,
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
    }
    if producer == "tailcyclenet":
        return {
            **shared,
            "pose_schema": POSE_SCHEMA,
            "prediction_resources": DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
            "tailcyclenet": _request(tmp_path),
        }
    return {
        **shared,
        "model_set_id": "pose_set",
        "model_run_id": "pose_run",
        "model_input_contract_path": tmp_path / "pose_model_input_contract.json",
        "pose_schema": "traditional_v2",
        "batch_size": 256,
        "device": "0",
        "input_mode": "model-contract",
        "progress_every_batches": 1,
        "prediction_resources": LsfResources(
            queue="gpu_l4", ncores=4, mem_gb=32, gpus=1
        ),
    }


def _plans(
    tmp_path: Path,
    monkeypatch,
    producer: str,
    *,
    missing: tuple[str, ...] = ("target_0",),
    **overrides,
):
    """Return (plan with every cache present, plan under the given cache options).

    Both are planned for ``producer`` on the same two targets.  The caches of
    ``missing`` are removed between the two.
    """

    _build_plan(tmp_path, monkeypatch, target_count=2)
    monkeypatch.setattr(planner, "validate_registered_recording_dir", lambda **_k: None)
    _install_crop_dag(monkeypatch)
    reference = planner.build_plan(**_arguments(tmp_path, producer))
    for name in missing:
        _remove_cache(tmp_path, name)
    options = {"roi_cache_policy": "build_missing", **overrides}
    return reference, planner.build_plan(
        **{**_arguments(tmp_path, producer), **options}
    )


def _jobs(plan) -> dict[str, LsfJob]:
    return {job.job_key: job for job in plan.lsf_workflow.jobs}


def _cleanup_options(tmp_path: Path) -> dict:
    return {
        "cleanup_roi_caches": True,
        "roi_cache_cleanup_allowed_root": tmp_path / "caches",
    }


# --- building what is missing -----------------------------------------------


@pytest.mark.parametrize("producer", PRODUCERS)
def test_default_policy_still_requires_the_cache(
    tmp_path: Path, monkeypatch, producer: str
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=2)
    monkeypatch.setattr(planner, "validate_registered_recording_dir", lambda **_k: None)
    _install_crop_dag(monkeypatch)
    _remove_cache(tmp_path, "target_0")

    with pytest.raises(FileNotFoundError, match="ROI cache manifest not found"):
        planner.build_plan(**_arguments(tmp_path, producer))


@pytest.mark.parametrize("producer", PRODUCERS)
def test_missing_cache_is_built_first_and_only_its_prediction_waits_on_it(
    tmp_path: Path, monkeypatch, producer: str
) -> None:
    reference, plan = _plans(tmp_path, monkeypatch, producer)
    jobs, reference_jobs = _jobs(plan), _jobs(reference)
    manifest, payload = _cache_paths(tmp_path, "target_0")
    run_root = (tmp_path / "run").resolve()

    # The cache job is the plan's first job; the rest of the DAG follows it.
    assert [job.job_key for job in plan.lsf_workflow.jobs] == [
        "cache_bundle:000",
        *[job.job_key for job in reference.lsf_workflow.jobs],
    ]
    assert plan.lsf_workflow.topological_jobs()[0].job_key == "cache_bundle:000"
    assert jobs["predict:target_0"].dependency == LsfDependency(("cache_bundle:000",))
    assert jobs["predict:target_1"].dependency is None
    assert jobs["cache_bundle:000"].dependency is None

    # It is the shared publisher, given the planned contract.
    cache_job = jobs["cache_bundle:000"]
    (task,) = cache_job.execution_group.tasks
    parsed = cache_planner._build_parser().parse_args(
        list(task.command[3:])
    )  # noqa: SLF001
    assert task.command[1:3] == ("-m", "fisheye.cluster.flat_roi_cache")
    assert parsed.manifest_path == manifest and parsed.crop_run == "crop_001"
    assert parsed.expected_contract_json_file == (
        run_root / "cache_contracts" / "target_0.json"
    )
    assert parsed.sha256 is True and parsed.decode_backend == "auto"
    assert task.expected_outputs[:2] == (str(manifest), str(payload))
    assert cache_job.resources == LsfResources(
        queue="gpu_l4", ncores=8, mem_gb=64, gpus=1, walltime="2:00"
    )
    assert cache_job.command[-6:] == (
        "--plan",
        str(run_root / "lsf_plan.json"),
        "--job-key",
        "cache_bundle:000",
        "--cwd",
        str((tmp_path / "repo").resolve()),
    )

    # Everything else is the plan it would have been with the cache present.
    for key in ("predict:target_1", "refine:target_0", "refine:target_1"):
        assert jobs[key].to_json() == reference_jobs[key].to_json(), key
    assert jobs["registry_finalize"].to_json() == (
        reference_jobs["registry_finalize"].to_json()
    )
    built, expected = jobs["predict:target_0"], reference_jobs["predict:target_0"]
    assert built.command == expected.command
    assert built.resources == expected.resources
    changed = {
        key
        for key in set(built.metadata) | set(expected.metadata)
        if built.metadata.get(key) != expected.metadata.get(key)
    }
    assert changed == {"cache"}
    assert built.metadata["cache"]["availability"] == "planned"
    assert built.metadata["cache"]["producer_job_key"] == "cache_bundle:000"

    by_id = {target.target.target_id: target for target in plan.targets}
    assert by_id["target_0"].cache.availability == "planned"
    assert by_id["target_0"].cache.shape == (ROWS, HEIGHT, WIDTH)
    assert by_id["target_0"].cache.total_bytes == ROWS * HEIGHT * WIDTH
    assert by_id["target_1"].cache.availability == "existing"
    assert (
        by_id["target_1"].cache
        == {target.target.target_id: target for target in reference.targets}[
            "target_1"
        ].cache
    )
    record = plan.to_json()["roi_cache_build"]
    assert record["policy"] == "build_missing"
    assert record["built_target_ids"] == ["target_0"]
    assert record["existing_target_ids"] == ["target_1"]
    assert record["build_job_keys"] == ["cache_bundle:000"]
    assert record["cleanup"] is None and record["cleanup_requested"] is False
    assert "roi_cache_build" not in reference.to_json()
    assert plan.to_json()["schema"] == reference.to_json()["schema"]


@pytest.mark.parametrize("producer", PRODUCERS)
def test_bundle_holds_what_the_cache_job_reads(
    tmp_path: Path, monkeypatch, producer: str, capsys
) -> None:
    _reference, plan = _plans(
        tmp_path, monkeypatch, producer, missing=("target_0", "target_1")
    )
    planner.materialize_plan_bundle(plan)
    run_root = plan.run_root

    # The task group finds its job in the run root's lsf_plan.json.
    lsf_plan = json.loads((run_root / "lsf_plan.json").read_text(encoding="utf-8"))
    assert lsf_plan["family"] == "keypoints.whole_recording"
    assert [job["job_key"] for job in lsf_plan["jobs"]][:2] == [
        "cache_bundle:000",
        "cache_bundle:001",
    ]
    for name in ("target_0", "target_1"):
        assert json.loads(
            (run_root / "cache_contracts" / f"{name}.json").read_text(encoding="utf-8")
        ) == {
            "crop_signature": f"signature-{name}",
            "crop_revision": "revision-001",
            "shape": [ROWS, HEIGHT, WIDTH],
            "total_bytes": ROWS * HEIGHT * WIDTH,
        }
    assert (run_root / "cache").is_dir()
    assert not (run_root / "cleanup").exists()
    # Writing the same plan again is allowed; nothing was built by planning.
    planner.materialize_plan_bundle(plan)
    assert not _cache_paths(tmp_path, "target_0")[0].exists()

    planner._print_plan(plan)  # noqa: SLF001
    text = capsys.readouterr().out
    assert "  roi_cache_policy: build_missing (2 to build, 0 existing)" in text
    assert "  roi_cache_cleanup: none" in text
    assert "  cache_bundle:000 -> predict:target_0" in text
    assert "  cache_bundle:001 -> predict:target_1" in text


@pytest.mark.parametrize("producer", PRODUCERS)
def test_existing_cache_gets_no_build_and_no_cleanup(
    tmp_path: Path, monkeypatch, producer: str
) -> None:
    reference, plan = _plans(
        tmp_path, monkeypatch, producer, missing=(), **_cleanup_options(tmp_path)
    )

    # With every cache present the option changes no job at all.
    assert [job.to_json() for job in plan.lsf_workflow.jobs] == [
        job.to_json() for job in reference.lsf_workflow.jobs
    ]
    assert "roi_cache_cleanup" not in _jobs(plan)
    assert not any(key.startswith("cache") for key in _jobs(plan))
    record = plan.to_json()["roi_cache_build"]
    assert record["built_target_ids"] == []
    assert record["existing_target_ids"] == ["target_0", "target_1"]
    assert record["cleanup"] is None and record["cleanup_requested"] is True
    for name in ("target_0", "target_1"):
        assert _cache_paths(tmp_path, name)[0].is_file()


def test_nvdec_eligible_build_uses_the_shared_gpu_resource(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=2)
    _install_crop_dag(monkeypatch, nvdec=("target_0", "target_1"))
    for name in ("target_0", "target_1"):
        _remove_cache(tmp_path, name)
    arguments = {
        **_arguments(tmp_path, "ultralytics"),
        "roi_cache_policy": "build_missing",
    }

    plan = planner.build_plan(**arguments)

    # Two external-video builds share one L4, as in the combined planner.
    job = _jobs(plan)["cache_bundle:000"]
    assert "cache_bundle:001" not in _jobs(plan)
    assert len(job.execution_group.tasks) == 2
    assert job.resources == LsfResources(
        queue="gpu_l4",
        ncores=8,
        mem_gb=64,
        gpus=0,
        walltime="2:00",
        extra_lsf_args=("-gpu", "num=1:mode=shared:j_exclusive=no"),
    )
    bsub = build_bsub_command(job)
    assert bsub[bsub.index("-gpu") + 1] == "num=1:mode=shared:j_exclusive=no"
    for key in ("predict:target_0", "predict:target_1"):
        assert _jobs(plan)[key].dependency == LsfDependency(("cache_bundle:000",))

    with pytest.raises(ValueError, match="require one cache GPU; received 2"):
        planner.build_plan(
            **{**arguments, "roi_cache_build_options": RoiCacheBuildOptions(gpus=2)}
        )


def test_cache_build_planning_refuses_what_it_cannot_own(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)
    _install_crop_dag(monkeypatch)
    arguments = _arguments(tmp_path, "ultralytics")
    binding = planner.build_plan(**arguments).targets[0].cache

    with pytest.raises(ValueError, match="roi_cache_policy must be one of"):
        planner.build_plan(**{**arguments, "roi_cache_policy": "build"})
    with pytest.raises(ValueError, match="no cache is built"):
        planner.build_plan(
            **{**arguments, "roi_cache_build_options": RoiCacheBuildOptions()}
        )
    with pytest.raises(ValueError, match="cannot be combined with caller-supplied"):
        planner.build_plan(
            **{
                **arguments,
                "roi_cache_policy": "build_missing",
                "cache_bindings": {"target_0": binding},
            }
        )

    # A payload without its manifest is an interrupted publish, not a missing cache.
    manifest, payload = _cache_paths(tmp_path, "target_0")
    _remove_cache(tmp_path, "target_0")
    payload.write_bytes(b"\x00")
    with pytest.raises(FileExistsError, match="exists without its manifest"):
        planner.build_plan(**{**arguments, "roi_cache_policy": "build_missing"})
    payload.unlink()

    document = json.loads((tmp_path / "targets.json").read_text(encoding="utf-8"))
    del document["targets"][0]["crop_run"]
    _write_json(tmp_path / "targets.json", document)
    with pytest.raises(ValueError, match="requires an explicit crop_run"):
        planner.build_plan(**{**arguments, "roi_cache_policy": "build_missing"})


def test_two_targets_cannot_name_the_same_missing_cache(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=2)
    _install_crop_dag(monkeypatch)
    for name in ("target_0", "target_1"):
        _remove_cache(tmp_path, name)
    document = json.loads((tmp_path / "targets.json").read_text(encoding="utf-8"))
    document["targets"][1]["roi_cache_manifest"] = document["targets"][0][
        "roi_cache_manifest"
    ]
    _write_json(tmp_path / "targets.json", document)

    with pytest.raises(ValueError, match="name the same missing cache"):
        planner.build_plan(
            **{
                **_arguments(tmp_path, "ultralytics"),
                "roi_cache_policy": "build_missing",
            }
        )


# --- TailCycleNet and a cache still to be built ------------------------------


def test_tailcyclenet_plan_refuses_an_odd_planned_cache(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)
    monkeypatch.setattr(planner, "validate_registered_recording_dir", lambda **_k: None)
    _install_crop_dag(monkeypatch, roi_size=(349, 350))
    _remove_cache(tmp_path, "target_0")
    monkeypatch.setattr(
        planner,
        "build_tailcyclenet_prediction_job",
        lambda **_k: pytest.fail("A job was built for a cache staging cannot take."),
    )

    with pytest.raises(ValueError, match="requires even crop dimensions, not 350x349"):
        planner.build_plan(
            **{
                **_arguments(tmp_path, "tailcyclenet"),
                "roi_cache_policy": "build_missing",
            }
        )


def test_tailcyclenet_refuses_a_callers_planned_cache_it_cannot_vouch_for(
    tmp_path: Path, monkeypatch
) -> None:
    """A caller's cache job that is not the shared publisher guarantees nothing."""

    _build_plan(tmp_path, monkeypatch, target_count=1)
    monkeypatch.setattr(planner, "validate_registered_recording_dir", lambda **_k: None)
    _remove_cache(tmp_path, "target_0")
    binding = _planned_binding(tmp_path, producer_job_key="cache:target_0")
    upstream = LsfJob(
        job_key="cache:target_0",
        job_name="cache_target_0",
        command=("true",),
        resources=LsfResources(queue="gpu_l4", ncores=4, mem_gb=64, gpus=1),
        stdout_path=tmp_path / "cache.out",
        stderr_path=tmp_path / "cache.err",
    )
    arguments = {
        "cache_bindings": {"target_0": binding},
        "upstream_jobs": (upstream,),
    }

    # The Ultralytics producer never needed the pixel type and still plans.
    planner.build_plan(**{**_arguments(tmp_path, "ultralytics"), **arguments})
    with pytest.raises(ValueError, match="cannot rely on the pixel type"):
        planner.build_plan(**{**_arguments(tmp_path, "tailcyclenet"), **arguments})


# --- planning the cleanup ----------------------------------------------------


@pytest.mark.parametrize("producer", PRODUCERS)
def test_cleanup_waits_on_validation_and_lists_only_the_built_cache(
    tmp_path: Path, monkeypatch, producer: str, capsys
) -> None:
    reference, plan = _plans(
        tmp_path, monkeypatch, producer, **_cleanup_options(tmp_path)
    )
    jobs = _jobs(plan)
    run_root = (tmp_path / "run").resolve()
    allowed_root = (tmp_path / "caches").resolve()
    cleanup = jobs["roi_cache_cleanup"]

    assert [job.job_key for job in plan.lsf_workflow.jobs] == [
        "cache_bundle:000",
        *[job.job_key for job in reference.lsf_workflow.jobs],
        "roi_cache_cleanup",
    ]
    assert plan.lsf_workflow.topological_jobs()[-1].job_key == "roi_cache_cleanup"
    assert cleanup.dependency == LsfDependency(("registry_finalize",))
    assert plan.registry_finalizer_job_key == "registry_finalize"
    assert cleanup.resources == LsfResources(
        queue="short", ncores=1, mem_gb=4, walltime="1:00"
    )
    separator = cleanup.command.index("--")
    wrapper, worker = cleanup.command[:separator], cleanup.command[separator + 1 :]
    assert "PALETTE_DISABLE_REGISTRY_WRITES=1" in wrapper
    assert worker[1:3] == ("-m", "fisheye.cluster.keypoints.roi_cache_cleanup")
    parsed = cleanup_mod.build_parser().parse_args(list(worker[3:]))
    assert parsed.plan == run_root / "plan.json"
    assert parsed.allowed_root == allowed_root and parsed.apply is True
    assert dict(cleanup.metadata) == {
        "destructive_cleanup": True,
        "gated_on_job_key": "registry_finalize",
        "allowed_root": str(allowed_root),
        "cache_count": 1,
        "target_ids": ["target_0"],
        "keypoint_plan": str(run_root / "plan.json"),
        "registry_access": "none",
        "palette_repo": str((tmp_path / "repo").resolve()),
        "palette_commit": "a" * 40,
    }
    assert plan.to_json()["roi_cache_build"]["cleanup"] == {
        "job_key": "roi_cache_cleanup",
        "gated_on_job_key": "registry_finalize",
        "allowed_root": str(allowed_root),
        "target_ids": ["target_0"],
        "validation_report_template": str(
            run_root / "registry" / "registry_finalizer.__PALETTE_LSF_JOBID__.json"
        ),
    }
    # The cache that already existed is named nowhere in the cleanup job.
    assert "target_1" not in json.dumps(cleanup.to_json())
    # Nothing before the cleanup job changed because it was added.
    for key in ("refine:target_0", "refine:target_1", "registry_finalize"):
        assert jobs[key].to_json() == _jobs(reference)[key].to_json(), key

    planner._print_plan(plan)  # noqa: SLF001
    text = capsys.readouterr().out
    assert (
        "  roi_cache_cleanup: roi_cache_cleanup deletes 1 built cache(s) under "
        f"{allowed_root}"
    ) in text
    assert "  registry_finalize -> roi_cache_cleanup" in text


def test_cleanup_is_refused_unless_this_plan_builds_caches(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)

    with pytest.raises(ValueError, match="deletes only caches this plan builds"):
        planner.build_plan(
            **{**_arguments(tmp_path, "ultralytics"), **_cleanup_options(tmp_path)}
        )


def test_cleanup_is_refused_outside_the_allowed_root(
    tmp_path: Path, monkeypatch
) -> None:
    with pytest.raises(ValueError, match="Refusing cache cleanup outside allowed root"):
        _plans(
            tmp_path / "a",
            monkeypatch,
            "ultralytics",
            cleanup_roi_caches=True,
            roi_cache_cleanup_allowed_root=tmp_path / "a" / "another_root",
        )
    # The planner's default root is the shared one; these caches are not under it.
    with pytest.raises(ValueError, match="Refusing cache cleanup outside allowed root"):
        _plans(tmp_path / "b", monkeypatch, "ultralytics", cleanup_roi_caches=True)
    assert roi_cache_mod.DEFAULT_ROI_CACHE_CLEANUP_ROOT == Path(
        "/nrs/johnson/palette_staging/flat_roi_cache"
    )


def test_cleanup_job_needs_the_validation_job_and_plan_built_caches(
    tmp_path: Path,
) -> None:
    binding = _planned_binding(tmp_path)
    publisher = _publisher_job(tmp_path, binding)
    resources = LsfResources(queue="short", ncores=1, mem_gb=4)
    validation = LsfJob(
        job_key="registry_finalize",
        job_name="kp_registry",
        command=("true",),
        resources=resources,
        stdout_path=tmp_path / "v.out",
        stderr_path=tmp_path / "v.err",
    )

    def build(*, built, jobs):
        return roi_cache_mod.build_roi_cache_cleanup_job(
            workflow_id=RUN_LABEL,
            repo=tmp_path / "repo",
            palette_commit="a" * 40,
            run_root=tmp_path / "run",
            built=built,
            jobs=jobs,
            gate_job_key="registry_finalize",
            allowed_root=tmp_path / "caches",
            resources=resources,
        )

    job = build(built={"target_0": binding}, jobs=(publisher, validation))
    assert job.dependency == LsfDependency(("registry_finalize",))

    # Without the validation job nothing stands between a failed run and deletion.
    with pytest.raises(ValueError, match="waits on the candidate validation"):
        build(built={"target_0": binding}, jobs=(publisher,))
    with pytest.raises(ValueError, match="at least one cache this plan builds"):
        build(built={}, jobs=(publisher, validation))
    # A cache whose build job is not in the plan is not the plan's to delete.
    with pytest.raises(ValueError, match="not built by a job of this plan"):
        build(built={"target_0": binding}, jobs=(validation,))
    existing = FlatRoiCacheBinding(
        manifest_path=binding.manifest_path,
        manifest_sha256="1" * 64,
        payload_path=binding.payload_path,
        crop_run="crop_001",
        cache_key="cache-target_0",
        crop_signature="signature-target_0",
        crop_revision="revision-001",
        shape=(ROWS, HEIGHT, WIDTH),
        total_bytes=ROWS * HEIGHT * WIDTH,
        payload_sha256=None,
    )
    with pytest.raises(ValueError, match="not built by a job of this plan"):
        build(built={"target_0": existing}, jobs=(publisher, validation))


# --- running the cleanup -----------------------------------------------------


def _validation_report(plan, **changes) -> dict:
    count = len(plan.targets)
    report = {
        "schema": validator.REPORT_SCHEMA,
        "status": "ok",
        "errors": [],
        "plan_path": str(plan.run_root / "plan.json"),
        "target_count": count,
        "validated_count": count,
    }
    report.update(changes)
    return report


def _ready_for_cleanup(tmp_path: Path, monkeypatch, producer: str = "ultralytics"):
    """A materialized plan whose built cache is published and whose validation passed."""

    _reference, plan = _plans(
        tmp_path, monkeypatch, producer, **_cleanup_options(tmp_path)
    )
    planner.materialize_plan_bundle(plan)
    _publish_cache(tmp_path, "target_0")
    _write_json(
        plan.run_root / "registry" / "registry_finalizer.4242.json",
        _validation_report(plan),
    )
    return plan


def _cache_files(tmp_path: Path) -> list[str]:
    return sorted(path.name for path in (tmp_path / "caches").iterdir())


@pytest.mark.parametrize("producer", PRODUCERS)
def test_cleanup_deletes_the_built_cache_and_leaves_the_existing_one(
    tmp_path: Path, monkeypatch, producer: str
) -> None:
    plan = _ready_for_cleanup(tmp_path, monkeypatch, producer)
    plan_path = plan.run_root / "plan.json"
    allowed_root = tmp_path / "caches"
    manifest, payload = _cache_paths(tmp_path, "target_0")
    before = _cache_files(tmp_path)

    planned = cleanup_mod.cleanup_plan_built_roi_caches(
        plan_path, allowed_root=allowed_root
    )
    assert planned["status"] == "planned" and planned["deleted_paths"] == []
    assert _cache_files(tmp_path) == before

    report = cleanup_mod.cleanup_plan_built_roi_caches(
        plan_path, allowed_root=allowed_root, apply=True
    )

    assert report["schema"] == "palette.whole_recording_keypoint_roi_cache_cleanup.v1"
    assert report["status"] == "deleted" and report["cache_count"] == 1
    assert report["deleted_paths"] == [str(payload), str(manifest)]
    assert report["kept_existing_target_ids"] == ["target_1"]
    assert report["registry_access"] == "none"
    assert report["validation_report"] == str(
        plan.run_root / "registry" / "registry_finalizer.4242.json"
    )
    assert report["payload_bytes"] == ROWS * HEIGHT * WIDTH
    assert _cache_files(tmp_path) == ["target_1.bin", "target_1.flat_roi_cache.json"]


def test_cleanup_command_is_what_the_plan_renders(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    plan = _ready_for_cleanup(tmp_path, monkeypatch)
    command = _jobs(plan)["roi_cache_cleanup"].command
    worker = list(command[command.index("--") + 4 :])
    output = plan.run_root / "cleanup" / "roi_cache_cleanup.manual.json"
    worker[worker.index("--output-json") + 1] = str(output)

    assert cleanup_mod.main(worker) == 0

    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "deleted"
    assert _cache_files(tmp_path) == ["target_1.bin", "target_1.flat_roi_cache.json"]
    capsys.readouterr()


@pytest.mark.parametrize(
    ("report_changes", "written"),
    [
        (None, False),
        ({"status": "error"}, True),
        ({"errors": [{"target_id": "target_0"}]}, True),
        ({"validated_count": 1}, True),
        ({"target_count": 1, "validated_count": 1}, True),
        ({"plan_path": "/another/run/plan.json"}, True),
        ({"schema": "palette.whole_recording_keypoint_candidate_validator.v2"}, True),
    ],
)
def test_cleanup_refuses_without_a_passing_validation_report(
    tmp_path: Path, monkeypatch, report_changes, written: bool
) -> None:
    plan = _ready_for_cleanup(tmp_path, monkeypatch)
    report_path = plan.run_root / "registry" / "registry_finalizer.4242.json"
    report_path.unlink()
    if written:
        _write_json(report_path, _validation_report(plan, **report_changes))
    before = _cache_files(tmp_path)

    with pytest.raises(RuntimeError, match="no candidate-validation report says"):
        cleanup_mod.cleanup_plan_built_roi_caches(
            plan.run_root / "plan.json", allowed_root=tmp_path / "caches", apply=True
        )
    assert _cache_files(tmp_path) == before


def _edit_plan(plan, edit) -> Path:
    plan_path = plan.run_root / "plan.json"
    document = json.loads(plan_path.read_text(encoding="utf-8"))
    edit(document)
    _write_json(plan_path, document)
    return plan_path


def _list_existing_cache(document: dict) -> None:
    document["roi_cache_build"]["cleanup"]["target_ids"].append("target_1")


def _claim_existing_cache_was_built(document: dict) -> None:
    document["roi_cache_build"]["cleanup"]["target_ids"].append("target_1")
    document["roi_cache_build"]["built_target_ids"].append("target_1")


def _claim_and_unlist_as_existing(document: dict) -> None:
    _claim_existing_cache_was_built(document)
    document["roi_cache_build"]["existing_target_ids"] = []


def _mark_built_cache_existing(document: dict) -> None:
    document["targets"][0]["cache"]["availability"] = "existing"


def _built_by_a_job_outside_the_plan(document: dict) -> None:
    document["targets"][0]["cache"]["producer_job_key"] = "cache_bundle:777"


def _drop_cleanup(document: dict) -> None:
    document["roi_cache_build"]["cleanup"] = None


def _drop_build_record(document: dict) -> None:
    del document["roi_cache_build"]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_list_existing_cache, "does not list exactly the caches it built"),
        (_claim_existing_cache_was_built, "does not mark it as built"),
        (_claim_and_unlist_as_existing, "does not mark it as built"),
        (_mark_built_cache_existing, "does not mark it as built"),
        (_built_by_a_job_outside_the_plan, "does not mark it as built"),
        (_drop_cleanup, "did not schedule a flat ROI cache cleanup"),
        (_drop_build_record, "roi_cache_build must be a JSON object"),
    ],
)
def test_cleanup_never_deletes_a_cache_the_plan_did_not_build(
    tmp_path: Path, monkeypatch, edit, match: str
) -> None:
    """Even an edited plan cannot make the job delete a pre-existing cache."""

    plan = _ready_for_cleanup(tmp_path, monkeypatch)
    plan_path = _edit_plan(plan, edit)
    before = _cache_files(tmp_path)

    with pytest.raises(ValueError, match=match):
        cleanup_mod.cleanup_plan_built_roi_caches(
            plan_path, allowed_root=tmp_path / "caches", apply=True
        )
    assert _cache_files(tmp_path) == before
    assert "target_1.flat_roi_cache.json" in before


def test_cleanup_refuses_another_root_or_a_cache_that_is_not_the_planned_one(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _ready_for_cleanup(tmp_path, monkeypatch)
    plan_path = plan.run_root / "plan.json"
    before = _cache_files(tmp_path)

    # Run with a wider root than the plan recorded.
    with pytest.raises(ValueError, match="differs from the plan's"):
        cleanup_mod.cleanup_plan_built_roi_caches(
            plan_path, allowed_root=tmp_path, apply=True
        )
    # A cache at the planned path that binds another crop is not the planned cache.
    _publish_cache(tmp_path, "target_0", crop_signature="signature-of-something-else")
    with pytest.raises(ValueError, match="crop_signature does not match"):
        cleanup_mod.cleanup_plan_built_roi_caches(
            plan_path, allowed_root=tmp_path / "caches", apply=True
        )
    assert _cache_files(tmp_path) == before

    # A plan whose cache path points outside the allowed root is refused.
    _publish_cache(tmp_path, "target_0")
    outside = tmp_path / "outside" / "target_0.flat_roi_cache.json"

    def move_outside(document: dict) -> None:
        document["targets"][0]["cache"]["manifest_path"] = str(outside)

    with pytest.raises(ValueError, match="outside allowed root"):
        cleanup_mod.cleanup_plan_built_roi_caches(
            _edit_plan(plan, move_outside), allowed_root=tmp_path / "caches", apply=True
        )
    assert _cache_files(tmp_path) == before


# --- the command line --------------------------------------------------------


def test_cli_builds_missing_caches_and_schedules_their_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=2)
    _install_crop_dag(monkeypatch)
    _remove_cache(tmp_path, "target_0")
    argv = [
        *_cli_arguments(tmp_path),
        "--model-set-id",
        "pose_set",
        "--model-run-id",
        "pose_run",
        "--model-input-contract",
        str(tmp_path / "pose_model_input_contract.json"),
        "--roi-cache-policy",
        "build_missing",
        "--cache-ncores",
        "4",
        "--cache-mem-gb",
        "48",
        "--cache-walltime",
        "3:00",
        "--cache-batch-size",
        "512",
        "--cleanup-roi-caches-after-success",
        "--roi-cache-cleanup-allowed-root",
        str(tmp_path / "caches"),
    ]

    payload = json.loads(_run_cli([*argv, "--dry-run", "--json"]))
    text = _run_cli([*argv, "--dry-run"])

    run_root = (tmp_path / "run_cli").resolve()
    jobs = {job["job_key"]: job for job in payload["lsf_workflow"]["jobs"]}
    assert list(jobs) == [
        "cache_bundle:000",
        "predict:target_0",
        "refine:target_0",
        "predict:target_1",
        "refine:target_1",
        "registry_finalize",
        "roi_cache_cleanup",
    ]
    assert jobs["cache_bundle:000"]["resources"] == {
        "queue": "gpu_l4",
        "ncores": 4,
        "mem_gb": 48,
        "gpus": 1,
        "walltime": "3:00",
        "span_hosts": None,
        "extra_lsf_args": [],
    }
    task = jobs["cache_bundle:000"]["execution_group"]["tasks"][0]["command"]
    assert task[task.index("--batch-size") + 1] == "512"
    assert payload["roi_cache_build"]["built_target_ids"] == ["target_0"]
    assert payload["roi_cache_build"]["existing_target_ids"] == ["target_1"]
    assert payload["roi_cache_build"]["cleanup"]["target_ids"] == ["target_0"]
    assert (run_root / "cache_contracts" / "target_0.json").is_file()
    assert not (run_root / "cache_contracts" / "target_1.json").exists()
    assert (run_root / "cleanup").is_dir()
    assert not (run_root / "lsf_submission.json").exists()
    assert "bsub -J ci_goodcopbadcop_20260710_cache_bundle_000 -n 4 -W 3:00" in text
    assert "  roi_cache_policy: build_missing (1 to build, 1 existing)" in text


def test_cli_refuses_cleanup_without_the_build_policy(
    tmp_path: Path, monkeypatch
) -> None:
    _build_plan(tmp_path, monkeypatch, target_count=1)

    with pytest.raises(ValueError, match="deletes only caches this plan builds"):
        planner.main(
            [
                *_cli_arguments(tmp_path),
                "--model-set-id",
                "pose_set",
                "--model-run-id",
                "pose_run",
                "--model-input-contract",
                str(tmp_path / "pose_model_input_contract.json"),
                "--cleanup-roi-caches-after-success",
                "--dry-run",
            ]
        )
    assert not (tmp_path / "run_cli").exists()


def test_cache_options_are_the_combined_planners() -> None:
    """Same names, defaults and types; only the policy's second value differs."""

    def actions(parser) -> dict:
        return {
            option: action
            for action in parser._actions  # noqa: SLF001
            for option in action.option_strings
        }

    ours = actions(planner.build_parser())
    theirs = actions(analysis_planner._build_parser())  # noqa: SLF001
    shared = [
        "--cache-batch-size",
        "--cache-decode-backend",
        "--cache-roi-live-acceleration",
        "--cache-roi-live-gpu-chunk-frames",
        "--cache-queue",
        "--cache-ncores",
        "--cache-mem-gb",
        "--cache-gpus",
        "--cache-walltime",
        "--cache-bundle-size",
        "--cache-bundle-max-payload-gib",
        "--cache-gpu-resource",
        "--cleanup-roi-caches-after-success",
        "--roi-cache-cleanup-allowed-root",
    ]
    for option in shared:
        assert (ours[option].default, ours[option].type, ours[option].nargs) == (
            theirs[option].default,
            theirs[option].type,
            theirs[option].nargs,
        ), option
    assert ours["--roi-cache-policy"].default == theirs["--roi-cache-policy"].default
    assert ours["--roi-cache-policy"].default == "existing"
    assert tuple(theirs["--roi-cache-policy"].choices) == ("existing", "build")
    assert tuple(ours["--roi-cache-policy"].choices) == ("existing", "build_missing")
