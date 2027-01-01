"""Flat ROI cache build and cleanup fragments of the keypoints-only plan.

``fisheye.cluster.keypoints.whole_recording`` normally requires every target's
flat ROI cache to exist.  With the ``build_missing`` cache policy it instead
plans a cache build for each target whose cache is missing, as the plan's first
job(s), and may plan one last job that deletes those caches again.

The cache jobs are the shared ones: bindings from ``plan_flat_roi_cache_binding``,
packing from ``plan_flat_roi_cache_bundles`` and jobs from
``build_flat_roi_cache_bundle_job`` in :mod:`fisheye.cluster.flat_roi_cache`,
with the resources the combined keypoints-and-masks planner gives them.  This
module holds only what the keypoints-only plan adds: which targets need a
build, and a cleanup that is limited to the caches this plan built.

Two rules differ from the combined planner on purpose:

- ``build_missing`` builds only what is missing.  A cache that already exists
  is used as it is, exactly as under the ``existing`` policy.
- Cleanup never lists a cache that already existed.  It waits on the plan's
  candidate validation, and the cleanup job checks that validation's report
  again before it deletes anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from fisheye.cluster.flat_roi_cache import (
    DEFAULT_NVDEC_BUNDLE_MAX_PAYLOAD_BYTES,
    DEFAULT_NVDEC_BUNDLE_SIZE,
    FlatRoiCacheBundlePlan,
    PlannedFlatRoiCacheTarget,
    build_flat_roi_cache_bundle_job,
    cache_contract_snapshot_path,
    plan_flat_roi_cache_binding,
    plan_flat_roi_cache_bundles,
)
from fisheye.cluster.keypoints.common import FlatRoiCacheBinding, safe_component
from fisheye.cluster.lsf import (
    LsfDependency,
    LsfJob,
    LsfResources,
    write_json_snapshot,
)
from fisheye.cluster.lsf.runtime import RUNTIME_JOB_ID_TOKEN, build_runtime_command
from fisheye.cluster.whole_recording_analysis_cache_cleanup import (
    DEFAULT_ALLOWED_ROOT,
    resolve_under_allowed_root,
)
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
from fisheye.shared.run_provenance import json_ready

ROI_CACHE_POLICY_EXISTING = "existing"
ROI_CACHE_POLICY_BUILD_MISSING = "build_missing"
ROI_CACHE_POLICIES = (ROI_CACHE_POLICY_EXISTING, ROI_CACHE_POLICY_BUILD_MISSING)
ROI_CACHE_BUILD_RECORD_KEY = "roi_cache_build"
ROI_CACHE_CLEANUP_JOB_KEY = "roi_cache_cleanup"
ROI_CACHE_CLEANUP_MODULE = "fisheye.cluster.keypoints.roi_cache_cleanup"
DEFAULT_ROI_CACHE_CLEANUP_ROOT = DEFAULT_ALLOWED_ROOT
DEFAULT_ROI_CACHE_CLEANUP_RESOURCES = LsfResources(
    queue="short", ncores=1, mem_gb=4, walltime="1:00"
)


class RoiCacheTarget(Protocol):
    """What a planned target must name for its cache to be planned."""

    target_id: str
    analysis_zarr: Path
    roi_cache_manifest: Path
    crop_run: str | None


@dataclass(frozen=True)
class RoiCacheBuildOptions:
    """Cache build settings; the defaults are the combined planner's."""

    batch_size: int = 1024
    decode_backend: str = "auto"
    roi_live_acceleration: str = "cpu"
    roi_live_gpu_chunk_frames: int = 32
    queue: str = "gpu_l4"
    ncores: int = 8
    mem_gb: int = 64
    gpus: int = 1
    walltime: str | None = "2:00"
    bundle_size: int = DEFAULT_NVDEC_BUNDLE_SIZE
    bundle_max_payload_gib: float = DEFAULT_NVDEC_BUNDLE_MAX_PAYLOAD_BYTES / 1024**3
    gpu_resource: str = "num=1:mode=shared:j_exclusive=no"


@dataclass(frozen=True)
class RoiCacheBuildPlan:
    """The cache builds one keypoints-only plan adds, and what it leaves alone."""

    bundles: tuple[FlatRoiCacheBundlePlan, ...]
    jobs: tuple[LsfJob, ...]
    built: Mapping[str, FlatRoiCacheBinding]
    existing_target_ids: tuple[str, ...]


def planned_cache_contract(cache: FlatRoiCacheBinding) -> dict[str, Any]:
    """The contract the cache publisher and the cleanup check a built cache against.

    These are the four fields the combined planner records for a planned cache.
    """

    return {
        "crop_signature": json_ready(cache.crop_signature),
        "crop_revision": json_ready(cache.crop_revision),
        "shape": list(cache.shape),
        "total_bytes": cache.total_bytes,
    }


def plan_missing_roi_cache_builds(
    targets: Sequence[RoiCacheTarget],
    *,
    workflow_id: str,
    repo: Path,
    run_root: Path,
    min_roi_size: int,
    options: RoiCacheBuildOptions,
) -> RoiCacheBuildPlan:
    """Plan one cache build for each target whose cache manifest is missing."""

    provisional: list[PlannedFlatRoiCacheTarget] = []
    existing_target_ids: list[str] = []
    planned_manifests: dict[Path, str] = {}
    for target in targets:
        manifest_path = Path(target.roi_cache_manifest)
        if manifest_path.is_file():
            existing_target_ids.append(str(target.target_id))
            continue
        if manifest_path in planned_manifests:
            raise ValueError(
                f"Targets {planned_manifests[manifest_path]!r} and "
                f"{target.target_id!r} name the same missing cache: {manifest_path}"
            )
        planned_manifests[manifest_path] = str(target.target_id)
        if manifest_path.with_suffix(".bin").exists():
            raise FileExistsError(
                f"Flat ROI cache payload for {target.target_id!r} exists without "
                f"its manifest ({manifest_path}); an interrupted publish must be "
                "removed, or a new cache path chosen, before a build is planned."
            )
        if target.crop_run is None:
            raise ValueError(
                "Building a missing cache requires an explicit crop_run for the "
                f"target; missing for {target.target_id!r}."
            )
        provisional.append(
            PlannedFlatRoiCacheTarget(
                target_id=str(target.target_id),
                analysis_zarr=Path(target.analysis_zarr),
                cache=plan_flat_roi_cache_binding(
                    analysis_zarr=Path(target.analysis_zarr),
                    crop_run=str(target.crop_run),
                    manifest_path=manifest_path,
                    producer_job_key=f"cache:{target.target_id}",
                    min_roi_size=int(min_roi_size),
                ),
            )
        )
    bundles = plan_flat_roi_cache_bundles(
        provisional,
        max_workers=int(options.bundle_size),
        max_payload_bytes=int(float(options.bundle_max_payload_gib) * 1024**3),
    )
    jobs: list[LsfJob] = []
    for bundle in bundles:
        if bundle.nvdec_bundle_eligible:
            if int(options.gpus) != 1:
                raise ValueError(
                    "Source-video NVDEC cache bundles require one cache GPU; "
                    f"received {options.gpus}."
                )
            resources = LsfResources(
                queue=options.queue,
                ncores=int(options.ncores),
                mem_gb=int(options.mem_gb),
                gpus=0,
                walltime=options.walltime,
                extra_lsf_args=("-gpu", str(options.gpu_resource)),
            )
        else:
            resources = LsfResources(
                queue=options.queue,
                ncores=int(options.ncores),
                mem_gb=int(options.mem_gb),
                gpus=int(options.gpus),
                walltime=options.walltime,
            )
        jobs.append(
            build_flat_roi_cache_bundle_job(
                workflow_id=workflow_id,
                bundle=bundle,
                repo=repo,
                run_root=run_root,
                resources=resources,
                batch_size=int(options.batch_size),
                decode_backend=options.decode_backend,
                roi_live_acceleration=options.roi_live_acceleration,
                roi_live_gpu_chunk_frames=int(options.roi_live_gpu_chunk_frames),
            )
        )
    return RoiCacheBuildPlan(
        bundles=bundles,
        jobs=tuple(jobs),
        built={
            target.target_id: target.cache
            for bundle in bundles
            for target in bundle.targets
        },
        existing_target_ids=tuple(existing_target_ids),
    )


def build_roi_cache_cleanup_job(
    *,
    workflow_id: str,
    repo: Path,
    palette_commit: str,
    run_root: Path,
    built: Mapping[str, FlatRoiCacheBinding],
    jobs: Sequence[LsfJob],
    gate_job_key: str,
    allowed_root: Path,
    resources: LsfResources,
) -> LsfJob:
    """Plan the job that deletes the caches this plan built.

    ``built`` must hold only caches whose build jobs are in ``jobs``.  The job
    waits on ``gate_job_key`` succeeding; without that job nothing would stand
    between a failed run and the deletion of its cache, so the plan is refused.
    """

    job_keys = {job.job_key for job in jobs}
    if gate_job_key not in job_keys:
        raise ValueError(
            "ROI-cache cleanup waits on the candidate validation, which this "
            f"plan does not contain: {gate_job_key!r}."
        )
    if not built:
        raise ValueError("ROI-cache cleanup needs at least one cache this plan builds.")
    resolved_root = allowed_root.expanduser().resolve()
    for target_id, cache in built.items():
        if cache.availability != "planned" or cache.producer_job_key not in job_keys:
            raise ValueError(
                f"Refusing to schedule cleanup of the cache of {target_id!r}: it "
                "is not built by a job of this plan."
            )
        resolve_under_allowed_root(
            cache.manifest_path,
            allowed_root=resolved_root,
            field=f"cache manifest of {target_id}",
        )
        resolve_under_allowed_root(
            cache.payload_path,
            allowed_root=resolved_root,
            field=f"cache payload of {target_id}",
        )
    job_name = safe_component(
        f"kp_cache_cleanup_{workflow_id}",
        default="keypoint_cache_cleanup",
        max_length=120,
    )
    output = run_root / "cleanup" / f"roi_cache_cleanup.{RUNTIME_JOB_ID_TOKEN}.json"
    worker = (
        str(repo / "scripts" / "py"),
        "-m",
        ROI_CACHE_CLEANUP_MODULE,
        str(run_root / "plan.json"),
        "--allowed-root",
        str(resolved_root),
        "--apply",
        "--output-json",
        str(output),
    )
    command = build_runtime_command(
        worker,
        status_path_template=(
            run_root / "status" / f"roi_cache_cleanup.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=workflow_id,
        family="keypoints.whole_recording",
        job_key=ROI_CACHE_CLEANUP_JOB_KEY,
        stage="roi_cache_cleanup",
        cwd=repo,
        environment_overrides={
            REGISTRY_WRITES_DISABLED_ENV: "1",
            "PALETTE_REPO": str(repo),
            "PALETTE_COMMIT": palette_commit,
        },
        expected_output_templates=(str(output),),
        python_launcher=(str(repo / "scripts" / "py"),),
    )
    return LsfJob(
        job_key=ROI_CACHE_CLEANUP_JOB_KEY,
        job_name=job_name,
        command=command,
        resources=resources,
        stdout_path=run_root / "logs" / f"{job_name}.%J.out",
        stderr_path=run_root / "logs" / f"{job_name}.%J.err",
        dependency=LsfDependency((gate_job_key,)),
        metadata={
            "destructive_cleanup": True,
            "gated_on_job_key": gate_job_key,
            "allowed_root": str(resolved_root),
            "cache_count": len(built),
            "target_ids": list(built),
            "keypoint_plan": str(run_root / "plan.json"),
            "registry_access": "none",
            "palette_repo": str(repo),
            "palette_commit": palette_commit,
        },
    )


def roi_cache_build_record(
    build: RoiCacheBuildPlan,
    *,
    cleanup_requested: bool,
    cleanup_job: LsfJob | None,
    validation_report_template: Path,
) -> dict[str, Any]:
    """The plan's statement of what it builds and what its cleanup may delete."""

    cleanup = None
    if cleanup_job is not None:
        metadata = dict(cleanup_job.metadata or {})
        cleanup = {
            "job_key": cleanup_job.job_key,
            "gated_on_job_key": metadata["gated_on_job_key"],
            "allowed_root": metadata["allowed_root"],
            "target_ids": list(metadata["target_ids"]),
            "validation_report_template": str(validation_report_template),
        }
    return {
        "policy": ROI_CACHE_POLICY_BUILD_MISSING,
        "built_target_ids": list(build.built),
        "existing_target_ids": list(build.existing_target_ids),
        "build_job_keys": [job.job_key for job in build.jobs],
        "bundles": [bundle.to_json() for bundle in build.bundles],
        "cleanup_requested": bool(cleanup_requested),
        "cleanup": cleanup,
    }


def write_roi_cache_contracts(
    run_root: Path, built: Mapping[str, FlatRoiCacheBinding]
) -> None:
    """Write the contract each cache build job is told to check its output against."""

    for target_id, cache in built.items():
        path = cache_contract_snapshot_path(run_root=run_root, target_id=target_id)
        write_json_snapshot(path, planned_cache_contract(cache))


__all__ = [
    "DEFAULT_ROI_CACHE_CLEANUP_RESOURCES",
    "DEFAULT_ROI_CACHE_CLEANUP_ROOT",
    "ROI_CACHE_BUILD_RECORD_KEY",
    "ROI_CACHE_CLEANUP_JOB_KEY",
    "ROI_CACHE_CLEANUP_MODULE",
    "ROI_CACHE_POLICIES",
    "ROI_CACHE_POLICY_BUILD_MISSING",
    "ROI_CACHE_POLICY_EXISTING",
    "RoiCacheBuildOptions",
    "RoiCacheBuildPlan",
    "RoiCacheTarget",
    "build_roi_cache_cleanup_job",
    "plan_missing_roi_cache_builds",
    "planned_cache_contract",
    "roi_cache_build_record",
    "write_roi_cache_contracts",
]
