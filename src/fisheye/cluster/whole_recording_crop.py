"""Plan the whole-recording crop stage on LSF: hybrid crop, then crop geometry.

For every recording in the manifest this plans two jobs, ``hybrid_crop`` and
then ``crop_geometry``, and one final job that writes the targets file the
keypoint-and-mask planner (``fisheye.cluster.whole_recording_analysis``) takes
as ``--manifest``. That planner reads the crop-geometry run from the store when
it plans, so the crop stage has to finish first; this is why it is a separate
planner and not more jobs inside that one.

``write-targets`` as the first argument runs the final job's worker instead of
the planner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from fisheye.cluster.clipped_lsf import chain_commands
from fisheye.cluster.keypoints import whole_recording as keypoints
from fisheye.cluster.keypoints.common import safe_component
from fisheye.cluster.lsf import (
    CommandRunner,
    LsfDependency,
    LsfJob,
    LsfResources,
    LsfWorkflow,
    build_bsub_command,
    build_ssh_bsub_runner,
    shell_join,
    submit_lsf_workflow,
    write_json_snapshot,
)
from fisheye.cluster.lsf.runtime import (
    RUNTIME_JOB_ID_TOKEN,
    RUNTIME_USER_TOKEN,
    build_runtime_command,
)
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV

TARGET_MANIFEST_SCHEMA = "palette.whole_recording_crop_targets.v1"
PLAN_SCHEMA = "palette.whole_recording_crop_bsub_plan.v1"
WORKFLOW_FAMILY = "analysis.whole_recording_crop"
WRITE_TARGETS_COMMAND = "write-targets"
KEYPOINT_MASK_TARGETS_JOB_KEY = "keypoint_mask_targets"
KEYPOINT_MASK_TARGETS_NAME = "keypoint_mask_targets.json"
SUPPLEMENTAL_MANIFEST_NAME = "hybrid_supplement.manifest.json"
CROP_GEOMETRY_PURPOSE = "zebrafish_keypoints_and_subject_masks"

# The two crop jobs ran with these requests on 2026-12-19 (hybrid crop 49 s and
# crop geometry 32 s on a 181k-frame recording; peak memory 0.6 GB and 0.35 GB).
# 15 GB per slot is what the queues gave those jobs by default. The hybrid
# limit is 1:00, not the 0:30 used that day, to leave room for 544k frames.
DEFAULT_HYBRID_CROP_RESOURCES = LsfResources(
    queue="gpu_l4", ncores=2, mem_gb=15, gpus=1, walltime="1:00"
)
DEFAULT_CROP_GEOMETRY_RESOURCES = LsfResources(
    queue="short", ncores=2, mem_gb=15, walltime="0:30"
)
DEFAULT_TARGETS_RESOURCES = LsfResources(
    queue="short", ncores=1, mem_gb=4, walltime="0:30"
)

_TOP_LEVEL_FIELDS = ("schema", "expected_target_count", "targets")
_TARGET_FIELDS = (
    "target_id",
    "recording_id",
    "recording_dir",
    "analysis_zarr",
    "refined_detect_run",
    "camera_id",
    "roi_cache_manifest",
)
_TARGET_PATH_FIELDS = ("recording_dir", "analysis_zarr", "roi_cache_manifest")
_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True)
class CropTarget:
    """One recording named by the crop-stage manifest."""

    target_id: str
    recording_id: str
    recording_dir: Path
    analysis_zarr: Path
    refined_detect_run: str
    camera_id: str
    # Kept as written: it is passed through to the keypoint-and-mask targets.
    roi_cache_manifest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "recording_id": self.recording_id,
            "recording_dir": str(self.recording_dir),
            "analysis_zarr": str(self.analysis_zarr),
            "refined_detect_run": self.refined_detect_run,
            "camera_id": self.camera_id,
            "roi_cache_manifest": self.roi_cache_manifest,
        }


@dataclass(frozen=True)
class PlannedCropTarget:
    target: CropTarget
    hybrid_crop_run: str
    geometry_crop_run: str
    supplemental_manifest: Path
    hybrid_result: Path
    geometry_result: Path
    hybrid_job_key: str
    geometry_job_key: str

    def to_json(self) -> dict[str, Any]:
        return {
            **self.target.to_json(),
            "hybrid_crop_run": self.hybrid_crop_run,
            "geometry_crop_run": self.geometry_crop_run,
            "supplemental_manifest": str(self.supplemental_manifest),
            "results": {
                "hybrid_crop": str(self.hybrid_result),
                "crop_geometry": str(self.geometry_result),
            },
            "jobs": {
                "hybrid_crop": self.hybrid_job_key,
                "crop_geometry": self.geometry_job_key,
            },
        }


@dataclass(frozen=True)
class WholeRecordingCropPlan:
    run_label: str
    repo: Path
    palette_commit: str
    run_root: Path
    manifest_path: Path
    manifest_sha256: str
    hybrid_crop_run: str
    geometry_crop_run: str
    targets: tuple[PlannedCropTarget, ...]
    keypoint_mask_targets_path: Path
    lsf_workflow: LsfWorkflow

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": PLAN_SCHEMA,
            "run_label": self.run_label,
            "repo": str(self.repo),
            "palette_commit": self.palette_commit,
            "run_root": str(self.run_root),
            "manifest_path": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "hybrid_crop_run": self.hybrid_crop_run,
            "geometry_crop_run": self.geometry_crop_run,
            "target_count": len(self.targets),
            "targets": [target.to_json() for target in self.targets],
            "keypoint_mask_targets": str(self.keypoint_mask_targets_path),
            "keypoint_mask_targets_job_key": KEYPOINT_MASK_TARGETS_JOB_KEY,
            "lsf_workflow": self.lsf_workflow.to_json(),
        }


def _require_name(value: object, *, what: str) -> str:
    if not isinstance(value, str) or not _NAME_PATTERN.fullmatch(value):
        raise ValueError(
            f"{what} must be letters, digits, '_', '.' or '-', starting with a "
            f"letter or digit; got {value!r}."
        )
    return value


def _duplicates(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    repeated: list[str] = []
    for value in values:
        if value in seen and value not in repeated:
            repeated.append(value)
        seen.add(value)
    return repeated


def load_crop_target_manifest(path: Path) -> tuple[CropTarget, ...]:
    """Read and strictly validate a ``palette.whole_recording_crop_targets.v1`` file."""

    manifest_path = path.expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Crop target manifest must be a JSON object: {manifest_path}")
    if payload.get("schema") != TARGET_MANIFEST_SCHEMA:
        raise ValueError(
            f"Unsupported crop target manifest schema {payload.get('schema')!r}; "
            f"expected {TARGET_MANIFEST_SCHEMA!r}."
        )
    missing = [name for name in _TOP_LEVEL_FIELDS if name not in payload]
    if missing:
        raise ValueError(
            "Crop target manifest is missing field(s): " + ", ".join(missing)
        )
    unknown = sorted(set(payload) - set(_TOP_LEVEL_FIELDS))
    if unknown:
        raise ValueError(
            "Crop target manifest has unknown field(s): " + ", ".join(unknown)
        )
    expected_count = payload["expected_target_count"]
    if type(expected_count) is not int or expected_count <= 0:
        raise ValueError(
            "Crop target manifest expected_target_count must be a positive "
            f"integer; got {expected_count!r}."
        )
    raw_targets = payload["targets"]
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("Crop target manifest requires a non-empty 'targets' array.")

    targets: list[CropTarget] = []
    for index, raw in enumerate(raw_targets, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Crop target {index} must be a JSON object.")
        label = f"Crop target {index} ({raw.get('target_id')!r})"
        missing = [name for name in _TARGET_FIELDS if name not in raw]
        if missing:
            raise ValueError(f"{label} is missing field(s): " + ", ".join(missing))
        unknown = sorted(set(raw) - set(_TARGET_FIELDS))
        if unknown:
            raise ValueError(f"{label} has unknown field(s): " + ", ".join(unknown))
        for name in _TARGET_FIELDS:
            value = raw[name]
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(
                    f"{label} field {name!r} must be a non-empty string without "
                    f"surrounding whitespace; got {value!r}."
                )
        for name in _TARGET_PATH_FIELDS:
            if not Path(raw[name]).is_absolute():
                raise ValueError(
                    f"{label} field {name!r} must be an absolute path; "
                    f"got {raw[name]!r}."
                )
        targets.append(
            CropTarget(
                target_id=_require_name(raw["target_id"], what=f"{label} target_id"),
                recording_id=raw["recording_id"],
                recording_dir=Path(raw["recording_dir"]),
                analysis_zarr=Path(raw["analysis_zarr"]),
                refined_detect_run=_require_name(
                    raw["refined_detect_run"], what=f"{label} refined_detect_run"
                ),
                camera_id=raw["camera_id"],
                roi_cache_manifest=raw["roi_cache_manifest"],
            )
        )

    if expected_count != len(targets):
        raise ValueError(
            f"Crop target manifest expected_target_count is {expected_count}, but "
            f"it contains {len(targets)} targets."
        )
    # The keypoint-and-mask manifest loader requires the first three to be
    # unique; two targets sharing an ROI cache manifest would also share one
    # supplemental cache.
    for name, values in (
        ("target_id", [target.target_id for target in targets]),
        ("recording_id", [target.recording_id for target in targets]),
        ("analysis_zarr", [str(target.analysis_zarr) for target in targets]),
        ("roi_cache_manifest", [target.roi_cache_manifest for target in targets]),
    ):
        repeated = _duplicates(values)
        if repeated:
            raise ValueError(
                f"Crop target manifest {name} values must be unique; repeated: "
                + ", ".join(repeated)
            )
    return tuple(targets)


def _require_target_store(target: CropTarget) -> None:
    if not target.recording_dir.is_dir():
        raise FileNotFoundError(
            f"Recording directory not found for {target.target_id!r}: "
            f"{target.recording_dir}"
        )
    if not target.analysis_zarr.is_dir():
        raise FileNotFoundError(
            f"Analysis Zarr not found for {target.target_id!r}: {target.analysis_zarr}"
        )
    try:
        target.analysis_zarr.relative_to(target.recording_dir)
    except ValueError as exc:
        raise ValueError(
            f"Analysis Zarr for {target.target_id!r} is outside its recording "
            f"directory: {target.analysis_zarr}"
        ) from exc
    refined = (
        target.analysis_zarr
        / "refined_detect_runs"
        / target.refined_detect_run
        / "zarr.json"
    )
    if not refined.is_file():
        raise FileNotFoundError(
            f"Refined detect run not found for {target.target_id!r}: {refined}"
        )


def _refuse_existing_outputs(
    target: CropTarget,
    *,
    hybrid_crop_run: str,
    geometry_crop_run: str,
    supplemental_manifest: Path,
) -> None:
    crop_runs = target.analysis_zarr / "crop_runs"
    collisions = [
        path
        for path in (
            crop_runs / hybrid_crop_run,
            crop_runs / geometry_crop_run,
            # The hybrid crop builder refuses to replace either cache file.
            supplemental_manifest,
            supplemental_manifest.with_suffix(".bin"),
        )
        if path.exists()
    ]
    if collisions:
        raise FileExistsError(
            f"Planned crop output already exists for {target.target_id!r}: "
            + ", ".join(str(path) for path in collisions)
        )


def _stage_scratch() -> str:
    # The runtime removes only children of /scratch/<user>/<jobid>, never that
    # folder itself, so the stage owns one child of it.
    return (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "palette_whole_recording_crop"
    )


def _job_environment(repo: Path, *, ncores: int) -> dict[str, str]:
    """Environment passed with the runtime's ``--env``."""

    return {
        "PYTHONPATH": str(repo / "src"),
        # These stages do not use the registry; keep it out of reach.
        REGISTRY_WRITES_DISABLED_ENV: "1",
        **{name: str(int(ncores)) for name in _THREAD_ENV_NAMES},
    }


def _scratch_registry_environment(scratch: str) -> tuple[str, ...]:
    """Point the registry and labeling store at job scratch.

    These two values contain the job id and user. The runtime fills those in
    for command arguments but not for ``--env`` values, so they are set by an
    ``env`` prefix on the worker command.
    """

    return (
        "env",
        f"PALETTE_REGISTRY_PATH={scratch}/unused_registry.sqlite",
        f"PALETTE_LABELING_STORE_PATH={scratch}/unused_labeling.sqlite",
    )


def _build_stage_job(
    *,
    workflow_id: str,
    repo: Path,
    run_root: Path,
    target_id: str,
    job_key: str,
    stage: str,
    job_name_prefix: str,
    worker: Sequence[str],
    scratch_directories: Sequence[str],
    expected_outputs: Sequence[Path],
    resources: LsfResources,
    upstream_job_key: str | None,
    metadata: Mapping[str, Any],
) -> LsfJob:
    safe_target = safe_component(target_id, default="target", max_length=56)
    job_name = safe_component(
        f"{job_name_prefix}_{workflow_id}_{safe_target}",
        default=stage,
        max_length=120,
    )
    scratch = _stage_scratch()
    command = build_runtime_command(
        chain_commands(
            (
                ("mkdir", "-p", *scratch_directories),
                (*_scratch_registry_environment(scratch), *worker),
            )
        ),
        status_path_template=(
            run_root / "status" / f"{safe_target}.{stage}.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=workflow_id,
        family=WORKFLOW_FAMILY,
        job_key=job_key,
        stage=stage,
        cwd=repo,
        environment_overrides=_job_environment(repo, ncores=resources.ncores),
        cleanup_path_templates=(scratch,),
        expected_output_templates=tuple(str(path) for path in expected_outputs),
        python_launcher=(
            "env",
            f"PYTHONPATH={repo / 'src'}",
            str(repo / "scripts" / "py"),
        ),
    )
    return LsfJob(
        job_key=job_key,
        job_name=job_name,
        command=command,
        resources=resources,
        stdout_path=run_root / "logs" / f"{job_name}.%J.out",
        stderr_path=run_root / "logs" / f"{job_name}.%J.err",
        dependency=(
            LsfDependency((upstream_job_key,)) if upstream_job_key is not None else None
        ),
        metadata={"target_id": target_id, "stage": stage, **metadata},
    )


def _build_hybrid_crop_job(
    *,
    workflow_id: str,
    repo: Path,
    run_root: Path,
    planned: PlannedCropTarget,
    resources: LsfResources,
) -> LsfJob:
    target = planned.target
    worker = (
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.utils.build_hybrid_acquisition_offline_crop_run",
        str(target.analysis_zarr),
        "--refined-detect-run",
        target.refined_detect_run,
        "--run-name",
        planned.hybrid_crop_run,
        "--recording-dir",
        str(target.recording_dir),
        "--supplemental-manifest-path",
        str(planned.supplemental_manifest),
        "--apply",
        "--output-json",
        str(planned.hybrid_result),
    )
    return _build_stage_job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        target_id=target.target_id,
        job_key=planned.hybrid_job_key,
        stage="hybrid_crop",
        job_name_prefix="hc",
        worker=worker,
        scratch_directories=(_stage_scratch(),),
        expected_outputs=(
            target.analysis_zarr / "crop_runs" / planned.hybrid_crop_run / "zarr.json",
            planned.hybrid_result,
        ),
        resources=resources,
        upstream_job_key=None,
        metadata={
            "analysis_zarr": str(target.analysis_zarr),
            "crop_run": planned.hybrid_crop_run,
            "refined_detect_run": target.refined_detect_run,
            "supplemental_manifest": str(planned.supplemental_manifest),
            "result": str(planned.hybrid_result),
        },
    )


def _build_crop_geometry_job(
    *,
    workflow_id: str,
    repo: Path,
    run_root: Path,
    planned: PlannedCropTarget,
    resources: LsfResources,
) -> LsfJob:
    target = planned.target
    publisher_scratch = f"{_stage_scratch()}/crop_geometry_candidate"
    worker = (
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.utils.publish_crop_geometry_candidate",
        "--analysis-zarr",
        str(target.analysis_zarr),
        "--run-id",
        planned.geometry_crop_run,
        "--purpose",
        CROP_GEOMETRY_PURPOSE,
        "--camera-id",
        target.camera_id,
        "--source-refined-run",
        target.refined_detect_run,
        "--registered-gate-requirement",
        "from_source",
        "--geometry-origin-provider-run",
        planned.hybrid_crop_run,
        "--roi-size-from-geometry-origin-provider",
        "--scratch-root",
        publisher_scratch,
        "--result-json",
        str(planned.geometry_result),
    )
    return _build_stage_job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        target_id=target.target_id,
        job_key=planned.geometry_job_key,
        stage="crop_geometry",
        job_name_prefix="cg",
        worker=worker,
        # The publisher requires its scratch root to exist.
        scratch_directories=(publisher_scratch,),
        expected_outputs=(
            target.analysis_zarr
            / "crop_runs"
            / planned.geometry_crop_run
            / "zarr.json",
            planned.geometry_result,
        ),
        resources=resources,
        upstream_job_key=planned.hybrid_job_key,
        metadata={
            "analysis_zarr": str(target.analysis_zarr),
            "crop_run": planned.geometry_crop_run,
            "geometry_origin_provider_run": planned.hybrid_crop_run,
            "refined_detect_run": target.refined_detect_run,
            "camera_id": target.camera_id,
            "result": str(planned.geometry_result),
        },
    )


def _build_targets_job(
    *,
    workflow_id: str,
    repo: Path,
    run_root: Path,
    output_path: Path,
    resources: LsfResources,
    geometry_job_keys: Sequence[str],
) -> LsfJob:
    job_name = safe_component(
        f"crop_targets_{workflow_id}",
        default=KEYPOINT_MASK_TARGETS_JOB_KEY,
        max_length=120,
    )
    worker = (
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.cluster.whole_recording_crop",
        WRITE_TARGETS_COMMAND,
        "--plan",
        str(run_root / "plan.json"),
        "--output-json",
        str(output_path),
    )
    command = build_runtime_command(
        worker,
        status_path_template=(
            run_root
            / "status"
            / f"{KEYPOINT_MASK_TARGETS_JOB_KEY}.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=workflow_id,
        family=WORKFLOW_FAMILY,
        job_key=KEYPOINT_MASK_TARGETS_JOB_KEY,
        stage=KEYPOINT_MASK_TARGETS_JOB_KEY,
        cwd=repo,
        environment_overrides={
            "PYTHONPATH": str(repo / "src"),
            REGISTRY_WRITES_DISABLED_ENV: "1",
        },
        expected_output_templates=(str(output_path),),
        python_launcher=(
            "env",
            f"PYTHONPATH={repo / 'src'}",
            str(repo / "scripts" / "py"),
        ),
    )
    return LsfJob(
        job_key=KEYPOINT_MASK_TARGETS_JOB_KEY,
        job_name=job_name,
        command=command,
        resources=resources,
        stdout_path=run_root / "logs" / f"{job_name}.%J.out",
        stderr_path=run_root / "logs" / f"{job_name}.%J.err",
        dependency=LsfDependency(tuple(geometry_job_keys)),
        metadata={
            "stage": KEYPOINT_MASK_TARGETS_JOB_KEY,
            "target_count": len(geometry_job_keys),
            "crop_plan": str(run_root / "plan.json"),
            "output": str(output_path),
            "output_schema": keypoints.TARGET_MANIFEST_SCHEMA,
        },
    )


def build_plan(
    *,
    manifest_path: Path,
    run_label: str,
    repo: Path,
    palette_commit: str,
    run_root: Path,
    hybrid_crop_run: str,
    geometry_crop_run: str,
    supplemental_cache_root: Path | None = None,
    hybrid_crop_resources: LsfResources = DEFAULT_HYBRID_CROP_RESOURCES,
    crop_geometry_resources: LsfResources = DEFAULT_CROP_GEOMETRY_RESOURCES,
    targets_resources: LsfResources = DEFAULT_TARGETS_RESOURCES,
) -> WholeRecordingCropPlan:
    resolved_manifest = manifest_path.expanduser().resolve()
    resolved_repo = repo.expanduser().resolve()
    resolved_run_root = run_root.expanduser().resolve()
    workflow_id = safe_component(run_label, default="whole_recording_crop")
    commit = str(palette_commit).strip().lower()
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("palette_commit must be one full 40-character Git commit.")
    if not resolved_repo.is_dir() or not (resolved_repo / "scripts" / "py").is_file():
        raise FileNotFoundError(
            f"Palette repository or scripts/py not found: {resolved_repo}"
        )
    if keypoints._repo_head_commit(resolved_repo) != commit:
        raise ValueError("palette_commit does not match the exact HEAD at palette_repo.")
    hybrid_run = _require_name(hybrid_crop_run, what="hybrid_crop_run")
    geometry_run = _require_name(geometry_crop_run, what="geometry_crop_run")
    if hybrid_run == geometry_run:
        raise ValueError(
            "hybrid_crop_run and geometry_crop_run must be two different run names."
        )
    cache_root = (
        supplemental_cache_root.expanduser()
        if supplemental_cache_root is not None
        else None
    )
    if cache_root is not None and not cache_root.is_absolute():
        raise ValueError(
            f"supplemental_cache_root must be an absolute path; got {cache_root}."
        )

    manifest_sha256 = hashlib.sha256(resolved_manifest.read_bytes()).hexdigest()
    targets = load_crop_target_manifest(resolved_manifest)
    planned_targets: list[PlannedCropTarget] = []
    jobs: list[LsfJob] = []
    for target in targets:
        _require_target_store(target)
        safe_target = safe_component(target.target_id, default="target", max_length=56)
        supplemental_manifest = (
            # Default: beside the ROI cache manifest, as in the walkthrough.
            Path(target.roi_cache_manifest).parent
            if cache_root is None
            else cache_root / target.recording_dir.name
        ) / SUPPLEMENTAL_MANIFEST_NAME
        _refuse_existing_outputs(
            target,
            hybrid_crop_run=hybrid_run,
            geometry_crop_run=geometry_run,
            supplemental_manifest=supplemental_manifest,
        )
        planned = PlannedCropTarget(
            target=target,
            hybrid_crop_run=hybrid_run,
            geometry_crop_run=geometry_run,
            supplemental_manifest=supplemental_manifest,
            hybrid_result=(
                resolved_run_root / "results" / f"{safe_target}.hybrid_crop.json"
            ),
            geometry_result=(
                resolved_run_root / "results" / f"{safe_target}.crop_geometry.json"
            ),
            hybrid_job_key=f"hybrid_crop:{target.target_id}",
            geometry_job_key=f"crop_geometry:{target.target_id}",
        )
        hybrid_job = _build_hybrid_crop_job(
            workflow_id=workflow_id,
            repo=resolved_repo,
            run_root=resolved_run_root,
            planned=planned,
            resources=hybrid_crop_resources,
        )
        geometry_job = _build_crop_geometry_job(
            workflow_id=workflow_id,
            repo=resolved_repo,
            run_root=resolved_run_root,
            planned=planned,
            resources=crop_geometry_resources,
        )
        jobs.extend((hybrid_job, geometry_job))
        planned_targets.append(planned)

    for name, values in (
        (
            "supplemental cache manifest",
            [str(planned.supplemental_manifest) for planned in planned_targets],
        ),
        (
            "result file",
            [str(planned.hybrid_result) for planned in planned_targets],
        ),
    ):
        repeated = _duplicates(values)
        if repeated:
            raise ValueError(
                f"Two targets would share one {name}: " + ", ".join(repeated)
            )

    targets_path = resolved_run_root / KEYPOINT_MASK_TARGETS_NAME
    jobs.append(
        _build_targets_job(
            workflow_id=workflow_id,
            repo=resolved_repo,
            run_root=resolved_run_root,
            output_path=targets_path,
            resources=targets_resources,
            geometry_job_keys=[planned.geometry_job_key for planned in planned_targets],
        )
    )
    workflow = LsfWorkflow(
        workflow_id=workflow_id,
        family=WORKFLOW_FAMILY,
        jobs=tuple(jobs),
        metadata={
            "plan_schema": PLAN_SCHEMA,
            "manifest_path": str(resolved_manifest),
            "manifest_sha256": manifest_sha256,
            "palette_repo": str(resolved_repo),
            "palette_commit": commit,
            "target_count": len(planned_targets),
            "hybrid_crop_run": hybrid_run,
            "geometry_crop_run": geometry_run,
            "registry_update": False,
            "selector_activation": False,
        },
    )
    return WholeRecordingCropPlan(
        run_label=workflow_id,
        repo=resolved_repo,
        palette_commit=commit,
        run_root=resolved_run_root,
        manifest_path=resolved_manifest,
        manifest_sha256=manifest_sha256,
        hybrid_crop_run=hybrid_run,
        geometry_crop_run=geometry_run,
        targets=tuple(planned_targets),
        keypoint_mask_targets_path=targets_path,
        lsf_workflow=workflow,
    )


def materialize_plan_bundle(plan: WholeRecordingCropPlan) -> dict[str, Any]:
    plan.run_root.mkdir(parents=True, exist_ok=True)
    for name in ("logs", "status", "results"):
        (plan.run_root / name).mkdir(parents=True, exist_ok=True)
    payload = plan.to_json()
    plan_path = plan.run_root / "plan.json"
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(f"Run root contains a different plan: {plan_path}")
    write_json_snapshot(plan_path, payload)
    write_json_snapshot(plan.run_root / "lsf_plan.json", plan.lsf_workflow.to_json())
    return payload


def apply_plan(
    plan: WholeRecordingCropPlan,
    *,
    runner: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    submission_path = plan.run_root / "lsf_submission.json"
    if submission_path.exists():
        raise FileExistsError(f"Submission evidence already exists: {submission_path}")
    materialize_plan_bundle(plan)
    return submit_lsf_workflow(
        plan.lsf_workflow,
        cwd=plan.repo,
        plan_path=plan.run_root / "lsf_plan.json",
        submission_path=submission_path,
        runner=runner,
    )


def _read_result(path: Path, *, what: str) -> Mapping[str, Any]:
    if not path.is_file():
        raise ValueError(f"{what} result is missing: {path}")
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what} result is not valid JSON: {path}") from exc
    if not isinstance(result, Mapping):
        raise ValueError(f"{what} result is not a JSON object: {path}")
    return result


def _same_store(reported: object, planned: str) -> bool:
    if not isinstance(reported, str) or not reported:
        return False
    return Path(reported).expanduser().resolve() == Path(planned).resolve()


def _keypoint_mask_target(planned: Mapping[str, Any]) -> dict[str, Any]:
    """Check one target's two results and return its keypoint-and-mask entry."""

    hybrid_run = str(planned["hybrid_crop_run"])
    geometry_run = str(planned["geometry_crop_run"])
    analysis_zarr = str(planned["analysis_zarr"])

    hybrid = _read_result(Path(planned["results"]["hybrid_crop"]), what="Hybrid crop")
    if hybrid.get("status") != "ok" or hybrid.get("applied") is not True:
        raise ValueError(
            "Hybrid crop result is not an applied run with status 'ok': "
            f"status={hybrid.get('status')!r}, applied={hybrid.get('applied')!r}."
        )
    if hybrid.get("target_crop_run") != hybrid_run:
        raise ValueError(
            f"Hybrid crop result names run {hybrid.get('target_crop_run')!r}; "
            f"planned {hybrid_run!r}."
        )
    if not _same_store(hybrid.get("zarr_path"), analysis_zarr):
        raise ValueError(
            f"Hybrid crop result names store {hybrid.get('zarr_path')!r}; "
            f"planned {analysis_zarr!r}."
        )
    if hybrid.get("refined_detect_run") != planned["refined_detect_run"]:
        raise ValueError(
            "Hybrid crop result names refined detect run "
            f"{hybrid.get('refined_detect_run')!r}; planned "
            f"{planned['refined_detect_run']!r}."
        )
    provider_sha256 = hybrid.get("provider_record_sha256")
    if not isinstance(provider_sha256, str) or not _SHA256_PATTERN.fullmatch(
        provider_sha256
    ):
        raise ValueError(
            "Hybrid crop result has no SHA-256 provider_record_sha256: "
            f"{provider_sha256!r}."
        )

    geometry = _read_result(
        Path(planned["results"]["crop_geometry"]), what="Crop geometry"
    )
    if geometry.get("status") != "complete":
        raise ValueError(
            f"Crop geometry result status is {geometry.get('status')!r}, "
            "not 'complete'."
        )
    if geometry.get("run_id") != geometry_run:
        raise ValueError(
            f"Crop geometry result names run {geometry.get('run_id')!r}; "
            f"planned {geometry_run!r}."
        )
    if not _same_store(geometry.get("analysis_zarr"), analysis_zarr):
        raise ValueError(
            f"Crop geometry result names store {geometry.get('analysis_zarr')!r}; "
            f"planned {analysis_zarr!r}."
        )
    binding = geometry.get("geometry_origin_binding")
    binding = binding if isinstance(binding, Mapping) else {}
    if (
        binding.get("run_id") != hybrid_run
        or binding.get("provider_record_sha256") != provider_sha256
    ):
        raise ValueError(
            "Crop geometry result is not bound to the planned hybrid crop: "
            f"origin run {binding.get('run_id')!r} with provider record "
            f"{binding.get('provider_record_sha256')!r}; expected {hybrid_run!r} "
            f"with {provider_sha256!r}."
        )

    return {
        "target_id": planned["target_id"],
        "recording_id": planned["recording_id"],
        "recording_dir": planned["recording_dir"],
        "analysis_zarr": analysis_zarr,
        "roi_cache_manifest": planned["roi_cache_manifest"],
        "crop_run": hybrid_run,
        "roi_provider_record_sha256": provider_sha256,
        "geometry_crop_run": geometry_run,
    }


def write_keypoint_mask_targets(
    plan_path: Path,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Write the keypoint-and-mask targets file from a finished crop plan.

    Refuses, naming every affected target, when a hybrid-crop or crop-geometry
    result is missing, did not succeed, or names a different run or store than
    the plan.
    """

    plan = json.loads(plan_path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(plan, Mapping) or plan.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"Not a {PLAN_SCHEMA} plan: {plan_path}")
    planned_targets = plan.get("targets")
    if not isinstance(planned_targets, list) or not planned_targets:
        raise ValueError(f"Crop plan has no targets: {plan_path}")
    if plan.get("target_count") != len(planned_targets):
        raise ValueError(
            f"Crop plan target_count is {plan.get('target_count')!r}, but it lists "
            f"{len(planned_targets)} targets: {plan_path}"
        )
    output = (
        output_path.expanduser()
        if output_path is not None
        else Path(str(plan["keypoint_mask_targets"]))
    )

    entries: list[dict[str, Any]] = []
    refusals: list[str] = []
    for planned in planned_targets:
        try:
            entries.append(_keypoint_mask_target(planned))
        except ValueError as exc:
            refusals.append(f"{planned.get('target_id')}: {exc}")
    if refusals:
        raise ValueError(
            f"Refusing to write {output}; {len(refusals)} of "
            f"{len(planned_targets)} targets are not ready:\n  "
            + "\n  ".join(refusals)
        )
    payload = {
        "schema": keypoints.TARGET_MANIFEST_SCHEMA,
        "expected_target_count": len(entries),
        "targets": entries,
    }
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(
                f"A different keypoint-and-mask targets file already exists: {output}"
            )
    written = write_json_snapshot(output, payload)
    # The file is only useful if the keypoint-and-mask planner's own loader
    # accepts it; do not leave one behind that it would refuse.
    try:
        keypoints.load_target_manifest(output)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return written


def _build_write_targets_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"fisheye.cluster.whole_recording_crop {WRITE_TARGETS_COMMAND}",
        description=(
            "Write the keypoint-and-mask targets file from a finished "
            "whole-recording crop plan."
        ),
    )
    parser.add_argument(
        "--plan", required=True, type=Path, help="The crop plan's plan.json."
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help=f"Default: <run-root>/{KEYPOINT_MASK_TARGETS_NAME} as named by the plan.",
    )
    return parser


def _write_targets_main(argv: Sequence[str]) -> int:
    args = _build_write_targets_parser().parse_args(argv)
    payload = write_keypoint_mask_targets(args.plan, output_path=args.output_json)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help=f"Targets file with schema {TARGET_MANIFEST_SCHEMA}.",
    )
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument(
        "--palette-repo",
        "--repo",
        dest="repo",
        type=Path,
        default=keypoints.DEFAULT_GROUPS_REPO,
        help="Absolute commit-pinned Palette deployment (legacy alias: --repo).",
    )
    parser.add_argument(
        "--palette-commit",
        required=True,
        help="Full commit checked out at --palette-repo.",
    )
    parser.add_argument(
        "--hybrid-crop-run",
        required=True,
        help="Name of the hybrid crop run to create in every target's crop_runs.",
    )
    parser.add_argument(
        "--geometry-crop-run",
        required=True,
        help="Name of the crop-geometry run to create in every target's crop_runs.",
    )
    parser.add_argument(
        "--supplemental-cache-root",
        type=Path,
        help=(
            f"Write each target's {SUPPLEMENTAL_MANIFEST_NAME} under "
            "<root>/<recording folder name>/. Default: the folder of the "
            "target's roi_cache_manifest."
        ),
    )
    parser.add_argument("--hybrid-queue", default=DEFAULT_HYBRID_CROP_RESOURCES.queue)
    parser.add_argument(
        "--hybrid-ncores",
        type=int,
        default=DEFAULT_HYBRID_CROP_RESOURCES.ncores,
        help="Slots for the hybrid crop job; its thread caps follow this value.",
    )
    parser.add_argument(
        "--hybrid-mem-gb",
        type=int,
        default=DEFAULT_HYBRID_CROP_RESOURCES.mem_gb,
        help="Per-slot memory (GB) for the hybrid crop job.",
    )
    parser.add_argument(
        "--hybrid-gpus", type=int, default=DEFAULT_HYBRID_CROP_RESOURCES.gpus
    )
    parser.add_argument(
        "--hybrid-walltime",
        default=DEFAULT_HYBRID_CROP_RESOURCES.walltime,
        help="Run limit (H:MM) for the hybrid crop job.",
    )
    parser.add_argument(
        "--geometry-queue", default=DEFAULT_CROP_GEOMETRY_RESOURCES.queue
    )
    parser.add_argument(
        "--geometry-ncores",
        type=int,
        default=DEFAULT_CROP_GEOMETRY_RESOURCES.ncores,
        help="Slots for the crop-geometry job; its thread caps follow this value.",
    )
    parser.add_argument(
        "--geometry-mem-gb",
        type=int,
        default=DEFAULT_CROP_GEOMETRY_RESOURCES.mem_gb,
        help="Per-slot memory (GB) for the crop-geometry job.",
    )
    parser.add_argument(
        "--geometry-walltime",
        default=DEFAULT_CROP_GEOMETRY_RESOURCES.walltime,
        help="Run limit (H:MM) for the crop-geometry job.",
    )
    parser.add_argument(
        "--submit-host",
        default=os.environ.get("PALETTE_LSF_SUBMIT_HOST"),
        help=(
            "SSH host that runs each bsub command in --apply mode (for example "
            "login1-citrus-poller), so the planner can run on a workstation "
            "without LSF. Unset: bsub runs on this machine."
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == WRITE_TARGETS_COMMAND:
        return _write_targets_main(arguments[1:])
    args = _build_parser().parse_args(arguments)
    plan = build_plan(
        manifest_path=args.manifest,
        run_label=args.run_label,
        repo=args.repo,
        palette_commit=args.palette_commit,
        run_root=args.run_root,
        hybrid_crop_run=args.hybrid_crop_run,
        geometry_crop_run=args.geometry_crop_run,
        supplemental_cache_root=args.supplemental_cache_root,
        hybrid_crop_resources=LsfResources(
            queue=args.hybrid_queue,
            ncores=int(args.hybrid_ncores),
            mem_gb=int(args.hybrid_mem_gb),
            gpus=int(args.hybrid_gpus),
            walltime=args.hybrid_walltime,
        ),
        crop_geometry_resources=LsfResources(
            queue=args.geometry_queue,
            ncores=int(args.geometry_ncores),
            mem_gb=int(args.geometry_mem_gb),
            walltime=args.geometry_walltime,
        ),
    )
    if args.apply:
        submit_host = str(args.submit_host or "").strip()
        result = apply_plan(
            plan,
            runner=(
                build_ssh_bsub_runner(submit_host) if submit_host else subprocess.run
            ),
        )
        print(
            json.dumps(result, indent=2, sort_keys=True)
            if args.json
            else result["status"]
        )
        return 0
    materialize_plan_bundle(plan)
    if args.json:
        print(json.dumps(plan.to_json(), indent=2, sort_keys=True))
    else:
        print("Whole-recording crop DAG (hybrid crop, crop geometry, targets file)")
        for job in plan.lsf_workflow.topological_jobs():
            print(f"  {shell_join(build_bsub_command(job))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CROP_GEOMETRY_PURPOSE",
    "DEFAULT_CROP_GEOMETRY_RESOURCES",
    "DEFAULT_HYBRID_CROP_RESOURCES",
    "DEFAULT_TARGETS_RESOURCES",
    "KEYPOINT_MASK_TARGETS_JOB_KEY",
    "KEYPOINT_MASK_TARGETS_NAME",
    "PLAN_SCHEMA",
    "TARGET_MANIFEST_SCHEMA",
    "CropTarget",
    "PlannedCropTarget",
    "WholeRecordingCropPlan",
    "apply_plan",
    "build_plan",
    "load_crop_target_manifest",
    "main",
    "materialize_plan_bundle",
    "write_keypoint_mask_targets",
]
