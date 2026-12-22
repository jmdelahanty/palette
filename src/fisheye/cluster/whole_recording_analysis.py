"""Plan concurrent whole-recording keypoint and subject-mask inference on LSF."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from fisheye.cluster.registry_update_policy import (
    DEFERRED_REGISTRY_UPDATE_KEY,
    deferred_registry_update_record,
)
from fisheye.cluster.keypoints import whole_recording as keypoints
from fisheye.cluster.keypoints.common import safe_component
from fisheye.cluster.keypoints.recording_authority import (
    keypoint_coordinate_successor_run_name,
)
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
from fisheye.cluster.lsf import (
    CommandRunner,
    build_ssh_bsub_runner,
    LsfDependency,
    LsfJob,
    LsfResources,
    LsfWorkflow,
    LsfWorkflowFragment,
    build_bsub_command,
    compose_lsf_workflow,
    shell_join,
    submit_lsf_workflow,
    write_json_snapshot,
)
from fisheye.cluster.lsf.runtime import (
    RUNTIME_JOB_ID_TOKEN,
    RUNTIME_USER_TOKEN,
    build_runtime_command,
)
from fisheye.cluster.whole_recording_analysis_cache_cleanup import (
    DEFAULT_ALLOWED_ROOT as DEFAULT_ROI_CACHE_CLEANUP_ROOT,
)
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    default_subject_mask_quality_recipe,
    subject_mask_quality_recipe_by_name,
    subject_mask_quality_recipe_names,
)
from fisheye.refinement.subject_eye_assignment import (
    EYES_UNION_ASSIGNMENT_METHOD,
    EYES_UNION_ASSIGNMENT_METHODS,
)
from fisheye.shared.crop_defaults import DEFAULT_ZEBRAFISH_CROP_SIZE_PX
from fisheye.shared.subject_mask_worker_pool import SUBJECT_MASK_JOB_THREAD_ENV
from fisheye.shared.zarr.keypoint_bundle_activation import (
    KEYPOINT_BUNDLE_AUTHORITY_ATTR,
    KEYPOINT_BUNDLE_AUTHORITY_GENERATION_ATTR,
    KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

PLAN_SCHEMA = "palette.whole_recording_analysis_bsub_plan.v1"
# Recording-level subject-mask publication is its own job class: it decodes,
# hashes and re-encodes every raw and refined mask row, then computes QC and
# sampled contours. It gets its own slots instead of inheriting the one-core
# validation job's resources, and the planner sizes the publisher's bounded
# worker pools to ``ncores``. ``mem_gb`` is per slot (LSF rusage semantics).
#
# Memory footprint, measured on the workstation (not on a cluster node) for a
# 181,254-row, 4-channel, 384x384 recording. The largest single process (the
# driver; /usr/bin/time max RSS) peaked at 3.2 GB with 1 worker, 9.4 GB with
# 8 and 9.9 GB with 16; the estimate interpolates those points, extending the
# last slope. Spawned quality/contour workers add ~0.45 GB each (g_parallel
# measurement); they are added on top, conservatively, although they run in a
# later phase than the driver's core-publication peak. The job total gets 25%
# headroom and is divided over the slots (LSF rusage is per slot). Re-measure
# on a cluster node before tightening.
SUBJECT_MASK_PUBLICATION_MEASURED_PEAK_GB = ((1, 3.2), (8, 9.4), (16, 9.9))
SUBJECT_MASK_PUBLICATION_PARENT_GB = 1.5
SUBJECT_MASK_PUBLICATION_POOL_WORKER_GB = 0.45
SUBJECT_MASK_PUBLICATION_MEMORY_HEADROOM = 1.25


def subject_mask_publication_memory_gb(ncores: int) -> tuple[float, int]:
    """Return (estimated job total GB, per-slot mem_gb) for ``ncores`` workers."""

    workers = max(1, int(ncores))
    points = SUBJECT_MASK_PUBLICATION_MEASURED_PEAK_GB
    measured = points[-1][1] + (workers - points[-1][0]) * (
        (points[-1][1] - points[-2][1]) / (points[-1][0] - points[-2][0])
    )
    for (low_workers, low_gb), (high_workers, high_gb) in zip(points, points[1:]):
        if workers <= high_workers:
            measured = low_gb + (workers - low_workers) * (
                (high_gb - low_gb) / (high_workers - low_workers)
            )
            break
    pool_workers = workers * SUBJECT_MASK_PUBLICATION_POOL_WORKER_GB
    total = (
        max(measured, SUBJECT_MASK_PUBLICATION_PARENT_GB) + pool_workers
    ) * SUBJECT_MASK_PUBLICATION_MEMORY_HEADROOM
    return round(total, 2), max(1, int(math.ceil(total / workers)))


# Recording-level subject-mask finalization (published_core_layout_v1 drafts).
# Measured on the workstation (not on a cluster node), 2026-12-19, for a
# 181,254-row, 4-component, 384x384 recording with 16 process-shard workers:
# summed proportional set size (PSS) of the job's process tree peaked at
# 24.0 GB (summed RSS 26.9 GB). The non-worker processes (launcher, pipeline
# wrapper, finalizer driver) held 1.2 GB together; the largest worker held
# 1.83 GB, which includes its buffered 1824-row masks_roi shard band (1.07 GB
# of uint8 for 4 components). The estimate charges every worker the largest
# worker's peak, adds 25% headroom and divides the total over the slots (LSF
# rusage is per slot). Re-measure on a cluster node before tightening.
SUBJECT_MASK_FINALIZATION_MEASURED_PARENT_GB = 1.2
SUBJECT_MASK_FINALIZATION_MEASURED_WORKER_GB = 1.83
SUBJECT_MASK_FINALIZATION_MEMORY_HEADROOM = 1.25
SUBJECT_MASK_FINALIZATION_WORKERS = 16


def subject_mask_finalization_memory_gb(ncores: int) -> tuple[float, int]:
    """Return (estimated job total GB, per-slot mem_gb) for ``ncores`` workers."""

    workers = max(1, int(ncores))
    total = (
        SUBJECT_MASK_FINALIZATION_MEASURED_PARENT_GB
        + workers * SUBJECT_MASK_FINALIZATION_MEASURED_WORKER_GB
    ) * SUBJECT_MASK_FINALIZATION_MEMORY_HEADROOM
    return round(total, 2), max(1, int(math.ceil(total / workers)))


DEFAULT_SUBJECT_MASK_FINALIZATION_RESOURCES = LsfResources(
    queue="short",
    ncores=SUBJECT_MASK_FINALIZATION_WORKERS,
    mem_gb=subject_mask_finalization_memory_gb(SUBJECT_MASK_FINALIZATION_WORKERS)[1],
)

SUBJECT_MASK_PUBLICATION_QUALITY_COMPUTE_WORKERS = 1

DEFAULT_SUBJECT_MASK_PUBLICATION_RESOURCES = LsfResources(
    queue="short",
    ncores=8,
    mem_gb=subject_mask_publication_memory_gb(8)[1],
    # The short queue's hard run limit is 61 minutes; a larger value is refused
    # at submission. Publication took under 5 minutes at 8 workers on the
    # workstation (2026-12-19).
    walltime="1:00",
)


# Keypoint bundle activation (plan + apply of the same plan, one job). The plan
# step validates all four sealed members (it reads and hashes every logical
# array once); apply repeats that validation twice under the archive lock, so
# the job reads each member three times. Arrays are loaded whole, one at a
# time: about 0.1 GB per array for a 544k-row, 10-keypoint recording. Not yet
# measured on a cluster node.
DEFAULT_KEYPOINT_ACTIVATION_RESOURCES = LsfResources(
    queue="short", ncores=2, mem_gb=8, walltime="1:00"
)
# Keypoint coordinate successor (inspect + apply, one job). Its drivers: a
# metadata copy plus one hard link per payload chunk file of the raw member,
# full-array validation of the raw publication (inspect, then twice more in
# apply), three derived arrays materialized (source_crop_xywh, keypoints_norm,
# pose_bbox_xyxy_norm), the coordinate-surface publication and a final
# validation of the successor, plus two root consolidations. All of it is
# single-process numpy/zarr work proportional to rows. Not yet measured on a
# cluster node; the clipped chain budgets local/8 cores/64 GB/2:00 for ~8.6 M
# rows, which scales to well under this for a ~0.5 M-row recording.
DEFAULT_KEYPOINT_SUCCESSOR_RESOURCES = LsfResources(
    queue="short", ncores=4, mem_gb=8, walltime="1:00"
)


# Mask finalization assigns eyes from the keypoint coordinate successor, the
# only assignment source eye angles accept without a rebinding publication.
ASSIGNMENT_KEYPOINT_GROUP = "keypoints_runs"


@dataclass(frozen=True)
class SubjectMaskRunNames:
    subject_mask_run: str
    refined_subject_mask_run: str
    refined_subject_mask_draft_run: str
    subject_mask_quality_run: str
    subject_mask_cache_run: str
    subject_mask_bundle_id: str

    def to_json(self) -> dict[str, str]:
        return {
            "subject_mask_run": self.subject_mask_run,
            "refined_subject_mask_run": self.refined_subject_mask_run,
            "refined_subject_mask_draft_run": self.refined_subject_mask_draft_run,
            "subject_mask_quality_run": self.subject_mask_quality_run,
            "subject_mask_cache_run": self.subject_mask_cache_run,
            "subject_mask_bundle_id": self.subject_mask_bundle_id,
        }


@dataclass(frozen=True)
class PlannedAnalysisTarget:
    target_id: str
    analysis_zarr: Path
    crop_run: str
    pixel_crop_run: str
    geometry_crop_run: str
    roi_cache_manifest: Path
    roi_cache_manifest_sha256: str | None
    roi_cache_payload: Path
    roi_cache_availability: str
    roi_cache_producer_job_key: str | None
    roi_cache_contract: Mapping[str, Any]
    keypoint_run: str
    refined_keypoint_run: str
    keypoint_successor_run: str
    keypoint_authority: Mapping[str, Any]
    subject_masks: SubjectMaskRunNames
    subject_mask_expected_work_units_manifest: Path
    subject_mask_expected_work_units: Mapping[str, Any]
    keypoint_prediction_job_key: str
    keypoint_refinement_job_key: str
    keypoint_activation_job_key: str
    keypoint_successor_job_key: str
    subject_mask_inference_job_key: str
    subject_mask_finalization_job_key: str
    subject_mask_publication_job_key: str
    target_concurrency_gate_job_key: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "analysis_zarr": str(self.analysis_zarr),
            "crop_run": self.crop_run,
            "pixel_crop_run": self.pixel_crop_run,
            "geometry_crop_run": self.geometry_crop_run,
            "roi_cache_manifest": str(self.roi_cache_manifest),
            "roi_cache_manifest_sha256": self.roi_cache_manifest_sha256,
            "roi_cache_payload": str(self.roi_cache_payload),
            "roi_cache_availability": self.roi_cache_availability,
            "roi_cache_producer_job_key": self.roi_cache_producer_job_key,
            "roi_cache_contract": dict(self.roi_cache_contract),
            "keypoint_run": self.keypoint_run,
            "refined_keypoint_run": self.refined_keypoint_run,
            "keypoint_successor_run": self.keypoint_successor_run,
            "keypoint_authority": dict(self.keypoint_authority),
            "subject_masks": self.subject_masks.to_json(),
            "subject_mask_expected_work_units_manifest": str(
                self.subject_mask_expected_work_units_manifest
            ),
            "subject_mask_expected_work_units": dict(
                self.subject_mask_expected_work_units
            ),
            "jobs": {
                "keypoint_prediction": self.keypoint_prediction_job_key,
                "keypoint_refinement": self.keypoint_refinement_job_key,
                "keypoint_bundle_activation": self.keypoint_activation_job_key,
                "keypoint_coordinate_successor": self.keypoint_successor_job_key,
                "subject_mask_inference": self.subject_mask_inference_job_key,
                "subject_mask_finalization": self.subject_mask_finalization_job_key,
                "subject_mask_publication": self.subject_mask_publication_job_key,
            },
            "target_concurrency_gate_job_key": self.target_concurrency_gate_job_key,
        }


@dataclass(frozen=True)
class WholeRecordingAnalysisPlan:
    run_label: str
    mask_run_label: str
    repo: Path
    registry: Path
    run_root: Path
    keypoint_plan: keypoints.WholeRecordingWorkflowPlan
    targets: tuple[PlannedAnalysisTarget, ...]
    max_active_targets: int | None
    analysis_validation_job_key: str | None
    roi_cache_cleanup_job_key: str | None
    roi_cache_bundles: tuple[Mapping[str, Any], ...]
    lsf_workflow: LsfWorkflow
    deferred_registry_update: Mapping[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": PLAN_SCHEMA,
            "run_label": self.run_label,
            "mask_run_label": self.mask_run_label,
            "repo": str(self.repo),
            "registry": str(self.registry),
            "run_root": str(self.run_root),
            "keypoint_plan_path": str(self.keypoint_plan.run_root / "plan.json"),
            "target_count": len(self.targets),
            "targets": [target.to_json() for target in self.targets],
            "max_active_targets": self.max_active_targets,
            "analysis_validation_job_key": self.analysis_validation_job_key,
            "roi_cache_cleanup_job_key": self.roi_cache_cleanup_job_key,
            "roi_cache_bundles": [dict(bundle) for bundle in self.roi_cache_bundles],
            "lsf_workflow": self.lsf_workflow.to_json(),
        }
        if self.deferred_registry_update is not None:
            payload[DEFERRED_REGISTRY_UPDATE_KEY] = dict(self.deferred_registry_update)
        return payload


def build_subject_mask_run_names(run_label: str) -> SubjectMaskRunNames:
    label = safe_component(run_label, default="subject_masks")
    refined = f"refined_subject_masks_smart_finalizer_{label}"
    return SubjectMaskRunNames(
        subject_mask_run=f"subject_masks_unet_registry_{label}",
        refined_subject_mask_run=refined,
        refined_subject_mask_draft_run=f"{refined}__worker_draft",
        subject_mask_quality_run=f"subject_mask_quality_{label}",
        subject_mask_cache_run=f"subject_mask_cache_{label}",
        subject_mask_bundle_id=f"subject_mask_bundle_{label}",
    )


def _subject_mask_geometry_crop_run(
    target: keypoints.PlannedWholeRecordingTarget,
) -> str:
    return str(target.target.geometry_crop_run or target.cache.crop_run).strip()


def _whole_recording_expected_work_units(
    target: keypoints.PlannedWholeRecordingTarget,
    *,
    geometry_crop_run: str,
) -> dict[str, object]:
    """Bind one whole-recording work unit to exact immutable crop dimensions."""

    crop_path = (
        target.target.analysis_zarr
        / "crop_runs"
        / geometry_crop_run
    )
    group_metadata_path = crop_path / "zarr.json"
    try:
        group_metadata = json.loads(group_metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot read crop metadata for subject-mask work units: {group_metadata_path}"
        ) from exc
    attrs = group_metadata.get("attributes")
    manifest = attrs.get("run_manifest") if isinstance(attrs, Mapping) else None
    payload = manifest.get("payload") if isinstance(manifest, Mapping) else None
    logical_schema = (
        payload.get("logical_schema") if isinstance(payload, Mapping) else None
    )
    dimensions = (
        logical_schema.get("dimensions")
        if isinstance(logical_schema, Mapping)
        else None
    )
    if (
        not isinstance(attrs, Mapping)
        or attrs.get("palette_run_completion_status") != "complete"
        or not isinstance(manifest, Mapping)
        or manifest.get("schema_id") != "palette.crop_geometry.run_manifest"
        or manifest.get("schema_version") != 2
        or not isinstance(payload, Mapping)
        or payload.get("run_id") != geometry_crop_run
        or not isinstance(dimensions, Mapping)
    ):
        raise ValueError(
            "Whole-recording subject-mask publication requires one complete, exact "
            "crop-v2 run manifest."
        )
    n_frames = dimensions.get("n_frames")
    n_instances = dimensions.get("n_instances")
    if (
        type(n_frames) is not int
        or n_frames <= 0
        or type(n_instances) is not int
        or n_instances < 0
        or n_instances != int(target.cache.shape[0])
    ):
        raise ValueError(
            "Crop-v2 dimensions disagree with the authenticated ROI-cache rowset."
        )
    array_shapes: dict[str, tuple[int, ...]] = {}
    for name in ("frame_row_offsets", "instance_key"):
        array_path = crop_path / name / "zarr.json"
        try:
            metadata = json.loads(array_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Cannot read crop array metadata for work units: {array_path}"
            ) from exc
        shape = metadata.get("shape")
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(value) is not int or value < 0 for value in shape)
        ):
            raise ValueError(f"Crop array {name!r} has invalid declared shape.")
        array_shapes[name] = tuple(shape)
    if array_shapes["frame_row_offsets"] != (n_frames + 1,) or array_shapes[
        "instance_key"
    ] != (n_instances,):
        raise ValueError(
            "Crop-v2 manifest dimensions disagree with its row/frame identity arrays."
        )
    units = [
        {
            "work_unit_id": f"{target.target.recording_id}:whole_recording",
            "work_unit_index": 0,
            "source_clip_id": target.target.recording_id,
            "source_clip_index": 0,
            "frame_start": 0,
            "frame_stop": n_frames,
            "row_start": 0,
            "row_stop": n_instances,
        }
    ]
    return {
        "schema_id": "palette.subject_mask.expected_work_units",
        "schema_version": 1,
        "units": units,
        "units_digest": canonical_json_sha256(units),
    }


def _refuse_mask_output_collisions(
    analysis_zarr: Path,
    run_names: SubjectMaskRunNames,
) -> None:
    outputs = (
        analysis_zarr / "subject_mask_shard_runs" / run_names.subject_mask_run,
        analysis_zarr
        / "refined_subject_masks_runs"
        / run_names.refined_subject_mask_draft_run,
        analysis_zarr / "subject_mask_runs" / run_names.subject_mask_run,
        analysis_zarr
        / "refined_subject_masks_runs"
        / run_names.refined_subject_mask_run,
        analysis_zarr
        / "subject_mask_quality_runs"
        / run_names.subject_mask_quality_run,
        analysis_zarr / "subject_mask_cache_runs" / run_names.subject_mask_cache_run,
        analysis_zarr / "subject_mask_bundle_runs" / run_names.subject_mask_bundle_id,
    )
    collisions = [path for path in outputs if path.exists()]
    if collisions:
        raise FileExistsError(
            "Planned subject-mask output already exists: "
            + ", ".join(str(path) for path in collisions)
        )


def _build_subject_mask_inference_job(
    *,
    workflow_id: str,
    target: keypoints.PlannedWholeRecordingTarget,
    run_names: SubjectMaskRunNames,
    repo: Path,
    registry: Path,
    run_root: Path,
    resources: LsfResources,
    batch_size: int,
    model_coverage_class: str,
    model_component_coverage_key: str,
    model_label_schema_id: str,
    model_top_k: int,
    handoff_package_dir: Path | None,
    expected_work_units_manifest: Path,
    geometry_crop_run: str,
) -> LsfJob:
    target_id = target.target.target_id
    safe_target = safe_component(target_id, default="target", max_length=56)
    job_key = f"mask_infer:{target_id}"
    job_name = safe_component(
        f"sm_{workflow_id}_{safe_target}",
        default="subject_mask_inference",
        max_length=120,
    )
    scratch_stage = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "palette_subject_mask_roi_cache_stage"
    )
    output_staging = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "subject_mask_output_staging"
    )
    worker: list[str] = [
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.cluster.subject_masks.recording",
        "inference",
        "--analysis-zarr",
        str(target.target.analysis_zarr),
        "--registry",
        str(registry),
        "--run-label",
        run_names.subject_mask_run.removeprefix("subject_masks_unet_registry_"),
        "--raw-worker-run",
        run_names.subject_mask_run,
        "--refined-draft-run",
        run_names.refined_subject_mask_draft_run,
        "--pixel-crop-run",
        target.cache.crop_run,
        "--geometry-crop-run",
        geometry_crop_run,
        "--roi-cache-manifest",
        str(target.cache.manifest_path),
        "--roi-cache-staging-dir",
        scratch_stage,
        "--expected-work-units-manifest",
        str(expected_work_units_manifest),
        "--batch-size",
        str(int(batch_size)),
        "--model-coverage-class",
        model_coverage_class,
        "--model-component-coverage-key",
        model_component_coverage_key,
        "--model-label-schema-id",
        model_label_schema_id,
        "--model-top-k",
        str(int(model_top_k)),
        "--progress-dir",
        str(run_root / "progress"),
        "--json",
    ]
    if handoff_package_dir is not None:
        worker.extend(["--handoff-package-dir", str(handoff_package_dir)])
    command = build_runtime_command(
        worker,
        status_path_template=(
            run_root
            / "status"
            / f"{safe_target}.subject_mask_inference.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=workflow_id,
        family="analysis.whole_recording",
        job_key=job_key,
        stage="subject_mask_inference",
        cwd=repo,
        cleanup_path_templates=(scratch_stage, output_staging),
        expected_output_templates=(
            str(
                target.target.analysis_zarr
                / "subject_mask_shard_runs"
                / run_names.subject_mask_run
            ),
        ),
        python_launcher=(str(repo / "scripts" / "py"),),
    )
    return LsfJob(
        job_key=job_key,
        job_name=job_name,
        command=command,
        resources=resources,
        stdout_path=run_root / "logs" / f"{job_name}.%J.out",
        stderr_path=run_root / "logs" / f"{job_name}.%J.err",
        dependency=(
            LsfDependency((target.cache.producer_job_key,))
            if target.cache.producer_job_key is not None
            else None
        ),
        metadata={
            "target_id": target_id,
            "analysis_zarr": str(target.target.analysis_zarr),
            "subject_mask_run": run_names.subject_mask_run,
            "roi_cache_manifest": str(target.cache.manifest_path),
            "assignment_keypoints": None,
        },
    )


def _build_subject_mask_finalization_job(
    *,
    workflow_id: str,
    target: keypoints.PlannedWholeRecordingTarget,
    run_names: SubjectMaskRunNames,
    repo: Path,
    registry: Path,
    run_root: Path,
    resources: LsfResources,
    num_workers: int,
    inference_job: LsfJob,
    successor_job: LsfJob,
    successor_run: str,
    geometry_crop_run: str,
    eye_assignment_method: str = EYES_UNION_ASSIGNMENT_METHOD,
) -> LsfJob:
    target_id = target.target.target_id
    safe_target = safe_component(target_id, default="target", max_length=56)
    job_key = f"mask_finalize:{target_id}"
    non_default_assignment = eye_assignment_method != EYES_UNION_ASSIGNMENT_METHOD
    job_name = safe_component(
        f"sm_finalize_{workflow_id}_{safe_target}",
        default="subject_mask_finalization",
        max_length=120,
    )
    output_staging = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "subject_mask_output_staging"
    )
    worker = (
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.cluster.subject_masks.recording",
        "finalization",
        "--analysis-zarr",
        str(target.target.analysis_zarr),
        "--registry",
        str(registry),
        "--run-label",
        run_names.subject_mask_run.removeprefix("subject_masks_unet_registry_"),
        "--raw-worker-run",
        run_names.subject_mask_run,
        "--refined-draft-run",
        run_names.refined_subject_mask_draft_run,
        "--pixel-crop-run",
        target.cache.crop_run,
        "--geometry-crop-run",
        geometry_crop_run,
        "--assignment-keypoint-group",
        ASSIGNMENT_KEYPOINT_GROUP,
        "--assignment-keypoints-run",
        successor_run,
        "--finalize-num-workers",
        str(int(num_workers)),
        "--progress-dir",
        str(run_root / "progress"),
        "--json",
        *(
            ("--eye-assignment-method", str(eye_assignment_method))
            if non_default_assignment
            else ()
        ),
    )
    command = build_runtime_command(
        worker,
        status_path_template=(
            run_root
            / "status"
            / f"{safe_target}.subject_mask_finalization.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=workflow_id,
        family="analysis.whole_recording",
        job_key=job_key,
        stage="subject_mask_finalization",
        cwd=repo,
        environment_overrides=dict(SUBJECT_MASK_JOB_THREAD_ENV),
        cleanup_path_templates=(output_staging,),
        expected_output_templates=(
            str(
                target.target.analysis_zarr
                / "refined_subject_masks_runs"
                / run_names.refined_subject_mask_draft_run
            ),
        ),
        python_launcher=(str(repo / "scripts" / "py"),),
    )
    return LsfJob(
        job_key=job_key,
        job_name=job_name,
        command=command,
        resources=resources,
        stdout_path=run_root / "logs" / f"{job_name}.%J.out",
        stderr_path=run_root / "logs" / f"{job_name}.%J.err",
        dependency=LsfDependency((inference_job.job_key, successor_job.job_key)),
        metadata={
            "target_id": target_id,
            "analysis_zarr": str(target.target.analysis_zarr),
            "source_subject_mask_run": run_names.subject_mask_run,
            "refined_subject_mask_draft_run": run_names.refined_subject_mask_draft_run,
            "assignment_keypoint_group": ASSIGNMENT_KEYPOINT_GROUP,
            "assignment_keypoint_run": successor_run,
            "component_contours_requested": False,
            "sampled_component_contours_requested": True,
            "native_thread_environment": dict(SUBJECT_MASK_JOB_THREAD_ENV),
            **(
                {"eye_assignment_method": str(eye_assignment_method)}
                if non_default_assignment
                else {}
            ),
        },
    )


def _build_subject_mask_publication_job(
    *,
    workflow_id: str,
    target: keypoints.PlannedWholeRecordingTarget,
    run_names: SubjectMaskRunNames,
    repo: Path,
    run_root: Path,
    resources: LsfResources,
    finalization_job: LsfJob,
    expected_work_units_manifest: Path,
    geometry_crop_run: str,
    quality_recipe: str | None = None,
) -> LsfJob:
    """Build the one recording-level, selector-ineligible bundle publication.

    The publisher's three bounded worker pools (core row-band writers, quality
    compute, sampled-contour compute) are sized to the job's own slot count so
    the cores requested from LSF are used. These are execution resources only;
    they do not alter published bytes or logical identities.
    """

    target_id = target.target.target_id
    safe_target = safe_component(target_id, default="target", max_length=56)
    job_key = f"mask_publish:{target_id}"
    job_name = safe_component(
        f"sm_publish_{workflow_id}_{safe_target}",
        default="subject_mask_publication",
        max_length=120,
    )
    workers = int(resources.ncores)
    local_output = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "palette_subject_mask_bundle_outputs"
    )
    quality_scratch = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "palette_subject_mask_quality"
    )
    worker = (
        str(repo / "scripts" / "py"),
        "-m",
        "fisheye.cluster.subject_masks.publish_recording_bundle",
        "--analysis-zarr",
        str(target.target.analysis_zarr),
        "--draft-zarr",
        str(target.target.analysis_zarr),
        "--crop-run",
        geometry_crop_run,
        "--raw-draft-parent",
        "subject_mask_shard_runs",
        "--raw-draft-run",
        run_names.subject_mask_run,
        "--refined-draft-run",
        run_names.refined_subject_mask_draft_run,
        "--raw-run",
        run_names.subject_mask_run,
        "--refined-run",
        run_names.refined_subject_mask_run,
        "--quality-run",
        run_names.subject_mask_quality_run,
        "--cache-run",
        run_names.subject_mask_cache_run,
        "--bundle-id",
        run_names.subject_mask_bundle_id,
        "--local-output-root",
        local_output,
        "--quality-scratch-root",
        quality_scratch,
        "--expected-work-units-manifest",
        str(expected_work_units_manifest),
        "--core-physical-unit-workers",
        str(workers),
        # QC compute is one inline worker: the block kernel holds the GIL
        # between short OpenCV/numpy calls, so a thread pool is slower than
        # inline (workstation, 8 threads: 1,300 vs 4,600 rows/s per process;
        # quality phase 194 s threaded vs 102 s inline at 8 slots). Decode and
        # the source digest still overlap it on their own threads. A process
        # pool needs a new truthful source_compute_execution value first.
        "--quality-compute-workers",
        str(SUBJECT_MASK_PUBLICATION_QUALITY_COMPUTE_WORKERS),
        "--cache-compute-workers",
        str(workers),
        "--json",
        # Rendered only when an opt-in recipe is selected, so default jobs
        # keep their exact command.
        *(("--quality-recipe", str(quality_recipe)) if quality_recipe else ()),
    )
    command = build_runtime_command(
        worker,
        status_path_template=(
            run_root
            / "status"
            / f"{safe_target}.subject_mask_publication.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=workflow_id,
        family="analysis.whole_recording",
        job_key=job_key,
        stage="subject_mask_publication",
        cwd=repo,
        environment_overrides=dict(SUBJECT_MASK_JOB_THREAD_ENV),
        cleanup_path_templates=(local_output, quality_scratch),
        expected_output_templates=(
            str(
                target.target.analysis_zarr
                / "subject_mask_bundle_runs"
                / run_names.subject_mask_bundle_id
            ),
        ),
        python_launcher=(str(repo / "scripts" / "py"),),
    )
    return LsfJob(
        job_key=job_key,
        job_name=job_name,
        command=command,
        resources=resources,
        stdout_path=run_root / "logs" / f"{job_name}.%J.out",
        stderr_path=run_root / "logs" / f"{job_name}.%J.err",
        dependency=LsfDependency((finalization_job.job_key,)),
        metadata={
            "target_id": target_id,
            "analysis_zarr": str(target.target.analysis_zarr),
            "raw_worker_run": run_names.subject_mask_run,
            "refined_worker_draft_run": run_names.refined_subject_mask_draft_run,
            "raw_run": run_names.subject_mask_run,
            "refined_run": run_names.refined_subject_mask_run,
            "quality_run": run_names.subject_mask_quality_run,
            "bundle_id": run_names.subject_mask_bundle_id,
            "selector_activation": False,
            "publication_contract": "atomic_inactive_subject_mask_bundle_v1",
            "publication_workers": workers,
            "quality_compute_workers": SUBJECT_MASK_PUBLICATION_QUALITY_COMPUTE_WORKERS,
            **({"quality_recipe": str(quality_recipe)} if quality_recipe else {}),
            "native_thread_environment": dict(SUBJECT_MASK_JOB_THREAD_ENV),
            "requested_resources": resources.to_json(),
            "estimated_memory_total_gb": subject_mask_publication_memory_gb(
                int(resources.ncores)
            )[0],
        },
    )


def _root_attrs_from_metadata(analysis_zarr: Path) -> Mapping[str, Any]:
    """Root attributes read from the direct ``zarr.json`` (read-only)."""

    metadata_path = analysis_zarr / "zarr.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read analysis Zarr root metadata: {metadata_path}") from exc
    attrs = metadata.get("attributes") if isinstance(metadata, Mapping) else None
    return attrs if isinstance(attrs, Mapping) else {}


def _plan_keypoint_authority(
    target: keypoints.PlannedWholeRecordingTarget,
    *,
    keypoint_run_root: Path,
    successor_run: str,
    replace_raw_runs: frozenset[str],
) -> dict[str, Any]:
    """Read the current keypoint authority and decide whether planning may proceed.

    A recording with no active keypoint bundle needs nothing. A different
    active bundle is replaced only when ``replace_raw_runs`` names its raw
    member. The planned members cannot already be active: the keypoint planner
    refuses existing output runs.
    """

    analysis_zarr = target.target.analysis_zarr
    successor_path = analysis_zarr / "keypoints_runs" / successor_run
    if successor_path.exists():
        raise FileExistsError(
            f"Planned keypoint coordinate successor already exists: {successor_path}"
        )
    attrs = _root_attrs_from_metadata(analysis_zarr)
    if KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR in attrs:
        raise ValueError(
            f"Target {target.target.target_id!r} has a keypoint bundle activation "
            "lease on its root; a previous activation did not finish. Recover it "
            "before planning."
        )
    authority = attrs.get(KEYPOINT_BUNDLE_AUTHORITY_ATTR)
    prior: dict[str, Any] | None = None
    if authority is not None:
        if not isinstance(authority, Mapping):
            raise ValueError(
                f"Target {target.target.target_id!r} has a malformed keypoint "
                "bundle authority."
            )
        members = authority.get("members")
        raw = members.get("raw_keypoints") if isinstance(members, Mapping) else None
        crop = authority.get("crop")
        prior = {
            "raw_run": raw.get("run_id") if isinstance(raw, Mapping) else None,
            "member_run_ids": {
                role: (
                    members[role].get("run_id")
                    if isinstance(members, Mapping)
                    and isinstance(members.get(role), Mapping)
                    else None
                )
                for role in (
                    "raw_keypoints",
                    "keypoint_quality",
                    "refined_keypoints",
                    "body_frame",
                )
            },
            "crop_run": crop.get("run_id") if isinstance(crop, Mapping) else None,
            "generation": attrs.get(KEYPOINT_BUNDLE_AUTHORITY_GENERATION_ATTR),
            "authority_digest": canonical_json_sha256(dict(authority)),
        }
        if prior["raw_run"] not in replace_raw_runs:
            raise ValueError(
                f"Target {target.target.target_id!r} already has an active "
                f"keypoint bundle (raw member {prior['raw_run']!r}); pass "
                "--replace-active-keypoint-raw-run with exactly that run name to "
                "replace it."
            )
    safe_target = safe_component(target.target.target_id, default="target", max_length=56)
    activation_dir = keypoint_run_root / "activation"
    successor_dir = keypoint_run_root / "successor"
    return {
        "crop_run": str(target.target.geometry_crop_run or target.cache.crop_run),
        "raw_run": target.run_names.keypoint_run,
        "quality_run": target.run_names.keypoint_quality_run,
        "refined_run": target.run_names.refined_keypoint_run,
        "body_frame_run": target.run_names.body_frame_run,
        "successor_run": successor_run,
        "keypoint_model_path": str(target.model.model_path),
        "prior_authority_at_plan": prior,
        "replace_active_raw_run": prior["raw_run"] if prior is not None else None,
        "activation_plan_json": str(activation_dir / f"{safe_target}.plan.json"),
        "activation_apply_json": str(activation_dir / f"{safe_target}.apply.json"),
        "activation_job_json": str(activation_dir / f"{safe_target}.job.json"),
        "successor_inspect_json": str(successor_dir / f"{safe_target}.inspect.json"),
        "successor_apply_json": str(successor_dir / f"{safe_target}.apply.json"),
        "successor_job_json": str(successor_dir / f"{safe_target}.job.json"),
        "registry_access": "none",
    }


def _keypoint_authority_member_args(authority: Mapping[str, Any]) -> tuple[str, ...]:
    return (
        "--crop-run",
        str(authority["crop_run"]),
        "--raw-run",
        str(authority["raw_run"]),
        "--quality-run",
        str(authority["quality_run"]),
        "--refined-run",
        str(authority["refined_run"]),
        "--body-frame-run",
        str(authority["body_frame_run"]),
    )


def _build_keypoint_authority_job(
    *,
    stage: str,
    workflow_id: str,
    target: keypoints.PlannedWholeRecordingTarget,
    authority: Mapping[str, Any],
    repo: Path,
    palette_commit: str,
    run_root: Path,
    resources: LsfResources,
    upstream_job_keys: tuple[str, ...],
) -> LsfJob:
    """Render the activation or successor job of one target's keypoint chain."""

    target_id = target.target.target_id
    safe_target = safe_component(target_id, default="target", max_length=56)
    analysis_zarr = target.target.analysis_zarr
    common = (
        "--analysis-zarr",
        str(analysis_zarr),
        *_keypoint_authority_member_args(authority),
    )
    if stage == "keypoint_bundle_activation":
        job_key = f"keypoint_bundle_activation:{target_id}"
        name_prefix = "kp_activate"
        worker: tuple[str, ...] = (
            str(repo / "scripts" / "py"),
            "-m",
            "fisheye.cluster.keypoints.recording_authority",
            "activation",
            *common,
            "--plan-json",
            str(authority["activation_plan_json"]),
            "--apply-json",
            str(authority["activation_apply_json"]),
            "--job-json",
            str(authority["activation_job_json"]),
            "--plan-id",
            workflow_id,
            "--job-key",
            job_key,
            *(
                ("--replace-active-raw-run", str(authority["replace_active_raw_run"]))
                if authority.get("replace_active_raw_run")
                else ()
            ),
        )
        expected_outputs = (
            str(authority["activation_apply_json"]),
            str(authority["activation_job_json"]),
        )
    elif stage == "keypoint_coordinate_successor":
        job_key = f"keypoint_coordinate_successor:{target_id}"
        name_prefix = "kp_successor"
        worker = (
            str(repo / "scripts" / "py"),
            "-m",
            "fisheye.cluster.keypoints.recording_authority",
            "successor",
            *common,
            "--successor-run",
            str(authority["successor_run"]),
            "--keypoint-model-path",
            str(authority["keypoint_model_path"]),
            "--inspect-json",
            str(authority["successor_inspect_json"]),
            "--apply-json",
            str(authority["successor_apply_json"]),
            "--job-json",
            str(authority["successor_job_json"]),
            "--plan-id",
            workflow_id,
            "--job-key",
            job_key,
        )
        expected_outputs = (
            str(analysis_zarr / "keypoints_runs" / str(authority["successor_run"])),
            str(authority["successor_job_json"]),
        )
    else:  # pragma: no cover - internal misuse
        raise ValueError(f"Unknown keypoint authority stage {stage!r}.")
    job_name = safe_component(
        f"{name_prefix}_{workflow_id}_{safe_target}",
        default=stage,
        max_length=120,
    )
    command = build_runtime_command(
        worker,
        status_path_template=(
            run_root / "status" / f"{safe_target}.{stage}.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=workflow_id,
        family="analysis.whole_recording",
        job_key=job_key,
        stage=stage,
        cwd=repo,
        environment_overrides={
            REGISTRY_WRITES_DISABLED_ENV: "1",
            "PALETTE_REPO": str(repo),
            "PALETTE_COMMIT": palette_commit,
        },
        expected_output_templates=expected_outputs,
        python_launcher=(str(repo / "scripts" / "py"),),
    )
    return LsfJob(
        job_key=job_key,
        job_name=job_name,
        command=command,
        resources=resources,
        stdout_path=run_root / "logs" / f"{job_name}.%J.out",
        stderr_path=run_root / "logs" / f"{job_name}.%J.err",
        dependency=LsfDependency(upstream_job_keys),
        metadata={
            "target_id": target_id,
            "analysis_zarr": str(analysis_zarr),
            "raw_keypoint_run": str(authority["raw_run"]),
            "keypoint_successor_run": str(authority["successor_run"]),
            "prior_authority_at_plan": authority.get("prior_authority_at_plan"),
            "replace_active_raw_run": authority.get("replace_active_raw_run"),
            "registry_access": "none",
            "commits_root_keypoint_bundle_authority": (
                stage == "keypoint_bundle_activation"
            ),
        },
    )


def _add_job_dependency(job: LsfJob, upstream_job_key: str) -> LsfJob:
    """Return ``job`` with one additional success dependency."""

    if job.dependency is None:
        dependency = LsfDependency((upstream_job_key,))
    else:
        keys = (*job.dependency.upstream_job_keys, upstream_job_key)
        dependency = LsfDependency(
            tuple(dict.fromkeys(keys)),
            condition=job.dependency.condition,
        )
    metadata = dict(job.metadata or {})
    metadata["target_concurrency_gate_job_key"] = upstream_job_key
    return replace(job, dependency=dependency, metadata=metadata)


def _gate_target_entry_jobs(
    jobs: list[LsfJob],
    *,
    target: keypoints.PlannedWholeRecordingTarget,
    mask_inference_job_key: str,
    upstream_finalization_job_key: str,
    cache_producer_is_shared: bool = False,
) -> None:
    """Gate the jobs that make a recording occupy one campaign slot."""

    entry_keys = (
        (target.cache.producer_job_key,)
        if target.cache.producer_job_key is not None and not cache_producer_is_shared
        else (target.prediction_job_key, mask_inference_job_key)
    )
    entry_key_set = set(entry_keys)
    replaced_keys: set[str] = set()
    for index, job in enumerate(jobs):
        if job.job_key not in entry_key_set:
            continue
        jobs[index] = _add_job_dependency(job, upstream_finalization_job_key)
        replaced_keys.add(job.job_key)
    missing = entry_key_set - replaced_keys
    if missing:
        raise ValueError(
            "Could not apply target concurrency gate to entry jobs: "
            + ", ".join(sorted(missing))
        )


def build_plan(
    *,
    keypoint_plan: keypoints.WholeRecordingWorkflowPlan,
    run_root: Path,
    mask_run_label: str,
    mask_inference_resources: LsfResources,
    mask_finalization_resources: LsfResources,
    mask_batch_size: int = 128,
    mask_finalize_num_workers: int = 16,
    model_coverage_class: str = "dense_all_components",
    model_component_coverage_key: str = "body+eyes+swim_bladder",
    model_label_schema_id: str = "subject_v1_union",
    model_top_k: int = 5,
    handoff_package_dir: Path | None = None,
    max_active_targets: int | None = None,
    validate_outputs: bool = True,
    validation_resources: LsfResources | None = None,
    publication_resources: LsfResources | None = None,
    validation_sample_rows: int = 32,
    cleanup_roi_caches: bool = False,
    roi_cache_cleanup_allowed_root: Path = DEFAULT_ROI_CACHE_CLEANUP_ROOT,
    roi_cache_cleanup_resources: LsfResources | None = None,
    roi_cache_bundles: Sequence[Mapping[str, Any]] = (),
    mask_eye_assignment_method: str = EYES_UNION_ASSIGNMENT_METHOD,
    mask_quality_recipe: str | None = None,
    keypoint_activation_resources: LsfResources = DEFAULT_KEYPOINT_ACTIVATION_RESOURCES,
    keypoint_successor_resources: LsfResources = DEFAULT_KEYPOINT_SUCCESSOR_RESOURCES,
    replace_active_keypoint_raw_runs: Sequence[str] = (),
) -> WholeRecordingAnalysisPlan:
    mask_eye_assignment_method = str(mask_eye_assignment_method)
    replace_raw_runs = frozenset(
        str(value).strip() for value in replace_active_keypoint_raw_runs
    )
    if any(not value for value in replace_raw_runs):
        raise ValueError("replace_active_keypoint_raw_runs entries must be nonempty.")
    if mask_eye_assignment_method not in EYES_UNION_ASSIGNMENT_METHODS:
        raise ValueError(
            "mask_eye_assignment_method must be one of "
            f"{EYES_UNION_ASSIGNMENT_METHODS!r}; got {mask_eye_assignment_method!r}."
        )
    if mask_quality_recipe is not None:
        resolved_quality_recipe = subject_mask_quality_recipe_by_name(
            mask_quality_recipe
        )
        # Naming the default recipe renders nothing: default plans keep bytes.
        mask_quality_recipe = (
            None
            if resolved_quality_recipe is default_subject_mask_quality_recipe()
            else resolved_quality_recipe.profile_id
        )
    run_root = run_root.expanduser().resolve()
    if max_active_targets is not None and int(max_active_targets) <= 0:
        raise ValueError("max_active_targets must be positive when provided.")
    if int(validation_sample_rows) <= 0:
        raise ValueError("validation_sample_rows must be positive.")
    resolved_max_active_targets = (
        int(max_active_targets) if max_active_targets is not None else None
    )
    run_label = keypoint_plan.run_label
    mask_label = safe_component(mask_run_label, default=f"{run_label}_subject_masks")
    mask_names = build_subject_mask_run_names(mask_label)
    jobs = [
        job
        for job in keypoint_plan.lsf_workflow.jobs
        if job.job_key != keypoint_plan.registry_finalizer_job_key
    ]
    jobs_by_key = {job.job_key: job for job in jobs}
    cache_producer_target_counts: dict[str, int] = {}
    for target in keypoint_plan.targets:
        producer_job_key = target.cache.producer_job_key
        if producer_job_key is None:
            continue
        cache_producer_target_counts[producer_job_key] = (
            cache_producer_target_counts.get(producer_job_key, 0) + 1
        )
    planned_targets: list[PlannedAnalysisTarget] = []
    mask_finalizer_keys: list[str] = []
    mask_publication_keys: list[str] = []
    used_replace_raw_runs: set[str] = set()

    for target_index, target in enumerate(keypoint_plan.targets):
        _refuse_mask_output_collisions(target.target.analysis_zarr, mask_names)
        geometry_crop_run = _subject_mask_geometry_crop_run(target)
        safe_target = safe_component(
            target.target.target_id, default="target", max_length=56
        )
        expected_work_units_manifest = (
            run_root
            / "manifests"
            / f"{safe_target}.subject_mask_expected_work_units.json"
        )
        expected_work_units = _whole_recording_expected_work_units(
            target,
            geometry_crop_run=geometry_crop_run,
        )
        inference_job = _build_subject_mask_inference_job(
            workflow_id=run_label,
            target=target,
            run_names=mask_names,
            repo=keypoint_plan.repo,
            registry=keypoint_plan.registry,
            run_root=run_root,
            resources=mask_inference_resources,
            batch_size=mask_batch_size,
            model_coverage_class=model_coverage_class,
            model_component_coverage_key=model_component_coverage_key,
            model_label_schema_id=model_label_schema_id,
            model_top_k=model_top_k,
            handoff_package_dir=handoff_package_dir,
            expected_work_units_manifest=expected_work_units_manifest,
            geometry_crop_run=geometry_crop_run,
        )
        successor_run = keypoint_coordinate_successor_run_name(
            target.run_names.keypoint_run
        )
        keypoint_authority = _plan_keypoint_authority(
            target,
            keypoint_run_root=keypoint_plan.run_root,
            successor_run=successor_run,
            replace_raw_runs=replace_raw_runs,
        )
        if keypoint_authority["replace_active_raw_run"] is not None:
            used_replace_raw_runs.add(str(keypoint_authority["replace_active_raw_run"]))
        refinement_job = jobs_by_key[target.refinement_job_key]
        # Activation also waits for mask inference. Every root writer in this
        # plan takes the archive publication lock, but the activation's lease
        # write briefly drops the root's consolidated envelope and the lock is
        # only as good as the cluster's NFS flock. Ordering makes the
        # activation and successor the only writers of this archive while they
        # run, at no cost to the critical path: mask finalization needs both
        # the successor and mask inference anyway.
        activation_job = _build_keypoint_authority_job(
            stage="keypoint_bundle_activation",
            workflow_id=run_label,
            target=target,
            authority=keypoint_authority,
            repo=keypoint_plan.repo,
            palette_commit=keypoint_plan.palette_commit,
            run_root=run_root,
            resources=keypoint_activation_resources,
            upstream_job_keys=(refinement_job.job_key, inference_job.job_key),
        )
        successor_job = _build_keypoint_authority_job(
            stage="keypoint_coordinate_successor",
            workflow_id=run_label,
            target=target,
            authority=keypoint_authority,
            repo=keypoint_plan.repo,
            palette_commit=keypoint_plan.palette_commit,
            run_root=run_root,
            resources=keypoint_successor_resources,
            upstream_job_keys=(activation_job.job_key,),
        )
        finalization_job = _build_subject_mask_finalization_job(
            workflow_id=run_label,
            target=target,
            run_names=mask_names,
            repo=keypoint_plan.repo,
            registry=keypoint_plan.registry,
            run_root=run_root,
            resources=mask_finalization_resources,
            num_workers=mask_finalize_num_workers,
            inference_job=inference_job,
            successor_job=successor_job,
            successor_run=successor_run,
            geometry_crop_run=geometry_crop_run,
            eye_assignment_method=mask_eye_assignment_method,
        )
        publication_job = _build_subject_mask_publication_job(
            workflow_id=run_label,
            target=target,
            run_names=mask_names,
            repo=keypoint_plan.repo,
            run_root=run_root,
            resources=publication_resources
            or DEFAULT_SUBJECT_MASK_PUBLICATION_RESOURCES,
            finalization_job=finalization_job,
            expected_work_units_manifest=expected_work_units_manifest,
            geometry_crop_run=geometry_crop_run,
            quality_recipe=mask_quality_recipe,
        )
        jobs.extend(
            (
                activation_job,
                successor_job,
                inference_job,
                finalization_job,
                publication_job,
            )
        )
        mask_finalizer_keys.append(finalization_job.job_key)
        mask_publication_keys.append(publication_job.job_key)
        concurrency_gate_job_key = None
        if (
            resolved_max_active_targets is not None
            and target_index >= resolved_max_active_targets
        ):
            concurrency_gate_job_key = planned_targets[
                target_index - resolved_max_active_targets
            ].subject_mask_publication_job_key
            _gate_target_entry_jobs(
                jobs,
                target=target,
                mask_inference_job_key=inference_job.job_key,
                upstream_finalization_job_key=concurrency_gate_job_key,
                cache_producer_is_shared=(
                    target.cache.producer_job_key is not None
                    and cache_producer_target_counts.get(
                        target.cache.producer_job_key, 0
                    )
                    > 1
                ),
            )
        planned_targets.append(
            PlannedAnalysisTarget(
                target_id=target.target.target_id,
                analysis_zarr=target.target.analysis_zarr,
                crop_run=target.cache.crop_run,
                pixel_crop_run=target.cache.crop_run,
                geometry_crop_run=geometry_crop_run,
                roi_cache_manifest=target.cache.manifest_path,
                roi_cache_manifest_sha256=target.cache.manifest_sha256,
                roi_cache_payload=target.cache.payload_path,
                roi_cache_availability=target.cache.availability,
                roi_cache_producer_job_key=target.cache.producer_job_key,
                roi_cache_contract={
                    "crop_signature": target.cache.crop_signature,
                    "crop_revision": target.cache.crop_revision,
                    "shape": list(target.cache.shape),
                    "total_bytes": target.cache.total_bytes,
                },
                keypoint_run=target.run_names.keypoint_run,
                refined_keypoint_run=target.run_names.refined_keypoint_run,
                keypoint_successor_run=successor_run,
                keypoint_authority=keypoint_authority,
                subject_masks=mask_names,
                subject_mask_expected_work_units_manifest=(
                    expected_work_units_manifest
                ),
                subject_mask_expected_work_units=expected_work_units,
                keypoint_prediction_job_key=target.prediction_job_key,
                keypoint_refinement_job_key=target.refinement_job_key,
                keypoint_activation_job_key=activation_job.job_key,
                keypoint_successor_job_key=successor_job.job_key,
                subject_mask_inference_job_key=inference_job.job_key,
                subject_mask_finalization_job_key=finalization_job.job_key,
                subject_mask_publication_job_key=publication_job.job_key,
                target_concurrency_gate_job_key=concurrency_gate_job_key,
            )
        )

    unused_replace_raw_runs = sorted(replace_raw_runs - used_replace_raw_runs)
    if unused_replace_raw_runs:
        raise ValueError(
            "replace_active_keypoint_raw_runs names no active keypoint bundle of "
            "any planned target: " + ", ".join(unused_replace_raw_runs)
        )

    analysis_validation_job_key: str | None = None
    if validate_outputs:
        analysis_validation_job_key = "analysis_validate"
        validation_job_name = safe_component(
            f"analysis_validate_{run_label}",
            default="analysis_validate",
            max_length=120,
        )
        validation_output = (
            run_root / "validation" / f"analysis_validation.{RUNTIME_JOB_ID_TOKEN}.json"
        )
        validation_worker = (
            str(keypoint_plan.repo / "scripts" / "py"),
            "-m",
            "fisheye.cluster.whole_recording_analysis_validate",
            str(run_root / "plan.json"),
            "--sample-rows",
            str(int(validation_sample_rows)),
            "--output-json",
            str(validation_output),
        )
        validation_command = build_runtime_command(
            validation_worker,
            status_path_template=(
                run_root / "status" / f"analysis_validation.{RUNTIME_JOB_ID_TOKEN}.json"
            ),
            workflow_id=run_label,
            family="analysis.whole_recording",
            job_key=analysis_validation_job_key,
            stage="analysis_validation",
            cwd=keypoint_plan.repo,
            expected_output_templates=(str(validation_output),),
            python_launcher=(str(keypoint_plan.repo / "scripts" / "py"),),
        )
        jobs.append(
            LsfJob(
                job_key=analysis_validation_job_key,
                job_name=validation_job_name,
                command=validation_command,
                resources=validation_resources
                or LsfResources(queue="short", ncores=1, mem_gb=16, walltime="1:00"),
                stdout_path=run_root / "logs" / f"{validation_job_name}.%J.out",
                stderr_path=run_root / "logs" / f"{validation_job_name}.%J.err",
                dependency=LsfDependency(tuple(mask_publication_keys)),
                metadata={
                    "independent_output_validation": True,
                    "target_count": len(planned_targets),
                    "sample_rows": int(validation_sample_rows),
                    "analysis_plan": str(run_root / "plan.json"),
                },
            )
        )

    # This planner submits no registry job. The registry has one writer, on
    # the workstation: after the run, one registry_rescan --reconcile-step-status
    # over the plan's analysis Zarrs (recorded in the plan as
    # ``deferred_registry_update``). The keypoint planner's own registry job is
    # dropped from the composed workflow above for the same reason.
    omitted_registry_job_key = keypoint_plan.registry_finalizer_job_key
    cleanup_job_key: str | None = None
    if cleanup_roi_caches:
        # The destructive ROI-cache cleanup waits on the plan's last check of
        # the outputs, the independent output validation. Without it nothing
        # would stand between a failed run and the deletion of its cache, so
        # the plan is refused.
        if analysis_validation_job_key is None:
            raise ValueError(
                "ROI-cache cleanup waits on the analysis validation, which "
                "this plan has switched off."
            )
        cleanup_gate_job_key = analysis_validation_job_key
        cleanup_job_key = "roi_cache_cleanup"
        cleanup_job_name = safe_component(
            f"analysis_cache_cleanup_{run_label}",
            default="analysis_cache_cleanup",
            max_length=120,
        )
        cleanup_output = (
            run_root / "cleanup" / f"roi_cache_cleanup.{RUNTIME_JOB_ID_TOKEN}.json"
        )
        cleanup_worker = (
            str(keypoint_plan.repo / "scripts" / "py"),
            "-m",
            "fisheye.cluster.whole_recording_analysis_cache_cleanup",
            str(run_root / "plan.json"),
            "--allowed-root",
            str(roi_cache_cleanup_allowed_root.expanduser().resolve()),
            "--apply",
            "--output-json",
            str(cleanup_output),
        )
        cleanup_command = build_runtime_command(
            cleanup_worker,
            status_path_template=(
                run_root / "status" / f"roi_cache_cleanup.{RUNTIME_JOB_ID_TOKEN}.json"
            ),
            workflow_id=run_label,
            family="analysis.whole_recording",
            job_key=cleanup_job_key,
            stage="roi_cache_cleanup",
            cwd=keypoint_plan.repo,
            expected_output_templates=(str(cleanup_output),),
            python_launcher=(str(keypoint_plan.repo / "scripts" / "py"),),
        )
        jobs.append(
            LsfJob(
                job_key=cleanup_job_key,
                job_name=cleanup_job_name,
                command=cleanup_command,
                resources=roi_cache_cleanup_resources
                or LsfResources(queue="short", ncores=1, mem_gb=4, walltime="1:00"),
                stdout_path=run_root / "logs" / f"{cleanup_job_name}.%J.out",
                stderr_path=run_root / "logs" / f"{cleanup_job_name}.%J.err",
                dependency=LsfDependency((cleanup_gate_job_key,)),
                metadata={
                    "destructive_cleanup": True,
                    "gated_on_job_key": cleanup_gate_job_key,
                    "allowed_root": str(
                        roi_cache_cleanup_allowed_root.expanduser().resolve()
                    ),
                    "cache_count": len(planned_targets),
                    "analysis_plan": str(run_root / "plan.json"),
                },
            )
        )
    cache_jobs = tuple(
        job for job in jobs if job.job_key.startswith(("cache:", "cache_bundle:"))
    )
    keypoint_jobs = tuple(
        job
        for job in jobs
        if job.job_key.startswith("predict:") or job.job_key.startswith("refine:")
    )
    keypoint_authority_jobs = tuple(
        job
        for job in jobs
        if job.job_key.startswith("keypoint_bundle_activation:")
        or job.job_key.startswith("keypoint_coordinate_successor:")
    )
    mask_jobs = tuple(
        job
        for job in jobs
        if job.job_key.startswith("mask_infer:")
        or job.job_key.startswith("mask_finalize:")
        or job.job_key.startswith("mask_publish:")
    )
    validation_jobs = (
        tuple(job for job in jobs if job.job_key == analysis_validation_job_key)
        if analysis_validation_job_key is not None
        else ()
    )
    cleanup_jobs = (
        tuple(job for job in jobs if job.job_key == cleanup_job_key)
        if cleanup_job_key is not None
        else ()
    )
    fragments = tuple(
        fragment
        for fragment in (
            LsfWorkflowFragment(
                fragment_id="roi_cache",
                jobs=cache_jobs,
                provides=("roi_cache",),
                metadata={"enabled": bool(cache_jobs)},
            ),
            LsfWorkflowFragment(
                fragment_id="keypoints",
                jobs=keypoint_jobs,
                requires=("roi_cache",),
                provides=("refined_keypoints",),
            ),
            LsfWorkflowFragment(
                fragment_id="keypoint_authority",
                jobs=keypoint_authority_jobs,
                requires=("refined_keypoints",),
                provides=("keypoint_coordinate_successor",),
                metadata={
                    "order": (
                        "four_member_publication_and_mask_inference -> "
                        "keypoint_bundle_activation -> keypoint_coordinate_successor"
                    ),
                    "registry_access": "none",
                },
            ),
            LsfWorkflowFragment(
                fragment_id="subject_masks",
                jobs=mask_jobs,
                requires=("roi_cache", "keypoint_coordinate_successor"),
                provides=("refined_subject_masks",),
            ),
            LsfWorkflowFragment(
                fragment_id="analysis_validation",
                jobs=validation_jobs,
                requires=(
                    "refined_keypoints",
                    "keypoint_coordinate_successor",
                    "refined_subject_masks",
                ),
                provides=("validated_analysis",),
            ),
            LsfWorkflowFragment(
                fragment_id="cache_cleanup",
                jobs=cleanup_jobs,
                requires=("validated_analysis",),
                provides=("cache_cleaned",),
            ),
        )
        if fragment.jobs
    )
    workflow = compose_lsf_workflow(
        workflow_id=run_label,
        family="analysis.whole_recording",
        fragments=fragments,
        external_inputs=(() if cache_jobs else ("roi_cache",)),
        metadata={
            "plan_schema": PLAN_SCHEMA,
            "target_count": len(planned_targets),
            "fork_join_contract": (
                "keypoint_prediction_and_subject_mask_inference_parallel;"
                "keypoint_bundle_activation_joins_keypoint_refinement_and_mask_inference;"
                "keypoint_coordinate_successor_after_activation;"
                "subject_mask_finalization_after_coordinate_successor"
            ),
            "assignment_keypoint_source": {
                "group": ASSIGNMENT_KEYPOINT_GROUP,
                "run": "keypoint_coordinate_successor",
                "eye_angle_profile": "direct",
            },
            "mask_run_label": mask_label,
            "composition_contract": "reusable_workflow_fragments_v1",
            "max_active_targets": resolved_max_active_targets,
            "target_concurrency_contract": (
                "rolling_finalization_gate_v1"
                if resolved_max_active_targets is not None
                else None
            ),
            "independent_output_validation": bool(validate_outputs),
        },
    )
    return WholeRecordingAnalysisPlan(
        run_label=run_label,
        mask_run_label=mask_label,
        repo=keypoint_plan.repo,
        registry=keypoint_plan.registry,
        run_root=run_root,
        keypoint_plan=keypoint_plan,
        targets=tuple(planned_targets),
        max_active_targets=resolved_max_active_targets,
        analysis_validation_job_key=analysis_validation_job_key,
        roi_cache_cleanup_job_key=cleanup_job_key,
        roi_cache_bundles=tuple(dict(bundle) for bundle in roi_cache_bundles),
        lsf_workflow=workflow,
        deferred_registry_update=deferred_registry_update_record(
            registry_path=keypoint_plan.registry,
            analysis_zarrs=[target.analysis_zarr for target in planned_targets],
            omitted_job_keys=(omitted_registry_job_key,),
        ),
    )


def materialize_plan_bundle(plan: WholeRecordingAnalysisPlan) -> dict[str, Any]:
    plan.run_root.mkdir(parents=True, exist_ok=True)
    for name in (
        "logs",
        "progress",
        "status",
        "registry",
        "validation",
        "cleanup",
        "cache_contracts",
        "manifests",
    ):
        (plan.run_root / name).mkdir(parents=True, exist_ok=True)
    for target in plan.targets:
        manifest_path = target.subject_mask_expected_work_units_manifest
        manifest_document = dict(target.subject_mask_expected_work_units)
        if manifest_path.exists():
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing_manifest != manifest_document:
                raise FileExistsError(
                    "Run root contains a different subject-mask work-unit manifest: "
                    f"{manifest_path}"
                )
        write_json_snapshot(manifest_path, manifest_document)
        if target.roi_cache_availability != "planned":
            continue
        contract_path = cache_contract_snapshot_path(
            run_root=plan.run_root,
            target_id=target.target_id,
        )
        contract = dict(target.roi_cache_contract)
        if contract_path.exists():
            existing_contract = json.loads(contract_path.read_text(encoding="utf-8"))
            if existing_contract != contract:
                raise FileExistsError(
                    "Run root contains a different planned cache contract: "
                    f"{contract_path}"
                )
        write_json_snapshot(contract_path, contract)
    keypoints.materialize_plan_bundle(plan.keypoint_plan)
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
    plan: WholeRecordingAnalysisPlan,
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--mask-run-label")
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
    parser.add_argument("--registry", type=Path, default=keypoints.DEFAULT_REGISTRY)
    parser.add_argument("--model-set-id", required=True)
    parser.add_argument("--model-run-id", required=True)
    parser.add_argument(
        "--registered-gate-requirement",
        choices=("off", "if_available", "required"),
        default="off",
    )
    parser.add_argument("--registered-gate-run")
    parser.add_argument("--model-input-contract", type=Path, required=True)
    parser.add_argument("--pose-schema", default="traditional_v2")
    parser.add_argument("--batch-size-kp", type=int, default=256)
    parser.add_argument("--batch-size-sm", type=int, default=128)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--model-input-stride",
        type=int,
        default=None,
        help="Optional assertion against the contract-owned keypoint-model stride.",
    )
    parser.add_argument("--mask-model-coverage-class", default="dense_all_components")
    parser.add_argument(
        "--mask-model-component-coverage-key",
        default="body+eyes+swim_bladder",
    )
    parser.add_argument("--mask-model-label-schema-id", default="subject_v1_union")
    parser.add_argument("--mask-model-top-k", type=int, default=5)
    parser.add_argument(
        "--mask-eye-assignment-method",
        choices=EYES_UNION_ASSIGNMENT_METHODS,
        default=EYES_UNION_ASSIGNMENT_METHOD,
        help=(
            "eyes_union assignment method rendered into each subject-mask "
            "finalization job and recorded in its job metadata when non-default "
            f"(default: {EYES_UNION_ASSIGNMENT_METHOD})."
        ),
    )
    parser.add_argument(
        "--mask-quality-recipe",
        choices=subject_mask_quality_recipe_names(),
        default=None,
        help=(
            "Opt-in subject-mask quality recipe rendered into each bundle "
            "publication job (default: the existing recipe, nothing rendered)."
        ),
    )
    parser.add_argument("--handoff-package-dir", type=Path)
    parser.add_argument(
        "--replace-active-keypoint-raw-run",
        action="append",
        default=[],
        metavar="RAW_RUN",
        help=(
            "Allow the keypoint bundle activation to replace an active keypoint "
            "bundle whose raw member is exactly RAW_RUN (repeatable, one per "
            "distinct active raw run). Without it a target with a different "
            "active keypoint bundle is refused at plan time; a name that matches "
            "no target's active bundle is refused too."
        ),
    )
    parser.add_argument(
        "--max-active-targets",
        type=int,
        help=(
            "Maximum recording pipelines active at once. Later targets use a "
            "rolling dependency on the finalization of the target one window earlier."
        ),
    )
    parser.add_argument("--validation-sample-rows", type=int, default=32)
    parser.add_argument(
        "--prediction-walltime",
        default=None,
        help=(
            "Run limit (H:MM) for each keypoint prediction job. Default: none, "
            "so the queue's default limit applies."
        ),
    )
    parser.add_argument(
        "--mask-inference-walltime",
        default=None,
        help=(
            "Run limit (H:MM) for each subject-mask inference job. Default: "
            "none, so the queue's default limit applies."
        ),
    )
    parser.add_argument(
        "--publication-queue",
        default=DEFAULT_SUBJECT_MASK_PUBLICATION_RESOURCES.queue,
        help="LSF queue for each recording's subject-mask bundle publication.",
    )
    parser.add_argument(
        "--publication-ncores",
        type=int,
        default=DEFAULT_SUBJECT_MASK_PUBLICATION_RESOURCES.ncores,
        help=(
            "Slots for subject-mask publication. The publisher's core-writer, "
            "quality and contour worker pools are sized to this value."
        ),
    )
    parser.add_argument(
        "--publication-mem-gb",
        type=int,
        default=None,
        help=(
            "Per-slot memory (GB) for subject-mask publication. Default: derived "
            "from --publication-ncores by subject_mask_publication_memory_gb."
        ),
    )
    parser.add_argument(
        "--publication-walltime",
        default=DEFAULT_SUBJECT_MASK_PUBLICATION_RESOURCES.walltime,
        help="Wall-time limit (H:MM) for subject-mask publication.",
    )
    parser.add_argument(
        "--no-analysis-validation",
        action="store_true",
        help="Skip the independent exact-run mask-content validation gate.",
    )
    parser.add_argument(
        "--roi-cache-policy",
        choices=("existing", "build"),
        default="existing",
        help=(
            "Use already-published caches or prepend one cache build/publish job "
            "per target to the same DAG."
        ),
    )
    parser.add_argument("--cache-batch-size", type=int, default=1024)
    parser.add_argument(
        "--cache-decode-backend",
        default="auto",
        help=(
            "Flat-cache pixel reader (default: auto). External full-frame videos "
            "still fail closed unless the production PyNv decoder is available."
        ),
    )
    parser.add_argument("--cache-roi-live-acceleration", default="cpu")
    parser.add_argument("--cache-roi-live-gpu-chunk-frames", type=int, default=32)
    parser.add_argument("--cache-queue", default="gpu_l4")
    parser.add_argument("--cache-ncores", type=int, default=8)
    parser.add_argument("--cache-mem-gb", type=int, default=64)
    parser.add_argument("--cache-gpus", type=int, default=1)
    parser.add_argument("--cache-walltime", default="2:00")
    parser.add_argument(
        "--cache-bundle-size",
        type=int,
        default=DEFAULT_NVDEC_BUNDLE_SIZE,
        help=(
            "Maximum independent external-video decoders sharing one L4 "
            f"(default: {DEFAULT_NVDEC_BUNDLE_SIZE})."
        ),
    )
    parser.add_argument(
        "--cache-bundle-max-payload-gib",
        type=float,
        default=DEFAULT_NVDEC_BUNDLE_MAX_PAYLOAD_BYTES / 1024**3,
        help=(
            "Maximum expected flat-cache payload packed into one multi-recording "
            "bundle; an individually larger recording remains a marked singleton "
            "(default: 128 GiB)."
        ),
    )
    parser.add_argument(
        "--cache-gpu-resource",
        default="num=1:mode=shared:j_exclusive=no",
        help=(
            "Raw LSF GPU resource used by multi-decoder bundles. The default permits "
            "the independent CUDA decoder processes validated on L4."
        ),
    )
    parser.add_argument(
        "--cleanup-roi-caches-after-success",
        action="store_true",
        help=(
            "Submit a separate terminal job that removes planned NRS ROI "
            "caches after the output validation succeeds."
        ),
    )
    parser.add_argument(
        "--roi-cache-cleanup-allowed-root",
        type=Path,
        default=DEFAULT_ROI_CACHE_CLEANUP_ROOT,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    parser.add_argument(
        "--submit-host",
        default=os.environ.get("PALETTE_LSF_SUBMIT_HOST"),
        help=(
            "SSH host that runs each bsub command in --apply mode (for example "
            "login1-citrus-poller), so the planner can run on a workstation "
            "without LSF. Unset: bsub runs on this machine, as before."
        ),
    )
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_root = args.run_root.expanduser().resolve()
    cache_bindings = None
    cache_jobs: tuple[LsfJob, ...] = ()
    cache_bundle_plans: tuple[FlatRoiCacheBundlePlan, ...] = ()
    if args.roi_cache_policy == "build":
        provisional_targets: list[PlannedFlatRoiCacheTarget] = []
        for target in keypoints.load_target_manifest(args.manifest):
            if target.crop_run is None:
                raise ValueError(
                    "The build cache policy requires an explicit crop_run for every "
                    f"target; missing for {target.target_id!r}."
                )
            producer_job_key = f"cache:{target.target_id}"
            cache = plan_flat_roi_cache_binding(
                analysis_zarr=target.analysis_zarr,
                crop_run=target.crop_run,
                manifest_path=target.roi_cache_manifest,
                producer_job_key=producer_job_key,
                min_roi_size=DEFAULT_ZEBRAFISH_CROP_SIZE_PX,
            )
            provisional_targets.append(
                PlannedFlatRoiCacheTarget(
                    target_id=target.target_id,
                    analysis_zarr=target.analysis_zarr,
                    cache=cache,
                )
            )
        max_payload_bytes = int(float(args.cache_bundle_max_payload_gib) * 1024**3)
        cache_bundle_plans = plan_flat_roi_cache_bundles(
            provisional_targets,
            max_workers=int(args.cache_bundle_size),
            max_payload_bytes=max_payload_bytes,
        )
        cache_bindings = {
            target.target_id: target.cache
            for bundle in cache_bundle_plans
            for target in bundle.targets
        }
        planned_cache_jobs: list[LsfJob] = []
        for bundle in cache_bundle_plans:
            if bundle.nvdec_bundle_eligible:
                if int(args.cache_gpus) != 1:
                    raise ValueError(
                        "Source-video NVDEC cache bundles require --cache-gpus 1; "
                        f"received {args.cache_gpus}."
                    )
                cache_resources = LsfResources(
                    queue=args.cache_queue,
                    ncores=int(args.cache_ncores),
                    mem_gb=int(args.cache_mem_gb),
                    gpus=0,
                    walltime=args.cache_walltime,
                    extra_lsf_args=("-gpu", str(args.cache_gpu_resource)),
                )
            else:
                cache_resources = LsfResources(
                    queue=args.cache_queue,
                    ncores=int(args.cache_ncores),
                    mem_gb=int(args.cache_mem_gb),
                    gpus=int(args.cache_gpus),
                    walltime=args.cache_walltime,
                )
            planned_cache_jobs.append(
                build_flat_roi_cache_bundle_job(
                    workflow_id=safe_component(args.run_label, default="analysis"),
                    bundle=bundle,
                    repo=args.repo.expanduser().resolve(),
                    run_root=run_root,
                    resources=cache_resources,
                    batch_size=int(args.cache_batch_size),
                    decode_backend=args.cache_decode_backend,
                    roi_live_acceleration=args.cache_roi_live_acceleration,
                    roi_live_gpu_chunk_frames=int(args.cache_roi_live_gpu_chunk_frames),
                )
            )
        cache_jobs = tuple(planned_cache_jobs)
    keypoint_plan = keypoints.build_plan(
        manifest_path=args.manifest,
        run_label=args.run_label,
        repo=args.repo,
        palette_commit=args.palette_commit,
        registry=args.registry,
        run_root=run_root / "keypoints",
        model_set_id=args.model_set_id,
        model_run_id=args.model_run_id,
        model_input_contract_path=args.model_input_contract,
        pose_schema=args.pose_schema,
        min_roi_size=DEFAULT_ZEBRAFISH_CROP_SIZE_PX,
        batch_size=args.batch_size_kp,
        device=args.device,
        input_mode="model-contract",
        model_input_stride=(
            int(args.model_input_stride)
            if args.model_input_stride is not None
            else None
        ),
        progress_every_batches=1,
        prediction_resources=LsfResources(
            queue="gpu_l4",
            ncores=4,
            mem_gb=32,
            gpus=1,
            walltime=args.prediction_walltime,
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
        upstream_jobs=cache_jobs,
        registered_gate_requirement=args.registered_gate_requirement,
        registered_gate_run=args.registered_gate_run,
    )
    plan = build_plan(
        keypoint_plan=keypoint_plan,
        run_root=run_root,
        mask_run_label=args.mask_run_label or f"{args.run_label}_subject_masks",
        mask_inference_resources=LsfResources(
            queue="gpu_l4",
            ncores=8,
            mem_gb=48,
            gpus=1,
            walltime=args.mask_inference_walltime,
        ),
        mask_finalization_resources=DEFAULT_SUBJECT_MASK_FINALIZATION_RESOURCES,
        mask_batch_size=args.batch_size_sm,
        mask_finalize_num_workers=SUBJECT_MASK_FINALIZATION_WORKERS,
        mask_eye_assignment_method=args.mask_eye_assignment_method,
        mask_quality_recipe=args.mask_quality_recipe,
        replace_active_keypoint_raw_runs=tuple(args.replace_active_keypoint_raw_run),
        model_coverage_class=args.mask_model_coverage_class,
        model_component_coverage_key=args.mask_model_component_coverage_key,
        model_label_schema_id=args.mask_model_label_schema_id,
        model_top_k=args.mask_model_top_k,
        handoff_package_dir=args.handoff_package_dir,
        max_active_targets=args.max_active_targets,
        validate_outputs=not bool(args.no_analysis_validation),
        validation_resources=LsfResources(
            queue="short", ncores=1, mem_gb=16, walltime="1:00"
        ),
        publication_resources=LsfResources(
            queue=args.publication_queue,
            ncores=int(args.publication_ncores),
            mem_gb=(
                int(args.publication_mem_gb)
                if args.publication_mem_gb is not None
                else subject_mask_publication_memory_gb(
                    int(args.publication_ncores)
                )[1]
            ),
            walltime=args.publication_walltime,
        ),
        validation_sample_rows=int(args.validation_sample_rows),
        cleanup_roi_caches=bool(args.cleanup_roi_caches_after_success),
        roi_cache_cleanup_allowed_root=args.roi_cache_cleanup_allowed_root,
        roi_cache_cleanup_resources=LsfResources(
            queue="short", ncores=1, mem_gb=4, walltime="1:00"
        ),
        roi_cache_bundles=tuple(bundle.to_json() for bundle in cache_bundle_plans),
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
        print("Whole-recording concurrent keypoint/subject-mask DAG")
        for job in plan.lsf_workflow.topological_jobs():
            print(f"  {shell_join(build_bsub_command(job))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ASSIGNMENT_KEYPOINT_GROUP",
    "DEFAULT_KEYPOINT_ACTIVATION_RESOURCES",
    "DEFAULT_KEYPOINT_SUCCESSOR_RESOURCES",
    "DEFAULT_SUBJECT_MASK_PUBLICATION_RESOURCES",
    "subject_mask_publication_memory_gb",
    "PLAN_SCHEMA",
    "PlannedAnalysisTarget",
    "SubjectMaskRunNames",
    "WholeRecordingAnalysisPlan",
    "apply_plan",
    "build_plan",
    "build_subject_mask_run_names",
    "main",
    "materialize_plan_bundle",
]
