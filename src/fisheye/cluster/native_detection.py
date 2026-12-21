"""Composable artifact-array to native canonical-detection workflow."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from fisheye.cluster.clipped_lsf import (
    build_execution_task,
    build_job,
    build_task_group_job,
    chain_commands,
)
from fisheye.cluster.keypoints.common import safe_component
from fisheye.cluster.lsf import (
    LsfDependency,
    LsfExecutionMode,
    LsfResources,
    LsfWorkflow,
    LsfWorkflowFragment,
    compose_lsf_workflow,
)
from fisheye.cluster.lsf.runtime import (
    RUNTIME_JOB_ID_TOKEN,
    RUNTIME_JOB_INDEX_TOKEN,
    RUNTIME_USER_TOKEN,
)
from fisheye.utils.run_detection_artifact import (
    FRAME_MAPPING_MODE_CHOICES,
    FRAME_MAPPING_MODE_IDENTITY,
    FRAME_MAPPING_MODE_INDEXED,
)


@dataclass(frozen=True)
class NativeDetectionModelSpec:
    set_id: str
    run_id: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class NativeDetectionAuthoritySpec:
    record_ref: str
    record_sha256: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> NativeDetectionAuthoritySpec:
        if set(value) != {"record_ref", "record_sha256"}:
            raise ValueError("Native detection authority requires exact ref/digest fields.")
        return cls(
            record_ref=str(value["record_ref"]),
            record_sha256=str(value["record_sha256"]),
        )


@dataclass(frozen=True)
class NativeDetectionClipSpec:
    work_unit_id: str
    clip_id: str
    clip_index: int
    camera_serial: str
    video_path: Path
    artifact_run_id: str
    artifact_group_path: str
    report_path: Path
    frame_mapping_mode: str = FRAME_MAPPING_MODE_INDEXED

    @classmethod
    def from_plan_work_unit(
        cls,
        value: Mapping[str, Any],
        *,
        report_path: Path,
    ) -> NativeDetectionClipSpec:
        run_names = value.get("run_names")
        zarr_paths = value.get("zarr_paths")
        source = value.get("source")
        if not all(isinstance(item, Mapping) for item in (run_names, zarr_paths, source)):
            raise ValueError("Detection plan work unit has incomplete typed sections.")
        artifact_run_id = str(run_names.get("detect") or "")
        artifact_group_path = str(
            zarr_paths.get("detection_artifact_target_group_path") or ""
        )
        if not artifact_group_path:
            raise ValueError(
                "Detection plan lacks detection_artifact_target_group_path."
            )
        return cls(
            work_unit_id=str(value.get("work_unit_id") or ""),
            clip_id=str(value.get("clip_id") or ""),
            clip_index=int(value.get("clip_index")),
            camera_serial=str(value.get("camera_serial") or ""),
            video_path=Path(str(source.get("video_path") or "")),
            artifact_run_id=artifact_run_id,
            artifact_group_path=artifact_group_path,
            report_path=report_path,
            frame_mapping_mode=FRAME_MAPPING_MODE_INDEXED,
        )

    def __post_init__(self) -> None:
        parts = Path(self.artifact_group_path).parts
        if len(parts) < 2 or parts[-2] != "detection_artifact_runs":
            raise ValueError(
                "Native clip output must be an explicit detection_artifact_runs path."
            )
        if parts[-1] != self.artifact_run_id:
            raise ValueError("Artifact group path and run id disagree.")
        if self.frame_mapping_mode not in FRAME_MAPPING_MODE_CHOICES:
            raise ValueError("Native artifact frame mapping mode is unsupported.")


@dataclass(frozen=True)
class NativeDetectionFragmentInputs:
    workflow_id: str
    family: str
    target_id: str
    recording_identity: str
    recording_dir: Path
    analysis_zarr: Path
    repo: Path
    run_root: Path
    canonical_run_id: str
    n_frames: int
    source_width: int
    source_height: int
    source_frame_authority: NativeDetectionAuthoritySpec
    source_pixel_authority: NativeDetectionAuthoritySpec
    producer_version: str
    clips: tuple[NativeDetectionClipSpec, ...]
    model: NativeDetectionModelSpec
    detect_array_concurrency: int = 8
    resume_existing_artifacts: bool = False
    upstream_job_keys: tuple[str, ...] = ()
    required_artifacts: tuple[str, ...] = ()
    recording_frame_index: Path | None = None
    # None keeps the config's max_det (1) and the historical work-unit command.
    max_detections_per_frame: int | None = None

    def __post_init__(self) -> None:
        if not self.clips:
            raise ValueError("Native detection requires at least one clip artifact.")
        if self.max_detections_per_frame is not None and (
            type(self.max_detections_per_frame) is not int
            or self.max_detections_per_frame <= 0
        ):
            raise ValueError("max_detections_per_frame must be a positive exact integer.")
        if self.max_detections_per_frame is not None and self.resume_existing_artifacts:
            raise ValueError(
                "max_detections_per_frame cannot apply to reused detection artifacts."
            )
        if self.detect_array_concurrency <= 0:
            raise ValueError("detect_array_concurrency must be positive.")
        for name in ("n_frames", "source_width", "source_height"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive exact integer.")
        for name, values in (
            ("work_unit_id", [clip.work_unit_id for clip in self.clips]),
            ("clip_id", [clip.clip_id for clip in self.clips]),
            ("clip_index", [clip.clip_index for clip in self.clips]),
            ("artifact_group_path", [clip.artifact_group_path for clip in self.clips]),
            ("report_path", [str(clip.report_path) for clip in self.clips]),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"Native detection clip {name} values must be unique.")
        mapping_modes = {clip.frame_mapping_mode for clip in self.clips}
        if len(mapping_modes) != 1:
            raise ValueError("Native detection work units must share one mapping mode.")
        if FRAME_MAPPING_MODE_IDENTITY in mapping_modes and len(self.clips) != 1:
            raise ValueError("Identity mapping requires exactly one whole-video work unit.")
        if (
            self.recording_frame_index is not None
            and FRAME_MAPPING_MODE_INDEXED not in mapping_modes
        ):
            raise ValueError(
                "An explicit recording-frame index requires indexed work units."
            )

    @property
    def frame_mapping_mode(self) -> str:
        return self.clips[0].frame_mapping_mode

    @property
    def recording_frame_index_path(self) -> Path:
        """Indexed-mapping authority; defaults to the historical root location."""

        if self.recording_frame_index is not None:
            return self.recording_frame_index
        return self.recording_dir / "recording_frame_index.parquet"


@dataclass(frozen=True)
class NativeDetectionFragmentOutputs:
    target_id: str
    artifact_group_paths: tuple[str, ...]
    canonical_run_id: str
    canonical_group_path: str
    publication_receipt_path: Path
    terminal_job_key: str
    artifact_key: str

    def to_json(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "artifact_group_paths": list(self.artifact_group_paths),
            "canonical_run_id": self.canonical_run_id,
            "canonical_group_path": self.canonical_group_path,
            "publication_receipt_path": str(self.publication_receipt_path),
            "terminal_job_key": self.terminal_job_key,
            "artifact_key": self.artifact_key,
            "native_run_manifest_schema_version": 3,
            "logical_schema_version": 1,
            "selector_eligible": True,
        }


@dataclass(frozen=True)
class NativeDetectionWorkflowModule:
    fragment: LsfWorkflowFragment
    outputs: NativeDetectionFragmentOutputs


@dataclass(frozen=True)
class NativeDetectionCohortWorkflowModule:
    fragment: LsfWorkflowFragment
    outputs: tuple[NativeDetectionFragmentOutputs, ...]


def build_native_detection_fragment(
    inputs: NativeDetectionFragmentInputs,
) -> NativeDetectionWorkflowModule:
    """Plan clip artifact inference followed by one atomic native publication."""

    target_safe = safe_component(inputs.target_id, default="target", max_length=56)
    config_path = inputs.repo / "configs" / "fisheye" / "yolo_detect_config.yaml"
    # Sized from a measured run (2026-12-19, 181,262 frames at 4512x4512):
    # under half a core on average and 2.0 GB peak. Two slots (15 GB each on
    # gpu_l4) leave headroom; the cluster allows fewer slots than the queue's
    # 8-per-GPU ratio for GPU-bound work.
    detect_resources = LsfResources(
        queue="gpu_l4",
        ncores=2,
        mem_gb=30,
        gpus=1,
        walltime="2:00",
    )
    reuse_resources = LsfResources(queue="short", ncores=1, mem_gb=8, walltime="1:00")
    publish_resources = LsfResources(
        queue="short",
        ncores=4,
        mem_gb=32,
        walltime="1:00",
        span_hosts=1,
    )
    tasks = []
    for clip in inputs.clips:
        command = [
            "scripts/py",
            "-m",
            "fisheye.utils.run_clipped_detection_work_unit",
            "--video",
            str(clip.video_path),
            "--target-zarr",
            str(inputs.analysis_zarr),
            "--target-group-path",
            clip.artifact_group_path,
            "--model",
            str(inputs.model.path),
            "--model-sha256",
            inputs.model.sha256,
            "--model-registry-set-id",
            inputs.model.set_id,
            "--model-registry-run-id",
            inputs.model.run_id,
            "--config",
            str(config_path),
            "--workflow-id",
            inputs.workflow_id,
            "--recording-id",
            inputs.recording_identity,
            "--clip-id",
            clip.clip_id,
            "--clip-index",
            str(clip.clip_index),
            "--camera-serial",
            clip.camera_serial,
            "--frame-mapping-mode",
            clip.frame_mapping_mode,
            "--run-name",
            clip.artifact_run_id,
            "--report",
            str(clip.report_path),
            "--batch-size",
            "16",
            "--decode-backend",
            "pynvvc_luma_rgb",
        ]
        if clip.frame_mapping_mode == FRAME_MAPPING_MODE_INDEXED:
            command.extend(
                (
                    "--recording-frame-index",
                    str(inputs.recording_frame_index_path),
                )
            )
        if inputs.resume_existing_artifacts:
            command.append("--reuse-existing")
        if inputs.max_detections_per_frame is not None:
            command.extend(("--max-det", str(inputs.max_detections_per_frame)))
        tasks.append(
            build_execution_task(
                run_root=inputs.run_root,
                task_key=f"detect_artifact:{target_safe}:{clip.clip_id}",
                stage=(
                    "detect_artifact_reuse"
                    if inputs.resume_existing_artifacts
                    else "detect_artifact"
                ),
                command=command,
                expected_outputs=(
                    inputs.analysis_zarr / clip.artifact_group_path / "zarr.json",
                    clip.report_path,
                ),
                cleanup_paths=(
                    ()
                    if inputs.resume_existing_artifacts
                    else (
                        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}_"
                        f"{RUNTIME_JOB_INDEX_TOKEN}/palette_clipped_detection",
                    )
                ),
                array_indexed=True,
            )
        )
    array_key = f"detect_artifact_array:{target_safe}"
    array_job = build_task_group_job(
        workflow_id=inputs.workflow_id,
        family=inputs.family,
        repo=inputs.repo,
        run_root=inputs.run_root,
        job_key=array_key,
        stage=(
            "detect_artifact_reuse"
            if inputs.resume_existing_artifacts
            else "detect_artifact"
        ),
        tasks=tasks,
        mode=LsfExecutionMode.ARRAY,
        max_concurrent=inputs.detect_array_concurrency,
        resources=reuse_resources if inputs.resume_existing_artifacts else detect_resources,
        upstream=inputs.upstream_job_keys,
    )

    receipt = inputs.run_root / "native_detection" / f"{target_safe}.publication.json"
    scratch = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "native_canonical_detection"
    )
    candidate = f"{scratch}/{inputs.canonical_run_id}.zarr"
    assemble = [
        "scripts/py",
        "-m",
        "fisheye.utils.assemble_clipped_native_detection",
        "--analysis-zarr",
        str(inputs.analysis_zarr),
        "--frame-mapping-mode",
        inputs.frame_mapping_mode,
        "--recording-identity",
        inputs.recording_identity,
        "--n-frames",
        str(inputs.n_frames),
        "--source-width",
        str(inputs.source_width),
        "--source-height",
        str(inputs.source_height),
        "--run-id",
        inputs.canonical_run_id,
        "--candidate-zarr",
        candidate,
        "--producer-id",
        "fisheye.detection.detect_yolo",
        "--producer-version",
        inputs.producer_version,
        "--source-frame-record-ref",
        inputs.source_frame_authority.record_ref,
        "--source-frame-record-sha256",
        inputs.source_frame_authority.record_sha256,
        "--source-pixel-record-ref",
        inputs.source_pixel_authority.record_ref,
        "--source-pixel-record-sha256",
        inputs.source_pixel_authority.record_sha256,
        "--model-artifact-sha256",
        inputs.model.sha256,
        "--workflow-id",
        inputs.workflow_id,
        "--result-json",
        str(receipt),
    ]
    if inputs.frame_mapping_mode == FRAME_MAPPING_MODE_INDEXED:
        assemble.extend(
            (
                "--recording-frame-index",
                str(inputs.recording_frame_index_path),
            )
        )
    for clip in inputs.clips:
        assemble.extend(("--work-unit-report", str(clip.report_path)))
    publish_key = f"detect_native_publish:{target_safe}"
    publish_job = build_job(
        workflow_id=inputs.workflow_id,
        family=inputs.family,
        repo=inputs.repo,
        run_root=inputs.run_root,
        job_key=publish_key,
        stage="detect_native_publish",
        command=chain_commands((("mkdir", "-p", scratch), tuple(assemble))),
        resources=publish_resources,
        upstream=(array_key,),
        expected_outputs=(
            inputs.analysis_zarr
            / "detect_runs"
            / inputs.canonical_run_id
            / "zarr.json",
            receipt,
        ),
        cleanup_paths=(scratch,),
    )

    artifact_key = f"canonical_detection:{target_safe}"
    outputs = NativeDetectionFragmentOutputs(
        target_id=inputs.target_id,
        artifact_group_paths=tuple(clip.artifact_group_path for clip in inputs.clips),
        canonical_run_id=inputs.canonical_run_id,
        canonical_group_path=f"detect_runs/{inputs.canonical_run_id}",
        publication_receipt_path=receipt,
        terminal_job_key=publish_key,
        artifact_key=artifact_key,
    )
    fragment = LsfWorkflowFragment(
        fragment_id=f"native_detection:{target_safe}",
        jobs=(array_job, publish_job),
        requires=inputs.required_artifacts,
        provides=(artifact_key,),
        metadata={
            "module": "native_detection",
            "target_id": inputs.target_id,
            "artifact_namespace": "detection_artifact_runs",
            "canonical_namespace": "detect_runs",
            "selector_activation": "atomic_after_canonical_v3_validation",
            "registry_update": False,
            "outputs": outputs.to_json(),
            **(
                {"max_detections_per_frame": inputs.max_detections_per_frame}
                if inputs.max_detections_per_frame is not None
                else {}
            ),
        },
    )
    return NativeDetectionWorkflowModule(fragment=fragment, outputs=outputs)


def compose_native_detection_workflow(
    *,
    workflow_id: str,
    family: str,
    modules: tuple[NativeDetectionWorkflowModule, ...],
    external_inputs: tuple[str, ...] = (),
) -> LsfWorkflow:
    if not modules:
        raise ValueError("A native detection workflow requires at least one module.")
    return compose_lsf_workflow(
        workflow_id=workflow_id,
        family=family,
        fragments=tuple(module.fragment for module in modules),
        external_inputs=external_inputs,
        metadata={
            "workflow_scope": "native_canonical_detection",
            "target_count": len(modules),
            "selector_activation": "atomic_after_canonical_v3_validation",
            "outputs": [module.outputs.to_json() for module in modules],
        },
    )


def build_native_detection_cohort_fragment(
    inputs: tuple[NativeDetectionFragmentInputs, ...],
    *,
    max_concurrent: int,
) -> NativeDetectionCohortWorkflowModule:
    """Share one bounded GPU artifact array across recording publications."""

    if not inputs:
        raise ValueError("A native detection cohort requires at least one target.")
    if int(max_concurrent) <= 0:
        raise ValueError("Native detection cohort concurrency must be positive.")
    first = inputs[0]
    invariant_fields = (
        "workflow_id",
        "family",
        "repo",
        "run_root",
        "model",
        "upstream_job_keys",
        "required_artifacts",
        "resume_existing_artifacts",
    )
    for item in inputs[1:]:
        mismatched = [
            name
            for name in invariant_fields
            if getattr(item, name) != getattr(first, name)
        ]
        if mismatched:
            raise ValueError(
                "Native cohort members must share scheduler bindings; "
                f"mismatched fields: {mismatched!r}."
            )
    modules = tuple(build_native_detection_fragment(item) for item in inputs)
    artifact_jobs = tuple(module.fragment.jobs[0] for module in modules)
    tasks = tuple(
        task
        for job in artifact_jobs
        for task in job.execution_group.tasks  # type: ignore[union-attr]
    )
    workflow_safe = safe_component(
        first.workflow_id,
        default="native_detection",
        max_length=56,
    )
    array_key = f"detect_artifact_array:{workflow_safe}"
    array_job = build_task_group_job(
        workflow_id=first.workflow_id,
        family=first.family,
        repo=first.repo,
        run_root=first.run_root,
        job_key=array_key,
        stage=(
            "detect_artifact_reuse"
            if first.resume_existing_artifacts
            else "detect_artifact"
        ),
        tasks=tasks,
        mode=LsfExecutionMode.ARRAY,
        max_concurrent=int(max_concurrent),
        resources=artifact_jobs[0].resources,
        upstream=first.upstream_job_keys,
    )
    publish_jobs = tuple(
        replace(
            module.fragment.jobs[1],
            dependency=LsfDependency((array_key,)),
        )
        for module in modules
    )
    outputs = tuple(module.outputs for module in modules)
    fragment = LsfWorkflowFragment(
        fragment_id=f"native_detection_cohort:{workflow_safe}",
        jobs=(array_job, *publish_jobs),
        requires=first.required_artifacts,
        provides=tuple(output.artifact_key for output in outputs),
        metadata={
            "module": "native_detection_cohort",
            "target_count": len(inputs),
            "work_unit_count": len(tasks),
            "scheduler_execution": "bounded_lsf_array",
            "max_concurrent": min(int(max_concurrent), len(tasks)),
            "artifact_namespace": "detection_artifact_runs",
            "canonical_namespace": "detect_runs",
            "canonical_manifest_schema_version": 3,
            "selector_activation": "atomic_after_canonical_v3_validation",
            "registry_update": False,
            "outputs": [output.to_json() for output in outputs],
        },
    )
    return NativeDetectionCohortWorkflowModule(fragment=fragment, outputs=outputs)


__all__ = [
    "NativeDetectionAuthoritySpec",
    "NativeDetectionClipSpec",
    "NativeDetectionFragmentInputs",
    "NativeDetectionFragmentOutputs",
    "NativeDetectionModelSpec",
    "NativeDetectionWorkflowModule",
    "NativeDetectionCohortWorkflowModule",
    "build_native_detection_cohort_fragment",
    "build_native_detection_fragment",
    "compose_native_detection_workflow",
]
