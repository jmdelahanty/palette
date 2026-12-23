"""Plan registry-pinned clipped-recording workflow scopes on LSF."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.cluster.arena_geometry import (
    RegisteredDetectionGateFragmentInputs,
    build_registered_detection_gate_fragment,
)
from fisheye.cluster.clipped_detection import (
    DetectionFragmentInputs,
    DetectionFragmentOutputs,
    DetectionModelSpec,
    DetectionWorkflowModule,
    DetectionWorkUnitSpec,
    RawDetectionFragmentOutputs,
    RawDetectionWorkflowModule,
    build_detection_fragment,
)
from fisheye.cluster.clipped_detection_evidence import (
    ClipDetectionEvidenceInput,
    ClippedDetectionEvidenceInputs,
    build_clipped_detection_storage_fragments,
)
from fisheye.cluster.clipped_lsf import (
    build_execution_task as _execution_task,
    build_job as _job,
    build_task_group_job as _task_group_job,
    chain_commands as _chain,
)
from fisheye.cluster.keypoints.common import (
    resolve_pose_model_binding,
    safe_component,
    validate_registered_analysis_zarr,
)
from fisheye.cluster.keypoints.v2_finalization import (
    ClipKeypointV2FinalizationInput,
    ClippedKeypointV2FinalizationInputs,
    build_clipped_keypoint_v2_finalization_fragment,
)
from fisheye.cluster.lsf import (
    CommandRunner,
    LsfExecutionMode,
    LsfExecutionTask,
    LsfJob,
    LsfResources,
    LsfWorkflow,
    LsfWorkflowFragment,
    compose_lsf_workflow,
    shell_join,
    submit_lsf_workflow,
    write_json_snapshot,
)
from fisheye.cluster.lsf.runtime import (
    RUNTIME_JOB_ID_TOKEN,
    RUNTIME_JOB_INDEX_TOKEN,
    RUNTIME_USER_TOKEN,
)
from fisheye.cluster.recording_layout import clipped_recording_target
from fisheye.cluster.recording_detection_postprocess import (
    REGISTERED_GATE_REQUIREMENTS,
    RecordingDetectionPostprocessInputs,
    build_recording_detection_postprocess_fragment,
)
from fisheye.cluster.clipped_storage_finalization import (
    ClippedStorageFinalizationInputs,
    RecordingCropV2FinalizationInputs,
    StrictClipRefinedDetectionInput,
    build_recording_crop_v2_finalization_fragment,
)
from fisheye.cluster.crop_snapshot import (
    CropSnapshotFragmentInputs,
    build_crop_snapshot_fragment,
)
from fisheye.cluster.native_detection import (
    NativeDetectionClipSpec,
    NativeDetectionFragmentInputs,
    NativeDetectionModelSpec,
    build_native_detection_fragment,
)
from fisheye.cluster.native_detection_authority import (
    ClippedRecordingIndexes,
    load_native_archive_authority,
    recording_frame_work_unit_intervals,
    resolve_clipped_recording_indexes,
    validate_recording_frame_index,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    default_subject_mask_quality_recipe,
    subject_mask_quality_recipe_by_name,
    subject_mask_quality_recipe_names,
)
from fisheye.refinement.subject_eye_assignment import (
    EYES_UNION_ASSIGNMENT_METHOD,
    EYES_UNION_ASSIGNMENT_METHODS,
)
from fisheye.registry.db import Registry
from fisheye.registry.model_resolution import (
    load_candidates,
    load_subject_mask_model_candidates,
    load_target_profile,
    resolve_recording_id,
    verify_deployment_artifact_content,
)
from fisheye.shared.keypoint_publication_profile import (
    COMPATIBILITY_KEYPOINT_SHARD_AGGREGATE_PROFILE,
    KEYPOINT_PUBLICATION_PROFILES,
    STRICT_V2_KEYPOINT_PUBLICATION_PROFILE,
    require_compatibility_keypoint_shard_aggregate,
)
from fisheye.shared.pose_model_input_contract import (
    PoseModelInputContractBinding,
    PoseModelInputRuntimePlan,
    load_pose_model_input_contract,
)
from fisheye.shared.pose_model_schema_binding import (
    resolve_registered_pose_model_schema_binding,
)
from fisheye.shared.zarr.keypoint_manifest import KeypointPreprocessingReference
from fisheye.shared.zarr.refined_detection_crop_source import (
    bind_refined_detection_crop_source,
)
from fisheye.utils.plan_clipped_detect_refine_workflow import (
    build_plan as build_detection_plan,
)
from fisheye.utils.validate_imported_run_group import validate_imported_run_group

LEGACY_PLAN_SCHEMA = "palette.clipped_inference_bsub_plan.v1"
PLAN_SCHEMA = "palette.clipped_inference_bsub_plan.v2"
SUPPORTED_PLAN_SCHEMAS = frozenset((LEGACY_PLAN_SCHEMA, PLAN_SCHEMA))
TARGET_MANIFEST_SCHEMA = "palette.clipped_inference_targets.v1"
FAMILY = "clipped_inference"
WORKFLOW_SCOPE_FULL = "full"
WORKFLOW_SCOPE_KEYPOINTS = "keypoints"
WORKFLOW_SCOPE_DETECTION = "detection"
WORKFLOW_SCOPE_DOWNSTREAM = "downstream"
WORKFLOW_SCOPES = (
    WORKFLOW_SCOPE_FULL,
    WORKFLOW_SCOPE_KEYPOINTS,
    WORKFLOW_SCOPE_DETECTION,
    WORKFLOW_SCOPE_DOWNSTREAM,
)
DEFAULT_REPO = Path("/groups/johnson/johnsonlab/jeremy/gitrepos/palette")
DEFAULT_REGISTRY = Path(
    "/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite"
)
DEFAULT_CACHE_ROOT = Path("/nrs/johnson/palette_staging/flat_roi_cache")
DEFAULT_PACKAGE_ROOT = Path(
    "/nrs/johnson/palette_staging/refined_subject_mask_clip_packages"
)
SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED = "receipt_composed_v1"
SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK = "streaming_rollback_v1"
SUBJECT_MASK_PUBLICATION_PROFILES = (
    SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED,
    SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK,
)
SUBJECT_MASK_PACKAGE_EXTRACT_WORKERS = 4
SUBJECT_MASK_CORE_PHYSICAL_UNIT_WORKERS = 4
SUBJECT_MASK_BUNDLE_COPY_BACKEND = "python"


def _extend_receipt_composed_subject_mask_publish_command(
    command: list[str],
    *,
    repo_commit: str,
    clips: Sequence[Mapping[str, Any]],
) -> None:
    """Record one reproducible receipt-composed publisher execution profile."""

    command.extend(
        [
            "--producer-commit",
            repo_commit,
            "--package-extract-workers",
            str(SUBJECT_MASK_PACKAGE_EXTRACT_WORKERS),
            "--core-physical-unit-workers",
            str(SUBJECT_MASK_CORE_PHYSICAL_UNIT_WORKERS),
            "--copy-backend",
            SUBJECT_MASK_BUNDLE_COPY_BACKEND,
        ]
    )
    for clip in clips:
        command.extend(["--refined-package", str(clip["package_path"])])


def _quality_recipe_args(subject_mask_quality_recipe: str | None) -> list[str]:
    """Package/publisher arguments for an opt-in subject-mask quality recipe."""

    if subject_mask_quality_recipe is None:
        return []
    return ["--quality-recipe", str(subject_mask_quality_recipe)]


def _eye_assignment_package_args(eye_assignment_method: str) -> list[str]:
    """Clip-package finalizer arguments for a non-default eye assignment."""

    if eye_assignment_method == EYES_UNION_ASSIGNMENT_METHOD:
        return []
    return ["--eye-assignment-method", str(eye_assignment_method)]


def assignment_keypoint_binding(target: Mapping[str, Any]) -> tuple[str, str]:
    """Resolve modern canonical assignment or historical refined compatibility."""

    group = str(target.get("assignment_keypoint_group") or "refined_keypoints_runs")
    run = str(
        target.get("assignment_keypoints_run")
        or target.get("assignment_keypoint_run")
        or target.get("refined_keypoint_run")
        or ""
    )
    if group not in {"keypoints_runs", "refined_keypoints_runs"}:
        raise RuntimeError(
            f"Unsupported subject-mask assignment keypoint group: {group!r}."
        )
    if not run:
        raise RuntimeError("Subject-mask assignment keypoint run is missing.")
    if group == "keypoints_runs" and run != str(target.get("keypoint_run") or ""):
        raise RuntimeError(
            "Canonical keypoint assignment run does not match keypoint_run: "
            f"{run!r} != {target.get('keypoint_run')!r}."
        )
    return group, run


@dataclass(frozen=True)
class CampaignTarget:
    target_id: str
    recording_id: str
    recording_dir: Path
    analysis_zarr: Path
    expected_subject_count: int = 1
    finalized_refined_detect_run: str | None = None
    # Live-verified index resolution made once per planning process (by
    # load_target_manifest); never serialized and never part of identity.
    indexes: ClippedRecordingIndexes | None = field(
        default=None, compare=False, repr=False
    )

    def to_json(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "recording_id": self.recording_id,
            "recording_dir": str(self.recording_dir),
            "analysis_zarr": str(self.analysis_zarr),
            "expected_subject_count": int(self.expected_subject_count),
            "finalized_refined_detect_run": self.finalized_refined_detect_run,
        }


@dataclass(frozen=True)
class ModelBinding:
    task: str
    set_id: str
    run_id: str
    path: Path
    sha256: str

    def to_json(self) -> dict[str, str]:
        return {
            "task": self.task,
            "set_id": self.set_id,
            "run_id": self.run_id,
            "path": str(self.path),
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class ClippedInferencePlan:
    run_label: str
    workflow_id: str
    workflow_scope: str
    repo: Path
    palette_commit: str
    registry: Path
    run_root: Path
    targets: tuple[CampaignTarget, ...]
    target_plans: tuple[Mapping[str, Any], ...]
    model_bindings: Mapping[str, ModelBinding]
    max_active_targets: int
    cleanup_nrs_after_success: bool
    resume_existing_detections: bool
    encoded_mask_packages: bool
    subject_mask_publication_profile: str
    keypoint_publication_profile: str
    keypoint_pose_schema_binding: Mapping[str, Any] | None
    keypoint_preprocessing_manifest: Mapping[str, Any] | None
    keypoint_model_input_contract: Mapping[str, Any] | None
    keypoint_model_input_runtime: Mapping[str, Any] | None
    keypoint_model_input_contract_document: Mapping[str, Any] | None
    detect_array_concurrency: int
    gpu_array_concurrency: int
    cache_array_concurrency: int
    mask_package_array_concurrency: int
    detect_refine_bundle_concurrency: int
    registered_gate_requirement: str
    registered_gate_run: str | None
    selection_policy_id: str
    lsf_workflow: LsfWorkflow
    subject_mask_bundle_activation: bool = False
    canonical_keypoints_from_hybrid_provider: Mapping[str, Any] | None = None
    # Recorded in plan.json only when non-default, so default plans are
    # byte-identical to plans made before the option existed.
    eye_assignment_method: str = EYES_UNION_ASSIGNMENT_METHOD
    # Recorded in plan.json only when selected, so default plans keep their
    # bytes.
    subject_mask_quality_recipe: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload = self._to_json()
        if self.canonical_keypoints_from_hybrid_provider is not None:
            payload["canonical_keypoints_from_hybrid_provider"] = dict(
                self.canonical_keypoints_from_hybrid_provider
            )
        if self.subject_mask_bundle_activation:
            payload["subject_mask_bundle_activation"] = {
                "enabled": True,
                "command": SUBJECT_MASK_BUNDLE_ACTIVATION_MODULE,
                "after": "analysis_validation",
                "activation_kind": (
                    "technical_bundle_selection_not_reviewed_acceptance"
                ),
                "actor_kind": "planner_job",
                "plan_id": self.workflow_id,
            }
        if self.eye_assignment_method != EYES_UNION_ASSIGNMENT_METHOD:
            payload["eye_assignment_method"] = self.eye_assignment_method
        if self.subject_mask_quality_recipe is not None:
            payload["subject_mask_quality_recipe"] = self.subject_mask_quality_recipe
        return payload

    def _to_json(self) -> dict[str, Any]:
        return {
            "schema": PLAN_SCHEMA,
            "run_label": self.run_label,
            "workflow_id": self.workflow_id,
            "workflow_scope": self.workflow_scope,
            "repo": str(self.repo),
            "palette_commit": self.palette_commit,
            "registry": str(self.registry),
            "run_root": str(self.run_root),
            "target_count": len(self.targets),
            "targets": list(self.target_plans),
            "models": {
                name: binding.to_json() for name, binding in self.model_bindings.items()
            },
            "max_active_targets": self.max_active_targets,
            "cleanup_nrs_after_success": self.cleanup_nrs_after_success,
            "resume_existing_detections": self.resume_existing_detections,
            "encoded_mask_packages": self.encoded_mask_packages,
            "subject_mask_publication_profile": self.subject_mask_publication_profile,
            "keypoint_publication_profile": self.keypoint_publication_profile,
            "keypoint_contracts": {
                "pose_schema_binding": (
                    dict(self.keypoint_pose_schema_binding)
                    if self.keypoint_pose_schema_binding is not None
                    else None
                ),
                "preprocessing": (
                    dict(self.keypoint_preprocessing_manifest)
                    if self.keypoint_preprocessing_manifest is not None
                    else None
                ),
                "model_input_contract": (
                    dict(self.keypoint_model_input_contract)
                    if self.keypoint_model_input_contract is not None
                    else None
                ),
                "model_input_runtime": (
                    dict(self.keypoint_model_input_runtime)
                    if self.keypoint_model_input_runtime is not None
                    else None
                ),
            },
            "registered_dish_geometry": {
                "gate_requirement": self.registered_gate_requirement,
                "gate_run": self.registered_gate_run,
                "selection_policy_id": self.selection_policy_id,
            },
            "scheduler_concurrency": {
                "detect_array": self.detect_array_concurrency,
                "gpu_array_per_stage": self.gpu_array_concurrency,
                "cache_array": self.cache_array_concurrency,
                "mask_package_array": self.mask_package_array_concurrency,
                "detect_refine_bundle": self.detect_refine_bundle_concurrency,
            },
            "lsf_workflow": self.lsf_workflow.to_json(),
        }


SUBJECT_MASK_BUNDLE_ACTIVATION_MODULE = (
    "fisheye.cluster.subject_masks.activate_recording_bundle"
)
DIRECT_HYBRID_TERMINAL_MODULE = (
    "fisheye.utils.materialize_clipped_keypoint_direct_hybrid_terminal"
)


def load_target_manifest(path: Path) -> tuple[CampaignTarget, ...]:
    payload = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    if payload.get("schema") != TARGET_MANIFEST_SCHEMA:
        raise ValueError(f"Target manifest schema must be {TARGET_MANIFEST_SCHEMA!r}.")
    rows = payload.get("targets")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Target manifest requires a non-empty targets list.")
    targets: list[CampaignTarget] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Target row {index} is not an object.")
        recording_id = str(row.get("recording_id") or "").strip()
        recording_dir = Path(str(row.get("recording_dir") or "")).expanduser().resolve()
        analysis_zarr = Path(str(row.get("analysis_zarr") or "")).expanduser().resolve()
        target_id = safe_component(
            str(row.get("target_id") or recording_dir.name),
            default=f"target_{index:03d}",
            max_length=80,
        )
        if not recording_id:
            raise ValueError(f"Target {target_id!r} has no recording_id.")
        raw_expected_subject_count = row.get("expected_subject_count")
        expected_subject_count = int(
            1 if raw_expected_subject_count is None else raw_expected_subject_count
        )
        if expected_subject_count <= 0:
            raise ValueError(
                f"Target {target_id!r} expected_subject_count must be positive."
            )
        if not (analysis_zarr / "zarr.json").is_file():
            raise FileNotFoundError(
                f"Target {target_id!r} is not a Zarr v3 root: {analysis_zarr}"
            )
        target = CampaignTarget(
            target_id=target_id,
            recording_id=recording_id,
            recording_dir=recording_dir,
            analysis_zarr=analysis_zarr,
            expected_subject_count=expected_subject_count,
            finalized_refined_detect_run=(
                str(row.get("finalized_refined_detect_run") or "").strip() or None
            ),
        )
        # Layout-neutral: legacy root indexes and current derived indexes both
        # resolve through the acquisition record; refuses missing/conflicts.
        # The verified result travels with the target for this process.
        targets.append(
            replace(
                target,
                indexes=resolve_clipped_recording_indexes(
                    target, recording_dir=recording_dir
                ),
            )
        )
    if len({target.target_id for target in targets}) != len(targets):
        raise ValueError("Target ids must be unique.")
    if len({target.analysis_zarr for target in targets}) != len(targets):
        raise ValueError("Analysis Zarr targets must be unique.")
    return tuple(targets)


def _verify_binding(binding: ModelBinding) -> None:
    verification = verify_deployment_artifact_content(
        {"model_path": str(binding.path), "model_sha256": binding.sha256},
        artifact="model",
        role=f"{binding.task}_deployment_model",
    )
    if verification.status != "match":
        raise ValueError(
            f"Registered {binding.task} model is not content-pinned: "
            f"{json.dumps(verification.to_dict(), sort_keys=True)}"
        )


def _resolve_pose_schema_binding_document(
    *, registry_path: Path, binding: ModelBinding
) -> dict[str, Any]:
    if binding.task != "pose":
        raise ValueError("Pose schema binding requires the selected pose model.")
    registry = Registry(registry_path.expanduser().resolve())
    try:
        return resolve_registered_pose_model_schema_binding(
            registry,
            run_id=binding.run_id,
            expected_set_id=binding.set_id,
            expected_model_path=str(binding.path),
            expected_model_sha256=binding.sha256,
        )
    finally:
        registry.close()


def _strict_clipped_keypoint_preprocessing_manifest(
    runtime: PoseModelInputRuntimePlan,
) -> dict[str, Any]:
    transform = runtime.transform
    return KeypointPreprocessingReference(
        profile_id="yolo_pose_crop_work_package_v1",
        profile_version=1,
        input_mode="crop_pixel_work_package",
        document={
            "clip_source_contract": {
                "coordinate_contract_mode": "legacy_noncanonical",
                "input_mode_effective": runtime.input_mode,
                "model_input_transform": transform.to_attrs(),
            },
            "source_pixel_profile": "crop_pixel_work_package_v1",
            "source_pixel_dtype": "uint8",
            "source_pixel_channels": "grayscale",
            "model_input_mode": runtime.input_mode,
            "model_input_transform": transform.to_attrs(),
            "network_input_size": runtime.network_imgsz,
            "model_input_stride": runtime.model_stride,
            "model_input_contract": runtime.to_json(),
            "confidence_threshold": 0.25,
            "iou_threshold": 0.5,
            "max_detections_per_roi": 1,
        },
    ).as_manifest()


def _resolve_ranked_binding(
    *,
    registry_path: Path,
    target: CampaignTarget,
    task: str,
    set_id: str,
    run_id: str,
) -> ModelBinding:
    registry = Registry(registry_path)
    try:
        resolved_id = resolve_recording_id(
            registry,
            recording_id=target.recording_id,
            recording_dir=target.recording_dir,
        )
        profile = load_target_profile(registry, resolved_id)
        candidates = load_candidates(
            registry,
            target=profile,
            task=task,
            set_id_filter=set_id,
            include_non_success=False,
        )
        exact = [candidate for candidate in candidates if candidate.run_id == run_id]
    finally:
        registry.close()
    if len(exact) != 1:
        raise ValueError(
            f"Expected one successful {task} model for set {set_id!r}, run {run_id!r}; "
            f"found {len(exact)} for {target.recording_id!r}."
        )
    candidate = exact[0]
    if not candidate.model_sha256:
        raise ValueError(f"Registered {task} model {run_id!r} has no model_sha256.")
    binding = ModelBinding(
        task=task,
        set_id=candidate.set_id,
        run_id=candidate.run_id,
        path=Path(candidate.model_path).expanduser().resolve(),
        sha256=candidate.model_sha256,
    )
    _verify_binding(binding)
    return binding


def resolve_detection_model_binding(
    *,
    registry_path: Path,
    target: CampaignTarget,
    set_id: str,
    run_id: str,
) -> ModelBinding:
    """Resolve and content-verify one exact registered detection model."""

    return _resolve_ranked_binding(
        registry_path=registry_path,
        target=target,
        task="detect",
        set_id=set_id,
        run_id=run_id,
    )


def _resolve_subject_binding(
    *,
    registry_path: Path,
    set_id: str,
    run_id: str,
    coverage_class: str,
    component_coverage_key: str,
    label_schema_id: str,
) -> ModelBinding:
    registry = Registry(registry_path)
    try:
        candidates = load_subject_mask_model_candidates(
            registry,
            set_id=set_id,
            run_id=run_id,
            coverage_class=coverage_class,
            component_coverage_key=component_coverage_key,
            label_schema_id=label_schema_id,
            include_non_success=False,
            require_existing_path=True,
        )
    finally:
        registry.close()
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one successful subject-mask model for set {set_id!r}, "
            f"run {run_id!r}; found {len(candidates)}."
        )
    candidate = candidates[0]
    if not candidate.model_sha256:
        raise ValueError(
            f"Registered subject-mask model {run_id!r} has no model_sha256."
        )
    binding = ModelBinding(
        task="subject_masks",
        set_id=str(candidate.set_id),
        run_id=candidate.run_id,
        path=Path(candidate.model_path).expanduser().resolve(),
        sha256=candidate.model_sha256,
    )
    _verify_binding(binding)
    return binding


def _assert_same_binding(name: str, bindings: Sequence[ModelBinding]) -> ModelBinding:
    if not bindings:
        raise ValueError(f"No {name} model bindings were resolved.")
    identities = {
        (item.set_id, item.run_id, item.path, item.sha256) for item in bindings
    }
    if len(identities) != 1:
        raise ValueError(
            f"The target cohort does not resolve one common {name} model: {identities}"
        )
    return bindings[0]


def _refuse_output_collisions(
    target_plan: Mapping[str, Any],
    *,
    workflow_scope: str,
    allow_existing_detections: bool = False,
) -> None:
    zarr = Path(str(target_plan["analysis_zarr"]))
    outputs: list[Path] = []
    if workflow_scope == WORKFLOW_SCOPE_DOWNSTREAM:
        chain = target_plan.get("canonical_keypoint_chain")
        if isinstance(chain, Mapping):
            runs = chain["runs"]
            outputs.extend(
                [
                    zarr / "keypoints_runs" / str(runs["raw"]),
                    zarr / "keypoint_quality_runs" / str(runs["quality"]),
                    zarr / "refined_keypoints_runs" / str(runs["refined"]),
                    zarr / "analysis" / "body_frame_runs" / str(runs["body_frame"]),
                    zarr / "keypoints_runs" / str(runs["successor"]),
                    Path(str(chain["terminal_output"])),
                ]
            )
        for clip in target_plan["clips"]:
            outputs.extend(
                [
                    zarr / "keypoint_shard_runs" / str(clip["keypoint_shard_run"]),
                    zarr
                    / "subject_mask_shard_runs"
                    / str(clip["subject_mask_shard_run"]),
                ]
            )
        outputs.extend(
            [
                zarr / "crop_runs" / str(target_plan["hybrid_crop_run"]),
                zarr / "crop_runs" / str(target_plan["geometry_crop_run"]),
                zarr / "keypoints_runs" / str(target_plan["keypoint_run"]),
                zarr / "subject_mask_runs" / str(target_plan["subject_mask_run"]),
                zarr
                / "refined_subject_masks_runs"
                / str(target_plan["refined_subject_mask_run"]),
                zarr
                / "subject_mask_quality_runs"
                / str(target_plan["subject_mask_quality_run"]),
                zarr
                / "subject_mask_cache_runs"
                / str(target_plan["subject_mask_cache_run"]),
                zarr
                / "subject_mask_bundle_runs"
                / str(target_plan["subject_mask_bundle_id"]),
                Path(str(target_plan["hybrid_supplemental_manifest"])),
                Path(str(target_plan["package_dir"])),
            ]
        )
        collisions = [path for path in outputs if path.exists()]
        if collisions:
            raise FileExistsError(
                "Planned immutable outputs already exist: "
                + ", ".join(str(path) for path in collisions)
            )
        return
    for clip in target_plan["clips"]:
        if not allow_existing_detections:
            outputs.append(zarr / str(clip["detect_group_path"]))
        if not target_plan.get("canonical_refined_run_id"):
            outputs.append(zarr / str(clip["refined_detect_group_path"]))
    outputs.extend(
        [
            zarr
            / "experiment_index"
            / "finalized_runs"
            / str(target_plan["collection_id"]),
            zarr
            / "detect_collection_sources"
            / str(target_plan["detect_quality_source_run"]),
            zarr / "detect_quality_runs" / str(target_plan["detect_quality_run"]),
        ]
    )
    canonical_run = str(target_plan.get("native_canonical_run_id") or "")
    if canonical_run:
        outputs.append(zarr / "detect_runs" / canonical_run)
    canonical_refined_run = str(target_plan.get("canonical_refined_run_id") or "")
    if canonical_refined_run:
        outputs.append(zarr / "refined_detect_runs" / canonical_refined_run)
    planned_gate_group = str(
        target_plan.get("planned_registered_gate_group_path") or ""
    )
    if planned_gate_group:
        outputs.append(zarr / planned_gate_group)
    if workflow_scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_KEYPOINTS}:
        for clip in target_plan["clips"]:
            outputs.append(
                zarr / "keypoint_shard_runs" / str(clip["keypoint_shard_run"])
            )
            if workflow_scope == WORKFLOW_SCOPE_FULL:
                outputs.extend(
                    (
                        zarr / "crop_runs" / str(clip["proxy_crop_run"]),
                        zarr
                        / "subject_mask_shard_runs"
                        / str(clip["subject_mask_shard_run"]),
                    )
                )
        outputs.extend(
            [
                Path(str(target_plan["cache_dir"])),
                Path(str(target_plan["package_dir"])),
            ]
        )
        strict_bundle = str(target_plan.get("strict_storage_bundle_root") or "")
        if strict_bundle:
            outputs.append(Path(strict_bundle))
    if workflow_scope == WORKFLOW_SCOPE_KEYPOINTS:
        canonical_crop_run = str(target_plan.get("canonical_crop_run") or "")
        if not canonical_crop_run:
            raise ValueError("Canonical keypoint planning requires a crop-v2 run id.")
        outputs.append(zarr / "crop_runs" / canonical_crop_run)
    if workflow_scope == WORKFLOW_SCOPE_FULL:
        outputs.extend(
            [
                zarr / "crop_runs" / str(target_plan["merged_proxy_crop_run"]),
                zarr / "crop_runs" / str(target_plan["geometry_crop_run"]),
                zarr / "keypoints_runs" / str(target_plan["keypoint_run"]),
                zarr / "subject_mask_runs" / str(target_plan["subject_mask_run"]),
                zarr
                / "refined_subject_masks_runs"
                / str(target_plan["refined_subject_mask_draft_run"]),
                zarr
                / "refined_subject_masks_runs"
                / str(target_plan["refined_subject_mask_run"]),
                zarr
                / "subject_mask_quality_runs"
                / str(target_plan["subject_mask_quality_run"]),
                zarr
                / "subject_mask_cache_runs"
                / str(target_plan["subject_mask_cache_run"]),
                zarr
                / "subject_mask_bundle_runs"
                / str(target_plan["subject_mask_bundle_id"]),
            ]
        )
    collisions = [path for path in outputs if path.exists()]
    if collisions:
        raise FileExistsError(
            "Planned immutable outputs already exist: "
            + ", ".join(str(path) for path in collisions)
        )


def _planned_crop_row_count(clips: Sequence[Mapping[str, Any]]) -> int:
    """Require clip row intervals to form one exact recording-row partition."""

    expected_start = 0
    for position, clip in enumerate(clips):
        clip_id = str(clip.get("clip_id") or f"clip[{position}]")
        row_start = int(clip["crop_row_start"])
        row_stop = int(clip["crop_row_stop"])
        if row_stop < row_start:
            raise ValueError(
                f"Clip {clip_id!r} has reversed crop row interval "
                f"[{row_start}, {row_stop})."
            )
        if row_start != expected_start:
            raise ValueError(
                "Clip crop row intervals must be contiguous, non-overlapping, and "
                f"recording-ordered; clip {clip_id!r} starts at {row_start}, "
                f"expected {expected_start}."
            )
        expected_start = row_stop
    return expected_start


def target_recording_indexes(target: CampaignTarget) -> ClippedRecordingIndexes:
    """Return the target's index resolution, resolving once if not carried."""

    indexes = target.indexes
    if indexes is None:
        return resolve_clipped_recording_indexes(
            target, recording_dir=target.recording_dir
        )
    recording = target.recording_dir.expanduser().resolve()
    for path in (indexes.recording_clip_index, indexes.recording_frame_index):
        if not path.is_relative_to(recording):
            raise ValueError(
                f"Carried index resolution {path} is not inside {recording}."
            )
    return indexes


def _read_strict_json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def _clipped_layout_work_units(
    target: CampaignTarget,
    *,
    camera_serial: str,
    clip_index_path: Path,
) -> list[dict[str, Any]]:
    payload = _read_strict_json(clip_index_path)
    raw_rows = payload.get("rows") if isinstance(payload, Mapping) else None
    if not isinstance(raw_rows, list):
        raise ValueError("recording_clip_index.json has no rows array.")
    work_units: list[dict[str, Any]] = []
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            continue
        if str(raw.get("camera_serial") or "").strip() != str(camera_serial):
            continue
        clip_index = int(raw.get("clip_index", -1))
        clip_id = str(raw.get("clip_id") or f"clip_{clip_index:06d}")
        video_value = raw.get("video_path") or raw.get("video")
        video_path = Path(str(video_value or "")).expanduser()
        if not video_path.is_absolute():
            video_path = target.recording_dir / video_path
        video_path = video_path.resolve()
        if clip_index < 0 or not video_path.is_file():
            raise ValueError(f"Invalid clipped work unit {clip_id!r}.")
        work_units.append(
            {
                "work_unit_id": f"{target.recording_id}_{clip_id}_cam{camera_serial}",
                "clip_id": clip_id,
                "clip_index": clip_index,
                "camera_serial": str(camera_serial),
                "frame_count": int(raw.get("frame_count")),
                "source": {"video_path": str(video_path)},
            }
        )
    work_units.sort(key=lambda unit: int(unit["clip_index"]))
    if not work_units:
        raise ValueError(f"No clipped work units found for camera {camera_serial}.")
    return work_units


def _refined_clip_crop_row_intervals(
    *,
    target: CampaignTarget,
    refined_run_name: str,
    frame_intervals: Mapping[tuple[int, str], tuple[int, int]],
) -> dict[tuple[int, str], tuple[int, int]]:
    bound = bind_refined_detection_crop_source(
        target.analysis_zarr,
        run_id=refined_run_name,
        allow_selector_ineligible_benchmark=True,
    )
    attrs = bound.run_group.attrs
    gate = attrs.get("registered_detection_gate")
    if (
        bound.run_id != refined_run_name
        or attrs.get("status") != "complete"
        or attrs.get("finalized_recording_authority") is not True
        or attrs.get("immutable_snapshot") is not True
        or attrs.get("registered_detection_gate_requirement") != "required"
        or not isinstance(gate, Mapping)
        or gate.get("status") != "applied"
        or gate.get("applied") is not True
        or gate.get("ordered_instance_key_coverage_exact") is not True
    ):
        raise ValueError(
            f"refined_detect_runs/{refined_run_name} is not a complete gated "
            "immutable recording authority."
        )
    instances = bound.instances_group
    frames = np.asarray(instances["frame_indices"][:], dtype=np.int64).reshape(-1)
    acquisition_frames = np.asarray(
        instances["source_acquisition_frame_index"][:], dtype=np.int64
    ).reshape(-1)
    if not np.array_equal(frames, acquisition_frames):
        raise ValueError(
            "Finalized refined rows disagree with acquisition-frame identity."
        )
    if frames.size and np.any(frames[1:] < frames[:-1]):
        raise ValueError("Finalized refined detection rows are not recording ordered.")
    intervals: dict[tuple[int, str], tuple[int, int]] = {}
    cursor = 0
    for key, (frame_start, frame_stop) in sorted(
        frame_intervals.items(), key=lambda item: item[1][0]
    ):
        row_start = int(np.searchsorted(frames, int(frame_start), side="left"))
        row_stop = int(np.searchsorted(frames, int(frame_stop), side="left"))
        if row_start != cursor:
            raise ValueError("Refined detection clip partitions are not contiguous.")
        intervals[key] = (row_start, row_stop)
        cursor = row_stop
    if cursor != int(frames.shape[0]):
        raise ValueError(
            "Refined detection rows extend outside clipped frame intervals."
        )
    return intervals


def _active_arena_geometry_selection(analysis_zarr: Path) -> str:
    parent = analysis_zarr / "analysis" / "arena_geometry_selection"
    metadata = _read_strict_json(parent / "zarr.json")
    attrs = metadata.get("attributes")
    if not isinstance(attrs, Mapping):
        raise ValueError("Arena geometry selection parent has no attributes.")
    latest = str(attrs.get("latest") or "").strip()
    latest_complete = str(attrs.get("latest_complete") or "").strip()
    if not latest or latest != latest_complete:
        raise ValueError(
            "Required registered geometry needs one active complete selection."
        )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", latest):
        raise ValueError("Active arena geometry selection has an unsafe run name.")
    run_metadata = _read_strict_json(parent / latest / "zarr.json")
    run_attrs = run_metadata.get("attributes")
    if not isinstance(run_attrs, Mapping):
        raise ValueError("Active arena geometry selection has no attributes.")
    if run_attrs.get("schema_id") != "palette.arena_geometry_selection_run":
        raise ValueError("Active arena geometry selection has an unsupported schema.")
    if str(run_attrs.get("selection_id") or "") != latest:
        raise ValueError("Active arena geometry selection identity disagrees.")
    return latest


KEYPOINT_BUNDLE_AUTHORITY_ROOT_ATTR = "keypoint_bundle_authority"

# Sized from measurements: planned admission of 55 shards / 2.94 M rows took
# 127 s on a workstation; the 2026-08-26 four-surface finalize+import took
# about 2.5 min for the same rows.  Budgets below allow about 8.64 M rows
# (24 h at 100 FPS) with headroom; memory follows per-shard array residency.
CANONICAL_KEYPOINT_CHAIN_RESOURCES: dict[str, dict[str, Any]] = {
    "terminal": {"queue": "local", "ncores": 8, "mem_gb": 64, "walltime": "2:00"},
    "finalize": {"queue": "local", "ncores": 8, "mem_gb": 64, "walltime": "3:00"},
    "activation_plan": {"queue": "short", "ncores": 4, "mem_gb": 32, "walltime": "1:00"},
    "activation": {"queue": "short", "ncores": 4, "mem_gb": 32, "walltime": "1:00"},
    "successor": {"queue": "local", "ncores": 8, "mem_gb": 64, "walltime": "2:00"},
}


def _registry_crop_stream_native_shape(
    registry_path: Path, *, recording_id: str
) -> tuple[int, int] | None:
    """Return the registered acquisition crop stream's (H, W), if declared."""

    if not registry_path.is_file():
        return None
    registry = Registry(registry_path)
    try:
        rows = registry.query_acquisition_video_streams_current(
            recording_id=recording_id,
            output_kind="crop",
            availability_status="ok",
        )
    finally:
        registry.close()
    shapes = {
        (int(row["height"]), int(row["width"]))
        for row in rows
        if row["height"] is not None and row["width"] is not None
    }
    if not shapes:
        return None
    if len(shapes) != 1:
        raise ValueError(
            f"Recording {recording_id!r} registers acquisition crop streams with "
            f"different shapes: {sorted(shapes)!r}."
        )
    shape = shapes.pop()
    if min(shape) <= 0:
        raise ValueError(f"Registered crop stream shape is invalid: {shape!r}.")
    return shape


def _resolve_hybrid_native_shape(
    *,
    explicit_shape: tuple[int, int] | None,
    registered_shapes: Mapping[str, tuple[int, int] | None],
) -> tuple[tuple[int, int], str]:
    """One native ROI shape for the plan; the explicit flag must agree."""

    registered = {shape for shape in registered_shapes.values() if shape is not None}
    if len(registered) > 1:
        raise ValueError(
            "Targets register different acquisition crop shapes; plan them "
            f"separately: {dict(registered_shapes)!r}."
        )
    missing = sorted(name for name, shape in registered_shapes.items() if shape is None)
    if registered:
        shape = registered.pop()
        if explicit_shape is not None and explicit_shape != shape:
            raise ValueError(
                f"--hybrid-crop-native-shape {list(explicit_shape)!r} disagrees with "
                f"the registered acquisition crop stream {list(shape)!r}."
            )
        if missing and explicit_shape is None:
            raise ValueError(
                "Some targets register no acquisition crop stream shape: "
                + ", ".join(missing)
            )
        return shape, (
            "registry_crop_stream"
            if not missing
            else "registry_crop_stream_and_explicit_override"
        )
    if explicit_shape is None:
        raise ValueError(
            "Canonical keypoints from the hybrid provider need the hybrid crop's "
            "native ROI shape: none is registered for these recordings, so pass "
            "--hybrid-crop-native-shape H W."
        )
    return explicit_shape, "explicit_override"


def _active_keypoint_bundle_authority(analysis_zarr: Path) -> Mapping[str, Any] | None:
    metadata = json.loads((analysis_zarr / "zarr.json").read_text(encoding="utf-8"))
    attrs = metadata.get("attributes") if isinstance(metadata, Mapping) else None
    value = attrs.get(KEYPOINT_BUNDLE_AUTHORITY_ROOT_ATTR) if isinstance(attrs, Mapping) else None
    return value if isinstance(value, Mapping) else None


def _canonical_keypoint_chain_plan(
    *,
    target: CampaignTarget,
    target_safe: str,
    target_label: str,
    run_root: Path,
    recording_identity: str,
    keypoint_model_path: Path,
    native_roi_shape_hw: tuple[int, int],
    native_shape_source: str,
    replace_active_keypoint_bundle: bool,
) -> dict[str, Any]:
    """Names, receipts and resources of one target's canonical keypoint chain.

    ``activate_keypoint_v2_bundle`` replaces an active keypoint bundle by
    design (its plan records the prior authority and the apply refuses a
    stale plan).  The planner makes that replacement explicit instead of
    letting a re-processing plan reach it implicitly.
    """

    prior = _active_keypoint_bundle_authority(target.analysis_zarr)
    if prior is not None and not replace_active_keypoint_bundle:
        members = prior.get("members") if isinstance(prior, Mapping) else None
        refined = members.get("refined_keypoints") if isinstance(members, Mapping) else None
        raise ValueError(
            f"Target {target.target_id!r} already has an active keypoint bundle "
            f"(refined member {refined.get('run_id') if isinstance(refined, Mapping) else None!r}); "
            "pass --replace-active-keypoint-bundle to replace it."
        )
    receipts_dir = run_root / "receipts"
    return {
        "runs": {
            "raw": f"keypoints_v2_{target_label}",
            "quality": f"keypoint_quality_v1_{target_label}",
            "refined": f"refined_keypoints_v2_{target_label}",
            "body_frame": f"body_frame_v1_{target_label}",
            "successor": f"keypoints_coordinate_successor_{target_label}",
        },
        "terminal_run_id": f"direct_hybrid_terminal_{target_safe}",
        "terminal_output": str(run_root / "keypoint_terminals" / f"{target_safe}.zarr"),
        "pose_binding_path": str(run_root / "contracts" / "keypoint_pose_schema_binding.json"),
        "keypoint_model_path": str(keypoint_model_path),
        "native_roi_shape_hw": [int(native_roi_shape_hw[0]), int(native_roi_shape_hw[1])],
        "native_roi_shape_source": native_shape_source,
        "recording_identity": recording_identity,
        "refined_lineage_id": str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"palette:refined-lineage:{target.recording_id}")
        ),
        "refined_snapshot_id": str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"palette:refined-snapshot:{target.recording_id}:"
                f"refined_keypoints_v2_{target_label}",
            )
        ),
        "prior_keypoint_bundle_active": prior is not None,
        "replace_active_keypoint_bundle": bool(replace_active_keypoint_bundle),
        "receipts": {
            "pose_runtime_check": str(
                receipts_dir / f"pose_runtime_contract_check_{target_safe}.json"
            ),
            "admission": str(receipts_dir / f"keypoint_direct_hybrid_admission_{target_safe}.json"),
            "terminal": str(receipts_dir / f"keypoint_direct_hybrid_terminal_{target_safe}.json"),
            "finalize": str(receipts_dir / f"keypoint_v2_finalize_{target_safe}.json"),
            "activation_plan": str(
                receipts_dir / f"keypoint_bundle_activation_plan_{target_safe}.json"
            ),
            "activation": str(receipts_dir / f"keypoint_bundle_activation_{target_safe}.json"),
            "successor": str(receipts_dir / f"keypoint_coordinate_successor_{target_safe}.json"),
        },
        "job_keys": {
            "pose_runtime_check": f"pose_runtime_contract_check:{target_safe}",
            "terminal": f"keypoint_direct_hybrid_terminal:{target_safe}",
            "finalize": f"keypoint_v2_finalize:{target_safe}",
            "activation_plan": f"keypoint_bundle_activation_plan:{target_safe}",
            "activation": f"keypoint_bundle_activation:{target_safe}",
            "successor": f"keypoint_coordinate_successor:{target_safe}",
        },
        "resources": {
            name: dict(value) for name, value in CANONICAL_KEYPOINT_CHAIN_RESOURCES.items()
        },
        "registry_access": "none",
    }

def _canonical_keypoint_chain_jobs(
    *,
    workflow_id: str,
    repo: Path,
    run_root: Path,
    target: CampaignTarget,
    target_safe: str,
    chain: Mapping[str, Any],
    geometry_crop_run: str,
    hybrid_crop_run: str,
    clips: Sequence[Mapping[str, Any]],
    upstream_job_key: str,
) -> list[LsfJob]:
    """Render the canonical keypoint chain for hybrid-provider clipped plans.

    Planned direct-hybrid terminal -> maintained strict finalizer (four
    selector-ineligible surfaces imported into the analysis store) ->
    keypoint-bundle activation plan -> apply of that exact plan -> coordinate
    successor.  Every command is an existing CLI; no job opens the registry.
    """

    runs = chain["runs"]
    receipts = chain["receipts"]
    terminal_output = Path(str(chain["terminal_output"]))
    keys = chain["job_keys"]
    chain_resources = {
        name: LsfResources(**value) for name, value in chain["resources"].items()
    }
    terminal_command: list[str] = [
        "scripts/py",
        "-m",
        DIRECT_HYBRID_TERMINAL_MODULE,
        "--target-id",
        target_safe,
        "--terminal-run-id",
        str(chain["terminal_run_id"]),
        "--terminal-output",
        str(terminal_output),
        "--result-json",
        str(receipts["terminal"]),
        "--analysis-zarr",
        str(target.analysis_zarr),
        "--geometry-crop-run",
        geometry_crop_run,
        "--pose-binding",
        str(chain["pose_binding_path"]),
        "--admission-json",
        str(receipts["admission"]),
        "--plan-id",
        workflow_id,
        "--expected-native-roi-shape",
        str(int(chain["native_roi_shape_hw"][0])),
        str(int(chain["native_roi_shape_hw"][1])),
    ]
    for clip in clips:
        terminal_command.extend(["--source-shard-run", str(clip["keypoint_shard_run"])])
    member_flags = (
        "--crop-run",
        geometry_crop_run,
        "--raw-run",
        str(runs["raw"]),
        "--quality-run",
        str(runs["quality"]),
        "--refined-run",
        str(runs["refined"]),
        "--body-frame-run",
        str(runs["body_frame"]),
    )
    finalize_command = (
        "scripts/py",
        "-m",
        "fisheye.utils.finalize_whole_recording_keypoint_v2",
        "--analysis-zarr",
        str(target.analysis_zarr),
        *member_flags,
        "--terminal-crop-run",
        hybrid_crop_run,
        "--terminal-artifact",
        str(terminal_output),
        "--recording-identity",
        str(chain["recording_identity"]),
        "--refined-lineage-id",
        str(chain["refined_lineage_id"]),
        "--refined-snapshot-id",
        str(chain["refined_snapshot_id"]),
        "--scratch-root",
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        f"palette_keypoint_v2_{target_safe}",
        "--result-json",
        str(receipts["finalize"]),
        "--copy-backend",
        "rsync",
    )
    activation_base = (
        "scripts/py",
        "-m",
        "fisheye.utils.activate_keypoint_v2_bundle",
        str(target.analysis_zarr),
        *member_flags,
    )
    plan_command = (
        *activation_base,
        "--result-json",
        str(receipts["activation_plan"]),
    )
    apply_command = (
        *activation_base,
        "--result-json",
        str(receipts["activation"]),
        "--apply",
        "--reviewed-plan",
        str(receipts["activation_plan"]),
    )
    successor_command = (
        "scripts/py",
        "-m",
        "fisheye.utils.publish_keypoint_coordinate_successor",
        "--analysis-zarr",
        str(target.analysis_zarr),
        "--source-run",
        str(runs["raw"]),
        "--successor-run",
        str(runs["successor"]),
        "--keypoint-model-path",
        str(chain["keypoint_model_path"]),
        "--result-json",
        str(receipts["successor"]),
        "--apply",
    )
    zarr_root = target.analysis_zarr
    specs = (
        (
            "terminal",
            "keypoint_direct_hybrid_terminal",
            terminal_command,
            (upstream_job_key,),
            (terminal_output / "terminal_receipt.json", Path(str(receipts["terminal"]))),
        ),
        (
            "finalize",
            "keypoint_v2_finalize_import",
            finalize_command,
            (keys["terminal"],),
            (
                Path(str(receipts["finalize"])),
                zarr_root / "keypoints_runs" / str(runs["raw"]) / "zarr.json",
                zarr_root / "refined_keypoints_runs" / str(runs["refined"]) / "zarr.json",
            ),
        ),
        (
            "activation_plan",
            "keypoint_bundle_activation_plan",
            plan_command,
            (keys["finalize"],),
            (Path(str(receipts["activation_plan"])),),
        ),
        (
            "activation",
            "keypoint_bundle_activation",
            apply_command,
            (keys["activation_plan"],),
            (Path(str(receipts["activation"])),),
        ),
        (
            "successor",
            "keypoint_coordinate_successor",
            successor_command,
            (keys["activation"],),
            (
                Path(str(receipts["successor"])),
                zarr_root / "keypoints_runs" / str(runs["successor"]) / "zarr.json",
            ),
        ),
    )
    return [
        _job(
            workflow_id=workflow_id,
            repo=repo,
            run_root=run_root,
            job_key=str(keys[name]),
            stage=stage,
            command=command,
            resources=chain_resources[name],
            upstream=upstream,
            expected_outputs=outputs,
        )
        for name, stage, command, upstream, outputs in specs
    ]

@dataclass(frozen=True)
class _DownstreamTargetPipeline:
    jobs: tuple[LsfJob, ...]
    fragments: tuple[LsfWorkflowFragment, ...]
    terminal_job_key: str
    terminal_artifact_key: str


def _build_downstream_target_pipeline(
    *,
    workflow_id: str,
    repo: Path,
    repo_commit: str,
    registry_path: Path,
    run_root: Path,
    target: CampaignTarget,
    target_safe: str,
    target_payload: dict[str, Any],
    pose_binding: ModelBinding,
    subject_binding: ModelBinding,
    subject_mask_coverage_class: str,
    subject_mask_component_coverage_key: str,
    subject_mask_label_schema_id: str,
    subject_mask_publication_profile: str,
    encoded_mask_packages: bool,
    gpu_array_concurrency: int,
    mask_package_array_concurrency: int,
    keypoint_gpu_queue: str,
    subject_mask_gpu_queue: str,
    cpu: LsfResources,
    final_cpu: LsfResources,
    import_cpu: LsfResources,
    cache_gpu: LsfResources,
    upstream_job_keys: tuple[str, ...],
    required_artifacts: tuple[str, ...],
    activate_subject_mask_bundle: bool = False,
    keypoint_model_input_runtime: PoseModelInputRuntimePlan | None = None,
    eye_assignment_method: str = EYES_UNION_ASSIGNMENT_METHOD,
    subject_mask_quality_recipe: str | None = None,
) -> _DownstreamTargetPipeline:
    """Compose downstream analysis from one exact recording-level refined run."""

    if target.finalized_refined_detect_run is None:
        raise ValueError("Downstream target has no finalized refined-detection run.")
    clips = list(target_payload["clips"])
    hybrid_crop_run = str(target_payload["hybrid_crop_run"])
    geometry_crop_run = str(target_payload["geometry_crop_run"])
    keypoint_run = str(target_payload["keypoint_run"])
    subject_mask_run = str(target_payload["subject_mask_run"])
    refined_subject_mask_run = str(target_payload["refined_subject_mask_run"])
    refined_subject_mask_draft_run = str(
        target_payload["refined_subject_mask_draft_run"]
    )
    subject_mask_quality_run = str(target_payload["subject_mask_quality_run"])
    subject_mask_cache_run = str(target_payload["subject_mask_cache_run"])
    subject_mask_bundle_id = str(target_payload["subject_mask_bundle_id"])
    global_mask_grid_manifest = Path(str(target_payload["global_mask_grid_manifest"]))
    supplemental_manifest = Path(str(target_payload["hybrid_supplemental_manifest"]))
    source_run_path = f"refined_detect_runs/{target.finalized_refined_detect_run}"

    jobs: list[LsfJob] = []
    fragments: list[LsfWorkflowFragment] = []
    ledger_key = f"acquisition_crop_ledger:{target_safe}"
    ledger_report = run_root / "ledger" / f"{target_safe}.jsonl"
    ledger_job = _job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=ledger_key,
        stage="acquisition_crop_ledger",
        command=(
            "scripts/py",
            "-m",
            "fisheye.utils.backfill_acquisition_video_stream_inventory",
            str(target.recording_dir),
            "--apply",
            "--output-jsonl",
            str(ledger_report),
        ),
        resources=cpu,
        upstream=upstream_job_keys,
        expected_outputs=(ledger_report,),
    )
    jobs.append(ledger_job)
    ledger_artifact = f"acquisition_crop_ledger:{target_safe}"
    fragments.append(
        LsfWorkflowFragment(
            fragment_id=f"acquisition_crop_ledger:{target_safe}",
            jobs=(ledger_job,),
            requires=required_artifacts,
            provides=(ledger_artifact,),
            metadata={
                "module": "acquisition_crop_ledger",
                "target_id": target.target_id,
                "recording_layout": "rolling_clip_collection_v1",
                "publication_authority": "one_recording_level_canonical_ledger",
            },
        )
    )

    hybrid_key = f"hybrid_crop:{target_safe}"
    hybrid_report = run_root / "hybrid_crop" / f"{target_safe}.json"
    hybrid_job = _job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=hybrid_key,
        stage="hybrid_crop_provider",
        command=(
            "scripts/py",
            "-m",
            "fisheye.utils.build_hybrid_acquisition_offline_crop_run",
            str(target.analysis_zarr),
            "--refined-detect-run",
            target.finalized_refined_detect_run,
            "--run-name",
            hybrid_crop_run,
            "--recording-dir",
            str(target.recording_dir),
            "--supplemental-manifest-path",
            str(supplemental_manifest),
            "--decode-mode",
            "indexed",
            "--apply",
            "--output-json",
            str(hybrid_report),
        ),
        resources=cache_gpu,
        upstream=(ledger_key,),
        expected_outputs=(
            target.analysis_zarr / "crop_runs" / hybrid_crop_run / "zarr.json",
            hybrid_report,
        ),
    )
    jobs.append(hybrid_job)
    hybrid_artifact = f"hybrid_crop_provider:{target_safe}"
    fragments.append(
        LsfWorkflowFragment(
            fragment_id=f"hybrid_crop_provider:{target_safe}",
            jobs=(hybrid_job,),
            requires=(ledger_artifact,),
            provides=(hybrid_artifact,),
            metadata={
                "module": "hybrid_crop_provider",
                "target_id": target.target_id,
                "source_refined_detect_run": target.finalized_refined_detect_run,
                "crop_run": hybrid_crop_run,
                "crop_authority": "one_signed_recording_level_provider",
                "selector_activation": False,
            },
        )
    )

    crop_snapshot = build_crop_snapshot_fragment(
        CropSnapshotFragmentInputs(
            workflow_id=workflow_id,
            family=FAMILY,
            target_id=target.target_id,
            analysis_zarr=target.analysis_zarr,
            repo=repo,
            run_root=run_root,
            run_id=geometry_crop_run,
            purpose="keypoints_subject_masks",
            roi_width=None,
            roi_height=None,
            camera_id=str(
                target_payload["native_detection_authority"]["camera_serial"]
            ),
            source_refined_run=target.finalized_refined_detect_run,
            registered_gate_requirement="from_source",
            geometry_origin_provider_run=hybrid_crop_run,
            roi_size_from_geometry_origin_provider=True,
            upstream_job_keys=(hybrid_key,),
            required_artifacts=(hybrid_artifact,),
        )
    )
    jobs.extend(crop_snapshot.fragment.jobs)
    fragments.append(crop_snapshot.fragment)
    geometry_crop_artifact = crop_snapshot.outputs.artifact_key

    keypoint_array_key = f"keypoints_array:{target_safe}"
    subject_mask_array_key = f"subject_masks_array:{target_safe}"
    keypoint_preflight_key = f"keypoint_finalize_preflight:{target_safe}"
    expected_target_crop_rows = _planned_crop_row_count(clips)
    keypoint_preflight_job = _job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=keypoint_preflight_key,
        stage="keypoint_finalize_preflight",
        command=(
            "scripts/py",
            "-m",
            "fisheye.utils.finalize_keypoint_shards",
            str(target.analysis_zarr),
            "--target-crop-run",
            geometry_crop_run,
            "--preflight-target-only",
            "--expected-target-row-count",
            str(expected_target_crop_rows),
            "--json",
        ),
        resources=cpu,
        upstream=(crop_snapshot.outputs.terminal_job_key,),
    )
    jobs.append(keypoint_preflight_job)
    keypoint_array_upstream: tuple[str, ...] = (keypoint_preflight_key,)
    pose_runtime_check_job: LsfJob | None = None
    canonical_chain = target_payload.get("canonical_keypoint_chain")
    if canonical_chain is not None:
        # The pose input is planned from the contract, so the worker runtime
        # must be one the contract approves.  Same check as the whole-
        # recording terminal, run in the worker environment before any pose.
        assert keypoint_model_input_runtime is not None
        check_key = str(canonical_chain["job_keys"]["pose_runtime_check"])
        check_receipt = Path(str(canonical_chain["receipts"]["pose_runtime_check"]))
        native = canonical_chain["native_roi_shape_hw"]
        pose_runtime_check_job = _job(
            workflow_id=workflow_id,
            repo=repo,
            run_root=run_root,
            job_key=check_key,
            stage="pose_runtime_contract_check",
            command=(
                "scripts/py",
                "-m",
                "fisheye.utils.check_pose_runtime_contract",
                "--contract",
                str(run_root / "contracts" / "pose_model_input_contract.json"),
                "--model-path",
                str(pose_binding.path),
                "--set-id",
                pose_binding.set_id,
                "--run-id",
                pose_binding.run_id,
                "--model-sha256",
                pose_binding.sha256,
                "--expected-payload-digest",
                str(keypoint_model_input_runtime.contract_payload_digest),
                "--native-shape",
                str(int(native[0])),
                str(int(native[1])),
                "--imgsz",
                str(keypoint_model_input_runtime.network_imgsz),
                "--model-input-size",
                str(keypoint_model_input_runtime.transform.model_height),
                "--expected-model-stride",
                str(keypoint_model_input_runtime.model_stride),
                "--input-mode",
                keypoint_model_input_runtime.input_mode,
                "--model-input-transform",
                keypoint_model_input_runtime.transform.name,
                "--result-json",
                str(check_receipt),
            ),
            resources=cpu,
            upstream=(crop_snapshot.outputs.terminal_job_key,),
            expected_outputs=(check_receipt,),
        )
        jobs.append(pose_runtime_check_job)
        keypoint_array_upstream = (keypoint_preflight_key, check_key)
    keypoint_tasks: list[LsfExecutionTask] = []
    mask_tasks: list[LsfExecutionTask] = []
    for clip in clips:
        clip_id = str(clip["clip_id"])
        row_start = int(clip["crop_row_start"])
        row_stop = int(clip["crop_row_stop"])
        keypoint_command = [
            "scripts/py",
            "-m",
            "fisheye.utils.run_keypoints_with_registry_model",
            "--recording-dir",
            str(target.recording_dir),
            "--output",
            str(target.analysis_zarr),
            "--registry",
            str(registry_path),
            "--set-id",
            pose_binding.set_id,
            "--model-run-id",
            pose_binding.run_id,
            "--require-unique",
            "--run-name",
            str(clip["keypoint_shard_run"]),
            "--output-parent",
            "keypoint_shard_runs",
            "--coordinate-contract-mode",
            "legacy_noncanonical",
            "--crop-run",
            hybrid_crop_run,
            "--source-crop-row-start",
            str(row_start),
            "--source-crop-row-stop",
            str(row_stop),
            "--roi-cache-policy",
            "never",
            "--pose-schema",
            "traditional_v2",
            "--batch-size",
            "256",
            "--device",
            "0",
            "--keypoint-roi-shard-rows",
            "131072",
            "--keypoint-frame-shard-rows",
            "131072",
            "--progress-jsonl",
            str(run_root / "progress" / f"keypoints_{target_safe}_{clip_id}.jsonl"),
        ]
        if keypoint_model_input_runtime is not None:
            # Planned from the pose model-input contract at the hybrid crop's
            # native shape, as the canonical keypoints scope renders it.
            keypoint_command.extend(
                [
                    "--imgsz",
                    str(keypoint_model_input_runtime.network_imgsz),
                    "--model-input-size",
                    str(keypoint_model_input_runtime.transform.model_height),
                    "--expected-model-stride",
                    str(keypoint_model_input_runtime.model_stride),
                    "--input-mode",
                    keypoint_model_input_runtime.input_mode,
                    "--model-input-transform",
                    keypoint_model_input_runtime.transform.name,
                ]
            )
        keypoint_tasks.append(
            _execution_task(
                run_root=run_root,
                task_key=f"keypoints:{target_safe}:{clip_id}",
                stage="keypoints",
                command=keypoint_command,
                expected_outputs=(
                    target.analysis_zarr
                    / "keypoint_shard_runs"
                    / str(clip["keypoint_shard_run"])
                    / "zarr.json",
                ),
                array_indexed=True,
            )
        )

        mask_worker_receipt = (
            run_root / "receipts" / f"subject_masks_{target_safe}_{clip_id}.json"
        )
        mask_command = [
            "scripts/py",
            "-m",
            "fisheye.cluster.subject_masks.staged_inference",
            "--direct-crop-provider",
            "--worker-receipt-json",
            str(mask_worker_receipt),
            str(target.analysis_zarr),
            "--resolve-model-from-registry",
            "--registry",
            str(registry_path),
            "--model-set-id",
            subject_binding.set_id,
            "--model-run-id",
            subject_binding.run_id,
            "--model-coverage-class",
            subject_mask_coverage_class,
            "--model-component-coverage-key",
            subject_mask_component_coverage_key,
            "--model-label-schema-id",
            subject_mask_label_schema_id,
            "--model-require-unique",
            "--run-name",
            str(clip["subject_mask_shard_run"]),
            "--output-parent",
            "subject_mask_shard_runs",
            "--crop-run",
            hybrid_crop_run,
            "--geometry-crop-run",
            geometry_crop_run,
            "--source-crop-row-start",
            str(row_start),
            "--source-crop-row-stop",
            str(row_stop),
            "--source-collection-id",
            target.finalized_refined_detect_run,
            "--source-collection-path",
            source_run_path,
            "--source-clip-id",
            clip_id,
            "--source-clip-index",
            str(clip["clip_index"]),
            "--source-work-unit-id",
            str(clip["work_unit_id"]),
            "--roi-cache-policy",
            "never",
            "--batch-size",
            "128",
            "--device",
            "0",
            "--mask-probs-dtype",
            "uint8",
            "--mask-probs-chunk-rois",
            "32",
            "--mask-probs-shard-rois",
            "2048",
            "--no-write-masks-roi",
            "--async-output",
            "--output-queue-size",
            "2",
            "--no-progress",
            "--defer-registry-status",
        ]
        mask_tasks.append(
            _execution_task(
                run_root=run_root,
                task_key=f"subject_masks:{target_safe}:{clip_id}",
                stage="subject_mask_inference",
                command=mask_command,
                expected_outputs=(
                    target.analysis_zarr
                    / "subject_mask_shard_runs"
                    / str(clip["subject_mask_shard_run"])
                    / "zarr.json",
                    mask_worker_receipt,
                ),
                array_indexed=True,
            )
        )

    keypoint_array_job = _task_group_job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=keypoint_array_key,
        stage="keypoints",
        tasks=keypoint_tasks,
        mode=LsfExecutionMode.ARRAY,
        max_concurrent=gpu_array_concurrency,
        resources=LsfResources(
            queue=keypoint_gpu_queue,
            ncores=8,
            mem_gb=48,
            gpus=1,
            walltime="4:00",
        ),
        upstream=keypoint_array_upstream,
    )
    mask_array_job = _task_group_job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=subject_mask_array_key,
        stage="subject_mask_inference",
        tasks=mask_tasks,
        mode=LsfExecutionMode.ARRAY,
        max_concurrent=gpu_array_concurrency,
        resources=LsfResources(
            queue=subject_mask_gpu_queue,
            ncores=8,
            mem_gb=48,
            gpus=1,
            walltime="4:00",
        ),
        upstream=(crop_snapshot.outputs.terminal_job_key,),
    )
    jobs.extend((keypoint_array_job, mask_array_job))
    canonical_chain_jobs: list[LsfJob] = []
    if canonical_chain is not None:
        canonical_chain_jobs = _canonical_keypoint_chain_jobs(
            workflow_id=workflow_id,
            repo=repo,
            run_root=run_root,
            target=target,
            target_safe=target_safe,
            chain=canonical_chain,
            geometry_crop_run=geometry_crop_run,
            hybrid_crop_run=hybrid_crop_run,
            clips=clips,
            upstream_job_key=keypoint_array_key,
        )
        jobs.extend(canonical_chain_jobs)

    keypoint_finalize_key = f"keypoint_finalize:{target_safe}"
    finalize_keypoints = [
        "scripts/py",
        "-m",
        "fisheye.utils.finalize_keypoint_shards",
        str(target.analysis_zarr),
        "--target-crop-run",
        geometry_crop_run,
        "--output-run",
        keypoint_run,
        "--json",
    ]
    for clip in clips:
        finalize_keypoints.extend(["--shard-run", str(clip["keypoint_shard_run"])])
    keypoint_finalize_job = _job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=keypoint_finalize_key,
        stage="keypoint_finalize",
        command=finalize_keypoints,
        resources=final_cpu,
        upstream=(keypoint_array_key,),
        expected_outputs=(
            target.analysis_zarr / "keypoints_runs" / keypoint_run / "zarr.json",
        ),
    )
    if canonical_chain is None:
        jobs.append(keypoint_finalize_job)
        keypoint_terminal_key = keypoint_finalize_key
        keypoint_fragment_jobs = (
            keypoint_preflight_job,
            keypoint_array_job,
            keypoint_finalize_job,
        )
    else:
        # The canonical successor is the assignment keypoint authority; the
        # compatibility aggregate has no reader in this plan.
        keypoint_terminal_key = canonical_chain_jobs[-1].job_key
        assert pose_runtime_check_job is not None
        keypoint_fragment_jobs = (
            keypoint_preflight_job,
            pose_runtime_check_job,
            keypoint_array_job,
            *canonical_chain_jobs,
        )
    canonical_keypoints_artifact = f"canonical_keypoints:{target_safe}"
    raw_masks_artifact = f"raw_subject_masks:{target_safe}"
    fragments.extend(
        (
            LsfWorkflowFragment(
                fragment_id=f"keypoints:{target_safe}",
                jobs=keypoint_fragment_jobs,
                requires=(hybrid_artifact, geometry_crop_artifact),
                provides=(canonical_keypoints_artifact,),
                metadata={
                    **(
                        {
                            "canonical_keypoint_chain": dict(canonical_chain),
                            "compatibility_aggregate": False,
                        }
                        if canonical_chain is not None
                        else {}
                    ),
                    "module": "keypoints",
                    "target_id": target.target_id,
                    "work_partition": "clip_crop_row_intervals",
                    "crop_run": geometry_crop_run,
                    "geometry_crop_run": geometry_crop_run,
                    "pixel_crop_run": hybrid_crop_run,
                    "finalization_mapping_mode": "identity_rebase",
                    "expected_target_crop_rows": expected_target_crop_rows,
                    "assignment_keypoint_group": "keypoints_runs",
                    "assignment_keypoints_run": keypoint_run,
                    "keypoint_refinement_mode": "canonical_passthrough_v1",
                },
            ),
            LsfWorkflowFragment(
                fragment_id=f"subject_mask_inference:{target_safe}",
                jobs=(mask_array_job,),
                requires=(geometry_crop_artifact,),
                provides=(raw_masks_artifact,),
                metadata={
                    "module": "subject_mask_inference",
                    "target_id": target.target_id,
                    "work_partition": "clip_crop_row_intervals",
                    "crop_run": geometry_crop_run,
                    "pixel_crop_run": hybrid_crop_run,
                },
            ),
        )
    )

    mask_grid_key: str | None = None
    if encoded_mask_packages:
        mask_grid_key = f"mask_grid:{target_safe}"
        jobs.append(
            _job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=mask_grid_key,
                stage="subject_mask_global_chunk_grid",
                command=(
                    "scripts/py",
                    "-m",
                    "fisheye.utils.prepare_refined_subject_mask_chunk_grid",
                    "--zarr",
                    str(target.analysis_zarr),
                    "--crop-run",
                    geometry_crop_run,
                    "--output-manifest",
                    str(global_mask_grid_manifest),
                    "--mask-label",
                    "subject_body",
                    "--mask-label",
                    "eye_left",
                    "--mask-label",
                    "eye_right",
                    "--mask-label",
                    "swim_bladder",
                    "--dense-mask-row-chunk",
                    "128",
                    "--json",
                ),
                resources=cpu,
                upstream=(keypoint_terminal_key,),
                expected_outputs=(global_mask_grid_manifest,),
            )
        )

    package_array_key = f"mask_package_array:{target_safe}"
    package_tasks: list[LsfExecutionTask] = []
    for clip in clips:
        clip_id = str(clip["clip_id"])
        package_command = [
            "scripts/py",
            "-m",
            "fisheye.utils.finalize_subject_mask_clip_package",
            "--source-zarr",
            str(target.analysis_zarr),
            "--subject-shard-run",
            str(clip["subject_mask_shard_run"]),
            "--target-crop-run",
            geometry_crop_run,
            "--refined-run",
            str(clip["refined_mask_package_run"]),
            "--package-path",
            str(clip["package_path"]),
            "--component",
            "subject_body",
            "--component",
            "eyes_union",
            "--component",
            "swim_bladder",
            "--chunk-size",
            "256",
            "--metric-level",
            "cheap",
            "--mask-storage",
            "dense_and_bitpacked",
            "--mask-rle-validation-mode",
            "full",
            "--dense-mask-row-chunk",
            "128",
            "--execution-backend",
            "process_shards",
            "--num-workers",
            "8",
            "--postcompute-backend",
            "process_shards",
            "--postcompute-num-workers",
            "8",
            "--postcompute-chunk-size",
            "256",
            "--assignment-keypoint-group",
            "keypoints_runs",
            "--assignment-keypoints-run",
            keypoint_run,
            "--no-write-component-contours",
            "--require-production-proof",
            "--json",
            *_eye_assignment_package_args(eye_assignment_method),
        ]
        if (
            subject_mask_publication_profile
            == SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED
        ):
            package_command.extend(
                [
                    "--publication-evidence-producer-commit",
                    repo_commit,
                    "--work-unit-id",
                    str(clip["work_unit_id"]),
                    "--work-unit-index",
                    str(clip["work_unit_index"]),
                    "--source-clip-id",
                    clip_id,
                    "--source-clip-index",
                    str(clip["clip_index"]),
                    "--global-frame-start",
                    str(clip["frame_start"]),
                    "--global-frame-stop",
                    str(clip["frame_stop"]),
                    "--quality-compute-workers",
                    "4",
                    *_quality_recipe_args(subject_mask_quality_recipe),
                ]
            )
        if encoded_mask_packages:
            package_command.extend(
                [
                    "--global-mask-grid-manifest",
                    str(global_mask_grid_manifest),
                    "--encoded-mask-copy-workers",
                    "8",
                ]
            )
        package_tasks.append(
            _execution_task(
                run_root=run_root,
                task_key=f"mask_package:{target_safe}:{clip_id}",
                stage="subject_mask_refine_package",
                command=package_command,
                expected_outputs=(Path(str(clip["package_path"])),),
                array_indexed=True,
            )
        )
    package_upstream = [subject_mask_array_key, keypoint_terminal_key]
    if mask_grid_key is not None:
        package_upstream.append(mask_grid_key)
    package_array_job = _task_group_job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=package_array_key,
        stage="subject_mask_refine_package",
        tasks=package_tasks,
        mode=LsfExecutionMode.ARRAY,
        max_concurrent=mask_package_array_concurrency,
        resources=final_cpu,
        upstream=tuple(package_upstream),
    )
    jobs.append(package_array_job)

    mask_import_key = f"mask_import:{target_safe}"
    mask_import_job: LsfJob | None = None
    if subject_mask_publication_profile == SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK:
        mask_import_command = [
            "scripts/py",
            "-m",
            "fisheye.utils.import_refined_subject_mask_clip_packages",
            "--zarr",
            str(target.analysis_zarr),
            "--output-run",
            refined_subject_mask_draft_run,
            "--expected-target-crop-run",
            hybrid_crop_run,
            "--array-copy-workers",
            "8",
            "--encoded-copy-workers",
            "32",
            "--require-production-proof",
            "--json",
        ]
        for clip in clips:
            mask_import_command.extend(["--package", str(clip["package_path"])])
        mask_import_job = _job(
            workflow_id=workflow_id,
            repo=repo,
            run_root=run_root,
            job_key=mask_import_key,
            stage="subject_mask_collection_import",
            command=mask_import_command,
            resources=import_cpu,
            upstream=(package_array_key,),
            expected_outputs=(
                target.analysis_zarr
                / "refined_subject_masks_runs"
                / refined_subject_mask_draft_run
                / "zarr.json",
            ),
        )
        jobs.append(mask_import_job)
    else:
        mask_import_key = package_array_key

    mask_publish_key = f"mask_publish:{target_safe}"
    receipt_composed = (
        subject_mask_publication_profile == SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED
    )
    mask_publish_output = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "palette_subject_mask_bundle_outputs"
    )
    mask_quality_scratch = (
        f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
        "palette_subject_mask_quality"
    )
    mask_publish_command = [
        "scripts/py",
        "-m",
        (
            "fisheye.cluster.subject_masks.publish_receipt_composed_bundle"
            if receipt_composed
            else "fisheye.cluster.subject_masks.publish_recording_bundle"
        ),
        "--analysis-zarr",
        str(target.analysis_zarr),
        "--crop-run",
        geometry_crop_run,
        "--raw-run",
        subject_mask_run,
        "--refined-run",
        refined_subject_mask_run,
        "--quality-run",
        subject_mask_quality_run,
        "--cache-run",
        subject_mask_cache_run,
        "--bundle-id",
        subject_mask_bundle_id,
        "--local-output-root",
        mask_publish_output,
        "--quality-scratch-root",
        mask_quality_scratch,
        "--json",
        *_quality_recipe_args(subject_mask_quality_recipe),
    ]
    if receipt_composed:
        _extend_receipt_composed_subject_mask_publish_command(
            mask_publish_command,
            repo_commit=repo_commit,
            clips=clips,
        )
    else:
        mask_publish_command.extend(
            [
                "--draft-zarr",
                str(target.analysis_zarr),
                "--raw-draft-parent",
                "subject_mask_shard_runs",
                "--refined-draft-run",
                refined_subject_mask_draft_run,
            ]
        )
    for clip in clips:
        mask_publish_command.extend(
            ["--raw-draft-run", str(clip["subject_mask_shard_run"])]
        )
    mask_publish_job = _job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=mask_publish_key,
        stage="subject_mask_collection_publication",
        command=mask_publish_command,
        resources=import_cpu,
        upstream=(mask_import_key,),
        cleanup_paths=(mask_publish_output, mask_quality_scratch),
        expected_outputs=(
            target.analysis_zarr
            / "subject_mask_bundle_runs"
            / subject_mask_bundle_id
            / "zarr.json",
        ),
    )
    jobs.append(mask_publish_job)
    mask_fragment_jobs: list[LsfJob] = [package_array_job]
    if mask_import_job is not None:
        mask_fragment_jobs.append(mask_import_job)
    mask_fragment_jobs.append(mask_publish_job)
    refined_masks_artifact = f"refined_subject_masks:{target_safe}"
    fragments.append(
        LsfWorkflowFragment(
            fragment_id=f"subject_mask_refinement:{target_safe}",
            jobs=tuple(mask_fragment_jobs),
            requires=(raw_masks_artifact, canonical_keypoints_artifact),
            provides=(refined_masks_artifact,),
            metadata={
                "module": "subject_mask_refinement",
                "target_id": target.target_id,
                "crop_run": geometry_crop_run,
                "pixel_crop_run": hybrid_crop_run,
                "selector_activation": False,
                "assignment_keypoint_group": "keypoints_runs",
                "assignment_keypoints_run": keypoint_run,
            },
        )
    )

    validation_key = f"validate:{target_safe}"
    validation_report = run_root / "validation" / f"{target_safe}.json"
    validation_job = _job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=validation_key,
        stage="validation",
        command=(
            "scripts/py",
            "-m",
            "fisheye.cluster.clipped_inference_validate",
            "--plan",
            str(run_root / "plan.json"),
            "--target-id",
            target.target_id,
            "--output-json",
            str(validation_report),
        ),
        resources=final_cpu,
        upstream=(mask_publish_key,),
        expected_outputs=(validation_report,),
    )
    jobs.append(validation_job)
    validated_artifact = f"validated_analysis:{target_safe}"
    fragments.append(
        LsfWorkflowFragment(
            fragment_id=f"analysis_validation:{target_safe}",
            jobs=(validation_job,),
            requires=(canonical_keypoints_artifact, refined_masks_artifact),
            provides=(validated_artifact,),
            metadata={
                "module": "analysis_validation",
                "target_id": target.target_id,
                "source_refined_detect_run": target.finalized_refined_detect_run,
                "crop_run": geometry_crop_run,
                "selector_activation": False,
            },
        )
    )
    if not activate_subject_mask_bundle:
        return _DownstreamTargetPipeline(
            jobs=tuple(jobs),
            fragments=tuple(fragments),
            terminal_job_key=validation_key,
            terminal_artifact_key=validated_artifact,
        )
    # Approved: the clipped planner technically activates the bundle it just
    # published, only after independent validation passed.  The command reuses
    # activate_subject_mask_bundle unchanged and refuses to replace a
    # different active bundle.
    activation_key = f"subject_mask_bundle_activation:{target_safe}"
    activation_receipt = (
        run_root / "receipts" / f"subject_mask_bundle_activation_{target_safe}.json"
    )
    activation_job = _job(
        workflow_id=workflow_id,
        repo=repo,
        run_root=run_root,
        job_key=activation_key,
        stage="subject_mask_bundle_activation",
        command=(
            "scripts/py",
            "-m",
            SUBJECT_MASK_BUNDLE_ACTIVATION_MODULE,
            "--analysis-zarr",
            str(target.analysis_zarr),
            "--bundle-id",
            subject_mask_bundle_id,
            "--result-json",
            str(activation_receipt),
            "--apply",
            "--actor-kind",
            "planner_job",
            "--plan-id",
            workflow_id,
            "--job-key",
            activation_key,
        ),
        resources=cpu,
        upstream=(validation_key,),
        expected_outputs=(activation_receipt,),
    )
    jobs.append(activation_job)
    active_bundle_artifact = f"active_subject_mask_bundle:{target_safe}"
    fragments.append(
        LsfWorkflowFragment(
            fragment_id=f"subject_mask_bundle_activation:{target_safe}",
            jobs=(activation_job,),
            requires=(validated_artifact,),
            provides=(active_bundle_artifact,),
            metadata={
                "module": "subject_mask_bundle_activation",
                "target_id": target.target_id,
                "bundle_id": subject_mask_bundle_id,
                "selector_activation": True,
                "activation_kind": (
                    "technical_bundle_selection_not_reviewed_acceptance"
                ),
                "replaces_active_bundle": False,
            },
        )
    )
    return _DownstreamTargetPipeline(
        jobs=tuple(jobs),
        fragments=tuple(fragments),
        terminal_job_key=activation_key,
        terminal_artifact_key=active_bundle_artifact,
    )


def _artifact_backed_detection_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Make compatibility refinement consume the native artifact rows once."""

    resolved = copy.deepcopy(dict(plan))
    units = resolved.get("work_units")
    if not isinstance(units, list) or not units:
        raise ValueError("Detection plan requires non-empty work units.")
    for unit in units:
        if not isinstance(unit, dict):
            raise ValueError("Detection plan work unit is not mutable JSON data.")
        paths = unit.get("zarr_paths")
        commands = unit.get("commands")
        if not isinstance(paths, dict) or not isinstance(commands, dict):
            raise ValueError("Detection plan work unit lacks paths or commands.")
        legacy_family = str(paths.get("detect_family_path") or "")
        legacy_group = str(paths.get("detect_target_group_path") or "")
        artifact_family = str(paths.get("detection_artifact_family_path") or "")
        artifact_group = str(paths.get("detection_artifact_target_group_path") or "")
        if not all((legacy_family, legacy_group, artifact_family, artifact_group)):
            raise ValueError("Detection plan lacks artifact/compatibility paths.")
        paths["detect_family_path"] = artifact_family
        paths["detect_target_group_path"] = artifact_group
        for name in ("validate_detect", "detect_quality", "refine_detect"):
            rendered = commands.get(name)
            if isinstance(rendered, str):
                commands[name] = rendered.replace(legacy_group, artifact_group).replace(
                    legacy_family,
                    artifact_family,
                )
    resolved["raw_detection_storage_profile"] = "artifact_first_native_canonical_v1"
    resolved["compatibility_refinement_source"] = "detection_artifact_runs"
    return resolved


def _order_detection_work_units_by_recording_frame(
    *,
    target_id: str,
    work_units: Sequence[Mapping[str, Any]],
    frame_intervals: Mapping[tuple[int, str], tuple[int, int]],
) -> list[Mapping[str, Any]]:
    """Require exact indexed-unit coverage, then order units on the native timeline."""

    if not work_units:
        raise ValueError(f"Target {target_id!r} detection plan has no work units.")
    planned_keys = [
        (int(unit["clip_index"]), str(unit["clip_id"])) for unit in work_units
    ]
    if len(planned_keys) != len(set(planned_keys)):
        raise ValueError(
            f"Target {target_id!r} detection plan has duplicate "
            "(clip_index, clip_id) work units."
        )
    planned_key_set = set(planned_keys)
    frame_interval_key_set = set(frame_intervals)
    if planned_key_set != frame_interval_key_set:
        missing = sorted(frame_interval_key_set - planned_key_set)
        unexpected = sorted(planned_key_set - frame_interval_key_set)
        raise ValueError(
            f"Target {target_id!r} detection plan must exactly cover the "
            "recording frame-index work units; "
            f"missing={missing!r}, unexpected={unexpected!r}."
        )
    return sorted(
        work_units,
        key=lambda unit: frame_intervals[
            (int(unit["clip_index"]), str(unit["clip_id"]))
        ][0],
    )


def _repo_commit(repo: Path) -> str:
    commit = subprocess.run(
        ["git", "-C", str(repo.expanduser().resolve()), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    commit = commit.lower()
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("Palette repo did not resolve one full commit SHA.")
    return commit


def _validate_existing_detection_for_resume(
    *,
    target: CampaignTarget,
    workflow_id: str,
    clip: Mapping[str, Any],
    binding: ModelBinding,
) -> dict[str, Any]:
    """Fail closed unless an imported detection exactly matches the planned work unit."""

    group_path = str(clip["detect_group_path"])
    validation = validate_imported_run_group(
        zarr_path=target.analysis_zarr,
        target_group_path=group_path,
        validate_source_tarball=False,
    )
    if validation.get("status") not in {"ok", "pass"}:
        raise ValueError(
            f"Existing detection failed import validation for {clip['clip_id']}: "
            + json.dumps(validation, sort_keys=True, default=str)
        )

    metadata_path = target.analysis_zarr / group_path / "zarr.json"
    payload = _read_strict_json(metadata_path)
    attrs = payload.get("attributes") if isinstance(payload, Mapping) else None
    if not isinstance(attrs, Mapping):
        raise ValueError(
            f"Existing detection has no attributes object: {metadata_path}"
        )
    if attrs.get("palette_run_completion_status") != "complete":
        raise ValueError(f"Existing detection is not complete: {metadata_path}")
    provenance = attrs.get("run_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError(f"Existing detection has no run_provenance: {metadata_path}")
    params = provenance.get("params")
    input_run_ids = provenance.get("input_run_ids")
    clip_context = params.get("clip_context") if isinstance(params, Mapping) else None
    if not isinstance(params, Mapping) or not isinstance(input_run_ids, Mapping):
        raise ValueError(
            f"Existing detection has incomplete run provenance: {metadata_path}"
        )
    if not isinstance(clip_context, Mapping):
        raise ValueError(f"Existing detection has no clip context: {metadata_path}")

    expected = {
        "command": "fisheye.utils.run_detection_artifact",
        "params.run_name": str(clip["detect_run"]),
        "params.video_path": str(clip["video_path"]),
        "params.target_zarr": str(target.analysis_zarr),
        "params.model_path": str(binding.path),
        "params.model_sha256": binding.sha256,
        "params.model_registry_set_id": binding.set_id,
        "params.model_registry_run_id": binding.run_id,
        "params.clip_context.workflow_id": workflow_id,
        "params.clip_context.recording_id": target.recording_id,
        "params.clip_context.clip_id": str(clip["clip_id"]),
        "params.clip_context.clip_index": int(clip["clip_index"]),
        "params.clip_context.camera_serial": str(clip["camera_serial"]),
        "input_run_ids.model_registry_set_id": binding.set_id,
        "input_run_ids.model_registry_run_id": binding.run_id,
    }
    observed = {
        "command": provenance.get("command"),
        "params.run_name": params.get("run_name"),
        "params.video_path": params.get("video_path"),
        "params.target_zarr": params.get("target_zarr"),
        "params.model_path": params.get("model_path"),
        "params.model_sha256": params.get("model_sha256"),
        "params.model_registry_set_id": params.get("model_registry_set_id"),
        "params.model_registry_run_id": params.get("model_registry_run_id"),
        "params.clip_context.workflow_id": clip_context.get("workflow_id"),
        "params.clip_context.recording_id": clip_context.get("recording_id"),
        "params.clip_context.clip_id": clip_context.get("clip_id"),
        "params.clip_context.clip_index": clip_context.get("clip_index"),
        "params.clip_context.camera_serial": clip_context.get("camera_serial"),
        "input_run_ids.model_registry_set_id": input_run_ids.get(
            "model_registry_set_id"
        ),
        "input_run_ids.model_registry_run_id": input_run_ids.get(
            "model_registry_run_id"
        ),
    }
    mismatches = {
        key: {"expected": value, "observed": observed.get(key)}
        for key, value in expected.items()
        if observed.get(key) != value
    }
    artifacts = provenance.get("input_artifacts")
    matching_artifacts = (
        [
            artifact
            for artifact in artifacts
            if isinstance(artifact, Mapping)
            and artifact.get("role") == "detect_model"
            and artifact.get("path") == str(binding.path)
            and artifact.get("sha256") == binding.sha256
        ]
        if isinstance(artifacts, list)
        else []
    )
    if not matching_artifacts:
        mismatches["input_artifacts.detect_model"] = {
            "expected": {"path": str(binding.path), "sha256": binding.sha256},
            "observed": artifacts,
        }
    if mismatches:
        raise ValueError(
            f"Existing detection provenance mismatch for {clip['clip_id']}: "
            + json.dumps(mismatches, sort_keys=True, default=str)
        )

    return {
        "status": "ok",
        "clip_id": str(clip["clip_id"]),
        "target_group_path": group_path,
        "receipt_path": validation.get("receipt_path"),
        "validator_status": validation.get("status"),
        "completion_status": "complete",
        "model_sha256": binding.sha256,
    }


def build_plan(
    *,
    targets: Sequence[CampaignTarget],
    run_label: str,
    repo: Path,
    registry_path: Path,
    run_root: Path,
    detection_set_id: str | None = None,
    detection_run_id: str | None = None,
    pose_set_id: str | None = None,
    pose_run_id: str | None = None,
    pose_model_input_contract_path: Path | None = None,
    subject_mask_set_id: str | None = None,
    subject_mask_run_id: str | None = None,
    workflow_scope: str = WORKFLOW_SCOPE_FULL,
    subject_mask_coverage_class: str = "dense_all_components",
    subject_mask_component_coverage_key: str = "body+eyes+swim_bladder",
    subject_mask_label_schema_id: str = "subject_v1_union",
    cache_root: Path = DEFAULT_CACHE_ROOT,
    package_root: Path = DEFAULT_PACKAGE_ROOT,
    cache_bundle_size: int = 8,
    max_active_targets: int = 3,
    cleanup_nrs_after_success: bool = True,
    resume_existing_detections: bool = False,
    encoded_mask_packages: bool = False,
    subject_mask_publication_profile: str = (SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED),
    keypoint_publication_profile: str = STRICT_V2_KEYPOINT_PUBLICATION_PROFILE,
    detect_array_concurrency: int = 8,
    gpu_array_concurrency: int = 4,
    cache_array_concurrency: int = 2,
    mask_package_array_concurrency: int = 4,
    detect_refine_bundle_concurrency: int = 4,
    keypoint_gpu_queue: str = "gpu_t4",
    subject_mask_gpu_queue: str = "gpu_l4",
    registered_gate_requirement: str = "off",
    registered_gate_run: str | None = None,
    selection_policy_id: str = "manual_review_only_v1",
    activate_subject_mask_bundle: bool = False,
    canonical_keypoints_from_hybrid_provider: bool = False,
    hybrid_crop_native_shape_hw: tuple[int, int] | None = None,
    replace_active_keypoint_bundle: bool = False,
    eye_assignment_method: str = EYES_UNION_ASSIGNMENT_METHOD,
    subject_mask_quality_recipe: str | None = None,
) -> ClippedInferencePlan:
    if not targets:
        raise ValueError("At least one target is required.")
    scope = str(workflow_scope).strip()
    if scope not in WORKFLOW_SCOPES:
        raise ValueError(f"workflow_scope must be one of {WORKFLOW_SCOPES!r}.")
    if activate_subject_mask_bundle and scope != WORKFLOW_SCOPE_DOWNSTREAM:
        raise ValueError(
            "Subject-mask bundle activation is wired only for the downstream scope."
        )
    hybrid_native_shape: tuple[int, int] | None = None
    hybrid_native_shape_source: str | None = None
    if canonical_keypoints_from_hybrid_provider:
        if scope != WORKFLOW_SCOPE_DOWNSTREAM:
            raise ValueError(
                "Canonical keypoints from the hybrid provider are wired only for "
                "the downstream scope."
            )
        if pose_model_input_contract_path is None:
            raise ValueError(
                "Canonical keypoints from the hybrid provider require "
                "--pose-model-input-contract."
            )
        explicit_shape: tuple[int, int] | None = None
        if hybrid_crop_native_shape_hw is not None:
            if len(tuple(hybrid_crop_native_shape_hw)) != 2 or any(
                int(value) <= 0 for value in hybrid_crop_native_shape_hw
            ):
                raise ValueError(
                    "hybrid_crop_native_shape_hw must be one positive (H, W)."
                )
            explicit_shape = (
                int(hybrid_crop_native_shape_hw[0]),
                int(hybrid_crop_native_shape_hw[1]),
            )
        registered_shapes = {
            target.target_id: _registry_crop_stream_native_shape(
                registry_path.expanduser().resolve(),
                recording_id=target.recording_id,
            )
            for target in targets
        }
        hybrid_native_shape, hybrid_native_shape_source = (
            _resolve_hybrid_native_shape(
                explicit_shape=explicit_shape,
                registered_shapes=registered_shapes,
            )
        )
    elif hybrid_crop_native_shape_hw is not None:
        raise ValueError(
            "hybrid_crop_native_shape_hw applies only to canonical keypoints from "
            "the hybrid provider."
        )
    if replace_active_keypoint_bundle and hybrid_native_shape is None:
        raise ValueError(
            "replace_active_keypoint_bundle applies only to canonical keypoints "
            "from the hybrid provider."
        )
    eye_assignment_method = str(eye_assignment_method)
    if eye_assignment_method not in EYES_UNION_ASSIGNMENT_METHODS:
        raise ValueError(
            f"eye_assignment_method must be one of {EYES_UNION_ASSIGNMENT_METHODS!r}; "
            f"got {eye_assignment_method!r}."
        )
    if eye_assignment_method != EYES_UNION_ASSIGNMENT_METHOD and scope not in {
        WORKFLOW_SCOPE_FULL,
        WORKFLOW_SCOPE_DOWNSTREAM,
    }:
        raise ValueError(
            "eye_assignment_method applies only to workflow scopes that finalize "
            "subject masks (full, downstream)."
        )
    if subject_mask_quality_recipe is not None:
        resolved_quality_recipe = subject_mask_quality_recipe_by_name(
            subject_mask_quality_recipe
        )
        # Naming the default recipe explicitly renders nothing, so the plan
        # stays byte-identical to a plan made without the option.
        subject_mask_quality_recipe = (
            None
            if resolved_quality_recipe is default_subject_mask_quality_recipe()
            else resolved_quality_recipe.profile_id
        )
    if subject_mask_quality_recipe is not None:
        if scope not in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}:
            raise ValueError(
                "subject_mask_quality_recipe applies only to workflow scopes that "
                "publish subject masks (full, downstream)."
            )
    downstream_model_ids = {}
    if scope in {
        WORKFLOW_SCOPE_FULL,
        WORKFLOW_SCOPE_KEYPOINTS,
        WORKFLOW_SCOPE_DOWNSTREAM,
    }:
        downstream_model_ids.update(
            {"pose_set_id": pose_set_id, "pose_run_id": pose_run_id}
        )
    if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}:
        downstream_model_ids.update(
            {
                "subject_mask_set_id": subject_mask_set_id,
                "subject_mask_run_id": subject_mask_run_id,
            }
        )
    missing_downstream_ids = sorted(
        name
        for name, value in downstream_model_ids.items()
        if not str(value or "").strip()
    )
    if missing_downstream_ids:
        raise ValueError(
            f"{scope.capitalize()} workflow scope requires exact downstream model "
            "identifiers: "
            + ", ".join(missing_downstream_ids)
        )
    if (
        scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
        and subject_mask_publication_profile not in SUBJECT_MASK_PUBLICATION_PROFILES
    ):
        raise ValueError(
            "Unsupported subject-mask publication profile: "
            f"{subject_mask_publication_profile!r}."
        )
    if scope != WORKFLOW_SCOPE_DOWNSTREAM and (
        not str(detection_set_id or "").strip()
        or not str(detection_run_id or "").strip()
    ):
        raise ValueError(
            "Detection/full workflow scope requires exact detection model identifiers."
        )
    if scope == WORKFLOW_SCOPE_DOWNSTREAM:
        missing_runs = [
            target.target_id
            for target in targets
            if not target.finalized_refined_detect_run
        ]
        if missing_runs:
            raise ValueError(
                "Downstream workflow scope requires finalized_refined_detect_run "
                "for every target: " + ", ".join(missing_runs)
            )
        if resume_existing_detections:
            raise ValueError(
                "Downstream scope consumes an exact finalized detection run; "
                "--resume-existing-detections is not applicable."
            )
    resolved_keypoint_profile = str(keypoint_publication_profile).strip()
    if resolved_keypoint_profile not in KEYPOINT_PUBLICATION_PROFILES:
        raise ValueError(
            "Unsupported keypoint publication profile: "
            f"{resolved_keypoint_profile!r}."
        )
    if (
        scope == WORKFLOW_SCOPE_FULL
        and resolved_keypoint_profile == STRICT_V2_KEYPOINT_PUBLICATION_PROFILE
    ):
        raise ValueError(
            "Strict-v2 canonical clipped keypoint publication is not yet wired "
            "through the full subject-mask/assignment consumers. Planning fails "
            "closed instead of substituting finalize_keypoint_shards. Use "
            f"{COMPATIBILITY_KEYPOINT_SHARD_AGGREGATE_PROFILE!r} only for an "
            "explicitly noncanonical compatibility workload."
        )
    if scope == WORKFLOW_SCOPE_FULL:
        require_compatibility_keypoint_shard_aggregate(resolved_keypoint_profile)
    if (
        scope == WORKFLOW_SCOPE_KEYPOINTS
        and resolved_keypoint_profile != STRICT_V2_KEYPOINT_PUBLICATION_PROFILE
    ):
        raise ValueError(
            "The keypoints workflow scope is canonical-only and requires the "
            f"{STRICT_V2_KEYPOINT_PUBLICATION_PROFILE!r} publication profile."
        )
    if scope == WORKFLOW_SCOPE_KEYPOINTS and pose_model_input_contract_path is None:
        raise ValueError(
            "Canonical keypoint planning requires --pose-model-input-contract; "
            "crop and network extents cannot be inferred from a default."
        )
    gate_requirement = str(registered_gate_requirement).strip()
    if gate_requirement not in REGISTERED_GATE_REQUIREMENTS:
        raise ValueError(
            "registered_gate_requirement must be off, if_available, or required."
        )
    gate_run = str(registered_gate_run or "").strip() or None
    policy_id = str(selection_policy_id).strip()
    if policy_id not in {"manual_review_only_v1", "corroborated_acquisition_v1"}:
        raise ValueError("Unsupported registered geometry selection policy id.")
    concurrency_values = {
        "cache_bundle_size": cache_bundle_size,
        "max_active_targets": max_active_targets,
        "detect_array_concurrency": detect_array_concurrency,
        "gpu_array_concurrency": gpu_array_concurrency,
        "cache_array_concurrency": cache_array_concurrency,
        "mask_package_array_concurrency": mask_package_array_concurrency,
        "detect_refine_bundle_concurrency": detect_refine_bundle_concurrency,
    }
    if any(int(value) <= 0 for value in concurrency_values.values()):
        raise ValueError(
            "Workflow bundle sizes and concurrency limits must be positive: "
            f"{concurrency_values}"
        )
    for queue_name, queue_value in (
        ("keypoint_gpu_queue", keypoint_gpu_queue),
        ("subject_mask_gpu_queue", subject_mask_gpu_queue),
    ):
        if queue_value not in {"gpu_l4", "gpu_t4"}:
            raise ValueError(f"{queue_name} must be gpu_l4 or gpu_t4.")
    label = safe_component(run_label, default="clipped_inference", max_length=72)
    workflow_id = label
    repo = repo.expanduser().resolve()
    registry_path = registry_path.expanduser().resolve()
    run_root = run_root.expanduser().resolve()
    config_path = repo / "configs" / "fisheye" / "yolo_detect_config.yaml"
    refine_config = repo / "configs" / "fisheye" / "default.yaml"
    for required in (repo / "scripts" / "py", config_path, refine_config):
        if not required.exists():
            raise FileNotFoundError(required)
    repo_commit = _repo_commit(repo)
    modern_registered_pipeline = gate_requirement != "off"
    canonical_recording_pipeline = (
        scope in {WORKFLOW_SCOPE_DETECTION, WORKFLOW_SCOPE_KEYPOINTS}
        or modern_registered_pipeline
    )

    detect_bindings: list[ModelBinding] = []
    pose_bindings: list[ModelBinding] = []
    for target in targets:
        validate_registered_analysis_zarr(
            registry_path=registry_path,
            recording_id=target.recording_id,
            analysis_zarr=target.analysis_zarr,
        )
        if scope != WORKFLOW_SCOPE_DOWNSTREAM:
            detect_bindings.append(
                _resolve_ranked_binding(
                    registry_path=registry_path,
                    target=target,
                    task="detect",
                    set_id=str(detection_set_id),
                    run_id=str(detection_run_id),
                )
            )
        if scope in {
            WORKFLOW_SCOPE_FULL,
            WORKFLOW_SCOPE_KEYPOINTS,
            WORKFLOW_SCOPE_DOWNSTREAM,
        }:
            pose = resolve_pose_model_binding(
                registry_path=registry_path,
                recording_id=target.recording_id,
                recording_dir=target.recording_dir,
                set_id=str(pose_set_id),
                run_id=str(pose_run_id),
            )
            pose_binding = ModelBinding(
                task="pose",
                set_id=pose.set_id,
                run_id=pose.run_id,
                path=pose.model_path,
                sha256=pose.model_sha256,
            )
            _verify_binding(pose_binding)
            pose_bindings.append(pose_binding)
    detection_binding = (
        _assert_same_binding("detection", detect_bindings) if detect_bindings else None
    )
    pose_binding = (
        _assert_same_binding("pose", pose_bindings)
        if scope in {
            WORKFLOW_SCOPE_FULL,
            WORKFLOW_SCOPE_KEYPOINTS,
            WORKFLOW_SCOPE_DOWNSTREAM,
        }
        else None
    )
    pose_schema_binding = (
        _resolve_pose_schema_binding_document(
            registry_path=registry_path,
            binding=pose_binding,
        )
        if pose_binding is not None
        else None
    )
    model_input_contract: PoseModelInputContractBinding | None = None
    model_input_runtime: PoseModelInputRuntimePlan | None = None
    if scope == WORKFLOW_SCOPE_KEYPOINTS or hybrid_native_shape is not None:
        assert pose_binding is not None
        assert pose_model_input_contract_path is not None
        model_input_contract = load_pose_model_input_contract(
            pose_model_input_contract_path.expanduser().resolve(),
            model_path=pose_binding.path,
            expected_set_id=pose_binding.set_id,
            expected_run_id=pose_binding.run_id,
            expected_model_sha256=pose_binding.sha256,
        )
        model_input_runtime = model_input_contract.plan_for_native_shape(
            model_input_contract.training_source_shape_hw
            if hybrid_native_shape is None
            else hybrid_native_shape
        )
        model_input_runtime = replace(
            model_input_runtime,
            contract_path=(
                run_root / "contracts" / "pose_model_input_contract.json"
            ),
        )
    keypoint_preprocessing = (
        _strict_clipped_keypoint_preprocessing_manifest(model_input_runtime)
        if model_input_runtime is not None
        else None
    )
    subject_binding = (
        _resolve_subject_binding(
            registry_path=registry_path,
            set_id=str(subject_mask_set_id),
            run_id=str(subject_mask_run_id),
            coverage_class=subject_mask_coverage_class,
            component_coverage_key=subject_mask_component_coverage_key,
            label_schema_id=subject_mask_label_schema_id,
        )
        if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
        else None
    )

    gpu = LsfResources(queue="gpu_l4", ncores=8, mem_gb=48, gpus=1, walltime="4:00")
    cpu = LsfResources(queue="short", ncores=4, mem_gb=32, walltime="1:00")
    final_cpu = LsfResources(queue="short", ncores=8, mem_gb=32, walltime="1:00")
    import_cpu = LsfResources(queue="local", ncores=8, mem_gb=32, walltime="3:00")
    cache_gpu = LsfResources(
        queue="gpu_l4",
        ncores=8,
        mem_gb=64,
        gpus=0,
        walltime="4:00",
        extra_lsf_args=("-gpu", "num=1:mode=shared:j_exclusive=no"),
    )

    jobs: list[LsfJob] = []
    fragments: list[LsfWorkflowFragment] = []
    detection_scope_outputs: list[dict[str, Any]] = []
    target_payloads: list[dict[str, Any]] = []
    target_terminal_keys: list[str] = []
    target_terminal_artifacts: list[str] = []

    # Resolve each target's indexes once for this planning process; the plan
    # (and materialize_plan_bundle) reuse the carried, live-verified result.
    targets = tuple(
        target
        if target.indexes is not None
        else replace(target, indexes=target_recording_indexes(target))
        for target in targets
    )
    for target_index, target in enumerate(targets):
        target_safe = safe_component(
            target.target_id, default=f"target_{target_index}", max_length=56
        )
        target_label = safe_component(
            f"{label}_{target_safe}", default=target_safe, max_length=90
        )
        authority = load_native_archive_authority(target)
        indexes = target_recording_indexes(target)
        recording_frame_index = indexes.recording_frame_index
        validate_recording_frame_index(
            recording_frame_index,
            n_frames=authority.n_frames,
        )
        frame_intervals = recording_frame_work_unit_intervals(
            recording_frame_index,
            n_frames=authority.n_frames,
        )
        collection_id = f"refined_detect_collection_{target_label}"
        detect_quality_source_run = f"detect_quality_source_{target_label}"
        detect_quality_run = f"detect_quality_{target_label}"
        cache_dir = cache_root.expanduser().resolve() / label / target_safe
        package_dir = package_root.expanduser().resolve() / label / target_safe
        global_mask_grid_manifest = package_dir / "global_mask_chunk_grid.json"
        detection_plan_path = run_root / "targets" / target_safe / "detection_plan.json"
        if scope == WORKFLOW_SCOPE_DOWNSTREAM:
            work_units = _clipped_layout_work_units(
                target,
                camera_serial=authority.camera_serial,
                clip_index_path=indexes.recording_clip_index,
            )
            detection_plan = {
                "schema": "palette.clipped_downstream_layout_plan.v1",
                "workflow_id": target_label,
                "recording_id": target.recording_id,
                "analysis_zarr": str(target.analysis_zarr),
                "external_refined_detect_run": target.finalized_refined_detect_run,
                "work_units": work_units,
            }
        else:
            assert detection_binding is not None
            detection_plan = _artifact_backed_detection_plan(
                build_detection_plan(
                    target.recording_dir,
                    analysis_zarr=target.analysis_zarr,
                    model=detection_binding.path,
                    config=config_path,
                    workflow_id=target_label,
                    output_dir=run_root
                    / "targets"
                    / target_safe
                    / "detection_artifacts",
                    clip_index_path=indexes.recording_clip_index,
                )
            )
            work_units = list(detection_plan["work_units"])
        if {str(unit["camera_serial"]) for unit in work_units} != {
            authority.camera_serial
        }:
            raise ValueError(
                "Detection plan camera differs from acquisition authority."
            )

        hybrid_crop_run = f"crop_hybrid_{target_label}"
        geometry_crop_run = f"crop_v2_{target_label}"
        merged_proxy = (
            hybrid_crop_run
            if scope == WORKFLOW_SCOPE_DOWNSTREAM
            else f"crop_proxy_{target_label}_collection"
        )
        native_canonical_run = f"detect_native_{target_label}"
        strict_storage_bundle = (
            target.recording_dir.parent
            / ".palette_benchmarks"
            / "clipped_storage_candidates"
            / label
            / target_safe
        )
        keypoint_run = (
            f"keypoints_registry_{target_label}"
            if hybrid_native_shape is None
            else f"keypoints_coordinate_successor_{target_label}"
        )
        refined_keypoint_run = f"refined_keypoints_{target_label}"
        subject_mask_run = f"subject_masks_{target_label}"
        refined_subject_mask_run = f"refined_subject_masks_{target_label}"
        refined_subject_mask_draft_run = f"{refined_subject_mask_run}__worker_draft"
        subject_mask_quality_run = f"subject_mask_quality_{target_label}"
        subject_mask_cache_run = f"subject_mask_cache_{target_label}"
        subject_mask_bundle_id = f"subject_mask_bundle_{target_label}"
        canonical_refined_run = (
            f"refined_detect_native_{target_label}"
            if canonical_recording_pipeline
            else None
        )
        materialize_registered_gate = (
            gate_requirement == "required" and gate_run is None
        )
        geometry_selection_run = (
            _active_arena_geometry_selection(target.analysis_zarr)
            if materialize_registered_gate
            else None
        )
        target_gate_run = (
            f"registered_detection_gate_{target_label}"
            if materialize_registered_gate
            else gate_run
        )
        planned_gate_group_path = (
            f"analysis/detection_gate_runs/{target_gate_run}"
            if materialize_registered_gate
            else None
        )
        clips: list[dict[str, Any]] = []
        ordered_work_units = _order_detection_work_units_by_recording_frame(
            target_id=target.target_id,
            work_units=work_units,
            frame_intervals=frame_intervals,
        )
        for work_unit_index, unit in enumerate(ordered_work_units):
            clip = str(unit["clip_id"])
            clip_index = int(unit["clip_index"])
            try:
                frame_start, frame_stop = frame_intervals[(clip_index, clip)]
            except KeyError as exc:
                raise ValueError(
                    f"Recording frame index has no interval for clip {clip!r}."
                ) from exc
            manifest = (
                cache_dir / f"roi_cache_{target_label}__{clip}.flat_roi_cache.json"
            )
            alias = manifest.with_name(
                f"{manifest.stem}__crop_proxy_{target_label}_{clip}.alias.json"
            )
            clips.append(
                {
                    "clip_id": clip,
                    "clip_index": int(unit["clip_index"]),
                    "work_unit_index": int(work_unit_index),
                    "frame_start": int(frame_start),
                    "frame_stop": int(frame_stop),
                    "camera_serial": str(unit["camera_serial"]),
                    "work_unit_id": str(unit["work_unit_id"]),
                    "video_path": str(unit["source"]["video_path"]),
                    "detect_run": (
                        str(unit["run_names"]["detect"])
                        if "run_names" in unit
                        else None
                    ),
                    "detect_group_path": (
                        str(unit["zarr_paths"]["detect_target_group_path"])
                        if "zarr_paths" in unit
                        else None
                    ),
                    "quality_run": (
                        str(unit["run_names"]["detect_quality"])
                        if "run_names" in unit
                        else None
                    ),
                    "refined_detect_run": (
                        str(unit["run_names"]["refined_detect"])
                        if "run_names" in unit
                        else target.finalized_refined_detect_run
                    ),
                    "refined_detect_group_path": (
                        str(unit["zarr_paths"]["refined_group_path"])
                        if "zarr_paths" in unit
                        else f"refined_detect_runs/{target.finalized_refined_detect_run}"
                    ),
                    "cache_manifest": str(manifest),
                    "cache_row_index": str(
                        manifest.with_suffix("").with_suffix(
                            ".flat_roi_cache.rows.parquet"
                        )
                    ),
                    "proxy_crop_run": (
                        f"crop_proxy_{target_label}_{clip}"
                        if scope == WORKFLOW_SCOPE_FULL
                        else None
                    ),
                    "alias_manifest": (
                        str(alias) if scope == WORKFLOW_SCOPE_FULL else None
                    ),
                    "keypoint_shard_run": f"keypoint_shard_{target_label}_{clip}",
                    "subject_mask_shard_run": (
                        f"subject_mask_shard_{target_label}_{clip}"
                        if scope == WORKFLOW_SCOPE_FULL
                        else None
                    ),
                    "refined_mask_package_run": (
                        f"refined_subject_masks_{target_label}_{clip}"
                        if scope == WORKFLOW_SCOPE_FULL
                        else None
                    ),
                    "package_path": (
                        str(package_dir / f"{clip}.tar.gz")
                        if scope == WORKFLOW_SCOPE_FULL
                        else None
                    ),
                }
            )
            if scope == WORKFLOW_SCOPE_DOWNSTREAM:
                for legacy_cache_key in (
                    "cache_manifest",
                    "cache_row_index",
                    "proxy_crop_run",
                    "alias_manifest",
                ):
                    clips[-1].pop(legacy_cache_key)
        if scope == WORKFLOW_SCOPE_DOWNSTREAM:
            assert target.finalized_refined_detect_run is not None
            crop_row_intervals = _refined_clip_crop_row_intervals(
                target=target,
                refined_run_name=target.finalized_refined_detect_run,
                frame_intervals=frame_intervals,
            )
            for clip in clips:
                key = (int(clip["clip_index"]), str(clip["clip_id"]))
                crop_row_start, crop_row_stop = crop_row_intervals[key]
                clip["crop_row_start"] = crop_row_start
                clip["crop_row_stop"] = crop_row_stop
        recording_target = clipped_recording_target(
            target_id=target.target_id,
            recording_id=target.recording_id,
            recording_dir=target.recording_dir,
            analysis_zarr=target.analysis_zarr,
            work_units=work_units,
            expected_subject_count=target.expected_subject_count,
            recording_frame_index=recording_frame_index,
        )
        layout_work_units = {
            unit.work_unit_id: unit for unit in recording_target.work_units
        }
        target_payload: dict[str, Any] = {
            **target.to_json(),
            "target_label": target_label,
            "detection_plan_path": str(detection_plan_path),
            "native_detection_authority": authority.to_json(),
            "native_canonical_run_id": native_canonical_run,
            "canonical_refined_run_id": canonical_refined_run,
            "planned_registered_gate_group_path": planned_gate_group_path,
            "strict_storage_bundle_root": str(strict_storage_bundle),
            "canonical_crop_run": (
                f"crop_v2_{target_label}"
                if scope == WORKFLOW_SCOPE_KEYPOINTS
                else None
            ),
            "collection_id": collection_id,
            "detect_quality_source_run": detect_quality_source_run,
            "detect_quality_source_group_path": (
                f"detect_collection_sources/{detect_quality_source_run}"
            ),
            "detect_quality_run": detect_quality_run,
            "detect_quality_group_path": f"detect_quality_runs/{detect_quality_run}",
            "cache_dir": str(cache_dir),
            "package_dir": str(package_dir),
            "global_mask_grid_manifest": (
                str(global_mask_grid_manifest)
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "merged_proxy_crop_run": (
                merged_proxy if scope == WORKFLOW_SCOPE_FULL else None
            ),
            "hybrid_crop_run": (
                hybrid_crop_run if scope == WORKFLOW_SCOPE_DOWNSTREAM else None
            ),
            "geometry_crop_run": (
                geometry_crop_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "hybrid_supplemental_manifest": (
                str(
                    target.recording_dir
                    / "derived"
                    / "roi_cache"
                    / hybrid_crop_run
                    / (
                        f"{target.analysis_zarr.name.removesuffix('.zarr')}__"
                        f"{hybrid_crop_run}.supplemental.flat_roi_cache.json"
                    )
                )
                if scope == WORKFLOW_SCOPE_DOWNSTREAM
                else None
            ),
            "keypoint_run": (
                keypoint_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "keypoint_finalization_mapping_mode": (
                "identity_rebase"
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "refined_keypoint_run": (
                refined_keypoint_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "assignment_keypoint_group": (
                "keypoints_runs"
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "assignment_keypoints_run": (
                keypoint_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "keypoint_refinement_mode": (
                "canonical_passthrough_v1"
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "subject_mask_run": (
                subject_mask_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "refined_subject_mask_run": (
                refined_subject_mask_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "refined_subject_mask_draft_run": (
                refined_subject_mask_draft_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "subject_mask_quality_run": (
                subject_mask_quality_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "subject_mask_cache_run": (
                subject_mask_cache_run
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "subject_mask_bundle_id": (
                subject_mask_bundle_id
                if scope in {WORKFLOW_SCOPE_FULL, WORKFLOW_SCOPE_DOWNSTREAM}
                else None
            ),
            "clips": clips,
            "registered_dish_geometry": {
                "gate_requirement": gate_requirement,
                "selection_run": geometry_selection_run,
                "gate_run": target_gate_run,
                "gate_materialization_planned": materialize_registered_gate,
                "selection_policy_id": policy_id,
            },
        }
        if hybrid_native_shape is not None:
            assert pose_binding is not None
            target_payload["canonical_keypoint_chain"] = _canonical_keypoint_chain_plan(
                target=target,
                target_safe=target_safe,
                target_label=target_label,
                run_root=run_root,
                recording_identity=authority.recording_identity,
                keypoint_model_path=pose_binding.path,
                native_roi_shape_hw=hybrid_native_shape,
                native_shape_source=str(hybrid_native_shape_source),
                replace_active_keypoint_bundle=replace_active_keypoint_bundle,
            )
        _refuse_output_collisions(
            target_payload,
            workflow_scope=scope,
            allow_existing_detections=resume_existing_detections,
        )
        if resume_existing_detections and scope != WORKFLOW_SCOPE_DOWNSTREAM:
            target_payload["detection_resume_preflight"] = [
                _validate_existing_detection_for_resume(
                    target=target,
                    workflow_id=workflow_id,
                    clip=clip,
                    binding=detection_binding,
                )
                for clip in clips
            ]
        target_payloads.append(target_payload)

        gate: tuple[str, ...] = ()
        if target_index >= max_active_targets:
            gate = (target_terminal_keys[target_index - max_active_targets],)

        gate_artifacts: tuple[str, ...] = ()
        if target_index >= max_active_targets:
            gate_artifacts = (
                target_terminal_artifacts[target_index - max_active_targets],
            )
        if scope == WORKFLOW_SCOPE_DOWNSTREAM:
            assert pose_binding is not None
            assert subject_binding is not None
            target_payload["detection_module"] = {
                "target_id": target.target_id,
                "source": "external_finalized_recording_refined_detection",
                "refined_group_path": (
                    f"refined_detect_runs/{target.finalized_refined_detect_run}"
                ),
                "authority_required": (
                    "complete_gated_immutable_recording_authority_v1"
                ),
                "clip_slice_index_published": False,
                "publication_partition": "complete_recording_snapshot",
            }
            downstream = _build_downstream_target_pipeline(
                workflow_id=workflow_id,
                repo=repo,
                repo_commit=repo_commit,
                registry_path=registry_path,
                run_root=run_root,
                target=target,
                target_safe=target_safe,
                target_payload=target_payload,
                pose_binding=pose_binding,
                subject_binding=subject_binding,
                subject_mask_coverage_class=subject_mask_coverage_class,
                subject_mask_component_coverage_key=(
                    subject_mask_component_coverage_key
                ),
                subject_mask_label_schema_id=subject_mask_label_schema_id,
                subject_mask_publication_profile=(subject_mask_publication_profile),
                encoded_mask_packages=encoded_mask_packages,
                gpu_array_concurrency=gpu_array_concurrency,
                mask_package_array_concurrency=mask_package_array_concurrency,
                keypoint_gpu_queue=keypoint_gpu_queue,
                subject_mask_gpu_queue=subject_mask_gpu_queue,
                cpu=cpu,
                final_cpu=final_cpu,
                import_cpu=import_cpu,
                cache_gpu=cache_gpu,
                upstream_job_keys=gate,
                required_artifacts=gate_artifacts,
                activate_subject_mask_bundle=activate_subject_mask_bundle,
                keypoint_model_input_runtime=(
                    model_input_runtime if hybrid_native_shape is not None else None
                ),
                eye_assignment_method=eye_assignment_method,
                subject_mask_quality_recipe=subject_mask_quality_recipe,
            )
            if activate_subject_mask_bundle:
                target_payload["subject_mask_bundle_activation"] = {
                    "bundle_id": target_payload["subject_mask_bundle_id"],
                    "job_key": downstream.terminal_job_key,
                    "receipt": str(
                        run_root
                        / "receipts"
                        / f"subject_mask_bundle_activation_{target_safe}.json"
                    ),
                }
            jobs.extend(downstream.jobs)
            fragments.extend(downstream.fragments)
            target_terminal_keys.append(downstream.terminal_job_key)
            target_terminal_artifacts.append(downstream.terminal_artifact_key)
            continue
        native_module = build_native_detection_fragment(
            NativeDetectionFragmentInputs(
                workflow_id=workflow_id,
                family=FAMILY,
                target_id=target.target_id,
                recording_identity=authority.recording_identity,
                recording_dir=target.recording_dir,
                analysis_zarr=target.analysis_zarr,
                repo=repo,
                run_root=run_root,
                canonical_run_id=native_canonical_run,
                n_frames=authority.n_frames,
                source_width=authority.source_width,
                source_height=authority.source_height,
                source_frame_authority=authority.frame,
                source_pixel_authority=authority.pixel,
                producer_version=repo_commit,
                clips=tuple(
                    NativeDetectionClipSpec.from_plan_work_unit(
                        unit,
                        report_path=(
                            run_root
                            / "targets"
                            / target_safe
                            / "detection_reports"
                            / f"{unit['clip_id']}.json"
                        ),
                    )
                    for unit in work_units
                ),
                model=NativeDetectionModelSpec(
                    set_id=detection_binding.set_id,
                    run_id=detection_binding.run_id,
                    path=detection_binding.path,
                    sha256=detection_binding.sha256,
                ),
                detect_array_concurrency=detect_array_concurrency,
                resume_existing_artifacts=resume_existing_detections,
                upstream_job_keys=gate,
                required_artifacts=gate_artifacts,
                recording_frame_index=recording_frame_index,
            )
        )
        raw_module = RawDetectionWorkflowModule(
            fragment=native_module.fragment,
            outputs=RawDetectionFragmentOutputs(
                target_id=target.target_id,
                raw_detection_group_paths=native_module.outputs.artifact_group_paths,
                terminal_job_key=native_module.outputs.terminal_job_key,
                artifact_key=native_module.outputs.artifact_key,
            ),
        )
        detection_inputs = DetectionFragmentInputs(
            workflow_id=workflow_id,
            family=FAMILY,
            target_label=target_label,
            target=recording_target,
            repo=repo,
            run_root=run_root,
            detection_plan_path=detection_plan_path,
            collection_id=collection_id,
            quality_source_run=detect_quality_source_run,
            quality_run=detect_quality_run,
            work_units=tuple(
                DetectionWorkUnitSpec.from_mapping(
                    clip,
                    work_unit=layout_work_units[str(clip["work_unit_id"])],
                )
                for clip in clips
            ),
            model=DetectionModelSpec(
                set_id=detection_binding.set_id,
                run_id=detection_binding.run_id,
                path=detection_binding.path,
                sha256=detection_binding.sha256,
            ),
            resume_existing_detections=resume_existing_detections,
            detect_array_concurrency=detect_array_concurrency,
            refine_bundle_concurrency=detect_refine_bundle_concurrency,
        )
        target_payload["native_detection_module"] = native_module.outputs.to_json()
        if canonical_recording_pipeline:
            jobs.extend(native_module.fragment.jobs)
            fragments.append(native_module.fragment)
            assert canonical_refined_run is not None
            postprocess_upstream = (native_module.outputs.terminal_job_key,)
            postprocess_artifacts = (native_module.outputs.artifact_key,)
            detection_module_fragments = [native_module.fragment]
            if materialize_registered_gate:
                assert geometry_selection_run is not None
                assert target_gate_run is not None
                gate_module = build_registered_detection_gate_fragment(
                    RegisteredDetectionGateFragmentInputs(
                        workflow_id=workflow_id,
                        family=FAMILY,
                        target=recording_target,
                        repo=repo,
                        run_root=run_root,
                        source_detection_group_path=(
                            native_module.outputs.canonical_group_path
                        ),
                        selection_run=geometry_selection_run,
                        output_run=target_gate_run,
                        upstream_job_keys=(native_module.outputs.terminal_job_key,),
                        required_artifacts=(native_module.outputs.artifact_key,),
                    )
                )
                jobs.extend(gate_module.fragment.jobs)
                fragments.append(gate_module.fragment)
                detection_module_fragments.append(gate_module.fragment)
                postprocess_upstream = (gate_module.outputs.terminal_job_key,)
                postprocess_artifacts = (gate_module.outputs.artifact_key,)
                target_payload["registered_detection_gate_module"] = (
                    gate_module.outputs.to_json()
                )
            postprocess = build_recording_detection_postprocess_fragment(
                RecordingDetectionPostprocessInputs(
                    workflow_id=workflow_id,
                    family=FAMILY,
                    target=recording_target,
                    repo=repo,
                    run_root=run_root,
                    source_detect_run=native_canonical_run,
                    quality_run=detect_quality_run,
                    refined_run=canonical_refined_run,
                    registered_gate_requirement=gate_requirement,
                    registered_gate_run=target_gate_run,
                    selection_policy_id=policy_id,
                    require_active_canonical_source=True,
                    source_publication_receipt=(
                        native_module.outputs.publication_receipt_path
                    ),
                    upstream_job_keys=postprocess_upstream,
                    required_artifacts=postprocess_artifacts,
                )
            )
            jobs.extend(postprocess.fragment.jobs)
            fragments.append(postprocess.fragment)
            target_payload["canonical_refined_run_id"] = canonical_refined_run
            target_payload["detect_quality_source_group_path"] = (
                f"detect_runs/{native_canonical_run}"
            )
            target_payload["detect_quality_group_path"] = (
                f"detect_quality_runs/{detect_quality_run}"
            )
            if scope == WORKFLOW_SCOPE_DETECTION:
                canonical_outputs = {
                    **postprocess.outputs.to_json(),
                    "publication_authority": "canonical_recording_refined_snapshot",
                    "clip_slice_index_published": False,
                }
                target_payload["detection_module"] = canonical_outputs
                detection_scope_outputs.append(canonical_outputs)
                target_terminal_keys.append(postprocess.outputs.terminal_job_key)
                target_terminal_artifacts.append(postprocess.outputs.artifact_key)
                continue

            collection_key = f"registered_refined_collection:{target_safe}"
            collection_receipt = (
                run_root / "detection_collections" / f"{target_safe}.json"
            )
            collection_command = [
                "scripts/py",
                "-m",
                "fisheye.utils.finalize_registered_clipped_refined_collection",
                "--plan",
                str(run_root / "plan.json"),
                "--target-id",
                target.target_id,
                "--analysis-zarr",
                str(target.analysis_zarr),
                "--collection-id",
                collection_id,
                "--refined-run",
                canonical_refined_run,
                "--recording-frame-index",
                str(recording_frame_index),
                "--registered-gate-requirement",
                gate_requirement,
                "--result-json",
                str(collection_receipt),
            ]
            if target_gate_run is not None:
                collection_command.extend(("--registered-gate-run", target_gate_run))
            collection_job = _job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=collection_key,
                stage="refined_detect_collection",
                command=collection_command,
                resources=final_cpu,
                upstream=(postprocess.outputs.terminal_job_key,),
                expected_outputs=(
                    target.analysis_zarr
                    / "experiment_index"
                    / "finalized_runs"
                    / collection_id
                    / "zarr.json",
                    collection_receipt,
                ),
            )
            jobs.append(collection_job)
            collection_artifact = f"finalized_refined_detection:{target_safe}"
            collection_fragment = LsfWorkflowFragment(
                fragment_id=f"registered_refined_collection:{target_safe}",
                jobs=(collection_job,),
                requires=(postprocess.outputs.artifact_key,),
                provides=(collection_artifact,),
                metadata={
                    "module": "registered_refined_clipped_collection",
                    "source": postprocess.outputs.to_json(),
                    "collection_id": collection_id,
                    "slice_authority": "canonical_recording_refined_run",
                    "selector_activation": False,
                },
            )
            fragments.append(collection_fragment)
            detection_outputs = DetectionFragmentOutputs(
                target_id=target.target_id,
                collection_id=collection_id,
                raw_detection_group_paths=(f"detect_runs/{native_canonical_run}",),
                quality_source_group_path=f"detect_runs/{native_canonical_run}",
                quality_group_path=f"detect_quality_runs/{detect_quality_run}",
                refined_detection_group_paths=(
                    f"refined_detect_runs/{canonical_refined_run}",
                ),
                finalized_collection_group_path=(
                    f"experiment_index/finalized_runs/{collection_id}"
                ),
                terminal_job_key=collection_key,
                artifact_key=collection_artifact,
            )
            downstream_detection_terminal = collection_key
            downstream_detection_artifact = collection_artifact
            downstream_detection_authority = {
                "postprocess": postprocess.outputs.to_json(),
                "collection_id": collection_id,
                "collection_receipt": str(collection_receipt),
            }
            detection_module = DetectionWorkflowModule(
                fragments=tuple(
                    detection_module_fragments
                    + [postprocess.fragment, collection_fragment]
                ),
                raw_outputs=raw_module.outputs,
                outputs=detection_outputs,
            )
        else:
            detection_module = build_detection_fragment(
                detection_inputs,
                raw_module=raw_module,
            )
            jobs.extend(detection_module.jobs)
            fragments.extend(detection_module.fragments)
            detection_outputs = detection_module.outputs
        target_payload["detection_module"] = detection_outputs.to_json()
        if scope == WORKFLOW_SCOPE_DETECTION:
            target_terminal_keys.append(detection_outputs.terminal_job_key)
            target_terminal_artifacts.append(detection_outputs.artifact_key)
            continue

        assert pose_binding is not None
        if scope == WORKFLOW_SCOPE_FULL:
            assert subject_binding is not None
        storage_modules = None
        if not canonical_recording_pipeline:
            strict_clip_inputs = tuple(
                StrictClipRefinedDetectionInput(
                    clip_index=int(clip["clip_index"]),
                    clip_id=str(clip["clip_id"]),
                    archive=(
                        strict_storage_bundle
                        / f"clip_{int(clip['clip_index']):06d}_{clip['clip_id']}"
                        / "refined.zarr"
                    ),
                    run_id=f"strict_{clip['refined_detect_run']}",
                )
                for clip in clips
            )
            storage_modules = build_clipped_detection_storage_fragments(
                ClippedDetectionEvidenceInputs(
                    workflow_id=workflow_id,
                    family=FAMILY,
                    target_id=target.target_id,
                    analysis_zarr=target.analysis_zarr,
                    recording_canonical_archive=target.analysis_zarr,
                    recording_canonical_run_id=native_canonical_run,
                    recording_identity=authority.recording_identity,
                    detection_plan_path=detection_plan_path,
                    collection_id=collection_id,
                    recording_dir=target.recording_dir,
                    bundle_root=strict_storage_bundle,
                    clips=tuple(
                        ClipDetectionEvidenceInput(
                            clip_index=int(clip["clip_index"]),
                            clip_id=str(clip["clip_id"]),
                            source_detect_group_path=str(clip["detect_group_path"]),
                            source_refined_group_path=str(
                                clip["refined_detect_group_path"]
                            ),
                            canonical_run_id=f"strict_{clip['detect_run']}",
                            refined_run_id=f"strict_{clip['refined_detect_run']}",
                        )
                        for clip in clips
                    ),
                    repo=repo,
                    run_root=run_root,
                    max_concurrent=detect_refine_bundle_concurrency,
                    upstream_job_keys=(detection_outputs.terminal_job_key,),
                    required_artifacts=(detection_outputs.artifact_key,),
                ),
                ClippedStorageFinalizationInputs(
                    workflow_id=workflow_id,
                    family=FAMILY,
                    target_id=target.target_id,
                    analysis_zarr=target.analysis_zarr,
                    canonical_archive=target.analysis_zarr,
                    canonical_run_id=native_canonical_run,
                    clips=strict_clip_inputs,
                    clipped_binding_path=(
                        strict_storage_bundle / "clipped_refined_detection_binding.json"
                    ),
                    bundle_root=strict_storage_bundle,
                    refined_run_id=f"refined_detection_snapshot_{target_label}",
                    refined_lineage_id=str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"palette:refined-lineage:{authority.recording_identity}",
                        )
                    ),
                    refined_snapshot_id=str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            "palette:refined-snapshot:"
                            f"{authority.recording_identity}:{target_label}",
                        )
                    ),
                    crop_run_id=geometry_crop_run,
                    recording_identity=authority.recording_identity,
                    crop_purpose="keypoints_subject_masks",
                    roi_width=512,
                    roi_height=512,
                    camera_id=authority.camera_serial,
                    repo=repo,
                    run_root=run_root,
                ),
            )
            jobs.extend(storage_modules.evidence.fragment.jobs)
            jobs.extend(storage_modules.storage.fragment.jobs)
            fragments.extend(
                (storage_modules.evidence.fragment, storage_modules.storage.fragment)
            )
            target_payload["strict_detection_storage"] = {
                "evidence": storage_modules.evidence.outputs.to_json(),
                "storage": storage_modules.storage.outputs.to_json(),
            }
            downstream_detection_terminal = (
                storage_modules.storage.outputs.terminal_job_key
            )
            downstream_detection_artifact = (
                storage_modules.storage.outputs.crop_artifact_key
            )
            downstream_detection_authority = storage_modules.storage.outputs.to_json()
        else:
            target_payload["strict_detection_storage"] = None
            if scope == WORKFLOW_SCOPE_FULL:
                assert canonical_refined_run is not None
                crop_snapshot = build_crop_snapshot_fragment(
                    CropSnapshotFragmentInputs(
                        workflow_id=workflow_id,
                        family=FAMILY,
                        target_id=target.target_id,
                        analysis_zarr=target.analysis_zarr,
                        repo=repo,
                        run_root=run_root,
                        run_id=geometry_crop_run,
                        purpose="keypoints_subject_masks",
                        roi_width=512,
                        roi_height=512,
                        camera_id=authority.camera_serial,
                        source_refined_run=canonical_refined_run,
                        registered_gate_requirement="from_source",
                        upstream_job_keys=(downstream_detection_terminal,),
                        required_artifacts=(downstream_detection_artifact,),
                    )
                )
                jobs.extend(crop_snapshot.fragment.jobs)
                fragments.append(crop_snapshot.fragment)
                geometry_crop_terminal = crop_snapshot.outputs.terminal_job_key
                geometry_crop_artifact = crop_snapshot.outputs.artifact_key
        if storage_modules is not None:
            geometry_crop_terminal = storage_modules.storage.outputs.terminal_job_key
            geometry_crop_artifact = storage_modules.storage.outputs.crop_artifact_key

        keypoint_crop_module = None
        if scope == WORKFLOW_SCOPE_KEYPOINTS:
            assert canonical_refined_run is not None
            assert model_input_runtime is not None
            native_height, native_width = model_input_runtime.transform.native_shape
            keypoint_crop_module = build_recording_crop_v2_finalization_fragment(
                RecordingCropV2FinalizationInputs(
                    workflow_id=workflow_id,
                    family=FAMILY,
                    target_id=target.target_id,
                    analysis_zarr=target.analysis_zarr,
                    refined_run_id=canonical_refined_run,
                    crop_run_id=f"crop_v2_{target_label}",
                    crop_purpose="keypoints_subject_masks",
                    roi_width=native_width,
                    roi_height=native_height,
                    camera_id=authority.camera_serial,
                    registered_gate_requirement=gate_requirement,
                    registered_gate_run=target_gate_run,
                    repo=repo,
                    run_root=run_root,
                    upstream_job_keys=(detection_outputs.terminal_job_key,),
                    required_artifacts=(detection_outputs.artifact_key,),
                )
            )
            jobs.extend(keypoint_crop_module.fragment.jobs)
            fragments.append(keypoint_crop_module.fragment)
            target_payload["canonical_crop_geometry"] = (
                keypoint_crop_module.outputs.to_json()
            )
        cache_array_key = f"cache_array:{target_safe}"
        cache_tasks: list[LsfExecutionTask] = []
        for bundle_index, start in enumerate(range(0, len(clips), cache_bundle_size)):
            bundle_clips = clips[start : start + cache_bundle_size]
            cache_key = f"cache:{target_safe}:{bundle_index:02d}"
            cache_command = [
                "bash",
                "scripts/submit_clipped_collection_flat_roi_cache_bundle_bsub.sh",
                "--zarr",
                str(target.analysis_zarr),
                "--collection-id",
                detection_outputs.collection_id,
                "--recording-frame-index",
                str(recording_frame_index),
                "--public-cache-dir",
                str(cache_dir),
                "--run-id",
                f"{target_label}_{bundle_index:02d}",
                "--run-label",
                f"roi_cache_{target_label}",
                "--log-dir",
                str(run_root / "cache_jobs" / target_safe),
                "--max-workers",
                str(len(bundle_clips)),
                "--gpus",
                "0",
                "--run-direct",
                "--sha256",
            ]
            if scope == WORKFLOW_SCOPE_KEYPOINTS:
                assert model_input_runtime is not None
                cache_command.extend(
                    (
                        "--roi-size",
                        str(model_input_runtime.transform.native_height),
                        str(model_input_runtime.transform.native_width),
                    )
                )
            for clip in bundle_clips:
                cache_command.extend(["--clip-id", str(clip["clip_id"])])
            cache_tasks.append(
                _execution_task(
                    run_root=run_root,
                    task_key=cache_key,
                    stage="roi_cache",
                    command=cache_command,
                    expected_outputs=tuple(
                        Path(str(clip["cache_manifest"])) for clip in bundle_clips
                    ),
                    array_indexed=True,
                )
            )
        jobs.append(
            _task_group_job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=cache_array_key,
                stage="roi_cache",
                tasks=cache_tasks,
                mode=LsfExecutionMode.ARRAY,
                max_concurrent=cache_array_concurrency,
                resources=cache_gpu,
                upstream=(downstream_detection_terminal,),
            )
        )

        proxy_key: str | None = None
        if scope == WORKFLOW_SCOPE_FULL:
            proxy_key = f"proxy:{target_safe}"
            proxy_commands: list[list[str]] = []
            for clip in clips:
                proxy_commands.append(
                    [
                        "scripts/py",
                        "-m",
                        "fisheye.utils.create_clipped_collection_proxy_crop_run",
                        str(target.analysis_zarr),
                        str(clip["cache_manifest"]),
                        "--proxy-run",
                        str(clip["proxy_crop_run"]),
                        "--alias-manifest",
                        str(clip["alias_manifest"]),
                        "--json",
                    ]
                )
            jobs.append(
                _job(
                    workflow_id=workflow_id,
                    repo=repo,
                    run_root=run_root,
                    job_key=proxy_key,
                    stage="proxy_crop",
                    command=_chain(proxy_commands),
                    resources=cpu,
                    upstream=(cache_array_key,),
                    expected_outputs=tuple(
                        Path(str(clip["alias_manifest"])) for clip in clips
                    ),
                )
            )

        if scope == WORKFLOW_SCOPE_KEYPOINTS:
            assert keypoint_crop_module is not None
            assert pose_schema_binding is not None
            assert keypoint_preprocessing is not None
            assert model_input_runtime is not None
            pose_binding_path = (
                run_root / "contracts" / "keypoint_pose_schema_binding.json"
            )
            preprocessing_path = (
                run_root / "contracts" / "keypoint_preprocessing.json"
            )
            package_array_key = f"keypoint_pixel_packages:{target_safe}"
            package_tasks: list[LsfExecutionTask] = []
            for clip in clips:
                clip_id = str(clip["clip_id"])
                package_manifest = (
                    package_dir / "keypoint_pixel_packages" / f"{clip_id}.json"
                )
                clip["keypoint_pixel_package_manifest"] = str(package_manifest)
                package_tasks.append(
                    _execution_task(
                        run_root=run_root,
                        task_key=f"keypoint_pixel_package:{target_safe}:{clip_id}",
                        stage="keypoint_pixel_package",
                        command=(
                            "scripts/py",
                            "-m",
                            "fisheye.utils.build_crop_pixel_work_package",
                            str(target.analysis_zarr),
                            "--crop-run",
                            keypoint_crop_module.outputs.crop_run_id,
                            "--manifest",
                            str(package_manifest),
                            "--batch-rows",
                            "256",
                            "--roi-cache-manifest",
                            str(clip["cache_manifest"]),
                            "--bind-clipped-cache-to-crop-geometry",
                            "--source-clip-id",
                            clip_id,
                            "--source-clip-index",
                            str(clip["clip_index"]),
                            "--frame-start",
                            str(clip["frame_start"]),
                            "--frame-stop",
                            str(clip["frame_stop"]),
                            "--apply",
                        ),
                        expected_outputs=(package_manifest,),
                        array_indexed=True,
                    )
                )
            jobs.append(
                _task_group_job(
                    workflow_id=workflow_id,
                    repo=repo,
                    run_root=run_root,
                    job_key=package_array_key,
                    stage="keypoint_pixel_package",
                    tasks=package_tasks,
                    mode=LsfExecutionMode.ARRAY,
                    max_concurrent=cache_array_concurrency,
                    resources=final_cpu,
                    upstream=(
                        cache_array_key,
                        keypoint_crop_module.outputs.terminal_job_key,
                    ),
                )
            )

            keypoint_array_key = f"keypoints_array:{target_safe}"
            keypoint_tasks: list[LsfExecutionTask] = []
            for clip in clips:
                clip_id = str(clip["clip_id"])
                keypoint_tasks.append(
                    _execution_task(
                        run_root=run_root,
                        task_key=f"keypoints:{target_safe}:{clip_id}",
                        stage="keypoints_terminal_compute",
                        command=(
                            "scripts/py",
                            "-m",
                            "fisheye.utils.run_keypoints_with_registry_model",
                            "--recording-dir",
                            str(target.recording_dir),
                            "--output",
                            str(target.analysis_zarr),
                            "--registry",
                            str(registry_path),
                            "--set-id",
                            pose_binding.set_id,
                            "--model-run-id",
                            pose_binding.run_id,
                            "--require-unique",
                            "--run-name",
                            str(clip["keypoint_shard_run"]),
                            "--output-parent",
                            "keypoint_shard_runs",
                            "--crop-run",
                            keypoint_crop_module.outputs.crop_run_id,
                            "--pose-schema",
                            "traditional_v2",
                            "--batch-size",
                            "256",
                            "--device",
                            "0",
                            "--imgsz",
                            str(model_input_runtime.network_imgsz),
                            "--model-input-size",
                            str(model_input_runtime.transform.model_height),
                            "--expected-model-stride",
                            str(model_input_runtime.model_stride),
                            "--roi-cache-policy",
                            "never",
                            "--roi-work-package-manifest",
                            str(clip["keypoint_pixel_package_manifest"]),
                            "--input-mode",
                            model_input_runtime.input_mode,
                            "--model-input-transform",
                            model_input_runtime.transform.name,
                            "--coordinate-contract-mode",
                            "legacy_noncanonical",
                            "--keypoint-roi-shard-rows",
                            "131072",
                            "--keypoint-frame-shard-rows",
                            "131072",
                            "--progress-jsonl",
                            str(
                                run_root
                                / "progress"
                                / f"keypoints_{target_safe}_{clip_id}.jsonl"
                            ),
                        ),
                        expected_outputs=(
                            target.analysis_zarr
                            / "keypoint_shard_runs"
                            / str(clip["keypoint_shard_run"])
                            / "zarr.json",
                        ),
                        array_indexed=True,
                    )
                )
            jobs.append(
                _task_group_job(
                    workflow_id=workflow_id,
                    repo=repo,
                    run_root=run_root,
                    job_key=keypoint_array_key,
                    stage="keypoints_terminal_compute",
                    tasks=keypoint_tasks,
                    mode=LsfExecutionMode.ARRAY,
                    max_concurrent=gpu_array_concurrency,
                    resources=gpu,
                    upstream=(package_array_key,),
                )
            )

            refined_lineage_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"palette:refined-lineage:{target.recording_id}",
                )
            )
            refined_snapshot_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    "palette:refined-snapshot:"
                    f"{target.recording_id}:{canonical_refined_run}",
                )
            )
            keypoint_v2_module = build_clipped_keypoint_v2_finalization_fragment(
                ClippedKeypointV2FinalizationInputs(
                    workflow_id=workflow_id,
                    family=FAMILY,
                    target_id=target.target_id,
                    analysis_zarr=target.analysis_zarr,
                    crop_run_id=keypoint_crop_module.outputs.crop_run_id,
                    clips=tuple(
                        ClipKeypointV2FinalizationInput(
                            clip_id=str(clip["clip_id"]),
                            clip_index=int(clip["clip_index"]),
                            source_group_path=(
                                "keypoint_shard_runs/"
                                f"{clip['keypoint_shard_run']}"
                            ),
                            input_package_manifest_path=Path(
                                str(clip["keypoint_pixel_package_manifest"])
                            ),
                        )
                        for clip in clips
                    ),
                    pose_binding_path=pose_binding_path,
                    preprocessing_path=preprocessing_path,
                    bundle_root=strict_storage_bundle / "keypoint_v2",
                    raw_run_id=f"keypoints_v2_{target_label}",
                    quality_run_id=f"keypoint_quality_v2_{target_label}",
                    refined_run_id=f"refined_keypoints_v2_{target_label}",
                    body_frame_run_id=f"body_frame_v2_{target_label}",
                    recording_identity=target.recording_id,
                    refined_lineage_id=refined_lineage_id,
                    refined_snapshot_id=refined_snapshot_id,
                    repo=repo,
                    run_root=run_root,
                    upstream_job_keys=(keypoint_array_key,),
                    required_artifacts=(
                        keypoint_crop_module.outputs.crop_artifact_key,
                        f"keypoint_terminal_shards:{target_safe}",
                    ),
                    receipt_array_concurrency=detect_refine_bundle_concurrency,
                )
            )
            jobs.extend(keypoint_v2_module.fragment.jobs)
            fragments.extend(
                (
                    LsfWorkflowFragment(
                        fragment_id=f"crop_roi_cache:{target_safe}",
                        jobs=tuple(
                            job
                            for job in jobs
                            if job.job_key == cache_array_key
                        ),
                        requires=(detection_outputs.artifact_key,),
                        provides=(f"crop_roi_cache:{target_safe}",),
                        metadata={
                            "module": "crop_roi_cache",
                            "target_id": target.target_id,
                            "pixel_provider_role": "clip_local_authenticated_cache",
                            "geometry_authority": (
                                keypoint_crop_module.outputs.to_json()
                            ),
                            "terminal_job_key": cache_array_key,
                        },
                    ),
                    LsfWorkflowFragment(
                        fragment_id=f"keypoint_pixel_packages:{target_safe}",
                        jobs=(
                            next(job for job in jobs if job.job_key == package_array_key),
                        ),
                        requires=(
                            f"crop_roi_cache:{target_safe}",
                            keypoint_crop_module.outputs.crop_artifact_key,
                        ),
                        provides=(f"keypoint_pixel_packages:{target_safe}",),
                        metadata={
                            "module": "keypoint_pixel_packages",
                            "target_id": target.target_id,
                            "geometry_authority": (
                                keypoint_crop_module.outputs.crop_artifact_key
                            ),
                            "pixel_authority": "authenticated_clip_work_packages",
                            "terminal_job_key": package_array_key,
                        },
                    ),
                    LsfWorkflowFragment(
                        fragment_id=f"keypoint_terminal_compute:{target_safe}",
                        jobs=(
                            next(job for job in jobs if job.job_key == keypoint_array_key),
                        ),
                        requires=(f"keypoint_pixel_packages:{target_safe}",),
                        provides=(f"keypoint_terminal_shards:{target_safe}",),
                        metadata={
                            "module": "keypoint_terminal_compute",
                            "target_id": target.target_id,
                            "coordinate_contract_mode": "legacy_noncanonical",
                            "canonical_publication": False,
                            "terminal_job_key": keypoint_array_key,
                        },
                    ),
                    keypoint_v2_module.fragment,
                )
            )
            target_payload["canonical_keypoint_v2"] = (
                keypoint_v2_module.outputs.to_json()
            )
            target_terminal_keys.append(keypoint_v2_module.outputs.terminal_job_key)
            target_terminal_artifacts.append(keypoint_v2_module.outputs.artifact_key)
            continue

        keypoint_array_key = f"keypoints_array:{target_safe}"
        subject_mask_array_key = f"subject_masks_array:{target_safe}"
        keypoint_tasks: list[LsfExecutionTask] = []
        mask_tasks: list[LsfExecutionTask] = []
        for clip in clips:
            clip_id = str(clip["clip_id"])
            keypoint_key = f"keypoints:{target_safe}:{clip_id}"
            keypoint_command = [
                "scripts/py",
                "-m",
                "fisheye.utils.run_keypoints_with_registry_model",
                "--recording-dir",
                str(target.recording_dir),
                "--output",
                str(target.analysis_zarr),
                "--registry",
                str(registry_path),
                "--set-id",
                pose_binding.set_id,
                "--model-run-id",
                pose_binding.run_id,
                "--require-unique",
                "--run-name",
                str(clip["keypoint_shard_run"]),
                "--output-parent",
                "keypoint_shard_runs",
                "--coordinate-contract-mode",
                "legacy_noncanonical",
                "--crop-run",
                str(clip["proxy_crop_run"]),
                "--pose-schema",
                "traditional_v2",
                "--batch-size",
                "256",
                "--device",
                "0",
                "--roi-cache-manifest",
                str(clip["alias_manifest"]),
                "--stage-roi-cache-to-scratch",
                "--keypoint-roi-shard-rows",
                "131072",
                "--keypoint-frame-shard-rows",
                "131072",
                "--progress-jsonl",
                str(run_root / "progress" / f"keypoints_{target_safe}_{clip_id}.jsonl"),
            ]
            keypoint_tasks.append(
                _execution_task(
                    run_root=run_root,
                    task_key=keypoint_key,
                    stage="keypoints",
                    command=keypoint_command,
                    expected_outputs=(
                        target.analysis_zarr
                        / "keypoint_shard_runs"
                        / str(clip["keypoint_shard_run"])
                        / "zarr.json",
                    ),
                    array_indexed=True,
                )
            )

            mask_key = f"subject_masks:{target_safe}:{clip_id}"
            mask_staging_dir = (
                f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}_"
                f"{RUNTIME_JOB_INDEX_TOKEN}/palette_subject_mask_roi_cache"
            )
            mask_worker_receipt = (
                run_root / "receipts" / f"subject_masks_{target_safe}_{clip_id}.json"
            )
            mask_command = [
                "scripts/py",
                "-m",
                "fisheye.cluster.subject_masks.staged_inference",
                "--roi-cache-staging-dir",
                mask_staging_dir,
                "--worker-receipt-json",
                str(mask_worker_receipt),
                str(target.analysis_zarr),
                "--resolve-model-from-registry",
                "--registry",
                str(registry_path),
                "--model-set-id",
                subject_binding.set_id,
                "--model-run-id",
                subject_binding.run_id,
                "--model-coverage-class",
                subject_mask_coverage_class,
                "--model-component-coverage-key",
                subject_mask_component_coverage_key,
                "--model-label-schema-id",
                subject_mask_label_schema_id,
                "--model-require-unique",
                "--run-name",
                str(clip["subject_mask_shard_run"]),
                "--output-parent",
                "subject_mask_shard_runs",
                "--crop-run",
                str(clip["proxy_crop_run"]),
                "--geometry-crop-run",
                geometry_crop_run,
                "--source-collection-id",
                detection_outputs.collection_id,
                "--source-collection-path",
                detection_outputs.finalized_collection_group_path,
                "--source-clip-id",
                clip_id,
                "--source-clip-index",
                str(clip["clip_index"]),
                "--source-work-unit-id",
                str(clip["work_unit_id"]),
                "--source-roi-cache-alias-manifest",
                str(clip["alias_manifest"]),
                "--source-roi-cache-row-index-path",
                str(clip["cache_row_index"]),
                "--roi-cache-manifest",
                str(clip["alias_manifest"]),
                "--roi-cache-policy",
                "never",
                "--batch-size",
                "128",
                "--device",
                "0",
                "--mask-probs-dtype",
                "uint8",
                "--mask-probs-chunk-rois",
                "32",
                "--mask-probs-shard-rois",
                "2048",
                "--no-write-masks-roi",
                "--async-output",
                "--output-queue-size",
                "2",
                "--no-progress",
                "--defer-registry-status",
            ]
            mask_tasks.append(
                _execution_task(
                    run_root=run_root,
                    task_key=mask_key,
                    stage="subject_mask_inference",
                    command=mask_command,
                    expected_outputs=(
                        target.analysis_zarr
                        / "subject_mask_shard_runs"
                        / str(clip["subject_mask_shard_run"])
                        / "zarr.json",
                        mask_worker_receipt,
                    ),
                    array_indexed=True,
                )
            )
        mask_inference_upstream = (
            (proxy_key,)
            if storage_modules is not None
            else (proxy_key, geometry_crop_terminal)
        )
        jobs.append(
            _task_group_job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=keypoint_array_key,
                stage="keypoints",
                tasks=keypoint_tasks,
                mode=LsfExecutionMode.ARRAY,
                max_concurrent=gpu_array_concurrency,
                resources=gpu,
                upstream=(proxy_key,),
            )
        )
        jobs.append(
            _task_group_job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=subject_mask_array_key,
                stage="subject_mask_inference",
                tasks=mask_tasks,
                mode=LsfExecutionMode.ARRAY,
                max_concurrent=gpu_array_concurrency,
                resources=gpu,
                upstream=mask_inference_upstream,
            )
        )

        keypoint_finalize_key = f"keypoint_finalize:{target_safe}"
        merge_proxy = [
            "scripts/py",
            "-m",
            "fisheye.utils.merge_clipped_proxy_crop_runs",
            str(target.analysis_zarr),
            "--output-run",
            merged_proxy,
            "--json",
        ]
        for clip in clips:
            merge_proxy.extend(["--source-crop-run", str(clip["proxy_crop_run"])])
        finalize_keypoints = [
            "scripts/py",
            "-m",
            "fisheye.utils.finalize_keypoint_shards",
            str(target.analysis_zarr),
            "--target-crop-run",
            merged_proxy,
            "--output-run",
            keypoint_run,
            "--publication-profile",
            resolved_keypoint_profile,
            "--json",
        ]
        for clip in clips:
            finalize_keypoints.extend(["--shard-run", str(clip["keypoint_shard_run"])])
        jobs.append(
            _job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=keypoint_finalize_key,
                stage="keypoint_finalize",
                command=_chain((merge_proxy, finalize_keypoints)),
                resources=final_cpu,
                upstream=(keypoint_array_key,),
                expected_outputs=(
                    target.analysis_zarr / "crop_runs" / merged_proxy / "zarr.json",
                    target.analysis_zarr
                    / "keypoints_runs"
                    / keypoint_run
                    / "zarr.json",
                ),
            )
        )
        mask_grid_key: str | None = None
        if encoded_mask_packages:
            mask_grid_key = f"mask_grid:{target_safe}"
            mask_grid_command = [
                "scripts/py",
                "-m",
                "fisheye.utils.prepare_refined_subject_mask_chunk_grid",
                "--zarr",
                str(target.analysis_zarr),
                "--crop-run",
                geometry_crop_run,
                "--output-manifest",
                str(global_mask_grid_manifest),
                "--mask-label",
                "subject_body",
                "--mask-label",
                "eye_left",
                "--mask-label",
                "eye_right",
                "--mask-label",
                "swim_bladder",
                "--dense-mask-row-chunk",
                "128",
                "--json",
            ]
            jobs.append(
                _job(
                    workflow_id=workflow_id,
                    repo=repo,
                    run_root=run_root,
                    job_key=mask_grid_key,
                    stage="subject_mask_global_chunk_grid",
                    command=mask_grid_command,
                    resources=cpu,
                    upstream=(keypoint_finalize_key,),
                    expected_outputs=(global_mask_grid_manifest,),
                )
            )

        package_array_key = f"mask_package_array:{target_safe}"
        package_tasks: list[LsfExecutionTask] = []
        for clip in clips:
            clip_id = str(clip["clip_id"])
            package_key = f"mask_package:{target_safe}:{clip_id}"
            package_command = [
                "scripts/py",
                "-m",
                "fisheye.utils.finalize_subject_mask_clip_package",
                "--source-zarr",
                str(target.analysis_zarr),
                "--subject-shard-run",
                str(clip["subject_mask_shard_run"]),
                "--target-crop-run",
                geometry_crop_run,
                "--refined-run",
                str(clip["refined_mask_package_run"]),
                "--package-path",
                str(clip["package_path"]),
                "--component",
                "subject_body",
                "--component",
                "eyes_union",
                "--component",
                "swim_bladder",
                "--chunk-size",
                "256",
                "--metric-level",
                "cheap",
                "--mask-storage",
                "dense_and_bitpacked",
                "--mask-rle-validation-mode",
                "full",
                "--dense-mask-row-chunk",
                "128",
                "--execution-backend",
                "process_shards",
                "--num-workers",
                "8",
                "--postcompute-backend",
                "process_shards",
                "--postcompute-num-workers",
                "8",
                "--postcompute-chunk-size",
                "256",
                "--assignment-keypoint-group",
                "keypoints_runs",
                "--assignment-keypoints-run",
                keypoint_run,
                "--no-write-component-contours",
                "--require-production-proof",
                "--json",
                *_eye_assignment_package_args(eye_assignment_method),
            ]
            if encoded_mask_packages:
                package_command.extend(
                    [
                        "--global-mask-grid-manifest",
                        str(global_mask_grid_manifest),
                        "--encoded-mask-copy-workers",
                        "8",
                    ]
                )
            if (
                subject_mask_publication_profile
                == SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED
            ):
                package_command.extend(
                    [
                        "--publication-evidence-producer-commit",
                        repo_commit,
                        "--work-unit-id",
                        str(clip["work_unit_id"]),
                        "--work-unit-index",
                        str(clip["work_unit_index"]),
                        "--source-clip-id",
                        clip_id,
                        "--source-clip-index",
                        str(clip["clip_index"]),
                        "--global-frame-start",
                        str(clip["frame_start"]),
                        "--global-frame-stop",
                        str(clip["frame_stop"]),
                        "--quality-compute-workers",
                        "4",
                        *_quality_recipe_args(subject_mask_quality_recipe),
                    ]
                )
            package_tasks.append(
                _execution_task(
                    run_root=run_root,
                    task_key=package_key,
                    stage="subject_mask_refine_package",
                    command=package_command,
                    expected_outputs=(Path(str(clip["package_path"])),),
                    array_indexed=True,
                )
            )
        package_upstream = [subject_mask_array_key, keypoint_finalize_key]
        if mask_grid_key is not None:
            package_upstream.append(mask_grid_key)
        jobs.append(
            _task_group_job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=package_array_key,
                stage="subject_mask_refine_package",
                tasks=package_tasks,
                mode=LsfExecutionMode.ARRAY,
                max_concurrent=mask_package_array_concurrency,
                resources=final_cpu,
                upstream=tuple(package_upstream),
            )
        )

        mask_import_key = f"mask_import:{target_safe}"
        mask_import = [
            "scripts/py",
            "-m",
            "fisheye.utils.import_refined_subject_mask_clip_packages",
            "--zarr",
            str(target.analysis_zarr),
            "--output-run",
            refined_subject_mask_draft_run,
            "--expected-target-crop-run",
            geometry_crop_run,
            "--array-copy-workers",
            "8",
            "--encoded-copy-workers",
            "32",
            "--require-production-proof",
            "--json",
        ]
        for clip in clips:
            mask_import.extend(["--package", str(clip["package_path"])])
        if (
            subject_mask_publication_profile
            == SUBJECT_MASK_PUBLICATION_STREAMING_ROLLBACK
        ):
            jobs.append(
                _job(
                    workflow_id=workflow_id,
                    repo=repo,
                    run_root=run_root,
                    job_key=mask_import_key,
                    stage="subject_mask_collection_import",
                    command=mask_import,
                    resources=import_cpu,
                    upstream=(package_array_key,),
                    expected_outputs=(
                        target.analysis_zarr
                        / "refined_subject_masks_runs"
                        / refined_subject_mask_draft_run
                        / "zarr.json",
                    ),
                )
            )
        else:
            mask_import_key = package_array_key

        mask_publish_key = f"mask_publish:{target_safe}"
        mask_publish_output = (
            f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
            "palette_subject_mask_bundle_outputs"
        )
        mask_quality_scratch = (
            f"/scratch/{RUNTIME_USER_TOKEN}/{RUNTIME_JOB_ID_TOKEN}/"
            "palette_subject_mask_quality"
        )
        receipt_composed = (
            subject_mask_publication_profile
            == SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED
        )
        mask_publish = [
            "scripts/py",
            "-m",
            (
                "fisheye.cluster.subject_masks.publish_receipt_composed_bundle"
                if receipt_composed
                else "fisheye.cluster.subject_masks.publish_recording_bundle"
            ),
            "--analysis-zarr",
            str(target.analysis_zarr),
            "--crop-run",
            geometry_crop_run,
            "--raw-run",
            subject_mask_run,
            "--refined-run",
            refined_subject_mask_run,
            "--quality-run",
            subject_mask_quality_run,
            "--cache-run",
            subject_mask_cache_run,
            "--bundle-id",
            subject_mask_bundle_id,
            "--local-output-root",
            mask_publish_output,
            "--quality-scratch-root",
            mask_quality_scratch,
            "--json",
            *_quality_recipe_args(subject_mask_quality_recipe),
        ]
        if receipt_composed:
            _extend_receipt_composed_subject_mask_publish_command(
                mask_publish,
                repo_commit=repo_commit,
                clips=clips,
            )
        else:
            mask_publish.extend(
                [
                    "--draft-zarr",
                    str(target.analysis_zarr),
                    "--raw-draft-parent",
                    "subject_mask_shard_runs",
                    "--refined-draft-run",
                    refined_subject_mask_draft_run,
                ]
            )
        for clip in clips:
            mask_publish.extend(
                ["--raw-draft-run", str(clip["subject_mask_shard_run"])]
            )
        jobs.append(
            _job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=mask_publish_key,
                stage="subject_mask_collection_publication",
                command=mask_publish,
                resources=import_cpu,
                upstream=(mask_import_key,),
                cleanup_paths=(mask_publish_output, mask_quality_scratch),
                expected_outputs=(
                    target.analysis_zarr
                    / "subject_mask_bundle_runs"
                    / subject_mask_bundle_id
                    / "zarr.json",
                ),
            )
        )

        validation_key = f"validate:{target_safe}"
        validation_report = run_root / "validation" / f"{target_safe}.json"
        validation_command = [
            "scripts/py",
            "-m",
            "fisheye.cluster.clipped_inference_validate",
            "--plan",
            str(run_root / "plan.json"),
            "--target-id",
            target.target_id,
            "--output-json",
            str(validation_report),
        ]
        jobs.append(
            _job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key=validation_key,
                stage="validation",
                command=validation_command,
                resources=final_cpu,
                upstream=(mask_publish_key,),
                expected_outputs=(validation_report,),
            )
        )
        crop_cache_artifact = f"crop_roi_cache:{target_safe}"
        canonical_keypoints_artifact = f"canonical_keypoints:{target_safe}"
        raw_masks_artifact = f"raw_subject_masks:{target_safe}"
        refined_masks_artifact = f"refined_subject_masks:{target_safe}"
        validated_artifact = f"validated_analysis:{target_safe}"
        target_terminal_keys.append(validation_key)
        target_terminal_artifacts.append(validated_artifact)
        job_by_key = {job.job_key: job for job in jobs}
        mask_finalize_keys = list(
            dict.fromkeys((package_array_key, mask_import_key, mask_publish_key))
        )
        if mask_grid_key is not None:
            mask_finalize_keys.insert(0, mask_grid_key)
        fragments.extend(
            (
                LsfWorkflowFragment(
                    fragment_id=f"crop_roi_cache:{target_safe}",
                    jobs=(job_by_key[cache_array_key], job_by_key[proxy_key]),
                    requires=(downstream_detection_artifact,),
                    provides=(crop_cache_artifact,),
                    metadata={
                        "module": "crop_roi_cache",
                        "target_id": target.target_id,
                        "recording_layout": "clipped_collection",
                        "crop_authority": "proxy_crop_runs_bound_to_flat_roi_cache",
                        "finalized_detection_authority": (
                            downstream_detection_authority
                        ),
                        "terminal_job_key": proxy_key,
                    },
                ),
                LsfWorkflowFragment(
                    fragment_id=f"keypoints:{target_safe}",
                    jobs=(
                        job_by_key[keypoint_array_key],
                        job_by_key[keypoint_finalize_key],
                    ),
                    requires=(crop_cache_artifact,),
                    provides=(canonical_keypoints_artifact,),
                    metadata={
                        "module": "keypoints",
                        "publication_profile": resolved_keypoint_profile,
                        "canonical_dependency_eligible": False,
                        "target_id": target.target_id,
                        "recording_layout": "clipped_collection",
                        "terminal_job_key": keypoint_finalize_key,
                        "assignment_keypoint_group": "keypoints_runs",
                        "assignment_keypoints_run": keypoint_run,
                        "keypoint_refinement_mode": "canonical_passthrough_v1",
                    },
                ),
                LsfWorkflowFragment(
                    fragment_id=f"subject_mask_inference:{target_safe}",
                    jobs=(job_by_key[subject_mask_array_key],),
                    requires=(crop_cache_artifact, geometry_crop_artifact),
                    provides=(raw_masks_artifact,),
                    metadata={
                        "module": "subject_mask_inference",
                        "target_id": target.target_id,
                        "recording_layout": "clipped_collection",
                        "assignment_keypoints_required": False,
                        "terminal_job_key": subject_mask_array_key,
                    },
                ),
                LsfWorkflowFragment(
                    fragment_id=f"subject_mask_refinement:{target_safe}",
                    jobs=tuple(job_by_key[key] for key in mask_finalize_keys),
                    requires=(raw_masks_artifact, canonical_keypoints_artifact),
                    provides=(refined_masks_artifact,),
                    metadata={
                        "module": "subject_mask_refinement",
                        "target_id": target.target_id,
                        "recording_layout": "clipped_collection",
                        "terminal_job_key": mask_publish_key,
                        "assignment_keypoint_group": "keypoints_runs",
                        "assignment_keypoints_run": keypoint_run,
                    },
                ),
                LsfWorkflowFragment(
                    fragment_id=f"analysis_validation:{target_safe}",
                    jobs=(job_by_key[validation_key],),
                    requires=(canonical_keypoints_artifact, refined_masks_artifact),
                    provides=(validated_artifact,),
                    metadata={
                        "module": "analysis_validation",
                        "target_id": target.target_id,
                        "detection_inputs": detection_outputs.to_json(),
                        "terminal_job_key": validation_key,
                    },
                ),
            )
        )

    if scope == WORKFLOW_SCOPE_DOWNSTREAM:
        if cleanup_nrs_after_success:
            # No registry finalizer here: the cleanup waits for every target's
            # terminal job and proves success from the validation reports. It
            # names only the package root because this scope builds no ROI cache.
            cleanup_report = run_root / "cleanup" / "nrs_cleanup.json"
            cleanup_job = _job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key="nrs_cleanup",
                stage="nrs_cleanup",
                command=(
                    "scripts/py",
                    "-m",
                    "fisheye.cluster.clipped_inference_cleanup",
                    "--plan",
                    str(run_root / "plan.json"),
                    "--package-root",
                    str(package_root.expanduser().resolve()),
                    "--apply",
                    "--output-json",
                    str(cleanup_report),
                ),
                resources=LsfResources(
                    queue="short", ncores=1, mem_gb=4, walltime="1:00"
                ),
                upstream=tuple(target_terminal_keys),
                expected_outputs=(cleanup_report,),
            )
            fragments.append(
                LsfWorkflowFragment(
                    fragment_id="nrs_package_cleanup",
                    jobs=(cleanup_job,),
                    requires=tuple(target_terminal_artifacts),
                    provides=("nrs_packages_cleaned",),
                    metadata={
                        "module": "nrs_package_cleanup",
                        "target_count": len(targets),
                    },
                )
            )
        scope_jobs = tuple(job for fragment in fragments for job in fragment.jobs)
        workflow = compose_lsf_workflow(
            workflow_id=workflow_id,
            family=FAMILY,
            fragments=tuple(fragments),
            metadata={
                "workflow_scope": "downstream_from_finalized_detection",
                "target_count": len(targets),
                "clip_count": sum(len(target["clips"]) for target in target_payloads),
                "publication_authority": ("recording_level_hybrid_crop_provider"),
                "clip_partitions_are_scheduler_work_only": True,
                "selector_activation": (
                    "subject_mask_bundle_after_validation"
                    if activate_subject_mask_bundle
                    else False
                ),
                "model_bindings_are_exact": True,
                "gpu_queues": {
                    "keypoints": keypoint_gpu_queue,
                    "subject_masks": subject_mask_gpu_queue,
                },
                "scheduler_submission_count": len(scope_jobs),
                "execution_task_count": sum(
                    len(job.execution_group.tasks) if job.execution_group else 1
                    for job in scope_jobs
                ),
                "array_submission_count": sum(
                    1
                    for job in scope_jobs
                    if job.execution_group is not None
                    and job.execution_group.mode is LsfExecutionMode.ARRAY
                ),
            },
        )
        assert pose_binding is not None
        assert subject_binding is not None
        return ClippedInferencePlan(
            run_label=label,
            workflow_id=workflow_id,
            workflow_scope=scope,
            repo=repo,
            palette_commit=repo_commit,
            registry=registry_path,
            run_root=run_root,
            targets=tuple(targets),
            target_plans=tuple(target_payloads),
            model_bindings={
                "pose": pose_binding,
                "subject_masks": subject_binding,
            },
            max_active_targets=max_active_targets,
            cleanup_nrs_after_success=cleanup_nrs_after_success,
            resume_existing_detections=False,
            encoded_mask_packages=encoded_mask_packages,
            subject_mask_publication_profile=subject_mask_publication_profile,
            keypoint_publication_profile=resolved_keypoint_profile,
            keypoint_pose_schema_binding=pose_schema_binding,
            keypoint_preprocessing_manifest=None,
            keypoint_model_input_contract=(
                {
                    **model_input_contract.to_json(),
                    "snapshot_path": str(
                        run_root / "contracts" / "pose_model_input_contract.json"
                    ),
                }
                if hybrid_native_shape is not None and model_input_contract is not None
                else None
            ),
            keypoint_model_input_runtime=(
                model_input_runtime.to_json()
                if hybrid_native_shape is not None and model_input_runtime is not None
                else None
            ),
            keypoint_model_input_contract_document=(
                model_input_contract.document
                if hybrid_native_shape is not None and model_input_contract is not None
                else None
            ),
            detect_array_concurrency=int(detect_array_concurrency),
            gpu_array_concurrency=int(gpu_array_concurrency),
            cache_array_concurrency=int(cache_array_concurrency),
            mask_package_array_concurrency=int(mask_package_array_concurrency),
            detect_refine_bundle_concurrency=int(detect_refine_bundle_concurrency),
            registered_gate_requirement=gate_requirement,
            registered_gate_run=gate_run,
            selection_policy_id=policy_id,
            lsf_workflow=workflow,
            subject_mask_bundle_activation=activate_subject_mask_bundle,
            canonical_keypoints_from_hybrid_provider=(
                {
                    "enabled": True,
                    "evidence_profile": (
                        "signed_hybrid_pixels_with_strict_crop_v2_geometry_v1"
                    ),
                    "admission": "planned_no_registry_no_recovery_manifest",
                    "terminal_module": DIRECT_HYBRID_TERMINAL_MODULE,
                    "hybrid_crop_native_shape_hw": list(hybrid_native_shape),
                    "hybrid_crop_native_shape_source": hybrid_native_shape_source,
                    "replace_active_keypoint_bundle": bool(
                        replace_active_keypoint_bundle
                    ),
                    "pose_model_input_contract_sha256": (
                        model_input_runtime.contract_sha256
                        if model_input_runtime is not None
                        else None
                    ),
                    "pose_model_input_contract_payload_digest": (
                        model_input_runtime.contract_payload_digest
                        if model_input_runtime is not None
                        else None
                    ),
                    "four_surface_publication": (
                        "finalize_whole_recording_keypoint_v2_into_analysis_store"
                    ),
                    "assignment_keypoint_authority": "coordinate_successor",
                }
                if hybrid_native_shape is not None
                else None
            ),
            eye_assignment_method=eye_assignment_method,
            subject_mask_quality_recipe=subject_mask_quality_recipe,
        )

    if scope == WORKFLOW_SCOPE_DETECTION:
        scope_jobs = tuple(job for fragment in fragments for job in fragment.jobs)
        workflow = compose_lsf_workflow(
            workflow_id=workflow_id,
            family=FAMILY,
            fragments=tuple(fragments),
            metadata={
                "workflow_scope": "detection_only",
                "target_count": len(targets),
                "publication_authority": "canonical_recording_refined_snapshot",
                "clip_slice_indexes_published": False,
                "outputs": detection_scope_outputs,
                "scheduler_submission_count": len(scope_jobs),
                "execution_task_count": sum(
                    len(job.execution_group.tasks) if job.execution_group else 1
                    for job in scope_jobs
                ),
                "array_submission_count": sum(
                    1 for job in scope_jobs if job.execution_group is not None
                ),
            },
        )
        return ClippedInferencePlan(
            run_label=label,
            workflow_id=workflow_id,
            workflow_scope=scope,
            repo=repo,
            palette_commit=repo_commit,
            registry=registry_path,
            run_root=run_root,
            targets=tuple(targets),
            target_plans=tuple(target_payloads),
            model_bindings={"detection": detection_binding},
            max_active_targets=max_active_targets,
            cleanup_nrs_after_success=False,
            resume_existing_detections=resume_existing_detections,
            encoded_mask_packages=False,
            subject_mask_publication_profile=subject_mask_publication_profile,
            keypoint_publication_profile=resolved_keypoint_profile,
            keypoint_pose_schema_binding=None,
            keypoint_preprocessing_manifest=None,
            keypoint_model_input_contract=None,
            keypoint_model_input_runtime=None,
            keypoint_model_input_contract_document=None,
            detect_array_concurrency=int(detect_array_concurrency),
            gpu_array_concurrency=int(gpu_array_concurrency),
            cache_array_concurrency=int(cache_array_concurrency),
            mask_package_array_concurrency=int(mask_package_array_concurrency),
            detect_refine_bundle_concurrency=int(detect_refine_bundle_concurrency),
            registered_gate_requirement=gate_requirement,
            registered_gate_run=gate_run,
            selection_policy_id=policy_id,
            lsf_workflow=workflow,
        )

    if scope == WORKFLOW_SCOPE_KEYPOINTS:
        assert pose_binding is not None
        assert pose_schema_binding is not None
        assert keypoint_preprocessing is not None
        assert model_input_contract is not None
        assert model_input_runtime is not None
        scope_jobs = tuple(job for fragment in fragments for job in fragment.jobs)
        workflow = compose_lsf_workflow(
            workflow_id=workflow_id,
            family=FAMILY,
            fragments=tuple(fragments),
            metadata={
                "workflow_scope": "canonical_keypoints",
                "target_count": len(targets),
                "clip_count": sum(len(target["clips"]) for target in target_payloads),
                "keypoint_publication_profile": resolved_keypoint_profile,
                "publication_partition": "complete_recording_snapshot",
                "selector_activation": "none_direct_path_only",
                "ordinary_shard_finalizer_permitted": False,
                "scheduler_submission_count": len(scope_jobs),
                "execution_task_count": sum(
                    len(job.execution_group.tasks) if job.execution_group else 1
                    for job in scope_jobs
                ),
                "array_submission_count": sum(
                    1 for job in scope_jobs if job.execution_group is not None
                ),
            },
        )
        return ClippedInferencePlan(
            run_label=label,
            workflow_id=workflow_id,
            workflow_scope=scope,
            repo=repo,
            palette_commit=repo_commit,
            registry=registry_path,
            run_root=run_root,
            targets=tuple(targets),
            target_plans=tuple(target_payloads),
            model_bindings={
                "detection": detection_binding,
                "pose": pose_binding,
            },
            max_active_targets=max_active_targets,
            cleanup_nrs_after_success=False,
            resume_existing_detections=resume_existing_detections,
            encoded_mask_packages=False,
            subject_mask_publication_profile=subject_mask_publication_profile,
            keypoint_publication_profile=resolved_keypoint_profile,
            keypoint_pose_schema_binding=pose_schema_binding,
            keypoint_preprocessing_manifest=keypoint_preprocessing,
            keypoint_model_input_contract={
                **model_input_contract.to_json(),
                "snapshot_path": str(
                    run_root / "contracts" / "pose_model_input_contract.json"
                ),
            },
            keypoint_model_input_runtime=model_input_runtime.to_json(),
            keypoint_model_input_contract_document=model_input_contract.document,
            detect_array_concurrency=int(detect_array_concurrency),
            gpu_array_concurrency=int(gpu_array_concurrency),
            cache_array_concurrency=int(cache_array_concurrency),
            mask_package_array_concurrency=int(mask_package_array_concurrency),
            detect_refine_bundle_concurrency=int(detect_refine_bundle_concurrency),
            registered_gate_requirement=gate_requirement,
            registered_gate_run=gate_run,
            selection_policy_id=policy_id,
            lsf_workflow=workflow,
        )

    campaign_job_start = len(jobs)
    registry_key = "registry_finalize"
    registry_report = run_root / "registry" / "reconcile.json"
    registry_command = [
        "scripts/py",
        "-m",
        "fisheye.cluster.clipped_inference_registry_finalize",
        "--plan",
        str(run_root / "plan.json"),
        "--output-json",
        str(registry_report),
    ]
    jobs.append(
        _job(
            workflow_id=workflow_id,
            repo=repo,
            run_root=run_root,
            job_key=registry_key,
            stage="registry_finalize",
            command=registry_command,
            resources=cpu,
            upstream=tuple(target_terminal_keys),
            expected_outputs=(registry_report,),
        )
    )
    if cleanup_nrs_after_success:
        cleanup_report = run_root / "cleanup" / "nrs_cleanup.json"
        jobs.append(
            _job(
                workflow_id=workflow_id,
                repo=repo,
                run_root=run_root,
                job_key="nrs_cleanup",
                stage="nrs_cleanup",
                command=(
                    "scripts/py",
                    "-m",
                    "fisheye.cluster.clipped_inference_cleanup",
                    "--plan",
                    str(run_root / "plan.json"),
                    "--cache-root",
                    str(cache_root.expanduser().resolve()),
                    "--package-root",
                    str(package_root.expanduser().resolve()),
                    "--apply",
                    "--output-json",
                    str(cleanup_report),
                ),
                resources=LsfResources(
                    queue="short", ncores=1, mem_gb=4, walltime="1:00"
                ),
                upstream=(registry_key,),
                expected_outputs=(cleanup_report,),
            )
        )
    fragments.append(
        LsfWorkflowFragment(
            fragment_id="campaign_finalize",
            jobs=tuple(jobs[campaign_job_start:]),
            requires=tuple(
                f"validated_analysis:{safe_component(target.target_id, default='target', max_length=56)}"
                for target in targets
            ),
            provides=(
                ("registry_reconciled", "nrs_cache_cleaned")
                if cleanup_nrs_after_success
                else ("registry_reconciled",)
            ),
            metadata={
                "module": "campaign_finalize",
                "target_count": len(targets),
                "cleanup_nrs_after_success": cleanup_nrs_after_success,
            },
        )
    )

    planned_job_keys = [job.job_key for fragment in fragments for job in fragment.jobs]
    duplicate_job_keys = sorted(
        key for key, count in Counter(planned_job_keys).items() if count > 1
    )
    if duplicate_job_keys:
        raise ValueError(
            "Clipped inference fragments contain duplicate jobs: "
            + ", ".join(duplicate_job_keys)
        )
    workflow = compose_lsf_workflow(
        workflow_id=workflow_id,
        family=FAMILY,
        fragments=tuple(fragments),
        metadata={
            "workflow_scope": "full",
            "target_count": len(targets),
            "clip_count": sum(len(target["clips"]) for target in target_payloads),
            "model_bindings_are_exact": True,
            "all_compute_runs_under_lsf": True,
            "resume_existing_detections": resume_existing_detections,
            "scheduler_submission_count": len(jobs),
            "execution_task_count": sum(
                len(job.execution_group.tasks) if job.execution_group else 1
                for job in jobs
            ),
            "array_submission_count": sum(
                1
                for job in jobs
                if job.execution_group is not None
                and job.execution_group.mode is LsfExecutionMode.ARRAY
            ),
            "bundle_submission_count": sum(
                1
                for job in jobs
                if job.execution_group is not None
                and job.execution_group.mode is LsfExecutionMode.BUNDLE
            ),
            "registered_dish_geometry": {
                "gate_requirement": gate_requirement,
                "gate_run": gate_run,
                "selection_policy_id": policy_id,
            },
        },
    )
    return ClippedInferencePlan(
        run_label=label,
        workflow_id=workflow_id,
        workflow_scope=scope,
        repo=repo,
        palette_commit=repo_commit,
        registry=registry_path,
        run_root=run_root,
        targets=tuple(targets),
        target_plans=tuple(target_payloads),
        model_bindings={
            "detection": detection_binding,
            "pose": pose_binding,
            "subject_masks": subject_binding,
        },
        max_active_targets=max_active_targets,
        cleanup_nrs_after_success=cleanup_nrs_after_success,
        resume_existing_detections=resume_existing_detections,
        encoded_mask_packages=encoded_mask_packages,
        subject_mask_publication_profile=subject_mask_publication_profile,
        keypoint_publication_profile=resolved_keypoint_profile,
        keypoint_pose_schema_binding=pose_schema_binding,
        keypoint_preprocessing_manifest=keypoint_preprocessing,
        keypoint_model_input_contract=(
            model_input_contract.to_json()
            if model_input_contract is not None
            else None
        ),
        keypoint_model_input_runtime=(
            model_input_runtime.to_json()
            if model_input_runtime is not None
            else None
        ),
        keypoint_model_input_contract_document=(
            model_input_contract.document
            if model_input_contract is not None
            else None
        ),
        detect_array_concurrency=int(detect_array_concurrency),
        gpu_array_concurrency=int(gpu_array_concurrency),
        cache_array_concurrency=int(cache_array_concurrency),
        mask_package_array_concurrency=int(mask_package_array_concurrency),
        detect_refine_bundle_concurrency=int(detect_refine_bundle_concurrency),
        registered_gate_requirement=gate_requirement,
        registered_gate_run=gate_run,
        selection_policy_id=policy_id,
        lsf_workflow=workflow,
        eye_assignment_method=eye_assignment_method,
        subject_mask_quality_recipe=subject_mask_quality_recipe,
    )


def materialize_plan_bundle(plan: ClippedInferencePlan) -> dict[str, Any]:
    payload = plan.to_json()
    plan_path = plan.run_root / "plan.json"
    lsf_path = plan.run_root / "lsf_plan.json"
    contract_documents: tuple[tuple[Path, Mapping[str, Any]], ...] = tuple(
        item
        for item in (
            (
                plan.run_root / "contracts" / "keypoint_pose_schema_binding.json",
                plan.keypoint_pose_schema_binding,
            ),
            (
                plan.run_root / "contracts" / "keypoint_preprocessing.json",
                plan.keypoint_preprocessing_manifest,
            ),
            (
                plan.run_root / "contracts" / "pose_model_input_contract.json",
                plan.keypoint_model_input_contract_document,
            ),
        )
        if item[1] is not None
    )
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(
                f"Run root contains a different immutable plan: {plan_path}"
            )
        expected_lsf = plan.lsf_workflow.to_json()
        if (
            not lsf_path.is_file()
            or json.loads(lsf_path.read_text(encoding="utf-8")) != expected_lsf
        ):
            raise FileExistsError(
                f"Run root has mismatched LSF plan evidence: {lsf_path}"
            )
        for target_payload in plan.target_plans:
            detection_plan_path = Path(str(target_payload["detection_plan_path"]))
            if not detection_plan_path.is_file():
                raise FileExistsError(
                    f"Run root is missing immutable detection-plan evidence: {detection_plan_path}"
                )
        for contract_path, contract_document in contract_documents:
            if (
                not contract_path.is_file()
                or json.loads(contract_path.read_text(encoding="utf-8"))
                != dict(contract_document)
            ):
                raise FileExistsError(
                    "Run root has missing or mismatched immutable keypoint contract "
                    f"evidence: {contract_path}"
                )
        return existing
    for name in (
        "logs",
        "status",
        "progress",
        "targets",
        "cache_jobs",
        "ledger",
        "hybrid_crop",
        "receipts",
        "validation",
        "registry",
        "cleanup",
        "contracts",
    ):
        (plan.run_root / name).mkdir(parents=True, exist_ok=True)
    for contract_path, contract_document in contract_documents:
        write_json_snapshot(contract_path, dict(contract_document))
    for target_payload in plan.target_plans:
        target_safe = safe_component(
            str(target_payload["target_id"]), default="target", max_length=56
        )
        target_dir = plan.run_root / "targets" / target_safe
        target_dir.mkdir(parents=True, exist_ok=True)
        target = next(
            item
            for item in plan.targets
            if item.target_id == target_payload["target_id"]
        )
        indexes = target_recording_indexes(target)
        if plan.workflow_scope == WORKFLOW_SCOPE_DOWNSTREAM:
            authority = target_payload["native_detection_authority"]
            detection_plan = {
                "schema": "palette.clipped_downstream_layout_plan.v1",
                "workflow_id": str(target_payload["target_label"]),
                "recording_id": target.recording_id,
                "analysis_zarr": str(target.analysis_zarr),
                "external_refined_detect_run": (target.finalized_refined_detect_run),
                "work_units": _clipped_layout_work_units(
                    target,
                    camera_serial=str(authority["camera_serial"]),
                    clip_index_path=indexes.recording_clip_index,
                ),
            }
        else:
            detection_binding = plan.model_bindings["detection"]
            detection_plan = _artifact_backed_detection_plan(
                build_detection_plan(
                    target.recording_dir,
                    analysis_zarr=target.analysis_zarr,
                    model=detection_binding.path,
                    config=(
                        plan.repo / "configs" / "fisheye" / "yolo_detect_config.yaml"
                    ),
                    workflow_id=str(target_payload["target_label"]),
                    output_dir=target_dir / "detection_artifacts",
                    clip_index_path=indexes.recording_clip_index,
                )
            )
        write_json_snapshot(target_dir / "detection_plan.json", detection_plan)
    write_json_snapshot(plan_path, payload)
    write_json_snapshot(lsf_path, plan.lsf_workflow.to_json())
    return payload


def apply_plan(
    plan: ClippedInferencePlan,
    *,
    runner: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    submission = plan.run_root / "lsf_submission.json"
    if submission.exists():
        raise FileExistsError(f"Submission evidence already exists: {submission}")
    materialize_plan_bundle(plan)
    return submit_lsf_workflow(
        plan.lsf_workflow,
        cwd=plan.repo,
        plan_path=plan.run_root / "lsf_plan.json",
        submission_path=submission,
        runner=runner,
    )


def build_ssh_bsub_runner(submit_host: str) -> CommandRunner:
    """Return a runner that uses the Citrus poller only for individual bsub calls."""

    host = str(submit_host).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+", host):
        raise ValueError(f"Unsafe LSF submit host: {submit_host!r}")

    def runner(
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        text: bool = True,
        capture_output: bool = True,
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        argv = [str(value) for value in command]
        if not argv or argv[0] != "bsub":
            raise ValueError("The Citrus submission runner accepts only bsub commands.")
        remote_cwd = Path(cwd or DEFAULT_REPO).expanduser()
        remote_command = f"cd {shell_join((remote_cwd,))} && {shell_join(argv)}"
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, remote_command],
            text=text,
            capture_output=capture_output,
        )

    return runner


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflow-scope",
        choices=WORKFLOW_SCOPES,
        default=WORKFLOW_SCOPE_FULL,
        help=(
            "Compose the full analysis DAG (default), the canonical clipped "
            "keypoint publication chain, stop after canonical recording-level "
            "refined detections, or start downstream analysis from an exact "
            "finalized refined-detection run."
        ),
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--pose-model-input-contract",
        type=Path,
        help=(
            "Required for --workflow-scope keypoints. The verified model-input "
            "contract determines crop, submitted, network, and stride extents."
        ),
    )
    parser.add_argument(
        "--detection-set-id",
        help="Required for full, keypoints, and detection workflow scopes.",
    )
    parser.add_argument(
        "--detection-run-id",
        help="Required for full, keypoints, and detection workflow scopes.",
    )
    parser.add_argument(
        "--pose-set-id",
        help="Required for full, keypoints, and downstream workflow scopes.",
    )
    parser.add_argument(
        "--pose-run-id",
        help="Required for full, keypoints, and downstream workflow scopes.",
    )
    parser.add_argument(
        "--subject-mask-set-id",
        help="Required for full and downstream workflow scopes.",
    )
    parser.add_argument(
        "--subject-mask-run-id",
        help="Required for full and downstream workflow scopes.",
    )
    parser.add_argument("--subject-mask-coverage-class", default="dense_all_components")
    parser.add_argument(
        "--subject-mask-component-coverage-key", default="body+eyes+swim_bladder"
    )
    parser.add_argument("--subject-mask-label-schema-id", default="subject_v1_union")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE_ROOT)
    parser.add_argument(
        "--submit-host",
        default=os.environ.get("PALETTE_LSF_SUBMIT_HOST", "login1-citrus-poller"),
        help="SSH poller used only for individual bsub commands in --apply mode.",
    )
    parser.add_argument(
        "--cache-bundle-size",
        type=int,
        default=8,
        help=(
            "Clip caches per one-L4 decode bundle (default: 8, selected from the "
            "2026-07-17 L4 concurrency canary)."
        ),
    )
    parser.add_argument("--max-active-targets", type=int, default=3)
    parser.add_argument(
        "--eye-assignment-method",
        choices=EYES_UNION_ASSIGNMENT_METHODS,
        default=EYES_UNION_ASSIGNMENT_METHOD,
        help=(
            "eyes_union assignment method rendered into every clip-package "
            "finalizer job and recorded in plan.json when non-default "
            f"(default: {EYES_UNION_ASSIGNMENT_METHOD})."
        ),
    )
    parser.add_argument(
        "--subject-mask-quality-recipe",
        choices=subject_mask_quality_recipe_names(),
        default=None,
        help=(
            "Opt-in subject-mask quality recipe rendered into every clip-package "
            "finalizer and the bundle publisher, and recorded in plan.json only "
            "when selected (default: the existing recipe, nothing rendered)."
        ),
    )
    parser.add_argument("--detect-array-concurrency", type=int, default=8)
    parser.add_argument(
        "--gpu-array-concurrency",
        type=int,
        default=4,
        help=(
            "Per-array GPU task limit. Keypoint and subject-mask arrays may run "
            "together, so their combined recording-level maximum is twice this value."
        ),
    )
    parser.add_argument("--cache-array-concurrency", type=int, default=2)
    parser.add_argument("--mask-package-array-concurrency", type=int, default=4)
    parser.add_argument("--detect-refine-bundle-concurrency", type=int, default=4)
    parser.add_argument(
        "--keypoint-gpu-queue",
        choices=("gpu_t4", "gpu_l4"),
        default="gpu_t4",
        help="GPU queue for downstream keypoint clip arrays.",
    )
    parser.add_argument(
        "--subject-mask-gpu-queue",
        choices=("gpu_l4", "gpu_t4"),
        default="gpu_l4",
        help="GPU queue for downstream subject-mask clip arrays.",
    )
    parser.add_argument(
        "--registered-gate-requirement",
        choices=tuple(sorted(REGISTERED_GATE_REQUIREMENTS)),
        default="off",
    )
    parser.add_argument(
        "--registered-gate-run",
        help=(
            "Consume an exact existing gate. Omit with requirement=required to "
            "materialize a target-specific gate from each active geometry selection."
        ),
    )
    parser.add_argument(
        "--selection-policy-id",
        choices=("manual_review_only_v1", "corroborated_acquisition_v1"),
        default="manual_review_only_v1",
    )
    parser.add_argument("--no-cleanup-nrs-after-success", action="store_true")
    parser.add_argument(
        "--canonical-keypoints-from-hybrid-provider",
        action="store_true",
        help=(
            "Downstream scope only: admit the per-clip pose shards against the "
            "hybrid crop provider and publish direct-hybrid terminal evidence. "
            "Requires --pose-model-input-contract and --hybrid-crop-native-shape."
        ),
    )
    parser.add_argument(
        "--replace-active-keypoint-bundle",
        action="store_true",
        help=(
            "Allow the canonical chain to replace a keypoint bundle that is "
            "already active (the activation plan records the prior authority)."
        ),
    )
    parser.add_argument(
        "--hybrid-crop-native-shape",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
    )
    parser.add_argument(
        "--activate-subject-mask-bundle",
        action="store_true",
        help=(
            "Downstream scope only: technically activate each target's "
            "published subject-mask bundle after validation passes."
        ),
    )
    parser.add_argument(
        "--resume-existing-detections",
        action="store_true",
        help=(
            "Reuse complete imported detection groups after exact receipt and provenance "
            "validation; all later outputs must still be absent."
        ),
    )
    parser.add_argument(
        "--encoded-mask-packages",
        action="store_true",
        help="Emit v2 globally aligned encoded mask packages and use direct chunk publication.",
    )
    parser.add_argument(
        "--subject-mask-publication-profile",
        choices=SUBJECT_MASK_PUBLICATION_PROFILES,
        default=SUBJECT_MASK_PUBLICATION_RECEIPT_COMPOSED,
        help=(
            "Receipt-composed is the current default; streaming_rollback_v1 "
            "retains the former serial validation/publication path."
        ),
    )
    parser.add_argument(
        "--keypoint-publication-profile",
        choices=KEYPOINT_PUBLICATION_PROFILES,
        default=STRICT_V2_KEYPOINT_PUBLICATION_PROFILE,
        help=(
            "Strict-v2 is the fail-closed default. The compatibility profile "
            "explicitly permits the ordinary shard aggregator and is not a "
            "canonical keypoint publication."
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    targets = load_target_manifest(args.manifest)
    plan = build_plan(
        targets=targets,
        run_label=args.run_label,
        repo=args.repo,
        registry_path=args.registry,
        run_root=args.run_root,
        detection_set_id=args.detection_set_id,
        detection_run_id=args.detection_run_id,
        workflow_scope=args.workflow_scope,
        pose_set_id=args.pose_set_id,
        pose_run_id=args.pose_run_id,
        pose_model_input_contract_path=args.pose_model_input_contract,
        subject_mask_set_id=args.subject_mask_set_id,
        subject_mask_run_id=args.subject_mask_run_id,
        subject_mask_coverage_class=args.subject_mask_coverage_class,
        subject_mask_component_coverage_key=args.subject_mask_component_coverage_key,
        subject_mask_label_schema_id=args.subject_mask_label_schema_id,
        cache_root=args.cache_root,
        package_root=args.package_root,
        cache_bundle_size=args.cache_bundle_size,
        max_active_targets=args.max_active_targets,
        cleanup_nrs_after_success=not args.no_cleanup_nrs_after_success,
        resume_existing_detections=args.resume_existing_detections,
        encoded_mask_packages=args.encoded_mask_packages,
        subject_mask_publication_profile=args.subject_mask_publication_profile,
        keypoint_publication_profile=args.keypoint_publication_profile,
        detect_array_concurrency=args.detect_array_concurrency,
        gpu_array_concurrency=args.gpu_array_concurrency,
        cache_array_concurrency=args.cache_array_concurrency,
        mask_package_array_concurrency=args.mask_package_array_concurrency,
        detect_refine_bundle_concurrency=args.detect_refine_bundle_concurrency,
        keypoint_gpu_queue=args.keypoint_gpu_queue,
        subject_mask_gpu_queue=args.subject_mask_gpu_queue,
        registered_gate_requirement=args.registered_gate_requirement,
        registered_gate_run=args.registered_gate_run,
        selection_policy_id=args.selection_policy_id,
        activate_subject_mask_bundle=args.activate_subject_mask_bundle,
        canonical_keypoints_from_hybrid_provider=(
            args.canonical_keypoints_from_hybrid_provider
        ),
        hybrid_crop_native_shape_hw=(
            tuple(args.hybrid_crop_native_shape)
            if args.hybrid_crop_native_shape is not None
            else None
        ),
        replace_active_keypoint_bundle=args.replace_active_keypoint_bundle,
        eye_assignment_method=args.eye_assignment_method,
        subject_mask_quality_recipe=args.subject_mask_quality_recipe,
    )
    result = (
        apply_plan(plan, runner=build_ssh_bsub_runner(args.submit_host))
        if args.apply
        else materialize_plan_bundle(plan)
    )
    summary = {
        "status": "submitted" if args.apply else "dry_run",
        "workflow_scope": plan.workflow_scope,
        "plan_path": str(plan.run_root / "plan.json"),
        "lsf_plan_path": str(plan.run_root / "lsf_plan.json"),
        "target_count": len(plan.targets),
        "clip_count": sum(len(target["clips"]) for target in plan.target_plans),
        "job_count": len(plan.lsf_workflow.jobs),
        "execution_task_count": int(
            plan.lsf_workflow.metadata["execution_task_count"]
            if plan.lsf_workflow.metadata is not None
            else len(plan.lsf_workflow.jobs)
        ),
        "models": {
            name: binding.to_json() for name, binding in plan.model_bindings.items()
        },
        "result": result if args.apply else None,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    else:
        print(
            f"{summary['status']}: {summary['target_count']} targets, "
            f"{summary['clip_count']} clips, {summary['job_count']} LSF submissions, "
            f"{summary['execution_task_count']} execution tasks"
        )
        print(f"Plan: {summary['plan_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
