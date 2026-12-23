"""Plan explicit whole-recording keypoint prediction and refinement LSF jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from fisheye.cluster.keypoints.common import (
    DEFAULT_KEYPOINT_FRAME_SHARD_ROWS,
    DEFAULT_KEYPOINT_ROI_SHARD_ROWS,
    DEFAULT_ZEBRAFISH_MIN_ROI_SIZE,
    FlatRoiCacheBinding,
    KeypointInputCapability,
    KeypointRunNames,
    PoseModelBinding,
    build_keypoint_run_names,
    build_prediction_job,
    build_refinement_job,
    resolve_pose_model_binding,
    resolve_keypoint_v2_publication_storage,
    safe_component,
    validate_flat_roi_cache_binding,
    validate_keypoint_input_dag,
    validate_crop_run_provider_record,
    validate_registered_geometry_crop_authority,
    validate_registered_analysis_zarr,
    validate_registered_recording_dir,
)
from fisheye.cluster.keypoints.roi_cache import (
    DEFAULT_ROI_CACHE_CLEANUP_RESOURCES,
    DEFAULT_ROI_CACHE_CLEANUP_ROOT,
    ROI_CACHE_BUILD_RECORD_KEY,
    ROI_CACHE_POLICIES,
    ROI_CACHE_POLICY_BUILD_MISSING,
    ROI_CACHE_POLICY_EXISTING,
    RoiCacheBuildOptions,
    RoiCacheBuildPlan,
    build_roi_cache_cleanup_job,
    plan_missing_roi_cache_builds,
    roi_cache_build_record,
    write_roi_cache_contracts,
)
from fisheye.cluster.keypoints.tailcyclenet import (
    DEFAULT_TAILCYCLENET_FRAME_CHECK_COUNT,
    DEFAULT_TAILCYCLENET_MAX_RAM_GB,
    DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES,
    KEYPOINT_PRODUCER_TAILCYCLENET,
    TailCycleNetProducerBinding,
    TailCycleNetProducerRequest,
    build_tailcyclenet_prediction_job,
    require_tailcyclenet_cache,
    resolve_tailcyclenet_producer_binding,
)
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
from fisheye.cluster.lsf.runtime import RUNTIME_JOB_ID_TOKEN, build_runtime_command
from fisheye.cluster.registry_update_policy import (
    DEFERRED_REGISTRY_UPDATE_KEY,
    deferred_registry_update_record,
)
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
from fisheye.shared.model_input_transform import (
    ModelInputTransform,
)
from fisheye.shared.pose_model_input_contract import (
    PoseModelInputContractBinding,
    PoseModelInputRuntimePlan,
    load_pose_model_input_contract,
)


TARGET_MANIFEST_SCHEMA = "palette.whole_recording_keypoint_targets.v1"
PLAN_SCHEMA = "palette.whole_recording_keypoint_bsub_plan.v5"
# A plan whose keypoint producer is not the registered 5-point Ultralytics model
# is written in this grammar: it carries a ``keypoint_producer`` record and none
# of the registry-model or model-input-contract fields.  Ultralytics plans keep
# the v5 grammar byte for byte.
PRODUCER_PLAN_SCHEMA = "palette.whole_recording_keypoint_bsub_plan.v6"
KEYPOINT_PRODUCER_ULTRALYTICS = "ultralytics"
KEYPOINT_PRODUCERS = (KEYPOINT_PRODUCER_ULTRALYTICS, KEYPOINT_PRODUCER_TAILCYCLENET)
DEFAULT_ULTRALYTICS_PREDICTION_RESOURCES = LsfResources(
    queue="gpu_l4", ncores=4, mem_gb=32, gpus=1
)
DEFAULT_ULTRALYTICS_POSE_SCHEMA = "traditional_v2"
DEFAULT_ULTRALYTICS_BATCH_SIZE = 256
DEFAULT_ULTRALYTICS_DEVICE = "0"
DEFAULT_ULTRALYTICS_PROGRESS_EVERY_BATCHES = 1
NORMALIZED_TARGETS_SCHEMA = "palette.whole_recording_keypoint_targets.normalized.v1"
DEFAULT_GROUPS_REPO = Path("/groups/johnson/johnsonlab/jeremy/gitrepos/palette")
DEFAULT_REGISTRY = Path(
    "/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite"
)


def _repo_head_commit(repo: Path) -> str:
    result = subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "--verify", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip().lower()


@dataclass(frozen=True)
class WholeRecordingTarget:
    target_id: str
    recording_id: str
    recording_dir: Path
    analysis_zarr: Path
    roi_cache_manifest: Path
    crop_run: str | None
    roi_provider_record_sha256: str | None
    geometry_crop_run: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "recording_dir": str(self.recording_dir),
            "analysis_zarr": str(self.analysis_zarr),
            "roi_cache_manifest": str(self.roi_cache_manifest),
        }


@dataclass(frozen=True)
class PlannedWholeRecordingTarget:
    """One planned recording.

    The registered-model fields (``model`` and the four ``model_input_*``
    fields) describe the Ultralytics producer and are ``None`` for any other
    producer, which is described by ``keypoint_producer`` instead.
    """

    target: WholeRecordingTarget
    model: PoseModelBinding | None
    cache: FlatRoiCacheBinding
    roi_provider: Mapping[str, Any] | None
    model_input_contract: PoseModelInputContractBinding | None
    model_input_runtime: PoseModelInputRuntimePlan | None
    model_input_transform: ModelInputTransform | None
    model_input_stride: int | None
    input_capability: KeypointInputCapability
    run_names: KeypointRunNames
    expected_keypoint_group: Path
    expected_keypoint_quality_group: Path
    expected_refined_keypoint_group: Path
    expected_body_frame_group: Path
    finalization_result: Path
    prediction_job_key: str
    refinement_job_key: str
    keypoint_producer: TailCycleNetProducerBinding | None = None

    def __post_init__(self) -> None:
        ultralytics_fields = (
            self.model,
            self.model_input_contract,
            self.model_input_runtime,
            self.model_input_transform,
            self.model_input_stride,
        )
        if self.keypoint_producer is None:
            if any(value is None for value in ultralytics_fields):
                raise ValueError(
                    "An Ultralytics planned target requires its registered model "
                    "and model-input fields."
                )
        elif any(value is not None for value in ultralytics_fields):
            raise ValueError(
                "A planned target with a keypoint producer record cannot also "
                "carry registered-model or model-input fields."
            )

    def to_json(self) -> dict[str, Any]:
        roi_provider = (
            dict(self.roi_provider) if self.roi_provider is not None else None
        )
        if self.keypoint_producer is not None:
            return {
                "target": self.target.to_json(),
                "keypoint_producer": self.keypoint_producer.to_json(),
                "cache": self.cache.to_json(),
                "roi_provider": roi_provider,
                **self._outputs_json(),
            }
        return {
            "target": self.target.to_json(),
            "model": self.model.to_json(),
            "cache": self.cache.to_json(),
            "roi_provider": roi_provider,
            "model_input_contract": self.model_input_contract.to_json(),
            "model_input_runtime": self.model_input_runtime.to_json(),
            "model_input_transform": self.model_input_transform.to_attrs(),
            "model_input_stride": self.model_input_stride,
            **self._outputs_json(),
        }

    def _outputs_json(self) -> dict[str, Any]:
        return {
            "input_capability": self.input_capability.to_json(),
            "run_names": self.run_names.to_json(),
            "expected_keypoint_group": str(self.expected_keypoint_group),
            "expected_keypoint_quality_group": str(
                self.expected_keypoint_quality_group
            ),
            "expected_refined_keypoint_group": str(
                self.expected_refined_keypoint_group
            ),
            "expected_body_frame_group": str(self.expected_body_frame_group),
            "finalization_result": str(self.finalization_result),
            "prediction_job_key": self.prediction_job_key,
            "refinement_job_key": self.refinement_job_key,
        }


@dataclass(frozen=True)
class WholeRecordingWorkflowPlan:
    manifest_path: Path
    manifest_sha256: str
    run_label: str
    repo: Path
    palette_commit: str
    registry: Path
    run_root: Path
    model_set_id: str | None
    model_run_id: str | None
    model_input_contract: PoseModelInputContractBinding | None
    pose_schema: str
    min_roi_size: int
    model_input_stride: int | None
    keypoint_storage: dict[str, Any]
    finalization_execution: dict[str, Any]
    registered_gate_requirement: str
    registered_gate_run: str | None
    targets: tuple[PlannedWholeRecordingTarget, ...]
    registry_finalizer_job_key: str
    lsf_workflow: LsfWorkflow
    keypoint_producer: TailCycleNetProducerBinding | None = None
    deferred_registry_update: Mapping[str, Any] | None = None
    # Present only under the ``build_missing`` cache policy: which caches this
    # plan builds, which it found, and what its cleanup job (if any) may delete.
    roi_cache_build: Mapping[str, Any] | None = None

    @property
    def candidate_validation_job_key(self) -> str:
        """The last job's key, by what the job does.

        ``registry_finalizer_job_key`` is the same value under its historical
        name; the job validates candidates and does not open the registry.
        """

        return self.registry_finalizer_job_key

    @property
    def keypoint_producer_name(self) -> str:
        return (
            KEYPOINT_PRODUCER_ULTRALYTICS
            if self.keypoint_producer is None
            else KEYPOINT_PRODUCER_TAILCYCLENET
        )

    def to_json(self) -> dict[str, Any]:
        head = {
            "manifest_path": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "run_label": self.run_label,
            "repo": str(self.repo),
            "palette_commit": self.palette_commit,
            "registry": str(self.registry),
            "run_root": str(self.run_root),
        }
        if self.keypoint_producer is not None:
            return {
                "schema": PRODUCER_PLAN_SCHEMA,
                **head,
                "keypoint_producer": self.keypoint_producer.to_json(),
                "pose_schema": self.pose_schema,
                "min_roi_size": self.min_roi_size,
                **self._execution_json(),
            }
        return {
            "schema": PLAN_SCHEMA,
            **head,
            "model_set_id": self.model_set_id,
            "model_run_id": self.model_run_id,
            "model_input_contract": self.model_input_contract.to_json(),
            "pose_schema": self.pose_schema,
            "min_roi_size": self.min_roi_size,
            "model_input_stride": self.model_input_stride,
            **self._execution_json(),
        }

    def _execution_json(self) -> dict[str, Any]:
        return {
            "keypoint_storage": self.keypoint_storage,
            "finalization_execution": self.finalization_execution,
            "registered_dish_geometry": {
                "gate_requirement": self.registered_gate_requirement,
                "gate_run": self.registered_gate_run,
            },
            "target_count": len(self.targets),
            "targets": [target.to_json() for target in self.targets],
            "registry_finalizer_job_key": self.registry_finalizer_job_key,
            "lsf_workflow": self.lsf_workflow.to_json(),
            **(
                {DEFERRED_REGISTRY_UPDATE_KEY: dict(self.deferred_registry_update)}
                if self.deferred_registry_update is not None
                else {}
            ),
            **(
                {ROI_CACHE_BUILD_RECORD_KEY: dict(self.roi_cache_build)}
                if self.roi_cache_build is not None
                else {}
            ),
        }


def _resolve_manifest_path(value: object, *, base_dir: Path, field: str) -> Path:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"Target field {field!r} is required.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def load_target_manifest(path: Path) -> tuple[WholeRecordingTarget, ...]:
    manifest_path = path.expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Target manifest must be a JSON object: {manifest_path}")
    if payload.get("schema") != TARGET_MANIFEST_SCHEMA:
        raise ValueError(
            f"Unsupported target manifest schema {payload.get('schema')!r}; "
            f"expected {TARGET_MANIFEST_SCHEMA!r}."
        )
    raw_targets = payload.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("Target manifest requires a non-empty 'targets' array.")

    targets: list[WholeRecordingTarget] = []
    for index, raw in enumerate(raw_targets, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Target {index} must be a JSON object.")
        recording_id = str(raw.get("recording_id") or "").strip()
        if not recording_id:
            raise ValueError(f"Target {index} is missing recording_id.")
        target_id = str(raw.get("target_id") or recording_id).strip()
        if not target_id:
            raise ValueError(f"Target {index} has an empty target_id.")
        crop_run_value = str(raw.get("crop_run") or "").strip()
        geometry_crop_run_value = str(raw.get("geometry_crop_run") or "").strip()
        targets.append(
            WholeRecordingTarget(
                target_id=target_id,
                recording_id=recording_id,
                recording_dir=_resolve_manifest_path(
                    raw.get("recording_dir"),
                    base_dir=manifest_path.parent,
                    field="recording_dir",
                ),
                analysis_zarr=_resolve_manifest_path(
                    raw.get("analysis_zarr"),
                    base_dir=manifest_path.parent,
                    field="analysis_zarr",
                ),
                roi_cache_manifest=_resolve_manifest_path(
                    raw.get("roi_cache_manifest"),
                    base_dir=manifest_path.parent,
                    field="roi_cache_manifest",
                ),
                crop_run=crop_run_value or None,
                roi_provider_record_sha256=(
                    str(raw.get("roi_provider_record_sha256") or "").strip() or None
                ),
                geometry_crop_run=geometry_crop_run_value or None,
            )
        )

    expected_count = payload.get("expected_target_count")
    if expected_count is not None and int(expected_count) != len(targets):
        raise ValueError(
            f"Target manifest expected_target_count is {expected_count}, but contains "
            f"{len(targets)} targets."
        )
    target_ids = [target.target_id for target in targets]
    recording_ids = [target.recording_id for target in targets]
    zarr_paths = [target.analysis_zarr for target in targets]
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("Target manifest target_id values must be unique.")
    if len(set(recording_ids)) != len(recording_ids):
        raise ValueError("Target manifest recording_id values must be unique.")
    if len(set(zarr_paths)) != len(zarr_paths):
        raise ValueError("Target manifest analysis_zarr values must be unique.")
    return tuple(targets)


def _require_target_paths(
    target: WholeRecordingTarget,
    *,
    require_cache_manifest: bool = True,
) -> None:
    if not target.recording_dir.is_dir():
        raise FileNotFoundError(
            f"Recording directory not found for {target.target_id!r}: "
            f"{target.recording_dir}"
        )
    if not target.analysis_zarr.is_dir():
        raise FileNotFoundError(
            f"Analysis Zarr not found for {target.target_id!r}: "
            f"{target.analysis_zarr}"
        )
    try:
        target.analysis_zarr.relative_to(target.recording_dir)
    except ValueError as exc:
        raise ValueError(
            f"Analysis Zarr for {target.target_id!r} is outside its recording "
            f"directory: {target.analysis_zarr}"
        ) from exc
    if require_cache_manifest and not target.roi_cache_manifest.is_file():
        raise FileNotFoundError(
            f"ROI cache manifest not found for {target.target_id!r}: "
            f"{target.roi_cache_manifest}"
        )


def _refuse_output_collisions(
    *,
    target: WholeRecordingTarget,
    run_names: KeypointRunNames,
) -> tuple[Path, Path, Path, Path]:
    keypoint_group = target.analysis_zarr / "keypoints_runs" / run_names.keypoint_run
    refined_group = (
        target.analysis_zarr
        / "refined_keypoints_runs"
        / run_names.refined_keypoint_run
    )
    quality_group = (
        target.analysis_zarr
        / "keypoint_quality_runs"
        / run_names.keypoint_quality_run
    )
    body_frame_group = (
        target.analysis_zarr
        / "analysis"
        / "body_frame_runs"
        / run_names.body_frame_run
    )
    collisions = [
        path
        for path in (keypoint_group, quality_group, refined_group, body_frame_group)
        if path.exists()
    ]
    if collisions:
        raise FileExistsError(
            f"Planned output already exists for {target.target_id!r}: "
            + ", ".join(str(path) for path in collisions)
        )
    return keypoint_group, quality_group, refined_group, body_frame_group


def build_plan(
    *,
    manifest_path: Path,
    run_label: str,
    repo: Path,
    palette_commit: str,
    registry: Path,
    run_root: Path,
    model_set_id: str | None = None,
    model_run_id: str | None = None,
    model_input_contract_path: Path | None = None,
    pose_schema: str,
    min_roi_size: int,
    batch_size: int | None = None,
    device: str | None = None,
    input_mode: str | None = None,
    model_input_stride: int | None = None,
    progress_every_batches: int | None = None,
    keypoint_roi_shard_rows: int | None = DEFAULT_KEYPOINT_ROI_SHARD_ROWS,
    keypoint_frame_shard_rows: int = DEFAULT_KEYPOINT_FRAME_SHARD_ROWS,
    prediction_resources: LsfResources,
    refinement_resources: LsfResources,
    refine_chunk_size: int,
    refine_scheduler: str,
    refine_num_workers: int,
    refine_memory_limit: str | None,
    finalizer_resources: LsfResources,
    cache_bindings: Mapping[str, FlatRoiCacheBinding] | None = None,
    upstream_jobs: Sequence[LsfJob] = (),
    registered_gate_requirement: str = "off",
    registered_gate_run: str | None = None,
    tailcyclenet: TailCycleNetProducerRequest | None = None,
    roi_cache_policy: str = ROI_CACHE_POLICY_EXISTING,
    roi_cache_build_options: RoiCacheBuildOptions | None = None,
    cleanup_roi_caches: bool = False,
    roi_cache_cleanup_allowed_root: Path = DEFAULT_ROI_CACHE_CLEANUP_ROOT,
    roi_cache_cleanup_resources: LsfResources = DEFAULT_ROI_CACHE_CLEANUP_RESOURCES,
) -> WholeRecordingWorkflowPlan:
    """Plan prediction, finalization and candidate validation for each target.

    The keypoint producer is the registered 5-point Ultralytics model unless
    ``tailcyclenet`` is given.  The arguments from ``model_set_id`` to
    ``progress_every_batches`` (except ``pose_schema`` and ``min_roi_size``)
    describe only the Ultralytics producer: all but the optional stride
    assertion are required for it and refused with ``tailcyclenet``.

    Every target's flat ROI cache must exist unless ``roi_cache_policy`` is
    ``build_missing``.  Then a cache build is planned, as the plan's first
    job(s), for each target whose cache is missing; a cache that exists is used
    as it is.  ``cleanup_roi_caches`` adds a last job, after the candidate
    validation, that deletes the caches this plan built and no other.  A caller
    that supplies its own ``cache_bindings`` and ``upstream_jobs`` owns those
    caches and their cleanup.
    """

    if roi_cache_policy not in ROI_CACHE_POLICIES:
        raise ValueError(
            f"roi_cache_policy must be one of {ROI_CACHE_POLICIES}; "
            f"got {roi_cache_policy!r}."
        )
    if roi_cache_policy == ROI_CACHE_POLICY_EXISTING:
        if cleanup_roi_caches:
            raise ValueError(
                "ROI-cache cleanup deletes only caches this plan builds; it needs "
                f"roi_cache_policy={ROI_CACHE_POLICY_BUILD_MISSING!r}. A cache that "
                "already exists is never deleted by this planner."
            )
        if roi_cache_build_options is not None:
            raise ValueError(
                "Cache build options were given, but the cache policy is "
                f"{ROI_CACHE_POLICY_EXISTING!r}: no cache is built."
            )
    elif cache_bindings is not None or tuple(upstream_jobs):
        raise ValueError(
            f"roi_cache_policy={ROI_CACHE_POLICY_BUILD_MISSING!r} plans this "
            "plan's own cache builds; it cannot be combined with caller-supplied "
            "cache_bindings or upstream_jobs."
        )

    ultralytics_only = {
        "model_set_id": model_set_id,
        "model_run_id": model_run_id,
        "model_input_contract_path": model_input_contract_path,
        "batch_size": batch_size,
        "device": device,
        "input_mode": input_mode,
        "model_input_stride": model_input_stride,
        "progress_every_batches": progress_every_batches,
    }
    if tailcyclenet is not None:
        given = sorted(
            name for name, value in ultralytics_only.items() if value is not None
        )
        if given:
            raise ValueError(
                "The TailCycleNet producer takes no Ultralytics model arguments; "
                "refusing " + ", ".join(given) + "."
            )
    else:
        missing = sorted(
            name
            for name, value in ultralytics_only.items()
            if value is None and name != "model_input_stride"
        )
        if missing:
            raise ValueError(
                "The Ultralytics producer requires " + ", ".join(missing) + "."
            )
    resolved_manifest = manifest_path.expanduser().resolve()
    resolved_repo = repo.expanduser().resolve()
    resolved_registry = registry.expanduser().resolve()
    resolved_run_root = run_root.expanduser().resolve()
    resolved_model_input_contract = (
        model_input_contract_path.expanduser().resolve()
        if model_input_contract_path is not None
        else None
    )
    resolved_run_label = safe_component(run_label, default="keypoints")
    normalized_palette_commit = str(palette_commit).strip().lower()
    if (
        len(normalized_palette_commit) != 40
        or any(
            character not in "0123456789abcdef"
            for character in normalized_palette_commit
        )
    ):
        raise ValueError("palette_commit must be one full 40-character Git commit.")
    if not resolved_repo.is_dir() or not (resolved_repo / "scripts" / "py").is_file():
        raise FileNotFoundError(
            f"Palette repository or scripts/py not found: {resolved_repo}"
        )
    if _repo_head_commit(resolved_repo) != normalized_palette_commit:
        raise ValueError(
            "palette_commit does not match the exact HEAD at palette_repo."
        )
    if not resolved_registry.is_file():
        raise FileNotFoundError(f"Palette registry not found: {resolved_registry}")
    if tailcyclenet is None:
        if not str(model_set_id).strip() or not str(model_run_id).strip():
            raise ValueError("Both model_set_id and model_run_id are required.")
        if int(batch_size) <= 0 or int(progress_every_batches) <= 0:
            raise ValueError("Batch size and progress interval must be positive.")
    if int(min_roi_size) <= 0:
        raise ValueError("Minimum zebrafish ROI size must be positive.")
    if tailcyclenet is None:
        if not resolved_model_input_contract.is_file():
            raise FileNotFoundError(
                f"Pose model-input contract not found: {resolved_model_input_contract}"
            )
        if input_mode not in {"model-contract", "numpy-list", "tensor", "auto"}:
            raise ValueError("Unsupported model input-mode assertion.")
        if model_input_stride is not None and (
            type(model_input_stride) is not int or model_input_stride <= 0
        ):
            raise ValueError(
                "Model input stride assertion must be a positive integer."
            )
    if int(refine_chunk_size) <= 0 or int(refine_num_workers) <= 0:
        raise ValueError("Refinement chunk size and worker count must be positive.")
    gate_requirement = str(registered_gate_requirement).strip()
    if gate_requirement not in {"off", "if_available", "required"}:
        raise ValueError(
            "registered_gate_requirement must be off, if_available, or required."
        )
    gate_run = str(registered_gate_run or "").strip() or None
    if gate_requirement == "required" and gate_run is None:
        raise ValueError("Required registered geometry needs one exact gate run.")
    keypoint_storage = resolve_keypoint_v2_publication_storage(
        legacy_roi_shard_rows=keypoint_roi_shard_rows,
        legacy_frame_shard_rows=keypoint_frame_shard_rows,
    )
    finalization_execution = {
        "requested_legacy_controls": {
            "chunk_size": int(refine_chunk_size),
            "scheduler": str(refine_scheduler),
            "num_workers": int(refine_num_workers),
            "memory_limit": refine_memory_limit,
            "effect_on_v2_finalization": "none",
        },
        "effective": {
            "algorithm": "strict_keypoint_v2_chain_finalizer_v1",
            "write_ownership": "serial_whole_physical_units",
            "storage_planning": "shared_byte_planner_per_array",
            "publication": "atomic_per_run_then_single_root_consolidation",
            "selector_activation": False,
        },
    }

    # TailCycleNet's environment, model bytes and pose schema are checked once,
    # before any target is read or any job is planned.
    producer = (
        resolve_tailcyclenet_producer_binding(tailcyclenet, pose_schema=pose_schema)
        if tailcyclenet is not None
        else None
    )

    manifest_bytes = resolved_manifest.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    targets = load_target_manifest(resolved_manifest)
    cache_build: RoiCacheBuildPlan | None = None
    if roi_cache_policy == ROI_CACHE_POLICY_BUILD_MISSING:
        for target in targets:
            _require_target_paths(target, require_cache_manifest=False)
        cache_build = plan_missing_roi_cache_builds(
            targets,
            workflow_id=resolved_run_label,
            repo=resolved_repo,
            run_root=resolved_run_root,
            min_roi_size=int(min_roi_size),
            options=roi_cache_build_options or RoiCacheBuildOptions(),
        )
        # Only the caches this plan builds are supplied; a target whose cache
        # exists is validated from its manifest below, as under ``existing``.
        cache_bindings = dict(cache_build.built)
        upstream_jobs = cache_build.jobs
    run_names = build_keypoint_run_names(resolved_run_label)
    jobs: list[LsfJob] = list(upstream_jobs)
    planned_targets: list[PlannedWholeRecordingTarget] = []
    model_identity: tuple[str, str, str, str] | None = None
    contract_identity: tuple[str, str] | None = None
    selected_contract: PoseModelInputContractBinding | None = None

    for target in targets:
        supplied_cache = (
            cache_bindings.get(target.target_id)
            if cache_bindings is not None
            else None
        )
        _require_target_paths(
            target,
            require_cache_manifest=supplied_cache is None,
        )
        validate_registered_analysis_zarr(
            registry_path=resolved_registry,
            recording_id=target.recording_id,
            analysis_zarr=target.analysis_zarr,
        )
        if producer is None:
            model = resolve_pose_model_binding(
                registry_path=resolved_registry,
                recording_id=target.recording_id,
                recording_dir=target.recording_dir,
                set_id=str(model_set_id),
                run_id=str(model_run_id),
            )
            current_model_identity = (
                model.set_id,
                model.run_id,
                str(model.model_path),
                model.model_sha256,
            )
            if model_identity is None:
                model_identity = current_model_identity
            elif current_model_identity != model_identity:
                raise ValueError(
                    "Exact model set/run resolved to inconsistent deployment artifacts "
                    f"across targets; {target.target_id!r} resolved {current_model_identity}, "
                    f"expected {model_identity}."
                )
            model_contract = load_pose_model_input_contract(
                resolved_model_input_contract,
                model_path=model.model_path,
                expected_set_id=model.set_id,
                expected_run_id=model.run_id,
                expected_model_sha256=model.model_sha256,
            )
            current_contract_identity = (
                model_contract.sha256,
                model_contract.payload_digest,
            )
            if contract_identity is None:
                contract_identity = current_contract_identity
                selected_contract = model_contract
            elif current_contract_identity != contract_identity:
                raise ValueError(
                    "Pose model-input contract resolved inconsistently across targets."
                )
        else:
            # Registered-model resolution also proves the registry holds this
            # recording directory; keep that target check without a model.
            validate_registered_recording_dir(
                registry_path=resolved_registry,
                recording_id=target.recording_id,
                recording_dir=target.recording_dir,
            )
        if supplied_cache is None:
            cache = validate_flat_roi_cache_binding(
                manifest_path=target.roi_cache_manifest,
                analysis_zarr=target.analysis_zarr,
                crop_run=target.crop_run,
                min_roi_size=int(min_roi_size),
            )
        else:
            cache = supplied_cache
            if cache.manifest_path != target.roi_cache_manifest:
                raise ValueError(
                    f"Supplied cache binding for {target.target_id!r} points to "
                    f"{cache.manifest_path}, expected {target.roi_cache_manifest}."
                )
            if target.crop_run is not None and cache.crop_run != target.crop_run:
                raise ValueError(
                    f"Supplied cache binding for {target.target_id!r} uses crop run "
                    f"{cache.crop_run!r}, expected {target.crop_run!r}."
                )
        input_capability = validate_keypoint_input_dag(
            analysis_zarr=target.analysis_zarr,
            cache=cache,
            min_roi_size=int(min_roi_size),
        )
        roi_provider = validate_crop_run_provider_record(
            analysis_zarr=target.analysis_zarr,
            crop_run=cache.crop_run,
            expected_record_sha256=target.roi_provider_record_sha256,
        )
        validate_registered_geometry_crop_authority(
            analysis_zarr=target.analysis_zarr,
            crop_run=cache.crop_run,
            registered_gate_requirement=gate_requirement,
            registered_gate_run=gate_run,
        )
        if producer is None:
            native_shape = (int(cache.shape[1]), int(cache.shape[2]))
            model_input_runtime = model_contract.plan_for_native_shape(native_shape)
            if (
                input_mode != "model-contract"
                and input_mode != model_input_runtime.input_mode
            ):
                raise ValueError(
                    "Requested input mode disagrees with the exact model-input contract: "
                    f"requested={input_mode!r}, contract={model_input_runtime.input_mode!r}."
                )
            if (
                model_input_stride is not None
                and model_input_stride != model_input_runtime.model_stride
            ):
                raise ValueError(
                    "Requested model stride disagrees with the model-input contract: "
                    f"requested={model_input_stride}, contract={model_input_runtime.model_stride}."
                )
        else:
            require_tailcyclenet_cache(
                cache,
                target_id=target.target_id,
                producer_job=next(
                    (job for job in jobs if job.job_key == cache.producer_job_key),
                    None,
                ),
            )
        (
            expected_keypoint,
            expected_quality,
            expected_refined,
            expected_body_frame,
        ) = _refuse_output_collisions(
            target=target,
            run_names=run_names,
        )
        roi_provider_record_sha256 = (
            None if roi_provider is None else str(roi_provider["record_sha256"])
        )
        if producer is None:
            prediction_job = build_prediction_job(
                workflow_id=resolved_run_label,
                target_id=target.target_id,
                recording_dir=target.recording_dir,
                analysis_zarr=target.analysis_zarr,
                registry_path=resolved_registry,
                repo=resolved_repo,
                palette_commit=normalized_palette_commit,
                run_root=resolved_run_root,
                run_names=run_names,
                model=model,
                cache=cache,
                roi_provider_record_sha256=roi_provider_record_sha256,
                model_input_runtime=model_input_runtime,
                pose_schema=pose_schema,
                batch_size=int(batch_size),
                device=device,
                progress_every_batches=int(progress_every_batches),
                resources=prediction_resources,
            )
        else:
            prediction_job = build_tailcyclenet_prediction_job(
                workflow_id=resolved_run_label,
                target_id=target.target_id,
                recording_id=target.recording_id,
                recording_dir=target.recording_dir,
                analysis_zarr=target.analysis_zarr,
                repo=resolved_repo,
                palette_commit=normalized_palette_commit,
                run_root=resolved_run_root,
                run_names=run_names,
                producer=producer,
                cache=cache,
                roi_provider_record_sha256=roi_provider_record_sha256,
                resources=prediction_resources,
            )
        if cache.producer_job_key is not None:
            prediction_job = replace(
                prediction_job,
                dependency=LsfDependency((cache.producer_job_key,)),
            )
        refinement_job = build_refinement_job(
            workflow_id=resolved_run_label,
            target_id=target.target_id,
            analysis_zarr=target.analysis_zarr,
            repo=resolved_repo,
            palette_commit=normalized_palette_commit,
            run_root=resolved_run_root,
            run_names=run_names,
            resources=refinement_resources,
            prediction_job=prediction_job,
            # With a separate crop-geometry run, the finalizer binds that run
            # and treats the cache's crop run as the signed pixel provider.
            crop_run=target.geometry_crop_run or cache.crop_run,
            terminal_crop_run=(
                cache.crop_run if target.geometry_crop_run else None
            ),
            recording_identity=target.recording_id,
        )
        jobs.extend((prediction_job, refinement_job))
        finalization_result = (
            resolved_run_root
            / "finalization"
            / f"{safe_component(target.target_id, default='target', max_length=56)}.json"
        )
        planned_targets.append(
            PlannedWholeRecordingTarget(
                target=target,
                model=model if producer is None else None,
                cache=cache,
                roi_provider=roi_provider,
                model_input_contract=model_contract if producer is None else None,
                model_input_runtime=(
                    model_input_runtime if producer is None else None
                ),
                model_input_transform=(
                    model_input_runtime.transform if producer is None else None
                ),
                model_input_stride=(
                    model_input_runtime.model_stride if producer is None else None
                ),
                input_capability=input_capability,
                run_names=run_names,
                expected_keypoint_group=expected_keypoint,
                expected_keypoint_quality_group=expected_quality,
                expected_refined_keypoint_group=expected_refined,
                expected_body_frame_group=expected_body_frame,
                finalization_result=finalization_result,
                prediction_job_key=prediction_job.job_key,
                refinement_job_key=refinement_job.job_key,
                keypoint_producer=producer,
            )
        )

    if not planned_targets or (producer is None and selected_contract is None):
        raise ValueError("Whole-recording keypoint target manifest is empty.")
    effective_model_input_stride = (
        selected_contract.model_stride if producer is None else None
    )

    finalizer_job_key = "registry_finalize"
    finalizer_job_name = safe_component(
        f"kp_registry_{resolved_run_label}",
        default="keypoint_registry_finalize",
        max_length=120,
    )
    validation_report = (
        resolved_run_root / "registry" / f"registry_finalizer.{RUNTIME_JOB_ID_TOKEN}.json"
    )
    finalizer_worker = (
        str(resolved_repo / "scripts" / "py"),
        "-m",
        "fisheye.cluster.keypoints.registry_finalize",
        str(resolved_run_root),
        "--output-json",
        str(validation_report),
    )
    finalizer_command = build_runtime_command(
        finalizer_worker,
        status_path_template=(
            resolved_run_root
            / "status"
            / f"registry_finalizer.{RUNTIME_JOB_ID_TOKEN}.json"
        ),
        workflow_id=resolved_run_label,
        family="keypoints.whole_recording",
        job_key=finalizer_job_key,
        stage="candidate_validation",
        cwd=resolved_repo,
        environment_overrides={
            REGISTRY_WRITES_DISABLED_ENV: "1",
            "PALETTE_REPO": str(resolved_repo),
            "PALETTE_COMMIT": normalized_palette_commit,
        },
        expected_output_templates=(str(validation_report),),
        python_launcher=(str(resolved_repo / "scripts" / "py"),),
    )
    refinement_job_keys = tuple(
        target.refinement_job_key for target in planned_targets
    )
    jobs.append(
        LsfJob(
            job_key=finalizer_job_key,
            job_name=finalizer_job_name,
            command=finalizer_command,
            resources=finalizer_resources,
            stdout_path=resolved_run_root / "logs" / f"{finalizer_job_name}.%J.out",
            stderr_path=resolved_run_root / "logs" / f"{finalizer_job_name}.%J.err",
            dependency=LsfDependency(refinement_job_keys),
            metadata={
                "target_count": len(planned_targets),
                "candidate_validation_only": True,
                "selector_activation": False,
                "registry_mutation": False,
                "registry_access": "none",
                "palette_repo": str(resolved_repo),
                "palette_commit": normalized_palette_commit,
            },
        )
    )
    roi_cache_build: dict[str, Any] | None = None
    if cache_build is not None:
        cleanup_job: LsfJob | None = None
        if cleanup_roi_caches and cache_build.built:
            # The deletion waits on the candidate validation, the plan's last
            # check of its outputs, and lists only the caches built above.
            cleanup_job = build_roi_cache_cleanup_job(
                workflow_id=resolved_run_label,
                repo=resolved_repo,
                palette_commit=normalized_palette_commit,
                run_root=resolved_run_root,
                built=cache_build.built,
                jobs=jobs,
                gate_job_key=finalizer_job_key,
                allowed_root=roi_cache_cleanup_allowed_root,
                resources=roi_cache_cleanup_resources,
            )
            jobs.append(cleanup_job)
        roi_cache_build = roi_cache_build_record(
            cache_build,
            cleanup_requested=bool(cleanup_roi_caches),
            cleanup_job=cleanup_job,
            validation_report_template=validation_report,
        )
    workflow = LsfWorkflow(
        workflow_id=resolved_run_label,
        family="keypoints.whole_recording",
        jobs=tuple(jobs),
        metadata={
            "plan_schema": PLAN_SCHEMA if producer is None else PRODUCER_PLAN_SCHEMA,
            "manifest_path": str(resolved_manifest),
            "manifest_sha256": manifest_sha256,
            "palette_repo": str(resolved_repo),
            "palette_commit": normalized_palette_commit,
            **(
                {
                    "model_input_contract": selected_contract.to_json(),
                    "model_input_stride": effective_model_input_stride,
                }
                if producer is None
                else {"keypoint_producer": producer.to_json()}
            ),
            "target_count": len(planned_targets),
            "keypoint_storage": keypoint_storage,
            "finalization_execution": finalization_execution,
            "registered_dish_geometry": {
                "gate_requirement": gate_requirement,
                "gate_run": gate_run,
            },
        },
    )
    return WholeRecordingWorkflowPlan(
        manifest_path=resolved_manifest,
        manifest_sha256=manifest_sha256,
        run_label=resolved_run_label,
        repo=resolved_repo,
        palette_commit=normalized_palette_commit,
        registry=resolved_registry,
        run_root=resolved_run_root,
        model_set_id=str(model_set_id) if producer is None else None,
        model_run_id=str(model_run_id) if producer is None else None,
        model_input_contract=selected_contract,
        pose_schema=str(pose_schema),
        min_roi_size=int(min_roi_size),
        model_input_stride=effective_model_input_stride,
        keypoint_storage=keypoint_storage,
        finalization_execution=finalization_execution,
        registered_gate_requirement=gate_requirement,
        registered_gate_run=gate_run,
        targets=tuple(planned_targets),
        registry_finalizer_job_key=finalizer_job_key,
        lsf_workflow=workflow,
        keypoint_producer=producer,
        # No job of this plan updates the registry, and its last job does not
        # open it.  The registry has one writer, on the workstation: after the
        # run, one registry_rescan over these Zarrs.
        deferred_registry_update=deferred_registry_update_record(
            registry_path=resolved_registry,
            analysis_zarrs=[
                planned.target.analysis_zarr for planned in planned_targets
            ],
            omitted_job_keys=(),
        ),
        roi_cache_build=roi_cache_build,
    )


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_temp_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
        text=True,
    )
    temp_path = Path(raw_temp_path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def materialize_plan_bundle(plan: WholeRecordingWorkflowPlan) -> dict[str, Any]:
    """Persist the reviewed target list and exact DAG before any submission."""

    plan.run_root.mkdir(parents=True, exist_ok=True)
    for name in ("logs", "progress", "status", "registry"):
        (plan.run_root / name).mkdir(parents=True, exist_ok=True)
    if plan.roi_cache_build is not None:
        names = ["cache", "cache_contracts"]
        if plan.roi_cache_build["cleanup"] is not None:
            names.append("cleanup")
        for name in names:
            (plan.run_root / name).mkdir(parents=True, exist_ok=True)
    plan_path = plan.run_root / "plan.json"
    payload = plan.to_json()
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(
                f"Run root already contains a different plan: {plan_path}"
            )
    write_json_snapshot(plan_path, payload)
    write_json_snapshot(plan.run_root / "lsf_plan.json", plan.lsf_workflow.to_json())
    if plan.roi_cache_build is not None:
        # Each cache build job checks what it built against this contract.
        built_target_ids = set(plan.roi_cache_build["built_target_ids"])
        write_roi_cache_contracts(
            plan.run_root,
            {
                target.target.target_id: target.cache
                for target in plan.targets
                if target.target.target_id in built_target_ids
            },
        )
    write_json_snapshot(
        plan.run_root / "targets.normalized.json",
        {
            "schema": NORMALIZED_TARGETS_SCHEMA,
            "source_manifest": str(plan.manifest_path),
            "source_manifest_sha256": plan.manifest_sha256,
            "target_count": len(plan.targets),
            "targets": [target.to_json() for target in plan.targets],
        },
    )
    _write_text_atomic(
        plan.run_root / "zarr_paths.txt",
        "".join(f"{target.target.analysis_zarr}\n" for target in plan.targets),
    )
    return payload


def apply_plan(
    plan: WholeRecordingWorkflowPlan,
    *,
    runner: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    """Persist and submit the exact workflow.  This is the only bsub path."""

    if (plan.run_root / "lsf_submission.json").exists():
        raise FileExistsError(
            f"Submission evidence already exists: {plan.run_root / 'lsf_submission.json'}"
        )
    materialize_plan_bundle(plan)
    return submit_lsf_workflow(
        plan.lsf_workflow,
        cwd=plan.repo,
        plan_path=plan.run_root / "lsf_plan.json",
        submission_path=plan.run_root / "lsf_submission.json",
        runner=runner,
    )


def _print_plan(plan: WholeRecordingWorkflowPlan) -> None:
    print("Whole-recording keypoint/refinement workflow dry-run")
    print(f"  manifest: {plan.manifest_path}")
    print(f"  run_label: {plan.run_label}")
    print(f"  run_root: {plan.run_root}")
    print(f"  targets: {len(plan.targets)}")
    if plan.keypoint_producer is None:
        print(f"  model: {plan.model_set_id} / {plan.model_run_id}")
        print(f"  model_input_contract: {plan.model_input_contract.path}")
        print(
            "  model_input: "
            f"source={plan.model_input_contract.training_source_shape_hw}, "
            f"network={plan.model_input_contract.network_shape_hw}, "
            f"mode={plan.model_input_contract.input_mode}"
        )
    else:
        producer = plan.keypoint_producer
        identity = producer.environment_identity
        print(f"  keypoint_producer: {plan.keypoint_producer_name}")
        print(f"  model: {producer.model_path}")
        print(f"  model_sha256: {producer.model_sha256}")
        print(
            "  tailcyclenet: "
            f"version={identity.get('version')}, commit={identity.get('commit')}, "
            f"environment={producer.environment}"
        )
        print(f"  tailcyclenet_dataset_name: {producer.dataset_name}")
    print(f"  pose_schema: {plan.pose_schema}")
    print(f"  minimum ROI size: {plan.min_roi_size}x{plan.min_roi_size}")
    print(f"  keypoint_storage: {plan.keypoint_storage['effective']}")
    if plan.deferred_registry_update is not None:
        print(f"  registry_update: {plan.deferred_registry_update['status']}")
        print(
            "  registry_rescan (workstation, after the run): "
            f"{shell_join(plan.deferred_registry_update['rescan_argv'])}"
        )
    cache_record = plan.roi_cache_build
    if cache_record is not None:
        cleanup = cache_record["cleanup"]
        print(
            f"  roi_cache_policy: {cache_record['policy']} "
            f"({len(cache_record['built_target_ids'])} to build, "
            f"{len(cache_record['existing_target_ids'])} existing)"
        )
        print(
            "  roi_cache_cleanup: "
            + (
                f"{cleanup['job_key']} deletes {len(cleanup['target_ids'])} built "
                f"cache(s) under {cleanup['allowed_root']}"
                if cleanup is not None
                else "none"
            )
        )
    print()
    print("DAG")
    if cache_record is not None:
        for job_key in cache_record["build_job_keys"]:
            print(
                f"  {job_key} -> "
                + ", ".join(
                    target.prediction_job_key
                    for target in plan.targets
                    if target.cache.producer_job_key == job_key
                )
            )
    for target in plan.targets:
        print(
            f"  {target.prediction_job_key} -> {target.refinement_job_key} "
            f"[{target.target.analysis_zarr}]"
        )
    print(
        "  "
        + ", ".join(target.refinement_job_key for target in plan.targets)
        + f" -> {plan.registry_finalizer_job_key}"
    )
    if cache_record is not None and cache_record["cleanup"] is not None:
        print(
            f"  {cache_record['cleanup']['gated_on_job_key']} -> "
            f"{cache_record['cleanup']['job_key']}"
        )
    print()
    print("bsub command templates (no jobs submitted)")
    for job in plan.lsf_workflow.topological_jobs():
        print(f"  {shell_join(build_bsub_command(job))}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument(
        "--palette-repo",
        "--repo",
        dest="repo",
        type=Path,
        default=DEFAULT_GROUPS_REPO,
        help="Absolute commit-pinned Palette deployment (legacy alias: --repo).",
    )
    parser.add_argument(
        "--palette-commit",
        required=True,
        help="Full commit checked out at --palette-repo.",
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--keypoint-producer",
        choices=KEYPOINT_PRODUCERS,
        default=KEYPOINT_PRODUCER_ULTRALYTICS,
        help=(
            "Which model writes the terminal keypoint artifact. ultralytics (the "
            "default) is the registered 5-point model and requires "
            "--model-set-id, --model-run-id and --model-input-contract. "
            "tailcyclenet requires the five options listed for it below and "
            "refuses every Ultralytics-only option."
        ),
    )
    parser.add_argument("--model-set-id", help="Ultralytics only; required for it.")
    parser.add_argument("--model-run-id", help="Ultralytics only; required for it.")
    tailcyclenet = parser.add_argument_group(
        "TailCycleNet producer (--keypoint-producer tailcyclenet)"
    )
    tailcyclenet.add_argument(
        "--tailcyclenet-env",
        type=Path,
        help="Pinned TailCycleNet environment directory holding IDENTITY.json. Required.",
    )
    tailcyclenet.add_argument(
        "--tailcyclenet-model-path",
        type=Path,
        help="Packaged TailCycleNet pose checkpoint. Required.",
    )
    tailcyclenet.add_argument(
        "--tailcyclenet-model-sha256",
        help="Expected SHA-256 of the checkpoint, checked while planning. Required.",
    )
    tailcyclenet.add_argument(
        "--tailcyclenet-dataset-name",
        help="TailCycleNet dataset name passed to tcn infer. Required.",
    )
    tailcyclenet.add_argument(
        "--tailcyclenet-max-ram-gb",
        type=int,
        help=f"tcn infer --max-ram (default {DEFAULT_TAILCYCLENET_MAX_RAM_GB}).",
    )
    tailcyclenet.add_argument(
        "--tailcyclenet-frame-check-count",
        type=int,
        help=(
            "Staged frames decoded and compared before inference "
            f"(default {DEFAULT_TAILCYCLENET_FRAME_CHECK_COUNT})."
        ),
    )
    parser.add_argument(
        "--registered-gate-requirement",
        choices=("off", "if_available", "required"),
        default="off",
    )
    parser.add_argument("--registered-gate-run")
    parser.add_argument(
        "--model-input-contract",
        type=Path,
        help=(
            "Ultralytics only; required for it. Digest-bound model package "
            "input contract. It owns submitted extent, network imgsz, runtime "
            "adapter, and stride."
        ),
    )
    parser.add_argument(
        "--pose-schema",
        help=(
            f"Pose schema name. Default {DEFAULT_ULTRALYTICS_POSE_SCHEMA} for "
            "ultralytics; required for tailcyclenet."
        ),
    )
    parser.add_argument(
        "--min-roi-size",
        type=int,
        default=DEFAULT_ZEBRAFISH_MIN_ROI_SIZE,
        help="Minimum cache/crop height and width for zebrafish keypoints.",
    )
    parser.add_argument(
        "--batch-size-kp",
        type=int,
        help=f"Ultralytics only (default {DEFAULT_ULTRALYTICS_BATCH_SIZE}).",
    )
    keypoint_storage_group = parser.add_mutually_exclusive_group()
    keypoint_storage_group.add_argument(
        "--keypoint-roi-shard-rows",
        type=int,
        default=DEFAULT_KEYPOINT_ROI_SHARD_ROWS,
        help=(
            "Legacy compatibility input only; strict v2 publication ignores "
            "row-count shard overrides and plans from uncompressed bytes."
        ),
    )
    keypoint_storage_group.add_argument(
        "--no-keypoint-sharding",
        action="store_const",
        dest="keypoint_roi_shard_rows",
        const=None,
        help=(
            "Legacy compatibility input only; strict v2 publication remains "
            "byte-planned and access-aware."
        ),
    )
    parser.add_argument(
        "--keypoint-frame-shard-rows",
        type=int,
        default=DEFAULT_KEYPOINT_FRAME_SHARD_ROWS,
        help=(
            "Legacy compatibility input only; strict v2 frame indexes use the "
            "shared byte planner."
        ),
    )
    parser.add_argument(
        "--device",
        help=f"Ultralytics only (default {DEFAULT_ULTRALYTICS_DEVICE!r}).",
    )
    parser.add_argument(
        "--input-mode",
        choices=("model-contract", "numpy-list", "tensor", "auto"),
        help=(
            "Ultralytics only. Optional assertion; model-contract (the default) "
            "selects the bound runtime mode."
        ),
    )
    parser.add_argument(
        "--model-input-stride",
        type=int,
        default=None,
        help=(
            "Ultralytics only. Optional assertion against the contract-owned "
            "maximum model stride."
        ),
    )
    parser.add_argument(
        "--progress-every-batches",
        type=int,
        help=(
            "Ultralytics only (default "
            f"{DEFAULT_ULTRALYTICS_PROGRESS_EVERY_BATCHES})."
        ),
    )

    # Prediction resources default by producer: ultralytics gpu_l4, 4 cores,
    # 32 GB, 1 GPU, no run limit; tailcyclenet gpu_l4, 8 cores, 64 GB, 1 GPU, 4:00.
    parser.add_argument("--prediction-queue", default=None)
    parser.add_argument("--prediction-ncores", type=int, default=None)
    parser.add_argument("--prediction-mem-gb", type=int, default=None)
    parser.add_argument("--prediction-gpus", type=int, default=None)
    parser.add_argument("--prediction-walltime", default=None)

    parser.add_argument("--refine-queue", default="short")
    parser.add_argument("--refine-ncores", type=int, default=4)
    parser.add_argument("--refine-mem-gb", type=int, default=16)
    parser.add_argument("--refine-walltime", default="1:00")
    parser.add_argument(
        "--refine-chunk-size",
        type=int,
        default=2048,
        help="Legacy compatibility input; ignored by the strict v2 finalizer.",
    )
    parser.add_argument(
        "--refine-scheduler",
        choices=("processes", "threads", "distributed"),
        default="threads",
        help="Legacy compatibility input; ignored by the strict v2 finalizer.",
    )
    parser.add_argument(
        "--refine-num-workers",
        type=int,
        default=4,
        help="Legacy compatibility input; ignored by the strict v2 finalizer.",
    )
    parser.add_argument(
        "--refine-memory-limit",
        default=None,
        help="Legacy compatibility input; ignored by the strict v2 finalizer.",
    )

    parser.add_argument("--finalizer-queue", default="short")
    parser.add_argument("--finalizer-ncores", type=int, default=1)
    parser.add_argument("--finalizer-mem-gb", type=int, default=8)
    parser.add_argument("--finalizer-walltime", default="1:00")

    # The cache options carry the combined planner's names and defaults.
    cache_defaults = RoiCacheBuildOptions()
    parser.add_argument(
        "--roi-cache-policy",
        choices=ROI_CACHE_POLICIES,
        default=ROI_CACHE_POLICY_EXISTING,
        help=(
            "existing (default): every target's flat ROI cache must exist. "
            "build_missing: prepend a cache build to the same DAG for each target "
            "whose cache is missing; a cache that exists is used as it is. (The "
            "combined planner's 'build' refuses a cache that exists; this does not.)"
        ),
    )
    parser.add_argument(
        "--cache-batch-size", type=int, default=cache_defaults.batch_size
    )
    parser.add_argument(
        "--cache-decode-backend",
        default=cache_defaults.decode_backend,
        help=(
            "Flat-cache pixel reader (default: auto). External full-frame videos "
            "still fail closed unless the production PyNv decoder is available."
        ),
    )
    parser.add_argument(
        "--cache-roi-live-acceleration", default=cache_defaults.roi_live_acceleration
    )
    parser.add_argument(
        "--cache-roi-live-gpu-chunk-frames",
        type=int,
        default=cache_defaults.roi_live_gpu_chunk_frames,
    )
    parser.add_argument("--cache-queue", default=cache_defaults.queue)
    parser.add_argument("--cache-ncores", type=int, default=cache_defaults.ncores)
    parser.add_argument("--cache-mem-gb", type=int, default=cache_defaults.mem_gb)
    parser.add_argument("--cache-gpus", type=int, default=cache_defaults.gpus)
    parser.add_argument("--cache-walltime", default=cache_defaults.walltime)
    parser.add_argument(
        "--cache-bundle-size",
        type=int,
        default=cache_defaults.bundle_size,
        help=(
            "Maximum independent external-video decoders sharing one L4 "
            f"(default: {cache_defaults.bundle_size})."
        ),
    )
    parser.add_argument(
        "--cache-bundle-max-payload-gib",
        type=float,
        default=cache_defaults.bundle_max_payload_gib,
        help=(
            "Maximum expected flat-cache payload packed into one multi-recording "
            "bundle; an individually larger recording remains a marked singleton "
            "(default: 128 GiB)."
        ),
    )
    parser.add_argument(
        "--cache-gpu-resource",
        default=cache_defaults.gpu_resource,
        help=(
            "Raw LSF GPU resource used by multi-decoder bundles. The default permits "
            "the independent CUDA decoder processes validated on L4."
        ),
    )
    parser.add_argument(
        "--cleanup-roi-caches-after-success",
        action="store_true",
        help=(
            "Submit a separate last job that removes the flat ROI caches this "
            "plan built, after the candidate validation succeeds. Needs "
            "--roi-cache-policy build_missing; a cache that already existed is "
            "never removed."
        ),
    )
    parser.add_argument(
        "--roi-cache-cleanup-allowed-root",
        type=Path,
        default=DEFAULT_ROI_CACHE_CLEANUP_ROOT,
    )
    parser.add_argument("--json", action="store_true")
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
    return parser


_ULTRALYTICS_ONLY_OPTIONS = (
    ("--model-set-id", "model_set_id"),
    ("--model-run-id", "model_run_id"),
    ("--model-input-contract", "model_input_contract"),
    ("--batch-size-kp", "batch_size_kp"),
    ("--device", "device"),
    ("--input-mode", "input_mode"),
    ("--model-input-stride", "model_input_stride"),
    ("--progress-every-batches", "progress_every_batches"),
)
_ULTRALYTICS_REQUIRED_OPTIONS = _ULTRALYTICS_ONLY_OPTIONS[:3]
_TAILCYCLENET_ONLY_OPTIONS = (
    ("--tailcyclenet-env", "tailcyclenet_env"),
    ("--tailcyclenet-model-path", "tailcyclenet_model_path"),
    ("--tailcyclenet-model-sha256", "tailcyclenet_model_sha256"),
    ("--tailcyclenet-dataset-name", "tailcyclenet_dataset_name"),
    ("--tailcyclenet-max-ram-gb", "tailcyclenet_max_ram_gb"),
    ("--tailcyclenet-frame-check-count", "tailcyclenet_frame_check_count"),
)
_TAILCYCLENET_REQUIRED_OPTIONS = (
    *_TAILCYCLENET_ONLY_OPTIONS[:4],
    ("--pose-schema", "pose_schema"),
)


def _producer_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> dict[str, Any]:
    """Return the producer-specific ``build_plan`` arguments, or exit.

    An option that describes the other producer is refused, never ignored.
    """

    def given(options: Sequence[tuple[str, str]]) -> list[str]:
        return [flag for flag, name in options if getattr(args, name) is not None]

    def missing(options: Sequence[tuple[str, str]]) -> list[str]:
        return [flag for flag, name in options if getattr(args, name) is None]

    def chosen(name: str, default: Any) -> Any:
        value = getattr(args, name)
        return default if value is None else value

    def resources(default: LsfResources) -> LsfResources:
        return LsfResources(
            queue=chosen("prediction_queue", default.queue),
            ncores=int(chosen("prediction_ncores", default.ncores)),
            mem_gb=int(chosen("prediction_mem_gb", default.mem_gb)),
            gpus=int(chosen("prediction_gpus", default.gpus)),
            walltime=chosen("prediction_walltime", default.walltime),
        )

    if args.keypoint_producer == KEYPOINT_PRODUCER_TAILCYCLENET:
        refused = given(_ULTRALYTICS_ONLY_OPTIONS)
        if refused:
            parser.error(
                "--keypoint-producer tailcyclenet does not take the "
                "Ultralytics-only options: " + ", ".join(refused)
            )
        absent = missing(_TAILCYCLENET_REQUIRED_OPTIONS)
        if absent:
            parser.error(
                "the following arguments are required with --keypoint-producer "
                "tailcyclenet: " + ", ".join(absent)
            )
        return {
            "pose_schema": args.pose_schema,
            "prediction_resources": resources(
                DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES
            ),
            "tailcyclenet": TailCycleNetProducerRequest(
                environment=args.tailcyclenet_env,
                model_path=args.tailcyclenet_model_path,
                model_sha256=args.tailcyclenet_model_sha256,
                dataset_name=args.tailcyclenet_dataset_name,
                max_ram_gb=int(
                    chosen("tailcyclenet_max_ram_gb", DEFAULT_TAILCYCLENET_MAX_RAM_GB)
                ),
                frame_check_count=int(
                    chosen(
                        "tailcyclenet_frame_check_count",
                        DEFAULT_TAILCYCLENET_FRAME_CHECK_COUNT,
                    )
                ),
            ),
        }
    refused = given(_TAILCYCLENET_ONLY_OPTIONS)
    if refused:
        parser.error(
            "--keypoint-producer ultralytics does not take the TailCycleNet "
            "options: " + ", ".join(refused)
        )
    absent = missing(_ULTRALYTICS_REQUIRED_OPTIONS)
    if absent:
        parser.error("the following arguments are required: " + ", ".join(absent))
    return {
        "model_set_id": args.model_set_id,
        "model_run_id": args.model_run_id,
        "model_input_contract_path": args.model_input_contract,
        "pose_schema": chosen("pose_schema", DEFAULT_ULTRALYTICS_POSE_SCHEMA),
        "batch_size": int(chosen("batch_size_kp", DEFAULT_ULTRALYTICS_BATCH_SIZE)),
        "device": chosen("device", DEFAULT_ULTRALYTICS_DEVICE),
        "input_mode": chosen("input_mode", "model-contract"),
        "model_input_stride": (
            int(args.model_input_stride)
            if args.model_input_stride is not None
            else None
        ),
        "progress_every_batches": int(
            chosen(
                "progress_every_batches", DEFAULT_ULTRALYTICS_PROGRESS_EVERY_BATCHES
            )
        ),
        "prediction_resources": resources(DEFAULT_ULTRALYTICS_PREDICTION_RESOURCES),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = build_plan(
        manifest_path=args.manifest,
        run_label=args.run_label,
        repo=args.repo,
        palette_commit=args.palette_commit,
        registry=args.registry,
        run_root=args.run_root,
        min_roi_size=int(args.min_roi_size),
        **_producer_arguments(parser, args),
        keypoint_roi_shard_rows=args.keypoint_roi_shard_rows,
        keypoint_frame_shard_rows=int(args.keypoint_frame_shard_rows),
        refinement_resources=LsfResources(
            queue=args.refine_queue,
            ncores=int(args.refine_ncores),
            mem_gb=int(args.refine_mem_gb),
            walltime=args.refine_walltime,
        ),
        refine_chunk_size=int(args.refine_chunk_size),
        refine_scheduler=args.refine_scheduler,
        refine_num_workers=int(args.refine_num_workers),
        refine_memory_limit=args.refine_memory_limit,
        finalizer_resources=LsfResources(
            queue=args.finalizer_queue,
            ncores=int(args.finalizer_ncores),
            mem_gb=int(args.finalizer_mem_gb),
            walltime=args.finalizer_walltime,
        ),
        registered_gate_requirement=args.registered_gate_requirement,
        registered_gate_run=args.registered_gate_run,
        roi_cache_policy=args.roi_cache_policy,
        roi_cache_build_options=(
            RoiCacheBuildOptions(
                batch_size=int(args.cache_batch_size),
                decode_backend=args.cache_decode_backend,
                roi_live_acceleration=args.cache_roi_live_acceleration,
                roi_live_gpu_chunk_frames=int(args.cache_roi_live_gpu_chunk_frames),
                queue=args.cache_queue,
                ncores=int(args.cache_ncores),
                mem_gb=int(args.cache_mem_gb),
                gpus=int(args.cache_gpus),
                walltime=args.cache_walltime,
                bundle_size=int(args.cache_bundle_size),
                bundle_max_payload_gib=float(args.cache_bundle_max_payload_gib),
                gpu_resource=args.cache_gpu_resource,
            )
            if args.roi_cache_policy == ROI_CACHE_POLICY_BUILD_MISSING
            else None
        ),
        cleanup_roi_caches=bool(args.cleanup_roi_caches_after_success),
        roi_cache_cleanup_allowed_root=args.roi_cache_cleanup_allowed_root,
    )
    if args.apply:
        submit_host = str(args.submit_host or "").strip()
        result = apply_plan(
            plan,
            runner=(
                build_ssh_bsub_runner(submit_host) if submit_host else subprocess.run
            ),
        )
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print("Submitted whole-recording keypoint/refinement workflow")
            print(f"  run_root: {plan.run_root}")
            print(f"  jobs: {len(plan.lsf_workflow.jobs)}")
            print(f"  submission: {plan.run_root / 'lsf_submission.json'}")
        return 0
    materialize_plan_bundle(plan)
    if args.json:
        print(json.dumps(plan.to_json(), indent=2, sort_keys=True))
    else:
        _print_plan(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "KEYPOINT_PRODUCERS",
    "KEYPOINT_PRODUCER_ULTRALYTICS",
    "NORMALIZED_TARGETS_SCHEMA",
    "PLAN_SCHEMA",
    "PRODUCER_PLAN_SCHEMA",
    "TARGET_MANIFEST_SCHEMA",
    "PlannedWholeRecordingTarget",
    "WholeRecordingTarget",
    "WholeRecordingWorkflowPlan",
    "apply_plan",
    "build_plan",
    "load_target_manifest",
    "main",
    "materialize_plan_bundle",
]
