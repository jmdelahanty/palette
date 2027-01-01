"""Fail-closed command rendering for analysis-workflow DAGs.

This module turns a validated read-only workflow plan into exact subprocess
commands.  It does not submit jobs or execute commands; the CLI runner owns
those side effects and verifies each completed run before advancing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Callable, Mapping

from fisheye.registry.stage_catalog import canonical_stage_id
from fisheye.analysis.tail_kinematics_runs import (
    SUBJECT_SHAPE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    TAIL_KINEMATICS_CANDIDATE_PROFILE_ID,
)
from fisheye.analysis.track_kinematics_io import (
    TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
)
from fisheye.shared.subject_shape_storage import (
    SUBJECT_SHAPE_ACCESS_AWARE_SUPPORTED_PROFILE_ID,
    SUBJECT_SHAPE_LEGACY_EXPLICIT_STORAGE,
)

from .availability import (
    PROVIDER_TRACK_KINEMATICS_RUN_PATTERN,
    PROVIDER_TRACK_KINEMATICS_SELECTOR_NAMES,
    selected_refined_subject_mask_run,
)
from .contracts import AnalysisWorkflow
from .dag import NodePlan, WorkflowPlan
from .execution_profiles import (
    PRODUCTION_EXECUTION_PROFILE_ID,
    SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    WorkflowExecutionProfile,
    resolve_workflow_execution_profile,
)
from .stage_method_admission import EYE_MASK_QUALITY_GATE_UNAVAILABLE

EXECUTION_SCHEMA_ID = "palette.analysis_workflow_execution"
EXECUTION_LEGACY_SCHEMA_VERSION = 1
EXECUTION_PRODUCTION_SCHEMA_VERSION = 3
EXECUTION_SCHEMA_VERSION = 4
SAFE_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class WorkflowExecutionError(RuntimeError):
    """Raised when a plan cannot be rendered or executed safely."""


@dataclass(frozen=True)
class StageCommandContext:
    zarr_path: Path
    node: NodePlan
    output_run: str
    dependency_runs: Mapping[str, str]
    python_executable: str
    num_workers: int
    export_root: Path | None = None
    scratch_root: Path | None = None
    admission_receipt_path: Path | None = None
    execution_profile: WorkflowExecutionProfile | None = None
    # The profile's ``stage_methods`` entry for this stage; empty when the
    # profile leaves the method to the materializer's default (v1 profiles).
    stage_method: Mapping[str, str] = field(default_factory=dict)

    def dependency_run(self, node_id: str) -> str:
        try:
            return self.dependency_runs[node_id]
        except KeyError as exc:
            raise WorkflowExecutionError(
                f"node {self.node.node_id!r} has no resolved run for dependency "
                f"{node_id!r}"
            ) from exc


@dataclass(frozen=True)
class StageAdmissionCommand:
    """Read-only command that seals one node's exact execution admission."""

    receipt_path: str
    argv: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "receipt_path": self.receipt_path,
            "argv": list(self.argv),
        }


@dataclass(frozen=True)
class StageCommand:
    node_id: str
    node_kind: str
    stage_id: str | None
    output_run: str
    output_kind: str
    output_root: str
    dependency_runs: Mapping[str, str]
    argv: tuple[str, ...]
    admission: StageAdmissionCommand | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "node_kind": self.node_kind,
            "stage_id": self.stage_id,
            "output_run": self.output_run,
            "output_kind": self.output_kind,
            "output_root": self.output_root,
            "dependency_runs": dict(self.dependency_runs),
            "argv": list(self.argv),
            "admission": (None if self.admission is None else self.admission.to_dict()),
        }


@dataclass(frozen=True)
class WorkflowExecutionPlan:
    execution_id: str
    execution_profile_id: str
    workflow_plan: WorkflowPlan
    output_runs: Mapping[str, str]
    export_runs: Mapping[str, str]
    commands: tuple[StageCommand, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": EXECUTION_SCHEMA_ID,
            "schema_version": EXECUTION_SCHEMA_VERSION,
            "execution_id": self.execution_id,
            "execution_profile_id": self.execution_profile_id,
            "workflow_plan": self.workflow_plan.to_dict(),
            "output_runs": dict(self.output_runs),
            "export_runs": dict(self.export_runs),
            "commands": [command.to_dict() for command in self.commands],
        }


StageCommandBuilder = Callable[[StageCommandContext], tuple[str, ...]]


def _required_admission_receipt_path(context: StageCommandContext) -> Path:
    path = context.admission_receipt_path
    if path is None:
        raise WorkflowExecutionError(
            f"stage {context.node.stage_id!r} requires an exact admission receipt"
        )
    return path


def _module_command(context: StageCommandContext, module: str) -> list[str]:
    return [
        context.python_executable,
        "-m",
        module,
        str(context.zarr_path),
    ]


# Track-motion recipe rows: (CLI flag, parameter name).  The values are owned
# by ``fisheye.analysis.track_kinematics`` (its reviewed ``DEFAULT_*``
# constants); this table only fixes which of them every maintained
# orchestrator passes explicitly, and in what order.
_TRACK_MOTION_RECIPE_FLAGS: tuple[tuple[str, str], ...] = (
    ("--hysteresis-high-px", "hysteresis_high_px"),
    ("--hysteresis-low-px", "hysteresis_low_px"),
    ("--hysteresis-min-frames", "hysteresis_min_frames"),
    ("--hysteresis-band-policy", "hysteresis_band_policy"),
    ("--hysteresis-gap-policy", "hysteresis_gap_policy"),
    (
        "--transition-sample-validity-policy",
        "transition_sample_validity_policy",
    ),
    ("--smooth-seconds", "smooth_seconds"),
    ("--smoothing-alignment", "smoothing_alignment"),
)


def track_motion_recipe_parameters() -> dict[str, object]:
    """Return the maintained track-motion recipe as writer keyword values.

    The core analysis workflow, the provider behavior chain, and the
    movement/bout batch pipeline all read this one mapping, so their motion
    settings cannot drift apart.  The numerical owner stays
    ``fisheye.analysis.track_kinematics``; it is imported on use because that
    module is far heavier than command rendering needs at import time.
    """

    from fisheye.analysis.track_kinematics import (
        DEFAULT_HYSTERESIS_BAND_POLICY,
        DEFAULT_HYSTERESIS_GAP_POLICY,
        DEFAULT_HYSTERESIS_HIGH_PX,
        DEFAULT_HYSTERESIS_LOW_PX,
        DEFAULT_HYSTERESIS_MIN_FRAMES,
        DEFAULT_SMOOTH_SECONDS,
        DEFAULT_SMOOTHING_ALIGNMENT,
        DEFAULT_TRANSITION_SAMPLE_VALIDITY_POLICY,
    )

    return {
        "hysteresis_high_px": DEFAULT_HYSTERESIS_HIGH_PX,
        "hysteresis_low_px": DEFAULT_HYSTERESIS_LOW_PX,
        "hysteresis_min_frames": DEFAULT_HYSTERESIS_MIN_FRAMES,
        "hysteresis_band_policy": DEFAULT_HYSTERESIS_BAND_POLICY,
        "hysteresis_gap_policy": DEFAULT_HYSTERESIS_GAP_POLICY,
        "transition_sample_validity_policy": (
            DEFAULT_TRANSITION_SAMPLE_VALIDITY_POLICY
        ),
        "smooth_seconds": DEFAULT_SMOOTH_SECONDS,
        "smoothing_alignment": DEFAULT_SMOOTHING_ALIGNMENT,
    }


def track_motion_recipe_arguments(**overrides: object) -> tuple[str, ...]:
    """Render the maintained track-motion recipe as writer CLI arguments.

    ``overrides`` exist for operator-facing tools that expose a recipe value as
    an option; they are keyed like :func:`track_motion_recipe_parameters`.
    """

    parameters = track_motion_recipe_parameters()
    unknown = sorted(set(overrides) - set(parameters))
    if unknown:
        raise WorkflowExecutionError(
            "unknown track-motion recipe override(s): " + ", ".join(unknown)
        )
    parameters.update(overrides)
    arguments: list[str] = []
    for flag, name in _TRACK_MOTION_RECIPE_FLAGS:
        arguments.extend((flag, str(parameters[name])))
    return tuple(arguments)


def _track_kinematics_command(context: StageCommandContext) -> tuple[str, ...]:
    command = _module_command(
        context,
        "fisheye.analysis_workflows.materializers.track_kinematics",
    )
    command.extend(
        (
            "--keypoint-run",
            context.dependency_run("refined_keypoints"),
            "--tracking-run",
            context.dependency_run("tracks"),
            "--run-name",
            context.output_run,
            "--output-shard-rows",
            "262144",
            "--shard-workers",
            str(max(1, context.num_workers)),
            "--apply",
            "--",
            *track_motion_recipe_arguments(),
        )
    )
    if (
        context.execution_profile is not None
        and context.execution_profile.profile_id
        == SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID
    ):
        command[4:4] = [
            "--execution-profile",
            SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
        ]
    return tuple(command)


def _tracks_command(context: StageCommandContext) -> tuple[str, ...]:
    """Create lineage-matched one-subject tracking from keypoint row authority."""

    arena_run = _safe_name(
        f"arena_assignment_{context.output_run}",
        label="arena-assignment output run name",
    )
    command = _module_command(context, "fisheye.tracking.arena_assignment")
    command.extend(
        (
            "--source-keypoint-run",
            context.dependency_run("refined_keypoints"),
            "--arena-run-name",
            arena_run,
            "--tracking-run-name",
            context.output_run,
            "--tracking-method",
            "single_subject_per_arena",
        )
    )
    if (
        context.execution_profile is not None
        and context.execution_profile.profile_id
        == SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID
    ):
        command.append("--selector-ineligible")
    return tuple(command)


def _provider_motion_dependency_run(value: str) -> str | None:
    prefix = "provider/"
    if not value.startswith(prefix):
        return None
    run_name = value[len(prefix) :]
    if (
        PROVIDER_TRACK_KINEMATICS_RUN_PATTERN.fullmatch(run_name) is None
        or run_name in PROVIDER_TRACK_KINEMATICS_SELECTOR_NAMES
    ):
        raise WorkflowExecutionError(
            "provider-scoped swim-bout execution requires one exact "
            "provider-motion run"
        )
    return run_name


def _swim_bout_command(context: StageCommandContext) -> tuple[str, ...]:
    # The detector owns the maintained recipe; import on use for the same
    # reason as ``track_motion_recipe_parameters``.
    from fisheye.analysis.detect_bouts_multi_level import (
        swim_bout_recipe_arguments,
    )

    dependency_run = context.dependency_run("track_kinematics")
    provider_run = _provider_motion_dependency_run(dependency_run)
    if provider_run is not None and (
        context.execution_profile is None
        or context.execution_profile.profile_id
        != SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID
    ):
        raise WorkflowExecutionError(
            "provider-motion swim-bout execution requires the explicit "
            "selector-ineligible canary execution profile"
        )
    command = _module_command(
        context,
        "fisheye.analysis_workflows.materializers.swim_bouts",
    )
    command.extend(
        (
            "--run-name",
            context.output_run,
            "--copy-backend",
            "rsync",
            "--apply",
            "--json",
            "--",
            *(
                (
                    "--track-kinematics-scope",
                    "provider",
                    "--track-kinematics-run",
                    provider_run,
                )
                if provider_run is not None
                else ("--track-kinematics-run", dependency_run)
            ),
            "--track-id",
            "0",
            *swim_bout_recipe_arguments(),
        )
    )
    if (
        context.execution_profile is not None
        and context.execution_profile.profile_id
        == SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID
    ):
        command.insert(4, "--selector-ineligible")
        command.extend(
            (
                "--track-kinematics-publication-profile",
                TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
            )
        )
    return tuple(command)


def _track_kinematics_visualization_command(
    context: StageCommandContext,
) -> tuple[str, ...]:
    track_run = context.dependency_run("track_kinematics")
    if context.output_run != track_run:
        raise WorkflowExecutionError(
            "track-kinematics visualization output must inherit its track run"
        )
    command = _module_command(context, "fisheye.analysis.plot_track_kinematics")
    command.extend(
        (
            "--track-kinematics-run",
            track_run,
            "--track-id",
            "0",
            "--offline-only",
            "--write-zarr-artifacts",
            "--swim-bout-run",
            context.dependency_run("swim_bouts"),
            "--speed-level",
            "exponential",
        )
    )
    return tuple(command)


def _bout_kinematics_command(context: StageCommandContext) -> tuple[str, ...]:
    command = _module_command(
        context,
        "fisheye.analysis_workflows.materializers.bout_kinematics",
    )
    command.extend(
        (
            "--compute",
            "--run-name",
            context.output_run,
            "--output-shard-rows",
            "262144",
            "--copy-backend",
            "rsync",
            "--apply",
            "--json",
            "--",
            "--track-kinematics-run",
            context.dependency_run("track_kinematics"),
            "--track-scope",
            "offline",
            "--track-id",
            "0",
            "--swim-bout-run",
            context.dependency_run("swim_bouts"),
            "--speed-level",
            "exponential",
            "--include-eye-gaze",
            "--eye-angle-run",
            context.dependency_run("eye_angles"),
            "--eye-angle-family",
            "gaze",
            "--pre-post-mode",
            "interbout_epoch",
            "--pre-window-s",
            "0.05",
            "--post-window-s",
            "0.05",
            "--within-window",
            "bout_start_end",
            "--physical-active-signal-level",
            "filtered",
            "--physical-active-threshold-mm-s",
            "0.01",
            "--physical-active-boundary-constraint",
            "search_with_margin",
            "--physical-active-boundary-margin-s",
            "0.05",
            "--layout",
            "compact_tabular_v2",
            "--write-zarr-artifacts",
        )
    )
    return tuple(command)


def _eye_angle_base_command(context: StageCommandContext) -> list[str]:
    command = _module_command(
        context,
        "fisheye.analysis_workflows.materializers.eye_angles",
    )
    command.extend(
        (
            "--subject-shape-run",
            context.dependency_run("subject_shape"),
            "--run-name",
            context.output_run,
            "--chunk-size",
            "8192",
            "--execution-backend",
            "dask_worker_chunks",
            "--scheduler",
            "processes",
            "--num-workers",
            str(context.num_workers),
            "--angle-chunk-rows",
            "4096",
            "--angle-chunk-columns",
            "16",
            "--output-shard-rows",
            "131072",
            "--angle-shard-columns",
            "32",
            "--shard-workers",
            str(min(context.num_workers, 16)),
            "--native-threads",
            "1",
            "--copy-backend",
            "rsync",
        )
    )
    command.extend(_declared_eye_angle_method_arguments(context))
    return command


def _declared_eye_angle_method_arguments(
    context: StageCommandContext,
) -> tuple[str, ...]:
    """Render the eye-angle method the profile fixes; nothing when it does not."""

    version = context.stage_method.get("method_version")
    if version is None:
        return ()
    from fisheye.analysis.eye_angle_analysis import EYE_ANGLE_METHOD_VERSION_V7

    arguments = ("--eye-angle-method-version", version)
    if version == EYE_ANGLE_METHOD_VERSION_V7:
        arguments += ("--eye-geometry-run", context.dependency_run("eye_geometry"))
    if context.stage_method.get("mask_quality_gate") is not None:
        arguments += ("--mask-quality-run", _gating_quality_run(context))
    return arguments


def _gating_quality_run(context: StageCommandContext) -> str:
    """The exact run this workflow's quality stage produced or was told to reuse."""

    if "subject_mask_quality" not in context.dependency_runs:
        raise WorkflowExecutionError(EYE_MASK_QUALITY_GATE_UNAVAILABLE)
    from fisheye.shared.zarr.subject_mask_quality_verdicts import (
        exact_subject_mask_quality_run_name,
    )

    try:
        return exact_subject_mask_quality_run_name(
            context.dependency_run("subject_mask_quality")
        )
    except ValueError as exc:
        raise WorkflowExecutionError(str(exc)) from exc


def _eye_angle_admission_command(context: StageCommandContext) -> tuple[str, ...]:
    """Render the read-only half of the eye-angle plan/apply contract."""

    command = _eye_angle_base_command(context)
    command.extend(
        (
            "--write-admission-receipt",
            str(_required_admission_receipt_path(context)),
            "--json",
        )
    )
    return tuple(command)


def _eye_angle_command(context: StageCommandContext) -> tuple[str, ...]:
    """Render apply bound to the exact receipt emitted by the admission phase."""

    command = _eye_angle_base_command(context)
    command.extend(
        (
            "--admission-receipt",
            str(_required_admission_receipt_path(context)),
            "--apply",
            "--json",
        )
    )
    return tuple(command)


def _subject_mask_quality_base_command(context: StageCommandContext) -> list[str]:
    """Render ``materialize`` for the exact refined run and the declared recipe."""

    if context.scratch_root is None:
        raise WorkflowExecutionError(
            "subject-mask quality requires an explicit node-local scratch root"
        )
    mask_authority = context.dependency_run("refined_subject_masks")
    refined_run = selected_refined_subject_mask_run(context.zarr_path, mask_authority)
    if refined_run is None or not SAFE_RUN_NAME.fullmatch(refined_run):
        raise WorkflowExecutionError(
            f"subject-mask authority {mask_authority!r} names no exact refined run"
        )
    try:
        recipe_id = context.stage_method["recipe_id"]
        recipe_version = context.stage_method["recipe_version"]
    except KeyError as exc:
        raise WorkflowExecutionError(
            "subject-mask quality requires stage_methods.subject_mask_quality"
        ) from exc
    return [
        context.python_executable,
        "-m",
        "fisheye.cluster.subject_masks.publish_refined_member_quality",
        "materialize",
        "--analysis-zarr",
        str(context.zarr_path),
        "--refined-run",
        refined_run,
        "--quality-recipe",
        recipe_id,
        "--quality-recipe-version",
        recipe_version,
        "--output-run",
        context.output_run,
        # The materializer keeps its standalone store and refuses an existing
        # one, so the root is as unique as the run name.
        "--staging-root",
        str(
            context.scratch_root
            / "subject_mask_quality_staging"
            / context.output_run
        ),
        "--scratch-root",
        str(context.scratch_root),
        "--compute-workers",
        str(context.num_workers),
    ]


def _subject_mask_quality_admission_command(
    context: StageCommandContext,
) -> tuple[str, ...]:
    """Render the read-only plan that writes the admission receipt."""

    return (
        *_subject_mask_quality_base_command(context),
        "--write-admission-receipt",
        str(_required_admission_receipt_path(context)),
        "--json",
    )


def _subject_mask_quality_command(context: StageCommandContext) -> tuple[str, ...]:
    """Render compute, validate and import bound to that exact receipt."""

    return (
        *_subject_mask_quality_base_command(context),
        "--admission-receipt",
        str(_required_admission_receipt_path(context)),
        "--apply",
        "--json",
    )


def _subject_shape_command(context: StageCommandContext) -> tuple[str, ...]:
    command = _module_command(
        context,
        "fisheye.analysis_workflows.materializers.subject_shape",
    )
    mask_authority = context.dependency_run("refined_subject_masks")
    if mask_authority.startswith("bundle/"):
        bundle_id = mask_authority.split("/", 1)[1]
        if not SAFE_RUN_NAME.fullmatch(bundle_id):
            raise WorkflowExecutionError(
                f"unsafe subject-mask bundle selection: {mask_authority!r}"
            )
        command.extend(
            (
                "--subject-mask-bundle-id",
                bundle_id,
                "--storage-profile",
                SUBJECT_SHAPE_ACCESS_AWARE_SUPPORTED_PROFILE_ID,
            )
        )
    else:
        command.extend(
            (
                "--refined-run",
                mask_authority,
                "--storage-profile",
                SUBJECT_SHAPE_LEGACY_EXPLICIT_STORAGE,
            )
        )
    command.extend(
        (
            "--run-name",
            context.output_run,
            "--block-rows",
            "1024",
            "--output-shard-rows",
            "131072",
            "--execution-backend",
            "dask_worker_chunks",
            "--scheduler",
            "processes",
            "--num-workers",
            str(context.num_workers),
            "--shard-copy-workers",
            str(min(context.num_workers, 16)),
            "--native-threads",
            "1",
            "--copy-backend",
            "rsync",
            "--apply",
            "--json",
        )
    )
    return tuple(command)


def _tail_kinematics_command(context: StageCommandContext) -> tuple[str, ...]:
    command = _module_command(
        context,
        "fisheye.analysis_workflows.materializers.tail_kinematics",
    )
    command.extend(
        (
            "--shape-run",
            context.dependency_run("subject_shape"),
            "--run-name",
            context.output_run,
            "--block-rows",
            "16384",
            "--output-shard-rows",
            "262144",
            "--execution-backend",
            "process_shards",
            "--num-workers",
            str(context.num_workers),
            "--copy-backend",
            "rsync",
            "--apply",
            "--json",
        )
    )
    if (
        context.execution_profile is not None
        and context.execution_profile.profile_id
        == SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID
    ):
        command.extend(
            (
                "--subject-shape-authority-profile",
                SUBJECT_SHAPE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
                "--storage-profile",
                TAIL_KINEMATICS_CANDIDATE_PROFILE_ID,
            )
        )
        backend_index = command.index("--execution-backend") + 1
        command[backend_index] = "serial"
        workers_index = command.index("--num-workers") + 1
        command[workers_index] = "1"
    return tuple(command)


def _tail_posture_view_command(context: StageCommandContext) -> tuple[str, ...]:
    command = _module_command(
        context,
        "fisheye.analysis.tail_posture_view_runs",
    )
    command.extend(
        (
            "--subject-shape-run",
            context.dependency_run("subject_shape"),
            "--run-name",
            context.output_run,
        )
    )
    tail_run = context.dependency_runs.get("tail_kinematics")
    if tail_run is not None:
        command.extend(("--source-tail-kinematics-run", tail_run))
    command.append("--json")
    return tuple(command)


def _bout_classification_command(context: StageCommandContext) -> tuple[str, ...]:
    command = _module_command(
        context,
        "fisheye.analysis.megabouts_classifier",
    )
    command.extend(
        (
            "--run-name",
            context.output_run,
            "--tail-posture-view-run",
            context.dependency_run("tail_posture_view"),
            "--track-kinematics-run",
            context.dependency_run("track_kinematics"),
            "--track-scope",
            "offline",
            "--track-id",
            "0",
            "--swim-bout-run",
            context.dependency_run("swim_bouts"),
            "--speed-level",
            "exponential",
            "--device",
            "auto",
            "--json",
        )
    )
    return tuple(command)


def _stimulus_response_command(context: StageCommandContext) -> tuple[str, ...]:
    command = _module_command(
        context,
        "fisheye.analysis_workflows.materializers.stimulus_response",
    )
    command.extend(
        (
            "--run-name",
            context.output_run,
            "--layout",
            "compact_tabular_v3",
            "--copy-backend",
            "rsync",
            "--apply",
            "--json",
            "--",
            "--track-kinematics-run",
            context.dependency_run("track_kinematics"),
            "--stimulus-run",
            context.dependency_run("stimulus"),
            "--bout-run",
            context.dependency_run("swim_bouts"),
        )
    )
    return tuple(command)


def _eye_trace_export_command(context: StageCommandContext) -> tuple[str, ...]:
    if context.export_root is None or context.scratch_root is None:
        raise WorkflowExecutionError(
            "eye-trace export requires explicit export and node-local scratch roots"
        )
    if context.node.temporal_policy != {
        "resolution": "framewise",
        "source_authority": "framewise_zarr",
    }:
        raise WorkflowExecutionError(
            "eye-trace export supports only the exact framewise temporal policy"
        )
    command = _module_command(
        context,
        "fisheye.utils.export_eye_trace_samples",
    )
    command.extend(
        (
            "--eye-angle-run",
            context.dependency_run("eye_angles"),
            "--output-root",
            str(context.export_root),
            "--export-run-id",
            context.output_run,
            "--scratch-root",
            str(context.scratch_root),
            "--row-group-rows",
            "65536",
            "--json",
        )
    )
    return tuple(command)


def _tail_trace_export_command(context: StageCommandContext) -> tuple[str, ...]:
    if context.export_root is None or context.scratch_root is None:
        raise WorkflowExecutionError(
            "tail-trace export requires explicit export and node-local scratch roots"
        )
    if context.node.temporal_policy != {
        "resolution": "framewise",
        "source_authority": "framewise_zarr",
    }:
        raise WorkflowExecutionError(
            "tail-trace export supports only the exact framewise temporal policy"
        )
    command = _module_command(
        context,
        "fisheye.utils.export_tail_trace_samples",
    )
    command.extend(
        (
            "--tail-kinematics-run",
            context.dependency_run("tail_kinematics"),
            "--subject-shape-run",
            context.dependency_run("subject_shape"),
            "--track-kinematics-run",
            context.dependency_run("track_kinematics"),
            "--track-scope",
            "offline",
            "--output-root",
            str(context.export_root),
            "--export-run-id",
            context.output_run,
            "--scratch-root",
            str(context.scratch_root),
            "--source-window-rows",
            "16384",
            "--source-rows-per-part",
            "131072",
            "--row-group-rows",
            "65536",
            "--json",
        )
    )
    return tuple(command)


def _kinematics_samples_export_command(
    context: StageCommandContext,
) -> tuple[str, ...]:
    if context.export_root is None or context.scratch_root is None:
        raise WorkflowExecutionError(
            "kinematics-sample export requires explicit export and node-local "
            "scratch roots"
        )
    policy = context.node.temporal_policy
    resolution = policy.get("resolution")
    if policy.get("source_authority") != "framewise_zarr":
        raise WorkflowExecutionError(
            "kinematics-sample export requires framewise-Zarr source authority"
        )
    if resolution == "framewise":
        if set(policy) != {"resolution", "source_authority"}:
            raise WorkflowExecutionError(
                "framewise kinematics export has an inexact temporal policy"
            )
        sampling_args: tuple[str, ...] = ()
    elif resolution == "sampled":
        if set(policy) != {"resolution", "sample_rate_hz", "source_authority"}:
            raise WorkflowExecutionError(
                "sampled kinematics export has an inexact temporal policy"
            )
        sample_rate = policy.get("sample_rate_hz")
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, (int, float))
            or not math.isfinite(float(sample_rate))
            or float(sample_rate) <= 0
        ):
            raise WorkflowExecutionError(
                "sampled kinematics export requires a positive finite sample rate"
            )
        sampling_args = (
            "--sample-rate-hz",
            format(float(sample_rate), ".17g"),
        )
    else:
        raise WorkflowExecutionError(
            "kinematics export resolution must be 'framewise' or 'sampled'"
        )
    command = _module_command(
        context,
        "fisheye.utils.export_kinematics_samples",
    )
    command.extend(
        (
            "--track-kinematics-run",
            context.dependency_run("track_kinematics"),
            "--track-scope",
            "offline",
            *sampling_args,
            "--output-root",
            str(context.export_root),
            "--export-run-id",
            context.output_run,
            "--scratch-root",
            str(context.scratch_root),
            "--source-window-rows",
            "131072",
            "--row-group-rows",
            "65536",
            "--json",
        )
    )
    return tuple(command)


def _activity_spatial_export_command(
    context: StageCommandContext,
) -> tuple[str, ...]:
    if context.export_root is None or context.scratch_root is None:
        raise WorkflowExecutionError(
            "activity/spatial export requires explicit export and node-local "
            "scratch roots"
        )
    policy = context.node.temporal_policy
    if (
        set(policy) != {"resolution", "bin_size_s", "source_authority"}
        or policy.get("resolution") != "fixed_time_bins"
        or policy.get("source_authority") != "framewise_zarr"
    ):
        raise WorkflowExecutionError(
            "activity/spatial export requires the exact fixed-bin framewise-Zarr "
            "temporal policy"
        )
    bin_size = policy.get("bin_size_s")
    if (
        isinstance(bin_size, bool)
        or not isinstance(bin_size, (int, float))
        or not math.isfinite(float(bin_size))
        or float(bin_size) <= 0
    ):
        raise WorkflowExecutionError(
            "activity/spatial export requires a positive finite bin size"
        )
    command = _module_command(
        context,
        "fisheye.utils.export_activity_spatial_time_bins",
    )
    command.extend(
        (
            "--track-kinematics-run",
            context.dependency_run("track_kinematics"),
            "--track-scope",
            "offline",
            "--single-track-swim-bout-run",
            context.dependency_run("swim_bouts"),
            "--bin-size-s",
            format(float(bin_size), ".17g"),
            "--output-root",
            str(context.export_root),
            "--export-run-id",
            context.output_run,
            "--scratch-root",
            str(context.scratch_root),
            "--row-group-rows",
            "65536",
            "--json",
        )
    )
    return tuple(command)


STAGE_COMMAND_BUILDERS: Mapping[str, StageCommandBuilder] = MappingProxyType(
    {
        "tracks": _tracks_command,
        "track_kinematics": _track_kinematics_command,
        "swim_bouts": _swim_bout_command,
        "track_kinematics_visualization": _track_kinematics_visualization_command,
        "bout_kinematics": _bout_kinematics_command,
        "eye_angles": _eye_angle_command,
        "subject_mask_quality": _subject_mask_quality_command,
        "subject_shape": _subject_shape_command,
        "tail_kinematics": _tail_kinematics_command,
        "tail_posture_view": _tail_posture_view_command,
        "bout_classification": _bout_classification_command,
        "stimulus_response": _stimulus_response_command,
    }
)

# Admission builders are part of the same stage-command interface.  A stage in
# this map cannot be rendered for execution without a durable receipt root, and
# its apply command is always bound to the exact path emitted here.
STAGE_ADMISSION_COMMAND_BUILDERS: Mapping[str, StageCommandBuilder] = MappingProxyType(
    {
        "eye_angles": _eye_angle_admission_command,
        "subject_mask_quality": _subject_mask_quality_admission_command,
    }
)

EXPORT_COMMAND_BUILDERS: Mapping[str, StageCommandBuilder] = MappingProxyType(
    {
        "kinematics_samples": _kinematics_samples_export_command,
        "activity_spatial_summaries": _activity_spatial_export_command,
        "eye_traces": _eye_trace_export_command,
        "tail_traces": _tail_trace_export_command,
    }
)


def _safe_name(value: str, *, label: str) -> str:
    name = str(value).strip()
    if not SAFE_RUN_NAME.fullmatch(name):
        raise WorkflowExecutionError(f"unsafe {label}: {value!r}")
    return name


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def default_output_run_name(*, execution_id: str, node_id: str) -> str:
    return _safe_name(f"{node_id}_{execution_id}", label="generated output run name")


def build_workflow_execution_plan(
    workflow: AnalysisWorkflow,
    workflow_plan: WorkflowPlan,
    *,
    zarr_path: str | Path,
    execution_id: str,
    num_workers: int,
    output_run_overrides: Mapping[str, str] | None = None,
    export_run_overrides: Mapping[str, str] | None = None,
    export_root: str | Path | None = None,
    scratch_root: str | Path | None = None,
    admission_receipt_root: str | Path | None = None,
    python_executable: str,
    execution_profile_id: str = PRODUCTION_EXECUTION_PROFILE_ID,
) -> WorkflowExecutionPlan:
    """Render exact commands for runnable analysis nodes in topological order."""

    execution_id = _safe_name(execution_id, label="execution id")
    execution_profile = resolve_workflow_execution_profile(execution_profile_id)
    if int(num_workers) < 1:
        raise WorkflowExecutionError("num_workers must be a positive integer")
    if not workflow_plan.ready:
        blocked = [
            node.node_id for node in workflow_plan.nodes if node.action == "blocked"
        ]
        message = "workflow plan is blocked: " + ", ".join(blocked)
        if workflow.stage_methods:
            message += "\n" + "\n".join(
                f"  {node.node_id}: {node.reason}"
                for node in workflow_plan.nodes
                if node.action == "blocked"
            )
        raise WorkflowExecutionError(message)

    unsupported_producers = [
        node
        for node in workflow_plan.nodes
        if node.action == "run"
        and node.node_id in workflow_plan.execution_order
        and not execution_profile.supports_stage_producer(node.stage_id)
    ]
    if unsupported_producers:
        descriptions = ", ".join(
            f"stage {node.stage_id!r} (node {node.node_id!r})"
            for node in unsupported_producers
        )
        raise WorkflowExecutionError(
            f"execution profile {execution_profile.profile_id!r} cannot produce "
            f"{descriptions}; an existing exact named candidate is required"
        )

    planned_by_id = workflow_plan.node_by_id
    workflow_nodes = workflow.node_by_id
    overrides: dict[str, str] = {}
    for raw_stage_id, run_name in dict(output_run_overrides or {}).items():
        stage_id = canonical_stage_id(str(raw_stage_id))
        if stage_id in overrides:
            raise WorkflowExecutionError(
                f"output-run overrides repeat canonical stage {stage_id!r}"
            )
        overrides[stage_id] = _safe_name(
            run_name,
            label=f"output run for {stage_id}",
        )
    executable_node_ids = set(workflow_plan.execution_order)
    run_nodes = [
        node
        for node in workflow_plan.nodes
        if node.action == "run" and node.node_id in executable_node_ids
    ]
    run_stage_ids = {node.stage_id for node in run_nodes if node.stage_id is not None}
    unused_overrides = sorted(set(overrides) - run_stage_ids)
    if unused_overrides:
        raise WorkflowExecutionError(
            "output-run override does not select a runnable stage: "
            + ", ".join(unused_overrides)
        )

    export_overrides: dict[str, str] = {}
    for raw_node_id, run_name in dict(export_run_overrides or {}).items():
        node_id = str(raw_node_id).strip()
        workflow_node = workflow_nodes.get(node_id)
        if workflow_node is None or workflow_node.kind != "export":
            raise WorkflowExecutionError(
                f"export-run override does not name an export node: {node_id!r}"
            )
        if node_id in export_overrides:
            raise WorkflowExecutionError(
                f"export-run override repeats node {node_id!r}"
            )
        export_overrides[node_id] = _safe_name(
            run_name,
            label=f"export run for {node_id}",
        )
    run_export_node_ids = {node.node_id for node in run_nodes if node.kind == "export"}
    unimplemented_export_nodes = sorted(
        run_export_node_ids - set(EXPORT_COMMAND_BUILDERS)
    )
    if unimplemented_export_nodes:
        raise WorkflowExecutionError(
            "export node(s) require an execution adapter that is not implemented: "
            + ", ".join(unimplemented_export_nodes)
        )
    unused_export_overrides = sorted(set(export_overrides) - run_export_node_ids)
    if unused_export_overrides:
        raise WorkflowExecutionError(
            "export-run override does not select a runnable export: "
            + ", ".join(unused_export_overrides)
        )
    resolved_export_root = (
        Path(export_root).expanduser().resolve() if export_root is not None else None
    )
    resolved_scratch_root = (
        Path(scratch_root).expanduser().resolve() if scratch_root is not None else None
    )
    admission_node_ids = {
        node.node_id
        for node in run_nodes
        if node.stage_id in STAGE_ADMISSION_COMMAND_BUILDERS
    }
    resolved_admission_receipt_root = (
        Path(admission_receipt_root).expanduser().resolve()
        if admission_receipt_root is not None
        else None
    )
    if admission_node_ids and resolved_admission_receipt_root is None:
        raise WorkflowExecutionError(
            "runnable admission-bound stages require an explicit "
            "admission_receipt_root: " + ", ".join(sorted(admission_node_ids))
        )
    source_root = Path(zarr_path).expanduser().resolve()
    if resolved_admission_receipt_root is not None and _path_is_within(
        resolved_admission_receipt_root, source_root
    ):
        raise WorkflowExecutionError(
            "admission_receipt_root must remain outside the analysis Zarr"
        )
    if run_export_node_ids and (
        resolved_export_root is None or resolved_scratch_root is None
    ):
        raise WorkflowExecutionError(
            "runnable export nodes require explicit export_root and scratch_root"
        )
    if run_export_node_ids:
        assert resolved_export_root is not None and resolved_scratch_root is not None
        if _path_is_within(resolved_export_root, source_root):
            raise WorkflowExecutionError(
                "export_root must remain outside the analysis Zarr"
            )
        if _path_is_within(resolved_scratch_root, source_root):
            raise WorkflowExecutionError(
                "scratch_root must remain outside the analysis Zarr"
            )
        if _path_is_within(resolved_scratch_root, resolved_export_root):
            raise WorkflowExecutionError(
                "scratch_root must remain outside the immutable export root"
            )
        if _path_is_within(resolved_export_root, resolved_scratch_root):
            raise WorkflowExecutionError(
                "export_root must remain outside node-local scratch"
            )

    if "subject_mask_quality" in run_stage_ids:
        if resolved_scratch_root is None:
            raise WorkflowExecutionError(
                "a runnable subject_mask_quality stage requires an explicit "
                "scratch_root"
            )
        if _path_is_within(resolved_scratch_root, source_root):
            raise WorkflowExecutionError(
                "scratch_root must remain outside the analysis Zarr"
            )

    output_runs: dict[str, str] = {}
    export_runs: dict[str, str] = {}
    resolved_runs: dict[str, str] = {}
    for node in workflow_plan.nodes:
        if node.action == "reuse" and node.stage_id is not None:
            if not node.selected_run:
                raise WorkflowExecutionError(
                    f"reused node {node.node_id!r} has no selected run"
                )
            resolved_runs[node.node_id] = node.selected_run
        elif (
            node.action == "run"
            and node.node_id in executable_node_ids
            and node.kind == "export"
        ):
            output_run = export_overrides.get(node.node_id) or default_output_run_name(
                execution_id=execution_id,
                node_id=node.node_id,
            )
            export_runs[node.node_id] = output_run
            resolved_runs[node.node_id] = output_run
        elif (
            node.action == "run"
            and node.node_id in executable_node_ids
            and node.stage_id is not None
        ):
            workflow_node = workflow_nodes[node.node_id]
            if workflow_node.output_run_from is not None:
                if node.stage_id in overrides:
                    raise WorkflowExecutionError(
                        f"stage {node.stage_id!r} inherits its output run from "
                        f"{workflow_node.output_run_from!r}; --output-run is not allowed"
                    )
                try:
                    output_run = resolved_runs[workflow_node.output_run_from]
                except KeyError as exc:
                    raise WorkflowExecutionError(
                        f"node {node.node_id!r} cannot resolve inherited output run "
                        f"from {workflow_node.output_run_from!r}"
                    ) from exc
            else:
                output_run = overrides.get(node.stage_id) or default_output_run_name(
                    execution_id=execution_id,
                    node_id=node.node_id,
                )
            output_runs[node.stage_id] = output_run
            resolved_runs[node.node_id] = output_run

    commands: list[StageCommand] = []
    for node_id in workflow_plan.execution_order:
        node = planned_by_id[node_id]
        if node.kind == "export":
            builder = EXPORT_COMMAND_BUILDERS.get(node.node_id)
            if builder is None:
                raise WorkflowExecutionError(
                    f"export node {node_id!r} requires an execution adapter that is not implemented"
                )
            output_run = export_runs[node.node_id]
            output_kind = "parquet_export"
            assert resolved_export_root is not None
            output_root = str(resolved_export_root)
        elif node.kind in {"analysis", "visualization"} and node.stage_id is not None:
            builder = STAGE_COMMAND_BUILDERS.get(node.stage_id)
            if builder is None:
                raise WorkflowExecutionError(
                    f"stage {node.stage_id!r} has no command adapter"
                )
            output_run = output_runs[node.stage_id]
            output_kind = "zarr_stage"
            output_root = str(Path(zarr_path).expanduser().resolve())
        else:
            raise WorkflowExecutionError(
                f"node {node_id!r} requires an execution adapter that is not implemented"
            )
        dependency_runs = {
            dependency: resolved_runs[dependency]
            for dependency in workflow_nodes[node_id].depends_on
            if dependency in resolved_runs
        }
        context = StageCommandContext(
            zarr_path=Path(zarr_path),
            node=node,
            output_run=output_run,
            dependency_runs=MappingProxyType(dependency_runs),
            python_executable=str(python_executable),
            num_workers=int(num_workers),
            export_root=resolved_export_root,
            scratch_root=resolved_scratch_root,
            admission_receipt_path=(
                resolved_admission_receipt_root / f"{node.node_id}__{output_run}.json"
                if node.stage_id in STAGE_ADMISSION_COMMAND_BUILDERS
                and resolved_admission_receipt_root is not None
                else None
            ),
            execution_profile=execution_profile,
            stage_method=workflow.stage_methods.get(node.stage_id, {}),
        )
        admission_builder = (
            STAGE_ADMISSION_COMMAND_BUILDERS.get(node.stage_id)
            if node.stage_id is not None
            else None
        )
        admission = (
            StageAdmissionCommand(
                receipt_path=str(_required_admission_receipt_path(context)),
                argv=admission_builder(context),
            )
            if admission_builder is not None
            else None
        )
        commands.append(
            StageCommand(
                node_id=node.node_id,
                node_kind=node.kind,
                stage_id=node.stage_id,
                output_run=output_run,
                output_kind=output_kind,
                output_root=output_root,
                dependency_runs=MappingProxyType(dependency_runs),
                argv=builder(context),
                admission=admission,
            )
        )

    return WorkflowExecutionPlan(
        execution_id=execution_id,
        execution_profile_id=execution_profile.profile_id,
        workflow_plan=workflow_plan,
        output_runs=MappingProxyType(output_runs),
        export_runs=MappingProxyType(export_runs),
        commands=tuple(commands),
    )


__all__ = [
    "EXECUTION_SCHEMA_ID",
    "EXECUTION_LEGACY_SCHEMA_VERSION",
    "EXECUTION_PRODUCTION_SCHEMA_VERSION",
    "EXECUTION_SCHEMA_VERSION",
    "EXPORT_COMMAND_BUILDERS",
    "STAGE_ADMISSION_COMMAND_BUILDERS",
    "STAGE_COMMAND_BUILDERS",
    "StageAdmissionCommand",
    "StageCommand",
    "WorkflowExecutionError",
    "WorkflowExecutionPlan",
    "build_workflow_execution_plan",
    "default_output_run_name",
]
