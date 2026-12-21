"""TailCycleNet as a whole-recording keypoint producer: plan-time binding and job.

``fisheye.cluster.keypoints.whole_recording`` plans one terminal prediction job
per recording.  This module holds what differs when that job is
``fisheye.utils.run_whole_recording_tailcyclenet_terminal``: the request, the
checks made before any job is planned, the producer record a plan carries, and
the worker command.  Job names, output locations and the runtime wrapper are
the shared ones in :mod:`fisheye.cluster.keypoints.common`, so the finalize job
is planned exactly as for the 5-point producer.

The model is not registered.  A plan binds it by path and SHA-256, and binds
the TailCycleNet program by the identity file of its pinned environment.

Design: ``docs/design/2026-12-20-tailcyclenet-production-keypoints``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from fisheye.cluster.keypoints.common import (
    FlatRoiCacheBinding,
    KeypointRunNames,
    build_terminal_prediction_lsf_job,
    terminal_prediction_job_layout,
)
from fisheye.cluster.lsf import LsfJob, LsfResources
from fisheye.shared.flat_roi_cache import load_flat_roi_cache_manifest
from fisheye.shared.pose_schema import schema_from_package
from fisheye.shared.tailcyclenet_terminal_adapter import (
    build_tailcyclenet_pose_model_binding,
    tailcyclenet_environment_identity,
)
from fisheye.shared.zarr.benchmark_runtime import sha256_file

KEYPOINT_PRODUCER_TAILCYCLENET = "tailcyclenet"
TAILCYCLENET_TERMINAL_MODULE = "fisheye.utils.run_whole_recording_tailcyclenet_terminal"
FLAT_ROI_CACHE_PUBLISHER_MODULE = "fisheye.cluster.flat_roi_cache"
DEFAULT_TAILCYCLENET_MAX_RAM_GB = 48
DEFAULT_TAILCYCLENET_FRAME_CHECK_COUNT = 16
# One L4, 8 slots, 64 GB and about 2.5 h for a 543,596-frame stream in the
# trial.  The cluster's memory limit follows the slot count, so the 8 slots are
# what make the memory available.
DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES = LsfResources(
    queue="gpu_l4", ncores=8, mem_gb=64, gpus=1, walltime="4:00"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class TailCycleNetProducerRequest:
    """What a caller names to plan TailCycleNet in place of the 5-point model."""

    environment: Path
    model_path: Path
    model_sha256: str
    dataset_name: str
    max_ram_gb: int = DEFAULT_TAILCYCLENET_MAX_RAM_GB
    frame_check_count: int = DEFAULT_TAILCYCLENET_FRAME_CHECK_COUNT


@dataclass(frozen=True)
class TailCycleNetProducerBinding:
    """A checked TailCycleNet producer: what every job of one plan will run."""

    environment: Path
    environment_identity: Mapping[str, Any]
    model_path: Path
    model_sha256: str
    dataset_name: str
    pose_schema: str
    pose_model_schema_binding_sha256: str
    max_ram_gb: int
    frame_check_count: int

    def to_json(self) -> dict[str, Any]:
        return {
            "producer": KEYPOINT_PRODUCER_TAILCYCLENET,
            "terminal_module": TAILCYCLENET_TERMINAL_MODULE,
            "model": {
                "path": str(self.model_path),
                "sha256": self.model_sha256,
            },
            "environment": dict(self.environment_identity),
            "dataset_name": self.dataset_name,
            "pose_schema": self.pose_schema,
            "pose_model_schema_binding_sha256": self.pose_model_schema_binding_sha256,
            "max_ram_gb": self.max_ram_gb,
            "frame_check_count": self.frame_check_count,
        }


def resolve_tailcyclenet_producer_binding(
    request: TailCycleNetProducerRequest,
    *,
    pose_schema: str,
) -> TailCycleNetProducerBinding:
    """Check the environment, the model bytes and the pose schema, then bind them.

    These are the checks the terminal job repeats on the node.  Making them
    here means a wrong path or digest stops the plan, not a GPU job.  The model
    file is read once in full to hash it.
    """

    environment = Path(request.environment).expanduser().resolve()
    model_path = Path(request.model_path).expanduser().resolve()
    expected_sha256 = str(request.model_sha256).strip()
    dataset_name = str(request.dataset_name).strip()
    schema_name = str(pose_schema).strip()
    if _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError(
            "The TailCycleNet model SHA-256 must be 64 lower-case hexadecimal digits."
        )
    if not dataset_name:
        raise ValueError("The TailCycleNet dataset name is required.")
    if not schema_name:
        raise ValueError("The TailCycleNet producer requires a pose schema name.")
    if type(request.max_ram_gb) is not int or request.max_ram_gb <= 0:
        raise ValueError("TailCycleNet max RAM must be a positive whole number of GB.")
    if type(request.frame_check_count) is not int or request.frame_check_count <= 0:
        raise ValueError("TailCycleNet frame-check count must be a positive integer.")
    if not environment.is_dir():
        raise FileNotFoundError(f"TailCycleNet environment not found: {environment}")
    identity = tailcyclenet_environment_identity(environment)
    if not model_path.is_file():
        raise FileNotFoundError(f"TailCycleNet model file not found: {model_path}")
    observed_sha256 = sha256_file(model_path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            "TailCycleNet model bytes differ from the expected SHA-256: "
            f"{model_path} is {observed_sha256}, expected {expected_sha256}."
        )
    binding = build_tailcyclenet_pose_model_binding(
        model_sha256=observed_sha256,
        pose_schema=schema_from_package(schema_name),
        tailcyclenet_dataset_name=dataset_name,
    )
    return TailCycleNetProducerBinding(
        environment=environment,
        environment_identity=identity,
        model_path=model_path,
        model_sha256=observed_sha256,
        dataset_name=dataset_name,
        pose_schema=schema_name,
        pose_model_schema_binding_sha256=str(binding["binding_sha256"]),
        max_ram_gb=request.max_ram_gb,
        frame_check_count=request.frame_check_count,
    )


def _publishes_flat_roi_cache(job: LsfJob, manifest_path: Path) -> bool:
    """Whether ``job`` runs the shared flat-cache publisher for this manifest.

    A cache build is either the job's own command or one task of a bundle.  The
    publisher must be given the planned contract, which is what makes it refuse
    a cache whose shape or byte count differs from the plan.
    """

    commands = [tuple(job.command)]
    if job.execution_group is not None:
        commands.extend(tuple(task.command) for task in job.execution_group.tasks)
    for command in commands:
        runs_publisher = any(
            flag == "-m" and module == FLAT_ROI_CACHE_PUBLISHER_MODULE
            for flag, module in zip(command, command[1:])
        )
        publishes_manifest = any(
            flag == "--manifest-path" and value == str(manifest_path)
            for flag, value in zip(command, command[1:])
        )
        if (
            runs_publisher
            and publishes_manifest
            and "--expected-contract-json-file" in command
        ):
            return True
    return False


def require_tailcyclenet_cache(
    cache: FlatRoiCacheBinding,
    *,
    target_id: str,
    producer_job: LsfJob | None = None,
) -> None:
    """Refuse a flat ROI cache the lossless staging encode cannot take.

    The job stages cache rows as one gray video without padding or resizing, so
    the rows must be uint8 with an even height and width.

    A cache that exists states its pixel type in its manifest.  A cache still
    to be built has no manifest, so it is accepted only when the plan itself
    guarantees uint8: ``producer_job`` is the plan's job that publishes this
    manifest through ``fisheye.cluster.flat_roi_cache`` with the planned
    contract, and the planned binding states one byte per pixel.  The flat cache
    format is uint8 by construction: the builder writes no other pixel type and
    the publisher validates what it built (uint8, planned shape and byte count)
    before it publishes.  The terminal job checks pixel type and dimensions
    again on the node.
    """

    rows, height, width = (int(value) for value in cache.shape)
    if cache.availability == "existing":
        array = load_flat_roi_cache_manifest(cache.manifest_path).get("array")
        if not isinstance(array, Mapping):
            raise ValueError("Flat ROI cache manifest lacks array metadata.")
        dtype_name = str(array.get("dtype") or "")
        if dtype_name != "uint8":
            raise ValueError(
                f"TailCycleNet staging for {target_id!r} requires a uint8 flat ROI "
                f"cache, not {dtype_name!r}."
            )
        if list(array.get("shape") or ()) != [rows, height, width]:
            raise ValueError(
                f"Flat ROI cache manifest shape for {target_id!r} differs from its "
                "binding."
            )
    else:
        if (
            producer_job is None
            or producer_job.job_key != cache.producer_job_key
            or not _publishes_flat_roi_cache(producer_job, cache.manifest_path)
        ):
            raise ValueError(
                f"TailCycleNet planning for {target_id!r} cannot rely on the pixel "
                "type of its planned flat ROI cache: no job of this plan publishes "
                f"{cache.manifest_path} through {FLAT_ROI_CACHE_PUBLISHER_MODULE} "
                "with the planned contract."
            )
        if int(cache.total_bytes) != rows * height * width:
            raise ValueError(
                f"TailCycleNet staging for {target_id!r} requires a uint8 flat ROI "
                f"cache, but its planned cache states {cache.total_bytes} bytes for "
                f"{rows}x{height}x{width} pixels."
            )
    if height % 2 or width % 2:
        raise ValueError(
            f"TailCycleNet staging for {target_id!r} requires even crop dimensions, "
            f"not {width}x{height}; refusing to pad or resize."
        )


def build_tailcyclenet_prediction_job(
    *,
    workflow_id: str,
    target_id: str,
    recording_id: str,
    recording_dir: Path,
    analysis_zarr: Path,
    repo: Path,
    palette_commit: str,
    run_root: Path,
    run_names: KeypointRunNames,
    producer: TailCycleNetProducerBinding,
    cache: FlatRoiCacheBinding,
    roi_provider_record_sha256: str | None,
    resources: LsfResources,
) -> LsfJob:
    """Plan the TailCycleNet terminal job for one recording."""

    layout = terminal_prediction_job_layout(
        workflow_id=workflow_id,
        target_id=target_id,
        run_root=run_root,
    )
    worker: list[str] = [
        str(repo / "scripts" / "py"),
        "-m",
        TAILCYCLENET_TERMINAL_MODULE,
        "--recording-id",
        str(recording_id),
        "--recording-dir",
        str(recording_dir),
        "--analysis-zarr",
        str(analysis_zarr),
        "--crop-run",
        cache.crop_run,
        "--cache-manifest",
        str(cache.manifest_path),
        "--tailcyclenet-env",
        str(producer.environment),
        "--tailcyclenet-dataset-name",
        producer.dataset_name,
        "--expected-model-path",
        str(producer.model_path),
        "--expected-model-sha256",
        producer.model_sha256,
        "--pose-schema",
        producer.pose_schema,
        "--terminal-run-id",
        run_names.terminal_run,
        "--terminal-output",
        str(layout.terminal_output),
        "--scratch-root",
        layout.scratch_stage,
        "--max-ram-gb",
        str(producer.max_ram_gb),
        "--frame-check-count",
        str(producer.frame_check_count),
    ]
    if roi_provider_record_sha256 is not None:
        worker.extend(("--roi-provider-record-sha256", str(roi_provider_record_sha256)))
    return build_terminal_prediction_lsf_job(
        layout=layout,
        worker=worker,
        workflow_id=workflow_id,
        repo=repo,
        palette_commit=palette_commit,
        run_root=run_root,
        resources=resources,
        metadata={
            "target_id": target_id,
            "recording_id": str(recording_id),
            "analysis_zarr": str(analysis_zarr),
            "terminal_run": run_names.terminal_run,
            "terminal_output": str(layout.terminal_output),
            "keypoint_producer": producer.to_json(),
            "cache": cache.to_json(),
            "roi_provider_record_sha256": roi_provider_record_sha256,
            "palette_repo": str(repo),
            "palette_commit": palette_commit,
            "publication_boundary": "strict_v2_finalizer_only",
        },
    )


__all__ = [
    "DEFAULT_TAILCYCLENET_FRAME_CHECK_COUNT",
    "DEFAULT_TAILCYCLENET_MAX_RAM_GB",
    "DEFAULT_TAILCYCLENET_PREDICTION_RESOURCES",
    "KEYPOINT_PRODUCER_TAILCYCLENET",
    "TAILCYCLENET_TERMINAL_MODULE",
    "TailCycleNetProducerBinding",
    "TailCycleNetProducerRequest",
    "build_tailcyclenet_prediction_job",
    "require_tailcyclenet_cache",
    "resolve_tailcyclenet_producer_binding",
]
