"""Plan registry-discovered whole-video detection as one bounded LSF array.

A legacy full stream (authoritative role plus ``video_path``) is one
identity-mapped whole video. A unified recording registers its full stream as a
``rolling_clip_collection_v1`` contract; it is adapted to a clipped-collection
target (one work unit per sealed clip, including the one-clip case) and runs
through the same indexed native clip-artifact path as clipped recordings.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from fisheye.cluster.clipped_detection import (
    DetectionModelSpec,
)
from fisheye.cluster.clipped_inference import build_ssh_bsub_runner
from fisheye.cluster.clipped_lsf import build_job
from fisheye.cluster.crop_snapshot import (
    CropSnapshotFragmentInputs,
    CropSnapshotFragmentOutputs,
    build_crop_snapshot_fragment,
)
from fisheye.cluster.keypoints.common import safe_component
from fisheye.cluster.lsf import (
    LsfResources,
    LsfWorkflow,
    LsfWorkflowFragment,
    compose_lsf_workflow,
    submit_lsf_workflow,
    write_json_snapshot,
)
from fisheye.cluster.recording_layout import (
    RecordingLayout,
    RecordingTarget,
    clipped_recording_target,
    whole_video_recording_target,
)
from fisheye.cluster.native_detection import (
    NativeDetectionClipSpec,
    NativeDetectionFragmentInputs,
    NativeDetectionModelSpec,
    build_native_detection_cohort_fragment,
)
from fisheye.cluster.native_detection_authority import (
    NativeClipCollectionAuthority,
    load_native_archive_authority,
    load_native_clip_collection_authority,
)
from fisheye.cluster.registry_update_policy import (
    DEFERRED_REGISTRY_UPDATE_KEY,
    REGISTRY_UPDATE_JOB,
    add_registry_update_argument,
    deferred_registry_update_record,
    normalize_registry_update,
)
from fisheye.cluster.recording_detection_postprocess import (
    REGISTERED_GATE_REQUIREMENTS,
    RecordingDetectionPostprocessOutputs,
    RecordingDetectionPostprocessInputs,
    build_recording_detection_postprocess_fragment,
)
from fisheye.shared.crop_defaults import DEFAULT_ZEBRAFISH_CROP_SIZE_PX
from fisheye.registry.db import Registry, RegistryPaths
from fisheye.registry.model_resolution import (
    load_candidates,
    load_target_profile,
    resolve_recording_id,
    verify_deployment_artifact_content,
)
from fisheye.utils.run_detection_artifact import (
    FRAME_MAPPING_MODE_IDENTITY,
    FRAME_MAPPING_MODE_INDEXED,
    clip_camera_artifact_group_path,
)


PLAN_SCHEMA = "palette.whole_video_detection_cohort_plan.v1"
FAMILY = "whole_video_detection"
DEFAULT_REPO = Path("/groups/johnson/johnsonlab/jeremy/gitrepos/palette")
AUTHORITATIVE_FULL_FRAME_ROLE = "ingest_authoritative_full_frame"
CLIP_COLLECTION_SOURCE_PROFILE = "rolling_clip_collection_v1"


def _repo_commit(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    )
    commit = result.stdout.strip()
    if len(commit) != 40:
        raise ValueError("Palette checkout did not resolve one full commit SHA.")
    return commit


@dataclass(frozen=True)
class RegistryWholeVideoTarget:
    """One exact registry dataset and its authoritative full-frame stream."""

    dataset_id: str
    target: RecordingTarget
    stream_key: str
    stream_role: str | None
    clip_collection: NativeClipCollectionAuthority | None = None

    def __post_init__(self) -> None:
        clipped = self.target.layout is RecordingLayout.CLIPPED_COLLECTION
        if clipped != (self.clip_collection is not None):
            raise ValueError(
                "Clipped-collection targets require exactly their sealed collection."
            )

    def to_json(self) -> dict[str, object]:
        if self.clip_collection is not None:
            return self._clip_collection_json(self.clip_collection)
        unit = self.target.work_units[0]
        return {
            "dataset_id": self.dataset_id,
            "target_id": self.target.target_id,
            "recording_id": self.target.recording_id,
            "recording_dir": str(self.target.recording_dir),
            "analysis_zarr": str(self.target.analysis_zarr),
            "camera_serial": unit.camera_serial,
            "video_path": str(unit.video_path),
            "stream_key": self.stream_key,
            "stream_role": self.stream_role,
            "frame_mapping": unit.frame_mapping.to_json(),
        }

    def _clip_collection_json(
        self, collection: NativeClipCollectionAuthority
    ) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "target_id": self.target.target_id,
            "recording_id": self.target.recording_id,
            "recording_dir": str(self.target.recording_dir),
            "analysis_zarr": str(self.target.analysis_zarr),
            "camera_serial": self.target.work_units[0].camera_serial,
            "layout": self.target.layout.value,
            "stream_key": self.stream_key,
            "stream_role": self.stream_role,
            "stream_source_profile": CLIP_COLLECTION_SOURCE_PROFILE,
            "clip_collection": collection.to_json(),
            "work_units": [unit.to_json() for unit in self.target.work_units],
        }


@dataclass(frozen=True)
class WholeVideoDetectionCohortPlan:
    """Immutable planner result suitable for dry-run evidence or submission."""

    run_label: str
    workflow_id: str
    repo: Path
    registry_path: Path
    run_root: Path
    targets: tuple[RegistryWholeVideoTarget, ...]
    model: DetectionModelSpec
    detect_run: str
    quality_run: str | None
    refined_run: str | None
    crop_run: str | None
    registered_gate_requirement: str
    registered_gate_run: str | None
    selection_policy_id: str
    postprocess_outputs: tuple[RecordingDetectionPostprocessOutputs, ...]
    crop_outputs: tuple[CropSnapshotFragmentOutputs, ...]
    max_concurrent: int
    lsf_workflow: LsfWorkflow
    max_detections_per_frame: int | None = None
    deferred_registry_update: Mapping[str, object] | None = None

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": PLAN_SCHEMA,
            "run_label": self.run_label,
            "workflow_id": self.workflow_id,
            "repo": str(self.repo),
            "registry": str(self.registry_path),
            "run_root": str(self.run_root),
            "target_count": len(self.targets),
            "targets": [target.to_json() for target in self.targets],
            "model": {
                "set_id": self.model.set_id,
                "run_id": self.model.run_id,
                "path": str(self.model.path),
                "sha256": self.model.sha256,
            },
            "detect_run": self.detect_run,
            "quality_run": self.quality_run,
            "refined_run": self.refined_run,
            "crop_run": self.crop_run,
            "registered_dish_geometry": {
                "gate_requirement": self.registered_gate_requirement,
                "gate_run": self.registered_gate_run,
                "selection_policy_id": self.selection_policy_id,
            },
            "postprocess_outputs": [
                output.to_json() for output in self.postprocess_outputs
            ],
            "crop_outputs": [output.to_json() for output in self.crop_outputs],
            "scheduler": {
                "execution_mode": "lsf_array",
                "max_concurrent": self.max_concurrent,
            },
            "lsf_workflow": self.lsf_workflow.to_json(),
        }
        if self.max_detections_per_frame is not None:
            payload["max_detections_per_frame"] = self.max_detections_per_frame
        if self.deferred_registry_update is not None:
            payload[DEFERRED_REGISTRY_UPDATE_KEY] = dict(self.deferred_registry_update)
        return payload


def _recording_dir_for_zarr(zarr_path: Path) -> Path:
    if zarr_path.parent.name == "zarr":
        return zarr_path.parent.parent
    raise ValueError(
        "Whole-video production requires the canonical "
        f"<recording>/zarr/<archive>.zarr layout: {zarr_path}"
    )


@dataclass(frozen=True)
class _ArchiveRef:
    recording_id: str
    analysis_zarr: Path


def _target_id(recording_id: str, index: int) -> str:
    return safe_component(
        recording_id,
        default=f"recording_{index:04d}",
        max_length=80,
    )


def _stream_contract(stream: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = stream["contract_json"]
    if not raw:
        return {}
    try:
        value = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Registry stream contract is not JSON for {stream['recording_id']!r}."
        ) from exc
    if not isinstance(value, Mapping):
        raise ValueError(
            f"Registry stream contract is not an object for {stream['recording_id']!r}."
        )
    return value


def _recording_file(recording_dir: Path, value: object, *, label: str) -> Path:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} is missing.")
    declared = Path(text).expanduser()
    path = (
        declared.resolve()
        if declared.is_absolute()
        else (recording_dir / declared).resolve()
    )
    try:
        path.relative_to(recording_dir)
    except ValueError as exc:
        raise ValueError(f"{label} escapes the recording root: {declared}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not live: {path}")
    return path


def _clip_index_rows(path: Path, *, recording_id: str) -> list[Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"recording_clip_index.json is not an object: {path}")
    if str(payload.get("recording_id") or "") != recording_id:
        raise ValueError(
            f"recording_clip_index.json names recording "
            f"{payload.get('recording_id')!r}, not {recording_id!r}."
        )
    clips = payload.get("clips")
    if "rows" in payload and payload.get("rows") != clips:
        raise ValueError("recording_clip_index.json clips and rows disagree.")
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"recording_clip_index.json lists no clips: {path}")
    if not all(isinstance(clip, Mapping) for clip in clips):
        raise ValueError("recording_clip_index.json contains a non-object clip.")
    return clips


def _registry_clip_collection_target(
    registry: Registry,
    *,
    dataset_id: str,
    recording_id: str,
    zarr_path: Path,
    target_id: str,
) -> RegistryWholeVideoTarget:
    """Adapt one unified clip-collection full stream to a clipped target."""

    streams = [
        stream
        for stream in registry.query_acquisition_video_streams_current(
            dataset_id=dataset_id,
            recording_id=recording_id,
            output_kind="full",
            availability_status="ok",
        )
        if not str(stream["role"] or "").strip()
        and _stream_contract(stream).get("source_profile")
        == CLIP_COLLECTION_SOURCE_PROFILE
    ]
    if len(streams) != 1:
        raise ValueError(
            f"Recording {recording_id!r} requires exactly one available "
            f"{AUTHORITATIVE_FULL_FRAME_ROLE!r} stream with a video, or one "
            f"{CLIP_COLLECTION_SOURCE_PROFILE!r} clip-collection full stream; "
            f"found 0 and {len(streams)}."
        )
    stream = streams[0]
    contract = _stream_contract(stream)
    recording_dir = _recording_dir_for_zarr(zarr_path)
    clip_index_path = _recording_file(
        recording_dir,
        contract.get("recording_clip_index"),
        label=f"Registry recording_clip_index for {recording_id!r}",
    )
    camera_serial = str(stream["camera_id"] or "").strip()
    if not camera_serial or str(contract.get("camera_id") or "") != camera_serial:
        raise ValueError(
            f"Clip-collection stream camera is missing or inconsistent for "
            f"{recording_id!r}."
        )
    frame_count = int(stream["frame_count"] or 0)
    if frame_count <= 0 or int(contract.get("frame_count") or 0) != frame_count:
        raise ValueError(
            f"Clip-collection stream frame count is missing or inconsistent for "
            f"{recording_id!r}."
        )
    clips = _clip_index_rows(clip_index_path, recording_id=recording_id)
    cameras = sorted({str(clip.get("camera_serial") or "") for clip in clips})
    if cameras != [camera_serial]:
        raise ValueError(
            f"recording_clip_index.json for {recording_id!r} lists camera(s) "
            f"{cameras!r}; the registry stream is camera {camera_serial!r}."
        )
    declared_total = sum(int(clip.get("frame_count") or 0) for clip in clips)
    if declared_total != frame_count:
        raise ValueError(
            f"Clip frame counts for {recording_id!r} sum to {declared_total}; "
            f"the registry stream declares {frame_count} frames."
        )
    if int(contract.get("member_count") or 0) != len(clips):
        raise ValueError(
            f"recording_clip_index.json for {recording_id!r} lists {len(clips)} "
            f"clips; the registry stream declares {contract.get('member_count')!r}."
        )
    declared = sorted(
        (
            int(clip.get("clip_index", -1)),
            str(clip.get("clip_id") or ""),
            int(clip.get("frame_count") or 0),
            _recording_file(
                recording_dir,
                clip.get("video_path"),
                label=f"Clip video {clip.get('clip_id')!r} for {recording_id!r}",
            ),
        )
        for clip in clips
    )
    collection = load_native_clip_collection_authority(
        _ArchiveRef(recording_id=recording_id, analysis_zarr=zarr_path),
        recording_dir=recording_dir,
    )
    if collection.recording_clip_index != clip_index_path:
        raise ValueError(
            f"Registry clip index for {recording_id!r} is not the sealed "
            f"collection index: {collection.recording_clip_index}."
        )
    if collection.archive.camera_serial != camera_serial:
        raise ValueError(
            "Clip-collection stream camera differs from acquisition authority."
        )
    if collection.archive.n_frames != frame_count:
        raise ValueError(
            f"Registry frame count {frame_count} differs from acquisition "
            f"authority {collection.archive.n_frames} for {recording_id!r}."
        )
    sealed = [
        (member.clip_index, member.clip_id, member.frame_count, member.video_path)
        for member in collection.members
    ]
    if sealed != declared:
        raise ValueError(
            f"recording_clip_index.json for {recording_id!r} differs from the "
            "sealed clipped collection."
        )
    target = clipped_recording_target(
        target_id=target_id,
        recording_id=recording_id,
        recording_dir=recording_dir,
        analysis_zarr=zarr_path,
        work_units=[
            {
                "work_unit_id": f"{target_id}:{member.clip_id}",
                "clip_id": member.clip_id,
                "clip_index": member.clip_index,
                "camera_serial": camera_serial,
                "frame_count": member.frame_count,
                "source": {"video_path": str(member.video_path)},
            }
            for member in collection.members
        ],
        recording_frame_index=collection.recording_frame_index,
    )
    return RegistryWholeVideoTarget(
        dataset_id=dataset_id,
        target=target,
        stream_key=str(stream["stream_key"]),
        stream_role=None,
        clip_collection=collection,
    )


def discover_registry_whole_video_targets(
    registry: Registry,
    *,
    recording_ids: Sequence[str] = (),
    path_contains: str | None = None,
    zarr_use: str = "analysis",
    limit: int | None = None,
) -> tuple[RegistryWholeVideoTarget, ...]:
    """Discover exact analysis Zarr/full-video pairs without opening Zarr."""

    requested = tuple(
        str(value).strip() for value in recording_ids if str(value).strip()
    )
    if len(set(requested)) != len(requested):
        raise ValueError("Requested recording ids must be unique.")
    if not requested and not str(path_contains or "").strip():
        raise ValueError(
            "Registry discovery requires explicit recording ids or --path-contains."
        )
    rows = registry.query_datasets(
        zarr_use=zarr_use,
        path_contains=path_contains,
        status="active",
        require_recording=True,
        limit=limit,
    )
    if requested:
        requested_set = set(requested)
        rows = [row for row in rows if str(row["recording_id"]) in requested_set]
        missing = requested_set - {str(row["recording_id"]) for row in rows}
        if missing:
            raise ValueError(
                "Registry discovery did not resolve requested recording ids: "
                + ", ".join(sorted(missing))
            )
    if not rows:
        raise ValueError(
            "Registry discovery selected no whole-video analysis datasets."
        )

    rows_by_recording: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        rows_by_recording.setdefault(str(row["recording_id"]), []).append(row)
    duplicates = {
        recording_id: values
        for recording_id, values in rows_by_recording.items()
        if len(values) != 1
    }
    if duplicates:
        raise ValueError(
            "Whole-video planning requires one active analysis dataset per recording; "
            f"ambiguous recordings: {sorted(duplicates)!r}."
        )

    discovered: list[RegistryWholeVideoTarget] = []
    for index, recording_id in enumerate(sorted(rows_by_recording)):
        row = rows_by_recording[recording_id][0]
        dataset_id = str(row["dataset_id"])
        zarr_path = Path(str(row["zarr_path"])).expanduser().resolve()
        if not (zarr_path / "zarr.json").is_file():
            raise FileNotFoundError(
                f"Registered analysis Zarr is not a live Zarr v3 root: {zarr_path}"
            )
        streams = registry.query_acquisition_video_streams_current(
            dataset_id=dataset_id,
            recording_id=recording_id,
            output_kind="full",
            availability_status="ok",
            require_video=True,
        )
        streams = [
            stream
            for stream in streams
            if str(stream["role"] or "") == AUTHORITATIVE_FULL_FRAME_ROLE
        ]
        if not streams:
            discovered.append(
                _registry_clip_collection_target(
                    registry,
                    dataset_id=dataset_id,
                    recording_id=recording_id,
                    zarr_path=zarr_path,
                    target_id=_target_id(recording_id, index),
                )
            )
            continue
        if len(streams) != 1:
            raise ValueError(
                f"Recording {recording_id!r} requires exactly one available "
                f"{AUTHORITATIVE_FULL_FRAME_ROLE!r} stream; found {len(streams)}."
            )
        stream = streams[0]
        recording_dir = _recording_dir_for_zarr(zarr_path)
        video_value = str(stream["video_path"] or "").strip()
        if not video_value:
            raise ValueError(
                f"Registry full-video path is missing for {recording_id!r}."
            )
        declared_video_path = Path(video_value).expanduser()
        if declared_video_path.is_absolute():
            video_path = declared_video_path.resolve()
        else:
            video_path = (recording_dir / declared_video_path).resolve()
            try:
                video_path.relative_to(recording_dir)
            except ValueError as exc:
                raise ValueError(
                    "Registry relative full-video path escapes the recording root for "
                    f"{recording_id!r}: {declared_video_path}"
                ) from exc
        if not video_path.is_file():
            raise FileNotFoundError(
                f"Registry full-video path is not live for {recording_id!r}: {video_path}"
            )
        camera_serial = str(
            stream["camera_id"] or row["camera_serial"] or row["camera_id"] or ""
        ).strip()
        if not camera_serial:
            raise ValueError(f"Recording {recording_id!r} has no camera serial.")
        target_id = _target_id(recording_id, index)
        target = whole_video_recording_target(
            target_id=target_id,
            recording_id=recording_id,
            recording_dir=recording_dir,
            analysis_zarr=zarr_path,
            video_path=video_path,
            camera_serial=camera_serial,
        )
        discovered.append(
            RegistryWholeVideoTarget(
                dataset_id=dataset_id,
                target=target,
                stream_key=str(stream["stream_key"]),
                stream_role=str(stream["role"]),
            )
        )

    target_ids = [item.target.target_id for item in discovered]
    if len(set(target_ids)) != len(target_ids):
        raise ValueError(
            "Registry recording ids collide after safe target normalization."
        )
    return tuple(discovered)


def resolve_detection_model_for_targets(
    registry: Registry,
    targets: Sequence[RegistryWholeVideoTarget],
    *,
    set_id: str,
    run_id: str,
) -> DetectionModelSpec:
    """Require one exact successful, content-pinned model for the cohort."""

    identities: set[tuple[str, str, str, str]] = set()
    for item in targets:
        target = item.target
        resolved_recording_id = resolve_recording_id(
            registry,
            recording_id=target.recording_id,
            recording_dir=target.recording_dir,
        )
        profile = load_target_profile(registry, resolved_recording_id)
        candidates = load_candidates(
            registry,
            target=profile,
            task="detect",
            set_id_filter=set_id,
            include_non_success=False,
        )
        exact = [candidate for candidate in candidates if candidate.run_id == run_id]
        if len(exact) != 1:
            raise ValueError(
                f"Expected one successful detect model {set_id!r}/{run_id!r} for "
                f"{target.recording_id!r}; found {len(exact)}."
            )
        candidate = exact[0]
        if not candidate.model_sha256:
            raise ValueError(f"Registered detection model {run_id!r} has no SHA-256.")
        verification = verify_deployment_artifact_content(
            {
                "model_path": candidate.model_path,
                "model_sha256": candidate.model_sha256,
            },
            artifact="model",
            role="detect_deployment_model",
        )
        if verification.status != "match":
            raise ValueError(
                "Registered detection model is not content-pinned: "
                + json.dumps(verification.to_dict(), sort_keys=True)
            )
        identities.add(
            (
                str(candidate.set_id),
                str(candidate.run_id),
                str(Path(candidate.model_path).expanduser().resolve()),
                str(candidate.model_sha256),
            )
        )
    if len(identities) != 1:
        raise ValueError(
            "The selected recordings do not resolve one common detection model: "
            f"{sorted(identities)!r}."
        )
    resolved_set, resolved_run, path, sha256 = next(iter(identities))
    return DetectionModelSpec(
        set_id=resolved_set,
        run_id=resolved_run,
        path=Path(path),
        sha256=sha256,
    )


def _native_clip_specs(
    target: RecordingTarget,
    *,
    artifact_run: str,
    run_root: Path,
) -> tuple[NativeDetectionClipSpec, ...]:
    """Render layout-specific work units as native clip-artifact specs."""

    if target.layout is RecordingLayout.WHOLE_VIDEO:
        work_unit = target.work_units[0]
        return (
            NativeDetectionClipSpec(
                work_unit_id=work_unit.work_unit_id,
                clip_id="whole_video",
                clip_index=0,
                camera_serial=work_unit.camera_serial,
                video_path=work_unit.video_path,
                artifact_run_id=artifact_run,
                artifact_group_path=f"detection_artifact_runs/{artifact_run}",
                report_path=(
                    run_root / "targets" / target.target_id / "detection_artifact.json"
                ),
                frame_mapping_mode=FRAME_MAPPING_MODE_IDENTITY,
            ),
        )
    return tuple(
        NativeDetectionClipSpec(
            work_unit_id=unit.work_unit_id,
            clip_id=unit.source_partition_id,
            clip_index=unit.source_partition_index,
            camera_serial=unit.camera_serial,
            video_path=unit.video_path,
            artifact_run_id=artifact_run,
            artifact_group_path=clip_camera_artifact_group_path(
                run_name=artifact_run,
                clip_id=unit.source_partition_id,
                camera_serial=unit.camera_serial,
            ),
            report_path=(
                run_root
                / "targets"
                / target.target_id
                / "detection_reports"
                / f"{unit.source_partition_id}.json"
            ),
            frame_mapping_mode=FRAME_MAPPING_MODE_INDEXED,
        )
        for unit in target.work_units
    )


def build_plan(
    *,
    registry_path: Path,
    repo: Path,
    run_root: Path,
    run_label: str,
    detection_set_id: str,
    detection_run_id: str,
    recording_ids: Sequence[str] = (),
    path_contains: str | None = None,
    zarr_use: str = "analysis",
    limit: int | None = None,
    max_concurrent: int = 8,
    include_postprocess: bool = False,
    include_crop: bool = False,
    registered_gate_requirement: str = "off",
    registered_gate_run: str | None = None,
    selection_policy_id: str = "manual_review_only_v1",
    max_detections_per_frame: int | None = None,
    registry_update: str = REGISTRY_UPDATE_JOB,
) -> WholeVideoDetectionCohortPlan:
    """Resolve registry targets/model and build one immutable array plan.

    ``max_detections_per_frame`` overrides the detect config's ``max_det`` for
    every work unit (recorded in each artifact's provenance).  Unset keeps the
    config value and today's plan bytes.  Note that ungated detect quality
    labels every row of a frame holding more rows than the expected subject
    count as over-expected; keep several boxes only with a gate-aware quality.

    ``registry_update="none"`` plans no ``registry_reconcile`` job and records
    the analysis Zarrs for one workstation-side rescan instead.
    """

    resolved_registry = registry_path.expanduser().resolve()
    resolved_repo = repo.expanduser().resolve()
    resolved_run_root = run_root.expanduser().resolve()
    if int(max_concurrent) <= 0:
        raise ValueError("max_concurrent must be positive.")
    registry_mode = normalize_registry_update(registry_update)
    if max_detections_per_frame is not None and (
        type(max_detections_per_frame) is not int or max_detections_per_frame <= 0
    ):
        raise ValueError("max_detections_per_frame must be a positive exact integer.")
    if type(include_postprocess) is not bool:
        raise TypeError("include_postprocess must be an exact bool.")
    if type(include_crop) is not bool:
        raise TypeError("include_crop must be an exact bool.")
    gate_requirement = str(registered_gate_requirement).strip()
    if gate_requirement not in REGISTERED_GATE_REQUIREMENTS:
        raise ValueError(
            "registered_gate_requirement must be off, if_available, or required."
        )
    gate_run = str(registered_gate_run or "").strip() or None
    if gate_requirement == "required" and gate_run is None:
        raise ValueError("Required registered geometry needs an exact gate run.")
    if gate_requirement != "off":
        include_postprocess = True
        include_crop = True
    if include_crop:
        include_postprocess = True
    policy_id = str(selection_policy_id).strip()
    if policy_id not in {"manual_review_only_v1", "corroborated_acquisition_v1"}:
        raise ValueError("Unsupported registered geometry selection policy id.")
    if not resolved_registry.is_file():
        raise FileNotFoundError(f"Registry does not exist: {resolved_registry}")
    if not (resolved_repo / "scripts" / "py").is_file():
        raise FileNotFoundError(f"Palette checkout lacks scripts/py: {resolved_repo}")
    safe_label = safe_component(run_label, default="whole_video_detect", max_length=64)
    workflow_id = safe_component(
        f"whole_video_detect_{safe_label}",
        default="whole_video_detect",
        max_length=96,
    )
    detect_run = safe_component(
        f"detect_{safe_label}_canonical_v3",
        default="detect_whole_video_canonical_v3",
        max_length=120,
    )
    quality_run = (
        safe_component(
            f"detect_quality_{safe_label}",
            default="detect_quality_whole_video",
            max_length=120,
        )
        if include_postprocess
        else None
    )
    refined_run = (
        safe_component(
            f"refined_detect_{safe_label}",
            default="refined_detect_whole_video",
            max_length=120,
        )
        if include_postprocess
        else None
    )
    crop_run = (
        safe_component(
            f"crop_{safe_label}",
            default="crop_whole_video",
            max_length=120,
        )
        if include_crop
        else None
    )

    registry = Registry(resolved_registry)
    try:
        targets = discover_registry_whole_video_targets(
            registry,
            recording_ids=recording_ids,
            path_contains=path_contains,
            zarr_use=zarr_use,
            limit=limit,
        )
        model = resolve_detection_model_for_targets(
            registry,
            targets,
            set_id=detection_set_id,
            run_id=detection_run_id,
        )
    finally:
        registry.close()

    producer_version = _repo_commit(resolved_repo)
    fragment_inputs: list[NativeDetectionFragmentInputs] = []
    for item in targets:
        target = item.target
        detect_group = f"detect_runs/{detect_run}"
        if (target.analysis_zarr / detect_group).exists():
            raise FileExistsError(
                "Whole-video cohort planning refuses existing detection output: "
                f"{target.analysis_zarr / detect_group}"
            )
        authority = load_native_archive_authority(target)
        if any(
            unit.camera_serial != authority.camera_serial
            for unit in target.work_units
        ):
            raise ValueError(
                "Whole-video stream camera differs from acquisition authority."
            )
        if (
            item.clip_collection is not None
            and item.clip_collection.archive != authority
        ):
            raise ValueError(
                "Acquisition authority changed after clip-collection discovery for "
                f"{target.recording_id!r}."
            )
        artifact_run = safe_component(
            f"detect_artifact_{safe_label}",
            default="detect_artifact_whole_video",
            max_length=120,
        )
        clips = _native_clip_specs(
            target,
            artifact_run=artifact_run,
            run_root=resolved_run_root,
        )
        for clip in clips:
            if (target.analysis_zarr / clip.artifact_group_path).exists():
                raise FileExistsError(
                    "Whole-video cohort planning refuses existing detection artifact: "
                    f"{target.analysis_zarr / clip.artifact_group_path}"
                )
        fragment_inputs.append(
            NativeDetectionFragmentInputs(
                workflow_id=workflow_id,
                family=FAMILY,
                target_id=target.target_id,
                recording_identity=authority.recording_identity,
                recording_dir=target.recording_dir,
                analysis_zarr=target.analysis_zarr,
                repo=resolved_repo,
                run_root=resolved_run_root,
                canonical_run_id=detect_run,
                n_frames=authority.n_frames,
                source_width=authority.source_width,
                source_height=authority.source_height,
                source_frame_authority=authority.frame,
                source_pixel_authority=authority.pixel,
                producer_version=producer_version,
                clips=clips,
                model=NativeDetectionModelSpec(
                    set_id=model.set_id,
                    run_id=model.run_id,
                    path=model.path,
                    sha256=model.sha256,
                ),
                detect_array_concurrency=int(max_concurrent),
                recording_frame_index=target.recording_frame_index,
                max_detections_per_frame=max_detections_per_frame,
            )
        )
    cohort = build_native_detection_cohort_fragment(
        tuple(fragment_inputs),
        max_concurrent=int(max_concurrent),
    )
    postprocess_modules = ()
    if include_postprocess:
        assert quality_run is not None and refined_run is not None
        outputs_by_target = {output.target_id: output for output in cohort.outputs}
        postprocess_modules = tuple(
            build_recording_detection_postprocess_fragment(
                RecordingDetectionPostprocessInputs(
                    workflow_id=workflow_id,
                    family=FAMILY,
                    target=item.target,
                    repo=resolved_repo,
                    run_root=resolved_run_root,
                    source_detect_run=detect_run,
                    canonicalize_legacy_source=False,
                    require_active_canonical_source=True,
                    source_publication_receipt=(
                        outputs_by_target[
                            item.target.target_id
                        ].publication_receipt_path
                    ),
                    quality_run=quality_run,
                    refined_run=refined_run,
                    registered_gate_requirement=gate_requirement,
                    registered_gate_run=gate_run,
                    selection_policy_id=policy_id,
                    upstream_job_keys=(
                        outputs_by_target[item.target.target_id].terminal_job_key,
                    ),
                    required_artifacts=(
                        outputs_by_target[item.target.target_id].artifact_key,
                    ),
                )
            )
            for item in targets
        )
    crop_modules = ()
    if include_crop:
        assert crop_run is not None and refined_run is not None
        postprocess_by_target = {
            module.outputs.target_id: module.outputs
            for module in postprocess_modules
        }
        crop_modules = tuple(
            build_crop_snapshot_fragment(
                CropSnapshotFragmentInputs(
                    workflow_id=workflow_id,
                    family=FAMILY,
                    target_id=item.target.target_id,
                    analysis_zarr=item.target.analysis_zarr,
                    repo=resolved_repo,
                    run_root=resolved_run_root,
                    run_id=crop_run,
                    purpose="zebrafish_keypoints_and_subject_masks",
                    roi_width=DEFAULT_ZEBRAFISH_CROP_SIZE_PX,
                    roi_height=DEFAULT_ZEBRAFISH_CROP_SIZE_PX,
                    camera_id=item.target.work_units[0].camera_serial,
                    source_refined_run=refined_run,
                    registered_gate_requirement=gate_requirement,
                    registered_gate_run=gate_run,
                    upstream_job_keys=(
                        postprocess_by_target[item.target.target_id].terminal_job_key,
                    ),
                    required_artifacts=(
                        postprocess_by_target[item.target.target_id].artifact_key,
                    ),
                )
            )
            for item in targets
        )
    if crop_modules:
        registry_upstream = tuple(
            module.outputs.terminal_job_key for module in crop_modules
        )
    elif postprocess_modules:
        registry_upstream = tuple(
            module.outputs.terminal_job_key for module in postprocess_modules
        )
    else:
        registry_upstream = tuple(
            output.terminal_job_key for output in cohort.outputs
        )
    registry_result = resolved_run_root / "registry_refresh.json"
    registry_backup = (
        resolved_run_root
        / "registry_backups"
        / f"palette_registry_before_{workflow_id}.sqlite"
    )
    registry_key = f"registry_reconcile:{workflow_id}"
    registry_job = build_job(
        workflow_id=workflow_id,
        family=FAMILY,
        repo=resolved_repo,
        run_root=resolved_run_root,
        job_key=registry_key,
        stage="registry_reconcile",
        command=(
            "scripts/py",
            "-m",
            "fisheye.utils.registry_rescan",
            "--registry",
            str(resolved_registry),
            "--result-json",
            str(registry_result),
            "--fail-on-error",
            "--reconcile-step-status",
            "--safe-shadow-publish",
            "--backup-path",
            str(registry_backup),
            *(str(item.target.analysis_zarr) for item in targets),
        ),
        resources=LsfResources(
            queue="short",
            ncores=1,
            mem_gb=8,
            walltime="1:00",
            span_hosts=1,
        ),
        upstream=registry_upstream,
        expected_outputs=(registry_result, registry_backup),
    )
    registry_fragment = LsfWorkflowFragment(
        fragment_id=f"registry_reconcile:{workflow_id}",
        jobs=(registry_job,),
        requires=tuple(
            (
                module.outputs.artifact_key
                for module in (
                    crop_modules or postprocess_modules
                )
            )
        )
        if (crop_modules or postprocess_modules)
        else tuple(output.artifact_key for output in cohort.outputs),
        provides=(f"registry_reconciled:{workflow_id}",),
        metadata={
            "module": "serial_registry_reconciliation",
            "target_count": len(targets),
            "safe_shadow_publish": True,
        },
    )
    workflow = compose_lsf_workflow(
        workflow_id=workflow_id,
        family=FAMILY,
        fragments=(
            cohort.fragment,
            *(module.fragment for module in postprocess_modules),
            *(module.fragment for module in crop_modules),
            *((registry_fragment,) if registry_mode == REGISTRY_UPDATE_JOB else ()),
        ),
        metadata={
            "workflow_scope": "registry_discovered_whole_video_raw_detection",
            "target_count": len(targets),
            "model": {
                "set_id": model.set_id,
                "run_id": model.run_id,
                "path": str(model.path),
                "sha256": model.sha256,
            },
            "outputs": [output.to_json() for output in cohort.outputs],
            "postprocess_outputs": [
                module.outputs.to_json() for module in postprocess_modules
            ],
            "crop_outputs": [module.outputs.to_json() for module in crop_modules],
            "registered_dish_geometry": {
                "gate_requirement": gate_requirement,
                "gate_run": gate_run,
                "selection_policy_id": policy_id,
            },
        },
    )
    return WholeVideoDetectionCohortPlan(
        run_label=safe_label,
        workflow_id=workflow_id,
        repo=resolved_repo,
        registry_path=resolved_registry,
        run_root=resolved_run_root,
        targets=targets,
        model=model,
        detect_run=detect_run,
        quality_run=quality_run,
        refined_run=refined_run,
        crop_run=crop_run,
        registered_gate_requirement=gate_requirement,
        registered_gate_run=gate_run,
        selection_policy_id=policy_id,
        postprocess_outputs=tuple(
            module.outputs for module in postprocess_modules
        ),
        crop_outputs=tuple(module.outputs for module in crop_modules),
        max_concurrent=min(
            int(max_concurrent),
            sum(len(item.target.work_units) for item in targets),
        ),
        lsf_workflow=workflow,
        max_detections_per_frame=max_detections_per_frame,
        deferred_registry_update=(
            None
            if registry_mode == REGISTRY_UPDATE_JOB
            else deferred_registry_update_record(
                registry_path=resolved_registry,
                analysis_zarrs=[item.target.analysis_zarr for item in targets],
                omitted_job_keys=(registry_key,),
            )
        ),
    )


def materialize_plan_bundle(plan: WholeVideoDetectionCohortPlan) -> dict[str, object]:
    """Persist immutable dry-run evidence consumed by the LSF task-group runner."""

    payload = plan.to_json()
    plan_path = plan.run_root / "plan.json"
    lsf_path = plan.run_root / "lsf_plan.json"
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(
                f"Run root contains a different immutable plan: {plan_path}"
            )
        if (
            not lsf_path.is_file()
            or json.loads(lsf_path.read_text(encoding="utf-8"))
            != plan.lsf_workflow.to_json()
        ):
            raise FileExistsError(
                f"Run root has mismatched LSF plan evidence: {lsf_path}"
            )
        return existing
    for name in ("logs", "status", "targets", "native_detection", "registry_backups"):
        (plan.run_root / name).mkdir(parents=True, exist_ok=True)
    write_json_snapshot(plan_path, payload)
    write_json_snapshot(lsf_path, plan.lsf_workflow.to_json())
    return payload


def apply_plan(
    plan: WholeVideoDetectionCohortPlan,
    *,
    submit_host: str,
) -> dict[str, Any]:
    """Materialize then submit through the Citrus login poller."""

    submission_path = plan.run_root / "lsf_submission.json"
    if submission_path.exists():
        raise FileExistsError(f"Submission evidence already exists: {submission_path}")
    materialize_plan_bundle(plan)
    return submit_lsf_workflow(
        plan.lsf_workflow,
        cwd=plan.repo,
        plan_path=plan.run_root / "lsf_plan.json",
        submission_path=submission_path,
        runner=build_ssh_bsub_runner(submit_host),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--registry", type=Path, default=None)
    parser.add_argument("--recording-id", action="append", default=[])
    parser.add_argument("--path-contains")
    parser.add_argument("--zarr-use", default="analysis")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--detection-set-id", required=True)
    parser.add_argument("--detection-run-id", required=True)
    parser.add_argument("--max-concurrent", type=int, default=8)
    parser.add_argument(
        "--max-detections-per-frame",
        type=int,
        default=None,
        help=(
            "Override the detect config's max_det for every work unit "
            "(default: config value, today's plan bytes)."
        ),
    )
    add_registry_update_argument(parser)
    parser.add_argument("--include-postprocess", action="store_true")
    parser.add_argument("--include-crop", action="store_true")
    parser.add_argument(
        "--registered-gate-requirement",
        choices=tuple(sorted(REGISTERED_GATE_REQUIREMENTS)),
        default="off",
    )
    parser.add_argument("--registered-gate-run")
    parser.add_argument(
        "--selection-policy-id",
        choices=("manual_review_only_v1", "corroborated_acquisition_v1"),
        default="manual_review_only_v1",
    )
    parser.add_argument(
        "--submit-host",
        default=os.environ.get("PALETTE_LSF_SUBMIT_HOST", "login1-citrus-poller"),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    registry_path = (
        args.registry
        if args.registry is not None
        else RegistryPaths.from_env(Path.cwd()).path
    )
    plan = build_plan(
        registry_path=registry_path,
        repo=args.repo,
        run_root=args.run_root,
        run_label=args.run_label,
        detection_set_id=args.detection_set_id,
        detection_run_id=args.detection_run_id,
        recording_ids=args.recording_id,
        path_contains=args.path_contains,
        zarr_use=args.zarr_use,
        limit=args.limit,
        max_concurrent=args.max_concurrent,
        include_postprocess=args.include_postprocess,
        include_crop=args.include_crop,
        registered_gate_requirement=args.registered_gate_requirement,
        registered_gate_run=args.registered_gate_run,
        selection_policy_id=args.selection_policy_id,
        max_detections_per_frame=args.max_detections_per_frame,
        registry_update=args.registry_update,
    )
    result = (
        apply_plan(plan, submit_host=args.submit_host)
        if args.apply
        else materialize_plan_bundle(plan)
    )
    summary = {
        "status": "submitted" if args.apply else "dry_run",
        "plan_path": str(plan.run_root / "plan.json"),
        "lsf_plan_path": str(plan.run_root / "lsf_plan.json"),
        "target_count": len(plan.targets),
        "job_count": len(plan.lsf_workflow.jobs),
        "array_task_count": len(
            plan.lsf_workflow.jobs[0].execution_group.tasks  # type: ignore[union-attr]
        ),
        "max_concurrent": plan.max_concurrent,
        "detect_run": plan.detect_run,
        "quality_run": plan.quality_run,
        "refined_run": plan.refined_run,
        "crop_run": plan.crop_run,
        "registered_dish_geometry": {
            "gate_requirement": plan.registered_gate_requirement,
            "gate_run": plan.registered_gate_run,
            "selection_policy_id": plan.selection_policy_id,
        },
        "model": {
            "set_id": plan.model.set_id,
            "run_id": plan.model.run_id,
            "sha256": plan.model.sha256,
        },
        "result": result if args.apply else None,
    }
    print(json.dumps(summary, indent=2 if args.json else None, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "AUTHORITATIVE_FULL_FRAME_ROLE",
    "CLIP_COLLECTION_SOURCE_PROFILE",
    "PLAN_SCHEMA",
    "RegistryWholeVideoTarget",
    "WholeVideoDetectionCohortPlan",
    "apply_plan",
    "build_plan",
    "discover_registry_whole_video_targets",
    "main",
    "materialize_plan_bundle",
    "resolve_detection_model_for_targets",
]
