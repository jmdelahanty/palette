"""Frozen operator decisions for registered-dish geometry publication.

The browser builds and persists one content-addressed request.  Canonical Zarr
writes are performed later by a commit-pinned LSF job after revalidating every
binding in this record.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from fisheye.analysis_workflows.materializers.arena_geometry_candidates import (
    ACQUISITION_CANDIDATE_KIND,
    ArenaGeometryCandidatePlan,
    CANDIDATE_RUNS_PARENT,
    PALETTE_CANDIDATE_KIND,
    complete_acquisition_candidate_runs,
    plan_reviewed_palette_geometry_candidate,
    validate_arena_geometry_candidate_record,
)
from fisheye.analysis_workflows.materializers.arena_geometry_comparison import (
    MANUAL_REVIEW_POLICY_ID,
    SEMANTIC_COMPATIBILITY_STATES,
)
from fisheye.analysis_workflows.materializers.arena_geometry_fit_review import (
    FIT_REVIEW_RECORD_SCHEMA_ID,
    FIT_REVIEW_RUN_SCHEMA_ID,
    FIT_REVIEW_RUNS_PARENT,
)
from fisheye.analysis_workflows.materializers.registered_detection_gate_margin import (
    CAMERA_SCALE_SOURCE,
    MARGIN_BASE_CIRCLE,
    normalize_margin_mm,
)
from fisheye.shared.coordinate_frame_record import array_values_sha256
from fisheye.shared.crop_defaults import DEFAULT_ZEBRAFISH_CROP_SIZE_PX
from fisheye.shared.detection_tables import (
    resolve_detection_instance_table,
    resolve_detection_source_pixel_authority,
)
from fisheye.shared.json_safety import strict_json_dumps, write_json_atomic
from fisheye.shared.recording_geometry import (
    REGISTERED_DISH_ABSENT,
    RecordingGeometryError,
    load_recording_arena_identity,
)
from fisheye.shared.zarr.arena_geometry_selection import (
    ACQUISITION_CANDIDATE_ABSENCE_STATUS,
)
from fisheye.shared.zarr.canonical_detection_manifest import (
    CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
    canonical_detection_dimensions_from_manifest,
    require_active_coordinate_canonical_detection,
)
from fisheye.shared.zarr.detection_schema import CANONICAL_DETECTION_SCHEMA_V1
from fisheye.shared.zarr_io import open_zarr_root

from .geometry_review import GeometryReviewRegistryError, load_geometry_review_queue

APPROVAL_REQUEST_SCHEMA_ID = "palette.geometry_review_approval_request"
APPROVAL_REQUEST_SCHEMA_VERSION = 1
# Version 2 is written only when the request carries a millimetre gate margin;
# requests without one keep version-1 bytes and identities.
APPROVAL_REQUEST_MARGIN_SCHEMA_VERSION = 2
APPROVAL_CHOICES = frozenset({"palette", "acquisition"})
# Version 3 is written only when a request uses a new variant; it names both
# variant axes explicitly in ``identity.variant``. The compared single-video
# variant keeps writing version 1 or 2, so it is refused under version 3.
APPROVAL_REQUEST_VARIANT_SCHEMA_VERSION = 3
ACQUISITION_BASIS_COMPARED = "compared"
ACQUISITION_BASIS_PALETTE_FIT_ONLY = "palette_fit_only"
ACQUISITION_BASES = frozenset(
    {ACQUISITION_BASIS_COMPARED, ACQUISITION_BASIS_PALETTE_FIT_ONLY}
)
SOURCE_LAYOUT_SINGLE_VIDEO = "single_video"
SOURCE_LAYOUT_CLIPPED_VIDEO_COLLECTION = "clipped_video_collection"
SOURCE_LAYOUTS = frozenset(
    {SOURCE_LAYOUT_SINGLE_VIDEO, SOURCE_LAYOUT_CLIPPED_VIDEO_COLLECTION}
)
# Builder input for approving the Palette fit alone; the frozen decision still
# selects the ``palette`` candidate and the variant block records the basis.
FIT_ONLY_CHOICE = "palette_fit_only"
ACQUISITION_ABSENCE_PROOF_SCHEMA_ID = (
    "palette.geometry_review_acquisition_candidate_absence"
)
ACQUISITION_ABSENCE_PROOF_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class GeometryReviewApprovalError(ValueError):
    """An approval request is incomplete, stale, ambiguous, or unsafe."""


@dataclass(frozen=True)
class GeometryReviewApprovalRequest:
    request_id: str
    request_sha256: str
    payload: Mapping[str, Any]

    @property
    def analysis_zarr(self) -> Path:
        return Path(str(self.payload["identity"]["dataset"]["analysis_zarr"]))

    @property
    def gate_run(self) -> str:
        return str(self.payload["pipeline"]["gate_run"])


def _canonical(value: Any) -> Any:
    return json.loads(strict_json_dumps(value))


def _sha256(value: Any) -> str:
    return hashlib.sha256(strict_json_dumps(value).encode("utf-8")).hexdigest()


def _required_text(value: object, *, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise GeometryReviewApprovalError(f"{label} cannot be empty.")
    return text


def _safe_name(value: object, *, label: str) -> str:
    text = _required_text(value, label=label)
    if Path(text).name != text or text in {".", ".."}:
        raise GeometryReviewApprovalError(f"{label} must be one safe group name.")
    return text


def _required_sha256(value: object, *, label: str) -> str:
    digest = _required_text(value, label=label).lower().removeprefix("sha256:")
    if _SHA256_RE.fullmatch(digest) is None:
        raise GeometryReviewApprovalError(f"{label} must be one SHA-256 digest.")
    return digest


def _required_git_commit(value: object, *, label: str) -> str:
    commit = _required_text(value, label=label).lower()
    if _GIT_COMMIT_RE.fullmatch(commit) is None:
        raise GeometryReviewApprovalError(f"{label} must be one full Git commit.")
    return commit


def _required_utc_timestamp(value: object, *, label: str) -> str:
    text = _required_text(value, label=label)
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise GeometryReviewApprovalError(
            f"{label} must be one ISO-8601 UTC timestamp."
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise GeometryReviewApprovalError(f"{label} must be expressed in UTC.")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _group(root: Any, path: str, *, label: str) -> Any:
    try:
        return root[path]
    except KeyError as exc:
        raise GeometryReviewApprovalError(f"{label} is missing: {path}") from exc


def _candidate_binding(root: Any, run_name: str) -> dict[str, Any]:
    run = _safe_name(run_name, label="candidate_run")
    group = _group(
        root,
        f"analysis/{CANDIDATE_RUNS_PARENT}/{run}",
        label="Arena-geometry candidate",
    )
    attrs = dict(group.attrs)
    if (
        attrs.get("palette_run_completion_status") != "complete"
        or attrs.get("stage_selector_eligible") is not True
        or attrs.get("candidate_id") != run
    ):
        raise GeometryReviewApprovalError(
            f"Candidate {run!r} is not complete immutable candidate evidence."
        )
    record = attrs.get("candidate_record")
    if not isinstance(record, Mapping):
        raise GeometryReviewApprovalError(f"Candidate {run!r} lacks candidate_record.")
    validate_arena_geometry_candidate_record(record)
    digest = _sha256(record)
    if (
        _required_sha256(
            attrs.get("candidate_record_sha256"),
            label=f"candidate {run} digest",
        )
        != digest
    ):
        raise GeometryReviewApprovalError(f"Candidate {run!r} digest is invalid.")
    return {
        "run_name": run,
        "candidate_kind": record["candidate_kind"],
        "candidate_record_sha256": digest,
        "arena_binding": _canonical(record["arena_binding"]),
        "coordinate_binding": _canonical(record["coordinate_binding"]),
    }


def _fit_review_binding(root: Any, run_name: str) -> dict[str, Any]:
    run = _safe_name(run_name, label="fit_review_run")
    group = _group(
        root,
        f"analysis/{FIT_REVIEW_RUNS_PARENT}/{run}",
        label="Fit-review evidence",
    )
    attrs = dict(group.attrs)
    if (
        attrs.get("schema_id") != FIT_REVIEW_RUN_SCHEMA_ID
        or attrs.get("schema_version") != 1
        or attrs.get("palette_run_completion_status") != "complete"
        or attrs.get("stage_selector_eligible") is not False
        or attrs.get("review_status") != "awaiting_explicit_human_review"
    ):
        raise GeometryReviewApprovalError(
            f"Fit-review run {run!r} is not complete pending immutable evidence."
        )
    record = attrs.get("review_record")
    if not isinstance(record, Mapping) or (
        record.get("schema_id") != FIT_REVIEW_RECORD_SCHEMA_ID
        or record.get("schema_version") != 1
    ):
        raise GeometryReviewApprovalError(f"Fit-review run {run!r} is invalid.")
    digest = _sha256(record)
    if (
        _required_sha256(
            attrs.get("review_record_sha256"),
            label=f"fit-review {run} digest",
        )
        != digest
    ):
        raise GeometryReviewApprovalError(f"Fit-review run {run!r} digest is invalid.")
    source = record.get("source")
    if not isinstance(source, Mapping):
        raise GeometryReviewApprovalError(
            f"Fit-review run {run!r} lacks source binding."
        )
    return {
        "run_name": run,
        "review_record_sha256": digest,
        "camera_serial": _required_text(
            source.get("camera_serial"), label="fit-review camera_serial"
        ),
        "frame_count": int(source.get("frame_count")),
        "video_path": str(
            Path(
                _required_text(source.get("video_path"), label="fit-review video_path")
            )
            .expanduser()
            .resolve()
        ),
    }


def _positive_int(value: object, *, label: str) -> int:
    if type(value) is not int or int(value) <= 0:
        raise GeometryReviewApprovalError(f"{label} must be one positive integer.")
    return int(value)


def _detection_frame_count_binding(
    group: Any,
    table: Any,
    *,
    group_path: str,
    attrs: Mapping[str, Any],
    manifest_frame_count: int,
    row_count: int,
    instance_key_sha256: str,
) -> tuple[int, dict[str, Any]]:
    """Cross-check exact canonical-v3 detection frame cardinality."""

    declarations: dict[str, int] = {
        "canonical_run_manifest": _positive_int(
            manifest_frame_count,
            label="Canonical detection manifest frame count",
        )
    }
    for name in ("frame_count", "recording_frame_count"):
        if attrs.get(name) is not None:
            declarations[f"attribute:{name}"] = _positive_int(
                attrs.get(name), label=f"Detection {name}"
            )

    temporal = attrs.get("source_row_temporal_authority")
    temporal_digest: str | None = None
    if temporal is not None:
        if not isinstance(temporal, Mapping):
            raise GeometryReviewApprovalError(
                "Detection source_row_temporal_authority must be an object."
            )
        if (
            temporal.get("schema_id") != "palette.source_row_temporal_authority"
            or temporal.get("schema_version") != 1
            or temporal.get("source_rowset_ref") != f"/{group_path}"
            or temporal.get("source_identity_domain") != "observation_instance"
            or temporal.get("source_identity_mode") != "instance_key"
            or temporal.get("source_leading_dimension") != row_count
        ):
            raise GeometryReviewApprovalError(
                "Detection source_row_temporal_authority has incompatible identity."
            )
        temporal_digest = _required_sha256(
            attrs.get("source_row_temporal_authority_sha256"),
            label="Detection source-row temporal-authority digest",
        )
        if temporal_digest != _sha256(temporal):
            raise GeometryReviewApprovalError(
                "Detection source-row temporal-authority digest is stale."
            )
        observation_key = temporal.get("observation_instance_key")
        if (
            not isinstance(observation_key, Mapping)
            or observation_key.get("ref")
            != f"/{group_path}/instances/instance_key"
            or observation_key.get("shape") != [row_count]
            or observation_key.get("content_sha256") != instance_key_sha256
        ):
            raise GeometryReviewApprovalError(
                "Detection temporal authority does not bind the exact instance keys."
            )
        source_frames = temporal.get("source_acquisition_frame_index")
        if (
            not isinstance(source_frames, Mapping)
            or source_frames.get("ref")
            != f"/{group_path}/instances/source_acquisition_frame_index"
            or source_frames.get("shape") != [row_count]
            or "source_acquisition_frame_index" not in table
        ):
            raise GeometryReviewApprovalError(
                "Detection temporal authority lacks its exact source-frame array."
            )
        source_frame_values = np.asarray(table["source_acquisition_frame_index"][:])
        if (
            tuple(source_frame_values.shape) != (row_count,)
            or source_frames.get("content_sha256")
            != array_values_sha256(source_frame_values)
        ):
            raise GeometryReviewApprovalError(
                "Detection source-frame array differs from its temporal authority."
            )
        declarations["source_row_temporal_authority"] = _positive_int(
            temporal.get("source_total_frames"),
            label="Detection source_total_frames",
        )

    storage = attrs.get("immutable_yolo_storage_validation")
    if storage is not None:
        if (
            not isinstance(storage, Mapping)
            or storage.get("schema_id")
            != "palette.immutable_yolo_storage_completion.v1"
            or storage.get("status") != "ok"
            or storage.get("stage") != "detect"
            or storage.get("row_count") != row_count
            or storage.get("errors") not in (None, [])
        ):
            raise GeometryReviewApprovalError(
                "Detection immutable-YOLO storage validation is incompatible."
            )
        declarations["immutable_yolo_storage_validation"] = _positive_int(
            storage.get("frame_count"),
            label="Detection storage-validation frame_count",
        )

    if attrs.get("validated_backend_result_count") is not None:
        declarations["validated_backend_result_count"] = _positive_int(
            attrs.get("validated_backend_result_count"),
            label="Detection validated_backend_result_count",
        )

    for name in ("frame_counts", "n_detections"):
        node = table.get(name)
        if node is None and table is not group:
            node = group.get(name)
        if node is not None:
            shape = tuple(int(value) for value in node.shape)
            if len(shape) != 1 or shape[0] <= 0:
                raise GeometryReviewApprovalError(
                    f"Detection {name} has invalid frame-domain cardinality."
                )
            declarations[f"array:{name}"] = int(shape[0])

    frame_row_offsets = table.get("frame_row_offsets")
    if frame_row_offsets is not None:
        shape = tuple(int(value) for value in frame_row_offsets.shape)
        if len(shape) != 1 or shape[0] <= 1:
            raise GeometryReviewApprovalError(
                "Detection frame_row_offsets has invalid frame-domain cardinality."
            )
        declarations["array:frame_row_offsets"] = int(shape[0]) - 1

    if not declarations:
        raise GeometryReviewApprovalError(
            "Detection source lacks an exact frame-count authority."
        )
    values = set(declarations.values())
    if len(values) != 1:
        raise GeometryReviewApprovalError(
            "Detection frame-count authorities disagree: "
            + ", ".join(f"{name}={value}" for name, value in declarations.items())
        )
    frame_count = next(iter(values))
    return frame_count, {
        "schema_id": "palette.geometry_review_detection_frame_count_binding",
        "schema_version": 1,
        "frame_count": frame_count,
        "declarations": declarations,
        "source_row_temporal_authority_sha256": temporal_digest,
    }


def detection_source_binding(root: Any, group_path: str) -> dict[str, Any]:
    """Freeze metadata identity for one exact complete canonical detection run."""

    path = _required_text(group_path, label="source_detection_group_path").strip("/")
    parts = path.split("/")
    if len(parts) != 2 or parts[0] != "detect_runs":
        raise GeometryReviewApprovalError(
            "Approval postprocessing currently requires one exact detect_runs/<run>."
        )
    run_name = _safe_name(parts[1], label="source detection run")
    try:
        manifest = require_active_coordinate_canonical_detection(
            root,
            group_path=path,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} is not the active canonical-v3 authority: {exc}"
        ) from exc
    group = _group(root, path, label="Detection source")
    attrs = dict(group.attrs)
    if attrs.get("palette_run_completion_status") != "complete":
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} is not a complete immutable run."
        )
    if manifest.get("schema_version") != (
        CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
    ):
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} is not a coordinate-aware canonical-v3 run."
        )
    payload = manifest.get("payload")
    if not isinstance(payload, Mapping) or payload.get("run_id") != run_name:
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} run_manifest does not bind its exact run name."
        )
    try:
        dimensions = canonical_detection_dimensions_from_manifest(manifest)
    except (TypeError, ValueError) as exc:
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} has an invalid canonical run_manifest: {exc}"
        ) from exc
    table = resolve_detection_instance_table(group)
    canonical_arrays: dict[str, Any] = {}
    for canonical_path in CANONICAL_DETECTION_SCHEMA_V1.binding_paths:
        name = canonical_path.removeprefix("instances/")
        if name not in table:
            raise GeometryReviewApprovalError(
                f"Detection source {path!r} lacks canonical array {canonical_path!r}."
            )
        canonical_arrays[canonical_path] = table[name]
    try:
        CANONICAL_DETECTION_SCHEMA_V1.require(
            canonical_arrays,
            dimensions=dimensions,
        )
    except (TypeError, ValueError) as exc:
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} violates the canonical detection schema: {exc}"
        ) from exc
    row_count = int(table["instance_key"].shape[0])
    if row_count != int(dimensions.n_instances):
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} row count disagrees with its run_manifest."
        )
    if (
        tuple(table["bbox_norm_coords"].shape) != (row_count, 4)
        or tuple(table["frame_indices"].shape) != (row_count,)
        or np.dtype(table["instance_key"].dtype) != np.dtype(np.uint64)
    ):
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} has incompatible row cardinality."
        )
    instance_keys = np.asarray(table["instance_key"][:], dtype=np.uint64).reshape(-1)
    if int(np.unique(instance_keys).shape[0]) != row_count:
        raise GeometryReviewApprovalError(
            f"Detection source {path!r} contains duplicate instance_key values."
        )
    frame_indices = np.asarray(table["frame_indices"][:])
    bbox_norm_coords = np.asarray(table["bbox_norm_coords"][:])
    instance_key_sha256 = array_values_sha256(instance_keys)
    frame_count, frame_count_authority = _detection_frame_count_binding(
        group,
        table,
        group_path=path,
        attrs=attrs,
        manifest_frame_count=int(dimensions.n_frames),
        row_count=row_count,
        instance_key_sha256=instance_key_sha256,
    )
    snapshot = {
        "group_path": path,
        "run_name": run_name,
        "schema_id": manifest.get("schema_id"),
        "canonical_run_manifest_schema_version": manifest.get("schema_version"),
        "row_count": row_count,
        "frame_count": frame_count,
        "frame_count_authority": frame_count_authority,
        "source_video_width": int(dimensions.source_width),
        "source_video_height": int(dimensions.source_height),
        "instance_key_sha256": instance_key_sha256,
        "frame_indices_sha256": array_values_sha256(frame_indices),
        "bbox_norm_coords_sha256": array_values_sha256(bbox_norm_coords),
        "canonical_run_manifest_payload_digest": manifest.get("payload_digest"),
        "decoded_array_sha256": attrs.get("decoded_array_sha256"),
        "instance_key_contract": attrs.get("instance_key_contract"),
        "instance_key_frame_domain": attrs.get("instance_key_frame_domain"),
        "source_pixel_authority": resolve_detection_source_pixel_authority(attrs),
    }
    snapshot["binding_sha256"] = _sha256(snapshot)
    return _canonical(snapshot)


def _expected_subject_count(root: Any) -> int:
    attrs = dict(root.attrs)
    setup = attrs.get("experiment_setup")
    raw = setup.get("expected_subject_count") if isinstance(setup, Mapping) else None
    if raw is None:
        raw = attrs.get("subject_count")
    try:
        count = int(raw)
    except (TypeError, ValueError) as exc:
        raise GeometryReviewApprovalError(
            "Canonical Zarr lacks expected subject count."
        ) from exc
    if count <= 0:
        raise GeometryReviewApprovalError("Expected subject count must be positive.")
    return count


def build_geometry_review_approval_request(
    *,
    registry_path: str | Path,
    dataset_id: str,
    recording_id: str,
    analysis_zarr: str | Path,
    fit_review_run: str,
    acquisition_candidate_run: str | None,
    source_detection_group_path: str,
    selected_candidate_kind: str,
    semantic_compatibility: str | None,
    reviewer: str,
    reviewed_at_utc: str,
    decision_reason: str,
    palette_commit: str,
    crop_roi_width: int = DEFAULT_ZEBRAFISH_CROP_SIZE_PX,
    crop_roi_height: int = DEFAULT_ZEBRAFISH_CROP_SIZE_PX,
    registered_gate_margin_mm: float | None = None,
) -> GeometryReviewApprovalRequest:
    """Build one exact request without writing the registry or analysis Zarr.

    ``selected_candidate_kind="palette_fit_only"`` approves the Palette fit
    alone for a recording with no rig-registered dish (request version 3);
    it takes no acquisition candidate and no semantic compatibility state.
    """

    choice = _required_text(
        selected_candidate_kind, label="selected_candidate_kind"
    ).lower()
    if choice == FIT_ONLY_CHOICE:
        return _build_palette_fit_only_request(
            registry_path=registry_path,
            dataset_id=dataset_id,
            recording_id=recording_id,
            analysis_zarr=analysis_zarr,
            fit_review_run=fit_review_run,
            acquisition_candidate_run=acquisition_candidate_run,
            source_detection_group_path=source_detection_group_path,
            semantic_compatibility=semantic_compatibility,
            reviewer=reviewer,
            reviewed_at_utc=reviewed_at_utc,
            decision_reason=decision_reason,
            palette_commit=palette_commit,
            crop_roi_width=crop_roi_width,
            crop_roi_height=crop_roi_height,
            registered_gate_margin_mm=registered_gate_margin_mm,
        )
    if choice not in APPROVAL_CHOICES:
        raise GeometryReviewApprovalError(
            "selected_candidate_kind must be palette, acquisition, or "
            "palette_fit_only."
        )
    semantic = _required_text(semantic_compatibility, label="semantic_compatibility")
    if semantic not in SEMANTIC_COMPATIBILITY_STATES:
        raise GeometryReviewApprovalError(
            f"Unsupported semantic compatibility: {semantic!r}."
        )
    commit = _required_git_commit(palette_commit, label="palette_commit")
    zarr_path = Path(analysis_zarr).expanduser().resolve()
    root = open_zarr_root(zarr_path, mode="r", use_consolidated=True)
    attrs = dict(root.attrs)
    canonical_recording_id = _required_text(
        attrs.get("recording_id"), label="canonical recording_id"
    )
    expected_recording_id = _required_text(recording_id, label="recording_id")
    if canonical_recording_id != expected_recording_id:
        raise GeometryReviewApprovalError(
            "Request recording_id does not match the canonical Zarr."
        )
    fit = _fit_review_binding(root, fit_review_run)
    acquisition = _candidate_binding(root, acquisition_candidate_run)
    if acquisition["candidate_kind"] != ACQUISITION_CANDIDATE_KIND:
        raise GeometryReviewApprovalError(
            "The acquisition choice does not bind an acquisition candidate."
        )
    if acquisition["arena_binding"].get("camera_serial") != fit["camera_serial"]:
        raise GeometryReviewApprovalError(
            "Acquisition candidate and fit-review camera bindings disagree."
        )
    detection = detection_source_binding(root, source_detection_group_path)
    coordinate = acquisition["coordinate_binding"]
    if (
        int(detection.get("frame_count") or -1) != int(fit["frame_count"])
        or int(detection.get("source_video_width") or -1)
        != int(coordinate.get("native_width_px") or -2)
        or int(detection.get("source_video_height") or -1)
        != int(coordinate.get("native_height_px") or -2)
    ):
        raise GeometryReviewApprovalError(
            "Detection source dimensions or frame count disagree with the frozen "
            "recording geometry evidence."
        )
    reviewer_text = _required_text(reviewer, label="reviewer")
    reviewed_at = _required_utc_timestamp(reviewed_at_utc, label="reviewed_at_utc")
    reason = _required_text(decision_reason, label="decision_reason")
    palette_plan = plan_reviewed_palette_geometry_candidate(
        source_zarr=zarr_path,
        fit_review_run=fit["run_name"],
        reviewer=reviewer_text,
        reviewed_at_utc=reviewed_at,
    )
    planned_palette = {
        "run_name": palette_plan.candidate_id,
        "candidate_kind": PALETTE_CANDIDATE_KIND,
        "candidate_record_sha256": palette_plan.candidate_record_sha256,
    }
    registry = Path(registry_path).expanduser().resolve()
    identity = {
        "dataset": {
            "registry_path": str(registry),
            "dataset_id": _required_text(dataset_id, label="dataset_id"),
            "recording_id": expected_recording_id,
            "analysis_zarr": str(zarr_path),
            "recording_dir": str(
                Path(
                    _required_text(attrs.get("recording_path"), label="recording_path")
                )
                .expanduser()
                .resolve()
            ),
            "camera_serial": fit["camera_serial"],
            "arena_id": _required_text(attrs.get("arena_id"), label="arena_id"),
        },
        "evidence": {
            "fit_review": fit,
            "acquisition_candidate": acquisition,
            "planned_palette_candidate": planned_palette,
        },
        "detection_source": detection,
        "decision": {
            "selected_candidate_kind": choice,
            "semantic_compatibility": semantic,
            "reviewer": reviewer_text,
            "reviewed_at_utc": reviewed_at,
            "decision_reason": reason,
            "decision_source": "manual_review",
            "comparison_policy_id": MANUAL_REVIEW_POLICY_ID,
        },
        "recording_processing": {
            "video_path": fit["video_path"],
            "frame_count": fit["frame_count"],
            "expected_subject_count": _expected_subject_count(root),
            "crop_roi_width": int(crop_roi_width),
            "crop_roi_height": int(crop_roi_height),
            "crop_purpose": "zebrafish_keypoints_and_subject_masks",
        },
        "execution": {
            "palette_commit": commit,
            "required_ci_state": "success_before_submission",
        },
    }
    if int(crop_roi_width) <= 0 or int(crop_roi_height) <= 0:
        raise GeometryReviewApprovalError("Crop ROI dimensions must be positive.")
    margin_mm: float | None = None
    if registered_gate_margin_mm is not None:
        try:
            margin_mm = normalize_margin_mm(registered_gate_margin_mm)
        except ValueError as exc:
            raise GeometryReviewApprovalError(str(exc)) from exc
        if choice != "acquisition":
            raise GeometryReviewApprovalError(
                "A millimetre gate margin needs the acquisition candidate: only it "
                "carries the physical inner rim and the rig camera scale."
            )
        identity["registered_gate"] = _registered_gate_identity(margin_mm)
    identity_digest = _sha256(identity)
    request_id = f"geometry_review_approval_{identity_digest[:24]}"
    suffix = identity_digest[:20]
    pipeline = _expected_pipeline(suffix, margin_mm)
    payload = _canonical(
        {
            "schema_id": APPROVAL_REQUEST_SCHEMA_ID,
            "schema_version": (
                APPROVAL_REQUEST_SCHEMA_VERSION
                if margin_mm is None
                else APPROVAL_REQUEST_MARGIN_SCHEMA_VERSION
            ),
            "request_id": request_id,
            "identity": identity,
            "pipeline": pipeline,
        }
    )
    return GeometryReviewApprovalRequest(
        request_id=request_id,
        request_sha256=_sha256(payload),
        payload=payload,
    )


def acquisition_candidate_absence_proof(
    analysis_zarr: str | Path,
    *,
    recording_dir: str | Path,
    camera_serial: str,
) -> dict[str, Any]:
    """Prove that one camera has no rig-registered dish, or refuse.

    Absence means: the recording's own geometry contract selects no
    registration for the camera (daily not selected, physical not
    selected_resolved) and the analysis Zarr, read without consolidated
    metadata, holds no complete acquisition candidate for it. The contract's
    arena identity must agree with every non-null root attribute.
    """

    zarr_path = Path(analysis_zarr).expanduser().resolve()
    serial = _required_text(camera_serial, label="camera_serial")
    try:
        identity = load_recording_arena_identity(recording_dir, camera_serial=serial)
    except RecordingGeometryError as exc:
        raise GeometryReviewApprovalError(
            "Fit-only approval needs the recording's own verifiable geometry "
            f"contract: {exc}"
        ) from exc
    if identity.registered_dish_status != REGISTERED_DISH_ABSENT:
        raise GeometryReviewApprovalError(
            f"The recording geometry contract selects a registered dish for camera "
            f"{serial} ({identity.registered_dish_status}); fit-only approval is "
            "refused. Compare the Palette fit with the acquisition candidate and "
            "approve it with --select palette instead."
        )
    live = open_zarr_root(zarr_path, mode="r", use_consolidated=False)
    present = complete_acquisition_candidate_runs(live, camera_serial=serial)
    if present:
        raise GeometryReviewApprovalError(
            f"A complete acquisition candidate exists for camera {serial} "
            f"({', '.join(present)}); fit-only approval is refused. Compare the "
            "Palette fit with it and approve with --select palette instead."
        )
    attrs = dict(live.attrs)
    if str(attrs.get("camera_id") or "") != serial:
        raise GeometryReviewApprovalError(
            "Analysis Zarr camera_id does not match the fit-review camera."
        )
    arena = {
        "rig_id": identity.rig_id,
        "canvas_name": identity.canvas_name,
        "arena_id": identity.arena_id,
        "camera_serial": serial,
    }
    for name in ("rig_id", "canvas_name", "arena_id"):
        root_value = attrs.get(name)
        if root_value is not None and str(root_value) != arena[name]:
            raise GeometryReviewApprovalError(
                f"Recording geometry contract {name} {arena[name]!r} disagrees with "
                f"the analysis Zarr root attribute {root_value!r}."
            )
    return _canonical(
        {
            "schema_id": ACQUISITION_ABSENCE_PROOF_SCHEMA_ID,
            "schema_version": ACQUISITION_ABSENCE_PROOF_SCHEMA_VERSION,
            "status": ACQUISITION_CANDIDATE_ABSENCE_STATUS,
            "camera_serial": serial,
            "recording_geometry_contract": {
                "path": str(identity.contract_path),
                "sha256": _required_sha256(
                    identity.contract_sha256, label="recording geometry contract"
                ),
                "schema_version": identity.contract_schema_version,
            },
            "registration_selection": {
                "registered_dish_status": identity.registered_dish_status,
                "daily_registration_mode": identity.daily_registration_mode,
                "daily_registration_status": identity.daily_registration_status,
                "physical_registration_status": (
                    identity.physical_registration_status
                ),
            },
            "arena_identity": arena,
            "complete_acquisition_candidate_runs": [],
        }
    )


def _fit_only_recording_dir(attrs: Mapping[str, Any], zarr_path: Path) -> Path:
    recording_dir = (
        Path(_required_text(attrs.get("recording_path"), label="recording_path"))
        .expanduser()
        .resolve()
    )
    if recording_dir != zarr_path.parent.parent:
        raise GeometryReviewApprovalError(
            "Fit-only approval needs the analysis Zarr inside its recording folder "
            "(<recording>/<dir>/<archive>.zarr) so the contract and archive agree."
        )
    return recording_dir


def _require_fit_only_palette_plan(
    palette_plan: ArenaGeometryCandidatePlan,
    *,
    arena: Mapping[str, Any],
    fit: Mapping[str, Any],
    detection: Mapping[str, Any],
) -> None:
    record = palette_plan.candidate_record
    if dict(record["arena_binding"]) != dict(arena):
        raise GeometryReviewApprovalError(
            "Planned Palette candidate arena binding differs from the recording "
            "geometry contract."
        )
    fit_source = record["palette_fit_source"]
    if fit_source.get("source_mode") is not None:
        raise GeometryReviewApprovalError(
            "Fit-only approval of a clipped-video-collection fit is not implemented "
            "yet; only a single-video fit is supported."
        )
    if fit_source.get("acquisition_reveal_binding") is not None:
        raise GeometryReviewApprovalError(
            "The fit review binds an acquisition reveal, so acquisition geometry "
            "existed for it; fit-only approval is refused."
        )
    coordinate = record["coordinate_binding"]
    if (
        int(detection.get("frame_count") or -1) != int(fit["frame_count"])
        or int(detection.get("source_video_width") or -1)
        != int(coordinate.get("native_width_px") or -2)
        or int(detection.get("source_video_height") or -1)
        != int(coordinate.get("native_height_px") or -2)
    ):
        raise GeometryReviewApprovalError(
            "Detection source dimensions or frame count disagree with the planned "
            "Palette candidate's coordinate binding."
        )


def _build_palette_fit_only_request(
    *,
    registry_path: str | Path,
    dataset_id: str,
    recording_id: str,
    analysis_zarr: str | Path,
    fit_review_run: str,
    acquisition_candidate_run: str | None,
    source_detection_group_path: str,
    semantic_compatibility: str | None,
    reviewer: str,
    reviewed_at_utc: str,
    decision_reason: str,
    palette_commit: str,
    crop_roi_width: int,
    crop_roi_height: int,
    registered_gate_margin_mm: float | None,
) -> GeometryReviewApprovalRequest:
    if acquisition_candidate_run is not None:
        raise GeometryReviewApprovalError(
            "A fit-only approval cannot name an acquisition candidate: it is for a "
            "recording with no rig-registered dish."
        )
    if semantic_compatibility is not None:
        raise GeometryReviewApprovalError(
            "A fit-only approval has no comparison, so it takes no semantic "
            "compatibility (edge) state."
        )
    if registered_gate_margin_mm is not None:
        # Reserved v3 margin block (later stage): identity.registered_gate with
        # margin_mm, unit "mm", base_circle "selected_candidate.observed_boundary"
        # and camera_scale_source
        # "palette_fit_radius_px_per_tank_design_inner_radius_mm".
        raise GeometryReviewApprovalError(
            "A millimetre gate margin for a fit-only approval is not implemented "
            "yet; approve without --gate-margin-mm (the gate is the fit circle)."
        )
    commit = _required_git_commit(palette_commit, label="palette_commit")
    zarr_path = Path(analysis_zarr).expanduser().resolve()
    root = open_zarr_root(zarr_path, mode="r", use_consolidated=True)
    attrs = dict(root.attrs)
    canonical_recording_id = _required_text(
        attrs.get("recording_id"), label="canonical recording_id"
    )
    expected_recording_id = _required_text(recording_id, label="recording_id")
    if canonical_recording_id != expected_recording_id:
        raise GeometryReviewApprovalError(
            "Request recording_id does not match the canonical Zarr."
        )
    fit = _fit_review_binding(root, fit_review_run)
    recording_dir = _fit_only_recording_dir(attrs, zarr_path)
    absence = acquisition_candidate_absence_proof(
        zarr_path,
        recording_dir=recording_dir,
        camera_serial=fit["camera_serial"],
    )
    arena = absence["arena_identity"]
    detection = detection_source_binding(root, source_detection_group_path)
    reviewer_text = _required_text(reviewer, label="reviewer")
    reviewed_at = _required_utc_timestamp(reviewed_at_utc, label="reviewed_at_utc")
    reason = _required_text(decision_reason, label="decision_reason")
    palette_plan = plan_reviewed_palette_geometry_candidate(
        source_zarr=zarr_path,
        fit_review_run=fit["run_name"],
        reviewer=reviewer_text,
        reviewed_at_utc=reviewed_at,
        arena_binding=arena,
    )
    _require_fit_only_palette_plan(
        palette_plan, arena=arena, fit=fit, detection=detection
    )
    if int(crop_roi_width) <= 0 or int(crop_roi_height) <= 0:
        raise GeometryReviewApprovalError("Crop ROI dimensions must be positive.")
    identity = {
        "variant": {
            "acquisition_basis": ACQUISITION_BASIS_PALETTE_FIT_ONLY,
            "source_layout": SOURCE_LAYOUT_SINGLE_VIDEO,
        },
        "dataset": {
            "registry_path": str(Path(registry_path).expanduser().resolve()),
            "dataset_id": _required_text(dataset_id, label="dataset_id"),
            "recording_id": expected_recording_id,
            "analysis_zarr": str(zarr_path),
            "recording_dir": str(recording_dir),
            "camera_serial": fit["camera_serial"],
            "arena_id": arena["arena_id"],
        },
        "evidence": {
            "fit_review": fit,
            "acquisition_candidate_absence": absence,
            "planned_palette_candidate": {
                "run_name": palette_plan.candidate_id,
                "candidate_kind": PALETTE_CANDIDATE_KIND,
                "candidate_record_sha256": palette_plan.candidate_record_sha256,
            },
        },
        "detection_source": detection,
        "decision": {
            "selected_candidate_kind": "palette",
            "reviewer": reviewer_text,
            "reviewed_at_utc": reviewed_at,
            "decision_reason": reason,
            "decision_source": "manual_review",
        },
        "recording_processing": {
            "video_path": fit["video_path"],
            "frame_count": fit["frame_count"],
            "expected_subject_count": _expected_subject_count(root),
            "crop_roi_width": int(crop_roi_width),
            "crop_roi_height": int(crop_roi_height),
            "crop_purpose": "zebrafish_keypoints_and_subject_masks",
        },
        "execution": {
            "palette_commit": commit,
            "required_ci_state": "success_before_submission",
        },
    }
    identity_digest = _sha256(identity)
    request_id = f"geometry_review_approval_{identity_digest[:24]}"
    payload = _canonical(
        {
            "schema_id": APPROVAL_REQUEST_SCHEMA_ID,
            "schema_version": APPROVAL_REQUEST_VARIANT_SCHEMA_VERSION,
            "request_id": request_id,
            "identity": identity,
            "pipeline": _expected_pipeline(identity_digest[:20], None),
        }
    )
    return GeometryReviewApprovalRequest(
        request_id=request_id,
        request_sha256=_sha256(payload),
        payload=payload,
    )


def _registered_gate_identity(margin_mm: float) -> dict[str, Any]:
    return {
        "margin_mm": float(margin_mm),
        "unit": "mm",
        "base_circle": MARGIN_BASE_CIRCLE,
        "camera_scale_source": CAMERA_SCALE_SOURCE,
    }


def _expected_pipeline(suffix: str, margin_mm: float | None) -> dict[str, Any]:
    pipeline: dict[str, Any] = {
        "gate_run": f"registered_detection_gate_review_{suffix}",
        "quality_run": f"detect_quality_geometry_review_{suffix}",
        "refined_run": f"refined_detect_geometry_review_{suffix}",
        "crop_run": f"crop_geometry_review_{suffix}",
        "registered_gate_requirement": "required",
        "selection_policy_id": MANUAL_REVIEW_POLICY_ID,
    }
    if margin_mm is not None:
        pipeline["registered_gate_margin_mm"] = float(margin_mm)
    return pipeline


def request_gate_margin_mm(request: GeometryReviewApprovalRequest) -> float | None:
    """Return the frozen gate margin in millimetres, or None for version 1."""

    value = request.payload["pipeline"].get("registered_gate_margin_mm")
    return None if value is None else float(value)


def validate_geometry_review_approval_request(
    payload: Mapping[str, Any],
) -> GeometryReviewApprovalRequest:
    normalized = _canonical(payload)
    if normalized != dict(payload):
        raise GeometryReviewApprovalError(
            "Approval request is not canonical JSON data."
        )
    schema_version = payload.get("schema_version")
    if payload.get("schema_id") != APPROVAL_REQUEST_SCHEMA_ID or schema_version not in {
        APPROVAL_REQUEST_SCHEMA_VERSION,
        APPROVAL_REQUEST_MARGIN_SCHEMA_VERSION,
        APPROVAL_REQUEST_VARIANT_SCHEMA_VERSION,
    }:
        raise GeometryReviewApprovalError("Unsupported approval request schema.")
    identity = payload.get("identity")
    pipeline = payload.get("pipeline")
    if not isinstance(identity, Mapping) or not isinstance(pipeline, Mapping):
        raise GeometryReviewApprovalError(
            "Approval request identity or pipeline is missing."
        )
    identity_digest = _sha256(identity)
    expected_id = f"geometry_review_approval_{identity_digest[:24]}"
    if payload.get("request_id") != expected_id:
        raise GeometryReviewApprovalError("Approval request identity digest disagrees.")
    decision = identity.get("decision")
    if not isinstance(decision, Mapping):
        raise GeometryReviewApprovalError("Approval request lacks decision.")
    if decision.get("selected_candidate_kind") not in APPROVAL_CHOICES:
        raise GeometryReviewApprovalError("Approval candidate choice is unsupported.")
    if schema_version == APPROVAL_REQUEST_VARIANT_SCHEMA_VERSION:
        _validate_request_variant(identity)
    else:
        if "variant" in identity:
            raise GeometryReviewApprovalError(
                "Only a version-3 approval request carries a variant block."
            )
        evidence = identity.get("evidence")
        if (
            not isinstance(evidence, Mapping)
            or "acquisition_candidate" not in evidence
            or "acquisition_candidate_absence" in evidence
        ):
            raise GeometryReviewApprovalError(
                "A version-1 or version-2 approval request compares an acquisition "
                "candidate and cannot claim its absence."
            )
        if decision.get("semantic_compatibility") not in SEMANTIC_COMPATIBILITY_STATES:
            raise GeometryReviewApprovalError("Approval semantic state is unsupported.")
    for name in ("reviewer", "decision_reason"):
        _required_text(decision.get(name), label=f"decision.{name}")
    if _required_utc_timestamp(
        decision.get("reviewed_at_utc"), label="decision.reviewed_at_utc"
    ) != decision.get("reviewed_at_utc"):
        raise GeometryReviewApprovalError(
            "decision.reviewed_at_utc is not canonical UTC."
        )
    suffix = identity_digest[:20]
    registered_gate = identity.get("registered_gate")
    margin_mm: float | None = None
    if schema_version == APPROVAL_REQUEST_SCHEMA_VERSION:
        if registered_gate is not None:
            raise GeometryReviewApprovalError(
                "A version-1 approval request cannot carry a gate margin."
            )
    elif schema_version == APPROVAL_REQUEST_VARIANT_SCHEMA_VERSION:
        if "registered_gate" in identity:
            raise GeometryReviewApprovalError(
                "A gate margin on a fit-only approval request is not implemented yet."
            )
        _validate_palette_fit_only_identity(identity)
    else:
        if not isinstance(registered_gate, Mapping):
            raise GeometryReviewApprovalError(
                "A version-2 approval request requires its gate margin."
            )
        try:
            margin_mm = normalize_margin_mm(registered_gate.get("margin_mm"))
        except ValueError as exc:
            raise GeometryReviewApprovalError(str(exc)) from exc
        if dict(registered_gate) != _registered_gate_identity(margin_mm):
            raise GeometryReviewApprovalError("Approval gate margin identity disagrees.")
        if decision.get("selected_candidate_kind") != "acquisition":
            raise GeometryReviewApprovalError(
                "A gate margin is only valid with the acquisition candidate."
            )
    expected_pipeline = _expected_pipeline(suffix, margin_mm)
    if dict(pipeline) != expected_pipeline:
        raise GeometryReviewApprovalError("Approval pipeline identity disagrees.")
    return GeometryReviewApprovalRequest(
        request_id=expected_id,
        request_sha256=_sha256(payload),
        payload=normalized,
    )


def _validate_request_variant(identity: Mapping[str, Any]) -> dict[str, str]:
    variant = identity.get("variant")
    if not isinstance(variant, Mapping) or set(variant) != {
        "acquisition_basis",
        "source_layout",
    }:
        raise GeometryReviewApprovalError(
            "A version-3 approval request needs exactly variant.acquisition_basis "
            "and variant.source_layout."
        )
    basis = variant.get("acquisition_basis")
    layout = variant.get("source_layout")
    if basis not in ACQUISITION_BASES or layout not in SOURCE_LAYOUTS:
        raise GeometryReviewApprovalError("Approval request variant is unsupported.")
    if layout == SOURCE_LAYOUT_CLIPPED_VIDEO_COLLECTION:
        raise GeometryReviewApprovalError(
            "Approval of a clipped-video-collection source is not implemented yet."
        )
    if basis == ACQUISITION_BASIS_COMPARED:
        raise GeometryReviewApprovalError(
            "A compared single-video approval is written as version 1 or 2, never 3."
        )
    return {"acquisition_basis": basis, "source_layout": layout}


def _validate_absence_proof(
    proof: object,
    *,
    dataset: Mapping[str, Any],
) -> None:
    if not isinstance(proof, Mapping) or set(proof) != {
        "schema_id",
        "schema_version",
        "status",
        "camera_serial",
        "recording_geometry_contract",
        "registration_selection",
        "arena_identity",
        "complete_acquisition_candidate_runs",
    }:
        raise GeometryReviewApprovalError(
            "Fit-only approval lacks its exact acquisition-candidate absence proof."
        )
    contract = proof.get("recording_geometry_contract")
    selection = proof.get("registration_selection")
    arena = proof.get("arena_identity")
    if (
        proof.get("schema_id") != ACQUISITION_ABSENCE_PROOF_SCHEMA_ID
        or proof.get("schema_version") != ACQUISITION_ABSENCE_PROOF_SCHEMA_VERSION
        or proof.get("status") != ACQUISITION_CANDIDATE_ABSENCE_STATUS
        or proof.get("complete_acquisition_candidate_runs") != []
        or not isinstance(contract, Mapping)
        or set(contract) != {"path", "sha256", "schema_version"}
        or not isinstance(selection, Mapping)
        or selection.get("registered_dish_status") != REGISTERED_DISH_ABSENT
        or not isinstance(arena, Mapping)
        or set(arena) != {"rig_id", "canvas_name", "arena_id", "camera_serial"}
    ):
        raise GeometryReviewApprovalError(
            "Fit-only acquisition-candidate absence proof is invalid."
        )
    if _required_sha256(contract.get("sha256"), label="contract sha256") != contract.get(
        "sha256"
    ) or type(contract.get("schema_version")) is not int:
        raise GeometryReviewApprovalError(
            "Fit-only absence proof does not bind one exact contract digest."
        )
    _required_text(contract.get("path"), label="recording geometry contract path")
    for name in ("rig_id", "canvas_name", "arena_id"):
        _required_text(arena.get(name), label=f"arena_identity.{name}")
    if (
        proof.get("camera_serial") != dataset.get("camera_serial")
        or arena.get("camera_serial") != dataset.get("camera_serial")
        or arena.get("arena_id") != dataset.get("arena_id")
    ):
        raise GeometryReviewApprovalError(
            "Fit-only absence proof binds a different camera or arena."
        )


def _validate_palette_fit_only_identity(identity: Mapping[str, Any]) -> None:
    if set(identity) != {
        "variant",
        "dataset",
        "evidence",
        "detection_source",
        "decision",
        "recording_processing",
        "execution",
    }:
        raise GeometryReviewApprovalError(
            "Fit-only approval identity has unexpected or missing sections."
        )
    decision = identity["decision"]
    if set(decision) != {
        "selected_candidate_kind",
        "reviewer",
        "reviewed_at_utc",
        "decision_reason",
        "decision_source",
    } or (
        decision.get("selected_candidate_kind") != "palette"
        or decision.get("decision_source") != "manual_review"
    ):
        raise GeometryReviewApprovalError(
            "Fit-only approval must be a manual Palette decision with no "
            "comparison or semantic state."
        )
    evidence = identity["evidence"]
    dataset = identity["dataset"]
    if (
        not isinstance(evidence, Mapping)
        or set(evidence)
        != {"fit_review", "acquisition_candidate_absence", "planned_palette_candidate"}
        or not isinstance(dataset, Mapping)
    ):
        raise GeometryReviewApprovalError(
            "Fit-only approval evidence must be the fit review, the absence proof "
            "and the planned Palette candidate only."
        )
    planned = evidence["planned_palette_candidate"]
    if (
        not isinstance(planned, Mapping)
        or planned.get("candidate_kind") != PALETTE_CANDIDATE_KIND
    ):
        raise GeometryReviewApprovalError(
            "Fit-only approval must plan a Palette candidate."
        )
    _validate_absence_proof(
        evidence["acquisition_candidate_absence"], dataset=dataset
    )


def request_acquisition_basis(request: GeometryReviewApprovalRequest) -> str:
    """``compared`` for version 1 and 2; the variant's basis for version 3."""

    variant = request.payload["identity"].get("variant")
    if not isinstance(variant, Mapping):
        return ACQUISITION_BASIS_COMPARED
    return str(variant["acquisition_basis"])


def load_geometry_review_approval_request(
    path: str | Path,
) -> GeometryReviewApprovalRequest:
    request_path = Path(path).expanduser().resolve()
    try:
        payload = json.loads(request_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GeometryReviewApprovalError(
            f"Approval request is unreadable: {request_path}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise GeometryReviewApprovalError(
            "Approval request must contain one JSON object."
        )
    return validate_geometry_review_approval_request(payload)


def persist_geometry_review_approval_request(
    request: GeometryReviewApprovalRequest,
    *,
    request_root: str | Path,
) -> Path:
    root = Path(request_root).expanduser().resolve()
    path = root / f"{request.request_id}.json"
    if path.exists():
        existing = load_geometry_review_approval_request(path)
        if existing.request_sha256 != request.request_sha256:
            raise FileExistsError(
                f"Existing approval request differs from {request.request_id}."
            )
        return path
    write_json_atomic(path, request.payload)
    persisted = load_geometry_review_approval_request(path)
    if persisted.request_sha256 != request.request_sha256:
        raise RuntimeError("Persisted approval request digest changed.")
    return path


def verify_geometry_review_registry_precondition(
    request: GeometryReviewApprovalRequest,
) -> None:
    dataset = request.payload["identity"]["dataset"]
    evidence = request.payload["identity"]["evidence"]["fit_review"]
    detection = request.payload["identity"]["detection_source"]
    try:
        queue = load_geometry_review_queue(
            dataset["registry_path"], include_inactive=True
        )
    except GeometryReviewRegistryError as exc:
        raise GeometryReviewApprovalError(str(exc)) from exc
    matches = [item for item in queue if item.dataset_id == dataset["dataset_id"]]
    if len(matches) != 1:
        raise GeometryReviewApprovalError(
            "Approval registry precondition requires one exact dataset row."
        )
    item = matches[0]
    if (
        item.recording_id != dataset["recording_id"]
        or item.zarr_path.expanduser().resolve() != Path(dataset["analysis_zarr"])
        or not item.actionable
        or item.detection_run != detection["run_name"]
        or item.detection_manifest_digest
        != detection["canonical_run_manifest_payload_digest"]
    ):
        raise GeometryReviewApprovalError(
            "Approval registry dataset or canonical detection authority is stale, "
            "non-actionable, or rebound."
        )
    fit_stage = item.stage("arena_geometry_offline_fit")
    review = fit_stage.review_status if fit_stage is not None else None
    pending_runs = review.get("runs") if isinstance(review, Mapping) else None
    if (
        fit_stage is None
        or fit_stage.status != "ok"
        or fit_stage.review_state != "evidence_complete_review_pending"
        or evidence["run_name"] not in (pending_runs or ())
    ):
        raise GeometryReviewApprovalError(
            "Approval fit-review run is not the registry's exact pending evidence."
        )


def revalidate_geometry_review_approval_sources(
    request: GeometryReviewApprovalRequest,
) -> ArenaGeometryCandidatePlan:
    """Recheck all immutable scientific inputs immediately before publication."""

    if request_acquisition_basis(request) == ACQUISITION_BASIS_PALETTE_FIT_ONLY:
        return _revalidate_palette_fit_only_sources(request)
    identity = request.payload["identity"]
    dataset = identity["dataset"]
    evidence = identity["evidence"]
    zarr_path = Path(dataset["analysis_zarr"]).expanduser().resolve()
    root = open_zarr_root(zarr_path, mode="r", use_consolidated=False)
    attrs = dict(root.attrs)
    if (
        attrs.get("recording_id") != dataset["recording_id"]
        or attrs.get("camera_id") != dataset["camera_serial"]
        or attrs.get("arena_id") != dataset["arena_id"]
    ):
        raise GeometryReviewApprovalError(
            "Canonical dataset identity changed after approval was frozen."
        )
    fit = _fit_review_binding(root, evidence["fit_review"]["run_name"])
    if fit != evidence["fit_review"]:
        raise GeometryReviewApprovalError(
            "Fit-review evidence changed after approval was frozen."
        )
    acquisition = _candidate_binding(
        root, evidence["acquisition_candidate"]["run_name"]
    )
    if acquisition != evidence["acquisition_candidate"]:
        raise GeometryReviewApprovalError(
            "Acquisition candidate changed after approval was frozen."
        )
    detection = detection_source_binding(
        root, identity["detection_source"]["group_path"]
    )
    if detection != identity["detection_source"]:
        raise GeometryReviewApprovalError(
            "Detection source changed after approval was frozen."
        )
    decision = identity["decision"]
    palette_plan = plan_reviewed_palette_geometry_candidate(
        source_zarr=zarr_path,
        fit_review_run=fit["run_name"],
        reviewer=decision["reviewer"],
        reviewed_at_utc=decision["reviewed_at_utc"],
    )
    planned = {
        "run_name": palette_plan.candidate_id,
        "candidate_kind": PALETTE_CANDIDATE_KIND,
        "candidate_record_sha256": palette_plan.candidate_record_sha256,
    }
    if planned != evidence["planned_palette_candidate"]:
        raise GeometryReviewApprovalError(
            "Planned Palette candidate changed after approval was frozen."
        )
    return palette_plan


def _revalidate_palette_fit_only_sources(
    request: GeometryReviewApprovalRequest,
) -> ArenaGeometryCandidatePlan:
    identity = request.payload["identity"]
    dataset = identity["dataset"]
    evidence = identity["evidence"]
    zarr_path = Path(dataset["analysis_zarr"]).expanduser().resolve()
    root = open_zarr_root(zarr_path, mode="r", use_consolidated=False)
    attrs = dict(root.attrs)
    if (
        attrs.get("recording_id") != dataset["recording_id"]
        or attrs.get("camera_id") != dataset["camera_serial"]
        or attrs.get("arena_id") not in (None, dataset["arena_id"])
        or str(_fit_only_recording_dir(attrs, zarr_path)) != dataset["recording_dir"]
    ):
        raise GeometryReviewApprovalError(
            "Canonical dataset identity changed after approval was frozen."
        )
    fit = _fit_review_binding(root, evidence["fit_review"]["run_name"])
    if fit != evidence["fit_review"]:
        raise GeometryReviewApprovalError(
            "Fit-review evidence changed after approval was frozen."
        )
    try:
        absence = acquisition_candidate_absence_proof(
            zarr_path,
            recording_dir=dataset["recording_dir"],
            camera_serial=dataset["camera_serial"],
        )
    except GeometryReviewApprovalError as exc:
        raise GeometryReviewApprovalError(
            f"Rig-dish absence is no longer proven: {exc}"
        ) from exc
    if absence != evidence["acquisition_candidate_absence"]:
        raise GeometryReviewApprovalError(
            "Rig-dish absence proof changed after approval was frozen."
        )
    detection = detection_source_binding(
        root, identity["detection_source"]["group_path"]
    )
    if detection != identity["detection_source"]:
        raise GeometryReviewApprovalError(
            "Detection source changed after approval was frozen."
        )
    decision = identity["decision"]
    arena = absence["arena_identity"]
    palette_plan = plan_reviewed_palette_geometry_candidate(
        source_zarr=zarr_path,
        fit_review_run=fit["run_name"],
        reviewer=decision["reviewer"],
        reviewed_at_utc=decision["reviewed_at_utc"],
        arena_binding=arena,
    )
    _require_fit_only_palette_plan(
        palette_plan, arena=arena, fit=fit, detection=detection
    )
    planned = {
        "run_name": palette_plan.candidate_id,
        "candidate_kind": PALETTE_CANDIDATE_KIND,
        "candidate_record_sha256": palette_plan.candidate_record_sha256,
    }
    if planned != evidence["planned_palette_candidate"]:
        raise GeometryReviewApprovalError(
            "Planned Palette candidate changed after approval was frozen."
        )
    return palette_plan


__all__ = [
    "ACQUISITION_BASES",
    "ACQUISITION_BASIS_COMPARED",
    "ACQUISITION_BASIS_PALETTE_FIT_ONLY",
    "APPROVAL_CHOICES",
    "APPROVAL_REQUEST_VARIANT_SCHEMA_VERSION",
    "APPROVAL_REQUEST_SCHEMA_ID",
    "FIT_ONLY_CHOICE",
    "GeometryReviewApprovalError",
    "GeometryReviewApprovalRequest",
    "SOURCE_LAYOUTS",
    "SOURCE_LAYOUT_CLIPPED_VIDEO_COLLECTION",
    "SOURCE_LAYOUT_SINGLE_VIDEO",
    "acquisition_candidate_absence_proof",
    "build_geometry_review_approval_request",
    "detection_source_binding",
    "load_geometry_review_approval_request",
    "persist_geometry_review_approval_request",
    "request_acquisition_basis",
    "request_gate_margin_mm",
    "revalidate_geometry_review_approval_sources",
    "validate_geometry_review_approval_request",
    "verify_geometry_review_registry_precondition",
]
