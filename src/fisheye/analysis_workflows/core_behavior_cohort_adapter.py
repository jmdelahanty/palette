"""Strict core-behavior admission behind the generic cohort interface.

The execution report is the immutable recording bundle roster.  Its run names
are never accepted as scientific authority by themselves: this adapter opens
each named Zarr publication through the same strict binders used by the
standalone analytics exports, proves their shared acquisition authority, and
seals those results into the generic validated-behavior bundle set.

This module deliberately does not publish Parquet or define another manifest
family.  It supplies one installed bundle profile to the existing
``validated_behavior/v1`` publication engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from fisheye.analytics_exports.activity_spatial_time_bins import (
    BoundActivitySpatialSources,
    SWIM_BOUT_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    SWIM_BOUT_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    bind_activity_spatial_sources,
)
from fisheye.analytics_exports.eye_trace_samples import (
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    bind_eye_trace_source,
    eye_trace_projection_contract,
)
from fisheye.analytics_exports.kinematics_samples import (
    BoundKinematicsSamplesSource,
    CORE_MOTION_PROJECTION_PROFILE_ID,
    CORE_MOTION_SOURCE_SURFACE_PROFILE_ID,
    KINEMATICS_SOURCE_SURFACE_PROFILE_ID,
    TRACK_MOTION_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    TRACK_MOTION_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    bind_kinematics_samples_source,
    core_motion_projection_contract,
    kinematics_projection_contract,
)
from fisheye.analytics_exports.tail_trace_samples import (
    BoundTailTraceSources,
    TAIL_KINEMATICS_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    TAIL_KINEMATICS_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    bind_tail_trace_sources,
    tail_trace_projection_contract,
)
from fisheye.analytics_exports.validated_behavior_core_behavior_contracts import (
    CANONICAL_SWIM_BOUTS_CAPABILITY,
    CORE_BEHAVIOR_CAPABILITY_KEYS,
    CORE_BEHAVIOR_CAPABILITY_PROFILE_ID,
    CORE_BEHAVIOR_CAPABILITY_PROFILE_ID_V1,
    CORE_BEHAVIOR_EXPORT_PROFILE_ID,
    CORE_BEHAVIOR_EXPORT_PROFILE_ID_V1,
    CROSS_GRAIN_JOIN_AUTHORITY,
    EYE_TRACE_CAPABILITY,
    KINEMATICS_SAMPLES_CAPABILITY,
    KINEMATICS_SAMPLES,
    SUBJECT_BODY_FRAME_CAPABILITY,
    SUBJECT_BODY_FRAME_SOURCE_PROFILE_ID,
    TAIL_TRACE_CAPABILITY,
)
from fisheye.analytics_exports.validated_behavior_bout_kinematics import (
    BoundBoutKinematicsMetricsSource,
    bind_bout_kinematics_metrics_source,
)
from fisheye.analytics_exports.validated_behavior_bout_kinematics_contracts import (
    BOUT_KINEMATICS_CAPABILITY,
    BOUT_KINEMATICS_CAPABILITY_KEYS,
    BOUT_KINEMATICS_CAPABILITY_PROFILE_ID,
    BOUT_KINEMATICS_EXPORT_PROFILE_ID,
)
from fisheye.analytics_exports.validated_behavior_frame_clock import (
    BoundValidatedBehaviorFrameClock,
    bind_validated_behavior_frame_clock,
)
from fisheye.analytics_exports.validated_behavior_frame_clock_contracts import (
    ACQUISITION_FRAME_CLOCK_CAPABILITY,
    FRAME_CLOCK_CAPABILITY_KEYS,
    FRAME_CLOCK_CAPABILITY_PROFILE_ID,
    FRAME_CLOCK_EXPORT_PROFILE_ID,
)
from fisheye.analytics_exports.validated_behavior_eye_median_contracts import (
    EYE_MEDIAN_CAPABILITY_KEYS,
    EYE_MEDIAN_CAPABILITY_PROFILE_ID,
    EYE_MEDIAN_EXPORT_PROFILE_ID,
    EYE_TRACE_SAMPLES_SOURCE_PROFILE_ID_V2,
)
from fisheye.shared.pixel_frame_authority import (
    BoundAcquisitionCameraFrame,
    load_persisted_acquisition_camera_authority,
)
from fisheye.shared.subject_shape_coordinate_publication import (
    BoundSubjectShapeCoordinatePublication,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_io import open_zarr_root

from .validated_behavior_cohort import (
    CAPABILITY_STATES,
    build_capability_contract,
    build_validated_behavior_bundle_set,
    validate_validated_behavior_bundle_set,
)
from .contracts import TemporalPolicy
from .core_authority_roster import (
    BoutAuthorityIdentity,
    build_core_authority_roster,
    build_subject_body_frame_source_binding,
    core_roster_bout_identity,
)
from .validated_behavior_cohort_adapters import (
    sha256_file,
    validate_membership_current_sources,
)
from .validated_behavior_source_admission import (
    CORE_BEHAVIOR_EXECUTION_ADMISSION_ROLES,
    CORE_BEHAVIOR_EXECUTION_SCHEMA_ID,
    CORE_BEHAVIOR_EXECUTION_SCHEMA_VERSION,
    bind_core_behavior_execution_report,
)
from .execution_profiles import (
    PRODUCTION_EXECUTION_PROFILE_ID,
    SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
)

CORE_BEHAVIOR_BUNDLE_ADAPTER_ID = "core_behavior_execution_report_v3"
CORE_BEHAVIOR_BUNDLE_METHOD_ID = "strict_named_authority_bundle_v1"
CORE_BEHAVIOR_BUNDLE_STATUS = "complete"
SUPPORTED_CORE_BEHAVIOR_EXPORT_PROFILE_IDS = frozenset(
    {
        CORE_BEHAVIOR_EXPORT_PROFILE_ID_V1,
        CORE_BEHAVIOR_EXPORT_PROFILE_ID,
        BOUT_KINEMATICS_EXPORT_PROFILE_ID,
        FRAME_CLOCK_EXPORT_PROFILE_ID,
        EYE_MEDIAN_EXPORT_PROFILE_ID,
    }
)
# Profiles that bind bout kinematics / the acquisition frame clock.
_BOUT_KINEMATICS_PROFILE_IDS = frozenset(
    {
        BOUT_KINEMATICS_EXPORT_PROFILE_ID,
        FRAME_CLOCK_EXPORT_PROFILE_ID,
        EYE_MEDIAN_EXPORT_PROFILE_ID,
    }
)
_FRAME_CLOCK_PROFILE_IDS = frozenset(
    {FRAME_CLOCK_EXPORT_PROFILE_ID, EYE_MEDIAN_EXPORT_PROFILE_ID}
)


class CoreBehaviorCohortAdapterError(ValueError):
    """A report-selected core-behavior source is absent or inconsistent."""


def _fail(message: str) -> None:
    raise CoreBehaviorCohortAdapterError(message)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _mapping(value: object, *, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f"{field_name} must be one object.")
    return value


def _sealed(body: Mapping[str, Any]) -> dict[str, Any]:
    normalized = _plain(body)
    return {**normalized, "payload_sha256": canonical_json_sha256(normalized)}


def _require_export_profile_id(value: object) -> str:
    profile_id = str(value)
    if profile_id not in SUPPORTED_CORE_BEHAVIOR_EXPORT_PROFILE_IDS:
        _fail(f"Unsupported core-behavior export profile: {profile_id!r}.")
    return profile_id


def _capability_keys(export_profile_id: str) -> tuple[str, ...]:
    if export_profile_id == EYE_MEDIAN_EXPORT_PROFILE_ID:
        return EYE_MEDIAN_CAPABILITY_KEYS
    if export_profile_id == FRAME_CLOCK_EXPORT_PROFILE_ID:
        return FRAME_CLOCK_CAPABILITY_KEYS
    if export_profile_id == BOUT_KINEMATICS_EXPORT_PROFILE_ID:
        return BOUT_KINEMATICS_CAPABILITY_KEYS
    return CORE_BEHAVIOR_CAPABILITY_KEYS


def core_behavior_capability_contract(
    export_profile_id: str = CORE_BEHAVIOR_EXPORT_PROFILE_ID,
) -> dict[str, Any]:
    """Return the closed capability vocabulary for this bundle profile."""

    reasons: dict[str, tuple[str | None, ...]] = {
        "complete": (None,),
        "inapplicable": ("member_not_admitted",),
        "invalid": ("invalid_source_authority",),
        "review_required": ("source_review_required",),
        "stale": ("source_stale",),
        "unavailable": (
            "blocked_by_invalid_membership",
            "blocked_by_unavailable_membership",
        ),
    }
    if set(reasons) != set(CAPABILITY_STATES):  # pragma: no cover - constant guard
        _fail("Core-behavior capability-state vocabulary is incomplete.")
    profile_id = _require_export_profile_id(export_profile_id)
    capability_profile_id = (
        EYE_MEDIAN_CAPABILITY_PROFILE_ID
        if profile_id == EYE_MEDIAN_EXPORT_PROFILE_ID
        else FRAME_CLOCK_CAPABILITY_PROFILE_ID
        if profile_id == FRAME_CLOCK_EXPORT_PROFILE_ID
        else (
            BOUT_KINEMATICS_CAPABILITY_PROFILE_ID
            if profile_id == BOUT_KINEMATICS_EXPORT_PROFILE_ID
            else (
                CORE_BEHAVIOR_CAPABILITY_PROFILE_ID_V1
                if profile_id == CORE_BEHAVIOR_EXPORT_PROFILE_ID_V1
                else CORE_BEHAVIOR_CAPABILITY_PROFILE_ID
            )
        )
    )
    return build_capability_contract(
        profile_id=capability_profile_id,
        keys=_capability_keys(profile_id),
        reason_codes_by_state=reasons,
    )


def subject_body_frame_projection_contract() -> dict[str, Any]:
    """Describe the exact source-camera body-frame projection used by the table."""

    return _sealed(
        {
            "schema_id": "palette.subject_body_frame_samples.projection",
            "schema_version": 1,
            "source_grain": "one_canonical_subject_shape_observation",
            "output_grain": "one_subject_body_frame_observation",
            "row_selection": "all_subject_shape_rows_in_persisted_order",
            "time_formula": "source_acquisition_frame_index/source_video_metadata.fps",
            "coordinate_space": "source_camera_image_px",
            "validity_authority": "body_frame/axis_valid",
            "failure_reason_authority": "body_frame/failure_reason_bytes",
            "invalid_float_semantics": "source_ieee_nan_not_arrow_null",
        }
    )


def canonical_swim_bout_projection_contract() -> dict[str, Any]:
    """Describe the exact maintained default-signal bout event projection."""

    return _sealed(
        {
            "schema_id": "palette.canonical_swim_bouts.projection",
            "schema_version": 1,
            "source_grain": "one_selected_track_default_signal_bout",
            "output_grain": "one_track_bout",
            "row_selection": "all_default_signal_bouts_sorted_by_track_then_bout_id",
            "duration_source": "tables/bouts.duration_s",
            "path_length_source": "tables/bouts.path_length_mm",
            "net_displacement_source": "tables/bouts.net_displacement_mm",
            "mean_speed_source": "tables/bouts.mean_speed_mm_s",
            "peak_speed_source": "tables/bouts.peak_physical_speed_mm_s",
            "tortuosity_formula": "path_length_mm/net_displacement_mm_when_displacement_gt_1e-6_else_nan",
            "invalid_float_semantics": "source_ieee_nan_not_arrow_null",
        }
    )


def bout_kinematics_projection_contract() -> dict[str, Any]:
    """Declare the lossless, level-separated source-native metric projection."""

    return _sealed(
        {
            "schema_id": "palette.bout_kinematics_metrics.projection",
            "schema_version": 1,
            "source_grain": "one_selected_swim_bout_per_analysis_level",
            "output_tables": [
                "bout_movement_metrics",
                "bout_heading_metrics",
                "bout_eye_gaze_metrics",
            ],
            "row_selection": "all_selected_bouts_all_four_required_levels",
            "heading_levels": ["heading_raw", "heading_smoothed"],
            "source_row_policy": "copy_all_native_fields_without_recomputation",
            "fixed_text_policy": "decode_nul_padded_utf8_strip_bytes_suffix",
            "invalid_float_semantics": "source_ieee_nan_not_arrow_null",
            "validity_policy": "retain_all_native_measurement_validity_fields",
        }
    )


def _join_authority(
    *,
    acquisition: BoundAcquisitionCameraFrame,
    track: BoundKinematicsSamplesSource,
    eye: Mapping[str, Any],
    shape: Mapping[str, Any],
) -> dict[str, Any]:
    record = acquisition.record
    source_rate = record.source_video_metadata.get("fps")
    if isinstance(source_rate, bool) or not isinstance(source_rate, (int, float)):
        _fail("Acquisition authority lacks exact source FPS.")
    expected = (
        record.recording_id,
        record.camera_id,
        int(record.source_total_frames),
        float(source_rate),
    )
    observed_shape = (
        shape["recording_id"],
        shape["camera_id"],
        int(shape["source_total_frames"]),
        float(shape["source_sample_rate_hz"]),
    )
    if observed_shape != expected:
        _fail(
            "Track/body sources disagree with acquisition recording, camera, or time."
        )
    if float(track.binding["source_sample_rate_hz"]) != expected[3]:
        _fail("Track kinematics and acquisition authority disagree on FPS.")
    if int(eye["frame_count"]) != expected[2]:
        _fail("Eye trace does not close the acquisition camera-frame axis.")
    body = {
        "schema_id": "palette.validated_behavior.cross_grain_join_authority",
        "schema_version": 1,
        "recording_id": record.recording_id,
        "camera_id": record.camera_id,
        "source_total_frames": int(record.source_total_frames),
        "source_sample_rate_hz": float(source_rate),
        "acquisition_camera_frame_ref": acquisition.record_ref,
        "acquisition_camera_frame_sha256": acquisition.record_sha256,
        "source_video_metadata_sha256": record.source_video_metadata_sha256,
        "join_rules": {
            "frame_key_alone_authoritative": False,
            "eye_to_acquisition": {
                "keys": ["recording_id", "source_acquisition_frame_index"],
                "cardinality": "one_eye_row_per_acquisition_frame",
            },
            "motion_to_eye": {
                "keys": ["recording_id", "source_acquisition_frame_index"],
                "cardinality": "many_tracks_to_zero_or_one_eye_frame",
            },
            "motion_to_body": {
                "keys": [
                    "recording_id",
                    "source_acquisition_frame_index",
                    "source_instance_key",
                ],
                "cardinality": "zero_or_one_motion_row_to_zero_or_one_body_observation",
                "requires_source_instance_key_valid": True,
            },
            "tail_to_body": {
                "keys": ["recording_id", "instance_key"],
                "cardinality": "many_tail_samples_to_one_body_observation",
            },
            "bout_to_motion": {
                "keys": ["recording_id", "track_id"],
                "interval_fields": [
                    "start_acquisition_frame_id",
                    "end_acquisition_frame_id",
                ],
                "cardinality": "one_bout_to_many_motion_samples_in_closed_interval",
            },
        },
    }
    return _sealed(body)


def _capability_binding(
    *,
    profile_id: str,
    source_binding: Mapping[str, Any],
    projection_contract: Mapping[str, Any],
    join_authority_sha256: str,
) -> dict[str, Any]:
    return {
        "profile_id": profile_id,
        "source_binding": _plain(source_binding),
        "projection_contract": _plain(projection_contract),
        "join_authority_sha256": join_authority_sha256,
    }


@dataclass(frozen=True)
class BoundCoreBehaviorCohortSources:
    """One fully admitted report and its exact five-grain source authorities."""

    report_path: Path
    report_binding: Mapping[str, Any]
    report: Mapping[str, Any]
    root: Any = field(repr=False, compare=False)
    acquisition: BoundAcquisitionCameraFrame = field(repr=False, compare=False)
    track: BoundKinematicsSamplesSource = field(repr=False, compare=False)
    eye: Mapping[str, Any]
    subject_shape: BoundSubjectShapeCoordinatePublication = field(
        repr=False, compare=False
    )
    subject_shape_binding: Mapping[str, Any]
    tail: BoundTailTraceSources = field(repr=False, compare=False)
    bouts: BoundActivitySpatialSources = field(repr=False, compare=False)
    join_authority: Mapping[str, Any]
    capability_bindings: Mapping[str, Mapping[str, Any]]
    core_authority_roster: Mapping[str, Any]
    bout_authority_identity: BoutAuthorityIdentity
    bout_kinematics: BoundBoutKinematicsMetricsSource | None = field(
        default=None, repr=False, compare=False
    )
    acquisition_frame_clock: BoundValidatedBehaviorFrameClock | None = field(
        default=None, repr=False, compare=False
    )


def bind_core_behavior_cohort_sources(
    report_path: str | Path,
    *,
    expected_analysis_zarr: str | Path,
    expected_recording_id: str,
    export_profile_id: str = CORE_BEHAVIOR_EXPORT_PROFILE_ID,
) -> BoundCoreBehaviorCohortSources:
    """Resolve one report through all five strict scientific source binders."""

    selected_export_profile_id = _require_export_profile_id(export_profile_id)
    source_path = Path(expected_analysis_zarr).expanduser().resolve()
    binding, report = bind_core_behavior_execution_report(
        report_path,
        recording_id=expected_recording_id,
        analysis_zarr=source_path,
        additional_stage_nodes=(
            ("bout_kinematics",)
            if selected_export_profile_id in _BOUT_KINEMATICS_PROFILE_IDS
            else ()
        ),
    )
    root = open_zarr_root(source_path, mode="r", use_consolidated=True)
    _ownership, acquisition = load_persisted_acquisition_camera_authority(root)
    if acquisition.record.recording_id != expected_recording_id:
        _fail("Acquisition authority binds another recording.")
    runs = report["runs"]
    execution_profile_id = report["execution_profile_id"]
    if execution_profile_id == PRODUCTION_EXECUTION_PROFILE_ID:
        track_authority_profile_id = TRACK_MOTION_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1
        eye_authority_profile_id = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1
        tail_authority_profile_id = (
            TAIL_KINEMATICS_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1
        )
        bout_authority_profile_id = SWIM_BOUT_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1
    elif execution_profile_id == SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID:
        track_authority_profile_id = (
            TRACK_MOTION_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        )
        eye_authority_profile_id = (
            EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        )
        tail_authority_profile_id = (
            TAIL_KINEMATICS_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        )
        bout_authority_profile_id = (
            SWIM_BOUT_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        )
    else:  # pragma: no cover - report admission is the closed profile gate
        _fail(f"Unsupported core execution profile {execution_profile_id!r}.")
    track = bind_kinematics_samples_source(
        root,
        zarr_path=source_path,
        expected_recording_id=expected_recording_id,
        track_kinematics_run=runs["track_kinematics"]["run_name"],
        track_scope="offline",
        source_surface_profile_id=(
            KINEMATICS_SOURCE_SURFACE_PROFILE_ID
            if selected_export_profile_id == CORE_BEHAVIOR_EXPORT_PROFILE_ID_V1
            else CORE_MOTION_SOURCE_SURFACE_PROFILE_ID
        ),
        authority_profile_id=track_authority_profile_id,
    )
    if track.binding["run_path"] != runs["track_kinematics"]["run_path"]:
        _fail("Strict track binder resolved another execution-report run.")
    eye = bind_eye_trace_source(
        root,
        zarr_path=source_path,
        expected_recording_id=expected_recording_id,
        eye_angle_run=runs["eye_angles"]["run_name"],
        authority_profile_id=eye_authority_profile_id,
    )
    if eye["run_path"] != runs["eye_angles"]["run_path"]:
        _fail("Strict eye binder resolved another execution-report run.")
    tail = bind_tail_trace_sources(
        root,
        zarr_path=source_path,
        tail_kinematics_run=runs["tail_kinematics"]["run_name"],
        subject_shape_run=runs["subject_shape"]["run_name"],
        track_kinematics_run=runs["track_kinematics"]["run_name"],
        track_scope="offline",
        prebound_track_source=track,
        tail_authority_profile_id=tail_authority_profile_id,
        track_authority_profile_id=track_authority_profile_id,
    )
    if tail.binding["tail_run_path"] != runs["tail_kinematics"]["run_path"]:
        _fail("Strict tail binder resolved another execution-report run.")
    shape_publication = tail.subject_shape_publication
    if shape_publication is None:  # pragma: no cover - maintained binder invariant
        _fail("Tail binder did not retain its strict subject-shape authority.")
    if shape_publication.run_path != runs["subject_shape"]["run_path"]:
        _fail("Strict subject-shape binder resolved another execution-report run.")
    shape_binding = build_subject_body_frame_source_binding(shape_publication)
    track_ids = [int(item["track_id"]) for item in track.binding["tracks"]]
    if len(track_ids) != 1:
        _fail(
            "Core-behavior report v3 names one swim-bout run and therefore requires "
            "exactly one track; a multi-track report needs an explicit run map."
        )
    bouts = bind_activity_spatial_sources(
        root,
        zarr_path=source_path,
        recording_id=expected_recording_id,
        track_kinematics_run=runs["track_kinematics"]["run_name"],
        track_scope="offline",
        swim_bout_runs_by_track={track_ids[0]: runs["swim_bouts"]["run_name"]},
        prebound_track_source=track,
        track_authority_profile_id=track_authority_profile_id,
        swim_bout_authority_profile_id=bout_authority_profile_id,
    )
    bout_binding = bouts.bout_sources[track_ids[0]].binding
    if bout_binding["run_path"] != runs["swim_bouts"]["run_path"]:
        _fail("Strict swim-bout binder resolved another execution-report run.")
    if (
        tail.binding["track_source_binding"] != track.binding
        or bouts.track_source.binding != track.binding
    ):
        _fail("Tail or bout source binds another track-kinematics authority.")

    join = _join_authority(
        acquisition=acquisition,
        track=track,
        eye=eye,
        shape=shape_binding,
    )
    join_sha = str(join["payload_sha256"])
    try:
        temporal_policy = TemporalPolicy.from_mapping(
            _mapping(report["temporal_policy"], field_name="temporal_policy")
        )
    except ValueError as exc:  # pragma: no cover - admission validates first
        _fail(f"Core-behavior report temporal policy is invalid: {exc}")
    source_sample_rate_hz = float(track.binding["source_sample_rate_hz"])
    requested_rate = temporal_policy.kinematics_export_rate_hz(
        source_sample_rate_hz=source_sample_rate_hz
    )
    if selected_export_profile_id == CORE_BEHAVIOR_EXPORT_PROFILE_ID_V1:
        kinematics_profile_id = "kinematics_samples_v1"
        kinematics_projection = kinematics_projection_contract(
            source_sample_rate_hz=source_sample_rate_hz,
            requested_sample_rate_hz=requested_rate,
        )
    else:
        kinematics_profile_id = CORE_MOTION_PROJECTION_PROFILE_ID
        kinematics_projection = core_motion_projection_contract(
            source_sample_rate_hz=source_sample_rate_hz,
            requested_sample_rate_hz=requested_rate,
            arrow_schema_sha256=KINEMATICS_SAMPLES.payload_sha256,
        )
    capability_bindings: dict[str, Mapping[str, Any]] = {
        CROSS_GRAIN_JOIN_AUTHORITY: join,
        KINEMATICS_SAMPLES_CAPABILITY: _capability_binding(
            profile_id=kinematics_profile_id,
            source_binding=track.binding,
            projection_contract=kinematics_projection,
            join_authority_sha256=join_sha,
        ),
        SUBJECT_BODY_FRAME_CAPABILITY: _capability_binding(
            profile_id=SUBJECT_BODY_FRAME_SOURCE_PROFILE_ID,
            source_binding=shape_binding,
            projection_contract=subject_body_frame_projection_contract(),
            join_authority_sha256=join_sha,
        ),
        EYE_TRACE_CAPABILITY: _capability_binding(
            profile_id=(
                EYE_TRACE_SAMPLES_SOURCE_PROFILE_ID_V2
                if selected_export_profile_id == EYE_MEDIAN_EXPORT_PROFILE_ID
                else "eye_trace_samples_v1"
            ),
            source_binding=eye,
            projection_contract=eye_trace_projection_contract(),
            join_authority_sha256=join_sha,
        ),
        TAIL_TRACE_CAPABILITY: _capability_binding(
            profile_id="tail_trace_samples_v1",
            source_binding=tail.binding,
            projection_contract=tail_trace_projection_contract(),
            join_authority_sha256=join_sha,
        ),
        CANONICAL_SWIM_BOUTS_CAPABILITY: _capability_binding(
            profile_id="canonical_swim_bouts_v1",
            source_binding=bout_binding,
            projection_contract=canonical_swim_bout_projection_contract(),
            join_authority_sha256=join_sha,
        ),
    }
    authority_roster = build_core_authority_roster(
        recording_id=expected_recording_id,
        analysis_zarr=source_path,
        execution_report_binding=binding,
        capability_bindings=capability_bindings,
    )
    bout_identity = core_roster_bout_identity(
        authority_roster,
        bout_source=bouts.bout_sources[track_ids[0]],
        track_binding=track.binding,
    )
    bout_kinematics: BoundBoutKinematicsMetricsSource | None = None
    if selected_export_profile_id in _BOUT_KINEMATICS_PROFILE_IDS:
        bout_run = runs["bout_kinematics"]
        bout_kinematics = bind_bout_kinematics_metrics_source(
            root,
            run_name=bout_run["run_name"],
            run_path=bout_run["run_path"],
            zarr_path=source_path,
            track_binding=track.binding,
            bout_binding=bout_binding,
            eye_binding=eye,
            canonical_bouts=bouts.bout_sources[track_ids[0]].events.bouts,
            require_selector_eligible=(
                execution_profile_id == PRODUCTION_EXECUTION_PROFILE_ID
            ),
        )
        capability_bindings[BOUT_KINEMATICS_CAPABILITY] = _capability_binding(
            profile_id="bout_kinematics_metrics_v1",
            source_binding=bout_kinematics.binding,
            projection_contract=bout_kinematics_projection_contract(),
            join_authority_sha256=join_sha,
        )
    acquisition_frame_clock: BoundValidatedBehaviorFrameClock | None = None
    if selected_export_profile_id in _FRAME_CLOCK_PROFILE_IDS:
        acquisition_frame_clock = bind_validated_behavior_frame_clock(
            root,
            analysis_zarr=source_path,
            expected_recording_id=expected_recording_id,
            acquisition=acquisition,
        )
        capability_bindings[ACQUISITION_FRAME_CLOCK_CAPABILITY] = _capability_binding(
            profile_id="acquisition_frame_clock_export_v1",
            source_binding=acquisition_frame_clock.source_binding,
            projection_contract=acquisition_frame_clock.projection_contract,
            join_authority_sha256=join_sha,
        )
    return BoundCoreBehaviorCohortSources(
        report_path=Path(report_path).expanduser().resolve(),
        report_binding=binding,
        report=report,
        root=root,
        acquisition=acquisition,
        track=track,
        eye=eye,
        subject_shape=shape_publication,
        subject_shape_binding=shape_binding,
        tail=tail,
        bouts=bouts,
        join_authority=join,
        capability_bindings=capability_bindings,
        core_authority_roster=authority_roster,
        bout_authority_identity=bout_identity,
        bout_kinematics=bout_kinematics,
        acquisition_frame_clock=acquisition_frame_clock,
    )


def _complete_member(
    report_path: str | Path,
    *,
    membership_member: Mapping[str, Any],
    export_profile_id: str,
) -> dict[str, Any]:
    receipts = list(membership_member["admission_receipts"])
    if (
        len(receipts) != 1
        or receipts[0]["role"] not in CORE_BEHAVIOR_EXECUTION_ADMISSION_ROLES
    ):
        _fail("Core-behavior bundle requires one execution-report admission receipt.")
    bound = bind_core_behavior_cohort_sources(
        report_path,
        expected_analysis_zarr=membership_member["analysis_zarr"],
        expected_recording_id=membership_member["recording_id"],
        export_profile_id=export_profile_id,
    )
    if _plain(bound.report_binding) != _plain(receipts[0]):
        _fail("Core-behavior bundle path differs from its admission receipt.")
    capabilities = {
        key: {
            "state": "complete",
            "reason_code": None,
            "detail": None,
            "binding": _plain(bound.capability_bindings[key]),
        }
        for key in _capability_keys(export_profile_id)
    }
    inventory = {
        "execution_report": _plain(bound.report_binding),
        "capability_bindings": _plain(bound.capability_bindings),
    }
    return {
        "recording_id": membership_member["recording_id"],
        "bundle_state": "complete",
        "reason_code": None,
        "bundle": {
            "adapter_id": CORE_BEHAVIOR_BUNDLE_ADAPTER_ID,
            "path": str(bound.report_path),
            "file_sha256": bound.report_binding["file_sha256"],
            "record_sha256": bound.report["record_sha256"],
            "schema_id": CORE_BEHAVIOR_EXECUTION_SCHEMA_ID,
            "schema_version": CORE_BEHAVIOR_EXECUTION_SCHEMA_VERSION,
            "method_id": CORE_BEHAVIOR_BUNDLE_METHOD_ID,
            "status": CORE_BEHAVIOR_BUNDLE_STATUS,
            "receipt_bindings": [_plain(bound.report_binding)],
            "binding_inventory_sha256": canonical_json_sha256(inventory),
        },
        "capabilities": capabilities,
    }


def _nonadmitted_member(
    member: Mapping[str, Any], *, export_profile_id: str
) -> dict[str, Any]:
    state = str(member["membership_state"])
    if state == "admitted":
        _fail("Admitted core-behavior members require one complete report.")
    if state == "invalid":
        capability_state = "invalid"
        reason = "invalid_source_authority"
    elif state == "excluded":
        capability_state = "inapplicable"
        reason = "member_not_admitted"
    else:
        capability_state = "unavailable"
        reason = "blocked_by_unavailable_membership"
    return {
        "recording_id": member["recording_id"],
        "bundle_state": state,
        "reason_code": member["reason_code"],
        "bundle": None,
        "capabilities": {
            key: {
                "state": capability_state,
                "reason_code": reason,
                "detail": member["disposition_evidence"]["detail"],
                "binding": None,
            }
            for key in _capability_keys(export_profile_id)
        },
    }


def _bundle_profile(
    capability_contract: Mapping[str, Any],
    *,
    export_profile_id: str,
) -> dict[str, Any]:
    return {
        "adapter_id": CORE_BEHAVIOR_BUNDLE_ADAPTER_ID,
        "bundle_schema_id": CORE_BEHAVIOR_EXECUTION_SCHEMA_ID,
        "bundle_schema_version": CORE_BEHAVIOR_EXECUTION_SCHEMA_VERSION,
        "bundle_method_id": CORE_BEHAVIOR_BUNDLE_METHOD_ID,
        "bundle_status": CORE_BEHAVIOR_BUNDLE_STATUS,
        "capability_contract_sha256": capability_contract["record_sha256"],
        "export_profile_id": _require_export_profile_id(export_profile_id),
        "publication_surface": "validated_behavior/v1",
        "join_authority_profile": "cross_grain_join_authority_v1",
    }


def build_bundle_set_from_core_behavior_execution_reports(
    *,
    bundle_set_id: str,
    membership: Mapping[str, Any],
    membership_path: str | Path,
    report_paths_by_recording: Mapping[str, str | Path],
    bundle_root: str | Path,
    palette_commit: str,
    created_at_utc: str,
    export_profile_id: str = CORE_BEHAVIOR_EXPORT_PROFILE_ID,
) -> dict[str, Any]:
    """Adapt completed execution reports into the generic bundle-set schema."""

    validated_membership = validate_membership_current_sources(membership)
    membership_file = Path(membership_path).expanduser().resolve()
    if not membership_file.is_file():
        raise FileNotFoundError(
            f"Membership manifest does not exist: {membership_file}"
        )
    admitted = {
        member["recording_id"]
        for member in validated_membership["members"]
        if member["membership_state"] == "admitted"
    }
    if set(report_paths_by_recording) != admitted:
        _fail("Report paths must name every and only admitted membership record.")
    selected_export_profile_id = _require_export_profile_id(export_profile_id)
    members = [
        (
            _complete_member(
                report_paths_by_recording[member["recording_id"]],
                membership_member=member,
                export_profile_id=selected_export_profile_id,
            )
            if member["membership_state"] == "admitted"
            else _nonadmitted_member(
                member, export_profile_id=selected_export_profile_id
            )
        )
        for member in validated_membership["members"]
    ]
    contract = core_behavior_capability_contract(selected_export_profile_id)
    return build_validated_behavior_bundle_set(
        bundle_set_id=bundle_set_id,
        membership=validated_membership,
        membership_path=membership_file,
        membership_file_sha256=sha256_file(membership_file),
        bundle_root=bundle_root,
        bundle_profile=_bundle_profile(
            contract,
            export_profile_id=selected_export_profile_id,
        ),
        capability_contract=contract,
        members=members,
        palette_commit=palette_commit,
        created_at_utc=created_at_utc,
    )


def core_authority_roster_from_bundle_set_member(
    bundle_set: Mapping[str, Any],
    member: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Recover one sealed roster from an already-validated core bundle member.

    This is static capability admission: it consumes only the generic sealed
    bundle-set records and does not reopen scientific arrays. Dynamic execution
    must pass the result to the shared roster resolver before a dependent node
    can write scratch state.
    """

    source = _mapping(bundle_set, field_name="core bundle set")
    profile = _mapping(source.get("bundle_profile"), field_name="bundle profile")
    contract = core_behavior_capability_contract(CORE_BEHAVIOR_EXPORT_PROFILE_ID)
    if _plain(profile) != _bundle_profile(
        contract,
        export_profile_id=CORE_BEHAVIOR_EXPORT_PROFILE_ID,
    ) or _plain(source.get("capability_contract")) != _plain(contract):
        _fail("Bundle set is not the installed full-rate core-behavior profile.")

    item = _mapping(member, field_name="core bundle-set member")
    if item.get("bundle_state") != "complete" or item.get("reason_code") is not None:
        _fail("A paradigm dependency requires one complete core bundle member.")
    bundle = _mapping(item.get("bundle"), field_name="core member bundle")
    receipts = list(bundle.get("receipt_bindings") or ())
    if (
        len(receipts) != 1
        or receipts[0].get("role") not in CORE_BEHAVIOR_EXECUTION_ADMISSION_ROLES
    ):
        _fail("Core member lacks one exact execution-report admission receipt.")
    capabilities = _mapping(
        item.get("capabilities"),
        field_name="core member capabilities",
    )
    if set(capabilities) != set(CORE_BEHAVIOR_CAPABILITY_KEYS):
        _fail("Core member capability roster is not closed.")
    bindings: dict[str, Mapping[str, Any]] = {}
    for capability in CORE_BEHAVIOR_CAPABILITY_KEYS:
        record = _mapping(
            capabilities[capability],
            field_name=f"core capability {capability}",
        )
        if (
            record.get("state") != "complete"
            or record.get("reason_code") is not None
            or record.get("detail") is not None
            or not isinstance(record.get("binding"), Mapping)
        ):
            _fail(f"Core capability {capability!r} is not completely admitted.")
        bindings[capability] = record["binding"]
    inventory = {
        "execution_report": _plain(receipts[0]),
        "capability_bindings": _plain(bindings),
    }
    if canonical_json_sha256(inventory) != bundle.get("binding_inventory_sha256"):
        _fail("Core member binding inventory digest is stale.")
    return build_core_authority_roster(
        recording_id=str(item["recording_id"]),
        analysis_zarr=str(item["analysis_zarr"]),
        execution_report_binding=receipts[0],
        capability_bindings=bindings,
    )


def validate_core_behavior_bundle_set_current_sources(
    value: object,
    *,
    membership: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Re-open every exact report-selected source and compare all bindings."""

    validated_membership = validate_membership_current_sources(membership)
    bundle_set = validate_validated_behavior_bundle_set(
        value,
        membership=validated_membership,
    )
    bundle_profile = _mapping(bundle_set["bundle_profile"], field_name="bundle_profile")
    export_profile_id = _require_export_profile_id(
        bundle_profile.get("export_profile_id")
    )
    contract = core_behavior_capability_contract(export_profile_id)
    if _plain(bundle_profile) != _bundle_profile(
        contract,
        export_profile_id=export_profile_id,
    ):
        _fail("Bundle set is not the installed core-behavior report profile.")
    if _plain(bundle_set["capability_contract"]) != _plain(contract):
        _fail("Core-behavior bundle set uses another capability contract.")
    members_by_id = {
        member["recording_id"]: member for member in validated_membership["members"]
    }
    for item in bundle_set["members"]:
        if item["bundle_state"] != "complete":
            continue
        rebuilt = _complete_member(
            item["bundle"]["path"],
            membership_member=members_by_id[item["recording_id"]],
            export_profile_id=export_profile_id,
        )
        if _plain(rebuilt["bundle"]) != _plain(item["bundle"]) or _plain(
            rebuilt["capabilities"]
        ) != _plain(item["capabilities"]):
            _fail("Current core-behavior sources differ from their bundle binding.")
    return bundle_set


__all__ = [
    "CANONICAL_SWIM_BOUTS_CAPABILITY",
    "CORE_BEHAVIOR_BUNDLE_ADAPTER_ID",
    "CORE_BEHAVIOR_CAPABILITY_KEYS",
    "CORE_BEHAVIOR_EXPORT_PROFILE_ID",
    "CORE_BEHAVIOR_EXPORT_PROFILE_ID_V1",
    "CROSS_GRAIN_JOIN_AUTHORITY",
    "CoreBehaviorCohortAdapterError",
    "EYE_TRACE_CAPABILITY",
    "KINEMATICS_SAMPLES_CAPABILITY",
    "SUBJECT_BODY_FRAME_CAPABILITY",
    "SUPPORTED_CORE_BEHAVIOR_EXPORT_PROFILE_IDS",
    "TAIL_TRACE_CAPABILITY",
    "BoundCoreBehaviorCohortSources",
    "BOUT_KINEMATICS_EXPORT_PROFILE_ID",
    "FRAME_CLOCK_EXPORT_PROFILE_ID",
    "EYE_MEDIAN_EXPORT_PROFILE_ID",
    "bind_core_behavior_cohort_sources",
    "build_bundle_set_from_core_behavior_execution_reports",
    "canonical_swim_bout_projection_contract",
    "bout_kinematics_projection_contract",
    "core_behavior_capability_contract",
    "core_authority_roster_from_bundle_set_member",
    "subject_body_frame_projection_contract",
    "validate_core_behavior_bundle_set_current_sources",
]
