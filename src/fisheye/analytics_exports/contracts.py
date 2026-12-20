"""Version-3 table contracts for Palette analytics exports.

Table names describe analysis semantics and grain. Protocol/cohort identity is
metadata and never part of a table name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


EXPORT_SCHEMA_ID = "palette.analytics_export"
EXPORT_SCHEMA_VERSION_V2 = 2
EXPORT_SCHEMA_VERSION = 3
SUPPORTED_EXPORT_SCHEMA_VERSIONS = (EXPORT_SCHEMA_VERSION_V2, EXPORT_SCHEMA_VERSION)
TABLE_CONTRACT_VERSION = 1

RECORDING_SUMMARY_TABLE = "recording_summary"
STIMULUS_STEPS_TABLE = "stimulus_steps"
STIMULUS_STEP_SUMMARY_TABLE = "stimulus_step_summary"
STIMULUS_RESPONSE_TABLE = "stimulus_response_per_fish_step"
SWIM_BOUT_METRICS_TABLE = "swim_bout_metrics"
BOUT_KINEMATICS_METRICS_TABLE = "bout_kinematics_metrics"
POSITION_OCCUPANCY_HISTOGRAM_TABLE = "position_occupancy_histogram_2d"
BASELINE_BEHAVIOR_SUMMARY_TABLE = "baseline_behavior_summary"
BASELINE_BEHAVIOR_TIME_BINS_TABLE = "baseline_behavior_time_bins"
BASELINE_KINEMATIC_SAMPLES_TABLE = "baseline_kinematic_samples"
KINEMATICS_SAMPLES_TABLE = "kinematics_samples"
ACTIVITY_SPATIAL_TIME_BINS_TABLE = "activity_spatial_time_bins"
EYE_TRACE_SAMPLES_TABLE = "eye_trace_samples"
TAIL_TRACE_SAMPLES_TABLE = "tail_trace_samples"

CHASER_SPATIAL_TABLE = "chaser_epoch_spatial_occupancy_zones"
CHASER_DISTANCE_SUMMARY_TABLE = "chaser_epoch_distance_summary"
CHASER_EPOCH_BEHAVIOR_TABLE = "chaser_epoch_behavior_summary"
CHASER_BOUT_EVENTS_TABLE = "chaser_epoch_bout_events"
CHASER_BOUT_HISTOGRAM_TABLE = "chaser_epoch_bout_histogram"
CHASER_IBI_HISTOGRAM_TABLE = "chaser_epoch_inter_bout_interval_histogram"
CHASER_CENTER_DISTANCE_HISTOGRAM_TABLE = "chaser_epoch_center_distance_histogram"
CHASER_SPEED_DISTANCE_TABLE = "chaser_speed_distance_bins"
CHASER_DISTANCE_HISTOGRAM_TABLE = "chaser_epoch_distance_histogram"
CHASER_QUADRANT_OCCUPANCY_SUMMARY_TABLE = "chaser_quadrant_occupancy_summary"
CHASER_QUADRANT_OCCUPANCY_CHASER_PHASE_TABLE = "chaser_quadrant_occupancy_chaser_phase"
CHASER_QUADRANT_OCCUPANCY_DENSITY_TABLE = "chaser_quadrant_occupancy_density"
CHASER_NEAR_FIELD_OCCUPANCY_SUMMARY_TABLE = "chaser_near_field_occupancy_summary"
CHASER_NEAR_FIELD_OCCUPANCY_CHASER_PHASE_TABLE = (
    "chaser_near_field_occupancy_chaser_phase"
)
CHASER_NEAR_FIELD_OCCUPANCY_RADIAL_DENSITY_TABLE = (
    "chaser_near_field_occupancy_radial_density"
)
CHASER_NEAR_FIELD_OCCUPANCY_DISTANCE_CDF_TABLE = (
    "chaser_near_field_occupancy_distance_cdf"
)
CHASER_EGOCENTRIC_SUMMARY_TABLE = "chaser_egocentric_epoch_summary"
CHASER_EGOCENTRIC_HISTOGRAM_TABLE = "chaser_egocentric_distance_bearing_histogram"

STATISTICS_TABLE = "group_statistical_summary"
DESCRIPTIVE_TABLE = "group_descriptive_summary"

BASELINE_TABLES = (
    BASELINE_BEHAVIOR_SUMMARY_TABLE,
    BASELINE_BEHAVIOR_TIME_BINS_TABLE,
    BASELINE_KINEMATIC_SAMPLES_TABLE,
)

CHASER_TABLES = (
    POSITION_OCCUPANCY_HISTOGRAM_TABLE,
    CHASER_SPATIAL_TABLE,
    CHASER_DISTANCE_SUMMARY_TABLE,
    CHASER_EPOCH_BEHAVIOR_TABLE,
    CHASER_BOUT_EVENTS_TABLE,
    CHASER_BOUT_HISTOGRAM_TABLE,
    CHASER_IBI_HISTOGRAM_TABLE,
    CHASER_CENTER_DISTANCE_HISTOGRAM_TABLE,
    CHASER_SPEED_DISTANCE_TABLE,
    CHASER_DISTANCE_HISTOGRAM_TABLE,
    CHASER_QUADRANT_OCCUPANCY_SUMMARY_TABLE,
    CHASER_QUADRANT_OCCUPANCY_CHASER_PHASE_TABLE,
    CHASER_QUADRANT_OCCUPANCY_DENSITY_TABLE,
    CHASER_NEAR_FIELD_OCCUPANCY_SUMMARY_TABLE,
    CHASER_NEAR_FIELD_OCCUPANCY_CHASER_PHASE_TABLE,
    CHASER_NEAR_FIELD_OCCUPANCY_RADIAL_DENSITY_TABLE,
    CHASER_NEAR_FIELD_OCCUPANCY_DISTANCE_CDF_TABLE,
    CHASER_EGOCENTRIC_SUMMARY_TABLE,
    CHASER_EGOCENTRIC_HISTOGRAM_TABLE,
)

REGISTRY_IDENTITY_TABLES = frozenset((*BASELINE_TABLES, *CHASER_TABLES))


@dataclass(frozen=True)
class TableContract:
    """Minimum machine-checkable semantics for one exported table."""

    table_name: str
    grain: str
    primary_key: tuple[str, ...]
    required_columns: tuple[str, ...]
    units: Mapping[str, str]
    contract_version: int = TABLE_CONTRACT_VERSION

    @property
    def contract_id(self) -> str:
        return f"palette.analytics.table.{self.table_name}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "contract_version": self.contract_version,
            "table_name": self.table_name,
            "grain": self.grain,
            "primary_key": list(self.primary_key),
            "required_columns": list(self.required_columns),
            "units": dict(self.units),
        }


def _contract(
    table_name: str,
    grain: str,
    primary_key: Sequence[str],
    required_columns: Sequence[str],
    units: Mapping[str, str] | None = None,
    *,
    contract_version: int = TABLE_CONTRACT_VERSION,
) -> TableContract:
    base = ("export_schema_version", "table_name", *primary_key)
    identity_columns = (
        ("acquisition_batch_id", "subject_id")
        if table_name in REGISTRY_IDENTITY_TABLES
        else ()
    )
    return TableContract(
        table_name=table_name,
        grain=grain,
        primary_key=tuple(primary_key),
        required_columns=tuple(
            dict.fromkeys((*base, *identity_columns, *required_columns))
        ),
        units=dict(units or {}),
        contract_version=(
            max(2, contract_version)
            if table_name in REGISTRY_IDENTITY_TABLES
            else contract_version
        ),
    )


TABLE_CONTRACTS: dict[str, TableContract] = {
    RECORDING_SUMMARY_TABLE: _contract(
        RECORDING_SUMMARY_TABLE,
        "recording",
        ("recording_id",),
        ("recording_id",),
    ),
    STIMULUS_STEPS_TABLE: _contract(
        STIMULUS_STEPS_TABLE,
        "recording_x_stimulus_step",
        ("recording_id", "step_index"),
        ("step_index",),
    ),
    STIMULUS_STEP_SUMMARY_TABLE: _contract(
        STIMULUS_STEP_SUMMARY_TABLE,
        "recording_x_fish_x_stimulus_step_summary",
        ("recording_id", "fish_id", "step_index"),
        ("fish_id", "step_index"),
    ),
    STIMULUS_RESPONSE_TABLE: _contract(
        STIMULUS_RESPONSE_TABLE,
        "recording_x_fish_x_stimulus_step",
        ("recording_id", "fish_id", "step_index"),
        ("fish_id", "step_index"),
    ),
    SWIM_BOUT_METRICS_TABLE: _contract(
        SWIM_BOUT_METRICS_TABLE,
        "recording_x_swim_bout",
        ("recording_id", "bout_id"),
        ("bout_id",),
    ),
    BOUT_KINEMATICS_METRICS_TABLE: _contract(
        BOUT_KINEMATICS_METRICS_TABLE,
        "recording_x_swim_bout_x_measurement_level",
        ("recording_id", "bout_id", "measurement_level"),
        ("bout_id", "measurement_level"),
        contract_version=2,
    ),
    POSITION_OCCUPANCY_HISTOGRAM_TABLE: _contract(
        POSITION_OCCUPANCY_HISTOGRAM_TABLE,
        "recording_x_epoch_x_y_bin_x_x_bin",
        ("recording_id", "window_id", "y_bin_index", "x_bin_index"),
        (
            "window_id",
            "window_label",
            "y_bin_index",
            "x_bin_index",
            "hist_count",
            "x_bin_left_fraction",
            "x_bin_right_fraction",
            "y_bin_left_fraction",
            "y_bin_right_fraction",
            "coordinate_frame",
            "coordinate_origin",
            "normalized_grid_id",
            "normalized_grid_uniform",
            "x_bin_count",
            "y_bin_count",
            "sparse_zero_bins_omitted",
        ),
        {
            "x_bin_left_px": "px",
            "x_bin_right_px": "px",
            "y_bin_left_px": "px",
            "y_bin_right_px": "px",
            "x_bin_left_fraction": "arena_width_fraction",
            "x_bin_right_fraction": "arena_width_fraction",
            "y_bin_left_fraction": "arena_height_fraction",
            "y_bin_right_fraction": "arena_height_fraction",
        },
    ),
    BASELINE_BEHAVIOR_SUMMARY_TABLE: _contract(
        BASELINE_BEHAVIOR_SUMMARY_TABLE,
        "recording_x_track_x_baseline_window",
        ("recording_id", "track_id", "baseline_window_id"),
        (
            "track_id",
            "baseline_window_id",
            "baseline_window_label",
            "start_frame",
            "end_frame",
            "duration_s",
            "valid_frame_count",
            "tracking_dropout_fraction",
            "mean_speed_mm_s",
            "total_path_mm",
            "bout_count",
            "bout_rate_per_min",
            "wall_fraction",
            "mean_center_distance_norm",
            "spatial_entropy_normalized",
            "quadrant_entropy_normalized",
            "spatial_grid_size",
            "coordinate_frame",
            "coordinate_origin",
        ),
        {
            "duration_s": "s",
            "mean_speed_mm_s": "mm/s",
            "median_speed_mm_s": "mm/s",
            "p95_speed_mm_s": "mm/s",
            "total_path_mm": "mm",
            "arena_radius_mm": "mm",
            "wall_band_mm": "mm",
            "mean_distance_from_arena_center_mm": "mm",
            "median_distance_from_arena_center_mm": "mm",
        },
    ),
    BASELINE_BEHAVIOR_TIME_BINS_TABLE: _contract(
        BASELINE_BEHAVIOR_TIME_BINS_TABLE,
        "recording_x_track_x_baseline_window_x_time_bin",
        ("recording_id", "track_id", "baseline_window_id", "time_bin_index"),
        (
            "track_id",
            "baseline_window_id",
            "baseline_window_label",
            "time_bin_index",
            "relative_start_s",
            "relative_end_s",
            "time_bin_duration_s",
            "source_start_frame",
            "source_end_frame",
            "valid_position_fraction",
            "mean_speed_mm_s",
            "distance_travelled_mm",
            "wall_fraction",
            "mean_center_distance_mm",
            "representative_x_mm",
            "representative_y_mm",
            "bout_count",
            "coordinate_frame",
            "coordinate_origin",
            "time_bin_policy",
        ),
        {
            "relative_start_s": "s",
            "relative_end_s": "s",
            "time_bin_duration_s": "s",
            "mean_speed_mm_s": "mm/s",
            "median_speed_mm_s": "mm/s",
            "p95_speed_mm_s": "mm/s",
            "distance_travelled_mm": "mm",
            "mean_center_distance_mm": "mm",
            "representative_x_mm": "mm",
            "representative_y_mm": "mm",
        },
    ),
    BASELINE_KINEMATIC_SAMPLES_TABLE: _contract(
        BASELINE_KINEMATIC_SAMPLES_TABLE,
        "recording_x_track_x_baseline_window_x_kinematic_sample",
        ("recording_id", "track_id", "baseline_window_id", "source_sample_index"),
        (
            "track_id",
            "baseline_window_id",
            "baseline_window_label",
            "source_sample_index",
            "source_frame",
            "source_time_s",
            "relative_time_s",
            "x_arena_mm",
            "y_arena_mm",
            "speed_mm_s",
            "heading_deg",
            "frame_path_distance_mm",
            "center_distance_mm",
            "position_valid",
            "sample_valid",
            "sampling_policy",
            "sampling_stride_frames",
            "source_sample_rate_hz",
            "effective_sample_rate_hz",
            "coordinate_frame",
            "coordinate_origin",
        ),
        {
            "source_time_s": "s",
            "relative_time_s": "s",
            "x_arena_mm": "mm",
            "y_arena_mm": "mm",
            "speed_mm_s": "mm/s",
            "heading_deg": "deg",
            "frame_path_distance_mm": "mm",
            "center_distance_mm": "mm",
            "source_sample_rate_hz": "Hz",
            "nominal_sample_rate_hz": "Hz",
            "effective_sample_rate_hz": "Hz",
        },
    ),
    KINEMATICS_SAMPLES_TABLE: _contract(
        KINEMATICS_SAMPLES_TABLE,
        "recording_x_track_kinematics_run_x_track_x_sampled_acquisition_frame",
        (
            "recording_id",
            "source_track_kinematics_scope",
            "source_track_kinematics_run",
            "track_id",
            "source_acquisition_frame_index",
        ),
        (
            "source_track_kinematics_path",
            "source_track_motion_manifest_sha256",
            "source_binding_sha256",
            "projection_contract_sha256",
            "source_speed_level",
            "source_sample_rate_hz",
            "requested_sample_rate_hz",
            "sampling_stride_frames",
            "nominal_sample_rate_hz",
            "sampling_policy",
            "position_coordinate_space",
            "position_coordinate_descriptor_sha256",
            "physical_authority_sha256",
            "track_sample_index",
            "time_seconds",
            "source_row_index",
            "source_instance_key_valid",
            "source_instance_key",
            "detection_source",
            "position_x_mm",
            "position_y_mm",
            "speed_mm_s",
            "frame_path_distance_mm",
            "motion_heading_degrees",
            "smoothed_motion_heading_degrees",
            "smoothed_angular_velocity_deg_s",
            "source_observed",
            "sample_observed",
            "position_finite",
            "heading_usable",
            "sample_valid",
            "transition_valid",
            "sample_reason_code",
            "transition_reason_code",
        ),
        {
            "source_sample_rate_hz": "Hz",
            "requested_sample_rate_hz": "Hz",
            "nominal_sample_rate_hz": "Hz",
            "time_seconds": "s",
            "position_x_mm": "mm",
            "position_y_mm": "mm",
            "speed_mm_s": "mm/s",
            "frame_path_distance_mm": "mm",
            "motion_heading_degrees": "deg",
            "smoothed_motion_heading_degrees": "deg",
            "smoothed_angular_velocity_deg_s": "deg/s",
        },
    ),
    ACTIVITY_SPATIAL_TIME_BINS_TABLE: _contract(
        ACTIVITY_SPATIAL_TIME_BINS_TABLE,
        "recording_x_track_motion_run_x_swim_bout_run_x_track_x_global_time_bin",
        (
            "recording_id",
            "source_track_kinematics_scope",
            "source_track_kinematics_run",
            "source_swim_bout_run",
            "track_id",
            "time_bin_index",
        ),
        (
            "source_track_motion_manifest_sha256",
            "source_track_binding_sha256",
            "source_swim_bout_manifest_sha256",
            "source_swim_bout_binding_sha256",
            "source_swim_bout_candidate_id",
            "source_swim_bout_signal_id",
            "source_speed_level",
            "source_sample_rate_hz",
            "requested_bin_size_s",
            "bin_size_frames",
            "effective_bin_size_s",
            "binning_policy",
            "position_coordinate_space",
            "position_coordinate_descriptor_sha256",
            "physical_authority_sha256",
            "start_acquisition_frame_index",
            "end_acquisition_frame_index_exclusive",
            "start_time_seconds",
            "end_time_seconds",
            "bin_duration_seconds",
            "expected_track_frame_count",
            "source_sample_count",
            "source_observed_count",
            "source_observed_fraction",
            "sample_valid_count",
            "sample_valid_fraction",
            "position_valid_count",
            "position_valid_fraction",
            "transition_valid_count",
            "transition_valid_fraction",
            "mean_position_x_mm",
            "mean_position_y_mm",
            "std_position_x_mm",
            "std_position_y_mm",
            "covariance_xy_mm2",
            "min_position_x_mm",
            "max_position_x_mm",
            "min_position_y_mm",
            "max_position_y_mm",
            "net_displacement_mm",
            "mean_speed_mm_s",
            "median_speed_mm_s",
            "p95_speed_mm_s",
            "path_distance_mm_sum",
            "bout_count_started",
            "bout_duration_s_started_sum",
            "bout_path_length_mm_started_sum",
            "bout_occupied_frame_count",
            "bout_occupancy_fraction",
            "position_metrics_valid",
            "speed_metrics_valid",
            "bout_metrics_valid",
            "bin_valid",
            "bin_reason_code",
        ),
        {
            "source_sample_rate_hz": "Hz",
            "requested_bin_size_s": "s",
            "effective_bin_size_s": "s",
            "start_time_seconds": "s",
            "end_time_seconds": "s",
            "bin_duration_seconds": "s",
            "mean_position_x_mm": "mm",
            "mean_position_y_mm": "mm",
            "std_position_x_mm": "mm",
            "std_position_y_mm": "mm",
            "covariance_xy_mm2": "mm2",
            "min_position_x_mm": "mm",
            "max_position_x_mm": "mm",
            "min_position_y_mm": "mm",
            "max_position_y_mm": "mm",
            "net_displacement_mm": "mm",
            "mean_speed_mm_s": "mm/s",
            "median_speed_mm_s": "mm/s",
            "p95_speed_mm_s": "mm/s",
            "path_distance_mm_sum": "mm",
            "bout_duration_s_started_sum": "s",
            "bout_path_length_mm_started_sum": "mm",
        },
    ),
    EYE_TRACE_SAMPLES_TABLE: _contract(
        EYE_TRACE_SAMPLES_TABLE,
        "recording_x_eye_angle_run_x_camera_frame",
        (
            "recording_id",
            "source_eye_angle_run",
            "source_acquisition_frame_index",
        ),
        (
            "source_eye_angle_run",
            "source_eye_angle_path",
            "source_acquisition_frame_index",
            "time_seconds",
            "left_eye_angle_deg",
            "right_eye_angle_deg",
            "vergence_eye_angle_deg",
            "left_eye_angle_deg_smoothed",
            "right_eye_angle_deg_smoothed",
            "vergence_eye_angle_deg_smoothed",
            "left_gaze_signed_deg",
            "right_gaze_signed_deg",
            "left_gaze_signed_deg_smoothed",
            "right_gaze_signed_deg_smoothed",
            "mean_eye_vergence_gaze_deg",
            "mean_eye_vergence_gaze_deg_smoothed",
            "valid_frame",
            "major_axis_marginal",
            "reason_codes",
            "source_binding_sha256",
            "projection_contract_sha256",
            "left_eye_angle_deg_median",
            "right_eye_angle_deg_median",
            "vergence_eye_angle_deg_median",
            "left_gaze_signed_deg_median",
            "right_gaze_signed_deg_median",
            "mean_eye_vergence_gaze_deg_median",
            "source_eye_angle_median_filter_sha256",
            "source_eye_angle_median_window_ms",
            "source_eye_angle_median_window_frames",
        ),
        {
            "source_acquisition_frame_index": "camera_frame",
            "time_seconds": "s",
            "left_eye_angle_deg": "deg",
            "right_eye_angle_deg": "deg",
            "vergence_eye_angle_deg": "deg",
            "left_eye_angle_deg_smoothed": "deg",
            "right_eye_angle_deg_smoothed": "deg",
            "vergence_eye_angle_deg_smoothed": "deg",
            "left_gaze_signed_deg": "deg",
            "right_gaze_signed_deg": "deg",
            "left_gaze_signed_deg_smoothed": "deg",
            "right_gaze_signed_deg_smoothed": "deg",
            "mean_eye_vergence_gaze_deg": "deg",
            "mean_eye_vergence_gaze_deg_smoothed": "deg",
            "left_eye_angle_deg_median": "deg",
            "right_eye_angle_deg_median": "deg",
            "vergence_eye_angle_deg_median": "deg",
            "left_gaze_signed_deg_median": "deg",
            "right_gaze_signed_deg_median": "deg",
            "mean_eye_vergence_gaze_deg_median": "deg",
            "source_eye_angle_median_window_ms": "ms",
            "source_eye_angle_median_window_frames": "camera_frame",
        },
        contract_version=2,
    ),
    TAIL_TRACE_SAMPLES_TABLE: _contract(
        TAIL_TRACE_SAMPLES_TABLE,
        "recording_x_tail_kinematics_run_x_observation_x_normalized_tail_position",
        (
            "recording_id",
            "source_tail_kinematics_run",
            "source_tail_row_index",
            "tail_sample_index",
        ),
        (
            "source_tail_kinematics_run",
            "source_tail_kinematics_path",
            "source_tail_publication_manifest_sha256",
            "source_subject_shape_run",
            "source_subject_shape_publication_manifest_sha256",
            "source_track_kinematics_scope",
            "source_track_kinematics_run",
            "source_track_motion_manifest_sha256",
            "source_binding_sha256",
            "projection_contract_sha256",
            "source_tail_row_index",
            "track_id",
            "instance_key",
            "source_crop_row_id",
            "source_acquisition_frame_index",
            "time_seconds",
            "tail_sample_index",
            "normalized_tail_position",
            "reference_length_px",
            "body_longitudinal_fraction",
            "body_lateral_fraction",
            "tangent_angle_rad",
            "body_curvature_dimensionless",
            "source_camera_x_px",
            "source_camera_y_px",
            "source_camera_curvature_px_inv",
            "source_tail_row_valid",
            "reference_length_valid",
            "sample_valid",
            "sample_reason_code",
            "source_failure_reason",
        ),
        {
            "source_acquisition_frame_index": "camera_frame",
            "time_seconds": "s",
            "normalized_tail_position": "normalized_tail_arclength",
            "reference_length_px": "px",
            "body_longitudinal_fraction": "tail_lengths",
            "body_lateral_fraction": "tail_lengths",
            "tangent_angle_rad": "rad",
            "body_curvature_dimensionless": "1",
            "source_camera_x_px": "px",
            "source_camera_y_px": "px",
            "source_camera_curvature_px_inv": "px^-1",
        },
    ),
    CHASER_SPATIAL_TABLE: _contract(
        CHASER_SPATIAL_TABLE,
        "recording_x_chaser_epoch_x_spatial_zone",
        ("recording_id", "window_id", "zone_id"),
        ("window_id", "window_label", "zone_id", "frame_count"),
        {"time_s": "s"},
    ),
    CHASER_DISTANCE_SUMMARY_TABLE: _contract(
        CHASER_DISTANCE_SUMMARY_TABLE,
        "recording_x_chaser_epoch_x_chaser",
        ("recording_id", "window_id", "chaser_index"),
        (
            "window_id",
            "window_label",
            "chaser_index",
            "behavior_class",
            "mean_distance_mm",
            "p50_distance_mm",
        ),
        {
            "mean_distance_mm": "mm",
            "min_distance_mm": "mm",
            "p05_distance_mm": "mm",
            "p50_distance_mm": "mm",
            "p95_distance_mm": "mm",
        },
    ),
    CHASER_EPOCH_BEHAVIOR_TABLE: _contract(
        CHASER_EPOCH_BEHAVIOR_TABLE,
        "recording_x_chaser_epoch",
        ("recording_id", "window_id"),
        (
            "window_id",
            "window_label",
            "valid_tracked_frame_count",
            "valid_tracked_duration_s",
            "valid_tracked_duration_source",
            "motion_valid_sample_count",
            "motion_validity_rule",
            "wall_fraction_denominator_count",
            "wall_fraction_denominator",
            "mean_speed_mm_s",
            "total_path_mm",
            "bout_count",
            "bout_rate_per_min",
            "bout_rate_denominator_s",
            "bout_rate_denominator",
            "inter_bout_interval_rate_denominator_s",
            "inter_bout_interval_rate_denominator",
        ),
        {
            "mean_speed_mm_s": "mm/s",
            "total_path_mm": "mm",
            "mean_bout_duration_s": "s",
            "mean_bout_path_length_mm": "mm",
            "mean_inter_bout_interval_s": "s",
            "valid_tracked_duration_s": "s",
            "bout_rate_denominator_s": "s",
            "inter_bout_interval_rate_denominator_s": "s",
        },
    ),
    CHASER_BOUT_EVENTS_TABLE: _contract(
        CHASER_BOUT_EVENTS_TABLE,
        "recording_x_chaser_epoch_x_swim_bout",
        ("recording_id", "window_id", "bout_source_row"),
        (
            "window_id",
            "window_label",
            "bout_source_row",
            "bout_id",
            "bout_start_frame",
            "bout_end_frame",
            "bout_duration_s",
        ),
        {
            "bout_duration_s": "s",
            "bout_path_length_mm": "mm",
            "bout_net_heading_change_deg": "deg",
            "bout_heading_path_deg": "deg",
        },
    ),
    CHASER_BOUT_HISTOGRAM_TABLE: _contract(
        CHASER_BOUT_HISTOGRAM_TABLE,
        "recording_x_chaser_epoch_x_bout_metric_x_bin",
        ("recording_id", "window_id", "metric_name", "bin_index"),
        ("window_id", "metric_name", "bin_index", "hist_count", "units"),
    ),
    CHASER_IBI_HISTOGRAM_TABLE: _contract(
        CHASER_IBI_HISTOGRAM_TABLE,
        "recording_x_chaser_epoch_x_inter_bout_interval_bin",
        ("recording_id", "window_id", "metric_name", "bin_index"),
        ("window_id", "metric_name", "bin_index", "hist_count", "units"),
        {"bin_center": "s", "bin_left": "s", "bin_right": "s"},
    ),
    CHASER_CENTER_DISTANCE_HISTOGRAM_TABLE: _contract(
        CHASER_CENTER_DISTANCE_HISTOGRAM_TABLE,
        "recording_x_chaser_epoch_x_center_distance_bin",
        ("recording_id", "window_id", "bin_index"),
        ("window_id", "bin_index", "hist_count", "bin_center_mm"),
        {"bin_center_mm": "mm", "bin_left_mm": "mm", "bin_right_mm": "mm"},
    ),
    CHASER_SPEED_DISTANCE_TABLE: _contract(
        CHASER_SPEED_DISTANCE_TABLE,
        "recording_x_chaser_epoch_x_chaser_x_distance_bin",
        ("recording_id", "window_id", "chaser_index", "distance_bin_index"),
        (
            "window_id",
            "chaser_index",
            "distance_bin_index",
            "mean_speed_mm_s",
            "speed_sample_count",
        ),
        {"distance_bin_center_mm": "mm", "mean_speed_mm_s": "mm/s"},
    ),
    CHASER_DISTANCE_HISTOGRAM_TABLE: _contract(
        CHASER_DISTANCE_HISTOGRAM_TABLE,
        "recording_x_chaser_epoch_x_chaser_x_distance_bin",
        ("recording_id", "window_id", "chaser_index", "distance_bin_index"),
        ("window_id", "chaser_index", "distance_bin_index", "hist_count"),
        {"bin_center_mm": "mm", "bin_left_mm": "mm", "bin_right_mm": "mm"},
    ),
    CHASER_QUADRANT_OCCUPANCY_SUMMARY_TABLE: _contract(
        CHASER_QUADRANT_OCCUPANCY_SUMMARY_TABLE,
        "recording_x_chaser_quadrant_occupancy_summary",
        ("recording_id",),
        ("chaser_count", "pairwise_role_contrast_policy"),
    ),
    CHASER_QUADRANT_OCCUPANCY_CHASER_PHASE_TABLE: _contract(
        CHASER_QUADRANT_OCCUPANCY_CHASER_PHASE_TABLE,
        "recording_x_cra_phase_x_chaser_object",
        ("recording_id", "phase_axis_index", "object_index"),
        ("phase_label", "object_index", "object_role", "median_distance_mm"),
        {"median_distance_mm": "mm", "mean_distance_mm": "mm"},
    ),
    CHASER_QUADRANT_OCCUPANCY_DENSITY_TABLE: _contract(
        CHASER_QUADRANT_OCCUPANCY_DENSITY_TABLE,
        "recording_x_cra_phase_x_quadrant",
        ("recording_id", "phase_axis_index", "quadrant_id"),
        ("phase_label", "quadrant_id", "occupancy_fraction"),
    ),
    CHASER_NEAR_FIELD_OCCUPANCY_SUMMARY_TABLE: _contract(
        CHASER_NEAR_FIELD_OCCUPANCY_SUMMARY_TABLE,
        "recording_x_chaser_near_field_occupancy_summary",
        ("recording_id",),
        (
            "chaser_count",
            "speed_source",
            "visit_policy_version",
            "near_zone_entry_rate_numerator_semantics",
            "near_zone_entry_rate_denominator_semantics",
            "near_zone_invalid_gap_policy",
            "near_zone_boundary_censor_policy",
            "pairwise_role_contrast_policy",
        ),
    ),
    CHASER_NEAR_FIELD_OCCUPANCY_CHASER_PHASE_TABLE: _contract(
        CHASER_NEAR_FIELD_OCCUPANCY_CHASER_PHASE_TABLE,
        "recording_x_cra_phase_x_chaser_object_near_field",
        ("recording_id", "phase_axis_index", "object_index"),
        (
            "phase_label",
            "object_index",
            "object_role",
            "approach_p05_mm",
            "near_zone_entry_rate_numerator_count",
            "near_zone_valid_tracked_duration_s",
            "near_zone_entry_rate_denominator_duration_s",
            "near_zone_invalid_gap_count",
            "near_zone_censor_event_count",
            "near_zone_boundary_censor_event_count",
            "near_zone_invalid_gap_censor_event_count",
        ),
        {
            "approach_p05_mm": "mm",
            "approach_p10_mm": "mm",
            "near_zone_entry_rate_numerator_count": "count",
            "near_zone_valid_tracked_duration_s": "s",
            "near_zone_entry_rate_denominator_duration_s": "s",
            "near_zone_entry_rate_per_min": "1/min",
            "near_zone_invalid_gap_count": "count",
            "near_zone_censor_event_count": "count",
            "near_zone_boundary_censor_event_count": "count",
            "near_zone_invalid_gap_censor_event_count": "count",
        },
    ),
    CHASER_NEAR_FIELD_OCCUPANCY_RADIAL_DENSITY_TABLE: _contract(
        CHASER_NEAR_FIELD_OCCUPANCY_RADIAL_DENSITY_TABLE,
        "recording_x_cra_phase_x_chaser_object_x_radial_bin",
        ("recording_id", "phase_axis_index", "object_index", "radial_bin_index"),
        ("phase_label", "object_role", "radial_bin_index", "radial_count"),
        {"radial_bin_center_mm": "mm", "radial_density_per_mm2": "1/mm^2"},
    ),
    CHASER_NEAR_FIELD_OCCUPANCY_DISTANCE_CDF_TABLE: _contract(
        CHASER_NEAR_FIELD_OCCUPANCY_DISTANCE_CDF_TABLE,
        "recording_x_cra_phase_x_chaser_object_x_distance_threshold",
        ("recording_id", "phase_axis_index", "object_index", "cdf_threshold_index"),
        ("phase_label", "object_role", "cdf_threshold_index", "cdf_fraction"),
        {"distance_threshold_mm": "mm"},
    ),
    CHASER_EGOCENTRIC_SUMMARY_TABLE: _contract(
        CHASER_EGOCENTRIC_SUMMARY_TABLE,
        "recording_x_chaser_epoch_x_chaser_egocentric_summary",
        ("recording_id", "window_id", "chaser_index"),
        (
            "window_id",
            "chaser_index",
            "mean_alignment_cos",
            "circular_mean_bearing_deg",
        ),
        {"circular_mean_bearing_deg": "deg"},
    ),
    CHASER_EGOCENTRIC_HISTOGRAM_TABLE: _contract(
        CHASER_EGOCENTRIC_HISTOGRAM_TABLE,
        "recording_x_chaser_epoch_x_chaser_x_distance_x_bearing_bin",
        (
            "recording_id",
            "window_id",
            "chaser_index",
            "distance_bin_index",
            "bearing_bin_index",
        ),
        (
            "window_id",
            "chaser_index",
            "distance_bin_index",
            "bearing_bin_index",
            "hist_count",
        ),
        {"distance_bin_center_mm": "mm", "bearing_bin_center_deg": "deg"},
    ),
    STATISTICS_TABLE: _contract(
        STATISTICS_TABLE,
        "statistical_result",
        ("stat_result_id",),
        (
            "stat_result_id",
            "source_export_run_id",
            "source_export_manifest_sha256",
            "source_table",
            "metric_name",
            "metric_unit",
            "effect_size_kind",
            "ci_estimand",
            "cluster_mode",
            "cluster_method",
            "cluster_status",
            "status",
        ),
        contract_version=3,
    ),
    DESCRIPTIVE_TABLE: _contract(
        DESCRIPTIVE_TABLE,
        "descriptive_result",
        ("descriptive_result_id",),
        (
            "descriptive_result_id",
            "source_export_run_id",
            "source_export_manifest_sha256",
            "source_table",
            "metric_name",
            "metric_unit",
            "unit_count",
        ),
        contract_version=2,
    ),
}

DEFAULT_TABLES = (
    RECORDING_SUMMARY_TABLE,
    STIMULUS_STEPS_TABLE,
    STIMULUS_STEP_SUMMARY_TABLE,
    STIMULUS_RESPONSE_TABLE,
    SWIM_BOUT_METRICS_TABLE,
    BOUT_KINEMATICS_METRICS_TABLE,
)

# Framewise trace products are explicit opt-ins.  They are intentionally not
# part of ``DEFAULT_TABLES`` because a full-duration export is much larger than
# the compact summary tables and must bind one exact recording-local authority.
TRACE_TABLES = (EYE_TRACE_SAMPLES_TABLE, TAIL_TRACE_SAMPLES_TABLE)


# Frozen eye-trace table contract of eye-trace export version 1 (literal copy
# of the pre-median declaration).  Historical exports may still declare it;
# new exports always use ``TABLE_CONTRACTS``.
EYE_TRACE_SAMPLES_TABLE_CONTRACT_V1 = _contract(
        EYE_TRACE_SAMPLES_TABLE,
        "recording_x_eye_angle_run_x_camera_frame",
        (
            "recording_id",
            "source_eye_angle_run",
            "source_acquisition_frame_index",
        ),
        (
            "source_eye_angle_run",
            "source_eye_angle_path",
            "source_acquisition_frame_index",
            "time_seconds",
            "left_eye_angle_deg",
            "right_eye_angle_deg",
            "vergence_eye_angle_deg",
            "left_eye_angle_deg_smoothed",
            "right_eye_angle_deg_smoothed",
            "vergence_eye_angle_deg_smoothed",
            "left_gaze_signed_deg",
            "right_gaze_signed_deg",
            "left_gaze_signed_deg_smoothed",
            "right_gaze_signed_deg_smoothed",
            "mean_eye_vergence_gaze_deg",
            "mean_eye_vergence_gaze_deg_smoothed",
            "valid_frame",
            "major_axis_marginal",
            "reason_codes",
            "source_binding_sha256",
            "projection_contract_sha256",
        ),
        {
            "source_acquisition_frame_index": "camera_frame",
            "time_seconds": "s",
            "left_eye_angle_deg": "deg",
            "right_eye_angle_deg": "deg",
            "vergence_eye_angle_deg": "deg",
            "left_eye_angle_deg_smoothed": "deg",
            "right_eye_angle_deg_smoothed": "deg",
            "vergence_eye_angle_deg_smoothed": "deg",
            "left_gaze_signed_deg": "deg",
            "right_gaze_signed_deg": "deg",
            "left_gaze_signed_deg_smoothed": "deg",
            "right_gaze_signed_deg_smoothed": "deg",
            "mean_eye_vergence_gaze_deg": "deg",
            "mean_eye_vergence_gaze_deg_smoothed": "deg",
        },
)
HISTORICAL_TABLE_CONTRACTS: dict[str, tuple[TableContract, ...]] = {
    EYE_TRACE_SAMPLES_TABLE: (EYE_TRACE_SAMPLES_TABLE_CONTRACT_V1,),
}

# Portable sample exports use dedicated bounded readers and must never be
# routed through the generic compact-table exporter.
PORTABLE_SAMPLE_TABLES = (KINEMATICS_SAMPLES_TABLE,)
PORTABLE_SUMMARY_TABLES = (ACTIVITY_SPATIAL_TIME_BINS_TABLE,)
DEDICATED_STREAMING_TABLES = (
    TRACE_TABLES + PORTABLE_SAMPLE_TABLES + PORTABLE_SUMMARY_TABLES
)

ALL_TABLES = (
    DEFAULT_TABLES
    + BASELINE_TABLES
    + CHASER_TABLES
    + TRACE_TABLES
    + PORTABLE_SAMPLE_TABLES
    + PORTABLE_SUMMARY_TABLES
)


def contract_snapshot(table_names: Sequence[str]) -> dict[str, dict[str, Any]]:
    unknown = sorted(set(table_names) - set(TABLE_CONTRACTS))
    if unknown:
        raise ValueError(
            f"No version-3 table contract is registered for: {', '.join(unknown)}"
        )
    return {
        table_name: TABLE_CONTRACTS[table_name].to_dict() for table_name in table_names
    }


def _canonical_value(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() == "benign":
        return "inert"
    if isinstance(value, list):
        return [_canonical_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_canonical_value(item) for item in value)
    if isinstance(value, Mapping):
        return {
            str(key).replace("benign", "inert"): _canonical_value(item)
            for key, item in value.items()
        }
    return value


def canonicalize_export_row(table_name: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert source-analysis vocabulary into the strict V3 export schema."""

    if table_name not in TABLE_CONTRACTS:
        raise ValueError(f"Unknown version-3 table: {table_name}")
    out: dict[str, Any] = {}
    for raw_key, raw_value in row.items():
        key = str(raw_key).replace("benign", "inert")
        value = _canonical_value(raw_value)
        if key in out and out[key] != value:
            raise ValueError(
                f"Conflicting values while canonicalizing {raw_key!r} to {key!r}"
            )
        out[key] = value
    out["export_schema_version"] = EXPORT_SCHEMA_VERSION
    out["table_name"] = table_name
    forbidden = sorted(key for key in out if "benign" in key.lower())
    if forbidden:
        raise ValueError(
            f"Version-3 row contains forbidden legacy columns: {forbidden}"
        )
    return out


def validate_table_columns(table_name: str, columns: Sequence[str]) -> tuple[str, ...]:
    contract = TABLE_CONTRACTS[table_name]
    return tuple(sorted(set(contract.required_columns) - set(columns)))


__all__ = [name for name in globals() if name.isupper()] + [
    "TableContract",
    "canonicalize_export_row",
    "contract_snapshot",
    "validate_table_columns",
]
