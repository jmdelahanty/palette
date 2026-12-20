# Validated behavior eye-median export

The installed profile
`validated_core_behavior_bout_kinematics_frame_clock_eye_median_v1` extends
`validated_core_behavior_bout_kinematics_frame_clock_v1` without changing the
older profile. All thirteen tables are identical except `eye_trace_samples`,
which uses eye-trace contract version 2.

## Added `eye_trace_samples` columns

- `left_eye_angle_deg_median`, `right_eye_angle_deg_median`,
  `vergence_eye_angle_deg_median`, `left_gaze_signed_deg_median`,
  `right_gaze_signed_deg_median`, `mean_eye_vergence_gaze_deg_median`: the
  stored median-filtered channels of an `eye_angle_analysis.v6` run.
- `source_eye_angle_median_filter_sha256`, `source_eye_angle_median_window_ms`,
  `source_eye_angle_median_window_frames`: the source run's recorded median
  procedure.

For a source whose eye-angle run stores no median filter
(`eye_angle_analysis.v5`) all nine columns are null, and its eye-trace source
binding records `median_filter: null`. A cohort may mix such sources; each row
identifies its source through `source_eye_angle_method_version` and the
procedure columns.

The eye-trace capability binding uses source profile `eye_trace_samples_v2`.
Selection is unchanged: `eye_angle_analysis.v6` runs are selector-ineligible,
so they enter a cohort only through the selector-ineligible canary execution
profile.
