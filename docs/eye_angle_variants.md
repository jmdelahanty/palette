# Eye Angle Variants
<!-- eye-angle-variants-meta
status: draft
last_verified: 2026-08-03
schema_context: analysis.eye_angle_runs v7, analysis.eye_angle_output_schema v9
-->

This document explains the eye-angle arrays currently written by
`analysis/eye_angle_runs/<run>`. It is a naming and interpretation guide for
users and downstream consumers. The storage contract remains
`src/fisheye/docs/eye_angle_conventions.md` and the run metadata stored in
`eye_angle_output_schema`. Output schema v9 also embeds
`eye_angle_variant_schema`, a machine-readable representation registry that UIs
can use to offer these variants without hardcoding Palette field names.

## Short Answer

Use these first:

| Goal | Preferred fields |
| --- | --- |
| Canonical per-eye orientation | `left_major_signed_deg`, `right_major_signed_deg` |
| Bianco/Engert-style per-eye eye angle | `left_eye_angle_deg`, `right_eye_angle_deg` |
| Bianco/Engert-style signed vergence | `vergence_eye_angle_deg` |
| Draw gaze rays | `left_gaze_xy`, `right_gaze_xy` |
| Plot BEAST/Johnson-style mean eye vergence | `mean_eye_vergence_gaze_deg` |
| QA/debug gaze orientation in body frame | `left_gaze_signed_deg`, `right_gaze_signed_deg` |

For plots, prefer the `_smoothed` variant when available. For event-aligned or
bout-level analysis, use the exact eye-angle run as a source and write derived
summaries into `analysis/bout_kinematics_runs`, not back into the eye-angle run.

## Why These Feel Redundant

Most eye-angle arrays are not independent measurements. They are different
presentations of the same resolved ellipse geometry.

The core measurement is:

```text
fitted eye ellipse
  -> resolved major axis
  -> derived minor/gaze axis
```

Palette stores several views because different readers ask different biological
or visualization questions:

| View | Derived from | Why it exists |
| --- | --- | --- |
| Major-axis orientation | resolved ellipse major axis | canonical geometry and provenance |
| Bianco/Engert eye angle | major-axis orientation with per-eye sign flip | paper-style nasal-positive per-eye angle |
| Gaze direction | 90 deg rotation from major axis | draw/interpret where the eye points |
| BEAST/Johnson mean vergence | nasal-gaze transform from gaze angle | comparable mean per-eye convergence trace |
| Legacy names | current major/gaze fields | keep old readers working |

So the redundancy is intentional. The goal is not to imply that every field is a
separate biological signal. The goal is to make the major common conventions
explicit so downstream code does not keep re-deriving sign flips, gaze axes, or
compatibility aliases at use sites.

The simplest rule:

```text
Use *_major_* when you want canonical geometry.
Use *_eye_angle_* when you want Bianco/Engert nasal-positive eye angles.
Use *_gaze_* or *_gaze_xy when you want where the eye points.
Use mean_eye_vergence_gaze_deg for Johnson/BEAST-style mean convergence.
```

## Machine-Readable Representation Schema

Every output-schema-v9 eye-angle contract includes:

```text
eye_angle_output_schema.variant_schema
```

The same registry is also mirrored at run attrs key
`eye_angle_variant_schema`. It is intended for UI clients such as marimo and
Crimson, not for recomputing the angles.

Important keys:

| Key | Meaning |
| --- | --- |
| `default_representation` | Recommended initial UI choice, currently `eye_frame` |
| `representation_order` | Stable display order for selectors |
| `representations` | Per-representation metadata, fields, roles, transforms, and defaults |
| `fields` | Reverse lookup from field name to representation and field role |

Current selectable representations:

| Representation | UI label | Use |
| --- | --- | --- |
| `eye_frame` | Bianco/Engert eye-frame angles | paper-style nasal-positive per-eye angles and signed convergence |
| `gaze` | Gaze direction | body-frame gaze traces and ray overlays |
| `nasal_gaze` | BEAST/Johnson nasal-gaze convergence | Johnson/BEAST-style mean per-eye vergence plots |
| `major` | Canonical major-axis orientation | canonical ellipse geometry and provenance |
| `centroid` | Centroid-position diagnostics | pose context and diagnostics |
| `legacy` | Legacy compatibility aliases | old readers only |

For selectors, prefer the representation registry over filename heuristics:

```text
selected_representation = variant_schema.default_representation
plot_fields = variant_schema.representations[selected_representation].default_plot_fields
```

For per-field tooltips or table grouping, use `variant_schema.fields`. For
example, `left_eye_angle_deg` maps to `eye_frame`, while `left_gaze_xy` maps to
`gaze`.

## Coordinate Frame

Eye-angle analysis uses the fish body frame:

```text
forward_axis = swim_bladder -> midpoint(eye_left, eye_right)
left_axis    = anatomical left from labeled eye identity
```

Body-frame signed angles use:

```text
angle = atan2(dot(vector, left_axis), dot(vector, forward_axis))
```

So:

| Value | Meaning |
| --- | --- |
| `0 deg` | aligned with fish forward |
| positive | rotated toward anatomical left |
| negative | rotated toward anatomical right |

## Canonical Major-Axis Orientation

Fields:

```text
left_major_signed_deg
right_major_signed_deg
vergence_major_signed_deg
version_major_deg
```

The ellipse major axis is the canonical stored eye-orientation axis. The writer
resolves the 180 degree line ambiguity by flipping the major axis into the fish
forward half-plane. This is stable because the major axis is normally near the
body anterior-posterior axis.

Interpretation:

| Field | Meaning |
| --- | --- |
| `left_major_signed_deg` | left eye temporo-nasal major-axis angle in body frame |
| `right_major_signed_deg` | right eye temporo-nasal major-axis angle in body frame |
| `vergence_major_signed_deg` | undirected separation between the two major-axis lines |
| `version_major_deg` | shared anatomical-left/right component, `0.5 * (left + right)` |

The major-axis fields are the best source for downstream code that wants the
most explicit geometric orientation.

## Bianco/Engert Eye-Frame Angles

Fields:

```text
left_eye_angle_deg
right_eye_angle_deg
vergence_eye_angle_deg
```

These are derived from the canonical major-axis fields but use per-eye signs:

```text
left_eye_angle_deg     = -left_major_signed_deg
right_eye_angle_deg    =  right_major_signed_deg
vergence_eye_angle_deg = left_eye_angle_deg + right_eye_angle_deg
```

Interpretation:

| Field/value | Meaning |
| --- | --- |
| positive `left_eye_angle_deg` | left eye is rotated nasally/inward |
| positive `right_eye_angle_deg` | right eye is rotated nasally/inward |
| positive `vergence_eye_angle_deg` | eyes are converged |
| negative `vergence_eye_angle_deg` | eyes are diverged |
| `vergence_eye_angle_deg == 0` | no convergence component |

This convention is useful because both eyes become positive during convergence.
For example:

| State | `left_major_signed_deg` | `right_major_signed_deg` | `left_eye_angle_deg` | `right_eye_angle_deg` | `vergence_eye_angle_deg` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rest | `0` | `0` | `0` | `0` | `0` |
| Converged 20 deg per eye | `-20` | `+20` | `+20` | `+20` | `+40` |
| Diverged 20 deg per eye | `+20` | `-20` | `-20` | `-20` | `-40` |
| Yoked left rotation | `+20` | `+20` | `-20` | `+20` | `0` |

Yoked rotation means both eyes rotate the same direction in the body frame. It
can change where the eyes point, but it is not convergence because the nasal
components cancel.

## Gaze And Minor-Axis Fields

Fields:

```text
left_gaze_signed_deg
right_gaze_signed_deg
left_gaze_deg
right_gaze_deg
left_gaze_xy
right_gaze_xy
vergence_gaze_deg
vergence_gaze_signed_deg
version_gaze_deg
```

The gaze axis is the ellipse minor axis, derived from the resolved major axis:

```text
left_gaze_signed_deg  = wrap(left_major_signed_deg + 90 deg)
right_gaze_signed_deg = wrap(right_major_signed_deg - 90 deg)
```

`left_gaze_xy` and `right_gaze_xy` are unit vectors in ROI/image coordinates for
drawing rays. They are the most direct fields for visualization.

Interpretation:

| Field | Meaning |
| --- | --- |
| `left_gaze_signed_deg`, `right_gaze_signed_deg` | directed gaze axis in body frame |
| `left_gaze_deg`, `right_gaze_deg` | unsigned magnitude of gaze angle |
| `left_gaze_xy`, `right_gaze_xy` | unit vectors for ray drawing |
| `vergence_gaze_deg` | nonnegative undirected separation between gaze-axis lines |
| `vergence_gaze_signed_deg` | compatibility name for the same nonnegative separation |
| `version_gaze_deg` | shared anatomical-left/right component of gaze axes |

Use signed gaze fields when you need geometry relative to body forward. Use
`*_gaze_xy` for overlays. Avoid interpreting `vergence_gaze_signed_deg` as a
directed convergence-vs-divergence sign; it is retained for compatibility with
older outputs.

## BEAST/Johnson-Comparable Nasal Gaze

Fields:

```text
left_nasal_gaze_deg
right_nasal_gaze_deg
mean_eye_vergence_gaze_deg
```

Current definition:

```text
left_nasal_gaze_deg          = 90 - abs(left_gaze_signed_deg)
right_nasal_gaze_deg         = 90 - abs(right_gaze_signed_deg)
mean_eye_vergence_gaze_deg   = 0.5 * (left_nasal_gaze_deg + right_nasal_gaze_deg)
```

Interpretation:

| Field | Meaning |
| --- | --- |
| `left_nasal_gaze_deg` | left per-eye inward/nasal gaze estimate |
| `right_nasal_gaze_deg` | right per-eye inward/nasal gaze estimate |
| `mean_eye_vergence_gaze_deg` | mean per-eye convergence estimate |

Use `mean_eye_vergence_gaze_deg` for Johnson/BEAST-style plots where the
biological question is "how converged are the eyes on average?" This is distinct
from `vergence_gaze_deg`, which is a bilateral axis-separation total.

## Legacy Major/Minor Names

Fields retained for compatibility:

```text
left_deg
right_deg
left_signed_deg
right_signed_deg
vergence_deg
vergence_signed_deg
version_deg
left_minor_signed_deg
right_minor_signed_deg
vergence_minor_signed_deg
version_minor_deg
```

Current v5 meanings:

| Field | Current meaning |
| --- | --- |
| `left_signed_deg`, `right_signed_deg` | aliases of `left_major_signed_deg`, `right_major_signed_deg` |
| `left_deg`, `right_deg` | unsigned magnitudes of the major-axis signed angles |
| `vergence_deg`, `vergence_signed_deg` | undirected separation between legacy major-axis lines |
| `version_deg` | legacy major-axis version |
| `left_minor_signed_deg`, `right_minor_signed_deg` | aliases of `left_gaze_signed_deg`, `right_gaze_signed_deg` |
| `vergence_minor_signed_deg` | alias of gaze-axis undirected separation |
| `version_minor_deg` | alias of `version_gaze_deg` |

New readers should prefer explicit `*_major_*`, `*_eye_angle_*`, and
`*_gaze_*` names instead of these compatibility names.

## Centroid-Position Angles

Fields:

```text
left_centroid_deg
right_centroid_deg
vergence_centroid_deg
```

These use eye center positions, not eye ellipse orientation. They are computed
from vectors between a head-center estimate and each eye centroid.

Use centroid fields as pose diagnostics or covariates. Do not use them as the
primary eye-gaze or eye-vergence signal when ellipse geometry is available.

## Suffixes And Row Axes

Most scalar angle families live under both:

```text
angles/roi/<field>
angles/frame/<field>
```

`angles/roi` is row-aligned to keypoint/eye-geometry detections.
`angles/frame` is frame-aligned and may contain NaNs where there is no valid
single detection for that frame.

Common suffixes:

| Suffix | Meaning |
| --- | --- |
| none | base measurement |
| `_smoothed` | NaN-aware moving-average smoothed measurement |
| `_delta_deg` | absolute row-to-row or frame-to-frame change |
| `_delta_deg_smoothed` | delta computed from the smoothed measurement |

Some older/gaze families also expose speed and acceleration derivatives such as
`left_gaze_speed_deg_s` and `left_gaze_accel_deg_s2`. The eye-frame fields added
in output schema v6 currently expose base, smoothed, delta, and frame variants;
output schema v7 adds representation metadata but no additional angle arrays,
and output schema v8 adds versioned algorithm/source metadata without changing
those arrays.

## QA Fields

Important QA arrays:

```text
qa/roi/valid_left
qa/roi/valid_right
qa/roi/valid_frame
qa/roi/reason_codes
qa/roi/left_major_axis_marginal
qa/roi/right_major_axis_marginal
qa/roi/major_axis_marginal
```

`major_axis_marginal` is a warning, not a hard invalidation. It means the
major axis was close to the half-plane boundary used to resolve 180 degree
ambiguity:

```text
abs(dot(resolved_major_axis_xy, forward_axis_xy)) < 0.1
```

This should be rare in normal data. Consumers should show it as a QA flag and
avoid silently dropping those rows unless the analysis explicitly requires it.

## Temporal Filters: `_smoothed` And The 5-Frame Median

Two filters apply to angle columns along the frame axis.

| Property | `_smoothed` (moving average, default 7 frames) | 5-frame median |
| --- | --- | --- |
| Implementation | `_smooth_signal` in `eye_angle_analysis.py` | `median_filter_signal` in `fisheye/analysis/angle_temporal_filters.py` |
| Statistic | Mean of the finite samples in a centered window (default 7 samples; `ANGLE_SMOOTHING_WINDOW`, overridden by `--smoothing-window`) | Median of the finite samples in a centered 5-sample window |
| One-frame spike | Spreads the spike over 7 frames at 1/7 of its height | Removes the spike |
| Two-frame spike | Spreads it over 8 frames: 1/7 of its height on the two edge frames and 2/7 on the six frames between | Removes it |
| Lasting step | Replaces the step with a ramp about 7 frames wide | Keeps the step sharp (the output steps at the same frame as the input) |
| Sustained alternation between two levels, frame by frame | Averages toward the mid-level | Keeps the alternation in the interior of the series |
| Invalid frame (NaN input) | Finite whenever one finite sample lies in the window | NaN when `keep_invalid_nan` is true (the default) |
| Too few finite samples | NaN only when the window holds no finite sample | NaN when fewer than `min_finite` samples (default 3) are finite |
| Series ends | Window truncated; same mean over the remaining samples | Window truncated; same `min_finite` rule on the remaining samples |
| Gaps in the frame index | `_smooth_signal` treats rows as consecutive. The exported `_smoothed` columns are computed on the per-frame grid (one row per source frame), where a frame without exactly one detection is a NaN row, so the export has no index gaps | Optional `frame_index` argument: a sample joins a window only when its frame number is within `window // 2` frames of the window center |
| Angle wrapping | None | None (linear median) |
| Persisted columns | `_smoothed` | `_median`, in `eye_angle_analysis.v6` runs only (`roi_angles_median` / `frame_angles_median`, see below) |

`median_filter_signal(values, window=5, min_finite=3, keep_invalid_nan=True,
frame_index=None)` raises `ValueError` for an even window, a window under 3, or
`min_finite` outside `[1, window]`. When the number of finite samples in a
window is even, the output is the mean of the two middle values.

Stored `_median` columns (`eye_angle_analysis.v6`): the window is a duration,
150 ms by default (`--median-window-ms`), converted to the nearest odd frame
count at the run's fps (ties to the larger, at least 3; 5 frames at 30 fps, 15
at 100 fps), with `min_finite = window_frames // 2 + 1`. Detection rows are
windowed by acquisition-frame index; rows sharing a frame are NaN. Channels
with a seam period are unwrapped before filtering. The procedure is recorded in
the run attribute `eye_angle_median_filter`. The eye-trace export (version 2)
and the cohort profile
`validated_core_behavior_bout_kinematics_frame_clock_eye_median_v1` carry
`left_eye_angle_deg_median`, `right_eye_angle_deg_median`,
`vergence_eye_angle_deg_median`, `left_gaze_signed_deg_median`,
`right_gaze_signed_deg_median` and `mean_eye_vergence_gaze_deg_median`, null
for sources whose run stores no median filter (v5).

## Practical Selection Guide

| If you are doing this | Use |
| --- | --- |
| Drawing the eye rays on an ROI | `left_gaze_xy`, `right_gaze_xy` |
| Plotting per-eye Bianco-style traces | `left_eye_angle_deg_smoothed`, `right_eye_angle_deg_smoothed` |
| Plotting signed convergence/divergence | `vergence_eye_angle_deg_smoothed` |
| Recreating Johnson/BEAST-style mean eye vergence | `mean_eye_vergence_gaze_deg_smoothed` |
| Debugging orientation math | `left_major_signed_deg`, `right_major_signed_deg`, `left_gaze_signed_deg`, `right_gaze_signed_deg` |
| Maintaining old readers | legacy `left_signed_deg`, `right_signed_deg`, `left_minor_signed_deg`, `right_minor_signed_deg` |

## Related Docs

- `src/fisheye/docs/eye_angle_conventions.md`
- `docs/analytics_math_primer.md`
- `docs/body_frame_contract.md`
- `docs/derived_analysis_run_contract.md`
