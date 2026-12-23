# A keypoint quality policy for whole-recording predictions

- **Status:** draft
- **Owner:** palette-tailcycle session (for Jeremy Delahanty, maintainer); last reviewed 2026-12-21
- **Builds on:** the keypoint-quality member on main (`fisheye.shared.zarr.keypoint_quality_schema`,
  `keypoint_quality_producer`, `keypoint_quality_manifest`); `2026-12-20-tailcyclenet-production-keypoints`
  (PR #591, section 5 item 5); `2026-12-09-labeling-prioritization` and its coming addendum (keypoint signals).
  Evidence: phd-projects `universal-pose-model/problems/upm-82ro.md`, `upm-bb3b.md`.
- **Supersedes / superseded by:** none.

## 1. What this is for

Every published keypoint run has a quality run beside it. Today that quality run can say two things about a point
(low confidence, model gave no point) and two about a row (model returned no pose, too few valid points). Its policy,
`observation_local_baseline`, forbids temporal and heading metrics.

Jeremy, 2026-12-21: "this was meant to only be assuming the case of randomly sampled frames, but from a full prediction
on a video where that temporal information is readily available, it was meant to be a method eventually. I think I
just never got around to it". And, on doing it: "we need this to be contracted/controlled still right?"

This design adds a second quality policy for whole-recording keypoint runs that records skeleton-shape and
frame-to-frame checks, under the same controls as the first: a named, versioned policy whose every parameter is in a
digest-bound document stored with the run, declared metric and flag registries, and validators that refuse anything
they do not know.

Not in scope: changing which rows downstream analyses use (section 4); mask-based or cross-model comparisons
(section 6); choosing frames for labelling, which reads these results but is palette-training-data's design.

**Change class:** scientific/schema addition. A new policy and a new version of the quality schema. Every existing
quality run, the baseline policy and their digests stay byte for byte the same.

## 2. Facts this design rests on

**Code (main `04d0135dc`, read 2026-12-21).**
- A quality run stores, per source row: `keypoint_metric_values[N, K, m]`, `pose_metric_values[N, p]` with validity
  masks, `keypoint_quality_flags[N, K]` and `pose_quality_flags[N]` (uint16 bit sets), `proposed_keypoint_valid` and
  `proposed_pose_usable`. The metric axes and flag bits are declared in a `KeypointQualityProfile` (metric id, version,
  units, direction, description; flag bit to label), which is part of the manifest.
- `QualityMetricDefinition` refuses any metric id containing `heading`, `temporal`, `track` or `trajectory`, and the
  schema forbids heading and coordinate arrays in a quality run ("keypoint-quality v1 metrics must be
  observation-local").
- `quality_policy_from_manifest` accepts exactly one policy: id `observation_local_baseline`, with
  `temporal_metrics` and `heading_metrics` both `"forbidden"`, and requires the stored policy to equal its frozen
  builder.
- The refined-keypoint producer takes its row validity from `proposed_pose_usable`
  (`refined_keypoint_producer.py:282`). So anything that changes that array changes which rows have a usable pose,
  and through the body frame, heading.

**Measurements (2026-12-21, recording 2026_10_17_12_06_15 Cam2010093, 543,596 frames).**
- The stored quality run for the padded 5-point model marks exactly the 126 rows where the model returned no pose,
  and no low-confidence point.
- A one-off script over TailCycleNet's whole-recording points marks about 1,800 further frames: eye separation more
  than 30% off its median (585 frames, 125 events), a tail segment over three times its usual length (970, 337), tail
  length more than 30% off (759, 291). Head visibility falls below 0.5 on 7 frames, so confidence does not find them.
  On tight C-bends the flagged frames are visibly wrong (contact sheet in `evidence/upm-82ro/`).
- Those thresholds are first cuts from one evening on one recording and one model. None is validated.

## 3. Design

### 3.1 A second policy, `whole_recording_shape_motion`, under quality schema version 2

- **Schema version 2** of the quality member admits metric ids with temporal terms and admits this second policy.
  Version 1 runs and the baseline policy are untouched; version 1 readers refuse a version 2 run by its schema
  version, which is the intended failure for code deployed today.
- **The policy document** (stored in the run, digest-bound, checked against a frozen builder as today) holds:
  the confidence threshold and minimum valid points (as the baseline does); the list of segments checked, taken from
  the bound pose schema's edges by label; the reference length for each segment and how it was obtained; the
  tolerance for each shape check; the frame-rate and the step limits for each motion check; and
  `temporal_metrics: "declared"`. Heading stays forbidden: the body frame owns it.
- **Reference lengths are data, not code.** They are the run's own medians over rows with a successful pose, computed
  by the producer and written into the policy document, so the run says what it compared against. A recording where a
  median cannot be formed (too few successful rows) gets no shape flags and says so.

### 3.2 Metrics and flags (first set; ids and bits are fixed by the profile, values below are proposals)

Per point:
- `confidence_margin` (as today) and flag `low_confidence`, `source_invalid` (same bits as the baseline).
- `step_px`: distance this point moved since the previous frame's row of the same animal; flag `step_outlier` when it
  exceeds the policy's limit for that point. Invalid where the previous frame has no row.

Per row:
- `valid_landmark_fraction` (as today), flags `source_pose_failed`, `insufficient_valid_landmarks` (same bits).
- `segment_length_ratio_max`: the largest ratio of a checked segment's length to its reference, in either direction;
  flag `segment_length_outlier`.
- `chain_length_ratio`: for each declared chain of segments (for the 19-point skeleton, the tail), summed length over
  reference; flag `chain_length_outlier`.
- `pose_step_px`: movement of the declared anchor point since the previous frame; flag `pose_step_outlier`.

Which segments, chains and anchor a skeleton uses comes from a small declaration keyed by skeleton id, stored in the
policy document. A skeleton without a declaration gets the confidence metrics only.

### 3.3 Producer

A second prepare function beside `prepare_observation_local_keypoint_quality`, reading the same source arrays plus
the pose-schema binding and the acquisition frame rate. It is deterministic and row-complete like the first. Temporal
metrics need neighbouring rows, so it computes on the whole run in one pass; nothing here needs more than the run's
own arrays.

## 4. What this does and does not change

- **First version records and flags only.** `proposed_keypoint_valid` and `proposed_pose_usable` are computed exactly
  as the baseline computes them. So the refined member, the body frame and every analysis downstream see the same
  usable rows as before. The new flags are there to be read: by the labelling prioritization, by diagnostics, and by
  people.
- **Gating is a separate, later decision.** Letting a shape or motion flag make a row unusable changes heading and
  every result built on it. That needs validated thresholds and Jeremy's explicit decision, and would be a new policy
  version, not a silent change to this one.
- Existing quality runs are not rewritten. A recording gets the new checks when a quality run is published for it
  under the new policy.

## 5. Open questions for Jeremy

1. **Flag only, or gate?** Recommendation: flag only in the first version (section 4).
2. **Which runs get the new policy by default?** Recommendation: whole-recording runs finalized by
   `finalize_whole_recording_keypoint_v2`, for any model; training-store and sampled-frame runs keep the baseline,
   since they have no neighbouring frames.
3. **Thresholds.** The 30% and 3x numbers are untested. Recommendation: before the policy is used for anything but
   display, check them against human-labelled frames and on at least three recordings from different rigs, and record
   the result in this folder.
4. **Reference lengths per recording or per fish?** Per recording is simplest and is what was measured.
   Multi-fish recordings would need per-animal references; not designed here.

## 6. Not included, and why

- Keypoints against masks, and one keypoint model against another. Both need a second product in the same zarr and
  a statement of which one is trusted; on the test recording both keypoint models sit about 1.1 px to one side of the
  mask eye centres for a reason not yet found. They fit better as signals in the labelling prioritization than as
  stored quality flags.
- Grouping flagged frames into events and ranking them. That is selection, not quality.

## 7. Validation

1. Preservation first: every existing quality manifest, policy digest and array digest unchanged, with goldens taken
   on unmodified main.
2. Unit tests on synthetic runs for each metric and flag, each refusal (unknown policy, stored policy differing from
   its builder, metric not in the profile, a skeleton declaration naming a label the binding lacks), and row
   completeness.
3. The new producer on the stored 5-point and TailCycleNet runs of the test recording, compared with the one-off
   script's counts.
4. Threshold check of question 3.

## 8. Staging

- **PR 1:** preservation goldens for quality schema version 1.
- **PR 2:** schema version 2, the policy document and its validators, the skeleton declarations. No producer use.
- **PR 3:** the producer and its tests.
- **PR 4:** the finalizer chooses the policy (question 2). Needs full-pipeline-runner.

## 9. Decision log

- 2026-12-21: Jeremy said richer quality checks for whole-recording predictions were always intended, asked
  palette-tailcycle to take it, and asked that it stay contracted and controlled.
