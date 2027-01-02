# Subject Mask Runs Contract (Draft v1)
<!-- contract-meta
version: 2
status: draft
implementation: partial
last_verified: 2026-07-01
-->

Purpose: define the runtime/storage contract for a generalized ROI-local
multilabel mask stage that can represent subject body, eyes, and swim bladder
without overloading the existing eye-specific stages.

## Scope

- Define `subject_mask_runs/<run>` for runtime and curated source zarrs.
- Support model-native subject-mask runs.
- Document historical projection/backfill semantics from legacy
  `eye_masks_runs` or `refined_eye_masks_runs` for interpreting old converted
  data. New standalone eye-mask production is retired.
- Keep refined geometry and review authority out of raw `subject_mask_runs`.
  Modern refined eye geometry belongs in `refined_subject_masks_runs` when
  `eye_left` and `eye_right` are present; `refined_eye_masks_runs` remains a
  compatibility/historical layout.

## Non-goals

- Reviving `refined_eye_masks_runs` or treating it as a current authoring
  target.
- Storing eye ellipses, eye separation, or eye-specific QA summaries here.
- Storing subject centerlines, splines, or tail kinematics here.
- Storing thresholded model masks as canonical raw model output.
- Defining merged training dataset layout. See
  [subject_mask_training_artifact_contract.md](/home/delahantyj@hhmi.org/gitrepos/palette/docs/subject_mask_training_artifact_contract.md).

## Intended Stage Relationship

```text
crop_runs/<run>
  -> subject_mask_runs/<run>
  -> refined_subject_masks_runs/<run>  # canonical refined component masks
  -> analysis/subject_shape_runs/<run> # derived analysis geometry
```

Historical compatibility path:

```text
eye_masks_runs/<run> or refined_eye_masks_runs/<run>
  -> subject_mask_runs/<run>           # historical projection/backfill
  -> refined_subject_masks_runs/<run>   # canonical refined target
```

## Canonical Label Schema

Recommended default schema for v1:

- `label_schema_id = "subject_v1_union"`
- `mask_labels = ["subject_body", "eyes_union", "swim_bladder"]`

Future schemas may extend this contract, for example:

- `subject_v1_lr`
- `mask_labels = ["subject_body", "eye_left", "eye_right", "swim_bladder"]`

Operational note:

- model-native inference may still prefer `subject_v1_union`
- curated/training-oriented backfills should preserve `subject_v1_lr` whenever
  the source stage provides anatomical left/right eye semantics

Adult Danionella schema (added 2026-12-24; design:
`docs/design/2026-12-24-mask-schema-eyes-rostral-caudal/README.md`):

- `label_schema_id = "subject_v1_eyes_rostral_caudal"`, schema version 1
- `mask_labels = ["subject_body", "eyes_both", "swim_bladder_rostral",
  "swim_bladder_caudal"]`

This is a distinct schema, not an extension of the two above:

- `eyes_both` holds both eyes in one channel, with no left/right identity. It
  is the eye component of this schema. It is deliberately not named
  `eyes_union`: under the v1 schemas `eyes_union` is raw/model output that
  refinement splits into `eye_left` / `eye_right`, and that name keeps that
  meaning and its existing QC policy.
- `swim_bladder_rostral` and `swim_bladder_caudal` are the two chambers of the
  adult swim bladder. The schema has no single `swim_bladder` component, and a
  request for `swim_bladder` on a run of this schema is refused, never mapped to
  a chamber.
- The three named schemas are registered in
  `fisheye.shared.zarr.subject_mask_schema.SUBJECT_MASK_COMPONENT_SCHEMAS`.
- Writers of this schema today: none in production. The U-Net trainer,
  U-Net inference and the legacy backfill/merge tools know only the two v1
  schemas. The training export and the smart finalizer refuse a source run of
  this schema.

Readers must never infer channel meaning from channel index alone.

### Component requiredness and completeness

The named `subject_v1_union`, `subject_v1_lr` and
`subject_v1_eyes_rostral_caudal` component schemas currently
declare every listed component required. Requiredness is part of the named mask
schema; validators must not assign it from component-name heuristics. A future
schema that permits optional components must use a distinct schema identity or
version and declare those optional components explicitly.

For a canonical inference output, every required component must also be marked
available by `available_channels`. A required component marked unavailable is a
schema/authority violation. A required component that is available but has no
positive masks is different: the artifact remains structurally publishable,
and validation records a non-blocking scientific-completeness failure for the
affected run or clip. Consumers may gate their own analyses on that completeness
status without conflating it with storage corruption or publication validity.

## Evolution Policy

This contract is intended to support three different runtime shapes over time:

1. Sparse compatibility runs
   Example: legacy eye-mask backfills where only `eyes_union` is available.
2. Dense multi-component runs
   Example: current U-Net subject-mask models that emit `subject_body`,
   `eyes_union`, and `swim_bladder` together.
3. Component-scoped runs
   Example: future workflows where an operator or model only materializes one
   subset of the canonical labels.

V1 fully supports cases 1 and 2. The shipped U-Net subject-mask inference path
writes probability-first dense multi-component `subject_v1_union` runs with
`mask_probs_roi` as the canonical raw model output.

Case 3 is intentionally deferred, but the contract is shaped to allow it later
through:

- canonical `mask_labels`
- run-level `available_channels`
- explicit `label_schema_id`

So the same stage family can represent eye-only runs now and fuller subject
segmentation later without another schema reset.

## Output Layout

Native raw model-output runs should store probability surfaces as the
operator-independent raw evidence. Thresholded or morphologically repaired masks
belong in `refined_subject_masks_runs/<run>` after refinement/finalization, not
as canonical payload in the raw run.

```text
subject_mask_runs/
  attrs:
    latest                     "<run_id>"
  <run_id>/
    frame_indices              (N,) int32
    frame_counts               (F,) int32           # new runs should include
    detection_indices          (N,) int32           # new runs should include
    source_crop_row_ids        (N,) int64
    detection_source           (N,) int8
    mask_probs_roi             (N, C, H, W) float16/float32/uint8
    available_channels         (C,) bool
    metrics/
      prob_max                 (N, C) float32
      probability_present      (N, C) bool          # recommended
    components/
      <component_name>/
        provenance/            # attrs-only subgroup describing component origin
        metrics/               # optional component-local extension point
```

## `subject_mask_runs/<latest>`

Required arrays:

- `frame_indices`
  - shape: `(N,)`
  - archive-global frame index for each subject-mask row
- `source_crop_row_ids`
  - shape: `(N,)`
  - row index into `crop_runs/<source_crop_run>`
  - required for frame-perfect mask-to-video placement
- `detection_source`
  - shape: `(N,)`
  - expected to match the source crop run
- `mask_probs_roi`
  - shape: `(N, C, H, W)`
  - finite semantic probabilities in `[0, 1]`
  - physical dtype may be `float16`, `float32`, or quantized `uint8`
- `available_channels`
  - shape: `(C,)`
  - run-level boolean declaration of which channels contain semantically valid
    data in this run

Recommended lineage arrays:

- `frame_counts`
- `detection_indices`

Frame-perfect crop-row invariant:

```python
crop = root[f"crop_runs/{subject.attrs['source_crop_run']}"]
np.array_equal(
    crop["frame_indices"][subject["source_crop_row_ids"][:]],
    subject["frame_indices"][:],
)
```

Consumers must not assume subject-mask row `i` equals crop row `i` unless
`source_crop_row_ids` is absent in a legacy/off-contract run and the caller has
explicitly opted into a warned compatibility fallback.

Modern refined-subject-mask finalization requires this array. If a new raw
`subject_mask_runs/<run>` omits `source_crop_row_ids`, it is not a valid source
for frame-perfect refined masks and should be regenerated or repaired before
finalization rather than handled with a silent row-position fallback.

Required `metrics/` subgroup arrays:

- `prob_max`
  - shape: `(N, C)`
  - per-row per-channel maximum decoded probability in `[0, 1]`

Compatibility arrays:

- `masks_roi`
  - allowed for legacy projection/backfill runs and existing raw producers
    during migration
  - if present in a native raw model-output run, it is a derived compatibility
    cache, not the canonical raw evidence
  - future native raw model-output writers should omit it
  - threshold policy attrs must make any generated cache reproducible

Recommended `metrics/` subgroup arrays:

- `probability_present`
  - shape: `(N, C)`
  - true when the probability surface has meaningful foreground evidence under
    the run's declared probability semantics
- `mask_present`
  - shape: `(N, C)`
  - compatibility/cache metric derived from a binary compatibility mask or an
    explicitly recorded threshold policy
- `area_px`
  - shape: `(N, C)`
- `centroid_xy`
  - shape: `(N, C, 2)`
- `centroid_valid`
  - shape: `(N, C)`
- `bbox_xyxy`
  - shape: `(N, C, 4)`
- `bbox_valid`
  - shape: `(N, C)`

Method-specific recommended `metrics/` arrays:

- `sam_quality_score`
  - shape: `(N, C)`
  - for SAM/SAM2/SAM3-style runs, the selected candidate's predicted mask
    quality score for each row/channel

## Required attrs

- `source_crop_run`
- `source_crop_storage_mode`
- `source_crop_signature`
- `source_crop_revision`
- `label_schema_id`
- `mask_labels`
- `output_semantics = "multilabel"`
- `overlap_policy = "independent_sigmoid"`
- `method`
- `run_semantics`
- `duration_seconds`

Required when the source crop run exposes detect-review linkage:

- `source_detect_review_status_ref`

Required probability-storage attrs:

- `probabilities_dtype`
- `probabilities_encoding`

`probabilities_encoding` allowed values:

- `unit_float`
- `linear_uint8_0_255`

Optional attrs:

- `source_keypoints_run`
- `source_keypoint_run`
- `source_keypoint_group`
- `assignment_keypoints_run`
- `assignment_keypoint_group`
- `assignment_keypoint_contract = "subject_eyes_union_assignment_keypoints_v1"`
- `assignment_keypoint_role = "eyes_union_lr_assignment"`
- `assignment_keypoint_selection`
- `source_eye_masks_run`
- `source_refined_eye_masks_run`
- `source_subject_mask_run`
- `projection_mode`
- `model_info`
- `thresholds_by_label`
  - required only when a writer materializes optional compatibility binary masks
    from `mask_probs_roi`
- `summary_statistics`

Crop-snapshot semantics:

- `source_crop_run` + `source_crop_storage_mode` + `source_crop_signature` +
  `source_crop_revision` form the portable crop snapshot for downstream ROI
  consumers.
- `source_detect_review_status_ref` remains a separate stable lineage field and
  must not be folded into `source_crop_signature`.
- Downstream writers should preserve this crop snapshot contract rather than
  re-deriving it ad hoc from the latest crop run.
- Current `refined_subject_masks_runs/<run>` writers carry the same crop
  snapshot fields forward from their `subject_mask_runs/<run>` source.

Assignment-keypoint semantics:

- `source_keypoints_run` / `source_keypoint_group` mean the raw
  `subject_mask_runs/<run>` producer consumed that keypoint run as an input.
- `assignment_keypoints_run` / `assignment_keypoint_group` mean the run has a
  declared keypoint source for later deterministic post-segmentation
  assignment, currently `eyes_union` -> `eye_left` / `eye_right`.
- raw U-Net subject-mask inference does not need keypoints to segment masks, so
  it should record `assignment_*` attrs rather than pretending keypoints were a
  raw segmentation input.
- `assignment_keypoint_group` and `assignment_keypoints_run` must be written as
  a pair and must row-align with the source crop run.

## Component Provenance

`components/<component>/provenance` is the canonical component-local lineage
record for `subject_mask_runs/<run>`.

Required attrs for populated component provenance:

- `source_stage`
- `source_run`
- `source_method`
- `source_channels`
- `source_crop_run`
- `source_crop_storage_mode`
- `source_crop_signature`
- `source_crop_revision`

Required when the crop source exposes detect-review linkage:

- `source_detect_review_status_ref`

Semantics:

- `source_*` identifies the upstream artifact that seeded the component-local
  mask payload.
- The crop snapshot fields identify the crop surface that component was derived
  from.
- Component provenance stays component-local; it does not replace the run-level
  crop snapshot attrs.

### Traditional subject-body inference attrs

When a `subject_mask_runs/<run>` entry is produced by the traditional
background-subtraction body segmenter, the run should also record:

- `source_background_run`
- `source_background_array`
- `source_dish_mask_array`
- `probability_semantics = "normalized_background_diff"`
- `tuning_source`
- `tuning_timestamp`

Recommended `run_semantics` for this path:

- `traditional_subject_body_inference`

### Traditional swim-bladder inference attrs

When a `subject_mask_runs/<run>` entry is produced by the traditional
keypoint-centered swim-bladder segmenter, the run should also record:

- `source_keypoints_run`
- `source_keypoint_run`
- `source_keypoint_group`
- `probability_semantics = "normalized_patch_darkness"`
- `tuning_source`
- `tuning_timestamp`

Recommended `run_semantics` for this path:

- `traditional_swim_bladder_inference`

### SAM subject-mask inference attrs

When a `subject_mask_runs/<run>` entry is produced by a promptable
SAM/SAM2/SAM3-style segmentation path, the run should also record:

- `probability_semantics = "sigmoid_selected_mask_logits"`
- `sam_quality_score_semantics = "predicted_mask_quality"`
- `sam_multimask_output`
- prompt-policy attrs describing the point/box prompting strategy
- checkpoint/runtime attrs such as `sam_checkpoint_path`
- structured `model_info` when available

Recommended `run_semantics` for the current body-only path:

- `sam_body_mask_inference`

Interpretation:

- SAM returns candidate mask logits and separate per-candidate quality scores
- Palette currently chooses the candidate with the highest predicted quality
  score
- native raw output stores `sigmoid(selected_candidate_logits)`, not a directly
  emitted calibrated semantic probability map from SAM
- `metrics/sam_quality_score` stores the selected candidate's separate quality
  score and should be interpreted separately from `mask_probs_roi`
- existing SAM/raw writers may still materialize `masks_roi` as a compatibility
  cache thresholded at logit `> 0`; that cache is not the canonical raw
  artifact and should be moved behind refined/finalized outputs over time

Interpretation:

- `method` names the concrete algorithm or tuning family used to produce the
  run
- `run_semantics` names the artifact meaning
- `probability_semantics` tells readers how to interpret `mask_probs_roi`

This distinction matters because multiple methods may produce the same kind of
raw subject-mask run, while downstream tools and registry views often need to
query the artifact meaning rather than the exact algorithm label.

### Promptable-model mask seed runs

Design: `docs/design/2026-12-20-sam3-mask-seeds/README.md`. Written by
`fisheye.segmentation.seed_subject_masks_promptable` (the `seed` step of the
`subject_mask_seed` chain) from the job intermediate of
`workflows/chains/scripts/sam3_mask_seed_infer.py`, and validated by
`fisheye.segmentation.subject_mask_seed_validation.validate_subject_mask_seed_run`.

- `method = "promptable_subject_mask_seed_v4"` (v3 runs, written before
  2026-12-24, are still valid; see the last version note below),
  `run_semantics = "promptable_subject_mask_seed"`,
  `label_schema_id = "subject_v1_lr"`, `available_channels` all true,
  `stage_selector_eligible = false` (a seed is a candidate, never mask
  authority; writing it does not move `latest`).
- Dense `masks_roi` (uint8, the model's instance mask) and `mask_probs_roi`
  (float16, that instance's probability) of shape `(N, 4, H, W)`, row-aligned
  with the crop run (`source_crop_row_ids` is the identity).
- `seed_valid` `(N, 4)` bool and `seed_reason_code` `(N, 4)` uint8: a component
  is written only when its rule holds. The body needs exactly one fish. Then,
  against that body only, every eye and swim bladder instance with more than
  `part_outside_body_max_fraction` of its pixels outside the body is dropped
  (per row, `metrics/part_outside_body_dropped` `(N, 2)` counts the dropped
  eye and swim bladder instances), and what is left must be exactly two eyes
  and one swim bladder. A row without a valid body seeds no eye and no swim
  bladder (`body_unavailable` when one was detected, `no_detection` when not).
  A component whose rule fails has zero mask and probabilities, `seed_valid`
  false and its reason stored (`seed_validity_contract.reason_labels`). An
  empty seed is not a valid "absent". `metrics/detection_count` keeps the
  model's raw counts, before the containment rule.
- A row whose crop pixels have no named pixel format (a full-frame fallback
  row of an acquisition crop run, or a crop-video row whose own evidence
  contradicts its code; `seed_crop_source.row_naming`) seeds
  nothing: all four components have zero mask and probabilities, `seed_valid`
  false and reason 13, `crop_pixels_not_named`, whatever the model detected
  there. That reason takes precedence over every other one. No other row
  carries it.
- v2 replaced v1 on 2026-12-22 by adding the containment rule and the
  no-body rule; v1 runs were written only to scratch copies. v3 replaced v2
  on 2026-12-23 (v2 runs were scratch only): a row whose eye sides would come
  from the body-centroid fallback (no swim bladder seeded) seeds neither eye
  (`heading_reference_fallback`; the fallback was measured wrong on 2 of 296
  rows, the bladder reference on 0 of about 3,800), and the eye rule refuses
  ambiguous geometry (`eyes_overlap`, `heading_too_short`,
  `eyes_not_across_heading`, `heading_not_away_from_body`).
- v4 (2026-12-24) changes no seeding rule. A v4 run also records
  `seed_crop_source`, and the validator requires it. v3 runs exist in the 16
  November 2026 stores without that record: the validator still accepts them
  exactly as written (their evidence digest is unchanged), every reader that
  recognises a seed run does so by the method prefix
  `promptable_subject_mask_seed_`, and nothing requires them to be rewritten.
  A v3 run cannot satisfy a task that sealed a crop source.
- Still v4 (2026-12-24 and 2026-12-25, before any v4 run was written to a
  store): the row rule above, reason code 13, `seed_crop_source.row_naming`,
  the normalised compression record and `crop_run_publication`.
- Still v4 (2026-12-25, before any v4 run was written to a store): the
  recipe that made a run decides its schema and rules (design
  `docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md`).
  Everything above describes a run of a recipe of the left/right layout
  (`sam3_text_prompts_v1`), which is written exactly as before. A run names
  its recipes in `seed_model_binding`: `prompt_recipe_id` is the recipe the
  model was called with; `seed_recipe_id` is present only when the rules are
  those of another recipe with the same prompts. A run of
  `sam3_text_prompts_eyes_rostral_caudal_v1` has
  `label_schema_id = "subject_v1_eyes_rostral_caudal"` and `mask_labels`
  `subject_body`, `eyes_both`, `swim_bladder_rostral`, `swim_bladder_caudal`,
  all four channels available, shape `(N, 4, H, W)`:
  - body and containment rule as above;
  - `eyes_both` is the OR of exactly two eye instances whose IoU is at most
    `eyes_overlap_max_iou` and which are plausibly the two eyes: larger area
    over smaller at most `eyes_area_ratio_max` (default 1.5), and centroid
    separation over sqrt(body area in pixels) within
    `eye_separation_over_sqrt_body_area_min` to `..._max` (default 0.18 to
    0.34, inclusive); `eyes_implausible` otherwise (no side, no heading, no
    keypoint check);
  - at most two swim bladder instances, not overlapping beyond
    `swim_bladders_overlap_max_iou`; with a valid `eyes_both`, d = distance
    from the midpoint of the two eye centroids to the instance centroid over
    the distance between the eye centroids. A chamber is named only when its
    d lies in its window, both ends inclusive: `rostral_distance_min` to
    `rostral_distance_max` (default 2.0 to 3.1), `caudal_distance_min` to
    `caudal_distance_max` (default 4.1 to 5.7). Two instances are
    refused when their d differ by less than `chamber_min_distance_gap`, and
    are rostral (nearer) and caudal (farther) only when the nearer is in the
    rostral window and the farther in the caudal one; one instance is
    rostral or caudal by the window it lies in, and the other chamber is an
    empty, not-valid seed; anything else seeds neither chamber
    (`chamber_ambiguous`);
  - those eight numbers are seeding parameters, like the score threshold:
    the recipe holds defaults (fitted to one recording of one fish), the
    sealing command may be given others (`--seed-rule-parameter NAME=VALUE`),
    the effective set is sealed in the task (`seed_rule_parameters`) and
    recorded as `seed_model_binding.seed_rule_parameters` beside the
    defaults (`seed_model_binding.seed_rules.default_parameters`;
    `chamber_assignment.parameters_overridden` lists what differs). The
    validator holds a run to its recorded parameters and, given the task's
    values, to the sealed ones, never to the defaults. A left/right run
    records no `seed_rule_parameters` (its task seals `{}`).
    `python -m fisheye.segmentation.measure_seed_rule_parameters` prints the
    distributions of a seed run's stored measurements for choosing them;
  - reason codes 14 `swim_bladders_overlap`, 15 `chambers_too_close`,
    16 `chamber_not_detected`, 17 `eye_reference_unavailable`,
    18 `chamber_ambiguous` (chamber components) and 19 `eyes_implausible`
    (`eyes_both`) occur only in such runs; a left/right run lists and may
    hold codes 0 to 13 only;
  - `seed_model_binding.seed_rules` is the recipe's rule record and
    `chamber_assignment` repeats it with row counts; `metrics` holds
    `eye_reference_midpoint_xy` `(N, 2)`, `eye_reference_separation_px` `(N,)`,
    `eye_instance_area_px` `(N, 2)`, `eye_pair_area_ratio` `(N,)`,
    `eye_pair_separation_over_sqrt_body_area` `(N,)` and
    `swim_bladder_instance_distance` `(N, 2)` (float64, NaN where not
    measured; distances nearer first; the distances and the two pair ratios
    are kept for refused instances and pairs too) in place of the three `eye_assignment_*` /
    `eye_keypoint_check` arrays; there is no `eye_assignment` attribute, no
    contours and no eye geometry.
- `seed_trained_on_override` (v4, only on a run whose task was sealed with
  `--allow-crops-the-model-was-not-trained-on`): `used` (true), `reason`,
  `model_trained_on_crops` (the model registration's list) and `store_crop`
  (`roi_height`, `roi_width`, `pixel_contract`, `compression_status`). The
  validator requires `store_crop` to describe the crop run as it is and not
  to be one of the listed crops, and, given the sealed task, the record to be
  the sealed one (absent when the task sealed `{"used":false}`). The editable
  run made from such a seed carries the same record under the same name and
  `seed_trained_on_override_source` (`source_stage`, `source_run`); an
  editable run of any other seed carries neither.
- `seed_intermediate.producer.script_sha256` is the hash of the infer script
  file. It changed for every run seeded after 2026-12-25, left/right runs
  included, because the script's recipe table gained an entry; nothing else
  a left/right run holds changed.
- `seed_crop_source` (v4; design
  `docs/design/2026-12-24-seed-crop-compression/README.md`), schema
  `palette.subject_mask_seed_crop_source.v2`, exactly these fields:
  - `schema`, `crop_run`;
  - `pixel_contract` (the name) and `pixel_contract_source` (`authoritative`,
    `declared_roi_pixel_contract` or `declared_roi_pixel_contract_name`);
  - `crop_source_compression`: the compared record, `status`, `kind`, `rule`
    and `qp` only. `qp` is the constant QP of a `constant_qp` record and null
    for every other kind. Lossless is
    `{"status": "recorded", "kind": "lossless", "rule": "palette.orange_crop_lossless.v1", "qp": null}`;
    constant QP 29 is
    `{"status": "recorded", "kind": "constant_qp", "rule": "palette.orange_crop_cqp_gop1.v1", "qp": 29}`;
    a declared-contract run that records no compression is
    `{"status": "not_recorded", "kind": "unknown", "rule": null, "qp": null}`.
    The record is the same whichever attribute of the crop run recorded the
    compression (`source_crop_compression` or `acquisition_encoder_contract`).
    The crop summary's SHA-256 is not part of it;
  - `crop_source_compression_detail`: `codec`, `profile_name`, `tuning`, `qp`
    and `resolved_gop_length` as `crop_consumer.crop_run_row_pixel_sources`
    returned them when the run was written. Information only: the values
    depend on which attribute recorded the compression (null where that
    attribute does not hold a field; the lossless encoder's `qp` is 0 here),
    and nothing compares them. The key must be present with exactly these
    fields;
  - `row_naming`: `row_count`, `named_row_count`, `unnamed_row_count`,
    `unnamed_row_reasons` (the reader's reasons with their counts:
    `sampled_images_full_fallback`, `row_evidence_conflict`, or one run-level
    reason), `named_rows_sha256` (the SHA-256 of the per-crop-row bool
    array's shape and bytes) and `named_by` (`authoritative` when the reader
    named the rows, the declared source when a declared contract covers the
    whole run);
  - `crop_run_publication`:
    `training_crop_materialization_binding_validated` when the crop run is of
    the acquisition-hybrid provider (`training_materialization_provider`
    `sampled_acquisition_crop_video_hybrid`) and passed
    `training_crop_materialization.bind_training_crop_materialization` when
    the seed was written, `not_validated_not_acquisition_hybrid_provider` for
    every other crop run (the validator is not run on those);
  - `model_trained_on_compression` (`not_recorded_by_model_registration`: a
    model registration records crop sizes and contract names, no
    compression), `compression_note` (empty for lossless crops, otherwise one
    sentence saying what the crops are) and `compared_to_sealed_task`.

  The writer runs the crop publication validator, then reads the crop run,
  and refuses when the contract name, the compression record or the row
  naming is not the sealed task's. The validator does the same reading (the
  publication validator included), requires the record, without
  `crop_source_compression_detail`, to equal what the crop run gives now
  and, when the task's values are given, the sealed ones, and requires
  reason 13 on exactly the rows the row naming leaves unnamed. All unnamed
  rows carry the one reason code 13 whatever the reader's reason for them;
  the per-reason counts are in `row_naming.unnamed_row_reasons`. Records of
  the two earlier shapes (schema `.v1` of PR #667 alone, and a `.v2` with
  eight compression fields) were never written to a store; the validator
  refuses them with the differing fields named.
- Eyes are named by `subject_eye_instances_mask_heading_assignment_v2`
  (`attrs.eye_assignment`; per row `metrics/eye_assignment_reference`,
  `metrics/eye_assignment_body_fallback`, `metrics/eye_keypoint_check`). After
  the v1 refusals it refuses a row whose two eye masks have IoU above
  `eyes_overlap_max_iou` (0.05), whose reference-to-eye-midpoint distance is
  below `heading_min_separation_ratio` (1.4) times the eye separation, or
  whose eye axis deviates from the perpendicular to the heading by more than
  `eye_axis_max_deviation_deg` (20). Last, when the swim bladder is the
  reference and a body mask is given (the seed always gives one), it refuses
  `heading_not_away_from_body` when the eye midpoint lies less than
  `heading_min_body_lead` (0.3) heading lengths ahead of the body centroid
  along the heading (a false bladder ahead of the eyes points the heading
  tailward; reviewed rows have at least 0.67). The four limits are constants of the
  prompt recipe (`sam3_text_prompts_v1`), fixed by the sealed
  `prompt_recipe_id`, recorded in `seed_model_binding.eye_rule_limits` and
  checked by the validator against the recipe; they are not separate sealed
  task keys.
- `seed_model_binding`: registered model run id, weights sha256, base weights
  sha256, environment identity sha256, `model_status_at_seal`, prompt recipe,
  score threshold, `seed_method` and `part_outside_body_max_fraction`. The
  validator refuses a run whose score threshold or outside-body fraction is
  not the sealed task's, a valid eye or swim bladder seed on a row without a
  valid body, and a valid one with more than that fraction outside the body. `seed_intermediate` records the intermediate's sha256.
  `seed_payload_sha256` covers `masks_roi`, `mask_probs_roi`, `seed_valid` and
  `seed_reason_code` as written.
- Publication: the training store is a mutable archive, so the writer and the
  validator read it unconsolidated and the completion marker is written
  before any consolidation. When the store root carries consolidated
  metadata, the writer re-consolidates as its last step, and the validator
  (and the editable-run probe) refuse a run that the consolidated view does
  not show complete with the same completion timestamp: a job stopped
  between the marker and the consolidation leaves a run that does not
  validate until the root is re-consolidated.
- The editable run made from a seed by `prepare_refined_subject_run` carries
  `seed_valid` (see "`seed_valid` semantics" in
  `docs/refined_subject_masks_runs_contract.md`), and the training export
  sets `target_valid_channels` false where the seed was invalid and no edit
  was applied. A seed run exported directly is supervised only where
  `seed_valid` is true. Assembly carries the validity of seed-derived source
  components into the assembled run (same section of the refined contract)
  and refuses a seed-derived source that carries none.
- A row that the run's crop run excludes for unnamed pixels
  (`crop_consumer.crop_run_rows_excluded_for_unnamed_pixels`) is never
  supervised, for a seed run, an editable run and a run that is not from a
  seed alike; a crop run with no named row excludes nothing. The merged
  export does not write such a row at all. A
  `promptable_subject_mask_seed_v4` run whose `source_crop_run` cannot be
  resolved is refused by `training_row_validity`. See "`seed_valid`
  semantics" in `docs/refined_subject_masks_runs_contract.md`.
- Retraining a promptable model from reviewed seeds goes through the export
  with `--record-source-selection` and `--split-strategy by_recording`, then
  `fisheye.training.subject_mask_training_zarr_to_coco`, which emits an
  annotation only where the export marks the row valid and never lists an
  unsupervised part as supervised (see "Per-source selection records" and
  "COCO conversion for promptable (SAM 3) training" in
  `docs/subject_mask_training_artifact_contract.md`).

### U-Net subject-mask inference attrs

When a `subject_mask_runs/<run>` entry is produced by the unified U-Net
subject-mask inference path, the run should also record:

- `probability_semantics = "sigmoid_multilabel_logits"`
- `unet_checkpoint_path`
- structured `model_info` when available
- the crop-read provenance attrs already used by other ROI-driven stages, such
  as `source_crop_storage_mode` and `source_roi_read_mode`

ROI pixel/decode provenance:

- `source_roi_image_representation` names the channel layout supplied to the
  model, for example `grayscale_uint8`.
- `source_roi_pixel_contract_name` names the stable pixel contract. Current
  flat-cache subject-mask/keypoint runs should report
  `nv12_luma_plane_uint8` when consuming PyNvVideoCodec NV12 luma crops.
- `source_roi_pixel_contract` is the structured contract payload, including
  decode backend/colorimetry details when known.
- `source_roi_read_mode` records the read surface used by inference, for
  example `materialized_crop_run`, `temporary_cache`, or `flat_bin_roi_cache`.
- `roi_cache_policy` records the requested cache policy for geometry-only crop
  reads.
- `source_roi_cache_used` records whether inference actually read from a cache.
- `source_roi_cache_backend` records the cache layout/backend when a cache was
  used, for example `flat_bin_v1`.
- `source_roi_cache_path` is the effective runtime path read by this job. On
  cluster jobs this may be a node-local scratch copy.
- `source_roi_cache_canonical_path` should be written when an explicit staged
  cache is consumed from a scratch copy; it identifies the durable/canonical
  manifest path represented by the runtime copy.
- `source_roi_cache_expected_archive_path` should be written when the job
  validates a staged cache against an expected source analysis zarr.
- `source_roi_live_acceleration_requested`,
  `source_roi_live_acceleration_effective`,
  `source_roi_live_acceleration_fallback_reason`, and
  `source_roi_live_gpu_chunk_frames` record live geometry-only ROI extraction
  behavior when inference does not read a materialized crop run.

Recommended `run_semantics` for the shipped path:

- `unet_subject_mask_inference`

Current implementation note:

- the shipped U-Net subject-mask path currently supports
  `label_schema_id = "subject_v1_union"` only
- it predicts `["subject_body", "eyes_union", "swim_bladder"]` together
- fully supervised checkpoints may write
  `available_channels = [true, true, true]`
- partially supervised checkpoints must still preserve the canonical schema,
  but any channel without semantic support in that checkpoint should be written
  as an unavailable placeholder:
  - `available_channels[c] = false`
  - decoded `mask_probs_roi[:, c] = 0`
  - optional compatibility `masks_roi[:, c] = 0` if that cache exists
- future U-Net variants may support other schemas such as `subject_v1_lr`, but
  readers must continue relying on `label_schema_id` and `mask_labels`, not
  channel position assumptions

Default analysis-inference mode:

- U-Net subject-mask inference is probability-first by default:
  `mask_probs_roi` is the canonical raw model output and thresholded binary
  `masks_roi` is not materialized unless `--write-masks-roi` is passed
- async output is enabled by default to overlap GPU inference with CPU
  spatial-metric derivation and Zarr writes through a bounded output queue
- `--output-queue-size 2` is the conservative default; larger values can
  increase memory pressure because each queued item contains dense probability
  and thresholded working-mask batches
- Rich progress rendering is disabled by default for agent/log-friendly runs;
  pass `--progress` for interactive progress output
- runs produced this way should record `masks_roi_materialized`,
  `async_output`, and `output_queue_size` attrs so readers and benchmarks know
  which surfaces were materialized
- compatibility/debug options remain available:
  - `--write-masks-roi` to materialize the dense binary threshold cache
  - `--no-async-output` to force the serial writer path
  - `--progress` for interactive terminal progress

Recommended operator command shape:

```bash
scripts/py -m fisheye.segmentation.infer_unet_subject_masks \
  <analysis.zarr> \
  --resolve-model-from-registry \
  --registry /nvme1/palette_registry.sqlite \
  --model-coverage-class dense_all_components \
  --model-component-coverage-key body+eyes+swim_bladder \
  --model-label-schema-id subject_v1_union \
  --crop-run <crop_run> \
  --assignment-keypoint-group refined_keypoints_runs \
  --assignment-keypoint-run <refined_keypoints_run> \
  --device 0 \
  --batch-size 128 \
  --mask-probs-dtype uint8 \
  --mask-probs-chunk-rois 32
```

Observed canary timings on `2026-01-28T23-15-10Z_arena_4_Feeding`
(`19,235` ROIs, `512x512`, 3 channels, `uint8` probabilities, CUDA device 0):

- dense probabilities plus dense `masks_roi`, profiled: `170.4s`
- probability-only without async output: `135.3s`
- probability-only async default output mode: `100.2s`
- probability-only async with on-device spatial metrics on arena 2:
  `89.8s`; `metric_compute` dropped from `30.1s` to `0.003s` in the
  profiled comparison run

Treat these numbers as local workstation/storage guidance, not a contract.
The contract is the artifact behavior: probability-first raw runs may omit
`masks_roi`, and async output must not change array contents or row alignment.

KvikIO / GPUDirect Storage note:

- KvikIO/GDS is experimental for this stage and is not an operator backend yet.
- Use `scripts/py -m fisheye.diagnostics.benchmark_kvikio_gds` outside the
  Codex sandbox before considering a GDS-backed writer on a workstation.
- Current local findings and backend criteria are tracked in
  `docs/kvikio_gds_subject_mask_experiment.md`.

## `available_channels` semantics

`available_channels` is a runtime/source-stage availability declaration, not a
training supervision mask.

Meaning:

- `available_channels[c] == true` means channel `c` contains semantically valid
  predictions or projected labels in this run
- `available_channels[c] == false` means channel `c` is a placeholder channel
  and readers must not treat it as a true negative

Required invariant:

- if `available_channels[c] == false`, then decoded `mask_probs_roi[:, c]` must
  be all-zero
- if an optional compatibility `masks_roi` array exists and
  `available_channels[c] == false`, then `masks_roi[:, c]` must be all-zero

This is intentionally different from training
`target_valid_channels`, which is row-level supervision metadata.

Operational note:

- unavailable channels may represent compatibility backfills today
- intentionally component-scoped runs in the future
- or partially supervised model outputs whose checkpoint does not provide
  semantically trustworthy predictions for every schema channel

In both cases, readers must treat them as unavailable rather than absent.

## Component-Scoped Provenance

Run-level `source_*_run` attrs remain useful coarse lineage pointers, but they
are not sufficient once one `subject_mask_runs/<run>` entry may contain
components materialized from different upstream stages or channels.

Canonical home:

- `components/<component_name>/provenance/`

The provenance subgroup should be attrs-only in v1 unless a later contract
needs per-row component lineage.

Writers should persist component-scoped provenance for every semantically
available component. This becomes effectively required for:

- mixed-source runs
- projection/backfill runs
- future unified runs that combine components from different model families

Required provenance attrs for an available component:

- `source_stage`
  - source stage family such as `subject_mask_runs`, `eye_masks_runs`,
    `refined_eye_masks_runs`
- `source_run`
  - source run id within that stage family
- `source_method`
  - upstream run `method` used to generate the component payload
- `source_channels`
  - list of source channel names used to generate this component

Recommended provenance attrs:

- `source_label_schema_id`
  - the source run's `label_schema_id`
- `projection_mode`
  - required when this component is projected or collapsed from another schema
- `source_created_at_utc`
  - source run creation timestamp when available

Semantics:

- `source_channels` is a list because some projections consume multiple source
  channels
- for single-channel lineage, writers should still use a one-element list
- use anatomical names such as `eye_left` / `eye_right` only when the source
  artifact explicitly carries anatomical left/right identity
- if the source artifact is only an unlabeled positional pair, writers should
  use positional channel identifiers such as `channel_0` / `channel_1` instead
  of anatomical names
- for placeholder components where `available_channels[c] == false`, the
  provenance subgroup may be omitted

Examples:

- A SAM3 body channel should typically record:
  - `source_stage = "subject_mask_runs"`
  - `source_run = "sam_subject_masks_..."`
  - `source_method = "sam_body_mask_inference"`
  - `source_channels = ["subject_body"]`
- An `eyes_union` compatibility projection from left/right eyes should record:
  - `source_stage = "refined_eye_masks_runs"`
  - `source_channels = ["eye_left", "eye_right"]`
  - `projection_mode = "eyes_union_from_lr"`

## Legacy projection/backfill policy

Legacy `eye_masks_runs` and `refined_eye_masks_runs` are retained as historical
data only. The 2026-07-01 severance census found no active recording that still
needed conversion from standalone eye-mask stages to native subject-mask or
subject-shape eye geometry, so routine projection/backfill from these stages is
closed.

Policy after severance:

1. Preserve historical `eye_masks_runs` and `refined_eye_masks_runs` in existing
   zarrs.
2. Do not create new standalone eye-mask runs.
3. Do not use legacy projection/backfill as a normal authoring path.
4. Prefer new eye-capable work through `subject_mask_runs` plus declared
   assignment keypoint lineage, finalized into `refined_subject_masks_runs`.
5. Treat historical projection metadata such as
   `run_semantics = "legacy_eye_mask_projection"` as provenance for already
   converted data, not an instruction to run a new conversion.

## Projection rules from legacy eye-mask stages

Legacy projection/backfill runs may include binary `masks_roi` because the
source artifact is already a binary mask surface. These arrays are
compatibility labels/caches, not native raw model-output masks.

### Projection into `subject_v1_union`

If the source stage is `eye_masks_runs` or `refined_eye_masks_runs` and the
target schema is `subject_v1_union`:

- if source channels are `["eye_left", "eye_right"]`:
  - optional compatibility `masks_roi[:, eyes_union] = union(left, right)`
  - `mask_probs_roi[:, eyes_union] = max(prob_left, prob_right)`
  - `projection_mode = "eyes_union_from_lr"`
- if source channels are a non-anatomical two-eye pair (for example
  `["eye_0", "eye_1"]`):
  - optional compatibility `masks_roi[:, eyes_union] = union(channel_0, channel_1)`
  - `mask_probs_roi[:, eyes_union] = max(prob_0, prob_1)`
  - `components/eyes_union/provenance/source_channels = ["channel_0", "channel_1"]`
  - `projection_mode = "eyes_union_from_pair"`
- if source already provides an eye union channel:
  - copy that channel directly
  - `components/eyes_union/provenance/source_channels = ["eyes_union"]`
  - `projection_mode = "eyes_union_from_union"`

In both cases:

- `available_channels = [false, true, false]`
- `subject_body` probability payload is written as a zero placeholder channel
- `swim_bladder` probability payload is written as a zero placeholder channel
- attrs should record the source eye stage and source run name

### Projection into `subject_v1_lr`

If the source stage is `eye_masks_runs` or `refined_eye_masks_runs` and the
target schema is `subject_v1_lr`:

- source channels must carry anatomical left/right identity
- optional compatibility `masks_roi[:, eye_left] = source_left`
- optional compatibility `masks_roi[:, eye_right] = source_right`
- `components/eye_left/provenance/source_channels = ["eye_left"]`
- `components/eye_right/provenance/source_channels = ["eye_right"]`
- if probability masks also preserve left/right identity:
  - copy them channel-for-channel
- otherwise:
  - write binary-mask probability fallback derived from the refined/source masks
  - `probabilities_encoding = "unit_float"`
- `projection_mode = "eye_lr_from_lr"`

In both cases:

- `available_channels = [false, true, true, false]`
- `subject_body` probability payload is written as a zero placeholder channel
- `swim_bladder` probability payload is written as a zero placeholder channel
- writers must reject `subject_v1_lr` projection from unlabeled two-eye pair
  channels such as `["eye_0", "eye_1"]`

## Reader contract

- `mask_probs_roi` is ROI-local, not full-frame.
- Readers should decode `mask_probs_roi` into semantic probabilities in
  `[0, 1]` regardless of physical dtype.
- Native raw model-output readers should not require `masks_roi`; thresholding
  belongs in an explicit refinement/finalization step.
- If optional compatibility `masks_roi` exists, readers should treat it as a
  derived cache or projected label surface, not as the raw model authority.
- Readers must consult `available_channels` before interpreting an all-zero
  channel as biological absence.
- Full-frame placement must be derived from the source crop geometry.

## Related Contracts

- [subject_mask_training_artifact_contract.md](/home/delahantyj@hhmi.org/gitrepos/palette/docs/subject_mask_training_artifact_contract.md)
