# TailCycleNet as a production keypoint model for whole recordings

- **Status:** draft
- **Owner:** palette-tailcycle session (for Jeremy Delahanty, maintainer); last reviewed 2026-12-20
- **Builds on:** `2026-12-19-tailcyclenet-candidate-keypoints` (draft PR #567: the pixel mapping, the pinned
  TailCycleNet environment, the csub trials); the whole-recording keypoint chain on main
  (`fisheye.utils.run_whole_recording_keypoint_terminal`, `fisheye.utils.finalize_whole_recording_keypoint_v2`,
  planner `fisheye.cluster.whole_recording_analysis`). Investigation and evidence: phd-projects
  `universal-pose-model/problems/upm-bb3b.md`, `upm-bm39.md`.
- **Supersedes / superseded by:** none. The candidate-label design (#567) stays separate; the two share the pixel
  mapping and the TailCycleNet environment only.

## 1. What this is for

Jeremy, 2026-12-20: "I'd also like to try prioritizing running tailcycle for keypoint runs for Li and Xiao as part of
palette. Tailcycle's model is far superior to the currently trained yolopose model and the sooner we can have cluster
jobs write tailcycle outputs to palette's datastores directly, ideally using the 19 keypoint model, the better it will
be."

This design adds TailCycleNet as a second model that can fill the keypoint step of the whole-recording chain. A
cluster job runs Lili Karashchuk's 19-point model on every crop row of one recording and hands the result to the
existing finalizer, which publishes the same four members the 5-point model publishes today (raw keypoints, quality,
refined keypoints, body frame).

Not in scope: candidate labels in training zarrs (#567); retraining TailCycleNet; a registry model-family column;
any consumer of the tail and fin points (none exists yet); activating a keypoint bundle or changing which bundle masks
are assigned from (full-pipeline-runner's chain, section 7).

**Change class:** new interface. One new producer module and one new preprocessing profile. The finalizer, the
terminal receipt grammar, the crop runs, the flat ROI cache and every existing 5-point run are unchanged. Nothing here
activates a selector or writes the registry.

## 2. Facts this design rests on

**Code (Palette main `6d2811d89`, read 2026-12-20; none of it run for this design).**
- The finalizer reads a terminal artifact: a Zarr tree with `keypoint_terminal_runs/<id>` holding twelve arrays, and
  `terminal_receipt.json` (`palette.keypoint.whole_recording_terminal`, version 3 for cache-fed pixels).
  `_load_terminal` checks the receipt schema and digest, `status`, the bound archive and crop run, that the cache
  manifest file still has the recorded SHA-256, that the run is complete and selector-ineligible, and the twelve
  array hashes. It does not look at how the arrays were computed.
- `clip_terminal_result_from_yolo_arrays` checks `instance_key` (uint64), `source_crop_row_ids` and `frame_indices`
  (int64) row by row against the crop run, `detection_success` (bool) and the failure codes, then narrows
  `keypoints_roi`, `keypoint_confidences`, `confidence` and `pose_bbox_xyxy_roi` to float32. The keypoint count comes
  from the pose-model binding, not from the function.
- `build_explicit_pose_model_schema_binding` binds any skeleton to a model file by SHA-256. No registry row is needed.
- The preprocessing evidence is a `KeypointPreprocessingReference` (profile id, version, input mode, document). The
  finalizer validates its shape and digest and carries it; it does not require the profile to be the YOLO one.
- When the pixel provider (the hybrid crop run) differs from the geometry crop run, the finalizer also requires the
  cache manifest's `source.crop_run_reference` to equal the live provider reference and
  `preprocessing.document.roi_provider` to match the provider's record. The YOLO producer gets both from
  `validate_crop_run_provider_record` and the cache manifest; a TailCycleNet producer can do the same.
- The `yolo_pose` method filter appears only in training-prep and legacy tools (`zarr_yolo_dataset_loader`,
  `prepare_keypoint_training_from_registry`, `run_keypoints_batch`, `visualize_keypoints`). Nothing in the
  whole-recording chain filters on it.
- `configs/fisheye/pose_schemas/head_tail11_fins_v2.json` defines the 19 labels. Heading and body frame take
  `swim_bladder`, `eye_left` and `eye_right` by label; all three are in the 19-point skeleton.
- Palette pins `torch>=2.5,<2.6`; TailCycleNet needs `torch>=2.9`. TailCycleNet is run as a separate program from its
  pinned environment and is never imported.

**Measurements (2026-12-20; evidence under `universal-pose-model/evidence/upm-bb3b/`).**
- Ten minutes of 2026_10_17_12_06_15 Cam2010093 on one L4 (csub job 156912295): 60,000 frames in 701 s
  (85.6 frames/s), 19 points on every frame, every window ok. A 543,596-frame stream is about 1 h 46 min of inference.
- Eye points against the mask eye-blob centres, same 59,925 rows, median distance: TailCycleNet 1.62 px, 5-point
  padded 2.37 px, 5-point unpadded 4.50 px. With the tail bent over 120 degrees: 1.74, 5.91, 7.13 px.
- On the tightest C-bends TailCycleNet's eye points collapse onto the midline or one eye, and the tail trace can
  tangle, while its visibility output stays near 1 (contact sheet in `evidence/upm-82ro/`). Its confidence head is
  untrained.
- The model was trained on frames whose pixels had been stretched: `y' = clip(round((y - 16) * 255 / 219), 0, 255)`
  applied to the stored full-range luma. A retagged stream copy decoded by TailCycleNet reproduces that mapping
  within 1 grey level (checked on frames 330000, 360000, 389999; a neighbouring frame differs by 55-222).
- The flat ROI cache holds contract pixels: cache rows 329988-330051 equal the crop video's raw luma for frames
  330000-330063 byte for byte.
- Geometry on that stream: the geometry and hybrid crop runs have the same 543,571 rows. 543,543 are live-crop rows;
  28 come from the full video; 25 video frames have no row. So the crop video alone cannot cover every row. The cache
  can.

## 3. Design

One new GPU job per recording replaces the YOLO terminal job. Everything before it (crop runs, cache build) and after
it (finalizer, masks, cleanup) is the existing chain.

```
flat ROI cache ──► TailCycleNet terminal job ──► terminal artifact ──► existing finalizer ──► raw, quality,
(existing job)     (new, this design)            (same grammar)        (unchanged)            refined, body frame
```

### 3.1 The terminal job: `fisheye.utils.run_whole_recording_tailcyclenet_terminal`

Same inputs as the YOLO terminal job where they mean the same thing (recording, analysis zarr, crop run, cache
manifest, provider record digest, terminal run id, terminal output, scratch root), plus the TailCycleNet environment
path, the model path and its expected SHA-256. It does five things on the node:

1. **Bind inputs.** Read the cache manifest and build the same cache evidence the YOLO job builds (manifest and payload
   digests, shape, dtype, pixel contract). Validate the crop provider record. Hash the model file and refuse if it
   differs from the expected SHA-256. Read the environment's `IDENTITY.json` (TailCycleNet commit and lock digest).
2. **Stage pixels.** Copy the cache payload to node scratch with a streamed SHA-256, as the YOLO job does. Apply the
   declared mapping in Palette and stream the mapped rows, in crop-row order, into one lossless full-range video on
   node scratch (libx264 `-qp 0`, every frame a keyframe), plus whole-crop boxes. Row `i` of the crop run is video
   frame `i`. No image files are written and no recording video is decoded. After encoding, the job decodes a fixed
   sample of frames the way TailCycleNet does and requires them to equal the mapped cache rows exactly.
3. **Run TailCycleNet** as a subprocess: `<env>/tcn infer --videos <video> --boxes <boxes> --dataset-name
   zebrafish-19pt-head-tail11-fins --max-animals 1 --out <scratch>/pred`. Palette records the exact command, exit
   code and the hashes of the prediction files.
4. **Adapt.** Read `points2d.pq` and write the twelve arrays (section 3.2) into a scratch `keypoint_shard_runs/<id>`
   group, completed and selector-ineligible.
5. **Seal and publish the terminal tree** with the existing `_publish_terminal_tree` mechanics and a version 3 receipt
   whose payload has the same keys as today. `model` carries the explicit binding and the TailCycleNet identity;
   `preprocessing` carries the new profile (section 3.3).

Shared mechanics (cache evidence, crop shell staging, terminal tree publication) move from the YOLO module into a small
shared module that both producers call, in a separate behavior-preserving change with the YOLO job's receipt bytes as
the golden test. They are not copied.

### 3.2 The twelve arrays, for N crop rows and K = 19

| array | value |
|---|---|
| `instance_key`, `source_crop_row_ids`, `source_acquisition_frame_index`, `frame_indices` | copied from the crop run, row order unchanged |
| `keypoints_roi` | TailCycleNet x, y in crop pixels; a point outside `[0, 384)` or not finite becomes NaN |
| `keypoints_img` | `keypoints_roi` + the row's `roi_coordinates_full` |
| `keypoint_confidences` | TailCycleNet `visibility_probability`; NaN where the point is NaN |
| `confidence` | row score (question 2) |
| `pose_bbox_xyxy_roi`, `pose_bbox_xyxy_img` | extent of the finite points, padded and clipped to the crop; TailCycleNet has no box output |
| `detection_success` | false when the row's window did not finish `ok`, or when `swim_bladder`, `eye_left` or `eye_right` is NaN |
| `pose_failure_codes` | 0 on success; an existing code on failure (question 3) |

Every crop row is present, as the receipt's `row_terminal_semantics` requires. The adapter refuses if the prediction
table does not have exactly one animal and K points for each of the N images.

### 3.3 Model and preprocessing identity

- **Binding:** `build_explicit_pose_model_schema_binding` with the model file's SHA-256, skeleton
  `head_tail11_fins_v2`, `model_kpt_shape [19, 3]`, the 19 labels and the schema's edges. The assertion id names the
  TailCycleNet run and dataset name.
- **Preprocessing profile:** `tailcyclenet_flat_cache_v1`, input mode `flat_bin_node_scratch`. Its document records the
  cache digests and pixel contract, the provider record, the mapping by name (`limited_to_full_stretch_v1`) and
  formula, the staged video encoding and its frame check, the TailCycleNet commit, lock digest and environment path, the command, and
  `box_prompt: whole_crop`. It states `matches_roi_pixel_contract: false`: the model sees mapped pixels, and the
  stored pixels stay contract pixels.
- **Model file:** the packaged copy
  `/groups/johnson/johnsonlab/jeremy/models/pose/tailcyclenet_delahanty_zebrafish_ff_pose_60k_20261215/pose_checkpoint_last_packaged.pth`
  (SHA-256 `2fbaf40b…ea87c7`, 1.4 GB, read-only, `IDENTITY.json` beside it with the source run, the source
  checkpoint's SHA-256 and the packaging command). Not registered; jobs bind it by digest and refuse on a mismatch.

### 3.4 Planner

`fisheye.cluster.whole_recording_analysis` gets a keypoint-model choice. With `tailcyclenet` it builds this job in
place of the YOLO terminal job, with the same dependencies and the same downstream jobs. It uses bsub like the rest
of the chain. Resources from the trial: one L4, 8 cores, 64 GB, about 2.5 h for a 543,596-frame stream. The planner
change is made with full-pipeline-runner, which owns that module's use.

## 4. What must stay identical, and what changes

- Identical: every existing 5-point run and receipt; the finalizer; the terminal receipt grammar and version; cache
  manifests; crop runs. The YOLO terminal job's output for a fixed input stays byte for byte the same after the shared
  module is extracted.
- New: a second producer of version 3 terminal artifacts; one preprocessing profile id; one explicit model binding.
- A TailCycleNet chain is published as production candidates, selector-ineligible, exactly as the finalizer publishes
  today. Activation is a separate, reviewed step.

## 5. Decisions and the one open question

Decided by Jeremy on 2026-12-20:

1. **Staged format: one lossless video of already-mapped pixels, not PNGs.** Jeremy on the PNG option: "the very
   first step is to decode the entire video to pngs and only then start? That sounds terrible". Writing about 540,000
   image files bought only exact control of the model's input pixels. A lossless full-range video of pixels Palette
   has already mapped gives the same exactness in one file: on 6,000 frames it decoded in TailCycleNet's decoder
   (`to_ndarray(format="rgb24")`) with a maximum difference of 0 from the mapped pixels, encoded at about 2,400
   frames/s on 8 cores (under 4 minutes for a 543,571-row recording) and took about 98 KB per frame (about 53 GB on
   node scratch, the size of the crop video itself).
2. **Row score:** the smallest visibility among `swim_bladder`, `eye_left` and `eye_right` ("I agree").
3. **Failure codes:** reuse `KEYPOINT_PAYLOAD_MISSING` for a window that did not finish and
   `INSUFFICIENT_KEYPOINT_COUNT` for a missing head point; no new codes ("I agree").
4. **Model file:** one packaged copy under Jeremy's models folder ("I agree, lili is okay with the copy"). Made the
   same day (section 3.3). On a 64-frame segment its predictions equal those from Lili's run folder in every column.

Still open:

5. **C-bend frames.** Visibility does not flag the frames where the head points are wrong. Recommendation: publish as
   is for the first recording, and add a geometric check (eye separation, eye to swim-bladder distance) as a quality
   input afterwards, measured against the bend-frame lists in `upm-82ro`.

   Evidence and direction since (2026-12-21). On the whole recording the stored quality member (policy
   `observation_local_baseline`: flags for low confidence and source failed only; temporal and heading metrics
   forbidden) marks exactly the 126 rows where the padded 5-point model returned nothing. A one-off script over
   TailCycleNet's own points marks about 1,800 more frames: eye separation more than 30% off its median (585 frames),
   a tail segment over three times its usual length (970), tail length more than 30% off (759); head visibility falls
   below 0.5 on 7 frames. Jeremy on that policy: "this was meant to only be assuming the case of randomly sampled
   frames, but from a full prediction on a video where that temporal information is readily available, it was meant to
   be a method eventually. I think I just never got around to it". So the intended answer is a second, versioned
   quality policy for whole-recording runs with geometry and temporal metrics, driven by the run's pose schema so it
   serves every skeleton. It is a persisted-grammar addition to the quality member and needs its own design note and
   owner; it is not part of this design's PRs. Until it exists, TailCycleNet runs are published with the baseline
   policy, which will mark almost nothing.

## 6. Validation before any recording is published

1. Extraction of the shared mechanics: the YOLO terminal job's receipt and arrays unchanged on a fixed input.
2. Adapter unit tests on synthetic predictions: row order, NaN rules, out-of-crop points, a failed window, a missing
   head point, wrong animal or point counts refused.
3. Tampered inputs refused: changed model file, changed cache payload, a cache for another crop provider, a prediction
   table with a missing row.
4. Mapped-pixel video against the retagged crop video on the 60,000 trial frames: points agree within the smoke
   test's bound (median about 1 px), and the measured encode and inference speeds are recorded.
5. One recording end to end (2026_10_17_12_06_15 Cam2010093): cache build, terminal job, finalizer, four members
   published as candidates; then the eye comparison of section 2 on the whole recording, including the 28 rows the crop
   video cannot supply.
6. The same recording through mask finalization in the order section 7 gives, before any batch.

## 7. Order with the mask chain

full-pipeline-runner, 2026-12-20: eye angles accept only masks whose eyes were assigned from a keypoint successor
published from the raw member of the active keypoint bundle. For a TailCycleNet run to feed eye angles the order is:
finalize the four members, activate that keypoint bundle, publish the successor, then finalize masks against the
successor. That order and the activation are full-pipeline-runner's and Jeremy's; this design only has to deliver a
terminal artifact the unchanged finalizer accepts.

### 7.1 The coordinate successor described only Ultralytics models (fix merged 2026-12-21)

**Update, 2026-12-21:** the proper fix chosen below is merged as #597 (`eb0123237`): a second `model_preprocessing`
implementation for an external program fed Palette-staged frames, selected by this design's preprocessing profile.
The adapter's document carries the fields it checks (#595). Not yet shown on real data: no TailCycleNet raw member
had been through the successor at that point. The original finding is kept below as the record.

**Shown on real data, 2026-12-21 (scratch copy only).** The first published TailCycleNet run
(`keypoints_tailcyclenet_kp_canary_20261221_v1` on 2026_10_17_12_06_15 Cam2010093, 543,571 rows) went through the
coordinate successor on eye-angles-troubleshooter's scratch copy with no change to its four members: inspection
ready after a scratch-only bundle activation; apply complete in about five minutes; stored context schema version 3
with implementation `palette.keypoint_external_program_staged_frames.v1`; ROI coordinates equal the raw run's. Not
yet run: the cluster entry point (`fisheye.cluster.keypoints.recording_authority`, on #557) with a TailCycleNet run.
Activating a TailCycleNet bundle on a real store replaces the active keypoint authority and is the maintainer's
decision.

Checked 2026-12-20 on main `6d2811d89` by calling the successor's three model-side checks with the TailCycleNet
binding, preprocessing reference and packaged checkpoint (no store touched):

- `_model_artifact` accepts the packaged checkpoint (it hashes the file and compares the bound digest).
- `_keypoint_semantic_attrs` accepts the 19-point binding, including the heading rule derived from the labels.
- `resolve_keypoint_preprocessing_runtime` **refuses** the `tailcyclenet_flat_cache_v1` preprocessing: "Keypoint
  preprocessing lacks model_input_transform." It also requires a submitted input mode of `numpy-list` or `tensor`.

Behind that check, `fisheye.shared.keypoint_coordinate_publication` persists a `model_preprocessing` record whose
fields are statements about Ultralytics (`submitted_input_mode`, `ultralytics_internal_uint8_to_float_v1`,
`luma_repeated_to_three_rgb_channels_v1`, `ultralytics_result_xy_postprocessed_to_submitted_input_px_v1`), and its
reader accepts only those two input modes. Putting an identity transform and `numpy-list` in the TailCycleNet document
would get past the check and store statements that are false for this model. This design does not do that.

Consequence: the four members can be finalized from a TailCycleNet terminal artifact, but a TailCycleNet keypoint
bundle cannot yet get a coordinate successor, so masks cannot be assigned from it and eye angles cannot use it.

**Decided (Jeremy, 2026-12-20): the proper fix ("The proper fix is better"), owned by the
eye-angles-troubleshooter session ("Lets let the troubleshooter take it").** The interim was not asked for, so no
TailCycleNet run is published before the fix exists. The two options as put to him:

- **Interim:** publish the TailCycleNet members as candidates beside the padded 5-point chain and leave the 5-point
  bundle as the one masks are assigned from. Heading, position and tail points from TailCycleNet become available;
  eye angles keep working as today. The two models disagree on which eye is left on 12 of 59,925 trial rows.
- **Proper fix:** a second, versioned `model_preprocessing` implementation for a model that reports coordinates in
  native crop pixels from Palette-staged input, with its own branch in `resolve_keypoint_preprocessing_runtime` and in
  the persisted-context reader. This changes a persisted grammar in the coordinate contract, so it needs its own
  design note, an explicit version, and the coordinate contract's owner.

## 8. Staging

- **PR 1:** extract the shared terminal mechanics from the YOLO producer (behavior-preserving, golden test).
- **PR 2:** the adapter (predictions to twelve arrays) and the preprocessing profile, with unit tests. No cluster use.
  Open as draft PR #595; built first because it adds files only.
- **PR 3:** the terminal job module and its tests with a fake `tcn`.
- **PR 4:** the planner choice, with full-pipeline-runner.
- **Separate PR, owned by eye-angles-troubleshooter:** the second `model_preprocessing` implementation of section 7.1.
  Required before a TailCycleNet bundle can be activated.
- Then validation items 4 to 6, each needing Jeremy's go-ahead for the cluster jobs.

## 9. Decision log

- 2026-12-20: Jeremy made production runs for Li and Xiao the priority, ahead of candidate labels.
- 2026-12-20: Jeremy approved a 10-minute trial ("We can do that submission first just to test"), then a
  whole-recording inference run that writes no Palette store ("Lets do it"; csub job 156913454).
- 2026-12-20: Jeremy's condition, relayed by full-pipeline-runner: the padded 5-point trial through mask finalization
  first, then one TailCycleNet recording. full-pipeline-runner reports the condition met the same day.
- 2026-12-20: Jeremy rejected staging PNGs for whole recordings and agreed the row score, the failure codes and the
  packaged model copy (section 5).
- 2026-12-20: the coordinate successor refuses a TailCycleNet run (section 7.1). Jeremy chose the proper fix and gave
  it to eye-angles-troubleshooter.
- 2026-12-21: Jeremy confirmed that richer keypoint quality checks for whole-recording predictions were always
  intended (section 5, item 5). No owner yet.
- 2026-12-21: #595 (adapter) and #596 (terminal job) merged. First run published and validated as candidates on
  2026_10_17_12_06_15 Cam2010093 (label `tailcyclenet_kp_canary_20261221_v1`): 543,571 rows, all successful; the
  successor then passed on a scratch copy. Planner choice, cache build and cleanup are on a branch awaiting #557.
- 2026-12-20: palette-tailcycle owns this design and the terminal producer; full-pipeline-runner owns the planner's
  use and the finalization chain.
