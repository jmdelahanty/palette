# A standard frame base inside the recovered January training stores

- **Status:** draft for the user's decision. No Palette code is written.
- **Owner:** the user. Drafted by the `palette-training-data` session. Last reviewed 2026-12-22, against `main` at `780c58549`.
- **Requested by:** the user, 2026-12-22: "The January recentered boxes should live as a detection run in those training zarrs", "We're not making bespoke datasets are we??", then "We need these frames then, let's make the design".
- **Builds on:**
  - `docs/training_data_workflow.md` ("Boxes centred on a reviewed keypoint", the anchor tool merged in #626).
  - `docs/sampled_training_detection_source_contract.md` and `fisheye.training.training_base_publication` (the standard base).
  - `fisheye.training.recover_merged_training_recording` (the September recovery that made the 52 stores).
- **Evidence:** read-only measurements made on 2026-12-22 from the 52 stores and the merged sets. The scripts are scratch and are not Palette authorities; the numbers are repeated here so the design can be checked without them.

## Problem

The user wants a new detector whose box is centred on the swim bladder, so that small rig crops keep the whole fish in view. It is trained from boxes placed on reviewed swim-bladder points, across all labelled data.

January holds most of that data and cannot take part today:

| Group | Frames | Reviewed swim-bladder point | Box tool accepts the store |
|---|---|---|---|
| January (52 recordings) | 10,942 frames, 10,721 with a reviewed point | yes | no |
| November trial store | 133 | yes | yes |
| RedScare, June | 1,593 | yes | no |
| sleepyfish, May | 952 | yes | no |
| November (other 15), pigmented 12-07, Batman 07-21 | 6,066 | not yet | yes |

Without January the detector starts from 133 frames. January is about four fifths of every reviewed swim-bladder point.

The box tool refuses a January store with "The archive is not a published sampled training base". The standard base is published from the recording's video, and the January recordings and their videos were deleted. What remains per recording is `<recording>_recovered_training.zarr`, made in September from the old merged sets.

## What a January store holds, and what the standard base needs

Each of the 52 stores (schema `palette.training.merged_pose_detect_recovery_source.v1`) holds:

- `recovered_sources/detect`: `images_ds` (640 × 640 `uint8` frames), `bbox_norm_coords` (the reviewed January boxes) and `source_frame_idx`.
- `recovered_sources/pose` (51 of 52 stores): `roi_images` (512 × 512 crops at camera scale), `keypoints_roi` (swim bladder, left eye, right eye) and the box each crop was cut around.
- A digest of every one of those arrays, and the merged sets and manifests they came from.
- Later work written into the same store: a 192 px crop run, and in some stores mask runs and tail-review runs.

These stores are registered (`recovered_training_derivative`) and are already where January review work is written. They are January's training stores in practice.

| The standard base needs | January has |
|---|---|
| `raw_video/images_ds` | Yes, under `recovered_sources/detect/images_ds`, in 16-frame chunks. |
| `raw_video/images_full` (camera frames) | No. Only the 640 px frames survive. |
| `raw_video/original_frame_indices`, the camera frame of each stored frame | No. `source_frame_idx` is the row in the deleted January training store (0, 1, 2, …). The camera frame number is not recorded anywhere that remains. |
| The camera frame size | Not recorded. It is 4512 × 4512: the 512 px crops match the 640 px frames at exactly that scale (see "Checks"). |
| A named pixel decode contract | No. The merged set records no decode backend. |
| The video it was built from | Deleted. The source is the merged detector set `detect_cedar_shadow_v007`, bound by manifest digest. |

`images_full` is required today by the box tools' base guard, by box acceptance (`accept_detect_review`, for the frame count only) and by everything that cuts crops.

## Decisions already made by the user

1. The re-centred boxes live as a detection run in each recording's training store. No bespoke dataset (2026-12-22).
2. Training data is produced only through the normal workflow; no one-off tool writes a training store (2026-12-15).
3. There is one training store per recording; never a second base or per-stage copies (2026-12-20).
4. A training store never carries incorrect pixel-contract information (2026-12-19).
5. New code that makes or changes a file format goes through the user (2026-12-09).

## Design

### 1. One store: the base is added inside the recovered store

The standard surface is written into the existing `<recording>_recovered_training.zarr`. No second store is made beside it, which keeps decision 3.

Nothing already in the store is changed. Every existing array keeps its bytes, and the tool proves it by recomputing the recorded digests before and after.

### 2. A second, declared kind of base: the recovered frame base

A new publication record, `palette.recovered_training_frame_base` version 1, sits beside the existing `palette.sampled_training_base_publication`. It is a different kind on purpose: it must never be mistaken for a base decoded from video.

It writes, under `raw_video`:

- `images_ds`: the 640 px frames, pixel for pixel from `recovered_sources/detect/images_ds`, in the standard one-frame chunks with the standard storage-contract declaration. The tool checks the pixel digest of the copy against the digest already recorded in the store.
- `original_frame_indices`: `source_frame_idx`, with `frame_index_domain = "legacy_training_sample_row"`. That value already exists in Palette for exactly this meaning (the labeling pages show it as "source training row").
- `original_resolution = [4512, 4512]`, declared with its evidence (design section 5).
- No `images_full`.

The publication record states, in fields a reader can test:

- `frames_available: ["images_ds"]` and `camera_frames_available: false`.
- `pixel_provenance: "legacy_merged_export"` and `pixel_contract: null`. No decode backend and no range claim is made, which keeps decision 4. A consumer that requires a named pixel contract refuses this store.
- The source: merged set id, export run, manifest digest, and the digests of the source arrays.
- `stage_selector_eligible: false`.

### 3. Who may read a recovered frame base

One shared function answers "what are this base's frames": frame count, camera frame size, the index of each frame and its domain, and which pixel surfaces exist. It accepts either kind of base. `require_candidate_training_base` (the box tools) and `accept_detect_review` call it instead of reading `images_full` themselves.

| Consumer | On a recovered frame base |
|---|---|
| Box import, box seeding from a keypoint, box review, box acceptance | Works. These need frame count, frame size and 640 px frames only. |
| Merged detector export | Works; it already reads `images_ds`. The export must record that the frames have no pixel contract. |
| Detector step of the chain | Not needed (the boxes exist). Refuses. |
| Crop publisher, keypoint and mask crops, anything reading camera pixels | Refuses, naming the reason: "this base has no camera frames". |

This is an enforcement change in two existing tools and a refusal added to the tools that need camera pixels. Standard bases must behave exactly as before; that is a preservation test, not an assumption.

### 4. The reviewed January boxes become a detection run

The boxes in `recovered_sources/detect/bbox_norm_coords` are written as `refined_detect_runs/<run>` through the existing writer (`write_curated_refined_detect_surfaces`), one box per frame.

Their review is historical: the September recovery admitted them under `require_approved/manual_from_historical_manifest`. The run records that as its review status, with `method: "recovered_historical_review"` and the manifest digest as evidence. It does not claim a review happened in December. Question 2 asks whether that is acceptable.

### 5. Swim-bladder boxes from the reviewed points

The anchor tool from #626 gains a second declared source of reviewed points: the recovered pose rows. For a recovered frame base it reads `recovered_sources/pose` and places each point on the camera frame by the rule the January crop code used:

- crop origin x = `int(box centre x × 4512) − 256`, and the same for y. A crop that crosses the frame edge was zero-padded, not shifted, so the rule holds at the edge too (1,401 of 10,721 rows).
- point on the camera frame = crop origin + point in the crop.

The rule is read from the crop code at the commit the January export recorded (`f867543e`, `src/fisheye/tracking/crop.py`). It is recorded on the run as `legacy_crop_origin_int_centre_minus_half_v1`.

Because the rule comes from old code and not from a stored origin, every row is checked before it is used: the 512 px crop, reduced to the 640 px frame's scale, must match the frame at the place the rule gives. A row that fails is left out and counted; it never gets a box. The threshold and the counts are recorded on the run.

Everything else is the existing tool: the box is the median width and height of that store's accepted boxes, centred on the point, cut at the frame edge, written as an unreviewed candidate `refined_detect_runs/<run>` for the user's box review and the existing acceptance.

Frames with no pose row (221, including the one store with no pose rows) get no swim-bladder box.

### 6. Checks made for this design (read-only)

- All 52 stores hold 640 × 640 frames; 10,942 frames and 10,721 pose rows in total.
- Pixel match of the crop-placement rule: on 174 sampled rows the correlation between crop and frame was above 0.9 on every row (median 0.985); the same crops placed 20 px away scored 0.36.
- The swim-bladder points in the stores agree with the later five-point reviewed set: 10,483 shared rows, median distance 0.8 px on the camera frame, largest 4.3 px. They are the same labels.
- `source_frame_idx` is strictly increasing in the store examined and starts at 0.

The 174-row sample is not proof for all rows. The per-row check in section 5 is what makes the claim hold for every box written.

### 7. Tests

- Preservation: every standard base in the test fixtures gives the same answers and the same refusals as today through the box tools and acceptance.
- Preservation: every existing array digest in a recovered store is unchanged after the base is added.
- A recovered frame base is accepted by box import, the anchor tool and acceptance, and refused by the crop publisher and the detector step, each with its reason.
- Malformed cases: a copy whose digest differs from the recorded one, a frame index that is not increasing, a store already holding `raw_video`, a store whose recorded source digests no longer match.
- The crop-placement check: a correct row passes, a row shifted by 20 px fails, an edge row is compared on its in-frame part only.

### 8. Rollout

1. Code PR (the base kind, the shared reader, the two tool changes, the anchor source, tests, docs), through the user.
2. One store on a scratch copy, end to end, with the digests and counts reported.
3. One real store on the user's word, then the other 51.
4. Box review of the swim-bladder runs by the user (question 3), then acceptance.

The stores are already registered, so no registry schema change is needed. A rescan after the runs are written is a live registry write and needs the user's word.

### What this design does not do

- It does not recreate camera frames or claim a decode contract for January pixels.
- It does not move January keypoints into `refined_keypoints_runs` or make new crops.
- It does not build the merged detector set or train the detector.
- It does not cover RedScare or sleepyfish. Those stores have camera frames and lack only the publication record; that is a smaller, separate change, and sleepyfish also has its open pixel-range question.

## Questions for the user

1. **One store or two.** Recommended: add the base inside the existing `<recording>_recovered_training.zarr` (section 1). The alternative is a new `<recording>_training.zarr` beside it, which gives January two training stores per recording.
2. **The historical box review.** Recommended: carry the January approval as "recovered historical review", clearly marked (section 4). The alternative is that the user re-reviews 10,942 frames of boxes that were already approved in January.
3. **Review of 10,721 new swim-bladder boxes.** They are placed by rule on reviewed points, so the review is a check on the rule. Options: review every frame; or review a stated sample per store and accept the store on that. This needs the user's answer because acceptance today means the reviewer saw the run.
4. **Pixels without a contract in a deployment detector.** The current detector (v004) is already trained on these same frames. Is it acceptable for the new set to include them, marked as having no pixel contract, or should January be weighted or held out at export?
5. **The 221 frames with a box and no point.** Recommended: leave them out of the swim-bladder run. The alternative is a model-derived point with review, which the user agreed to in principle for unlabelled frames on 2026-12-22.
6. **Failing rows.** Recommended: a row that fails the crop-placement check is dropped and counted, and the store still completes. The alternative is to refuse the whole store on any failure.

## Decision log

- 2026-12-22: drafted after the user's "let's make the design". No code written.
