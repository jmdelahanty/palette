# A standard frame base inside the recovered January training stores

- **Status:** questions 1 to 3 and 5 decided by the user on 2026-12-23 (see "Decision log"); question 4 is open and does not block the code. Implementation follows in a separate code PR.
- **Owner:** the user. Drafted by the `palette-training-data` session. Last reviewed 2026-12-23, against `main` at `01d76aef0`.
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
| `raw_video/original_frame_indices`, the camera frame of each stored frame | No. `source_frame_idx` is the row in the deleted January training store. In all 52 stores it is exactly 0, 1, 2, … with no gap. The camera frame number is not recorded anywhere that remains. |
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

All 52 stores carry consolidated metadata that lists every group they hold today. Each tool that adds a group refreshes it as its last step, so a reader of the consolidated view never sees a store without its newest groups.

### 2. A second, declared kind of base: the recovered frame base

A new publication record, `palette.recovered_training_frame_base` version 1, sits beside the existing `palette.sampled_training_base_publication`. It is a different kind on purpose: it must never be mistaken for a base decoded from video.

It writes, under `raw_video`:

- `images_ds`: the 640 px frames, pixel for pixel from `recovered_sources/detect/images_ds`, in the standard one-frame chunks with the standard storage-contract declaration. The tool checks the pixel digest of the copy against the digest already recorded in the store.
- `original_frame_indices`: `source_frame_idx`, with `frame_index_domain = "legacy_training_sample_row"`. That value already exists in Palette for exactly this meaning (the labeling pages show it as "source training row").
- `original_resolution = [4512, 4512]`, declared with its evidence (design section 5).
- No `images_full`.
- No `downsample_method` and no `downsample_transform`. How January's 640 px frames were resized is not recorded, so none is claimed. The merged export already accepts a source with a recorded frame size of the same aspect ratio and no recorded transform.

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
| Detector step of the chain | Not needed (the boxes exist). Publishing a registered detector run refuses, naming the reason. |
| Crop publisher, keypoint and mask crops, anything reading camera pixels | Refuses, naming the reason: "this base has no camera frames". |

This is an enforcement change in two existing tools and a refusal added to the tools that need camera pixels. Standard bases must behave exactly as before; that is a preservation test, not an assumption.

### 4. The reviewed January boxes become a detection run

The boxes in `recovered_sources/detect/bbox_norm_coords` are written as `refined_detect_runs/<run>` through the existing writer (`write_curated_refined_detect_surfaces`), one box per frame.

Their review is historical: the September recovery admitted them under `require_approved/manual_from_historical_manifest`. The user decided on 2026-12-23 that this approval carries over.

The run is accepted by the existing acceptance command, which gains a stated *review basis*:

- `method` stays `manual`. That is how the boxes were reviewed in January, and Palette's four review methods (`manual`, `algorithmic`, `hybrid`, `spotcheck`) are not extended.
- `review_basis: "recovered_historical_review"` says the review was carried over and not repeated. The acceptance copies the evidence from the run's own record (merged set, manifest digest, review gate) and refuses a run whose record does not carry it.
- The acceptance time is the time of the record, not of the review, and the notes say so.
- The earlier review covers the recovered boxes and nothing else. At acceptance the run's boxes are read and compared, row for row, with `recovered_sources/detect/bbox_norm_coords`, and that array with the digest the recovery recorded. A run edited after it was seeded (a moved box, a box on another frame, an added or removed row) is refused; it is accepted after a review session like any other edited run.

### 5. Swim-bladder boxes from the reviewed points

The anchor tool from #626 gains a second declared source of reviewed points: the recovered pose rows. For a recovered frame base it reads `recovered_sources/pose` and places each point on the camera frame by the rule the January crop code used:

- crop origin x = `int(box centre x × 4512) − 256`, and the same for y. A crop that crosses the frame edge was zero-padded, not shifted, so the rule holds at the edge too (1,401 of 10,721 rows).
- point on the camera frame = crop origin + point in the crop.

The rule is read from the crop code at the commit the January export recorded (`f867543e`, `src/fisheye/tracking/crop.py`). It is recorded on the run as `legacy_crop_origin_int_centre_minus_half_v1`.

The corner is known to within one camera pixel, and the run records that. The product is taken in `float32`, as the old code did with the stored box; one other code path of that commit truncates after the subtraction, which differs by a pixel for a crop that crosses the top or left edge. One camera pixel is 0.14 px of the stored frame, well inside the 0.8 px agreement between the two reviewed keypoint sets.

Because the rule comes from old code and not from a stored origin, every row is checked against its own frame before a box is written. Two checks, both on the 640 px frame:

- **Place.** The in-frame part of the 512 px crop, reduced to the frame's scale, is searched for within 6 px of where the rule puts it. The best match must be within 2.5 px of the rule's place (about 18 camera pixels), with a match score of at least 0.7.
- **Fish.** A 128 px window around the anchor point in the crop must match the frame at the rule's place with a correlation of at least 0.9.

Both thresholds were set from the measurement over every row (section 6), with a margin. They guard against a wrong origin or a wrong frame; they are not a sub-pixel measurement. The thresholds, and each store's worst values, are recorded on the run.

Everything else is the existing tool: the box is the median width and height of that store's accepted boxes (the run of section 4), centred on the point, cut at the frame edge, written as `refined_detect_runs/<run>`.

**Acceptance.** The user decided on 2026-12-23 to accept these boxes directly, because each is placed by rule on a keypoint the user labelled by hand. The existing acceptance command records `method: algorithmic` and `review_basis: "derived_from_reviewed_keypoints"`, and copies the keypoint source and the check results from the run's record. It does not claim that a person looked at each frame.

The keypoints' review covers the boxes the rule placed and nothing else. When the tool writes a run it records a digest of the boxes and frame indices as stored (`written_boxes` in the run's record, digest rule `palette.ndarray_payload.v1`). At acceptance the run's boxes are read and digested again; a run whose boxes changed after seeding is refused. A run whose record has no such digest was made before it existed and is refused by name on this basis: it is seeded again, or accepted after a review session. The one such run is `refined_swim_bladder_boxes_nov_20261222_v1` on the November trial store. The record's schema versions are unchanged; `written_boxes` is an added field that only this acceptance reads.

**Every frame needs a box.** Acceptance on a training store requires each frame to have a box or a reviewed "no fish" decision. A frame with a fish and no swim-bladder point is neither, and marking it "no fish" would teach the detector something false. So the tool writes a store's swim-bladder run only when every frame of the store has a point that passes both checks, the same rule the tool already applies to standard stores. Where that fails it writes nothing and reports the frames.

Three stores are affected today (section 6): one has no pose rows at all, and two lack a point on 10 and 23 frames. The user decided on 2026-12-23 to leave all three out (question 5).

### 6. Checks made for this design (read-only)

- All 52 stores hold 640 × 640 frames; 10,942 frames and 10,721 pose rows in total. Every store's metadata is consolidated and complete.
- `source_frame_idx` is exactly 0, 1, 2, … in every store.
- The swim-bladder points in the stores agree with the later five-point reviewed set: 10,483 shared rows, median distance 0.8 px on the camera frame, largest 4.3 px. They are the same labels.
- The two per-row checks of section 5, run on all 10,721 rows on 2026-12-23:

| Check | Result on the row's own frame | Control |
|---|---|---|
| Place: distance between the best match and the rule's place | median 0.46 px, largest 1.96 px of the 640 px frame (14 camera px); lowest match score 0.83 | not applicable (the check measures the distance directly) |
| Fish: correlation of the anchor window | lowest 0.951, median 0.988 | window moved 3 px (21 camera px): median 0.46, 332 of 10,721 at or above 0.9. Another frame of the same recording with the fish at least 150 camera px away: median 0.21, 2,154 of 10,467 at or above 0.9 |

  No row fails either check. The fish check alone would miss some wrong placements (the controls above), which is why the place check is applied with it. Which frame a crop belongs to is not proved by pixels: it is the row binding the September recovery validated (each pose row's crop box equals its detector row's box, and the arrays' digests are recorded).

- Frames with a reviewed box and no pose row: 221, in three stores.

| Store | Frames | Frames with no point |
|---|---|---|
| `2026-01-28T22-22-57Z_arena_3` | 188 | 188 (no pose rows) |
| `2026-01-28T19-22-28Z_arena_2` | 231 | 10 |
| `2026-01-28T21-27-20Z_arena_2` | 184 | 23 |

  So 49 stores can take a swim-bladder run today: 10,339 boxes. The two partly labelled stores hold 382 more reviewed points.

### 7. Tests

- Preservation: every standard base in the test fixtures gives the same answers and the same refusals as today through the box tools and acceptance.
- Preservation: every existing array digest in a recovered store is unchanged after the base is added.
- A recovered frame base is accepted by box import, the anchor tool and acceptance, and refused by the crop publisher and the detector step, each with its reason.
- Malformed cases: a copy whose digest differs from the recorded one, a frame index that is not increasing, a store already holding `raw_video`, a store whose recorded source digests no longer match.
- The crop-placement checks: a correct row passes, a row whose crop origin is 5 px off on the 640 px frame fails, an edge row is compared on its in-frame part only, and a store with one failing or missing row gets no run.
- Acceptance: a review basis is refused on a run whose record does not carry its evidence, and on a run that leaves a frame without a box.

### 8. Rollout

1. Code PR (the base kind, the shared reader, the two tool changes, the January box run, the anchor source, the review basis, a chain definition, tests, docs), through the user.
2. One store on a scratch copy, end to end, with the digests and counts reported.
3. One real store on the user's word, then the others, as one campaign of the generic chain runner (`workflows/chains/`), not a loop of one-off commands.

The stores are already registered, so no registry schema change is needed. A rescan after the runs are written is a live registry write and needs the user's word.

### What this design does not do

- It does not choose which box run the merged detector set reads. Today's export preparation finds a store's boxes through the store's selectors, and candidate training stores (November's as well as January's) have none. Naming the run per store belongs to the merged-set step.

  **Done on 2026-12-24.** `prepare_detect_training --refined-run NAME` names the run for every store of a set, admits only a reviewed training candidate (a selector-ineligible run approved for training whose acceptance receipt, frame-decision run and, for a run accepted on a review basis, recorded boxes still match the store), refuses a store without the run by name, and records the run, its review and its box rule in the manifest. The merged export admits the run again, refuses a changed review, and writes the record into the set (`training_export.box_sources`). See "Which box run a store contributes" and "A detection set from recovered stores" in `docs/training_data_workflow.md`. The name applies to every store; a per-store mapping was not needed and is not built. Since the same day an approval also binds the run's box coordinates (`detect_review_box_binding`, "The box binding" in `docs/training_data_workflow.md`); the two runs of a recovered store were already bound through their review basis.

- It does not recreate camera frames or claim a decode contract for January pixels.
- It does not move January keypoints into `refined_keypoints_runs` or make new crops.
- It does not build the merged detector set or train the detector.
- It does not cover RedScare or sleepyfish. Those stores have camera frames and lack only the publication record; that is a smaller, separate change, and sleepyfish also has its open pixel-range question.

## Questions for the user

Decided on 2026-12-23:

1. **One store or two.** One: the base goes inside the existing `<recording>_recovered_training.zarr`.
2. **The historical box review.** It carries over, marked as a recovered historical review.
3. **Review of the new swim-bladder boxes.** Accepted directly, because they are placed by rule on keypoints the user labelled by hand.
5. **The stores with frames that have no point.** Left out (2026-12-23): `2026-01-28T19-22-28Z_arena_2`, `2026-01-28T21-27-20Z_arena_2` and `2026-01-28T22-22-57Z_arena_3` get no swim-bladder run. They still get the frame base and their reviewed boxes as a run. 49 stores and 10,339 swim-bladder boxes go ahead; the 382 reviewed points in the two partly labelled stores are not used.

Open:

4. **Pixels without a contract in a deployment detector.** The current detector (v004) is already trained on these same frames. Is it acceptable for the new set to include them, marked as having no pixel contract, or should January be weighted or held out at export? This is decided when the merged set is built; it does not block the base or the boxes.
Closed by measurement:

6. **Failing rows.** No row fails the checks. The rule is the stricter one: a store with a failing row gets no run and the rows are reported, because acceptance needs every frame to have a box (section 5).

## Decision log

- 2026-12-22: drafted after the user's "let's make the design". No code written.
- 2026-12-23: the user answered questions 1 to 3: "One store, I think it carries over, and since the swim bladders are derived from keypoints I hand labeled previously I'm okay with accepting them directly."
- 2026-12-23: the January boxes and the anchor boxes are written as curated rows with no detector row (source kind `manual`, none flagged as edited). A `raw_detect` row with no detector row fails Palette's refined-run identity rules; the anchor tool merged in #626 wrote that and is corrected here. Still open: the box-table import tool writes `raw_detect` on purpose (its boxes came from a detector outside the store) and so fails the same rule, and the run already written on the November trial store (`refined_swim_bladder_boxes_nov_20261222_v1`) predates the correction.
- 2026-12-23: implemented (tools, shared base reader, review basis, tests). Dry run of that code on all 52 stores: no error, 10,721 of 10,721 rows pass, 49 stores ready for 10,339 swim-bladder boxes. Run end to end on a scratch copy of one store: the recovery's arrays byte-identical afterwards.
- 2026-12-23: every row checked (section 6). Found that acceptance needs a box on every frame, which changes question 5 and closes question 6. Review method vocabulary kept; the basis of a carried-over or rule-derived acceptance is recorded separately (sections 4 and 5).
- 2026-12-23: the user chose, in the merge queue's session, "Add the box check first". Acceptance on a review basis now reads the run's boxes and compares them with what the tool wrote (sections 4 and 5); before, it read only the run's record, so a run edited after seeding would have been recorded as unchanged. The basis `derived_from_reviewed_keypoints` stays available on any training store with an approved keypoint run (the user's choice, same session).
- 2026-12-23: why those frames have no point, from the manifest of the pose set the recovery read (exported 2026-03-04): it took a row only if the reviewed keypoint run marked it usable (10 of 231 and 23 of 184 rows were not), and it dropped a recording whose usable rate was below 70 % (`2026-01-28T22-22-57Z_arena_3`, 36.7 %). No crop survives for those frames, only the 640 px frame and the reviewed box. The user decided question 5: "Lets just not use these boxes, I think its okay since we have so many more already."
