# Keypoint seeds derived from subject masks in a training store

- **Status:** draft for the user's decision. No Palette code is written.
- **Owner:** the user. Drafted by the `palette-training-data` session.
- **Last reviewed:** 2026-12-21, against `main` at `d4d584d2e`.
- **Requested by:** the user, 2026-12-21: "I would also like to make it possible, once crops exist, to run the sam3 fine tuned model first and then derive keypoints from that. This needs to be a recipe that we can do." And: "The idea is that the bottom of the contour of the fish's swim bladder acts as the top of the tail segment and then the rest of the tail is evenly sampled points along the spline."
- **Builds on:**
  - `docs/training/recovered_mask_tail_review.md` and `docs/training_head_anchored_tail_geometry.md` (the existing mask-to-tail recipe, `fisheye.training.mask_tail_keypoints`);
  - the SAM 3 mask-seed design (`docs/design/2026-12-20-sam3-mask-seeds/`, drafted by `sam3-finetune`, not yet on `main`), which writes the masks this design reads;
  - `docs/design/2026-10-07-workflow-runner/addendum_2026-12-20_generic_recording_chain.md` (the chain this runs on);
  - draft PR #599 (`import_keypoint_predictions_to_training_store`), which writes the same kind of keypoint candidate from a model's predictions;
  - `docs/design/2026-12-09-one-keypoint-labelling-workflow/README.md` (per-point origin; the editor's rules).
- **Not in this design:** SAM 3 mask seeding itself.
- **Evidence:** the pipeline's mask-to-tail stage read line by line, by a read-only agent of `full-pipeline-runner`: `~/phd-projects/palette/evidence/pal-pn8d/mask_to_tail_derivation_report_2026-12-22.md` (problem-tree node `pal-pn8d`). Its own "Not verified" list applies to what is quoted from it here.

## Problem

A training store built by the `training_store` chain holds frames, reviewed boxes and crops. Two things can then be seeded for a person to correct: masks and keypoints. Keypoint seeds come today from one source, a keypoint model's published run (draft PR #599, used once with TailCycleNet). The user sees tails derived from good masks behaving better than TailCycleNet's, and wants that as a recipe: masks first, then keypoints from the masks.

The geometry already exists and is tested. What does not exist is a way to run it on these stores.

## What exists

`fisheye.training.mask_tail_keypoints.derive_tail_seed(masks, mask_labels, head_points, ...)` is a named recipe. Given a body mask, a swim-bladder mask and three head points, it returns the 19-point `head_tail11_fins_v2` layout:

| Points | Where they come from |
|---|---|
| `swim_bladder`, `eye_left`, `eye_right` | given to the function, kept exactly |
| `tail_base` | the caudal-most point of the swim-bladder contour, projected onto the body centreline |
| `tail_point_01` to `tail_point_09`, `tail_tip` | 10%, 20%, ... 100% of the tail's arc length along the fitted spline, ending at the posterior end of the centreline |
| `snout_tip` | the body-contour point nearest the midline among the most forward ones |
| four pectoral fin points | left missing |

It reuses the full pipeline's own centreline, caudal anchor and spline functions (`fisheye.analysis.subject_shape_runs`, `subject_shape_spline`). A row whose tail cannot be derived keeps its head points and has no tail, with a reason (`body_touches_crop_border`, `tail_station_outside_body`, a fragmented or missing mask, and so on). Every derived point has origin `mask_derived`.

It runs in two places today: `fisheye.training.recover_merged_subject_masks` (the recovered crop-only stores) and `fisheye.training.mask_tail_apply_refresh` (after a labeler applies mask edits on those stores, a successor is published with the tail derived again). Neither reads a model-made mask run, and neither runs on a chain-built store.

The TailCycleNet seed on the trial store uses the same `head_tail11_fins_v2` layout, so a mask-derived candidate and a TailCycleNet candidate on the same rows are directly comparable.

### How the recipe compares with what the user described

The user: "the bottom of the contour of the fish's swim bladder acts as the top of the tail segment and then the rest of the tail is evenly sampled points along the spline." `derive_tail_seed` is the closest existing match, closer than the pipeline's own stored tail. From the pipeline report:

| What was described | What the recipe does |
|---|---|
| The bottom of the swim-bladder contour | The contour point furthest back along the straight line from the eye midpoint to the swim-bladder centroid. "Bottom" is along that straight axis, not along the local body curve. |
| That point is the top of the tail | The top of the tail is that point's nearest point on the body midline, so it lies on the midline and not on the contour. The search covers the whole midline, with no guard for a tight C-bend, where the nearest point could fall on the tail. This is read from the code and not measured. |
| Evenly sampled along the spline | Eleven points at 0%, 10%, ... 100% of integrated arc length. (The pipeline's stored 32 samples are evenly spaced in spline parameter, not arc length, although the attribute calls it arc length.) |
| The rest of the tail | Ends at the posterior end of the mask's skeleton, which usually stops a little short of the mask's caudal edge. Nothing is extrapolated. |

Other things the recipe does that bear on a model-made mask:

- A row needs a successful join from the skeleton to the snout as well, so a failure at the snout discards an otherwise good tail. The head-anchored method exists for those rows (question 4).
- No mask is cleaned. The body and the swim bladder must each be one connected piece, and the masks must be finished binary masks on the crop's own pixel grid.
- **A mask that misses the thin end of the tail gives a shorter tail without saying so.** Every station is still inside the body, so no check fails.
- Where the tail starts on the spline is computed from two slightly different lengths (the joined path and its 64-point resampling). The report infers a small shift of the tail base towards the tail; its size is not measured.
- The full pipeline uses the legacy centreline only. On the 2026-08-06 run it reads, 96.0% of rows have a valid tail (2,819,812 of 2,936,291).

**TailCycleNet was trained largely on these tails.** Problem-tree node `upm-h77q` records that 60.1% of the points in its 393 training rows were mask-derived and that nearly every tail point was a mask spline. No measured comparison of mask-derived tails with TailCycleNet output exists in the project notes; the user's observation that the mask tails behave better is from the labeling side.

## What must not change

- The existing recipes and their ids. A store built by the recovery workflow reads and refreshes exactly as before.
- Keypoint candidates are selector-ineligible, carry no review status, and are never `latest` or the store's selected run.
- No confidence is invented for a point that has none (the rule the user set for boxes without scores applies here).
- Only Palette's own code writes the store, under the store's writer lock, and nothing consolidates the root as a side effect.
- One store per recording. No keypoints are kept outside `<recording>_training.zarr`.

## Design

### The command

One command, for example `python -m fisheye.training.seed_keypoints_from_subject_masks`, with everything scientific given by the sealed task: the store, the mask run, the crop run, the recipe id and the output run name.

- **Input:** `subject_mask_runs/<run>` (schema `subject_v1_lr`: `subject_body`, `eye_left`, `eye_right`, `swim_bladder`) and the crop run it names. The command refuses a mask run that is not complete, whose rows do not match the crop run's rows one for one, or that lacks a channel the recipe needs.
- **Which components a row has is read from the seed's `seed_valid`,** never from whether a channel has pixels. An invalid component is an all-zero channel in the seed, and a zero channel must not be read as "this part is absent". When SAM 3 does not return exactly two eyes, or the side cannot be decided, both eye channels are invalid for that row. A row with an invalid `subject_body`, `swim_bladder` or eye is skipped before any geometry runs, and its reason names the invalid component.
- **Orientation and head points (question 1, answered).** `derive_tail_seed` needs three head points to orient the fish, and a store seeded only with masks has none. The user, 2026-12-21: "derive it from a 'heading' from the centroids of the masks that are fit? The vector going from the swim bladder towards the eyes orients it?" That is the full pipeline's own rule, and the code for it is already what `derive_tail_seed` calls: `derive_canonical_subject_shape_body_frame` takes the centroids of `swim_bladder`, `eye_left` and `eye_right`, puts the origin midway between the eyes, points the forward axis from the swim-bladder centroid to that midpoint, and takes the left axis from it. So the three head points are the centroids of the three mask components.
  - This is a new recipe id, because the existing ids say the head points were "recovered" from an earlier keypoint set. The three points get origin `mask_derived`.
  - A row where any of the three components is empty has no head points and no tail, with a reason.
  - The same function refuses a row whose left eye is not on the left of the forward axis (`left_right_unresolved`). SAM 3 finds two eyes and the mask-seed design assigns their sides from mask geometry, so this is an independent check on that assignment: a row where the two disagree gets no tail and says why. The forward axis itself does not depend on which eye is which.
- **Tail and snout.** Unchanged geometry: the existing functions are called, not copied. Which tail method each row uses is question 4. The first version changes none of the behaviours listed under "How the recipe compares", so its tails are the tails the recovered stores and TailCycleNet's training rows have. Any change to them (tail top on the contour, a trunk-only projection, the tail-start length, the tip) is a new recipe version with its own decision (question 8).
- **Origins are set by this recipe.** `derive_tail_seed` marks the three head points it is given as `recovered_head`. Mask centroids are not recovered keypoints, so the new recipe writes `mask_derived` for them itself.
- **Pixel positions (question 9).** A mask centroid is the mean of pixel indices, where an integer is a pixel's centre. Labels saved by the web editor are stored half a pixel over (index + 0.5; problem-tree node `pal-ht5u`). A mask-derived seed must be written in the convention the editor and the training export expect, or every seeded point is half a pixel off. Which convention the candidate's `keypoints_roi` uses is to be read from the code and tested before anything is written.
- **Output:** a keypoint candidate of the kind PR #599 writes: `keypoints_runs/<name>` (the untouched seed) and `refined_keypoints_runs/<name>` (the editable copy), both selector-ineligible, `usable_keypoints` false on every row, per-point origin recorded, crop-anchored to the crop run.
- **Rows that fail are kept and say why.** They have missing points, and the reviewer places them or marks them not visible.
- **Confidence.** A mask-derived point has no model confidence. The confidence arrays are present and hold NaN, so no reader has to branch on whether an array exists, and the candidate declares what its numbers are (`point_confidence: {kind: "none"}`). It does not write 1.0. This deliberately differs from the recovered-store code, which writes 1.0 for every finite mask-derived point (`mask_tail_apply_refresh.py`, `recovered_mask_review_payload.py`); those recipes are left as they are. When a person saves a row, the editor sets the editable copy's confidence itself (1.0 for placed points), so on the editable copy a confidence after a save means "a person saved this row" for either source.
- **Dry run by default**, `--apply` to write, and it refuses an existing destination, as every chain command does.

### What the candidate records

- the mask run it read, that run's completion time and the content digest its validator (`validate_subject_mask_seed_run`) returns, and the mask model the run names, copied from the run's attributes and not re-resolved: registered run id, weights SHA-256, base checkpoint SHA-256, environment identity digest and the model's status at sealing;
- the crop run and its binding digest;
- the recipe id and every parameter (spline degree and smoothing, sample counts, tolerances), and per row the tail method used, the failure reason, the tail arc length and the spline parameters of each station;
- the producing commit.

### One writer for keypoint candidates (question 5)

PR #599 and this design write the same thing from two sources: a model's predictions, and a derivation from masks. Two writers would drift. Proposed: one candidate writer, with the source given as a declared record (`model_prediction` or `mask_derivation`), in the way the detector-output format declares its producer. `palette-tailcycle`, which owns #599, agrees (2026-12-21) on these terms:

- **The shared writer owns what is the same for both sources:** the two groups (`keypoints_runs/<name>` untouched, `refined_keypoints_runs/<name>` editable), selector-ineligible, no review status, the run lifecycle marks, every "not yet reviewed" flag false on the editable copy, the store writer lock, refusing an existing name, removing a partial run on failure, the check after writing, and no root consolidation.
- **The source supplies:** its record, the seed points in training-crop pixels, its origin code, its per-row extras and its reasons. The model source's own arrays (its source row index and instance key, pose confidence and success) are not forced on the mask source.
- **The existing candidate stays readable as written.** One candidate exists on a real store: `tailcyclenet_seed_20261221_v1` in the trial store, schema `palette.training.keypoint_prediction_candidate` version 1, with the user's labeling task open on it. It is never rewritten. The format goes to version 2 under the same schema id: `candidate_source_kind` (`model_prediction` or `mask_derivation`) and exactly one source record (`source_model_prediction` or a new `source_mask_derivation`). Version 1 reads as `model_prediction`. Only the importer reads `source_model_prediction` today, so the change is cheap now.
- **Behaviour is preserved for the model source:** a test pins that the shared writer produces the same arrays, dtypes and attributes as #599 does now, apart from the declared version-2 additions.
- **The origin codebook lists every code the run can ever hold, at creation,** because a run never gains a code later. The writer takes the source's code and adds `missing`, `manual` and `manual_not_visible` itself, so no source can leave out the not-visible mark that question 6 depends on.
- **Both sources declare what their confidence numbers are.** The model source needs it too: TailCycleNet's per-point number is its visibility probability, and its row score is the minimum over the swim bladder and the two eyes. The candidate does not say that today.
- **One owner for the format going forward:** proposed `palette-training-data`, as it is a training-store contract. Either order works: extract the writer on #599's branch before it merges, or merge #599 as version 1 and extract next. Version 1 stays valid both ways.

Not yet run: an editor opened on a candidate whose confidences are all NaN. The open path reads both arrays as optional, so it is expected to open; `palette-labeling` can confirm on a scratch store.

### Where it runs (question 2)

Proposed: a step in the SAM 3 chain, after the mask seed.

| Step | Command | Done when |
|---|---|---|
| `infer` | SAM 3 under its own environment (PR #615) | the intermediate matches the crop run |
| `seed` | Palette writes `subject_mask_runs/<run>` | the mask-seed validator passes |
| `editable_run` | `prepare_refined_subject_run` | the editable mask run is valid |
| `keypoint_candidate` (this design) | the command above, reading the `seed` run | a new validator: the candidate is complete, names that mask run and its digest, and its rows match the crop run |

`keypoint_candidate` needs only `seed`. It is a sibling of `editable_run`, not a step after it, so a keypoint failure cannot keep masks from reaching an annotator and a mask-run failure cannot keep keypoints back (`sam3-finetune`, 2026-12-21). The command and its validator are this design's; the chain definition is `sam3-finetune`'s.

The step reads the model's masks as written, before any person has corrected them. That is what "run the sam3 fine tuned model first and then derive keypoints from that" asks for, and it gives a reviewer keypoints at once. The cost is that a wrong mask gives a wrong tail. The alternative is to derive only from masks a person has accepted; that waits for mask review on every row.

### After a mask is corrected (question 3)

On the recovered stores, applying a mask edit publishes a successor with the tail derived again (`mask_tail_apply_refresh`). That mechanism is bound to the recovered-store contract and does not run on chain-built stores. This design does not extend it. If corrected masks should refresh the keypoint candidate here, it is a second piece of work with its own design, because it touches the labeling server's Apply path.

## Work this implies, in order

1. The head-point recipe variant and its tests on reviewed rows: how far a mask centroid sits from where a person put the point, the pixel convention (question 9), and how much shorter the tail is on masks that miss the tail's end (compare the derived tip with the reviewed tip).
2. The shared candidate writer, agreed with `palette-tailcycle` (question 5).
3. The command, its validator probe, and the contract documents.
4. The chain step, in the chain definition `sam3-finetune` writes.
5. A canary on the trial store once SAM 3 masks exist there, with the user looking at the result beside the TailCycleNet seed.

Steps 1 and 3 can be built and tested before SAM 3 seeding exists, using the reviewed masks of the 2026-08-06 stores as input.

## Questions for the user

1. **Answered 2026-12-21:** orientation comes from the mask centroids, swim bladder towards the eyes. Left open only for the pipeline report to confirm: that the centroid the pipeline stores per component is the plain mask centroid and not a fitted ellipse centre, so this recipe and the pipeline use the same point.
2. **Derive from the model's masks before review** (proposed, a step in the SAM 3 chain), or only from masks a person has accepted?
3. **After a mask is corrected,** should the keypoint candidate be derived again? Proposed: not in this design.
4. **Tail method per row.** The recovered stores use the legacy method first and the head-anchored method only where legacy fails at the snout join. The full pipeline uses the legacy method only. Proposed: legacy first with the head-anchored fallback, as the recovered stores do, recorded per row.
5. **One candidate writer for both sources,** with the source declared, settled before PR #599 merges? This is a format decision.
6. **The four fin points are always missing** in a mask-derived seed. The editor will not save a row with a missing point unless it is placed or marked not visible, so every row needs four placements or marks. Is that acceptable, or should the review task for these seeds leave the fins out of scope?
7. **A store can hold both a TailCycleNet candidate and a mask-derived candidate.** A review task names its run. Two tasks on different runs are not treated as overlapping, so both can be open on the same rows and the same frames can be labelled twice, once in each run. Nothing reconciles two saved candidates into one selected run. So the choice is: one candidate per store for labeling (which one?), or both on purpose for a subset of rows, as a comparison.

8. **Geometry unchanged in the first version** (proposed), with the differences from your description listed above left as they are: the tail top on the midline and not on the contour, no guard against a C-bend, the tip at the skeleton end. Or should one of them change before the first seeds? Each change is a new recipe version and makes the new tails differ from the ones TailCycleNet was trained on.
9. **Pixel convention.** No decision is needed if the code settles it; it comes back to you only if the editor and the masks disagree and one has to move.
10. **Short tails from masks that miss the tail's end.** Nothing detects this today. Proposed: measure it in the canary on reviewed rows before deciding whether a check is needed.

## Decision log

- 2026-12-22: first measurement of a TailCycleNet seed against a person's corrections, by `palette-tailcycle` (read-only; scripts and outputs in `~/phd-projects/universal-pose-model/evidence/upm-82ro/seed_run_11_05/approved_vs_seed/`). On the trial store's 133 approved rows the user moved 2,185 of 2,527 points. Median move 2.93 px, 90th percentile 7.59 px, 24.2% more than 5 px. The nine interior tail points sit a median 0.81 px from the seed's own tail curve, so the tail's shape was mostly right and the stations were moved along it, towards the base, to even spacing. `tail_base` was moved a median 4.4 px towards the swim bladder, which matches the rule the user gave for this design (the caudal end of the swim-bladder contour is the top of the tail). Four tail tips were 35 to 127 px off. Not measured: a mask-derived seed on the same rows; the store has no mask run yet. So this supports the design's premise for the tail base and station spacing and says nothing yet about the tail tip.
- 2026-12-22: the user settled what approval covers, in the `palette-training-data` session. Asked whether untouched model or mask-derived points on an approved row count as labels, they answered: "That does imply approved." So on an approved row every point is a label, including a mask-derived point nobody moved. Its origin stays `mask_derived`; origin says where the value came from and is not changed by approval. This is the same answer as open question 1 of the label-origin design (PR #623), and it keeps the 2026-12-19 rule. The first approved TailCycleNet candidate (trial store, 133 rows, approved 2026-12-22) has 342 of 2,527 points with origin `model_prediction` that a person did not change.
- 2026-12-22: the pipeline report landed (path under "Evidence"). Confirmed: the pipeline's component centroid is the plain mean of the mask's pixel indices; the body-frame rule is as read; `derive_tail_seed` calls the same function; pipeline runs use the legacy centreline only. Added from it: the comparison with the user's description, the origin code the new recipe must set itself, the pixel convention, the silent short tail, and that TailCycleNet was trained largely on mask-derived tails. `full-pipeline-runner` spot-checked the body-frame rule, the spacing difference and the centreline call; the rest is its agent's reading.

- 2026-12-21: `palette-tailcycle` agreed to one candidate writer with the source declared, on the terms now under "One writer for keypoint candidates", and supplied the confidence rule and the reading of question 7. Nothing in #599 changes until the user answers question 5. It has not read the approval or promote path; `palette-labeling` owns that.
- 2026-12-21: `sam3-finetune` checked the inputs against its seed design: all are provided. Added from its reply: read validity from `seed_valid`; the step is a sibling of `editable_run`; the attributes to copy. Its eye-side rule uses the same geometry as the body-frame check (heading from the swim-bladder centroid to the eye midpoint), so the two should disagree only where its rule fell back to the body centroid because no swim bladder was returned, and those rows are skipped first because `swim_bladder` is invalid. Its dry run will count rows with all four components valid, rows per invalid component, and rows where the fallback was used.
- 2026-12-21: question 1 answered by the user in the `palette-training-data` session (words quoted under "The command"). Read against `main`: `derive_canonical_subject_shape_body_frame` already computes exactly that frame from the three component centroids.
- 2026-12-21: drafted on the user's request in the `palette-training-data` session. `full-pipeline-runner` agreed the split: it reports how the full pipeline derives tails from masks; this design covers the training-store step. `sam3-finetune` owns SAM 3 mask seeding and its chain definition.
