# Detector runs in a training store from producers other than the registered model

- **Status:** draft. The user answered questions 2 to 5 on 2026-12-20; question 1 (the format change itself) awaits an explicit yes. No code is written.
- **Owner:** the user. Drafted by the `palette-training-data` session.
- **Last reviewed:** 2026-12-20, against `main` at `56ed2027e`.
- **Requested by:** the user, 2026-12-20. On hearing that the palm-3 lane stores cannot reach the crop publisher: "Oh no, this needs to be supported". Earlier the same day he agreed that live detections landing as a detector run should be "its own design".
- **Builds on:**
  - `docs/sampled_training_detection_contract_20260806.md` (the detector run in a sampled training store);
  - `docs/training_crop_materialization_providers_20260805.md` (the crop publisher);
  - `docs/design/2026-12-09-training-image-letterbox/README.md` (the lane cameras' stored image; recipe proven 2026-12-20);
  - `docs/training_data_workflow.md`, "Boxes that exist only as a table";
  - held PR #575 (`seed_refined_detect_from_realtime_ledger`).

## Summary

- The crop publisher accepts reviewed boxes only when the review run names a detector run in the same store that it was made from. That rule is right: it is what ties a crop row to a detection row by `instance_key`.
- Today exactly one thing can write that detector run: the registered model run on the store's own frames. Two real sources of boxes cannot:
  1. **A table of boxes made outside the store.** The palm-3 lane boxes (1,400, accepted unchanged by the user on 2026-12-09) are background-subtraction head proposals. No detector run produced them.
  2. **The rig's live detector.** Its box for every frame is already in the recording's Zarr as the canonical crop ledger. Recordings that keep only live crops and live detections will have nothing else.
- The lane cameras hit a second wall even with a suitable model: the existing step refuses a padded stored image, and lane images are letterboxed.
- **Proposal:** let the detector run in a training store declare its **producer**. Add two producers beside the existing one. Both give boxes in full-frame coordinates, so padding is irrelevant to them. Everything after the detector run stays as it is: the review run is made from it by the existing passthrough, a person reviews and accepts, and the crop publisher runs unchanged.
- The direct box-table import and held PR #575 write a review run with no detector run behind it. Under this proposal both become producers of a detector run, and the direct route is retired (question 3).

## Is the box table a bespoke route?

Yes, and it should stay a narrow one.

- A box table exists for one reason: boxes that were made and reviewed **before** a standard store existed. Palm-3 is the only case today.
- The 1,400 palm-3 boxes are not stored canonically now. They sit in two hand-built review stores under `training/datasets/detect_omnifin0_palm3_lanes_v001/review/`: only the 640x640 letterboxed image (no full frames), no publication record, no image-transform document, boxes normalised to the padded 640x640 canvas, and no review status in the store (the acceptance is recorded only as completed tasks in the labeling store). Neither the merged detect export nor the crop publisher can read them as they are.
- The table is the one-time bridge that carries them into a standard store: each camera's `<recording>_training.zarr`, with a published base under the proven letterbox recipe and the boxes mapped back to full-frame coordinates. From that point they are ordinary rows in an ordinary store, and they are reviewed and accepted there like any others.
- It is not a way to make new training data. Under the user's rule of 2026-12-15 ("generating any training data can't be done outside of the typical workflow"), new boxes come from a producer inside the pipeline: the registered model, the rig's live detector, or a person drawing in the labeling app. The `external_box_table` producer below records that it is a bridge, and question 3 asks whether to keep it at all once palm-3 is in.

**Detector training does not wait for this design.** A merged detect export needs an accepted review run and no detector run. With the letterbox recipe proven (2026-12-20), the tools on `main` already take the palm-3 boxes that far: publish the two bases, import the table, review and accept, then a new merged detect export. This design adds only what keypoint crops need on top: a detector run that the review run names.

## What exists

A sampled training store reaches crops through these steps, all on `main`:

| Step | Tool | Writes |
|---|---|---|
| Detector output | `predict_training_detections` (inside `run_sampled_training_detection_canary`) | `detection_artifact_runs/<run>`, schema `palette.training_detection_artifact.v1`, sealed |
| Bound detector run | `build_and_publish_sampled_training_detection` | `detect_runs/<run>/instances`, nine typed arrays, keys minted from recording, acquisition frame, box and class |
| Review run | `refine_detect` passthrough | `refined_detect_runs/<run>`, attribute `source_detect_run` |
| Review and acceptance | labeling app, `accept_detect_review --selector-ineligible-candidate` | frame decisions, `detect_review_status` approved for training |
| Crops | `publish_training_crop_materialization --create-artifact` | a new artifact with `crop_runs/<run>` |

Where the two refusals come from:

- `training_crop_materialization_publication._create_reviewed_training_crop_artifact`: "Sampled refined detection run must bind one source_detect_run", then `validate_training_detection_review_base` requires that detector run to exist, be complete and carry unique `instance_key` values.
- `sampled_training_detection_publication._artifact_evidence`: the artifact must be schema `palette.training_detection_artifact.v1`, name `raw_video/images_full` or `raw_video/images_ds` as its frame source, carry a frame-source lineage whose fields describe a model request, and, for `images_ds`, a stored image with `padding_tblr == [0, 0, 0, 0]`.

What the two unsupported sources already have:

- **Box table:** `palette.refined_detect_box_table` v1: boxes as `[cx, cy, w, h]` normalised to the camera's full frame, the source frame index of each, a required `origin` (method, description, when, by whom, inputs with SHA-256) and an optional note of a prior review.
- **Live detector:** the canonical crop ledger in the recording's analysis Zarr (`analysis/acquisition_video_streams/streams/crop/ledger_runs/<run>`): one row per recording frame, the box in declared `full_frame_pixels` / `xywh_top_left`, the detector's confidence, a record digest; and `analysis/acquisition_realtime_products`, which names the detector (model id, engine, weights and ONNX SHA-256). All 16 November streams and both palm-3 recordings have these.

## Proposal

### 1. The detector output declares its producer

A new version of the unbound detector output, `palette.training_detection_artifact.v2`, identical in its arrays to v1 (`frame_indices`, `source_frame_indices`, `bbox_norm_coords`, `scores`, `class_ids`, counts) and with one new required attribute, `producer`:

| `producer.kind` | Boxes come from | Identity recorded | Coordinate binding |
|---|---|---|---|
| `registered_model_on_stored_frames` | a registered model run on `raw_video/images_full` or `images_ds` | what v1 records today (model run, set, path, frame-source lineage) | v1's rule: identity for full frames; no-padding resize for `images_ds` |
| `acquisition_realtime_detector` | the recording's canonical crop ledger | analysis Zarr path, ledger run, ledger record SHA-256, ledger source-metadata SHA-256, what the recorder declared about the boxes, and the detector from the realtime-products record with that record's SHA-256 | identity: the ledger declares full-frame pixels |
| `external_box_table` | a `palette.refined_detect_box_table` document | the table's SHA-256, its `origin` unchanged, its prior-review note if any | identity: the table is normalised to the full frame |

- v1 outputs stay valid and are read as `registered_model_on_stored_frames`. No stored v1 output is rewritten.
- A producer kind is a closed list in code. An unknown kind is refused.
- For the two new kinds the frame-source lineage is replaced by the producer's own identity block; the binder checks that block instead of a model request. It still checks the payload seal, completion, selector-ineligibility and that every `source_frame_indices` value is the store's own mapping.

### 2. Two small producers, one binder

- `fisheye.utils.detect_from_realtime_ledger TRAINING_ZARR [--analysis-zarr] --artifact-run-id --detect-run-id [--apply]`: reads the ledger and the realtime-products record from the recording's Zarr (read-only), writes the v2 output for the frames the store holds, then calls the existing binder. This is held PR #575 reworked: same reads and refusals, a different destination.
- `fisheye.utils.detect_from_box_table TRAINING_ZARR BOX_TABLE --artifact-run-id --detect-run-id [--apply]`: the same for a box table.
- The binder (`build_and_publish_sampled_training_detection`) gains the producer check and nothing else. It still mints keys, derives pixel boxes and centres, validates the nine arrays and publishes atomically under `detect_runs/<run>`.

Both tools are dry runs by default, refuse a store that is not a published selector-ineligible base, refuse a table or recording for another recording or frame size, and leave nothing behind on failure.

### 3. Rules the new producers follow

- **A box that leaves the frame is not converted.** The binder requires boxes fully inside the frame. Such a frame gets no detector row; the count is in the producer record and the reviewer draws the box. (Three palm-3 camera-95 boxes poke past an edge; 21 of about 4.35 million live boxes do on the November streams.) Nothing is clipped silently.
- **Scores.** The live detector's confidence is stored as the score. A box table has no confidence. Proposed: the producer record says `score_semantics: "not_provided"` and the score is stored as `NaN`, never an invented 1.0 (question 2).
- **One box per frame is not forced.** The ledger has at most one; a table may have several. The review-run passthrough applies its existing top-one rule and keeps every source row in its audit table.
- **No review is carried.** The review run made from the detector run is an unreviewed candidate, whatever the source. The palm-3 boxes were accepted in hand-built review stores that are not the standard store; they are reviewed again in the labeling app on the new store (question 4).
- **Blank and missing frames.** A frame with no ledger row, or where the live detector found nothing, has no detector row. That is the same as a model finding nothing.

### 4. What this does not change

- The crop publisher, the review-run passthrough, acceptance, frame decisions and the merged detect export.
- The meaning of `detect_runs` in a recording's analysis Zarr. This design is about sampled training stores only. A selectable whole-recording detection run made from the live ledger, and recordings with no full-frame video at all, are separate designs.
- Model inference on a letterboxed stored image. A detector trained on lane images will one day be run on lane stores; that needs the recipe's inverse box mapping (`stored_to_source_boxes`) admitted by the binder. It is not needed for palm-3 keypoint crops and is left out (question 5).

## What it means for the open work

- **Palm-3 lane stores** (2026-12-06, cameras 2010095 and 2010096, 700 frames each): publish the base with the proven letterbox recipe; `detect_from_box_table`; review run; review in the labeling app; accept; publish crops from the live crop video with explicit full-frame fallback. Keypoint labeling then has crops. The same reviewed boxes also serve the new detector's merged set.
- **The 16 November stores:** unaffected. They use the registered offline detector, as the user decided on 2026-12-20.
- **Recordings with only live crops and detections:** the `acquisition_realtime_detector` producer is the detector half of what they will need. The image half (no full-frame video) is still undesigned.

## Delivery

| PR | Content | Kind |
|---|---|---|
| 1 | Artifact v2 with `producer`, binder check, contract document updated, tests: v1 outputs bind byte-identically as before; each new kind binds; unknown, stale and tampered producer blocks are refused. No producer tool yet. | Format change |
| 2 | `detect_from_realtime_ledger` (PR #575 reworked) with its tests moved over. | New producer |
| 3 | `detect_from_box_table`, and the decision of question 3 applied to `import_refined_detect_boxes`. | New producer |
| 4 | Palm-3: one camera end to end as the canary, then the other. | Run, needs the user's go at each step |

## Questions for the user

1. **The format change.** Accept artifact v2 with a declared producer and these three kinds, v1 untouched?
2. **Scores for table boxes.** Store `NaN` with `score_semantics: "not_provided"` (proposed), or refuse a table without confidences?
3. **Retire the direct routes, and how long to keep the table.** Once the producers exist, remove `import_refined_detect_boxes`' direct write of a review run and close PR #575's direct tool, so there is one way boxes reach review (proposed)? No production store has used either. And should the `external_box_table` producer be removed again after the two palm-3 stores are in, so that no bespoke entry remains (proposed: keep it, refusing a table whose `origin` does not say the boxes predate the store)?
4. **Palm-3 review.** Review the 1,400 boxes again in the labeling app on the new stores (proposed), or design a declared carry-over of the 2026-12-09 acceptance?
5. **Letterboxed model inference.** Leave it out of this design (proposed), or include it now so a lane-trained detector can seed future lane stores through the same step?

## Answers (the user, 2026-12-20)

| Question | Answer |
|---|---|
| 1. Artifact v2 with a declared producer | "Yes" (asked as: may a new version of the detector-output format in training stores record where the boxes came from, existing stores untouched). PR 1 may be built. |
| 2. Scores for table boxes | "I agree": `NaN` with `score_semantics: "not_provided"`, never an invented value. |
| 3. One route; the table only for boxes that predate the store | "Yes". The direct write in `import_refined_detect_boxes` and PR #575's direct tool are removed once the producers exist. The `external_box_table` producer stays, refusing a table whose `origin` does not say its boxes predate the store. |
| 4. Palm-3 review | "I'll just review them again from the main store": the 1,400 boxes are reviewed in the labeling app on each camera's `<recording>_training.zarr`. No carry-over is built. |
| 5. Letterboxed model inference | "Lets defer this". Out of this design. |

A related answer the same day settles where the store lives: "The training base *is* the training.zarr". The base is published as `<recording>_training.zarr` beside the recording, reviewed there, and receives its crops there. There is no separate base elsewhere. That changes the crop publisher (which today writes a new artifact copied from the base) and is tracked with the training-store chain, not here.

## Decision log

- 2026-12-21, delivery PR 1, two changes from the proposal as written:
  1. **The producer is declared through the mechanism that already exists.** `fisheye.shared.detection_producer_lifecycle` already registers producer families for unbound detector outputs (a manifest, per-array semantic profiles and a sealed source-evidence record), and an output already names its family. The proposal's separate `producer` attribute would have been a second way to say the same thing. PR 1 registers the realtime-detector family there (`training_detection_from_acquisition_ledger.v1`) and puts the `producer` block inside its sealed source evidence. The output's `schema_id` is `palette.training_detection_artifact.v2`, as proposed. Model-made outputs stay v1 and are read exactly as before; a v2 output declaring the model family is not introduced, because nothing would write it.
  2. **The box-table family is not in PR 1, and question 2's answer cannot be built as given.** The answer was to store `NaN` scores for a table, never an invented value. The bound detector run is a canonical detection table (`fisheye.shared.zarr.detection_schema`), and that contract requires every score to be a finite number in 0..1 for every detector run in Palette, not only training stores. A `NaN` score is refused at binding. So a table of boxes needs one of: (a) a change to the canonical detection contract to admit declared-absent scores, with a rule for every reader that ranks by score; (b) a declared constant score, recorded as not provided, which is the invented value the answer ruled out; (c) no box-table route, with pre-existing boxes re-drawn or re-detected inside the pipeline. This goes back to the user before delivery PR 3.
- 2026-12-20: the user answered question 1: "Yes". All five questions are answered; delivery starts with PR 1.
- 2026-12-20: the user, relayed from another session: "We should also make it possible to do this from the online boxes one day as a way of not needing to run the offline detector." That is the `acquisition_realtime_detector` producer (delivery PR 2). When it exists the `training_store` chain gets a second definition whose `detect` step is that producer; the base, review-seed, gate and crop steps are unchanged because they need only a bound `detect_runs/<run>`.
- 2026-12-20: the `training_store` chain (#587) and in-store crops (#584) are merged, so "where the store lives" is settled in code: one `<recording>_training.zarr` beside the recording. The first chain-built store (2026_11_05_17_58_18 camera 2010094) has its base, detector run and accepted review.
- 2026-12-20: the user answered questions 2 to 5 (table above).

- 2026-12-20: drafted. Found while planning the 16 November stores: the crop publisher refused the review run of held PR #575 and would refuse the palm-3 box-table import for the same reason, and the model step refuses the lane cameras' padded images.
