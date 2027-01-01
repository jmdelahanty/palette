# Addendum: detector runs whose boxes have no score

- Date: 2026-12-21
- Status: proposed. The direction is decided (below); three questions at the end are open.
- Parent: `README.md` in this folder (detector runs in a training store from the live detector or a box table).
- Blocks: the box-table source (delivery PR 3) and with it palm-3 keypoint crops.

## What was decided

The parent design's question 2 was answered "store `NaN`, never an invented value". That cannot be built as given (next section). On 2026-12-21 the user restated what they want:

> "I feel like boxes without a score can be okay, it only makes sense if those boxes can only ever come from a detection model."

and, asked whether to build "a run may leave scores out only if it declares a non-model source; a run from a model must still carry a real score on every box; anything that ranks or filters by score refuses a run without scores": "Yes please, and is that format versioned?"

Also on 2026-12-21, about the palm-3 frames picked because the live detector missed: "I think picking boxes where it failed is a really good idea, we should make it possible to use those because that's precisely where new training data is needed." Those frames have reviewed boxes and no model box, so they are usable only through a source without scores.

## What the code says today

1. **The format is versioned, and version 1 forbids this.** A bound detector run is the canonical detection table, `palette.stage.canonical_detection` version 1 (`fisheye.shared.zarr.detection_schema`). Each array has its own versioned contract; `palette.array.detection.scores` version 1 is "Finite model confidence for each detection instance", and the schema refuses any score that is not finite and within 0..1. Its declared invariants include `nullability: forbidden` and `semantic_sentinels: forbidden`. About twenty modules read version 1 (whole-recording detection, clipped detection, finalized review runs, subject position, registry projection).
2. **A flag for "this row has no valid score" already exists one stage later.** The canonical *refined* detection schema carries `instances/score_valid` beside `instances/scores`, with the rule "scores must be finite in [0,1], and invalid scores must use exact value zero with score_valid=false" (`fisheye.shared.zarr.refined_detection_schema`).
3. **Existing non-model boxes carry a declared constant 1.0.** This is the opposite of what was decided, and it is current practice in three places:
   - the traditional blob detector's unbound output: registered profile `traditional.scores.v1`, numeric space `traditional_detection_score`, derivation `fill_constant_one_float32_v1`;
   - `seed_refined_detect_from_blob_artifact`: `instance_confidence_scores = 1.0` on every row;
   - boxes a person draws or moves in the labeling app: `manual_score`, default 1.0, written into the review run's `confidence_scores`.
   None of these is bound as a canonical detection table today, so none violates version 1; but each is a number that no model produced.
4. **Who reads scores on the training-store path.**
   - `refine_detect` (the review-run passthrough): ranks by `scores` when a frame has more than one box (`--per-frame-top-k`), and copies scores into the review run.
   - The review run (legacy sparse layout): `confidence_scores`, with no validity flag.
   - `export_detect_training_zarr`: reads `confidence_scores` as an optional vector and carries it into the merged set; it does not filter on it.
   - The crop plan, the composition record and the crop publisher: do not read scores.

## Proposal

### 1. Canonical detection schema version 2

`palette.stage.canonical_detection` version 2 is version 1 plus one required array and one rule:

- `instances/score_valid`: boolean, one per box, new contract `palette.array.detection.score_valid` version 1.
- Where `score_valid` is false, `scores` is exactly `0.0`. Where it is true, the version 1 rule holds (finite, within 0..1). This is the refined schema's existing encoding, so the two stages agree.
- A run is all-valid or all-invalid: a detector run has one producer. The schema refuses a mixed run.
- `nullability` and `semantic_sentinels` stay forbidden: absence is said by the flag, never by `NaN` or a magic value.

Version 1 is not edited. Every existing run stays version 1 and valid; nothing is migrated. A reader that understands only version 1 refuses a version 2 run by its version, which is the safe direction.

### 2. Which runs are version 2

Only runs whose registered producer family declares that it has no scores. In a training store that is the box-table family (delivery PR 3). The registered-model family and the realtime-detector family (#601) keep writing version 1 and must carry real confidences, as they do now. Whole-recording detection is not touched.

The binder chooses the version from the producer family and refuses a mismatch in both directions: a no-score family with a valid score, or a model family with an invalid one.

### 3. Readers

- `refine_detect`: a version 2 run passes through when every frame has at most one box. With more than one box on a frame it has nothing to rank by and refuses, naming the frames (question 3).
- The review run keeps its layout. Rows that came from a no-score run are written with score `0.0` and the run records `source_scores: not_provided`, so no `1.0` appears that a reader could mistake for confidence (question 1).
- `export_detect_training_zarr`: carries no scores for such a source, and says so in the merged set's provenance. It already treats scores as optional.
- Any other reader of a training-store detector run reads the schema version first; version 2 without valid scores is refused wherever scores are ranked, thresholded or reported.

### 4. What this does not change

- Version 1, its validators and every stored run.
- The realtime-detector family and `detect_from_realtime_ledger` (#603).
- The traditional blob detector, the blob seed tool and `manual_score` (question 2).

## Delivery

| PR | Content | Kind |
|---|---|---|
| A | `palette.array.detection.score_valid` v1; `CANONICAL_DETECTION_SCHEMA_V2`; its storage plan entry; tests that version 1 objects, manifests and bytes are unchanged and that version 2 refuses mixed, non-zero-invalid and out-of-range cases. No writer. | Format version |
| B | The box-table producer family and `detect_from_box_table`; the sampled-training binder writes version 2 for it; `refine_detect` and the detect export read version 2 as described; `import_refined_detect_boxes`' direct write of a review run is removed (parent question 3), which also removes its missing store lock. | New producer |
| C | Palm-3: one lane camera end to end as the canary, then the other. | Run, on the user's go at each step |

## Questions for the user

1. **The review layer.** A review run made from a no-score detector run: write score `0.0` and record that scores were not provided (proposed), or give the review layout its own validity flag now? The first is small; the second is the fuller answer and touches the labeling app's writer.
2. **Existing non-model boxes.** The blob detector, the blob seed tool and hand-drawn boxes carry a constant `1.0` today. Leave them as they are for now and record it as a known inconsistency (proposed), or move them to "no score" as well? Hand-drawn boxes are the common case: every box a reviewer corrects gets `1.0`.
3. **Several unscored boxes on one frame.** Refuse to make the review run and name the frames (proposed), or keep all of them for the reviewer to choose from?

## Decision log

- 2026-12-21: drafted after delivery PR 1 found that the canonical detection table refuses `NaN` scores, and after the user chose absent scores for non-model sources over a placeholder value or dropping the box-table route. A read-only comparison on the palm-3 lane recordings supports the choice: the rig's live detector has a box on 84% (camera 2010095) and 65% (camera 2010096) of uniformly sampled frames and is on the fish in 99.7% and 92.7% of those, but 510 of the 1,400 reviewed palm-3 frames were picked because it missed, so a live-box start would leave about 700 frames to draw by hand.
