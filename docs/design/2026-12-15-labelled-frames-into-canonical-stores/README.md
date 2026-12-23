# Getting existing labelled detection frames into canonical training stores

- **Status:** draft. Questions 2 and 4 were answered on 2026-12-19 (build both steps); PR 1 is #560. Questions 1 and 3 are open.
- **Owner:** palette-training-data session (for the user); written 2026-12-15.
- **Requested by:** the user on 2026-12-15, with this rule: "they must have the exact representation currently expected by the canonical format and not be changed with one off tools. In the future, generating any training data can't be done outside of the typical workflow."
- **Builds on:** `docs/design/2026-12-09-training-image-letterbox/README.md` (PRs #537, #550, #549 are merged), `docs/detection_merged_export_contract.md` (version 5), `docs/diagnostics/merged_pose_detect_recovery_full_2026_09_14.md`, `docs/diagnostics/training_decode_parity_2026-11-30.md`.

## The problem

A new lane detector needs one new merged detection set holding the old labelled frames and the new palm-3 frames. The merged export reads only canonical per-recording training stores. 15,464 labelled frames sit outside that format, in four groups, each for a different reason.

## What canonical means here

The reference is a store made entirely by the typical workflow, for example `2026-07-21T20-12-57Z_arena_1_Batman_detection_640_v1_training.zarr`:

| Part of the store | Made by |
|---|---|
| `raw_video/images_full`, `images_ds`, `original_frame_indices`, pixel contract, frame clock, the recorded image transform, the publication record | `publish_sampled_training_base` (PyNvVideoCodec luma decode, frames chosen by a fixed step) |
| `detection_artifact_runs`, `detect_runs` | a registered detector run on the base, bound by `sampled_training_detection_publication` |
| `refined_detect_runs/<run>/instances` with a permanent `instance_key` per box, `detect_frame_decision_runs` | review in the labeling app, written by `refined_detect_curation` |

## What sits outside it

| Group | Frames | What survives | Why it cannot be exported today |
|---|---|---|---|
| A. 52 older recordings | 10,942 | No video. `<recording>_recovered_training.zarr` holds the 640x640 images and boxes, rebuilt on 2026-09-14 from an older merged set; merged v004 holds the same number of rows for these recordings | Images and boxes are under `recovered_sources/detect`, not the canonical paths; no box ids. The recovery report says these stores "do not claim the deleted originals' canonical identity" |
| B. 4 sleepyfish cameras (2026-05-05) | 2,330 | Video and per-recording stores | No box ids. The stored images are range-expanded (mean +13 against the rig's pixels; parity report 2026-11-30), so they are not what the rig sees |
| C. 4 sickyfish cameras (2026-02-23) | 792 | Only their rows inside merged v004. No recording folder | No per-recording store at all |
| D. 2 palm-3 lane cameras (2026-12-06) | 1,400 | Video; two review stores made by hand-written scripts on 2026-12-06; the user accepted every box on 2026-12-09 | Boxes are on the padded 640x640 image and are marked as detector output, though a background-subtraction script made them. Images were decoded with ffmpeg. The 700 frames per camera are picks, not a fixed step |

Counts are read from merged v004 (14,064 rows, 60 sources) and the palm-3 review stores. Not checked: that group A's rows in merged v004 are byte-identical to the recovered stores (the counts match), and the pixel range of each group A source.

## Principle

No tool edits a store into shape. Every group enters through the typical workflow. Where the workflow cannot do the job, the workflow gains a named, tested step that anyone uses from then on.

## Proposal

### 1. The base publisher accepts a list of frames (groups B and D)

`publish_sampled_training_base` chooses frames by a fixed step only. Add a second way: an explicit, sorted list of source frame indices. The list is recorded in the publication record and checked by `validate_sampled_training_base`, as the step is today. Everything else is unchanged: PyNvVideoCodec decode, full frames, the recorded transform, the frame clock.

- Group D: the 700 picked frames per camera, with the registered lane letterbox. The images are decoded again by the canonical decoder, so the ffmpeg question goes away. The new images are compared with the reviewed ones and the difference is reported.
- Group B: the same frames the existing stores hold, decoded again. This removes the range expansion.
- This is also the step the labeling prioritization work needs: chosen frames becoming a base.

### 2. A standard way to bring reviewed boxes onto a published base (groups B and D)

Today a box enters a store from a detector run or from a person drawing it in the app. Add a third, declared entry: a table of boxes for frames of a published base, written through `refined_detect_curation` as curation rows.

- Each box gets its id from `mint_manual_curation_instance_keys`, and is marked as curation, not as detector output.
- The import refuses without a provenance record: what made the boxes, who accepted them, when, and where that acceptance is recorded.
- Boxes are normalised to the camera frame. For group D they come from the saved native head positions, which the reviewed boxes reproduce to 0.0001 px for all 1,400.
- Every frame gets a review decision through the existing decision writer, so the export's frame check applies as usual.

### 3. Groups A and C have no frames to import

With no video, the workflow cannot run. Three ways forward:

- **(a) Recommended: the merged export carries rows forward from an existing merged set.** A new source kind, `carried_from_merged_set`: the rows of named sources are copied from merged v004 into the new set, with the original source ids kept in `source_index`, box ids minted from content by `mint_detection_instance_keys`, and the rows flagged as carried. Only sources with no surviving video may be carried. Before carrying, each source's pixels are classified with the 2026-11-30 parity method; a range-expanded source is refused, and the result is recorded. The new set states that it mixes canonical and carried pixel provenance.
- **(b) Convert the 52 recovered stores into per-recording stores.** Not recommended. It presents rebuilt copies as the deleted originals, which the recovery explicitly declined to do; it needs invented full-frame and review history; and it leaves out group C.
- **(c) Leave groups A and C out.** The new set would hold B and D, plus the 20 Batman stores that already carry box ids if they are wanted. It loses 11,734 labelled frames.

### What does not change

- The lane letterbox recipe is still unproven until Orange's fixture exists, so group D's base cannot be published for production before that, or before the user waives it.
- The trainer, and every store the workflow already made.
- The two palm-3 review stores and their eight completed tasks stay as history until the new stores validate. They are then retired, not edited.

## Order of work

| PR | Contents | Change class |
|---|---|---|
| 1 | Publisher and validator accept a frame list | New option |
| 2 | Reviewed-box import through the curation writers | New interface |
| 3 | Merged export: carried sources, pixel classification, contract version 6 | Schema version change |
| 4 | Data: palm-3 and sleepyfish stores, then the new merged set | Each run needs the user's go |

## Questions for the user

1. **Groups A and C (11,734 frames, no video):** carry them forward from merged v004 as flagged rows (a), convert the recovered stores (b), or leave them out (c)?
2. **Palm-3 boxes:** bring the boxes you accepted on 2026-12-09 in through the new reviewed-box import, or relabel the frames from a detector run in the app? On camera 2010095 the rig's detector had no detection on about 47% of the picked frames (they were picked partly because it missed), so relabelling means drawing several hundred boxes by hand.
3. **Sleepyfish:** decode their frames again to remove the range expansion and bring their existing boxes across by the same import? The alternative is to use the stored images, which are known to differ from the rig's pixels.
4. **Frame lists in the publisher:** is this the right standard step for chosen frames, including for labeling prioritization later?

## Decision log

- 2026-12-15: the user asked for this design and set the rule quoted at the top.
- 2026-12-19: the user approved building PR 1 (publisher frame list) and PR 2 (reviewed-box import): "Lets do this for now". This answers questions 4 and 2: frame lists are the standard step for chosen frames, and the palm-3 boxes accepted on 2026-12-09 come in through the reviewed-box import. PR 1 is #560.
- 2026-12-19: separately, the user decided detect promotion must fail when the canonical decoder fails ("It should fail I think"); that is #559.
- Questions 1 (groups A and C) and 3 (sleepyfish) remain open. No data run is approved.
