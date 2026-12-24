# Contiguous swim-bout segments as training frames

- **Status:** draft. The user answered questions 1 to 6 on 2026-12-23 (see "Decision log"); question 7 is open. Nothing is built.
- **Owner:** the user. Drafted by the `palette-training-data` session. Last reviewed 2026-12-23, against `main` at `34ba0b6a5`.
- **Requested by:** the user, 2026-12-23:
  - "I need training data for entire swimbouts, contiguous, that we will seed with SAM3."
  - "We probably shouldn't make hundreds of bouts per camera if possible."
  - "look at datasets from the pipeline where bout segmentation has been done and, ideally, bout classification from megabouts so we can create training data segments that represent many types of bouts within the datastore itself."
  - "An additional feature should be classifying a given frame as being chosen from the isolated frames recipe or chosen as a contiguous stream of frames as well as a label of the classified bouts tied to the dataset, classification, etc that it came from."
  - Design it "in an extensible way unless our current framework cannot be made to handle it usefully."
- **Builds on:**
  - `docs/training_data_workflow.md` (the training store chain) and `fisheye.shared.sampled_training_frame_list` (the frame list).
  - `fisheye.training.motion_weighted_frame_selection` (today's isolated-frame selector).
  - `fisheye.labeling.selection.swim_bout_rows` and `mask_plan` (an existing whole-bout row selector, used once).
  - `docs/swim_bout_exact_storage_contract_20260803.md` and `docs/bout_classification_runs_contract.md` (the bout products).
  - `docs/design/2026-12-22-recovered-store-frame-base/README.md` (the precedent for a second declared kind of frame base).
- **Evidence:** three read-only investigations on 2026-12-23: the `bout-segmentation` session's answer, a reading of the training-store framework, and a census of bout products and videos on disk. Their scripts are scratch and are not Palette authorities; the numbers are repeated here so the design can be checked without them.

## Problem

Training stores today hold isolated frames. The only selector picks frames at least 33 frames apart, so no store built by the current chain holds a whole swim bout. A model that reads a tail through a bout, and the SAM 3 seeds for it, need runs of consecutive frames from bout start to bout end.

The user wants those runs chosen from recordings where the pipeline has already segmented bouts, covering many kinds of bout with few bouts, and wants every frame to say how it was chosen and every segment to carry its bout's identity and class.

## What exists today

### Bout products

| Product | Where | Recordings | Notes |
|---|---|---|---|
| Bout segmentation | `analysis/swim_bout_runs/<run>` in the analysis store | 153 | Speed-based (`peak_event`, `detect_bouts_multi_level.v7`). No tail signal is used. No class. |
| Per-bout kinematics | `analysis/bout_kinematics_runs/<run>` | 37 | Heading change, movement, eye gaze per bout. |
| Megabouts classification | `analysis/bout_classification_runs/<run>/per_bout` | **0** | The code, contract and validator exist. No recording in the live store holds a run. |

The 153 recordings with bouts, with the run to use for each cohort:

| Cohort | Recordings | Frame rate | Bouts | Strain in the registry | Resolved by |
|---|---|---|---|---|---|
| goodbatbadbat, August | 80 (4 more have only an unusable run) | 100 | 147,563 | AB (pigmented) | exact run name only; these runs are selector-ineligible |
| GoodCopBadCop, May and June | 33 | 100 | 61,193 | AB; 12 recorded as `EXPERIMENTAL` | `latest_complete` |
| RedScare, June | 28 | 100 | 43,839 | AB | `latest_complete` |
| sleepyfish 05-05 | 4 cameras | 30 | 120,571 | none recorded | `latest_complete` |
| sleepyfish 08-06 | 4 cameras | 30 | 79,235 | none recorded; non-pigmented by the user's statement of 2026-12-22 | `latest_complete` |

- Four goodbatbadbat recordings (2026-08-12T21-14-36/37Z, arenas 1 to 4) have only a run made with a 0.25 s smoothing constant, whose bouts are smoothed-speed humps and not discrete bouts. They are not selectable, which leaves 149 recordings.
- Per-bout kinematics exist on RedScare (28), one GoodCopBadCop recording and sleepyfish (8). No goodbatbadbat recording has them.
- Nothing dated after 2026-08-12 has bouts. No recording from the current rig (2026-11-05 onward, 206 on disk) has bout segmentation, track kinematics or a tail product.
- The registry records no non-pigmented fish at all. The user's rule is to confirm pigmentation by looking at a frame, not from a label.
- Megabouts: the one batch that ran (45 January recordings, May) lived on `/nvme1`, which is gone, and those recordings' videos are lost. One classified recording survives in a share folder outside the live store. Palette's classifier imports Megabouts from a checkout named with `--megabouts-repo` or `MEGABOUTS_REPO` (the local batch script defaults to `~/gitrepos/megabouts`, version 0.1.2, which also holds the classifier's weights). It imports and runs in Palette's environment on the workstation. It is not an installed package, the cluster container leaves it out on purpose, and there is no checkout on the cluster side. No session owns the classifier.
- Bout durations: at 100 frames per second the median is 24 frames (5th to 95th percentile 12 to 33). At 30 it is 10 frames (7 to 16).

### The training-store framework

- **The frame list already accepts adjacent frames.** `palette.sampled_training_frame_list` requires unique, strictly increasing indices and has no spacing rule. Version 2 carries a `selection` block that is free-form beyond a method id and version. Nothing validates what is inside it and nothing reads it after it is written.
- **Selection facts reach the store only as a copied document.** The block is copied into the store's publication record as JSON. No array holds a per-frame fact.
- **A built store cannot be extended.** The detector run, the crop rows and the composition digests bind the frame axis. One recording has one store, and a store has one frame base (the user's decision of 2026-12-20). A second frame list for a recording that has a store is refused everywhere.
- **Every frame is reviewed.** Box acceptance needs each stored frame to have a box or a reviewed "no fish" decision.
- **Row lineage survives to merged sets.** Every stage carries the camera frame number, and each merged export has a `source_index` group of per-row lineage arrays. A per-row category with a codebook attribute is an existing pattern (`pixel_source_codes` in crop runs).
- **Splits.** The merged keypoint export can keep a group together (`--split-unit leakage_group`, required for its immutable version 3; no group is finer than a recording). The merged detector and mask exports shuffle rows only.
- **A whole-bout selector exists.** `labeling/selection/swim_bout_rows.py` picks whole bouts for mask review tasks and records each row's bout in a `palette.labeling.row_selection` record. It was used once (59 whole-bout rows in the 08-06 camera 96 mask store). It has no margins, no stratification and no class label, and no exporter reads its record.

### Cost of one stored frame

Measured on two November stores:

| Part | Per frame |
|---|---|
| Full camera frame (`raw_video/images_full`, 4512 x 4512, uncompressed) | 20.36 MB |
| Downsampled frame (`raw_video/images_ds`, 640 x 640) | 0.41 MB |
| 384 px crop (lossless) | 0.11 MB |

The full camera frame is 97% of a store. In both measured stores no step of the chain read its pixels: every crop was cut from the acquisition crop video and the detector read the downsampled frame. A 30-frame bout costs about 620 MB with full frames and about 16 MB without.

## Decisions already made by the user

- One training store beside each recording; the store holds one frame base; no diverged or bespoke stores (2026-12-20).
- Training stores never carry incorrect pixel-contract information (2026-12-19).
- Splits are made when a merged set is exported, never by making separate stores (2026-12-09).
- New file formats and format changes go through the maintainer (2026-12-09).
- Not hundreds of bouts per camera (2026-12-23).

## Design

The design separates four things that are mixed today: **what was selected and why** (the frame list), **what the store keeps per frame** (the base), **what a merged set carries** (the export), and **how frames are stored** (the kind of base). Each can be built and merged on its own.

### 1. A segment is identified by its frames; its bout and its class are attached

The `bout-segmentation` session measured that bout numbers are not stable: across two runs on one recording, 2,013 of 2,018 bouts kept their frames and only 110 of 2,017 kept their number. So:

- **Segment identity:** the recording, the frame-index domain, and the first and last stored frame. Nothing else.
- **Segment source (provenance):** what the segment was cut around. For a swim bout: the run family, the run name and its `lineage_hash`, the method and its version, the segmentation recipe's id and digest (`recipe_id`, `recipe_sha256`), `candidate_id`, `signal_id`, `bout_id`, and the bout's start and end frames, with the peak frame where the segmenter has one. A run written before recipes existed has no recipe block; its absence means the speed-peak detector with the parameters the run records. Every recipe fills the same bout table in the same run family (`analysis/swim_bout_runs`), so the reader needs one shape; `tables/bouts.peak_frame` is filled only by the speed-peak detector (`palette_speed_peak_event.v1`). A run written by `megabouts_trajectory_segmentation.v1` has `peak_frame` -1 and `peak_time_s` NaN for every bout, as the threshold method does; the frame of Megabouts' activity peak is stored separately, in the optional `megabouts_segments` bundle (`peak_frame`, with `onset_frame`, `offset_frame` and `peak_kinematic_activity`). The reader therefore treats -1 as "no peak", never takes an event time from `tables/bouts.peak_frame` without checking the recipe, and records with each segment which array its peak frame came from. This is why the recipe is recorded with every segment. A segmenter outside that family is another source value with its own fields; the segment record does not change shape.
- **Segment labels (zero or more):** each label names its classification run, the classifier and its version, the adapter version, the class and its probability, and the classifier's own window. A new classifier version adds a label; it never changes the segment.

This is what keeps a class "tied to the dataset, classification, etc that it came from" without making the class part of anything's key.

### 2. Frame list version 3: validated per-frame kind and a segment table

A new method id inside version 2's free-form block would be accepted today, but nothing would validate it and nothing downstream could rely on it. The user asked for a per-frame classification and a traceable bout label, so they are made part of the grammar.

Version 3 of `palette.sampled_training_frame_list` adds, all validated by the one existing validator:

- `selections`: a list of the methods that contributed frames, each with `method_id`, `method_version`, `selection_kind` (`isolated_frame` or `contiguous_segment`), its parameters, and what it read (paths and digests). The motion-weighted selector becomes one entry, unchanged.
- `frame_selection`: one entry per frame, aligned with `source_frame_indices`, naming which selection chose the frame. A frame chosen by two methods records both.
- `segments`: the table of section 1 (identity, source, margins, the stratum the segment was drawn for, flags such as `gap_censored`).
- `frame_segment`: one entry per frame, the segment it belongs to or none.
- `segment_labels`: the labels of section 1.

Rules the validator enforces: every frame of a segment is listed and consecutive in the camera-frame domain; segments do not overlap; a frame with kind `contiguous_segment` belongs to exactly one segment; every label names a segment that exists.

Versions 1 and 2 stay valid and unchanged. The sealer's union of several lists (`palette.supplied_frame_lists`) currently loses which frames came from which list; under version 3 the union is a list with several `selections`, so that loss goes away.

### 3. The store keeps the per-frame facts as arrays

Beside `raw_video/original_frame_indices`, the publisher writes:

- `raw_video/selection_kind_codes` (one code per frame, with the codebook in the array's attributes: `isolated_frame`, `contiguous_segment`),
- `raw_video/segment_index` (the frame's segment, or -1),
- a `raw_video/segments` table (first and last frame, source fields) and a `raw_video/segment_labels` table.

The base validator checks them against the frame list the store was built from. Stores built from a version 1 or 2 list have none of these arrays and are read as "every frame isolated, no segments", which is what they are.

### 4. Merged sets carry the kind and the segment per row, and split by segment

- Each merged export (detector, keypoints, masks) gains two `source_index` arrays per row, `selection_kind_codes` and a segment key, plus a per-set segment table with each segment's source and labels. A merged row can then be filtered or weighted by kind, by bout source or by class without opening the source stores.
- **Split unit.** A set that contains any contiguous segment must be split so that a segment stays whole. The detector and mask exports gain a grouped split (segment as the smallest group; recording or subject where the keypoint export already uses them), and all three refuse a row-level split when segments are present. Without this, near-identical neighbouring frames land in both training and validation and the validation score means nothing.

### 5. The selector: a cohort plan, then one list per recording

Ten to thirty bouts in one recording cannot cover the rare kinds. The `bout-segmentation` session's recommendation, adopted here:

- **Select at cohort level.** One sealed cohort plan names the recordings, the bout run of each (by exact name; `latest` is not trusted, and the goodbatbadbat runs have none), the strata and their fixed bin edges, and the quota per stratum. The plan is filled across recordings, then one frame list per recording is written, each citing the plan's digest.
- **Strata are measured kinematics, not Megabouts classes.** From the bout table itself, available for every cohort: peak speed, duration, and net displacement or path length. Absolute heading change is added only for cohorts that have a per-bout kinematics run (RedScare, sleepyfish); goodbatbadbat has none, and computing heading change there would be a new analysis product, not something the selector does quietly. Bin edges are fixed for the cohort. Equal counts per non-empty bin, plus the extremes (fastest, and largest turns where heading change exists).
- **Spread** through the recording and over context (for the chaser recordings, chase against rest).
- **Gates:** the run's default signal only (the bout table holds five signals); `threshold_crossing_valid`; the whole segment inside the recording and present in the video; duration bounds.
- **Tracking gaps are kept on purpose, as a small flagged stratum.** Bouts with a tracking gap inside them (`gap_censored`, 3 to 18% depending on cohort) are frames where tracking failed, which new labels should fix. Whether they are the fast bouts depends on the cohort: on sleepyfish 08-06 camera 93 they are (median peak speed 31.0 mm/s with a gap against 12.6 without; 32% of the fastest 5% of bouts have a gap); on two goodbatbadbat recordings measured they are not clearly so. The gap also cuts the bout: on goodbatbadbat the gap bouts are short (median 12 to 14 frames against 23 to 24), so their recorded start or end is the gap and not a true bout boundary. Segments in this stratum are therefore cut around the peak frame with a fixed half-width, and their flag says the bout boundaries are not trusted. The peak frame is `tables/bouts.peak_frame` for a speed-peak run and `megabouts_segments/peak_frame` for a Megabouts trajectory run; a bout with no peak frame from either is left out of this stratum.
- **Margin:** 100 ms before the bout start and after its end, scaled by frame rate (3 frames at 30 frames per second, 10 at 100). At 30 frames per second the speed-based start is about one frame late for the tail (the tail has already bent at the start frame in 40 to 48% of isolated bouts). At 100 it is not late in general (median 0 to 10 ms after the first movement) but is 20 ms or more late in 12 to 22% of bouts. The margin covers those and gives posture before and after. Segments whose margins would contain a neighbouring bout are either avoided or record both bouts.
- **Reuse:** the bout table loader and its frame-axis check in `labeling/selection/swim_bout_rows.py`. It must gain the exact-run reader for selector-ineligible runs, which it refuses today.

A recording's list can hold both kinds: the isolated frames from the motion-weighted selector and the segments from this one.

### 6. Megabouts labels: recorded when they exist, not used to choose

No recording has Megabouts classes today, so nothing can be selected by them. The design does not depend on them:

- The label table of section 1 is ready for them. When a classification run exists for a recording, its label for each selected bout is attached, with the classifier's version and probability.
- Two separate reasons argue against driving selection by these classes.
  - **Reliability on our data.** In the `bout-segmentation` session's by-hand runs of Megabouts in trajectory-only mode, outside Palette's adapter: 18 to 22% of labels change when the input trajectory is mirrored left for right; capture swims are assigned to fish with no prey; at 30 frames per second the median probability is about 0.6.
  - **Circularity in Palette's adapter.** The adapter feeds the classifier tail angles built from the subject-shape tail samples, which come from the masks, and it drops windows with too few valid tail samples. Choosing by its classes would favour frames where masks already work.
- Producing Megabouts labels needs a classification run on the recordings (on the workstation, where the checkout is, or on the cluster after the checkout is made available there), and tail angles from masks for each recording. The user decided on 2026-12-23 to do that later; the label table is the place it will fill.

### 7. Storage: a declared kind of base without camera frames (a pixel-contract decision)

With full camera frames, twenty bouts in one 100 frames-per-second recording are about 18 GB, and the review load is the same either way. Without them the same bouts are about 0.5 GB.

The proposal is a third declared kind of frame base, beside the sampled base and the recovered base: **a crop-sourced base**. Its rows hold the downsampled frame and the camera frame number, and no camera frame. It states the camera frame size, as the recovered kind does. On it:

- detector inference reads the downsampled frame (as it does today);
- box review reads the downsampled frame (as the web app does today);
- crops are cut only from the acquisition crop video by the existing contract path, with the full-frame fallback forbidden;
- tools that need camera pixels refuse it by name, as they refuse the recovered base.

It is only possible for recordings that have a lossless crop video. It is declared for the whole store, not per row, so a store never mixes rows with and without camera frames.

One consequence needs a decision: when a reviewed box does not fit inside the recorder's crop window, today's chain falls back to the camera frame. Without one, that frame has no crop. In the two measured stores this never happened (333 of 333 rows came from the crop video).

### What this design does not do

- It does not add frames to an existing store. The 16 November stores stay as they are.
- It does not produce bout segmentation or Megabouts classes for any recording.
- It does not change how isolated frames are selected.
- It does not change any pixel contract. Section 7 proposes a new declared kind and is the user's decision.

## What it takes to get non-pigmented whole bouts

The user's need is whole bouts from non-pigmented fish. The two facts above collide:

- Recordings **with bouts** are almost all AB wild type. The only non-pigmented ones are sleepyfish 08-06: 30 frames per second, recorded as 55 clips per camera (the sealer requires a single-file video today), and three of the four cameras already have a store at the recording's store path.
- Recordings **of non-pigmented fish on the current rig** (the 16 from 11-05 and 11-06) have no bout segmentation, and each already has a store that cannot be extended.

So one of these has to happen first, and which is the user's choice (question 2):

- **A. Produce bout segmentation on the November recordings.** The speed-based detector needs only a position series and the frame clock. The existing route is the provider-behaviour chain, which needs a subject-position run and a body-frame run in each recording's analysis store; seven current-rig recordings have the inputs for that today, and none has run it. The `full-pipeline-runner` session owns that walkthrough. Then the November stores would be rebuilt with a list that holds both the existing isolated frames and the new segments, under new run names. Whether the finished box reviews can be carried to a rebuilt store is not established.
- **B. Start with the recordings that have bouts and no store** (goodbatbadbat, 80 usable recordings, 100 frames per second, lossless 384 px crop video, AB). Its strata would be peak speed, duration and displacement, without heading change. This proves the whole design end to end on pigmented fish, with no dependency on other work.
- **C. Sleepyfish 08-06 camera 93** (non-pigmented, bouts exist, no store). It needs the sealer to accept clip recordings, and 30 frames per second gives about 16 frames per bout.

## Review load

Every stored frame is a box-review item and then a mask-review item with four parts. Twenty bouts at 100 frames per second with margins are about 880 frames per recording. The store size can be reduced by section 7; the review time cannot. The number of bouts is therefore set by review time, not disk, and belongs in the cohort plan as the user's number (question 3).

## Proposed order of work

1. Frame list version 3 and its validator; the store arrays; the base validator. No selector yet.
2. The cohort selector for swim-bout segments, and the exact-run reader.
3. Merged-export arrays and the segment-aware split, with the refusal of row-level splits.
4. The crop-sourced base, if the user approves it.
5. Whichever of A, B or C the user chooses, as a campaign on the existing chain runner.

Each step is its own PR and needs the user's merge word. Steps 1 to 3 change formats.

## Questions for the user

Decided on 2026-12-23:

1. **Format.** Frame list version 3 with validated per-frame kind, segments and labels: "I agree new version".
2. **Which recordings first.** B to prove the design, and A started in the background: "lets start with b to prove it ... and start A in the background too". B is the goodbatbadbat recordings; A is bout segmentation on the November non-pigmented recordings, which runs through another session's pipeline chain.
3. **Budget.** Ten bouts for the first cohort: "just 10 bouts to just see if it works at all".
4. **Storage.** Full camera frames are kept for now: "I think we should keep the full frames for now". Section 7 is not built.
5. **Splits.** A merged set that contains segments keeps each segment whole and refuses a row-level split: "Yes please".
6. **Megabouts.** Later. Each segment has a place for the class, filled in when a classification run exists.

Open:

7. **Tracking-gap bouts.** Include a small flagged group of bouts in which the tracker lost the fish for some frames (section 5), or use only clean bouts? Recommended for the ten-bout proof: two of the ten.

Found after the answers, and being scoped: the store builder refuses the goodbatbadbat recordings at sealing ("records no full-frame video collection"). It was written for the current rig's recording layout; the August recordings describe their video and crop files differently. Option B needs the builder to read that older layout first.

## Decision log

- 2026-12-24: corrected where the peak frame comes from. The `bout-segmentation` session reports (worktree `bout-segmentation-recipes-20261223`, uncommitted, palette tree `pal-v590`) that a Megabouts trajectory run writes -1 in `tables/bouts.peak_frame` and keeps the activity peak in the optional `megabouts_segments` bundle; the segment source and the tracking-gap stratum above now say so. It also reports (`pal-oag7`, not measured here) that on sleepyfish 08-06 camera 2010093 at 30 frames per second Megabouts with package defaults has no bout for 14,414 of 21,135 speed-peak bouts, 99.4% of them peaking below its default `peak_prominence` of 0.4. If that recipe became the default for a 30 frames per second cohort, most of the bouts counted in this document for that cohort would not exist in its runs; the counts here are from speed-peak runs.
- 2026-12-24: the segment source gains the bout segmentation recipe's id and digest. The `bout-segmentation` session reports the user's decision of 2026-12-23 (palette tree `pal-v590`; not said in this session): bout segmentation becomes a method with named recipes, one common bout table that every recipe fills, and a Megabouts trajectory-segmentation recipe as the default "for now". Registered so far in that session's worktree, uncommitted: `palette_speed_peak_event.v1` (today's detector, unchanged) and `megabouts_trajectory_segmentation.v1` (no classifier). No run in a store has a recipe yet. Section 6 (Megabouts class labels) is unchanged: segmentation by Megabouts is not classification.
- 2026-12-23: the user answered questions 1 to 6 (quoted under "Questions for the user"). Corrected: Palette's classifier does import Megabouts, from a workstation checkout, as the user said; the earlier draft said it was not installed. Found: the store builder refuses the goodbatbadbat recordings' older layout.
- 2026-12-23: corrected after the `bout-segmentation` session read the draft: the reason for the margin (late by one frame at 30 frames per second, late in a minority of bouts at 100); the tracking-gap stratum (not reliably the fast bouts; boundaries not trusted, cut around the peak); heading change is not available for goodbatbadbat; the two Megabouts arguments separated by source; four goodbatbadbat recordings with only an unusable run excluded; peak frame optional in the source record.
- 2026-12-23: drafted after the user asked for a spec. Inputs: the `bout-segmentation` session's answer, a reading of the training-store framework, and a census of bout products and videos on disk. No code written.
