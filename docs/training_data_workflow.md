# Training Data Workflow (Sampled Imports + Detection Iteration)

This document describes a practical, repeatable workflow for building YOLO training data from large videos **without** full-resolution imports. It favors small, sampled Zarrs for training + QC and uses detection runs on raw videos for scaling.

## Overview
- **Raw MP4s remain the source of truth** for full-resolution data.
- **Sampled Zarr imports** provide a compact, repeatable training dataset with metadata.
- **Analysis Zarr detection runs** stream the source video without importing
  full-frame pixels and retain acquisition and model provenance.
- **Refinement + QC** is a first-class step before training updates.
- **Iteration**: train → run detect on more videos → refine → curate → retrain.

## Recording Analysis Stage Contract

For recording analysis archives, the canonical stage order is:

1. import/create analysis archive + metadata/stimulus
2. detect
3. detect quality
4. refine (optional)
5. registry rescan (optional)

Single recording wrapper:

```bash
scripts/py -m fisheye.utils.run_recording_analysis_pipeline \
  --recording-dir "$REC" \
  --registry "$PALETTE_REGISTRY_PATH" \
  --apply
```

Batch wrapper:

```bash
scripts/py -m fisheye.utils.import_recordings_analysis "$PALETTE_RECORDINGS_ROOT" \
  --recursive \
  --registry "$PALETTE_REGISTRY_PATH" \
  --apply
```

Canonical detection resolves a registered model and publishes through the
node-local atomic adapter; direct `detect_yolo` calls are not canonical
recording publication. See `docs/recording_analysis_pipeline_contract.md` and
`docs/detection_publication_contract.md`.

## Recommended Workflow

Training crop pixels have two first-class materialization providers: direct
source-video PyNvVideoCodec-luma decode and exact verified flat-cache reuse.
The cache is optional and never remains a runtime dependency of the resulting
training Zarr. Crop-v2 rows may be selected by stable `instance_key`, including
multiple observations from one frame. Detection review remains first-class:
the composed path requires sampled full/downsampled frames plus complete
canonical and refined detection-review runs, with refined review approved for
training, before it accepts crop enrichment.
Every crop row must match refined detection review by `instance_key`, original
frame, and normalized box. Crops are added to the training store itself: the
crop run is built on node-local scratch and imported atomically into the
reviewed `<recording>_training.zarr`. A recording has one training store; the
separate-copy mode (`--create-artifact`) is not used for it. See
`docs/training_crop_materialization_providers_20260805.md` for the shared
output contract and current activation gates.

The maintained online `detect_training` labeler presents every observation in
the current frame, including empty and multi-detection frames. Existing boxes
are edited or removed by stable `instance_key`; new boxes are keyless until the
server-side curation writer allocates their immutable identity. A save replaces
the current frame's collection atomically and records the before/after
collection in the labeling audit event. The older standalone detector reviewer
remains a single-box compatibility surface.

Generated detection-review tasks continue to queue missing or non-accepted
frames by default. Use `generate-detect-training-tasks --include-all` when the
assignment must inspect every sampled frame, including accepted frames where a
second observation may need to be added.

### Building a recording's training store on the cluster

For a recording with one video per camera (in either layout below), the
whole store is built by one chain on the Snakemake runner, `training_store`
(`workflows/chains/training_store.json`). There is one store per recording,
`<recording>/zarr/<recording>_training.zarr`, and every step writes into it:

| Step | What runs | Done when |
|---|---|---|
| `publish_base` | `publish_sampled_training_base` with the sealed frame list | the store is a valid published base holding exactly those frames |
| `detect` | `run_sampled_training_detection_canary --model-spec` (no registry) | the detector run binds to the store and was made by the sealed model |
| `review_seed` | `refine_detect --per-frame-top-k 1 --selector-ineligible --config configs/fisheye/training_review_seed_refine.yaml` | the review run is valid and names that detector run |
| (a person) | box review in the labeling app, then `accept_detect_review --selector-ineligible-candidate` | |
| `publish_crops` | `publish_training_crop_materialization --acquisition-crop-video` into the store | the crops bind to the accepted review |

`publish_crops` is gated on the accepted review. The runner never waits on a
person: a recording whose review is not accepted is listed as awaiting review
and picked up by a later run.

The sealing command recognises two layouts of the recording's analysis Zarr
and refuses anything else; it reports the one it found as `video_layout`:

- `clipped_video_collection`, unified recordings (2026-11-05 onward): the full
  video is the one member of `source_video_metadata.collection`, and the crop
  video and metadata are the one member of the crop ledger's
  `source_media_members`.
- `single_video`, earlier recordings such as the 2026-08 goodbatbadbat ones:
  `source_video_metadata` is `palette.source_video_metadata.v2` with layout
  `single_video`, a recording-relative locator (resolved by
  `fisheye.shared.source_video_metadata`) and no collection. The crop ledger is
  a `single_video_v1` ledger naming its crop video and metadata inside the
  recording, and its row count must equal the video's frame count.

In both, the chain takes frame `i` of the full video to be acquisition frame
`i` (`recording_frame_id - 1`): the base's `original_frame_indices` are joined
to the crop metadata on it, and swim-bout runs count frames the same way. The
crop summary is `<crop video stem>_summary.json` beside the crop video.

A `single_video` recording is sealed only when its analysis Zarr declares that
numbering and proves it; each refusal names what is missing or differs:

- The acquisition frame domain,
  `analysis/acquisition_camera_frames/<camera>@acquisition_camera_frame`
  (digest and live source metadata verified by
  `load_persisted_acquisition_camera_authority`), is
  `external_video_sequential_frame_index_v1` from frame 0, and its
  `frame_count`, `source_total_frames` and last frame + 1 all equal
  `source_video_metadata.total_frames` and the crop ledger's row count.
- The detection run `detect_runs` selects (`latest`/`latest_complete`) or,
  for a canonical successor, the legacy run its `source_evidence` names, is
  complete and carries a digest-verified `detection_acquisition_frame_mapping`:
  operation `full_untrimmed_video_decode_identity_to_acquisition_v1`, bound to
  that frame-domain record and to this video's locator and fingerprint, with
  `source_total_frames` equal to the video's frame count. Its
  `decode_domain_proof` is an exact-count proof (for these recordings
  `pynvvc_exact_count_and_eof_probe_v1`) and `timing_summary.frames_processed`
  equals the frame count.

The clipped-collection layout is sealed without this check.

Compressed crop video is a valid training source. The maintainer's decision
(2026-12-23): "So long as the compression is part of the provenance, we need it
to be able to be used for seeding, training models, etc." The crop run's pixels
are named `orange_mono_pynvvc_luma_uint8_v1` when every reviewed row came from
the crop video (no full-frame fallback row) and the crop video is lossless or
constant QP under `palette.orange_crop_cqp_gop1.v1`. The name describes the
pixels; the compression is recorded beside it in `source_crop_compression` and
read with `crop_run_source_compression`. Runs made before 2026-12-23 resolve to
the same name and compression from their recorded encoder contract. A run with a
fallback row, or with a compression outside both rules, has no pixel contract
name. Each row's `pixel_source_codes` entry says whether its pixels came from
the crop video or the full-frame fallback; since 2026-12-23 the labels are
version 2 of the code map (`pixel_source_code_map_version = 2`), which make no
compression claim. Older runs keep the version 1 labels, whose
`acquisition_crop_video_lossless` is historical. See
`docs/training_crop_materialization_providers_20260805.md`.

A fallback row is a row whose pixels were cut from the store's own full frames
because the crop video could not supply it (for example a blank crop frame, or a
reviewed box outside the recorded crop). It carries no pixel format name. The
maintainer's decision (2026-12-24), on "Name by row: rows from the crop video
carry the shared name with the compression record, fallback rows stay unnamed,
and seeding takes only the named rows": "I agree with this". A run with fallback
rows therefore still has no pixel contract name as a run, and
`crop_run_row_pixel_sources` (in `fisheye.shared.zarr.crop_consumer`) says row by
row which rows are named: the crop-video rows, under the same conditions as the
run-level rule, with the compression record beside them. A row counts as a
crop-video row only when its own record agrees: crop-video code, no fallback
reason, and a crop-video frame it came from. He also agreed that
unnamed rows stay out of merged training exports until their pixels have a named
format. Mask seeding takes only the named rows (PR #695), and the merged
exports leave the unnamed rows out (below).

Which rows that leaves out is one rule,
`crop_run_rows_excluded_for_unnamed_pixels` (same module, rule id
`palette.crop_rows_unnamed_in_a_run_named_by_row.v1`): a row is excluded when
its run names at least one row and this row is not named. A run with no named
row excludes nothing. Most crop runs made before pixel formats were named have
no named row, and their labels are used as before; excluding every unnamed row
would empty their exports. Consumers of reviewed labels (mask row validity, the
merged exports) are to take the excluded rows from this function and from
nowhere else, so that a mask or keypoints written to a fallback row later, even
after approval, are not taken as a training row.

Who calls it, as of 2026-12-25:

- **Mask row validity** (`fisheye.shared.subject_mask_seed_validity`):
  `training_row_validity` is what was written on a row AND "its crop run does
  not exclude it". This is what consumers that do not go through the merged
  mask export read: the keypoint-from-masks plan, boxes centred on a mask,
  review copies.
- **The merged mask export** leaves the excluded rows out altogether: their
  crop, mask, validity and every per-row index array. It takes the rows from
  the same exclusion the validity uses, on the crop run whose pixels it
  copies. The rows that remain keep the validity that was written on them.
- **The merged keypoint export** (source kind `legacy_crop_keypoints`) takes
  the excluded rows out of the rows its row gate selected, so they are in no
  array either.
- **The mask task planner** (`fisheye.labeling.selection plan-masks`) puts
  no such row of a *seeded* run into a labeling task: it takes the rows to
  leave out from the seed's reasons, and says so in each task's note. It
  does not yet do so for a run that was never seeded (known gap, below).
- **The keypoint-from-masks plan** (`native_mask_tail_review`) refuses such
  rows, or keeps them unsupervised with `--keep-partially-supervised-rows`,
  and names them as rows without a named pixel format, not as empty seed
  rows. On a crop run the reader refuses (below) it refuses the mask run
  with the crop run's reason, also for a run that was never seeded, and
  does not call that missing seed validity.
- **The training-data catalogue** keeps `mask_seed_validity_status` for what
  was written on the run (a never-seeded run with excluded rows is
  `not_from_a_seed`) and names the excluded rows in
  `mask_seed_validity_reason`.

Known gap, a named follow-up (owners: the row-validity guard's owner and the
labeling session). For a run that was never seeded, over a crop run with
fallback rows, the task planner still takes the rows to leave out from seed
reasons only, so it leaves out none: those rows are offered to a labeler,
and with `--split-empty-seed` they go to the priority "Draw missing" task
(row validity reports them as not valid), although the export will leave
out whatever is drawn on them. The planner cannot be changed alone: the
labeling review coverage (`labeling/partial_task_review.py`,
`unreviewable_rows_for`) also takes the rows it does not wait for from seed
reasons only, so a planner that left those rows out of every task would
leave a run that could never be approved through partial tasks. The two
change together in the follow-up. A test pins today's behaviour
(`tests/unit/fisheye/test_export_leaves_out_rows_without_named_pixels.py`).
With `--split-empty-seed` the planner reads row validity, so it stops with
row validity's refusal: for any mask run whose acquisition-hybrid crop run
the reader refuses, and for a v4-made run whose crop run cannot be
resolved, no longer agrees with its seed, or whose seed record is gone.
Without that option it never reads row validity and plans as before.

Both exports say so in the set, once per source and only for a source that
left rows out: root attribute
`training_export.rows_left_out_for_unnamed_pixels`, a list of

```json
{"source_index": 0, "source_crop_run": "crop_acquisition_384_v1",
 "rule": "palette.crop_rows_unnamed_in_a_run_named_by_row.v1",
 "crop_row_count": 2266, "excluded_row_count": 2,
 "excluded_row_reasons": {"sampled_images_full_fallback": 2},
 "excluded_rows": [196, 878],
 "left_out_row_count": 2, "left_out_rows": [196, 878]}
```

`excluded_rows` are the stored rows of the crop run the rule excludes;
`left_out_rows` are those of them this export would otherwise have written
(all of them for a mask export, which takes every row; for a keypoint export
only the ones its row gate had selected). The rows exported are, as always,
the export's own `source_index/source_roi_idx`. An export with no such source
has no such key and is what it was. The rows are listed in full, not
digested. On the real training stores as of 2026-12-25, three crop runs have
such rows: the 2026-12-07 pigmented store (2 of 2,266) and two reviewed
Batman stores of 2026-07-21T20-12-57Z, arena_1 and arena_3
(`..._reviewed_acquisition_crops_384_v1_training.zarr`, 1 of 200 each).

A crop run the reader refuses (maintainer decision 2026-12-31: "I agree
with mask export waiting"). The reader refuses a crop run whose own stored
state cannot be read as a pixel naming
(`crop_consumer.CropRunDeclaredStateRefusal`): a declared pixel contract
that contradicts its source profile or its evidence, a `run_manifest` of
another schema, a stamped compression record that disagrees, row arrays of
different lengths. That is a defect of the crop run's metadata, and nothing
here repairs it. What happens to the masks on such a crop run depends on
whether the crop run could hold full-frame fallback rows at all:

- **A crop run that can be named by row** (an acquisition-hybrid run,
  `crop_run_can_be_named_by_row`: `training_materialization_provider` is
  `sampled_acquisition_crop_video_hybrid`; the question reads that one
  attribute, so it is answered also for a run whose manifest is invalid).
  Such a run can hold rows cut from the full frame, and while the reader
  refuses it they cannot be told from the others. Row validity refuses
  every mask run on it, seeded or not, and the mask export refuses with it:
  the export waits until the crop run's metadata is repaired or the crop
  run is built again. The refusal names the mask run, the crop run and the
  reader's reason. If the question cannot be answered the run is treated
  as one that can be named by row.
- **Any other crop run.** It can never have an excluded row, so its pixel
  naming is "not judged" and its masks are exported exactly as before the
  rule (every row, the same validity and rule name). The set says so for
  that source in
  `training_export.sources_whose_crop_pixel_naming_could_not_be_judged`:

  ```json
  {"source_index": 0, "source_crop_run": "crop_default_screen_...",
   "rule": "palette.crop_rows_unnamed_in_a_run_named_by_row.v1",
   "outcome": "not_judged_every_row_exported",
   "reason": "Acquisition crop-video run declares a pixel contract that differs from its authoritative PyNvVC luma source profile."}
  ```

  `reason` is the reader's refusal, word for word. The key is absent when
  no source is in that state, and it is a different key from
  `rows_left_out_for_unnamed_pixels`: nothing was left out. What the reader
  asked of the crop run before it refused is in the source record, the
  attribute it refused on and the provider attribute included, so once the
  crop run is repaired the check command reads the source as changed.

A mask run that is a `promptable_subject_mask_seed_v4` seed, or was made
from one, is refused on either kind of crop run.

Measured on the real training stores (a read-only pass, 2026-12-25 to
2026-12-31; 153 stores, 280 crop runs): the reader refuses 28 crop runs.
20 are not hybrid runs (16 DefaultScreen runs of 2026-07-01/02 and 4
GoodCopBadCop runs of 2026-07-02: crop-video runs that declare a pixel
contract differing from their source profile) and keep exporting, with the
record above. 8 are the hybrid runs of Batman 2026-07-21T20-12-57Z, arenas
1 to 4, a keypoint-review store and a mask-review store each, whose
`run_manifest` was written under another schema; the arena_1 and arena_3
runs hold one fallback row each. The mask exports of those four mask-review
stores wait until the crop runs' manifests are repaired or the crop runs
are rebuilt.

The keypoint export agrees: it asks only acquisition-hybrid crop runs, and
a hybrid crop run the reader refuses stops it with the reader's own
refusal (where the pixel contract is resolved, or where the rows are
decided). The 20 crop-video runs are not asked and export as before.

A crop run that loses its evidence after a seed was made (review of
PR #714). The rule reads the crop run as it is now. If an acquisition-hybrid
crop run loses one piece of the evidence that names its rows (an attribute
such as `pixel_verification`, or one of the per-row arrays), it names no row
at all and the rule excludes nothing, so a mask drawn on a fallback row
would be exported again. A mask seed keeps its own record of the rows that
had no named crop pixels when it was written (reason `crop_pixels_not_named`
in `seed_reason_code`; the seed validator holds it equal to the crop run's
unnamed rows). So for a seed run that could write that reason, and for a
refined run made from it (an editable run, or an assembled run through its
component sources), row validity requires the rows the crop run excludes now
to be exactly the rows the seed wrote as unnamed, and refuses otherwise,
naming the run, both sets of rows and the crop run. The export refuses with
it. There is no legitimate way for the two to differ afterwards: a crop run
is immutable once published, and a crop run that is made again needs a new
seed. When the seed run, or its reason array, is no longer in the store, a
run that is a `promptable_subject_mask_seed_v4` seed or was made from one is
refused as well: the seed held the only record of the rows that were unnamed
when it was written. A run that was never seeded has no such record and is
not checked.

Which seeds could write the reason is read from the seed itself, and any one
of three things is enough: the seed records how its crop run named its rows
(`seed_crop_source` holding `row_naming`, the record the seed validator
requires of a seed that may write the reason), or its `method` is
`promptable_subject_mask_seed_v4`, or its reasons hold the code. A seed of
`promptable_subject_mask_seed_v3` (the seeds of the November 2026 stores)
shows none of them: it never looked at how its crop run names its rows,
seeded a row cut from the full frame like any other, and holds the reason
on no row whatever its crop run. Such a seed is not compared. For it, and
for a run made from it, the crop run's exclusion applies as for a run that
was never seeded: the excluded rows are left out and recorded. A seed that
could write the reason and holds none, on a crop run that leaves rows out,
is refused. A seed row counts as unnamed when any of its components
carries the reason; the writer puts it on all of them.

What this does not cover (a named follow-up, not built). A run that was
never seeded, and a run made from a seed that could not write the reason,
have only the crop run to go by. If an acquisition-hybrid crop run's
`training_materialization_provider` attribute, or any of its row-evidence
arrays (`fallback_reason_codes`, `source_crop_meta_row_indices`,
`source_crop_video_frame_indices`, `source_crop_local_frame_ids`), or its
`pixel_verification` attribute is removed while its `pixel_source_codes`
still hold a fallback code, the reader names no row, so the rule excludes
nothing: every row of such a mask run is exported, the rows cut from the
full frame included, and the set records nothing about it (no
`rows_left_out_for_unnamed_pixels`, no
`sources_whose_crop_pixel_naming_could_not_be_judged`). A run made from a
seed that could write the reason is refused in the same situation, as
above. The check command does report such an edit as a change when an
export made before it exists, because the attribute or array is in that
export's source record; an export first made after the edit has nothing to
be compared with. A test pins this
(`test_a_never_seeded_run_exports_its_fallback_rows_once_its_crop_run_loses_what_names_its_rows`).

A source left with no row gives no row and stays listed, with its source
record, as a source with no rows always did (a keypoint source whose selected
rows are all excluded; it cannot happen to a mask source, because a row is
excluded only when another row of the run is named). A set whose only source
is left empty is refused by the mask export ("contain no rows") and written
empty by the keypoint export, as before for a source without rows.

What decides the rows is in the source record
(`training_export.source_run_digests`, below), so the check command reports
a source whose row evidence changed after the export, whether a row would
now be left out or taken in.

Not covered: the `materialized_pose_crop` and `recovered_pose_crop` keypoint
source kinds. Their run is a self-contained re-cut with its own pixel
contract, not an acquisition-hybrid crop run, so the rule excludes nothing of
it; whether a re-cut row made from a fallback row should stay out is not
decided. The detection export copies full frames (`raw_video/images_ds`), not
crops, so it has no such rows.

Operator steps, all on the workstation:

```bash
# 1. Resolve the registered detector once (reads the registry read-only).
scripts/py -m fisheye.utils.resolve_detection_model_spec \
  --registry "$PALETTE_REGISTRY_PATH" --model-run-id <registered detect run> \
  --output "$CAMPAIGN/detector.model_spec.json"

# 2. Seal one task per camera stream (reads each recording's analysis Zarr).
scripts/py -m fisheye.utils.seal_training_store_tasks \
  --campaign-dir "$CAMPAIGN" \
  --analysis-zarr /path/to/<recording>/zarr/<recording>_analysis.zarr \
  --detector-model-spec "$CAMPAIGN/detector.model_spec.json" \
  --import-config configs/fisheye/import_batman_training_canary.yaml \
  --run-tag <tag>

# 3. Look, then run. The campaign config gives each step its cluster resources.
scripts/palette_flow.sh dry-run chain --config "$CAMPAIGN/campaign.json"
scripts/palette_flow.sh run chain --config "$CAMPAIGN/campaign.json"
scripts/palette_flow.sh status chain --config "$CAMPAIGN/campaign.json"
```

Sealing decides everything scientific and freezes it: the frames (the
motion-weighted selector), the model, every run name and every path. A sealed
task or frame list is never rewritten; a changed decision needs a new campaign
folder or run tag. A recording that already has a training store is refused at
sealing: the chain builds a store from nothing and does not add a base to one.

When the frames were chosen some other way (for example rows where a model
failed), give them to the sealing command instead of letting the selector
choose:

```bash
scripts/py -m fisheye.utils.seal_training_store_tasks \
  --campaign-dir "$CAMPAIGN" \
  --analysis-zarr /path/to/<recording>/zarr/<recording>_analysis.zarr \
  --frame-list /path/to/first.frames.json \
  --frame-list /path/to/second.frames.json \
  --detector-model-spec "$CAMPAIGN/detector.model_spec.json" \
  --import-config configs/fisheye/import_batman_training_canary.yaml \
  --run-tag <tag>
```

- Each list is a `palette.sampled_training_frame_list` document (version 1 or
  2, see "Chosen frames instead of a fixed step" below) holding frame numbers
  of that camera's video.
- The store's frames are every frame named by any of the lists. A recording
  has one store, so several lists for one recording are given together.
- The sealed frame list is a version 2 document with
  `selection.method_id = "palette.supplied_frame_lists"`. Its `sources` name
  each list by path and SHA-256, in the order given, with the list's own
  `selection` block when it has one. The publisher copies the block into the
  base's publication record, so the store says which lists its frames came
  from.
- `--frame-list` takes exactly one `--analysis-zarr` and replaces the
  selector; selector options are refused beside it.
- A list is refused at sealing when a frame is outside the video, repeated or
  out of order. A list carries no recording identity, so nothing else can tell
  that it was made for this camera: check that yourself.

Every step that writes the store's own metadata holds the store's writer lock
(`archive_metadata_publication_lock`, the lock the labeling server's Apply
takes), and each run is imported whole by the atomic run publisher. A retried
`detect` job binds the artifact an earlier attempt published, after the same
seal, completion and frame checks; it never binds an unfinished one. The stored image must be a plain resize with no padding for
the detector step, so square cameras use a 640x640 import config.

A frame on which the detector found more than one box is expected. The
detector run keeps every box, in the detector's own order inside a frame; the
review run made by `review_seed` holds the top-scoring box of each frame, and
that is the box a person reviews and the crops are cut from. The crop gate
requires the reviewed table to be ordered by frame and then by `instance_key`.
It requires the raw detector table only to be in frame order, because that
table is the detector's output as published and is never rewritten.

Known limit: if a job is lost while the publisher is finishing a run folder in
the store (after the folder is renamed into place and before it is marked
complete), the folder stays, marked failed. It is never bound or reused and no
step removes it, and its name is taken. The chain's run names are sealed in the
task, so the runner's retries of that step are refused until the attempt cap
and the step is then reported failed. The chain has no step that recovers from
this today. Do not delete the failed folder by hand; it needs the maintainer.
`detect_from_realtime_ledger` below has the same failure and, because its run
names are given on the command line, a recovery.

### A recording with only a full-frame video

The `training_store` chain needs the recording's acquisition crop video: it
chooses frames from the crop metadata and cuts the crops from the crop video.
A recording that has only a full-frame video (for example one taken in from
another rig, with no crop video, no H5 and no rig config) is built by its
sibling, `full_frame_training_store`
(`workflows/chains/full_frame_training_store.json`). The maintainer's
decisions:

- 2026-12-24, on whether a store can be built without a crop video: "yes, we
  should make it possible to make crops just from the full frame video".
- 2026-12-25, for the first recording of this kind (400 frames sampled at
  random over the whole recording, boxes drawn from scratch with no detector
  run, crops of 896 x 896 pixels at native scale): "Lets do 400 frames randomly
  through the recording, I agree drawing from scratch to start, and that crop
  size should be fine".

`workflows/chains/training_store.json` and its sealing command are unchanged,
and a recording that has a crop stream is still sealed and built by them. The
full-frame sealing command refuses such a recording and says so.

| Step | What runs | Done when |
|---|---|---|
| `publish_base` | `publish_sampled_training_base` with the sealed frame list (the same command and options as the other chain) | the store is a valid published base holding exactly those frames |
| `box_start` | `start_refined_detect_from_scratch` | the box run exists, is valid, and is a from-scratch run started for the sealed reason |
| (a person) | draws every box in the labeling app, then `accept_detect_review --selector-ineligible-candidate` | |
| `publish_crops` | `publish_training_crop_materialization --sampled-images-full --roi-size <sealed size>` into the store | the crops bind to the accepted review, were cut from the store's full frames and are the sealed size |

What a store built this way lacks, compared with one from the other chain:

- **No crop video.** Its crops are windows of the store's own
  `raw_video/images_full`, at camera resolution.
- **No detector run.** It has no `detect_runs`. Every box was drawn by a
  person, and the box run and the store's composition record both say so.
- **Crops without a pixel format name, for now.** The crop run declares what a
  crop run cut from `images_full` has always declared (`source_pixels =
  sampled_embedded_full_frame_uint8`, `padding_mode =
  zero_outside_source_frame`) and no `pixel_contract_name` or compression
  record. Whether these pixels get a name is not decided. Until they do, mask
  seeding from a registered model does not take these crops: its sealing
  command (`seal_subject_mask_seed_tasks`) refuses a crop run that declares no
  pixel contract.
- **The base's pixel labels are the lab camera's.** `publish_sampled_training_base`
  writes the lab camera's pixel labels on `raw_video` whatever the video is
  (`source_pixel_contract = orange.camera.mono8.full_frame.v1`,
  `pixel_contract_name = orange_mono_pynvvc_luma_uint8_v1`, full-range mono).
  For a video from another camera those labels are not established. That is
  an open decision with the owner of the importer; do not build a store from
  such a video until it is settled.
- **A frame clock only if the recording has one where the publisher looks**
  (a manifest-declared one, `<video stem>_meta.csv` beside the video, or
  `recording_frame_index.parquet`). The publisher reads such a file with the
  lab recorder's meanings. A recording from another producer has its own
  loader (`load_external_acquisition_frame_clock_source`), which the intake
  uses to publish the clock on the analysis Zarr; the base publisher does not
  call it, so the base of such a recording says it has no clock. The sealing
  command does read the analysis Zarr's clock, as described below.

#### Sealing

```bash
scripts/py -m fisheye.utils.seal_full_frame_training_store_tasks \
  --campaign-dir "$CAMPAIGN" \
  --analysis-zarr /path/to/<recording>/zarr/<recording>_analysis.zarr \
  --import-config configs/fisheye/import_batman_training_canary.yaml \
  --run-tag <tag> \
  --random-frames 400 --seed <seed> \
  --crop-size 896 \
  --box-start-reason "<who decided to draw the boxes from scratch, and when>"
```

One recording per call. The command reads the analysis Zarr read-only and
seals only a recording like this; each refusal names what is missing:

- `source_video_metadata` is `palette.source_video_metadata.v2`, layout
  `single_video`, with a recording-relative locator.
- The recording has no acquisition crop stream
  (`analysis/acquisition_video_streams/streams/crop`).
- The acquisition frame domain
  (`analysis/acquisition_camera_frames/<camera>@acquisition_camera_frame`,
  verified by `load_persisted_acquisition_camera_authority`) is
  `external_video_sequential_frame_index_v1` from frame 0 with
  `source_video_metadata.total_frames` frames.
- Something stands behind that frame count:
  - if the analysis Zarr has `detect_runs`, the selected detection run's full
    decode, exactly as the other sealing command requires it. Such a recording
    is never sealed on the weaker proof below;
  - if it has none, the intake's declared proof,
    `analysis/acquisition_camera_frames/<camera>@acquisition_frame_count_proof`
    with its `_sha256` (`fisheye.shared.acquisition_frame_count_proof`): the
    container's frame count equals the row count of the recording's frame
    table (data rows; the header is not a row), whose frame ids are contiguous
    from 0. The container count is read by a named method from a closed set
    (today `ffprobe_stream_nb_frames`). The record is bound to the frame
    domain record, to the video's locator and fingerprint, to the video file's
    own SHA-256 (required: the fingerprint does not survive a move of the
    file, the checksum does) and to the frame table by SHA-256. The sealing
    command re-hashes the frame table; it does not hash the video. The intake
    that admits the recording is the one writer of this record
    (maintainer, 2026-12-25, on whether such a declared count is enough to
    seal without a full decode: "Yes"). That writer is not on main yet:
    `fisheye.intake.external_import` publishes the recording's frame clock and
    does not yet write this record, so a recording it took in is refused here
    ("declares no frame-count proof") until it does.

    The declared proof is held against the recording's published frame clock.
    The sealing command resolves the clock on the analysis Zarr
    (`resolve_acquisition_frame_clock`) and passes the reader its row count,
    its record's `source.kind` and, when the record has one, the SHA-256 of
    the frame table it was built from
    (`clock_semantic_evidence.frame_table.sha256`):
    - the proof's frame table must have the clock's row count;
    - for a clock built from an external producer's frame table (source kind
      `external_producer_frame_table_csv`) the proof's frame table must also
      be the file the clock was built from, by SHA-256. A clock built by the
      lab recorder's loaders records no such checksum, and only the row count
      is held;
    - a recording with a declared proof and no published clock, or a clock
      that does not resolve or is of another camera, is refused by name: the
      proof cannot be cross-checked.

The declared proof is not a decoded count. It says the container and the frame
table agree; it does not show that the decoder returns that many frames. The
sealed task records which proof it was sealed on (`frame_count_proof`,
`frame_count_proof_sha256`), which clock cross-check was applied
(`frame_count_proof_clock_cross_check`: `row_count_only` or
`row_count_and_frame_table_sha256`) and the video's SHA-256 as the proof
declares it (`source_video_sha256_declared`). For a recording sealed on its
detection run's full decode the last two say that neither applies
(`not_applied_detection_run_full_decode`,
`not_declared_detection_run_full_decode`).

The video's checksum is carried from the proof and not verified at sealing.
The sealing command never reads the video (maintainer, 2026-12-25: "some of
those videos will be very difficult to hash because they are so long"), so
`source_video_sha256_declared` is what the intake recorded, not what the file
at `video_path` hashes to. A video replaced under an unchanged locator and
fingerprint is not noticed at sealing. Whoever relies on the video's bytes
hashes it.

The base step then decodes the video in order
from frame 0 to the last chosen frame and fails if the video ends first. So
for the frames the store holds, the frame number is the decode order by
construction; the count beyond the last chosen frame stays a declaration.

The frames are chosen one of two ways, written as the same
`palette.sampled_training_frame_list` document:

- `--random-frames N --seed S`: N frames uniformly at random over the whole
  video, none twice (`fisheye.training.uniform_random_frame_selection`). The
  list's `selection` block (`method_id = "palette.uniform_random_frames"`)
  records N and S, and the module spells out the draw, so the same list can be
  made again from them. The base's publication record keeps the block.
- `--frame-list` (repeatable), exactly as in the other sealing command.

`--crop-size` is the side of the square crops in camera pixels, and
`--box-start-reason` is recorded on the box run. Both are sealed.

The campaign config names the chain `full_frame_training_store` and gives its
three steps their cluster resources; `scripts/palette_flow.sh` is run as for
the other chain. `publish_base` needs a GPU; `box_start` and `publish_crops`
do not.

#### The from-scratch box run

`start_refined_detect_from_scratch` writes a complete `refined_detect_runs`
entry with no boxes, through the curation writer every other entry uses. It
is what the box review app needs in order to open the store. The run carries
`source_from_scratch_start` (`palette.refined_detect_from_scratch_start`): no
boxes at the start, no detector run, and the sealed reason. It is an
unreviewed, selector-ineligible candidate.

The run is written in place, as the box runs of the recovered-store chain
are, and a start that fails removes what it wrote. If the job is killed while
it writes, a partial run folder can stay; the runner then refuses the step
("destination exists but does not validate") and it needs the maintainer, as
under "Known limit" above.

In the labeling app every frame starts undecided. The person draws one or
more boxes on a frame, or marks it negative; saving an empty frame decides
nothing. `accept_detect_review --selector-ineligible-candidate` refuses while
any frame is undecided. A frame with several boxes gives one crop per box.

Draw each box inside the frame. A box that overhangs the frame edge is stored
as drawn and accepted, and is then refused by the crop gate ("must remain
finite, positive, and contained"); the review has to be reopened to fix it.
This is the same for the other chain.

#### The crop gate for a from-scratch run

The gate (`validate_training_detection_review_base`) requires a detector run
for every other store, unchanged. For a from-scratch run it requires instead
that the run is named by the caller with no detector run, that it is a
selector-ineligible candidate accepted with `--selector-ineligible-candidate`,
and that the run holds nothing from a detector: no source detector run named,
no rows in its `source_detections` table, and every box drawn by a person
(source kind `manual`, no detector row behind it, key minted when drawn). A
run made from a detector run fails those checks, so the record cannot be used
to take such a run past the gate without its detector run. Everything else
(approved for training, the acceptance receipt, every frame decided, boxes
inside the frame, unique keys, rows in frame order) is the same.

The approval is bound to the boxes as on the detector route ("The box
binding: which boxes an approval is of" below). A from-scratch run is always
accepted through `accept_detect_review`, so it always carries
`detect_review_box_binding`, and the gate compares the run's rows, in stored
order, with it. A box moved after the approval is refused by the gate, by the
crop step and by the crop run's check, each naming the run, until the run is
accepted again. So is a run whose binding was removed: its status records that
the approval was made with one (`box_binding_schema_version`), and every
from-scratch run is accepted by the command that writes that field. Accepting
again on a store that already has crops leaves the root `zarr.json` byte for
byte as it was, as for a detector-run store.

One rule differs. The reviewed table of a detector-run store must be ordered
by frame and then by `instance_key`. A from-scratch table is read in the order
the review writer stores it, by frame and then by row id, because a drawn
box's key is minted from its content and two boxes on one frame are in key
order only by chance. The crops follow the stored row order.

A from-scratch run takes crops one way only: from the store's own full
frames, into the store. The crop-video provider and the separate-copy mode
(`--create-artifact`) refuse it.

The store's composition record (`training_dataset_composition`) is version 2
for a from-scratch store: `detect_run` and `detect_row_count` are null and
`box_start` names the run's from-scratch record and its digest. Stores with a
detector run keep the version 1 record unchanged.

#### The crops

Each crop is the `N x N` window whose top-left corner is the box centre,
rounded to the nearest pixel (halves to even), minus `N / 2`:

- The window is always `N x N`. Where it reaches outside the frame the crop is
  zero (`padding_mode = zero_outside_source_frame`), and
  `summary_statistics.padded_rows` counts such crops. Nothing is shifted to
  keep the window inside the frame.
- A box larger than `N` is not refused and not scaled: the crop is still the
  `N x N` window on the box centre, so it holds only the middle of the box.
  `bbox_roi_xyxy` (the box in crop coordinates) then reaches below 0 and above
  `N`. Nothing counts these rows.
- Every stored crop is read back and compared with its source window before
  the run is published.

The crop step copies the whole store to node scratch before it cuts. The base
stores `images_full` uncompressed, 41 MB for a 6400 x 6400 frame, so a
400-frame store is about 16 GB. The base step decodes the video in order from
frame 0 to the last chosen frame; for frames spread over a long video that is
nearly the whole file.

### Starting a store from the rig's realtime boxes

A store's detector run does not have to come from running a detector on the
stored frames. The rig's own detector already chose one box per frame while the
recording was made, and intake keeps those boxes in the recording's analysis
Zarr (the canonical crop ledger) with the detector that made them.
`detect_from_realtime_ledger` publishes them as the store's detector run:

```bash
scripts/py -m fisheye.utils.detect_from_realtime_ledger \
  /path/to/<recording>/zarr/<recording>_training.zarr \
  --scratch-root "$NODE_SCRATCH" \
  --artifact-run-id detect_artifact_live_<tag> \
  --detect-run-id detect_live_<tag> \
  --apply
```

- It takes the place of the `detect` step only. The base before it and the
  review run, box review, acceptance and crops after it are the same.
- It reads the recording's Zarr only (the one `*_analysis.zarr` beside the
  store, or `--analysis-zarr`). No CSV or JSON is read. It refuses a recording
  whose Zarr does not hold a complete current ledger, does not name the
  detector, or is for another recording or frame size.
- Each box keeps the detector's confidence. A frame with no ledger row, no
  detection, or a box that leaves the camera frame gets no box; the counts are
  in the run's record and the reviewer draws those. Nothing is clipped. The
  count named `box_leaves_camera_frame` also holds a box that ends exactly on
  the frame edge when its stored form (normalized centre and size) rounds to
  just past the edge. The writer refuses such a box, so it is left for the
  reviewer like one that really leaves the frame.
- The run records where its boxes came from: the ledger run and its digests,
  the realtime-products record digest and the detector it names.
- Needs no GPU and no detector model. Without `--apply` it reports what it
  would do.
- The boxes are the realtime detector's, so a store built this way shows what
  the rig saw. Use the registered offline detector (the `training_store`
  chain's `detect` step) when the boxes should come from a newer model.

If the job stops partway, the second attempt depends on where it stopped. The
command writes two folders into the store, each imported whole: the output
(`detection_artifact_runs/<artifact>`) and the detector run made from it
(`detect_runs/<run>`).

| What the store holds after the failure | Second attempt |
|---|---|
| Neither folder | The same command. |
| The output, complete; no detector run | The same command with `--reuse-artifact-if-present`. It binds the output only if its source record and its rows are exactly this request's. |
| The output, marked failed | A new `--artifact-run-id`. The same command is refused (the name is taken) and so is `--reuse-artifact-if-present` (the output is not complete). |
| The output, complete; the detector run, marked failed | A new `--detect-run-id` with `--reuse-artifact-if-present`. The same detector run name is refused with or without the option. |

A folder is marked failed when the job is lost while the publisher is finishing
it in the store: after it is renamed into place and before it is marked
complete. The publisher never deletes, renames or reuses such a folder, and
nothing reads it as a run. Do not delete it by hand. To see which case applies,
read `palette_run_completion_status` in the folder's `zarr.json`.

### A declared frame count for a single video no detector has decoded

A `single_video` recording numbers its frames from 0 up to
`source_video_metadata.total_frames`. For a recording with a detection run, the
run's full decode stands behind that count (the exact-count
`detection_acquisition_frame_mapping` described under "Building a recording's
training store on the cluster"). A recording with no detection run can carry a
declared count instead: one digest-stamped record beside the frame domain
record, read by `fisheye.shared.acquisition_frame_count_proof`:

    analysis/acquisition_camera_frames/<camera>
        @acquisition_frame_count_proof
        @acquisition_frame_count_proof_sha256

It declares that the video container's frame count equals the row count of the
recording's frame table, whose frame ids are contiguous from 0. It is not a
decoded count: it says two descriptions of the video agree, and does not show
that a decoder returns that many frames. A consumer that needs a decoded count
keeps requiring the detection run's proof.

The record (`palette.acquisition_frame_count_proof`, version 1):

| Field | Holds |
|---|---|
| `schema_id`, `schema_version` | The schema id and the integer 1. |
| `proof` | The method. One is known: `container_frame_count_equals_contiguous_frame_table_rows_v1`. |
| `decoded_count` | Exactly `false`. |
| `source_total_frames` | The frame count; equals `source_video_metadata.total_frames`. |
| `acquisition_camera_frame` | Exactly `record_ref` and `record_sha256` of the frame domain record on the same node. |
| `source_video_locator`, `source_video_fingerprint` | The video's `locator` and `file_fingerprint` as `source_video_metadata` holds them. Both are non-empty objects. |
| `source_video_sha256` | The video file's own SHA-256, as the intake computed it. Carried, not checked by the reader (below). |
| `container_frame_count` | Exactly `value` and the `method` that read it, from a closed set; today `ffprobe_stream_nb_frames`. |
| `frame_table` | Exactly `locator`, the file's `sha256`, `row_count` (data rows; the header is not a row), `first_frame_id` (the integer 0) and `frame_ids_contiguous` (exactly `true`). |
| `method_details` | Optional. Whatever else the intake records about how it counted. It carries no claim and nothing reads it; none of its own keys may be a field name of this record. |

One fact has one form. The three counts (`source_total_frames`,
`container_frame_count.value`, `frame_table.row_count`) are plain integers of at
least 1, never floats or booleans, and are equal. The frame table's `locator`
holds exactly `kind` (`recording_relative`) and `relative_path`, and the path
is spelled one way: segments joined by `/`, none empty, `.` or `..`, no
backslash. It may not be the video's own path. Checksums are 64 lowercase hex
characters.

The intake builds the record with `acquisition_frame_count_proof_record`. It
takes the three counts as separate arguments (`source_total_frames`,
`container_frame_count`, `frame_table_row_count`) and refuses unless they are
equal; it converts nothing, so a count given as text or as a float is refused,
not rounded. The built record is held to the same content rules as a record the
reader reads, by the same function.

`require_declared_frame_count_proof` refuses unless all of this holds, and
names the first thing that does not:

- the record matches its digest and is in the form above;
- it names the frame domain record, video locator, fingerprint and
  `total_frames` the caller read from the recording. The caller's
  `total_frames` must itself be a plain integer of at least 1, and its
  `source_video_metadata` must hold a non-empty `locator` and
  `file_fingerprint`: a record cannot be held against metadata that has
  neither;
- the frame table is a file inside the recording and has the declared SHA-256
  (the file is hashed again on every read);
- the table's row count equals the row count of the recording's published
  frame clock. The caller resolves the clock
  (`resolve_acquisition_frame_clock(root, required=True)`) and passes its
  `row_count` as `clock_row_count` and its record's `source.kind` as
  `clock_source_kind`; both are required, and the reader does not open the
  clock itself. The kind must be one the clock module writes
  (`orange_camera_metadata_csv`, `recording_frame_index_parquet`,
  `external_producer_frame_table_csv`); any other string, a near-miss spelling
  included, is refused, so an unknown kind cannot quietly get the weaker
  check. The clock's publisher parsed its source table and refused unless the
  rows are the complete frame domain in order, so the row count is one a
  validator counted;
- the frame table does not resolve to the video file (a link from the table's
  path to the video is refused);
- when the caller passes `clock_frame_table_sha256`, the SHA-256 of the file
  the clock was built from, it equals the table's `sha256`. For a clock whose
  source kind is `external_producer_frame_table_csv` (since #696) the reader
  refuses when it is not passed.

The reader returns `proof`, `record_sha256`, `source_total_frames`,
`source_video_sha256` and `clock_cross_check`, which says which check against
the clock was applied: `row_count_only` or `row_count_and_frame_table_sha256`.

How much the clock adds depends on what built it:

- A clock built by the sealed-route loaders names its source file by locator,
  size and mtime and carries no SHA-256, and its source's first frame id may be
  0, 1 or another value. For such a clock only the row count is held against
  it: that shows the clock and the declared table have the same number of
  rows, not that they are the same file, and `first_frame_id` 0 stays the
  intake's declaration.
- A clock built by `load_external_acquisition_frame_clock_source` (#696) from
  an external producer's frame table records the table's SHA-256 in its
  `clock_semantic_evidence.frame_table.sha256`, and that loader and the
  publisher refuse unless the table's `frame_id` column is exactly 0..n-1.
  With the checksum held, the clock was built from the declared file, and
  `first_frame_id` 0 and `frame_ids_contiguous` are what a validator checked.

What the record does not show, and what the reader does not do:

- The reader never reads the video. `source_video_sha256` must be recorded and
  well formed, and is returned; it is not compared with the file. A video
  replaced or deleted under an unchanged locator and fingerprint is not
  noticed, and a recorded checksum that is not the file's is accepted. Hashing
  the video is one full sequential read of a file that can be hundreds of GB.
  It is the job of whoever is about to rely on the video's bytes; a consumer
  that has not hashed the video (a sealing command included, unless it says it
  does) has not verified it.
- The reader does not read the container count again, and decodes nothing.
- The reader does not parse the frame table. Against a sealed-route clock the
  record is held to the row count only: a table that really holds 13 rows with
  ids 7..19 but is declared as 40 rows from 0 is accepted when the clock has 40
  rows and no checksum is passed.
- On the existing import path `source_video_metadata.total_frames` is itself
  ffprobe's `nb_frames`, so "the container count equals `total_frames`" can
  compare one reading with itself. The independent evidence is the frame table
  and the clock.
- `nb_frames` is what the container's header says. It can be wrong for a
  truncated MP4 whose header precedes the data, it ignores edit lists, and
  Matroska and fragmented MP4 do not have it.

The intake that admits the recording is the one writer of this record; nothing
else builds it. The maintainer's decision (2026-12-25), on whether such a
declared count is enough to seal a store without a full decode: "Yes". No
command reads the record yet.

### 1) Sampled import for training frames (full + downsampled)
Use the batch wrapper for new sampled training Zarrs. PyNvVC luma is the only
supported import backend; it decodes with PyNvVideoCodec, stores raw
NV12 Y/luma frames as `uint8`, writes `raw_video/original_frame_indices`, and
stamps the `orange_mono_pynvvc_luma_uint8_v1` pixel contract.

```bash
scripts/py -m fisheye.utils.import_recordings_training /path/to/recordings \
  --target-sampled-frames 200 \
  --dry-run
```

Notes:
- `--target-sampled-frames` resolves a per-recording `frame_step` from source
  frame-count metadata.
- The import stores `raw_video/original_frame_indices`, mapping sampled frames back to original video indices.
- Keep the sampled Zarr in the recording’s `zarr/` folder or a dedicated training workspace.
- PyNvVC sampled imports are GPU-only and fail before creating the final Zarr if
  CUDA/PyNvVideoCodec is unavailable.
- Historical Decord-authored archives remain readable but cannot be produced by
  current Palette import commands. Regenerate pixels through PyNvVC when a new
  canonical training artifact is required.

#### Chosen frames instead of a fixed step

When the frames were chosen some other way (picked for review, or ranked by a
labeling-priority signal), the publisher takes them as a list. Everything else
is the same as a fixed-step base: the decoder, the arrays, the recorded image
transform, the frame clock, and the validation.

```bash
scripts/py -m fisheye.utils.publish_sampled_training_base \
  --destination /path/to/<recording>_training.zarr \
  --scratch-root /scratch/$USER/job \
  --video-path /path/to/camera.mp4 \
  --source-frame-count 140000 \
  --frame-list /path/to/frames.json \
  --recording-dir /path/to/recording
```

`--frame-list` and `--frame-step` are alternatives; give exactly one. The list
is a JSON document:

```json
{
  "schema_id": "palette.sampled_training_frame_list",
  "schema_version": 1,
  "source_frame_indices": [0, 25, 75, 1000]
}
```

- The indices are frames of that video, counted from 0, strictly increasing
  with no repeats, and no later than `source_frame_count - skip_tail_frames - 1`.
  A bad list is refused before any decode starts.
- The base stores the list as `raw_video/original_frame_indices`, as a
  fixed-step base stores its sampled frames. It declares
  `raw_video.attrs["frame_selection"] = "explicit_frame_list"` and has no
  `frame_step`. A fixed-step base is written exactly as before and has no
  `frame_selection` attribute.
- The publication record names the list file and its SHA-256 under
  `input_artifacts` (role `frame_list`), and records
  `frame_selection` and `selected_frame_count` in place of `frame_step`.

A list written by a tool is version 2. It adds a `selection` block that says
how the frames were chosen:

```json
{
  "schema_id": "palette.sampled_training_frame_list",
  "schema_version": 2,
  "source_frame_indices": [1302, 2232, 2594],
  "selection": {
    "method_id": "palette.motion_weighted_crop_detection_frames",
    "method_version": 1
  }
}
```

- `selection` must name a `method_id` and a `method_version`. The rest of the
  block belongs to the method.
- The publisher copies the block into the publication record as
  `run_provenance.params["frame_list_selection"]`, so the base itself says how
  its frames were chosen. A version 1 list has no such entry, and its record is
  written exactly as before.

#### Reaching the frames: sequential or exact seek

The publisher reaches the chosen frames in one of two ways, set with
`--decode-mode`. Both use the same PyNvVideoCodec decoder and store the same
NV12 Y plane; row `i` of the base is the `i`-th chosen acquisition frame in
both.

| `--decode-mode` | What it decodes | Use it for |
|---|---|---|
| `sequential` (default) | Every frame from 0 through the last chosen frame. | A dense sample, or any video `exact_seek` refuses. |
| `exact_seek` | For each chosen frame, its preceding keyframe through that frame (at most one keyframe interval, 25 frames in the lab full-frame videos measured, plus the decoder's few frames of latency). | A sparse sample of a long video, where decoding everything in between takes hours. |

```bash
scripts/py -m fisheye.utils.publish_sampled_training_base \
  --destination /path/to/<recording>_training.zarr \
  --scratch-root /scratch/$USER/job \
  --video-path /path/to/camera.mp4 \
  --source-frame-count 1588695 \
  --frame-list /path/to/frames.json \
  --recording-dir /path/to/recording \
  --decode-mode exact_seek
```

- There is no automatic choice and no fallback. `exact_seek` either reads
  every chosen frame with a proof that it is that frame, or refuses, names the
  video and the reason, and says to use `sequential`.
- It refuses, before a decoder opens, a video whose MP4 index has composition
  offsets (B-frames, so presentation order differs from decode order), an
  edit list that shifts the track, frame durations that are not constant from
  time zero (variable frame rate or a gap), fewer frames than the selection
  reaches, no keyframe at or before a chosen frame, a chosen frame at or after
  the end of an edit list that trims the track's tail, or a chosen frame more
  than 252 frames after its keyframe. The index is read by
  `fisheye.diagnostics.video.container.video_track_sync_samples`.
- The 252 is the 256 packets one seek may submit less 4 set aside for the
  decoder returning each picture late. The 4 is what PyNvVideoCodec 2.1.0
  documents for its default decoder mode ("a latency of 4 frames"); 2 was
  measured on an NVIDIA L4. It is the library's statement, not a proof: a
  decoder that holds pictures longer is refused during decode, when the seek
  passes 256 packets.
- It refuses, during decode, a seek whose keyframe packet, target packet or
  packet count is not what the index names for that frame number, a seek that
  does not land on a keyframe or whose packets skip the frame's time, packet
  times that go backwards, and a seek that passes 256 packets. Nothing is
  published.
- Every picture the decoder returns must itself report (`getPTS()`) the
  presentation time of the packet it is matched to, and the picture stored
  for a frame must report that frame's time. A decoder that withholds a
  picture shifts which picture comes back for which packet; without this a
  row could hold its neighbour's pixels with no error. A picture with another
  time, or a decoder that gives no integer time, is refused. The record names
  the check as `exact_seek_decode.returned_frame_pts_check`.
- `sequential` numbers frames by the order the decoder returns them and does
  not read their times. That is its long-standing contract and is unchanged.
- A video whose index has no keyframe table is planned as every frame a
  keyframe, which is the MP4 rule. Whether such a stream really is all
  intra-coded is not checked: the picture-time check catches a decoder that
  returns nothing for a frame it cannot decode alone, but not one that returns
  a damaged picture under the right time. The two lab full-frame videos
  measured carry a keyframe table.
- The decoder is `fisheye.shared.pynvvc_exact_seek`, the one the acquisition
  crop materialization and the arena geometry audit already use. Each frame
  gets a new decoder. Those other callers do not ask for the picture-time
  check and behave as before.
- A `sequential` base is written exactly as before the option existed: no new
  attribute anywhere. An `exact_seek` base adds, on `raw_video`,
  `decode_mode_requested`, `decode_mode_effective` and `exact_seek_decode`
  (the decoder function and version, the proof, the frame-number check, the
  returned-picture check, the packet limit and the packets reserved for
  latency, the number of seeks, the total and the per-frame maximum of packets
  decoded, the largest distance from a keyframe, the decoder latency seen, how
  many frames needed the end-of-stream flush, and the container's timescale,
  frame duration, frame count, keyframe count and largest keyframe interval),
  and `decode_mode` in the publication record's `run_provenance.params`.
  `decode_backend`, `import_method` and the pixel-contract attributes are the
  same in both modes.
- The `training_store` chain's `publish_base` step does not pass
  `--decode-mode`, so chain-built bases are `sequential`.
- Two GPU-marked tests in
  `tests/unit/fisheye/test_sampled_training_exact_seek_decode.py` cover real
  NVDEC: `test_real_exact_seek_pixels_equal_real_sequential_pixels` (the two
  modes store byte-equal pixels) and
  `test_real_decoder_surfaces_report_the_time_of_their_own_frame` (every
  returned picture reports its own frame's time). They use one synthetic
  video: 256 x 192, 43 frames, a keyframe every 8 frames, no B-frames. They
  prove nothing about other sizes, codec settings or GPUs; run them on the
  GPU node type you will use before the first production base.

#### Frames that favour a moving fish

A fixed step mostly lands on a resting larva. For a recording with an
acquisition crop video, this tool writes a version 2 list that takes a stated
number of frames where the fish is moving and a stated number where it is
still, both spread through the recording:

```bash
scripts/py -m fisheye.utils.select_motion_weighted_training_frames \
  --crop-meta /path/to/recording/cams/acquisition/Cam<serial>_crop_meta.csv \
  --source-frame-count 182099 \
  --output /path/to/frames.json
```

It reads the realtime detection the crop recorder logged for every frame.
Nothing is decoded.

- **Motion score.** For frame `f`, the distance in full-frame pixels between
  the detection centres at `f - 5` and `f + 5`. Above 12 px the frame is
  `moving`; otherwise `still`. The defaults ask for 140 moving and 60 still.
- **Jumps are never chosen.** The realtime detection sometimes leaves the fish
  for something else in the dish: its centre moves hundreds of pixels in one
  frame and later moves back. The recording is cut into segments at every
  single-frame step above 100 px, every frame that is blank or has no
  detection, and every gap in the frame numbering. A frame can be chosen only
  from a segment of at least 2000 frames whose median detection confidence is
  at least 0.6, and only if it is at least 16 frames from both ends of that
  segment. So the 16 frames on each side of a chosen frame hold no jump, and
  the short visits to another object are left out whole.
- **Spread and spacing.** Each class is taken one frame per equal stretch of
  the recording first, and stretches with none are made up from the rest.
  Chosen frames are at least 33 frames apart. Which eligible frame is taken is
  fixed by `--seed`.
- **What the list records.** The parameters, the crop metadata path and its
  SHA-256, the counts (jumps found, segments used, candidates and frames
  chosen per class), and for every chosen frame its class and score. If the
  fish moves too little to give the moving frames asked for, the list holds
  fewer and the counts say so.
- **Limit.** Only segment length and confidence separate the fish from
  another object. A detection that stayed on something else for more than
  2000 frames with confident detections would be taken as the fish. Look at
  the crops of a new rig or detector before trusting the defaults.

Every parameter has a flag of the same name (`--moving-count`,
`--max-step-px`, ...). The tool does not replace an existing list.

### Batch import from `recordings/` layout (camera videos)
If recordings are organized as:

```
recordings/<session_uuid_protocol>/
  raw/<session>.h5
  cams/Cam<id>*.mp4
  zarr/
```

you can batch import sampled training Zarrs using:

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --target-sampled-frames 200 \
  --dry-run
```

Apply the imports:

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --target-sampled-frames 200 \
  --scratch-root /nvme1/palette_staging/sampled-training/import-001 \
  --register \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --apply
```

`--target-sampled-frames` resolves a per-recording frame step from the source
frame count, using `recording_manifest.json` when available and external
recorder summary sidecars as a legacy fallback. For example, a 140k-frame
recording with `--target-sampled-frames 200 --skip-tail-frames 200` resolves to
roughly `--frame-step 699`.
Use `--recursive` only when recordings are nested deeper than
`<recordings_root>/<recording>/raw/*.h5`; broad recursive scans over PRFS can be
slow.
Use `--limit 1` with `--apply` for the first smoke before running a whole batch.

Optional: rich-formatted dry-run output:

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --target-sampled-frames 200 \
  --dry-run \
  --rich
```

Defaults:
- Input video: `cams/*.mp4` (camera video).
- Output Zarr: `zarr/<recording>_training.zarr`.

Optional registry registration:

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --target-sampled-frames 200 \
  --scratch-root /nvme1/palette_staging/sampled-training/import-002 \
  --register \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --apply
```

Optional: mirror stimulus H5 into the Zarr (when available):

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --target-sampled-frames 200 \
  --scratch-root /nvme1/palette_staging/sampled-training/import-003 \
  --import-stimulus \
  --stimulus-quiet \
  --register \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --apply
```

By default, stimulus import is skipped if `analysis/stimulus_runs` already exists. Use `--stimulus-always` to force another run, or `--stimulus-run-name` + `--stimulus-overwrite` to control replacement.

Current GoodCopBadCop smoke:

```bash
scripts/py -m fisheye.utils.import_recordings_training /groups/johnson/johnsonlab/jeremy/recordings \
  --path-contains GoodCopBadCop \
  --target-sampled-frames 200 \
  --scratch-root /nvme1/palette_staging/sampled-training/goodcopbadcop-smoke \
  --limit 1 \
  --import-stimulus \
  --stimulus-quiet \
  --register \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --apply
```

If the smoke output and registry row look correct, remove `--limit 1` to build
the full current GoodCopBadCop set. The June 2026 GoodCopBadCop recordings
resolve to roughly `frame_step=697..700`; the older May 29 batch resolves from
external-recorder summaries to `frame_step=717`.

Cluster PyNvVC import:

```bash
scripts/submit_import_recordings_training_bsub.sh \
  --root /groups/johnson/johnsonlab/jeremy/recordings \
  --path-contains GoodCopBadCop \
  --target-sampled-frames 200 \
  --limit 1
```

The submitter is dry-run by default. Inspect the generated run directory, then
add `--submit` on an LSF login node. It submits one GPU array task per recording,
uses `--decode-backend pynvvc-luma`, imports stimulus, and registers outputs in
the PRFS registry by default.

When Orange camera metadata is available, sampled PyNvVC imports also publish
the complete recording clock under `analysis/acquisition_frame_clock_runs`.
`raw_video/original_frame_indices` binds sampled image rows to that authority.
The active writer intentionally omits the former all-NaN
`raw_video/timestamps` placeholder; no nominal `frame / fps` values are
presented as measured acquisition time.

The selected clock record makes the temporal basis machine-readable. Host
timestamps are POSIX/`CLOCK_REALTIME` nanoseconds from the UTC 1970 epoch, not
program-relative time. Camera timestamps are labeled IEEE-1588/TAI only when
the individual recording's synchronization, PTP-offset, latch-agreement, and
camera-versus-host evidence supports that inference; otherwise their epoch and
timescale remain explicitly unspecified.

### Acquisition crop-video pose training
External-IPC recordings can include acquisition-time crop videos under
`derived/external_crop_recorder/`. For pose training that should match Orange's
runtime crop stream, append sampled crop-video frames into the same
`<recording>_training.zarr` that stores sampled full-frame detector-training
frames:

```bash
scripts/py -m fisheye.utils.import_recordings_training /groups/johnson/johnsonlab/jeremy/recordings \
  --path-contains RedScare \
  --target-sampled-frames 200 \
  --scratch-root /nvme1/palette_staging/sampled-training/redscare \
  --include-acquisition-crop-video \
  --acquisition-crop-run-prefix crop_red_scare_acquisition_crop_video_training \
  --import-stimulus \
  --register \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --apply
```

This creates:

- `raw_video/images_full` and `raw_video/images_ds` from the full camera video
  for detector training.
- `crop_runs/<crop_red_scare...>/roi_images` from the acquisition crop video for
  pose-labeling/training.
- crop lineage arrays including `source_crop_xywh`,
  `roi_coordinates_full`,
  `source_crop_video_frame_indices`, `source_crop_local_frame_ids`,
  `source_training_row_indices`, and `source_recording_frame_ids`.
- only crop-video rows with `has_detection=true` and `blank_frame=false`; use
  `source_training_row_indices` because crop rows can be fewer than full-frame
  sampled rows.
- crop QC boxes from realtime crop-meta detection geometry. Target contract:
  `bbox_roi_xyxy` is crop-local pixels and `bbox_norm_coords` remains canonical
  full-frame-normalized geometry. Early RedScare crop-video runs used
  crop-frame-normalized `bbox_norm_coords`; see
  `docs/diagnostics/crop_video_bbox_coordinate_contract_2026-06-28.md` for the
  repair plan.

The crop-video pixel contract is currently `orange_mono_pynvvc_luma_uint8_v1`
with `frame_format_confirmation_status=pending_orange_confirmation`; Orange
still needs to confirm the exact frame representation handed to the crop-video
encoder and future pose model.

If the acquisition crop size differs from the trained model input size, keep the
training Zarr pixels native and use an explicit model-input transform during
bootstrap inference. For current RedScare rows, native `384x384` crops can feed
existing `512x512` pose/mask models with:

```text
--imgsz 512 --model-input-transform auto               # keypoints
--model-input-size 512 --model-input-transform auto    # subject masks
```

The transform pads to model input size and writes predictions back in native
crop coordinates. Smaller-input models are allowed only when their training and
registry metadata record the matching input-size/transform policy.

Cluster submitter:

```bash
scripts/submit_import_recordings_training_bsub.sh \
  --path-contains RedScare \
  --target-sampled-frames 200 \
  --include-acquisition-crop-video \
  --acquisition-crop-run-prefix crop_red_scare_acquisition_crop_video_training \
  --max-active 4 \
  --submit
```

Contract reference: `docs/acquisition_crop_pose_training_workflow.md`.

### Bootstrap review surfaces for a sampled training zarr

After a sampled acquisition-crop training zarr exists, create the reviewable
prediction surfaces with the managed bootstrap wrapper. Do not hand-code shell
handoffs that parse `latest`; the wrapper passes deterministic run names between
stages:

```bash
scripts/submit_training_review_bootstrap_bsub.sh \
  --zarr "$TRAINING_ZARR" \
  --crop-run "$CROP_RUN" \
  --pose-model "$POSE_MODEL" \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --run-id red_scare_training_review_YYYYMMDD_NN \
  --keypoint-imgsz 512 \
  --subject-model-input-size 512 \
  --model-input-transform auto \
  --submit
```

This creates, in the same training zarr:

- `keypoints_runs/keypoints_training_review_<run_id>`
- `refined_keypoints_runs/refined_keypoints_training_review_<run_id>`
- `subject_mask_runs/subject_masks_training_review_<run_id>`
- `refined_subject_masks_runs/refined_subject_masks_training_review_<run_id>`

Training zarr review surfaces intentionally use dense `uint8` mask arrays. The
compact `mask_bitpacked` and `mask_rle` storage modes are analysis-zarr
production options; web/manual training review should consume dense
`masks_roi` surfaces.

### Boxes that exist only as a table

A box normally reaches a training base from a registered detector run, from
`seed_refined_detect_from_blob_artifact` (blob-detector boxes already in the
archive), or from a person drawing it in the labeling web app. Boxes that
exist only outside the archive come in through one declared tool:

```bash
scripts/py -m fisheye.utils.import_refined_detect_boxes \
  "$TRAINING_ZARR" boxes.json --run-name refined_box_import_YYYYMMDD
```

It is a dry run unless `--apply` is given. The table is a JSON document:

```json
{
  "schema_id": "palette.refined_detect_box_table",
  "schema_version": 1,
  "recording_id": "<the base's recording id>",
  "source_frame_shape_hw": [1792, 4512],
  "bbox_format": "cxcywh_normalized_to_source_frame",
  "origin": {
    "method": "background_subtraction_head_proposal",
    "description": "what made the boxes, in a sentence",
    "produced_at_utc": "2026-12-06T23:10:00+00:00",
    "produced_by": "the script or person",
    "inputs": [{"path": "/path/to/positions.csv", "sha256": "..."}]
  },
  "prior_review": {
    "reviewer": "...", "reviewed_at_utc": "...", "evidence": "where it is recorded"
  },
  "boxes": [
    {"source_frame_index": 25, "bbox_norm": [0.41, 0.52, 0.03125, 0.0787], "class_id": 0}
  ]
}
```

- Boxes are `[cx, cy, w, h]` normalised to the camera's **full frame**, never
  to a downsampled or padded training image. They are written unchanged.
- `source_frame_index` is the frame of the source video; every one must be a
  frame the base holds (`raw_video/original_frame_indices`).
- `origin` is required. `prior_review` is optional.
- The archive must be a published sampled training base that has not been
  accepted yet, for the same recording and camera frame size.

The result is a new `refined_detect_runs/<run>` written by the curation
writer, one row per box with a minted `instance_key`, reason
`box_table_import_unreviewed`, and a `source_box_table` record (the table's
path, SHA-256 and origin). **The boxes are unreviewed candidates.** The run is
selector-ineligible and carries no review status, no frame-review contract and
no frame decisions. A `prior_review` note is copied into the record for the
reviewer to cite; it is not a review. Training export still needs the run
reviewed in the labeling web app and accepted with
`accept_detect_review --selector-ineligible-candidate`.

### Boxes centred on a reviewed keypoint

The rig centres its crop on the detector's box, and a detector learns where to
put the box from its training boxes. To train a detector that centres the fish
on one anatomical point, seed boxes centred on that point from labels the
store already holds:

```bash
scripts/py -m fisheye.utils.seed_refined_detect_from_keypoint_anchor \
  "$TRAINING_ZARR" --keypoints-run <approved refined keypoint run> \
  --anchor swim_bladder --run-name refined_swim_bladder_boxes_YYYYMMDD
```

It is a dry run unless `--apply` is given. Everything comes from the store:

- **The anchor** is the named point of an approved refined keypoint run
  (`keypoint_review_status` approved for training). Only labels a person
  approved are used; a model's predictions are not.
- **Where the point is in the camera frame** comes from the crop run those
  keypoints were labelled on (`roi_coordinates_full` plus the point's position
  in the crop). The crop must be stored at camera scale.
- **Which boxes exist** comes from the accepted box review that crop run was
  cut from. Each accepted box gets one new box, in the same row order.
- **The size** of every new box is the median width and height of the accepted
  boxes. A box that would cross the frame edge is cut at the edge, and the
  report counts those.

The command refuses unless every accepted box has a reviewed keypoint row with
the anchor placed, so no frame loses its box: a frame without a box would be
read as a frame without a fish.

The result is a new `refined_detect_runs/<run>` written by the curation
writer. Its rows are curated rows with no detector row behind them (source
kind `manual`, none flagged as edited), with reason
`keypoint_anchor_box_unreviewed` and a
`source_keypoint_anchor` record (the keypoint run and its review status, the
crop run, the accepted box review, the size and edge rules). As for an
imported box table, **the boxes are unreviewed candidates**: the run is
selector-ineligible, has no review status, and changes nothing about the
accepted review or the crops cut from it. Training export still needs the new
run reviewed in the labeling web app and accepted with
`accept_detect_review --selector-ineligible-candidate`.

Acceptance without a review session is possible on a stated basis, when the
person responsible decides the rule and the reviewed keypoints are enough:

```bash
scripts/py -m fisheye.utils.accept_detect_review "$TRAINING_ZARR" \
  --refined-run refined_swim_bladder_boxes_YYYYMMDD \
  --state approved --method algorithmic --intended-use training \
  --reviewer <who decided> --notes "<who decided, when, and why>" \
  --selector-ineligible-candidate --review-basis derived_from_reviewed_keypoints
```

The review status then records `review_basis` and the evidence copied from the
run's own record (the keypoint source and its review). It does not say a
person looked at the frames. The command refuses a run whose record does not
carry that evidence, and a run that leaves any frame without a box.

The basis covers only the boxes the tool wrote. At acceptance the run's boxes
are read and compared with them: with the digest the anchor tool recorded when
it wrote the run (`written_boxes`), or, for `recovered_historical_review`, with
the store's recovered boxes. A run with a changed, added, removed or reordered
row is refused, and so is an anchor run made before that digest was recorded
(seed it again). A run a person edited is accepted the usual way, after a
review session in the box app.

A limit of the `derived_from_reviewed_keypoints` check, at acceptance and at
every later re-check: it reads the box run's own record and the box run's
boxes and does not read the keypoint run again, so keypoints edited, or a
keypoint review withdrawn, after the box run was accepted are not seen by it.

#### The anchor from a reviewed mask instead of a keypoint

The maintainer's rule (2026-12-23): "I don't want the user/pipeline to *only*
be capable of deriving things from keypoints or *only* from segmentation
masks". So the anchor has two sources, and the caller names one with
`--anchor-source`; nothing falls back from one to the other:

```bash
# The anchor is a reviewed keypoint (the default; everything above).
scripts/py -m fisheye.utils.seed_refined_detect_from_keypoint_anchor \
  "$TRAINING_ZARR" --anchor-source keypoints \
  --keypoints-run <approved refined keypoint run> \
  --anchor swim_bladder --run-name refined_swim_bladder_boxes_YYYYMMDD

# The anchor is the centre of a reviewed swim-bladder mask; no keypoint run is read.
scripts/py -m fisheye.utils.seed_refined_detect_from_keypoint_anchor \
  "$TRAINING_ZARR" --anchor-source masks \
  --mask-run <approved refined subject-mask run> \
  --anchor swim_bladder --run-name refined_swim_bladder_boxes_YYYYMMDD
```

A store whose subject masks were reviewed needs no keypoint step for this: the
swim bladder has its own mask channel. What the mask source needs:

- **The mask run** is one `refined_subject_masks_runs/<run>`, named exactly
  (`latest` is not a run). It must be complete and hold dense `masks_roi`.
- **The review.** The run's `swim_bladder` component must be approved by a
  person for training (`component_review_statuses`: state `approved`, method
  `manual`, intended use training), which is what the mask editor records.
  The other components need not be approved.
- **Which rows are reviewed.** Approving a component approves every row, also
  rows a mask seed left empty and nobody drew. A row counts only where the
  mask training export would train on it
  (`fisheye.shared.subject_mask_seed_validity`: in a run made from a seed,
  `seed_valid` or `edit_applied`, or the part marked absent by a person,
  `marked_absent`). So a seed mask the model drew, that nobody edited, under
  a component a person approved, is a reviewed row. The maintainer was asked
  whether such a row counts as reviewed for the rig detector's boxes and
  answered (2026-12-24): "yes". A row whose swim bladder a person marked
  absent is a reviewed row with an empty mask; like any reviewed row whose
  swim-bladder mask is empty, it has no centre and gives no box.
- **The rule's name in the record.** The record's `mask_row_validity_rule`
  is the name `subject_mask_seed_validity` reports for the run, the one the
  mask training export records: `supervised_where_seed_valid_or_edit_applied`
  for a seeded run that holds no absent mark, and
  `supervised_where_seed_valid_or_edit_applied_or_marked_absent` for a run
  that holds a mark on any part (`+target_valid_channels` is added when the
  run restricts rows itself). The name says what was true of the mask run
  when the boxes were placed. It is the run's name, not the swim bladder's:
  marking an eye absent on one row, or clearing such a mark, changes it
  although no swim-bladder row or pixel changed. So it is kept for the
  record and is **not compared** when the basis is checked again; an
  acceptance records both the name in the record
  (`mask_row_validity_rule_when_seeded`) and the name at acceptance. A record
  written before 2026-12-25 always named the rule without the mark.
- **The point** is the centre of that row's swim-bladder pixels by the rule
  `native_mask_tail_review --head-source masks` uses for the same point
  (`mask_pixel_centroid_plus_half_pixel_continuous_edge_v1`: the mean of the
  foreground pixel indices plus 0.5 px), so both give the same swim bladder.
- **The point must be on the swim bladder.** A reviewed row gives no anchor
  when its mask is empty (`mask_empty`); when the mask has more than one
  8-connected piece (`mask_not_one_component`, counted with
  `fisheye.shared.mask_geometry.connected_component_labels`): the mean of two
  pieces can lie on water; when the mask touches the first or last row or
  column of the crop (`mask_touches_crop_border`, the test the tail
  derivation applies to the body): the swim bladder may be cut off, and the
  centre of the part that is left is not its centre; or when the pixel that
  holds the centre is not a pixel of the mask (`mask_centre_not_on_mask`, a
  ring or a crescent).
- **Where it is in the camera frame** comes from the crop run the masks were
  drawn on (`roi_coordinates_full` plus the point's position in the crop), at
  camera scale, exactly as for a keypoint.
- Which boxes exist, their size and the edge rule are as above. Only
  `--anchor swim_bladder` is offered from masks, and only on a sampled base
  (a recovered store has no crop run with a stored corner).

**Frames without an anchor.** A box whose row is not a reviewed row, or whose
reviewed swim-bladder mask gives no centre on the swim bladder, has no
anchor, and no box is invented for it. The command then lists those frames
with the reason (`mask_row_not_reviewed`, `mask_empty`,
`mask_not_one_component`, `mask_touches_crop_border`,
`mask_centre_not_on_mask`, `no_mask_row`) and writes nothing. The usual
remedy is in the mask editor: draw or correct the swim bladder on those rows,
apply, and run again. Where that is not possible (the swim bladder cannot be
seen, or is cut off by the crop), `--leave-frames-without-anchor` writes the
boxes that do have an anchor and leaves those frames without a box
(maintainer, 2026-12-24: "I agree, partial mode is good"). Such a run is never accepted on
the masks' review. A person resolves each of those frames in the box app
(draws a box, or marks the frame as having no fish), and the run is then
accepted the usual way, after that review session. This needed no new
acceptance rule: acceptance already refuses a run with a frame that has
neither a box nor a recorded decision.

The run is written like a keypoint-anchored one (unreviewed candidate,
selector-ineligible, rows of kind `manual` with reason
`mask_anchor_box_unreviewed`), but with a record of its own,
`source_mask_anchor` (schema `palette.refined_detect_mask_anchor_boxes`), not
`source_keypoint_anchor`: a mask centre is not a keypoint, and a separate
record means nothing that reads the keypoint record can take a mask-derived
run for a keypoint-derived one. It names the source kind
`reviewed_subject_mask_centroid`, the mask run, the component and the review
status seen, the rule that decided which rows were reviewed, the centre rule,
the crop run, the accepted box review, the size and edge rules, any frames
left without an anchor, the digest of the boxes written (`written_boxes`),
and `mask_rows`: each mask row a box was placed on with the digest of its
swim-bladder pixels under `palette.mask_derivation_row_pixels.v1`
(`fisheye.shared.mask_row_pixel_digest`, the row digest rule of the
tail-label currency check), with one digest over all of them
(`mask_rows_sha256`).

Acceptance without a review session uses its own basis:

```bash
scripts/py -m fisheye.utils.accept_detect_review "$TRAINING_ZARR" \
  --refined-run refined_swim_bladder_boxes_YYYYMMDD \
  --state approved --method algorithmic --intended-use training \
  --reviewer <who decided> --notes "<who decided, when, and why>" \
  --selector-ineligible-candidate --review-basis derived_from_reviewed_masks
```

It refuses unless, at that moment: the run carries the mask record with a box
on every frame; its boxes are the boxes the tool wrote; the named mask run's
`swim_bladder` component is still approved for training; and every mask row a
box was placed on is still a reviewed row whose swim-bladder pixels have the
recorded digest. Masks corrected after the boxes were made are refused with
the rows named: seed the run again from the corrected masks.

What is compared about the masks is the recorded rows, each of them:

- it is a reviewed row of the swim bladder today (the swim bladder's column
  of `refined_run_row_validity`, and of the run's own
  `target_valid_channels` when it has one). A rule that changes so that a
  recorded row no longer counts is refused here, with the rows named;
- it has the pixels the tool read (the recorded row digests);
- it is not marked absent. A person who marks a swim bladder absent has
  erased its mask, so that row is refused on its pixels; a mark on a row
  whose pixels are as recorded is refused as a row that says two things.

A change to the mask run that touches none of the recorded rows leaves the
acceptance standing for the admission, the export's re-check and the crop
gate: an eye marked absent or a mark cleared on any row, or a row restriction
that keeps every recorded row. A mask-derived
run is refused on `derived_from_reviewed_keypoints` and a keypoint-derived
run on `derived_from_reviewed_masks`, because each basis reads only its own
record.

The basis is one entry of the table of review bases
(`fisheye.shared.detect_review_basis`), and its record one entry of the
anchor records the named-run admission follows
(`fisheye.shared.zarr.detect_training_box_source`). So the same check runs
again, on the store as it is then, wherever an accepted run is taken:
`prepare_detect_training --refined-run`, the merged export's re-admission,
and the crop gate's validator. A swim-bladder pixel changed in a used row,
the component set back to needs review, a moved box, or replaced masks each
make all three refuse. A set made from such a run records, in
`training_export.box_sources`, the box rule: the mask run, the component,
the rule that decided which rows were reviewed, the centre rule, the digest
over the mask rows used, the crop run, the accepted box review and the size
and edge rules. The per-row digests stay on the run.

What this basis does not check (stated, not hidden):

- An approval with intended use `analysis_and_training` is accepted like one
  with `training`.
- The component's review status must say `approved`, `manual` and a training
  use. A reviewer name and a time are not required by the check.
- The mask run is the one the caller named. Another approved refined mask run
  of the store, which `authoritative_run` does not name, can be used: nothing
  checks that the named run was not superseded.
- The record's digests are run attributes. They show a change of the masks or
  the boxes; they are not signed, so a record rewritten together with the
  masks is not detected.
- A change of the crop run's corners after the boxes were placed, and a later
  withdrawal of the accepted box review the boxes took their rows and size
  from, are not noticed by this basis.
- A run written with `--leave-frames-without-anchor` and later accepted after
  a box review session is recorded as approved with method `manual`, like any
  session-reviewed run. Its untouched mask-derived boxes are then covered by
  that session's approval; the status does not say which boxes the reviewer
  changed and which the tool placed (the run's record still does).

### The box binding: which boxes an approval is of

An approval is a status on the run. For a training candidate the status holds
an acceptance receipt, and the receipt binds the frame decisions and the row
and frame counts. Neither holds the box coordinates. Decision of 2026-12-24:
"record a fingerprint of the boxes at approval, backfill existing sets only where the crop version proves the boxes, and put a set back to 'needs review' when a box is edited." Maintainer, 2026-12-24: "I agree".

**Going forward.** Every approval `accept_detect_review` writes on a run with
the `instances` surface also writes one attribute on the run,
`detect_review_box_binding` (`fisheye.shared.detect_review_box_binding`):

- `boxes`: the digest of the run's boxes by the rule
  `review_basis_evidence.boxes_at_acceptance` already uses
  (`written_boxes_record`): the instance `frame_indices` as `<i8` and
  `bbox_norm_coords` as `<f4`, each whole and in row order, and the row count.
  Nothing else: no class ids, no instance keys, no confidences. A frame with
  no box is not a row; that such a frame was reviewed as negative is covered
  by the receipt's frame-decision digest, not by the box binding.
- `row_sha256_16`: one short digest per row, so a refusal can say how many
  rows differ.
- `review_status_sha256`, `candidate_receipt_sha256`,
  `frame_decision_digest`: the review the binding was made for. A binding is
  good only for that review. Once the status is reopened, redone or edited,
  every check refuses the binding, although the attribute is still in the
  store; a run reopened and then approved again by anything but
  `accept_detect_review` is refused until it is accepted again.
- `bound_by`: `acceptance`, or `crop_run_evidence` with `evidence`.

The binding is beside `detect_review_status`, never inside it. A crop run's
composition record, the review gate and the crop gate record the digest of
the whole `detect_review_status` attribute; anything added inside the status
of an accepted run would change that digest and orphan every crop run and
mask-seed chain built on it. An attribute beside it changes none of them.

The status says that its approval was made with a binding. An acceptance that
writes the binding writes one field in the status it is writing,
`box_binding_schema_version` (the binding's schema version, `1`). It is
written with the status, by `accept_detect_review` only, so no status that
already exists changes and no digest recorded of one changes. It is not the
binding's digest: the binding holds the status digest, so the status cannot
hold the binding's. What follows from it:

- a run whose status has the field and which carries no binding had its
  binding removed. The crop gate's validator, the named-run admission and the
  crop-run backfill all refuse it; it is reviewed and accepted again;
- a run whose status has the field and whose binding was added later on
  crop-run evidence, or names another schema version, is refused the same way;
- a status without the field is a run accepted before bindings existed, or
  approved by a tool that binds nothing (the labeling app's own approval,
  `set_detect_review_status`). A tool that rewrites a status and writes no
  binding does not keep the field: `backfill_detect_review_status`, the one
  tool that copies an existing status, drops it.

What takes the run for training compares it:

- the named-run admission (`prepare_detect_training --refined-run`, and the
  merged export's re-check): a session-reviewed run without a binding is
  refused;
- the crop gate's validator (`validate_training_detection_review_base`, so
  also the review gate and the crop step): it compares when a binding is
  there. A run without one passes as before when its status does not say one
  was written, because every store accepted before 2026-12-24 is in that
  state; for such a session-reviewed run the crop gate shows nothing about
  its boxes. A run without one whose status has `box_binding_schema_version`
  is refused.

A run accepted on a review basis is checked a second way, by both of them:
the basis itself is checked again, through one function
(`fisheye.shared.detect_review_basis.recheck_accepted_review_basis`). It runs
the evidence check of whichever basis the run's status names, against the
run and the store as they are now, and requires the boxes to be the ones the
status recorded at acceptance. A basis the code does not know is refused by
name. Before 2026-12-24 only the named-run admission made this check; a
review-basis run without a box binding whose boxes had been changed still
passed the crop gate. What the check covers is what the basis's own check
reads: for `derived_from_reviewed_keypoints`, the run's record and the run's
boxes. It does not read the keypoint run again, so keypoints edited, or a
keypoint review withdrawn, after the box run was accepted are not seen by
either consumer.

Three kinds of run accepted on `derived_from_reviewed_keypoints` by earlier
code pass the crop gate on main and are refused by it since this check, each
with its own message. None of them carries what the check compares, so the
refusals are kept:

- the status evidence holds no `boxes_at_acceptance` (acceptance did not yet
  record the boxes): "its review status records no boxes for its acceptance
  (review_basis_evidence.boxes_at_acceptance is absent)". Nothing was
  recorded, so the message does not say the boxes differ;
- the anchor record holds no `written_boxes` (the anchor tool did not yet
  record a digest of the boxes it wrote): "The run's record holds no digest
  of the boxes its tool wrote (written_boxes)";
- the status names a basis the code does not know: "Unknown review basis".

Such a run is accepted again on its basis (the second kind is seeded again
first). Accepting again writes a new review status, so crop runs cut from the
earlier approval do not bind to it and are cut again. Whether any real store
holds such a run has not been counted here.

An acceptance and the store's root file. The status, the box binding and the
frame decisions are written on the run and beside it. The one root attribute
an acceptance sets is the store's `training_artifact_status: review_complete`,
and it is written only when the value changes. Writing a root attribute
through a store opened without consolidated metadata makes zarr rewrite the
root `zarr.json` without its consolidated metadata, even for an unchanged
value; a published crop run is read through that metadata
(`bind_training_crop_materialization`), so the crop gate and keypoint and mask
inference on the crops would then refuse a store whose crop run was not
touched. The first acceptance of a store writes the attribute, before any
crops exist. Accepting again after a reopened review, or accepting a second
run, on a store that is already `review_complete` leaves the root file byte
for byte as it was.

What the binding is not: it is not signed. A box changed by a tool that does
not also accept the run again is caught; a box changed together with a
recomputed binding is not. A run accepted with a binding whose binding was
removed is refused, because its status says a binding was written. If the
field is removed from the status as well, the run reads as accepted before
bindings existed: that changes the status digest, so crop runs already cut
from the review stop binding to it, but crops cut afterwards bind.

**Runs accepted before 2026-12-24.** They have no binding, and their status
says nothing of one. One is added to ONE named run of ONE store only when the
store itself proves the boxes:

```bash
# Dry run: reports the approval time, the run's last save, the rows marked as
# edited, the crop run found and when it was completed, the rows compared and
# the binding.
scripts/py -m fisheye.utils.bind_detect_review_boxes_from_crop_run "$TRAINING_ZARR" \
  --refined-run refined_detect_review_YYYYMMDD
# Add --apply to write. --crop-run NAME takes one crop run as the proof;
# without it every crop run is tried in name order.
```

The run must not have been saved after its approval. The crop gate takes a
run that has no binding, so crops can be cut from a run whose box was moved
after it was approved, and that crop run holds the moved box. Two things in
the store record a save, and the command reads both:

- `curation_updated_at_utc` on the run, the time of the last write through
  the curated-surface writer (`write_curated_refined_detect_surfaces`, which
  the box review web app, the video box review and the desktop review save
  through, and which `refine_detect`, the seed tools, the box import, the
  migrations and the merged export write runs through). One function sets
  it, `_refresh_curated_refined_detect_metadata`.
- `instances/manual_edit_flags`, one flag per row. A review save sets it on a
  row it adds or changes. Nothing clears it and it holds no time.

The time can be absent on a run the curated writer wrote: an attribute
written later through a store handle opened before that write replaces the
run's attributes with the older set. `refine_detect` does this to its own
run, so a run seeded for review has no `curation_updated_at_utc` until
someone saves a box. The flags are an array and are not lost that way.

The rule:

- the approval's `timestamp_utc` must be a time with a UTC offset;
- a recorded last save must be such a time and not later than the approval.
  A save after the approval is refused even if it changed nothing: the time
  does not say what the save changed;
- with no recorded last save, no row may be flagged, and the flags must be
  there, one per row. Flagged rows without a save time are edits of unknown
  date and are refused.

The report (dry run and `--apply`, text and `--json`) prints the approval
time, the run's last save, the count of flagged rows and when the crop run
was completed; a refusal prints the first three.

**What this cannot see.** A box changed by writing the array directly
(anything but the writers above) leaves no save time and no flag. If the
crops were cut after such a change, the crop run holds the changed box, every
comparison passes and the binding is written. The binding made this way shows
that the boxes are the ones the crops were cut from, for the review on the
run now, and that the store records no save after the approval. It does not
show that they are the boxes that were approved: the crop run shows the boxes
at crop time, not at approval time. The command's report says so.

The proof is a crop run of the store that is marked complete, names this
refined run and the receipt's frame-decision digest as its source, binds to
the store's review as the crop gate requires (the same review status digest
and the same digest of the run's stored box array as when the crops were
published), and holds, for every row of the run, exactly one crop row with the
same `instance_key` whose frame and `bbox_norm_coords` equal the run's bit for
bit as float32. Float32 is what the crop step wrote (the run's boxes cast to
float32) and what the binding digests. The crop run's `bbox_img_xyxy` is not
compared: the crop step derives it from its `bbox_norm_coords`.

The binding is then written with `bound_by: crop_run_evidence` and `evidence`
(the crop run, its binding digest, the composition digest, the row count, when
the crops were completed). Nothing else is written: not the review status, not
the receipt, not a selector, not the crop run. If no crop run proves the
boxes, one row differs, or the run was saved after its approval, the command
refuses and the run must be reviewed and accepted again with
`accept_detect_review`. A new approval is a new review status: crop runs cut
from the present one do not bind to it and are cut again. The command also
refuses a run whose status says its approval was made with a binding: such a
run was not accepted before bindings existed.

### Tail keypoints from reviewed masks: where the head points come from

`fisheye.training.native_mask_tail_review` seeds a 19-point annotation version
(`head_tail11_fins_v2`) from a store's approved dense masks; the full
description is in `docs/training/native_mask_tail_review.md`. The tail is
oriented by three head points, `swim_bladder`, `eye_left` and `eye_right`.
`--head-source` names where they come from, and there is no fallback between
the two:

```bash
# Head points from an approved keypoint run (the default).
scripts/py -m fisheye.training.native_mask_tail_review "$TRAINING_ZARR" \
  --mask-run <approved mask run> --head-source keypoints \
  --keypoint-run <approved refined keypoint run> \
  --version tail19_v001 --report receipt.json

# Head points from the approved masks themselves; no keypoint run is read.
scripts/py -m fisheye.training.native_mask_tail_review "$TRAINING_ZARR" \
  --mask-run <approved mask run> --head-source masks \
  --version tail19_v002 --report receipt.json
```

Both are dry runs unless `--apply` is given.

- `keypoints` behaves exactly as before the option existed. `--keypoint-run`
  is required, and the run's head, snout and fin landmarks are carried by name
  (origin `existing_keypoint`).
- `masks` refuses `--keypoint-run`. The mask run must also carry `eye_left`
  and `eye_right` channels, with every component approved as before. Each head
  point is the pixel centroid of that row's channel
  (`fisheye.shared.mask_geometry.mask_pixel_centroid`) plus half a pixel, which
  puts it in the stored keypoint convention (pixel `i` is centred at
  `i + 0.5`). Left and right are the mask run's own channel names. The snout
  tip is derived from the body mask and the fins start missing. Head points
  are recorded with origin `mask_derived`.
- With `masks`, a row whose swim-bladder or eye channel is empty keeps that
  head point missing. The row stays in the version, no tail is derived, and
  the reason is recorded (`tail_derivation_failed:...`).
- The version records its head source: the source binding carries
  `head_source: masks` and `head_point_method`, and names no keypoint run; the
  recipe's `orientation` is
  `approved_mask_head3_pixel_centroids_minus_half_pixel_raster_camera_y_down_axes_in_roi`
  (versions made before 2026-12-23:
  `approved_mask_head3_pixel_centroids_camera_y_down_axes_in_roi`).
  Keypoint-sourced versions carry none of these binding keys.
- A mask Apply in the labeling web app does not refresh the tail of a
  mask-sourced version (`tail_refresh_status:
  not_supported_mask_head_source`, shown in the mask editor as a notice and
  recorded so it is still shown after a reload); the mask edits are still
  applied. Training export then refuses the existing version (see "Training
  export refuses tail labels whose masks were corrected"). Derive a
  new version from the corrected masks with `--head-source masks
  --refined-mask-run <mask edit run>`. Its head points are recomputed from the
  corrected masks. A version's corrected masks seed only a version with the
  same head source.

### Native tail review on chain-built stores and seeded masks

The generator also runs on stores built by the training-store chain
(`workflows/chains/training_store.json`) and on mask runs made from a
promptable mask seed:

- Crop runs written by the chain's crop providers have no
  `detection_source`. The generator then derives each row's legacy code from
  the refined detection review row the crop binds (`source_refined_detect_run`,
  `source_refined_row_ids`): 1 for a row whose review source kind is
  `interpolated`, 0 for any other kind, as the detection review backend
  derives it. The rule and the review run are recorded in the version's
  binding as `detection_source_derivation`. A crop run with neither is
  refused. Crop runs that store `detection_source` are read as before.
- A mask run made from a mask seed carries `seed_valid` and the
  `seed_validity` record. A row and component counts as supervised only where
  the seed was valid or a person drew and applied it (`seed_valid |
  edit_applied`). Any row the model left empty and nobody drew is refused
  ("Partially supervised mask rows are not accepted", with the components and
  first rows). The rule and the digests are recorded in the binding as
  `mask_supervision`. A mask run that came from a seed but carries no
  validity is refused.
- Every mask component must still be approved with method `manual` for
  training; the labeling web app records `manual` by default.
- `--keep-partially-supervised-rows` (off by default) keeps every row of the
  mask run instead of refusing when a row has an unsupervised component (a
  seed row nobody drew, or `target_valid_channels` false). It works like the
  pectoral fins and failed tails: the crop stays labelable and the points that
  need the unsupervised part start missing (NaN, origin `missing`) for the
  labeler to place.
  - The snapshot's `target_valid_channels` is false exactly there. The
    snapshot keeps the source pixels, but no point is ever computed from an
    unsupervised channel, even stray pixels.
  - Mask-sourced heads: a head point needs its own component; the tail and
    snout need all three head components plus `subject_body` (and
    `swim_bladder` for the tail). Keypoint heads: the tail needs
    `subject_body` and `swim_bladder`, the snout `subject_body`; an
    unsupervised eye changes nothing.
  - The tail and snout reasons read
    `mask_component_unsupervised:<components>`, so the editor and the mask
    task list the row like any failed tail.
  - The binding's `partial_supervision` lists, per affected row, its row in
    the mask run, source crop row id, frame index, the unsupervised components
    and the points not derived. The plan reports
    `partially_supervised_row_count` and `points_not_derived_count`.
  - Drawing the part later in the version's editable mask run and applying
    it is a mask correction of that row: the version becomes outdated on it
    (export refuses it). A version derived from that editable run counts the
    part as supervised, by the rule
    `supervised_where_snapshot_target_valid_or_editable_run_edit_applied_v1`
    (supervised in the snapshot, or `edit_applied` in the editable run):
    a mask-Apply successor (keypoint heads) and a version made with
    `--refined-mask-run` (mask heads) then derive the points for that row.
    The successor's refresh proof, or the new version's binding, lists each
    such row and component as `supervision_from_edits` (with `by` and
    `pixels_present`). An edit that only erases a part supervises an empty
    part: nothing is derived from it, and the points that need it stay
    missing with the ordinary derivation reason. Points a person already
    placed by hand are kept over the newly derived ones.

### Training export refuses tail labels whose masks were corrected

A 19-point tail version (`refined_keypoints_runs/head_tail11_fins_edit_<version>`,
from `native_mask_tail_review`, `recover_merged_subject_masks` or a mask-Apply
successor) was derived from masks. The version keeps a sealed copy of those
pixels in `subject_mask_runs/<source_subject_mask_run>`. Corrections land in its
editable mask run, `refined_subject_masks_runs/mask_tail_edit_<version>` (or
`recovered_masks_edit_<version>`), and, for a successor or a version made with
`--refined-mask-run`, in the editable run it was taken from.

Training export compares, row by row, the sealed pixels with the current pixels
of those editable runs, in the channels the labels were derived from:
`subject_body` and `swim_bladder` for a keypoint-sourced head, plus `eye_left`
and `eye_right` for a mask-sourced head (`--head-source masks`). Other channels
are ignored, so an eye correction does not affect a keypoint-sourced version.
If any row differs, the version is outdated and export refuses the whole run.
The message names the run, the number of rows, the first rows (row index,
frame index and channels) and the runs compared. There is no override, and
outdated rows are never dropped silently. A version whose sealed pixels or
editable run cannot be found (or that matches more than one editable run) is
refused as unverifiable.

Three ways out:

- Remake the version from the corrected masks. A mask Apply in the labeling
  web app publishes a successor for a keypoint-sourced version
  (`fisheye.training.mask_tail_apply_refresh`); otherwise run
  `native_mask_tail_review` or `recover_merged_subject_masks` with
  `--refined-mask-run <the corrected mask edit run>` and a new `--version`.
  Remaking re-derives the labels, so hand-placed labels on mask-derived points
  are lost; a masks-head version starts fresh, losing hand-placed points (fins
  included) and hand corrections too.
- Approve the labels again against the corrected masks (re-approval), which
  keeps the existing labels. This is done in the labeling web app, on an
  approved version; a version still being labeled is finished and approved
  first, then re-approved.
- Give the outdated run another review state, so it is not the approved run.

**Re-approval record.** A re-approval adds a `mask_reapproval` entry to the
run's approved `keypoint_review_status` and changes nothing else:

```json
"mask_reapproval": {
  "schema_id": "palette.keypoint_review.mask_reapproval",
  "schema_version": 1,
  "digest_rule": "palette.mask_derivation_row_pixels.v1",
  "head_source": "keypoints",
  "channels": ["subject_body", "swim_bladder"],
  "sealed_mask_run": "subject_mask_runs/mask_tail_snapshot_v1",
  "rows": [
    {
      "roi_idx": 2,
      "runs": {"refined_subject_masks_runs/mask_tail_edit_v1": "<sha256>"},
      "reapproved_by": "<reviewer>",
      "reapproved_at_utc": "2026-12-23T17:43:52+00:00"
    }
  ]
}
```

`rows` lists only re-approved outdated rows, each with who re-approved it and
when. A later re-approval of other rows carries the earlier rows unchanged
(digests, reviewer and time); a carried row whose masks changed again is
outdated and is recorded under whoever re-approves it then. Each digest covers that row's
derivation channels in one compared editable run, as the reviewer was shown
them: sha256 over a header naming the digest rule, the channels and the array
shape, then the uint8 pixels (`ROW_PIXEL_DIGEST_RULE` in
`mask_derivation_currency`, the only definition). The record is written only
for an approved run (`keypoint_review_state.write_keypoint_mask_reapproval`),
and only by `mask_derivation_currency.reapprove_mask_derived_rows`, which
refuses unless the version is outdated, the re-approved rows are exactly its
outdated rows, and every row's current digest still equals the one shown.

Export accepts a differing row when the record has a known schema version and
digest rule, the same head source, channels and sealed run, lists the row,
and the row's current digest in every compared run equals the recorded one.
If every differing row is accepted, the version is exportable and the check
reports `current; N row(s) re-approved against corrected masks` with the rows
in `reapproved_rows`. Otherwise the version stays outdated, lists only the
rows not accepted, and says how many others were re-approved. A later
correction of a re-approved row makes that row outdated again. A record with
an unknown schema version or digest rule, or a malformed one, makes the
version unverifiable. Any ordinary review-status change (including approving
again) rebuilds the status without the record, so the version is refused
again until it is re-approved.

**Re-approval in the labeling web app**
(`fisheye.labeling.web_keypoint_mask_reapproval`):

- The keypoint editor says when a version is outdated (or unverifiable),
  lists the outdated rows, and says that approving as usual does not make it
  exportable. On an outdated row it draws the corrected mask outline of the
  derivation channels in the stored point convention (`continuous`: pixel i is
  centred at i + 0.5), so the points are judged against the corrected mask,
  and names any derivation channel whose corrected mask is empty.
- Each outdated row shown with its outline is recorded once per reviewer, keypoint run, row,
  digest rule and digests as a `mask_reapproval_row_served` task event, in
  any task or session. A row whose outline could not be drawn is not
  recorded. "Re-approve against corrected masks"
  (`POST /api/sessions/<id>/keypoints/mask-reapproval`) is accepted only for an
  approved, outdated version every outdated row of which this reviewer was
  shown at its current digests; a row whose masks changed after it was shown
  must be viewed again. The refusal names the rows still to view. The record
  is written by `reapprove_mask_derived_rows`; the route never goes through the
  ordinary review-status write.
- The ordinary review control does not re-approve, and the editor says so next
  to it before it is pressed. In a task naming only some rows of the run
  (a re-approval task, for instance) the state is recorded for those rows and
  the version's review status is not written, so a re-approval record stays.
  Anywhere else (a whole-run session, or a task naming every row) any state
  change, approving again included, rewrites the status without the record.
- A mask Apply that leaves an approved version outdated without publishing a
  successor (a mask-head version) opens one keypoint task per such version,
  scoped to its outdated rows (`target_roi_indices`, scope key
  `mask_reapproval`), and offers it in the mask editor's notice. A retried
  Apply finds the same task; a later Apply that changes the outdated rows
  supersedes it with a new one. An outdated version that is not approved yet
  gets no task, because re-approval keeps an existing approval. Labeling goes
  on: finish the labels and approve the version, then re-approve its outdated
  rows against the corrected masks. The keypoint editor lists those rows and
  draws the corrected outlines before the approval too, and rows viewed then
  still count. Regenerating the version from the corrected masks is the
  alternative, at a cost: a masks-head version starts fresh, so hand-placed
  points (fins included) and hand corrections are lost. To keep the Apply
  quick, this step compares only rows the mask editor marked edited
  (`edit_applied`) plus the rows of an open re-approval task
  (`check_mask_derivation_rows`), and falls back to the full check when that
  cannot be trusted; the offer event records which comparison ran and why.
  A row changed outside the editor is missed there but still found by the
  keypoint editor, the re-approval and export, which always check every row.
  Opening the tasks never fails the
  mask Apply: an error is recorded once per Apply
  (`mask_reapproval_task_error`), the Apply's effects still complete, and the
  notice says the re-approval task could not be created. That Apply's effects
  are complete and are not run again, so no retry follows: the tasks are
  opened by the next mask Apply on the run (its task covers every row
  outdated then), or by an administrator importing the task.
- `scripts/make_outdated_mask_derived_smoke_fixture.py` builds such a version
  in a scratch copy of a training store, for walking this path on a spare
  server; it approves the new version first unless `--leave-unapproved`. It
  refuses the live recordings tree, `/nvme1`, the live labeling
  store and any registry access.

A remade version is current until its own masks, or the run it was taken
from, are corrected again. The check is
`fisheye.training.mask_derivation_currency.check_mask_derivation`; export
calls it from `reviewed_keypoint_selection.build_reviewed_run_selection` and
`export_keypoint_training_zarr` (merged pose export). Runs that are not
mask-derived tail versions are not affected.

### Recordings whose video no longer exists (recovered stores)

Some recordings survive only as `<recording>_recovered_training.zarr`: the
downsampled frames, reviewed boxes and reviewed pose crops that a merged
training set kept (`recovered_sources`). The video and the camera frames are
gone. Such a store takes a second, declared kind of base, the **recovered
training frame base**, inside the same store:

```bash
# 1. The base: the recovered 640 px frames, pixel for pixel.
scripts/py -m fisheye.utils.publish_recovered_training_frame_base \
  "$RECOVERED_ZARR" --camera-frame-hw 4512 4512

# 2. The reviewed boxes the store already holds, as a refined run.
scripts/py -m fisheye.utils.seed_refined_detect_from_recovered_boxes \
  "$RECOVERED_ZARR" --run-name refined_recovered_boxes_YYYYMMDD

# 3. Accept them on the review that happened before the recovery.
scripts/py -m fisheye.utils.accept_detect_review "$RECOVERED_ZARR" \
  --refined-run refined_recovered_boxes_YYYYMMDD \
  --state approved --method manual --intended-use training \
  --reviewer <who decided> --notes "<who decided, when, and why>" \
  --selector-ineligible-candidate --review-basis recovered_historical_review

# 4. Boxes centred on the reviewed swim bladder, from the recovered pose rows.
scripts/py -m fisheye.utils.seed_refined_detect_from_keypoint_anchor \
  "$RECOVERED_ZARR" --anchor swim_bladder \
  --source-refined-run refined_recovered_boxes_YYYYMMDD \
  --run-name refined_swim_bladder_boxes_YYYYMMDD
```

Steps 1, 2 and 4 are dry runs unless `--apply` is given.

For more than one store, run the same five steps as one campaign of the
generic chain runner (`workflows/chains/recovered_training_store.json`), so
every store is made by the same pinned code and checked by the same validators:

```bash
# 1. Seal one task per store. The notes are recorded with each acceptance, so
#    they say who decided, when, and on what ground.
scripts/py -m fisheye.utils.seal_recovered_training_store_tasks \
  --campaign-dir "$CAMPAIGN_DIR" --run-tag jan_YYYYMMDD_v1 \
  --camera-frame-hw 4512 4512 --reviewer <who decided> \
  --boxes-acceptance-note "<who decided, when, and why>" \
  --anchor-acceptance-note "<who decided, when, and why>" \
  --store "$RECOVERED_ZARR_1" --store "$RECOVERED_ZARR_2"

# 2. Look, then run.
scripts/palette_flow.sh dry-run chain --config "$CAMPAIGN_DIR/campaign.json"
scripts/palette_flow.sh run chain --config "$CAMPAIGN_DIR/campaign.json"
```

The chain's steps are `publish_frame_base`, `recovered_boxes`,
`accept_recovered_boxes`, `anchor_boxes` and `accept_anchor_boxes`. A store
with a frame that has no reviewed pose row stops at the `anchor_boxes` gate
(`recovered_pose_rows_cover_every_frame`) and is reported as waiting; its
first three steps still complete. The two acceptance steps record the sealed
reviewer and note, and their validators refuse an acceptance by anyone else
or with another note.

What the base is, and is not:

- It holds `raw_video/images_ds` only. There is no `images_full`, no resize
  method and no pixel contract, and its publication record
  (`recovered_training_frame_base_publication`) says so:
  `camera_frames_available: false`, `pixel_contract: null`.
- `raw_video/original_frame_indices` is each frame's row in the deleted
  training store (`frame_index_domain: legacy_training_sample_row`), not a
  camera frame number. The camera frame number is not known.
- The camera frame size is not recorded in recovered data. It is stated on the
  command line and checked against the store's pose crops, which are at camera
  scale: they only land where the crop rule puts them if the size is right.
- Nothing the recovery wrote is changed. Its array digests are recomputed
  before and after, and the store's consolidated metadata is refreshed after
  every write.

Box import, the two seeding tools, box review in the labeling web app and box
acceptance work on it. The crop publisher and the publication of a registered
detector run refuse it, saying that the base has no camera frames.

For step 4 the keypoints are the recovered pose rows, and each crop's corner
on the camera frame comes from the crop rule of the time
(`fisheye.training.recovered_pose_placement`; known to within one camera
pixel). Every row is checked against its own stored frame before a box is
written: the crop must be found within 2.5 px (of the stored frame) of the
rule's place, and a window around the anchor must match there. A store gets a
run only if every frame has a reviewed row that passes, because acceptance
needs a box on every frame; otherwise the command writes nothing and names the
frames.

The archive must be a published sampled training base that is still a
selector-ineligible candidate, as for `import_refined_detect_boxes`.

#### A detection set from recovered stores

A recovered store's two box runs are accepted and never selected, so a
detection set names the run it wants (section 5, "Which box run a store
contributes"). For a set of swim-bladder boxes:

```bash
scripts/py -m fisheye.diagnostics.prepare_detect_training \
  /path/to/*_recovered_training.zarr \
  --refined-run refined_swim_bladder_boxes_YYYYMMDD \
  --skip-stores-without-refined-run \
  --no-registry --set-name swim_bladder_trial --set-version 1 \
  --out-config "$OUT/source/swim_bladder_trial_v001.yaml"

scripts/py -m fisheye.utils.export_detect_training_zarr \
  --manifest "$OUT/source/swim_bladder_trial_v001.manifest.json" \
  --merge --out-dir "$OUT"
```

A store without a swim-bladder run (one with a frame that has no reviewed
point) is refused by name, or left out and listed with
`--skip-stores-without-refined-run`. It never contributes its head-centred
`refined_recovered_boxes_*` run instead: that run enters a set only when it is
the run named. The merged set records, per source, that its boxes are the
swim-bladder run and the rule that placed them
(`training_export.box_sources`).

Both runs of a recovered store were accepted on a review basis, so their
approval is tied to their boxes: each is admitted only while its boxes are
the ones recorded at acceptance. A run on a recovered store that was instead
accepted after a review session needs the box binding its acceptance writes
(section 5, "What approved covers"); a recovered store has no crop run to
add one from.

### Detection boxes vs acquisition crop-video review

Do not treat acquisition crop-video review readiness as detection-box review
readiness. They are related, but they use different source surfaces.

Pose/mask review from acquisition crops uses:

```text
crop_runs/<acquisition_crop_video_run>/roi_images
keypoints_runs/<run>
refined_keypoints_runs/<run>
subject_mask_runs/<run>
refined_subject_masks_runs/<run>
```

This path is appropriate when Orange produced runtime crop videos and crop
metadata. The keypoint and subject-mask bootstrap wrapper consumes the explicit
crop run directly. It does not require `refined_detect_runs/`, because the crop
pixels and crop geometry are already materialized in `crop_runs/<run>`.

Full-frame detection-box review uses:

```text
raw_video/images_ds or source video pixels
detect_runs/<seed_or_model_run>
refined_detect_runs/<review_run>/instances
refined_detect_runs/<review_run>/source_detections
```

This path is appropriate when the task is to curate detector bounding boxes on
full sampled frames. The web detection assignment layer should require an
explicit `refined_detect_runs/<run>` before creating a `detect_training` task.
`detect_runs/<run>` alone is raw model output and is not the editable curated
authority.

For sampled training Zarrs such as RedScare, initialize the assignment-ready
surface by running refined-detect passthrough on the seed detector output:

```bash
scripts/py -m fisheye.refinement.refine_detect "$TRAINING_ZARR" \
  --detect-run detect_red_scare_training_seed_v004_20260626_01 \
  --per-frame-top-k 1 \
  --run-name refined_detect_training_review_red_scare_training_review_YYYYMMDD_NN
```

Sampled training Zarrs do not need a preceding `detect_quality` run for this
step. `refine_detect` recognizes sampled-import training archives, disables
temporal jump/blip filtering, preserves all raw candidates in
`source_detections`, and writes the curated sparse `instances` surface for
manual/web review. When there are multiple raw boxes per sampled frame,
`--per-frame-top-k 1` accepts the highest-confidence candidate into
`instances` while retaining non-top candidates in provenance as duplicates.

Current RedScare implication: a training Zarr can be ready for pose/mask web
assignment because it has acquisition crop runs and dense mask/keypoint review
surfaces, while still being skipped for detection-box assignment as
`not_detect_training_reviewable` until `refined_detect_runs/<explicit_run>` is
created.

Registry note: source-recording training zarrs use canonical dataset IDs of the
form `<session_uuid>:z<path_hash_prefix>` when `session_uuid` is available.
Stage completion now writes status rows under that canonical ID. If a legacy
duplicate `dataset_id == session_uuid` row exists for the same `zarr_path`,
consolidate it before assigning web tasks.

After cluster bootstrap completion, refresh the review-surface status rows with
the managed audit/repair wrapper instead of hand-building a long
`registry.maintenance` command. It dry-runs by default:

```bash
scripts/py -m fisheye.utils.refresh_training_review_status \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --run-id red_scare_training_review_YYYYMMDD_NN \
  --path-contains RedScare \
  --zarr-use training \
  --stamp-completion-markers \
  --refresh-step-status
```

If the dry-run shows valid unmarked runs or stale registry rows, apply the same
command with `--apply`. The wrapper selects matching training datasets,
validates deterministic review run groups, stamps missing Zarr completion
markers only after stage-array validation, and then backfills
`recording_step_status` for the exact selected Zarr paths.

Validated RedScare smoke, 2026-06-25:

```text
training_zarr=/groups/johnson/johnsonlab/jeremy/recordings/2026-06-23T16-01-09Z_arena_1_RedScare/zarr/2026-06-23T16-01-09Z_arena_1_RedScare_training.zarr
dataset_id=2026-06-23T16-01-09Z_arena_1:z92f469b75d66
crop_run=crop_red_scare_acquisition_crop_video_training_2026-06-23T16-01-09Z_arena_1_RedScare
run_id=red_scare_training_review_20260625_05
keypoints=keypoints_training_review_red_scare_training_review_20260625_05
refined_keypoints=refined_keypoints_training_review_red_scare_training_review_20260625_05
subject_masks=subject_masks_training_review_red_scare_training_review_20260625_05
refined_subject_masks=refined_subject_masks_training_review_red_scare_training_review_20260625_05
rows=200
```

### 2) Run YOLO detection directly on the raw video
This creates a **detection-only** Zarr with `source_video_path` metadata.

```bash
scripts/py -m fisheye.detection.detect_yolo /path/to/video.mp4 \
  --model /path/to/model.pt \
  --resize-dims 768 1280 \
  --output /path/to/output/detect_runs.zarr
```

Notes:
- `--resize-dims` is the canonical inference-size knob (`[height width]`).
- `--imgsz` is still accepted as a legacy alias and normalizes into `resize_dims`.

### 3) Refine + QC detections
```bash
scripts/py -m fisheye.refinement.refine_detect /path/to/output/detect_runs.zarr
scripts/py -m fisheye.tune.detect_review /path/to/output/detect_runs.zarr
scripts/py -m fisheye.tracking.arena_assignment /path/to/output/detect_runs.zarr
scripts/py -m fisheye.visualization.detection_visualizer /path/to/output/detect_runs.zarr
```

For sampled training Zarrs, approved detection review writes the detection data
profile. Add the image-domain profile when comparing new recordings against the
existing training pool:

```bash
scripts/py -m fisheye.utils.training_image_profile \
  /path/to/training_sample.zarr \
  --apply \
  --sync-registry \
  --registry /nvme1/palette_registry.sqlite
```

This captures brightness, contrast, sharpness, clipping, illumination, and
fish/background contrast metrics in
`analysis/training_image_profile_runs/<run>`.

### 4) Crop full-resolution ROIs for pose/segmentation
Cropping uses `raw_video` if present, otherwise `source_video_path` stored in metadata.

```bash
scripts/py -m fisheye.tracking.crop /path/to/output/detect_runs.zarr \
  --config configs/fisheye/default.yaml
```

### 5) Generate training config + manifest
Use downsampled frames for detection training and register the dataset in the registry if desired.

```bash
scripts/py -m fisheye.diagnostics.prepare_detect_training \
  /path/to/training_sample.zarr \
  --input-format gray \
  --source-type refined \
  --out-config /path/to/out/train_detect.yaml \
  --out-manifest /path/to/out/train_manifest.json \
  --register
```

Versioned convention (auto paths):

```bash
scripts/py -m fisheye.diagnostics.prepare_detect_training \
  /path/to/training_sample.zarr \
  --input-format gray \
  --source-type refined \
  --set-name detect_base \
  --register
```

This writes, under the **current directory**:
- `runs/configs/detect/detect_base_v###.yaml`
- `runs/configs/detect/detect_base_v###.manifest.json` (beside the config)

and records the set in the registry; see "Where the preflight and the export
write" below before running it anywhere but a scratch folder.

List versions:

```bash
scripts/py -m fisheye.utils.list_training_versions
scripts/py -m fisheye.utils.list_training_versions --name detect_base
```

#### Which box run a store contributes, and naming it (`--refined-run`)

By default the preflight takes a store's boxes from the refined run the store
itself selects: `refined_detect_runs` `authoritative_run`, else a complete
`latest`. It then requires that run's `detect_review_status.state` to be
`approved` (unless `--allow-unapproved`).

A training store built for review holds box runs that are approved for
training and deliberately never selected: runs accepted with
`accept_detect_review --selector-ineligible-candidate`
(`refined_detect_review_*` on a chain-built store; `refined_recovered_boxes_*`
and `refined_<anchor>_boxes_*` on a recovered store). Nothing selects them, so
the default route refuses such a store (`No crop_runs, detect_runs, or curated
refined detect surface found`). Name the run instead:

```bash
scripts/py -m fisheye.diagnostics.prepare_detect_training \
  "$STORE_A" "$STORE_B" \
  --refined-run refined_swim_bladder_boxes_jan_20261223_v1 \
  --out-config /path/to/out/train_detect.yaml
```

Rules, checked per store by `fisheye.shared.zarr.detect_training_box_source`
before the store's frames or boxes are used:

- The name applies to every store given. There is no per-store mapping; a set
  whose stores name their run differently is not supported yet.
- **Only a reviewed training candidate can be named.** The run's
  `stage_selector_eligible` must be exactly `false`. A run the selectors may
  choose (the marker is `true`, missing or not a boolean) is refused by name,
  whatever its review says: it is exported by the default route, without
  `--refined-run`.
- The run must exist, be marked complete and hold the refined `instances`
  surface, in a store whose `zarr_purpose` is `training`.
- Its review must be `approved` with intended use `training` and authority
  scope `selector_ineligible_training_candidate`, which is what
  `accept_detect_review --selector-ineligible-candidate` writes.
- That acceptance must still hold: the receipt is `complete` and equal, field
  for field, to what the store gives today (the bound
  `detect_frame_decision_runs/<run>` exists and digests to the recorded value,
  every frame is decided, the store and the run are still selector-ineligible,
  no selector names the run or its detector run). On a store with camera
  frames this is `validate_training_detection_review_base`, the crop gate's
  own validator.
- A recovered frame base has no camera frames and no detector run, so that
  validator cannot run on it. The same receipt check and the same box-table
  checks are applied there: integer frame indices inside the base, one finite
  `[cx, cy, w, h]` box per row with positive width and height, one unique
  `instance_key` per row, rows ordered by frame then key. **One table check is
  left out: that the whole box lies on the frame.** The reviewed boxes of a
  recovered store are carried unchanged, and a fish at the dish edge was boxed
  with its box running off the frame. Such a box is still required to have its
  centre, width and height in `[0, 1]`, as the recovery tools require.
- A store that does not hold the run is **refused by name**. It never falls
  back to another run or to the selectors. With
  `--skip-stores-without-refined-run` such a store is left out, printed under
  `Skipped`, and listed in the manifest
  (`box_source_selection.skipped_stores`).
- `--refined-run` needs `--source-type refined` (the default) and cannot be
  combined with `--allow-unapproved`.

Without `--refined-run` nothing changes: same route, same refusals, same
manifest.

What "approved" covers. The acceptance receipt holds the frame decisions'
digest and the row and frame counts; it holds no box coordinates. What ties
the coordinates to the approval is one of three things, and the record's
`boxes_bound_to_approval` says which:

- **Accepted on a review basis** (`recovered_historical_review`,
  `derived_from_reviewed_keypoints`). Acceptance compared the run's boxes with
  what its tool wrote and recorded their digest in the status
  (`review_basis_evidence.boxes_at_acceptance`). Admission makes that
  comparison again and requires the recorded digest to equal the boxes as
  stored now. A changed, added, removed or reordered row is refused. The
  record says `compared_with_boxes_at_acceptance`. This is still not a claim
  that a person looked at the run's frames; the review basis says what was
  reviewed.
- **A box binding made at acceptance.** Since 2026-12-24 every approval
  `accept_detect_review` writes on a run with the `instances` surface also
  writes `detect_review_box_binding` on the run ("The box binding" below).
  Admission requires the binding to be of the review status that is on the
  run now and its box digest to equal the boxes as stored now; a difference
  is refused, naming the run and how many rows differ. The record says
  `compared_with_boxes_at_acceptance`.
- **A box binding added later on crop-run evidence**, for a run accepted
  after a review session before bindings existed
  (`bind_detect_review_boxes_from_crop_run`, below). Checked the same way.
  The record says `compared_with_boxes_bound_from_crop_run_evidence`: the
  boxes are the ones the store's crops were cut from, for the review on the
  run. It cannot show that no box changed between the approval and the crop
  step.

A run accepted after a review session that carries no binding is **refused**:
its approval does not say which boxes it is an approval of. The refusal says
what to do, from what the store holds:

- the store holds crop runs cut from the run, and its record of its crops
  (`training_dataset_composition`) is of the review status on the run now:
  add the binding from a crop run (`bind_detect_review_boxes_from_crop_run`,
  below), which changes neither the approval nor the crops and writes the
  binding only if a crop run proves the boxes. Do not accept the run again
  only to get a binding. A new approval is a new review status, and the crop
  runs cut from the present one, with everything made from them, no longer
  bind to it;
- the store holds crop runs cut from the run, but its record of its crops is
  of another box run or of another review status (the run was accepted again,
  or its status changed, after the crops were cut): those crops do not bind
  to the present approval and the backfill refuses. Accept the run again and
  cut its crops again;
- the store holds no crop run cut from the run: accept it again.

The advice reads what the store holds, not why a run has no binding. A run
whose binding and status field were both removed by hand reads as a run
accepted before bindings existed; its status is then not the one its crops
were cut from, so it gets the second advice.

A run whose status says its approval was made with a binding
(`box_binding_schema_version`) and which carries none is refused whatever its
basis: the binding was removed.

Decision: "record a fingerprint of the boxes at approval, backfill existing sets only where the crop version proves the boxes, and put a set back to 'needs review' when a box is edited." Maintainer, 2026-12-24: "I agree". The third part, a saved box
edit putting the review back to `needs_review`, belongs to the box review
save path and is not part of this route. Until it exists, a box saved on an
approved run leaves the status `approved`; the binding is what refuses it.

What the manifest records when a run is named:

- `box_source_selection`: the run name, whether stores without it were
  `refused` or `skipped`, and the stores skipped. `query_filter` gains
  `refined_run` and `skip_stores_without_refined_run`.
- `datasets[].box_source`, per store: the run and its box array path;
  `selector_eligible: false`; `review` (state, method, intended use, review
  basis, reviewer, timestamp, authority scope, notes); `review_status_sha256`;
  `candidate_receipt` (status and digest of the receipt); `frame_decision`
  (path, digest and frame counts of the bound decision run, read from the
  store); `boxes` (a digest of the frame indices and boxes as stored);
  `boxes_bound_to_approval` (above); `box_binding` when the run carries one
  (how it was bound, when, its digest and the crop run it cites);
  `source_detect_run` when the run names
  one; and `box_rule` when a tool placed the boxes: for a keypoint-anchor run
  the anchor, the size rule and box size, the edge rule, the source run and
  the keypoint source, from the run's `source_keypoint_anchor` record; for
  recovered boxes that they are the recovered boxes unchanged, and from which
  set.

The merged export reads that record back (see "Which box run the set was made
from" under "What a Merged Export Records About Its Sources").

#### Where the preflight and the export write, and when a registry is opened

`prepare_detect_training`:

| Options | Files written | Registry |
| --- | --- | --- |
| `--out-config X` (optionally `--out-manifest Y`), no `--set-name` | `X`, the manifest beside it (`X` with `.manifest.json`) or `Y`, and empty `dummy_*.txt` files beside `X` when the base config names them | none opened |
| `--dry-run` | nothing; config and manifest are printed | none opened, unless `--registry` or `--register` is given |
| `--set-name N` | `runs/configs/detect/N_v###.yaml` and `.manifest.json` **under the current directory**, unless `--out-config` is given. Without `--set-version` the version is counted from `runs/configs/detect` and `runs/manifests/detect` under the current directory | opened (`--registry`, else `PALETTE_REGISTRY_PATH`, else the configured default) and a `training_sets` row is upserted |
| `--registry P` or `--register` | as above | opened; every store is scanned into it |
| `--no-registry` | as the row it is combined with | never opened: no `training_sets` row, no dataset scan. With `--set-name` it requires `--set-version` and `--out-config`, so nothing is counted from or written to `runs/` under the current directory. Refused with `--registry` or `--register` |

A store that declares the current source-recording identity profile still
needs a registry to verify its identity; `--no-registry` refuses it with that
reason.

`export_detect_training_zarr --merge`:

- `--out-dir D` receives `D/zarr/<set_id>_merged.zarr`, its `.summary.json`,
  `D/<set_id>.manifest.json`, `D/<set_id>.yaml`, `D/export_invocation.json`
  and the config's empty `dummy_*.txt` files. `--out-zarr` moves the Zarr and
  its summary only.
- Without `--out-dir` the root is `PALETTE_TRAINING_DATASETS_ROOT`, else
  `/nvme1/training/datasets` when that folder exists, else `datasets/detect`
  under the current directory; the set gets `<root>/<set_id>`.
- A registry is opened only with `--registry`.

So a set built without any registry, with every output in one stated folder:

```bash
OUT=/path/to/out/detect_swim_bladder_trial_v001
scripts/py -m fisheye.diagnostics.prepare_detect_training \
  "$STORE_A" "$STORE_B" \
  --refined-run refined_swim_bladder_boxes_jan_20261223_v1 \
  --no-registry --set-name swim_bladder_trial --set-version 1 \
  --out-config "$OUT/source/swim_bladder_trial_v001.yaml"

scripts/py -m fisheye.utils.export_detect_training_zarr \
  --manifest "$OUT/source/swim_bladder_trial_v001.manifest.json" \
  --merge --out-dir "$OUT"
```

`fisheye.utils.prepare_detect_training_from_registry` and
`run_detect_training_pipeline` select stores through the registry's reviewed
view and do not take `--refined-run`. A set that names its run is prepared
with `prepare_detect_training` directly.

### 6) Train + iterate
- Train from the generated config + manifest.
- Use the new model to re-run detection on additional videos.
- Refine, QC, and add to the next training iteration.

For production training, treat the config and manifest as the immutable inputs
to the run. Pass both to the trainer explicitly, keep registry logging enabled,
and write outputs to a stable project directory:

```bash
scripts/py -m fisheye.training.train_detection \
  /nvme1/training/datasets/<set_id>/<set_id>.yaml \
  --manifest /nvme1/training/datasets/<set_id>/<set_id>.manifest.json \
  --set-id <set_id> \
  --registry /nvme1/palette_registry.sqlite \
  --project /nvme1/models/detect/<set_id> \
  --run-name <set_id>_yolo11n_trt_YYYYMMDD \
  --export-trt \
  --trt-precision fp16 \
  --trtexec /usr/local/TensorRT-10.0.1.6/bin/trtexec \
  --trt-profiling
```

Run long GPU jobs under `tmux`, `screen`, or a cluster scheduler. Do not rely
on a foreground Codex/tool session to keep a multi-hour training job alive:

```bash
tmux new-session -d -s palette_detect_train '
cd /home/delahantyj@hhmi.org/gitrepos/palette &&
env MPLCONFIGDIR=/tmp/matplotlib-training \
    ULTRALYTICS_CONFIG_DIR=/tmp/ultralytics-training \
  scripts/py -m fisheye.training.train_detection ... \
    > /tmp/palette_detect_train.log 2>&1
'
tail -f /tmp/palette_detect_train.log
```

The detection trainer snapshots the run inputs under `<run>/inputs`, writes a
training report YAML, and records registry rows for the training run plus model
exports unless `--no-log-registry` is passed. With `--export-trt`, ONNX export
is implied and TensorRT export runs after training completes or early-stops.

## Operational Notes
- **Avoid full imports** unless you truly need all frames. Detection runs can stay lightweight.
- **Keep paths stable** on the cluster: `source_video_path` must be readable from compute nodes.
- **Metadata matters**: sampled imports are deterministic (every Nth frame), which makes QC reproducible.
- **Provenance**: use `--register` in `prepare_detect_training` to log datasets into the registry.
- **Registry wiring (current)**: import writes metadata into the Zarr, but does not register it.
  - Register explicitly with `--register` (batch import) or `scripts/py -m fisheye.registry.scan`.
  - Rich provenance requires stimulus metadata (see `import_stimulus_to_zarr`).

## Registry Hygiene (Before Training)

Run this before kicking off new training jobs:

```bash
scripts/py -m fisheye.registry.maintenance --registry /nvme1/palette_registry.sqlite --reconcile-registry
```

Inspect current registry state:

```bash
scripts/py -m fisheye.utils.check_training_registry --registry /nvme1/palette_registry.sqlite --all --limit 100
```

Dry-run safety check:

```bash
scripts/py -m fisheye.registry.maintenance --registry /nvme1/palette_registry.sqlite --reconcile-registry --dry-run
```

## When to Use Full Imports
- You need **all frames** for downstream analyses that cannot be reconstructed from detection outputs.
- You need **full-resolution, frame-by-frame** features that are not derivable from raw video + detections.

---
For broader registry/provenance context, see `docs/detection_training_plan.md`.
For merged-export schema/CLI constraints, see `docs/detection_merged_export_contract.md`.

## One-Command Build (Detect: Registry -> Preflight -> Merged Zarr)

Use the pipeline wrapper to run selection + preflight + merged export in one invocation:

```bash
scripts/py -m fisheye.utils.run_detect_training_pipeline \
  --registry /nvme1/palette_registry.sqlite \
  --source-type refined \
  --input-format gray \
  --model-input gray \
  --out-config /tmp/detect_build.yaml \
  --out-manifest /tmp/detect_build.manifest.json \
  --build-dataset \
  --merge-out-zarr /nvme1/datasets/detect/detect_build_merged.zarr \
  --merge-out-dir /nvme1/datasets/detect/detect_build \
  --merge-split 0.8/0.2 \
  --merge-seed 42 \
  --merge-overwrite
```

Notes:
- `--build-dataset` is a convenience alias for `--export-merged` + `--aggregate-training-data-card`.
- `--export-merged` requires `--out-manifest` (the export step consumes that manifest).
- `--export-merged` cannot be combined with `--dry-run` because preflight dry-run does not write files.
- If the preflight source manifest would collide with the merged manifest path,
  the wrapper preserves the source-selection manifest as
  `<set_id>.source.manifest.json`. The merged Zarr root provenance points at
  that immutable source manifest and stores its SHA-256 hash.
- `fisheye.utils.prepare_detect_training_from_registry` is prepare-only and no longer launches merge/train.
- Registry-selected detection exports gate on `refined_detect_review_current`,
  which is the semantic current reviewed-refined surface. The current view
  prefers explicitly reviewed rows over newer unreviewed refined attempts, so a
  cleanup/refinement rerun does not silently displace an approved training
  surface.
- Registry-selected detection exports deduplicate source Zarrs by physical path
  before calling the lower-level preparer. This avoids double-counting labels
  when historical rescans have both base and path-hash dataset IDs for the same
  Zarr.
- Sampled recording-only training Zarrs can be exported with `--source-type
  refined` directly from `refined_detect_runs/<run>/instances`; they do not need
  `crop_runs` or crop-review approval.
- `--aggregate-training-data-card` uses the preflight manifest dataset list and
  `detection_data_profile_latest` rows to write `<set_id>.data_card.json`.
- Data-card aggregation now also writes plot PNGs by default to
  `<set_id>.data_card.plots/` (histograms + center heatmap). Use
  `--data-card-no-plots` in pipeline mode or `--no-plots` in standalone mode to disable.
- Adjust center-heatmap coarsening with `--data-card-plot-heatmap-bin-factor` (pipeline)
  or `--plot-heatmap-bin-factor` (standalone aggregation/plot tool).
- For a full "where artifacts live" matrix (filesystem vs zarr visualizations),
  see `docs/artifact_storage_map.md`.

Standalone data-card aggregation:

```bash
scripts/py -m fisheye.utils.aggregate_detection_training_data_card \
  --manifest /nvme1/training/datasets/<set_id>/<set_id>.manifest.json \
  --registry /nvme1/palette_registry.sqlite
```

Standalone plot rendering from an existing data-card JSON:

```bash
scripts/py -m fisheye.utils.plot_detection_training_data_card \
  --card /nvme1/training/datasets/<set_id>/<set_id>.data_card.json
```

Default center-heatmap plotting uses coarser bins (`--heatmap-bin-factor 2`) for readability.
Use `--heatmap-bin-factor 1` for full-resolution bins.

Open existing plots (or generate missing ones, then open):

```bash
scripts/py -m fisheye.utils.plot_detection_training_data_card \
  --card /nvme1/training/datasets/<set_id>/<set_id>.data_card.json \
  --view
```

Regenerate all plot files and then open them:

```bash
scripts/py -m fisheye.utils.plot_detection_training_data_card \
  --card /nvme1/training/datasets/<set_id>/<set_id>.data_card.json \
  --view \
  --force
```

## How a Merged Detection Export Splits Its Frames

`fisheye.utils.export_detect_training_zarr --merge` stores the train, val and
test splits inside the merged Zarr (`splits/`), and
`fisheye.training.train_detection` uses the stored train and val splits as
they are. There are two ways to make them.

By frame (the default, `--split 0.8/0.2 --seed 42`): every frame of every
source is shuffled together and cut by the ratios. Frames of one recording
(the same fish in the same dish, often seconds apart) end up in train and in
val, so validation numbers are optimistic. Use it for a quick iteration, or
when the set holds too few recordings to hold one out.

By recording (`--split-strategy by_recording`): you name the recordings that
go whole to val and, optionally, to test; every other recording goes to train.
Use it whenever the validation number is meant to say how the detector does on
a recording it has not seen, which is what a comparison between models needs.

```bash
scripts/py -m fisheye.utils.export_detect_training_zarr \
  --manifest /path/to/<set_id>.manifest.json \
  --merge --out-dir /path/to/<set_id> --out-zarr /path/to/<set_id>/zarr/<set_id>_merged.zarr \
  --split-strategy by_recording \
  --val-recording <recording_for_val> \
  --test-recording <recording_for_test>
```

- A source's recording is the folder holding its `zarr` folder
  (`<recording>/zarr/<recording>_training.zarr`), the rule the merged mask
  export uses; the two exporters share one implementation. A source stored
  anywhere else is refused under this option.
- No ratio and no seed is involved, so `--split` is refused; `--seed` is only
  written to the training config's `random_seed`. Add `--dry-run` to see the
  frames each recording would give its split before choosing.
- At least one `--val-recording` is required (the trainer validates on val);
  `--test-recording` is optional and the trainer never reads test frames.
- Reviewed-negative frames go with their recording.
- The export refuses a request it cannot meet: no val recording, a name that
  matches no source, a recording named for both val and test, or nothing left
  for train.
- Two recordings of the same fish (for example sibling cameras of one
  session) are still two recordings here. Name them for the same split
  yourself when that matters.
- `fisheye.utils.run_detect_training_pipeline` does not pass these options
  through yet; run the export step directly.

What the export records about the split, inside the Zarr
(`training_export.split`): the strategy and the recording rule; the recordings
of train, val and test; each source's recording and split in source order; and
`recording_frame_counts`, the frames each recording gives its split. The
merged manifest and the summary JSON carry the same record. See "Splits" in
`docs/detection_merged_export_contract.md` for the exact form and for what
`fisheye.utils.validate_detect_training_zarr` checks.

## One-Command Build (Pose: Registry -> Preflight -> Optional Train)

Use the keypoint pipeline wrapper to run selection + preflight and optionally launch training:

```bash
scripts/py -m fisheye.utils.run_keypoint_training_pipeline \
  --registry /nvme1/palette_registry.sqlite \
  --dish-design cedar \
  --source-type filtered \
  --input-format gray \
  --model-input gray \
  --keypoint-run latest_traditional \
  --set-name cedar_shadow_pose \
  --export-merged \
  --merge-split 0.8/0.2 \
  --merge-seed 42 \
  --merge-overwrite \
  --register \
  --train
```

Include keypoint data-card aggregation + plot controls in pipeline mode:

```bash
scripts/py -m fisheye.utils.run_keypoint_training_pipeline \
  --registry /nvme1/palette_registry.sqlite \
  --dish-design cedar \
  --source-type filtered \
  --input-format gray \
  --model-input gray \
  --keypoint-run latest_traditional \
  --set-name cedar_shadow_pose \
  --export-merged \
  --data-card-output /nvme1/training/datasets/pose/cedar_shadow_pose.data_card.json \
  --data-card-split train \
  --data-card-plot-dir /nvme1/training/datasets/pose/cedar_shadow_pose.data_card.plots \
  --data-card-plot-prefix cedar_shadow_pose_train \
  --data-card-plot-heatmap-bin-factor 2 \
  --data-card-view
```

Dry-run preflight (no files written):

```bash
scripts/py -m fisheye.utils.run_keypoint_training_pipeline \
  --registry /nvme1/palette_registry.sqlite \
  --dish-design cedar \
  --source-type filtered \
  --input-format gray \
  --model-input gray \
  --keypoint-run latest_traditional \
  --dry-run
```

Notes:
- `--train` requires a manifest with non-empty `set_id` to avoid unlinked runs.
- `--set-name` is recommended when using `--train` so `set_id` is generated deterministically.
- `--train` cannot be combined with `--dry-run`.
- `--export-merged` requires a written preflight manifest and cannot be combined with `--dry-run`.
- keypoint data-card aggregation is auto-enabled for `--export-merged`; disable with
  `--no-aggregate-training-data-card`.
- use `--aggregate-training-data-card` to require data-card aggregation even without
  `--export-merged` and fail if the keypoint aggregator module is unavailable.
- `--aggregate-training-data-card` cannot be combined with `--dry-run`.
- `--model-input` defaults to `--input-format` if omitted.
- `--merge-row-gate-policy` defaults to `auto` in pose merged export.
- `--register-registry` defaults to `--registry` when `--register` is set.

For a pose/keypoint-focused operator runbook (query -> prepare -> pipeline -> validate),
see `docs/keypoint_training_workflow.md`.

### Points without a position in a merged keypoint export

A merged keypoint export says, for every point of every row, whether the
point has a position. The array is inside the export Zarr, beside the
coordinates: `keypoints_runs/<run>/keypoint_visibility`, uint8, shape
(rows, points).

- `2`: the point was placed. `keypoints_roi` holds its x and y.
- `0`: the point has no position. What `keypoints_roi` holds is not a label.

A point is 0 in two cases only, and each is stored in its own way:

- a point a person marked not visible in the editor. `keypoints_roi` is NaN
  for it, in x and in y: the point is empty. In the source store that point
  is NaN in `keypoints_roi` and `manual_not_visible` in the run's
  `keypoint_origin`. The mark counts only when the run declares
  `manual_not_visible` in `keypoint_origin_codes`. The export reads the origin
  array from the run it reads the keypoints from;
- every point of a box-only row (`keypoint_box_only` true). `keypoints_roi`
  is 0 for these points, as it was before the array existed.

A marked point is stored empty and not as 0 so that a reader that does not
know the array cannot take it for a point at the corner of the crop.

The box of a row with marked points (`bbox_norm_coords`) is computed from its
placed points with the same formula as every other row: the envelope of the
points plus half its span. For a fish that is partly hidden this box is
smaller than the fish, so the box target and the OKS area the trainer derives
from it shrink for that row.

The export refuses a source, and names the source crop rows and the reason,
when a selected row that keeps its keypoints has:

- a point without a finite position that is not marked not visible. This
  includes a NaN point in a run with no `keypoint_origin` array, and in a run
  that does not declare the code;
- a point marked not visible that still has coordinates;
- points marked not visible and fewer than two placed points;
- points marked not visible and a box from the placed points that is under
  8 px wide or under 8 px high. The unit is crop pixels at the stored crop
  scale (pixels of the export's `roi_images`; crops are padded, never
  resized). Two placed points that are level, or within about a pixel of
  each other in x or in y, give a flat box. Measured in the review of this
  change (Ultralytics 8.3.214, untrained yolov8n-pose), such a row gives
  zero box, pose and keypoint-objectness loss: the labelled fish trains as
  background. The floor is one constant,
  `MIN_MARKED_ROW_BOX_SIDE_PX` in
  `fisheye.shared.zarr.merged_keypoint_visibility`; its value is the
  maintainer's to change. A row with every point placed is not held to it
  and is exported as before.

Pose-crop sources (`materialized_pose_crop`, `recovered_pose_crop`) keep only
rows with every point visible, as before. Their exports carry the array too,
with 2 everywhere, so a reader does not need to know which path made an
export.

Versions. The array arrived on 2026-12-24 with storage version 4 of
`palette.merged_keypoint_training` (the immutable publication) and version 2
of `palette.legacy_merged_keypoint_training_storage`
(`training_export.storage.schema_version`). An export that declares one of
those versions must carry the array, and
`validate_merged_keypoint_training_zarr` checks it: uint8, shape
(rows, points), values 0 or 2, a finite position under every 2, NaN under
every 0 of a row that keeps its keypoints, 0 under every 0 of a box-only row,
0 at every point of a box-only row, at least two placed points and a box of
at least 8 px by 8 px in any other row that has a 0, and 2 everywhere on
pose-crop rows. An export made before that date declares version 3 or 1 and
has no array. It is still valid and reads as "every point of a row with
keypoints is placed", which is what it holds. No other array changed dtype,
shape, layout or bytes, and `logical_dataset_hash` does not include the new
array.

A set newer than the code. The newest storage versions this code reads are
kept beside the storage schema
(`NEWEST_KNOWN_STORAGE_VERSIONS` in
`fisheye.shared.zarr.merged_keypoint_training_storage`). The trainer's loader
and the validator refuse a merged keypoint set that declares a newer
version, name both versions, and say to update the trainer checkout. Sets
that declare a known version, and sets with no storage record, are read as
before. This protects from here on. It does not protect a trainer checkout
from before 2026-12-24: no loader before that date reads the storage
version. Such a loader, given an export with a marked point, does not train
on a wrong point, because the point is NaN, but it also does not use the
row: it treats the row as having no labels. With augmentation on
(`augment: true`) it stops on that row with "cannot reshape array of size 0
into shape (0,newaxis)". With augmentation off (the default of
`train_pose`) and in validation it does not stop, and the image is used with
no labels, as background. Train sets that hold marked points with a checkout
that has this change.

The trainer's loader (`fisheye.training.zarr_yolo_dataset_loader`) reads the
array when it is present. A point with 0 gets visibility 0 in the label and
finite coordinates (0, 0), whatever the export stores for it, so no NaN
reaches the label tensor. A row's box is computed from its placed points, so
it equals the exported box. Without the array the loader behaves as before.
When augmentation filters out every label of a sample, the sample is now a
valid sample with no labels; before, it raised the reshape error above.
`view_merged_pose_training_zarr` and `measure_pose_network_geometry` treat a
point with 0 as missing. `recover_merged_training_recording` refuses rows
that carry one.

Saving. The editor's save rule matches the export's rule on placed points.
In a training store, a row where a person marked the swim bladder or an eye
not visible is usable only when at least two points are placed and the
placed points pass the confidence check. With fewer than two placed points
the row is saved not usable, its reason gains `fewer_than_two_placed_points`
(shown on the editor's Reason line), and the save response carries
`result.not_usable_notice` with the reason and a sentence for the labeler.
The save rule does not apply the 8 px box floor: a marked row with two or
more placed points and a box under the floor is saved usable and is refused
at export. The census reports such rows.

Deploy condition for the save rule. On mutable runs the row's state
(`usable_keypoints`, reason and the other row fields) is computed when the
labeler saves and is stored in the checkpoint; Apply writes those stored
fields and does not compute them again. A save made before this rule and
applied after it keeps the old rule's result. Deploy the labeling server
with no unapplied keypoint saves.

Known constraints.

- Immutable refined-keypoint runs (the v2 schema) require
  `usable_keypoints` to equal `refined_success & confidence_valid &
  geometry_valid` on every row (`_validate_refined_qc` in
  `fisheye.shared.zarr.keypoint_schema`). A usable row with a hidden head
  point has `geometry_valid` false, so it breaks that identity. This is not
  reached today: immutable runs refuse the mark. A path that turns a marked
  training-store row into such a run would have to change the identity
  first.
- The tail refresh after a mask Apply
  (`fisheye.training.mask_tail_apply_refresh`) sets a row with any NaN point
  not usable. It runs on recovered and native mask-tail review runs, which
  refuse the mark today.
- Two tools that read the per-recording stores still refuse a row with a
  marked point: `materialize_pose_head_crops` refuses the archive when the
  hidden point is a head point, and
  `export_acquisition_crop_pose_training_zarr` rejects the row as
  non-finite.

`census_keypoint_training_sources` counts marked points on their own
(`rows.not_visible_points`, `rows.usable_with_not_visible_points`), so a
marked point alone does not make a source unsafe to merge. It reports what
the export would refuse as `not_visible_points_with_coordinates`,
`not_visible_rows_with_fewer_than_two_placed_points` and
`not_visible_rows_with_box_below_floor` (with the count under `rows`).

## What a Merged Export Records About Its Sources

Label runs in a per-recording `<recording>_training.zarr` are edited in place
under the same name, so the name of a source run does not say what an export
read from it. A merged export therefore records, inside itself, what it read
from each source store: root attr `training_export.source_run_digests`
(schema `palette.training_export_source_run_digests.v1`, module
`fisheye.shared.training_export_source_digest`). The same record is in the
export run's `run_provenance.params`.

One entry per source store, in source order:

- `source_index`, `dataset_id`, `store_path`;
- `annotation_store_path`, only when something was read from a second store
  (a keypoint source with `annotation_zarr_path`). Each array, run and
  attribute read from that store then carries `"store": "annotation"`, an
  absent path looked for there is written `{"path", "store": "annotation"}`
  in place of the bare path, and the path is relative to that store; an entry
  without the key is in `store_path`;
- `label_runs` and `image_runs`: the runs read, each with its `edit_revision`.
  `null` means the run carries no revision attribute. A revision that is not
  an integer does not fail the export; it is recorded as `null` with
  `edit_revision_unparsed` holding the stored value.
- `labels` and `images`, each with:
  - `sha256` and `arrays`: one digest over the arrays read for that part, and
    the list of those arrays (store-relative path, dtype, shape, which rows,
    how read);
  - `absent`: the paths the exporter looked for while deciding what to read
    and did not find (an optional array, a higher-priority column, a
    frame-decision run);
  - `attributes`: the attributes it read that decide what is exported or how
    the values are interpreted, each with whether it was present and its
    value. A name that starts with `@` is the node's own metadata, not a zarr
    attribute: an array's shape (`@row_count`, `@row_shape`), or the sorted
    names of a group's child groups (`@members`), recorded when the exporter
    listed the group to choose among its children.
- exporter-specific keys (for boxes: `frame_supervision`, and
  `frame_decision_digest` when a frame-decision run is bound; for keypoints:
  `source_kind`, `row_gate_policy`, for the legacy kind
  `mask_derivation_status` with `mask_derivation_checked_run` (and
  `mask_derivation_checked_run_store` when that run is in the annotation
  store), and `arrays_reread_with_other_values` when it applies; for masks:
  `source_stage_group`, `mask_store_encoding`, `mask_storage_surface`,
  `projection_mode`, `row_validity_rule`, `approval_gate_applied`,
  `approval_gate_bypassed` and `component_review_states`).

The record is taken at export, from what the exporter read, as it read it;
the source is not read a second time. Array values are digested in the source
dtype and before any conversion (schema
`palette.training_export_source_rows_sha256.v1`). A digest does not survive a
change of dtype; it survives rechunking. Each array's entry says how its
values were read:

- `stored`: the array's values as stored;
- `mask_store_dense`: masks as `MaskStore.read_dense` returns them, which is
  binarised (stored value > 0) uint8 for every mask surface, dense `masks_roi`
  included. A stored 255 and a stored 1 give the same digest;
- `strings_length_prefixed_utf8`: a variable-length string column (a legacy
  `reason` column), hashed as the row count, then per row a tag and, for a
  value, its UTF-8 length and bytes. A missing value and the text `None`
  differ, as do a string with and without a trailing NUL.

Which exports carry the record:

| Export | Record |
|---|---|
| Boxes, merged (`fisheye.utils.export_detect_training_zarr --merge`) | yes |
| Boxes, legacy copy mode (no `--merge`) | never: it is a per-source copy, not a merged export |
| Keypoints, merged (`fisheye.utils.export_keypoint_training_zarr --merge`, with or without `--immutable-publication`) | yes |
| Masks, merged (`fisheye.utils.export_subject_mask_training_zarr`, with or without `--record-source-selection`) | yes |

An export made before its exporter wrote the record carries none, and none is
added later: what was read cannot be recovered afterwards.

### What the box export records

Labels, per source:

- arrays, each whole (every instance row is exported): the box array;
  `instance_key`; `class_ids`, `source_kind_codes`, `manual_edit_flags` and
  the confidence array (`confidence_scores`, else `scores`) where present;
  the reason column (`reason_bytes`, else `reason`, else `detection_source`);
  the instance `frame_indices`; `detection_source`; the row-identity arrays
  (`source_refined_row_ids`, else `refined_row_ids`; `source_detect_row_index`);
  and, when a frame-decision run is bound, its four arrays and
  `raw_video/original_frame_indices`. An array that was read and then set
  aside (an optional array or reason column of the wrong length) is digested
  too: its content decided the fallback.
- `absent`: each of those that was looked for and not there, the earlier
  candidates for `frame_indices` and `detection_source`,
  `detect_frame_decision_runs/<run>` when no decision run is bound to a
  refined run, `raw_video/images_ds` or `raw_video/images_ds_rgb` when
  missing (either can carry an image transform), and `raw_video/images_full`.
- `attributes`: `raw_video` `downsample_transform` and `original_resolution`;
  `source_to_stored_transform` on `raw_video/images_ds` and `images_ds_rgb`;
  root `height` and `width`; the row shape of `raw_video/images_full`;
  the box group's `bbox_norm_reference_space`, `bbox_norm_reference_width`
  and `bbox_norm_reference_height` when the boxes are moved (they are not read
  otherwise); the refined run's `detect_frame_review_contract` when no
  decision run is bound; the decision run's `schema_id`, `schema_version`,
  `source_refined_detect_run`, `n_frames`, `decision_code_map`,
  `reason_code_map`, `selector_eligible` and `lifecycle_state`; and the frame
  count of the image array when every source frame is exported (a bound
  decision run, or the frame-review contract).

Images, per source:

- arrays: the frames of `raw_video/images_ds` (and `images_ds_rgb` when
  copied) that were exported, in export order. The rows are the export's own
  `source_index/source_frame_idx` where `source_index/source_dataset_idx` is
  the source.
- `attributes`, for each image format copied, on the image array and on
  `raw_video`: `pixel_contract_name`, `raw_pixel_contract_name`,
  `source_pixel_contract_name`, `decode_backend`, `decode_backend_effective`,
  `source_decode_backend`, `source_pixels`, `applied_range_semantics`,
  `source_pixel_contract`, `source_pixel_range` (each as far as the lookup
  went), and `raw_video` `fps`.

No detection writer sets an edit revision today, so box sources record `null`
there; the record above is what shows an edit.

### Which box run the set was made from

`source_run_digests` says what was read. It does not say why that run was
allowed: the merged exporter itself reads no review status, and takes the box
array its manifest names.

When the manifest names its box run (`prepare_detect_training --refined-run`;
`datasets[].box_source`), the merged exporter

1. admits the run again from the store as it is at export, with the same code
   the preflight used, and refuses the export unless the result equals the
   manifest's record. A review that was withdrawn or redone, a frame-decision
   run that changed or is gone, a box that differs from the one the manifest
   digested, or a record edited by hand (another review, another digest) is
   refused, naming the store and the fields that differ. `--dry-run` makes
   the same check;
2. requires the manifest to agree with itself: its `box_source_selection`
   names the run of every dataset's record; each such dataset names that
   run's box array and label group and no `crop_run` (the export would take
   the boxes' frame indices from a crop run); and a manifest that names a run
   for the set, or carries a record on some datasets, carries one on all;
3. copies the records into `training_export.box_sources`
   (`palette.detect_training_box_sources` version 1): `sources`, one entry
   per source in source order, each with `source_index`, `dataset_id` and the
   manifest's record (run, review, receipt and frame-decision digests, box
   digest, whether the approval is bound to the boxes, box rule).

What this check shows is what admission shows ("What approved covers" in
section 5): the boxes are the ones bound to the approval, by the review
basis, by a binding made at acceptance, or by a binding added on crop-run
evidence; the record says which.

The check reads the review and the boxes; it adds nothing to
`source_run_digests`, which is the same with and without the record.

The exporter's per-dataset copy mode (its default without `--merge`) does not
make this check, so it refuses a manifest that carries the record.

A manifest with neither `box_source_selection` nor any record is exported
exactly as before, and its set has no `box_sources`. That is also how a
hand-built manifest shows, and a manifest from which every trace of the named
run was removed: the set it makes does not say which reviewed run its boxes
are. The exporter does not refuse it, because every manifest made before this
record, and every manifest of the selector route, looks the same.

### What the keypoint export records

The rows of a source that are exported are the export's own
`source_index/source_roi_idx` where `source_index/source_dataset_idx` is the
source: the row of the crop run's `roi_images`, which is also the row of the
keypoint array. This holds for all three source kinds and both storage
layouts.

Rows without a named pixel format (legacy kind; see "unnamed rows stay out of
merged training exports" above). The export asks the crop run one thing
first, `training_materialization_provider`, which is among the images
attributes below for every source: only a run of the acquisition-hybrid
provider can name its rows one by one. For any other crop run nothing else
is read, and the record is what it was. For a hybrid crop run the rule
(`crop_run_rows_excluded_for_unnamed_pixels`) is asked, with or without
fallback rows, and what it reads is recorded: among the label arrays,
`crop_runs/<crop run>/pixel_source_codes` and, when the run has fallback
rows, `fallback_reason_codes`, `source_crop_meta_row_indices`,
`source_crop_video_frame_indices` and `source_crop_local_frame_ids`, each
whole (they decide the rows, like the success array); in both parts, the
crop run's attributes as the rule asked for them (the provider, the
compression record, the encoder contract, the code map, the pixel
verification and the others the evidence reads, present or not) and the
arrays it looked for and did not find, with `@row_count` / `@row_shape` of
`roi_images` and `roi_coordinates_full` (the keypoint record digests the
crops at the exported rows only, so their row count is in nothing else).
The excluded rows are not exported,
so they are not among the selected rows. A crop run that becomes a hybrid
run after the export shows as `images_changed` through the provider
attribute.

Labels, per source:

- arrays: the keypoint array first, then every other label array the export
  read, in path order, each in its stored dtype (before the keypoint dtype
  conversion and the padding shift). Arrays with one row per crop row are
  digested at the exported rows; arrays that decide which rows are exported,
  lookup tables and arrays that were read and set aside are digested whole:

  | Source kind | At the exported rows | Whole |
  |---|---|---|
  | `legacy_crop_keypoints` | the keypoint array that was exported (the raw run's, a manifest-named one, or the refined run's when the row gate chose it); `keypoint_origin` of the same run when it has one (it says which points a person marked not visible); the crop run's `bbox_norm_coords` and `detection_source`; the row-identity arrays used (`source_refined_row_ids`, `source_detect_row_index`: the label run's, else the crop run's); `frame_indices` and `source_acquisition_frame_index` when present | the array that decided the rows (`detection_success` or `pose_success`, or the refined run's `usable_keypoints`); the refined run's reason column (`reason_bytes`, else `reason`, else `detection_source`) when the `raw_success_plus_box_only` policy read it; `raw_video/original_frame_indices` when it supplied the acquisition frames; a row-identity array of the label run that was read and set aside for its length (its content decided the fallback to the crop run) |
  | `materialized_pose_crop` | `keypoints_roi`, `bbox_img_xyxy`, `roi_coordinates_full`, `source_keypoint_row_ids`, `source_crop_row_ids`, `source_training_row_indices`, `source_frame_indices` (every row is exported) | `keypoint_visibility` |
  | `recovered_pose_crop` | `keypoints_roi`, `source_bbox_norm_coords`, `roi_origin_xy_in_pose_512`, `source_pose_local_row`, `source_detect_local_row`, `source_frame_idx`, `source_pose_merged_row`, `source_detect_merged_row` | `keypoint_visibility` (it chooses the fully visible rows) |

  A box or `detection_source` array whose rows are detect rows (gathered
  through `source_detect_row_index`) is digested whole, because
  `source_roi_idx` names crop rows. The crop run's row-identity arrays are
  recorded only for what the label run did not supply.
- `absent` (legacy kind; the other kinds require every array): the refined
  parent groups (`refined_keypoints_runs`, `keypoints_refined_runs`) when the
  policy consults refined runs and there are none; a manifest-named refined
  run that is not there; a bound refined run that was passed over because it
  has no `usable_keypoints`, or no reason column under the box-only policy;
  `keypoints_runs/<run>` when the manifest-named annotation was used in its
  place; `detection_success` when `pose_success` was used; the chosen refined
  run's `keypoints_roi` when the raw run's keypoints were exported for lack
  of it; `frame_indices`, `source_acquisition_frame_index` and
  `raw_video/original_frame_indices`; the crop run's `detection_source`;
  `keypoint_origin` of the run the keypoints were read from, when it has
  none (an origin array added later could mark points not visible); and
  each row-identity array a group does not hold. For the materialized kind,
  `raw_video/original_frame_indices`.
- `attributes`, legacy kind: on the label run after the row gate,
  `keypoint_labels`, `pose_schema`, `skeleton_id`, `kpt_shape`,
  `keypoint_skeleton`, `source_bindings`, `pose_model_schema_binding`; on
  each refined run the gate inspected, `source_keypoints_run`,
  `source_keypoint_run`, `source_bindings` (which raw run it is bound to),
  and on each bound one `created_utc` and `timestamp_utc` (their order); the
  refined parent's `@members` when the manifest names no bound refined run,
  so the gate listed the refined runs and took the newest bound one; on the
  run the mask-derivation check ran on, `schema_id`, and when that run is a
  mask-derived version also `source_bindings` and `source_subject_mask_run`
  (what the check resolved on); and, only where the manifest leaves the
  choice to the source, `keypoints_runs` `latest`, the label run's
  `source_crop_run` and the crop run's `detection_source_type`. When the run
  the keypoints were read from has a `keypoint_origin` array, its
  `keypoint_origin_codes`: a mark counts only when the run declares
  `manual_not_visible` there.
- reading `keypoint_origin` changes the labels digest of a source that has
  the array. Every run that can carry marks has it, whether or not a point
  is marked, so for such a source the labels digest and its byte count are
  not the ones an export made before 2026-12-24 recorded for the same rows
  (one more array is digested). The digest of a source without the array is
  unchanged; its record gains the one `absent` entry. Records are compared
  with the source, never with another export's record, so both kinds of
  record check as before.
- `attributes`, materialized kinds: the run's `schema_id`, `schema_version`,
  `crop_storage_mode`, `stage_selector_eligible`, `roi_size`, `pose_schema`,
  `source_bindings`, `keypoint_skeleton`, `skeleton_id`; for a materialized
  run its three content digests and the bound crop run's
  `detection_source_type`; for a recovered run
  `sensor_pixel_origin_available`, `source_coordinate_system`,
  `source_roi_size`, `array_sha256`, `crop_recipe`.

Images, per source:

- arrays: `crop_runs/<crop run>/roi_images` at the exported rows, in export
  order, as read (before any padding).
- `attributes` (legacy kind), on the crop run: `roi_pixel_contract`,
  `roi_pixel_contract_name`, `training_materialization_provider`,
  `training_crop_materialization_binding`, `source_pixels`,
  `roi_pixel_provider`.

`label_runs` names the run the keypoints were actually read from first, then
every other run a label array came from: the refined run when the row gate
switched the labels to it (this is the only place a merged keypoint export
records which refined run it read), the raw `keypoints_runs/<run>` when the
labels or the deciding success array came from it, the crop run for the boxes
and row identity, and for the materialized kinds the crop run alone. Under
`refined_usable` the raw run's success array decides nothing and is not
recorded. `image_runs` names the crop run whose `roi_images` were copied.

`mask_derivation_status` is the result of the mask-derivation currency check
(`fisheye.training.mask_derivation_currency`) as the export ran it, on
`mask_derivation_checked_run`: `not_applicable` for a run that is not a
mask-derived version, `current` for one whose masks are as they were when
its labels were derived (or whose differing rows were re-approved). The
export refuses any other answer, so no other is recorded. The check reads,
on the run it is given, `schema_id` (is this a mask-derived version at all)
and, for a version, `source_bindings` (the head source, hence the derivation
channels, and the editable run the version was taken from) and
`source_subject_mask_run` (its sealed derivation masks). Those attributes
are recorded with their presence among the `labels` attributes, for exactly
the run the check ran on. The masks the check then compares, the editable
mask runs it pairs with the version, and a mask re-approval record in the
version's review status are not recorded: the check command runs the check
again instead (below).

The check runs on the run resolved before the row gate: the manifest's
keypoint run, or the manifest-named annotation when that run is absent. When
the row gate then switches the labels to a refined run, that refined run is
not checked, at export or by the check command, and the attributes above are
those of the run that was checked, not of the run the labels came from. So
if the refined run the labels came from is itself a mask-derived version,
neither the export nor the check command has compared it with its masks.

`arrays_reread_with_other_values`. For the legacy kind the row gate reads the
deciding array when it chooses the rows and the copy reads it again, without
comparing. The digest is of the first read, the one that chose the rows. If
the second read gave other values the entry lists the array
(`{"path"}`, with `"store": "annotation"` where it applies): the export read
this array twice and the two reads differed, so the export itself may be
internally inconsistent. The check command says so for such a source whatever
its status.

Keypoint and crop runs carry an `edit_revision` only where their writer sets
one; a run without one records `null`, and the record above is what shows an
edit.

### What the mask export records

Every row of a source run is exported, mask row `i` with row `i` of the crop
run, except the rows whose crop pixels have no named format in a crop run
that names its rows one by one (see "unnamed rows stay out of merged training
exports" above). Every array below is read and digested whole (`rows: all`)
and neither part names `selected_rows`: the rows left out are read with the
rest and not written. So a later change to a row that was left out reads as
a change of the source, although a re-export would hold the same rows; the
record errs towards changed.

What the rule for those rows reads of the crop run is recorded for every
source, in both parts (it decides the image rows as well as the label rows).
On a crop run that is not of the acquisition-hybrid provider (every crop run
made before pixel formats were named) that is: `absent`
`crop_runs/<crop run>/pixel_source_codes` and, when the run stores pixels and
no crop windows, `crop_runs/<crop run>/roi_coordinates_full`; `attributes`
`acquisition_encoder_contract`, `roi_pixel_provider`, `run_manifest`,
`source_crop_compression`, `source_pixels` and
`training_materialization_provider` of the crop run, each with its presence,
and `@row_count` / `@row_shape` of `roi_images` (and of `roi_coordinates_full`
when the run has it): the rule decides on the row count of those arrays
without reading them, so a crop run that gains or loses a row shows as a
change (since the review of PR #714; before, the count was noted only when
the reader refused the run). No array is added to such a source's digest. On a hybrid crop run the label
arrays also hold `pixel_source_codes` and, when the run has fallback rows,
the four row-evidence arrays, and the attributes are the ones the evidence
reads. For a run made from a mask seed the label arrays also hold the seed
run's `seed_reason_code` (`subject_mask_runs/<seed>/seed_reason_code`): the
rows it marks as without named crop pixels are compared with the crop run's. With rows left out the label arrays also hold the mask run's
`source_crop_row_ids`, which pairs its rows with crop rows. An export made
before 2026-12-25 does not carry these entries; its record is still compared
with the source, entry by entry, and reads `unchanged` while the source is.

Labels, per source:

- arrays: the masks first, then every other label array the export read, in
  path order, each in its stored dtype:
  - the masks of the source run, as the copy reads them through `MaskStore`
    (`read: mask_store_dense`): binarised uint8 `(rows, channels, H, W)` in
    the run's own channels, before the projection to the target schema (the
    union of the two eyes is not what is digested; the two eyes are). The
    path names the surface that was read: `<run>/masks_roi`, else
    `<run>/mask_bitpacked`, else `<run>/mask_rle`;
  - `available_channels` of the run;
  - `seed_valid` of a mask seed; `seed_valid` and `edit_applied` of an
    editable run made from one; `target_valid_channels` of a source that is
    itself a merged export;
  - `marked_absent` of a `refined_subject_masks_runs` source that has the
    array (the explicit "this part is absent" marks), whether or not the run
    carries seed validity: the refusal of a marked cell whose mask has pixels
    reads it for every refined source;
  - the row-identity arrays used (`source_refined_row_ids`,
    `source_detect_row_index`: the mask run's, else the crop run's; one that
    was read and set aside for its length is digested too);
  - from the crop run: `bbox_norm_coords`, `crop_bbox_norm_coords`,
    `frame_indices`, `detection_source`;
  - with `--record-source-selection`, the run's own `source_crop_row_ids`
    and `frame_indices`, which must be `0..N-1` and the crop run's frames.
- `absent`: `<run>/masks_roi` when a compact surface was read, and
  `<run>/mask_bitpacked` (or its `masks_packed`) when `mask_rle` was read:
  once the earlier surface is there a re-export reads it; `available_channels`
  (every channel is then available); `target_valid_channels`;
  `marked_absent` of a refined source that has no such array (it is created
  by the first true mark); `seed_valid`
  of a run that carries no seed validity, and for such a run
  `<run>/components/<label>/provenance` of each label that has none; each
  row-identity array a group does not hold; `crop_bbox_norm_coords` (the
  crop run's `bbox_norm_coords` are then written for both), `frame_indices`
  and `detection_source` of the crop run.
- `attributes`:
  - the run's `label_schema_id` and `mask_labels`;
  - the run's `component_review_statuses`, as read, when the approval gate
    ran (a `refined_subject_masks_runs` source without
    `--allow-unapproved-refined`). It is not recorded for a source the gate
    did not run on: there it decides nothing;
  - what decides row validity: for a `subject_mask_runs` source
    `run_semantics`, `method` and `seed_validity_contract` (whether it is a
    mask seed); for a `refined_subject_masks_runs` source `seed_validity`;
    and, for a run that carries no seed validity, `source_subject_mask_method`
    and each component provenance's `source_method` and
    `upstream_component_provenance` (whether it was made from a seed, which
    is refused);
  - a refined source's `marked_absent_contract`, as the run stores it, or
    that it has none. No reader decides anything on it today (which
    components can be marked is the code's own list, and the marks are
    checked against the run's `mask_labels`, which is recorded); it is
    recorded because it is the run's statement of how its marks are to be
    read, so a change of it is reported;
  - only where the options leave the choice to the source: the stage group's
    `latest` and, when it names no run, its `@members` (no run was named);
    the run's `source_crop_run`, then `crop_runs` `latest` and `@members` (no
    crop run was named). With `--record-source-selection` the run's
    `source_crop_run` is recorded even though the run is named: it must name
    the crop run that is read;
  - the root attributes the source's dataset id was resolved from, as far as
    the lookup went: `dataset_id`, else `session_uuid`, then `session_id`,
    else `analysis_metadata` `session_uuid`;
  - when `mask_rle` was read although a `mask_bitpacked` surface is there
    (the store refused it): that surface's `logical_shape` and the shape of
    its `masks_packed`.

Images, per source:

- arrays: `crop_runs/<crop run>/roi_images`, every row, as read.
- `attributes`: the ones above that choose the crop run, and those that
  choose the mask run when the crop run was taken from it. They are recorded
  in both parts: another crop run means other crops and other boxes. The
  mask export reads no pixel-contract attribute of the crop run, so none is
  recorded.

`label_runs` names the mask run first, with its `edit_revision` (set by a
mask Apply in the labelling web app; `null` for a run that has none), then
the crop run, which supplies the boxes. `image_runs` names the crop run.
Which stage a source is read from (`subject_mask_runs` or
`refined_subject_masks_runs`) is an option of the export, not something it
looks for in the source; it is recorded as `source_stage_group`.

The other keys say what the export did with what it read:
`mask_store_encoding` and `mask_storage_surface` (the surface read),
`projection_mode`, `row_validity_rule` (`null` when every row of an
available channel is supervised), `approval_gate_applied`,
`approval_gate_bypassed` (a refined source exported with
`--allow-unapproved-refined`; both are false for a `subject_mask_runs`
source, which has no gate), and `component_review_states`: the review state
of each component of the mask run at export, which is what the gate saw when
it ran. The check command reports a change of these states beside the status.
A changed state is itself a change of the source only where the gate ran,
through the `component_review_statuses` attribute.

`--record-source-selection` still writes
`training_export.source_training_selection_digests` and the receipt, under the
same conditions and with the same content as before `source_run_digests`
existed: the selections are equal. The receipt file is not byte-identical
between two exports of the same sources, and never was: it carries its own
`created_at_utc`, so its bytes and `training_export.selection_receipt.sha256`
differ from one export to the next. That digest
(`palette.training_selection_sha256.v2`) is a separate record with its own
reader (promptable-model registration), taken before and after the copy.
`source_run_digests` is written beside it, by every export.

Absent marks. A marked cell is exported as a supervised, empty mask, so the
marks are label values like `seed_valid` and `edit_applied`, and they are
digested whenever the array exists. A run that has never been marked has no
`marked_absent` array, and the record says so (`absent`); the first true mark
creates the array, which shows as a path that was absent and is there now. A
mark that is set and then withdrawn leaves the array in place, all false, and
this record tells that from no array: an export made before the first mark
reads `labels_changed` afterwards, although a re-export would hold the same
masks and the same validity. That is deliberate, and it is not how the
selection digest of `--record-source-selection` behaves
(`palette.training_selection_sha256.v2` hashes `marked_absent` only when a
selected row holds a true mark, so that a run without a true mark keeps the
digest it had before the mark existed). The two records answer different
questions: the selection digest names a training selection; this record says
whether what the export read is still what the source holds. The masks of
marked cells are read twice by the export (once by the refusal, once by the
copy); the digest is of the copy's read.

A compact source that is later materialised to dense. When the export read
`mask_bitpacked` or `mask_rle`, it recorded `<run>/masks_roi` as absent. If
dense `masks_roi` is written into that run afterwards, with exactly the same
masks, the check reports the source as `labels_changed`: the path recorded
absent exists now. The digest of the masks is still the recorded one, and the
report carries the note `masks are now read from <run>/masks_roi`. This is
deliberate and errs towards changed: a re-export would read the dense surface
and record another surface and encoding (`source_mask_storage_surface`,
`source_mask_store_encoding`), so it would not be the same export, although
its masks would be. The record mechanism on its own treats another surface
with the same masks as a note and not a change; it is the `absent` entry the
mask export writes that makes it a change. No mask export reads `unchanged`
in that situation.

### Checking the sources of an export

```bash
scripts/py -m fisheye.utils.check_training_export_source_digests \
  --export /nvme1/datasets/detect/detect_build_merged.zarr
```

It opens the export and every source store read-only (the annotation store
too, for a source that names one), opens no registry and writes nothing. It
prints one line per source (`unchanged`, `labels_changed`,
`images_changed`, `labels_and_images_changed`, `source_store_missing`,
`source_run_missing`) with the reasons in plain words, and a total. `--json`
prints one JSON document; per part it keeps the three kinds of difference
apart (`array_differences`, `absent_now_present`, `attribute_differences`),
and for the labels of a keypoint source a fourth,
`mask_derivation_differences`, with the source's `mask_derivation` (the
recorded status, the status now, and the currency check's own report).

A part (labels or images) of a source is `unchanged` only when all three hold:

1. every recorded array re-reads, at the recorded rows, to the recorded
   digest (same dtype, same shape, same values);
2. no path recorded as `absent` exists now;
3. every recorded attribute has the presence and the value it had.

For the labels of a keypoint source that records `mask_derivation_status` a
fourth must hold: the mask-derivation check, run again on
`mask_derivation_checked_run` as the source is now, gives the recorded
answer. It is the same read-only function the export calls
(`check_mask_derivation`): for a mask-derived version it reads the sealed
derivation masks and the editable mask runs again, in the derivation
channels; for any other run it reads one attribute. The reason says what a
re-export would do:

- the version is outdated or unverifiable now (a mask its labels were
  derived from was corrected after the export, or its sealed or editable
  masks can no longer be found): `labels_changed`, with the refusal a
  re-export would raise, which names the rows, frames and channels;
- the answer is another one that passes (a run that was not mask-derived is
  a current version now, or the reverse): `labels_changed`; a re-export
  would pass the check with that other answer;
- the run the check ran on is gone: `labels_changed`;
- a correction to a channel the labels were not derived from, or pixels put
  back as they were: the check still says `current`, and nothing is
  reported;
- a version whose corrected rows were re-approved is `current`: a re-export
  passes and reads the same labels, so the source is `unchanged`, and the
  re-approved rows and channels are said in a note. The note does not say
  whether the masks were corrected before or after the export; that is not
  recorded.

A record written before the export recorded the check's attributes is still
checked, and the check is run again for it too. For a recorded
`not_applicable` that is the whole question, and the source can be
`unchanged`. For a recorded `current` such a record cannot show whether the
version still names the masks it named at export, so the source is reported
`labels_changed` with that reason, never `unchanged`.

A source that can no longer be read is a change, not a failure of the
command. Whatever goes wrong while a recorded array is re-read is listed
under `array_differences` with the error in words, in the lines and in
`--json`, and the command goes on to the other parts and sources:

- masks that no longer decode (`<run>/<surface>: the run's masks can no
  longer be decoded (<error>)`): run lengths of a `mask_rle` component that do
  not add up to the mask, a component, `counts` or `indptr` that is gone or
  too short, a chunk of any surface that does not decompress;
- a mask run that cannot be opened (`the run's masks cannot be read
  (<error>)`): no readable surface, a stale `mask_rle`, shape attributes that
  do not parse;
- any other recorded array whose chunk does not decompress or whose metadata
  does not parse (`the array can no longer be read (<error>)`);
- a chunk that is simply missing reads as the array's fill value, so it
  shows as a digest difference (for `mask_rle` run lengths, as masks that no
  longer decode).

A path recorded `absent` that is there but cannot be read, or that lies under
a group that cannot be read, counts as present; an attribute of a node that
cannot be read counts as differing. A recorded run whose own metadata cannot
be read is reported as `source_run_missing` with the reason, as an unreadable
store root is reported as `source_store_missing`. The digest of a part with
an unreadable array is not given (`sha256_now` is null). Only running out of
memory is raised.

`unchanged` therefore means: what this export read from the source, the
source still gives. It does not mean the source is untouched, and it does not
cover:

- content the exporter never looked at: other arrays, groups and runs, and
  attributes that are not in the recorded list (for boxes, for example, the
  chunking of the image arrays, which only sets the export's chunking, and a
  decision run's timestamps);
- rows of per-row arrays that were not exported. For boxes these are the
  frames without a box in a source that has neither a decision run nor the
  frame-review contract: such frames can change or be appended and the
  source still reads `unchanged` (a re-export would not read them either,
  except that it refuses a source whose gray and RGB frame counts differ).
  For keypoints these are the keypoints, boxes, lineage values and crops of
  rows the row gate left out; the arrays that decide the rows are digested
  whole, so a row that would newly pass or fail the gate does show;
- a path that exists but is not what was looked for (a group where an array
  was looked for);
- edits made while the export was running. The box export compares its boxes
  and its frame plan before and after copying a source and refuses if they
  moved; the other arrays are read once. The keypoint export does not
  refuse; it records `arrays_reread_with_other_values` for an array it read
  twice with differing values, and reads every other array once. The mask
  export reads every array once and compares nothing, except that with
  `--record-source-selection` it takes the selection digest before and after
  the copy and refuses if they differ;
- anything that is not in the source: the manifest (its sha256 is in
  `training_export.manifest_sha256`), the options given, the exporter's code
  and its registry of image recipes.

For keypoint exports it also does not cover:

- a refined run that the row gate switched the labels to and that is itself
  a mask-derived version: the mask-derivation check is run, at export and
  here, only on the run resolved before the row gate (above);
- the mask derivation of a materialized or recovered source: the merged
  export runs the mask-derivation check for the legacy kind only, so those
  records carry no `mask_derivation_status` and nothing is run again for
  them;
- the raw run's success array when the rows were taken from a refined run
  (`refined_usable`). It decides nothing in the export; only a count in the
  sidecar manifest and summary is taken from it. The raw run is not among
  the recorded runs then either: a re-export still needs it to be there with
  the crop run's row count, and refuses otherwise. Its removal is reported
  (the mask-derivation check ran on it and cannot be run again); a change of
  its row count is not;
- the checks a materialized or recovered run must pass before it is exported
  at all, beyond the attributes listed above: its run-completion attributes,
  the presence and row counts of the runs it is bound to, the
  `raw_video/original_frame_indices` and source image array it is validated
  against, and the content digests pinned in the manifest. A change there
  makes a re-export refuse; it does not change what an export holds;
- for a crop run of the acquisition-hybrid provider, the further evidence
  its pixel contract is resolved from (the run's strict contract and its
  per-row pixel-source kinds); only the six attributes listed above are
  recorded;
- a row-identity array (`source_refined_row_ids`, `source_detect_row_index`)
  that could not be read at all: it is treated as missing and neither
  digested nor recorded as absent;
- the chunking of the source `roi_images`, which only sets the chunking of
  an export in the legacy storage layout.

For mask exports it also does not cover:

- the stored mask value. Masks are digested as `MaskStore` returns them
  (binarised), so a stored 1 rewritten as 255 is not a change; nor is the
  same compact surface re-encoded to the same masks (masks written to another
  surface of the run are a different matter: see "A compact source that is
  later materialised to dense" above);
- other runs of the same store. Every row of the run that was read is
  covered (there are no rows that were not exported), but a run that was not
  read is not: another mask run, the raw run a refined run was made from, a
  seed run that an editable run was made from, another crop run;
- what `MaskStore` reads to decode a compact surface (its shape attributes,
  the `mask_rle_stale` flag, the component groups). These are not recorded
  one by one: the check reads the masks through the same reader, so a change
  that alters the decoded masks or makes them unreadable shows as a label
  change, and one that does neither does not show;
- the pixel contract of the crop run (`roi_pixel_contract` and the like):
  the mask export does not read it, so a crop run whose pixels are
  reinterpreted without being rewritten reads `unchanged`;
- the review state of a source the approval gate did not run on. It is
  reported beside the status (`component_review_states`) and is not a change;
- whether a crop run requested with `--crop-run` is still the run's own
  (`source_crop_run` is then not read), and whether the mask run and the
  crop run still agree in anything but their row count;
- for an export with `--record-source-selection`, what only the selection
  digest reads (the splits, and the run's arrays through its own reader);
  check that record with promptable-model registration;
- the registry. A dataset id taken from the registry (`--registry`) is in
  the record as `dataset_id`, and a source re-registered under another id
  reads `unchanged`.

The check errs towards `changed`: a path recorded absent that exists now, or
a recorded attribute that differs, is reported even where a re-export would
come out the same (RGB images that appear without an image transform, for
example). The part named can be the cautious one too: for boxes, RGB images
added to a source of a gray-only export, or root `height`/`width` removed,
are reported as `labels_changed` (either can carry the transform that places
the boxes), and `fps`, `source_pixels` or `applied_range_semantics` added are
reported as `images_changed`. For keypoints: a refined run added under the refined parent is
reported through `@members` even when it is bound to another raw run and
would not be a candidate; the keypoints of a box-only row are digested
although the export writes zeros for them; and an edit to a row-identity
array that was set aside for its length is reported although only a change
of its length would matter. For masks: `component_review_statuses` is
compared whole, so a review that is re-stamped with the same state (another
reviewer or time) is reported although a re-export would pass the gate; a
pixel of one eye that lies under the other eye is reported although a union
export would come out the same; dense `masks_roi` materialised beside a
compact surface with the same masks is reported as `labels_changed`, because
a re-export reads the dense surface and records it; a `marked_absent` array
that appears all false (a mark set and withdrawn), a mark on a run without
seed validity, and a changed `marked_absent_contract` are reported although
a re-export would hold the same masks and validity; and for a source without
a root
`dataset_id` whose id came from the registry, a changed root `session_uuid`
or `session_id` is reported although the registry decides. A changed edit
revision is reported beside the status and is not itself a change; an
unchanged revision proves nothing.

Exit codes:

- `0`: every source is unchanged, in the sense above;
- `1`: at least one source changed or is missing;
- `2`: the export carries no record (it predates the record, so nothing can be
  said), the record is malformed, or the export cannot be opened.

## Model Export CLI Choice

Use `fisheye.training.export_detection` as the default export CLI for trained detect runs.

- `export_detection` (preferred):
  - resolves run artifacts (`weights`, report, manifest) from a run directory
  - exports ONNX and/or TensorRT
  - embeds lightweight ONNX `metadata_props` (`run_id`, `set_id`, `manifest_sha256`, `system_hostname`, `torch_version`, `cuda_version`, `exported_at_utc`)
  - supports registry updates via `--log-registry --registry ...`

- `export_onnx` (low-level/manual):
  - direct ONNX export from weights (or `--run-dir`)
  - optional metadata embedding via `--meta-run-id`, `--meta-set-id`, `--meta-manifest-sha256`
  - useful for manual debugging or custom export experiments
  - does **not** write export rows to the training registry

Example (preferred, TRT + registry logging):

```bash
scripts/py -m fisheye.training.export_detection \
  /nvme1/models/detect/<set_id>/<run_id> \
  --export-trt \
  --log-registry \
  --registry /nvme1/palette_registry.sqlite
```

Artifact note:
- TensorRT manifest uses `<run_id>_<precision>.tensorrt.manifest.json`.
- TensorRT manifest `build_env` includes export host/device context (hostname, TensorRT version, torch/cuda versions, plus parsed `trtexec` device details when available: selected device name/id/UUID, compute capability, SMs, memory).
