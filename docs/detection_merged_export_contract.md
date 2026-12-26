# Detection Merged Export Contract
<!-- contract-meta
version: 5
status: active
implementation: implemented
last_verified: 2026-12-24
-->

Purpose: define the current contract for exporting one merged detection-training
Zarr per training set while preserving source traceability and using the same
canonical refined-detection label surface as normal per-recording training
Zarrs.

## Scope

- Output a single merged Zarr for detection training.
- Preserve source traceability for each exported sample.
- Persist deterministic split membership in the exported Zarr.
- Use `refined_detect_runs/<run>/instances` as the only forward detection-label
  surface.

## Non-Goals

- Replacing registry/manifest workflow.
- Supporting pose/segmentation labels in this exporter version.
- Rewriting existing source Zarr layout.
- Forward-writing `crop_runs` detection-label mirrors in merged exports.

## Compatibility Position

Current readers should prefer:

- `raw_video/images_ds` or `raw_video/images_ds_rgb`
- `refined_detect_runs/<run>/instances/bbox_norm_coords`
- `refined_detect_runs/<run>/instances/frame_indices`
- `refined_detect_runs/<run>/instances/source_kind_codes`
- `refined_detect_runs/<run>/instances/manual_edit_flags`

Legacy readers may still support crop-only training archives, but new merged
exports must not depend on `crop_runs/<run>/bbox_norm_coords` as the label
authority. `crop_runs` remains a materialized image/support concept for older
and per-recording stores, not the merged-export contract.

## Output Layout

```text
<merged>.zarr/
  raw_video/
    images_ds                  (F, H, W) uint8
    images_ds_rgb              (F, H, W, 3) uint8   # optional
    attrs:
      downsample_formats       ["gray"] or ["gray","rgb"]
      downsampled_resolution   [H, W]
      fps                      float (optional if mixed sources)

  refined_detect_runs/
    attrs:
      latest                   "<run_id>"
    <run_id>/
      attrs:
        curated_primary_surface "instances"
        refined_storage_semantics "sparse_instances_v1"
        interpolation_enabled  false
        interpolation_policy   "forbidden_for_merged_training_export"
      instances/
        refined_row_ids        (N,) int64
        frame_indices          (N,) int32           # sorted merged frame identity
        frame_offsets          (F+1,) int64          # zero/one/many instance lookup
        frame_counts           (F,) int32
        bbox_img_xyxy          (N, 4) float64
        bbox_norm_coords       (N, 4) float64       # normalized [cx, cy, w, h]
        source_kind_codes      (N,) int8            # raw_detect/manual only for new exports
        manual_edit_flags      (N,) bool
        source_detect_row_index (N,) int32
        reason_bytes           (N, width) uint8

  detection_training_supervision/
    label_state_codes          (F,) uint8           # 1 positive, 2 negative
    reason_codes               (F,) uint16

  splits/
    train_indices              (Nt,) int64
    val_indices                (Nv,) int64
    test_indices               (Ntest,) int64        # optional
    attrs:
      split_mode               "fixed_indices"
      train_ratio              float                 # global_random only
      val_ratio                float                 # global_random only
      test_ratio               float or null         # global_random only
      seed                     int                   # global_random only
      strategy                 "global_random" or "by_recording"
      recording_rule           "recording_dir_of_zarr_folder_v1"   # by_recording only
      created_at_utc           ISO-8601

  source_index/
    source_dataset_idx         (F,) int32
    source_frame_idx           (F,) int64
    source_instance_dataset_idx (N,) int32
    source_roi_idx             (N,) int64
    source_refined_row_ids     (N,) int64
    source_detect_row_index    (N,) int32
    source_dataset_id          (M,) UTF-8 string
    source_zarr_path           (M,) UTF-8 string
    source_image_transform_kind (M,) UTF-8 string    # v5: "v1", a recipe id, or "undeclared_same_aspect"
    source_image_transform_json (M,) UTF-8 string    # v5: canonical JSON of the source's transform; "" if undeclared
    source_image_aspect_changed (M,) bool            # v5: declared v1 direct_resize that stretched the frame
    source_frame_shape_hw      (M, 2) int64          # v5: the source frame [H, W]
    attrs:
      mapping_version          3                     # 2 before contract v5
      source_count             M
      source_axis_arrays       [...]                 # v5

  attrs:
    zarr_purpose               "training"
    total_frames               F
    width                      W
    height                     H
    training_export            {...}
```

## Root `training_export` Attr Contract

Required keys:

- `schema_version`: `"2.0.0"`
- `task`: `"detect"`
- `set_id`: training set id string
- `set_name`: string
- `set_version`: int
- `source_type_requested`: string
- `source_type_resolved`: `"refined"`
- `canonical_label_path`: `refined_detect_runs/<run>/instances`
- `sample_axis`: `"frame"`
- `zero_instance_frame_semantics`: `"explicit_reviewed_negative"`
- `total_supervised_frames`: integer `F`
- `total_instances`: integer `N`
- `positive_frame_count` and `negative_frame_count`: integers summing to `F`
- `source_frame_decisions`: exact source decision paths and content digests
- `interpolation_policy`: `"forbidden_for_merged_training_export"`
- `input_format`: `"gray"` or `"rgb"` or `"both"`
- `include_rgb`: bool
- `created_at_utc`: ISO-8601 UTC
- `manifest_path`: path string if available
- `manifest_sha256`: sha256 hex if available
- `query_filter`: JSON object
- `invocation`: JSON object
- `source_dataset_ids`: list[str]
- `source_zarr_paths`: list[str]
- `merged_export_contract_version`: `5` (absent on exports made before v5)
- `bbox_coordinate_space`: `"stored_image_normalized_cxcywh"` (v5)
- `source_image_transform_kinds`: list[str], one per source (v5)
- `source_image_aspect_changed`: list[bool], one per source (v5)
- `split`: how the stored splits were made; see "Splits" below. For the
  default split: `train_ratio`, `val_ratio`, `test_ratio` (null when there is
  no test split), `seed`, and `strategy = "global_random"`.
- `source_run_digests`: what the export read from each source store, recorded
  as it was read: per part a digest of the arrays read, the paths looked for
  and not found, and the attributes read
  (`palette.training_export_source_run_digests.v1`; see "What a Merged Export
  Records About Its Sources" in `docs/training_data_workflow.md`, which also
  says what the check built on it does and does not cover). Added without a
  contract version bump; absent on exports made before it was added, and
  never added to them.
- `box_sources`: present only when the source manifest names its box run
  (`datasets[].box_source`, written by `prepare_detect_training
  --refined-run`). `palette.detect_training_box_sources` version 1:
  `sources`, one entry per source in source order, each `source_index`,
  `dataset_id` and the manifest's box-source record (the refined run, the
  review it was admitted on, the digests of its review status, acceptance
  receipt, frame decisions and boxes, `boxes_bound_to_approval`, and the rule
  that placed the boxes when a tool did). `boxes_bound_to_approval` is
  `compared_with_boxes_at_acceptance` when the boxes equal the digest the
  acceptance recorded (in the status of a review-basis run, or in the run's
  `detect_review_box_binding` made at acceptance), and
  `compared_with_boxes_bound_from_crop_run_evidence` when they equal a
  binding added later on the proof of a crop run cut from that review; the
  record's `box_binding` then cites the crop run. A session-reviewed run with
  no binding is not exported. The box digest covers the instance
  `frame_indices` and `bbox_norm_coords` (as `<i8` and `<f4`, in row order);
  reviewed-negative frames are covered by the frame-decision digest. Added
  without a contract version bump; a manifest without the record gives an
  export without the key, unchanged in every other respect.

## Splits

The export stores its splits as frame indices in `splits/` and the trainer
reads them as they are (`train_indices` and `val_indices`; it never reads
`test_indices`). `training_export.split` and the `splits` attrs record how
they were made. There are two strategies.

`global_random` (the default; `--split` and `--seed`). The frames of every
source are shuffled together with `seed` and cut by the ratios. Frames of one
recording, the same fish in the same dish, land in train and in val, so a
validation number from such a split says how well the model does on frames
like the ones it trained on, not on a recording it has not seen.

`by_recording` (`--split-strategy by_recording --val-recording NAME
[--val-recording NAME ...] [--test-recording NAME ...]`, added 2026-12-24).
Every frame of a source goes to the split named for its recording, and every
other recording to train. Reviewed-negative frames are frames of their source
and go with it. The rule and the recording identity are the merged mask
export's (`fisheye.shared.training_zarr_helpers.split_by_recording`, used by
`export_subject_mask_training_zarr` since 2026-12-23); the two exporters
share one implementation.

- A source's recording is the folder that holds its `zarr` folder:
  `<recording>/zarr/<store>.zarr` (`recording_rule =
  "recording_dir_of_zarr_folder_v1"`). A source at any other path is refused.
  Several sources under one recording folder are one recording.
- The operator names the recordings. No ratio and no seed makes the split:
  `--split` is refused, and `--seed` plays no part in it (it is still written
  to the training config's `random_seed`, as before). The same sources and
  the same names always give the same split. Ratios are therefore applied
  neither by recording count nor by frame count; choose the val recordings
  from the frame counts the record and a `--dry-run` list.
- At least one val recording is required, because the detection trainer
  validates on val. Test recordings are optional. (The mask export requires a
  test recording instead.)
- Refused, before the destination is touched: no val recording; a named
  recording that no source belongs to; a recording named for both val and
  test; a name given twice; a request that leaves no recording in train (for
  example two recordings with one named for val and the other for test); a
  named split whose recordings have no supervised frame; a source outside the
  recording layout.
- Within a split the indices are in source order, not shuffled. The trainer
  shuffles them.

A by-recording export records, in `training_export.split` (the same keys the
mask export writes, plus `recording_frame_counts`):

```json
{
  "strategy": "by_recording",
  "recording_rule": "recording_dir_of_zarr_folder_v1",
  "train_recordings": ["recA", "recC"],
  "val_recordings": ["recB", "recD"],
  "test_recordings": ["recE"],
  "source_recordings": ["recA", "recB", "recC", "recD", "recE"],
  "source_splits": ["train", "val", "train", "val", "test"],
  "recording_frame_counts": {
    "train": {"recA": 6, "recC": 5},
    "val": {"recB": 4, "recD": 3},
    "test": {"recE": 7}
  }
}
```

`source_recordings` and `source_splits` have one entry per source, in the
order of `source_index/source_zarr_path`. `recording_frame_counts` gives, per
split, the frames each of its recordings contributes (positive and reviewed
negative). The record carries no ratio and no seed. The `splits` attrs carry
`split_mode`, `strategy = "by_recording"`, `recording_rule` and
`created_at_utc`. The merged manifest (`merged_export.split`) and the summary
JSON carry the same record, and the generated training config's dataset entry
has no `split` ratios.

Contract version: a by-recording export declares the same
`merged_export_contract_version` (5) and `source_index` `mapping_version` (3)
as any other export. No version was added: `strategy` was already a recorded
field of both `training_export.split` and the `splits` attrs, and it is what
tells the two kinds apart. An export made with the default split is unchanged,
including the arguments its invocation records.

## Box Space and Source Image Transforms (v5)

Design: `docs/design/2026-12-09-training-image-letterbox/README.md`, section 4.

A per-recording training Zarr stores boxes normalised to the **source frame**
(`bbox_norm_reference_space = source_image`). The trainer reads the merged
`bbox_norm_coords` as normalised to the **stored image** (`images_ds`). The
two are the same numbers only when the stored image is an unpadded resize of
the source frame. Version 5 makes the export do that mapping:

- It reads each source's transform from `raw_video.attrs.downsample_transform`
  and `raw_video/images_ds{,_rgb}.attrs.source_to_stored_transform`. Every
  recorded copy must agree and pass `validate_training_image_transform`; its
  `stored_shape_hw` must equal the source's stored images, and its
  `source_shape_hw` must equal the recorded source frame size. Frame-size
  evidence is `raw_video/images_full`, `raw_video.attrs.original_resolution`
  ([height, width]) and root `height`/`width`; every one present must agree.
- A v2 recipe must be proven (`require_proven_training_image_recipe`): it has
  reproduced a fixture made by its producer. Until then the export refuses
  the source before the destination exists, and the validator refuses a merged
  set that records it. `rig_detector_letterbox_v1` is proven since 2026-12-20
  against Orange's fixture (agent-contracts 0f2a70ac,
  `orange-palette/rig_detector_letterbox_v1/`).
- A source that records no transform is accepted only when its recorded source
  frame has the stored image's aspect ratio (`undeclared_same_aspect`,
  `direct_resize_preserves_aspect`, exact in integers). A source with no
  transform and no recorded frame size is refused, as is one whose aspect
  differs (for example a square frame stored as 768x1280), and one whose only
  evidence is root `height`/`width` equal to the stored size, which cannot tell
  a resize from a stretch.
- Before any box is moved (any non-identity transform), the source's bbox parent
  group must declare `bbox_norm_reference_space = source_image` with
  `bbox_norm_reference_width`/`height` equal to the source frame. Boxes
  declared in any other space are refused, never remapped.
- A declared v1 `direct_resize` that changes the aspect ratio is exported (its
  boxes are correct in the stretched image) and flagged in
  `source_index/source_image_aspect_changed` and
  `training_export.source_image_aspect_changed`; the validator recomputes the
  flag. No rig detector sees a stretched image.
- Boxes are written normalised to the stored image with `source_to_stored_boxes`.
  For an unpadded v1 resize and for `undeclared_same_aspect` sources the boxes
  are copied verbatim (the mapping is checked to be an identity), so every set
  that could be exported before v5 exports the same box bytes.
- A registered v2 recipe (for example `rig_detector_letterbox_v1`) always moves
  boxes: its sampling has no half-pixel offset, so a source position `u`
  appears at `u / factor + pad + 0.5 - 0.5 / factor`. The export never does
  its own box arithmetic.
- All sources must have one stored size; mixed transforms are allowed because
  each is recorded in `source_index`.
- The trainer is unchanged.

Merged Zarrs written before v5 carry no `merged_export_contract_version`; the
validator leaves them as they are. Their boxes were copied verbatim, which v5
also does for every kind of source that existed before it.

## Invariants

- Frame/sample-aligned arrays share first dimension `F`:
  - `raw_video/images_ds` or `raw_video/images_ds_rgb`
  - `detection_training_supervision/label_state_codes`
  - `detection_training_supervision/reason_codes`
  - `source_index/source_dataset_idx`
  - `source_index/source_frame_idx`
- Instance-aligned arrays share first dimension `N`:
  - `refined_detect_runs/<run>/instances/bbox_norm_coords`
  - `refined_detect_runs/<run>/instances/frame_indices`
  - `refined_detect_runs/<run>/instances/source_kind_codes`
  - `refined_detect_runs/<run>/instances/manual_edit_flags`
  - `source_index/source_instance_dataset_idx`
  - `source_index/source_roi_idx`
  - `source_index/source_refined_row_ids`
  - `source_index/source_detect_row_index`
- `instances/frame_indices` is sorted, lies in `[0, F)`, and may repeat.
- `instances/frame_offsets` has shape `F+1`, starts at zero, ends at `N`,
  and its differences exactly equal `instances/frame_counts`.
- A positive supervision frame has one or more instances; a negative frame has
  none. A frame must never be both positive and negative.
- `train_indices`, `val_indices`, and `test_indices` are disjoint.
- Union of split indices equals `{0..F-1}`. Splits are therefore by image, not
  by instance row.
- `source_dataset_idx[i]` is within `[0, M-1]`.
- `source_frame_idx[f]` is the original frame index for merged sample `f`.
- `source_roi_idx[i]` is the source-local instance row index before merge.
- `source_refined_row_ids[i]` is the stable refined-detection row identity
  when available, or `-1` for legacy/unmapped rows.
- `source_detect_row_index[i]` is the raw detect row lineage when available,
  or `-1` for rows without raw-detect backing.
- New merged exports must not contain `source_kind_codes == interpolated`.

## Interpolation Policy

Current refined-detection training data is sparse and final-state based.
Interpolation is not allowed in new merged exports.

If a source dataset contains legacy interpolated rows, the exporter must fail
closed by default with a clear error. The caller should review, migrate, or
exclude those rows before creating a new merged artifact. Reader fallback for
old archives may remain, but forward exports must stay interpolation-free.

## Determinism Rules

Given identical ordered input dataset list, identical filtering rules, and
either identical seed and split ratios (`global_random`) or identical named
val and test recordings (`by_recording`):

- Exported sample order is deterministic.
- Split indices are deterministic.
- Source-index lineage is deterministic.
- Metadata hashes are stable except explicit time fields.

## CLI Contract

- `--merge`
- `--out-zarr <path>`
- `--split 0.8/0.2` or `--split 0.8/0.1/0.1`
- `--seed 42`
- `--split-strategy global_random|by_recording` (default `global_random`)
- `--val-recording NAME` and `--test-recording NAME` (repeatable; only with
  `--split-strategy by_recording`)
- `--include-rgb`
- `--registry <path>` optional

Behavior:

- Default mode writes gray only.
- The merged training config should use `source_type: refined`, regardless of
  the historical source type used to build the input manifest.
- If RGB export is requested and any source lacks RGB downsample arrays, fail
  fast.
- `--split` writes fixed index arrays in `splits/`.
- `--split-strategy by_recording` writes the same arrays from the named
  recordings; it refuses `--split`, and needs `--merge`.
- `--dry-run` with `--split-strategy by_recording` checks the request and
  prints the frames each recording would give its split.
- The exporter takes each source's boxes from the array its manifest names
  and reads no review status of its own. When a manifest names its box run
  (`box_source_selection`, and a `box_source` record on each dataset), every
  named run is admitted again from its source store
  (`fisheye.shared.zarr.detect_training_box_source`). The export, and
  `--dry-run`, are refused unless the run is still a complete,
  selector-ineligible training candidate, approved for training, bound to an
  unchanged acceptance receipt and frame-decision run, with a box table that
  passes the reviewed-table checks, and the result equals the manifest's
  record, including its box digest. The manifest must agree with itself: the
  selection names the run of every record, each dataset names that run's box
  array and label group and no `crop_run`, and a record is carried by every
  dataset or by none. A manifest with neither the selection nor a record is
  exported as before. The per-dataset copy mode (no `--merge`) refuses a
  manifest that carries a record: only the merged export checks and records
  it.
- What the admission shows about the boxes is what `boxes_bound_to_approval`
  says, and no more: a binding added on crop-run evidence shows the boxes are
  the ones the crops were cut from and that the store recorded no save of the
  run after its approval, not that no box changed between the approval and
  the crop step (a box changed by writing the array directly leaves no
  record); and no binding is signed (maintainer's decision
  of 2026-12-24, "The box binding" in `docs/training_data_workflow.md`).

## Validation Checklist

- Validate all input datasets have required arrays for their manifest-selected
  source path.
- Validate output has canonical `refined_detect_runs/<run>/instances`.
- Validate no interpolated source-kind rows are present.
- Validate the frame and instance axes independently, including exact
  `frame_offsets`/`frame_counts`/`frame_indices` agreement.
- When a source has a bound frame-decision run, reject unresolved frames,
  positive/negative collisions, or review state that changes during export.
- Validate bbox coordinates are finite and in normalized range rules already
  used by preflight.
- Validate split coverage/disjointness.
- For a split by recording (`training_export.split.strategy` or the `splits`
  attr `strategy` is `by_recording`; the two must agree): each source's
  recorded recording is what the recording rule gives for its
  `source_index/source_zarr_path`; no recording is in two splits; the recorded
  recordings of each split are the ones the per-source splits give; each
  stored split holds exactly the frames of the sources assigned to it (with
  the coverage check above: every frame once); `recording_frame_counts`
  equals the counts from `source_index/source_dataset_idx`; train and val
  each hold a recording.
- Validate source-index lookup integrity.
- v5: validate `bbox_coordinate_space`, one transform record per source, each
  recorded transform well formed and matching the stored image and the
  recorded source frame, every v2 recipe proven, each aspect_changed flag
  equal to its recomputed value, and each undeclared source of matching aspect.
- Write a summary JSON next to output with counts:
  - total samples
  - total instances and positive/negative frame counts
  - per-source dataset counts
  - source-kind counts
  - manual-edited counts when available
  - split counts

## Registry Integration

When `--registry` is provided:

- Upsert merged dataset row into `datasets` with `zarr_purpose="training"`.
- Upsert provenance/context if available from dominant or homogeneous source
  metadata.
- Add `training_sets.dataset_ids_json` linkage to include merged dataset id.
- Persist invocation metadata in `training_sets.invocation_json`.
