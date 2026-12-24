# Training Crop Materialization Providers

Date: 2026-08-05; implementation checkpoint updated 2026-08-06

Status: implemented selector-ineligible composed publication contract;
production registration and keypoint/mask review-run activation remain gated
by an end-to-end Batman training canary.

## Decision

A materialized training crop is defined by its logical arrays, pixel contract,
geometry binding, and stable row identity. It is not defined by how its pixels
were obtained.

Palette supports three first-class pixel-materialization providers:

1. `source_video_pynvvc_luma` decodes the authoritative source video with the
   canonical PyNvVideoCodec luma contract and crops the requested rows.
2. `verified_flat_roi_cache` verifies an exact flat-cache manifest, source
   crop binding, shape, pixel contract, and payload SHA-256 before copying its
   rows.
3. `sampled_training_images_full` crops the reviewed positive instances from
   the training Zarr's own lossless `raw_video/images_full` surface. It binds
   the compact sampled-frame axis, sparse acquisition-frame mapping, stable
   `instance_key`, and complete frame-decision digest without pretending that
   an external crop-v2 row already exists.

The cache provider is an optimization. It is not an authority, and it is not a
required input. New training Zarrs may be built directly from source videos
without ever creating a flat cache.

All providers produce a self-contained `crop_runs/<run>/roi_images` array.
After successful materialization, readers and training jobs do not need the
source cache or source video to read those pixels. The selected provider and
its exact inputs remain recorded as provenance.

## Shared Output Contract

Every output written by either provider has:

- `zarr_purpose = "training"` on the destination archive;
- `crop_storage_mode = "materialized"`;
- dense `uint8` `roi_images` with the canonical crop ROI layout;
- exact geometry and lineage arrays for the selected source observations;
- stable `instance_key` values when the source crop contract provides them;
- `source_crop_row_ids` for providers backed by an external crop-v2 authority;
- `source_frame_indices` binding crop rows to source acquisition frames;
- `training_materialization_schema =
  "palette.training_crop_materialization.v1"`;
- `training_materialization_provider` equal to one of the three exact provider
  identifiers above;
- the canonical Orange mono PyNvVideoCodec-luma pixel contract where the
  provider's pixels are named (for acquisition crop-video runs, see the rule
  below);
- `stage_selector_eligible = false` until the enclosing training publication
  passes validation and is activated explicitly.

### Pixel contract and compression of acquisition crop-video runs (2026-12-23)

The maintainer's decision (2026-12-23): "I need to also make it so we can
include compressed datastreams as valid training stores, I can't afford to not
have them because lossless crops are extremely expensive to store. So long as
the compression is part of the provenance, we need it to be able to be used for
seeding, training models, etc."

So the pixel contract name describes the pixel representation (PyNvVC luma,
the Y plane, full-range mono8 from the acquisition crop video), and the
compression is separate provenance that is always recorded and carried. This
reverses the first version of this rule (#643), which named lossless runs only.

A run of the `sampled_acquisition_crop_video_hybrid` provider (the
`training_store` chain's `publish_crops` step) is named
`orange_mono_pynvvc_luma_uint8_v1` when every row came from the crop video and
the crop video's compression is an admitted rule
(`fisheye.shared.orange_crop_compression`): the frozen lossless GOP-1 encoder
(`palette.orange_crop_lossless.v1`) or constant QP
(`palette.orange_crop_cqp_gop1.v1`: HEVC, profile `external_crop_hevc_cqp_gop1`,
tuning `hq`, QP 1 to 51, resolved GOP 1). The rest of the evidence is as
before: a PyNvVC luma `decode_backend`, range `0_255`, source pixels
`orange.crop.mono8.v1`, all-row byte verification, the v1 code map,
`pixel_source_codes` all 0, and `source_pixels` naming the same compression
(`lossless_...` or `cqp_acquisition_crop_or_explicit_full_frame_fallback`).

Every run of the writer records its compression in `source_crop_compression`,
the attribute and shape the acquisition crop-video exports already use: the
`classify_crop_summary` record (`rule`, `tuning`, `lossless`, and for constant
QP `profile_name` and `qp`) plus the recorder summary's path and SHA-256. Runs
that meet the rule also carry `roi_pixel_contract` and
`roi_pixel_contract_name`. Runs written before 2026-12-23 resolve to the same
name, and to the same compression, from the encoder contract they already
hold, without being rewritten.

Read the compression with `crop_run_source_compression(crop_group)` (in
`fisheye.shared.orange_crop_compression`). It returns `kind` (`lossless`,
`constant_qp`, or `unknown` when the run records nothing), the rule, codec,
profile, tuning, QP and resolved GOP where recorded. New consumers should use
`crop_run_pixel_source(crop_group, run_id=...)` (in
`fisheye.shared.zarr.crop_consumer`), which returns the contract and the
compression together and withholds the contract when the compression is not
recorded or not admitted. `authoritative_crop_roi_pixel_contract` keeps its
behaviour for existing callers.

A run with any full-frame fallback row is unnamed as a run (its crop-video rows
are named by row; see the next section). The hybrid contract
`orange_mono_pynvvc_luma_hybrid_uint8_v1` does not apply to it: it routes rows
through `source_pixel_kind_codes` with a different kind map. A compression
outside both rules, or missing or contradicting evidence, leaves a run unnamed;
a declared contract the evidence does not establish is refused.
`acquisition_crop_pixel_contract_evidence(run)` (in
`fisheye.shared.zarr.training_crop_materialization`) says why: every piece is
listed as present, missing or conflicting, and the verdict is one of `named`,
`compression_not_admitted`, `evidence_missing`, `evidence_conflicting` or
`fallback_row`, with `source_compression` and `constant_qp` kept separately.

#### Naming the pixel format by row (2026-12-24)

A fallback row is a row of this provider whose pixels did not come from the
acquisition crop video. The writer takes them from the training store's own
full frames (`raw_video/images_full`) instead, because the crop video could not
supply that row: its crop metadata was missing, the crop frame was blank, the
crop had no detection, the crop geometry was invalid, or the reviewed box lay
outside the recorded crop. `pixel_source_codes` is 1 for such a row and
`fallback_reason_codes` says which reason applied. A fallback row carries no
pixel format name.

The maintainer's decision (2026-12-24), on the proposal "Name by row: rows from
the crop video carry the shared name with the compression record, fallback rows
stay unnamed, and seeding takes only the named rows": "I agree with this". He
also agreed that rows whose pixels are unnamed stay out of merged training
exports until their pixels have a named format. His standing rule is that a
training store never carries wrong pixel-contract information.

So a run with fallback rows is still unnamed as a run, and the run-level
readers (`authoritative_crop_roi_pixel_contract`, `crop_run_pixel_source`)
return for it what they returned before. Its rows are named one by one with
`crop_run_row_pixel_sources(crop_group, run_id=...)` (in
`fisheye.shared.zarr.crop_consumer`):

- First the run as a whole must meet every other condition of the run-level
  rule above: the same evidence, an admitted and recorded compression, and a
  code map of a known version. If any of these fails (an unknown or mismatched
  code map, a compression outside both rules, missing or contradicting
  evidence), no row is named. Nothing is inferred.
- Then a row is named `orange_mono_pynvvc_luma_uint8_v1`, with the run's
  compression record beside it, when all of these hold for that row:
  its `pixel_source_codes` entry is 0 (crop video); its `fallback_reason_codes`
  entry is 0 (`none`); and its `source_crop_meta_row_indices`,
  `source_crop_video_frame_indices` and `source_crop_local_frame_ids` entries
  are all 0 or greater. These are the conditions the publication validator
  (`validate_sampled_acquisition_crop_hybrid_materialization`) requires of
  every crop-video row, and the reader and the validator use one check. The
  contract is the one the run would get if it had no fallback row.
- A row whose code is 0 but which fails one of those conditions is not named.
  It is counted under `row_evidence_conflict`. The reader does not raise on
  it. A published run has no such row, because the validator refuses the run.
- A row whose code is 1 (full-frame fallback) is not named, whatever else it
  records. It is counted under the run's own label,
  `sampled_images_full_fallback`.
- If one of the four arrays above is absent, no row is named and the reason is
  `row_evidence_missing:` followed by the absent array names. If one is present
  but is not its exact dtype (`uint8` for the reason codes, `int64` for the
  other three) with one entry per stored row, no row is named and the reason is
  `row_evidence_malformed:` followed by the array names.
- A run the run-level reader names has every row named with that contract; the
  per-row conditions above are applied only to a run with fallback rows. A run
  the run-level reader leaves unnamed for any other reason has no named row.
- A `roi_pixel_contract` or `roi_pixel_contract_name` attribute speaks for the
  whole run, so a run with fallback rows must not carry one; both readers
  refuse it. The writer does not stamp one on such a run.

The reader returns `named_rows` (one true or false per stored row, in stored
row order), `row_count`, `named_row_count`, `unnamed_row_count`,
`unnamed_row_reasons` (unnamed rows counted by reason, as above; every row
under one reason when the whole run is unnamed for that reason), `contract`,
`contract_name`, `compression`, `unnamed_reason` and
`evidence_unnamed_reasons`.

`contract` and `contract_name` are empty whenever no row is named, and
`unnamed_reason` then says why. That includes a run that stores no row at all:
its reason is `no_rows`, even when the run-level reader names the run. The
other reasons are the two `row_evidence_...` reasons above and the run-level
reader's own (`no_authoritative_pixel_contract`, `compression_not_recorded`,
`compression_not_admitted`). `compression` is always what the run-level reader
returns.

The reader refuses a run whose `pixel_source_codes`, `roi_images` and
`roi_coordinates_full` differ in length, or where one of them is not an array
with a row axis.

This reader only reports. As of 2026-12-24 no seeding, export or catalogue code
calls it yet; those consumers still decide by the run-level readers.

#### Per-row pixel source code map, version 2 (2026-12-23)

`pixel_source_codes` says, per row, where the pixels came from: code 0 the
acquisition crop video, code 1 the full-frame fallback. The codes mean the same
in every version. Their labels are in `pixel_source_code_map`:

| Version | How a run declares it | Code 0 | Code 1 |
|---|---|---|---|
| 1 | no `pixel_source_code_map_version` attr | `acquisition_crop_video_lossless` | `sampled_images_full_fallback` |
| 2 | `pixel_source_code_map_version = 2` | `acquisition_crop_video` | `sampled_images_full_fallback` |

Version 1's code-0 label is historical. It claims a compression, and on a
constant-QP run it would be wrong (no constant-QP crop run with the v1 map
exists on disk). That is why version 2 exists (maintainer decision 2026-12-23:
"We need the new version."). Runs written since then carry version 2, lossless
and constant QP alike; runs written before keep version 1 and are not rewritten.
Neither label states compression: read `source_crop_compression` (or
`crop_run_source_compression`). Readers take each run's map by its declared
version (`declared_pixel_source_code_map`) and refuse an unknown version, a
version that is not an integer, or a map that differs from its version's map.

The cache provider additionally records the cache manifest and payload
digests. Cache bytes are copied into the destination Zarr; deleting the
ephemeral cache after publication cannot invalidate the training artifact.

Strict materialized inputs also carry the digest-protected
`training_crop_materialization_binding`. It declares every copied geometry
array, hashes the lightweight identity arrays, records the exact provider
evidence, and is checked through both direct and consolidated metadata. Opening
the binding does not reread and hash all ROI pixels. Atomic publication hashes
the physical files, while the cache provider has already authenticated its
logical flat payload.

The sampled-images provider has a separate logical geometry validator because
recording crop-v1 and sampled training data intentionally have different frame
axes. `frame_indices` indexes the compact training image axis;
`source_acquisition_frame_index` and `source_frame_indices` carry the sparse
acquisition identity. Its F+1 offset array indexes the compact local axis. The
provider validates these mappings, exact float32 detection projections, crop
placement, fixed ROI extent, zero-padding policy, decision digest, and all
identity dtypes without weakening recording-level crop-v1.

## 2026-08-06 Sampled-Images Canary

The first Batman canary used 200 reviewed full-resolution frames and passed:

- 181 reviewed positive instances and 19 explicit negative frames;
- 181 unique source-preserved `uint64 instance_key` values;
- dense `uint8 [181,348,348]` crop pixels;
- three explicitly zero-padded edge crops;
- zero byte differences across an exhaustive crop-to-`images_full` check;
- exact local-frame to acquisition-frame mapping;
- direct and consolidated materialization-binding validation; and
- no crop selector or registry activation.

The initial explicit assembly remained node-local. The reusable publisher was
then exercised from clean implementation commit
`2540817883d7122acbb26a72e3b8d09249f73b3b` and published the checked,
selector-ineligible artifact at:

```text
/groups/johnson/johnsonlab/jeremy/recordings/.palette_benchmarks/training/
batman_training_canary_20260806_v1/
2026-07-21T19-38-32Z_arena_2_Batman_reviewed_crops_training_v1.zarr
```

The final strict materialization-binding digest is
`e73d1b84de3a7e9eb77de3007a53acc82c8eee565983eed9595e477dc415a3b7`.
The final direct/consolidated reopen confirmed 181 unique keys, terminal offset
181, the final archive path as the self-contained source identity, no crop
selectors, `training_artifact_status = complete`, and deferred registry
activation. No hidden publication sibling or node-local temporary artifact
remained. This is benchmark/canary evidence, not a registered or selected
training publication.

## First-Class Detection Review

Crop materialization enriches a sampled training dataset; it does not replace
the full-frame detection-review lane. The composed publisher requires all of:

- `raw_video/images_full`;
- `raw_video/images_ds`;
- `raw_video/original_frame_indices`;
- one complete selected `detect_runs/<run>`;
- one complete selected `refined_detect_runs/<run>` approved for training; and
- exact `uint64 instance_key`, `float32 bbox_norm_coords`, and sampled-frame
  indices on both detection tables.

Detection review therefore happens before crop materialization. Before writing
a crop, the publisher joins every selected crop observation to
the refined detection review by stable `instance_key`, original acquisition
frame, and exact normalized box. This preserves multiple fish in one sampled
frame and prevents the historical one-row-per-frame promoter from silently
collapsing observations.

The persisted `training_dataset_composition` receipt binds the full-frame
detection-review surface and the crop-review surface together. Keypoint and
subject-mask candidates extend that receipt after their reviewed finalizers
are implemented.

The storage composition and maintained task/session browser detection reviewer
support multiple `instance_key` rows per sampled frame. The browser receives
`instance_key` as a decimal string (never a JavaScript number), submits the
complete detection collection for the server-selected frame, and uses a null
key only for a new observation. The server rejects duplicate or foreign-frame
keys, preserves surviving identities, allocates new identities in the curated
writer, and treats omitted existing keys as deletions. Empty frames remain
valid review targets. The historical standalone frame reviewer and legacy
dense compatibility runs remain single-box adapters; they do not weaken the
multi-instance task workflow or cause storage rows to be collapsed.

## Provider Examples

Materialize existing training-crop geometry directly from its source video:

```bash
scripts/py -m fisheye.utils.regenerate_training_crops_pynvvc \
  /path/to/recording_training.zarr \
  --source-crop-run crop_geometry \
  --target-crop-run crop_training_pixels \
  --video-path /path/to/source.mp4
```

Reuse a verified cache whose geometry is owned by an analysis Zarr:

```bash
scripts/py -m fisheye.utils.regenerate_training_crops_pynvvc \
  /path/to/recording_training.zarr \
  --source-zarr-path /path/to/recording_analysis.zarr \
  --source-crop-run crop_v2 \
  --target-crop-run crop_training_pixels \
  --roi-cache-manifest /path/to/cache.flat_roi_cache.json
```

Create a new selector-ineligible training Zarr on node-local scratch and
publish the complete archive through a checked hidden sibling:

```bash
scripts/py -m fisheye.utils.publish_training_crop_materialization \
  /path/to/batman_training.zarr \
  --create-artifact \
  --base-training-zarr /path/to/batman_sampled_detection_review_training.zarr \
  --source-zarr /path/to/batman_analysis.zarr \
  --source-crop-run crop_v2 \
  --run-id crop_v2_training \
  --scratch-root /scratch/$USER/palette-training/job-001 \
  --roi-cache-manifest /path/to/cache.flat_roi_cache.json \
  --source-instance-keys 101,102,205
```

When the reviewed sampled artifact already contains lossless full-resolution
frames, materialize its complete positive rowset directly and retain explicit
negative frames only in frame supervision:

```bash
scripts/py -m fisheye.utils.publish_training_crop_materialization \
  /path/to/batman_reviewed_crops_training.zarr \
  --create-artifact \
  --base-training-zarr /path/to/batman_reviewed_training_base.zarr \
  --sampled-images-full \
  --refined-detect-run refined_detect_reviewed \
  --run-id crop_reviewed_348_images_full_v1 \
  --roi-size 348 \
  --scratch-root /scratch/$USER/palette-training/job-002
```

This route refuses incomplete frame decisions, preserves every positive
`instance_key` (including multiple rows in one frame), writes no placeholder
crop for a negative frame, validates every crop byte against
`raw_video/images_full`, consolidates once after all writes, verifies the
hidden destination copy, and leaves the crop family unselected.

Omit `--source-instance-keys` only when the sampled full-frame base covers the
complete crop-v2 rowset. For an ordinary sampled training Zarr, pass the keys
belonging to its sampled and reviewed detections. Selection is by stable
observation identity, not frame ordinal. Two selected fish in one frame
therefore remain two rows, and the output `frame_row_offsets` is recomputed for
that selected rowset.

### Crops go into the training store itself (2026-12-20)

A recording has one training store, `<recording>_training.zarr` beside the
recording. The sampled base is published there, its boxes are reviewed there,
and its crops are added there. The two reviewed-row providers therefore
publish into the store they are given:

```bash
scripts/py -m fisheye.utils.publish_training_crop_materialization \
  /path/to/<recording>_training.zarr \
  --acquisition-crop-video \
  --recording-dir /path/to/recording \
  --refined-detect-run <accepted review run> \
  --run-id <crop run name> \
  --scratch-root /scratch/$USER/palette-training/job-003
```

`--sampled-images-full` works the same way. What happens:

- the store must hold an approved detection review whose run names its
  detector run, with a decision for every frame, exactly as for the copy mode;
- the store is copied to node-local scratch and the crops are built there;
- before anything is published, the store's review is read again. If its
  status, its detector run or its boxes changed since the copy, nothing is
  published;
- only the finished `crop_runs/<run>` group is imported, atomically and
  unselected. Frames, boxes, the review and its decisions are not rewritten;
- the root records the composition (crop run, detector run, review run and
  the review's digests) and the metadata is consolidated once;
- an existing crop run of that name is refused.

`--create-artifact` still publishes a separate copy, as the August 2026
canaries did. Do not use it for a recording's training store.

With `--create-artifact`, the base sampled training Zarr is copied to
node-local scratch, enriched, validated, and published as one checked new
archive. This retains its full/downsampled frames and detection/refined-
detection review runs. Crop-only whole-artifact creation is intentionally not
supported.

Without `--create-artifact`, the same command requires those detection-review
surfaces in the destination and atomically appends one immutable crop run.
Neither mode updates a stage selector or the registry.

For the lower-level in-place `regenerate_training_crops_pynvvc` command, use
`--dry-run` first. Dry-run opens the destination read-only and does not create
groups or metadata. The atomic publisher instead refuses replacement and keeps
the destination absent until the checked rename.

## Relationship to the Training Workflow

This provider choice is independent from training-Zarr creation and label
promotion:

1. A sampled training import stores `raw_video/images_full`,
   `raw_video/images_ds`, and `raw_video/original_frame_indices`.
2. Detection and refined-detection candidates are reviewed and approved for
   training in that same training Zarr. They remain the first downstream
   review surface.
3. Crop pixels are materialized by either provider above and joined by stable
   row identity and source-frame identity.
4. Keypoint and subject-mask inference writes non-authoritative candidates.
5. Review and promotion create the accepted training authorities.

Materializing crop pixels does not itself promote detections, keypoints, or
masks.

The exact materialized training input is wired into the maintained producers
with `--require-training-materialization-binding`. That option intentionally
permits only terminal `keypoint_shard_runs` or `subject_mask_shard_runs` output.
Recording-level analysis publication still finalizes against the original
crop-v2 authority. Sampled training review instead uses an exact training-crop
source manifest: it preserves the local sampled-frame axis and acquisition
frame lineage without declaring the copied geometry to be crop-v2. The strict
keypoint logical schema, dtypes, storage planner, and identity rules are shared
across both source profiles.

## Fail-Closed Boundaries

- An external crop-v2 manifest is not copied and relabelled as if it were
  authoritative inside the training archive. The training group records a
  source binding instead.
- A flat cache with the wrong archive, crop run, shape, pixel contract, or
  payload digest is rejected before its pixels are used.
- The historical frame-axis detection promotion backend supports one review row
  per source frame. It now rejects duplicate frames instead of silently
  collapsing multiple observations. General multi-instance promotion must join
  on `instance_key`. New crop-v2 training construction does exactly that and
  does not route multi-subject data through the old frame writer.
- The new-artifact publisher refuses an existing destination, builds on bounded
  node-local scratch from a sampled detection-review base, verifies a complete
  physical copy in a hidden sibling, and atomically renames the whole training
  Zarr.
- Crop enrichment is refused when sampled full frames or complete detection
  review runs are missing, or when any crop key/frame/box join differs.
- Strict keypoint/mask training input produces terminal candidates only. The
  review-artifact publisher must then create immutable strict keypoint bases,
  an instance-key-bound edit generation, and a dense editable subject-mask
  draft. Terminal arrays never become review authorities directly.

## Implementation Checklist

- [x] Preserve direct source-video PyNvVideoCodec materialization.
- [x] Add verified external flat-cache materialization.
- [x] Add sampled `images_full` provider identity and strict sampled-axis
      binding validation.
- [x] Require canonical merged detection exports to preserve exact stable
      `instance_key` values and fail closed when they are missing or collide.
- [x] Use one provider-neutral training materialization schema.
- [x] Record an exact provider identifier and the supported-provider contract.
- [x] Copy cache pixels into the destination Zarr.
- [x] Preserve multiple crop rows and stable `instance_key` values.
- [x] Reject tampered cache payloads.
- [x] Make dry-run destination access read-only.
- [x] Reject duplicate-frame detection promotion before identity collapse.
- [x] Add instance-key-based multi-instance crop selection and label lineage.
- [x] Add the strict training source-binding adapter for keypoint and mask
      candidate production.
- [x] Add node-local atomic crop-run publication for existing training Zarrs.
- [x] Add checked whole-training-artifact publication for new training Zarrs.
- [x] Preserve sampled full/downsampled frames and detection review as
      first-class surfaces in whole-artifact publication.
- [x] Bind detection review and crops by instance key, source frame, and box.
- [x] Run one exhaustive selector-ineligible Batman sampled-images crop
      canary on node-local scratch.
- [x] Route the sampled-images writer through the reusable atomic whole-
      training-artifact publication CLI, with bounded node-local construction,
      complete positive/negative supervision, exhaustive crop-byte checks,
      consolidated binding validation, and checked hidden-sibling rename.
- [x] Add strict keypoint/refined/body-frame finalization for sampled training
      crops without relabelling copied crop geometry as crop-v2.
- [x] Add an instance-key-bound keypoint edit generation and dense editable
      refined subject-mask draft to a new atomically published training-review
      artifact.
- [ ] Add the maintained review-client adapter for immutable keypoint base plus
      delta overlays; the existing direct-array editor remains incompatible
      with this lifecycle.
- [ ] Register only a completed canary artifact after its review surfaces pass.
- [ ] Run one selector-ineligible Batman training canary through detection,
      keypoint, and subject-mask review before production activation.
