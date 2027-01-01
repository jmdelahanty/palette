# Sampled Import

This guide covers importing video frames into Zarr archives for training data.
A sampled import grabs every Nth frame from a video, producing a compact Zarr
that's practical to work with for labeling and training without importing
hundreds of thousands of frames.

## When to use sampled imports

- You want to **build training datasets** (detection, pose, or segmentation)
  from your camera videos.
- You need labeled frames for review and correction but don't need every
  single frame.
- You want a **compact Zarr** that's fast to read during training.

If you're running the full analysis pipeline on a recording (detection through
kinematics), you don't need a sampled import — the
[pipeline workflow](pipeline_workflow.md) handles that with its own import
step.

## Single video import

The organized `cams/` layout is a first-class source for sampled training
imports. Use it when a recording has one manageable MP4 per camera. Rolling
`clips/` are only needed when the acquisition was intentionally split into
segments or when clip-local parallel processing is the workflow target.

```bash
scripts/py -m fisheye.utils.publish_sampled_training_base \
  --video-path /path/to/Cam2010093.mp4 \
  --destination /path/to/output/training_sample.zarr \
  --scratch-root /path/to/local/scratch/training-sample \
  --source-frame-count 54000 \
  --frame-step 100 \
  --recording-dir /path/to/recording \
  --camera-id 2010093 \
  --config configs/fisheye/import_local.yaml
```

This imports every 100th frame (frames 0, 100, 200, ...) from the video.

### Required flags

`--source-frame-count`, `--frame-step`, and bounded local `--scratch-root` are
required. Organized batch
imports resolve the source count from the recording manifest; direct imports
require it explicitly so an incomplete decode cannot masquerade as success.

### Arguments

| Argument | Description |
|----------|-------------|
| `--video-path PATH` | Source video file |
| `--destination PATH` | New versioned output Zarr path |
| `--scratch-root PATH` | Bounded node-local construction directory |
| `--source-frame-count N` | Canonical acquisition frame count |
| `--frame-step N` | Import every Nth frame (e.g. 100 = frames 0, 100, 200, ...) |
| `--config PATH` | Import config YAML (controls resolution, format, chunking) |
| `--skip-tail-frames N` | Skip the last N frames (default: 0). See [below](#tail-frame-issues) |
| `--gpu-id N` | CUDA device visible to PyNvVC |
| `--decode-mode MODE` | `sequential` (default) decodes from frame 0 through the last selected frame. `exact_seek` decodes each selected frame from its preceding keyframe: the same stored pixels, much less decoding for a sparse sample of a long video. It refuses a video it cannot prove frame numbers for (B-frames, variable frame rate, a selected frame more than 252 frames after its keyframe, a frame trimmed by the edit list) and a decoder whose returned pictures do not report their own frame's time, instead of falling back, and records `decode_mode_requested`, `decode_mode_effective` and `exact_seek_decode` on `raw_video`. See [Reaching the frames](../training_data_workflow.md#reaching-the-frames-sequential-or-exact-seek). |

Direct construction into the destination and overwrite-in-place are retired.
The low-level PyNvVideoCodec importer is used only inside the atomic publisher.

### Choosing a frame step

The right value depends on your video length and how much data you need:

| Video length | `--frame-step` | Approximate frames imported |
|-------------|----------------|---------------------------|
| 30 min @ 30fps | 100 | ~540 |
| 30 min @ 30fps | 50 | ~1,080 |
| 1 hr @ 30fps | 100 | ~1,080 |
| 1 hr @ 30fps | 200 | ~540 |

For initial training sets, `--frame-step 100` is a reasonable starting point.
You can always import again with a smaller step if you need more frames.

---

## Recording-only / video-only imports

Use `fisheye.utils.intake_video_only_recording` when the recording directory
was organized from camera videos only and has no H5/protocol source. This
wrapper calls the sampled import path, then stamps the Zarr with recording
metadata such as `recording_id`, `dish_design`, `camera_id`, and
`experiment_context_status = "absent"`.

Both `--session-uuid` and `--recording-id` are required exact declarations;
neither is guessed from filenames or substituted for the other. The
`video_only_v1` wrapper retains its behavior/free scientific defaults, but
explicit invalid context is rejected. A present manifest must satisfy the
recording-context contract and may not contain failed optional diagnostics.
An absent manifest remains permitted for this manual sampled-training product.
The metadata-only mode accepts training Zarrs, never source-analysis archives.
Sampled frame identity, physical chunking, and the atomic publisher's
selector-ineligible status are unchanged; this path does not establish regular
source-recording authority.

Example:

```bash
scripts/py -m fisheye.utils.intake_video_only_recording \
  /nvme1/recordings/<recording>/cams/Cam2010093_<recording>.mp4 \
  --recording-dir /nvme1/recordings/<recording> \
  --zarr-path /nvme1/recordings/<recording>/zarr/<recording>_training.zarr \
  --scratch-root /nvme1/palette_staging/sampled-training/<recording> \
  --frame-step 5000 \
  --skip-tail-frames 0 \
  --session-uuid <acquisition-session-uuid> \
  --recording-id <recording> \
  --recording-name <recording> \
  --protocol-name sleepyfish \
  --dish-design palm \
  --camera-id 2010093 \
  --num-dishes 1 \
  --fish-per-dish 1 \
  --register \
  --registry /nvme1/palette_registry.sqlite
```

Run the same command with `--dry-run` first if you want to inspect the plan
without writing the Zarr or registry row.

If the organized recording already has `recording_manifest.json`, do not pass
`--write-manifest` during training-Zarr intake. The organizer-owned recording
manifest is the richer source of truth. Use `--write-manifest` only when you
are intentionally creating a minimal manifest for a standalone video-only
recording.

For very long recordings, choose `--frame-step` from a target sample count
rather than reusing `100` blindly:

```text
frame_step ~= source_frame_count / target_sample_count
```

For example, an 11-hour 30 fps video has about 1,188,000 frames. A target of
roughly 240 sampled frames gives `frame_step ~= 5000`. This keeps the training
Zarr comparable in size to short-recording sampled imports.

For batch imports from organized recording directories, prefer target-count
planning:

```bash
scripts/py -m fisheye.utils.import_recordings_training /groups/johnson/johnsonlab/jeremy/recordings \
  --path-contains GoodCopBadCop \
  --target-sampled-frames 200 \
  --scratch-root /nvme1/palette_staging/sampled-training/goodcopbadcop-smoke \
  --dry-run
```

The wrapper writes sibling `zarr/<recording>_training.zarr` stores and computes
per-recording frame steps from `recording_manifest.json` frame counts. If the
newer manifest stream inventory is absent, it falls back to Orange external
recorder summary sidecars. Use a fixed `--frame-step` only when you explicitly
want the same interval for every recording or as a fallback for recordings with
no frame-count metadata.

New sampled training imports use the canonical PyNvVC luma contract.
PyNvVideoCodec decodes the source video,
Palette stores the raw NV12 Y/luma plane as `uint8`, writes
`raw_video/original_frame_indices`, and stamps
`pixel_contract_name = orange_mono_pynvvc_luma_uint8_v1`. The backend is
GPU-only and fails before publishing the final Zarr if CUDA/PyNvVideoCodec is
unavailable. Use `--gpu-id <id>` when a cluster job needs to pin PyNvVC decode
to a specific visible GPU; the chosen device is stamped in `raw_video.attrs`.
Use `--recursive` only for genuinely nested recording layouts; for the standard
`<recordings_root>/<recording>/raw/*.h5` layout, the shallow scan is much faster
on PRFS.
Use `--limit 1` for the first wrapper-managed smoke import.

Historical Decord-derived Zarrs remain readable for compatibility, but the
writer is retired. Regenerate sampled pixels with PyNvVC rather than extending
or backfilling through the historical writer.

Current GoodCopBadCop smoke:

```bash
scripts/py -m fisheye.utils.import_recordings_training /groups/johnson/johnsonlab/jeremy/recordings \
  --path-contains GoodCopBadCop \
  --target-sampled-frames 200 \
  --limit 1 \
  --import-stimulus \
  --stimulus-quiet \
  --register \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --apply
```

Remove `--limit 1` only after the first imported `_training.zarr` and registry
row have been inspected.

Cluster equivalent:

```bash
scripts/submit_import_recordings_training_bsub.sh \
  --root /groups/johnson/johnsonlab/jeremy/recordings \
  --path-contains GoodCopBadCop \
  --target-sampled-frames 200 \
  --limit 1
```

The cluster submitter is dry-run by default and writes
`recording_dirs.txt`, `plan.json`, `submission_manifest.json`, and the generated
array task script under
`<root>/logs/import_recordings_training/bsub_submissions/import_training_<run_id>/`.
After inspecting those files, rerun with `--submit` from an LSF login node. Each
array task imports one recording with `--decode-backend pynvvc-luma --gpu-id 0`.

### Video-only validation checks

After import, check:

- root attrs include `zarr_purpose = "training"`,
  `experiment_context_status = "absent"`, and
  `stimulus_runs_available = false`;
- `raw_video` attrs include the expected `frame_step` and sampled
  `total_frames`;
- `raw_video/original_frame_indices` exists when `frame_step > 1`;
- strict JSON parsing of all `zarr.json` metadata files succeeds;
- the registry has one `datasets` row with `zarr_use = "training"` if
  `--register` was used.

For unbound detection-prediction seeding, compare the trained model input
dimensions against the arrays stored in `raw_video`. Model dimensions are
queryable from the registry through `model_input_shapes`. If a sampled Zarr
already has a downsampled frame array matching the model size, use that
representation for initial detection seeding. The helper command is:

```bash
scripts/py -m fisheye.utils.predict_training_detections /path/to/training.zarr \
  --registry /nvme1/palette_registry.sqlite \
  --model-run-id <registered_detect_run_id> \
  --run-name detect_seed_<model_or_date> \
  --apply
```

The helper writes immutable `detection_artifact_runs/<run>` numeric evidence.
It never writes or selects `detect_runs/<run>`, and its training/model-frame
boxes are not source-camera coordinate authority. Do not pass this artifact to
`refine_detect --detect-run`, copy it under `detect_runs`, or infer a conversion
from resolution ratios. An explicit canonical binding/promotion path must first
validate the frame-source lineage and publish a distinct canonical detect run;
if that path is unavailable, stop before refinement.

After canonical binding, sampled-import passthrough refinement does not require
`detect_quality`, disables artifact filters, and writes
`refined_detect_runs/<run>/instances` for manual review/approval. The normal
refinement dish-mask gate still applies when
`analysis_metadata.attrs["dish_mask"]` is present: raw out-of-dish candidates
remain in `source_detections`, but they are filtered from `instances` with
reason `outside_dish_mask`. Use `--per-frame-top-k 1` for one-fish-per-frame
training Zarrs when you want the highest-confidence in-dish seed detection as
the initial reviewed candidate while preserving lower-confidence raw candidates
as `source_detections` rows.

The GPU import path may print a warning that a buffer does not support
`__cuda_array_interface__` and is falling back to a slower copy path. Treat
that as a performance warning, not a failed import, unless the process exits
non-zero. On systems with kvikIO/GDS enabled, provenance should still record
`import_method = "kvikio_zarr"` and `gds_enabled = true` when the core write
path used GDS.

---

## Batch import across recordings

If you have organized recordings (from the
[organize step](organize_recordings.md)), you can import sampled training
Zarrs in batch:

### Dry-run first

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --recursive \
  --frame-step 100 \
  --dry-run
```

This shows each recording it found, the camera video it matched, and where the
output Zarr would go. Add `--rich` for a formatted table view.

### Apply

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --recursive \
  --frame-step 100 \
  --scratch-root /nvme1/palette_staging/sampled-training/batch-001 \
  --apply
```

### How batch discovery works

The batch importer looks for the organized recording layout:

```
recordings/<session>/
  raw/<session>.h5        # reads metadata (camera ID, session UUID)
  cams/Cam<id>.mp4        # the video to import
  zarr/                   # output goes here
    <h5_stem>.zarr        # created by the importer
```

It extracts the camera ID from the H5 metadata and matches it to a video in
`cams/`. If there's only one MP4 in `cams/`, it uses that regardless of camera
ID.

For video-only recordings without H5/protocol metadata, use
`intake_video_only_recording` directly as shown above, or add a dedicated batch
wrapper only after deciding the metadata policy for that batch.

### Batch-specific options

| Argument | Default | Description |
|----------|---------|-------------|
| `--frame-step N` | 100 | Frame sampling interval |
| `--skip-tail-frames N` | 200 | Skip last N frames (higher default than single-video) |
| `--config PATH` | `configs/fisheye/import_local.yaml` | Import config |
| `--recursive` | off | Search recordings root recursively |
| `--scratch-root PATH` | required on apply | Bounded node-local atomic construction root |
| `--no-skip-existing` | off | Attempt import even if Zarr exists |
| `--import-stimulus` | off | Also import stimulus events from the H5 |
| `--stimulus-always` | off | Re-import stimulus even if already present |
| `--no-log` | off | Disable JSONL logging |

### Importing stimulus data

If your recordings have stimulus protocols (moving gratings, looming dots,
etc.) and you want stimulus event tables available for analysis, add
`--import-stimulus`:

```bash
scripts/py -m fisheye.utils.import_recordings_training /nvme1/recordings \
  --recursive \
  --frame-step 100 \
  --scratch-root /nvme1/palette_staging/sampled-training/batch-002 \
  --import-stimulus \
  --apply
```

This reads stimulus events from the H5 and writes them to
`analysis/stimulus_runs/` in the Zarr. By default it skips recordings that
already have stimulus data — use `--stimulus-always` to re-import.

---

## Import configuration

The config YAML controls what resolutions and formats are written. Two configs
ship with the repo:

### `configs/fisheye/import_local.yaml` (default for batch)

```yaml
import:
  resolutions: both          # full + downsampled
  full: true
  downsampled:
    size: [768, 1280]        # height x width
    method: area
    preserve_aspect: true
    formats: [rgb]
    chunk_size: 64
```

Produces full-resolution grayscale frames and 768x1280 RGB downsampled frames.

### `configs/fisheye/import_nfs.yaml`

```yaml
import:
  resolutions: both
  full: true
  downsampled:
    size: [640, 640]
    method: area
    formats: [gray]
    chunk_size: 16
```

Produces full-resolution frames and 640x640 grayscale downsampled frames. Uses
sharding for better NFS performance.

### Key config options

| Option | Values | Description |
|--------|--------|-------------|
| `resolutions` | `both`, `full`, `downsampled` | Which resolution sets to write |
| `downsampled.size` | `[H, W]` | Target downsampled dimensions |
| `downsampled.method` | `area`, `bilinear`, `cubic`, `lanczos4` | Resize interpolation method |
| `downsampled.formats` | `[gray]`, `[rgb]`, `[gray, rgb]` | Output color formats |
| `downsampled.preserve_aspect` | `true`/`false` | Maintain aspect ratio when resizing |
| `use_sharding` | `true`/`false` | Enable Zarr sharding (better for NFS) |
| `chunk_size` | int | Frames per Zarr chunk |
| `gpu_fp16` | `true`/`false` | Use FP16 for GPU resize (faster) |

---

## What the output Zarr contains

After a sampled import with `--frame-step 100`, the Zarr looks like:

```
training_sample.zarr/
  raw_video/
    images_full           # (N, H, W) uint8 — full resolution grayscale
    images_ds             # (N, 640, 640) uint8 — downsampled grayscale (if config has gray)
    images_ds_rgb         # (N, 768, 1280, 3) uint8 — downsampled RGB (if config has rgb)
    original_frame_indices  # (N,) int32 — maps back to original video frames
```

Where N is the number of sampled frames (not the original video length).

### Key metadata attributes (on `raw_video/`)

| Attribute | Value | Description |
|-----------|-------|-------------|
| `import_mode` | `"sampled"` | Distinguishes from full imports |
| `frame_step` | e.g. `100` | The sampling interval used |
| `original_video_length` | e.g. `54000` | Total frames in the source video |
| `imported_frame_count` | e.g. `540` | Frames actually imported |
| `source_video` | filename | Source video filename |
| `source_path` | absolute path | Full path to source video |
| `video_width`, `video_height` | int | Original video dimensions |
| `video_fps` | float | Original video frame rate |

### The `original_frame_indices` array

This array is the key to sampled imports. It maps each frame in the Zarr back
to its position in the original video:

```
Zarr frame 0  →  Video frame 0
Zarr frame 1  →  Video frame 100
Zarr frame 2  →  Video frame 200
...
```

Downstream tools (detection, cropping) use this to translate coordinates and
labels back to the original video when needed.

---

## Tail frame issues

Some videos have corrupted or incomplete frames near the end due to how
the camera encoder finalizes the file. The `--skip-tail-frames` flag drops the
last N frames from the import to avoid decoding errors.

- **Single video default**: 0 (no frames skipped)
- **Batch import default**: 200 frames skipped

If you see decoding errors near the end of an import, try increasing
`--skip-tail-frames`:

```bash
scripts/py -m fisheye.utils.publish_sampled_training_base \
  --video-path /path/to/video.mp4 \
  --destination /path/to/output.zarr \
  --scratch-root /path/to/local/scratch/output \
  --source-frame-count 54000 \
  --frame-step 100 \
  --recording-dir /path/to/recording \
  --skip-tail-frames 500
```

---

## Next steps

Once you have sampled Zarrs, follow the
[training data workflow](training_data.md) to run detection, review labels,
build training configs, and train models.
