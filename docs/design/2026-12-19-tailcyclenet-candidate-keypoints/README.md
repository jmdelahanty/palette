# TailCycleNet candidate 19-point keypoints in training zarrs

- **Status:** draft
- **Owner:** palette-tailcycle session (for Jeremy Delahanty, maintainer); last reviewed 2026-12-19
- **Builds on:** PR #561 (`fisheye.utils.import_refined_detect_boxes`, box tables onto a training base);
  `2026-12-09-one-keypoint-labelling-workflow` (crop anchoring #564, review split #565);
  `2026-11-17-cluster-training` (container jobs). Investigation behind it: phd-projects
  `universal-pose-model/problems/upm-bm39.md`, `upm-y6ba.md`, `upm-9kph.md`.
- **Supersedes / superseded by:** none.

## 1. What this is for

Jeremy, 2026-12-19: TailCycleNet should eventually be "a first class dataset generator in production and be invoked
as a module for people to use. For now, I want to have it create candidate labels for bootstrapping."

This design covers the first part only. Lili Karashchuk's TailCycleNet 19-point model predicts `head_tail11_fins_v2`
points on the sampled rows of keypoint training zarrs. Those predictions go in as an **unreviewed, selector-ineligible
candidate run** that a person corrects and approves in the labeling app. They must never pass as human labels.

It must run on the cluster ("probably through csub"), not only on ws1.

Not in scope: production analysis runs (whole-recording keypoint chains, the v2 finalizer, registry rows); retraining
TailCycleNet; the merged-set label-origin format (owned by palette-training-data-exporter, decided 2026-12-19).

**Change class:** new interface. It adds a job contract, a plan tool and an import tool. It also asks the origin-format
owner for one new origin code. No existing writer, reader, store or selector changes.

## 2. Facts this design rests on (measured 2026-12-19)

**Code (Palette main `16ff4433e`).**
- Palette pins `torch>=2.5,<2.6`; TailCycleNet needs `torch>=2.9`. TailCycleNet runs as a separate program in its own
  image and is never imported.
- No standalone writer of `refined_keypoints_runs/<run>` exists that an import could call, the way #561 calls
  `write_curated_refined_detect_surfaces`.
  - `training/recovered_mask_review_payload.build_review_payload` writes whole mask-tail payloads (crop + mask + seed
    + edit) and derives the tail itself.
  - `refinement/refine_keypoints.create_refined_keypoint_run` is disabled outside a diagnostic flag.
- No `keypoint_origin` code for model predictions exists: `ORIGIN_CODES = {missing 0, recovered_head 1, mask_derived 2,
  manual 3}` (`training/mask_tail_keypoints.py:57`), plus `existing_keypoint 4` in native payloads.
- `training_eligible` is a retired row flag; rows are gated on `usable_keypoints`. A new string literal of it fails
  `scripts/check_keypoint_review_vocabulary.py` in CI.
- `is_recovered_roi_review` (`tune/recovered_keypoint_review.py:23`) refuses any run carrying a recovered/native
  mask-tail schema id on a crop that has `roi_coordinates_full`. A candidate on an anchored crop must not reuse those
  schema ids; it opens in the normal editor instead.
- `mark_run_complete` moves `latest`/`latest_complete` unless `stage_selector_eligible is False` is set before
  completion (`shared/zarr_run_completion.py:300-308`). A missing attribute counts as eligible.
- The training-row exporters pick "the newest refined run whose `source_keypoints_run` equals the dataset's keypoint
  run" (`utils/export_keypoint_training_zarr.py:1118-1152`, `prepare_keypoint_training_from_registry.py:936-962`). A
  run that names an unregistered raw run, or none, is never matched.
- `cluster/container_job.render_container_job_script` already renders an Apptainer LSF script with an image sha256
  check, scratch home and a `palette.container_invocation.v1` record, but has no caller yet. `cluster/lsf` submits
  and captures job ids. Nothing calls csub.

**Targets.** I read the zarr.json metadata of every `<REC>_training.zarr` under the recordings store.
- 48 recordings have a 384×384 `crop_runs/<run>` with `schema_id
  palette.acquisition_crop_video_training_append.v1` (materialized `roi_images` decoded from the acquisition crop
  video, anchored by `roi_coordinates_full`, row → video frame by `source_crop_video_frame_indices`).
  - By recording date and protocol: 28 RedScare 2026-06-23, 8 DefaultScreen 2026-07-01, 12 2026-07-02 (4 GoodCopBadCop,
    8 DefaultScreen).
  - Rows: 9,485 in total.
- 35 more crop runs of the same schema are 512 px Danionella crops cut from full-frame video. They are out of scope:
  the model is zebrafish-only.
- The 2026-07-01 and 2026-07-02 DefaultScreen recordings are Danionella too (Jeremy, 2026-12-19: no recording mixes
  species), so their 384 px crop runs are out of scope as well. The 4 GoodCopBadCop recordings of 2026-07-02 are
  pc-tagged and wait on Q2.
- **First batch: the 28 RedScare 2026-06-23 recordings, 5,550 rows.** Only arena_1 of 2026-06-23T16-01-09Z has
  19-point labels today; the other 27 have none, so this is where candidates help.

**Pixels.** I compared a RedScare arena_2 crop video against its training crop rows 0, 699 and 1398.
- TailCycleNet decodes with PyAV `to_ndarray('rgb24')` (`tailcyclenet/data/video.py:427`). The crop video is HEVC
  yuv420p **tagged tv range**, so PyAV stretches it. Palette's stored `roi_images` are raw luma (pynvvc), so the two
  differ by a mean of 14-15 grey levels (max 20), and bright pixels clip at 255.
- Lili's 19-point training set was decoded the same stretched way. Her dataset README says "tv-range HEVC converted
  to 8-bit gray, about 13 grey levels different from the full frames stored in the Palette training zarrs".
  Running TailCycleNet on the crop video therefore matches what it was trained on. Feeding it `roi_images` as stored
  would not.
- Expanding `roi_images` from tv to full range (`round((y-16)*255/219)`, clipped) reproduces PyAV's gray decode
  **exactly** on all three rows (max difference 0). The neighbouring sampled row differs by a mean of 14.2. So a
  byte-exact frame check is possible (section 3.2).
- The stored crops reach 255 (rows 0/699/1398: 33-255), above the 235 ceiling of real tv-range luma. So the pixel data
  in these videos is full range and the **tv tag is the error**. PyAV believes the tag and stretches full-range data
  again, over-brightening and clipping the highlights. The 2026-07-02 crop videos are **tagged pc range** after the
  tag cutover: correctly tagged, so PyAV decodes them as recorded.
- So nothing is wrong with the pc-tagged videos. The mismatch is that Lili's model was trained on the over-stretched
  decode of tv-tagged videos, and it would see correctly decoded pc-tagged videos about 13 levels darker than
  anything in its training. The lasting fix is on the training side: decode the pre-cutover videos as full range
  (ignore the tv tag) when building TailCycleNet training sets, so the model learns the true pixels.
- **Retagging (tailcycle-net, 2026-12-19).** The range is a flag in the HEVC stream header (`video_full_range_flag`).
  The compressed frames are identical either way. `ffmpeg -i <pc mp4> -c copy -bsf:v
  hevc_metadata=video_full_range_flag=0 <copy>.mp4` copies the stream without re-encoding and flips only that flag.
  PyAV then stretches the copy the way Lili's training frames were stretched: within 1 grey level of
  `round((Y-16)*255/219)` on every pixel (300 frames of 2026-08-12T21-59-55Z arena_4, half exactly equal). Every
  pc-tagged recording (2026-07-02 on, 362 streams) can therefore run without changing TailCycleNet (Q2).

**TailCycleNet behaviour** (v0.6.3 `6f39088`, Lili's run `delahanty-zebrafish-ff-pose-60k-1xl4-20261215_033500`).
- It predicts in 12-frame windows, 8-frame stride, each window seeded by the previous window's prediction (`--anchor
  carry`). It is a video model, and isolated frames are not what it was trained on. Lili's training groups are 32
  consecutive frames centred on the labelled frame.
- The working crop route is in upm-y6ba: `--videos <crop mp4> --boxes <whole-crop npz> --max-animals 1
  --dataset-name zebrafish-19pt-head-tail11-fins`, with no detector. It ran at 68 frames/s on an A6000 without
  `--refine`.
- Its 19 names match `configs/fisheye/pose_schemas/head_tail11_fins_v2.json` in order.
- The confidence head is untrained, so filtering uses `visibility_probability`.
- `points2d.pq` `frame` is group-local; the source frame is `groups.pq source_frame_start + frame *
  source_frame_step`.

## 3. Shape

```
ws1  palette tailcyclenet-plan   training zarr + crop run  ──>  job dir: request.json, boxes.npz
cluster  one job                 request.json              ──>  job dir: predictions/, frames_check.npz, job_receipt.json
ws1  palette tailcyclenet-import job dir + training zarr   ──>  keypoints_runs/<raw> + refined_keypoints_runs/<candidate>
ws1  labeling app                run-targeted task on <candidate>, correct, approve (training only, #565)
```

The cluster job opens no zarr, registry or Palette code. Only the ws1 steps touch Palette stores, as csub-palette-
integration advised.

### 3.1 The job boundary (runtime-agnostic)

One job = one command, one recording's crop video, one output directory.

**Input.** The plan step writes `request.json` (`palette.tailcyclenet_job_request.v1`). It names:
- the crop video path, byte size and sha256 (the intake digest when the crop run's provenance has one, else hashed
  at plan time);
- the training zarr, crop run and recording id, kept only to echo back;
- the model run path and the sha256 of the checkpoint file it resolves to;
- the expected image identity (tag and digest);
- the target video frames (`source_crop_video_frame_indices`);
- the frame ranges to predict, each target with context: `[f-16, f+16)` clipped to the video, overlapping ranges
  merged;
- the exact TailCycleNet argv, fixed parameters included (`--no-refine`, `--max-animals 1`, the dataset name).

**Retag (pc-tagged videos only).** The job first copies the **whole** crop video into its scratch directory with the
range flag set to tv (the command above), and predicts on that copy.
- The whole file is copied, not segments. A stream copy can only start a segment at a keyframe, which would move
  frame numbering, whereas a whole-file copy keeps every frame index. The original video is never modified.
- Cost: one copy of the file (13 GB for a 23-minute lossless crop video), on scratch.
- The receipt records the retag command, the ffmpeg version and the copy's sha256.

**Work.** For each range, `tailcyclenet infer ... --start-frame a --end-frame b --out predictions/<a>_<b>`. Then a
small decode check (Python with only numpy and av, run with `-I` inside the same image) writes `frames_check.npz`: the
PyAV gray decode of every target frame, using TailCycleNet's own seek path.

**Output.** `job_receipt.json` (`palette.tailcyclenet_job_receipt.v1`):
- the request sha256;
- image identity as observed on the node;
- TailCycleNet version;
- the model checkpoint sha256 as read on the node;
- per range: argv, exit code, start and end time, `windows.pq` outcome counts;
- host, GPU and scheduler id, from the `palette.container_invocation.v1` record when the Apptainer launcher is used;
- sha256 of every output file.

**Runtime (Jeremy's choice, 2026-12-19): a pixi env at a fixed path, run directly under csub.**
- Env `/groups/johnson/johnsonlab/jeremy/envs/tailcyclenet/v0.6.3-6f390887d27f/`, entry point `tcn` (activates the env,
  runs `tailcyclenet "$@"`). Its `IDENTITY.json` records commit, lock sha256 and path. The request names that
  identity and the receipt records the one read on the node; the import refuses a mismatch. Nodes need no pixi. The
  env is never moved.
- Submitted from ws1 with the csub client (`~/gitrepos/csub`): `csub submit --gpus 1 -q gpu_l4 --cpus 8 --mem 64G
  --walltime <min> --scratch -- sh -c "<job script>"`.
  - `CSUB_MOUNTS`: the job dir rw; the env, the recording's `derived/external_crop_recorder/` and Lili's run dir ro.
  - Mounts must be real directories under csub's allowed roots: `/groups/johnson/johnsonlab/jeremy` rw, Lili's
    `tailcyclenet` results ro.
  - Logs land in `<cwd>/.csub/jobs/<id>/`.
  - No job arrays, and at most 100 pending jobs per session, so 28 recordings are 28 submits.
- Apptainer cannot start inside csub's bwrap sandbox, so `container_job.py` is not used. The job boundary stays one
  command, one recording, one output dir, so bsub with an image could replace csub without changing the request or
  receipt.

**Cost.** RedScare rows are about 700 frames apart, so ranges rarely merge: about 32 frames × 198 rows ≈ 6,300
frames per recording. That is about 1.5 min of prediction at 68 frames/s, plus the start-up cost of each `infer`
call, which is unmeasured. A whole-recording run (about 34 min on the A6000) is the fallback if start-up dominates.
On an L4 under csub (tailcycle-net, csub job 156905771) the upm-y6ba minute ran at 64.8 frames/s, 2 min 35 s with
start-up, 6.4 GB RSS.

**Not bit-reproducible across GPUs.** The same minute on the L4 and on ws1's A6000 matched on all 114,000 row keys,
but x/y differed (median 0.037 px, p99 0.19, max 1.5 px), probably bf16 on different hardware. Any comparison of
model outputs uses a tolerance. The decoded-frame check stays byte-exact: it tests decoding, not the model.

### 3.2 The import (ws1, Palette)

`scripts/py -m fisheye.utils.import_tailcyclenet_keypoints <training.zarr> <job dir> --crop-run <run> --run-name
<name> [--apply]`. It is a dry run unless `--apply`, the same as #561.

It writes two runs, so the model's own output stays untouched beside the editable copy:

1. `keypoints_runs/<name>` holds the raw model output, immutable, `stage_selector_eligible: False`.
   - `keypoints_roi` (n,19,2) float32 crop px;
   - `keypoints_img` = roi + `roi_coordinates_full`;
   - `keypoints_norm` over the source frame size;
   - `visibility_probability` (n,19) float32;
   - `confidence_probability` (n,19), recorded but not used;
   - lineage `frame_indices`, `source_crop_row_ids`, `source_crop_video_frame_indices`.
   - This lets later work measure how far people moved the model's points: retraining metrics, and the
     model-vs-human question in upm-y6ba.
2. `refined_keypoints_runs/<name>` is the editable candidate, `stage_selector_eligible: False`, written before
   completion.
   - It has the arrays the normal anchored editor reads on the existing 10-point runs of these crops (`keypoints_roi`,
     `keypoints_img`, `keypoints_norm`, `keypoint_confidences`, `confidence`, `usable_keypoints`, `refined_success`,
     `frame_indices`, `source_crop_row_ids`, ...).
   - It also has per-point `keypoint_origin` (all "model prediction" or "missing") and `keypoint_manual_edit` (all
     false).
   - Points with visibility below the threshold (section 5) are NaN, and so are points outside the crop.
   - Attributes:
     - `source_crop_run`, written through the accessor `check_keypoint_motion_authority_access` expects;
     - `source_keypoints_run` = the raw run above;
     - the `head_tail11_fins_v2` `pose_schema`, `skeleton_id`, `keypoint_labels`, `kpt_shape [19,2]`;
     - `keypoint_origin_codes`;
     - `source_model_prediction`: job receipt sha256, request sha256, model path and sha256, image identity,
       TailCycleNet version, threshold, `review_state: "unreviewed_candidate"`;
     - `run_provenance` via `build_writer_run_provenance` with input artifacts for the receipt, `points2d.pq` and the
       request.
   - No `keypoint_review_status` is written: absent means pending (`shared/keypoint_review_state.py`).

A failed write removes both partial runs, as #561 does.

Before writing anything, the import checks:
- the root has `zarr_purpose == "training"`;
- the crop run comes from the acquisition crop video by either crop path on main:
  - (A) `append_acquisition_crop_video_training` (`palette.acquisition_crop_video_training_append.v1`, video path in
    `source_video_path`);
  - (B) `publish_training_crop_materialization --acquisition-crop-video` (video path in
    `acquisition_crop_video_path`).

  Either way it needs 384×384 `roi_images`, `roi_coordinates_full` and per-row `source_crop_video_frame_indices`.
  The import refuses a run with both video-path keys or neither. On B, rows whose index is -1 (full-frame fallback
  pixels) are not predicted: they stay all-NaN with origin `missing`, are excluded from the frame check, and are
  counted;
- the request's recording id, crop run and video path match the zarr;
- the receipt names this request's sha256, every range exited 0, and every output file's sha256 matches;
- the job saw the same model checkpoint sha256, video size and sha256 that the request named;
- **frame identity and pixels:** for every crop row, the tv→full expansion of `roi_images[i]` matches
  `frames_check.npz[i]`: byte for byte on tv-tagged videos (measured), within 1 grey level on retagged copies (as
  tailcycle-net measured; to be confirmed on our targets). A neighbouring frame differs by about 14 levels on average,
  so the check still refuses a wrong frame, an off-by-N seek, a garbled seek, and a pc-tagged video that was not
  retagged;
- `points2d.pq` has exactly the 19 `head_tail11_fins_v2` names, one animal, every target frame present once, and finite
  coordinates where visibility passes;
- the run name is new in both families;
- no review state, `authoritative_run` or `latest` attribute changes (checked after writing, as #561 does).

**Origin code.** "Model prediction" is `model_prediction = 5` in `fisheye.shared.keypoint_origin`, owned by
palette-training-data-exporter (PR #573, head 41e4ce11, confirmed by Jeremy in that session; not merged yet). The
import uses its names (`MISSING`, `MANUAL`, `MODEL_PREDICTION`, `MODEL_PREDICTION_CODE`) and declares
`keypoint_origin_codes = keypoint_origin_codebook(MISSING, MANUAL, MODEL_PREDICTION)`, i.e. `{"missing": 0,
"manual": 3, "model_prediction": 5}`. `manual` must be declared from the start: a person's correction writes 3, and
`mask_tail_apply_refresh` refuses origin values missing from a run's codebook. The import does not merge before #573.

### 3.3 Review

palette-labeling already imports run-targeted tasks (`zarr_path`, `crop_run`, `refined_run`; `web_runtimes.py:184-215`)
and the #565 review records approval for training only, with no selector moved. A task per imported candidate goes
to delahantyj:8797, which needs Jeremy's word in palette-labeling's session.

**Per-point origin on anchored candidates (gap on main).** The intent is that on save, edited points become `manual`
(3) and untouched points keep their origin, so a corrected run shows per point what a person changed. On main that
only happens in crop-only sessions: `keypoint_review_backend.py` calls `record_point_edits` under
`session.recovered_roi_only` (save and delete), and the web checkpoint/apply path snapshots `keypoint_origin` and
`keypoint_manual_edit` only for those sessions (`web_keypoint_checkpoints.py` `_RECOVERED_ROW_ARRAYS`). Candidates are
anchored (their crop runs have `roi_coordinates_full`), so the editor would leave a corrected point saying
`model_prediction`. Crop-only mode is not an option: it is decided by missing anchoring, and these crops are anchored.

The fix is not specified here. It is step 2 of the approved one-keypoint-labelling design
(`docs/design/2026-12-09-one-keypoint-labelling-workflow/README.md`, section 2 table and section 8): per-point provenance
on anchored runs "for any skeleton whose run has those arrays", gated by `crop_anchoring`. Its owner is
palette-training-data-exporter (which built steps 1 and 3, #564 and #565), in `keypoint_review_backend` and
`web_keypoint_checkpoints`; palette-labeling deploys it. This design needs from it only that a candidate (aligned
`(n, k)` `keypoint_origin` and `keypoint_manual_edit`, `manual` declared in `keypoint_origin_codes`) gets edits recorded
through the existing `record_point_edits` on save, delete, checkpoint and apply, with `training_eligible` untouched and
anchored runs without the arrays unchanged. It must land before the first candidate review task. The raw
`keypoints_runs/<name>` stays immutable, so a per-point diff against it remains available as a check, not as the source
of origin.

## 4. Invariants

- The cluster job writes no Palette store and no registry row; the import writes no registry row.
- No existing selector moves: `latest`, `latest_complete`, `keypoint_review_status_latest`, `authoritative_run`. No
  existing run is modified.
- A candidate never reads as human-labelled: origin = model prediction, no review status. Only a person's review
  changes that.
- Model, image, TailCycleNet version, threshold and command are bound in the store by sha256, not by mutable path
  alone. Lili's run directory is read in place (Jeremy's choice); its checkpoint sha256 is what binds.
- Pixels and frame identity are proved per row (section 3.2), not assumed from the path.

### 4.1 Pixel contracts (Jeremy, 2026-12-19: training zarrs must never carry incorrect pixel information)

The pixel contract is `shared/roi_pixel_contract.py`, `orange_mono_pynvvc_luma_uint8_v1`. Orange mono pixels are
full-range mono8. The decoder reads the Y plane with no range remapping. The container's `color_range` is recorded as
an observation, never guessed. TailCycleNet's input does **not** satisfy that contract: its decoder stretches the
pixels (section 2). The design keeps that difference outside the training zarr and records it truthfully:

- **Training-zarr pixels are produced only under the existing contract.** `roi_images` in every crop run, those
  palette-training-data builds for new recordings included, are decoded from the original crop video by the
  contract's own path, with the observed container range recorded as it is. Nothing in this design writes, rewrites
  or re-stamps `roi_images`, `roi_pixel_contract` or `roi_pixel_contract_name`.
- **PyAV belongs only to the TailCycleNet environment.** It is TailCycleNet's decoder, and the job's frame-check
  script uses it there so that the check sees exactly what the model saw. Palette never decodes video with PyAV: no
  Palette module imports it and `pyproject.toml` does not list it. Contract pixels come only from PyNvVideoCodec's Y
  plane (`pynvvc_luma`). The Palette import decodes no video at all; it stretches the stored `roi_images`
  arithmetically, in memory, for the comparison.
- **The retagged copy never leaves job scratch.** It is a model-input artifact. It is not a recording video, so it is
  never a `source_video_path`, a crop source, a registry path or an input to any Palette materializer, and it is
  deleted with the scratch directory. The receipt records it only by its sha256 and the command that made it. Every
  store-side binding names the original video and its sha256.
- **The stretched frames in `frames_check.npz` are compared in memory only.** The import stretches `roi_images` in
  memory to compare with them, and stores neither.
- **The candidate run states what pixels the model saw** and never claims the crop run's contract for them. Its
  `source_model_prediction` attribute carries a `model_input_pixels` block:
  - `source_video_sha256` and the crop run's `roi_pixel_contract_name`, saying where the pixels came from;
  - `decoder: "pyav_rgb24"`;
  - `range_handling`: `"limited_to_full_stretch_of_full_range_mono8"`, with `container_color_range_observed` (`tv`
    or `pc`) and `retagged_to_tv` (bool);
  - `matches_roi_pixel_contract: false`.
  - The keypoints are crop-pixel coordinates, so the stretch does not change their geometry. The block exists so that
    no reader takes the model's input to be contract pixels.
- **Model training is out of scope here,** but the same rule applies there. A TailCycleNet training set built from
  Palette should use contract pixels: decode with no range remapping, whatever the tag says. That would retire the
  stretch and the retag. This is a note for tailcycle-net and Lili, not part of this design.

## 5. Thresholds (proposed, to be set from measurement)

- **Point present:** `visibility_probability >= 0.5`, recorded as a parameter. The raw run keeps every point and its
  visibility, so the threshold can change without re-running the model.
- **Row `confidence`:** median visibility over the 19 points (the confidence head is untrained).
- **Row `usable_keypoints`:** false on every row at import. A candidate is a starting point for review, not a
  training row; a row becomes usable when a person saves it.
- **Approval (Jeremy, 2026-12-19):** an untouched model point on a row a person reviewed counts as approved, the same
  rule as untouched mask-derived tails. Its origin stays `model_prediction`, so the merged-set format can still say
  where the coordinate came from while marking it reviewed.

## 6. Validation before the first real import

1. **Short context vs long run.** upm-y6ba predicted arena_2 frames 12000-18000 continuously. The eight arena_2
   training rows in that span (12582, 13281, ..., 17475) get predicted with the 32-frame context ranges. Points should
   agree within about 2 px median. If not, widen the context or run whole recordings.
2. **Frame check.** The byte-exact check runs on all 198 arena_2 rows, plus one deliberately shifted frame list that
   must be refused.
3. **Editor.** A candidate in a scratch copy of a training zarr opens in the normal editor, saves an edited point as
   `manual`, and leaves every selector unchanged.
4. **Unit tests** in the style of `test_import_refined_detect_boxes.py`:
   - happy path;
   - every refusal in section 3.2, including a wrong-hash receipt, a missing range, a wrong bodypart order and a
     pc-tagged video that was not retagged;
   - selectors unchanged;
   - a failed write leaves nothing behind;
   - CLI dry run.
   - Real-zarr tests run outside any sandbox, with `PALETTE_REGISTRY_PATH` and `PALETTE_LABELING_STORE_PATH` set to
     scratch.
5. **CI ratchets:**
   - the review-vocabulary check (no `training_eligible` literal);
   - the motion-authority accessor check;
   - the `open_group` mode check;
   - the zarr census regenerated (`fisheye.diagnostics.zarr_storage_census --write`).

## 7. Staging

1. This design accepted.
2. Origin code `model_prediction` from palette-training-data-exporter (#573), and step 2 of the 2026-12-09
   one-keypoint-labelling design (per-point provenance on anchored runs, section 3.3) before the first review task.
3. PR A: the job request/receipt grammar, the plan tool, the decode-check script and the launcher. Tested by one
   arena_2 job on the cluster, through whichever runtime Jeremy picks (needs his go-ahead to submit).
4. PR B: the import tool, its tests and validation items 1-3 on a scratch copy.
5. First real import on RedScare arena_2, a task for Jeremy, one corrected run. Then the other 27 RedScare 2026-06-23
   recordings (5,550 rows across all 28), one job each.
6. **New recordings (Jeremy, 2026-12-19).** No post-July recording has a training zarr, so each needs a training base
   and a crop-video crop run first. Those belong to palette-training-data (its #560 publisher takes an explicit frame
   list). Start with four lossless, pc-tagged, single-larva recordings suggested by palette-registry-api-service (16
   camera streams; the registry lists Tg(gfap:PMCA2-mCherry-zf) at 7-8 dpf, confirmed by Jeremy 2026-12-20):
   2026_11_06_14_17_17 solid_gray016_1h, 2026_11_05_17_00_17 solid_black_30min, 2026_11_05_17_58_18
   solid_gray016_30min, 2026_11_05_21_17_22 phototaxis gray0118. Exclude 12-07 S2 arena_1 (two larvae).
   - Unified recordings keep the crop video at `<rec>/cams/acquisition/external_crop_recorder/Cam<serial>_crop_external.mp4`,
     and the registry's `video_path` is NULL for them. The plan step takes the video path from the crop run's own
     attributes, never from a folder convention.
   - Crops from 2026-11-20 on are lossy (QP29). Running the model on them is a separate question, not in this batch.
   - **Frames where the fish moves (Jeremy, 2026-12-19: "that is where my models struggle").** Sampling oversamples
     movement and keeps some still frames for coverage. Unified recordings have no analytics runs, so motion comes
     from Orange's per-frame realtime detection in `cams/acquisition/Cam<serial>_crop_meta.csv` (`detection_x/y/w/h`,
     `has_detection`, `crop_video_frame_index`): the displacement of the detection centre over a few frames. Raw
     centre speed has a noise floor (about 1.6 mm/s for the offline centroid), and a fish can bend its tail without
     moving its centre, so the score and the still/moving split are palette-training-data's to set and record in the
     base's sampling provenance.
     - Built as #568 (approved by Jeremy, 12-19), `fisheye.utils.select_motion_weighted_training_frames`.
       - Score: centre displacement between f-5 and f+5; moving above 12 px. Defaults 140 moving + 60 still per
         stream, at least 33 frames apart.
       - Jumps excluded: the recording is cut at every single-frame centre step above 100 px, every blank or
         undetected frame and every numbering gap. Frames come only from segments of at least 2,000 frames with
         median confidence at least 0.6, and at least 16 frames from both segment ends, which also covers the ±16
         context.
       - The base records `frame_list_selection` with per-row `frame_motion_class` and `frame_motion_score_px`.
         Validation reports the model separately on moving and still rows.
       - Measured on the 16 streams: frame-to-frame centre jitter has a median of about 2 px. 15 streams give 200
         frames; 2026_11_05_17_58_18 Cam2010094 (a nearly still fish) gives 73 moving + 60 still.
     - The ±16-frame prediction context means moving frames are seen through their whole bout, not one frame alone.

Production analysis runs (a TailCycleNet producer feeding the v2 finalizer, a model-family registry field, 19-point
anatomy-profile bindings, upm-bm39's candidate design) are a later design.

## 8. Open questions

- **Q1, runtime:** resolved; a pixi env at a fixed /groups path under csub (section 3.1).
- **Q2, pc-tagged videos:** resolved by retagging a copy (sections 2 and 3.1). First left out (Jeremy, 2026-12-19),
  then included once retagging was shown to work.
- **Q3, approval of untouched model points:** resolved, yes (section 5).
- **Q4, species:** resolved; 2026-07-01 and 2026-07-02 DefaultScreen are Danionella, out of scope.
- **Q5, owners:** palette-training-data-exporter, for the origin code. palette-training-data, for whether a raw
  `keypoints_runs` candidate in a training zarr conflicts with its builders. palette-labeling, for the editor path on
  anchored candidates. Per-point origin recording is step 2 of the 2026-12-09 design, owned by
  palette-training-data-exporter (section 3.3).

## Decision log

- 2026-12-19: draft opened after Jeremy chose to write the design before any code.
- 2026-12-19: Jeremy: leave pc-tagged recordings out for now (Q2); untouched model points on reviewed rows count as
  approved (Q3); 07-01/07-02 DefaultScreen are Danionella (Q4). First batch narrowed to 28 RedScare recordings.
- 2026-12-19: Jeremy: include new recordings, starting with four lossless 11-05/11-06 recordings, once
  palette-training-data has built training bases and crop runs for them. pc-tagged videos run on a whole-file retagged
  copy, and the frame check allows 1 grey level on those copies.
- 2026-12-19: Jeremy: training zarrs must never carry incorrect pixel information. Added section 4.1: contract pixels
  only in zarrs, the retagged copy confined to scratch, and the model's off-contract input declared on the candidate run.
- 2026-12-19: Jeremy: PyAV stays in the TailCycleNet environment (line added to 4.1). New training zarrs should
  oversample frames where the fish moves, because that is where his models struggle (step 6).
- 2026-12-20: Origin code `model_prediction = 5` confirmed by Jeremy in palette-training-data-exporter's session (#573).
  Candidates declare `{missing, manual, model_prediction}`. Found that anchored editor sessions do not record per-point
  origin; that is step 2 of the approved 2026-12-09 design, now a prerequisite for review (section 3.3).
- 2026-12-20: Jeremy (in palette-labeling's session): palette-labeling builds that step 2, after #573 merges;
  palette-training-data-exporter reviews it.
- 2026-12-20: Jeremy (relayed by tailcycle-net from universal-pose-model): palette-tailcycle owns the import of
  TailCycleNet predictions into training zarrs (section 3.2). The four November recordings are Tg(gfap:PMCA2-mCherry-zf),
  7-8 dpf, as the registry says.
- 2026-12-19: Jeremy chose the pixi env under csub (Q1), relayed by tailcycle-net with an L4 run and its cross-GPU
  tolerance.
