---
name: palette-run-recording-to-crops
description: Take a registered current-layout ("unified") Palette recording from intake products to its two crop runs — a detect run (published from the rig's live crop record, or made by offline whole-video detection), the arena geometry campaign, Jeremy's dish acceptance in the review app, the gated refined detections that acceptance produces, and the crop stage planner. Use when a recording has intake products only and needs to be made ready for keypoints and masks, or to check a recording that is part way through these steps. Every step that writes needs Jeremy's go-ahead, and the dish decision is his alone.
---

# Palette: from a registered recording to crops

What this covers, in order, for one current-layout recording (one camera of
one session; recording ids start `source_recording_`):

1. a canonical detect run, by one of two routes;
2. the arena geometry campaign (the rig's registered dish and Palette's own
   fit of the dish rim, published side by side);
3. Jeremy's acceptance of the dish in the review app, which submits the gate,
   detect quality and gated refined detection;
4. the crop stage planner, which writes two crop runs and the targets file
   that `palette-run-keypoints-and-masks` starts from.

Nothing starts any of this automatically.

Words: a **store** is the recording's `<name>_analysis.zarr`. A **run** is one
named output group in it, such as `detect_runs/<name>`. A run is
**selector-eligible** when its parent's `latest` may point at it, and
**selector-ineligible** when it is complete but is only ever used by name.
The **gate** is the circle a detection's centre must fall inside to be kept.

Written 2026-12-21 from the code at `fb8620266` (head of pull request #557, which merged to main
as `f3e253a63` on 2026-12-21) and from the records of 19 to 21 December 2026,
when these steps ran for the first time on current-layout recordings: 43
recordings by the offline route, one by the live route. The author of this
skill ran no step of it; the author ran each module's `--help` and read files
and store metadata. Every command says where it is copied from: a file that
ran, the run's session transcript (with the result file that shows it ran),
`--help`, or the code. `<ops>` is
`/groups/johnson/johnsonlab/jeremy/operations/unified_pipeline_walkthrough_20261219_v1`.

## Before anything else

- Read `palette-cluster-run-rules`. Everything here follows it: a deployment
  of a CI-green commit, the schema check, plan before apply, job files in an
  operations folder, and what needs Jeremy's word.
- Jeremy says which recordings, in the session doing the work. Each dry run
  and each submit was approved by him in the December run.
- Make an operations folder for the work and keep every argument file,
  manifest, output and job id in it.
- The deployment must contain commit `53f6284ce`, the first with the live
  route's publisher. `D` below is the deployment's path; on 2026-12-21 the
  newest CI-green one was
  `/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/geometry-planner-unified-layout-20261219-53f6284c`,
  which has everything in this skill.
- `REG=/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite`,
  `ST=/groups/johnson/johnsonlab/jeremy/staging`.

## Step 1: does the recording qualify

Find the recording and its ids with `palette-find-recording`. You need its
folder `R`, its store `Z=$R/zarr/<name>_analysis.zarr`, its recording id, its
registry dataset id (`<session>:z<12 hex>`) and its camera serial.

Then four read-only checks (run by the author of this skill on the proof
recording, 2026-12-21; plain `jq` on files, nothing opened through Palette):

```bash
jq '.clips | length' $R/derived/recording_frame_index/recording_clip_index.json
jq '.daily_registration_geometry | {mode, status}' $R/raw/recording_geometry_bundle/recording_geometry_contract.json
jq '.attributes | {recording_id, rig_id, canvas_name, arena_id, camera_id}' $Z/zarr.json
ls $R/cams/acquisition/external_recorder/
```

- One clip. A recording stored as several clips is refused by arena geometry
  and dish approval (see "Not proven").
- The geometry contract says `selected_daily_registration` /
  `selected_resolved`: the rig registered a dish for this camera. `base_only`
  means no registered dish; the approval route needs one.
- `rig_id`, `canvas_name`, `arena_id` and `camera_id` are present.
- The folder holds `Cam<serial>_external.mp4`, `Cam<serial>_external_summary.json`
  and `Cam<serial>_external_keyframes.json`: the full-frame video the dish fit
  reads. A recording with no full-frame video cannot go through this skill.

One fish per dish is assumed. A dish with two larvae was left out of the
December batch.

## Step 2: the detect run, by one of two routes

| | Live route | Offline route |
|---|---|---|
| What it is | The boxes the rig's detector made while recording, published as the detect run | A detector run over the full-frame video on a cluster GPU |
| Cluster time | One CPU job, 15 s | About 20 minutes of GPU per 181,000 frames, 60 per 544,000 |
| Proven on | 1 recording (2026-12-21) | 43 recordings (2026-12-19) |
| Use when | The store has no detect run yet and the checks below pass | The live record is missing or unusable |

Jeremy's direction, 2026-12-21: the live record should be the detect run,
because running detection afterwards is wasteful and recordings without a
full-frame video are coming. Recordings that already have offline detections
keep them. Which route a recording takes is still his call.

### Route A: publish the live crop record as the detect run

While recording, the rig crops around the fish and logs one row per frame
(the "acquisition crop ledger"). Intake stores that ledger in the store. This
step turns it into a normal `detect_runs/<run>`; the dish gate, detect quality
and refinement then treat it like any detect run.

It qualifies when the plan (below) says `ready`. The plan refuses, by name,
when: the store has no crop stream or ledger; the ledger or the realtime
record does not match the digest you gave; the rig recorded no realtime
detections or did not name its detect model with hashes; or `--activate` is
asked while `detect_runs` already selects a run.

The three inputs come from the store (read by the author on the proof
recording, 2026-12-21):

```bash
jq -r '.attributes.recording_id' $Z/zarr.json
jq -r '.attributes.canonical_ledger_record_sha256' $Z/analysis/acquisition_video_streams/streams/crop/zarr.json
jq -r '.attributes.record_sha256' $Z/analysis/acquisition_realtime_products/zarr.json
```

**Plan.** Read-only; writes only the result JSON. It ran on ws1 (source:
transcript of the implementation agent, 2026-12-21 02:39Z, from the
development worktree; its result was `status: ready`, 182,185 rows, 0 failed
crops):

```bash
cd $D && PALETTE_DISABLE_REGISTRY_WRITES=1 scripts/py -m fisheye.utils.publish_acquisition_live_detect_run \
  --analysis-zarr $Z \
  --recording-identity <recording id> \
  --ledger-record-sha256 <ledger sha> \
  --realtime-products-record-sha256 <realtime sha> \
  --run-id detect_acquisition_live_<date>_cam<serial>_v1 \
  --scratch-root <any folder; unused in plan mode> \
  --result-json <ops dir>/publish_plan.json --activate
```

Read `status`, `refusals`, `detection_rows` and `failed_crop_frame_count`. A
frame where the rig made no crop gets no detection row and is counted
(Jeremy's decision). Show Jeremy.

**Apply.** It needs node-local scratch (`/groups` and `/nrs` are refused), so
it runs as a cluster job. Copy
`<ops>/live_detect_proof_20261221/publish_live_detect_job.sh` into your
operations folder and change the deployment, commit, output folder and the
five arguments. It ran as LSF 156915789. Its core:

```bash
SCR=/scratch/$USER/$LSB_JOBID/palette_live_detect
mkdir -p "$SCR"
"$D/scripts/py" -W ignore -m fisheye.utils.publish_acquisition_live_detect_run "${ARGS[@]}" --apply --activate --result-json "$P/publish_apply.$LSB_JOBID.json"
```

Before submitting, copy the root metadata aside, then submit (source: session
transcript 2026-12-21 03:37Z; job id in
`<ops>/live_detect_proof_20261221/publish_bsub.txt`):

```bash
mkdir -p $P/logs && cp $Z/zarr.json $P/root_zarr_json_before_live_detect.json
ssh -o BatchMode=yes login1-citrus-poller "bsub -J live_detect_publish_cam<serial> -n 4 -W 1:00 -q short -oo $P/logs/publish_apply.%J.out -eo $P/logs/publish_apply.%J.err $P/publish_live_detect_job.sh apply"
```

- `--activate` seals the run selector-eligible and selects it. Without it the
  run is published selector-ineligible beside whatever is active.
- The tool never writes the registry.
- No coordinate correction is applied. The rig's boxes sit about 3 px from
  offline ones in x and y (the rig's resize has no half-pixel term, by the rig
  agent's account; not confirmed by a test). Jeremy, 2026-12-21: "Lets keep
  them as they are for now and defer figuring out what happened".

**Check.** In `publish_apply.<job>.json`: `status: complete`,
`refusals: []`, `publication.selector_activation: complete`, and the row
counts equal the plan's. In the store (wait half a minute after the job ends;
ws1 lags):

```bash
jq '.attributes | {latest, latest_complete}' $Z/detect_runs/zarr.json
```

Both name the new run (read by the author on the proof recording).

**Then the registry.** The review app lists a recording only when the registry
has a canonical detection row for it, and this tool wrote none. Run the ws1
rescan on this one store: `palette-run-keypoints-and-masks`, "Registry
rescan", same command with one store. It ran here at 03:39Z; receipt
`<ops>/live_detect_proof_20261221/registry_rescan_ws1_20261221T033923Z.json`.

### Route B: offline whole-video detection

Use `palette-detect-whole-video` for the procedure. What the December run
used (source: session transcript 2026-12-19 07:09Z; run root
`$ST/unified_detect_batch_20261219_v2` holds its `lsf_submission.json`):

```bash
cd $D && unset PALETTE_REGISTRY_PATH PALETTE_DISABLE_REGISTRY_WRITES PALETTE_LABELING_STORE_PATH
scripts/py -m fisheye.cluster.whole_video_detection --run-label <label> --run-root $ST/<label> \
  --repo $D --registry $REG --recording-id <recording id> [--recording-id <another> ...] \
  --detection-set-id detect_all_available_detect_training_v004 \
  --detection-run-id detect_all_available_detect_training_v004_yolo11n_trt_20260520 \
  --max-concurrent 16 --dry-run --json
```

then the same with `--apply`.

- Raw detection only: no `--include-postprocess`, no `--include-crop`, gate
  off. The gated refinement comes from the dish acceptance, and crops from the
  crop planner.
- The model is Jeremy's choice; v004 is what he approved in December.
- One GPU task per recording on `gpu_l4`, 2 slots, 2:00 limit; then a publish
  job and a registry reconcile job that writes the registry from a node after
  backing it up. Measured: about 150 frames per second, 2.0 GB used.
- The detect run is named `detect_<label>_canonical_v3` and becomes `latest`
  and `latest_complete`.
- The detector returns one box per frame (`max_det: 1` in
  `configs/fisheye/yolo_detect_config.yaml`). When something outside the dish
  scores higher than the fish, the fish is lost in that frame. Two December
  recordings have a bubble at the rim in up to 33% of frames and are still
  not approved. `--max-detections-per-frame N` exists for this; it was
  rehearsed on copies and not run on a real recording.

## Step 3: arena geometry campaign

It publishes two dish candidates into the store and selects neither: the
rig's registered dish (`analysis/arena_geometry_runs/arena-geometry-acquisition-<id>`)
and Palette's own blind fit of the rim from keyframes of the full video
(`analysis/arena_geometry_fit_runs/arena-geometry-fit-review-<id>`). It needs
no detections, so it can run before, after or beside step 2.

**Manifest.** One target per recording (source:
`<ops>/live_detect_proof_20261221/geometry_targets.json`, which ran; the
42-target one is `<ops>/batch/geometry_targets.json`, built by
`<ops>/batch/make_targets.py`):

```json
{
 "schema": "palette.arena_geometry_review_targets.v1",
 "targets": [
  {
   "target_id": "<session>_cam<serial>",
   "recording_id": "<recording id>",
   "recording_dir": "<R>",
   "analysis_zarr": "<Z>",
   "video": "<R>/cams/acquisition/external_recorder/Cam<serial>_external.mp4",
   "summary": "<R>/cams/acquisition/external_recorder/Cam<serial>_external_summary.json",
   "keyframes": "<R>/cams/acquisition/external_recorder/Cam<serial>_external_keyframes.json",
   "acquisition_observation": "<R>/raw/recording_geometry_bundle/recording_geometry_assets/cameras/Cam<serial>/daily_registration/rim_observation/observation.json",
   "geometry_source": "producer-folder",
   "geometry_camera_serial": "<serial>",
   "geometry_arena_id": "<arena_id from the store root>"
  }
 ]
}
```

`geometry_source` `producer-folder` is the one that ran on all 43. The other
source, `citrus-h5`, refused on one recording and was not diagnosed.

**Dry run, then apply** (source: session transcript 2026-12-21 03:40Z;
outputs `<ops>/live_detect_proof_20261221/geometry_dry_run.json` and
`geometry_apply.json`):

```bash
cd $D && [ -z "$(git status --porcelain)" ] && unset PALETTE_REGISTRY_PATH PALETTE_DISABLE_REGISTRY_WRITES PALETTE_LABELING_STORE_PATH
scripts/py -W ignore -m fisheye.cluster.arena_geometry_campaign --manifest $P/geometry_targets.json \
  --run-label <label> --run-root $ST/<label> --repo $D --registry $REG \
  --submit-host login1-citrus-poller --dry-run --json > $P/geometry_dry_run.json 2> $P/geometry_dry_run.err
```

and the same with `--apply`, writing `geometry_apply.json`.

Three jobs: the acquisition candidates (array, `short`, 2 slots), the fits
(array, `gpu_l4`, 2 slots, 1:00) and a registry refresh on a node (`short`).
Measured: candidate 9 to 12 s, fit 76 to 109 s, refresh 10 to 14 s. For many
recordings `--probe-array-concurrency 8` was used.

**Check.** Job ids in `$ST/<label>/lsf_submission.json`; every file in
`$ST/<label>/status/` says `succeeded`; the two groups exist in the store.

**Look at the fits.** Compare each fit with the rig's dish before Jeremy is
asked to accept. In December the fit and the rig dish centres were a median
7 px apart and up to 33 px (0.6 mm); on the worst one the fit lay on the dish
wall and the rig's circle cut across the fish. `<ops>/batch/summarize_fits.py`
and `<ops>/batch/triage.py` are the scripts that made the summary and the
review list. When you draw circles for Jeremy, draw and label both.

## Step 4: Jeremy accepts the dish

This is Jeremy's step. An agent starts the review app when he asks, tells him
it is ready, and verifies the jobs afterwards. An agent never presses Accept
and never submits an approval of its own.

**What must be true first.** The recording has a canonical detection row in
the registry (step 2), and the fit and the rig candidate are published and in
the registry (step 3). Otherwise it is not in the app's queue.

**A queue file** limits the app to the recordings to review (source:
`<ops>/live_detect_proof_20261221/geometry_review_queue.json`, which ran):

```json
{
 "rule": "<one line: why these are listed>",
 "needs_review": [
  {"dataset_id": "<session>:z<12 hex>", "label": "<what Jeremy should see for this row>"}
 ]
}
```

**Starting the app.** Needs Jeremy's word, including for the token. It runs on
ws1 from the deployment (source: session transcript 2026-12-21 03:43Z; it ran
as a background task of that session):

```bash
D=<deployment>; A=/groups/johnson/johnsonlab/jeremy/operations/palette_geometry_review_approvals
L=<ops dir>/geometry_review_server/<name>.log
cd $D && git status --porcelain | wc -l && (umask 077; : > $L) && \
PALETTE_GEOMETRY_REVIEW_TOKEN="$(cat $A/operator_token)" PALETTE_GEOMETRY_REVIEW_PORT=8772 \
exec scripts/run_geometry_review.sh --registry $REG --approval-mode submit --required-ci-success true \
  --palette-repo $D --approval-root $A --submit-host login1-citrus-poller --reviewer "Jeremy Delahanty" \
  --review-queue-json <queue file> --gate-margin-mm 1.5 > $L 2>&1
```

- The token goes from its file into the environment and is never printed.
  Jeremy said on 2026-12-19 to use the existing file. Do not `cat` that file
  on its own, do not echo the variable, and do not `cat` the log: the log
  holds the token inside a URL.
- `--required-ci-success true` states that every required CI check passed on
  the deployment's commit. Pass it only when that is true. Submit mode refuses
  without it.
- The app must run from a deployment that knows everything in the stores it
  shows. An older one refuses newer gate and request versions.
- It listens on `127.0.0.1:8772` on ws1. Jeremy reaches it with
  `ssh -L 8772:127.0.0.1:8772 ws1` and reads the token himself to log in.
- Only one app can hold the port. Stop the one you started, by its task or
  process id, before starting another, and when Jeremy is done.

**What Accept records** is fixed when the app starts (from
`scripts/run_geometry_review.sh`): the gate circle (`--accept-gate`, default
`acquisition`, the rig's dish), the edge relationship
(`--accept-edge-relationship`, default `projected_edges_unresolved`), the
margin (`--gate-margin-mm`, rig's dish only) and the reviewer. Jeremy's
choices in December: the rig's dish plus 1.5 mm. For one recording, where the
rig's circle was displaced, he chose Palette's fit in the app's older form,
which the app now keeps under "Other choices".

**What Accept submits.** One request file,
`$A/requests/geometry_review_approval_<24 hex>.json`, and four jobs on `short`
with a run folder `$A/runs/<request id>/` (read from the proof's
`lsf_plan.json`):

1. `geometry_review_publish`: the reviewed candidate, the comparison, the
   selection and the detection gate;
2. `recording_detect_quality`;
3. `recording_detect_refine`: gated refinement and finalization;
4. `geometry_review_registry_refresh`: backs the registry up into the run
   folder and writes it from a node.

Measured: 81 s for the proof; 98 to 119 s each in the batch. In the store
afterwards, with `<tag>` the first 20 hex digits of the request id:
`analysis/detection_gate_runs/registered_detection_gate_review_<tag>`,
`detect_quality_runs/detect_quality_geometry_review_<tag>`,
`refined_detect_runs/refined_detect_geometry_review_<tag>` (and a `_working`
run beside it). The refined run name is the input of step 5.

**Verify.** `<ops>/batch/verify_app_approvals.py` is the read-only check that
ran after the app approvals on 2026-12-19. For each recent request it reads
the four status files, the gate, the quality labels, the refined row count and
the registry rows. What it requires: four jobs `succeeded`; refined rows equal
the rows quality kept; rows the gate put outside equal the rows quality marked
outside; five registry steps `ok` (`detect_quality`, `refined_detect`,
`registered_detection_gate`, `registered_detection_gate_consumption`,
`arena_geometry_selection`).

`refined_detect_runs` has no `latest` after this. That is how every approved
recording looks; the next step names the run explicitly.

The same decision can be frozen and submitted from the command line
(`fisheye.utils.submit_geometry_review_approval`; the arguments that ran for
the first recording are in `<ops>/geometry_approval/approval_args.sh`). It was
used on 2026-12-19 with Jeremy's stated choices before the app had its Accept
button. The decision values are his. Do not use it to approve on your own.

## Step 5: crop stage planner

Per recording it runs the hybrid crop (which frames can take their pixels
from the rig's crop video, and which must come from the full video), then the
crop geometry run, and one last job writes the targets file for the
keypoint-and-mask planner.

**Manifest** (source: `<ops>/live_detect_proof_20261221/crop_targets.json`,
which ran; `<ops>/batch_nonpigmented/make_session_inputs.py` wrote the
four-camera ones):

```json
{
 "schema": "palette.whole_recording_crop_targets.v1",
 "expected_target_count": 1,
 "targets": [
  {
   "target_id": "<session>_cam<serial>",
   "recording_id": "<recording id>",
   "recording_dir": "<R>",
   "analysis_zarr": "<Z>",
   "refined_detect_run": "refined_detect_geometry_review_<tag>",
   "camera_id": "<serial>",
   "roi_cache_manifest": "/nrs/johnson/palette_staging/flat_roi_cache/<name>/<recording folder>/flat_roi_cache.json"
  }
 ]
}
```

`roi_cache_manifest` is where the next stage will build its cache. Nothing is
written there now except the hybrid crop's small supplement.

**Argument file** (source:
`<ops>/live_detect_proof_20261221/crop_planner_args.sh`, which ran):

```bash
D=<deployment>
ARGS=(
  --manifest <ops dir>/crop_targets.json
  --run-label <label>
  --run-root /groups/johnson/johnsonlab/jeremy/staging/<label>
  --palette-repo <deployment>
  --palette-commit <full 40-character commit>
  --hybrid-crop-run crop_hybrid_<name>_v1
  --geometry-crop-run crop_geometry_<name>_v1
  --submit-host login1-citrus-poller
)
```

**Dry run, then apply** (source: session transcript 2026-12-21 04:20Z and
04:21Z; outputs `crop_dry_run.json` and `crop_apply.json` there):

```bash
source $P/crop_planner_args.sh && cd $D && [ -z "$(git status --porcelain)" ] && unset PALETTE_REGISTRY_PATH PALETTE_DISABLE_REGISTRY_WRITES PALETTE_LABELING_STORE_PATH
scripts/py -W ignore -m fisheye.cluster.whole_recording_crop "${ARGS[@]}" --dry-run --json > $P/crop_dry_run.json 2> $P/crop_dry_run.err
scripts/py -W ignore -m fisheye.cluster.whole_recording_crop "${ARGS[@]}" --apply --json > $P/crop_apply.json 2> $P/crop_apply.err
```

Jobs: `hybrid_crop` per recording (`gpu_l4`, 2 slots, one GPU, 1:00), then
`crop_geometry` (`short`, 2 slots, 0:30), then one `keypoint_mask_targets`
job for the whole manifest. A four-camera session is 9 jobs and took about
3 minutes; the proof's 3 jobs took 72 s.

**What it produces.**

- `crop_runs/<hybrid name>` and `crop_runs/<geometry name>` in each store.
  Both are complete and selector-ineligible; `crop_runs` gets no `latest`.
- `<run root>/keypoint_mask_targets.json`: the manifest for
  `palette-run-keypoints-and-masks`, with each target's `crop_run`,
  `geometry_crop_run` and `roi_provider_record_sha256`.
- The registry is not written. The crop row appears with the rescan after
  keypoints and masks.

**Check.** Every file in `<run root>/status/` says `succeeded`, and
`keypoint_mask_targets.json` exists with the expected number of targets.

## The checks used in the proof

For the live route, `<ops>/live_detect_proof_20261221/proof_check.json`
records what was compared on the proof recording after step 5:

- every crop row takes its pixels from the rig's crop video
  (`source_pixel_kind_counts` has only kind `0`), so nothing came from the
  full video;
- the crop origin equals the rig's live crop origin on every row, and the
  frame index equals the crop video's frame index on every row;
- the crop geometry run has the same rows and boxes as the hybrid run;
- live detect rows = refined rows = crop rows (182,185);
- the refined run's gate is `required` and `applied`.

For the offline route the hybrid crop reports how many rows could not reuse
the rig's crop (blank crop, or the refined box not inside the crop window).
In the batch that was 0 to 3,323 rows per recording.

## What can go wrong

- **Geometry planner refuses the target.** Before `f187827b` it did not accept
  the current layout's recording-level video at all. Use a current deployment.
- **Approval fails at the publish job with a pixel-authority mismatch.** Fixed
  on 2026-12-19 (`8b14b7dd`, `7cfc3993`); an old deployment still fails.
- **Refine fails on a frame count.** One recording's last frames had no
  detection and refinement inferred a short count. Fixed in `51029d483`.
- **A failed approval cannot be resubmitted.** The request is content-addressed
  and submitted once. A retry is a new request (Jeremy accepts again) or a
  reviewed resume of the remaining jobs; `<ops>/batch/resume_approval_refine.py`
  is the one that ran.
- **First crop publication on a store with no `crop_runs` fails with "changed
  crop selector attributes"; a second attempt succeeds.** Reported by the
  implementation agent on 2026-12-19 as an old fault. It did not occur in the
  planner runs recorded here. If it does, report before retrying.
- **The recording does not appear in the app.** The registry lacks its
  detection row or its geometry rows. Check `recording_step_status` read-only.
- **After an approval the app still lists the recording** as
  `comparison_review_required`. Seen on the first recording; a registry state
  quirk, not a failed approval.

## What is not proven or known to fail

- The live route ran on one recording, and a clean one: no failed crops, no
  frame where the rig picked another object. On a recording that was measured
  but not published this way, the live record has 5 frames with no crop and
  44 jumps of 3,200 to 3,600 px. The dish gate and the jump filter are meant
  to drop those; that was not run.
- On a crop run made from a live detect run, only TailCycleNet keypoints have
  been run (2026-12-21, `2026_11_05_17_58_18` Cam2010094, by the
  `palette-tailcycle` agent with its keypoints-only planner branch, not on main
  when written; its report: cache build 202 s for 26.9 GB, prediction 2,409 s,
  all 182,185 rows successful; run root
  `/groups/johnson/johnsonlab/jeremy/operations/tailcyclenet_kp_seed_20261221_v1`).
  The 5-point pose model and masks have not been run on such a crop run.
- A recording stored as several clips stops at arena geometry. The fit, the
  candidate builder and the approval request each accept one video only.
- Approval from Palette's fit alone, for a recording with no rig-registered
  dish, exists as core code only (`--select palette-fit-only`). No review-app
  control, no planner source, no margin, and it has never run on real data:
  every recording without a rig dish is also multi-clip.
- A recording with no full-frame video cannot be processed: the fit and the
  approval both require the video.
- Two of the 43 December recordings (bubble at the rim) have detections and
  geometry but no approval. Offline detection with several boxes per frame,
  which they need, was not run on real data.
- A crop stage where one recording of a session fails was not seen. The
  targets file is then not written for any of them.
- A dish with more than one fish was not attempted.
- The 1.5 mm margin is Jeremy's value "for now". He expects it to depend on
  the rig's configuration and to live in the registry; that is not built.
