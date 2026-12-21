---
name: palette-run-keypoints-and-masks
description: Plan, submit, verify and register Palette keypoint and subject-mask inference for whole recordings with the whole-recording planner (fisheye.cluster.whole_recording_analysis) — the targets manifest from the crop stage, the padded pose input contract, the blob-based eye split, keypoint bundle activation and coordinate successor inside the plan, the ROI cache, run limits, validation, and the workstation registry rescan afterwards. Use when recordings have crop runs and need keypoints and masks, or to check or register a run that was submitted. Planning opens the live registry and submitting starts GPU jobs and changes keypoint authority; each needs Jeremy's go-ahead.
---

# Palette keypoints and subject masks for whole recordings

One planner, `fisheye.cluster.whole_recording_analysis`, run on
`delahantyj-ws1`. For every recording in its manifest it plans these jobs:

```
cache_bundle ─┬─> predict ─> refine ─┐
              └─> mask_infer ────────┴─> keypoint_bundle_activation
                                              └─> keypoint_coordinate_successor
mask_infer + keypoint_coordinate_successor ─> mask_finalize ─> mask_publish
all recordings' mask_publish ─> analysis_validate ─> roi_cache_cleanup (optional)
```

What that leaves in each store: raw, quality and refined keypoint runs and a
body-frame run, activated together as the recording's keypoint bundle; a
keypoint "coordinate successor" (the same keypoints republished in the form
masks and eye angles bind to); raw and refined subject masks, a quality run
and a cache run, tied together as a mask bundle that is published but not
activated. It writes nothing to the registry.

Words: a **store** is the recording's `<name>_analysis.zarr`. A **run** is one
named output group in it. A **bundle** is a set of runs that belong together
and are selected as one. **Activation** writes into the store's root which
bundle is the one to use (its authority). The **ROI cache** is one large
temporary file per recording on `/nrs` holding every crop, decoded once.

Written 2026-12-21 from the code at `fb8620266` (head of pull request #557, which merged to main
as `f3e253a63` on 2026-12-21) and from the records of 19 to 21 December 2026.
What ran, and the author of this skill ran none of it:

- The plan order above ran once, on one recording
  (`2026_10_17_12_06_15` Cam2010093, 2026-12-21, deployment `a15b81cc`): 9
  jobs, all succeeded, validation ok.
- The 28-recording batch of 2026-12-20 ran an older order from deployments
  `64157403` and `25e1a96a`: no activation, no successor, the unpadded pose
  input and the nearest-keypoint eye split. Its times and its registry rescans
  are used below. Its masks cannot feed eye angles.

Commands say where they are copied from: a file that ran, the run's session
transcript (with the result file that shows it ran), `--help`, or the code.
`<ops>` is
`/groups/johnson/johnsonlab/jeremy/operations/unified_pipeline_walkthrough_20261219_v1`.

## Before anything else

- Read `palette-cluster-run-rules`.
- Jeremy says which recordings and which models, in the session doing it.
- Holds in force on 2026-12-21:
  - Pigmented (AB) fish: no keypoint or mask runs until a new pose model is
    trained. Jeremy, 2026-12-19: "we shouldn't run keypoints and masks across
    all fish yet, we need more training data in place and a new model trained
    before we continue." He narrowed it the same day to pigmented fish ("we
    should try running it for all non-pigmented fish"). The pose model was
    trained with no AB fish and returned no pose on 5 to 14% of frames of two
    AB recordings.
  - The re-run of the 28 phototaxis recordings with the settings below is
    planned and not approved.
- The recordings have finished `palette-run-recording-to-crops`. You hold
  `<crop run root>/keypoint_mask_targets.json`.
- Do rule 2 (schema check). This planner opens the registry when it plans.
- Check space on `/nrs`: `df -h /nrs/johnson`. The ROI cache is about 25 GB
  per 181,000 frames and 80 GB per 543,000. A four-camera session of
  90-minute recordings (543,000 frames each at 100 frames per second) needs
  about 320 GB while it runs. That is why the batch ran one session at a time.
- Nothing else is running on the same stores (rule 14).

## Step 1: the targets manifest

The crop stage writes it. One target looks like this (source:
`<ops>/component_canary_20261221/targets.json`, which ran):

```json
{
 "schema": "palette.whole_recording_keypoint_targets.v1",
 "expected_target_count": 1,
 "targets": [
  {
   "analysis_zarr": "<Z>",
   "crop_run": "crop_hybrid_<name>_v1",
   "geometry_crop_run": "crop_geometry_<name>_v1",
   "recording_dir": "<R>",
   "recording_id": "<recording id>",
   "roi_cache_manifest": "/nrs/johnson/palette_staging/flat_roi_cache/<name>/<recording folder>/flat_roi_cache.json",
   "roi_provider_record_sha256": "<digest written by the crop stage>",
   "target_id": "<session>_cam<serial>"
  }
 ]
}
```

- `crop_run` is the hybrid crop run: where each frame's pixels come from.
- `geometry_crop_run` is the crop geometry run: the box of each frame, with
  the manifest the keypoint and mask finalizers require.
- Do not write `roi_provider_record_sha256` by hand. Use the crop stage's file.

## Step 2: models and the pose input contract

**Pose model.** Named by registry set and run. What ran:

- `--model-set-id pose_all_registry_reviewed_v2_keypoints_20260520_v001`
- `--model-run-id pose_all_registry_reviewed_v2_kpt5_warm_v2_20260520_retry2`

A 5-point model (swim bladder, both eyes, snout tip, tail tip). The model is
Jeremy's choice.

**Pose input contract.** A JSON file that says how a crop becomes the
network's input. Use the padded one that sits beside the model:

```
/groups/johnson/johnsonlab/jeremy/models/pose/pose_all_registry_reviewed_v2_keypoints_20260520_v001/pose_all_registry_reviewed_v2_kpt5_warm_v2_20260520_retry2/pose_model_input_contract.json
```

Why padded: the crops are 384 x 384 and the model was trained on 512 x 512.
Fed 384 as it is (the August contract, used for the 28-recording batch), the
eye keypoints sat a median 4.47 px from the centre of the eye's mask blob.
Padded to 512 (64 px on each side) the same recording gave 2.32 px, and rows
with no pose fell from 396 to 126 of 543,571
(`<ops>/keypoint_pad512_canary_20261220/eye_keypoint_to_blob_centre_padded_vs_unpadded.json`).

The contract is schema v4 and lists the Ultralytics versions it was checked
on. A node runs 8.3.169, ws1 8.3.214; the file approves both since
2026-12-20. Check the file is the one that ran (read by the author on
2026-12-21):

```bash
sha256sum <contract path>
```

`55c2fe670fbc79655abd1ad8506e7926a578a0721f077d97e174584834dfccd5`. A different
digest means the contract was rebuilt; ask the pose trainer what changed. If a
prediction job refuses with "Installed Ultralytics version is not an approved
runtime", do not work around it; report.

**Mask model.** Not named on the command line. The planner resolves it from
the registry by coverage class. Read which one the plan picked before
submitting.

## Step 3: the options that matter

All from `--help` at `fb8620266`; the values are the ones that ran in
`<ops>/component_canary_20261221/planner_args.sh`.

- `--mask-eye-assignment-method subject_eyes_union_component_assignment_v1`.
  The mask network outputs both eyes as one class; finalization splits it into
  left and right. The default (`subject_eyes_union_keypoint_assignment_v1`)
  gives each pixel to the nearest eye keypoint, which cut an eye on 17% of rows
  and discarded a whole eye on 2.3% with unpadded keypoints (3.7% and 0.7%
  with padded). The component method keeps each connected blob whole: 99.965%
  of two-blob rows match the raw blobs, none cut
  (`<ops>/component_canary_20261221/eye_split_outcome_three_runs.json`). Eye
  angles v6 refuse masks made with the default.
- `--replace-active-keypoint-raw-run RAW_RUN`. The plan activates the new
  keypoint bundle. If the store already has an active keypoint bundle, the
  plan refuses unless this names that bundle's raw run exactly. Find it (read
  by the author on the canary recording):

  ```bash
  jq -r '.attributes.keypoint_bundle_authority.members.raw_keypoints.run_id' $Z/zarr.json
  ```

  `null` means no bundle is active and the option must be left out (a name
  that matches no target is refused too). Replacing an active bundle is an
  authority change; say so when asking Jeremy.
- `--roi-cache-policy build` adds the cache build to the plan
  (`--cache-ncores 2 --cache-mem-gb 30` ran). `existing` uses caches already
  at the manifest's paths.
- `--cleanup-roi-caches-after-success` adds a last job that deletes the plan's
  caches once validation has passed. Use it unless someone else needs the
  cache. It cannot be combined with `--no-analysis-validation`.
- `--prediction-walltime 2:00 --mask-inference-walltime 4:00`. Without them
  the two GPU jobs get the queue's 120 minutes. Mask inference on 543,000
  frames takes 73 to 85 minutes and padded prediction about 32, so the default
  would hold today, but a longer recording would be killed.
- `--max-active-targets N` limits how many recordings are in flight (from
  `--help`; not used in the records).
- `--submit-host login1-citrus-poller`. Without it `--apply` calls `bsub` on
  ws1, which has none.
- `--run-label` names the keypoint runs, `--mask-run-label` the mask runs.
  Names in the store follow from them: `keypoints_<label>`,
  `keypoint_quality_<label>`, `refined_keypoints_<label>`,
  `body_frame_<label>`, `keypoints_coordinate_successor_<label>`;
  `subject_masks_unet_registry_<mask label>`,
  `refined_subject_masks_smart_finalizer_<mask label>`,
  `subject_mask_quality_<mask label>`, `subject_mask_cache_<mask label>`,
  `subject_mask_bundle_<mask label>`.

There is no option to run keypoints without masks, or to redo mask
finalization from stored raw masks. A plan always infers both.

## Step 4: the argument file

Keep the arguments in a file in the operations folder (source:
`<ops>/component_canary_20261221/planner_args.sh`, which ran; shown with the
recording-specific values replaced):

```bash
D=<deployment>
ARGS=(
  --manifest <crop run root>/keypoint_mask_targets.json
  --run-label <keypoint label>
  --mask-run-label <mask label>
  --run-root /groups/johnson/johnsonlab/jeremy/staging/<run root name>
  --palette-repo <deployment>
  --palette-commit <full 40-character commit>
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite
  --model-set-id pose_all_registry_reviewed_v2_keypoints_20260520_v001
  --model-run-id pose_all_registry_reviewed_v2_kpt5_warm_v2_20260520_retry2
  --model-input-contract <padded contract path from step 2>
  --roi-cache-policy build --cache-ncores 2 --cache-mem-gb 30
  --prediction-walltime 2:00 --mask-inference-walltime 4:00
  --mask-eye-assignment-method subject_eyes_union_component_assignment_v1
  --replace-active-keypoint-raw-run <active raw run, only if one is active>
  --cleanup-roi-caches-after-success
  --submit-host login1-citrus-poller
)
```

The canary's own file has no cleanup line, because its cache was kept for
another agent's run. The cleanup flag ran in every batch session
(`<ops>/batch_nonpigmented/<session>/keypoint_mask_planner_args.sh`).

## Step 5: dry run

Source: session transcript 2026-12-21 00:55Z; output
`<ops>/component_canary_20261221/dry_run.json`.

```bash
source $C/planner_args.sh && cd $D && [ -z "$(git status --porcelain)" ] && unset PALETTE_REGISTRY_PATH PALETTE_DISABLE_REGISTRY_WRITES PALETTE_LABELING_STORE_PATH
scripts/py -W ignore -m fisheye.cluster.whole_recording_analysis "${ARGS[@]}" --dry-run --json > $C/dry_run.json 2> $C/dry_run.err
```

About 15 s. It writes `plan.json` and `lsf_plan.json` into the run root and
opens the registry. Read in `dry_run.json`, and show Jeremy:

- `target_count`, and the job list in `lsf_workflow.jobs`. For one recording
  the canary's plan was:

  | Job | Queue | Slots | Limit | Waits on |
  |---|---|---|---|---|
  | `cache_bundle` | `gpu_l4` | 2 | 2:00 | |
  | `predict` | `gpu_l4` | 4 | 2:00 | `cache_bundle` |
  | `refine` | `short` | 4 | 1:00 | `predict` |
  | `mask_infer` | `gpu_l4` | 8 | 4:00 | `cache_bundle` |
  | `keypoint_bundle_activation` | `short` | 2 | 1:00 | `refine`, `mask_infer` |
  | `keypoint_coordinate_successor` | `short` | 4 | 1:00 | activation |
  | `mask_finalize` | `short` | 16 | queue default | `mask_infer`, successor |
  | `mask_publish` | `short` | 8 | 1:00 | `mask_finalize` |
  | `analysis_validate` | `short` | 1 | 1:00 | `mask_publish` |

- In the `predict` job's command: `--model-input-size 512
  --network-input-size 512 --model-input-transform-mode pad_to_size`.
- In `mask_finalize`: `--assignment-keypoint-group keypoints_runs`,
  `--assignment-keypoints-run keypoints_coordinate_successor_<label>` and
  `--eye-assignment-method subject_eyes_union_component_assignment_v1`.
- In `keypoint_bundle_activation`: `--replace-active-raw-run` only where you
  expect it.
- `deferred_registry_update.status` is `deferred_to_workstation_rescan`. Its
  `rescan_argv` lists the stores for step 9.
- `roi_cache_cleanup_job_key` is set if you asked for cleanup.

The plan refuses, by design (read in the code), when: a planned keypoint or
mask output or the successor already exists in a store; a different keypoint
bundle is active and not named; a store's root carries a leftover activation
lease from an activation that died; a job asks for more than its queue
allows; the run root already holds a different plan. `--apply` refuses a run
root that already has `lsf_submission.json`. Do not work around a refusal.
Report its text.

## Step 6: submit

The same command with `--apply`, writing `apply.json` (source: session
transcript 2026-12-21 00:56Z; job ids in
`<ops>/component_canary_20261221/job_ids.txt`). It returns once the jobs are
submitted; they chain through LSF dependencies. The run root gets
`lsf_submission.json` with each job's id and log paths.

## Step 7: what each job does, and how long

| Job | What it does | 543,000 frames | 181,000 frames |
|---|---|---|---|
| `cache_bundle` | Decodes every crop once into one flat file on `/nrs` that both networks read | 500 to 590 s, 80 GB file | 98 s, 26 GB |
| `predict` | Pose network over the cache; writes a terminal artifact in the run root | 1,900 to 1,930 s padded (1,330 to 1,740 s unpadded), 2 GB host memory | 511 s unpadded |
| `refine` | Publishes the four keypoint members into the store | 65 to 82 s | 49 s |
| `mask_infer` | Mask network over the cache; writes raw mask shards into the store | 4,400 to 5,080 s | 1,533 s |
| `keypoint_bundle_activation` | Plans, then applies, the root `keypoint_bundle_authority` for the four members | 22 s | not run |
| `keypoint_coordinate_successor` | Inspects, then publishes, `keypoints_coordinate_successor_<label>` | 304 s, 1 GB | not run |
| `mask_finalize` | Splits eyes, cleans components, writes the refined draft | 810 to 1,065 s, peak 22.5 to 25.8 GB | 352 s, 22 GB |
| `mask_publish` | Publishes raw, refined, quality and cache runs and the bundle | 1,270 to 1,400 s, 4.5 GB | 440 s |
| `analysis_validate` | Checks every target (step 8) | 29 to 115 s | 7 s |
| `roi_cache_cleanup` | Deletes the plan's caches | 9 s | |

One 543,000-frame recording took 2 h 12 min in all in the canary. A
four-camera session of that length took 2 h 03 to 2 h 12 min in the batch
(older order, 26 jobs), because the cameras run side by side. Times are from
`<ops>/batch_nonpigmented/session_log.md` and the canary's records.

Activation waits on both `refine` and `mask_infer` on purpose: nothing else
writes the store while its authority changes.

Watch with one `bjobs` call for all ids, no more than once a minute (rule 3).
Each job writes `<run root>/status/<target>.<stage>.<job id>.json` when it
ends.

## Step 8: validation

`<run root>/validation/analysis_validation.<job id>.json` (schema
`palette.whole_recording_analysis_validation.v3`). Read by the author from the
canary's file:

```bash
jq 'del(.targets)' <run root>/validation/analysis_validation.*.json
```

Required: `status: ok`, `ok_count` equal to `target_count`, `invalid_count`
0, `component_completeness_status: passed`. Per target it checks that the
exact named runs are complete; that the masks' eye assignment names the
keypoint successor under `keypoints_runs` and resolves directly; the raw mask
probabilities; the refined dense masks and their whole-run presence counts;
sampled contours; the refined mask contract; and the bundle.

Then read, per target:

- `<run root>/keypoints/activation/<target>.apply.json`: `status: activated`,
  and the `generation` you expect (first activation 1; a replacement adds 1).
- `<run root>/keypoints/successor/<target>.apply.json` exists.
- If cleanup was asked: `<run root>/cleanup/*.json` has `status: deleted` and
  the paths are gone.

And in the store (read by the author on the canary recording):

```bash
jq -c '.attributes.preprocessing.document.model_input_transform | {name, native_shape_hw, model_shape_hw}' $Z/keypoints_runs/keypoints_<label>/zarr.json
jq -c '.attributes.subject_mask_scientific_identity.payload.inference_contract | {eye_left: .component_sources_and_policies.eye_left.assignment_method, group: .eye_assignment_contract.assignment_keypoint_group, run: .eye_assignment_contract.assignment_keypoints_run}' $Z/refined_subject_masks_runs/refined_subject_masks_smart_finalizer_<mask label>/zarr.json
```

Expected: `pad_to_size`, `[384,384]`, `[512,512]`; the component method,
`keypoints_runs`, and the successor's name.

Validation does not look at the science. Nobody has checked keypoints or
masks by eye across a batch. For a first run on a new kind of recording, look
at some frames, and at the share of rows with no pose.

## Step 9: registry rescan

The plan wrote nothing to the registry. After validation, one rescan on ws1
registers the runs. It needs Jeremy's word (rule 9); in the batch he gave a
standing go for "after each session validates".

Use a deployment whose registry code matches the live schema (rule 2).

Source: session transcript 2026-12-20 04:15Z; receipt
`<ops>/batch_nonpigmented/2026_10_17_12_06_15/registry_rescan_ws1_20261220T041517Z.json`.
`$Z` is the list of stores from the plan's `deferred_registry_update`.

```bash
REG=/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite
TS=$(date -u +%Y%m%dT%H%M%SZ)
cd $D && [ -z "$(git status --porcelain)" ] && (umask 077; env -u PALETTE_REGISTRY_PATH -u PALETTE_DISABLE_REGISTRY_WRITES -u PALETTE_LABELING_STORE_PATH \
  flock /tmp/palette-registry-writer.lock scripts/py -W ignore -m fisheye.utils.registry_rescan --registry $REG \
  --reconcile-step-status --safe-shadow-publish \
  --backup-path /groups/johnson/johnsonlab/jeremy/registries/backups/palette_registry_before-ws1-rescan-<what>-$TS.sqlite \
  --local-temp-root /tmp/palette-registry-shadows --fail-on-error \
  --result-json <ops dir>/registry_rescan_ws1_$TS.json $Z)
```

- `flock /tmp/palette-registry-writer.lock` is the ws1 host lock intake's
  registrar takes. The rescan waits for it instead of racing the registrar.
- `--safe-shadow-publish` changes a local copy under `/tmp`, runs the full
  integrity check on it, and replaces the live file only if the live file has
  not changed meanwhile. `--backup-path` is required with it and is written
  first.
- Name the backup for what you rescanned. Backups are about 90 MB each and are
  not yours to delete.
- Give it only the stores you processed. It rewrites their rows.

Then check (source: session transcript 2026-12-21 03:39Z):

```bash
scripts/py - <<'EOF'
import sqlite3
c=sqlite3.connect('file:/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite?mode=ro',uri=True)
print("step-status rows total:", c.execute("select count(*) from recording_step_status").fetchone()[0], "user_version", c.execute("pragma user_version").fetchone()[0])
for r in c.execute("select step_name, status, run_name, coverage_pct from recording_step_status where dataset_id='<dataset id>' and status!='na' order by step_name"): print(r)
EOF
scripts/py -m fisheye.utils.registry_integrity --registry $REG
```

In the receipt: `status: complete`, `errors: []`, `updated_count` equal to the
number of stores. In the rows: `crop`, `keypoints`, `refined_keypoints`,
`subject_masks` and `refined_subject_masks` are `ok` with the new run names.
The integrity check reports `ok` and 0 foreign-key issues.

## What can go wrong

- **Prediction refuses on the Ultralytics version.** The node's environment is
  not on the contract's list. Seen 2026-12-20. The cache job has already
  built 80 GB that the plan's cleanup will not delete, because validation
  never ran. Report; a retry is a new label and run root, and can use
  `--roi-cache-policy existing`.
- **A plan stops part way through submission.** Seen when a job asked `short`
  for 2:00. Fixed (`daf56f871`); the dry run now refuses.
- **Mask finalization hangs with no CPU use.** Seen 2026-12-19: forked workers
  blocked inside OpenCV. Fixed with spawn pools (`35fa51f4c`). If a
  finalization shows seconds of CPU after tens of minutes, it is hung.
- **Validation fails with `MissingCompletionEpochError`.** Seen on the first
  recording: the mask families had no completion stamp. Fixed in the publisher
  (`24f0727ab`). The repair on that one store was a separate, approved step.
- **The rescan refuses on the size of the root `zarr.json`.** Seen at 4.8 MB
  against a 4 MiB bound. Fixed (`be0c16f1b`, bound now 256 MiB). Roots reach
  34 MB on a recording with several runs.
- **Registry shows `refined_keypoints` or `refined_subject_masks` as `na`
  although the runs exist.** The rescan ran from code older than `25e1a96ac`.
- **Activation or successor result reports `unexpected_warning_count` 10.**
  Zarr warnings about `clips` and two receipt files not being Zarr members.
  Noise; the list of expected warnings was not yet extended.
- **A job fails.** Read its status file and the log paths in
  `lsf_submission.json`. There is no resume in the planner. Jobs after the
  failed one are cancelled. Do not delete partial runs to make a retry fit.
  The December recoveries were hand-built resume scripts, each approved
  (`<ops>/keypoints_masks/resume_after_refine_failure.py` is one); they are
  records, not tools.

## What is not proven or known to fail

- The plan order with activation and successor ran on one recording. A plan
  with several recordings in that order was not run.
- Pigmented fish: on hold. On two AB recordings the pose model gave no pose on
  14% and 5% of frames (unpadded input); failures concentrate on fish lying
  horizontally in the frame.
- Padding removed a constant offset, not the error on strongly bent fish: on
  tail bends over 120 degrees the padded eye keypoints are still a median 5.9
  px from the blob centre (another agent's measurement on 60,000 rows).
- The mask network puts "swim bladder" on the dish wall on some frames (2,002
  rows more than 20 px from the keypoint on the canary recording).
- The 28 batch recordings hold masks assigned from refined keypoints with the
  default split. They validated and are registered, and they are the wrong
  input for eye angles. Whether their stored raw mask output is complete on
  all 28 was checked on one recording only.
- Nothing downstream reads the mask quality run's "usable" flags today.
- The successor refuses a keypoint run that was not made by an Ultralytics
  model unless the deployment has pull request #597 (in `fb8620266`; not in
  `a15b81cc`). A 19-point TailCycleNet keypoint run through this planner was
  not run.
- The prediction job still opens the registry on the node to resolve the
  model.
- Whether file locks hold between nodes was not verified; the plan avoids
  needing them by ordering its jobs.
- Deleting a kept cache by hand
  (`fisheye.cluster.whole_recording_analysis_cache_cleanup <plan.json> --apply`,
  from `--help`) is not in the records. The canary's 80 GB cache was still on
  `/nrs` when this was written.
- The byte comparison of published against draft mask files was run for
  session 1 of the batch and the first canary only.
- `docs/cluster_batching_guide.md` still describes mask finalization as
  waiting on keypoint refinement. That paragraph predates the order above.
