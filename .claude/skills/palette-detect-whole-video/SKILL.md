---
name: palette-detect-whole-video
description: Plan, submit and verify Palette detection for registered recordings with the whole-video planner (detect, then optionally detect quality, refined detect and crop geometry) on LSF. Use when a registered recording needs detections, or to check a detection run that was submitted. Planning opens the live registry and submitting starts GPU jobs; both need Jeremy's go-ahead, and unified v2 recordings need it explicitly.
---

# Palette whole-video detection

One planner, `fisheye.cluster.whole_video_detection`, run on `delahantyj-ws1`.
It finds recordings in the registry, writes a plan, and on `--apply` submits
one LSF workflow over SSH to `login1-citrus-poller`:

detect (GPU array) → publish canonical `detect_runs` → detect quality →
refined detect → crop geometry → registry reconcile.

Nothing starts this automatically. A person decides to run it, picks the
recordings and picks the model.

Written 2026-12-02 from the code at main `defa3f97`. The commands below were
read from the code and the planner's `--help`; the author of this skill has not
submitted a run with it.

Updated 2026-12-21 from the records of the planner's first runs on
current-layout ("unified") recordings, 2026-12-19, and the code at `fb8620266`
(head of pull request #557, which merged to main
as `f3e253a63` on 2026-12-21). The author of the
update ran nothing but `--help`. Changed: the "Unified recordings" section,
the resources in Step 5, and the notes marked 2026-12-21. This planner is now
one of two ways to get a detect run; `palette-run-recording-to-crops` has the
other (the rig's live crop record) and the stages that follow.

## Before anything else

- Jeremy says to run detection, and on which recordings. A relayed approval
  from another agent does not count.
- **Unified v2 recordings** (recording ids starting `source_recording_`,
  everything since October 2026): Jeremy's 2026-11-15 intake-only rule was
  set aside by him for the December 2026 run, recording by recording and
  batch by batch. It is still his word that starts each run. See "Unified
  recordings" below before planning one.
- Read `palette-cluster-run-rules` (2026-12-21).
- Work on ws1. Use `scripts/py`. Check `klist` shows a valid ticket.
- `--dry-run` is not read-only. It does two things:
  - It writes `plan.json`, `lsf_plan.json` and five folders into `--run-root`.
  - It opens the live registry read-write, and opening it applies any registry
    migration the deployment's code has that the registry lacks. On 2026-12-02
    the registry was at schema 79 and current main knows 81, so a dry run from
    current main would have migrated the live registry.

  So do Step 2 before the first dry run, and tell Jeremy if the dry run will
  migrate.

## Step 1: a commit-pinned deployment

Always pass `--repo`. Its default is the shared, mutable checkout
`/groups/johnson/johnsonlab/jeremy/gitrepos/palette`, which must not be used
for planned jobs. The planner only checks that `--repo` resolves to a commit;
it does not check that the tree is clean.

Use a deployment made with `scripts/deploy_palette_cluster_worktree.sh` (it
prints the path). The jobs run from this path on the cluster, so it must be
under `/groups`. For unified recordings the commit must include `19322674`:

```bash
git -C <deployment> merge-base --is-ancestor 19322674 HEAD && echo ok
```

## Step 2: will planning migrate the registry?

```bash
cd <deployment> && scripts/py -c "
import sqlite3
from pathlib import Path
from fisheye.flow.intake import latest_migration
c = sqlite3.connect('file:/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite?mode=ro', uri=True)
print('registry schema', c.execute('select max(version) from schema_version').fetchone()[0])
print('deployment knows', latest_migration(Path('.').resolve()))"
```

This opens the registry read-only. If the deployment is ahead, planning
applies the difference. Stop there and ask Jeremy: a migration is a production
schema change and needs his word as its own step, even when it is additive. Do
not run the dry run until he has answered or the numbers match.

If the deployment is behind, the registry code refuses
to write unless every newer migration is recorded as additive; use a newer
deployment instead.

## Step 3: choose the model

The planner needs one registered, successful detect model, named by set and
run. There is no default. List them:

```bash
cd <deployment> && scripts/py -c "
import sqlite3
c = sqlite3.connect('file:/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite?mode=ro', uri=True)
for r in c.execute(\"select set_id, run_id, status, created_utc from training_models where task_type='detect' order by created_utc\"): print(*r)"
```

The model is Jeremy's choice. Do not pick one for him. On 2026-12-02 the
newest was set `detect_all_available_detect_training_v004`.

## Step 4: dry run

```bash
cd <deployment> && scripts/py -m fisheye.cluster.whole_video_detection \
  --run-label <label> \
  --run-root /groups/johnson/johnsonlab/jeremy/staging/<label> \
  --repo <deployment> \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --recording-id <recording id> [--recording-id <another>] \
  --detection-set-id <set> --detection-run-id <run> \
  --include-postprocess --include-crop \
  --dry-run --json
```

- Targets: give `--recording-id` (repeatable) or `--path-contains <text>`. One
  of the two is required.
- `--include-postprocess` adds quality and refined detect. `--include-crop`
  adds crop geometry and turns postprocess on. Without either, the run stops
  at canonical `detect_runs` plus the registry reconcile.
- Dish geometry gate: `--registered-gate-requirement` is `off` by default.
  `if_available` or `required` turn postprocess and crop on; `required` also
  needs `--registered-gate-run <run>`. Whether new recordings should require
  reviewed geometry is not decided. Ask.
- `--max-concurrent` (default 8) caps the GPU array.
- Run names come from the label: `detect_<label>_canonical_v3`,
  `detect_quality_<label>`, `refined_detect_<label>`, `crop_<label>`.

Read the printed summary and `plan.json`. Check `target_count`, the recordings
listed, `array_task_count` (one per whole video, or one per clip for unified
recordings), the model `sha256`, and the four run names. Show Jeremy.

The planner refuses, by design, when:

- a `detect_runs/<name>` or detection artifact of that name already exists in a
  target Zarr;
- the run root already holds a different plan;
- a recording has no usable full-frame stream, or a clip index that does not
  match the sealed frame index;
- the model is not registered as successful with a SHA-256, or its file is not
  visible to the cluster.

Do not work around a refusal. Report its text.

## Step 5: submit

The same command with `--apply` in place of `--dry-run`. It writes
`<run root>/lsf_submission.json` and returns; the jobs chain themselves
through LSF dependencies.

A run root is submitted once. If `lsf_submission.json` exists the planner
refuses. To try again, use a new label and a new run root.

Resources, from `src/fisheye/cluster/native_detection.py` at `fb8620266`: the
detect array runs on `gpu_l4` with 2 slots, one GPU and a 2 hour limit per
task (it was 8 slots until `e7f7eafe`, 2026-12-19; a task used 2.0 GB and
under half a core). Everything else runs on `short` with a 1 hour limit. On
this cluster memory is 15 GB per slot whatever is requested.

The last job, `registry_reconcile`, runs `fisheye.utils.registry_rescan` on an
LSF node. It backs up the registry into `<run root>/registry_backups/` and
then writes the live registry from that node. This is how the planner is
built; it is not the ws1-only writer path that intake uses. Say so when asking
Jeremy to approve a submit.

## Step 6: verify

Exit code 0 from the planner means "submitted", not "done".

1. Jobs: one `bjobs` call over `ssh login1-citrus-poller`, using the ids
   under `job_ids_by_key` in `lsf_submission.json`.
2. `<run root>/status/*.json`: every envelope has `status: succeeded` and every
   `expected_outputs[].exists` is true. There is one envelope per array task.
3. Receipts exist:
   - `<run root>/native_detection/<target>.publication.json`
   - `<run root>/finalization/<target>.refined_detection.json` (postprocess)
   - `<run root>/crop_snapshot/<target>.publication.json` (crop)
   - `<run root>/registry_refresh.json`
4. In the recording's Zarr, read `detect_runs/zarr.json` as plain JSON:
   `latest` and `latest_complete` both name the new detect run. The refined
   and crop runs exist and are complete; they are selector-ineligible by
   design.
5. Registry: `scripts/py -m fisheye.utils.registry_integrity --registry <path>`.

Until all five hold, report the run as submitted or partly complete, and name
what is missing.

## When a job fails

- Read the failed job's status envelope and its `stdout_path` and
  `stderr_path`, which `lsf_submission.json` lists per job.
- A failed publish leaves a failed, selector-ineligible run and restores the
  previous selectors. Retry under a new label.
- There is no resume for this planner. A retry is a new label and a new run
  root, and it runs the GPU work again. Because the detect run name comes from
  the label, the old partial run does not block the new one.
- Do not delete run groups, status files or receipts from a failed run to make
  a retry fit. Report and ask.

## Unified recordings

Rewritten 2026-12-21. The planner ran on 43 unified recordings on 2026-12-19
and every task succeeded on the first try, with no change to the planner.

How the planner treats them (PR #491, `19322674`):

- Every unified recording is a clip collection, including ordinary one-file
  recordings (one clip). The planner makes one GPU task per clip and assembles
  one recording-level `detect_runs`.
- It refuses a camera mismatch, frame counts that do not sum, a missing clip,
  and a clip index that does not match the sealed frame index.

What ran (source: the run's session transcript, 2026-12-19 07:09Z; the run
root `/groups/johnson/johnsonlab/jeremy/staging/unified_detect_batch_20261219_v2`
holds its `plan.json` and `lsf_submission.json`):

```bash
cd <deployment> && unset PALETTE_REGISTRY_PATH PALETTE_DISABLE_REGISTRY_WRITES PALETTE_LABELING_STORE_PATH
scripts/py -m fisheye.cluster.whole_video_detection --run-label unified_detect_batch_20261219_v2 \
  --run-root /groups/johnson/johnsonlab/jeremy/staging/unified_detect_batch_20261219_v2 \
  --repo <deployment> --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --recording-id <id> [--recording-id <id> ...] \
  --detection-set-id detect_all_available_detect_training_v004 \
  --detection-run-id detect_all_available_detect_training_v004_yolo11n_trt_20260520 \
  --max-concurrent 16 --apply --json
```

- Raw detection only: no `--include-postprocess`, no `--include-crop`, gate
  off. For unified recordings the gated refinement comes from Jeremy's dish
  acceptance and the crops from the crop planner; both are in
  `palette-run-recording-to-crops`. `--include-postprocess` and
  `--include-crop` were not run on a unified recording.
- Measured: about 150 frames per second. 181,262 frames took 20 minutes;
  the longest recording, 544,032 frames, about 60 minutes against the 2 hour
  limit. 42 recordings took 30.8 GPU-hours and 2 h 20 min of wall time at 16
  at once.
- 17,021,965 frames in the batch; 0.31% had no detection.
- All five checks of Step 6 held on the first recording.

Known faults in the output:

- The detector returns one box per frame (`max_det: 1` in
  `configs/fisheye/yolo_detect_config.yaml`). Where something outside the dish
  scores higher than the fish, the fish is lost in that frame. One recording
  has a bubble at the rim detected in 33% of frames, another in 6,912 frames.
  Those two have not been through dish acceptance.
- `--max-detections-per-frame N` exists for that (from `--help`). It was
  rehearsed on scratch copies and not run on a real recording. With more than
  one box per frame and no dish gate, detect quality marks every box in such
  a frame as over the expected count; use it only together with the gated
  path.
- The detect run names the acquisition camera frame as its pixel authority,
  where older recordings name the continuous coordinate frame. The geometry
  comparison and the gate were changed to accept that (`8b14b7dd`,
  `7cfc3993`). Jeremy decided to leave the detection side as it is.

What is not known:

- A unified recording stored as more than one clip was not run.
- Multi-fish recordings and recordings with no full-frame video were not
  considered here.

## Do not use instead

These are retired or refuse at run time, though some docs and
`palette plan` still point at them: `scripts/submit_detect_batches_bsub.sh`,
`scripts/submit_detect_artifact_quality_refine_bsub.sh`, `palette detect`,
`run_detect_with_registry_model`, `run_recording_analysis_pipeline`.

The clipped planners (`scripts/run_clipped_inference_dag.sh`,
`fisheye.cluster.native_detection_campaign`) take a hand-written manifest.
On 2026-12-02 they did not accept unified recordings. `fb8620266` carries an
index resolver for them from pull request #581; whether they now accept
unified recordings was not checked for the 2026-12-21 update. They have no
skill yet.
