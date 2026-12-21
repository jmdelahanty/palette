---
name: palette-pipeline-map
description: Map of Palette's pipeline from rig recording to eye angles and export — which stage follows which for a current-layout ("unified") recording, what host each runs on, which hand-offs are automatic, which need Jeremy, and which are unproven or not possible yet. Use to orient before running any stage, to answer "what comes next for this recording", or to find the skill for a step.
---

# Palette pipeline map

Reference only. This skill runs nothing. First assembled 2026-11-17 from code
at main `8d5d7809`. The route for current-layout recordings was rewritten on
2026-12-21 from the records of the first run of that route (19 to 21 December
2026) and the code at `fb8620266` (head of pull request #557, which merged to main
as `f3e253a63` on 2026-12-21). Automation state changes; re-check an edge before relying on it.

A **current-layout** recording, also called "unified" or "v2", is anything
recorded since October 2026. Its recording id starts `source_recording_`. A
**store** is the recording's `<name>_analysis.zarr`.

## The short version

- Only intake is automatic: a sealed delivery in staging is imported and
  registered without a person.
- The transfer that puts the delivery in staging is run by hand on the rig.
- Nothing fires after registration. Every later stage is launched by a person
  from ws1, with Jeremy's go-ahead, from a commit-pinned deployment.
- Inside one launched plan, the jobs chain themselves through LSF
  dependencies.
- One step is Jeremy's and no one else's: accepting the dish in the review
  app.
- For current-layout recordings the route now runs from intake to eye angles.
  It reached eye angles on one recording. No export can be made yet.

How far the route had run on 2026-12-21, of about 254 current-layout
recordings:

| Reached | Recordings |
|---|---|
| Detect run and arena geometry | 44 |
| Dish accepted, gated refined detection | 42 |
| Crop runs | 31 |
| Keypoints and masks, validated and registered | 30 (28 non-pigmented, 2 pigmented) |
| Keypoints and masks in the current plan order, mask bundle active, subject shape, eye angles | 1 |
| Any Parquet export | 0 |

## Workload diagram

Thick arrows run automatically today. Thin arrows are launched by a person.
Dotted arrows are not possible yet. Hexagons are human decisions.

```mermaid
flowchart TD
  subgraph RIG["Rig (pancake0 / omnifin0)"]
    record["Record session<br/>full-frame video, live crop video<br/>and crop record, Citrus H5"]
    sealrig["Finalize and seal folder<br/>receipts, validation log"]
    transfer{{"Operator runs transfer<br/>transfer_as_domain_user.sh"}}
  end

  subgraph WS1["delahantyj-ws1 — registry writer, planners run here, no bsub"]
    poller["Poller, cron every 5 min<br/>claims marker in staging"]
    registrar["Registrar, cron every 5 min<br/>register_completed_imports"]
    registry[("palette_registry.sqlite")]
    accept{{"Jeremy accepts the dish<br/>review app, one Accept button"}}
    maskact{{"Mask bundle activation<br/>plan, then apply"}}
    rescan["Registry rescan<br/>after a stage validates"]
    labeling{{"Labeling review<br/>web app, Apply, palette approve"}}
    train["Train model<br/>ws1 GPU only, no LSF path yet"]
    promote{{"Promote model package<br/>promote_registered_model"}}
  end

  subgraph LSF["LSF cluster, reached through login1-citrus-poller"]
    import["Import job<br/>organize, per-camera Zarr, receipt"]
    livedetect["Detect run from the rig's<br/>live crop record (one CPU job)"]
    detect["Offline whole-video detection<br/>(GPU)"]
    geometry["Arena geometry campaign<br/>rig dish + Palette's rim fit"]
    gated["Gate, detect quality,<br/>gated refined detection"]
    crop["Crop stage<br/>hybrid crop, crop geometry,<br/>targets file"]
    kp["ROI cache, keypoints,<br/>keypoint bundle activation,<br/>coordinate successor"]
    masks["Mask inference, finalization,<br/>bundle publication, validation"]
    shape["Subject shape"]
    eyes["Eye angles v6<br/>plan with receipt, then apply"]
    behavior["Tracks, kinematics,<br/>bouts, tail"]
    export["Parquet export"]
    trainzarr["Training Zarr import<br/>and review bootstrap"]
  end

  record ==> sealrig --> transfer
  transfer ==> poller ==> import ==> registrar ==> registry

  registry -.->|"no trigger exists"| livedetect
  registry --> livedetect --> rescan
  registry --> detect
  registry --> geometry
  livedetect --> accept
  detect --> accept
  geometry --> accept
  accept ==> gated
  gated --> crop
  crop --> kp
  kp ==> masks
  masks --> rescan --> registry
  masks --> maskact --> shape --> eyes
  eyes -.->|"v6 runs not eligible"| export
  masks -.->|"never run on current layout"| behavior -.-> export

  registry --> trainzarr --> labeling
  kp --> labeling
  masks --> labeling
  labeling --> train --> promote
  promote --> detect
  promote --> kp
  promote -->|"Orange builds TensorRT engine"| record
```

## Stages for a current-layout recording

"Jeremy" in the fourth column means his explicit go-ahead in the session
doing the work (see `palette-cluster-run-rules`). "His decision" means the
act itself is his.

| # | Stage | Where it runs | Started by | State on 2026-12-21 | Skill |
|---|---|---|---|---|---|
| 0 | Record, finalize, seal | rig | operator | Routine | — |
| 0 | Transfer to staging | rig | operator, by hand | Routine | — |
| 1 | Intake: poll, import, register | ws1 cron + LSF | marker in staging | Automatic through registration; nothing after | `palette-intake-status` |
| 2a | Detect run from the rig's live crop record | one LSF CPU job, then a ws1 registry rescan | agent, Jeremy's go | Proven on 1 clean recording | `palette-run-recording-to-crops` |
| 2b | Offline whole-video detection | LSF GPU | agent, Jeremy's go | Ran on 43 | `palette-detect-whole-video` |
| 3 | Arena geometry campaign | LSF (one GPU job per recording) | agent, Jeremy's go | Ran on 44; single-clip recordings only | `palette-run-recording-to-crops` |
| 4 | Dish acceptance | review app on ws1 | Jeremy: his decision | 42 accepted | `palette-run-recording-to-crops` |
| 5 | Gate, detect quality, gated refined detection | LSF | automatic on Accept | Ran on 42 | `palette-run-recording-to-crops` |
| 6 | Crop stage: hybrid crop, crop geometry, targets file | LSF | agent, Jeremy's go | Ran on 31 | `palette-run-recording-to-crops` |
| 7 | ROI cache, keypoints, keypoint bundle activation, coordinate successor | LSF GPU + CPU | agent, Jeremy's go; one plan with stage 8 | Current order ran on 1; older order on 30 | `palette-run-keypoints-and-masks` |
| 8 | Mask inference, finalization, bundle publication, validation | LSF GPU + CPU | automatic inside the plan of stage 7 | Same | `palette-run-keypoints-and-masks` |
| 9 | Registry rescan | ws1 only | agent, Jeremy's go | Ran after every validated session | `palette-run-keypoints-and-masks` |
| 10 | Mask bundle activation | ws1 | agent, Jeremy's go; plan reviewed first | Ran on 1 | `palette-run-eye-angles` |
| 11 | Subject shape | LSF | agent, Jeremy's go | Ran on 1 | `palette-run-eye-angles` |
| 12 | Eye angles v6 | LSF, two jobs | agent, Jeremy's go | Ran on 1; values checked by the eye-angle owner | `palette-run-eye-angles` |
| 13 | Parquet export | — | — | Not possible yet | `palette-run-eye-angles`, "What is not possible yet" |

What is automatic, in one place: stage 1; stage 5 once Jeremy presses Accept;
the jobs inside each launched plan (stage 6's three, stages 7 and 8 together).
Everything else waits for a person.

What is unproven or blocked, in one place:

- Recordings stored as several clips stop at stage 3.
- A recording with no rig-registered dish cannot pass stage 4. Approval from
  Palette's fit alone exists as core code and has never run on real data.
- A recording with no full-frame video cannot pass stage 3.
- Stage 2a was proven on one recording with no failed crops.
- Pigmented fish are on hold at stage 7 until a new pose model is trained.
- 28 recordings have keypoints and masks from the older order. They validated
  and cannot feed stage 12; they are to be run again.
- Stage 13: the single-recording export takes only selector-eligible eye-angle
  runs and v6 runs are not eligible yet; the cohort export needs tracks,
  kinematics and bouts, which have never run on a current-layout recording.

Each of the four `palette-run-*` skills ends with its own "not proven" list.

## Older recordings

Recordings from before October 2026 (GoodCopBadCop, GoodBatBadBat, sleepyfish
and others) went further along an older route, launched stage by stage:

| Stage | Host | Automatic hand-off to the next stage |
|---|---|---|
| Detect → quality → refined detect | LSF | Within one launched DAG |
| Crop + ROI cache | LSF | Within one launched DAG |
| Keypoints and subject masks | LSF GPU | Within one launched DAG |
| Analysis workflow DAG (kinematics, bouts, shape, eyes, tail) | LSF, one job per recording | Its registry finalizer chains |
| Chaser analytics | LSF array | Its registry finalizer chains |
| Cohort freeze, export, report | ws1 + LSF | The four release stages chain |
| Collaborator share | ws1 | No. Each email approved. |
| Labeling, training, promotion | ws1 | No |

None of the analysis, chaser or cohort stages has run on a current-layout
recording.

## What intake produces, and how the later stages find it

What intake leaves behind for one camera of a current-layout recording:

- `recordings/<session>_Cam<serial>/` with `cams/`, `raw/`, `derived/`,
  `zarr/<name>_analysis.zarr` and `recording_manifest.json`.
- `cams/acquisition/external_recorder/`: the full-frame video
  `Cam<serial>_external.mp4` with its `_summary.json` and `_keyframes.json`.
  `cams/acquisition/external_crop_recorder/`: the rig's live crop video.
- `derived/recording_frame_index/recording_clip_index.json`: where the video
  paths are.
- `raw/recording_geometry_bundle/`: the rig's registered dish for the day.
- In the store: the frame clock, the camera-frame record, the crop stream with
  its ledger (one row per frame: where the rig cropped), and the rig's
  realtime detection record.
- Registry rows: a dataset, and stream rows in `acquisition_video_streams`.

Every current-layout recording is stored as a clip collection (contract
`source_profile: rolling_clip_collection_v1`), including ordinary single-file
recordings: a whole video is a collection with one clip. Counted on
2026-11-30: of 148 full-frame streams, 140 had one clip and 8 had 2 to 10.

In the registry stream rows for these recordings, `role`, `video_path` and
`source` are NULL. Older recordings carry a role and a `video_path`. Do not
read the NULLs as damage; read the clip index.

The contract that turns a recording's layout into planner targets is
`fisheye.cluster.recording_layout`. The rules live in the code and in
`docs/clipped_whole_detection_convergence_implementation_checklist.md` and
`docs/production_dag_recording_layout_design.md`; read those rather than
relying on this summary.

Which registry table owns which field, per the `intake-workflow` agent:
recording context in `recordings`, camera fields in `provenance`, encoder
settings in `acquisition_video_stream_encoders`.

## What decides that a stage is complete

The Zarr run group is the source of truth: its completion attributes together
with the parent's `latest` / `latest_complete` selectors, a complete
`authoritative_run`, or a root authority record (`keypoint_bundle_authority`,
`subject_mask_authority`). The registry table `recording_step_status` is a
projection of that, refreshed by a rescan, and can lag. Sentinel files and the
intake ledger are caches. An exit code of 0 is not proof.

Many runs on the current route are complete and selector-ineligible on
purpose, and their parents have no `latest`: refined detections, both crop
runs, keypoint and mask members, the candidate subject-shape run, v6 eye
angles. The next stage is given their names explicitly. Do not read a missing
`latest` as a missing stage, and do not resolve `latest` where a skill tells
you to name the run.

`palette plan <recording>` reads the Zarr and reports the next runnable stage.
Nothing automated calls it, and it still suggests retired commands.

## What is missing before arrival can drive the whole chain

1. An automatic transfer from the rig.
2. A trigger after registration.
3. A recipe that says which detection, pose, mask and analysis workloads a
   recording gets. Protocol identity reaches Palette but nothing maps it to
   work, and the registry's protocol hash is empty for current-layout
   recordings.
4. Manifest generation from registry and Zarr state, and a pinned production
   model per stage. Today each manifest is written per batch by a small script
   in an operations folder.
5. Human decisions as explicit waits with a notification: dish acceptance,
   labeling review, mask bundle activation, cohort membership.
6. Registry writes between stages routed through the workstation writer. Done
   for the crop and keypoint-and-mask planners; the geometry, approval and
   detection workflows still write from a node.
7. Alerting. Today a Kerberos expiry on ws1 stops intake silently.
8. One planner from masks to eye angles, and the behaviour stages (tracks,
   kinematics, bouts) on current-layout recordings.
9. Recordings stored as several clips, with no rig dish, or with no
   full-frame video.

## Where this is going

Decided by Jeremy on 2026-11-30, and confirmed by him to the
`intake-workflow` agent the same day:

- For now, cron stays the trigger and the skills describe the cron path.
- The goal is that the cron tick invokes one Snakemake workflow covering the
  full pipeline, not only intake. Today `workflows/intake.smk` is the only
  workflow and it runs as a dry-run shadow.

New stage automation should therefore be written as Snakemake rules on the
existing runner (`src/fisheye/flow/`), not as new shell launchers or new cron
lines.

Jeremy on 2026-12-21, on detection: the rig's live crop record should be the
detect run, because detecting again afterwards is wasteful and recordings
with no full-frame video are coming. Stage 2a is the first step of that.

## Entry points: which ones work

Run on ws1 from a commit-pinned deployment, dry run or plan first.
`--dry-run` is not read-only: it writes the plan into the run root and opens
the live registry, which applies any migration the deployment has that the
registry lacks (`palette-cluster-run-rules`, rule 2).

| Stage | Entry point |
|---|---|
| 2a | `scripts/py -m fisheye.utils.publish_acquisition_live_detect_run` |
| 2b | `scripts/py -m fisheye.cluster.whole_video_detection` |
| 3 | `scripts/py -m fisheye.cluster.arena_geometry_campaign` |
| 4, 5 | `scripts/run_geometry_review.sh` (the app; Accept submits the jobs) |
| 6 | `scripts/py -m fisheye.cluster.whole_recording_crop` |
| 7, 8 | `scripts/py -m fisheye.cluster.whole_recording_analysis` |
| 9 | `scripts/py -m fisheye.utils.registry_rescan` |
| 10 | `scripts/py -m fisheye.cluster.subject_masks.activate_recording_bundle` |
| 11 | `scripts/py -m fisheye.analysis_workflows.materializers.subject_shape` |
| 12 | `scripts/py -m fisheye.analysis_workflows.materializers.eye_angles` |

For recordings in the older clipped layout only:
`scripts/run_clipped_inference_dag.sh --workflow-scope detection|full` and
`scripts/py -m fisheye.cluster.native_detection_campaign`. They take a
hand-written manifest and have no skill.

Do not use these. They are retired or refuse at run time, and several docs and
the `palette plan` suggestions still point at them:

- `scripts/submit_detect_batches_bsub.sh`, `run_detections_batch --apply`
- `scripts/submit_detect_artifact_quality_refine_bsub.sh`
- `palette detect`, `run_detect_with_registry_model`,
  `run_recording_analysis_pipeline`, `import_recordings_analysis --apply`
- `scripts/submit_refine_keypoints_batches_bsub.sh` and the legacy keypoint
  refiner

`scripts/submit_whole_recording_analysis_bsub.sh` is keypoint and mask
inference, despite its name; use the Python planner with `--submit-host`.

Launchers differ in polarity. Most only render until given `--submit` or
`--apply`; `scripts/submit_chaser_analytics_bsub.sh` submits unless given
`--dry-run`. Check before running any launcher.

## Training

Every model so far was trained on the ws1 GPU. No model has been trained on
LSF. The `gpu_l4` jobs with "training" in their names run inference or data
preparation over training data.

Cluster training is being built by the `cluster-training-workload` agent
(design in `docs/design/2026-11-17-cluster-training/`). As reported by that
agent on 2026-11-17, not yet on main:

- It will run on the Snakemake runner as `workflows/training.smk`: plan on
  ws1, train as an LSF attempt, register on the writer host. No new shell
  launcher.
- Detect trains on `gpu_l4` with `-n 8` and an explicit `-W`. The GPU queues
  default to a 120 minute run limit, so a job without `-W` is killed at 2 h.
- Draft PR #465 makes trainers honour `PALETTE_DISABLE_REGISTRY_WRITES`,
  refuse registry writes inside LSF, and record `best.pt`'s metrics.

Never delete or tidy
`/groups/johnson/johnsonlab/jeremy/gitrepos/palette.login-node-7d011a8.bak`.
It held the only copy of the commits that produced 8 of the 13 registered
training runs, including the promoted detect v004. Those commits are now also
archived as a git bundle in
`/groups/johnson/johnsonlab/jeremy/operations/training_code_archive_20261117/`.
They are not on GitHub.

The Python LSF kernel in `src/fisheye/cluster/lsf/` exports `PALETTE_COMMIT`
but nothing on the node checks it. Only the shell launchers and the one-off
job files in operations folders re-check the commit inside the job.

To see what training data, skeletons, models and per-recording outputs exist,
or to give a collaborator read access in place, use
`palette-training-data-export` (read-only catalogue + standalone reader).

Before creating or changing any training zarr, training set, split or file
format, read `palette-training-data-layout`. In short: one
`<recording>_training.zarr` beside the recording zarr, never separate train and
test zarrs, the split is made only by the merged export, a new model gets a new
merged export, and a new or changed file format needs Jeremy's word first.

## Skills by step

| Step | Skill |
|---|---|
| The rules every cluster run follows, and why | `palette-cluster-run-rules` |
| Is intake running, did a delivery register | `palette-intake-status` |
| A delivery failed or was refused: diagnose, pick a recovery | `palette-intake-triage` |
| Move live intake to a new commit, or roll back | `palette-intake-repin` |
| Find recordings by species, dpf, line, protocol/assay or fish, and their video paths (read-only) | `palette-find-recording` |
| From a registered recording to crop runs: detect run (live or offline), arena geometry, Jeremy's dish acceptance, crop stage | `palette-run-recording-to-crops` |
| Offline whole-video detection in detail | `palette-detect-whole-video` |
| Keypoints and masks for whole recordings, validation, registry rescan | `palette-run-keypoints-and-masks` |
| Mask bundle activation, subject shape, eye angles; what cannot be exported | `palette-run-eye-angles` |
| Find training sets, skeletons, models and model outputs; catalogue them read-only for a collaborator | `palette-training-data-export` |
| Rules for training zarrs, splits, merged sets and new file formats (read before writing any) | `palette-training-data-layout` |

A step without a skill here has no verified procedure yet.
