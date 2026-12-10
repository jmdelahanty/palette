---
name: palette-pipeline-map
description: Map of Palette's pipeline from rig recording to cohort release — which stage follows which, what host each runs on, which hand-offs are automatic today and which need a person. Use to orient before running any stage, to answer "what comes next for this recording", or to find the skill for a step.
---

# Palette pipeline map

Reference only. This skill runs nothing. It was assembled on 2026-11-17 from
code at main `8d5d7809` and from the agents operating each part. Automation
state changes; re-check an edge before relying on it.

## The short version

- Only intake is automatic: a sealed delivery in staging is imported and
  registered without a person.
- The transfer that puts the delivery in staging is run by hand on the rig.
- Nothing fires after registration. Every later stage is launched by a person
  who writes a manifest and picks the models.
- Inside one launched DAG, the jobs chain themselves through LSF dependencies.
- Unified v2 recordings (everything recorded since October 2026) have intake
  products only. No detection, pose, mask or analysis run exists for them.

## Workload diagram

Thick arrows run automatically today. Thin arrows are launched by a person.
Dotted arrows are designed but not built. Hexagons are human decisions.

```mermaid
flowchart TD
  subgraph RIG["Rig (pancake0 / omnifin0)"]
    record["Record session<br/>Orange video + Citrus H5"]
    sealrig["Finalize and seal folder<br/>receipts, validation log"]
    transfer{{"Operator runs transfer<br/>transfer_as_domain_user.sh"}}
  end

  subgraph WS1["delahantyj-ws1 — only registry writer, no bsub"]
    poller["Poller, cron every 5 min<br/>claims marker in staging"]
    registrar["Registrar, cron every 5 min<br/>register_completed_imports"]
    registry[("palette_registry.sqlite")]
    geomreview{{"Arena geometry review<br/>apply_geometry_review_approval"}}
    labeling{{"Labeling review<br/>web app, Apply, palette approve"}}
    kpactivate{{"Activate keypoint bundle<br/>reviewed plan"}}
    cohortspec{{"Cohort spec and<br/>chaser authority manifest"}}
    train["Train model<br/>ws1 GPU only, no LSF path yet"]
    promote{{"Promote model package<br/>promote_registered_model"}}
  end

  subgraph LSF["LSF cluster, reached through login1-citrus-poller"]
    import["Import job<br/>organize, per-camera Zarr, receipt"]
    geometry["Arena geometry<br/>import, fit, compare"]
    detect["Detect"]
    detectq["Detect quality"]
    refdetect["Refined detect"]
    crop["Crop + flat ROI cache"]
    keypoints["Keypoints + finalize<br/>raw, quality, refined, body frame"]
    masks["Subject masks + finalize<br/>inactive bundle"]
    tracks["Arena assignment, tracks"]
    analysis["Analysis workflow DAG<br/>kinematics, bouts, shape, eyes, tail"]
    chaser["Chaser analytics array"]
    finalize["Registry finalizer job"]
    cohort["Cohort release<br/>collection, export, statistics, report"]
    trainzarr["Training Zarr import<br/>and review bootstrap"]
  end

  share{{"Collaborator share<br/>copy, README, approved email"}}

  record ==> sealrig --> transfer
  transfer ==> poller ==> import ==> registrar ==> registry

  registry -.->|"no trigger exists"| detect
  registry --> geometry --> geomreview
  registry --> detect
  detect ==> detectq ==> refdetect
  refdetect --> crop
  crop ==> keypoints
  crop ==> masks
  keypoints ==> masks
  keypoints --> kpactivate
  refdetect --> tracks
  tracks --> analysis
  kpactivate --> analysis
  masks --> analysis
  geomreview --> analysis
  analysis ==> finalize ==> registry
  analysis --> chaser ==> finalize
  chaser --> cohortspec --> cohort
  registry --> share
  cohort --> share

  registry --> trainzarr --> labeling
  keypoints --> labeling
  masks --> labeling
  labeling --> train --> promote
  promote --> detect
  promote --> keypoints
  promote -->|"Orange builds TensorRT engine"| record
```

## Stages

| Stage | Host | Started by | Automatic hand-off to the next stage |
|---|---|---|---|
| Record, finalize, seal | rig | operator or Citrus completion | Yes, up to the sealed folder |
| Transfer to staging | rig | operator, by hand | — |
| Intake: poll, import, register | ws1 cron + LSF | marker in staging | Yes, through registration. Nothing after. |
| Arena geometry | LSF, then review on ws1 | operator | No. Human approval writes the selection. |
| Detect → quality → refined detect | LSF | operator | Within one launched DAG |
| Crop + ROI cache | LSF | operator | Within one launched DAG |
| Keypoints and subject masks | LSF GPU | operator | Within one launched DAG |
| Activation of keypoint / mask bundles | ws1 | operator | No. Keypoints need a reviewed plan. No standalone mask activator exists. |
| Analysis workflow DAG | LSF, one job per recording | operator | Its registry finalizer chains |
| Chaser analytics | LSF array | operator | Its registry finalizer chains |
| Cohort freeze, export, report | ws1 + LSF | operator | The four release stages chain |
| Collaborator share | ws1 | operator, each email approved | No. No export contract or marker exists. |
| Labeling, training, promotion | ws1 | operator | No |

## What intake produces, and how detection picks it up

Read this before touching detection on anything recorded since October 2026.
Checked against main `82e692ab` and the live registry on 2026-11-30.

What intake leaves behind for one camera of a unified (Citrus/Orange v2)
recording:

- `recordings/<session>_Cam<serial>/` with `cams/`, `raw/`, `derived/`,
  `zarr/<name>_analysis.zarr` and `recording_manifest.json`.
- `derived/recording_frame_index/recording_clip_index.json`. This is where
  the video paths are.
- Registry rows: a dataset, and stream rows in `acquisition_video_streams`.

Every unified recording is stored as a clip collection (contract
`source_profile: rolling_clip_collection_v1`), including ordinary single-file
recordings. A whole video is a collection with one clip. Of 148 full-frame
streams, 140 have one clip and 8 have 2 to 10.

In the registry stream rows for unified recordings, `role`, `video_path` and
`source` are NULL. Legacy recordings carry a role
(`ingest_authoritative_full_frame` for the full frame,
`runtime_derived_acquisition_input` for the rig's crop video) and a
`video_path`. Do not read the NULLs as damage; read the clip index.

Palette has two detection planners:

| Planner | Finds targets by | Unified recordings |
|---|---|---|
| `fisheye.cluster.whole_video_detection` | Registry query; role and `video_path` for legacy, the clip index for unified | Accepted since `19322674`; refused with "found 0" before it |
| Clipped path: `fisheye.cluster.clipped_inference`, `clipped_detection`, `clipped_detection_evidence` | A hand-written target manifest | Built for clips: one work unit per clip as an LSF array, per-clip evidence, then one recording-level `detect_runs` |

The contract that turns a recording's layout into planner targets is
`fisheye.cluster.recording_layout`. The rules live in the code and in
`docs/clipped_whole_detection_convergence_implementation_checklist.md` and
`docs/production_dag_recording_layout_design.md`; read those rather than
relying on this summary.

**Merged, never run on a GPU:** PR #491 merged as `19322674` on
2026-12-01. As described by the `intake-workflow` agent, which wrote it:

- `fisheye.cluster.whole_video_detection` plans legacy streams as before and
  unified streams as one job per clip, for any clip count.
- Each clip maps to recording frames through
  `derived/recording_frame_index/recording_frame_index.parquet`, which is
  sealed by digest in the recording's canonical acquisition record.
- Clips go through the existing per-clip detection and are assembled into one
  recording-level `detect_runs`.
- Refused by name: camera mismatch, frame counts that do not sum, member
  drift, a missing clip, a tampered index, and a stream with neither a role
  nor a clip index.

Before running it on a unified recording:

- Use a deployment at or after `19322674`. The live intake pin has included
  it since 2026-12-01 (`9ffce752`, then `c9f9e192` on 2026-12-02), but the
  intake pin only governs intake. Detection runs from whatever deployment is
  passed as `--repo`.
- Submitting any analysis on unified recordings overrides Jeremy's
  2026-11-15 intake-only rule. It needs his explicit word each time, not a
  relayed one.
- Nothing has run on a GPU. No unified recording has detections. The longest
  clip is 544,032 frames, estimated at about 93 minutes against the 2 hour
  GPU run limit; a test on it was proposed and not approved.
- `clipped_inference` and `native_detection_campaign` still expect the index
  files at the recording root and do not accept unified recordings.

Which registry table owns which field, per the `intake-workflow` agent:
recording context in `recordings`, camera fields in `provenance`, encoder
settings in `acquisition_video_stream_encoders`. The rule is to land in
`docs/registry_data_governance_policy.md` with PR #487; it was not in that
file on main at `82e692ab`.

## What decides that a stage is complete

The Zarr run group is the source of truth: its completion attributes together
with the parent's `latest` / `latest_complete` selectors or a complete
`authoritative_run`. The registry table `recording_step_status` is a
projection of that and can lag well behind. Sentinel files and the intake
ledger are caches. An exit code of 0 is not proof.

`palette plan <recording>` reads the Zarr and reports the next runnable stage.
Nothing automated calls it.

## What is missing before arrival can drive the whole chain

1. An automatic transfer from the rig.
2. A trigger after registration.
3. A recipe that says which detection, pose, mask and analysis workloads a
   recording gets. Protocol identity reaches Palette but nothing maps it to
   work, and the registry's protocol hash is empty for unified recordings.
4. Manifest generation from registry and Zarr state, and a pinned production
   model per stage.
5. Human decisions as explicit waits with a notification: geometry approval,
   labeling review, bundle activation, cohort membership.
6. Registry writes between stages routed through the workstation writer.
7. Alerting. Today a Kerberos expiry on ws1 stops intake silently.
8. Downstream stages that accept unified v2 and multi-fish recordings. See
   "What intake produces, and how detection picks it up" above. One further
   point from code reading only: the clipped planners look for
   `recording_clip_index.json` at the recording root while intake writes it
   under `derived/recording_frame_index/`.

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

## Detection entry points: which ones work

Use the structured planners, run on ws1 with `--dry-run` and then `--apply`,
from a commit-pinned deployment. `--dry-run` is not read-only: it writes the
plan into the run root and opens the live registry read-write, which applies
any migration the deployment has that the registry lacks. The whole-video
planner's last job writes the registry from an LSF node. Both are covered in
`palette-detect-whole-video`.

- Whole video: `scripts/py -m fisheye.cluster.whole_video_detection`
- Clipped: `scripts/run_clipped_inference_dag.sh --workflow-scope detection|full`
- Detection only: `scripts/py -m fisheye.cluster.native_detection_campaign`
- Geometry: `scripts/py -m fisheye.cluster.arena_geometry_campaign`

Do not use these. They are retired or refuse at run time, and several docs and
the `palette plan` suggestions still point at them:

- `scripts/submit_detect_batches_bsub.sh`, `run_detections_batch --apply`
- `scripts/submit_detect_artifact_quality_refine_bsub.sh`
- `palette detect`, `run_detect_with_registry_model`,
  `run_recording_analysis_pipeline`, `import_recordings_analysis --apply`
- `scripts/submit_refine_keypoints_batches_bsub.sh` and the legacy keypoint
  refiner

`scripts/submit_whole_recording_analysis_bsub.sh` is keypoint and mask
inference, despite its name.

Launchers differ in polarity. Most only render until given `--submit` or
`--apply`; `scripts/submit_chaser_analytics_bsub.sh` submits unless given
`--dry-run`. Check before running any launcher.

## Keypoints and subject masks: blocked, no skill

Checked 2026-12-02 against main `a4ece1b9`. The planner is
`fisheye.cluster.whole_recording_analysis`
(`scripts/submit_whole_recording_analysis_bsub.sh`). It has no skill, by
Jeremy's decision on 2026-12-03, until the first point below is fixed.

- `--apply` runs `bsub` on the machine it is started on, so it has to run on
  an LSF login node; ws1 has no `bsub`. Planning opens the registry
  read-write, which can apply migrations. Together that means a registry open
  from a host that is not ws1. The detection planner submits over SSH from ws1
  (`build_ssh_bsub_runner`); this planner does not yet.
- The pose model is not settled. An August 2026 doc
  (`docs/whole_recording_keypoint_v2_production_adapter_20260805.md`) rejects
  the pose model of that time for broad inference. The newest registered pose
  model, `pose_head_192_recovered_reviewed_v001` (2026-09-15), takes a
  192 x 192 head crop; whether the planner's model-input contract can feed it
  from Palette's crop runs has not been checked. Jeremy plans to train a model
  for 384 x 384 crops. No registered pose model has a 384 input.
- It needs a hand-written target manifest and a model-input contract file per
  run. Nothing generates either.
- It needs a crop run, and no unified recording has detections or crops.
- The planner was last changed on 2026-08-16.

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
but nothing on the node checks it. Only the shell launchers re-check the
commit inside the job.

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
| Is intake running, did a delivery register | `palette-intake-status` |
| A delivery failed or was refused: diagnose, pick a recovery | `palette-intake-triage` |
| Move live intake to a new commit, or roll back | `palette-intake-repin` |
| Detect, detect quality, refined detect and crop geometry for registered recordings | `palette-detect-whole-video` |
| Find recordings by species, dpf, line, protocol/assay or fish, and their video paths (read-only) | `palette-find-recording` |
| Find training sets, skeletons, models and model outputs; catalogue them read-only for a collaborator | `palette-training-data-export` |
| Rules for training zarrs, splits, merged sets and new file formats (read before writing any) | `palette-training-data-layout` |

More are being added one step at a time. A step without a skill here has no
verified procedure yet.
