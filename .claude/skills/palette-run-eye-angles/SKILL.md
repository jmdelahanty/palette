---
name: palette-run-eye-angles
description: Take one Palette recording from validated keypoints and masks to eye angles — activate the subject-mask bundle with the stand-alone command (plan, then apply), materialize subject shape as a cluster job, then eye angles with method eye_angle_analysis.v6 (a plan job that writes an admission receipt, then an apply job with identical arguments). Also says what cannot be done yet (any Parquet export). Use after palette-run-keypoints-and-masks has validated, or to check these steps on a recording. Activation changes mask authority; each step needs Jeremy's go-ahead.
---

# Palette: from masks to eye angles

Three steps on one recording's store, each run by hand. No planner covers
them.

1. **Mask bundle activation.** The keypoint-and-mask plan publishes the mask
   bundle but does not select it. Activation writes the root
   `subject_mask_authority`. On ws1, seconds.
2. **Subject shape.** Per frame: a body frame (origin, forward and left axes),
   a centreline, and the geometry of each eye, from the refined masks. A
   cluster job, about 6 minutes.
3. **Eye angles.** Left and right eye angles and their medians. Two cluster
   jobs: a plan that writes a receipt, then an apply.

Written 2026-12-21 from the code at `fb8620266` (head of pull request #557, which merged to main
as `f3e253a63` on 2026-12-21) and from the one time this ran: recording
`2026_10_17_12_06_15` Cam2010093 (a non-pigmented fish, 543,571 frames at 100
frames per second), 2026-12-21 03:09Z to 03:23Z, deployment `a15b81cc`. The
author of this skill ran none of it. The session that ran it did not check the
angle values; the eye-angle owner (the `eye-angles-troubleshooter` agent) did,
and its checks passed. Commands say where they are copied from. `<ops>` is
`/groups/johnson/johnsonlab/jeremy/operations/unified_pipeline_walkthrough_20261219_v1`
and the files of this run are in `<ops>/component_canary_20261221/`.

## Before anything else

- Read `palette-cluster-run-rules`.
- Jeremy says to do it, for which recording, in the session doing it. His go
  on 2026-12-21 covered that one recording.
- Tell the eye-angle owner before running. It owns the eye-angle method, the
  v6 eligibility change and the export; in the canary it reviewed the
  activation plan and the eye-angle plan before each apply.
- The recording finished `palette-run-keypoints-and-masks` in the current plan
  order, with `--mask-eye-assignment-method
  subject_eyes_union_component_assignment_v1`, and validation is `ok`. Check
  (read by the author on the canary recording):

  ```bash
  jq -c '.attributes.keypoint_bundle_authority | {generation, raw: .members.raw_keypoints.run_id}' $Z/zarr.json
  jq -c '.attributes.subject_mask_scientific_identity.payload.inference_contract | {eye_left: .component_sources_and_policies.eye_left.assignment_method, group: .eye_assignment_contract.assignment_keypoint_group, run: .eye_assignment_contract.assignment_keypoints_run}' $Z/refined_subject_masks_runs/refined_subject_masks_smart_finalizer_<mask label>/zarr.json
  ```

  A keypoint bundle is active; the masks' eye method is the component one;
  their assignment group is `keypoints_runs` and the run is the coordinate
  successor. Masks from the 28-recording batch of 2026-12-20 fail this (see
  "Not proven"). Do not go on with them.
- No job of yours is running on that store, and no other agent is working on
  it (rule 14).
- `D` is a deployment that has the three commands; `Z` the store; `C` your
  operations folder for this step, with `C/logs` created.

## Step 1: activate the mask bundle

The bundle id is `subject_mask_bundle_<mask label>`; the validation report
names it as `subject_mask_bundle_id`.

**Plan.** Read-only. Ran on ws1 in 8.6 s (source: session transcript
2026-12-21 03:09Z; result
`<ops>/component_canary_20261221/mask_bundle_activation_plan.json`):

```bash
cd $D && [ -z "$(git status --porcelain)" ] && export PALETTE_DISABLE_REGISTRY_WRITES=1 && unset PALETTE_REGISTRY_PATH PALETTE_LABELING_STORE_PATH && \
scripts/py -W ignore -m fisheye.cluster.subject_masks.activate_recording_bundle --analysis-zarr $Z \
  --bundle-id <bundle id> --result-json $C/mask_bundle_activation_plan.json \
  > $C/mask_bundle_activation_plan.stdout 2> $C/mask_bundle_activation_plan.stderr
```

Read the plan: `status: planned`, `validation.status: valid`, four member
digests (raw, refined, quality, presentation cache), `prior_authority` and
`would_replace`. Both were `null` on the canary: a first activation. If
`would_replace` names a bundle, the apply needs `--replace-active-bundle
<that bundle id>` (from `--help`; not run) and Jeremy has to know a bundle is
being replaced. Show Jeremy the plan, and send it to the eye-angle owner.

**Apply.** Copy the root metadata aside, check that none of your jobs is
running, then the same command with `--apply` (source: session transcript
2026-12-21 03:11Z; result `mask_bundle_activation_apply.json` there; 21 s):

```bash
cp $Z/zarr.json $C/root_zarr_json_before_mask_bundle_activation.json
ssh -o BatchMode=yes login1-citrus-poller "bjobs -noheader 2>/dev/null | grep -c ."
cd $D && [ -z "$(git status --porcelain)" ] && export PALETTE_DISABLE_REGISTRY_WRITES=1 && unset PALETTE_REGISTRY_PATH PALETTE_LABELING_STORE_PATH && \
scripts/py -W ignore -m fisheye.cluster.subject_masks.activate_recording_bundle --analysis-zarr $Z \
  --bundle-id <bundle id> --result-json $C/mask_bundle_activation_apply.json --apply \
  > $C/mask_bundle_activation_apply.stdout 2> $C/mask_bundle_activation_apply.stderr
```

**Check.** In the apply result: `status: activated`, `changed: true`,
`consolidated_metadata_verified: true`. In the store (read by the author):

```bash
jq -c '.attributes.subject_mask_authority | {bundle_id, generation}' $Z/zarr.json
```

Know two things about it:

- The result calls itself `technical_bundle_selection_not_reviewed_acceptance`.
  It selects the bundle. It is not a statement that anyone reviewed the masks.
- For about 3 seconds during the apply the root `zarr.json` has no
  consolidated metadata, and a reader that needs it fails closed. That is why
  nothing else may be running on the store.

## Step 2: subject shape

**Which storage profile, and why.** The command has three
(`--storage-profile`, from `--help`). Two matter:

| Profile | What the published run is |
|---|---|
| `subject_shape_access_aware_candidate_v1` | A named candidate: selector-ineligible, the parent's `latest` is not touched. It carries a `subject_shape_publication_owner_uuid`. |
| `subject_shape_access_aware_v1` | Selector-eligible, and it becomes the parent's `latest` and `latest_complete`. |

The canary used the candidate profile, on the eye-angle owner's instruction:
a v6 eye-angle run is selector-ineligible for now, and by that owner's reading
of the export code an ineligible eye-angle run can only be exported when the
subject-shape run under it is an ineligible named candidate too. That reading
was not tested by a run. Until the owner changes v6's eligibility, use the
candidate profile, and ask the owner if in doubt.

**Activation is required.** With step 1 done, pass only
`--subject-mask-bundle-id`. Do not pass `--allow-inactive-subject-mask-bundle`.
That flag exists for a candidate on a bundle that is not selected; since
`d84b4c353` the plan refuses it with any other profile. Before that fix, a
test run with the flag and the normal profile came out selector-eligible and
`latest` although its bundle was not active. Jeremy: "We should make it so the
activation is required instead."

**The job.** Copy `<ops>/component_canary_20261221/subject_shape_job.sh`
(it ran as LSF 156915650) and change the deployment, commit, store, bundle id,
run name and report path. Its core:

```bash
"$D/scripts/py" -W ignore -m fisheye.analysis_workflows.materializers.subject_shape \
  <Z> \
  --subject-mask-bundle-id <bundle id> \
  --storage-profile subject_shape_access_aware_candidate_v1 \
  --run-name subject_shape_<name>_v1 \
  --block-rows 1024 --output-shard-rows 131072 \
  --execution-backend dask_worker_chunks --scheduler processes \
  --num-workers 32 --shard-copy-workers 16 --native-threads 1 --copy-backend rsync \
  --apply --report <C>/subject_shape_result.$LSB_JOBID.json --json
```

Submit (source: session transcript 2026-12-21 03:12Z; job id in
`subject_shape_bsub.txt` there):

```bash
ssh -o BatchMode=yes login1-citrus-poller "bsub -J subject_shape_<name> -n 32 -W 2:00 -q local -oo $C/logs/subject_shape.%J.out -eo $C/logs/subject_shape.%J.err $C/subject_shape_job.sh"
```

Measured: 349 s, peak 26.3 GB, on 32 slots. Without `--apply` the command is
a read-only plan; a plan-only run on ws1 was done the day before.

**Check.** The report says the run is complete. Then (read by the author on
the canary recording):

```bash
jq -r '.attributes | {subject_shape_publication_owner_uuid, stage_selector_eligible}' $Z/analysis/subject_shape_runs/subject_shape_<name>_v1/zarr.json
```

`stage_selector_eligible` is `false`. Keep the owner uuid: step 3 needs it.

How many rows have a valid body frame is the number to look at. Do not take
it from the report's `rows_with_component.body_frame_valid`: that field counts
rows that have all components. The canary session misreported it once that
way. The array `body_frame/valid` is the truth (source: session transcript
2026-12-21 03:21Z; it read 543,002 of 543,571, 99.895%):

```bash
cd <scratch> && unset PALETTE_REGISTRY_PATH PALETTE_LABELING_STORE_PATH; export PALETTE_DISABLE_REGISTRY_WRITES=1; $D/scripts/py -W ignore - <<'EOF'
import zarr, numpy as np
Z="<Z>"
g=zarr.open_group(f"{Z}/analysis/subject_shape_runs/<run>",mode="r",zarr_format=3)
v=np.asarray(g["body_frame/valid"][:]).astype(bool); a=np.asarray(g["body_frame/axis_valid"][:]).astype(bool)
print("rows",len(v),"body_frame/valid",int(v.sum()),"axis_valid",int(a.sum()))
EOF
```

## Step 3: eye angles, method v6

**Which method.** `--eye-angle-method-version eye_angle_analysis.v6`. The
default is still v5. Do not use v5 for these recordings: it takes the heading
from raw keypoints, which jitter on a still fish and make both eyes jump in
opposite directions. Jeremy decided on 2026-12-20 not to ship v5 angles. v6
takes the heading from the subject-shape body frame, refuses masks whose eyes
were split by nearest keypoint, and publishes a selector-ineligible run that
never moves `latest` (from `--help`).

**The job file.** Copy `<ops>/component_canary_20261221/eye_angles_v6_job.sh`
(it ran as LSF 156915680 for the plan and 156915704 for the apply). One file,
one argument list, two modes:

```bash
COMMON=(
  <Z>
  --subject-shape-run subject_shape_<name>_v1
  --subject-shape-candidate-owner <owner uuid from step 2>
  --run-name eye_angles_v6_<name>_v1
  --eye-angle-method-version eye_angle_analysis.v6
  --storage-profile legacy_explicit_chunks
  --scratch-root /scratch/<user>/palette_eye_angles_v6_<name>_v1
  --chunk-size 8192 --angle-chunk-rows 4096 --angle-chunk-columns 16
  --output-shard-rows 131072 --angle-shard-columns 32
  --execution-backend dask_worker_chunks --scheduler processes
  --num-workers 16 --shard-workers 16 --native-threads 1 --copy-backend rsync
)
if [[ "$MODE" == plan ]]; then
  "$D/scripts/py" -W ignore -m fisheye.analysis_workflows.materializers.eye_angles "${COMMON[@]}" \
    --report "$C/eye_angles_v6_plan.json" --write-admission-receipt "$C/eye_angles_v6_receipt.json" --json
elif [[ "$MODE" == apply ]]; then
  "$D/scripts/py" -W ignore -m fisheye.analysis_workflows.materializers.eye_angles "${COMMON[@]}" \
    --report "$C/eye_angles_v6_apply.json" --admission-receipt "$C/eye_angles_v6_receipt.json" --apply --json
fi
```

Why it is built this way (from the eye-angle owner's runbook,
`~/phd-projects/palette/evidence/pal-9uud/canary_runbook_agent_report_2026-12-20.md`):

- The plan checks every input and writes an admission receipt. The apply is
  admitted only by that receipt, with every argument identical, from the same
  clean commit. Only the last three options differ between the modes.
- Give `--scratch-root` explicitly. The default embeds the LSF job id, which
  differs between the two jobs, and the apply would then refuse.
- The receipt and the run name are create-only. A second plan to the same
  receipt path refuses.
- Leave `--fps` out. It is read from the recording (100 here). There is no
  option for the median window: it is 150 ms, which is 15 frames at 100
  frames per second.
- `--subject-shape-candidate-owner` is what lets the plan accept an
  ineligible subject-shape run.

**Submit the plan** (source: session transcript 2026-12-21 03:18Z; job id in
`eye_angles_v6_plan_bsub.txt`):

```bash
ssh -o BatchMode=yes login1-citrus-poller "bsub -J eye_angles_v6_plan_<name> -n 16 -W 1:00 -q short -oo $C/logs/eye_angles_v6_plan.%J.out -eo $C/logs/eye_angles_v6_plan.%J.err $C/eye_angles_v6_job.sh plan"
```

48 s. Read `eye_angles_v6_plan.json`: the plan was accepted, and the keypoint
run it resolved is the coordinate successor. Send the plan to the eye-angle
owner. In the canary the apply was submitted after its checks passed.

**Submit the apply** (source: session transcript 2026-12-21 03:21Z; job id in
`eye_angles_v6_apply_bsub.txt`):

```bash
ssh -o BatchMode=yes login1-citrus-poller "bsub -J eye_angles_v6_apply_<name> -n 16 -W 2:00 -q local -oo $C/logs/eye_angles_v6_apply.%J.out -eo $C/logs/eye_angles_v6_apply.%J.err $C/eye_angles_v6_job.sh apply"
```

115 s, peak 4.6 GB.

**Refusals to expect** (from the owner's runbook; none occurred in the
canary):

| Message or condition | Meaning |
|---|---|
| "Historical assignment evidence requires one explicit immutable rebinding publication" | The masks were not assigned from a keypoint coordinate successor. Old plan order. |
| v6 refuses a keypoint-split receipt | The masks were not finalized with the component method. |
| "Canonical staged subject-shape authority requires selector eligibility" | An ineligible subject-shape run was given without `--subject-shape-candidate-owner`. |
| Target run or receipt already exists | Outputs are create-only. Use a new name. |
| "not planned by this exact clean Git commit" | The apply ran from a different or dirty commit. |
| "… differs from request" | An argument changed between plan and apply. |

**Check.** The apply report says complete. In the store (read by the author
on the canary recording):

```bash
jq -r '.attributes | {stage_selector_eligible, eye_angle_method_version, status}' $Z/analysis/eye_angle_runs/eye_angles_v6_<name>_v1/zarr.json
jq -r '.attributes | {latest, latest_complete}' $Z/analysis/eye_angle_runs/zarr.json
```

`false`, `eye_angle_analysis.v6`, `complete`; the parent's selectors are
unchanged (`null` on the canary). The run has a frame axis and an ROI axis,
141 angle channels and 29 median channels.

Convention, as Jeremy chose on 2026-12-18: left and right angles are
nasal-positive, and vergence is their sum.

**The values are not checked by any of this.** Ask the eye-angle owner to run
its checks, and report its verdict, not yours. On the canary it found: a
recomputation equals the published angles on all 543,571 rows; valid rows
543,317 (99.953%); on still frames, steps over 5 degrees fell from 3.88% and
3.32% (left, right, old masks with the keypoint heading) to 0.82% and 0.61%,
and to 0.008% in the stored median columns; resting medians 17.5 and 16.4
degrees; an independent mask-only computation agrees to a median 0.35
degrees. Evidence: `~/phd-projects/palette/evidence/pal-9uud/canary_2026-12-21/`.

## After

- The registry was not rescanned after these steps on the canary recording.
  Ask Jeremy before one; the command is in
  `palette-run-keypoints-and-masks`, "Registry rescan".
- Tell anyone who was waiting on the store that your last root write is done.

## What is not possible yet

**No Parquet can be made for these recordings.**

- The single-recording eye-trace export
  (`fisheye.utils.export_eye_trace_samples`) reaches only selector-eligible
  eye-angle runs. Its command line has no option for anything else (checked in
  the code at `fb8620266`; the library has an ineligible-canary path that no
  command exposes). Every v6 run is selector-ineligible until the eye-angle
  owner lands the eligibility change. Jeremy has said yes to making v6 the
  accepted method after a one-recording canary; that is reported by the owner,
  and the change is not in `fb8620266`.
- The cohort export also needs tracks, track kinematics, swim bouts, bout
  kinematics and tail kinematics. None of those has ever run on a
  current-layout recording, and none exists in these stores. The profile that
  carries the median eye columns
  (`validated_core_behavior_bout_kinematics_frame_clock_eye_median_v1`) is in
  the code and unused.
- Stimulus and protocol events are not in any export for current-layout
  recordings: on 2026-12-18 the export's step loader read only the legacy
  layout and skipped them. Not re-checked at `fb8620266`.

Do not write a private export to get around this. Report it.

## What is not proven or known to fail

- All of this ran once, on one recording: non-pigmented, 100 frames per
  second, one fish.
- The normal subject-shape profile followed by v6 was not run.
- `--replace-active-bundle` was not run.
- 313 rows on the canary are flagged `eye_label_geometry_disagree`; v6 takes
  them through a flagged keypoint fallback (569 fallback rows in all).
- On the canary recording `analysis/subject_shape_runs` still has `latest`
  pointing at `subject_shape_unified_canary_20261220_v1`: the earlier test
  run, built from the old masks and an inactive bundle. Jeremy said to leave
  it. Never resolve `latest` there; name the run.
- The 28 batch recordings of 2026-12-20 cannot take this route. Their masks
  are bound to refined keypoints with the nearest-keypoint split. A rebinding
  command exists (`fisheye.utils.publish_assignment_keypoint_rebinding`); it
  was not run and is not meant to be routine. They need keypoints and masks
  run again in the current order, which Jeremy has decided and not yet
  scheduled.
- The planner-style workflow for analysis
  (`scripts/submit_analysis_workflow_bsub.sh`,
  `fisheye.utils.execute_analysis_workflow`) was not run on a current-layout
  recording. It runs one recording per job and ends with its own registry job
  on a node.
- Mask bundle activation inside a planner job was not built for this planner.
  The command has `--actor-kind planner_job` for it (from `--help`; not run).
