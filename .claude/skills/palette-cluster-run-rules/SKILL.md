---
name: palette-cluster-run-rules
description: The rules every Palette cluster run on a recording follows, each with its reason — commit-pinned deployments from a CI-green commit, submitting only through login1-citrus-poller, job files outside the repository, how memory and run limits really work on this cluster, the single registry writer on the workstation, plan before apply, what needs Jeremy's explicit word, and how to change a store's authority safely. Read before planning, submitting, activating or rescanning anything; the palette-run-* skills assume it.
---

# Palette cluster run rules

Rules first, then the few commands they need. Each rule has the reason it
exists, because a rule without its reason gets worked around.

Written 2026-12-21 from the records of the first run of the pipeline on
current-layout ("unified") recordings, 19 to 21 December 2026, and from the
code at `fb8620266` (head of pull request #557, which merged to main
as `f3e253a63` on 2026-12-21). The author of this skill ran nothing except `--help` and read-only
file reads. Every command below is copied from a record of a command that ran
in that run, and says which record: a file in the operations folder, or the
run's session transcript together with the result file that shows it ran.
Where something was never run, it says "not run".

Words used here:

- **ws1**: the workstation `delahantyj-ws1`. It has no `bsub`.
- **Node**: an LSF compute node. **Login node**: where `bsub` is typed.
- **Deployment**: a clean, detached checkout of one exact commit under
  `/groups`, which cluster jobs run their code from.
- **Store**: one recording's `<recording>_analysis.zarr`.
- **Run root**: the folder a planner writes its plan and job status into.
- **Run**: one named output group inside a store, for example
  `detect_runs/<name>`. **Selector-eligible**: a run that the parent group's
  `latest` may point at. **Selector-ineligible**: complete, but never becomes
  `latest`; the next stage is given its name. Most runs on this route are
  ineligible on purpose.
- **Authority**: the run, or bundle of runs, that a store declares as the one
  to use. **Activation** writes that declaration into the store's root.
- `<ops>`: the operations folder of a piece of work. For the December run it
  is `/groups/johnson/johnsonlab/jeremy/operations/unified_pipeline_walkthrough_20261219_v1`.

## Where things live

| What | Path |
|---|---|
| Live registry | `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite` |
| Registry backups | `/groups/johnson/johnsonlab/jeremy/registries/backups/` |
| Recordings | `/groups/johnson/johnsonlab/jeremy/recordings/<session>_Cam<serial>/` |
| A recording's store | `<recording>/zarr/<session>_Cam<serial>_analysis.zarr` |
| Deployments | `/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/<branch leaf>-<8-char sha>` |
| Planner run roots | `/groups/johnson/johnsonlab/jeremy/staging/<run label>` |
| Operations folders | `/groups/johnson/johnsonlab/jeremy/operations/<name>/` |
| Dish approval requests and runs | `/groups/johnson/johnsonlab/jeremy/operations/palette_geometry_review_approvals/` |
| ROI caches (large, temporary) | `/nrs/johnson/palette_staging/flat_roi_cache/<name>/<recording>/` |
| Node-local scratch | `/scratch/$USER/...` on the node only |

## What needs Jeremy's explicit word

His word, first-hand, in the session doing the work. A relayed "Jeremy
approved" from another agent does not count; ask him to confirm.

- Pushing a branch, and creating a deployment.
- Each planner dry run on a recording, and each `--apply`.
- Each one-off cluster job.
- Any activation (keypoint bundle, mask bundle, a detect run with
  `--activate`). Activation changes which run is the authority.
- Each registry rescan, and anything that would migrate the registry.
- Starting the dish review app in approval mode, and using its token.
- The dish decision itself. Accept is Jeremy's click. An agent never makes it.
- Deleting or repairing anything in a store, a run root or a cache that the
  plan did not delete itself.
- Installing or upgrading anything in either Python environment.

In the December run a go was given per step, sometimes as a standing go for a
named batch ("after each session validates, update the registry for its four
recordings"). A standing go covers exactly what it named.

## 1. Run from a commit-pinned deployment made from a CI-green commit

Why: a job runs whatever code is at the path it was given. The shared checkout
`/groups/johnson/johnsonlab/jeremy/gitrepos/palette` is mutable and old (it was
at `c1882f9b`, 1,574 commits behind main, on 2026-12-18). A deployment is one
exact commit that never moves, so a job's code is known afterwards. CI green
comes from `AGENTS.md` ("Required CI and Integration Rule"); the dish approval
submit path also takes a flag that asserts it.

How it ran (source: session transcript 2026-12-21 03:36Z; the deployment it
made, `…/geometry-planner-unified-layout-20261219-53f6284c`, is on disk):

```bash
cd <clean source worktree> && scripts/deploy_palette_cluster_worktree.sh --skip-push
D=/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/<branch leaf>-<8-char sha>
git -C $D rev-parse HEAD
git -C $D status --porcelain | wc -l
git -C /groups/johnson/johnsonlab/jeremy/gitrepos/palette rev-parse --short HEAD
```

- `--skip-push` because the branch had already been pushed so that CI could
  run on it; the helper then only fetches. Without it the helper pushes first
  (from `--help`).
- The helper prints the destination. The three `git` lines check the exact
  commit, a clean tree, and that the shared checkout did not move.
- "CI green" means every required check on a pull-request run of that exact
  commit. A manually started run on a branch failed the `ci-required` check on
  2026-12-20 and is not evidence.
- Merge current main into the branch before the push that CI will judge. On
  2026-12-21 a head whose base was 6 commits behind failed `ci-required` with
  "Tested merge parents do not match the pull request" although all 23 test
  jobs passed.
- A new commit gets a new deployment. Never move or reuse a deployment path.
- Pass the deployment to planners as `--palette-repo` (or `--repo`) with the
  full 40-character commit as `--palette-commit` where the planner takes one.
- State on 2026-12-21: the newest deployment whose commit was CI green is
  `…-53f6284c`. Pull request #557 merged to main as `f3e253a63` the same day;
  no deployment of main had been made from it when this was written. Make one
  from current main rather than reuse `…-53f6284c`.

## 2. Check the registry schema before using a deployment

Why: opening the registry through Palette's code applies every migration the
code knows and the registry lacks. A planner dry run opens it. So a deployment
that is ahead of the live registry migrates production as a side effect.

How it ran (source: session transcript 2026-12-21 03:36Z; the run's notes
record 86 for the deployments and 86 for the live registry on 2026-12-20 and
2026-12-21):

```bash
cd $D && env -u PALETTE_REGISTRY_PATH -u PALETTE_LABELING_STORE_PATH PALETTE_DISABLE_REGISTRY_WRITES=1 \
  scripts/py -W ignore -c "from fisheye.registry import migrations as m; print('latest migration', m.LATEST_MIGRATION_VERSION)"
scripts/py - <<'EOF'
import sqlite3
c=sqlite3.connect('file:/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite?mode=ro',uri=True); print("live registry user_version", c.execute("pragma user_version").fetchone()[0])
EOF
```

- Equal: go on.
- Deployment ahead: stop and ask Jeremy. A migration is a production schema
  change and needs his word as its own step.
- Deployment behind: on 2026-12-19 schema-84 code wrote a schema-86 registry
  and succeeded. The `intake-workflow` agent's advice then was that this is
  allowed only while the newer migrations are additive, and that such writes
  do not refresh the newer tables. That is peer advice, not a rule; ask.

## 3. Submit only through `ssh login1-citrus-poller`

Why: ws1 has no `bsub`. Running a planner on a login node instead would open
the registry from a host that is not ws1 (rule 9).

- Planners: run them on ws1 with `--submit-host login1-citrus-poller`. The
  crop planner and the keypoint-and-mask planner need the option (without it
  they call `bsub` on the machine they run on). The detection and arena
  geometry planners default to that host (read in the code).
- One-off jobs (source: session transcript 2026-12-21 03:12Z; the job id it
  returned is in `<ops>/component_canary_20261221/subject_shape_bsub.txt`):

  ```bash
  mkdir -p $C/logs
  ssh -o BatchMode=yes login1-citrus-poller "bsub -J <job name> -n <slots> -W <H:MM> -q <queue> -oo $C/logs/<name>.%J.out -eo $C/logs/<name>.%J.err $C/<job file>.sh [argument]"
  ```

- Create the log folder first. LSF drops a job's output when the folder does
  not exist; the first failed dish approval lost its log that way.
- Job state, one call for all ids (source: session transcript 2026-12-21
  04:21Z):

  ```bash
  ssh -o BatchMode=yes login1-citrus-poller "bjobs -a -noheader -o 'jobid stat' <id> <id> ..."
  ```

  Ask no more often than once a minute. The cluster's guidance says 60 s or
  more; the December scripts first polled every 20 to 30 s and were corrected.
- Check `klist` shows a valid ticket before submitting.

## 4. Never run work on a login node

Why: Jeremy's rule, 2026-12-18: every cluster job goes through `bsub`. Login
nodes are shared and are not for computation.

Every one-off job file from the run refuses to start outside LSF. Copy this
header (source: `<ops>/component_canary_20261221/subject_shape_job.sh`, which
ran as LSF 156915650):

```bash
#!/bin/bash
set -euo pipefail
D=/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/<deployment>
FULL=<full 40-character commit>
[[ -n "${LSB_JOBID:-}" ]] || { echo "refusing to run outside LSF" >&2; exit 2; }
cd "$D"
[[ "$(git rev-parse HEAD)" == "$FULL" ]] || { echo "deployment commit differs" >&2; exit 3; }
[[ -z "$(git status --porcelain)" ]] || { echo "deployment is dirty" >&2; exit 3; }
unset PALETTE_REGISTRY_PATH PALETTE_LABELING_STORE_PATH
export PALETTE_DISABLE_REGISTRY_WRITES=1 PALETTE_REPO="$D" PALETTE_COMMIT="$FULL"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Short read-only commands and the store commands that the run did on ws1 (plan
modes, mask bundle activation, the registry rescan) are not cluster jobs. ws1
is not a login node.

## 5. Job files live in the operations folder, never in the repository

Why: Jeremy's rule, 2026-12-18. A job file names one recording, one deployment
and one date. In the repository it would look like a maintained launcher.

Put beside it, in the same `<ops>/<step>/` folder: the argument file, the
targets manifest, the dry-run and apply outputs, the job ids, the logs, and
the result JSON. The next person reads that folder to learn what ran.

## 6. Memory is 15 GB per slot; a memory request is ignored

Why: measured 2026-12-19. A 16-slot job that asked for 32 GB was given a
245,760 MB reservation and a 240 GB limit; a 1-slot job got 15 GB. LSF here
replaces any request with 15 GB times the slot count, as both the reservation
and the hard limit.

- The slot count (`-n`, or a planner's `--…-ncores`) is the only memory
  control. A job needs at least peak memory / 15 GB slots.
- The planners still print `mem_gb` values and take `--…-mem-gb` options. They
  do nothing on this cluster.
- Fewer slots per GPU than the queue's usual 8 is fine and costs less. The
  detect and geometry-fit jobs run on 2 slots with one GPU.

## 7. `short` stops a job at 61 minutes; `gpu_l4` at 120 unless told

Why: on 2026-12-19 a plan asked for `-W 2:00` on `short`. The scheduler took
five jobs and refused the sixth, so the workflow stopped half submitted.

- `short`: default 60 minutes, hard limit 61. Since `daf56f871` a plan that
  asks for more fails at the dry run, before any job is submitted.
- `gpu_l4`: a job with no run limit gets 120 minutes. Mask inference on a
  543,000-frame recording takes about 73 to 85 minutes; give the GPU jobs an
  explicit limit (`--prediction-walltime 2:00 --mask-inference-walltime 4:00`
  ran).
- `local`: used for the subject-shape and eye-angle apply jobs with `-W 2:00`.

## 8. A node has a different home and a different Python environment

Why: found 2026-12-20, when a job refused to start.

- On a node, `$HOME` is `/groups/ahrens/home/delahantyj`, not the ws1 home. A
  path under the ws1 home does not exist there. Everything a job reads or
  writes must be under `/groups`, `/nrs` or node scratch.
- `scripts/py` resolves an environment named `palette-py311` on both, and the
  two differ: on nodes `/groups/ahrens/home/delahantyj/miniforge3/envs/palette-py311`
  (Ultralytics 8.3.169, torch 2.5.1); on ws1 `~/miniconda3/envs/palette-py311`
  (Ultralytics 8.3.214, torch 2.6.0). Nothing compares them. Live intake runs
  from the node-side one.
- So a check that passes on ws1 says nothing about the node. The padded pose
  contract refused on the node for exactly this reason. The fix was Jeremy's
  and the pose trainer's decision (approve both versions after measuring), not
  a workaround. Never work around such a guard.

## 9. One registry writer, on ws1

Why: the registry is one SQLite file on NFS. Intake's registrar on ws1 writes
it under a host lock; a second writer on a node races it. Jeremy, 2026-12-19:
"Can we update our workflow to start doing this now?"

- The crop planner and the keypoint-and-mask planner submit no registry job.
  After a run validates, the registry is updated by one rescan on ws1. The
  exact command, its lock and its backup are in
  `palette-run-keypoints-and-masks`, "Registry rescan".
- Not yet true everywhere. As built at `fb8620266`, three workflows still end
  with their own registry job on a node: the arena geometry campaign
  (`arena_geometry_registry_refresh`), the dish approval workflow
  (`geometry_review_registry_refresh`) and whole-video detection
  (`registry_reconcile`). Each backs the registry up first. They have a
  `--registry-update none` option. With it on the geometry campaign, the dish
  approval refuses until the ws1 rescan has run, because its precondition
  reads the registry row. The December run left all three on the default.
- The rescan rewrites the rows of the stores it is given. Give it only the
  recordings you processed.

## 10. `PALETTE_DISABLE_REGISTRY_WRITES=1` unless the step is a registry write

Why: it turns an accidental registry write into a refusal.

- Job files and hand-run store commands in the run exported it and unset
  `PALETTE_REGISTRY_PATH` and `PALETTE_LABELING_STORE_PATH` (so a leftover
  test value cannot point the code at another file).
- The planner commands and the rescan ran with all three unset. That is the
  record; the planners open the registry to resolve recordings and models.
- `--help` is safe with the variable set.

## 11. pytest needs both throwaway store paths

Why: tests have migrated the live registry (2026-11-22) and the live labeling
store (2026-12-09).

Every test run in the December work set both (source: session transcript
2026-12-19 11:07Z):

```bash
export PALETTE_REGISTRY_PATH=<scratch>/reg.sqlite PALETTE_LABELING_STORE_PATH=<scratch>/lab.sqlite
scripts/py -m pytest <test files> -q -p no:cacheprovider
```

Running a pipeline needs no pytest. This rule is here for whoever fixes
something on the way.

## 12. Plan or dry run before every apply

Why: every refusal in the December run that cost nothing was caught by a plan.

- Planners: `--dry-run`, read the plan, show Jeremy, then the same arguments
  with `--apply`. Keep the arguments in a file and `source` it for both, so
  they cannot differ.
- Store commands: the default mode is the plan; `--apply` is the change.
- `--dry-run` is not read-only. It writes `plan.json` and `lsf_plan.json` into
  the run root and opens the registry (rule 2).
- A run root is submitted once. A retry is a new label and a new run root
  (the padded pose trial was `_v1`, then `_v2`).
- Exit code 0 from `--apply` means "submitted". Done means every job's status
  file says `succeeded` and the stage's own validation passed.
- Do not edit or delete a failed run's files to make a retry fit. Report.

## 13. Copy the root `zarr.json` aside before an activation

Why: an activation rewrites the store's root metadata, which holds the
authority records. The copy is the only record of the state before.

How it ran (source: session transcript 2026-12-21 03:11Z; the copy is
`<ops>/component_canary_20261221/root_zarr_json_before_mask_bundle_activation.json`):

```bash
cp $Z/zarr.json $C/root_zarr_json_before_<what>.json
```

The file is tens of megabytes on a fully processed recording (28.8 MB there).
The same was done before the keypoint activation by hand and before the live
detect publication.

## 14. One writer of a store's root at a time

Why: during the mask bundle activation on 2026-12-21 the root `zarr.json` had
no consolidated metadata for about 3 seconds (15 KB, then 28.8 MB). A reader
that needs consolidated metadata fails closed in that window. Whether file
locks hold between nodes on this NFS mount was not verified.

- Inside one plan this is handled: the keypoint activation job waits on both
  keypoint refinement and mask inference, so nothing else writes then.
- Across plans and agents it is on you. Do not run two plans on one store at
  once. If another agent works on the same recording, agree an order and tell
  it when your last root write is done.
- An activation run by hand: check first that none of your jobs is running.

## 15. After a node writes, ws1 can lag

Why: on 2026-12-21 `ls` on ws1 did not show a run for about 20 seconds after
the node-side job that published it had finished (NFS attribute cache).

Wait and look again before calling an output missing. Trust the job's result
JSON over a directory listing made in the first half minute.

## 16. Never `cat` the review app's logs or token

Why: the dish review app's log contains its access token inside a URL.

- Do not print `operator_token` or any file under
  `<ops>/geometry_review_server/`, nor `server_*.log` in the approvals folder.
- To look for errors, count or filter with the token removed (source: session
  transcript 2026-12-21 03:44Z):

  ```bash
  grep -c -i "error\|traceback" $L
  grep -i "error\|traceback" $L | sed -E 's/(access_token|token)=[^ &"]+/\1=<redacted>/g' | head -3 | cut -c1-200
  ```

## 17. Stop only what you started

Why: other sessions run servers and jobs on the same machines.

Stop a server or kill a job by the task, process or job id you recorded when
you started it. Jobs you did not submit are not yours, even when they block
you.

## What is not proven or known to fail

- Whether file locks hold between cluster nodes on `/groups` was not checked.
  ws1 mounts it NFS 4.1 with `local_lock=none`.
- The two Python environments still share a name and differ. Only one
  Ultralytics pair (8.3.169 and 8.3.214) was compared, on one model.
- The single-writer rule is not enforced by code and three workflows still
  write the registry from a node by default (rule 9).
- `--registry-update none` on those three was not run on real data.
- The cluster's own guidance (internal, `https://hpc.int.janelia.org/llms.txt`)
  says unattended agents should submit through its sandbox wrappers. The
  December run submitted with `bsub` through the poller host with Jeremy
  present. An unattended run was not attempted.
- Nothing checks that a job file's deployment was CI green. The job files
  check the commit and a clean tree only.
