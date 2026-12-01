# Cluster (LSF) training module: review and proposed design

- **Status:** design accepted in direction by Jeremy (§3). Stage 1 (trainer enforcement) and the historical metrics backfill are done (§5). The cluster workflow itself (`workflows/training.smk`) is not built.
- **Owner:** Jeremy Delahanty. Drafted by the `cluster-training-workload` session.
- **Reviewed:** 2026-11-17 against `main` at `aaf9204c`; status updated 2026-12-01.
- **Supporting reports:** four review reports (entry points, provenance fields, LSF reuse, detect path) and the csub LSF inventory were kept in a session scratchpad that has since been cleared. Their findings are summarized below; file:line citations refer to `aaf9204c`.

## 1. Review findings

### 1.1 No model has ever been trained on LSF

- No training run in the evidence ran on LSF.
  - All 13 `training_runs` rows record host `delahantyj-ws1` (RTX A6000).
  - About 5 further unregistered runs also ran on ws1.
- None of the tracked training launchers submits a training job:
  - The `run_*_training_pipeline.py` wrappers call the trainer with `subprocess.run` on whatever machine runs them.
  - The three `submit_*training*_bsub.sh` scripts do data import, review bootstrap and analytics, not training.
- Places searched, all with no hit: all 595 branch tips, every Palette checkout and deployment (`~/gitrepos`, 77 `~/.palette/deployments`, 325 `/groups` deployments), other repos, shell history, and the Claude/Codex transcripts.
- Likely source of the belief that cluster training exists: LSF jobs that work on training *data* on `gpu_l4`.
  - Examples: `batman_training_canary_20260806_v1`, `predict_training_detections`, `keypoints_training`, `subject_masks_training`.
  - All of these are inference or data preparation, not model training.
- Caveat: LSF accounting (`bhist`/`bacct`) is not available on ws1, so it was not queried.

### 1.2 Training throws away provenance it already collects

| Field | Inference (detect on goodbatbadbat arena_4) | Training (all 13 rows) |
|---|---|---|
| LSF job id / index / queue | recorded | none |
| Node, GPU model/UUID, driver, CUDA, compute capability | recorded (`h07u19`, Tesla T4) | hostname only |
| Commit, clean tree, deployment path | clean, pinned | recorded but never enforced; 12/13 runs dirty |
| Import path of `fisheye` | checked (shell launchers) | not checked |
| Resource request, exit code/signal, end time, telemetry | partly recorded | none |
| Base-weight sha256 | n/a | detect: no; pose: yes |
| Training-data content digest | n/a | none (`set_id` is a name plus a counter) |

Why the training side loses these fields:

- `build_invocation_record` (`shared/system_metadata.py:759-803`) keeps only hostname, user, OS and kernel from `get_platform_info`. That function already collects the LSB_* variables (`:209-222`).
- UNet training calls `get_environment_info()` and keeps only `hostname` (`train_unet_subject_masks.py:1128-1151`).
- The invocation record is built only when `--log-registry` is on.
- `register_training_run` upserts its own invocation record over the original one.

### 1.3 Training's code identity is already partly lost (verified directly)

Commit availability for the 13 registered runs' commits:

| Where the commit exists | Runs |
|---|---|
| Local and shared `/groups` repos | 1: `pose_head_192` at `7c7df69f`, clean |
| Only in `/groups/johnson/johnsonlab/jeremy/gitrepos/palette.login-node-7d011a8.bak` | 8: detect v002/v003/v004 (v004 is promoted), detect v007, pose v002/v004, pose `kpt5_warm_v2`, subject_masks v001 |
| Nowhere | 4: eye_mask union, pose traditional, two pose v001 runs |

- All of them except `pose_head_192` were also dirty, with 2 to 50 modified files.
- **Do not delete that `.bak` repo.** Preserving the 8 commits there needs your approval; one option is pushing them under an archive ref.

### 1.4 Defects in the training loop (detect confirmed; most are shared)

1. **Metrics describe the wrong checkpoint.**
   - The registry stores last-epoch metrics but registers `best.pt` (`train_detection.py:2005-2011`, `register_training_run.py:26-49`).
   - v004: mAP50-95 0.708 recorded vs 0.714 for best.pt. v007: 0.770 vs 0.795.
2. **`status=success` is written with no checks** (`:2096-2110`), even if best.pt or the report is missing.
   - Ranked resolution (`registry/model_resolution.py:411-493`) picks it immediately and does not require `model_sha256`.
3. **Registry write errors are only warned about** (`training_run_shared.py:121-122`).
4. **A config-load failure exits 0** (`:1597-1617`, `:2254`).
5. **Reruns overwrite the earlier row.**
   - The rerun's output directory gets a numbered suffix, but the registry `run_id` stays as `--run-name`.
   - The upsert replaces the earlier row's paths with the new directory's.
6. **Training never checks its data against the manifest.**
   - It reads whatever `zarr_path` the config names.
   - The relocated v004 config still points at `/nvme1`.

### 1.5 What breaks on an LSF node

- **Registry writes go to the canonical registry over NFS, and succeed.**
  - With no `--registry`, `configs/fisheye/registry.yaml` resolves to the canonical `/groups` registry.
  - Even opening it writes, because the schema is initialised on open.
  - The trainers ignore `PALETTE_DISABLE_REGISTRY_WRITES`.
- **Output paths default to `/nvme1/models`.** That path does not exist on nodes, so output falls back to an uncontrolled `runs/` directory under the current working directory.
- **Only Ctrl-C is handled.** `bkill` or hitting walltime leaves a stale `in_progress` row.
- **TensorRT export is inside the training job** and calls `trtexec` at a hardcoded path.
- **Detect reads its zarr straight from NFS.** Pose already stages its data first.

### 1.6 What the LSF kernel offers (`src/fisheye/cluster/lsf/`)

The brief and the earlier investigator report need one correction.

- **Commit enforcement on the node exists only in the shell launchers** (`submit_analysis_workflow_bsub.sh:248-286`). They re-check HEAD, refuse a dirty tree, prove `fisheye.__file__`, and refuse to run outside LSF.
- **The Python kernel checks none of this on the node.**
  - Planners record the commit at plan time and export `PALETTE_COMMIT`, but nothing reads it on the node.
  - `runtime.py` runs without `LSB_JOBID` and records the job as "manual".
- **Reusable as-is:**
  - `LsfWorkflow` / `LsfJob` / `LsfDependency`
  - `submit_lsf_workflow` (submission via ssh `login1-citrus-poller`)
  - immutable `plan.json` plus refusal to resubmit
  - the fail gate on missing expected outputs
  - scratch-confined cleanup
  - `runtime.run_with_status`
  - `run_with_resource_telemetry` and `GpuRuntimeTelemetrySampler`
  - `build_run_provenance`, `get_gpu_info` and `get_environment_info`
- **Needs extending:**
  - A typed GPU spec. `gpus>0` currently renders only a bare `-gpu num=N`.
  - `-wa`/`-wt` warning signals before the walltime kill.
  - A heartbeat for long jobs.
  - An opt-in node-side provenance guard.
- **Missing:**
  - A training receipt and a ws1 training registrar.
  - A controlled run directory.
  - Checkpoint/resume (later).
  - Multi-GPU DDP training (not needed for detect).
- **Queues and walltime:** only `gpu_l4` and `gpu_t4` appear anywhere in the repo, and the longest planner walltime is 8 h.
- **Registrar precedent:**
  - The LSF job writes a sealed, digest-named receipt carrying `producer_git_sha`.
  - ws1 registers from a deployment at that commit through `publish_registry_shadow(mutate=...)`, which refuses any host except the writer host.
  - Intake does this in `flow/intake.py:132-186,361-403`. Training already has one precedent: `register_recovered_training_archives.py:152`.

### 1.7 Detect sizing (estimate)

- **Data:** about 14k frames at 640×640, roughly 3 GB.
- **Past runs:** 0.5–0.7 h on the A6000. Peak GPU memory was never recorded.
- **On `gpu_l4`:** batch 256 may not fit in 24 GB. Expect 1–2 h and about 32 GB of host RAM.

## 2. Proposed design

### 2.1 Shape: three phases with one owner per boundary

```
ws1  PLAN       resolve + validate dataset, compute digests, write immutable plan.json
                (deployment path + full commit, task, dataset digest, config digest,
                 base-weight sha256, seed, resources, fresh run dir on /groups)
       |  submit_lsf_workflow (existing kernel)
node EXECUTE    provenance guard -> verify input digests -> train (registry OFF,
                hard-refused) -> ONNX export -> sealed receipt written LAST
       |  receipt (digest-named JSON beside the run dir)
ws1  REGISTER   registrar runs from the deployment at receipt.producer_commit,
                publish_registry_shadow(mutate=...), fail closed
```

- **Revised 2026-11-17: build on the Snakemake runner, not a new package.** Jeremy's goal is to replace bespoke shell launchers with Snakemake. That plan already exists and its intake slice is built: see `docs/design/2026-10-07-workflow-runner/README.md` (`palette-flow` env, `workflows/intake.smk`, `fisheye.flow.lsf.run_attempt`).
  - Training becomes `workflows/training.smk`.
  - **PLAN:** a localrule on ws1.
  - **EXECUTE:** a local rule that submits through `fisheye.flow.lsf.run_attempt`. That function already gives NFS heartbeat, `result.json`/`exit_code`, the login-node contact budget, and "ended without status = failed".
  - **REGISTER:** a localrule on the writer host through `shadow_publish`.
  - **Done sentinel:** written only after Palette's receipt check passes (runner design §4).
  - **What remains in Python:** the per-task adapters below, plus a small `fisheye.flow.training` module for the plan/receipt contract. This is the "plan executor" generalisation the runner design anticipated in §8.
- *(Superseded)* **Package:** a new `fisheye.cluster.training` package built on the existing kernel. It is not a parallel kernel.
- **Task adapters:** each task (detect first, then pose, then subject_mask) supplies an adapter with four parts:
  - `build_plan`: validates the task's dataset and returns its inputs and digests.
  - `node_command`: the trainer argv.
  - `collect_outputs`: weights, metrics bound to those weights, and ONNX.
  - `registry_rows`: the row values to record.
- **Shared mechanics, owned by the module:**
  - the plan and receipt formats
  - the provenance guard
  - resources, the run directory and signals
  - the registrar
- **No one-off scripts:** one CLI, `scripts/py -m fisheye.cluster.training plan|submit|register --task detect ...`.

### 2.2 Provenance contract (the "same as inference" part)

The receipt carries:

- **Execution:** LSF job id/index, queue, node, GPU model/UUID/driver/CUDA, requested vs effective resources, start/end UTC, exit code/signal, peak GPU/host memory, and telemetry summary. Built from the existing `get_environment_info`/`build_run_provenance` and resource telemetry.
- **Code:** deployment path, full commit, and clean-tree and `fisheye.__file__` proofs, re-checked on the node by the guard rather than only at plan time.
- **Inputs:** plan digest, dataset content digest, config digest, base-weight sha256 and seed.
- **Outputs:** sha256 of best.pt, last.pt, results.csv and ONNX, plus metrics of the epoch that produced best.pt, bound to best.pt's sha.

The node guard is an opt-in kernel feature, so inference planners can adopt it later. That would also close the gap where nothing reads `PALETTE_COMMIT`.

### 2.3 Staged PRs (per AGENTS.md: extraction, enforcement, schema and activation kept separate)

1. **Enforcement corrections in the trainers** (behavior change, tested), shared where possible:
   - Honor a registry-write refusal and never open the registry when logging is off.
   - Exit non-zero on config or setup failure.
   - Record metrics for best.pt's epoch.
   - Stop dropping the LSF/GPU fields in `build_invocation_record`. The change only adds keys to `invocation_json`.
2. **Kernel extension:** typed GPU spec, `-wa`/`-wt` signals forwarded to the trainer, and the opt-in node provenance guard. Existing planners are unchanged.
3. **Training module plus detect adapter:** plan, execute, receipt, registrar, and a dataset content digest for detect training zarrs. Unit tests use fake LSF, and a real-zarr tiny-dataset test runs locally.
4. **Canary (needs your authorization):**
   - one detect training job on a GPU queue from a commit-pinned deployment
   - output to a fresh, selector-ineligible run
   - registered by the ws1 registrar
   - result compared against v004
5. **Pose adapter, then subject-mask adapter.**
6. **Your decisions (separate PRs):** a selection gate or status for trained runs, and any `training_runs` column migration.

Not touched: the multi-fish-intake-and-training session's promotion refusal (`detect_training_promotion_backend.py:168-176`) and the top-k/`max_det` defaults. TensorRT engine building moves out of the training job into the existing export/promotion step.

## 3. Decisions (Jeremy, 2026-11-17)

1. **GPU queues:** L4, A100 and H100 are available.
   - Live `bqueues` via `login1-citrus-poller` on 2026-11-17 13:3x:

     | Queue | Pending | Running |
     |---|---|---|
     | `gpu_l4` | 6503 | 2003 |
     | `gpu_a100` | 432 | 708 |
     | `gpu_h100` | 44 | 444 |
     | `gpu_h200` | 0 | 56 |
     | `gpu_rtx6000` | 0 | 186 |
     | `gpu_short` | — | — |

     There are also `*_parallel` variants.
   - **Default RUNLIMIT is 120 min** on gpu_l4, gpu_a100 and gpu_h100, and the maximum is 14 days. Every training job must pass an explicit `-W` or it is killed at 2 h.
   - Slot guidance from the HPC docs: 8 slots per L4 GPU, 12 per A100/H100/H200, 16 per RTX 6000 Pro. One slot is 15 GB of RAM.
   - Prices per GPU-hour: L4 $0.10, A100 $0.20, H100 $0.65, RTX 6000 Pro $0.50.
   - **Jeremy, 2026-11-17: use the L4s.** Plan:
     - Make the queue a typed, recorded resource setting, not part of the scientific recipe.
     - Detect trains on `gpu_l4`: `-n 8 -gpu "num=1"` with an explicit `-W`.
     - The L4 has 24 GB. If v004's batch 256 does not fit, the reduced batch is recorded as a named recipe override.
     - The canary measures peak GPU memory. Expect queue waits: gpu_l4 had 6503 pending jobs at the time of the check.
2. **Provenance lives in `invocation_json` first.** Agreed; there is no migration.
3. **Cluster runs register in a status ranked resolution ignores** and are promoted explicitly. Agreed.
4. **Corrected best.pt metrics will be recorded.**
   - Historical rows whose metrics are invalid for the registered weights may be rewritten.
   - The rewrite goes through the ws1 writer path as a scripted, receipted backfill. The original values are kept in the backfill receipt.
5. **Archive of the eight commits: DONE 2026-11-17.**
   - Location: `/groups/johnson/johnsonlab/jeremy/operations/training_code_archive_20261117/`. It holds a complete-history git bundle (sha256 `2d850b10…`), `manifest.json` and a README.
   - The bundle was restored into an empty repo and checked: all 8 commits restored and fsck was clean.
   - The same refs exist locally as `refs/archive/training/<run_id>`.
   - Not pushed to GitHub: that history carries ~673 MB of committed YOLO weights and images that are absent from origin. A GitHub push needs a separate decision.
   - 4 commits are unrecoverable: eye_mask union, pose traditional, and two pose v001 runs.

## 3a. Original decision list

1. **GPU queue and walltime.** The repo only uses `gpu_l4` and `gpu_t4`.
   - Do you have A100/H100 queue access, and what is the queue walltime cap?
   - The L4 is fine for detect if the batch is reduced. A batch change alters a training hyperparameter, so it would be recorded as a named recipe override.
2. **Where provenance lives.**
   - (a) In `invocation_json` only, with no migration. Recommended first.
   - (b) Also add queryable `training_runs` columns. This is a migration and needs your approval in PR-monitor's session plus a separate apply step.
3. **How cluster-trained runs enter selection.**
   - (a) Register with a status ranked resolution ignores, and promote explicitly. Recommended.
   - (b) Add a metric gate before `success`.
   - Either option changes admission behavior.
4. **Fix the metric/weight mismatch for existing rows?** Choose between leaving the historical rows as they are and recording corrected metrics under a new key. The rows themselves should not be rewritten.
5. **Code identity of past models.** Approve preserving the 8 commits that exist only in `palette.login-node-7d011a8.bak` (for example, push them under `refs/archive/training/*`). The 4 commits that are already lost cannot be recovered.

## 4. Facts found later (2026-11-17), from the csub LSF inventory

Source: the `csub-palette-integration` session's answers to an 11-question LSF inventory (2026-11-17).

- **The environments differ.**
  - On compute nodes, `scripts/py` resolves `$HOME` to `/groups/ahrens/home/delahantyj/miniforge3/envs/palette-py311`: ultralytics 8.3.169, torch 2.5.1.
  - ws1's env has ultralytics 8.3.214 and, as imported, torch 2.6.0+cu124. *Corrected 2026-12-01:* this doc previously said torch 2.7. That figure came from package metadata, which reads 2.7.1, but the installed torch module is 2.6.0+cu124. Always record versions from the imported modules.
  - The registry's `training_runs.invocation_json` shows what trained each model. 12 of the 13 registered runs, including detect v004, used torch 2.6.0+cu124 with ultralytics 8.3.214. Only `pose_head_192_recovered_reviewed_v001_yolo11n_100e_20260915` used torch 2.5.1+cu124.
  - `pip-packages-exact.txt` (torch 2.5.1+cu121, ultralytics 8.3.169) matches the cluster env, not any registered run.
  - A cluster canary would therefore not reproduce ws1's software. The plan must pin, and record, the interpreter (`PALETTE_PYTHON`) and package versions.
  - Bringing the two envs into line is an install, which needs Jeremy's approval.
- **Memory is granted per slot.** LSF footers show granted memory = slots × 15 GB, whatever `rusage[mem]` asks. So `-n 8` on gpu_l4 gives 120 GB of host RAM.
- **Ultralytics reaches the network.**
  - The cluster home's Ultralytics settings have `sync: true`, and the AMP check and fonts download.
  - Training must set `YOLO_CONFIG_DIR` (and `MPLCONFIGDIR`) to job scratch.
  - Base weights must be passed as an absolute, sha256-pinned path, never the bare `yolo11n.pt`.
- **Billing goes to `ahrens`.** No `-P` flag is passed.

## 5. Status (2026-12-01)

**Done (stage 1 of §2.3, plus decision 4):**

- **#465 merged** (`21973b71`): `fisheye.registry.write_policy`, plus the detect fixes. Training never opens the registry when writes are disabled, refuses to write it inside an LSF job, fails the run on a registry write failure, binds metrics to `best.pt`, and records LSF and GPU identity in `invocation_json`.
- **#466 merged** (`035ccf3b`): the same for pose and the subject-mask U-Net. Neither records success without its best checkpoint. The `best.pt` binding is shared in `training_run_shared`.
- **#467 merged** (`e2495c0f`): `fisheye.utils.backfill_training_best_metrics`.
- **Backfill applied 2026-11-21 23:05Z** (Jeremy approved), from the pinned deployment of `e2495c0f` on ws1:
  - Result: 5 corrected, 1 filled, 5 confirmed; 22 row updates; integrity check clean.
  - A fresh re-plan reports every row `already_bound`.
  - Receipt: `/groups/johnson/johnsonlab/jeremy/operations/training_best_metrics_backfill_20261117/receipt_20261121T230529.json`.
  - Backup: `registries/backups/palette_registry.before_best_metrics_backfill_20261121T230528Z.sqlite`.
  - All detect and pose `training_runs` rows now carry `metrics_source: "best.pt:train_metrics"` and are comparable.
- **#494 open:** the remaining private copies of the registry-write switch adopt `write_policy`, with an AST guard against new copies.
  - `registry.stage_complete` still honours only `"1"`. Aligning it is a separate enforcement correction.

**Not done:** stages 2–6 of §2.3, starting with `workflows/training.smk` for detect on `gpu_l4`.

**Open before the canary:**

1. **Execution environment: resolved by a container image** (built 2026-12-01 by `csub-palette-integration`; definition in `containers/cluster/`, PR #497).
   - Jeremy's decisions:
     - versions pinned to what ws1 imports (torch 2.6.0+cu124, ultralytics 8.3.214, which matches v004);
     - the Palette code is baked into the image;
     - built with podman and converted to Apptainer `.sif`, stored under `/groups/johnson`.
   - First image: `/groups/johnson/johnsonlab/jeremy/images/palette/palette-f8cc0ff52286.sif`.
     - Its sha256 is `6e816e41027d60ad566d789742f45f908e4bb6f950fa138976f452191e99026c` (re-verified on ws1).
     - Its OCI digest is `sha256:b6d021bd…` and it was built from `palette_commit` `f8cc0ff5`.
   - What the plan pins:
     - the `.sif` path and sha256;
     - `image_digest`;
     - `palette_commit`;
     - `env_lock_sha256`;
     - optionally `image_ref`, once the image is in a registry.
   - What the node checks:
     - The image has no `.git`, so the node compares the plan against `/opt/palette/IDENTITY.json` (`palette.image_identity.v1`), not `git rev-parse`.
     - It reports the imported package versions, plus the host's driver, GPU, OS and container runtime.
   - Code later than the image's commit needs a new image.
   - Not yet verified on a cluster node: L4 drivers, Kerberos NFS inside the container, and the `rhel10` queue (Janelia is moving every production queue to RHEL 10).
2. **Canary dataset.** The 2026-11-30 decode-parity report (`docs/diagnostics/training_decode_parity_2026-11-30.md`, on branch `agent/palette/training-decode-parity-20261130`) finds the sleepyfish 2026-05-05 OpenCV and kvikio training stores range-expanded. They make up 16.6% of detect v004's samples.
   - A canary that reruns v004's recipe carries that defect.
   - Either the canary uses a clean set, or it waits for the PyNvVC-only training decode (Jeremy decision, 2026-11-30; not yet written).
3. **The canary submission itself** needs Jeremy's authorization (§2.3 stage 4).
