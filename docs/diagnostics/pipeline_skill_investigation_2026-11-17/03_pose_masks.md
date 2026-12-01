# Slice 03: per-frame model inference (pose/keypoints, subject masks, body frame, shape/gaze prerequisites)

Snapshot: `origin/main` 8d5d7809 (2026-11-17), read at
`.../scratchpad/palette-main`. All paths below are relative to that snapshot root.
Labels: **[V]** = verified by reading code. **[D]** = stated in a doc only. **[I]** = my inference.

---

## 0. Headline findings

1. **There are two maintained planner-backed DAGs for this slice. Neither is triggered automatically.**
   - `scripts/run_clipped_inference_dag.sh` → `fisheye.cluster.clipped_inference` is the clipped-recording orchestrator. Its scopes are `full|keypoints|detection|downstream`.
   - `scripts/submit_whole_recording_analysis_bsub.sh` → `fisheye.cluster.whole_recording_analysis` runs concurrent keypoints and subject masks for whole-video recordings.
   - Both are hand-launched with a hand-written target manifest. They were last changed on 2026-08-31 and 2026-08-16. No campaign doc dated after September exists for either.
2. **The modern keypoint path never runs the legacy refiner.**
   - Whole-recording uses `finalize_whole_recording_keypoint_v2`, which publishes raw + quality + refined + body_frame as four selector-ineligible runs. **[V]** `cluster/keypoints/common.py:1135-1250`
   - Clipped uses `keypoint_refinement_mode=canonical_passthrough_v1`. Masks take eye assignment from canonical `keypoints_runs`. **[V]** `cluster/clipped_inference.py:1302-1304, 2467`
   - The legacy `fisheye.refinement.refine_keypoints` fails closed unless `--allow-legacy-unverified-diagnostic-output` is passed, and that output is permanently non-selector. **[V]** `refinement/refine_keypoints.py:119-141`
   - So `submit_refine_keypoints_batches_bsub.sh` and the refine step of `submit_clipped_collection_keypoints_bsub.sh` cannot produce canonical refined keypoints. **[V/I]** `utils/refine_keypoints_batch.py:201-215` and `cluster/keypoints/clipped_collection.py:488-504` do not pass that flag.
3. **Both DAGs publish *inactive* candidates. Activation is a separate step, and it is a technical authority step, not a review.**
   - Keypoints: a root `keypoint_bundle_authority` is set through `fisheye.utils.activate_keypoint_v2_bundle`. Its default is plan-only, and `--apply --reviewed-plan` applies it. **[V]**
   - Subject masks: the root `subject_mask_authority` is set only by `publish_recording_bundle --activate`. **[V]** `cluster/subject_masks/publish_recording_bundle.py:1217, 1445`
   - Neither DAG passes `--activate`. **[V]** `publish_receipt_composed_bundle.py:335` hard-codes `activate=False`.
   - I found no standalone CLI that activates an already-published subject-mask bundle. **[V by grep: `activate_subject_mask_bundle` has one caller]**
4. **The pose model is scientifically unaccepted.**
   - The whole-recording keypoint-v2 adapter doc records a machinery-only PASS.
   - It explicitly rejects the current model/input pairing (70.93% yield; v007 produced 0 poses).
   - Its open items are "train successor model before broad inference or activation". **[D]** `docs/whole_recording_keypoint_v2_production_adapter_20260805.md:418-505`
5. **Unified (Citrus v2) recordings have no detection/crops, so this slice has never run on new data.**
   - Source: memory note from 2026-11-15 (`project_unified_recordings_intake_only`). **[I/memory]**
   - Every chain below therefore begins at an upstream gap.

---

## 1. Stage order and dependency edges

### 1a. Whole-recording (non-clipped) path — `fisheye.cluster.whole_recording_analysis` [V]

**Prerequisites**, all named in a `palette.whole_recording_keypoint_targets.v1` manifest (`cluster/keypoints/whole_recording.py:57, 205-275`):
- registered `recording_id` + `recording_dir`;
- `analysis_zarr`, which must be inside the recording dir;
- `crop_run` (crop-v2 geometry) + optional `geometry_crop_run`;
- a complete flat ROI cache manifest (`roi_cache_manifest`), or `--roi-cache-policy build` to prepend cache jobs;
- an exact pose model set/run in the registry;
- a digest-bound pose model-input contract JSON;
- a subject-mask model resolvable in the registry by coverage class/key/label schema.

```
[cache:<t> (optional, --roi-cache-policy build; gpu_l4 NVDEC bundle)]
   ├─> predict:<t>      run_whole_recording_keypoint_terminal (gpu_l4, 1 GPU)
   │      └─> refine:<t> finalize_whole_recording_keypoint_v2 (short CPU)
   │             writes keypoints_runs/keypoints_<L>, keypoint_quality_runs/keypoint_quality_<L>,
   │                    refined_keypoints_runs/refined_keypoints_<L>, analysis/body_frame_runs/body_frame_<L>
   └─> mask_infer:<t>   fisheye.cluster.subject_masks.recording inference (gpu_l4, 8c/48G)
          writes subject_mask_shard_runs/<raw-worker-run> (+ refined draft in handoff package)
   mask_finalize:<t>  depends on mask_infer AND refine (needs refined keypoints for eye L/R assignment)
   mask_publish:<t>   publish_recording_bundle → inactive 4-member bundle
                      (raw subject_mask_runs, refined_subject_masks_runs, quality, sampled-contour cache)
   analysis_validate  (whole_recording_analysis_validate, optional --no-analysis-validation)
   registry_finalize  (whole_recording_analysis_registry_finalize --apply; writes registry stage rows)
   roi_cache_cleanup  (optional --cleanup-roi-caches-after-success)
```

Code locations:
- job keys: `whole_recording_analysis.py:328, 443, 509, 539, 616, 918-950`
- prediction/refinement jobs: `cluster/keypoints/common.py:979-1250`

### 1b. Clipped-recording path — `fisheye.cluster.clipped_inference` (scope `full` or `downstream`) [V + D]

This path includes detection, which belongs to another slice. The sub-chain relevant here is:

```
... strict crop-v2 / hybrid crop provider -> crop_roi_cache array (8+8+6 bundles)
  -> proxy crop binding
  -> keypoint_finalize_preflight
  -> keypoints array[clips] (run_keypoints_with_registry_model, legacy_noncanonical shard runs, gpu_t4 default)
  -> keypoint_finalize (finalize_keypoint_shards → keypoints_runs/<run>; or strict v2 bundle profile)
  -> subject_mask_inference array[clips] (staged_inference, gpu_l4)   [parallel with keypoints]
  -> [mask_grid] (with --encoded-mask-packages)
  -> subject_mask_refine_package array[clips] (finalize_subject_mask_clip_package; needs keypoint_finalize)
  -> subject_mask_collection_publication (publish_receipt_composed_bundle, activate=False)
  -> validation (clipped_inference_validate)
  -> registry_finalize (campaign-wide) -> nrs_cleanup
```

Code locations:
- stage names: `clipped_inference.py:1050-1624, 3054-3921, 4216-4260`
- scopes: `:135-138`
- CLI: `:4546-4700`

**Doc-vs-code mismatch.** `docs/clipped_inference_dag.md:191-197, 362` still shows "keypoint finalize → keypoint refine". The code now uses `canonical_passthrough_v1` and has no refine job.

### 1c. Downstream of these products (gates only; computation is another slice)

- **Subject shape.** It resolves the root `subject_mask_authority`, or an exact bundle id with `allow_inactive_subject_mask_bundle=True`. **[V]** `analysis/subject_shape_runs.py:4010-4040`; `analysis_workflows/materializers/subject_shape.py:163-473`
- **Eye angles.** They need refined eye components + body frame. **[I]** I did not trace this in detail.
- **Eye-gaze prerequisites cohort.** It is a frozen-cohort prove→materialize tool. It requires exactly one *inactive* subject-mask bundle and a keypoint coordinate successor bound to the active `keypoint_bundle_authority`. **[V]** `utils/materialize_eye_gaze_prerequisite_cohort.py:1-13`
  - Its run names are hard-coded to the GoodBatBadBat 2026-08-31 campaign (`:50-52`). It is a cohort one-off, not a general stage.
- **Gaze convention human review.** `review_eye_gaze_prerequisite_cohort plan|template|accept|validate` creates the receipt. **[V]**
  - `materialize_composable_chaser_successor_cohort.py:297, 1337` enforces it.

---

## 2. Production stages: entry point, host, model/input selection, outputs, completion

| Stage | Supported entry point | Host | Inputs/model selection | Writes | Completion marker |
|---|---|---|---|---|---|
| Whole-recording keypoints + masks (combined) | `scripts/submit_whole_recording_analysis_bsub.sh --manifest M --run-label L --run-root R --palette-repo P --palette-commit SHA --model-set-id S --model-run-id RUN --model-input-contract C [--roi-cache-policy existing\|build] [--max-active-targets N] (--dry-run\|--apply)` | Planning: wherever it is invoked. `--apply` runs `bsub` **locally** via `subprocess.run` (`whole_recording_analysis.py:1179-1190`), so run it where `bsub` exists. GPU: `gpu_l4`. CPU: `short`. | Pose: exact registry set/run with sha256 check (`common.py:396-467`). Contract: `--model-input-contract`. **Masks: registry *ranking* by coverage class/key/label schema/top-k at job runtime, with no exact pin** (`whole_recording_analysis.py:365-376`; `recording.py:174-183` supports `--model-set-id/--model-run-id`, but the DAG does not pass them). | See 1a | Per-job `palette.lsf_job_runtime_status.v1` JSON in `R/status/`. It reads `succeeded` only if the worker exited 0 **and** all expected outputs exist (`cluster/lsf/runtime.py:276-285`). Zarr run completion attrs on each run. `R/lsf_submission.json`. Validation JSON. Registry finalizer JSON. |
| Whole-recording keypoints only | `scripts/submit_whole_recording_keypoints_bsub.sh` (same required flags; `fisheye.cluster.keypoints.whole_recording`) | same | same | 4 v2 candidate runs, no selectors, no registry. The terminal `registry_finalize` job is a *validator*, not a registry writer (`cluster/keypoints/registry_finalize.py:1-5`). | Same envelope. `R/finalization/<t>.json`. |
| Clipped full/downstream DAG | `scripts/run_clipped_inference_dag.sh --workflow-scope full\|downstream\|keypoints --manifest M(palette.clipped_inference_targets.v1) --run-label L --run-root R --detection-set-id/--detection-run-id --pose-set-id/--pose-run-id --subject-mask-set-id/--subject-mask-run-id [--pose-model-input-contract C] [--registered-gate-requirement required] [--encoded-mask-packages] (--dry-run\|--apply)` | Planning on the workstation. `--apply` sends each `bsub` via `ssh login1-citrus-poller` (`clipped_inference.py:4520-4543`). Keypoints default to `gpu_t4`, masks to `gpu_l4`. | All models pinned by set/run and verified by path + SHA-256 at plan time [D] (`clipped_inference_dag.md:134-139`). | `keypoints_runs`, `subject_mask_runs`, `refined_subject_masks_runs`, quality, bundle (inactive), registry rows | Same envelope. Validator `status=ok`. Registry `reconcile.json`. |
| Clipped keypoints, stage-only | `scripts/submit_clipped_collection_keypoints_bsub.sh --zarr Z --collection-id ID --cache-dir-root D --all-clips (--dry-run\|--apply)` | GPU `gpu_l4`, CPU `short`. **`--apply` creates proxy crop runs on the submit host itself.** | Registry model | Shard runs → merged proxy → keypoints → (legacy refine, **which fails closed**; see §0.2) | Envelope |
| Clipped masks, stage-only | `scripts/submit_clipped_collection_subject_masks_bsub.sh --zarr Z --collection-id ID --cache-dir-root D --all-clips --assignment-keypoints-run RUN (--dry-run\|--apply)` | GPU `gpu_l4` + `short` finalizer | `infer_unet_subject_masks` registry resolution | `subject_mask_shard_runs`, `refined_subject_masks_runs` via legacy `finalize_subject_masks` (not a bundle) | Envelope |
| Keypoint v2 activation | `scripts/py -m fisheye.utils.activate_keypoint_v2_bundle Z --crop-run --raw-run --quality-run --refined-run --body-frame-run --result-json PLAN`, then the same with `--apply --reviewed-plan PLAN` | Workstation (Zarr write under the metadata lock) | Exact run IDs from the DAG plan | Root `keypoint_bundle_authority` | Plan revalidated against live state; lease; consolidated check |
| Subject-mask bundle activation | Only `python -m fisheye.cluster.subject_masks.publish_recording_bundle ... --activate`, at publication time | — | — | Root `subject_mask_authority` + `selector_eligible` on members (`shared/zarr/subject_mask_bundle_publication.py:1869-1960`) | Direct + consolidated agreement check |
| Refined-subject-mask copy promotion | `scripts/submit_refined_subject_mask_promotion_bsub.sh --source-zarr --source-run --target-zarr --expected-rows N --registry R [--evidence-json] [--dry-run]` | LSF `local` queue | A completed refined run in another archive | Copies to the target, validates, sets `latest`/`latest_complete`/review pointer, updates registry projections (`utils/promote_refined_subject_mask_run.py:44, 291-318`) | Validation + publish |

**Model store.** The canonical ONNX manifest (`shared/canonical_onnx_model_manifest.py`) feeds export, promotion and realtime deployment (`promote_registered_model.py`, `export_pose_deployment_bundle.py`). **It is not consulted by offline pose or mask inference.** Offline inference resolves models from the registry `load_candidates(task="pose")` (`common.py:430-440`). **[V by grep]**

---

## 3. Verification and failure/retry

**Verification**
- Dry-run first, always. Both DAGs write `plan.json`/`lsf_plan.json` and print `bsub` templates. Check queues, run names, model sha, and that the expected outputs are absent.
- Post-run, whole-recording: `scripts/py -m fisheye.cluster.whole_recording_analysis_validate R/plan.json --sample-rows 32 --output-json OUT`.
- Post-run, clipped: `scripts/py -m fisheye.cluster.clipped_inference_validate --plan R/plan.json --target-id T`.
- Status: read every `R/status/*.json` for `status=succeeded`. A missing status file plus an LSF exit means the job died before or outside the wrapper (see the runner design §1.1).
- Refined masks: `scripts/py -m fisheye.utils.validate_refined_subject_mask_contract Z`.
- Keypoint review state: `scripts/py -m fisheye.utils.show_keypoint_review_status Z`.
- Registry steps: `fisheye.utils.check_recording_steps`.

**Failure / retry** [V/D]
- Downstream jobs use whole-array `done()` barriers. One failed element leaves its dependents PENDING forever. Nothing watches the graph after submission, so someone must `bkill`. **[D]** runner design §1.1
- Output collisions are refused, and complete runs are never overwritten. A retry needs a **new run label / run root**, or the family recovery planner:
  - `fisheye.cluster.clipped_inference_keypoint_recovery --source-plan --run-root --recovery-label (--dry-run|--apply)` resumes after caches and raw masks are complete (`clipped_inference_dag.md:340-386`).
  - `clipped_inference_detect_quality_recovery` (detection geometry).
  - `clipped_inference_import_recovery` (only for the `streaming_rollback_v1` profile).
  - `--resume-existing-detections` reuses imported detection groups.
  - Whole-recording has **no** recovery planner. A rerun needs a fresh label, and the half-written incomplete runs remain as tombstones. **[I]**
- Known pose failure mode: model/input mismatch gives a low yield (0% at v007). The plan fails closed on a missing or stale model-input contract.
- Sandbox caveat (AGENTS.md): real-Zarr reads may hang in the Codex sandbox. Use the metadata-file fallback.

---

## 4. Human gates: real vs optional

| Gate | Kind | Enforced in code? |
|---|---|---|
| Dry-run plan review before `--apply` | Operator practice | **No.** `--apply` does not require a prior dry-run artifact (whole-recording refuses only an existing `lsf_submission.json`). |
| Keypoint v2 bundle activation | Technical authority with a reviewed plan file | **Yes.** `--apply` requires `--reviewed-plan` and revalidates live state. It does not record a reviewer identity or a scientific acceptance; the checklist Phase 5 is open. |
| Pose model scientific acceptance | Project decision | **No code gate.** It is documented as pending (adapter doc). |
| Subject-mask bundle activation | Technical authority | Activation itself has no review check (checklist product matrix line 75). It matters downstream because subject shape requires the active authority unless `allow_inactive` + an exact bundle id is given. |
| Refined subject-mask component review (`approved`) | Training-use gate | **Yes, for training export only:** `prepare_subject_mask_training_from_registry.py:384-386` refuses unless `--allow-unapproved-refined`. **Not** required for analysis consumers. The operator guide says refined runs "are candidates until reviewed" (`pipeline_workflow.md:532-535`); for analysis that is advisory. |
| Keypoint review status (`keypoint_review_status`) | Training-use gate | Optional `required_state`/`intended_use` filters in `prepare_keypoint_training_from_registry.py:1019-1060`. Not an analysis gate. A body-frame supplier is sufficient for body-axis consumers (AGENTS.md; `body_frame_contract.md:235-256`). |
| Gaze convention visual review (per acquisition family) | **Real human execution gate** for composable chaser gaze | **Yes.** It requires a `palette.analysis.gaze_convention_review_receipt` built by `review_eye_gaze_prerequisite_cohort accept`, with an explicit decision and PNG digest per recording; the consumer is `materialize_composable_chaser_successor_cohort.py:297`. The older `fisheye.analysis.chaser_gaze_tracking` path documents the review as a gate artifact (`chaser_gaze_tracking_workflow.md:57-61`). **I did not verify that it enforces it. [I: likely not]** |
| Registered dish-geometry gate | Upstream authority | **Yes** when `--registered-gate-requirement required` is set (fails closed). |

Do **not** invent: a keypoint-review gate before body-frame/mask consumers, or a raw `subject_mask_runs` review gate (checklist lines 73, 81-90).

---

## 5. Automated vs manual today; what is missing

**Automated inside one DAG [V]:** cache build → keypoints ∥ masks → finalize → bundle publish → validate → registry → cleanup, all as LSF `done()` dependencies.

**Manual today:**
- choosing recordings and writing the target manifest;
- choosing models, set/run and the contract file;
- deploying a commit-pinned worktree (`deploy_palette_cluster_worktree.sh`);
- dry-run review and `--apply`;
- watching `bjobs` and status JSONs;
- killing PENDING dependents after a failure;
- recovery planning;
- keypoint bundle activation (plan → review → apply);
- subject-mask activation (no standalone tool);
- training-review approvals;
- gaze review receipts.

**Planned, not implemented [D]:** `docs/design/2026-10-07-workflow-runner/README.md:365-371`.
- Step 2 is the Snakemake plan executor reading any `lsf_plan.json`. Its pilot is `whole_recording_keypoints`.
- Step 3 moves `whole_recording_analysis` and `clipped_collection_*`.
- Step 5 is `recording_analysis.smk`: intake sentinel → detect → refine → crop/cache → keypoints → masks → kinematics. "This is the first time intake triggers analysis automatically."
- Only `workflows/intake.smk` and `src/fisheye/flow/{intake,lsf}.py` exist. Slice 1 is intake-only by decision.

**Gaps that block arrival-triggered execution:**
1. **Manifest generation.**
   - Today: no tool turns "registry recording X has a complete crop-v2 run + flat cache" into a `whole_recording_keypoint_targets.v1` or `clipped_inference_targets.v1` entry.
   - Needed: a planner that reads registry/Zarr completion.
2. **Model selection policy.**
   - Pose needs an exact set/run + contract per camera/rig. There is no "current production pose model" selector for analysis.
   - Masks are ranked at runtime in whole-recording (non-deterministic across registry changes). Pin them in the plan.
3. **Pose model scientific acceptance** is still pending. Automating inference before that would mass-produce rejected-model candidates.
4. **Subject-mask activation tool** (standalone, plan/apply style like keypoints) and a policy for when activation is automatic.
5. **Supervision.** Nothing currently retries, resumes, kills orphaned dependents or detects jobs that died without a status file; the runner's plan executor is meant to provide this.
6. **Registry writer.** The DAG `registry_finalize` jobs write the registry from an LSF `short` node with no host pin (`whole_recording_analysis.py:918-950`). The runner design requires registry writes only on ws1 through `shadow_publish`. That needs reconciling before automation. **[I: tension, not confirmed as a bug]**
7. **Upstream.** v2 unified recordings currently get no detection or crops (memory, 2026-11-15). The chain cannot start until the other slices close that gap.
8. `submit_lsf_workflow` has a crash window between `bsub` acceptance and persisting the job id **[D]** runner design §1.1.

---

## 6. Legacy / superseded / exclude from skills

**Legacy or fenced. Do not use for new production:**
- `scripts/submit_refine_keypoints_batches_bsub.sh`, `fisheye.utils.refine_keypoints_batch` and `fisheye.refinement.refine_keypoints` fail closed (fenced); the escape hatch produces a non-selector diagnostic only.
- The `--refine-keypoints` option of `run_recording_analysis_pipeline` and `import_recordings_analysis` is fenced (`pipeline_workflow.md:144-147`).
- `scripts/submit_keypoints_batches_bsub.sh` → `run_keypoints_with_registry_model` per recording:
  - registry *ranking* (top-k), filesystem discovery;
  - last changed 2026-07-15;
  - superseded by the whole-recording v2 planner. **[I]**
- `palette keypoints` / `fisheye.utils.run_keypoints_batch` (operator guide §7). These are the older direct writer. The operator guide still cites `/nvme1/palette_registry.sqlite`, which is **stale**; the canonical registry is `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite`.
- `scripts/submit_subject_mask_batches_bsub.sh` and `submit_subject_mask_finalization_batches_bsub.sh` (`run_subject_mask_batch_pipeline`):
  - the July per-recording path;
  - writes refined runs directly rather than through the bundle path. **[I]**
  - Still functional and still used as a library by `cluster/subject_masks/recording.py`. Keep it as a compatibility/repair skill only.
- `scripts/submit_clipped_collection_keypoints_bsub.sh` and `submit_clipped_collection_subject_masks_bsub.sh` are stage-only and pre-date `run_clipped_inference_dag.sh --workflow-scope downstream|keypoints`. The keypoint one's refine step fails closed.
- `scripts/submit_refined_subject_mask_promotion_bsub.sh` is a July copy-promotion that sets family `latest` pointers, unlike the modern root-bundle authority. Use it only for moving a completed refined run between archives.
- Eye-mask stages (`eye_masks_runs`, `refined_eye_masks_runs`) are legacy compatibility (AGENTS.md).
- SAM3 (`submit_sam_subject_masks_bsub.sh`, `run_sam_subject_masks[_batch]`) is an optional external checkout for smokes/canaries ("For cluster SAM3 smokes", `pipeline_workflow.md:463`). It is not a production stage.

**Benchmarks, canaries and one-offs. Exclude from skills:**
- keypoints: `submit_keypoint_v2_crop_canary_bsub.sh`
- subject-mask cache/staging/collection: `submit_subject_mask_cache_pipeline_bsub.sh` (its header says "benchmark stores"), `submit_subject_mask_collection_worker_init_bsub.sh` (read-only smoke), `submit_subject_mask_input_staging_workers_bsub.sh` (2x2 benchmark), `submit_subject_mask_full_collection_canary_bsub.sh`
- subject-mask finalizer: `submit_subject_mask_complete_finalizer_matrix_bsub.sh`, `submit_subject_mask_finalizer_{ab_fixture,benchmark,kernel_ab,layout_ab}_bsub.sh`
- subject-mask storage: `submit_subject_mask_probability_sharding_benchmark_bsub.sh`, `submit_subject_mask_sampled_contour_canary_bsub.sh`
- subject shape and eye angle: `submit_subject_shape_{compute,sharding}_benchmark_bsub.sh`, `submit_eye_angle_materialization_layout_benchmark_bsub.sh`
- Python modules: `cluster/subject_masks/full_duration_canary.py`, `cluster/refined_subject_mask_encoded_chunk_canary.py`, `utils/{prepare,validate}_encoded_subject_mask_import_canary.py`, `utils/finalize_recording_keypoint_v2_benchmark_adapter.py`
- ad-hoc scripts: `scripts/tmp_*.py`, `validate_pose_detect_parity_smoke.sh`, `check_mask_*.py`, `check_keypoint_confidences.py`
- `submit_eye_gaze_prerequisites_bsub.sh` is a one-off cohort campaign with hard-coded GoodBatBadBat run names. Make it a skill only if that cohort pattern recurs.

---

## 7. Proposed skills (drafts)

### 7.1 `palette-keypoints-masks-whole-recording`
- **When:** run pose + subject masks for whole-video recordings that already have a crop-v2 run and a flat ROI cache (or that should build the cache).
- **Prereqs:**
  - recordings registered;
  - crop-v2 run present;
  - cache manifest or `--roi-cache-policy build`;
  - exact pose set/run + model-input contract;
  - a commit-pinned deployment from `scripts/deploy_palette_cluster_worktree.sh` (record `PALETTE_GROUPS_REPO` + the full SHA);
  - a hand-written `palette.whole_recording_keypoint_targets.v1` manifest.
- **Commands:**
  ```bash
  "$PALETTE_GROUPS_REPO/scripts/submit_whole_recording_analysis_bsub.sh" \
    --manifest M.json --run-label L --run-root /groups/.../logs/whole_recording_analysis/L \
    --palette-repo "$PALETTE_GROUPS_REPO" --palette-commit "$SHA" \
    --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
    --model-set-id S --model-run-id RUN --model-input-contract C.json \
    [--roi-cache-policy build] [--max-active-targets 2] --dry-run
  # review plan.json / bsub lines, then the same with --apply (on a host with bsub)
  ```
- **Verify:**
  - all `R/status/*.json` show `succeeded`;
  - run `whole_recording_analysis_validate R/plan.json`;
  - read the registry finalizer JSON;
  - check that the bundle is inactive and the keypoint runs are selector-ineligible.
- **Failures:**
  - collision → new label;
  - stale or missing contract → refuse;
  - PENDING dependents after a failed node → `bkill`, then replan with a new label;
  - low pose yield is a model/contract issue, not a retry case;
  - the mask model is ranked at runtime, so record which model was chosen (from the run provenance).

### 7.2 `palette-clipped-inference-dag`
- **When:** a clipped recording cohort (Sleepyfish-style clips). Use scope `full`, `downstream` (from a finalized refined detection) or `keypoints`.
- **Prereqs:**
  - a `palette.clipped_inference_targets.v1` manifest;
  - pinned detection/pose/mask set+run IDs;
  - an optional registered gate.
- **Commands:**
  - `scripts/run_clipped_inference_dag.sh --workflow-scope downstream --manifest M --run-label L --run-root R --pose-set-id ... --pose-run-id ... --subject-mask-set-id ... --subject-mask-run-id ... --dry-run`
  - then `--apply` (submits via `login1-citrus-poller`).
- **Verify:** `clipped_inference_validate --plan R/plan.json --target-id T` (`status=ok`); `R/registry/reconcile.json`.
- **Failures:** see the recovery skill.

### 7.3 `palette-clipped-inference-recovery`
- **When:** a clipped campaign failed after caches and raw masks, or at the detection-quality geometry boundary.
- **Commands:**
  - `scripts/py -m fisheye.cluster.clipped_inference_keypoint_recovery --source-plan R/plan.json --run-root R2 --recovery-label X --dry-run|--apply`
  - `clipped_inference_detect_quality_recovery` (`--reuse-complete-quality`)
- **Verify:** the preflight JSON from `fisheye.utils.prepare_clipped_keypoint_recovery`.
- **Failures:** the planners refuse if any downstream output already exists. Never overwrite complete runs.

### 7.4 `palette-activate-keypoint-bundle`
- **When:** after a scientifically accepted pose model produced four complete v2 candidates and you want them to become the selected keypoint authority.
- **Prereqs:**
  - the DAG validated;
  - Jeremy's explicit decision on pose-model acceptance (currently pending);
  - the run IDs from `plan.json`.
- **Commands:**
  - plan: `scripts/py -m fisheye.utils.activate_keypoint_v2_bundle Z --crop-run C --raw-run K --quality-run Q --refined-run RK --body-frame-run BF --result-json PLAN.json`
  - human review of PLAN.json
  - same args + `--apply --reviewed-plan PLAN.json`
- **Verify:** root `keypoint_bundle_authority` is present in both direct and consolidated metadata; no lease attr remains.
- **Failures:** a live-state drift since the plan → regenerate the plan.

### 7.5 `palette-subject-mask-bundle-status` (and activation, once a tool exists)
- **When:** checking whether a recording's subject masks are active, or activating them.
- **Today:**
  - Inspect the root attrs `subject_mask_authority` / `..._generation` / the lease, using the zarr.json fallback in the sandbox.
  - Activation is only possible at publication time, through `publish_recording_bundle --activate`.
  - **Flag to the user that no standalone activator exists**; do not improvise one.
- **Downstream note:** subject shape uses the active authority, or an exact `bundle_id` with `allow_inactive`.

### 7.6 `palette-mask-training-review` (gate awareness, not compute)
- **When:** preparing pose or mask training data from analysis outputs.
- **Rule:**
  - mask training export requires component `review_state=approved` unless `--allow-unapproved-refined` is given;
  - keypoint training may filter by review state/intended use;
  - these are training-use gates, never analysis gates.
- Edits go through unified refined subject-mask tooling on dense `masks_roi`.

### 7.7 `palette-gaze-convention-review` (cohort)
- **When:** a new acquisition family or cohort needs gaze products.
- **Commands:**
  - `scripts/submit_eye_gaze_prerequisites_bsub.sh --phase prove ...` → `--phase materialize --proof-root ...`
  - `scripts/py -m fisheye.utils.review_eye_gaze_prerequisite_cohort plan|template|accept|validate`
- **Human gate:** a person must inspect each PNG and record the decision. The tool never supplies one.
- **Caveat:** the run names are hard-coded to the 2026-08-31 GoodBatBadBat campaign. Generalizing this needs code change.

### 7.8 `palette-subject-mask-compat-batch` (repair/legacy only)
- **When:** re-finalizing old `subject_mask_runs` into refined runs for historical archives.
- **Commands:** `scripts/submit_subject_mask_finalization_batches_bsub.sh --path-contains ... --dry-run`, then submit.
- Mark this skill clearly as **not** the production path for new recordings.

---

## 8. Mermaid nodes and edges

Nodes:
- `INTAKE[Intake registered]`
- `DET[Detection + refined detection (slice 02)]`
- `CROP[Crop-v2 geometry run]`
- `CACHE[Flat ROI cache]`
- `MAN[Target manifest written]`
- `POSEMODEL[Pose model set/run + input contract]`
- `MASKMODEL[Subject-mask model in registry]`
- `KPPRED[Keypoint prediction gpu]`
- `KPFIN[Keypoint v2 finalize: raw/quality/refined/body_frame]`
- `MASKINF[Subject-mask inference gpu]`
- `MASKFIN[Mask finalize (eye L/R via keypoints)]`
- `MASKPUB[Inactive subject-mask bundle]`
- `VAL[Analysis validation]`
- `REG[Registry finalize]`
- `KPACT[keypoint_bundle_authority]`
- `SMACT[subject_mask_authority]`
- `SHAPE[Subject shape]`
- `EYE[Eye angles]`
- `GAZEREV[Gaze convention review receipt]`
- `GAZE[Chaser gaze successor]`
- `TRAINREV[Component/keypoint review approved]`
- `TRAIN[Training export]`
- `POSEACC[Pose model scientific acceptance]`

Edges:

| Edge | Type |
|---|---|
| INTAKE → DET | planned (runner step 5); manual today |
| DET → CROP | manual (other slice) |
| CROP → CACHE | automated inside a DAG with `--roi-cache-policy build` / clipped; otherwise manual |
| CROP, CACHE → MAN | manual (no generator) |
| MAN, POSEMODEL, MASKMODEL → KPPRED / MASKINF | manual launch (`--apply`) |
| KPPRED → KPFIN | automated (LSF `done`) |
| CACHE → MASKINF | automated |
| KPFIN, MASKINF → MASKFIN | automated |
| MASKFIN → MASKPUB | automated |
| MASKPUB → VAL → REG | automated |
| POSEACC → KPACT | human-gated (decision pending) |
| KPFIN → KPACT | human-gated (reviewed plan file; code-enforced) |
| MASKPUB → SMACT | manual; no standalone tool (gap) |
| SMACT → SHAPE | automated precondition / manual launch (`allow_inactive` bypass with exact bundle id) |
| KPFIN (body_frame) → SHAPE / EYE | manual launch; no review gate |
| SHAPE → EYE | manual |
| EYE → GAZEREV | human-gated (code-enforced receipt) |
| GAZEREV → GAZE | automated check inside the cohort planner |
| MASKPUB / KPFIN → TRAINREV | human (labeling UI) |
| TRAINREV → TRAIN | human-gated, code-enforced for masks; optional filter for keypoints |
| REG → (supervisor) | planned: Snakemake plan executor (runner step 2/3) |

---

## 9. Doc-vs-code contradictions

1. `docs/clipped_inference_dag.md:191-197, 362`: "keypoint finalize → keypoint refine". The code uses `canonical_passthrough_v1` with no refine job (`clipped_inference.py:1302-1304, 2467`).
2. `docs/operator_guide/pipeline_workflow.md:382-420`: recommends `palette keypoints`, `refine_keypoints` and `refine_keypoints_batch` with an `/nvme1` registry.
   - The refiners fail closed.
   - The `/nvme1` registry is stale.
   - The modern planners are not mentioned.
   - It also says "Steps 9+ currently run as separate commands", but masks are inside both DAGs.
3. `cluster/keypoints/registry_finalize.py`: the module name says registry finalize, but its docstring says it "deliberately does not update the registry". The combined whole-recording finalizer *does* write the registry with `--apply`. Name confusion for skill authors.
4. `submit_clipped_collection_keypoints_bsub.sh` advertises "finalized keypoints → refined keypoints", but its refine command lacks the legacy flag and will refuse (`clipped_collection.py:488-504`). **[V by reading; not executed]**
5. `submit_subject_mask_batches_bsub.sh` (and probably `submit_clipped_collection_subject_masks_bsub.sh`) default to the shared `/groups` checkout. AGENTS.md requires commit-pinned deployments for concurrent work. **[I]**
