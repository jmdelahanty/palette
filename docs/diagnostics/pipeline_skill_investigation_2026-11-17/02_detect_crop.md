# Slice 02: detection, detection quality/refinement, crops and ROI caches

Read-only investigation of the `origin/main` snapshot at 8d5d7809
(`.../scratchpad/palette-main`). Line numbers below refer to that snapshot.
History comes from `git log origin/main`. Live state came from read-only
`ls` under `/groups` and one read-only (`mode=ro`) SQLite query against the
canonical registry, run through `scripts/py`. I submitted nothing, wrote
nothing outside this report and edited nothing.

Evidence labels used below:
- **[V]** verified in code, git history or a read-only live check;
- **[I]** inferred, not executed;
- **[DOC≠CODE]** a doc says something different from the code.

---

## 0. Headline findings (read these first)

1. **The detection route the docs recommend is broken. [V]**
   - The 2026-11-13 retirement (`b0004f70`, PR #440) pointed operators at `scripts/submit_detect_artifact_quality_refine_bsub.sh`. That script was not updated for the 2026-08-14 canonical publication boundary (`05f133a4`). It was last touched 2026-07-25 (`0600a838`).
   - **First failure, the GPU job.** The script defaults to `ARTIFACT_LATEST_POLICY="set_latest_explicit"` (`scripts/submit_detect_artifact_quality_refine_bsub.sh:28`) and forwards it at `:363`. The CLI of `fisheye.utils.run_detection_artifact` allows only `do_not_set_latest` (`src/fisheye/utils/run_detection_artifact.py:58`, `:761-765`). The function also refuses any other policy (`:474-480`). So every GPU job fails at argument parsing.
   - **Second failure, the CPU postprocess.** Even with `--artifact-latest-policy do_not_set_latest`, the importer can only promote into `detection_artifact_runs/<run>`. It refuses latest/authoritative promotion (`src/fisheye/utils/import_run_group_artifact.py:194-198`, `:752-756`; `RUN_FAMILY` at `run_detection_artifact.py:38`). The postprocess job then validates, quality-checks and refines `detect_runs/$DETECT_RUN_NAME` (`submit_...quality_refine_bsub.sh:423-455`), which does not exist.
   - The boundary contract forbids quality/refine/crop from consuming artifacts directly (`docs/detection_artifact_and_canonical_publication_boundary.md`, "Decision").
   - No unit test exercises this script.
2. **The single-recording "canonical" detect path is also broken. [V]**
   - `fisheye.utils.run_detect_with_registry_model` calls `run_detection_local_publish` without `legacy_compatibility_publish=True` (`run_detect_with_registry_model.py:472-496`). That function refuses (`run_detection_local_publish.py:570-578`).
   - The refusal therefore reaches `run_recording_analysis_pipeline`, `import_recordings_analysis --apply` and `palette detect` (`src/fisheye/cli/palette.py:1635-1636`). This is the same defect that #440 fixed for the batch launcher.
   - `docs/recording_analysis_pipeline_contract.md` (last_verified 2026-09-06) still names these as canonical **[DOC≠CODE]**.
3. **The working production planners are the structured LSF planners in `fisheye.cluster.*`. [V]** Each runs on the workstation and submits `bsub` over SSH through `login1-citrus-poller`.
   - `fisheye.cluster.whole_video_detection` for whole videos: detect → quality → refine → crop snapshot → registry reconcile.
   - `fisheye.cluster.clipped_inference` for rolling-clip collections: `--workflow-scope detection` or `full`.
   - `fisheye.cluster.native_detection_campaign` for detection only.
   - The whole-video recipe ran in production on GoodBatBadBat in 2026-08 (run root `/groups/johnson/johnsonlab/jeremy/staging/goodbatbadbat_canonical_geometry_production_400fce8f/`, with `crop_snapshot/`, `finalization/`, `status/` and `registry_refresh.json`).
4. **No supported planner accepts a newly ingested (transfer-v2 / Citrus unified) recording as it lands today. [V code + V live, not executed]**
   - The registry has 52 Oct–Nov 2026 analysis datasets. All of them have `crop` and `full` acquisition streams with `availability_status='ok'` but **`role` = NULL**, and **zero `recording_step_status` rows**.
   - `whole_video_detection` requires exactly one stream with `role='ingest_authoritative_full_frame'` (`whole_video_detection.py:65`, `:238-249`), so it would refuse ("found 0"). That role is written only by the legacy organizer (`src/fisheye/utils/organize_recordings.py:604`).
   - `clipped_inference` and `native_detection_campaign` both use `clipped_inference.load_target_manifest`, which requires `<recording_dir>/recording_clip_index.json` at the recording root (`clipped_inference.py:371-374`). `plan_clipped_detect_refine_workflow.py:136` has the same requirement. Unified recordings keep it at `derived/recording_frame_index/recording_clip_index.json`, and `recording_manifest.json` declares `acquisition_recording_layout: single_video`.
   - The fix is either a stream-role projection or a target adapter. It is not "run a script".
5. **Intake stops at register; nothing triggers detection. [V]** `workflows/intake.smk` has only `import_delivery` → `register_delivery`. `scripts/palette_flow.sh` accepts only workflow `intake`. The runner design puts "intake sentinel → detect → … per recording" at migration step 5 (`docs/design/2026-10-07-workflow-runner/README.md` §8, table row 5). Steps 2–5 are not implemented.

---

## 1. Ordered stages and dependency edges

The canonical order is set in code by `src/fisheye/registry/stage_catalog.py:72-151` and by the planners:

```
[intake: import + register]                                   (slice 01)
   |
   +--> arena-geometry pre-review campaign (optional, parallel)
   |        acquisition candidate + blind probe -> HUMAN REVIEW
   |        -> reviewed candidate -> comparison -> selection
   |        -> registered detection gate (needs raw detect too)
   |
   v
raw detection (detector work units)
   -> detection_artifact_runs/<artifact>       non-selector, immutable
   -> native canonical assembly + publish + selector activation
   -> detect_runs/<canonical_v3 run>           latest/latest_complete set
   |
   v
detect quality (recording level)
   -> detect_quality_runs/<run>
   |
   v
refine (working run, selector-ineligible) -> validate -> finalize
   -> refined_detect_runs/<refined run>        immutable v1 snapshot, selector-ineligible
   |   [clipped full scope also: finalized compatibility collection,
   |    strict clip evidence, generated binding, crop-v2 candidate]
   v
crop geometry
   -> crop_runs/<crop run>                     geometry-only crop-v2 snapshot, selector-ineligible
   |   (or materialized crop via crop_batch, compatibility profile)
   v
flat ROI cache (physical pixel materialization on /nrs)
   -> /nrs/johnson/palette_staging/flat_roi_cache/...   manifest-last
   v
keypoints / subject masks                                      (slice 03)
   v
serial registry reconcile (registry_rescan --reconcile-step-status --safe-shadow-publish)
```

### Dependency table

| Stage | Needs upstream | Produces | Code / evidence |
|---|---|---|---|
| Raw detection, artifact | Registered analysis Zarr (v3 root); a live full-frame video (whole) or clip index plus `recording_frame_index.parquet` (clipped); a registered detect model, content-pinned by SHA-256 | `detection_artifact_runs/<run>` plus a work-unit report | `native_detection.py:226-305` (GPU array, `run_clipped_detection_work_unit`) **[V]** |
| Canonical publish | Every artifact report in the recording | `detect_runs/<canonical_run>`, with `latest`/`latest_complete` activated, plus `<run_root>/native_detection/<target>.publication.json` | `native_detection.py:322-395`; `assemble_clipped_native_detection.py:158-185` (`activate=True`) **[V]** |
| Registered detection gate (optional) | Arena-geometry selection (after human review) plus canonical detect | `analysis/detection_gate_runs/<run>` | `stage_catalog.py:115-128`; `cluster/arena_geometry.py` **[V]** |
| Detect quality | Canonical detect run, bound by the publication receipt or digest | `detect_quality_runs/<run>` | `recording_detection_postprocess.py:~270-320` (`fisheye.refinement.detect_quality_collection`) **[V]** |
| Refine + finalize | Quality run (and gate run if required) | Working refined run (ineligible), then `refined_detect_runs/<refined_run>` v1 snapshot plus `<run_root>/finalization/<t>.refined_detection.json` | `recording_detection_postprocess.py:321-420`; `finalize_recording_refined_detection_v1.py` (selector-ineligible, `:237-275`, `:518`) **[V]** |
| Crop geometry snapshot | Exact finalized refined run | `crop_runs/<crop_run>` plus `<run_root>/crop_snapshot/<t>.publication.json`, selector-ineligible | `cluster/crop_snapshot.py:104-160`, output `selector_eligible: False` at `:80-91` **[V]** |
| Flat ROI cache | Crop run (exact) plus source video | `.bin` + `.json` (+ row-index parquet for clipped) under `/nrs/.../flat_roi_cache` | `cluster/flat_roi_cache.py`; planned inside `whole_recording_analysis` and `clipped_inference` **[V]** |
| Registry reconcile | All targets' terminal jobs | `<run_root>/registry_refresh.json` plus a registry backup; `recording_step_status` rows | `whole_video_detection.py:640-690`; `native_detection_campaign.py:~255-290` **[V]** |

### Whole-recording vs clipped

- **Whole video** (one identity-mapped work unit): `fisheye.cluster.whole_video_detection`. It does detect, and optionally postprocess and crop, in one DAG. Discovery goes through the registry.
- **Clipped** (rolling-clip collection, indexed work units): `fisheye.cluster.clipped_inference` (`scripts/run_clipped_inference_dag.sh`).
  - `--workflow-scope detection` stops at the canonical refined snapshot.
  - `full` continues through the compatibility collection, strict evidence, crop-v2, ROI caches, keypoints, masks, validation, registry and NRS cleanup (`docs/clipped_inference_dag.md:1-140`).
- Both converge on the same `detect_runs` canonical-v3 schema (`docs/detection_artifact_and_canonical_publication_boundary.md`).

**Current normal path for new recordings: none works end-to-end today. [V/I]**
- New Citrus/Orange unified recordings are `single_video` with full-frame and acquisition-crop MP4s. They would naturally fit `whole_video_detection`, but the planner refuses them on stream role (headline 4).
- The most recent production precedents are:
  - GoodBatBadBat 2026-08: whole video, canonical successors plus geometry-gated postprocess and crop snapshot.
  - Sleepyfish 2026-08-06: clipped/hybrid. Native detect → refined → hybrid geometry-only crop (`fisheye.utils.build_hybrid_acquisition_offline_crop_run`), per user memory.

---

## 2. Per-stage entry points

### Where things run

- **Planners** (`fisheye.cluster.*`) run on the **workstation (ws1)**. They resolve the registry and models, write immutable `plan.json` and `lsf_plan.json`, and on `--apply` send only `bsub` lines over SSH to `login1-citrus-poller` (`--submit-host`, or env `PALETTE_LSF_SUBMIT_HOST`). No inference runs on ws1 (`docs/clipped_inference_dag.md`, "Execution contract").
- **Shell submitters** (`scripts/submit_*_bsub.sh`) call `bsub` directly, so they must run **on an LSF login node**.
- **`--repo`** must be a clean, commit-pinned deployment created with `scripts/deploy_palette_cluster_worktree.sh`, per AGENTS.md.
  - `native_detection_campaign._repo_commit` enforces a clean tree.
  - `whole_video_detection._repo_commit` only checks `rev-parse` (`whole_video_detection.py:68-78`). **[V]**

### 2.1 Whole-video detection → quality → refine → crop (structured planner) **[V]**

```bash
# on ws1, from a clean deployment
scripts/py -m fisheye.cluster.whole_video_detection \
  --run-label <label> \
  --run-root /groups/johnson/johnsonlab/jeremy/staging/<label> \
  --repo <deployed palette checkout at exact commit> \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --recording-id <rid> [--recording-id ...] | --path-contains <str> \
  --detection-set-id <set> --detection-run-id <run> \
  --include-postprocess --include-crop \
  [--registered-gate-requirement off|if_available|required] [--registered-gate-run <run>] \
  [--selection-policy-id manual_review_only_v1|corroborated_acquisition_v1] \
  --max-concurrent 8 \
  --dry-run --json          # then the same command with --apply
```

- CLI: `whole_video_detection.py:804-838`.
- **Inputs:**
  - The registry query `query_datasets(zarr_use=analysis, status=active)` plus `query_acquisition_video_streams_current(output_kind=full, availability_status=ok)`, filtered to role `ingest_authoritative_full_frame` (`:175-311`).
  - At least one of `--recording-id` or `--path-contains` is required (`:189-193`).
  - Model resolution requires one successful, content-pinned set/run (`:313`).
- **Deterministic names** (`:438-470`):
  - `detect_<label>_canonical_v3`
  - `detect_quality_<label>`
  - `refined_detect_<label>`
  - `crop_<label>`
- **Flag coupling:** a gate requirement other than `off` forces postprocess and crop, and `--include-crop` forces postprocess (`:420-424`).
- **Resources** (`native_detection.py:210-225`):
  - Detect array: `gpu_l4`, 8 cores, 120 GB, 1 GPU, 2:00, decoder `pynvvc_luma_rgb`, batch 16.
  - Publish job: `short`, 4 cores, 32 GB, 1:00.
  - Quality and refine: `short`, 4 cores, 32 GB, 1:00 each.
  - Crop snapshot: `short`, 4 cores, 32 GB (`crop_snapshot.py:139-145`).
  - Registry reconcile: `short`, 1 core, 8 GB.
  - ROI defaults to 348×348 (`DEFAULT_ZEBRAFISH_CROP_SIZE_PX`; seen as `--roi-width 348` in the live status envelope).
- **Writes:** see the table in §1.
- **Completion markers:**
  - Per-job runtime envelopes `<run_root>/status/<stage>_<target>.<LSB_JOBID>.json`. A zero exit with missing `expected_outputs` is recorded as a failure (`cluster/lsf/runtime.py:135-160`, `:277-283`).
  - Zarr run attrs `palette_run_completion_status` / `stage_selector_eligible`.
  - `detect_runs.latest` and `latest_complete` point at the new run.
  - Registry `recording_step_status` rows after `registry_refresh.json`.

### 2.2 Clipped recordings **[V]**

```bash
scripts/run_clipped_inference_dag.sh \
  --workflow-scope detection|full|keypoints|downstream \
  --manifest targets.json \
  --run-label <label> --run-root <immutable run root> \
  --repo <deployment> --registry <canonical registry> \
  --detection-set-id <set> --detection-run-id <run> \
  [--pose-set-id/--pose-run-id --subject-mask-set-id/--subject-mask-run-id   # full scope] \
  [--registered-gate-requirement ...] [--resume-existing-detections] \
  --dry-run --json          # then --apply
```

- **Manifest:** schema `palette.clipped_inference_targets.v1`, with `targets[]` of `{recording_id, recording_dir, analysis_zarr, target_id?, expected_subject_count?, finalized_refined_detect_run?}`. Each `recording_dir` must contain a root `recording_clip_index.json` (`clipped_inference.py:342-394`). The manifest is written by hand; nothing in the snapshot generates one from the registry. **[V for loader; I for "nothing generates it" — no generator found]**
- **Concurrency defaults:** 8 detect, 2 cache, 4 mask-package, 4 detect-refine bundle, 3 active targets (`:4617-4630`).
- **Writes:**
  - Detection scope: `detect_runs/<run>` and `refined_detect_runs/<run>`, then stops.
  - Full scope adds the finalized compatibility collection, strict evidence, crop-v2 candidate, NRS caches (`--cache-root`), keypoints, masks, validation, registry reconcile and NRS cleanup.
- **Recovery planners:**
  - `fisheye.cluster.clipped_inference_detect_quality_recovery`
  - `fisheye.cluster.clipped_inference_keypoint_recovery`
  - `fisheye.cluster.clipped_inference_import_recovery` (applies to the `streaming_rollback_v1` profile only)
  - `--resume-existing-detections` (all from `docs/clipped_inference_dag.md`)

### 2.3 Detection-only campaign (native) **[V]**

```bash
scripts/py -m fisheye.cluster.native_detection_campaign \
  --manifest targets.json --run-label <l> --run-root <r> --repo <clean deployment> \
  --detection-set-id <set> --detection-run-id <run> [--detect-array-concurrency 8] \
  --dry-run|--apply --json
```

- Uses the same clipped manifest loader, so it carries the same root `recording_clip_index.json` requirement.
- Adds a serial `registry_rescan` job (`native_detection_campaign.py:~255-295`).
- The final summary prints `"selector_activation": "deferred", "registry_update": False` (`:428-431`), but the plan says `atomic_after_canonical_v3_validation` and includes a registry job (`:76-77`). **[DOC≠CODE, cosmetic, inside code]**

### 2.4 Arena geometry (pre-review) **[V]**

```bash
scripts/py -m fisheye.cluster.arena_geometry_campaign --manifest targets.json \
  --run-label <l> --run-root <r> --repo <deployment> [--probe-queue gpu_l4|gpu_t4] --dry-run|--apply --json
```

- Two arrays: acquisition candidate (8) and GPU probe (4). Plus a serial registry refresh.
- Writes a selector-ineligible `analysis/arena_geometry_fit_runs/<run>` and a review package.
- **Stops at human review** (`docs/arena_geometry_dag_workflow.md`).
- Reviewed candidate, selection and gate are separate fragments in `fisheye.cluster.arena_geometry` and `arena_geometry_review`, plus `fisheye.cluster.geometry_review_approval`.

### 2.5 Refined-detection authority and cohort crop (alternative to in-DAG crop) **[V]**

- `scripts/py -m fisheye.utils.activate_refined_detection_authority_batch --plan-json P [--apply --approved-by --approved-at-utc --review-method --receipt-root ...]` (`:371-383`).
- `scripts/py -m fisheye.utils.publish_crop_geometry_candidate_batch --plan-json P --activation-plan A [--apply --scratch-root --receipt-root]`. It refuses unless the active refined authority matches (`:199-210`, `:282-296`).

### 2.6 Materialized crop and flat cache (compatibility profile; shell, run on an LSF login node) **[V]**

- **`scripts/submit_crop_batches_bsub.sh --source registry ... [--dry-run]`**
  - Wraps `fisheye.utils.crop_batch --apply`.
  - Registry prerequisite: `detect='ok'` and not `crop='ok'` (`crop_batch.py:533-534`).
  - Materialized profile only. Geometry-only returns `invalid` (`:297-311`).
  - The source must be an exact `detect_runs/<run>`.
- **`scripts/submit_crop_flat_roi_cache_bsub.sh --zarr Z`** and the `_batches_bsub.sh` fan-out: crop, then flat cache, then a serial registry finalizer (`finalize_crop_flat_roi_cache_batch_registry`).
- **`scripts/submit_flat_roi_cache_bsub.sh --zarr Z [--crop-run R]`**: cache only. With no `--crop-run` it falls back to `latest_any`/`latest`.
- **Clipped-collection caches:** `submit_clipped_collection_flat_roi_cache{,_bundle,_bundles}_bsub.sh --zarr Z --collection-id C`. These need a *finalized clipped collection*, which only the clipped `full` scope or the legacy clipped chain produces.

### 2.7 Single stage tools (used inside the DAGs; can be run by hand) **[V]**

- `fisheye.utils.run_detection_artifact`: artifact only, never canonical.
- `fisheye.utils.assemble_clipped_native_detection`: canonical publish.
- `fisheye.refinement.detect_quality_collection`
- `fisheye.refinement.refine_detect`
- `fisheye.utils.validate_refined_detect_run`
- `fisheye.utils.finalize_recording_refined_detection_v1`
- `fisheye.utils.publish_crop_geometry_candidate`
- `fisheye.utils.publish_canonical_detection_successor`: converts historical flat runs to canonical-v3; `--activate` to select.
- `scripts/submit_collection_detect_quality_bsub.sh`: recording-level quality for a clipped collection source.
- `scripts/submit_clipped_refined_detect_snapshot_bsub.sh`: refined snapshot from a finalized clipped collection.

---

## 3. Verifying success, and failure/retry

**Verify (whole-video or clipped planner run):**
1. `<run_root>/lsf_submission.json` exists. This proves submission happened.
2. Every `<run_root>/status/*.json` has `status: succeeded` and every `expected_outputs[].exists` is true (envelope schema at `cluster/lsf/runtime.py:135-160`). For array and bundle jobs there is one envelope per element or child.
3. Receipts exist:
   - `<run_root>/native_detection/<t>.publication.json`
   - `<run_root>/finalization/<t>.refined_detection.json`
   - `<run_root>/crop_snapshot/<t>.publication.json`
   - `<run_root>/registry_refresh.json`, plus a backup under `registry_backups/`.
4. In the Zarr: `detect_runs/zarr.json` attributes `latest == latest_complete == <detect_run>`. The run has `palette_run_completion_status: complete` and `stage_selector_eligible: true`. The refined and crop runs exist and are complete (selector-ineligible by design). Read `zarr.json` with plain JSON; see AGENTS.md "Sandbox Zarr Fallback".
5. Registry acceptance (read-only):
   - `scripts/py -m fisheye.utils.registry_integrity --registry PATH`, as AGENTS.md requires (the AGENTS rule names `fisheye.utils.registry_integrity`).
   - Then `recording_step_status` for `detect`, `detect_quality`, `refined_detect` and `crop`.
6. Optional diagnostics:
   - `scripts/py -m fisheye.diagnostics.check_detection_runs Z`
   - `... check_detect_quality_runs Z`
   - `... check_crop_runs Z`
   - `scripts/py -m fisheye.cli.palette status <recording>`
   - `fisheye.utils.validate_refined_detect_run Z --target-group-path refined_detect_runs/<r>`

**Common failures and retries:**
- **Re-running a plan.** A run root is immutable. Re-planning into an existing root with a different plan raises `FileExistsError`, and so does an existing `lsf_submission.json` (`whole_video_detection.py:756-800`). Retry with a **new run label and run root**. Names derive from the label, so output collisions are refused (`refuse outputs`).
- **Detection finished but later jobs failed (clipped).** Use `--resume-existing-detections` with the **same label** and a new run root. It revalidates artifacts and skips GPU work.
- **Clipped quality, keypoint or import failures.** Use the dedicated recovery planners in §2.2.
- **Post-copy validation failure in the publisher.** It leaves a failed, selector-ineligible tombstone and restores the previous selectors (boundary doc, step 7). Retry under a new run name.
- **Orphaned import transaction paths** (artifact importer) need explicit recovery (`import_run_group_artifact.py:~758-768`).
- **Short-queue walltime.** Keep `short` jobs at or below 1:00, otherwise LSF rejects them (`docs/cluster_batching_guide.md`, chained section).
- **Ultralytics settings race.** Concurrent workers can race on the Ultralytics settings file, so isolate `YOLO_CONFIG_DIR` per worker (`docs/native_detection_production_integration.md`, canary section).
- **GPU tensor decoders without resize dims** fail fast (cluster guide).
- **Model path not cluster-visible.** The planner refuses (`verify_deployment_artifact_content`).
- **Shell batch submitters** (`submit_crop_batches_bsub.sh` and similar). The logs live under `<root>/logs/<stage>/bsub_submissions/<prefix>_<run_id>/` (`<jobid>_<i>.out/.err`). Retry by resubmitting with registry discovery: the skip-existing rule (`exclude_step_ok`) drops recordings already marked ok, but only once the registry has been reconciled.

---

## 4. Human gates

| Gate | Where | Enforced? |
|---|---|---|
| Arena geometry review (fit package, then reviewed candidate, then selection) | `docs/arena_geometry_dag_workflow.md`; the campaign submits only pre-review jobs | **Code.** The campaign never schedules selection or gating. Approval runs through `geometry_review_approval` / `GeometryReviewApprovalRequest`. |
| Using registered geometry in detection (`--registered-gate-requirement required`) | `whole_video_detection.py:417-424`, `clipped_inference` | **Code, if opted in.** The default is `off`, so detection and refinement run without the dish gate. Refine applies the bbox-center dish gate only when `dish_mask` exists (`recording_analysis_pipeline_contract.md:51-58`). Whether to require geometry for new recordings is a policy decision that has not been made. **[I]** |
| Dish-mask tune/verify before production detect/refine | `recording_analysis_pipeline_contract.md:34-58` (GUI `fisheye.tune.mask_tuner`) | **Convention** for the planners. They do not check it unless the gate is required. |
| Refined-detection authority (approval provenance: `--approved-by`, `--review-method`) before **cohort** crop publication | `activate_refined_detection_authority_batch`; `publish_crop_geometry_candidate_batch.py:199-210` | **Code** for the cohort crop path. Not required by the in-DAG `--include-crop` path, which binds the exact refined run. |
| Detect review acceptance (`accept_detect_review`, `set_detect_review_status`, `docs/crimson_detect_review_acceptance_contract.md`) | review/visual QA | Not a precondition of any planner path here. Per AGENTS.md it is a promotion-quality check, not an execution gate. **[V that no planner checks it; I on policy]** |
| Model choice (`--detection-set-id`/`--detection-run-id`) | every planner requires it explicitly | **Code** (required args). This is a human decision on every run, with no default-model policy. |

---

## 5. Automated vs manual; "next job for X"; the automation gap

**Automated today:**
- Intake: Snakemake under cron on ws1 runs `import` then `register`.
- Inside one planner invocation, the whole DAG is automatic: LSF `done()` dependencies, array barriers, a serial registry reconcile, and NRS cleanup in clipped full scope.

**Manual today:**
- Deciding to run detection at all.
- Writing the clipped target manifest.
- Choosing the model set/run.
- Choosing gate policy and label.
- Running `--dry-run`, inspecting it, then `--apply`.
- Arena-geometry review.
- Refined-authority activation for cohort crops.
- Launching keypoints/masks (`whole_recording_analysis` needs a manifest and a model-input contract).

**"What is the next job for recording X?"**
- **Partially.** `palette status|plan <recording>` (`src/fisheye/cli/palette.py:1070-1094`) inspects stage state against `stage_catalog` and maps each stage to an action (`:776-860`).
- **But the mapped actions are the broken commands** **[V]**:
  - `detect` maps to `palette detect … --apply`, which uses the refused local publisher.
  - `detect_quality` and `refined_detect` map to `submit_detect_artifact_quality_refine_bsub.sh`.
  - `crop` maps to `palette crop`.
- It does not submit anything.
- The registry `recording_step_status` plus `require_steps_ok`/`exclude_step_ok` filters let the shell batch submitters pick "ready" recordings, but those submitters are the compatibility or broken ones.

**Missing for arrival to trigger detect → crops:**
1. **Target admission for transfer-v2 recordings.** Either intake/registration projects the full stream with `role='ingest_authoritative_full_frame'` (or a typed equivalent), or `whole_video_detection` accepts the unified stream record. The clipped loader would also need to accept `rolling_clip_streams.recording_clip_index` (under `derived/`) instead of a root file.
2. **An eligibility rule.** Decide which arrivals are processed: `recording_intent`, `data_origin`, single vs multi-fish, test or no-fish recordings. Memory notes a do-not-stage list of fish-free test recordings and that the realtime box is one-per-camera. The runner design flags this explicitly (§8, step 5).
3. **A default model policy** for detection set/run per rig and protocol, instead of a human-typed ID.
4. **A geometry policy:** `off`, `if_available` or `required`. If `required`, automation pauses at human review, so the pipeline needs a "waiting on review" state.
5. **Wrap the planners as Snakemake rules** (runner design steps 2–5). Use a sentinel from Palette's own completion check, for example the planner's `registry_refresh.json` plus all status envelopes succeeded. Use a deterministic run label per recording and model so reruns are idempotent.
6. **Fix or retire the broken shell chain and the `palette` CLI action map** so humans and agents stop being routed to failing commands.
7. **The crop-only and acquisition-crop route.**
   - The hybrid crop builder needs an offline refined run first.
   - Realtime boxes import only as an unbound artifact (`import_acquisition_detections_to_detect_run.py` docstring).
   - `docs/crop_only_recording_storage_profile.md` is `future-design`.
8. **Keypoint/mask handoff.** `whole_recording_analysis` needs a manifest naming the crop run and a model-input contract (slice 03).

---

## 6. Superseded or legacy entry points: do NOT use

| Entry point | Status | Evidence |
|---|---|---|
| `scripts/submit_detect_batches_bsub.sh` | Retired 2026-11-13; exits 2 | `b0004f70` |
| `fisheye.utils.run_detections_batch --apply` | Retired; exits 2. `--dry-run`/`--emit-paths` planning still works but feeds only the broken chain | `b0004f70`; `run_detections_batch.py` `APPLY_RETIRED_MESSAGE` |
| `scripts/submit_detect_artifact_quality_refine_bsub.sh` | **Broken since 2026-08-14** (headline 1), though docs still recommend it | §0 |
| `scripts/submit_detect_artifact_bsub.sh` used as "single recording detection" | Produces only a non-selector artifact. Importing it lands in `detection_artifact_runs`; there is no canonical publish | `run_detection_artifact.py:38`, `:474-480` |
| `fisheye.utils.run_detect_with_registry_model`, `run_recording_analysis_pipeline` (detect step), `import_recordings_analysis --apply`, `palette detect --apply` | Refuse via the legacy local publisher | §0 headline 2 |
| `fisheye.utils.run_detection_local_publish` | Named compatibility surface; needs `--legacy-compatibility-publish` for a documented recovery only | `detection_publication_contract.md` |
| `submit_detect_quality_refine_bsub.sh` (latest-based) | Removed | `detection_publication_contract.md` |
| `fisheye.utils.plan_clipped_detect_refine_workflow` + `submit_clipped_detect_refine_plan_bsub.py` | The older conservative per-clip chain, superseded by `clipped_inference`. It is still imported as a plan builder by `native_detection_campaign` | `native_detection_campaign.py:45-47` **[I on "superseded"]** |
| `detect_quality_batch` / `refine_detect_batch` without explicit runs | Default to `latest` (`detect_quality_batch.py:93-110`, `refine_detect_batch.py:88-103`), against the consumer rule "bind exact identity" | boundary doc, "Consumer rule" |
| `submit_flat_roi_cache_bsub.sh` without `--crop-run` | Falls back to `latest_any`/`latest`. Modern crop snapshots are selector-ineligible, so `latest` may point to an older run | usage text; `crop_snapshot.py:80-91` |
| Historical flat `detect_runs/detect_goodbatbadbat_raw_detection_20260813_v1` | Do not use as authority; use the canonical-v3 successors | boundary doc |
| Eye-mask stages | Legacy compatibility only (AGENTS.md) | — |

---

## 7. Proposed skills (drafts)

### 7.1 `palette-detect-readiness` (read-only triage)
- **When to use:** "Is recording X ready for detection or crops, and what blocks it?"
- **Prerequisites:** ws1 and `scripts/py`. Registry access is read-only.
- **Commands:**
  - `scripts/py -m fisheye.cli.palette status <rid> --registry R --json` (ignore its `action` strings until fixed).
  - Read-only registry checks:
    - the dataset row;
    - `recording_acquisition_video_streams_current` (`role`, `output_kind`, `availability_status`);
    - `recording_step_status`.
  - Check `recording_manifest.json` `acquisition_recording_layout` and `rolling_clip_streams`.
  - Read `detect_runs/zarr.json` for `latest`/`latest_complete`.
- **Verification:** this is a report only. Classify the recording as whole-video-eligible (role present), clipped-eligible (root clip index), or **blocked (transfer-v2 layout)**.
- **Common failures:** `role` is NULL on unified recordings; the clip index sits under `derived/`; the registry is stale and needs reconciling; the analysis Zarr is not a v3 root.

### 7.2 `palette-detect-whole-video`
- **When to use:** run detection → quality → refine → crop snapshot for registered whole-video recordings.
- **Prerequisites:**
  - Clean commit-pinned deployment via `scripts/deploy_palette_cluster_worktree.sh`, with green CI per AGENTS.md.
  - The recording has one `ingest_authoritative_full_frame` stream.
  - Model set/run chosen.
  - Gate policy decided; if `required`, a completed geometry selection or gate run exists.
- **Commands:** the §2.1 dry-run. Inspect `plan.json`/`lsf_plan.json` (targets, model SHA, run names, job count). Then the same command with `--apply`.
- **Verification:** see §3, steps 1–5.
- **Common failures:**
  - Planner refusal: "requires exactly one … stream; found 0", "one active analysis dataset per recording", "Submission evidence already exists".
  - GPU decode or resize problems.
  - `short`-queue walltime.
  - Retry with a new label and run root.

### 7.3 `palette-detect-clipped`
- **When to use:** rolling-clip collections, either detection-only or the full analysis DAG.
- **Prerequisites:**
  - A manifest `palette.clipped_inference_targets.v1` (template in the skill).
  - A root `recording_clip_index.json` and `recording_frame_index.parquet`.
  - Model IDs: detection only, or detection plus pose plus subject-mask for `full`.
  - A deployment.
- **Commands:** the §2.2 dry-run, then `--apply`.
- **Verification:** status envelopes, the publication and finalization receipts, the registry refresh (full scope), and NRS cleanup.
- **Common failures and recovery:**
  - `--resume-existing-detections` (same label).
  - `clipped_inference_detect_quality_recovery` for v1 quality sources without geometry.
  - `clipped_inference_keypoint_recovery`.
  - Limits on concurrent GPU elements.

### 7.4 `palette-arena-geometry-review`
- **When to use:** before geometry-gated detection, or whenever dish geometry is needed.
- **Prerequisites:** a target manifest `palette.arena_geometry_review_targets.v1` and a deployment.
- **Commands:**
  - `fisheye.cluster.arena_geometry_campaign --dry-run`, then `--apply`.
  - Human review of `dish_rim_review_montage.png` and `fit_report.json` inside `analysis/arena_geometry_fit_runs/<run>`.
  - Reviewed candidate and selection through `fisheye.cluster.geometry_review_approval`.
  - Then gate materialization, or `--registered-gate-requirement required` on 7.2/7.3.
- **Verification:** the campaign `registry_refresh` shows "fit complete, review pending"; after approval, a selection run exists.
- **Common failures:** non-continuous clip clock, missing keyframes, ambiguous `zarr/*_analysis.zarr`.

### 7.5 `palette-crop-cohort-from-refined-authority`
- **When to use:** publishing crop-v2 for a cohort whose refined detections were reviewed or accepted.
- **Prerequisites:** finalized refined runs; an approver identity and review method.
- **Commands:**
  1. `activate_refined_detection_authority_batch --plan-json P`, then `--apply --approved-by … --review-method … --receipt-root …`.
  2. `--verify`.
  3. `publish_crop_geometry_candidate_batch --plan-json C --activation-plan A`, then `--apply --scratch-root … --receipt-root …`.
- **Verification:** the result JSON; `crop_runs/<run>` complete; receipts.
- **Common failures:** "Crop preflight selected a different refined authority", "Immutable crop target already exists".

### 7.6 `palette-materialized-crop-and-flat-cache` (compatibility profile)
- **When to use:** a materialized `canonical_v2` crop plus a flat cache is explicitly wanted (training, or a workflow that requires pixels in Zarr).
- **Prerequisites:** LSF login node; an exact `--source-path detect_runs/<run>`; a registry reconciled to `detect=ok`.
- **Commands:** `scripts/submit_crop_flat_roi_cache_batches_bsub.sh --source-path detect_runs/<run> --workflow-id <id> … --dry-run`, then without `--dry-run`. The serial registry finalizer runs by default.
- **Verification:** the crop run is complete; the `/nrs/.../flat_roi_cache/<workflow>/roi_cache/*.json` manifest exists (it is written last); the registry `crop` row is ok.
- **Common failures:**
  - A geometry-only config yields `invalid`.
  - The source video path is not visible from compute nodes; repair the `source_video_path` attrs on copies.
  - Concurrent registry writes if `--inline-registry` is used.

### 7.7 `palette-detect-campaign-verify`
- **When to use:** after any planner `--apply`, to check whether it finished correctly and what to rerun.
- **Commands:** a read-only scan of `<run_root>/status/*.json`, then the receipts, then the Zarr `zarr.json` selectors, then `registry_integrity`, then `recording_step_status`. Map each failed `job_key` to a recovery action.
- **Common failures:** a job dies without an envelope (it reads as pending), so cross-check `bjobs`/`bhist`; missing `expected_outputs` despite exit 0.

---

## 8. Mermaid nodes and edges

Edge legend: **A** = automated now, **M** = manual now (a human launches it), **P** = planned or missing, **H** = human review gate.

```mermaid
flowchart TD
  INT[Intake import LSF] -->|A cron/Snakemake| REG[Register on ws1]
  REG -->|P runner step 5: no trigger; role/layout blocker| ADMIT{Target admission\nwhole-video role / clip index}
  ADMIT -->|M today| WV[whole_video_detection planner ws1]
  ADMIT -->|M today| CL[clipped_inference planner ws1]
  REG -->|M| GEO[arena_geometry_campaign]
  GEO -->|A| FIT[fit run + review package]
  FIT -->|H| REVIEW[Human geometry review]
  REVIEW -->|M| SEL[geometry selection]
  SEL -->|M optional| GATE[registered detection gate]

  WV -->|A bsub via citrus poller| DART[detect artifact array gpu_l4]
  CL -->|A| DART
  DART -->|A done| DPUB[canonical publish + activate detect_runs]
  DPUB -->|A| DQ[detect quality]
  GATE -->|A if required| DQ
  DQ -->|A| RF[refine + validate + finalize refined_detect_runs]
  RF -->|A --include-crop| CROP[crop_snapshot crop_runs geometry-only]
  RF -->|A full scope| CLF[clipped collection + strict evidence + crop-v2]
  CLF -->|A| CACHE[flat ROI cache arrays /nrs]
  CROP -->|M manifest| WRA[whole_recording_analysis: cache + keypoints + masks]
  CACHE -->|A| KPM[keypoints / subject masks]
  WRA -->|A| KPM
  RF -->|H approve| AUTH[refined detection authority activation]
  AUTH -->|M| CCROP[crop candidate cohort batch]
  DPUB -->|M compat| MCROP[crop_batch materialized + flat cache shell]
  CROP -->|A| RR[serial registry reconcile]
  KPM -->|A| RR
  RR -->|P| NEXT[runner sentinel -> next family]

  BROKEN1[submit_detect_artifact_quality_refine_bsub.sh]:::bad
  BROKEN2[palette detect / run_detect_with_registry_model]:::bad
  RET[submit_detect_batches_bsub.sh retired]:::bad
  classDef bad fill:#fdd,stroke:#c00
```

---

## 9. Doc-vs-code contradictions (consolidated)

1. **The recommended detection chain is broken.** `docs/detection_publication_contract.md` ("Removed paths", last_verified 2026-11-13) and `docs/cluster_batching_guide.md` (`:1085-1092`, "Chained Detect, Quality, And Refine Submission", plus the single-recording `submit_detect_artifact_bsub.sh` advice) recommend routes that fail (§0).
2. **The single-recording canonical tools refuse.** `docs/recording_analysis_pipeline_contract.md` names `run_detect_with_registry_model`, `run_recording_analysis_pipeline` and `import_recordings_analysis --apply` as canonical; they refuse.
3. **The `palette` CLI routes to broken commands.** Its action map (`palette.py:799-814`) recommends the broken detect and chain commands.
4. **Native publication does activate selectors.** `docs/native_detection_production_integration.md` (2026-07-27) says native publications stay selector-ineligible and activation is deferred; `assemble_clipped_native_detection.py:158-185` activates.
5. **Whole-video postprocess and crop exist.** `docs/production_dag_recording_layout_design.md` (2026-07-27) says whole-video quality/refine is a later checkpoint; the code has `--include-postprocess` and `--include-crop` (since `3138c3c3`, 2026-08-13).
6. **Crop source and prerequisites differ.**
   - The guide's crop section says the source defaults to `auto` with a refined fallback; code requires an exact `detect_runs/<run>` for the materialized profile (`crop_batch.py:568-590`).
   - The registry prerequisite in code is `detect` only (`:533`), but `stage_catalog` says crop depends on `refined_detect` (`stage_catalog.py:145-151`).
7. **"Submit all four stages in quick succession" no longer works.** The guide's recipe relies on `recording_step_status` gating. The broken detection chain writes no registry rows, and the working planners write them only in their final reconcile job.
8. **Detection scope cannot feed the clipped-collection cache scripts.** `docs/clipped_inference_dag.md` says detection scope publishes no finalized collection, but those scripts require `--collection-id` of a finalized collection.
9. **`run_detections_batch` is still documented as the discovery front-end.** Its registry mode (`exclude_step_ok="detect"`) feeds only the broken chain.
