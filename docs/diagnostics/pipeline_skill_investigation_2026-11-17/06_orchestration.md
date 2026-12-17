# 06 — Orchestration, state, and operations (cross-cutting slice)

Investigator scope: the machinery that connects stages: stage vocabulary and dependency graph, completion
evidence, LSF launchers and planners, deployment, the registry and its writers, the Snakemake/flow layer,
monitoring.

Basis: code in the `origin/main` snapshot at `8d5d7809`
(`.../scratchpad/palette-main`; all paths below are relative to it unless absolute). Live operational state was
checked read-only on ws1 on 2026-11-17: `crontab -l`, `~/.palette/*.json`, `~/.palette/logs/*`, and a
`mode=ro` SQLite query of the canonical registry through `scripts/py`'s Python `sqlite3`. Nothing was submitted
or written.

Legend: **[code]** means verified by reading the code. **[live]** means verified by a read-only look at ws1 state.
**[doc]** means only a design doc or operator guide says it. **[inferred]** is my reading.

---

## 0. Headline findings (read these first)

1. **The canonical stage list and dependency graph exist in exactly one place:**
   `src/fisheye/registry/stage_catalog.py:37-383` (`STAGE_SPECS`, with `depends_on`/`invalidates`).
   It describes itself as declarative and says it "does not change runtime pipeline behavior yet"
   (`stage_catalog.py:1-6`). **No launcher, planner or runner consumes `depends_on` to decide what to run.**
   Only the read-only `palette status|plan` CLI and the analysis registry finalizer read it.
   Registry invalidation reads `invalidates`.
2. **The source of truth for "stage X is complete" is the Zarr run group's completion attrs plus the parent's
   selector attrs** (`shared/zarr_run_completion.py`). The registry `recording_step_status` table is a
   *projection*. **On the live registry it is about 7 weeks stale:** the last write was 2026-09-26, 143 of 545
   datasets have no step rows at all, and the nightly parity smoke has failed 58 of 58 targets every night
   (§2.5, §6) **[live]**.
3. **"Registry written only from ws1" is true for intake, but not for the rest of the pipeline.** `Registry()`
   opens the canonical SQLite file writable from wherever it runs (`registry/db.py:1239-1251`; the comment says
   "production LSF jobs open ... directly from compute nodes"). `emit_stage_completion` auto-resolves the
   canonical path from `configs/fisheye/registry.yaml` (`stage_complete.py:340`). The analysis registry
   finalizer is an LSF job that opens `Registry(registry_path)` directly
   (`scripts/submit_analysis_workflow_bsub.sh:560-584`, `analysis_workflows/registry_finalize.py:618`).
   The shadow-publish single-writer gateway is used only by intake, `registry_rescan`, and two utilities
   (§4.4). The planned ratchet against writable canonical connections outside `shadow_publish`
   (intake-single-writer README "Enforcement") was not found **[code search]**.
4. **The Snakemake runner (`workflows/intake.smk` + `fisheye.flow`) is built, but live only as a dry-run
   shadow.** Live intake is still the cron poller and registrar pair
   (`*/5 ... ops-80e4f2fb ... citrus_transfer_v2_poller; register_completed_imports`). The runner line is
   `*/10 ... ops-0c7c4823 ... palette_flow.sh dry-run intake` **[live]**. The workflow-runner README status line
   still says "Nothing is implemented", which contradicts its own decision log and the code (§5).
5. **There is a "next runnable stage" resolver:** `palette plan <recording>`
   (`cli/palette.py:685-699` `inspect_stages`, `:912` `build_plan_payload`, `:775` `_action_for_stage`).
   It is read-only, reads the Zarr rather than the registry, and is unused by any automation. It has an
   ordering bug: dependencies are checked in `STAGE_SPECS` order, so a stage whose dependency is declared
   *later* (`registered_detection_gate_consumption`→`detect_quality`, `bout_kinematics`→`eye_angles`,
   `eye_angles`→`subject_shape`) always reads `blocked` while missing (§2.6). A second resolver exists for
   derived-analysis nodes inside one Zarr (`analysis_workflows/dag.py:123` `plan_analysis_workflow`).
6. `pipeline_flowchart.html` is a generic placeholder ("frame extraction → YOLO → confidence? → keypoint →
   more frames?" loop, committed 2026-03-05 in a "checkpoint" commit). It does not describe Palette and should
   be replaced, not updated. `runnables.yaml` is the FileGlancer manifest for the Group Analytics Explorer app,
   not a pipeline description.
7. `core/pipeline.py` is **confirmed legacy** (module docstring `core/pipeline.py:1-9`). It is still what
   `python -m fisheye` runs (`__main__.py:8`). The live chain is per-stage launchers plus Zarr markers.
   `utils/run_recording_analysis_pipeline.py` is a single-recording wrapper (import → detect → quality →
   refine → keypoints → refine kp → registry refresh; docstring lines 4-11). Per prior project notes, unified-v2
   recordings are currently intake-only (no analytics) by decision, which is consistent with the registry state
   **[live + memory]**.

---

## 1. Canonical stages and dependency graph

### 1.1 The single enumeration

`registry/stage_catalog.py` **[code]**:

- `StageSpec(id, aliases, depends_on, invalidates, artifact_families, category, description, deprecated)`
  (`:18-34`).
- Categories: `core_pipeline`, `recording_metadata`, `derived_analysis`, `tuning` (`:12-15`).
- `RECORDING_STATUS_STAGE_IDS` (`:394-430`) is the display and backfill order used by the status page
  (`status_page/query.py:88`) and maintenance (`registry/maintenance.py:69`). The registry migration (043)
  builds the wide view `recording_step_status_wide` from it (`registry/migration_bodies.py:25-28`).

Display order (`RECORDING_STATUS_STAGE_IDS`):
`raw, background, detect, recording_geometry_import, arena_geometry_offline_fit, arena_geometry_comparison,
arena_geometry_selection, registered_detection_gate, registered_detection_gate_consumption, detect_quality,
refined_detect, crop, keypoints, refined_keypoints, eye_masks*, refined_eye_masks*, subject_masks,
refined_subject_masks, arena_assignment, tracks, track_kinematics, swim_bouts, bout_kinematics, eye_angles,
subject_shape, tail_kinematics, tail_posture_view, bout_classification, stimulus_response, stimulus_epochs,
detection_occupancy, session_occupancy, stimulus, calibration` plus the tuning ids `dish_mask,
detection_tuning, keypoint_tuning, subject_mask_tuning, eye_mask_tuning*, subdish_mask_tuning`
(`*` = deprecated).

Gaps between the catalog and the status list **[code]**:

- `downsample`, `keypoint_quality`, `track_kinematics_visualization` and `chaser_distance` are in
  `STAGE_SPECS` but not in `RECORDING_STATUS_STAGE_IDS`. They are never backfilled or displayed.
- `keypoint_quality` rows still appear in the live registry (91 `missing`). Cascade invalidation writes them,
  because `keypoints.invalidates` includes it.
- The live registry also holds non-catalog step names: `id_assignment` (105 rows) and `keypoints_review`
  (4 rows) **[live]**.

### 1.2 Dependency edges (`depends_on`, verbatim from `STAGE_SPECS`)

```
raw                         <- (none)              [aliases: import]
downsample                  <- raw
calibration, stimulus       <- (none; recording metadata)
background                  <- raw
detect                      <- (none)   # no catalog edge to raw; background edge was removed
recording_geometry_import   <- raw, calibration
arena_geometry_offline_fit  <- raw
arena_geometry_comparison   <- recording_geometry_import, arena_geometry_offline_fit
arena_geometry_selection    <- arena_geometry_comparison        (human or policy gate; see 1.4)
registered_detection_gate   <- arena_geometry_selection, detect
registered_detection_gate_consumption <- registered_detection_gate, detect_quality
detect_quality              <- detect
refined_detect              <- detect_quality                    [alias: refine]
crop                        <- refined_detect
keypoints                   <- crop
keypoint_quality            <- keypoints
refined_keypoints           <- keypoint_quality                  [alias: keypoints_refine]
eye_masks* <- refined_keypoints ; refined_eye_masks* <- eye_masks
subject_masks               <- crop
refined_subject_masks       <- subject_masks
arena_assignment            <- refined_detect                    [alias: assign_ids]
tracks                      <- arena_assignment                  [alias: track]
track_kinematics            <- refined_keypoints, tracks
swim_bouts                  <- track_kinematics
track_kinematics_visualization <- track_kinematics, swim_bouts
subject_shape               <- refined_subject_masks
eye_angles                  <- subject_shape
bout_kinematics             <- swim_bouts, eye_angles
tail_kinematics             <- subject_shape
tail_posture_view           <- subject_shape
bout_classification         <- tail_posture_view, track_kinematics, swim_bouts
stimulus_epochs             <- stimulus
stimulus_response           <- stimulus, track_kinematics, swim_bouts
detection_occupancy         <- refined_detect, stimulus_epochs
session_occupancy           <- refined_detect
chaser_distance             <- detect, stimulus_epochs
tuning (dish_mask, detection_tuning, keypoint_tuning, subject_mask_tuning, subdish_mask_tuning) <- (none)
```

Catalog inconsistencies worth knowing before a runner relies on this graph **[code]**:

- `invalidates` does not mirror `depends_on`. For example, `registered_detection_gate_consumption` invalidates
  `crop`, but `crop` does not depend on it. The catalog itself says method-conditional prerequisites are
  "runner-owned" (rule from `docs/stage_catalog_reality_gaps.md` per prior notes).
- Advisory artifact families disagree with the completion mapping (`shared/stage_run_groups.py:8-48`):
  - `tracks`: the catalog says `tracks`, the mapping says `tracking_runs`;
  - `background`: the catalog says `background`, the mapping says `background_runs`/`background`.

  `palette status` reports these as `catalog_artifacts_differ_from_completion_mapping` (`cli/palette.py:620-627`).
- `detect` has no structural dependency in the catalog. In practice it needs an imported Zarr with a resolvable
  video (an `raw`/import receipt). The batching guide agrees that detect has no prerequisites
  (`docs/cluster_batching_guide.md:243-251`).

### 1.3 The operational chain as actually launched (inferred from launchers and guides)

```
[rig] seal delivery
  -> [LSF] import_delivery (organize + import + receipt)          (automated, cron)
  -> [ws1] register_delivery (shadow gateway)                     (automated, cron)
  -> arena geometry: recording_geometry_import / offline_fit / comparison / selection  (manual launch; review gate)
  -> detect artifact -> import -> validate -> detect_quality -> refined_detect   (one launcher chain)
  -> registered_detection_gate (+ consumption)
  -> crop (+ flat ROI cache)
  -> keypoints -> keypoint_quality -> refined_keypoints
  -> subject_masks -> refined_subject_masks        (in parallel with keypoints after crop)
  -> arena_assignment -> tracks
  -> analysis workflow DAG (track_kinematics, swim_bouts, subject_shape, eye_angles, tail_*, bout_*, stimulus_*)
  -> registry finalizer
  -> cohort release (collection manifest, export, stats, report)
```

For clipped (rolling-clip) collections, much of detect → refine → crop/cache → keypoints/masks is planned as
one composed LSF graph by `cluster/clipped_inference.py`, run through `scripts/run_clipped_inference_dag.sh`.
That module also composes `build_registered_detection_gate_fragment` (`cluster/clipped_inference.py:17-20`).

### 1.4 Human gates visible in code (verified entry points; exact gating semantics belong to stage investigators)

- Arena geometry review and approval:
  - `scripts/run_geometry_review.sh`, `registry/geometry_review*.py`, `cluster/geometry_review_approval.py`;
  - `arena_geometry_selection` is "bound to comparison or manual-review evidence" (`stage_catalog.py:103-113`);
  - one-shot email notifications for actionable review states (`registry/geometry_review_notifications.py`).
- Authority activation:
  - `palette approve <recording> --stage S --run R --apply` writes `authoritative_run`
    (`cli/palette.py:2260`, `zarr_run_completion.set_authoritative_run`);
  - the analysis workflow uses the `selector_activated_production_v1` vs `selector_ineligible_canary_v1`
    profiles (`submit_analysis_workflow_bsub.sh:113-128`).
- Manual review and correction:
  - the labeling web app (keypoint/mask review), detect/crop/keypoint review-status setters
    (`utils/set_*_review_status.py`);
  - subject-mask promotion (`submit_refined_subject_mask_promotion_bsub.sh`).
- Intake operator holds: `refused.json` in runner state (`flow/intake.py:103-114, 165-177`) and terminal
  `.registration_refused`/`.import_failed` in the poller ledger.
- Pin moves need Jeremy's word **[memory, consistent with design §5.4]**.

---

## 2. How "stage X complete for recording Y" is decided

### 2.1 Layer 1: Zarr run-group attrs (source of truth) **[code]**

`shared/zarr_run_completion.py`:

- **Run attrs:**
  - `palette_run_completion_contract = "palette.zarr_run_completion.v1"`;
  - `palette_run_completion_status ∈ {running, complete, failed}`;
  - `palette_run_started_at_utc`, `palette_run_completed_at_utc`, `palette_run_name`, `palette_run_stage`
    (`:24-44`).
- **Writer protocol:**
  - `mark_run_started` (`:234`) right after creating the run group;
  - `mark_run_complete` (`:261-312`) validates run provenance when the parent requires it, then sets status
    `complete`. If the run is `stage_selector_eligible`, it also sets the parent's `latest_complete` and
    `latest` to this run and clears `latest_pending`;
  - `mark_run_failed`: failed runs are permanent tombstones (`docs/zarr_run_completion_contract.md`, per the
    runner design §2.3).
- **Parent strictness:**
  - `palette_completion_epoch >= 1`: unmarked children are not complete;
  - `>= 2`: run provenance is required;
  - a post-cutover store (`palette_store_epoch >= 1`) with no parent epoch raises `MissingCompletionEpochError`;
  - unstamped legacy parents treat unmarked children as complete (`:84-127, 403-416`).
- **Selector eligibility:** `stage_selector_eligible` must be the JSON boolean `true` when present; missing
  counts as eligible (`:433-449`).

### 2.2 Layer 2: selectors (which complete run counts) **[code]**

- `resolve_latest_complete_run_name` (`:512-555`): canonical and strict parents need a matching
  `latest`/`latest_complete` pair. A reverse-lexical child scan is used only for unstamped legacy parents.
- `resolve_authoritative_run_name` (`:658-678`): if `authoritative_run` is set, it counts only when that child
  is complete (otherwise `None`; there is no fallback). If unset, it falls back to the latest-complete pair.
- `describe_run_parent` (`:805+`) is the summary `palette status` uses.
- Stage-specific authority families (canonical detection `latest`/`latest_complete` plus contract digest,
  `refined_detect_runs.authoritative_run`, root `subject_mask_authority`) are listed in AGENTS.md
  "Authority Roles". This slice does not re-verify them.

### 2.3 Layer 3: registry `recording_step_status` (projection) **[code]**

- **Writer:** `registry/status_ledger.py:105-244` `upsert_recording_step_status`.
  - The latest row is keyed `(dataset_id, step_name)`.
  - Every call also appends to `recording_step_status_history`.
  - Statuses: `ok, missing, absent, na, error` (`:11`).
  - Columns: `run_name, method, coverage_pct, review_status_json, details_json, source, zarr_mtime_ns,
    updated_utc`.
- **Publisher:** `registry/stage_complete.py:346-510` `emit_stage_completion`. Before writing `ok`, it:
  - resolves the run group (`:394-405`);
  - requires the completion marker to be complete and the run to be selector-eligible (`:219-228`);
  - validates required provenance (`:233-262`);
  - validates stage arrays, which are enforced only for `arena_assignment, crop, detect, detect_quality,
    keypoints, refined_keypoints, tracking` (`:58-68`).

  It then upserts status and runs downstream invalidation (`:483-498`).
- **Fail-open:**
  - any exception is caught, printed as a yellow warning, and the function returns `False` (`:500-507`);
  - `PALETTE_DISABLE_REGISTRY_WRITES=1` makes it return `False` silently (`:39, :376`);
  - **a stage process can therefore exit 0 with no registry row.** The runner design calls this the G-1/N-4
    gap (README §2 req. 1; the line it cites, 488, is now 500-507).
- **Cascade:** `registry/step_cascade.py:65-169` marks every transitive `invalidates` dependent `missing`
  (skipping rows already `missing/absent/na`). It is best-effort, and its docstring says the maintenance
  backfill is "the authoritative full-reconciliation path" (`:8-10`).
- **Full reconcile from the Zarr:**
  - `scripts/py -m fisheye.registry.maintenance --registry R --backfill-recording-step-status
    [--recording-step-zarr-use training|analysis] [--recording-step-recording-id ID] ROOT...`
    (`maintenance.py:451-457`);
  - per dataset: `--reconcile-dataset ZARR --reconcile-step-status` (`:266-282`).

### 2.4 Layer 4: runner sentinels (cache of Palette's verdict) **[code]**

- `<flow_root>/intake/<snapshot_sha>/{import,register}.done.json` (schema `palette.flow_job_done.v1`).
- A sentinel is written only when the `fisheye.intake probe-*` document has `verdict is True`, a matching
  sha and an `evidence_digest` (`flow/intake.py:122-164`).
- Discovery never reads sentinels (`flow/__init__.py:15-17`; design §6.1).
- The live `flow_root` is `/groups/johnson/johnsonlab/jeremy/logs/palette_flow` **[live]**.
- Other caches that must never be read as truth:
  - intake ledger files `.processing_state_v2/<key>.{claimed,submitted,registered,...}`;
  - launcher `status.txt` files;
  - the LSF `.out` footer.

  `docs/operator_guide/log_locations.md:9-13` states "when a log and a receipt disagree, the receipt wins".

### 2.5 Which is truth, and how stale the projection is **[live]**

- **Truth:** Zarr run attrs and selectors, plus the import receipt and its binding for intake.
- **Projection:** registry rows. **Caches:** sentinels and ledgers.
- **Live registry** (schema 77, 545 datasets): `recording_step_status` was last written
  `2026-09-26T16:56Z`, and history last `2026-09-26T17:37Z`. 143 datasets have no step rows.
  - By source, most rows come from `maintenance_backfill_recording_step_status` (12,186).
  - Runtime emitters (`runtime_*`, `serial_derived_analysis_registry_finalizer`, cascades) account for only
    hundreds of rows.
- **Intake registration writes no step status.** `src/fisheye/intake/*` has no reference to
  `recording_step_status` or `emit_stage_completion` **[code search]**. The single-writer design's ownership
  row "Step status `raw`: intake, from the receipt" is therefore unimplemented.
- **Consequence:** registry-mode batch discovery (`--source registry`, which needs prerequisite steps `ok`,
  `docs/cluster_batching_guide.md:253-261`) cannot see any recording registered since late September.

### 2.6 Existing "what next?" resolvers **[code]**

- **`palette plan <recording|dataset_id|zarr> [--registry R] [--json]`**
  (console script `palette = fisheye.cli.palette:main`, `pyproject.toml:73`; or
  `scripts/py -m fisheye.cli.palette plan ...`):
  - `inspect_stages` (`:685-699`) walks `STAGE_SPECS` and computes each stage's state from the Zarr:
    `complete`, `missing`, or `blocked` with `blocked_by`;
  - `build_plan_payload` (`:912-943`) returns `next` (missing stages, with a suggested command from
    `_action_for_stage` `:775+`) and `stale` (catalog `invalidates` plus completion timestamps, `:716`).
- **Bug:**
  - the dependency check is `by_stage.get(dep, StageState(dep, "missing"))`, so a dependency that appears
    later in `STAGE_SPECS` is always "missing";
  - `registered_detection_gate_consumption` (`:121`) precedes `detect_quality` (`:129`), and `bout_kinematics`
    (`:259`) precedes `eye_angles` (`:266`), which precedes `subject_shape` (`:277`);
  - those stages therefore report `blocked` even when their dependencies are complete. The fix is a
    topological pass or a two-pass loop.
- **Suggested actions are partly stale or local.** For example, `detect` → `palette detect <zarr> --apply`
  runs locally, not via LSF. Treat them as hints.
- **`scripts/plan_analysis_workflow`** (`analysis_workflows/dag.py:123`, `availability.py`) is a
  metadata-file-only availability check and node plan for derived-analysis nodes within one analysis Zarr.
  `execute_analysis_workflow` consumes it.
- **`scripts/py -m fisheye.utils.check_recording_steps ROOT --recursive --zarr-use analysis
  --status-source filesystem|registry|compare`** (`utils/check_recording_steps.py:3243-3320`) is a
  per-recording parity and status table.
- **Nothing picks the next stage and submits it.** Launchers discover targets themselves (filesystem or
  registry `--source`).

---

## 3. Launcher and planner anatomy

### 3.1 Inventory **[code]**

There are 70 `scripts/submit_*_bsub.sh` scripts. Counts by feature (grep):

| Feature | Scripts |
|---|---|
| `gpu_l4` queue | 22 |
| `-gpu num=` | 26 |
| `done(JOBID)` dependencies | 14 |
| `ended(...)` dependencies | 1 |
| Commit check (`rev-parse HEAD` / `EXPECTED_COMMIT`) | 40 |
| Clean-tree check | 24 |
| `PALETTE_GROUPS_REPO` | 29 |
| SSH routing via `login1-citrus-poller` | 32 |
| Render-by-default with `--submit` opt-in | 42 / 33 |
| `bjobs` | 1 |
| `PALETTE_DISABLE_REGISTRY_WRITES` | 7 |

- The runner design classifies them as about 41 production, 21 benchmark/canary, 5 one-off and 3 ops (README §1.2).
- There are retired stubs that exit 2 before submitting. Example: `submit_detect_batches_bsub.sh` (retired
  2026-11-13) redirects to `submit_detect_artifact_bsub.sh` / `submit_detect_artifact_quality_refine_bsub.sh`.
- **Thin wrappers over Python planners:**
  - `submit_whole_recording_keypoints_bsub.sh` → `fisheye.cluster.keypoints.whole_recording`;
  - `submit_whole_recording_analysis_bsub.sh` → `fisheye.cluster.whole_recording_analysis`. It uses a relative
    `scripts/py`, so **it must be run from the repo root**;
  - `submit_cohort_release_bsub.sh` → `fisheye.cohorts.release`;
  - `run_clipped_inference_dag.sh` → `fisheye.cluster.clipped_inference`.
- The only shared shell helper is `scripts/lib/palette_lsf.sh` (27 lines: job-id extract, print-or-submit).

### 3.2 The common shell-launcher anatomy (exemplar: `submit_analysis_workflow_bsub.sh`) **[code]**

1. **Defaults:**
   - `PALETTE_REPO="${PALETTE_GROUPS_REPO:-/groups/.../gitrepos/palette}"`. This defaults to the **shared
     checkout, which is 1,271 commits behind `origin/main`** (HEAD `c1882f9b3`, 2026-08-24) **[live]**. Always
     pass the pinned deployment;
   - `REGISTRY="${PALETTE_REGISTRY_PATH:-/groups/.../palette_registry.sqlite}"`;
   - `SUBMIT_HOST="${PALETTE_LSF_SUBMIT_HOST:-login1-citrus-poller}"`.
2. **Argument validation** (safe ids, absolute paths, the Zarr's `zarr.json` exists) and a refusal if the
   Palette checkout is dirty (`:140-170`).
3. **Run dir:**
   - `${RECORDING_DIR}/.processing_logs/analysis_workflows/<execution_id>_<zarr>` for this script;
   - most newer launchers use `J/recordings/logs/<launcher>/bsub_submissions/<run>`
     (`docs/operator_guide/log_locations.md:21-25, 64-73`);
   - **idempotency guard:** refuse if the run dir already exists (`:175`); `whole_recording_keypoints` refuses
     existing output run groups or an existing `lsf_submission.json`.
4. **`EXPECTED_COMMIT=$(git -C $PALETTE_REPO rev-parse HEAD)`** is baked into a generated `job.sh`. The job
   re-checks HEAD and the clean tree, forces `PYTHONPATH=$PALETTE_REPO/src`, and proves
   `fisheye.__file__` resolved under that tree. It refuses to run outside LSF (`[[ -n $LSB_JOBID ]]`)
   (`:225-266`).
5. The job writes `runtime_environment.txt`, resource telemetry, and a final `status.txt` with
   `payload_returncode` (`:280-466`).
6. **`bsub`:**
   - `-J <family>_<id> -n N -W H:MM -R "span[hosts=1]" -R "rusage[mem=XG]" -oo RUN_DIR/%J.out
     -eo RUN_DIR/%J.err [-q Q]`, with `-q gpu_l4 -gpu num=1` on GPU stages;
   - submitted locally if `bsub` is on PATH, otherwise via `ssh $SUBMIT_HOST` (`:497-525`);
   - `submission.txt` records the job id and paths.
7. **Dependent jobs** use `-w "done(<jobid>)"`, for example the one-slot registry finalizer (`:561-583`).
   Arrays use `name[1-N]%M`.

Gaps called out by the runner design (README §1.1) **[doc, consistent with code]**:

- a failed upstream leaves `done()` dependents PEND forever;
- there are no retries and no resume;
- cross-launcher dependencies are not in any graph;
- there is a crash window between `bsub` acceptance and persisting the job id (`cluster/lsf/submission.py`).

### 3.3 The Python LSF kernel **[code]**

`cluster/lsf/` (1,659 lines):

- **`models.py`:**
  - `LsfResources` (queue, ncores, mem_gb, walltime, gpus, span_hosts, ...);
  - `LsfDependency` (`all_succeeded`→`done`, `all_ended`→`ended`);
  - `LsfExecutionMode` (ARRAY or BUNDLE);
  - `LsfJob`, `LsfWorkflow` (topological), `LsfWorkflowFragment`, `compose_lsf_workflow`.
- **`backend.py`:** renders `bsub`. `-gpu num=` is added when `gpus > 0` (`:124-125`). Also
  `build_ssh_bsub_runner` and `parse_bsub_job_id`.
- **`submission.py`:** submits the whole graph topologically, persists the `palette.lsf_workflow_submission.v1`
  JSON incrementally, then exits. Nothing watches the graph afterwards.
- **`runtime.py`:** `run_with_status` (status envelope, signal forwarding).
- **`task_group.py`:** in-allocation bundles.
- About 20 family planners emit an `LsfWorkflow`. Examples: `cluster/whole_recording_analysis.py`,
  `whole_video_detection.py`, `native_detection_campaign.py`, `arena_geometry_campaign.py`,
  `clipped_inference.py`, `keypoints/`, `subject_masks/`.
- Per-family recovery planners: `clipped_inference_{import,detect_quality,keypoint}_recovery.py`.

### 3.4 Operator checklist: launch, monitor, recover (synthesized)

- **Launch:**
  1. deploy a pinned worktree (§4.1);
  2. render without `--submit`/`--apply` and read the rendered `job.sh`/plan;
  3. submit with `--palette-repo <deployment>` (or `PALETTE_GROUPS_REPO=<deployment>`) and `--submit`/`--apply`.
- **Monitor:**
  - `ssh login1-citrus-poller bjobs -w -J '<name>*'`. Respect the login-node budget: no tight polling, at most
    one check per 5 to 10 minutes (Jeremy, 2026-10-07; runner README §10.3);
  - read `RUN_DIR/status.txt`, `%J.out` (LSF footer: run time, memory, exit) and `%J.err`;
  - check stage completion with `palette status <zarr>`.
- **Recover:**
  - a failed run is a tombstone. Resubmit with a **new run name** or execution id; launchers refuse to reuse an
    existing run dir;
  - `bkill` dependents that are stuck PEND;
  - for clipped collections, use the family recovery planner;
  - then refresh the registry projection from ws1 (§4.5).

---

## 4. Deployment, registry backup and integrity, and the writer question

### 4.1 Commit-pinned deployment **[code]**

`scripts/deploy_palette_cluster_worktree.sh`:

- **Source requirements:** the source must be a **clean worktree on a branch** (`:194-203`).
- **Steps:**
  1. push `COMMIT:refs/heads/BRANCH` with the ws1 SSH key (`:281-288`);
  2. take a flock on `<groups common git dir>/palette-cluster-worktree-deploy.lock`;
  3. fetch into the shared `/groups` repo and verify FETCH_HEAD equals the commit;
  4. `git worktree add --detach <deploy_root>/<branch-leaf>-<short8>` and `worktree lock` (`:291-327`);
  5. verify the shared checkout's branch and HEAD are unchanged (`:335-341`);
  6. via `ssh login1-citrus-poller`, verify the HEAD, the clean tree, that `fisheye` imports from the
     deployment, and run `python -m fisheye.utils.check_intake_runtime` (`:343-357`).
- **Output:** `palette_repo=...`, `palette_commit=...`, `palette_groups_repo_env=PALETTE_GROUPS_REPO=...`.
- **Flags:** `--dry-run`, `--skip-push`, `--destination`, `--skip-host-verify`. It is idempotent for the same
  commit (`already_deployed`).
- **Deploy roots:**
  - LSF deployments live under `/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/` (324 entries
    today **[live]**);
  - ws1 "ops" deployments live under `~/.palette/deployments/ops-<sha8>` (76 entries **[live]**). They are what
    cron and `fisheye.flow` run. The runner finds them by `ops-<commit[:8]>*` and a HEAD match
    (`flow/intake.py:310-314`).
  - **No script was found that creates `ops-*` deployments** **[code search]**. Per memory they are locked
    worktrees made by hand during re-pins. This is a skill gap.
- **`scripts/push_and_update_groups_checkout.sh`** fast-forwards the *shared* checkout. Use it only when a
  workflow intentionally uses the shared checkout (AGENTS.md). Since that checkout is 1,271 commits stale, in
  practice everything uses pinned deployments.
- **`scripts/validate_cluster_palette_env.sh`:** checks the env resolves palette-py311, that torch sees CUDA,
  the NumPy range, decord/FFmpeg/NVDEC linkage and PyNvVideoCodec. It needs a GPU node, so run it inside a
  `gpu_l4` allocation **[inferred from the checks]**.
- **`scripts/py`:**
  - prepends `<repo>/src` to `PYTHONPATH` and execs palette-py311 (or `PALETTE_PYTHON`);
  - refuses pytest on `login1`/`login2` (`:7-33`).
- **AGENTS.md rules:** no install without approval; CI must be green before merge, integrate or activate; a
  commit-pinned experimental deployment must stay selector-ineligible until CI is green.

### 4.2 Pin moves for the intake runner **[code]**

- `scripts/palette_flow.sh pin-check intake --config C --to-ops OPS --to-lsf LSF` exits 65 if:
  - the ws1 and LSF targets are at different commits; or
  - the target adds registry migrations while imported deliveries still wait to register at an older producer
    commit (`flow/intake.py:450-496`).
- Registration must run from the ws1 deployment at the import receipt's `producer_git_sha` (design §5.4,
  `flow/intake.py:361-403`).
- The live poller re-pin procedure is in memory notes and is not codified: build the crontab file, diff, install
  from a short path, verify both halves, keep a rollback pin.

### 4.3 Backup and integrity **[code]**

- **Backup:** `scripts/backup_palette_registry.sh [--registry R] [--backup-dir D] [--days-to-keep N]
  [--result-json J]` → `fisheye.utils.registry_backup`.
  - It uses SQLite's backup API under the publication lock, validates, and writes a receipt.
  - The default backup dir is `/groups/ahrens/ahrenslab/jeremy/zebrobot/backups` (`utils/registry_backup.py:28-31`),
    which is **a different tree from the shadow gateway's pre-publication backups** in
    `/groups/johnson/.../registries/backups` (poller config) **[live]**.
  - Cron runs it nightly at 02:00 from `ops-d0ed4ee3` **[live]**.
- **Integrity:** `scripts/py -m fisheye.utils.registry_integrity --registry R [--result-json J]`
  (`utils/registry_integrity.py`) runs `validate_registry_sqlite` (`integrity_check` + `foreign_key_check`)
  through Palette's SQLite. Never use the system `sqlite3` CLI for acceptance (AGENTS.md).
- **Schema guard:** `shadow_publish._require_schema_compatible` refuses a registry migrated past the code by a
  non-additive migration (`registry/shadow_publish.py:529-542`).
- Plain `Registry()` has **no** such guard and **applies migrations on open** (`db.py:1291-1294`). Older code
  on a newer registry silently skips them. Pointing any `Registry()`-based tool at the canonical file can
  migrate it.

### 4.4 Single writer: what is actually enforced **[code + live]**

- **Gateway:**
  - `registry/shadow_publish.py` validates the source, snapshots it, copies a backup, mutates a node-local copy,
    validates it, and publishes by atomic rename under the publication lock (`:545+`);
  - `_configured_shadow_paths` requires `PALETTE_REGISTRY_WRITER_HOST` etc. and refuses when
    `socket.gethostname()` differs (`:303-345`).
- **Gateway users:** `intake/registration.py`, `utils/registry_rescan.py`,
  `utils/import_organized_recordings_analysis.py`, `utils/run_recording_analysis_pipeline.py`,
  `utils/register_recovered_training_archives.py`.
- **Direct writers (bypass the gateway):**
  - everything using `Registry(path)`: 105 files reference it. This includes `emit_stage_completion` from stage
    CLIs, `registry/maintenance.py` backfills and reconcile, and `analysis_workflows/registry_finalize.py`;
  - the latter runs **as an LSF job**: `analysis_registry_<id>`, `-w done(<job>)`
    (`submit_analysis_workflow_bsub.sh:561-584`).
- **Partial mitigations:**
  - 7 launchers export `PALETTE_DISABLE_REGISTRY_WRITES=1` for payload workers;
  - `submit_registry_zarr_projection_refresh_bsub.sh` refuses `--apply` "until this maintenance path uses the
    shared registry shadow-publication gateway" (`:87`).
- **Conclusion:** the "only ws1 writes the registry" model holds for intake. Downstream stage status today is
  either written from compute nodes over NFS (rollback journal, no WAL) or not written at all.
- **Recommended operator rule until a gateway exists** **[inferred]**: run every registry-mutating command on
  ws1, take a backup first, and run integrity after.

### 4.5 How cluster results reach the registry today

| Path | Where it runs | Gateway? |
|---|---|---|
| Intake: `register_completed_imports` (cron) or `fisheye.flow.intake register` | ws1 | yes (`shadow_synchronize_recording_imports`, one publication per delivery) |
| Stage CLIs: `emit_stage_completion` at the end of a run | wherever the stage runs (often LSF) | no; fail-open |
| Analysis workflow serial finalizer | LSF one-slot job | no |
| Maintenance: `--backfill-recording-step-status` / `--reconcile-dataset --reconcile-step-status` | operator's choice | no |
| `registry_rescan` (`--reconcile-step-status`) | writer host | yes |
| Projection refresh launcher | LSF | `--apply` disabled |

---

## 5. The Snakemake/flow layer

### 5.1 What exists **[code]**

- **`workflows/intake.smk`** (60 lines):
  - at parse time it runs `fisheye.flow.intake plan` (drive / held / skipped lists);
  - `rule import_delivery` → `intake/{sha}/import.done.json` (`resources: lsf_jobs=1`);
  - `rule register_delivery` → `register.done.json` (`registry_writer=1`);
  - all rules are `localrules`.
- **`scripts/palette_flow.sh run|dry-run|status|pin-check intake --config RUNNER.json`:**
  - takes a non-blocking flock on `<flow_root>/controller/intake.lock`;
  - runs Snakemake from the separate `palette-flow` env (`~/miniconda3/envs/palette-flow/bin/snakemake`) with
    `--cores 8 --resources lsf_jobs=4 registry_writer=1 --retries 0 --keep-going --rerun-triggers mtime --nolock`.
- **`fisheye.flow.config`:** schema `palette.flow.intake_config.v1`. `bjobs_min_interval_s >= 300` is enforced
  (`:219-220`).
- **`fisheye.flow.lsf`:**
  - one `bsub` per attempt over SSH;
  - the job script touches `heartbeat` every 60 s and writes `result.json` then `exit_code` atomically;
  - an LSF footer with no `exit_code` means failed;
  - a flock-guarded shared `bjobs` cache, refreshed at most every 300 s;
  - re-attaches to a live `attempt-N` after a controller restart (`:163-356`).
- **`fisheye.flow.intake`:**
  - commands: `plan`, `import`, `register`, `status`, `pin-check`, `adopt-ledger`;
  - exit codes: 0 done, 65 refused (writes `refused.json`, cleared by an operator), 75 held, 1 retryable;
  - a retry cap of 3 writes a `retry_cap` hold (`:86-114`);
  - registration runs from the `ops-<producer sha>` deployment (`:361-403`);
  - `await_state_visible` works around ws1's NFS negative-lookup cache (`:321-358`).
- **`fisheye.flow.adopt_ledger`:** a one-time handover from the poller ledger (merged #359).

### 5.2 How it runs today **[live]**

- **Shadow:** cron `*/10` runs `cd ~/.palette/deployments/ops-0c7c4823 && scripts/palette_flow.sh dry-run intake
  --config ~/.palette/flow_intake.json` and logs to `~/.palette/logs/palette_flow_intake_shadow.log`.
  - Its LSF repo is `palette-worktrees/intake-0c7c4823`. **That pin is old**: memory says the handover must be
    at a commit at or after several later intake fixes.
  - Recent ticks build a DAG with only `all` (nothing to drive).
- **Live:** cron `*/5` runs the poller and registrar from `ops-80e4f2fb` with
  `~/.palette/citrus_v2_poller.json` (submit repo `palette-worktrees/intake-80e4f2fb`).
- The registrar log's last write was 2026-11-12, showing an `OSError: Key has expired` traceback on
  `registrar.lock`. That is a Kerberos/NFS credential expiry; memory says it is old and the registrar is silent
  when idle. **Worth a monitor.**
- The phase-2 handover (`adopt-ledger --apply` after Jeremy reviews the report, then swap the cron lines) is not
  done.

### 5.3 Planned slices (README §8) **[doc]**

| Slice | Content |
|---|---|
| 2 | Plan executor: `plan_executor.smk` runs any planner's `lsf_plan.json`. Pilot: `whole_recording_keypoints` |
| 3 | Planner-backed families onto it |
| 4 | Shell-only chains (detect → quality → refine, crop → cache → finalizer, kp/refine batches, mask infer → finalize) converted to planners |
| 5 | `recording_analysis.smk`: intake sentinel → detect → refine → crop/cache → keypoints → masks → kinematics, per recording. "First time intake triggers analysis automatically"; needs an eligibility decision |
| 6 | Wrap `execute_analysis_workflow` and the cohort launchers |
| 7 | `clipped_inference` |

Designed but not built **[code search]**: `fisheye.flow.run_job` (per-job claim → stage → probe → sentinel),
`fisheye.flow.probes`, `palette-flow reconcile|resume|report`, `workflows/profiles/`.

### 5.4 Distance to "arrival triggers the full chain" (candid)

- **Automated today:**
  - delivery discovery → LSF import → ws1 registration (cron poller and registrar);
  - nightly registry backup;
  - a nightly step-status smoke (red, see §6).

  That is all.
- **Missing pieces:**
  1. **Trigger after registration.** Nothing fires when `register.done.json` / `.registered` appears. Slice 5
     is unbuilt, and unified-v2 recordings are intake-only by current decision.
  2. **Next-stage resolver wired to execution.** `palette plan` exists. It needs its ordering bug fixed, a
     topological walk, method-conditional prerequisites (the catalog leaves those to the runner), and
     per-family completion probes instead of generic marker checks.
  3. **Per-job wrapper and probes** (`flow.run_job`, `flow.probes`) so exit 0 means a validated run. Today
     `emit_stage_completion` is fail-open.
  4. **Protocol / recording-intent → workflow mapping.** Which stages apply to a chaser vs phototaxis vs
     training-capture recording, and which model set and recipe to use. There is no table in code. The
     analysis-workflow profiles (`analysis_workflows/profiles`) and the cohort specs are the nearest
     equivalents. Planners select on `recording_intent` per crop-readiness notes **[memory]**.
  5. **Human gates as first-class waits:**
     - geometry review/approval, selector activation (`palette approve`), keypoint/mask review, model promotion;
     - a runner needs "waiting on human" sentinels and notifications. Geometry review already has one-shot email
       notifications to reuse.
  6. **A single registry writer between stages:**
     - stage results must be published through the gateway from ws1 (a `registry_writer=1` local rule after
       each LSF rule);
     - `recording_step_status` must be written for new recordings, starting with `raw` at intake;
     - the backlog since 2026-09-26 needs backfilling.

     Without this, registry-mode discovery and the status page are blind.
  7. **Deployment for every stage.** Producer-commit pinning exists only for intake. Every other stage needs the
     same "deployment + commit recorded in sentinel" discipline. There is also no `ops-*` deploy helper.
  8. **Monitoring:** a `palette-flow status` across workflows, drift `reconcile`, alerts on holds and refusals,
     and a fix for the red smoke.
  9. **Phase-2 intake handover:** `adopt-ledger --apply`, the cron swap, re-pinning the runner to current main,
     and meeting the §6.4 exit criteria (kill tests and similar).

---

## 6. Monitoring surfaces **[code + live]**

- **Recording status page:**
  - `scripts/py -m fisheye.utils.serve_recording_status_page --registry R [--host 127.0.0.1 --port ...]`;
  - endpoints `/api/status/{summary,heartbeat,wide,dataset/<id>,history}` (`status_page/api.py:120-175`);
  - it reads registry `recording_step_status`, which **inherits the staleness in §2.5**;
  - keep it on loopback and use SSH forwarding (warning at `serve_recording_status_page.py:25-40`).
- **Registry browser (Datasette):**
  - `docs/registry_browser/README.md`;
  - `datasette --immutable <registry> --metadata docs/registry_browser/datasette-metadata.yaml ...`;
  - read-only, all tables and views, including `recording_step_status_wide/latest`, `recording_step_overview`;
  - its README says to `pip install datasette`, which needs Jeremy's approval per AGENTS.md.
- **Registry TUI:** `scripts/py -m fisheye.utils.registry_tui`.
- **Per-recording CLI:** `palette status|plan|artifacts <recording> [--json]`; `check_recording_steps
  --status-source compare`.
- **Intake runner status:** `scripts/palette_flow.sh status intake --config ~/.palette/flow_intake.json`. It
  reads NFS only and never contacts a login node.
- **Logs:** `docs/operator_guide/log_locations.md` is the map.
  - Intake: `ws1:~/.palette/logs/citrus_v2_{poller,registrar}.log`, `J/staging/.processing_state_v2/`,
    `J/staging/.processing_logs_v2/bsub_submissions/...`;
  - downstream stages: `J/recordings/logs/<launcher>/`;
  - registry changes: `J/registries/backups`, `J/registries/audits`.
- **Nightly step-status smoke** (cron 02:30, `~/.palette/bin/recording_step_status_smoke.sh`, outside the repo):
  - validates a private copy of the latest backup with
    `validate_recording_step_status_registry_batch.sh --zarr-use training --skip-backfill`;
  - **for the last three nights: 0 passed, 58 failed, 328 skipped (missing zarr)** **[live]**;
  - a sample failure is a registry/Zarr parity mismatch (refined subject-mask component availability and
    coverage 0.1% vs 100%);
  - nobody is alerted. It is a silent red monitor.
- **Email:** `fisheye.utils.send_email` (preview by default, `--send` to send), `shared/email_delivery.py`,
  `labeling/notifications.py`, and the geometry-review one-shot notifications. No job-failure emails exist.
- **Cluster job dashboard:** `docs/cluster_job_dashboard_direction.md` (2026-06-18) says "not implemented".
  It remains not implemented.

---

## 7. Proposed cross-cutting skills (drafts)

### S1 `palette-deploy-pinned`

- **When:** before any LSF submission or cron re-pin, to get a commit-pinned deployment.
- **Prerequisites:**
  - a clean worktree on a pushed branch whose commit has green required CI (AGENTS.md);
  - the ws1 SSH key;
  - no edits to the shared `/groups` checkout.
- **Commands:**
  ```bash
  scripts/deploy_palette_cluster_worktree.sh --dry-run
  scripts/deploy_palette_cluster_worktree.sh [--destination /groups/.../palette-worktrees/<name>-<sha8>]
  # capture palette_repo= and palette_commit= from stdout
  # for ws1 ops deployments (cron/flow), create ~/.palette/deployments/ops-<sha8> as a detached,
  # locked worktree; this is not scripted today, so codify it here
  ```
- **Verify:**
  - output contains `status=deployed|already_deployed`, `python_import_root_verified=true` and
    `groups_checkout_unchanged=true`;
  - `ssh login1-citrus-poller "git -C <repo> rev-parse HEAD"` equals the commit;
  - for GPU stages, run `scripts/validate_cluster_palette_env.sh` inside a `gpu_l4` job.
- **Common failures:**
  - the source is dirty or detached;
  - the destination exists at another commit;
  - a lock timeout;
  - the `check_intake_runtime` dependency is missing on the remote host (for example jsonschema);
  - forgetting to pass the result. Launchers silently default to the 1,271-commit-stale shared checkout.

### S2 `palette-lsf-submit-monitor`

- **When:** to run any `scripts/submit_*_bsub.sh` or planner launcher and watch it.
- **Prerequisites:**
  - S1 done;
  - the target selection is known (`--zarr`, `--manifest`, `--path-contains`);
  - registry-mode discovery is only valid if step status is current (it is not; see §2.5).
- **Commands:**
  ```bash
  # render first: no --submit/--apply; read the generated job.sh / plan JSON
  <launcher> --palette-repo "$DEPLOY" ...
  <launcher> --palette-repo "$DEPLOY" ... --submit      # or --apply for planner launchers
  ssh login1-citrus-poller "bjobs -w -J '<prefix>*'"    # at most once per 5-10 min
  # then read RUN_DIR/submission.txt, status.txt, <jobid>.out (LSF footer), <jobid>.err, payload logs
  ```
- **Verify:**
  - `status.txt` shows `status=complete payload_returncode=0`;
  - then `palette status <zarr> --json` shows the stage `complete` with the expected run;
  - **exit 0 alone is not evidence.**
- **Common failures:**
  - `Palette commit mismatch` or a dirty checkout;
  - the run dir already exists (the idempotency guard);
  - `done()` dependents stuck PEND after an upstream failure;
  - a relative-`scripts/py` wrapper run outside the repo root;
  - GPU queue waits;
  - NFS negative-lookup delays (about 60 s).

### S3 `palette-recording-status`

- **When:** answering "where is recording X in the pipeline / what is next?".
- **Prerequisites:** read-only; resolve the recording id, dataset id or Zarr path.
- **Commands:**
  ```bash
  scripts/py -m fisheye.cli.palette status <rec|zarr> --json
  scripts/py -m fisheye.cli.palette plan <rec|zarr> --json
  scripts/py -m fisheye.cli.palette artifacts <rec|zarr>
  scripts/py -m fisheye.utils.check_recording_steps <recording_dir> --recursive --zarr-use analysis \
      --status-source compare --registry <R>
  scripts/plan_analysis_workflow ...      # derived-analysis nodes
  ```
- **Verify:** cross-check the Zarr verdict (status/plan) against the registry row. The Zarr wins.
- **Common failures:**
  - false `blocked` for `registered_detection_gate_consumption`, `bout_kinematics` and `eye_angles`
    (ordering bug);
  - `complete (legacy-assumed)` on unstamped legacy parents;
  - catalog/mapping mismatches (`tracks`/`tracking_runs`);
  - a stale registry.

### S4 `palette-registry-ops`

Covers backup, integrity and reconcile.

- **When:** before and after any registry mutation, nightly check review, or repairing the step-status
  projection.
- **Prerequisites:**
  - on ws1;
  - Palette's Python SQLite only;
  - schema compatibility: newest-migration code only. `Registry()` migrates on open.
- **Commands:**
  ```bash
  scripts/backup_palette_registry.sh --result-json <receipt.json>
  scripts/py -m fisheye.utils.registry_integrity --registry <R> --result-json <out.json>
  scripts/py -m fisheye.registry.maintenance --registry <R> --reconcile-dataset <ZARR> --reconcile-step-status
  scripts/py -m fisheye.registry.maintenance --registry <R> --backfill-recording-step-status \
      --recording-step-zarr-use analysis <ROOT>
  scripts/validate_recording_step_status_registry.sh --recording-dir <DIR> --registry <R>
  # practise on a copy first
  ```
- **Verify:**
  - the integrity receipt has `status=complete`;
  - the parity compare prints "No status mismatches found."
- **Common failures:**
  - writing from a non-writer host or from LSF (bypasses the gateway);
  - pointing a tool at the canonical file by default via `configs/fisheye/registry.yaml`;
  - NFS lock contention (no WAL);
  - a "Key has expired" Kerberos lapse on long-running cron.

### S5 `palette-stage-recover`

- **When:** a stage job failed, hung, or produced a run the registry doesn't reflect.
- **Prerequisites:** S3 output, plus the job's `RUN_DIR`.
- **Steps:**
  1. Classify the failure from the LSF footer and `status.txt`: payload failed, killed (walltime or memory), or
     never ran (PEND on `done()`).
  2. `bkill` orphaned dependents.
  3. Never reuse or delete a failed run. It is a tombstone. Resubmit with a new run name or execution id from the
     same pinned deployment.
  4. For clipped collections, use `fisheye.cluster.clipped_inference_*_recovery`.
  5. If the Zarr is complete but the registry is missing it, use S4 reconcile.
  6. For intake holds, read `refused.json` / `failures.json` under `<flow_root>/intake/<sha>/` or the
     `.processing_state_v2` ledger. Clear the hold only after resolving it.
- **Verify:** `palette status` shows complete with the new run, and the registry parity is clean.
- **Common failures:**
  - resubmitting to the same run dir;
  - activating a canary run;
  - "fixing" selectors by hand (use the stage activation path or `palette approve`; `sweep_run_selectors.py`
    is read-only evidence, never a backfill source).

### S6 `palette-intake-runner-ops`

Coordinate with the intake investigator.

- **When:** checking or re-pinning the cron poller/registrar or the Snakemake intake runner.
- **Commands:**
  ```bash
  crontab -l | grep palette_
  tail ~/.palette/logs/citrus_v2_{poller,registrar}.log
  scripts/palette_flow.sh status intake --config ~/.palette/flow_intake.json
  scripts/palette_flow.sh pin-check intake --config ... --to-ops ... --to-lsf ...
  ```
  Re-pin: deploy both halves at one commit, check `flock -n` on `poller.lock`, back up the crontab and config,
  install the crontab from a short path, verify the first tick, keep a rollback pin. Only on Jeremy's word.
- **Common failures:**
  - registering at a commit other than `producer_git_sha` (refused, and retried every tick);
  - a migration-adding pin without draining;
  - mismatched cron and config halves.

### S7 `palette-pipeline-map` (reference skill, no commands)

- **Content:**
  - the catalog graph (§1.2) and the completion contract (§2);
  - the selector precedence;
  - which surfaces are truth vs projection vs cache;
  - the launcher-per-stage table, filled in from the stage investigators' reports.
- **When:** loaded by the other skills.

---

## 8. First-draft Mermaid of the workload

Edge legend:

- `==>` automated today (cron or in-job chaining);
- `-->` manual today (an operator or agent launches it);
- `-.->` planned (runner slices 2 to 6);
- `{{...}}` nodes are human gates.

Node ids are short snake_case so stage investigators can merge edges.

```mermaid
flowchart LR
  subgraph RIG["Rigs: Citrus / Orange"]
    acquire["Record session"]
    seal["Seal transfer-v2 delivery<br/>marker + snapshot"]
  end

  subgraph WS1["Workstation delahantyj-ws1 (registry writer)"]
    poller["citrus_transfer_v2_poller<br/>cron */5 (live)"]
    registrar["register_completed_imports<br/>cron */5 (live)"]
    flow_intake["palette_flow intake<br/>cron */10 dry-run shadow"]
    registry[("palette_registry.sqlite")]
    reg_backup["registry backup<br/>cron 02:00"]
    step_smoke["step-status smoke<br/>cron 02:30 (red)"]
    reconcile["maintenance backfill /<br/>reconcile-dataset"]
    status_views["palette status/plan,<br/>status page, Datasette"]
    geom_review{{"Geometry review + approval"}}
    curation{{"Labeling review:<br/>keypoints / masks"}}
    activate{{"Selector / authority activation<br/>palette approve"}}
    cohort_freeze["cohorts.release<br/>freeze selection"]
    deploy["deploy pinned worktree"]
  end

  subgraph LSF["LSF cluster via login1-citrus-poller"]
    import_delivery["import_delivery<br/>organize + import + receipt"]
    geometry["arena geometry<br/>import / fit / compare"]
    geom_select["arena_geometry_selection"]
    detect["detect artifact + import"]
    detect_quality["detect_quality"]
    refined_detect["refined_detect"]
    det_gate["registered_detection_gate"]
    crop["crop + flat ROI cache"]
    keypoints["keypoints -> keypoint_quality"]
    refined_keypoints["refined_keypoints"]
    subject_masks["subject_masks"]
    refined_subject_masks["refined_subject_masks"]
    tracks["arena_assignment -> tracks"]
    analysis["analysis workflow DAG<br/>kinematics, bouts, shape, eye, tail, stimulus"]
    analysis_finalize["analysis registry finalizer<br/>(LSF job, direct SQLite)"]
    cohort_jobs["cohort jobs<br/>collection, export, stats, report"]
  end

  acquire ==> seal
  seal ==> poller
  poller ==> import_delivery
  import_delivery ==> registrar
  registrar ==> registry
  seal -.-> flow_intake
  flow_intake -.-> import_delivery
  flow_intake -.-> registry

  deploy --> import_delivery
  deploy --> detect

  registry --> geometry
  geometry --> geom_review
  geom_review --> geom_select
  registry --> detect
  detect ==> detect_quality
  detect_quality ==> refined_detect
  geom_select --> det_gate
  refined_detect --> det_gate
  refined_detect --> crop
  crop --> keypoints
  keypoints --> refined_keypoints
  crop --> subject_masks
  subject_masks --> refined_subject_masks
  refined_keypoints --> curation
  refined_subject_masks --> curation
  refined_detect --> tracks
  curation --> activate
  activate --> analysis
  tracks --> analysis
  analysis ==> analysis_finalize
  analysis_finalize ==> registry
  registry --> cohort_freeze
  cohort_freeze ==> cohort_jobs

  detect -.-> reconcile
  refined_subject_masks -.-> reconcile
  reconcile --> registry
  registry ==> reg_backup
  registry ==> step_smoke
  registry --> status_views

  registrar -.-> detect
```

Notes for merging:

- `registrar -.-> detect` is runner slice 5 (arrival triggers analysis), gated on an eligibility decision.
- `detect ==> detect_quality ==> refined_detect` is "automated" only inside the one chained launcher
  (`submit_detect_artifact_quality_refine_bsub.sh`). Clipped collections compose more of the chain in
  `clipped_inference`.
- Where curation is required vs optional per stage is for the pose/masks investigator to confirm. I drew it
  conservatively as a gate before activation.

---

## 9. Doc-vs-code contradictions found

| Claim | Where | Reality |
|---|---|---|
| "Nothing is implemented, and no runner has been installed" | `docs/design/2026-10-07-workflow-runner/README.md:3` | `fisheye.flow`, `workflows/intake.smk` and `palette_flow.sh` are on main; a dry-run shadow runs on cron |
| `emit_stage_completion` swallows at `stage_complete.py:488` | runner README §2 | now `:500-507`; still fail-open |
| Registry written only from ws1 / job-mode registration retired | intake single-writer README decision 2 | true for intake only; stage completion and the analysis finalizer write from LSF via `Registry()` |
| "A ratchet forbids writable connections to the canonical registry outside `shadow_publish`" | single-writer README "Enforcement" | not found |
| "Step status `raw`: intake, from the receipt" | single-writer README ownership table | intake writes no step status; the ledger has not been written since 2026-09-26 |
| Cluster job dashboard | `docs/cluster_job_dashboard_direction.md` | still unimplemented (the doc says so; listed for completeness) |
| `pipeline_flowchart.html` "Video-to-Zarr Processing Pipeline" | repo root | generic placeholder unrelated to Palette's stages |
| Catalog `tracks` artifact `tracks`; `background` artifact `background` | `stage_catalog.py:68, 217` | completion mapping uses `tracking_runs` and `background_runs` (`shared/stage_run_groups.py`) |
| Batching guide prerequisites `detect -> crop -> keypoints -> subject_masks` | `docs/cluster_batching_guide.md:243-251` | the catalog says crop needs `refined_detect`, and subject_masks needs only `crop` |
| `palette plan` "dependencies_complete" | `cli/palette.py:912-925` | the order-dependent check falsely blocks 3 stages |
