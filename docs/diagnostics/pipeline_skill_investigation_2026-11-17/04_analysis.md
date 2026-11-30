# 04 — Analysis, exports, cohort reports and releases (downstream of per-frame inference)

Snapshot: `origin/main` @ `8d5d7809` (2026-11-17), read at
`.../scratchpad/palette-main`. All paths below are relative to that root.
Run-directory evidence was read (read-only) from `/groups/johnson/...`.

Legend: **[V]** verified in code or on disk; **[I]** inferred; **[DOC≠CODE]** a contradiction.

---

## 0. Executive summary

- There are **five separate downstream launch families**, not one. Only one (the analysis-workflow DAG) is declarative and plan/execute-separated; the others are shell launchers with presets or frozen-task JSON.
  1. **Analysis-workflow DAG** (`plan_analysis_workflow` / `execute_analysis_workflow` / `submit_analysis_workflow_bsub.sh`): per recording, *stimulus-independent* core behavior (tracks → kinematics → bouts → bout kinematics; masks → subject shape → eye angles / tail kinematics; Parquet trace exports).
  2. **Chaser analytics runner** (`submit_chaser_analytics_bsub.sh`): LSF array, one task per Zarr, running chaser modules serially from a YAML module profile + preset run names.
  3. **Composable / provider-aware chaser successors** (`materialize_composable_chaser_successor_cohort` + `submit_composable_chaser_successors_bsub.sh`) and the **validated-behavior** chain (bundle → membership → cohort export → distributions/statistics → handoff/email). All selector-ineligible; GoodBatBadBat-era (Aug–Sep 2026).
  4. **Cross-recording exports and cohort release** (`submit_registry_collection_manifest_bsub.sh` → `submit_analytics_export_bsub.sh` → `submit_cohort_report_bsub.sh`, orchestrated by `submit_cohort_release_bsub.sh`), chained with `bsub -w done(...)`.
  5. **Export-derived cohort analytics**: `submit_baseline_strategy_analytics_bsub.sh`, `submit_training_response_analytics_bsub.sh` (read an existing Parquet export, write a separate derived root).
- **Protocol coverage is narrow.** Chaser (GoodCopBadCop / RedScare / GoodBatBadBat) has a full stack. Sleepyfish uses the core DAG. Moving grating / OMR has one canary shell script whose default target is on the deleted `/nvme1` store. **Phototaxis has no analysis code at all** (only intake contracts under `shared/unified_h5`). [V]
- **Nothing downstream of intake is automated.** `workflows/intake.smk` ends at `register.done.json` [V]. No code calls the analysis executor except humans/agents and the chaser runner (which calls it for `eye_angles`). The runner design doc explicitly defers "intake triggers analysis" to migration step 5 and analytics to step 6 (`docs/design/2026-10-07-workflow-runner/README.md:371-372`). [V]
- **"Unified v2 recordings are intake-only" is a policy, not a code gate.** No analysis/cohort/export module refuses v2 recordings [V: grep]. They are excluded de facto because they lack keypoint/mask authorities and normalized stimulus rows (the DAG blocks; cohort freeze blocks). [I]
- **No protocol → workflow mapping exists as data.** Cohort specs and `--protocol-name` filters *select* recordings; the choice of workflow/profile/preset is an operator decision. The cohort release is hard-wired to chaser (`src/fisheye/cohorts/release.py:295-299`). [V]
- **Last observed use** [V, run dirs]: chaser analytics array and cohort exports/montages 2026-07-18; baseline strategy 2026-07-13; analysis-workflow DAG last executed 2026-09-10 (a GoodBatBadBat canary); `palette_analytics/logs/releases/` does not exist, so the one-command cohort release front end has **never been run** in production — the 07-18 RedScare release was assembled stage by stage.

---

## 1. The analysis-workflow planner/executor (most automation-ready piece)

### 1.1 How a workflow is declared [V]
- YAML profile, schema `palette.analysis_workflow` v1/v2 (`src/fisheye/analysis_workflows/contracts.py:24-31, 401-533`). Packaged profiles:
  - `src/fisheye/analysis_workflows/profiles/core_behavior_v1.yaml` (default; `contracts.py:621-622`);
  - `src/fisheye/analysis_workflows/profiles/core_behavior_provider_motion_v1.yaml` (selector-ineligible canary; v2 `run_scopes`).
- Node kinds: `prerequisite`, `analysis`, `visualization`, `export` (`contracts.py:31`). Fields: `id, kind, stage_id, depends_on, runnable, output_run_from, temporal_product, execution_policy` (`contracts.py:279-397`).
- Validation at load (`contracts.py:414-533`): unique ids; known dependencies; no self-deps; each canonical `stage_id` at most once; **every catalog dependency present in the profile must be declared** (cross-checks `fisheye.registry.stage_catalog`, `contracts.py:460-478`); `run_selection`/`run_scopes` must reference profile stages; cycle check via `dag.topological_order`.
- `temporal_policy`: framewise kinematics/eye/tail; 5 s activity bins; overridable with `--kinematics-sample-rate-hz`, `--activity-spatial-bin-size-s`.
- `execution_policy` strings (e.g. `whole_recording_temporal_state`) are **descriptive only**; nothing dispatches on them. [V: only stored and echoed in plan]
- **Lifecycle profiles** (separate from the workflow YAML): `selector_activated_production_v1` and `selector_ineligible_canary_v1` (`src/fisheye/analysis_workflows/execution_profiles.py:16-50`). The canary forbids registry writes and requires explicit materialization requests.

### 1.2 How it decides what applies to a recording [V]
- It does **not** consider protocol. Applicability = availability of persisted upstream authorities.
- `build_availability` (`src/fisheye/utils/plan_analysis_workflow.py:52-121`) walks the topological order. For each stage it resolves the dependency runs first; if any dependency is unavailable, the stage is unavailable.
- `discover_stage_availability` (`src/fisheye/analysis_workflows/availability.py:1148-1263`) reads **only `zarr.json` files**. Special resolvers:
  - `refined_keypoints`: active keypoint bundle → refined selector → selector-eligible canonical `keypoints_runs` passthrough (`availability.py:436`);
  - `refined_subject_masks`: root `subject_mask_authority` bundle (`availability.py:897`);
  - `tracks`: lineage-matched to the selected keypoint crop (`availability.py:779`);
  - visualization: lineage-matched to the track/bout runs (`availability.py:965`).
  Otherwise it resolves `latest_complete` from the parent attrs and requires completion plus selector eligibility (`availability.py:163-285`). An explicit name is honoured; directory guessing is forbidden.
- Profile `run_selection: latest` entries and `--stage-run STAGE=RUN` overrides feed `requested_run`.

### 1.3 How the DAG is built [V] (`src/fisheye/analysis_workflows/dag.py`)
- Stable Kahn topological sort by insertion order (`dag.py:72-99`).
- Target closure: only the dependencies of the requested targets (`dag.py:102-120`).
- Per node action (`dag.py:147-236`):
  - `reuse` if available;
  - `blocked` if a dependency is blocked or the node is non-runnable and unavailable;
  - in the canary profile, `blocked` unless an explicit materialization is requested;
  - else `run`.
- **Branch closure** (`dag.py:239-259`): a reused downstream authority stops its ancestors from being re-run. `execution_order` keeps only `run` nodes reachable from targets before the first reuse.
- `ready` = no target blocked.

### 1.4 How commands are rendered [V] (`src/fisheye/analysis_workflows/execution.py`)
- One fixed Python command builder per stage (`STAGE_COMMAND_BUILDERS`, `execution.py:860-874`):
  - `tracks` → `fisheye.tracking.arena_assignment`;
  - `track_kinematics` / `swim_bouts` / `bout_kinematics` / `eye_angles` / `subject_shape` / `tail_kinematics` / `stimulus_response` → `fisheye.analysis_workflows.materializers.*`;
  - `track_kinematics_visualization` → `fisheye.analysis.plot_track_kinematics`;
  - `tail_posture_view` → `fisheye.analysis.tail_posture_view_runs`;
  - `bout_classification` → `fisheye.analysis.megabouts_classifier`.
- Export builders: `kinematics_samples`, `activity_spatial_summaries`, `eye_traces`, `tail_traces` (`execution.py:885-892`).
- Admission builder (read-only sealing receipt run before apply) only for `eye_angles` (`execution.py:879-883`).
- Output run names are deterministic: `{node_id}_{execution_id}` (`execution.py:910-911`), overridable with `--output-run`. Visualization inherits its parent run (`output_run_from`). Exports need `--export-root` and `--scratch-root`, both outside the Zarr and each other (`execution.py:1044-1067`).
- **Note** [V/I]: `stimulus_response`, `tail_posture_view` and `bout_classification` have builders, but **no checked-in profile contains them**. Running OMR or Megabouts through the DAG would need a custom `--config` profile. None exists in the repo.

### 1.5 How it runs on LSF [V]
- `scripts/submit_analysis_workflow_bsub.sh`:
  - requires a clean checkout and records `EXPECTED_COMMIT` (`:152-159, 178`);
  - creates the immutable run dir `<recording>/.processing_logs/analysis_workflows/<execution_id>_<zarr>` and refuses an existing one (`:164-176`);
  - writes `run_analysis_workflow.sh`, which re-checks the commit and cleanliness and that `fisheye` imports from that checkout, refuses to run without `LSB_JOBID`, sets single-thread BLAS and `PALETTE_DISABLE_REGISTRY_WRITES=1`, then runs `execute_analysis_workflow --apply` under `fisheye.diagnostics.run_with_resource_telemetry` (`:221-446`).
- **One LSF job per execution, all nodes serial inside it** (`-n NCORES -R span[hosts=1]`, `:479-489`). There is **no per-node `bsub` and no `bsub -w` between nodes.**
- The only LSF chaining is the **registry finalizer**: a second 1-slot job with `-w "done(<job>)"` (`:561-593`) running `fisheye.analysis_workflows.registry_finalize --execution-report ... --apply`.
- Submission goes through local `bsub` or `ssh login1-citrus-poller` (`:516-525`).
- **Gap** [V]: in render-only mode the doc tells you to "submit the printed `bsub_command` through the poller" (`docs/analysis_workflow_dag.md:327-329`). That path **never submits the registry finalizer**, which exists only in the `--submit` branch (`:561`). Hand-submitting therefore leaves the registry unprojected.
- Executor semantics (`src/fisheye/utils/execute_analysis_workflow.py:359-573`):
  - before running, it revalidates the reused inputs;
  - it runs nodes in order; a node whose dependency failed becomes `blocked_dependency`, while independent nodes continue;
  - after each `returncode==0` it **re-verifies** the output: Zarr stages through `runtime_verification.verify_persisted_stage_output` (full-strength resolver plus physical validator), exports through `validate_export_run`;
  - a node that exited 0 but fails verification becomes `failed_verification`.
- `--apply` outside LSF is refused (`:374-377`). The report path must be outside the Zarr and must not already exist (`:387-395`).

### 1.6 What marks completion [V]
- **Per node:** the run group's `zarr.json` carries `palette_run_completion_status == "complete"`, is selected by the parent's `latest_complete`, and has `stage_selector_eligible` true (production) or literal `False` (canary). Plus a family validator. Exports: manifest-selected Parquet generation validates.
- **Per execution:** `execution_report.json` has `status: complete` and per-node `status: complete` with a `verification` block. The run dir also holds `status.txt` (`status=complete|failed`, `payload_returncode`) and `runtime_environment.txt`. A job that dies before writing `status.txt` leaves it absent. [I: same "pending forever" failure mode the runner doc cites]
- **Registry:** `registry_finalizer.json` from the dependent finalizer. It writes `recording_step_status` via `emit_*_stage_completion` (`src/fisheye/analysis_workflows/registry_finalize.py:604-640`).

### 1.7 Assessment as a chaining model
- **Good model for "what's done / what's next" inside one recording:** metadata-only availability, deterministic run names, verify-after-run, immutable reports. The runner design already cites `availability.py:105-133` as the completion probe (`docs/design/2026-10-07-workflow-runner/README.md:171`).
- **Not a model for LSF chaining.** It is a serial in-job executor. The repo's real LSF DAG kernel is `fisheye.cluster.lsf` (`LsfWorkflow`, `LsfDependency` with `all_succeeded`/`all_ended`, ARRAY/BUNDLE modes; `src/fisheye/cluster/lsf/models.py:11-33, 96, 220, 276`). **No analysis/cohort/export code uses that kernel** [V: grep]. The runner design accordingly says to wrap `execute_analysis_workflow` as one job per execution (step 6).
- **Registry write risk** [V code / I consequence]: both analysis finalizers (`registry_finalize.py:618`, which constructs `Registry(registry_path)`) write the shared SQLite **directly from an LSF compute node**. Intake instead uses `fisheye.registry.shadow_publish`, which enforces a designated writer host (`src/fisheye/registry/shadow_publish.py:333-338`). `registry_finalize` does not import `shadow_publish`. Any automation must reconcile this with the single-writer (ws1) rule before analytics finalizers run unattended.

---

## 2. Catalogue of components by protocol

Canonical stage catalog (`fisheye.registry.stage_catalog`, dumped at runtime) for derived analysis:

| stage | catalog deps |
|---|---|
| track_kinematics | refined_keypoints, tracks |
| swim_bouts | track_kinematics |
| track_kinematics_visualization | track_kinematics, swim_bouts |
| bout_kinematics | swim_bouts, eye_angles |
| subject_shape | refined_subject_masks |
| eye_angles | subject_shape |
| tail_kinematics / tail_posture_view | subject_shape |
| bout_classification | tail_posture_view, track_kinematics, swim_bouts |
| stimulus_response | stimulus, track_kinematics, swim_bouts |
| stimulus_epochs | stimulus |
| detection_occupancy | refined_detect, stimulus_epochs |
| session_occupancy | refined_detect |
| chaser_distance | detect, stimulus_epochs |
| tracks ← arena_assignment ← refined_detect | |

### 2.1 Protocol-independent core behavior (all protocols with keypoints and masks)
Run by the DAG, `core_behavior_v1`.

- **Upstream:** keypoint authority (active bundle / refined / canonical passthrough); active subject-mask bundle; arena geometry (`analysis/arena_geometry_selection` circle, legacy `dish_mask` fallback) for `tracks`.
- **Outputs (Zarr):**
  - `tracking_runs`, `arena_assignment` (from `tracks`);
  - `analysis/track_kinematics_runs/offline/<run>` (+ embedded PNG/interactive spec);
  - `swim_bout_runs`, `bout_kinematics`, `subject_shape`, `eye_angle_runs`, `tail_kinematics`.
- **Outputs (Parquet, opt-in, under `--export-root`):** `kinematics_samples`, `activity_spatial_summaries` (single-track only via DAG), `eye_traces`, `tail_traces`.
- **Used for:** Sleepyfish (`sleepyfish_2026_08_06_core_behavior_v007_*` executions 2026-08-25 [V disk]) and chaser canaries.

### 2.2 Chaser (GoodCopBadCop, RedScare, GoodBatBadBat)
- **Legacy-generic runner** (`scripts/submit_chaser_analytics_bsub.sh`). Profiles in `src/fisheye/analysis/profiles/`:
  - protocol adapter `chaser_event_windows_v1.yaml` (event aliases → pre/training/post windows);
  - module catalogs `chaser_behavior_v1`, `chaser_behavior_full_v2/v3/v4`, `chaser_position_suite_v1`;
  - compatibility `goodcopbadcop_source_v1`.
- **Modules** (impl → upstream):

| module | implementation | upstream |
|---|---|---|
| movement | `fisheye.utils.run_movement_bout_batch_pipeline`: arena_assignment → `fisheye.analysis.track_kinematics` → plot → eye_angle_analysis → swim_bouts materializer → `fisheye.analysis.bout_kinematics` | refined keypoints, refined detect, dish |
| stimulus_epochs | `fisheye.analysis.stimulus_epoch_runs` | imported stimulus run + protocol profile |
| detection_occupancy | `detection_occupancy_runs` | refined_detect, epochs |
| chaser_distance | `chaser_distance_runs` | detect, epochs, stimulus chaser geometry |
| quadrant / near-field occupancy | `chaser_quadrant_occupancy`, `chaser_near_field_occupancy` | chaser_distance |
| epoch behavior | `chaser_epoch_behavior_summary` (needs `--speed-level`) | chaser_distance, kinematics, bouts |
| egocentric bearing | `chaser_egocentric_bearing` | chaser_distance, heading |
| eye angles | `execute_analysis_workflow --target eye_angles` | subject shape / masks |
| gaze | `gaze_convention_validation` → `chaser_gaze_tracking` | eye angles, egocentric |
| escape/freeze | `chaser_escape_freeze_summary` per chaser | chaser_distance |
| opt-in | `chaser_bout_response`, `chaser_escape_events`, `chaser_radial_occupancy`, `chaser_response_regimes` | chaser_distance, bouts |

  Each task finally writes a `chaser_component_receipt` (exact component handles) (`submit_chaser_analytics_bsub.sh:1313-1318`).
- **Duplicate producer** [V/I]: the chaser `movement` step creates track kinematics and bout kinematics with the **direct legacy CLIs** (`fisheye.analysis.track_kinematics`, `fisheye.analysis.bout_kinematics`; `src/fisheye/utils/run_movement_bout_batch_pipeline.py:334-456`). The DAG uses the atomic materializers (`fisheye.analysis_workflows.materializers.*`, which import `fisheye.shared.atomic_run_publisher`). So the same canonical stages have two producer paths.
  - **[DOC≠CODE]** `docs/analysis_workflow_dag.md:393-403` says operator CLIs publish through the shared transaction at `analysis_workflows.materializers.atomic_run_publisher`. The module is actually `src/fisheye/shared/atomic_run_publisher.py`, and the legacy `fisheye.analysis.track_kinematics` CLI does not import it.
- **Provider-aware successors** (selector-ineligible, never activate a selector or write the registry):
  - `fisheye.utils.materialize_composable_chaser_successor_cohort` with subcommands `plan --registry-snapshot --core-bundle-set --operations-root --output`, `replan`, `validate`, `run-one`;
  - `materialize_composable_chaser_successors` (single recording);
  - products: controller trials, generalized bout response, escape/freeze v2, gaze v3, near-field visit, radial near-field, spatial occupancy, body alignment by distance (`src/fisheye/utils/materialize_chaser_*_successor.py`);
  - upstream: one exact generic core-bundle member and authority roster (task schema v8), protocol-semantic chaser selection, chaser relative frame.
  - **Human gate:** `review_eye_gaze_prerequisite_cohort` ("explicit human review of cohort gaze conventions", `src/fisheye/utils/review_eye_gaze_prerequisite_cohort.py` docstring) after `materialize_eye_gaze_prerequisite_cohort` / `submit_eye_gaze_prerequisites_bsub.sh --phase prove|materialize`.
- `chaser_profile_applicability.py` (per-recording capability/applicability planning) and `provider_analysis_offers.py` / `provider_analysis_bindings.py` are library-only. No CLI or script references them (only the CI duration baseline). `docs/chaser_analysis_profile_design.md:79-82` confirms v3 is "a validated declaration rather than the production script default". [V]

### 2.3 Moving grating / OMR
- `scripts/run_moving_grating_downstream_pipeline.sh`: arena_assignment → `fisheye.analysis.track_kinematics` → swim_bouts materializer → stimulus_response materializer (`:257-291`).
- **Upstream:** refined keypoints, crop run, imported stimulus run; projector offset 180° default.
- Runs **in the current shell** (no LSF); dry-run by default. **Default Zarr is `/nvme1/recordings/2026-01-28T19-22-28Z_...`** (`:57`), i.e. the deleted store. Hard-coded canary run names. Last touched 2026-07-17. Canary, not an operator workflow. [V]

### 2.4 Megabouts / movement batches
- `scripts/run_megabouts_batch_pipeline` → `fisheye.utils.run_megabouts_batch_pipeline`: subject_shape → tail_posture_view → megabouts_classifier. Local, no LSF; last change 2026-07-09.
- `scripts/run_movement_bout_batch_pipeline`: local; also invoked inside chaser array tasks.
- Both are "canary parameter" batch runners per their docstrings. [V]

### 2.5 Phototaxis, reactive phototaxis, unified v2
- No analysis, export, or cohort code. [V]

### 2.6 Export-derived analytics
- **Baseline strategy** (`fisheye.baseline_strategy.workflow`): reads `baseline_behavior_summary` / `time_bins` / `samples` from a base export; writes `/groups/johnson/johnsonlab/palette_strategy_analytics`.
- **Training response** (`fisheye.training_response.workflow`): reads chaser epoch/distance/egocentric/speed tables from a base export.

---

## 3. Operator-facing workflows

All LSF submitters share these conventions [V]:
- render by default, `--submit` to submit;
- submission through local `bsub` or `ssh login1-citrus-poller`;
- clean `--palette-repo` (default `/groups/johnson/johnsonlab/jeremy/gitrepos/palette`, the shared checkout);
- commit captured and re-checked on the execution host;
- refuse an existing run directory.

Per AGENTS.md, concurrent or experimental work should pass a commit-pinned deployment from `scripts/deploy_palette_cluster_worktree.sh` as `--palette-repo`.

### W1 Core behavior DAG (per recording)
- **Host:** plan on ws1 (read-only `zarr.json` reads). Execute on an LSF CPU node.
- **Plan:**
  ```bash
  scripts/plan_analysis_workflow <analysis.zarr> \
    [--target T] [--stage-run S=R] [--json-output plan.json]
  ```
  Planner override flag is `--unavailable-stage`; the executor's is `--force-stage`.
- **Submit:**
  ```bash
  scripts/submit_analysis_workflow_bsub.sh --zarr <analysis.zarr> \
    --execution-id <id> --target bout_kinematics \
    [--target eye_traces --export-root /groups/...] \
    [--stage-run track_kinematics=<run>] [--ncores 8 --mem-gb 8] --submit
  ```
  Subject shape measured at 32 cores and a 36.7 GB peak (`docs/analysis_workflow_dag.md:437-449`).
- **Input selection:** one Zarr per invocation. No batch or cohort front end.
- **Outputs:** runs named `<node>_<execution_id>`; Parquet under the export root.
- **Completion evidence:** `execution_report.json` status complete; `status.txt status=complete`; `registry_finalizer.json`.
- **Verify:** re-run the planner and expect `reuse` on all targets; read `execution_report.json` `node_results[*].status == complete`; `bjobs` finalizer exit 0.
- **Failure/retry:** the run dir and output names are immutable, so retry with a new `--execution-id`. Failed runs are tombstones. Completed nodes are reused automatically on re-plan. Use `--force-stage` to recompute. `failed_verification` means the stage wrote something that did not validate; investigate before retrying.

### W2 Chaser analytics array (per cohort of Zarrs)
- **Host:** submit from ws1; CPU LSF array `chaser_analytics[1-N]%MAX_ACTIVE`, 4 cores / 16 GB each.
- **Input selection:** `--zarr` / `--zarr-list` / `--roots-from-report` / `--root` (filesystem), or `--source registry` with `--protocol-name --rig-id --require-step-ok ...` (requires normalized chaser metadata).
- **Command:**
  ```bash
  scripts/submit_chaser_analytics_bsub.sh --zarr-list z.txt \
    --preset goodcopbadcop_v2 --speed-level smoothed \
    --run-id <id> [--dependency-done <jobid>]
  ```
  Without `--dry-run` it submits. Note this is the opposite polarity from W1's `--submit`.
- **Outputs:** Zarr runs and components with preset names. Per-task `json/`, `status/<i>_<zarr>.json`, `chaser_component_receipt`. Registry finalizer `chaser_registry_<id>` with `-w done(<array>)` running `registry_finalize --target-list --status-dir`.
- **Completion:** each `status/*.json` is `complete`; finalizer report.
- **Failure/retry** [I, LSF semantics]: `done(<array job>)` requires **every** element to succeed, so one failed recording leaves the finalizer pending indefinitely and no recording gets registry projection. Retry with a new `--run-id` over the failed subset; `--overwrite` exists "where supported". Unless the preset/explicit names change, reused fixed run names collide with completed runs.
- **Last used** 2026-07-18 [V disk].

### W3 Composable chaser successors (selector-ineligible cohort)
1. `scripts/py -m fisheye.utils.materialize_composable_chaser_successor_cohort plan --registry-snapshot <frozen.json> --core-bundle-set <set.json> --operations-root <dir> --output task.json`
2. `scripts/submit_composable_chaser_successors_bsub.sh --task task.json --palette-repo <pinned> --palette-commit <sha40> --run-root <dir> [--array-indices 1-76] --submit`
- **Host:** LSF array, 4 cores / 16 GB / 6 h.
- **Completion:** per-index receipts under `--run-root`. No registry writes.
- **Prerequisite:** the core-bundle set (validated recording-behavior bundles).

### W4 Eye-gaze prerequisites (human-gated)
- `submit_eye_gaze_prerequisites_bsub.sh --phase prove`, then `--phase materialize`, then `review_eye_gaze_prerequisite_cohort plan/apply` (human decision on ellipse-axis direction).

### W5 Validated-behavior cohort export (successor export path)
1. `fisheye.utils.plan_validated_recording_behavior_bundle --projection-receipt ... --palette-commit ... --output-json ...` (per recording).
2. `materialize_validated_behavior_bundle_cohort` builds the membership (needs identity-decision evidence, admission receipts, expected counts), then `bundle-set`, then `validate-*`.
3. `materialize_validated_behavior_cohort_export plan --membership --bundle-set --export-run-id --plan-output --shard-root --publication-root`.
4. `scripts/submit_validated_behavior_cohort_export_bsub.sh --plan plan.json --palette-repo <pinned> --submit`: array of `shard`, then a dependent `finalize` + `validate` (manifest last).
5. Optional:
   - `compute_validated_behavior_distributions --distribution-run-id`, then `render_validated_behavior_distributions`;
   - `compute_validated_behavior_group_statistics`, then `render_validated_behavior_group_statistics`;
   - `publish_validated_behavior_product`;
   - `publish_validated_behavior_handoff` ("reviewed guide");
   - `notify_validated_behavior_export` (preview, or explicit email delivery).
- **Gates:** membership identity decision (human); handoff guide is "reviewed"; email delivery is explicit.

### W6 Cross-recording analytics export
- `scripts/submit_analytics_export_bsub.sh --collection-manifest M --chaser-authority-manifest A --export-run-id ID [--index-registry] [--dependency-done J] --submit`
- **Job:** `export_cross_recording_analytics`, then `validate_analytics_export`, then `compute_group_statistics`, then validate the statistics export.
- **Output:** `/groups/johnson/johnsonlab/palette_analytics/v1/...`; manifests written last.
- **Collection manifest:** `scripts/submit_registry_collection_manifest_bsub.sh --collection-id --collection-name (--stimulus-mode CHASER | --zarr-list) --profile chaser [--dependency-done] --submit`.

### W7 Cohort report
- `scripts/submit_cohort_report_bsub.sh --cohort-manifest frozen.json --export-run-id ID --report-id R [--visualization-id ...] [--allow-nonready] --submit`
- **Job:** `fisheye.cohorts validate --check-hash`, then `fisheye.reporting montage`, `publish-montage-report`, and `check-report`.

### W8 Cohort release (one command)
- `scripts/submit_cohort_release_bsub.sh --spec examples/cohorts/<q>.yaml --release-id ID --chaser-authority-manifest A --speed-level smoothed [--submit]`
- Plan, coverage and freeze happen in-process on ws1. It then submits four chained LSF stages: W2, collection binding, W6, W7, linked with `--dependency-done`, i.e. `bsub -w done()` (`src/fisheye/cohorts/release.py:414-546`).
- **Outputs:** `<output-root>/logs/releases/<id>/{cohort_query,cohort_plan,metadata_coverage,frozen_cohort_manifest}.json`, `zarr_paths.txt`, `release_submission.json`.
- **Never run in production** [V: no `logs/releases`].

### W9 Baseline strategy / training response
- `scripts/submit_baseline_strategy_analytics_bsub.sh --source-export-run-id E --analysis-run-id R --submit`
- `scripts/submit_training_response_analytics_bsub.sh` (same shape).
- One CPU job each; outputs go under separate roots; no `--dependency-done` option. [V]

### W10 Read-only viewers
- `scripts/run_group_analytics_app.sh` / `runnables.yaml` (Pixi Marimo explorer over an export root).
- `scripts/run_validated_behavior_distribution_explorer.sh`.
- Status page: `scripts/py -m fisheye.utils.serve_recording_status_page` (reads `recording_step_status_latest`; `docs/recording_status_page_deployment.md`).

---

## 4. Exports, cohort report, release: inputs and gates

- **Cohort selection gate** (`docs/cohort_release_workflow.md:8-41`, `src/fisheye/cohorts/registry.py`):
  - selectors: stimulus mode, protocol name/hash, DPF, strain/genotype/cross, `required_steps_ok`, dataset status / zarr use / origin;
  - blockers: missing biological metadata (default `error`), multiple active analysis Zarrs, multiple latest stimulus runs, non-`ok` prerequisites;
  - freeze refuses blockers or an empty result; v2 manifests bind the registry UUID.
- **Chaser export authority gate** (`src/fisheye/analytics_exports/chaser_authority.py`):
  - an immutable `palette.chaser_export_authority_set.v1` binding each source Zarr to one verified chaser-distance base run and explicit component handles;
  - no `latest`;
  - the release requires its source set to **exactly equal** the frozen cohort (`release.py:337-347`).
  - **Gap** [V]: **no CLI or script writes this authority set.** Only library functions `build_/write_chaser_export_authority_set` exist (`chaser_authority.py:235, 329`), with no caller outside the module. The operator must assemble it by hand, presumably from the per-recording `chaser_component_receipt` outputs.
  - **Ordering contradiction [I]:** the release needs the authority manifest at render time, before its own stage 1 (chaser analytics) runs. In practice the release can only bind runs that already exist (re-run / reuse), so the "one command" chain is not self-contained.
- **Export gate:** validates every Parquet part plus a statistics validation; `--index-registry` indexes after validation. Report: `--allow-nonready` renders placeholders, otherwise it fails on non-ready recordings.
- **Authority roles** (per AGENTS.md): the export/report claim nothing beyond "exact bound inputs". Composable successors and validated-behavior products are explicitly selector-ineligible and non-authoritative. **Human gates in this slice:** eye-gaze convention review; validated-behavior identity decision; handoff guide review; email delivery. Cohort metadata backfill (`fisheye.registry.maintenance --backfill-subject-dish-cross`) is a separately approved registry mutation outside the release (`docs/cohort_release_workflow.md:80-89`).
- **Completion levels** (AGENTS.md vocabulary):
  - per-recording Zarr runs = **computation complete**;
  - montages/report = **presentation complete**;
  - release (export + statistics + report indexed) = **deliverable complete**;
  - `--allow-nonready` produces a report that is *not* presentation complete for the placeholder recordings.

---

## 5. Automated vs manual; what auto-trigger needs

**Today** [V]:
- Automated: intake only (`workflows/intake.smk`: import on LSF, then register on ws1; ends at `register.done.json`; runner live 2026-11-17 per memory).
- Manual: everything in this slice is launched by a person or agent.
- Within-launch chaining that exists: W1 executor serial DAG; finalizer `-w done()` in W1, W2 and W5; W8 four-stage `-w done()` chain; `--dependency-done` on W2, W6, W7 and the collection manifest.

**What "inference finished for recording X → run the right analysis" needs:**
1. **A done signal from inference.** The runner design proposes per-job sentinels backed by the same completion probe (`zarr.json` complete + selector-eligible, `availability.py`). The W1 planner can already be the probe: `plan_analysis_workflow --json` with `ready: true` and a non-empty `execution_order` *is* the "work to do" signal.
2. **An eligibility decision** (runner doc step 5: "needs a separate decision about which recordings are eligible"). Unified v2 is intake-only by policy, so a code gate is required; none exists.
3. **Protocol → workflow mapping as data.** Missing. Today it is implicit:
   - core DAG for everyone with keypoints and masks;
   - chaser runner + preset for `stimulus_mode == CHASER`;
   - nothing for grating, phototaxis, or v2.
   A table (protocol hash or name / stimulus mode → workflow profile + chaser analysis profile + preset + required scientific choices such as `--speed-level`) would be new. Note `--speed-level` is deliberately a required scientific choice (`docs/cohort_release_workflow.md:108-111`); auto-triggering must take it from a versioned recipe, not a default.
4. **Single-writer registry for finalizers.** `registry_finalize` writes SQLite from compute nodes; it must move to the ws1 shadow-publish path (or a runner local rule) first.
5. **Retry semantics.** Deterministic run names, a fresh `execution_id` per attempt (`_a<attempt>` in the runner design), and array finalizers that tolerate partial failure (`ended` + per-element status, not `done(array)`).
6. **Cohort-level work stays human-triggered** (cohort definition, authority manifest, speed level, identity decisions).

---

## 6. Legacy / superseded / benchmark entry points to exclude from skills

- `scripts/submit_chaser_protocol_analytics_bsub.sh`: compatibility shim that execs `submit_chaser_analytics_bsub.sh` (its own comment).
- `scripts/submit_whole_recording_analysis_bsub.sh` → `fisheye.cluster.whole_recording_analysis`: **misnamed**. It plans keypoint and subject-mask *inference* (docstring line 1), so it belongs in the inference slice.
- `scripts/run_moving_grating_downstream_pipeline.sh`: canary with a dead `/nvme1` default.
- `scripts/run_megabouts_batch_pipeline`, `scripts/run_movement_bout_batch_pipeline`: local canary-parameter batches (movement is an internal step of W2).
- `scripts/submit_bout_kinematics_storage_materialization_bsub.sh`, `scripts/submit_tail_kinematics_materialization_bsub.sh`: single-stage materializer submitters superseded by W1 nodes `bout_kinematics` / `tail_kinematics` [I]. Last changed 2026-07-15/17.
- Benchmarks: `submit_eye_angle_materialization_layout_benchmark_bsub.sh`, `submit_subject_shape_compute_benchmark_bsub.sh`, `submit_subject_shape_sharding_benchmark_bsub.sh`, `submit_tail_kinematics_sharding_benchmark_bsub.sh`, `submit_canonical_detection_full_analysis_fixture_bsub.sh` (fixture), plus `analysis_workflows/storage_benchmark_*`.
- `scripts/submit_tabular_snapshot_bsub.sh` / `publish_tabular_snapshot`: snapshot of keypoint/detection runs (storage tooling, inference-side).
- `scripts/submit_stimulus_metadata_backfill_bsub.sh`: registry backfill (maintenance, not analysis).
- `fisheye.utils.run_goodcopbadcop_*`, `analysis/analyze_goodcopbadcop_*`, `plot_goodcopbadcop_*`: protocol-branded one-off analyses superseded by generic modules (`docs/chaser_analysis_profile_design.md:121-150`).
- `export_provider_epoch_behavior_cohort`: "talk-support surface" (docstring).
- `core_behavior_provider_motion_v1.yaml` and `selector_ineligible_canary_v1`: canary lane only.
- Composable/provider successor `*_canary` utilities (`materialize_*_canary.py`).

---

## 7. Proposed skills

**1. `analysis-dag-plan`**
- **Use when:** asking "what core-behavior analysis does recording X still need?" (read-only).
- **Prereqs:** analysis Zarr on `/groups`; ws1.
- **Command:** `scripts/plan_analysis_workflow <zarr> [--target ...] [--stage-run S=R] --json-output /tmp/plan.json`
- **Verify:** `ready`; per-node `action` / `reason`.
- **Common failures:** keypoint/mask authority missing or malformed (blocked); parent without `latest_complete` (pin with `--stage-run`).

**2. `analysis-dag-submit`**
- **Use when:** running core behavior and trace exports for one recording on LSF.
- **Prereqs:** a W1 plan that is `ready`; a clean commit-pinned deployment (`deploy_palette_cluster_worktree.sh`); a fresh execution id.
- **Command:** `scripts/submit_analysis_workflow_bsub.sh --zarr Z --execution-id ID --target ... [--export-root R] --palette-repo <deploy> --submit` (always `--submit`, so the registry finalizer is attached).
- **Verify:** `status.txt`, `execution_report.json` nodes complete, `registry_finalizer.json`, re-plan shows `reuse`.
- **Common failures:** dirty checkout; existing run dir; `failed_verification`; OOM on subject_shape (needs 32 × 2 GB); finalizer pending after main-job failure (kill it).

**3. `chaser-analytics-run`**
- **Use when:** running per-recording chaser modules over a set of chaser Zarrs.
- **Prereqs:** core movement inputs (or let `movement` run); imported stimulus; protocol profile; preset; explicit `--speed-level`.
- **Command:** `scripts/submit_chaser_analytics_bsub.sh --zarr-list L --preset P --speed-level S --run-id ID --palette-repo <deploy> [--dry-run first]`
- **Verify:** `status/*.json` all complete; component receipts; finalizer report.
- **Common failures:** one failed element blocks the finalizer; run-name collisions on re-run; missing normalized chaser metadata in registry mode.

**4. `cohort-define-and-freeze`**
- **Use when:** defining a cohort from the registry.
- **Commands:** `PYTHONPATH=src scripts/py -m fisheye.cohorts plan|coverage|freeze --registry <canonical> --spec <yaml> ...`
- **Verify:** `frozen_cohort_manifest.json` hash; `fisheye.cohorts validate --check-hash`.
- **Common failures:** blockers for missing DPF/strain; multiple latest stimulus runs. Backfill is a separate approved maintenance action.

**5. `cohort-release`**
- **Use when:** producing the full chaser deliverable (analytics → collection → export + statistics → report).
- **Prereqs:** frozen spec; chaser authority manifest exactly matching the cohort (currently hand-built); `--speed-level`; clean checkouts at the same commit.
- **Command:** `scripts/submit_cohort_release_bsub.sh --spec ... --release-id ... --chaser-authority-manifest ... --speed-level ...`, render first, then `--submit`.
- **Verify:** `release_submission.json` job ids, each stage's status/validation, export manifest, report check.
- **Common failures:** authority/cohort set mismatch; non-CHASER spec refused; existing release dir.
- Also document the stage-by-stage equivalents (W6 collection, W6 export, W7 report) since that is how it has actually been done.

**6. `analytics-export`** (W6 alone, plus collection manifest)
- **Use when:** re-exporting an existing cohort or adding tables.

**7. `export-derived-analytics`**
- **Use when:** running baseline strategy or training response from an existing export id.

**8. `composable-chaser-successors`**
- **Use when:** running the selector-ineligible provider-aware chaser suite on a frozen cohort task (W3), including the eye-gaze prerequisite prove/materialize/review sequence as an explicit human gate.

**9. `validated-behavior-export`**
- **Use when:** packaging validated-behavior bundles into a portable cohort Parquet dataset and optionally distributions, statistics, handoff, and email (W5). Mark the identity decision, handoff review and email as human gates.

**10. `analysis-status-check`**
- **Use when:** asking "what analysis exists for X / cohort Y?"
- **Tools:** the W1 planner in JSON mode, the status page / registry `recording_step_status_latest`, run-dir `status.txt` scan, `check_analytics_exports` / `resolve_analytics_export`.

Skip skills for grating, Megabouts and phototaxis until maintained workflows exist. A future `recording-analysis-autotrigger` skill depends on §5 items 1-5.

---

## 8. Mermaid nodes and edges

```mermaid
flowchart TD
  INT[intake.smk: import+register<br/>register.done.json]
  INF[inference: keypoints authority + subject-mask bundle<br/>+ arena geometry selection]
  STIM[stimulus import / normalized stimulus rows]
  PLAN[plan_analysis_workflow<br/>read-only zarr.json]
  DAG[submit_analysis_workflow_bsub: 1 LSF job<br/>tracks→track_kinematics→swim_bouts→viz→bout_kinematics<br/>subject_shape→eye_angles, tail_kinematics]
  TRX[Parquet trace exports<br/>kinematics_samples/activity/eye/tail]
  FIN1[registry_finalize job]
  CHA[submit_chaser_analytics_bsub: LSF array<br/>movement, epochs, distance, occupancy, epoch behavior,<br/>egocentric, eye→gaze, escape/freeze]
  FIN2[chaser registry_finalize job]
  RCP[chaser_component_receipt per recording]
  AUTH[chaser export authority set JSON]
  COH[fisheye.cohorts plan/coverage/freeze]
  COL[registry collection manifest job]
  EXP[analytics export + group statistics job]
  REP[cohort report: montages+publish+check]
  REL[submit_cohort_release_bsub]
  BSA[baseline strategy job]
  TRA[training response job]
  GAZEP[eye-gaze prerequisites prove/materialize]
  GAZER[gaze convention human review]
  BUN[validated recording behavior bundles + membership/bundle-set]
  SUC[composable chaser successors LSF array]
  VBE[validated-behavior cohort export array + finalizer]
  VBD[distributions / group statistics / renders]
  HND[handoff guide + notify email]
  APP[group analytics explorer / status page]

  INT -. planned: runner step 5 .-> INF
  INF -->|manual| PLAN
  STIM -->|manual prerequisite| CHA
  PLAN -->|manual| DAG
  DAG -->|automated in-job| TRX
  DAG -->|automated bsub -w done| FIN1
  INF -->|manual| CHA
  CHA -->|automated in-job: eye_angles via execute_analysis_workflow| DAG
  CHA -->|automated in-job| RCP
  CHA -->|automated bsub -w done array| FIN2
  RCP -->|manual hand-assembly, no CLI| AUTH
  COH -->|manual| REL
  AUTH -->|human-gated input| REL
  REL -->|automated submit| CHA
  CHA -->|automated bsub -w done| COL
  COL -->|automated bsub -w done| EXP
  EXP -->|automated bsub -w done| REP
  EXP -->|manual| BSA
  EXP -->|manual| TRA
  EXP -->|manual| APP
  INF -->|manual| GAZEP
  GAZEP -->|human-gated| GAZER
  GAZER -->|manual| BUN
  DAG -->|manual| BUN
  BUN -->|manual: frozen task| SUC
  BUN -->|human-gated: identity decision| VBE
  VBE -->|manual| VBD
  VBD -->|human-gated: reviewed guide, explicit email| HND
  FIN1 -.->|reads registry| APP
```

Edge classes:
- **automated:** in-job; `bsub -w done` inside one launcher; or release-submitted.
- **manual:** a person or agent runs the next launcher.
- **human-gated:** a scientific or identity decision, review, or email.
- **planned:** in the runner design only.

No edge is triggered by intake today.

---

## 9. Doc-vs-code contradictions and flags

1. `docs/analysis_workflow_dag.md:395` names `analysis_workflows.materializers.atomic_run_publisher`; the real module is `src/fisheye/shared/atomic_run_publisher.py`. The legacy direct CLIs used by the chaser `movement` step and the grating script do not use it (`docs/analysis_workflow_dag.md:402-403` claims operator CLIs do).
2. `docs/analysis_workflow_dag.md:327-329` (submit the printed `bsub_command` by hand) skips the registry finalizer, which only `--submit` attaches (`scripts/submit_analysis_workflow_bsub.sh:561`).
3. `docs/cohort_release_workflow.md` presents the release as one guarded command, but it requires a chaser authority manifest that no tool generates and that must name runs before the release's own analytics stage runs. The front end has never been used (no `palette_analytics/logs/releases`).
4. `docs/analysis_workflow_dag.md:12-17` says stimulus-specific profiles "can extend" the contract. None exists; stimulus_response, bout_classification and tail_posture_view builders are orphaned from any profile.
5. "Unified v2 = intake-only" is not enforced in any analysis, cohort or export code.
6. Registry finalizers (`registry_finalize.py:618`) write the shared SQLite from LSF nodes without the `shadow_publish` writer-host check that intake uses.
7. `submit_whole_recording_analysis_bsub.sh` is inference, not analysis (naming trap for skill authors).
8. Polarity differs between launchers: W1/W5/W6/W7/W9 render unless `--submit`; W2 submits unless `--dry-run`.
