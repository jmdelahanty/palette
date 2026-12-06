# Recording Analysis Pipeline Contract
<!-- contract-meta
version: 5
status: active
implementation: implemented
last_verified: 2026-12-06
-->

Purpose: define the canonical, operator-first contract for analysis processing per recording.

For the repo-wide current source-of-truth contract across detect, keypoints,
masks, registry, query, and operator surfaces, see
[current_pipeline_contract.md](current_pipeline_contract.md). This document is
the narrower import/detect/refine analysis pipeline contract.

Date anchored: 2026-02-09.

Related detection publication contract:
- `docs/detection_publication_contract.md`

## Current Intake Path

New recordings enter only through transfer-v2 delivery intake
(`scripts/py -m fisheye.intake`): `import-delivery` runs on LSF, organizes the
parent recordings, and calls `process_recording_import` in-process; it never
writes the registry. `register-delivery` then receipt-finalizes the imports on
the registry writer host. `fisheye.utils.run_citrus_session_import` is the LSF
compatibility entry point for `import-delivery`. A unified (v2) H5 is imported
with its finalization receipt into a sealed `analysis/stimulus_runs` reference
run; the metadata-only and overwrite stimulus modes are refused for it
(`unified_h5_has_no_metadata_only_import`). Unified v2 recordings are currently
intake-only in practice: the detect/refine stages below are not run on them, but
no code gate in those stages refuses them.

## Goals

- Keep stage responsibilities explicit and composable.
- Keep execution migration-safe and fail-closed on ambiguous inputs.
- Support single-recording and batch orchestration with consistent behavior.

## Canonical Stage Tools

- Stage 1 import tool:
  - Module: `fisheye.utils.import_recording_analysis`
  - Responsibility: validate the current-profile `recording_manifest.json`
    identity and context, ensure `*_analysis.zarr`, import video/acquisition
    metadata and the acquisition frame clock, import stimulus and
    subject/experiment-setup metadata when an H5/protocol source is available,
    import background products, then consolidate and write the immutable
    `palette.recording_import_receipt.v2` receipt.
  - Explicit non-goal: no detect or refine orchestration.
- Stage 2 dish-mask tuning/import:
  - Module: `fisheye.tune.mask_tuner` for operator tuning; acquisition-provided
    masks currently use the same compatibility attr surface. The approved
    target model preserves acquisition and Palette fits as separate immutable
    candidates, compares them, and materializes the compatibility attr only
    from an explicit selection. See
    [recording_bound_geometry_import_and_validation_design.md](recording_bound_geometry_import_and_validation_design.md).
  - Responsibility: populate or verify
    `analysis_metadata.attrs["dish_mask"]` before production detect/refine.
  - Recording-bound import status:
    - `fisheye.shared.recording_geometry` now verifies and normalizes exact
      Orange-folder and Citrus-H5 geometry into an immutable acquisition model.
    - The model distinguishes the physical rim from the outward producer gate
      and can bind only to the matching persisted Palette source-camera pixel
      frame.
    - The module itself is read-only.
      `fisheye.utils.publish_acquisition_geometry_candidates` publishes verified
      acquisition geometry as an immutable candidate-only `arena_geometry_runs`
      run; candidate publication never selects an operational mask or
      materializes the compatibility `dish_mask` attr.
  - Current behavior note:
    - raw detect can run without a dish mask, but `refine_detect` applies the
      dish-mask bbox-center gate only when this metadata exists and
      `--registered-gate-requirement` is `off` (the default); a non-`off`
      requirement instead joins an explicit `--registered-gate-run` keyed gate
      (reason `outside_registered_detection_gate`).
    - adding/changing the dish mask after refinement means detect-quality and
      refined-detect outputs for that run should normally be regenerated. A
      finalized clipped collection may instead retain its selected rowset only
      after the read-only post-hoc equivalence audit described below proves
      that the gate would remove zero selected instances.
- Stage 3 detect tool:
  - Canonical module: `fisheye.utils.run_detect_with_registry_model`.
  - Responsibility: resolve a registered model and its digest, construct and
    validate a disposable candidate on node-local scratch, then atomically
    publish and activate one detect run in the analysis Zarr.
  - Internal numerical writer: `fisheye.detection.detect_yolo`; this is not an
    operator-facing canonical publication path.
- Stage 4 detect-quality tool (required before refine for production):
  - Module: `fisheye.refinement.detect_quality`
  - Responsibility: append one raw-detect quality report under the selected
    detect run with `quality_flags` and `detection_quality_labels`.
  - Current behavior note:
    - blob/traditional detect writes a nonselector detection artifact and skips
      canonical detect-quality publication; it is not a normal source-camera
      detect run.
    - YOLO detect path requires explicit `detect_quality` stage invocation.
- Stage 5 refine tool:
  - Module: `fisheye.refinement.refine_detect`
  - Responsibility: consume raw-detect quality labels, filter raw detections,
    and append sparse curated refined detect outputs; keep raw detect
    immutable.
  - Current behavior note:
    - when `analysis_metadata.attrs["dish_mask"]` exists, outside-dish
      candidates are filtered from curated instances but retained in
      `source_detections` with reason `outside_dish_mask`.
    - interpolation is disabled in the normal sparse-first refined-detect path.
- Stage 6 registry tool:
  - Module: `fisheye.registry.shadow_publish.shadow_synchronize_recording_import`
    (`Registry.synchronize_recording_import`)
  - Responsibility: receipt-finalize a new current-profile import or refresh
    registry metadata for an already receipt-bound archive; `Registry.scan_zarr`
    remains for unprofiled compatibility archives.

### Post-hoc dish-mask equivalence audit

`fisheye.utils.audit_clipped_dish_mask_equivalence` is the narrow recovery path
for a finalized clipped refined-detection collection whose dish mask was added
after refinement. It follows `refined_detect_runs.latest_collection_path`,
requires an explicitly complete modern refined run for every selected member,
and streams `instances/bbox_norm_coords`, `instances/frame_indices`, and
`instances/instance_key` without materializing the full collection in RAM. The
geometry test is the same normalized bbox-center gate used by `refine_detect`.
Both use the versioned `palette.dish_mask_boundary_tolerance.v1` contract. The
default boundary expansion is 0.5 mm, converted using camera-space
`pixels_per_mm_camera` and the full source-frame dimensions; it is not baked
into or allowed to mutate the fitted dish geometry. A positive physical
tolerance fails closed when calibration or full-frame geometry is absent.
Explicit calibration overrides are allowed for recovery audits but must be
recorded as such in the receipt/run provenance.

For a video-only recording whose camera scale is recoverable only from
cross-session evidence, the registry may carry a provisional calibration in
the `calibration` row of `recording_step_status`. The protected inference
contract is `palette.inferred_camera_calibration.v1`, with method beginning
`inferred_`, source beginning `operator_approved_`,
`authority = provisional_inference`, and
`authoritative_h5_for_target = false`. Registry reconciliation preserves that
row while neither `analysis/calibration` nor legacy `calibration` contains a
positive camera scale. A subsequently stored Zarr camera scale supersedes the
registry-only inference automatically and appends the transition to status
history. This does not change `experiment_context_status`: a video-only
recording without an H5 remains `absent`.

An audit with zero outside-mask selected rows establishes equivalence only for
the selected refined instance rowset. It permits retaining downstream artifacts
that are exactly keyed to that rowset. It does not change the original run's
provenance, claim that the gate originally ran, or attest the full
`source_detections` decision/reason surface. A nonzero result requires a new
mask-aware refinement followed by `instance_key`-based downstream
reconciliation.

The JSON receipt and the required outside-row Parquet (empty when no selected
row is outside) are evidence outside the
analysis Zarr. The Parquet is a sparse exception list, not a lineage authority:
canonical `instance_key` arrays remain in Zarr beside the detection, keypoint,
and mask data. The auditor also fails closed on missing or duplicate modern
keys, incomplete selected runs, an unresolved dish mask, and an inconsistent
collection manifest.

## Canonical Orchestrators

- Batch import-only orchestrator:
  - Module: `fisheye.utils.import_organized_recordings_analysis`
  - Behavior: resolve already organized recording directories, then run
    `process_recording_import` per recording.
  - Registry behavior: if `--registry` is provided, receipt-finalize successful
    imports and refresh already receipt-bound skipped analysis zarrs in that
    registry before reporting the
    item as complete. Registry-sync failure is a batch failure, not plain
    success.
  - Explicit non-goal: no detect, refine, or keypoints orchestration.
- Single recording orchestrator:
  - Module: `fisheye.utils.run_recording_analysis_pipeline`
  - Required execution order:
    1. import (`process_recording_import`), or verified sealed replay of an
       existing receipt-bound import
    2. dish-mask tune/import/verify before production detect/refine (operator
       step; this wrapper neither runs nor checks it)
    3. registry-resolved detect (`run_detect_registry_model`) using node-local
       candidate construction and atomic canonical publication
    4. detect quality (`fisheye.refinement.detect_quality`; runs only when
       refine runs)
    5. refine (`run_refine_detect`, on by default; `--no-refine-detect` skips
       steps 4 and 5)
    6. keypoints / refine_keypoints (optional; refine_keypoints currently fails
       closed)
    7. register (`--register`; required for current-profile sources: the import
       is receipt-finalized right after import and refreshed at the end)
- Batch orchestrator:
  - Module: `fisheye.utils.import_recordings_analysis`
  - Behavior: resolve many recording plans, then run the full
    single-recording analysis pipeline per plan.
  - Naming warning: despite `import_` in the module name, `--apply` is not
    import-only; it proceeds into detect/refine unless those pipeline options
    are changed. Use `import_organized_recordings_analysis` when the desired
    action is only creating/importing analysis archives.

## Stage Order Invariant

The required order is:

1. `import_recording_analysis`
2. dish-mask tune/import/verify
3. detect
4. `detect_quality`
5. refine (optional)
6. register (required for current-profile source recordings)

Rationale: refine should consume explicit quality labels, not inferred "all clean"
fallbacks. Detect/refine should also run against an archive that already has
analysis purpose, imported metadata context, and the dish-mask geometry needed
for outside-dish gating.

## Recording-Only Mode

Some recordings have a camera video but no experiment/H5/protocol source. These
recordings are valid inputs for experiment-agnostic processing, but they are not
valid inputs for stimulus-aligned analyses.

`recording-only` means "no experiment/stimulus context is required"; it does
not mean the archive is limited to raw video metadata. A recording-only analysis
archive can still accumulate the normal non-stimulus Palette datasets:
detections, refined detection instances, crops, keypoints, refined keypoints,
raw segmentation/probability outputs, refined subject masks, subject shape,
track kinematics, swim-bout runs, bout-kinematics runs, and non-stimulus
exports/visualizations. The optional boundary is stimulus context and the
analysis families that require it.

Supported entry points:

- Single recording:
  - `scripts/py -m fisheye.utils.import_recording_analysis --recording-only ...`
  - `scripts/py -m fisheye.utils.run_recording_analysis_pipeline --recording-only ...`
- Batch:
  - `scripts/py -m fisheye.utils.import_organized_recordings_analysis --recording-only ...`
  - `scripts/py -m fisheye.utils.import_recordings_analysis --recording-only ...`
  - Equivalent explicit form: `--no-import-stimulus`

For recordings whose H5 coordinate surfaces predate the canonical array-level
identity contract, the import-only entry points also accept
`--stimulus-metadata-and-calibration-only`. This preserves events, protocol step
timing, and selected calibration while explicitly omitting uncontracted tracking
coordinates; it is not a positional compatibility mode.

Behavior:

- An H5 (`raw/*.h5`, or the manifest-declared `h5_relative_path` for
  rolling-clip recordings) is required by default and whenever stimulus import
  is enabled. A sealed transfer-v2 recording's H5 must be a unified H5 with a
  finalization receipt (`legacy_h5_refused_for_transfer_v2`,
  `unified_h5_requires_finalization_receipt`).
- `--recording-only` disables stimulus import and allows the planner to resolve
  an archive without an H5; a current-profile `recording_manifest.json` and its
  declared video source are still required.
- Recording-only archives are marked at the root with:
  - `session_uuid`, `recording_id`, `recording_name`, `recording_path`
  - `recording_type`, `recording_subtype`, `behavior_mode` copied from the
    validated `recording_manifest.json` context (required there; the importer
    has no default)
  - `artifact_schema_id = "recording_analysis_v1"`
  - `experiment_context_status = "absent"`
  - `experiment_context_source = "none"`
  - `stimulus_runs_available = false`
- If an H5 is available, import keeps `experiment_context_status = "present"`
  and records `source_h5` / `source_h5_path`.
- Video-only training archives created with
  `fisheye.utils.intake_video_only_recording` use the same experiment-context
  fields with `artifact_schema_id = "video_only_v1"`.
- Registry scans are self-contained for these archives: when root attrs carry
  recording context, `Registry.scan_zarr` upserts a `recordings` row and exposes
  `experiment_context_status`, `experiment_context_source`, and
  `stimulus_runs_available` through `dataset_context_current`.

Valid downstream stages without experiment context:

- detect, detect-quality, refined detect
- crop, keypoints, refined keypoints
- masks, refined masks, subject shape
- track kinematics, swim-bout detection, bout kinematics
- detection coverage and whole-recording movement/bout exports

Readers, notebooks, and GUI tools should treat the following groups as optional
on recording-only archives and disable the corresponding UI panels or analysis
selectors rather than failing archive load:

- `analysis/stimulus_runs`
- `analysis/stimulus_response_runs`
- stimulus-aligned visualization artifacts

Other analysis families remain optional in the ordinary staged-processing sense:
they may be absent until produced, but their absence does not imply that the
archive is "video only" or ineligible for later detections, pose, segmentation,
or kinematics.

Invalid or non-meaningful without experiment context:

- stimulus-response analyses (`analysis/stimulus_response_runs`)
- OMR/concentric-grating/looming metrics
- step-level protocol summaries
- stimulus-aligned cross-recording exports

Do not synthesize fake stimulus runs for recording-only archives. If a no-stimulus
baseline needs step-like annotations, import a real protocol/stimulus context or
write a separate explicitly named baseline annotation run with its own
provenance.

## Detect Quality Guardrails (Best Practice)

- Always run `detect_quality` after each new detect run and before refine.
- `refine_detect` fails closed when the source detect run has no usable quality
  report unless `--allow-missing-quality` is passed explicitly; it never
  auto-runs `detect_quality`. The pipeline wrappers run `detect_quality` before
  every refine.
- Treat `detect_quality` as a raw artifact-labeling stage, not as the refined
  review/approval stage.
- Treat quality as stale when detect run identity changes:
  - mismatch between `refined_detect_runs/<run>.attrs["source_detect_run"]` and
    the detect run you intend to refine.
  - missing `quality_reports.attrs["latest"]` for that detect run.
- Persist quality threshold provenance (`jump_threshold`,
  `blip_gap_threshold`) in quality report attrs for reproducibility.
- Prefer scaled thresholds for cross-resolution consistency:
  - `--threshold-mode scaled --threshold 100 --threshold-reference-width 640`
  - Interpreted as "100 px at 640px width", scaled per recording resolution.
- Log and surface the quality run ID used by refine (`source_quality_run`).
- For batch workflows, continue per-recording on failure, but classify failures
  as `failed_step=detect_quality` when this stage fails (logged as a
  `recording_failed` event with `step=detect_quality`).

## Failure Semantics

- Input resolution is fail-closed for ambiguous single-recording inputs:
  - multiple `cams/*.mp4` without explicit `--video`, unless
    `recording_manifest.json` `video_streams.streams.full.video` names one of
    them (the batch orchestrator always refuses multiple videos)
  - multiple `raw/*.h5` without explicit `--h5`
  - missing `raw/*.h5` when stimulus import is enabled
- Input resolution permits missing H5 only in recording-only / no-stimulus
  mode. In that mode the pipeline must not run stimulus import.
- Single-recording orchestrator:
  - stop immediately on first failed stage
  - return non-zero
  - report `failed_step` and `returncode` where available
  - block recorded preflight failures/errors, including optional components
    and tooling, even if a summary says pass; no override exists
  - require current source identity and video/acquisition metadata; no automatic
    legacy writer path or `--no-import-video-metadata` option exists
- Batch orchestrator:
  - continue to next recording when one recording fails
  - summarize `ok/failed/skipped/missing`
  - recordings with blocking manifest preflight failures are planned as `missing`
  - applied batches return non-zero for any failed/missing recording or an empty
    requested set; explicit organizer logs never fall back to directory discovery
  - Citrus transfer-v2 deliveries are imported only through `fisheye.intake`
    (`import-delivery`, then `register-delivery` on the registry writer host);
    `run_citrus_session_import` is a compatibility wrapper that never writes the
    registry. Completion is judged by `probe-import`/`probe-register` from
    durable evidence; plan rows are not success evidence

## Idempotency and Data Safety

- Import stage:
  - an existing directory is not proof of a supported or complete archive;
    partial current-profile imports may resume only with matching source identity
  - sealed imports are immutable; reuse requires a live receipt-bound source and
    acquisition check, source-clock verification when applicable, canonical crop
    validation when applicable, and current consolidated publication metadata
  - stimulus import defaults to skip when runs already exist unless `--stimulus-always`
- Detect stage:
  - append-only detect runs; existing runs remain immutable
  - candidate construction and validation occur on node-local scratch
  - canonical installation is atomic; selectors change only after the
    published run passes validation
- Detect-quality stage:
  - append-only quality reports under detect runs; existing quality reports
    remain immutable
- Refine stage:
  - append-only refined runs/manual groups; source detect runs remain immutable
- Registry stage:
  - rescan updates registry view of the archive path/metadata; does not require destructive rewrites
  - import-only organized workflows treat `--registry` sync failure as a
    recording failure, not a successful import with stale registry state

## Model Resolution Contract

- Canonical recording pipelines always use `run_detect_with_registry_model`.
  The resolver targets `task=detect`, and the registered model SHA-256 and
  resolution provenance are written on the detect run before atomic
  publication.
- Explicit models may be used for detached artifacts or standalone outputs,
  but cannot publish into a canonical recording archive.

## Logging Contract

- Batch pipeline writes JSONL logs unless `--no-log`.
- Expected high-level events:
  - `run_start`, `recording_plan`, `recording_start`
  - stage events (`video_metadata_imported`, `stimulus_result`; import-only
    batch: `registry_sync_ok`, `registry_sync_failed`; full batch:
    `detect_result`, `detect_quality_result`, `refine_result`,
    `keypoints_result`, `refine_keypoints_result`)
  - terminal events (`recording_ok`, `recording_failed`, `recording_skipped`, `run_end`)

## Operator Runbook (Current)

- Single recording dry-run:
  - `scripts/py -m fisheye.utils.run_recording_analysis_pipeline --recording-dir "$REC" --dry-run`
- Dish-mask tune/verify after import and before production detect/refine:
  - `scripts/py -m fisheye.tune.mask_tuner "$ANALYSIS_ZARR" --registry "$PALETTE_REGISTRY_PATH"`
  - The save always writes `analysis_metadata.attrs["dish_mask"]`; `--registry`
    additionally upserts `recording_step_status.dish_mask=ok` for the matching
    dataset. Without `--registry`, the next registry maintenance/backfill pass
    can discover the Zarr attr.
  - To step through registry datasets that are still missing masks:
    `scripts/py -m fisheye.tune.mask_tuner --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite --path-contains GoodCopBadCop --missing-only`
  - Add `--list-only` to print the selected zarrs without opening the GUI.
    When splitting this command across lines, put each trailing `\` at the end
    of the continued line; a standalone `\` line does not continue the previous
    command.
- New recordings (transfer-v2 deliveries only):
  - `scripts/py -m fisheye.intake import-delivery <snapshot_sha> --run-dir <new dir>`
    (LSF; never writes the registry), then on the registry writer host
    `scripts/py -m fisheye.intake register-delivery <snapshot_sha> --config <registrar config>`
- Import-only apply for an already organized recording (operator recovery, on
  the registry writer host):
  - `scripts/py -m fisheye.utils.import_organized_recordings_analysis "$RECORDING_DIR" --registry "$PALETTE_REGISTRY_PATH" --apply`
  - This creates/updates analysis zarrs and keeps registry-backed review lists
    current without running inference.
- Single recording apply with registry model + register:
  - `scripts/py -m fisheye.utils.run_recording_analysis_pipeline --recording-dir "$REC" --registry "$PALETTE_REGISTRY_PATH" --register --apply`
  - The wrapper runs detect quality immediately after successful detection
    whenever refine_detect is enabled (the default; `--no-refine-detect` skips
    both); use the standalone quality command only for an intentional
    stage-only rerun.
- Batch apply:
  - `scripts/py -m fisheye.utils.import_recordings_analysis "$PALETTE_RECORDINGS_ROOT" --recursive --registry "$PALETTE_REGISTRY_PATH" --register --apply`
- Batch detect-quality stage (when needed separately):
  - `scripts/py -m fisheye.utils.detect_quality_batch "$PALETTE_RECORDINGS_ROOT" --recursive --apply`

## Out of Scope (Current Contract)

- Multi-camera recordings in one recording directory are fail-closed in this workflow.
- 3D/multi-view analysis layout is tracked separately in `docs/multicamera_3d_analysis_todo.md`.
