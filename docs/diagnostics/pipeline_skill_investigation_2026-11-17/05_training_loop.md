# 05: Model-improvement side loop (review → train → export → promote → inference)

The loop covers review, acceptance, training-data export, training, evaluation, ONNX/TRT export, promotion, and how inference picks a model.

- **Snapshot read:** `origin/main` @ 8d5d7809 at
  `/tmp/claude-64406/-home-delahantyj-hhmi-org-gitrepos-palette/b6cc36b3-867d-43b3-b4a8-a0396c53b6dc/scratchpad/palette-main`.
  All paths below are relative to that root.
- **Legend:** **[V]** means verified in code at file:line. **[I]** means inferred. **[R]** means observed in the live registry through a read-only
  SQLite query (`mode=ro`) of `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite` on 2026-11-17.
- **What I did:** nothing was written, and no jobs or servers were touched. The detect, pose and subject-mask/labeling traces came from three read-only
  sub-investigations. I spot-checked their highest-impact claims against the code (auto-approve on promotion, swallowed registry errors, last-epoch
  metrics); all three held up.

---

## 0. Headline findings (read these first)

1. **"Promotion" does not choose the model inference uses.**
   - `fisheye.utils.promote_registered_model` relocates a successful run into the canonical package tree, writes a v2 canonical ONNX manifest,
     and rebinds registry paths.
   - It records `selector_activation: False` (`src/fisheye/utils/promote_registered_model.py:271,417`).
   - The doc says this outright: "there is no separate promoted-model column … activation remains a later decision"
     (`docs/registered_pose_model_package_promotion.md:33-37`).
2. **Inference model choice is one of two mechanisms. Neither looks at promotion.**
   - **(a) Ranked auto-resolution.** It scores every `status='success'` training run of the task by how similar its training-set source context is to
     the target recording (rig, arena, camera, protocol, …). Ties break on newest `created_utc`
     (`src/fisheye/registry/model_resolution.py:15-28,411-493`).
   - **(b) Exact pin.** `--model-set-id` and `--model-run-id` are passed explicitly. The model must still be `status=success`, and its sha256 is verified
     (`src/fisheye/cluster/clipped_inference.py:457-500`, `src/fisheye/cluster/keypoints/common.py:396-462`,
     `src/fisheye/cluster/whole_recording_analysis.py:1214-1215`).
   - Subject masks rank by best validation metric instead (`model_resolution.py:609-612`).
3. **Training writes `status='success'` as soon as training finishes, with no metric gate.**
   - Code: `train_detection.py:2106`, `train_pose.py:2431`, `segmentation/train_unet_subject_masks.py:1200`. `register_training_run` defaults to
     `--status success` (`utils/register_training_run.py:60`).
   - **Consequence:** on any path that uses ranked resolution, a freshly finished run becomes eligible immediately. With equal scores it silently wins
     on recency. This is an implicit, ungated activation. **[V/I]**
4. **No step in the loop has an LSF launcher for training.** Detect, pose and U-Net training all run on the workstation GPU (`/nvme1`), usually in tmux.
   LSF is used only for training-zarr import, review-surface bootstrap, review proxy videos and refined-mask promotion. **[V]**
5. **No step evaluates a model against held-out data.**
   - The only metrics are Ultralytics/U-Net per-epoch validation on the export split.
   - Detect records P/R/mAP from the **last** row of `results.csv` while registering `best.pt` (`train_detection.py:2005-2011`). **[V]**
6. **Nothing connects intake to this loop.** `src/fisheye/flow/` (intake runner) has no training or review references. Every edge of the loop is
   launched by a human. **[V]**
7. **Realtime rig.**
   - Orange (the acquisition software, outside this repo) builds TensorRT engines from Palette's promoted package. The canonical ONNX manifest is
     the hand-off (`src/fisheye/shared/canonical_onnx_model_manifest.py:1-17`).
   - Engines come back as `model_deployment_artifacts` rows with status `candidate`.
   - **[R]** There are four such rows: pose_head_192 A16 and A6000 fp16, and detect v004 A16 fp16 and int8. All are `candidate`. None is
     `preferred` or `validated`.

---

## 1. The loop as it runs today

### 1.0 Shared front end: getting reviewable training zarrs

| Step | Command | Host | Output |
|---|---|---|---|
| Import sampled training zarrs | `scripts/submit_import_recordings_training_bsub.sh … --submit` → `fisheye.utils.import_recordings_training` (PyNvVC luma, `TARGET_SAMPLED_FRAMES=200`, `:8`) | LSF `gpu_l4` array `import_training[1-N]%4`. Dry unless `--submit`. | `<rec>/zarr/<rec>[_id]_training.zarr`, registered with `zarr_use=training` |
| Bootstrap review surfaces | `scripts/submit_training_review_bootstrap_bsub.sh … --submit` → `fisheye.utils.bootstrap_training_review_surfaces` | LSF `gpu_l4` | keypoints, refined keypoints, subject masks (registry-resolved U-Net via `--resolve-model-from-registry`, `bootstrap_training_review_surfaces.py:143,171`), and a refined subject-mask run. Logs under `<rec>/logs/training_review_bootstrap/<run-id>` |
| Review proxy videos (detect video review) | `scripts/submit_review_proxy_videos_bsub.sh` (one job), or `_sharded_bsub.sh` (shard array plus finalizer writing `manifest.json`) | LSF `gpu_l4` | `<rec>/derived/review_proxy/video_detect/<id>/` h264 MP4s |
| Labeling server | `scripts/start_labeling_web.sh` (or `start_labeling_web_for_user.sh USER PORT`, or `labeling_web_fixed_roster.sh start`) → `scripts/py -m fisheye.labeling.web --store ~/.palette/labeling_work.sqlite serve --host 127.0.0.1 --port 8795 …` | Workstation (`delahantyj-ws1`). Loopback only; labelers connect through `tunnel_labeling_web.sh`. | URLs printed after a 2 s liveness check |
| Generate web tasks | `scripts/py -m fisheye.labeling.web generate-keypoint-tasks \| generate-detect-training-tasks \| generate-detect-analysis-tasks [--editable --promote-training-zarr auto] \| generate-subject-mask-tasks` (`labeling/web.py:7321-7441`) | Workstation | Rows in the labeling store. Tasks are only created for recordings with an **active assignment** (`labeling/task_generation.py:141-170`). |

### 1.1 Detect (YOLO bbox)

1. **Select for review (human).** There are four entry points, all [V]:
   - **Batch reviewer:** `fisheye.utils.review_detect_batch --registry R --reviewer X [--state-file F --resume]`.
     - Its queue is training zarrs whose latest detect-review row is not approved (`review_detect_batch.py:196-228,284-300`).
     - It opens `fisheye.tune.detect_review` per zarr. Frames with zero detections are shown by default (`tune/detect_review.py:1404-1415`).
   - **Web:** `generate-detect-training-tasks` skips zarrs that lack `refined_detect_runs` or `images_ds`, and skips approved zarrs
     (`task_generation.py:357-366`).
   - **Video review of analysis zarrs:** `fisheye.tune.video_detect_review_web [--edit] [--promote-training-zarr …]`.
   - **Crimson:** `scripts/review_zarrs_with_crimson.sh --list FILE` only loops `redgui --zarr`. Acceptance is expected to happen inside Crimson
     through `accept_detect_review` [I].
2. **Accept (human decision, code-gated).**
   - Command: `fisheye.utils.accept_detect_review <zarr> --state approved --method manual --intended-use training --reviewer X --strict [--registry R]`.
   - Approval goes through `palette approve(stage=refined_detect)` and raises unless the result is `ok` (`accept_detect_review.py:30-58,537-548`).
   - Approved training zarrs also get `detection_profile_runs/<run>` and a registry sync (`:558-581`).
   - The UI and web backends refuse to write status if that approval fails (`detect_review.py:1455-1500`, `detect_review_backend.py:1154-1184`).
   - **Analysis→training promotion:**
     - Command: `fisheye.utils.promote_analysis_detect_to_training <analysis_zarr> [training_zarr] --frames … --apply`. It is dry-run by default.
     - Web saves on `detect_analysis` tasks can promote automatically when tasks were generated with `--promote-training-zarr`
       (`labeling/web.py:755-790`). A retry endpoint exists (`labeling/web_promotion_retry.py`).
     - **It auto-writes `detect_review_status={approved, method:"promotion"}` on the training run if none exists**
       (`tune/detect_training_promotion_backend.py:1004-1011`) and calls `approve()` (`:1044`). So a human edit in analysis review becomes
       training-approved with no separate sign-off. [V]
3. **Export training data (mechanical).**
   - Command:
     ```
     fisheye.utils.run_detect_training_pipeline --registry R --source-type refined --input-format gray \
       --require-review-state approved --require-review-intended-use training \
       --build-dataset --merge-out-zarr --merge-out-dir … [--train …]
     ```
   - What it does: preflight via `fisheye.diagnostics.prepare_detect_training`, then the data card, then
     `export_detect_training_zarr --manifest M --merge` (`run_detect_training_pipeline.py:688-739`).
   - The always-on gate is that a zarr is skipped unless `detect_review_status==approved` (`diagnostics/prepare_detect_training.py:894,1100-1116`).
   - The SQL gate on `refined_detect_review_current` runs **only** when a `--require-*` flag is passed (`run_detect_training_pipeline.py:389-392,573-636`).
   - Output: `<root>/<set_id>/zarr/<set_id>_merged.zarr` plus manifest, yaml, summary and invocation files. Root resolution: `--merge-out-dir`, else
     `$PALETTE_TRAINING_DATASETS_ROOT`, else `/nvme1/training/datasets` (`prepare_detect_training_from_registry.py:42-49`).
   - Validation runs by default (`export_detect_training_zarr.py:2758`). The frame-supervision plan fails closed on unresolved or contradictory
     frames (`shared/zarr/detection_frame_supervision.py:224-266`).
   - `prepare_detect_training_from_registry` is prepare-only now. It refuses `--train/--export-*` (`:216-268`).
4. **Train (mechanical, workstation GPU).**
   - Command:
     ```
     fisheye.training.train_detection CONFIG.yaml --manifest M --set-id S --registry R --project P --run-name N --export-trt --trt-precision fp16
     ```
     Args are at `train_detection.py:2118-2251`.
   - Output: `/nvme1/models/detect/<set>/<run>/` (`training/training_naming_shared.py:39-66`).
   - Registry lifecycle: `training_runs` moves `in_progress` → `success`. Registry write errors are **swallowed with a warning**
     (`training/training_run_shared.py:121-122`).
5. **Evaluate.** No step exists (see Headline 5).
6. **Export.**
   - `--export-trt` implies ONNX. It writes `exports/onnx/<run>.onnx(.manifest.json)` and `exports/tensorrt/<run>_fp16.engine(.tensorrt.manifest.json)`
     via `training/onnx_to_tensorrt.py` → trtexec at `/usr/local/TensorRT-10.0.1.6/bin/trtexec` (`onnx_to_tensorrt.py:12`).
   - NMS is baked in with topk=1 by default (`train_detection.py:1308`).
   - A TRT failure is non-fatal (`:1465`).
   - Standalone re-export: `fisheye.training.export_detection <run_dir> --export-trt --log-registry --registry R`.
7. **Promote.**
   - Command:
     ```
     fisheye.utils.promote_registered_model --task detect --registry R --model-run-id RUN --destination-model-root /groups/johnson/johnsonlab/jeremy/models \
       --dry-run | --apply --registry-backup-receipt RECEIPT
     ```
   - **[R]** Only `detect_all_available_detect_training_v004_yolo11n_trt_20260520` carries `canonical_package_promotion`.
8. **Inference picks it up.** See §4.

### 1.2 Pose / keypoints (YOLO pose)

1. **Select for review (human).**
   - **Desktop:** `fisheye.tune.keypoint_review <zarr> --manual …`. The default queue is rows where `refined_success` is False
     (`tune/keypoint_failure_review.py:258-268`).
   - **Batch:** `fisheye.utils.review_keypoints_batch` (`:722-870`).
   - **Web:** `generate-keypoint-tasks` covers training zarrs that have `refined_keypoints_runs` and `crop_runs` and are not yet approved
     (`task_generation.py:252-323`). Its default filter is `failed`.
   - Browser edits are checkpointed, then applied under an archive lock (`labeling/web_keypoint_checkpoint_apply.py:183-215`).
2. **Accept.**
   - Web approval calls `palette approve(stage=refined_keypoints)`. On failure, no status is written (`tune/keypoint_review_backend.py:1616-1720`).
   - **Mechanical alternative:** `fisheye.utils.auto_keypoint_review` applies policy `keypoint_auto_review_v1`. Approval requires 0 remaining failures,
     success rate 1.0, and ≥0.999 usable/conf/geometry rates (`auto_keypoint_review.py:17-26,460-508`).
   - The CLIs `accept_keypoint_review` and `set_keypoint_review_status` write attrs only and **do not touch the registry**. Afterwards you must run
     `fisheye.registry.maintenance --refresh-keypoint-quality`, or the preflight sees stale state [I].
3. **Export (mechanical).**
   - `fisheye.utils.prepare_keypoint_training_from_registry --registry R --input-format gray --require-review-state approved --require-review-intended-use training --min-usable-keypoints-rate 0.70 --set-name S --out-config Y --out-manifest M --register`
     (`:1189-1316`, per-dataset rejections `:1503-1545`).
   - Then `fisheye.utils.export_keypoint_training_zarr --manifest M --merge --out-zarr Z [--split-unit leakage_group] [--immutable-publication --scratch-root …]`
     (`:5676-5870`).
   - The v3 route adds `compose_task_keypoint_training_manifest`.
   - The 192-px head-crop route uses `fisheye.training.materialize_pose_head_crops`, which is selector-ineligible.
4. **Train (workstation GPU).**
   - Command: `fisheye.training.train_pose CONFIG --manifest M --set-id S --registry R [--export-onnx --onnx-opset 17 --onnx-batch 1]`
     (`train_pose.py:2444-2567`). `train_keypoints` is an alias.
   - Output: `/nvme1/models/pose/<set>/<run>/`.
   - Completion evidence: `weights/best.pt`, `results.csv`, `pose_training_runtime_receipt.json` (v2) and the training report. Registry status
     becomes success.
   - **One-shot wrapper:** `fisheye.utils.run_keypoint_training_pipeline`. It does **not** pass `--split-unit/--roi-transform/--immutable-publication`
     (`:610-630`), so v3 sets need direct calls.
   - **The current promoted model was produced off-path:** `experimental_training/run_yolo11n_pose_100e.sh` hard-codes a `/tmp` checkout, a personal
     GPU env, and `--no-log-registry`. It then runs `finalize_pose_onnx.py`, which checks the epoch count, hashes, the ONNX checker, and ORT-vs-torch
     agreement within 1e-3 (`:37-195`). Registration happened separately [I].
5. **Evaluate.** No CLI exists. The v3 doc's "train and evaluate a candidate" item is unchecked (`docs/task_specific_merged_keypoint_training_v3_20260807.md:90`).
6. **Promote + package.**
   - Promote (pose wrapper):
     ```
     fisheye.utils.promote_registered_pose_model --registry R --model-run-id RUN --destination-model-root /groups/johnson/johnsonlab/jeremy/models \
       --training-manifest-relative-path … --training-report-relative-path … --model-stride N --apply --registry-backup-receipt RECEIPT
     ```
     This is copy mode: it copies from `/nvme1` into `/groups/.../models/pose/<set>/<run>/` and adds `pose_model_input_contract.json`.
   - Then `fisheye.utils.export_pose_deployment_bundle export --registry R --model-run-id RUN --destination NEW_DIR --apply`. It produces a 7-file
     acquisition bundle and writes no registry rows (`docs/pose_model_deployment_contract.md:17-55`).
   - **[R]** `pose_head_192_recovered_reviewed_v001_yolo11n_100e_20260915` is PROMOTED. Its package holds both
     `….canonical.manifest.json` (v1) and `….canonical.v2.manifest.json` (from `upgrade_canonical_onnx_manifest`).

### 1.3 Subject masks (U-Net; modern, not eye-mask)

1. **Select.**
   - No frame sampling happens at review time. Frames are fixed at training-zarr import (200 sampled frames).
   - The web task is one per (dataset, run, component), taken from the registry view `subject_mask_component_quality_latest` and skipping approved
     components (`task_generation.py:203-247,517-576`).
   - Desktop: `fisheye.tune.refined_subject_mask_review <zarr> --subject-run --refined-run --components …`. Batch: `fisheye.utils.review_subject_body_masks_batch --status missing`.
2. **Accept.**
   - Approval is per component. The run state is derived from the components. An approved, non-draft run calls
     `palette approve(stage=refined_subject_masks)` and is not saved if that fails (`refined_subject_mask_review.py:2425-2553`).
   - `editable_draft` runs need an explicit seal: `fisheye.utils.publish_reviewed_training_artifact_candidate --refined-subject-mask-run … --destination --scratch-root --created-by`.
   - Web Apply writes dense `masks_roi`, then QC, tail successor and registry refresh. Approval is refused while follow-ups or unapplied edits are
     pending (`labeling/web.py:2913-2945`).
   - Optional copy promotion to another zarr: `scripts/submit_refined_subject_mask_promotion_bsub.sh` (LSF `local`). Gates are at
     `promote_refined_subject_mask_run.py:377-424`.
3. **Export.**
   - `fisheye.utils.prepare_subject_mask_training_from_registry --require-review-state approved …`. Refined sources are rejected unless all components
     are approved (`:384-386`).
   - Then `export_subject_mask_training_zarr <srcs> <out> --source-stage-group refined_subject_masks_runs`.
   - **The default stage group is `subject_mask_runs` (raw model output), which has no approval gate** (`export_subject_mask_training_zarr.py:345-353,1503`).
4. **Train (workstation).**
   - Command: `fisheye.utils.run_subject_mask_training_pipeline --config --manifest --registry --export-merged --merge-out-zarr --subject-label-schema subject_v1_union --train`.
     It runs `fisheye.segmentation.train_unet_subject_masks`.
   - Output: `/nvme1/models/subject_masks/<set>/<run>/best_model.pt` plus summary/history JSON.
   - The wrapper does **not** run `validate_subject_mask_training_zarr` or `audit_subject_mask_training_sources`.
5. **Export / promote.** There is no ONNX or TRT step. Inference loads the torch `.pt`. There is no package-promotion step either: the
   **[R]** registered model path is already under `/groups/.../models/subject_masks/…` (copied manually [I]).
6. **Inference.** `infer_unet_subject_masks --resolve-model-from-registry` takes the highest `best_metric_value` among success rows in
   `subject_mask_training_models` with `coverage_class=dense_all_components` (`model_resolution.py:569-675`; `infer_unet_subject_masks.py:3281`).
   - **[R]** Exactly one candidate exists (`subject_masks_union_all_components_v001`, 0.947).

---

## 2. Step table (entry point / host / inputs / outputs / evidence)

| Step | Entry point | Host | Inputs (selection) | Outputs | Completion evidence |
|---|---|---|---|---|---|
| Import training zarr | `submit_import_recordings_training_bsub.sh --submit` | LSF gpu_l4 | recordings list | `_training.zarr` + registry dataset | LSF exit + registry row `zarr_use=training` |
| Bootstrap surfaces | `submit_training_review_bootstrap_bsub.sh --submit` | LSF gpu_l4 | one training zarr | keypoint/mask/refined runs | logs dir, run groups complete |
| Labeling server | `start_labeling_web.sh` | workstation | store sqlite + registry | HTTP 127.0.0.1:8795 | printed URLs; `list_labeling_web_servers.sh` |
| Task gen | `fisheye.labeling.web generate-*-tasks` | workstation | active assignments × registry views | store task rows | CLI counts |
| Review/edit | web UI / `fisheye.tune.*_review` | workstation (human) | task scope | dense edits, checkpoints, apply receipts | apply receipt not pending |
| Accept | web approve / `accept_detect_review` / `accept_keypoint_review` / `auto_keypoint_review` | workstation | reviewed run | `*_review_status` attrs + `authoritative_run` via `palette approve` | `approve()` returns ok; registry quality views |
| Export dataset | `run_detect_training_pipeline --build-dataset` / `prepare_keypoint_training_from_registry` + `export_keypoint_training_zarr --merge` / `prepare_subject_mask_training_from_registry` + `export_subject_mask_training_zarr` | workstation (`/nvme1/training/datasets`) | registry rows filtered by review state, intended use, quality | `<set>_merged.zarr`, manifest, yaml, data card | validator "passed"; data card JSON; registry `training_sets` |
| Train | `train_detection` / `train_pose` / `train_unet_subject_masks` (or `run_*_training_pipeline --train`) | workstation GPU, tmux | config + manifest + set_id | `/nvme1/models/<task>/<set>/<run>/` | `best.pt`, `results.csv`, report YAML, `training_runs.status=success` |
| Export ONNX/TRT | `--export-onnx/--export-trt` in train; `export_detection`/`export_pose`; `onnx_to_tensorrt` | workstation (TRT 10.0.1.6 local) | run dir | `exports/onnx/*`, `exports/tensorrt/*` | `onnx_models`/`tensorrt_models` rows; manifests |
| Promote package | `promote_registered_model --task detect\|pose --apply --registry-backup-receipt` | workstation | registry rows for run | `/groups/.../models/<task>/<set>/<run>/` + canonical manifest + `model_package_publication.json` | `metadata_json.canonical_package_promotion`; `registry_integrity` |
| Pose acquisition bundle | `export_pose_deployment_bundle export --apply` / `validate` | workstation | promoted package | fresh 7-file dir | `<run>.canonical.manifest.json` installed last |
| Orange engine build | Orange (external) | rig / A16 | canonical manifest | TRT engine + manifest | engine manifest binds canonical manifest sha |
| Register engine | `register_model_deployment_artifact --deployment-runtime orange --target-hardware-class A16 --apply` | workstation | engine manifest | `model_deployment_artifacts` row (`candidate`) | row present |
| Inference use | cluster stages (pin or ranked) | LSF | registry `training_runs` | stage outputs with `model_resolution_*` provenance | run attrs record selected run/set/sha |

---

## 3. Human vs mechanical; enforced gates

**Inherently human.**
- Frame review and editing for all three tasks.
- The approve/reject decision. Exception: keypoints have an algorithmic auto-approve policy, and detect analysis→training promotion auto-approves.
- Choosing which training set to build, meaning the filters and set name.
- Deciding that a new model is better. Nothing evaluates it (Headline 5).
- Choosing which run to pin, or whether to let ranked resolution pick.
- Marking a deployment artifact `validated`/`preferred` after an Orange smoke/soak.

**Mechanical (chainable today with explicit arguments).**
- Import and bootstrap (LSF).
- Proxy video build.
- Task generation.
- Apply follow-ups (QC, tail successor, registry refresh; there is a background worker).
- Registry refresh.
- Export, validation, data card.
- Training.
- ONNX/TRT export.
- Promotion (it needs a registry backup receipt first: `scripts/backup_palette_registry.sh`).
- Pose bundle packaging.
- Deployment-artifact registration.

**Gates enforced in code.**
- `palette approve(stage=…)` must succeed before any review-approved status is written: detect, keypoint and subject-mask UIs and CLIs [V].
- Detect export skips any zarr that is not approved (`prepare_detect_training.py:1100-1116`). Keypoint export rejects on review state, intended use
  and usable-rate thresholds. Subject-mask export enforces all-components-approved, **for refined sources only**.
- Training needs a manifest whose `set_id` matches; detect needs a source_type match (unless `--allow-source-mismatch`).
- Promotion requires:
  - exactly one row in each of `training_runs`/`training_models`/`onnx_models`
  - status success
  - a consistent set_id
  - `weights/best.pt` naming
  - sha256 matches for model/metrics/onnx/manifest
  - no symlinks
  - a valid backup receipt with the registry unchanged since the backup
  - a fresh destination (or in-place mode that only adds files)
  
  (`promote_registered_model.py:116-193,280-282,423-463`).
- Pinned inference refuses a run that is not success or has no sha256 (`clipped_inference.py:484-500`; `keypoints/common.py:446-462`).
- Web: completion requires no unapplied checkpoints and a terminal component review state. Approval requires no pending Apply follow-ups.
- **Not a gate:** peer review flags are advisory (`labeling/peer_review.py:1-14`). Registry write failures during training only produce a warning.

---

## 4. How inference resolves "which model", and what promotion changes

- **Ranked mode** (`registry/model_resolution.py:load_candidates`):
  - Candidates are `training_runs ⋈ training_models ⋈ training_sets` with status success and a model path. Task is matched by `task_type`, with name
    heuristics as fallback.
  - Each candidate is scored by the weighted feature match between the target recording's profile (`load_target_profile`, `:272-330`) and its training
    set's source datasets (`FEATURE_WEIGHTS`, `:15-28`). Results are sorted by `(score, created_utc, run_id)` descending.
  - Users of ranked mode:
    - `run_detect_with_registry_model` (`--set-id` filter, `--require-unique` tie refusal, `:94-100,558-566`)
    - the detect plan in `scripts/submit_detect_artifact_quality_refine_bsub.sh` (`run_detections_batch --resolve-models`, `:176-196`)
    - `scripts/submit_keypoints_batches_bsub.sh` → `run_keypoints_with_registry_model`
    - `resolve_detect_model` and `resolve_latest_registered_model` (the latter picks the newest success run)
- **Pinned mode:**
  - Users: `whole_recording_analysis --model-set-id --model-run-id` (required), `scripts/submit_whole_recording_keypoints_bsub.sh` (required, plus
    `--model-input-contract`), and the clipped detection, subject-mask and keypoint inference paths.
  - It still goes through `load_candidates` and requires an exact match.
- **Subject masks:** ranked by `best_metric_value` over `subject_mask_training_models` (coverage class `dense_all_components`). Can be pinned with `--model-set-id/--model-run-id`.
- **Provenance:** every path writes `model_resolution_*` attrs and a provenance payload naming the selected run and its candidates
  (e.g. `infer_unet_subject_masks.py:3981-4011`, `detect_keypoints_yolo.py:2818-2826`, `run_detection_local_publish.py:527`).
- **What promotion changes:**
  - It rewrites `training_runs.model_path`, `training_models.model_path` and `onnx_models.path/manifest_path` to the canonical package location, and
    adds `canonical_package_promotion` metadata.
  - Ranked score and eligibility are unchanged; both depend only on status and training-set context.
  - The model bytes are identical, so pinned callers (who pin run_id, not path) keep working and get the new path.
  - Promotion is therefore **storage relocation plus a hand-off manifest, not activation**.
  - Activation is either "pin this run in the launch arguments" or "let ranked resolution pick". The second happens implicitly the moment any
    success run exists.
- **Realtime rig:**
  - Palette's canonical manifest (v2, `sha256:` tokens) is what Orange names in its TensorRT engine manifests
    (`canonical_onnx_model_manifest.py:1-17`).
  - Pose additionally uses `export_pose_deployment_bundle`: skeleton sidecar, input contract, and a v2 completion manifest.
  - Orange builds an engine on the target GPU (A16). Its evidence is registered back through `register_model_deployment_artifact`
    (`--deployment-runtime orange --target-hardware-class A16`; statuses candidate/validated/preferred/deprecated, `docs/model_export_registry.md:85-129`).
  - Citrus is expected to record the loaded identity in the recording H5 (`docs/pose_model_deployment_contract.md:156-182`). That doc is a draft and
    describes the requested downstream protocol, "not a claim that those repositories already implement it".
  - **No code in Palette selects an engine for the rig.** Choosing a `preferred` row is a human and Orange decision [V by grep/I].

---

## 5. Verification, common failures, retries

**Verification**
- `scripts/py -m fisheye.utils.validate_{detect,keypoint,subject_mask}_training_zarr Z --expected-input-format gray --expected-total-samples N`
- `check_detect_training_config CONFIG --strict` (exit 2 on ignored keys)
- `scripts/validate_detect_pose_merged_set_checklist.sh` (determinism: export twice)
- `scripts/check_training_membership.py --sweep` (a heuristic overlap probe, not leakage proof)
- `scripts/watch_training_log.py` (log watch)
- `finalize_pose_onnx.py` (ONNX parity)
- `scripts/check_detect_export_inputs.py --run-dir` (checks channel counts in export manifests)
- `promote_registered_model --dry-run`, then `--apply`; afterwards `scripts/py -m fisheye.utils.registry_integrity --registry R`
- `export_pose_deployment_bundle validate MANIFEST --expected-manifest-sha256 …`
- `resolve_detect_model`, `resolve_subject_mask_model --json` and `resolve_latest_registered_model --task pose` to preview what ranked mode would pick
  (read-only)

**Common failures and retries**
- **Stale registry quality after CLI acceptance** (keypoint attrs written without a registry sync). Fix: `fisheye.registry.maintenance --refresh-keypoint-quality`.
- **Approval refused:** `palette approve` not ok, Apply follow-ups pending, or unapplied checkpoints. Fix: finish Apply, or let the background worker
  drain, then re-approve.
- **Export "no rows left":** the review state or intended use is not `training`, or usable-rate is below threshold. The rejection reasons are printed
  per dataset.
- **Data card refuses:** the profile is stale or missing (`detection_data_profile_latest`). Refresh profiles first.
- **Registry write silently skipped during training** (yellow warning). Fix: backfill with `register_training_run RUN_DIR --config --manifest --set-id --registry`.
- **Run-id divergence** if Ultralytics auto-increments the save dir (`train_detection.py:1559-1560` vs `:1976`) [I]. Fix: use fresh run names.
- **TRT build failure is non-fatal.** Check `export_errors` in the final metrics, then rerun `export_detection --export-trt`.
- **Promotion refusals:**
  - registry changed since the backup: take a fresh backup
  - destination exists: copy mode refuses
  - package already has a canonical manifest: in-place mode refuses
  - path not `weights/best.pt`
  - digest mismatch
- **Bundle export:** an existing destination is refused, and failed dirs are kept. Retry at a new path.
- **Ranked tie:** use `--require-unique` to make it refuse, then pass `--set-id`.

---

## 6. Legacy / superseded: exclude from skills

- **Eye-mask training and resolution.** This covers `eye_masks` task aliases in `model_resolution.py:173-207`, `/groups/.../models/eye_masks/...`
  (**[R]** one row with NULL task_type), the `eye_mask_tuning` mirror (`subject_mask_tuner.py:36,1633`), and `eye_masks_runs` training artifacts.
- **Retired script:** `scripts/submit_detect_batches_bsub.sh` exits 2 (retired 2026-11-13).
- **Superseded commands and aliases:**
  - `prepare_detect_training_from_registry` with `--train/--export-*` now refuses.
  - Non-merge copy mode of `export_detect_training_zarr`.
  - Aliases: `train_keypoints`, `prepare_pose_training_from_registry`, `run_pose_training_pipeline`. `promote_registered_pose_model` is still a
    supported compatibility CLI.
- **Legacy flags and fields:**
  - `detect_review --retune` and the manual/interpolated/filtered subgroups.
  - `--max-interpolated-detections-rate`.
  - The `detect_review_status_latest` pointer.
  - `keypoints_refined_runs` group names.
- **Legacy tables:** `model_exports` (`docs/model_export_registry.md:37-39`).
- **Hard-coded stale paths:**
  - `configs/fisheye/pose_config.yaml:80`, a `/nvme1/models/pose/...v004` path. The inline docs say inference must never read from `/nvme1`.
  - The `/nvme1/palette_registry.sqlite` examples in `docs/keypoint_training_workflow.md`, `docs/model_export_registry.md:142` and
    `docs/operator_guide/training_data.md`. The canonical registry is `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite`.
- **Experimental scripts:** `experimental_training/*` is a one-off with a hard-coded `/tmp` repo and `--no-log-registry`. Treat it as precedent, not a
  supported entry point.

### Doc-vs-code contradictions
1. `docs/model_export_registry.md:131-171`, "Current preferred detector baseline", names v003 and `/nvme1/models` paths. **[R]** v004 is newer and is
   the only promoted detect run.
2. `docs/detection_training_plan.md:89` gives the TRT manifest name as `<run>_<prec>.manifest.json`. The code writes `.tensorrt.manifest.json`.
3. `docs/training_data_workflow.md:620-624` says exports gate on `refined_detect_review_current`. That holds only with `--require-*` flags, and the
   doc's own example omits them.
4. `docs/crimson_detect_review_acceptance_contract.md:51-52` says the wrapper writes `detect_review_status_latest`. Its checklist and the code say it no
   longer does.
5. `docs/acquisition_crop_pose_training_workflow.md:114-121` bootstraps without `--model-pose-schema-binding`, which canonical inference requires
   (`detect_keypoints_yolo.py:1926-1931`). The doc is a draft.
6. `docs/mask_review_save_approval_policy.md` calls Apply "target behavior". It is implemented now.
7. `scripts/submit_refined_subject_mask_promotion_bsub.sh` help says `--evidence-json` is required for a canary. The code treats it as optional.
8. `docs/operator_guide/training_data.md:531-538`: the subject-mask example omits `--train`, so it only exports.
9. `docs/analysis_to_training_promotion_contract.md` covers detect bboxes only. No keypoint or mask analogue exists.
10. The task brief describes the model store as `/groups/.../models/<task>/<set>/<run>/`. That is only the **promoted** location. Training writes to
    `/nvme1/models/<task>/<set>/<run>/`, and nothing in training code writes to `/groups/.../models` [V].

---

## 7. Proposed skills (drafts)

### 7.1 `palette-training-zarr-intake`
- **When:** create sampled training zarrs from registered recordings and bootstrap review surfaces.
- **Prereqs:** recordings registered; canonical registry; LSF access from the workstation; commit-pinned `--palette-repo` per AGENTS.md.
- **Commands:**
  - `scripts/submit_import_recordings_training_bsub.sh … ` (dry), then `--submit`
  - per zarr, `scripts/submit_training_review_bootstrap_bsub.sh --zarr Z …` (dry), then `--submit`
- **Verify:** registry `datasets` row `zarr_use=training`; bootstrap log dir; refined runs present.
- **Failures:** decode failures (PyNvVC); registry-resolved U-Net missing (no success subject-mask model); an existing run id.

### 7.2 `palette-labeling-server-ops`
- **When:** start, stop or restart the labeling web app; issue tunnels; generate tasks.
- **Prereqs:** workstation; store `~/.palette/labeling_work.sqlite`; assignments exist; Tier-1/Tier-2 deploy rules from AGENTS.md if code changed.
- **Commands:**
  - `scripts/start_labeling_web.sh` / `restart_labeling_web.sh` / `stop_labeling_web.sh`, or `labeling_web_fixed_roster.sh start`
  - `scripts/list_labeling_web_servers.sh`
  - `scripts/tunnel_labeling_web.sh`
  - `scripts/py -m fisheye.labeling.web --store S generate-{keypoint,detect-training,detect-analysis,subject-mask}-tasks …`
- **Verify:** printed URLs; the process appears in the list; task counts.
- **Failures:** no active assignment, so zero tasks; zarr lacking `refined_*`/`crop_runs`; background-apply default mismatch between scripts; never
  restart mid-Apply.

### 7.3 `palette-review-acceptance` (human-gated; agent assists only)
- **When:** record or inspect review decisions for detect, keypoint or subject mask; run the keypoint auto-review policy.
- **Prereqs:** human decision exists, or an explicit policy run.
- **Commands:**
  - `fisheye.utils.accept_detect_review Z --state approved --method manual --intended-use training --reviewer X --strict --registry R`
  - `fisheye.utils.auto_keypoint_review …`, then `fisheye.registry.maintenance --refresh-keypoint-quality`
  - `fisheye.utils.generate_review_list --stage detect --review-state …`
  - `fisheye.utils.show_keypoint_review_status`
- **Verify:** `approve()` ok; registry quality views current.
- **Failures:** approve not ok; pending Apply follow-ups; stale registry after attr-only CLIs.

### 7.4 `palette-build-training-set` (one skill, per-task sections)
- **When:** assemble a merged, validated training zarr from approved sources.
- **Prereqs:** approved sources; current profiles; dataset root on `/nvme1/training/datasets`.
- **Commands:**
  - Detect: `run_detect_training_pipeline --registry R --source-type refined --input-format gray --require-review-state approved --require-review-intended-use training --build-dataset --merge-out-zarr --merge-out-dir …`
  - Pose: `prepare_keypoint_training_from_registry … --register`, then `export_keypoint_training_zarr --manifest M --merge --out-zarr Z [--split-unit leakage_group --immutable-publication --scratch-root]`
  - Subject mask: `prepare_subject_mask_training_from_registry --require-review-state approved …`, then `export_subject_mask_training_zarr … --source-stage-group refined_subject_masks_runs`. **Always pass this flag.**
  - Then `validate_*_training_zarr`, `aggregate_*_training_data_card`, `check_training_membership.py`.
- **Verify:** validator passes; data card written; expected source and sample counts.
- **Failures:** no rows left; stale profiles; ungated subject-mask default.

### 7.5 `palette-train-model`
- **When:** train detect, pose or U-Net on a built set.
- **Prereqs:** workstation GPU free; tmux; manifest with set_id; GPU env (`palette-py311-gpu` precedent).
- **Commands:**
  - `train_detection CONFIG --manifest M --set-id S --registry R --run-name N --export-trt --trt-precision fp16`
  - `train_pose CONFIG --manifest M --set-id S --registry R --export-onnx --onnx-opset 17 --onnx-batch 1`
  - `run_subject_mask_training_pipeline … --train`
- **Verify:** `best.pt`/`best_model.pt`; `results.csv`; report YAML; `training_runs.status=success` (check that the registry write was not skipped);
  ONNX parity (`finalize_pose_onnx` pattern).
- **Failures:** registry write swallowed (fix with `register_training_run`); save-dir increment run-id mismatch; non-fatal TRT failure.
- **Warning to include:** with ranked resolution, success equals eligibility. Name runs so they do not accidentally enter production sets.

### 7.6 `palette-evaluate-model` (**planned**; nothing to wrap today)
- **When:** compare a candidate against the incumbent on a frozen held-out set before pinning.
- **Today:** read `results.csv` (best-epoch row, not last), ONNX parity, and canary output via `run_sampled_training_detection_canary --model-run-id`.
  Make this a human-review checklist.

### 7.7 `palette-promote-model-package`
- **When:** publish a success detect or pose run to `/groups/johnson/johnsonlab/jeremy/models/<task>/<set>/<run>/` with the canonical v2 manifest.
- **Prereqs:** user approval (it writes the registry); a fresh backup via `scripts/backup_palette_registry.sh`.
- **Commands:**
  - `promote_registered_model --task detect|pose --registry R --model-run-id RUN --destination-model-root /groups/johnson/johnsonlab/jeremy/models --dry-run`
  - then `--apply --registry-backup-receipt RECEIPT`; pose also needs the `--training-*-relative-path` flags and `--model-stride`
  - then `scripts/py -m fisheye.utils.registry_integrity --registry R`
  - for older v1 packages, `upgrade_canonical_onnx_manifest`
- **Verify:** `model_package_publication.json` status; `canonical_package_promotion` in metadata; integrity check passes.
- **Failures:** registry changed after backup; destination exists; digest mismatch.
- **Say explicitly:** this does not activate anything.

### 7.8 `palette-rig-deployment-handoff`
- **When:** hand a promoted model to Orange or Citrus and record the returned engine.
- **Commands:**
  - `export_pose_deployment_bundle export --registry R --model-run-id RUN --destination NEW --dry-run`, then `--apply`
  - `export_pose_deployment_bundle validate`
  - after Orange builds: `register_model_deployment_artifact --registry R --run-id RUN --manifest-path ENGINE_MANIFEST --deployment-runtime orange --target-hardware-class A16 --status candidate --apply`
- **Verify:** bundle manifest sha; row present.
- **Failures:** existing destination; v1-only manifest (Orange retired v1 acceptance).
- **Human-gated:** moving the row to `validated`/`preferred` after a rig smoke/soak.

### 7.9 `palette-model-selection` (inspect, then pin)
- **When:** answer "which model will stage X use for recording Y", or pin a model for a launch.
- **Commands (read-only):**
  - `resolve_detect_model --registry R --recording-id ID [--set-id]`
  - `resolve_latest_registered_model --task pose`
  - `resolve_subject_mask_model --json`
  - a SQL read of `training_runs`/`model_deployment_artifacts` through `scripts/py`
- **Then:** pass `--model-set-id/--model-run-id` (pinned launchers), or `--set-id --require-unique` (ranked launchers).
- **Verify:** the `model_resolution_*` attrs in outputs.

---

## 8. Mermaid nodes and edges

Edge legend: `A` automated (code triggers it), `M` manual launch (mechanical, a human runs the command), `H` human decision/gate, `P` planned/missing.

```mermaid
flowchart LR
  subgraph Main[Main pipeline]
    INTAKE[Intake: recordings registered]
    INF_DET[Detect inference\nranked or pinned]
    INF_KP[Keypoint inference\nranked or pinned]
    INF_SM[Subject-mask inference\nbest-metric or pinned]
    ANZ[Analysis zarrs]
  end
  subgraph Loop[Model-improvement loop]
    IMPORT[import_recordings_training\nLSF gpu_l4]
    BOOT[bootstrap_training_review_surfaces\nLSF gpu_l4]
    PROXY[review proxy videos\nLSF gpu_l4]
    TASKS[labeling.web generate-*-tasks]
    REVIEW[Review/edit\nweb app · tune UIs · Crimson]
    APPLY[Apply follow-ups\nQC · tail successor · registry refresh]
    ACCEPT[Accept: palette approve]
    AUTOKP[auto_keypoint_review policy]
    PROMO_DET[promote_analysis_detect_to_training\nauto-approves]
    EXPORT[Build training set\nprepare + export --merge + validate + card]
    TRAIN[Train on workstation GPU\n/nvme1/models]
    REG[(Registry training_runs\nstatus=success)]
    EVAL[Held-out evaluation]
    ONNX[ONNX/TRT export]
    PKG[promote_registered_model\n/groups/.../models canonical v2]
    BUNDLE[export_pose_deployment_bundle]
    ORANGE[Orange TRT build on A16\nexternal]
    DEPLOY[(model_deployment_artifacts\ncandidate→preferred)]
    RIG[Realtime rig acquisition]
  end
  INTAKE -->|P: no trigger today| IMPORT
  INTAKE -->|M| INF_DET
  IMPORT -->|M| BOOT
  BOOT -->|A: uses registry U-Net| INF_SM
  ANZ -->|M| PROXY
  BOOT -->|M| TASKS
  PROXY -->|M| REVIEW
  TASKS -->|H| REVIEW
  ANZ -->|H: analysis review| PROMO_DET
  PROMO_DET -->|A: approved method=promotion| EXPORT
  REVIEW -->|A| APPLY
  APPLY -->|H| ACCEPT
  REVIEW -->|M| AUTOKP
  AUTOKP -->|A| ACCEPT
  ACCEPT -->|M| EXPORT
  EXPORT -->|M or A: pipeline --train| TRAIN
  TRAIN -->|A: on finish, no metric gate| REG
  TRAIN -->|A: --export-onnx/--export-trt| ONNX
  TRAIN -.->|P| EVAL
  EVAL -.->|P/H| PKG
  REG -->|A: ranked resolution sees it immediately| INF_DET
  REG -->|A: ranked| INF_KP
  REG -->|A: best metric| INF_SM
  REG -->|H: pin set/run in launch args| INF_KP
  ONNX -->|M + H approval, backup receipt| PKG
  PKG -->|M| BUNDLE
  PKG -->|M: canonical manifest handoff| ORANGE
  BUNDLE -->|M| ORANGE
  ORANGE -->|M register| DEPLOY
  DEPLOY -->|H: mark preferred after smoke/soak| RIG
  RIG -->|A| INTAKE
  INF_DET --> ANZ
  INF_KP --> ANZ
  INF_SM --> ANZ
```

**Attachment points to the main pipeline.**
- **Inference stages read the registry `training_runs` table.** In ranked mode this is automatic; in pinned mode the pin comes from human-supplied
  launch arguments.
- **The rig consumes the promoted package through Orange.** Its recordings come back through intake.
- **Intake → loop is not wired.** Every loop edge is manually launched. The natural first automation candidates are:
  - import plus bootstrap of new recordings that are flagged for training
  - task generation
  - dataset build, training and export after a human acceptance batch

  Each still needs an explicit evaluation gate and an explicit pin step, so that a `status=success` run cannot become an implicit activation.
