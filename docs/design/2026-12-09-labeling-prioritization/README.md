# Labeling prioritization: choose which rows labelers see, and record why

- **Status:** accepted (the user approved the shape and PR order on 2026-12-09). PR 1 is #527 (branch `agent/palette/labeling-row-selection-core-20261209`). PR 2 is #529. PR 3 is implemented on branch `agent/palette/labeling-mask-review-store-20261209`, on top of PR 2. PR 4 is not started.
- **Owner:** palette-training-data session (for the user); last reviewed 2026-12-09.
- **Requested by:** the user, who wants frame prioritization for labeling to be a main Palette feature, built into the modules Palette already has, and used as a first step in cleaning up the code's organization.
- **Builds on:**
  - [2026-12-08 admin label review](../2026-12-08-admin-label-review/README.md): `/admin/inspect` is where selection reasons will be shown.
  - `fisheye.labeling` task import (`labeling_work import-tasks`) and task scope (`target_roi_indices`, `target_frames`).
  - `fisheye.analysis.swim_bout_io` and `swim_bout_frame_axis`.
  - The 2026-10-14 mask labeling demo builder (see "The October builder" below).

## Problem

A labeler's time is the scarce input to every model Palette trains. Today Palette decides what they see in one of two ways:

- **Every row.** The four task generators in `labeling/task_generation.py` make one task per dataset or component, with no row targeting.
- **A one-off script.** The October mask demo picked 100 rows per recording by swim bouts, low model confidence, mask-area outliers and time coverage. That code was never committed.

Nothing on `main` turns stored quality signals into "these rows first".

## What `main` already has (4504c563)

**Parts a selector can read, through existing owners:**

| Signal | Where it is stored | Reader |
|---|---|---|
| Swim bouts (start, peak, end frame) | `analysis/swim_bout_runs` in analysis zarrs | `analysis/swim_bout_io.py` (`resolve_swim_bout_candidate`, `load_swim_bout_events`), `swim_bout_frame_axis.resolve_swim_bout_frame_axis` |
| Raw mask area, presence, peak probability | `subject_mask_runs/<run>/metrics/{area_px, mask_present, prob_max}`, `mask_probs_roi` | `shared/mask_store.py` `open_mask_store`, `shared/mask_probability_encoding.py` |
| Refined mask component metrics and QC | `refined_subject_masks_runs/<run>/components/<name>/…` | `shared/refined_subject_masks_io.py` `load_refined_subject_masks_run_tables` |
| Keypoint confidence, success, reasons | `keypoints_runs`, `refined_keypoints_runs` | `shared/detect_reason_codec.py`, `tune/keypoint_failure_review.py` |
| Detection scores | `detect_runs/<run>/scores` | stage arrays |

**How rows reach a labeler:** a task's `scope` limits its rows. The runtime (`labeling/web_runtimes.py`) reads `target_roi_indices` for masks, `target_frames` or `target_roi_indices` for keypoints, and `target_frames` for boxes.

**Selection code that already exists, each private to one tool:**

| Function | What it picks | Used for |
|---|---|---|
| `utils/render_keypoint_work_package_review.py` `select_review_rows` | failures, lowest confidence per provider, time spread per provider | a diagnostic image grid |
| `diagnostics/audit_arena_geometry_detection_gates.py` `select_review_rows` | time spread within each disagreement class | a geometry audit |
| `tune/detect_review.py` `_select_refined_review_rows` | target frames, or rows not marked "present", capped | the box review queue |
| `tune/keypoint_review_backend.py` `list_review_rois` | target frames/rows, else failures | the keypoint review queue |
| `utils/create_clipped_training_zarr.py` `_load_selected_source_rows` | every Nth frame, then an even subsample | building training zarrs |

The first two and the October builder all contain the same two mechanics: "take the first few of a ranked list" and "take rows spread evenly in time". They do not share code, and the October builder rounds the spacing differently from the two on `main` (it truncates; they round to nearest), so the same input gives different rows.

## The October builder

- Files: `src/fisheye/training/mask_review_{dataset,components,evidence,frames}.py`, `tests/unit/fisheye/test_mask_review_dataset.py`, and the handoff `docs/diagnostics/mask_labeling_demo_2026-10-14.md` with its evidence files.
- They exist only as untracked files in worktree `palette-worktrees/mask-labeling-demo-20261014` (base d81b2ee4). The builder also needs that worktree's uncommitted edits to four tracked files: `utils/create_clipped_training_zarr.py` (adds `materialize_training_frame_selection`), `utils/regenerate_training_crops_pynvvc.py`, `shared/crop_image_source.py` and `shared/zarr/training_crop_materialization.py`. Those four files are unchanged on `main` since d81b2ee4.
- A copy of the untracked files and a patch of the tracked edits was taken on 2026-12-09, with checksums, at `~/.palette/backups/mask-labeling-demo-20261014-untracked-20261209/` on the workstation. Its 17 tests pass in that worktree.
- Its selection (`plan_dataset`, mode `mixed`, 100 rows): half swim-bout frames (onset, peak and end rotated across bouts), a quarter lowest mean foreground probability, a fifth largest mask-area deviation from the median (log scale), the rest spread over time. Each row records its reason.
- Its delivery: copy the chosen rows from a recording's analysis zarr into a new, separate review store (schema `palette.mask_review_dataset.v1`) that the mask editor opens. The 300 demo rows the three new labelers worked on came from it.

## Design

One feature, three layers. Each layer may only depend on the one above it in this list.

### 1. Picker core: `fisheye/shared/review_row_selection.py` (PR 1)

Plain numpy, no Zarr, registry or labeling-store access. The import-linter `shared-layer` contract enforces that.

- `spread_evenly(rows, count)`: evenly spaced rows in the order given; both ends kept. The arithmetic is named by `SPREAD_RULE_ID = "nearest_rank_linspace_v1"`.
- `order_by_score(rows, scores, descending=False)`: rank rows; NaN and infinite scores last; ties keep their order.
- `ReviewRowPicker`: runs rules in order (`take_first`, `take_spread`). A row picked by an earlier rule is skipped by later ones, so quotas fill from rows still available. `result()` returns a `ReviewRowSelection`: rows grouped by reason, each row under exactly one reason.

Selection is triage, never acceptance. Nothing in this layer says a label is right or wrong.

### 2. Signal readers: `fisheye/labeling/selection/` (PRs 2 and 4)

One reader per label type. Each reads stored signals through the existing readers in the table above; none recomputes a signal that is already stored.

- **Masks (PR 2):** swim-bout rows (bout frames matched to mask rows through the bout run's acquisition-frame axis, refusing when that axis contract is missing), foreground confidence, area deviation.
- **Keypoints and boxes (PR 4):** failure flags and reasons, confidence, detection scores, bout rows.

A **selection policy** names the rules and their quotas. A **selection record** is written for every selection, with:

- the source identity: path, runs, and digests of the attributes and identity arrays the signals were read from (the October builder already computes these);
- the policy and `SPREAD_RULE_ID`;
- every picked row with its reason and the signal values that put it there.

The record is `palette.labeling.row_selection` version 1 (`labeling/selection/record.py`). Its `selection_digest` covers everything except `provenance` (creation time and producer commit), so the same source and policy give the same digest whenever they are run. It is evidence of how rows were chosen. It is not an authority and does not approve anything.

#### The mask policy (PR 2, `labeling/selection/mask_plan.py`)

Default policy `mask_mixed_with_full_bouts_v1`, rules in this order:

| Reason | Rows | How |
|---|---|---|
| `full_swim_bout` | every frame of 2 whole bouts, **on top of** `count` | bouts 5–48 frames long, not `gap_censored`, with a mask row for every frame; chosen from inside the recording, not its first and last swim |
| `swim_bout` | 1/2 of `count` | one frame per bout (onset, peak or end, rotated), bouts spread over the recording |
| `low_foreground_confidence` | 1/4 | lowest mean probability on the predicted foreground |
| `mask_area_outlier` | 1/5 (at least 1) | largest log deviation of area from the pool's median positive area |
| `temporal_coverage` | the rest of `count` | spread over time |

- `count` defaults to 100. The shares are the October mix; the whole bouts were added at the user's request on 2026-12-09 so labelers see the tail through a complete movement.
- **Ranked rules look at a bounded pool**: `pool_size` (512) rows spread over the recording, plus the sampled bout rows. This keeps the 25 "least confident" rows from being 25 neighbouring frames of one bad stretch. The cost is that the single worst mask in a recording can be outside the pool; a larger `--pool-size` widens it.
- **Area** comes from the run's stored `metrics/area_px` when it has one, and from the mask pixels otherwise. **Confidence** is computed from `mask_probs_roi` for the pool rows only; it is not stored per row.
- A source with no `analysis/swim_bout_runs` gets no bout rows, and their share goes to time coverage (as in October's RedScare set). A source that has bout runs but cannot match them to rows (no acquisition-frame axis contract, or not one row per frame) is refused unless bouts are switched off with `--no-swim-bouts`.

Command: `scripts/py -m fisheye.labeling.selection plan-masks --source ZARR --output record.json [--tasks-output tasks.json]`. It opens the source read-only, never replaces an existing output file, imports nothing and changes no zarr.

### 3. Delivery (PRs 2 and 3)

- **Editable training zarrs (PR 2):** the selection becomes `target_roi_indices` (masks, keypoints) or `target_frames` (boxes) in a task manifest for the existing `import-tasks`. Nothing is copied. The task scope also carries `selection` (the record's path and digest), which is how `/admin/inspect` will find the reasons. A record made from a read-only analysis zarr is refused a manifest.
- **Published recording analysis zarrs (PR 3):** these are read-only, and they are where swim bouts live. The picked rows are copied into a separate review store. This is the October builder (`training/mask_review_{dataset,components,evidence,frames}.py`), brought onto current `main` with its four crop edits.
  - Its own picker (`select_rows`, `_spread`, the bout sampler and the quota code) is gone. `plan_dataset` calls `labeling.selection.plan_mask_selection` and embeds the selection record in the plan; its three modes are three policies (`mixed` is the default policy; `swim-bouts` and `uniform` switch shares off).
  - `build_dataset` re-validates the embedded record and refuses a source whose identity, mask, crop or pose payload, or swim-bout evidence changed after planning.
  - New stores are `palette.mask_review_dataset.v2`, written with `training_artifact_status="review_active"` (Palette's existing lifecycle attribute for training artifacts under review) and `stage_selector_eligible=False`. They do not carry the v1 stores' root `training_eligible` attribute: elsewhere in Palette that name is a per-row keypoint flag, and one name should not mean two things. The three October stores are `v1`; `validate_dataset` reads both. `add_anatomy_review_components` re-checks the source identity, whose fields grew in v2, so it does not extend a `v1` store.
  - The store's task carries `scope.selection` (`zarr_attr: "plan"`): store row `i` is `plan["rows"][i]`.
  - Command: `scripts/py -m fisheye.training.mask_review_dataset SOURCE --output STORE.zarr [--count N] [--full-bouts N] [--plan-only] [--link-full-frames]`. It writes the store and a `.review.json` report with the task manifest; it imports nothing.

### Showing the reasons (PR 4)

`/admin/inspect` shows, per row, why it was selected, from the selection record. Labelers do not see the reason (the user's decision, 2026-12-09).

## Several labelers, one store

The user wants several labelers to share the work on one recording through a single artifact: one store, one refined run per component, and one task per labeler, each limited to different rows by `scope.target_roi_indices`.

**What already made this safe for masks and keypoints**

- Mask Apply judges a saved edit by its own row and component, not by the run's revision (since abdd0c236, 2026-10-05): a save made before another labeler's Apply still applies if its own row is unchanged. Apply also refuses a saved row outside the task's scope.
- Keypoint Apply re-reads the run inside the archive lock and checks each row against the state it was edited from.
- Box saves rewrite the whole table from the copy a labeler loaded. Parallel box tasks on one run lose edits, and are outside this section.

**What was missing, and is added**

1. **A labeler per task.** The store allowed one labeler per recording (`recording_assignments.recording_id` is the primary key, and a labeler's queue was every task of the recordings assigned to them). `labeling_tasks` gains a nullable `task_assignee_user`. A task with one belongs to that labeler; a task without one belongs to the recording's labeler, as before. One definition of "whose task is this" lives in `labeling/task_assignee_sql.py` and every query uses it.
   - The column is additive and `SCHEMA_VERSION` stays 9, so servers on older code keep sharing the store.
   - **A recording is either assigned whole to one labeler or shared through per-task assignees, never both for open tasks.** The store refuses a per-task assignee on a recording with an active assignment, and refuses to assign a recording whose open tasks have their own labelers. With that rule, older code (which only knows the recording's labeler) shows a shared recording's tasks to nobody, never to the wrong person.
   - Changing a task's labeler is refused while another labeler has an open session on it.
2. **No two open tasks on the same rows.** `labeling_work import-tasks` checks the whole manifest first (`labeling/task_import_rules.py`) and imports nothing if any task shares rows with another open task on the same store, run and component, in the manifest or already in the store. A task with no row scope covers every row. It also refuses an unknown labeler.
3. **Splitting a selection.** `labeling/selection/task_split.py` divides a selection into N row-disjoint tasks. Every frame of a whole swim bout stays in one task, sizes end within one row of each other, and each selection reason is dealt across the tasks. `plan-masks --tasks N --assignees a,b,c` writes them into the manifest; a task manifest row may carry `assignee_user`. The review-store builder takes the same split: `mask_review_dataset ... --assignees a,b,c` writes one body task per labeler, and `mask_review_components STORE --assignees a,b,c` splits the eye and swim-bladder tasks on the same rows, so a labeler gets the same frames for every component. `labeling_work import-tasks --notify` then tells each labeler through the existing dataset-available email (`fisheye.labeling.notifications`, the one a recording assignment sends): one message per labeler and recording, recorded as an `assignment_notification_*` event. No other path may be used to notify annotators.
4. **Evidence.** A test drives two labelers through the real server: both save, then both Apply, on different rows of one mask run. The second Apply is made after the first has moved the run's revision, and nothing goes stale.

**Shared by every task on a run:** the component review status. Approve a component only when every labeler's task on it is complete. While one task's Apply is finishing its follow-up work, another task's Apply on the same run waits.

**Known incident.** While this was being written (2026-12-09), an existing test that ran a command with no `--store` applied the then-unmerged column and index to the live labeling store. No rows were written. The user chose to leave the column, which is what this change adds. PR #538 keeps pytest away from the live store.

## PR order

| PR | Contents | Change class |
|---|---|---|
| 1 | Picker core. `render_keypoint_work_package_review.select_review_rows` and `audit_arena_geometry_detection_gates.select_review_rows` adopt it. This doc. | Behavior-preserving extraction |
| 2 | Mask signal readers, selection policy and record, dry-run command that writes the record and a task manifest for training zarrs | New feature; new record schema |
| 3 | Review-store delivery for recording analysis zarrs (the October builder and its crop edits, on the core) | New feature; adds `materialize_training_frame_selection` |
| 4 | Keypoint and box signals; reasons in `/admin/inspect` | New feature |

### PR 1: what must stay identical

- Both adopting functions return exactly what they returned before, for every input: same reasons, same rows, same order, same plain-int JSON payload, same refusals with the same messages.
- Evidence: `tests/unit/fisheye/test_review_row_selection_preservation.py` holds verbatim copies of both functions as they stood at 4504c563 and compares them with the maintained functions on 300 random inputs each (ties, NaN and infinite scores, repeated frames, zero quotas, empty inputs), plus a fixed example and the refusal cases.
- No persisted grammar changes. The keypoint review bundle (`palette.keypoint_work_package_visual_review` v1) stores the same selection payload.

### Intended change, in PR 3 and not before

The October builder spaced rows by truncating (`np.linspace(..., dtype=int)`). On the core it uses nearest-rank spacing, so a rerun of an October selection can pick different rows. A rerun also adds two whole bouts by default (`--full-bouts 0` turns that off). The October stores are not rebuilt, and every new selection record names `SPREAD_RULE_ID`, so the two are distinguishable.

## Not in this plan

- The other selectors in the table above (`_select_refined_review_rows`, `list_review_rois`, `_load_selected_source_rows`) stay as they are. They are candidates for adoption later; their arithmetic has not been compared with the core's.
- No model-in-the-loop active learning (retrain, rescore, reselect). The record format should not prevent it.
- No change to who may edit what; that is the admin label review design.

## Known limits

- On GoodBatBadBat and GoodCopBadCop recordings the body masks stop at the trunk, so bout rows there show labelers a mask with no tail.
- Swim bouts exist only in analysis zarrs. A training zarr has bout rows only if its rows can be matched back to a recording's acquisition frames.
- The task manifest template (`labeling/web_manifests.py`, and the sample in `labeling/web.py`) gives `{"frames": [...]}` as a scope example, but no runtime reads a `frames` key. Tests pin that sample, so correcting it is its own small change, not part of these PRs.
- The real swim-bout readers are exercised by a read-only run on a real recording, not by unit tests: the unit tests use a small bout table in memory.

## Decision log

- 2026-12-09: the user approved making prioritization a main feature, the three layers, and the PR order. The core rounds to nearest, as the two selectors already on `main` do.
- 2026-12-09: the user kept the October mix as the default mask policy and asked for a couple of whole swim bouts as well, to capture tail movement. Selection reasons are shown to admins only.
