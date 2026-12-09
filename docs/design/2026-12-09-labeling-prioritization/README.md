# Labeling prioritization: choose which rows labelers see, and record why

- **Status:** accepted (the user approved the shape and PR order on 2026-12-09). PR 1 is implemented on branch `agent/palette/labeling-row-selection-core-20261209`, off `main` 4504c563. PRs 2–4 are not started.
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

A **selection policy** names the rules and their quotas (for example the October mix). A **selection record** is written for every selection, with:

- the source identity: path, runs, and digests of the attributes and identity arrays the signals were read from (the October builder already computes these);
- the policy and `SPREAD_RULE_ID`;
- every picked row with its reason and the signal values that put it there.

The record's schema id and version are fixed in PR 2. It is evidence of how rows were chosen. It is not an authority and does not approve anything.

### 3. Delivery (PRs 2 and 3)

- **Editable training zarrs (PR 2):** the selection becomes `target_roi_indices` (masks, keypoints) or `target_frames` (boxes) in a task manifest for the existing `import-tasks`. Nothing is copied. The command is dry-run by default, like `import-tasks`.
- **Published recording analysis zarrs (PR 3):** these are read-only, and they are where swim bouts live. The picked rows are copied into a separate review store. This is the October builder, brought onto current `main` and rebuilt on the picker core, together with its four crop edits.

### Showing the reasons (PR 4)

`/admin/inspect` shows, per row, why it was selected, from the selection record.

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

The October builder spaced rows by truncating (`np.linspace(..., dtype=int)`). On the core it will use nearest-rank spacing, so a rerun of an October selection can pick different rows. The October stores are not rebuilt, and every new selection record names `SPREAD_RULE_ID`, so the two are distinguishable.

## Not in this plan

- The other selectors in the table above (`_select_refined_review_rows`, `list_review_rois`, `_load_selected_source_rows`) stay as they are. They are candidates for adoption later; their arithmetic has not been compared with the core's.
- No model-in-the-loop active learning (retrain, rescore, reselect). The record format should not prevent it.
- No change to who may edit what; that is the admin label review design.

## Known limits

- On GoodBatBadBat and GoodCopBadCop recordings the body masks stop at the trunk, so bout rows there show labelers a mask with no tail.
- Swim bouts exist only in analysis zarrs. A training zarr has bout rows only if its rows can be matched back to a recording's acquisition frames.
- The task manifest template text (`labeling/web_manifests.py`) gives `{"frames": [...]}` as a scope example, but no runtime reads a `frames` key. PR 2 corrects the example.

## Open questions

- Default quotas: keep the October mix (1/2 bouts, 1/4 low confidence, 1/5 area outliers, rest coverage) as the default mask policy, or choose per dataset?
- Should labelers see the selection reason, or only the admin?

## Decision log

- 2026-12-09: the user approved making prioritization a main feature, the three layers, and the PR order. The core rounds to nearest, as the two selectors already on `main` do.
