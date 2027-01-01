# Keypoints: one labelling and review workflow for every skeleton

- **Status:** accepted (the user decided the direction and every open question, 2026-12-09). PR #528 is merged. Step 1 (`crop_anchoring`) and step 3 with the review half of section 11 are built; the other steps, and section 11's training-preparation half, are not.
- **Owner:** training-data-export session (for the user); last reviewed 2026-12-09.
- **Requested by:** the user. Keypoint labels carried two review conventions: run-level `keypoint_review_status`, and a per-row `training_eligible` used only by 19-point runs. The user wants one convention, and "for future training data, no special case for the 19-point editor alone."
- **Builds on:**
  - PR #528, queued to merge on green (head c7a87fddd): `fisheye.shared.keypoint_review_state` and `scripts/check_keypoint_review_vocabulary.py`.
  - `docs/training/recovered_mask_tail_review.md`.
  - [2026-09-25 tail-successor crop reference](../2026-09-25-tail-successor-crop-reference/README.md).
  - `docs/mutable_review_runs_contract.md`.
- **Supersedes:** nothing. The recovered-review contract stays in force for the runs it covers.

## Decision

1. **Every skeleton uses one workflow.**
   - A keypoint run is reviewed with `pending`, `needs_review`, `approved` or `rejected` (PR #528). `pending` means nobody has looked yet.
   - Its rows are gated by `usable_keypoints`.
   - What the editor allows depends only on whether the run's crops are **anchored**, meaning each crop has a known acquisition frame and full-frame position. It never depends on skeleton, point count or workflow name.
2. **New labelling, including 19-point tail-and-fin labelling, produces anchored runs.** Those runs go through the normal editor, save, Apply, approval and export paths.
3. **`training_eligible` is retired.**
   - It is no longer written; `usable_keypoints` already carries the same values.
   - Historical arrays stay where they are, and readers check that the two agree.
4. **The 45 recovered runs stay editable** (the user, 2026-12-09), because their labelling and correction are not finished. They keep the unanchored editing mode, which is limited to runs that really have no camera-frame position. No new code may create unanchored runs.

## What exists today (main 4504c563b plus #528)

### Two kinds of 19-point run, both forced into crop-only form

| | Recovered | Native |
|---|---|---|
| Schema | `palette.training.recovered_mask_tail_review.v1` | `palette.training.native_mask_tail_review.v1` |
| Producer | `fisheye.training.recover_merged_subject_masks` | `fisheye.training.native_mask_tail_review` (190de070a, 2026-09-19) |
| Source | merged training sets (for example `detect_cedar_shadow_v007` plus `pose_cedar_shadow_..._refresh_v001`) | an approved keypoint run plus approved masks in a per-recording `*_training.zarr` |
| Refined runs on disk | 44 of `pose_skel_head_tail11_fins_v2` and 1 of `_v1` | 7, all in `2026-06-23T16-01-09Z_arena_1_RedScare_training.zarr` |
| Frame numbers | training-set row numbers 0..n−1 (`legacy_training_sample_row`) | real crop frame indices (`source_crop_frame_index`) |
| Full-frame position | **none.** Boxes are normalised to the set's 640×640 `images_ds`, and no resize or pad was recorded. The source recording zarr is gone; for 2026-01-28T19-22-28Z arena_1 it was on `/nvme1` and no longer exists. | **present**, copied to `source_roi_coordinates_full` |
| `sensor_pixel_origin_available` | false (true to the data) | **false, forced** (`recovered_mask_review_payload.py:195`) |

The native workflow has the full-frame position but files it as lineage. It also forces `sensor_pixel_origin_available=false`, so `is_recovered_roi_review` (`tune/recovered_keypoint_review.py:23`) accepts the run as crop-only. Its docstring states the reason: it reuses "the same tail geometry and editor as recovered datasets". That is the special case the user wants gone.

### Where crop-only mode branches

`is_recovered_roi_review` sets `session.recovered_roi_only`. That flag changes behaviour in these places:

| Place | What changes |
|---|---|
| `keypoint_review_backend.py:744-745` | `roi_coordinates_full` is not required |
| `keypoint_review_backend.py:934` | no full-frame normalisation, so no `keypoints_img` or `keypoints_norm` |
| `keypoint_review_backend.py:1152, 1180, 1332, 1416` | points must lie inside the crop; a save first clears `training_eligible`, then sets it to `usable`; a clear sets it false; `record_point_edits` keeps `keypoint_origin` and `keypoint_manual_edit` |
| `keypoint_review_backend.py:1690` | run approval is refused ("Recovered crop-only annotations cannot use recording authority approval") |
| `web_keypoint_checkpoints.py:234, 509, 775, 1258, 1385, 1433` | checkpoints carry `keypoint_origin`, `keypoint_manual_edit` and `training_eligible`; rows fail closed to ineligible after an uncertain write |
| `web_keypoint_checkpoint_apply.py:340` | receipt recovery rewrites the intended rows |
| `web_runtimes.py:673`, `static/js/keypoint_editor.js:378` | review controls are hidden; the note says "Registry approval and export are separate steps" |
| `mask_tail_apply_refresh.py:212` | refreshing tail points after a mask edit works **only** on crop-only runs |

Two of these mechanics are useful for every skeleton and are not tied to missing geometry:
- per-point provenance (`keypoint_origin`, `keypoint_manual_edit`);
- re-deriving points after a mask edit.

Only three behaviours really follow from missing geometry: no full-frame coordinates, points must stay inside the crop, and no recording authority.

### Two jobs behind `approved`

`apply_review_status` does two things at once:
1. records that the labels were reviewed;
2. through `_approve_authoritative_refined_keypoints`, makes the run the recording's authoritative refined keypoints and syncs the registry.

The second job needs anchored crops, which is why crop-only runs are refused. `training_eligible` grew up to stand in for the first job on those runs.

### Data counts, measured 2026-12-09, read-only

- `training_eligible == usable_keypoints` on all 102 19-point runs (51 seed, 51 refined). No 19-point run has a `keypoint_review_status`.
- Registry `keypoint_quality.review_state`: approved 275, needs_review 116, rejected 2, null 123, `pending` 0.
- 145 rows inside the 5 approved 10-point training runs are unusable (NaN), so consumers must apply the row gate as well as the run state.

## Design

### 1. Anchored is a property of the data, decided in one place

`fisheye.shared.keypoint_review_state` gains `crop_anchoring(root, crop) -> "anchored" | "unanchored"`. Every check that crop-only mode makes today reads this function, never a schema id or a point count.

A crop is **anchored** when all of these hold:
- it has `roi_coordinates_full` with shape (n, 2);
- its `frame_indices` are acquisition frames;
- the archive declares its full-frame size (what `_resolve_full_frame_dimensions` reads today).

Anything else is **unanchored**. Today that means exactly the 45 recovered runs. `is_recovered_roi_review` stays as the validator of the recovered contract (bindings and digests). It is no longer the switch for the editor's behaviour.

### 2. One editor, two capability levels

| Capability | Anchored | Unanchored |
|---|---|---|
| Edit points, checkpoint, Apply | yes | yes |
| Points must be inside the crop | no (current behaviour) | yes |
| `keypoints_img` / `keypoints_norm` written | yes | no |
| Per-point provenance (`keypoint_origin`, `keypoint_manual_edit`) | **yes, for any skeleton whose run has those arrays** | yes |
| Row gate | `usable_keypoints` | `usable_keypoints` |
| Run review state (`pending` / `needs_review` / `approved` / `rejected`) | yes | yes, see 4 |
| Recording authority on `approved` | yes (current behaviour) | never |
| Re-derive tail points after a mask edit | **yes** | yes |

The skeleton is only data: `keypoint_labels` and the per-point arrays. No branch may test point count or schema name to decide behaviour. The 19-point-specific tail recipe stays a recipe, selected by the run's declared `pose_schema`, as `mask_tail_apply_refresh` already does with `recipe_for_schema`.

### 3. New 19-point labelling produces anchored runs

A new version of the native seeding workflow:
- **References the source crop run instead of copying its pixels.** This reuses the `reference_crop` mechanism of tail-successor format v2.
- **Writes an ordinary refined keypoint run:**
  - real frame indices and `source_crop_row_ids`;
  - `keypoints_img` computed from `roi_coordinates_full`;
  - `usable_keypoints`, `keypoint_origin` and `keypoint_manual_edit`;
  - `keypoint_review_status` = `needs_review`, written through `write_keypoint_review_status`;
  - `stage_selector_eligible=false` until approved.
- **Gets a new schema identity and version.** The `native_mask_tail_review.v1` identity and its digests stay as they are for the existing 7 runs.

The 7 existing native runs are not rewritten, and no successors are made for them now (the user, 2026-12-09: "let's not worry about them for now"). They keep their v1 contract and stay in unanchored mode.

### 4. Review state for unanchored runs

Unanchored runs get `keypoint_review_status` like every other run, written through the same writer, with `intended_use: "training"`. `apply_review_status` splits its two jobs:
- recording the review state always happens;
- the recording-authority step runs only when the run is anchored and `approved`.

For an unanchored run, `approved` means "labels reviewed for training". It never makes the run the recording's authoritative keypoints. The refusal message at `keypoint_review_backend.py:1690` is replaced by this split.

This is the one deliberate behaviour change for recovered runs: they become reviewable at run level. It needs its own tests (section 7).

### 5. Retire `training_eligible`

- **Writers stop.** That covers the four backend branches, the checkpoint row fields, the mask-tail refresh and `mask_tail_keypoints.py:223`. `usable_keypoints` is already set to the same value at every one of those sites. The fail-closed step after an uncertain write (`_fail_closed_recovered_rows`, `web_keypoint_checkpoints.py:1383`) writes only `training_eligible` today. It must write `usable_keypoints` instead, for every run, and gets its own test.
- **Readers.** A shared reader returns `usable_keypoints`. When a historical run also has `training_eligible`, it checks that the two are equal and refuses if they differ. They are equal on all 102 runs today.
- **Checkpoints.** Stored checkpoints whose snapshot lists `training_eligible` stay valid. Apply and receipt recovery accept that field on a historical checkpoint and write it only if the target array exists. New checkpoints do not include it. Checkpoint snapshot digests are not recomputed.
- **Ratchet.** The PR #528 baseline for `retired_row_flag` falls from 18 to the reader's compatibility check.

### 6. Prevent new special cases

Extend `scripts/check_keypoint_review_vocabulary.py`:
- No new writer of the crop-only schema identities (`REVIEW_SCHEMA`, `NATIVE_REVIEW_SCHEMA`). Only the recovered producer may keep writing `REVIEW_SCHEMA`.
- No new call of `is_recovered_roi_review` outside the recovered-contract validators. Behaviour must use `crop_anchoring`.
- No forced `sensor_pixel_origin_available = False` literal outside the recovered producer.

## Change classification

| Part | Class | Must stay identical | May change |
|---|---|---|---|
| `crop_anchoring` replaces the schema switch | behaviour-preserving extraction | every existing run gets the same capabilities as today: recovered → unanchored; native → unanchored, kept for its v1 contract | — |
| Anchored native seeding v2 | scientific/schema change, new version | v1 runs, their digests and the recovered contract | new runs are anchored and reviewable |
| Tail refresh on anchored runs | capability extension | the v1/v2 successor formats for crop-only runs | anchored runs gain refresh |
| Run review for unanchored runs | enforcement correction plus capability | no recording authority for unanchored runs | recovered runs can carry a review state |
| Retire `training_eligible` | storage simplification | row-gate values, and historical checkpoint replay | new runs lack the array |

## 7. Preservation tests, written before the code

- Each existing run kind opens with the same capabilities: recovered v1, native v1, ordinary 10-point anchored. Golden: the session flags and the editor payload.
- Saving, clearing and Apply on a recovered run produce byte-identical `keypoints_roi`, `usable_keypoints`, `keypoint_origin` and `keypoint_manual_edit` before and after the change.
- A historical checkpoint that lists `training_eligible` still applies and recovers.
- An unanchored run can be set to `approved`, but `_approve_authoritative_refined_keypoints` is never called for it, and the registry authority projection is unchanged.
- An anchored 19-point run behaves like a 10-point one: approval runs the authority step, and export reads it through the normal path. Export and training reading 19 points through `resolve_keypoint_labels_from_attrs` is still unverified, so this is checked first.
- The reader refuses a historical run whose `training_eligible` and `usable_keypoints` disagree.
- Tampered or stale cases: a crop claiming to be anchored without `roi_coordinates_full`, or with the wrong shape, is unanchored. A native v2 run whose referenced crop changed is refused.

## 8. Sequence: separate PRs, each with green CI

1. `crop_anchoring` plus preservation tests. Behaviour unchanged.
2. Per-point provenance arrays and tail refresh allowed on anchored runs, gated by `crop_anchoring`.
3. `apply_review_status` split; unanchored runs become reviewable at run level.
4. Native seeding v2 (anchored), and the native workflow's docs.
5. Retire `training_eligible` writers; add the compatibility reader; shrink the ratchet baseline.
6. Ratchet extension (section 6).
7. Deferred by the user: anchored successors for the 7 native RedScare runs.

The collaborator guide, catalogue and reader change with steps 3 and 5: "approved runs, and `usable_keypoints` rows, for every skeleton".

## 9. Stamp `pending` when a keypoint run is created

Detection and subject-mask runs write `pending` when they are created. Keypoint runs do not, so "not looked at yet" is shown by having no status at all. Every producer of a refined keypoint run writes `pending` through `write_keypoint_review_status` when it creates the run. That covers refinement, the native seeding workflow (v2, section 3), and the recovered producer for new versions. Existing runs are not backfilled. Readers treat a missing status as `pending`, through one shared reader, and the catalogue, guide and reader document that.

This goes into the sequence as step 1b: a small PR, with a test for each producer.

## 10. Detection, subject-mask and crop review get the same treatment

Decided by the user, 2026-12-09. Each review type gets what keypoints got in #528:
- one code module that defines its states and is the only code that writes them;
- the CI check stops new copies of the state list and new direct writes.

All four review types use the same four words (`pending`, `needs_review`, `approved`, `rejected`). So the list lives once, in a shared review-state module, and each review type has its own writer for its own attribute:
- `keypoint_review_status`;
- the detection review status;
- `component_review_statuses` for masks;
- the crop review status.

No stored data changes. Today's copies, 25 of them in the #528 baseline, move onto the shared list, and the baseline shrinks to zero. Each review type is its own PR, with a writer inventory and preservation tests first, as in #528. This starts after #528 merges, because it extends #528's module and ratchet.

## 11. Several approved runs per training zarr: choose by skeleton, not by slot

Decided by the user, 2026-12-09: a training zarr may hold several approved runs, for example one per skeleton. 45 of the 78 training zarrs with keypoint runs already hold more than one skeleton. `2026-06-23T16-01-09Z_arena_1_RedScare_training.zarr`, for example, has `traditional_v2`, `traditional_v3` and `head_tail11_fins_v2` runs. No zarr has more than one approved run yet.

The review state is already stored on each run. What assumes one run per zarr are three single-slot selectors:
- `refined_keypoints_runs.attrs.authoritative_run`, set by approval through `palette approve`;
- `keypoints_runs.attrs.latest`, read by training preparation (`prepare_keypoint_training_from_registry.py:760`);
- `refined_keypoints_runs.attrs.keypoint_review_status_latest`.

Two approved skeletons in one zarr would overwrite each other's slot.

Proposal:
- **In training zarrs** (`zarr_purpose == "training"`), consumers choose runs by skeleton identity plus `approved`, read from each run. They do not read a single slot.
- **Approval in a training zarr** records the review and sets no selector. This is the second job of `apply_review_status` (section 4) being skipped by zarr purpose, not by anchoring.
- **Analysis zarrs** keep their single selected run, because they hold one model's output.
- **Existing slots** are left as they are. Nothing stored changes.
- **Training preparation** asks for a skeleton explicitly when a zarr holds more than one, and refuses an ambiguous request instead of guessing.

Still to verify before building: every reader of the three slots in training zarrs. #528's ratchet pattern can stop new single-slot reads there.

## Open questions

None at the moment.

## Decision log

- 2026-12-09: the user chose one convention for keypoint review flags, kept `rejected` (PR #528), required no 19-point special case for future training data, and kept recovered runs editable. Draft opened.
- 2026-12-09: the user deferred the 7 native RedScare runs.
- 2026-12-09: the user decided `pending` is the explicit "not looked at yet" state for keypoints too, not a synonym of `needs_review`. PR #528 was revised to keep it (c7a87fddd). New keypoint runs should be stamped `pending` when they are created (section 9). Runs with no status are read as pending.
- 2026-12-09: the user decided detection, subject-mask and crop review get the same treatment as keypoints (section 10).
- 2026-12-09: the user decided a training zarr may hold several approved runs (section 11).
- 2026-12-19: the user asked the training-data-export session to build step 1, then step 3 together with section 11. Step 1 built: `crop_anchoring` and `crop_anchoring_gaps` in `fisheye.shared.keypoint_review_state`; the editor and the tail-refresh gate read it. A read-only census of all 334 refined keypoint runs under the recordings root found no run whose editor mode changes (183 anchored, 45 recovered and 7 native crop-only, 99 with no crop run, which the editor cannot open before or after). Malformed crops that are neither anchored nor a valid crop-only contract are now refused instead of opened with a guessed 640x640 frame; no stored run is such a crop.
- 2026-12-19: step 3 and the review half of section 11 built (stacked on step 1). `apply_review_status` always records the review; `palette approve` and the single-run slots run only for an anchored run outside a training zarr. Unanchored runs are reviewable for training only (any other intended use is refused) and are not synced to the registry's refined_keypoints step. Every writer of `keypoint_review_status_latest` goes through `record_keypoint_review_status_latest`, which never sets it in a training zarr; the vocabulary ratchet now forbids direct writes of that slot. Found while building: the registry view `keypoint_quality_current` keeps one current run per (dataset, keypoint method), not per skeleton, and training preparation selects through it. Choosing by skeleton in training preparation is the next PR; it reads the per-run `keypoint_quality` table rows and needs no schema change.
- 2026-12-20: the user asked for a per-point origin code for model predictions, so TailCycleNet candidate runs (design PR #567) can say which points a model placed. One codebook now lives in `fisheye.shared.keypoint_origin`: missing 0, recovered_head 1, mask_derived 2, manual 3, existing_keypoint 4, model_prediction 5. Codes are append-only. Each run still declares only the codes it uses in `keypoint_origin_codes`; existing producers write byte-identical codebooks (the recovered review-contract digest binds them). Origin stays separate from review: an untouched model or mask-derived point on an approved, usable row is reviewed and keeps its origin. This is only the per-run codebook; the merged-set label-origin format (section 10) is not designed yet.
- 2026-12-21: the user approved a per-point "not visible" mark, because a seeded row whose model point fell outside the crop holds NaN and Save refuses an incomplete row. The codebook owner (training-data-export) assigned `manual_not_visible` = 6: the point is stored as NaN with `keypoint_manual_edit` set; `missing` keeps meaning nobody supplied a point. The editor (key V) offers it only on a run with both origin arrays whose `keypoint_origin_codes` already declares the code; the codebook is never extended on first use, and recovered runs refuse it. A save that marks a point uses checkpoint payload schema v2 (v1 plus `not_visible_points`); every other save keeps the v1 bytes. How training exporters read code 6 is the codebook owner's, not this change's.
- 2026-12-21: the user chose how training preparation picks runs by skeleton (the other half of section 11): read the training zarrs directly now, then make the registry record skeleton and per-run review state as a second PR. Built: `fisheye.training.reviewed_keypoint_selection` and the command `fisheye.utils.list_reviewed_keypoint_training_rows`. For one skeleton it takes the single run per zarr in the requested review state (default `approved`), lists only `usable_keypoints` rows with each point's origin, and refuses a zarr with two matching runs. It reads no single-run slot and opens the registry read-only, only to find the zarrs. Tested first against the live data (read-only): the existing tools cannot take the 19-point runs. `prepare_keypoint_training_from_registry` never returns the recovered zarrs (its registry filter needs downsampled full frames) and on a zarr with two skeletons follows `keypoints_runs.latest`; the merged exporter refuses the mask-tail crop runs (`source_bbox_norm_coords`, no `bbox_norm_coords`). Those tools are unchanged here. The TailCycleNet retrain reads the per-recording zarrs through its own converter, so it needs this listing and no merged set. At the time: 52 runs of `pose_skel_head_tail11_fins_v2` in 17 zarrs, 3 approved (658 usable rows), no zarr with two approved runs.
- 2026-12-21: second step of section 11, the registry side. Registry migration 087 (additive) adds `skeleton_id` and `keypoint_count` to `keypoint_quality` and the view `keypoint_quality_current_by_skeleton`: one current run per (dataset, keypoint method, skeleton). The quality extractor fills both columns for every refined run it already lists. `keypoint_quality_current` is deliberately left as it is, because code older than 087 keeps reading it and must see the same rows (the registry owner's advice). Rehearsed on a copy of the live registry: 0.05 s, the 517 rows and the old view unchanged, integrity ok. Not in this step: (a) rows for the 19-point mask-tail runs, which the extractor still skips because they name their source as `source_seed_run`; adding them puts NULL-method rows into the old view, so readers that take one row per dataset move to the by-skeleton view first; (b) refreshing `keypoint_quality` when a crop-only run is approved; (c) applying 087 to the live registry and refreshing existing rows, which the registry owner runs on the user's word.
- 2026-12-22: first reader moved to the by-skeleton view. `prepare_keypoint_training_from_registry` now selects registry quality rows from `keypoint_quality_current_by_skeleton`. With `--skeleton-id` it takes the dataset's current run of that skeleton even when a newer run of another skeleton exists, and it resolves the refined run in the Zarr among runs of that skeleton, so the stale-row check still compares like with like. Without `--skeleton-id` it stops when one dataset has runs of more than one skeleton that pass the filters. Rows with no recorded skeleton (every existing row until the refresh) behave as before: one run per method, and the Zarr skeleton check decides. On a copy of the live registry the old and new tool print the same selection. Still to move: the data card, the crop pixel-contract migration, the training-source census, the batch review launcher and the refined-run tie repair.
- 2026-12-22: two more readers moved. `census_keypoint_training_sources` reads the by-skeleton view when the registry has it (a registry older than 087 is still read through `keypoint_quality_current`): a dataset with a current approved run of the target skeleton contributes only that run, so a second approved skeleton in the same Zarr no longer trips the duplicate-source refusal. `aggregate_keypoint_training_data_card` reads the by-skeleton view and ranks only the runs of the manifest row's `skeleton_id` when it states one. On a copy of the live registry the census selects the same 68 rows in the same order as before. Left on `keypoint_quality_current` on purpose, with the reasons in `docs/keypoint_multi_skeleton_training_selection_todo.md`: the batch review launcher, the refined-run tie repair, the crop pixel-contract migration, the registry integrity check and the two display tools.
- 2026-12-22: the 19-point runs get registry rows. (a) The quality extractor lists a refined run that names its source as `source_seed_run` (every mask-tail run); the row has no keypoint method, because seed runs declare none. (b) For a run with none of the usual creation attributes it takes `palette_run_started_at_utc` as the creation time. Without it every unreviewed mask-tail run was dated by the refresh itself and outranked an approved one. (c) The keypoint-quality backfill/refresh and the integrity check opened the Zarr with `consolidated=False`, which this Zarr version rejects, and then fell back to consolidated metadata; a review written after the last consolidation was invisible. Both now read unconsolidated metadata. (d) Approving a crop-only run refreshes the dataset's `keypoint_quality` rows and nothing else: no `refined_keypoints` step and no performance rows. Rehearsed on a copy of the live registry, refreshing the 170 training Zarrs on `/groups` (Zarrs opened read-only): 52 nineteen-point rows in 17 datasets, 3 approved with 658 usable rows, and each approved run is the current run of its skeleton. `keypoint_quality_current` gains 16 rows with no method (one per dataset that has only mask-tail runs under that partition) and loses none. Known exposure: `review_keypoints_batch` run with neither `--pose-schema` nor `--refined-run` takes the most recently reviewed current run per dataset, which for the RedScare arena_1 training Zarr is now a 19-point run. Not in this step: applying any of this to the live registry, which the registry owner runs on the user's word.
- 2026-12-24: the user decided that a row with a hidden head point is not dropped from training data: "for training data heading shouldn't matter". Before, a row whose swim bladder or an eye was marked not visible failed the head-triangle check, was saved with `usable_keypoints` false, and was left out of training listings without a message. Now, in a training store (`*_training.zarr`), the triangle check does not apply to such a row: it is usable when at least one point is placed and the placed points pass the confidence check. Its `geometry_valid` stays false, its triangle metrics stay NaN and it gets no `geometry_issue` reason, because no triangle was checked. Unchanged: rows without a mark; rows whose three head points are all placed (the triangle check applies in every store); marked rows outside a training store; immutable runs, which refuse the mark. The rule is applied when a row is saved, in `save_roi_correction` (`head_triangle_check_applies`). Not in this step: the merged exporter, which still refuses a selected row with a NaN point, the loader, and the generators' codebooks.
- 2026-12-24: the merged keypoint export carries rows with a point marked not visible. The user approved the format change with "Okay, lets do it", after confirming that the new array is inside the export zarr and is not a sidecar file. The export writes `keypoints_runs/<run>/keypoint_visibility` (uint8, rows by points): 2 where the point was placed, 0 where it has no position. Where it is 0 the stored x and y are the placeholder 0. A point is 0 only where the source run's `keypoint_origin` says `manual_not_visible` and the run declares that code, and at every point of a box-only row. The box of a row with marked points is computed from its placed points. Still refused, with the rows named: any other point without a position, a marked point that still has coordinates, and a marked row with fewer than two placed points. The loader reads the array in place of the constant 2 and computes the same box. An export without the array reads as before: every point of a row with keypoints is placed. The storage version goes from 3 to 4 (`palette.merged_keypoint_training`) and from 1 to 2 (`palette.legacy_merged_keypoint_training_storage`). Not in this step: the per-recording stores, the editor, the generators' codebooks, and two tools that still refuse a marked row (`materialize_pose_head_crops`, `export_acquisition_crop_pose_training_zarr`).
- 2026-12-24, after review of the two entries above: four changes. (1) A point marked not visible is stored empty (NaN) in the merged export's `keypoints_roi`, not as 0; the points of a box-only row stay 0. The user agreed to "store 'no position' for a hidden point, and make the loader refuse a set newer than it understands" with "I agree". The loader and the validator now refuse a merged keypoint set whose storage version is newer than the newest they know (3 and 4, legacy 1 and 2). A trainer checkout from before this date reads no version: given a marked point it treats the row as having no labels (with augmentation on it stops on the row; with augmentation off it uses the image as background). (2) The export, the validator and the source census refuse or report a row with a marked point whose box from the placed points is under 8 crop pixels in width or height, because such a row trains as background; the value is the maintainer's to change. (3) The save rule from the first entry of this date needs two placed points, not one, to match the box rule: with fewer the row is saved not usable, its reason gains `fewer_than_two_placed_points`, and the save response carries `not_usable_notice`. Row state is computed at save and written unchanged at Apply, so the labeling server is deployed with no unapplied keypoint saves. (4) When augmentation filters out every label of a sample, the loader returns a sample with no labels where it used to raise.
- 2026-12-24: the user decided what mask-seeded keypoints look like: "for what we seed from the masks, we shouldn't use the 19 keypoint skeleton but should make a new skeleton that does not have the pectoral fins. The pectoral fins, while visible some of the time, is generally difficult to get so reliable in the current rig that they can be seen most of the time. We should have a 15 keypoint skeleton instead that we seed from these masks, including the pigmented ones that we are seeding soon." Built: pose schema `head_tail11_v1` (skeleton `pose_skel_head_tail11_v1`), the 19 points of `head_tail11_fins_v2` without indices 14-17, same order, so `snout_tip` is index 14. Both mask-tail generators take it as `--pose-schema head_tail11_v1`, with either head source; the default stays the 19-point layout and no stored run is converted or changed. It has its own recipe id (`recovered_head_oriented_subject_shape_snout_tail11_no_fins_arclength_continuous_px_v1`, continuous pixel-edge only) and run names (`head_tail11_seed_<version>`, `head_tail11_edit_<version>`). Its runs declare `manual_not_visible` in `keypoint_origin_codes` from creation. This narrows the 2026-12-21 rule that recovered runs refuse the mark: a crop-only run takes it only when the codebook bound by its `initial_contract_sha256` declares the code and the `training_row_policy` bound by the same digest is the not-visible one (`all_points_finite_inside_crop_or_marked_not_visible_and_usable`), which holds for no 18- or 19-point run, so those refuse as before and no codebook is extended. Selection by skeleton, the registry quality extractor and the editor read the skeleton from the run and needed no change (no registry migration). Not built: mask-Apply tail successors for the 15-point layout. A body-mask Apply publishes no successor for it and writes nothing to the existing version, so a marked point is never overwritten and its row stays usable; a masks-head version records the usual refusal and is reported outdated, and for a keypoints-head or recovered version the tail-refresh step fails with "Unsupported tail landmark schema". How a save and the merged export treat a row with a marked point is a separate change (PR #672), not part of this one. Details: `docs/training/recovered_mask_tail_review.md`, "The 15-point layout without the pectoral fins".
- 2026-12-24: the user decided which marked rows of the 15-point layout are usable. Review had found that, with the earlier rule alone, a 15-point training row was usable with the swim bladder and both eyes marked, or with only two tail points placed 1 px apart, and that the merged export's 8 px box floor never reaches these rows because mask-derived versions leave through the listing tool. Asked whether both the swim-bladder point and the tail base should be required, he first checked the term, "by anchor you mean the base of the swimbladder most caudal to the eyes direction right", was told that this is `tail_base` (the most caudal point of the swim-bladder mask's outline along the body axis, projected onto the centreline) while `swim_bladder` is the mask's centre, and answered "I agree". He asked to be reminded of the 8 px rule and did not change it. Built, for a row of `head_tail11_v1` in a training store that has a point marked not visible: (1) `swim_bladder` and `tail_base` must both be placed, else the row is saved not usable with reason `required_point_not_placed` and a notice naming the point; (2) any other point may be marked; (3) the box of the placed points, from the merged export's own box function, must be at least `MIN_MARKED_ROW_BOX_SIDE_PX` (8 px) wide and high, else reason `placed_points_too_close_together`; (4) the two-placed-points rule still applies first. The rules sit in the layout table of `fisheye.training.mask_tail_keypoints` and follow the run's declared schema, not its point count. Every other skeleton keeps the earlier save rule exactly. Not done here: the floor at save for marked rows of other skeletons. With it, nine tests of the earlier rule's own file fail, because their fixture rows sit a few pixels apart in a 16 x 12 px crop; that is a change to that rule and its tests, to be made with its owner.
