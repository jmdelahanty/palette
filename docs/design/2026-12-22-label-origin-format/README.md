# Label origin in merged training sets

- **Status:** draft. Nothing here is built. The user asked for the design on 2026-12-21 ("Yes please"); the open questions at the end are his.
- **Owner:** training-data-export session (for the user); last reviewed 2026-12-22.
- **Requested by:** the user, after tailcycle-net and the decision-model work both asked which labels in a training set a person made, which a model made, and which nobody looked at.
- **Builds on:**
  - [2026-12-09 one keypoint labelling workflow](../2026-12-09-one-keypoint-labelling-workflow/README.md), sections 10 and 11.
  - `fisheye.shared.keypoint_origin` (PR #573, #602): the per-run keypoint origin codes.
  - `fisheye.shared.refined_detect_curation`: `REFINED_SOURCE_KIND_CODE_MAP` and `manual_edit_flags` for boxes.
- **Supersedes:** nothing.
- **Does not block:** the first TailCycleNet retrain. It reads per-recording training Zarrs through its own converter, where the per-run origin arrays already exist.

## Decision asked for

Merged training sets gain one optional block, the same shape for keypoints, boxes and mask components, that says for every label where its value came from and whether a person changed it. It is written only under a new version of each merged-set contract. Existing sets are not rewritten, and a set without the block means "origin unknown", never "made by a person".

## What exists today (main 8f08f6ba3)

### Per-run stores already record origin

| Label kind | Where | Arrays | Codes |
|---|---|---|---|
| Keypoints (19-point and TailCycleNet candidate runs) | `refined_keypoints_runs/<run>` | `keypoint_origin` (rows × points), `keypoint_manual_edit` (rows × points) | `fisheye.shared.keypoint_origin`: missing 0, recovered_head 1, mask_derived 2, manual 3, existing_keypoint 4, model_prediction 5, manual_not_visible 6. Each run declares the codes it uses in `keypoint_origin_codes`. |
| Boxes | `refined_detect_runs/<run>/instances` | `source_kind_codes`, `manual_edit_flags` (one per box) | `REFINED_SOURCE_KIND_CODE_MAP`: none 0, raw_detect 1, interpolated 2, manual 3. |
| Mask components | `refined_subject_masks_runs/<run>` | per-component review status in `component_review_statuses` | I have not checked what the mask stores record per row and component about edits. See open question 3. |

The 5-point and 10-point keypoint runs have neither keypoint array. Their origin is not recorded anywhere.

### Merged sets drop it

- The merged pose exporter (`fisheye.utils.export_keypoint_training_zarr`) writes no `keypoint_origin` and no `keypoint_manual_edit`. A text search of the module finds neither name. It records, per source Zarr, where rows came from (`source_kind`, source paths, binding JSON). It holds no per-point visibility: for materialized sources it admits only rows where every point has visibility 2 (`row_gate_policy: all_keypoints_visibility_2`), so a row with a hidden point is left out today.
- The merged detect exporter reads `source_kind_codes` and `manual_edit_flags` to validate its inputs (`export_detect_training_zarr.py:780-822`). I have not checked whether it copies them into the merged set.
- `fisheye.utils.list_reviewed_keypoint_training_rows` (PR #616) is not a merged set, but it already lists per-point `origin_code`, `origin` and `manual_edit` for approved rows. This design uses the same three names.

### Origin is not review

Settled on 2026-12-19 and kept here:

- **Reviewed** means the run is approved and the row is in `usable_keypoints`. An untouched mask-derived point on such a row counts as reviewed.
- **Origin** says who or what produced the value. That untouched point's origin stays `mask_derived`.
- A person's clear is recorded as `manual` with the edit flag set, not as `missing`.
- A point a person marked not visible is `manual_not_visible`; its coordinates are NaN.

### What consumers asked for

- **TailCycleNet** weights label sources differently in training, and maps `manual_not_visible` to its status `missing` and a never-placed point to no row at all.
- **Decision-model**, per row, per point for keypoints, per component for masks:
  1. the producing model run and its digest;
  2. the value before a person touched it, or a pointer to it;
  3. edited, yes or no;
  4. a separate "a person inspected it" flag, to tell inspected-and-unchanged from never looked at;
  5. reviewer and review time.

### What cannot be answered from stored data today

These were found in earlier sessions and not re-checked for this document:

- In-place keypoint edits keep no before-values, only that an edit happened.
- Box saves are last-write-wins.
- Mask edit events store areas, not pixels.
- Keypoint edit records name the editor as "unknown"; attribution lives only in the labeling store.
- Nothing records that a person looked at a row without changing it.

## Design

### 1. One block, three label kinds

Each merged set may hold a group `label_origin` with:

| Item | Shape | Meaning |
|---|---|---|
| `origin_code` | one value per label: rows × points for keypoints, one per box, rows × components for masks; `int8` | Where the stored value came from, as a code from the declared codebook. `-1` means the source run recorded no origin. |
| `edited_by_person` | same shape; `bool` | A person changed this label after it was first produced. False where `origin_code` is `-1`. |
| attribute `origin_codebook` | name → code | Exactly the codes that appear, taken from the label kind's shared codebook. |
| attribute `schema` | | `palette.training.label_origin`, version 1, and the label kind. |

Rules:

- **The codes are the per-run codes, unchanged.** Keypoints use `fisheye.shared.keypoint_origin`; boxes use `REFINED_SOURCE_KIND_CODE_MAP`. A merged set never renumbers. Its codebook is the union of its sources' codebooks, and the exporter refuses a source value that its run did not declare (the listing tool already does this).
- **`-1` is not a shared code.** It exists only in merged sets, for rows from a run that has no origin arrays. The shared `missing` (0) keeps its meaning: the point was never placed.
- **All or nothing per set.** A set either carries the block for every row or does not carry it. A reader that finds no block treats every label's origin as unknown.
- **Row admission does not change.** The block describes the rows a set already admits. For materialized sources the merged pose set admits only rows whose points are all visible, so `manual_not_visible` and `missing` cannot appear there until that row gate changes (open question 4). The codes are still carried in the codebook rules above, so nothing needs renumbering when it does.

### 2. Facts about a run are stored once per source run, not per label

The merged pose set already has a source index (one entry per source Zarr). It gains, per source run:

| Field | From |
|---|---|
| refined run name, skeleton, keypoint count | the run |
| review state, method, intended use, reviewer, review time | the run's `keypoint_review_status` |
| pointer to the values before a person edited | `source_seed_run`, `source_keypoints_run` or `source_model_prediction`, whichever the run declares; absent otherwise |
| the imported prediction run and its manifest digests | the run's `source_model_prediction`, for runs whose codebook includes `model_prediction`. The model is named by that prediction run, not copied here. |

This answers decision-model items 1, 2 (as a pointer), 3 and 5. The pointer is honest about its limit: where edits were made in place and the seed run was later changed or removed, the before-value is gone, and the field says so by being absent.

### 3. "Inspected" is left out of version 1

No store records that a person looked at a row without changing it. Version 1 does not carry the flag, and no exporter may derive one (for example from "the run is approved"). If the editor starts recording row views, version 2 adds `inspected_by_person` with the same shape.

### 4. New contract versions, old sets untouched

- Each merged-set contract that adopts the block gets a new version. For pose that is the storage declaration `palette.merged_keypoint_training`, which readers already branch on (`export_keypoint_training_zarr.py:4138`).
- Under the old version the exporter's output must stay byte-identical. That is the preservation test, written first.
- No backfill of existing sets. A set that needs origin is exported again.

### 5. Who does what

- This session: the shared module (schema constants, codebook union, validation) and the merged pose exporter.
- palette-training-data: adopts the block in its builders and reviews the format before it is fixed.
- palette-labeling: keeps writing the per-run arrays the editor already writes; nothing new until "inspected" is decided.
- tailcycle-net: its converter reads per-run arrays today and can read the block when it consumes a merged set.

## Change classification

Schema change to merged training sets, additive and versioned. Must stay identical: every array and attribute of a set exported under the current contract version; the per-run origin arrays and codebooks; row selection.

## Sequence, one PR each

1. `fisheye.shared.label_origin`: schema id and version, codebook union, validators, tests.
2. Merged pose exporter writes the block under a new contract version; old version byte-identical; refusals tested (undeclared code, missing arrays on a run that declares a codebook).
3. Merged detect exporter, after checking what it copies today.
4. Mask components, after open question 3.
5. Readers and the data card report origin counts.

## Open questions

1. **Untouched model predictions on an approved row.** By the 2026-12-19 rule they count as reviewed, like untouched mask-derived points, and would be exported as labels with origin `model_prediction`. Is that what you want for TailCycleNet candidates, or should an approved row export only the points a person placed or changed?
   - tailcycle-net's reading (2026-12-22, against `annotation_format.md` at 6f39088): TailCycleNet declares who made the labels once per session (`labels = "annotated" | "tracked"`), not per point, and says a session that is both should be split. If untouched predictions export as labels, its converter must do one of:
     - (a) drop untouched `model_prediction` points and keep `manual` and `manual_not_visible`, leaving mask-derived and the other historical origins as they are;
     - (b) call the whole session "annotated", which lets machine points in under a human label;
     - (c) split each row's points into a "tracked" session and an "annotated" session over the same pixels, which duplicates the groups.
   - For TailCycleNet candidates, its own predictions fed back as "annotated" targets teach it nothing new. tailcycle-net is putting the choice to the user. `origin_code` serves any of the three.
2. **"Inspected".** Should the editor start recording that a person viewed a row, so a later version can carry the flag? It is new work in the labeling servers.
3. **Mask components.** Which origins matter for a mask component (model output, a person's edit, copied from another frame)? There is no shared codebook for masks yet.
4. **Rows with a hidden point.** Merged pose sets leave them out today. TailCycleNet wants "a person marked it hidden" as a label. Should a new pose contract version admit such rows with per-point visibility, or do those labels only ever travel through the per-recording converter? tailcycle-net confirmed its converter takes the per-recording route, so this question matters only for other consumers of merged pose sets.

## Decision log

- 2026-12-22: tailcycle-net read the draft against its annotation format: nothing contradicts it (code 6 maps to its `missing`, code 0 to no row, `-1` to unknown). Its per-session label source is recorded under open question 1.
- 2026-12-22: opened as a draft. Chosen without asking, because they follow from earlier decisions: codes are never renumbered; `-1` marks "origin not recorded" in merged sets only; all or nothing per set; no backfill; "inspected" is not derived.
