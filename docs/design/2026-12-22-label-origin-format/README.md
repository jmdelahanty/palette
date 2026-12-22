# Label origin in merged training sets

- **Status:** draft, second revision. Nothing here is built. The user asked for the design on 2026-12-21 ("Yes please"); the open questions at the end are his.
- **Owner:** training-data-export session (for the user); last reviewed 2026-12-22.
- **Requested by:** the user, after tailcycle-net and the decision-model work both asked which labels in a training set a person made, which a model made, and which nobody looked at.
- **Reviewed by:** tailcycle-net and palette-training-data, both on 2026-12-22. Their findings are in the decision log.
- **Builds on:**
  - [2026-12-09 one keypoint labelling workflow](../2026-12-09-one-keypoint-labelling-workflow/README.md), sections 10 and 11.
  - `fisheye.shared.keypoint_origin` (PR #573, #602): the per-run keypoint origin codes.
  - `fisheye.shared.refined_detect_curation`: `REFINED_SOURCE_KIND_CODE_MAP` and `manual_edit_flags` for boxes.
  - `docs/subject_mask_training_artifact_contract.md`: `label_origin_codes` in merged mask sets.
- **Related drafts:** #617 (keypoint seeds derived from masks) and the SAM 3 seed design. Both raise the same question as open question 1 here.
- **Supersedes:** nothing.
- **Does not block:** the first TailCycleNet retrain. It reads per-recording training Zarrs through its own converter, where the per-run origin arrays already exist.

## Decision asked for

Every merged training set says, for every label, where its value came from and whether a person changed it, under three rules:

1. the codes come from a declared codebook and are never invented at export;
2. "not recorded" is its own value, never "made by a person" and never "made by a model";
3. a set is exported again to gain or correct origin; existing sets are not rewritten.

The three label kinds do not start from the same place, so the work differs:

| Label kind | Merged sets today | What this design changes |
|---|---|---|
| Keypoints | No origin at all | Add two arrays, under a new contract version. |
| Boxes | Origin and edit flag present, but invented when the source has none | Stop inventing. No new arrays. |
| Mask components | An origin field with its own codebook, always written as `auto` | Make the existing field truthful. No second field. |

## What exists today (main 8f08f6ba3)

### Per-run stores

| Label kind | Where | Arrays | Codes |
|---|---|---|---|
| Keypoints (19-point and TailCycleNet candidate runs) | `refined_keypoints_runs/<run>` | `keypoint_origin`, `keypoint_manual_edit` (rows × points) | `fisheye.shared.keypoint_origin`: missing 0, recovered_head 1, mask_derived 2, manual 3, existing_keypoint 4, model_prediction 5, manual_not_visible 6. Each run declares the codes it uses in `keypoint_origin_codes`. |
| Boxes | `refined_detect_runs/<run>/instances` | `source_kind_codes`, `manual_edit_flags` (one per box) | `REFINED_SOURCE_KIND_CODE_MAP`: none 0, raw_detect 1, interpolated 2, manual 3. |
| Mask components | `refined_subject_masks_runs/<run>` | `edit_applied` (rows × components, bool) | No per-label origin code. Review is per component per run, in `component_review_statuses`. |

Cautions:

- The 5-point and 10-point keypoint runs have neither keypoint array. Their origin is not recorded anywhere.
- `edit_applied` is classed as `draft_edit_state_not_scientific_measurement` by the mask coordinate publication (`refined_subject_mask_coordinate_publication.py:3635`). Nobody has checked that the web editor's Apply sets it on every row it changes.
- No store keeps a mask's pixels from before an edit.

### Merged sets

- **Pose** (`fisheye.utils.export_keypoint_training_zarr`): writes no `keypoint_origin` and no `keypoint_manual_edit`. It records, per source Zarr, where rows came from (`source_kind`, source paths, binding JSON). It holds no per-point visibility: for materialized sources it admits only rows where every point has visibility 2 (`row_gate_policy: all_keypoints_visibility_2`), so a row with a hidden point is left out today.
- **Detect** (`fisheye.utils.export_detect_training_zarr`): the merged refined detect run already holds `source_kind_codes` and `manual_edit_flags` (written at lines 2444-2453). When a source lacks them the exporter fills them in: kind is `manual` if the source's `detection_source_type` is manual, otherwise `raw_detect`, and the edit flag is "kind is manual" (lines 1220-1230). That is an invented origin. Interpolated rows are refused.
- **Subject masks** (`fisheye.utils.export_subject_mask_training_zarr`): `source_index/label_origin_codes`, rows × components, with the codebook unknown 0, auto 1, manual_review 2, manual_training 3, interpolated 4, synthetic 5. It is required and validated. The exporter writes `auto` for every valid row and component whatever was edited or reviewed (line 973), so the field carries no information today.
- `fisheye.utils.list_reviewed_keypoint_training_rows` (PR #616) is not a merged set, but it already lists per-point `origin_code`, `origin` and `manual_edit` for approved rows.

### Origin is not review

Settled on 2026-12-19 and kept here:

- **Reviewed** means the run is approved and the row is in `usable_keypoints`. An untouched mask-derived point on such a row counts as reviewed.
- **Origin** says who or what produced the value. That untouched point's origin stays `mask_derived`.
- A person's clear is recorded as `manual` with the edit flag set, not as `missing`.
- A point a person marked not visible is `manual_not_visible`; its coordinates are NaN.

### What consumers asked for

- **TailCycleNet** weights label sources differently in training. It maps `manual_not_visible` to its status `missing`, and a never-placed point to no row at all.
- **Decision-model**, per row, per point for keypoints, per component for masks:
  1. the producing model run and its digest;
  2. the value before a person touched it, or a pointer to it;
  3. edited, yes or no;
  4. a separate "a person inspected it" flag, to tell inspected-and-unchanged from never looked at;
  5. reviewer and review time.

### What cannot be answered from stored data today

Found in earlier sessions and not re-checked for this document:

- In-place keypoint edits keep no before-values, only that an edit happened.
- Box saves are last-write-wins.
- Mask edit events store areas, not pixels.
- Keypoint edit records name the editor as "unknown"; attribution lives only in the labeling store.
- Nothing records that a person looked at a row without changing it.

## Design

### 1. Keypoints: two new arrays in merged pose sets

Under a new version of the storage declaration `palette.merged_keypoint_training` (readers already branch on its version, `export_keypoint_training_zarr.py:4138`):

| Array | Shape | Meaning |
|---|---|---|
| `keypoint_origin` | rows × points, `int8` | The per-run code, unchanged. `-1` where the source run has no origin arrays. |
| `keypoint_manual_edit` | rows × points, `bool` | A person changed the point. Not meaningful where `keypoint_origin` is `-1`. |

- The names are the per-run names. They are deliberately not called `label_origin`, which the mask contract already uses.
- The set's `keypoint_origin_codes` attribute is the union of its sources' codebooks. The exporter refuses a value its run did not declare, as the listing tool does.
- All or nothing per set: every row has the arrays, or the set is on the old version.
- Under the old version the exporter's output stays byte-identical. That preservation test is written first.
- Row admission does not change. `manual_not_visible` and `missing` cannot appear in a set built from materialized sources until that row gate changes (open question 4).

### 2. Boxes: stop inventing origin

Merged detect sets keep their two arrays and their names. The change is to the fill-in for sources that lack them. It is an enforcement correction, separate from the additive keypoint work, and it needs the user's answer (open question 5) because the box code table has no "not recorded" value today: `none` (0) already means a frame with no box (`refined_detect_curation.py:2108`).

### 3. Mask components: make the existing field truthful

`source_index/label_origin_codes` stays the one origin field for masks; no second group is added. Its codes cannot be "the per-run codes, unchanged", because mask runs have no per-label code. The value is derived at export, and the derivation rule is the design work:

- from `edit_applied` and the run's seed provenance, once it is confirmed that `edit_applied` is set on every edited row;
- settled together with the SAM 3 seed design, which adds a per-row, per-component `seed_valid` for the same gap, and with #617;
- until then the exporter should write `unknown` (0) instead of `auto`, because `auto` is a claim it cannot support. That is also an enforcement correction and is part of open question 3.

### 4. How a reader tells "unknown" apart

| Value | Where | Meaning |
|---|---|---|
| `-1` in `keypoint_origin` | merged pose sets only | The source run recorded no origin for this point. |
| `0` (`missing`) in `keypoint_origin` | per-run stores and merged pose sets | Origin is known: nobody placed the point. |
| `0` (`unknown`) in `label_origin_codes` | merged mask sets | Origin of this component is not known. |
| no arrays at all | a merged pose set on the old contract version | Nothing is known about any point. |

A reader must not read `keypoint_manual_edit` where `keypoint_origin` is `-1`.

### 5. Facts about a run are stored once per source run

Each merged set's source index gains one entry per (source Zarr, run), because one per-recording store can hold several refined runs of one kind (for example body masks in one run, eyes and swim bladder in another).

| Field | From |
|---|---|
| refined run name; skeleton and keypoint count for keypoints | the run |
| review state, method, intended use, reviewer, review time | the run's review status; per component for masks |
| pointer to the values before a person edited | whichever the run declares of `source_seed_run`, `source_keypoints_run`, `source_model_prediction`; absent otherwise. Draft #617 proposes a fourth kind, `source_mask_derivation`; possible, not settled. |
| the imported prediction run and its manifest digests | the run's `source_model_prediction`. The model is named by that prediction run, not copied here. |

- Merged mask export first combines split runs into one (`assemble_refined_subject_masks`). The entry must point through the assembled run to the runs people reviewed, or the reviewer and time are lost.
- The pointer is honest about its limit: where edits were made in place and the seed was later changed or removed, the before-value is gone, and the field is absent.

This answers decision-model items 1, 2 (as a pointer), 3 and 5.

### 6. "Inspected" is left out

No store records that a person looked at a row without changing it. No exporter may derive such a flag, for example from "the run is approved". One risk to state plainly: merged mask export takes every row of an approved run and has no per-row review, so on a store where only some rows were checked, consumers will be tempted to read "edited" as "inspected". It does not mean that.

### 7. Who does what

- This session: the keypoint arrays in the merged pose exporter, and the source-index entries.
- palette-training-data: its builders write per-recording stores, not merged sets. Its part is that every run they create has its origin arrays and declared codebook from creation, so new stores never produce `-1`.
- palette-labeling: keeps writing the per-run arrays the editor already writes.
- Mask origin rule: decided with the SAM 3 seed design and #617, not here alone.
- tailcycle-net: its converter reads per-run arrays, and is unaffected until it chooses to read a merged set.

## Change classification

- Keypoints: additive, versioned schema change. Must stay identical: every array and attribute of a set exported under the current contract version; the per-run arrays and codebooks; row selection.
- Boxes and masks: enforcement corrections to values that are written today (an invented kind; `auto` for everything). Each is its own change with its own tests, and neither is started without the user's answer.

## Sequence, one PR each

1. Merged pose exporter: the two arrays under a new contract version; old version byte-identical; refusals tested.
2. Source-index entries per (source Zarr, run) for pose.
3. Boxes, after open question 5.
4. Masks, after open question 3 and the two related designs.
5. Readers and the data cards report origin counts.

## Open questions

1. **Untouched machine-made labels on an approved row. Answered 2026-12-22: they count as labels.** The user's reply, given in the palette-training-data session to "whether untouched model or mask-derived points on an approved row count as labels", was "That does imply approved." Approval covers every point on the row, including one nobody moved, and the point's origin stays what it was. This keeps the 2026-12-19 rule and also answers draft #617's question. What is still open is only how TailCycleNet's converter handles such points:
   - A real case, read from the Zarr on 2026-12-22: the TailCycleNet candidate run `tailcyclenet_seed_20261221_v1` in `2026_11_05_17_58_18_Cam2010094_training.zarr`, approved for training that day, has 133 usable rows and 2,527 points: 2,185 `manual` and 342 `model_prediction` left unchanged, none missing or marked not visible.
   - tailcycle-net's reading (against `annotation_format.md` at 6f39088): TailCycleNet declares who made the labels once per session (`labels = "annotated" | "tracked"`), not per point, and says a session that is both should be split. If untouched predictions export as labels, its converter must do one of:
     - (a) drop untouched `model_prediction` points and keep `manual` and `manual_not_visible`, leaving mask-derived and the other historical origins as they are;
     - (b) call the whole session "annotated", which lets machine points in under a human label;
     - (c) split each row's points into a "tracked" session and an "annotated" session over the same pixels, which duplicates the groups.
   - For TailCycleNet candidates, its own predictions fed back as "annotated" targets teach it nothing new. tailcycle-net is putting the choice to the user.
2. **"Inspected".** Should the editor start recording that a person viewed a row? It is new work in the labeling servers.
3. **Mask components.** Until a derivation rule is agreed, should merged mask sets say `unknown` instead of `auto` for every component? And is "a person edited this component on this row" enough to call it `manual_review`, given the cautions about `edit_applied` above?
4. **Rows with a hidden point.** Merged pose sets leave them out today. Should a new pose contract version admit such rows with per-point visibility? tailcycle-net's converter takes the per-recording route, so this matters only for other consumers of merged pose sets.
5. **Boxes with no recorded origin.** Today the merged detect exporter labels them `raw_detect` or `manual` from the source's type. Should it refuse such a source, or record "not recorded" with a new code?

## Decision log

- 2026-12-22: open question 1 answered by the user (relayed by palette-training-data, which recorded it in #617 at 06c617d73): untouched machine-made points on an approved row count as labels, origin unchanged. The converter choice for TailCycleNet stays open with tailcycle-net.
- 2026-12-22: second revision after palette-training-data's review, each point checked in the code:
  - merged detect sets already carry `source_kind_codes` and `manual_edit_flags`, and invent them for sources that lack them;
  - merged mask sets already have `source_index/label_origin_codes` with its own codebook, always `auto`;
  - mask runs record `edit_applied` per row and component and no origin code.
  - So the first revision's single new `label_origin` block for all three kinds is withdrawn: it would have duplicated the detect arrays and given mask sets two fields of one name. The design is now one set of rules with a different change per label kind.
  - Also from that review: source-index entries per (source Zarr, run); the assembled-mask-run pointer; the "unknown" table; palette-training-data's role reworded.
- 2026-12-22: tailcycle-net read the draft against its annotation format: nothing contradicts it (code 6 maps to its `missing`, code 0 to no row, `-1` to unknown). Its per-session label source is recorded under open question 1.
- 2026-12-22: opened as a draft. Chosen without asking, because they follow from earlier decisions: codes are never renumbered; `-1` marks "origin not recorded" in merged pose sets only; all or nothing per set; no backfill; "inspected" is not derived.
