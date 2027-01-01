# Keypoint Merged Row-Gate Contract
<!-- contract-meta
version: 1
status: draft
implementation: implemented
last_verified: 2026-02-27
-->

Purpose: define row-level inclusion semantics for merged pose training exports.

## Contract

1. Row inclusion is finalized at merged-export time.
2. Preferred mask is refined `usable_keypoints` from the refined run linked to the selected keypoint run.
3. If refined usable mask is unavailable, fallback is raw `detection_success`.
4. Pose loader must not apply an additional row drop for merged exports that already applied row gating.

## Policies

- `auto` (default): use refined usable mask when available, else raw success.
- `refined_usable`: require refined usable mask; fail if unavailable.
- `raw_success`: use raw `detection_success` only.
- `raw_success_plus_box_only`: use raw `detection_success` and also include
  `fish_present_no_keypoints` rows as box-only supervision (`keypoint_box_only=true`).

## Points without a position (2026-12-24)

Row inclusion is unchanged: a row is exported when the policy selects it. A
selected row may hold points a person marked not visible. The export does not
drop such a row and does not turn it into a box-only row. It writes
`keypoints_runs/<run>/keypoint_visibility` (uint8, rows by points; 2 placed,
0 no position), keeps a marked point empty (NaN) in `keypoints_roi`, and
computes the row's box from its placed points. Every point of a
`keypoint_box_only` row is 0 in the array and keeps its coordinates of 0.

A selected row that keeps its keypoints refuses the whole source when it has
a point without a position that is not marked `manual_not_visible` in a run
that declares the code, a marked point that still has coordinates, marked
points and fewer than two placed points, or marked points and a box from the
placed points under 8 crop pixels in width or height. The loader takes each
point's visibility from the array, gives a point with no position finite
coordinates with visibility 0, and must not drop the row.

Exports made before the array existed have none; every point of their full
rows is placed. The loader and the validator refuse a set whose storage
version is newer than the newest they know. Details:
`docs/training_data_workflow.md`, "Points without a position in a merged
keypoint export".

## Rows without a named pixel format (2026-12-25)

After the row gate, a `legacy_crop_keypoints` source leaves out the selected
rows whose crop pixels have no named format, in a crop run that names its
rows one by one (maintainer decision 2026-12-24;
`crop_consumer.crop_run_rows_excluded_for_unnamed_pixels`, rule
`palette.crop_rows_unnamed_in_a_run_named_by_row.v1`). Such a row is a
full-frame fallback row of an acquisition-hybrid crop run, or a crop-video
row whose own evidence contradicts its code. It is in no array of the
export, whatever policy selected it and whatever was labelled on it.

- Only a crop run of the acquisition-hybrid provider can have such rows; a
  crop run with no named row excludes nothing, and every other source
  exports exactly the rows the gate selected.
- `sample_count` and `row_gate_selected` of the source count the rows
  exported. `training_export.rows_left_out_for_unnamed_pixels` and the
  merged manifest's entry for the source (same key) say what was left out:
  the rule, the crop run's row count, the excluded rows with their count
  and the count by reason, and `left_out_rows`, the excluded rows the gate
  had selected. Neither is written for a source that leaves nothing out.
- A source whose selected rows are all excluded gives no row and stays
  listed, like a source the gate leaves empty.
- The `materialized_pose_crop` and `recovered_pose_crop` kinds are not
  covered (their run is not an acquisition-hybrid crop run).

See "unnamed rows stay out of merged training exports" in
`docs/training_data_workflow.md`.

## Provenance requirements

Merged keypoint run attrs must include:

- `method = "merged_export"`
- `row_gate_applied = true`
- `row_gate_policy = <policy|mixed>`
- `row_gate_counts = { ... }`
- `keypoint_visibility_semantics = {"0": "no_position_nan_where_marked_not_visible_0_on_box_only_rows", "2": "placed"}`
  (exports that carry `keypoint_visibility`)

Merged manifest/summary should include:

- requested and applied row-gate policy
- per-policy counts
- per-source row-gate details (selected/total/refined run when used)

## Rationale

- Keeps training rows aligned with manual review intent (`usable_keypoints`).
- Avoids hidden post-export row drops in loader.
- Makes row accounting deterministic and auditable.
