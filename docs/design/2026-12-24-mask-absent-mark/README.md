# An explicit "this part is absent" mark for subject masks

- **Status:** draft. The store, export and conversion half is implemented on branch `agent/palette/mask-absent-mark-store-20261224` (off `main` at `5dfce0939`). The labeling editor half is a separate PR.
- **Owner:** the user, who approved the design on 2026-12-24 (problem-tree node `pal-xy9x`; the labeling half is node `pal-ba9s`). Last reviewed 2026-12-24.
- **Builds on:** the seed-validity rules of PR #631 (`fisheye.shared.subject_mask_seed_validity`, `docs/refined_subject_masks_runs_contract.md`, "`seed_valid` semantics"), `docs/design/2026-12-23-sam3-retrain-export/README.md` (export options, `palette.training_selection_sha256.v2`, the COCO conversion).

## Problem

SAM 3 seeds masks into training stores. The seed run stores `seed_valid` `(N, C)`; the editable run made from it carries `seed_valid` and `edit_applied` `(N, C)`. Review approval is per component, so an approved component can hold rows the model left empty and nobody looked at. The export therefore supervises a row and component of a seeded editable run only where `seed_valid | edit_applied`.

`edit_applied` means "the mask differs from the seed". On a row whose seed was empty, an annotator who looks, sees that the eye is not in view, and applies the empty mask leaves `edit_applied` false. Both terms stay false and the row is not a label. There was no way to say "this part is absent".

## What the mark is

One more per-row, per-component bool on the editable run: `marked_absent`. True means a person stated that the part is absent on that row, and the row's mask for that component is empty. For a run that carries seed validity the supervision rule becomes

    seed_valid | edit_applied | marked_absent

A marked, valid part is exported as supervised with an empty mask, which is what a valid empty mask already was.

## Contract

All names are in `fisheye.shared.subject_mask_seed_validity`, the one owner of row validity.

**Stored**

- `refined_subject_masks_runs/<run>/marked_absent`: bool `(N, C)` in the run's `mask_labels` order, fill false, chunked like the run-level `edit_applied` (`MARKED_ABSENT_ARRAY`).
- Run attr `marked_absent_contract` (`MARKED_ABSENT_CONTRACT_ATTR`): `schema = "palette.refined_subject_mask_marked_absent.v1"` (`MARKED_ABSENT_SCHEMA`), `array`, `components` (the run's labels), `markable_components`, `rule = "supervised_where_seed_valid_or_edit_applied_or_marked_absent"` (`MARKED_ABSENT_RULE`), `meaning`.
- Both are created by the first true mark and by nothing else. A run without the array has no marks. No digest of the array is stored.
- `MARKED_ABSENT_COMPONENTS = ("eye_left", "eye_right", "swim_bladder")`. `subject_body` cannot be marked.

**Writing**

- `write_marked_absent(group, *, component_name, rows, masks=None, flags=None) -> bool`: for the rows a writer is writing and one component, cell = the flag of the row. It refuses, before writing anything, a true flag where the row's mask in the batch is not all zero, a true flag for a component outside `MARKED_ABSENT_COMPONENTS`, and a flag count other than the row count. With `flags=None` every row's cell is set false if the array exists, and the array is never created. `check_marked_absent_flags(*, component_name, masks, flags)` is the check alone; it touches no store.
- `fisheye.tune.refined_subject_mask_review._apply_refined_subject_roi_rows(..., marked_absent=None)`: one bool per row in `roi_indices` order, for the single component of the call. Flags with more than one component in the call are refused. The check runs before the first `masks_roi` write.
- The three pixel writers set the mark where they write `edit_applied`, before the caller stamps a revision: `_write_refined_subject_component_authority_rows` and `_write_refined_subject_component_apply_rows` (both take `marked_absent=None` and check it before their first pixel write), and the single-row writeback `_write_refined_subject_mask_authority_row`, which only ever clears.
- A caller that passes nothing clears the mark on the rows it rewrites. One caller is not a new statement about the row: `sync_refined_subject_mask_metadata` rewrites unchanged pixels to refresh derived metrics, so it passes the rows' existing marks (`carried_marked_absent_flags`).

**Reading**

- `marked_absent_cells(group, None, component_name, rows) -> list[bool]`: one bool per row, all false without the array. Also `(store_path_or_root, run_name, ...)`, the calling convention of `refined_run_row_validity`.
- `refined_run_row_validity_terms(group, None, [component_name])`: `None` exactly where `refined_run_row_validity` returns `None` (a run without seed validity), else `RowValidityTerms` with `.seed_valid`, `.edit_applied`, `.marked_absent`, `.valid`, each `(N, len(components))` bool; `.valid` is the OR.
- `training_row_validity` and `refined_run_row_validity` apply the rule with marks. Every reader that used them gets it: the export, the training-data catalogue, the native mask-tail review, the mask-review dataset copies and the "Draw missing" task split.
- A stored true mark on a component that cannot be marked is refused by every reader (nothing in Palette writes one; it would supervise an empty body).

**Export and conversion**

- `fisheye.utils.export_subject_mask_training_zarr` refuses a source holding a marked cell whose mask has pixels (`refuse_marked_nonempty_masks`), before it writes anything, whether or not the source carries seed validity. Such a row is neither a drawn part nor an absent one, so it is not trained either way.
- For a seeded source that holds a mark, the export's `training_export.seed_validity[]` record has `rule = MARKED_ABSENT_RULE` and `marked_absent_rows_by_channel`. For a source without a true mark the record is byte for byte what it was.
- `EXPORT_RULE` (`"supervised_where_seed_valid_or_edit_applied"`) is not renamed. It is a recorded string, written into every editable run's `seed_validity` attr; no code compares it. The 16 seeded November stores carry it and keep validating. A run that holds marks says so in its own `marked_absent_contract`.
- **Selection digest** (`palette.training_selection_sha256.v2`, unchanged id): `marked_absent` is a hashed member of a run only when one of the selected rows holds a true mark. A selection without marks, with or without the array, digests to exactly the bytes it did before; any change of a mark in the selection changes the digest. v3 was not needed because no digest that could have been written before this change is altered. A reader on older code recomputes a marked selection without the member and gets a different digest, which fails closed as "changed since export".
- **COCO conversion** (`fisheye.training.subject_mask_training_zarr_to_coco`): unchanged. It reads only the export's `target_valid_channels`; a marked part is "supervised, no instance". The eye category is supervised only when both eyes are valid, so one eye marked absent and the other drawn gives a supervised eye category with one instance.
- **U-Net eyes union** (`subject_v1_union`; the only projection is the export's `_project_masks_and_validity`): unchanged. The union is valid only where both eyes are, and its pixels are the maximum of the two, so it is absent only when both eyes are marked absent.

**Carrying the mark**

- Assembly (`fisheye.refinement.assemble_refined_subject_masks`): a component copied from an editable run carries that run's marks into the assembled run's own `marked_absent` (`assembled_run_marked_absent`, `write_assembled_marked_absent`; summary key `marked_absent_carried`). The marks are not folded into the carried `seed_valid`, unlike applied edits: the assembled row is valid by its mark, and withdrawing the mark later makes it unsupervised again. A marked source cell whose mask has pixels refuses the assembly before the run is created.
- Mask-review dataset copies (`copy_seed_validity`, used by `fisheye.training.mask_review_dataset` and `mask_review_components`) write a raw `subject_mask_runs` copy whose `seed_valid` is the source's export validity, so a marked row arrives valid. A raw run has no marks.
- Seed sealing (`fisheye.utils.seal_subject_mask_seed_tasks`): a pending component with a marked row is `pending_with_edits`, so the store is not re-seeded without a decision. The inventory gains `marked_absent_rows` only for a run that holds the array.
- The native mask-tail review's `mask_supervision` binding records `rule = MARKED_ABSENT_RULE` and `marked_absent_sha256` only for a run that holds a true mark.

## Classification (AGENTS.md, "Preserve contracts before simplifying implementations")

- **New feature (scientific/schema change, additive and versioned):** the array, its contract attr and schema id, the third validity term, the `marked_absent` keyword, the readers.
- **Enforcement corrections** (tightened refusals, each tested):
  - the export refuses a marked cell with pixels, including on a run without seed validity;
  - readers refuse a stored mark on a component that cannot be marked;
  - assembly refuses a marked source cell with pixels;
  - seed sealing treats a marked pending component as human work.
- **Not changed:** no extraction, no layout change of an existing array, no digest-format migration, no backfill.

## What must not change

- **Runs without the array.** Validity, export bytes and attributes, selection digests, sealed seed tasks and the native-tail binding are exactly as before. Pinned by the unchanged `tests/unit/fisheye/test_export_subject_mask_training_zarr_golden.py`, the `PRESERVED` digests in `test_export_subject_mask_seed_validity.py`, the #642 oracle in `test_native_mask_tail_shared_seed_rule.py`, and new tests that compare a run whose marks were all withdrawn with one that never had any.
- **Existing digests.** `palette.training_selection_sha256.v2` and the receipt schema keep their ids and their bytes for every selection without a true mark.
- **The 16 seeded November stores.** Nothing is rewritten. Their `seed_validity` attr, with `"export_rule": "supervised_where_seed_valid_or_edit_applied"`, is read as before; `check_editable_run_seed_validity` compares the validity array, its sha256, the source run and the seed payload digest, never the rule string.

## Rollback

An older labeling server does not know the mark. It applies a marked save as a plain empty mask: the pixel writer is called without flags, so the row's mark is cleared (or never set) and an empty-seed row goes back to unsupervised. Nothing wrong is trained; the statement is lost from the store. The Apply receipt keeps the save's payload, so the marks can be re-applied from it after the server is rolled forward. Older store code writing a store that already holds marks is different: a pre-mark pixel writer that draws on a marked row leaves the row with pixels and `marked_absent` still true. This code then refuses the export of that run ("marked absent on rows whose mask is not empty"): it fails closed, and it is repaired by re-applying the row with this code (any save without the flag clears the mark; a save with the flag needs the empty mask). Older store code reading a store that already holds marks ignores the array: marked rows are unsupervised there, and its selection digest of a marked selection differs from the one recorded at export.

## Scope of v1

- Eyes and swim bladder only. The body cannot be marked absent.
- The mark lives on editable runs (`refined_subject_masks_runs`). Seed runs and raw copies carry validity only.
- A training store is a mutable archive: readers of the mark open it with unconsolidated metadata (`open_zarr_group_direct`, `use_consolidated=False`), as they already do for `edit_applied`, so an array created by a first mark is seen.

## Not done

- **The editor, the save route and the Apply call site** (`fisheye.labeling.web*`): palette-labeling's PR (`pal-ba9s`), built against the names above. Until it passes `marked_absent`, the live Apply clears marks on the rows it rewrites and never sets one.
- **A check for never-reviewed crops** is deferred as a separate design.
- A mark holds its row like a drawing does (decided by the user, 2026-12-24): both batch row writers set the component's `manual_override` true on a row saved with a true mark, in the same step as the mark, and derive it from "differs from the seed" again when a later save clears the mark. `edit_applied` keeps meaning "differs from the seed". `check_refined_subject_source_updates` therefore does not auto-sync a marked row. This is in "Contract", not "Not done"; it is listed here because the first draft left it open.
- The mask-tail successor rule (`fisheye.training.mask_tail_keypoints.supervision_after_edits`, `supervised_where_snapshot_target_valid_or_editable_run_edit_applied_v1`) is not extended. Its editable run is made from a snapshot, carries no seed validity, and so falls under "a mark changes nothing about validity" here.
- `merge_subject_mask_runs` still refuses seed-derived sources; it copies no editable-run rows.
- Not verified on real data: no store holds a mark yet.

## Decision log

- 2026-12-24: design approved by the user; store half implemented. Decided here: keep `EXPORT_RULE` and record the new rule only where a mark exists; keep the selection digest at v2 with a member that appears only for a marked selection; carry marks through assembly as marks, not folded into `seed_valid`.
- 2026-12-24: a true mark sets `manual_override`, so the source auto-sync does not overwrite a marked row (the user's decision, on the labeling owner's recommendation).
