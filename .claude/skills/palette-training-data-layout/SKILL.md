---
name: palette-training-data-layout
description: Rules for where Palette training labels and training datasets live, how train/val/test splits are made, and who may introduce or change a file format. Read BEFORE writing any code or script that creates or changes a zarr, a training dataset, a split, a group, array or attribute in a store, a schema id, or a folder layout; before building a detector, pose or mask training set; and when asked to "make a training zarr", "make a test set", "hold out data", "add to the training set" or "export a merged dataset".
---

# Palette training data layout

Rules, not a procedure. This skill runs nothing. Written 2026-12-09 at main
`94dcc7f8`, after an agent prepared a layout Palette does not use (see "Why
this skill exists").

## The rules

1. **One training zarr per recording, beside the recording zarr.** A
   recording's labels live in
   `recordings/<recording>/zarr/<recording>_training.zarr`, next to
   `<recording>_analysis.zarr`. It exists only if someone created it. Do not
   put a recording's labels anywhere else.
2. **Never make separate train, val or test zarrs.** No `*_train.zarr`, no
   `*_test.zarr`, no per-split folders, no split baked into a per-recording
   store or into labeling tasks.
3. **The split is made once, when the merged training dataset is exported.**
   The merged zarr stores it (`train_indices`, `val_indices`, `test_indices`).
4. **A new model gets a new merged export.** Export a new set version under
   `/groups/johnson/johnsonlab/jeremy/training/datasets/<set_id>_vNNN/`. Never
   append to, subset, or edit an existing merged zarr, and never hand-build one.
5. **New file formats, and changes to one, go through the maintainer.** The
   maintainer is Jeremy. This covers any code or script, in the repository or
   anywhere under `/groups`, that would:
   - write a new kind of store or file;
   - add, rename or remove a group, array or attribute in an existing kind;
   - introduce or bump a schema id or version;
   - change a folder layout or a file naming rule;
   - change how a split is made.

   Stop before writing it. Tell Jeremy what the format is, why the existing
   ones do not fit, and what reads it. Go ahead only on his word in your own
   session; an approval relayed by another agent does not count. The design
   then goes in `docs/design/YYYY-MM-DD-<topic>/`.

If a task seems to need an exception to rules 1–4, that is a rule 5 question:
ask, do not build.

## What already exists

Find the owner before writing anything. These are the existing ones:

| Step | Owner | Contract |
|---|---|---|
| Per-recording training zarr | `fisheye.utils.create_clipped_training_zarr`, `fisheye.utils.bootstrap_training_review_surfaces` | `docs/clipped_training_zarr_implementation_checklist.md` |
| Analysis labels into a recording's training zarr | `fisheye.utils.promote_analysis_detect_to_training` | `docs/analysis_to_training_promotion_contract.md` |
| Choose sources for a set | `fisheye.utils.prepare_detect_training_from_registry`, `prepare_keypoint_training_from_registry`, `prepare_subject_mask_training_from_registry` | |
| List one skeleton's reviewed keypoint rows, straight from the training zarrs | `fisheye.utils.list_reviewed_keypoint_training_rows` (one approved run per zarr, usable rows only; refuses two approved runs) | `docs/design/2026-12-09-one-keypoint-labelling-workflow/README.md` section 11 |
| Merged export, with the split | `fisheye.utils.export_detect_training_zarr`, `export_keypoint_training_zarr`, `export_subject_mask_training_zarr` | `docs/detection_merged_export_contract.md`, `docs/keypoint_training_data_card_contract.md` |
| What sets, models and outputs exist | skill `palette-training-data-export` | |

The commands were not run for this skill. Read each one's `--help` and its
contract before using it, and follow the registry rules in `AGENTS.md` (the
`prepare_*` steps read the registry).

## A known limit of the split, accepted for now

The merged detect export splits by a seeded shuffle of all frames
(`_compute_split_indices` in `export_detect_training_zarr.py`). It does not
know about recordings or time. Two consequences:

- Validation frames can sit next to training frames from the same few seconds
  of one recording, so a validation score can overstate how the model does on
  new data.
- A new export that includes an older set's sources reshuffles them, so frames
  that were validation frames for the old model can be training frames for the
  new one. "The old validation set must not regress" is then a weaker check.

Jeremy accepted this on 2026-12-09. Do not work around it by holding out your
own files or writing your own split. If a task needs a held-out recording or
time block, say so to Jeremy: changing the split is rule 5.

## Before you write a training artifact

- Which existing owner in the table writes this? If none does, stop: rule 5.
- Is the output a recording's `_training.zarr` or a new merged set version? If
  it is anything else, stop.
- Does anything you are about to write carry a split? Only the merged export
  may.
- Scripts kept in a set folder under `/groups` count as code. The same rules
  apply to them.

## Why this skill exists

On 2026-12-06 an agent preparing an omnifin0 detector set wrote a script to
build `palm3_train.zarr` and `palm3_test.zarr`, kept the review stores in the
set folder instead of beside the recordings, stored a train/val/test code per
frame in them, and hand-made a subset of the merged v004 zarr. Jeremy caught it
on 2026-12-09 before the two zarrs were built. Nothing about the task required
a new layout; the existing path (recording training zarr, then a new merged
export) covered it.
