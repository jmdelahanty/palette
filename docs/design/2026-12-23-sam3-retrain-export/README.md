# The sanctioned retraining path for a promptable (SAM 3) subject-mask model

- **Status:** draft. The code on this branch implements it; the decisions listed under "Decisions for the user" are open.
- **Owner:** the user. Drafted 2026-12-23 by the session that built branch `agent/palette/sam3-retrain-export-20261223`, against `main` at `67843732a`.
- **Builds on:** `docs/design/2026-12-20-sam3-mask-seeds/README.md` ("Model identity", and item 6 of "Work this implies"), PR #631 (registration, `palette.training_selection_sha256.v2`, seed validity in the export), `docs/subject_mask_training_artifact_contract.md`.
- **Replaces:** the scratch exporter `pentimento/analyses/2026-12-19-sam3-finetune-scoping/scripts/13_export_coco_mixed.py`, which read stores directly.

## Problem

The two exploratory SAM 3 models were trained on a COCO set written by a scratch script. That script read stores directly, knew nothing of `seed_valid`, picked splits by hand, kept only the largest connected component of each mask, and repeated some sources three times. On a store whose masks were seeded by the model and then reviewed, approval is per component, so an approved component can still hold rows the model left empty and nobody drew. Palette's export marks those rows `target_valid_channels` false; the scratch script would have written them as "this part is absent". A model trained that way also cannot be promoted: promotion needs training inputs Palette can reproduce, which `promote_promptable_mask_model` checks as a registered merged export whose sources are registered per-recording stores with export-time selection digests. No export recorded those digests.

## What was built

1. **Export options** (`fisheye.utils.export_subject_mask_training_zarr`), explicit and recorded; without them the export is unchanged:
   - `--split-strategy by_recording --test-recording NAME [--val-recording NAME]`: every row of a recording goes to the split named for it, every other recording to train. A store's recording is the folder holding its `zarr` folder (`recording_dir_of_zarr_folder_v1`), the rule registration already uses for held-out recordings. Recorded in `training_export.split`.
   - `--record-source-selection`: one `palette.training_selection_sha256.v2` digest per source (every row of the refined run, with its split membership), taken before and after the copy and refused if they differ, recorded in `training_export.source_training_selection_digests` and in `training_export_selection_receipt.json` inside the export (`palette.training_export_selection_receipt.v2`). It needs approved `refined_subject_masks_runs` sources, an explicit label schema, and source runs whose rows are their crop rows. The command's summary gives the finished export's tree digest (`export_tree_digest`).
   - The left/right schema was already an explicit option (`--subject-label-schema subject_v1_lr`); the receipt option refuses `auto`.
2. **Registration** (`fisheye.registry.promptable_mask_models`): for a merged input whose export-time tree digest was given and verified, the per-source records are checked against the receipt inside the export (by its recorded sha256), against the source order and the rows the export holds for each source, and each selection is recomputed on the store as it is now. Any problem, or a source whose selection changed since export, is recorded in the input's evidence (`source_selection_check`) and blocks promotion; registration as `awaiting_promotion` still succeeds, so such a model can still seed. A source that a verified by-recording export holds wholly in `test` is not counted as a trained input when checking `held_out_recordings`, so the held-out recording can be named; a source that also has train rows, or is also a `training_store` input, still conflicts.
   - **Per-store (`training_store`) inputs stay unpromotable.** Their receipt is still located by an operator-named path. Binding it to a registered export would also need the export named and re-hashed in the store input's evidence and a rule for which rows of that export the model trained on; the merged-export input already says all of that, so the route is: register the merged export as the trained input.
3. **COCO conversion** (`scripts/py -m fisheye.training.subject_mask_training_zarr_to_coco EXPORT OUT --expected-tree-sha256 HEX`): one `subject_v1_lr` export in, `OUT/coco/<split>/_annotations.coco.json` and PNG crops plus `OUT/conversion_manifest.json` out. Rules in `docs/subject_mask_training_artifact_contract.md` ("COCO conversion for promptable (SAM 3) training"). In short: categories are the prompts of `sam3_text_prompts_v1`; a category is supervised for an image only where every label of it is valid in the export (eye needs both eyes); one annotation per supervised non-empty (row, label), the export's mask exactly; images list `labelled_category_ids` (what `partial_label_loader.PartialLabelCOCO` queries), `supervised_labels`, `supervised_empty_labels`, and their row lineage; rows with nothing supervised are not written; nothing is repeated. It imports neither `sam3` nor `pycocotools` (RLE from `fisheye.shared.mask_rle`, uncompressed COCO counts, which SAM 3's loader accepts).

## Formats

| Format | Schema id | Where |
|---|---|---|
| Per-source selection digest | `palette.training_selection_sha256.v2` (unchanged) | `training_export.source_training_selection_digests[]` |
| Export receipt | `palette.training_export_selection_receipt.v2` (unchanged) | `<export>/training_export_selection_receipt.json`, referenced by `training_export.selection_receipt {path, schema, sha256}` |
| Split record | `training_export.split.strategy = "by_recording"`, `recording_rule = "recording_dir_of_zarr_folder_v1"` | the export's root attrs |
| Export tree digest | `palette.tree_sha256.path_size_content.v1` (unchanged) | the export command's summary |
| COCO conversion manifest | `palette.subject_mask_coco_conversion.v1` (new) | `<out>/conversion_manifest.json` |
| Registration evidence | `source_selection_check {verified, problems, sources[]}` (new key in `training_run_inputs.evidence_json`) | the merged input's row |

## What must not change

- An export made without the new options: every file, array and attribute except timestamps, run provenance and the temporary path (`tests/unit/fisheye/test_export_subject_mask_training_zarr_golden.py`, captured at `67843732a`, five cases including a seeded editable run and a three-way random split; the earlier seed-validity preservation digests still pass).
- The bytes of `palette.training_selection_sha256.v2` and the receipt schema: not touched.
- Seed validity: the conversion reads only the export's `target_valid_channels`, so an empty unedited seed row is never annotated and never listed as supervised.

## Enforcement corrections

- A merged export whose per-source records were written into its attributes by hand used to be promotable (`_promotability` checked only their presence and shape). It is now promotable only when the records match the receipt the export wrote and the rows it holds, and each source's selection is unchanged since export.

## Verified on real data

Read-only: the reviewed Batman store (`2026-07-21T19-38-32Z_arena_2_Batman_training_web_review_v5.zarr`, run `refined_subject_masks_batman_training_reviewed_348_editable_v2`, 181 rows, all four components approved) was copied array by array into scratch, exported with both options and converted. Against the scratch set `pentimento/.../mixed_v2/data/mixed/test` (Batman rows): 181 of 181 images pixel-equal, 181 of 181 `labelled_category_ids` equal, 723 of 723 masks equal, and the one empty reviewed `eye_left` is absent in both (here listed as supervised with no instance). The scratch script's largest-component filter changed nothing on this store. No reviewed seeded store exists yet, so the seed-validity rules are verified on test stores built by the real writers only.

## Decisions for the user

1. **A reviewed, truly absent part is emitted as "supervised, no instance"** (category listed in `labelled_category_ids`, no annotation), because the export already treats that row as a supervised negative for the U-Net. The conservative alternative is to drop empty supervised labels from supervision. Change by a new conversion version.
2. **Eye supervision needs both eyes valid.** One valid eye alone (a person drew one eye on an empty seed row) leaves the eye category unsupervised for that image and its drawn eye unannotated, counted as `valid_but_category_unsupervised`. Training it would teach "the other eye is not an eye".
3. **A row with nothing supervised is not written**, so no image ever has zero queries and a non-partial loader cannot read it as "nothing here".
4. **Promoting a model trained on the COCO conversion.** Not changed: a `training_data_export` input still blocks promotion. Option: let a `training_data_export` input pass when its `conversion_manifest.json` (re-hashed with `verify_subject_mask_coco_conversion`) names, by tree digest, a merged input of the same registration that is itself promotable. Until then, register the merged export as the trained input and keep the conversion manifest beside the model; the manifest is deterministic from the export, so it can be rebuilt and compared.
5. **The split unit is the recording folder.** Cameras that are separate recordings are separate units; holding out one fish seen by four cameras means naming all four. A grouping by session is not built.
6. **`val` is not held out** for the registration check: a recording named in `held_out_recordings` must be wholly in `test`.

## Not done

- No chain step or runner integration; the commands are run by an operator.
- The receipt file sits at the export's root, so zarr warns "not recognized as a component" when listing the root's members (the same as `worker_semantic_receipt.json` in other stores).
- The trainer-side config (`07_make_finetune_config.py`) still lives in pentimento; it reads `<root>/<name>/train` and `<root>/<name>/test`, which here are `OUT/coco/train` and `OUT/coco/test` (`--data-root OUT --name coco`).

## Decision log

- 2026-12-23: drafted with the implementation.
