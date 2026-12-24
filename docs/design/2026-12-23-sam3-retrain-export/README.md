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
2. **Registration** (`fisheye.registry.promptable_mask_models`). For a merged input whose export-time tree digest was given and verified, `source_selection_check` records, as problems, each of these that fails (revised 2026-12-23 after review of PR #653):
   - the per-source records equal the receipt inside the export (by its recorded sha256), and the receipt's `export_tool` is `fisheye.utils.export_subject_mask_training_zarr`;
   - they name the export's sources in order, each covering every row the export holds for it, of the run and the crop run the export read, for the export's label schema;
   - the receipt records every available component of each source run as approved at export;
   - the export's train, val and test splits partition its rows, are the splits the per-source digests cover, and (for a split by recording) are what the recording rule gives for the recorded test and val recordings;
   - every source is a registered per-recording store at registration; its selection is recomputed at that registered path (`unchanged_since_export`);
   - the export's crop images, masks and target validity equal what each source gives now, row by row, resolved exactly as the export resolved it, and `source_roi_idx` is `0..N-1` per source (`content`, `compare_export_with_sources`). Dataset ids are not re-derived there: without the registry a store with no `dataset_id` attribute (every real store) resolves to its bare session id, while the registry names it `<session_uuid>:z<hash>`; source order and registration are checked before. For a few thousand 384 px rows this reads each source and the export once more, about as much as the digest recomputation already reads.
   Any problem, or a changed source, blocks promotion; registration as `awaiting_promotion` still succeeds, so such a model can still seed. Promotion also requires each source to be registered at the same path then as at registration.
   - **Held-out recordings.** A held-out name stands for every recording identity (registry `recording_id`, and the folder by path rule, from the registry path and the path the export recorded) of every registered dataset, in the training set or not, that goes by that name (and of the set's datasets by the paths their export recorded). Registration refuses when any trained dataset shares one of those identities. A dataset is not trained only when every merged input naming it is a verified by-recording export whose splits partition its rows and that holds every row of every source with that dataset id in `test`, and it is not a `training_store` input.
   - **A model trained through the COCO conversion cannot be promoted in this PR.** Every `training_data_export` input blocks promotion, a COCO conversion included. A declared conversion whose `conversion_manifest.json` verifies (`verify_subject_mask_coco_conversion`: data folder exactly `OUT/coco`, re-hashed against the manifest) must name a `merged_training_zarr` input of the same registration by tree digest, or registration is refused; the link is recorded as `coco_conversion.names_merged_input` and promotes nothing. Why: the check covers only the manifest's own claims; nothing compares the COCO annotations and images with the export, so a wrong conversion (a converter bug, or edited annotations with a re-hashed manifest) would pass. Promotion through the conversion comes later, in its own PR, with that content comparison. A model registered with only the merged export as input (no declared conversion) is promotable, but for a SAM 3 model that record would leave out the conversion it was trained from.
   - **Per-store (`training_store`) inputs stay unpromotable.** Their receipt is still located by an operator-named path. Binding it to a registered export would also need the export named and re-hashed in the store input's evidence and a rule for which rows of that export the model trained on; the merged-export input already says all of that.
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

- A merged export whose per-source records were written into its attributes by hand used to be promotable (`_promotability` checked only their presence and shape). Exactly what is checked now is listed under "Registration": records equal to the export's own receipt from the export tool, covering the rows, run and crop run it holds, approved at export, splits partitioning the rows, each source unchanged at its registered path, and the export's contents equal to the sources'. Records written by hand that satisfy all of that describe the export truthfully and are accepted; nothing proves who wrote them.
- After review of PR #653: the export refuses `--crop-run` other than the run's own under `--record-source-selection`; the first digest is taken before approval, channel availability, seed validity, edits or masks are read; a split by recording needs at least one test recording; a held-out recording is checked against registry recording identity (across the whole registry, second round); promotion is tied to the source paths registration verified; a declared COCO conversion must name a merged input of the registration (and blocks promotion); stored splits must match the receipt and the recording rule; and `inventory_tree` refuses a symlinked folder as it already refused a symlinked file (a symlinked folder was skipped, so its files could change with the digest unchanged).

## Verified on real data

Read-only: the reviewed Batman store (`2026-07-21T19-38-32Z_arena_2_Batman_training_web_review_v5.zarr`, run `refined_subject_masks_batman_training_reviewed_348_editable_v2`, 181 rows, all four components approved) was copied array by array into scratch, exported with both options and converted. Against the scratch set `pentimento/.../mixed_v2/data/mixed/test` (Batman rows): 181 of 181 images pixel-equal, 181 of 181 `labelled_category_ids` equal, 723 of 723 masks equal, and the one empty reviewed `eye_left` is absent in both (here listed as supervised with no instance). The scratch script's largest-component filter changed nothing on this store. That run used a split by recording with no test recording (every row in train), which the export now refuses; the comparison does not depend on the split. No reviewed seeded store exists yet, so the seed-validity rules are verified on test stores built by the real writers only.

## Decisions for the user

1. **A reviewed, truly absent part is emitted as "supervised, no instance"** (category listed in `labelled_category_ids`, no annotation), because the export already treats that row as a supervised negative for the U-Net. The conservative alternative is to drop empty supervised labels from supervision. Change by a new conversion version.
2. **Eye supervision needs both eyes valid.** One valid eye alone (a person drew one eye on an empty seed row) leaves the eye category unsupervised for that image and its drawn eye unannotated, counted as `valid_but_category_unsupervised`. Training it would teach "the other eye is not an eye".
3. **A row with nothing supervised is not written**, so no image ever has zero queries and a non-partial loader cannot read it as "nothing here".
4. **Promotion of a model trained through the COCO conversion is not possible in this PR** (decided after the second review round): a declared conversion blocks promotion, and its link to the merged export is recorded only as evidence. A later PR can make it promotable once the conversion's content is compared with the export.
5. **The split unit is the recording folder.** Cameras that are separate recordings are separate units; holding out one fish seen by four cameras means naming all four. A grouping by session is not built.
6. **`val` is not held out** for the registration check: a recording named in `held_out_recordings` must be wholly in `test`, and no other source with the same recording identity may have train or val rows.

## Consequences the user should know

1. **Any later label edit or review-state change in a source run before registration permanently blocks promotion of that model.** The selection recomputed at registration then differs from the export's record. Register the model before labelling resumes on those runs, or export and train again.
2. **Approval is per component, not per row.** A run approved as a whole, with rows nobody viewed, exports those rows as valid. Under decision 1 an empty, unviewed row of an approved component is then trained as "absent" (supervised, no instance). Only seeded runs carry the per-row validity that stops this (an empty, unedited seed row is not valid).
3. **With SAM 3's stock loader a partly supervised image still trains the unlisted part as absent.** The conversion lists the supervised categories per image (`labelled_category_ids`), but only `partial_label_loader.PartialLabelCOCO` (pentimento) honours that. The partial-label loader is mandatory for this data, and nothing in Palette enforces it.
4. **The split unit is the folder name only.** A store outside `<recording>/zarr/` (the reviewed Batman store) is refused by a split by recording, and a store whose body and eyes are in separate refined runs (sleepyfish cam 96) cannot be used with receipts, which need one refined run per source. Such stores must first be brought into the layout or assembled into one run.

## Not done

- No chain step or runner integration; the commands are run by an operator.
- Determinism: converting the same export with the same code gives the same `OUT/coco` tree digest (recorded as `output.tree_digest`); `conversion_manifest.json` itself is outside that digest and carries a `created_at_utc` timestamp, so the manifest file differs between runs while every other field is the same.
- The receipt file sits at the export's root, so zarr warns "not recognized as a component" when listing the root's members (the same as `worker_semantic_receipt.json` in other stores).
- The trainer-side config (`07_make_finetune_config.py`) still lives in pentimento; it reads `<root>/<name>/train` and `<root>/<name>/test`, which here are `OUT/coco/train` and `OUT/coco/test` (`--data-root OUT --name coco`).

## Decision log

- 2026-12-23: drafted with the implementation.
- 2026-12-23: revised after independent review of PR #653 (two must-fix, four should-fix findings; see "Enforcement corrections" and "Consequences the user should know").
- 2026-12-24: second review round: the content comparison no longer re-derives dataset ids (it refused every real store), the promotion link through the conversion was removed (decision 4), stored splits are compared with the receipt and the recording rule, held-out names are looked up across the registry, the export validator again decodes every image and mask chunk (in row blocks), and `source_roi_idx` is compared.
