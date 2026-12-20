# Mask seeds from a fine-tuned SAM 3 model, written into training stores

- **Status:** draft for the user's decision. No Palette code is written.
- **Owner:** the user. Drafted by the `sam3-finetune` session. Last reviewed 2026-12-20, against `main` at `a07d063dd`.
- **Requested by:** the user, 2026-12-20: "seed training.zarr rows with the finetuned sam3 model directly so annotators can immediately use the data", with "left and right eye labels natively if possible".
- **Builds on:**
  - `docs/subject_mask_runs_contract.md` and `docs/refined_subject_masks_runs_contract.md`.
  - `docs/design/2026-10-07-workflow-runner/addendum_2026-12-20_generic_recording_chain.md` (the generic chain; this design adds one step to it).
  - `docs/sam3_finetuning_from_palette_data.md` (the June note; its exporter was never written).
- **Evidence:** problem-tree node `pal-xy9x` (`~/phd-projects/palette`) and pentimento `analyses/2026-12-19-sam3-finetune-scoping/`. Those results are exploratory and are not Palette authorities.

## Problem

Annotators start mask review from seeds. Today the seeds for eyes and swim bladder come from older tools, and the SAM 3 stage (`fisheye.utils.run_sam_subject_masks`) writes the body only, needs keypoints and a detection box for its prompts, and takes a checkpoint by path with no registry lookup.

A SAM 3 model fine-tuned on reviewed masks removes the need for prompts from other stages. Measured on 2026-12-20 with a model trained on 200 rows of one pigmented fish, text prompts only, detections kept at score 0.5:

| Recordings (never trained on) | Part | Reference | Rows | Base model returns nothing | Fine-tuned returns nothing | Fine-tuned mean IoU |
|---|---|---|---|---|---|---|
| January, clear fish, 512 px | body | approved | 560 | 94% | 0% | 0.86 |
| Batman, 384 px | body | approved | 80 | 100% | 0% | 0.88 |
| Held-out rows of the training fish | body, both eyes, swim bladder | approved | 40 | body and bladder 100% | 0% | 0.93 to 0.95 |

Eyes and swim bladder on other fish have so far been compared only with unreviewed masks. A second model trained on a mixed set, with one pigmented recording held out whole, is the first that can be scored on reviewed eyes and bladder of an unseen fish; its numbers belong in this section before acceptance.

## Decisions already made by the user (2026-12-20)

1. The seed is a **stage that writes into the existing `<recording>_training.zarr`**, against a crop run already in that store. Nothing is copied into a second store ("The training base *is* the training.zarr").
2. It is **a new registered-model mask stage, run as one more step of the generic chain** on the runner, with its own validator. `run_sam_subject_masks` is left as it is.
3. Training data is produced only through the normal workflow; no side tool writes a training store.

## Design

### The stage

One command, for example `python -m fisheye.segmentation.seed_subject_masks_promptable`, with everything scientific given by the sealed task: store path, crop run, output run name, registered model run id, prompt recipe id, score threshold.

- **Input:** `crop_runs/<run>/roi_images` of the training store. No keypoints, no detection box.
- **Model call:** three text prompts per crop ("fish", "eye", "swim bladder" in recipe v1), detections kept at the recipe's score threshold.
- **Output:** `subject_mask_runs/<run>`, schema `subject_v1_lr` (`subject_body`, `eye_left`, `eye_right`, `swim_bladder`), dense `masks_roi` uint8 and `mask_probs_roi` float16 of shape (rows, 4, H, W), `available_channels` all true, row lineage copied from the crop run, per-component metrics including the model's score, per-component provenance, and the run completion marker. It reuses the existing helpers (`require_runs_parent`, `copy_row_lineage_arrays`, `write_direct_source_crop_row_ids`, `subject_mask_storage_chunks`, `write_subject_mask_component_provenance`, `mark_run_complete`).
- **The command refuses an existing destination**, as the chain requires.
- **Rows the model cannot fill are left empty and say why.** A component is written only when the count is right: exactly one fish, exactly two eyes, at most one swim bladder. Otherwise that component's mask is empty for the row, `mask_present` is false, and a per-row reason is stored (`no_detection`, `too_many_detections`, `one_eye_only`). An annotator sees an empty seed, never a guessed one.
- **The editable run** is made by the existing `prepare_refined_subject_run`, which already accepts a seed with all four `subject_v1_lr` channels and starts every component as `pending`. Keypoint assignment does not run there, because the seed has no `eyes_union` channel.
- **Tasks** are the existing `subject_mask_component` tasks, one per component, built by `fisheye.labeling.selection.mask_tasks` and imported by the labeling owner.

### Left and right eye

The model returns two eye masks without a side. The stage assigns sides from the masks of the same row:

- heading = from the swim bladder centroid to the midpoint of the two eye centroids (body centroid when the bladder is absent);
- the eye on the left of that heading is `eye_left`, using the sign convention of `fisheye.shared.heading_convention.left_axis` in image coordinates.

Checked against reviewed labels, the rule gives the reviewed side in every image: RedScare 200 of 200, Batman 180 of 180, sleepyfish cam 96 280 of 280, and 3,153 of 3,153 January images with the body centroid as reference. With the body centroid in place of the bladder it misses 2 of 296 sleepyfish images, so the bladder is the first choice.

**Keypoints are not replaced.** This rule exists so that a seed can be written for a store that has no reviewed keypoints yet. It changes nothing for the stages that use keypoints today:

- `subject_eyes_union_keypoint_assignment_v1` stays the method for runs that carry `eyes_union`, and stays untouched.
- Eye angles, the body frame and every other keypoint consumer are outside this design.
- Where the store already has a keypoint run that the sealed task names, the stage also computes the side each eye keypoint implies and stores, per row, whether the two agree. A disagreement does not change the seed; it is stored so the labeling tool can put those rows first.

The rule is added to `fisheye.refinement.subject_eye_assignment` (the existing owner) as a second method with its own id, `subject_eye_instances_mask_heading_assignment_v1`, its own per-row status and reason, and its own provenance fields (`assignment_method`, the reference used, `source_channels`). It never writes the keypoint method's attributes.

A wrong side on a seed costs an annotator time. The review task should offer "swap left and right" as one action; that is a labeling-tool request, not part of this stage.

### Model identity

The stage resolves a **registered** model and refuses a bare path.

- **Registry:** a new task type `subject_masks_promptable` with its own resolver (option (a) from `cluster-training-workload`). A row under the existing `subject_masks` type could be selected by `resolve_best_subject_mask_model` and loaded as a U-Net, because that resolver has no architecture filter. A new type needs a code change in the task-type allow-list and no migration. The alternative, a model-family column that the view and both resolvers filter on, needs a migration.
- **Model store:** `models/subject_masks_promptable/<set_id>/<run_id>/` holding the weights with a `content_v1.json` digest, the base checkpoint by path and digest (not copied), the resolved trainer config, the `sam3` commit, the environment identity, metrics, the training-input manifest, the prompt recipe and the eye-assignment method id.
- **Status:** registered as `awaiting_promotion`. Promotion to `success` requires training inputs Palette can reproduce: a merged export through `export_subject_mask_training_zarr`, with the COCO conversion as a recorded step after it. The two exploratory models do not meet that and are not candidates for promotion.
- **Recorded in each seed run:** registered model run id, weights digest, base checkpoint digest, prompt recipe id and text, score threshold, per-component score, source crop run and its binding digest, eye-assignment method, producing commit.

### The chain step

A step `seed_subject_masks` in the `training_store` chain definition, after the crop step: `where: lsf`, `destination` the seed run, its LSF settings (queue, GPU, cores, wall time) in the campaign config. Seeding stops there; preparing the editable run and importing tasks stay operator actions, as box review does.

The chain requires a validator that is a thin call into one Palette already has. None exists for a raw `subject_mask_runs` run. This design therefore adds `validate_subject_mask_seed_run` in Palette (not in the runner): schema and channel availability, row identity against the crop run (`crop.frame_indices[source_crop_row_ids] == frame_indices`), dense masks present, per-component provenance, model binding, and completion marker.

## What must not change

- `run_sam_subject_masks`, its method strings and its tests.
- The keypoint eye-assignment method and every consumer of keypoints.
- Dense `masks_roi` as the edit and training surface; a seed is a candidate, never mask authority, and never selector-eligible by being written.
- Existing reviewed runs: the stage writes a new run and touches no other.

## Work this implies, in order

1. Registry task type and resolver (`cluster-training-workload`).
2. Eye-instance assignment method in `subject_eye_assignment`, with tests on reviewed rows.
3. The stage and `validate_subject_mask_seed_run`, with the writer census regenerated and the two contract documents extended.
4. The chain step and its sealing fields.
5. A training export for a promotable model: left/right schema passed explicitly, a split by recording in the builder, and the COCO conversion step.

## Open questions for the user

1. **Left and right from masks:** accept the mask-heading rule as the seed's assignment, with the keypoint cross-check where keypoints exist?
2. **Registry:** the new task type `subject_masks_promptable` (preferred), or a model-family column?
3. **Environment:** the stage needs Palette and `sam3` in one environment (Python 3.12 for `sam3`; Palette's is 3.11). The existing SAM stage uses a separate `palette-sam3` environment. Should the chain step run in its own pinned image built for this stage?
4. **First stores:** the three sleepyfish 2026-08-06 stores and the June and July stores with acquisition crop runs have crops today; the 16 November stores do not exist yet. Which first?
5. **Training set for the first promotable model:** the January left/right eyes survive only in the legacy eye-mask export, and one reviewed Batman store is unregistered. May a promotable model's export read them, or must they first be brought into per-recording stores?

## Decision log

- 2026-12-20: drafted. The user chose a new registered-model stage on the generic chain over extending `run_sam_subject_masks`, and asked whether the mask rule means keypoints are no longer used; the section "Left and right eye" answers that it does not.
