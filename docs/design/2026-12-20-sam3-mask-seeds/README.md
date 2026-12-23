# Mask seeds from a fine-tuned SAM 3 model, written into training stores

- **Status:** draft for the user's decision. No Palette code is written.
- **Owner:** the user. Drafted by the `sam3-finetune` session. Last reviewed 2026-12-20, against `main` at `a07d063dd`.
- **Requested by:** the user, 2026-12-20: "seed training.zarr rows with the finetuned sam3 model directly so annotators can immediately use the data", with "left and right eye labels natively if possible".
- **Builds on:**
  - `docs/subject_mask_runs_contract.md` and `docs/refined_subject_masks_runs_contract.md`.
  - `docs/design/2026-10-07-workflow-runner/addendum_2026-12-20_generic_recording_chain.md` (the generic chain; this design adds one chain definition to it).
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
2. It is **a new registered-model mask stage, run on the generic chain** on the runner, with its own validator. `run_sam_subject_masks` is left as it is.
3. Training data is produced only through the normal workflow; no side tool writes a training store.
4. **Left and right from masks is accepted**, with the keypoint cross-check where keypoints exist.
5. **A new registry task type is acceptable only if it records the relevant provenance.** The fields under "Model identity" are therefore required, not advisory: registration refuses a model that lacks any of them.
6. **The seed step uses the image it needs;** a per-step image in the chain module is required.
7. **What to seed first:** the training stores being built from Li and Xiao's recordings. Re-seeding the existing unreviewed masks waits until then ("wait until we can do it with Li and Xiao's data"). The re-seeding rules below stay in the design so the stage is built for both.
8. **Training inputs for a promotable model come from registered per-recording stores.** The January left/right eyes are recovered into the 52 registered `<rec>_recovered_training.zarr` stores and the Batman store is registered (after PR #583); the export then reads registered stores only. No promotable export reads the legacy eye-mask export or a store by path. `palette-training-data` owns that work.

## Design

### The stage

Two commands, because `sam3` needs Python 3.12 and Palette runs on 3.11 and the two must not share an interpreter (revised 2026-12-22):

- `infer` runs the model under the pinned SAM 3 environment, imports no Palette code, reads the crops and writes a **job intermediate**: one file per task under the campaign's job-output root on shared storage, holding per-row masks and scores for the three prompts and the crop run's `source_row_signature` rows. It is not a store and not a training artifact; it is removed by the campaign's cleanup once `seed` has validated. It is one file, with no helper module beside it, because such a step runs with only its own environment and the sealed `pythonpath` importable.
- `seed`, for example `python -m fisheye.segmentation.seed_subject_masks_promptable`, runs under Palette's environment and is the only step that touches the store. It refuses an intermediate whose digest or row signatures differ from the sealed crop run, applies the count rules and the eye-side rule below, and writes the run.

Everything scientific is given by the sealed task: store path, crop run, output run name, the model (registered run id, weights path, weights sha256, base weights sha256), the environment identity digest, prompt recipe id, score threshold.

- **Input:** `crop_runs/<run>/roi_images` of the training store. No keypoints, no detection box. The stage refuses a crop run whose pixel contract or crop size is not one the model's record lists as trained on.
- **Model call:** three text prompts per crop ("fish", "eye", "swim bladder" in recipe v1), detections kept at the recipe's score threshold.
- **Output:** `subject_mask_runs/<run>`, schema `subject_v1_lr` (`subject_body`, `eye_left`, `eye_right`, `swim_bladder`), dense `masks_roi` uint8 and `mask_probs_roi` float16 of shape (rows, 4, H, W), `available_channels` all true, row lineage copied from the crop run, per-component metrics including the model's score, per-component provenance, and the run completion marker. It reuses the existing helpers (`require_runs_parent`, `copy_row_lineage_arrays`, `write_direct_source_crop_row_ids`, `subject_mask_storage_chunks`, `write_subject_mask_component_provenance`, `mark_run_complete`).
- **The command refuses an existing destination**, as the chain requires.
- **Rows the model cannot fill are left empty and say why.** A component is written only when the count is right: exactly one fish, exactly two eyes, at most one swim bladder. Otherwise that component's mask is empty for the row, `mask_present` is false, and a per-row reason is stored (`no_detection`, `too_many_detections`, `one_eye_only`, and for the eye rule `eyes_coincident`, `heading_undefined`). An annotator sees an empty seed, never a guessed one.
- **A part must lie inside the fish (added 2026-12-22, seed method `promptable_subject_mask_seed_v2`).** Before the counts are taken, an eye or swim bladder instance is dropped when more than a sealed fraction of its area lies outside the row's body mask (`part_outside_body_max_fraction`, 0.2 in recipe `sam3_text_prompts_v1`). The no-write dry run on 2,733 November crops found two rows where an "eye" was a reflection on the dish wall and the counts alone passed it; with the rule those rows keep the body and swim bladder and leave both eyes empty with reason `one_eye_only`. The fraction and the score threshold are recorded in the run and checked by the validator against the sealed task.
- **A row with no valid body seeds nothing.** Without exactly one fish there is no body to test the parts against and no reference for the eye rule, so all four components are left empty for that row.
- **An empty seed must never become a trained "absent".** Review state is per component per run, so approving `eye_left` approves every row, including rows whose seed was empty and that nobody drew. The seed therefore stores per-row, per-component validity (`seed_valid`, false for an empty seed). The editable run carries it, and the training export sets `target_valid_channels` false for a row and component whose seed was invalid and that has no edit (`edit_applied` false), so the row is unsupervised for that component. A test covers it: an approved component with empty unedited rows exports those rows as not valid.
- **The editable run** is the chain's second step, made by the existing `prepare_refined_subject_run` through a small command, `python -m fisheye.utils.prepare_refined_subject_mask_run STORE --subject-run ... --refined-run ...`, because a chain step is a command; the function already accepts a seed with all four `subject_v1_lr` channels and starts every component as `pending`. Keypoint assignment does not run there, because the seed has no `eyes_union` channel.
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

The stage runs only a **registered** model, and the registry is never opened on a compute node.

- **Resolved at sealing, on ws1.** The chain's node payload points `PALETTE_REGISTRY_PATH` at a guard path and fails any step that opens a registry. So the sealing command resolves the model in the registry on ws1 and writes the registered run id, the weights path and the weights sha256 into the sealed task. On the node the stage verifies the digest of the file it loads against the task and refuses a mismatch.

- **Registry:** a new task type `subject_masks_promptable` with its own resolver (option (a) from `cluster-training-workload`), on the user's condition that it records the provenance below. Registration refuses a model without: weights sha256, base checkpoint path and sha256, resolved trainer config sha256, `sam3` commit, environment identity, prompt recipe, eye-assignment method id, held-out recordings, and its training inputs. How that is enforced (from `cluster-training-workload`, 2026-12-20):
  - **One atomic entry point**, for example `register_promptable_mask_model`. In a single transaction it writes `training_runs`, then the `training_run_inputs` rows, then `training_models`, checks everything, and commits only if every check passes. A check inside `record_training_model` alone cannot work: `training_run_inputs.run_id` is a foreign key to `training_runs`, and `record_training_run` commits that row before the model row, so a refusal there would leave an orphan run.
  - **The plain paths refuse this task type.** `record_training_run`, `record_training_model` and `maintenance._backfill_model_tables` refuse or skip `subject_masks_promptable`, and a guard test asserts no other code path inserts it. This is a code-level check with a test, not a trigger, so it needs no migration.
  - **Inputs are checked against a declared list.** The model's `training_sets` row names its `dataset_ids`; registration requires one input row per dataset id, plus one `base_weights` row.
  - **A registered model does not change.** `record_training_model` ends in an upsert today; for this task type any change is refused except the status moving from `awaiting_promotion` to `success`.
  - **At sealing, the weights on disk are re-hashed** against the registered `model_sha256`, as `clipped_inference._verify_binding` does, and a mismatch is refused. A row under the existing `subject_masks` type could be selected by `resolve_best_subject_mask_model` and loaded as a U-Net, because that resolver has no architecture filter. A new type needs a code change in the task-type allow-list and no migration. The alternative, a model-family column that the view and both resolvers filter on, needs a migration.
- **Model store:** `models/subject_masks_promptable/<set_id>/<run_id>/` holding the weights with a `content_v1.json` digest, the base checkpoint by path and digest (not copied), the resolved trainer config, the `sam3` commit, the environment identity, metrics, the training-input manifest, the prompt recipe and the eye-assignment method id.
- **Which models may seed.** A seed is a candidate that a person reviews before anything is trained on it, so the stage may run a model registered as `awaiting_promotion`, on three conditions:
  - the sealed task names that model explicitly, by registered run id and weights sha256; the sealing command never picks a model by ranking, and it refuses a model that is not registered or lacks the required provenance;
  - the resolver for unattended use still returns only `success` models, so an `awaiting_promotion` model is never selected implicitly by any stage;
  - the seed run records the model's status at sealing (`model_status_at_seal`), so a reader can tell which seeds came from an unpromoted model.
- **Training inputs are identified by what training read, not by the store (added 2026-12-22, from review by `cluster-training-workload`).** A training store is mutable, so registration never hashes a whole store. For each store input it takes the selection digest written by the export that read it (`palette.training_selection_sha256.v1`, verified against the export's own receipt, `palette.training_export_selection_receipt.v1`, not taken from the registration manifest), or records `not_recorded` under a locator-only schema. A merged export is an allowed trained input and is re-hashed at registration. Registration refuses a training input that is also listed as held out. A model whose inputs are `not_recorded` can be registered as `awaiting_promotion` and cannot be promoted. The export that writes the receipt is not built yet.
- **Promotion** to `success` still requires training inputs Palette can reproduce: a merged export through `export_subject_mask_training_zarr` from registered stores, with the COCO conversion as a recorded step after it. The two exploratory models do not meet that. They may be registered as `awaiting_promotion` with their inputs recorded as they were (source stores, the scratch COCO export, the exporting script's commit), and may seed on the conditions above. Promotion matters for unattended production inference, not for seeding.
- **Recorded in each seed run:** registered model run id, the model's status at sealing, weights digest, base checkpoint digest, prompt recipe id and text, score threshold, per-component score, source crop run and its binding digest, eye-assignment method, producing commit.

### The chain

Seeding is **its own chain, `subject_mask_seed`**, not a step appended to `training_store`. The stores that can take seeds first were not built by `training_store`, and a chain is only a per-recording list of steps, so nothing ties seeding to the build. The crop run is a sealed input. The November stores will run both chains.

| Step | Where | Command | Validator |
|---|---|---|---|
| `infer` | lsf, GPU, own environment | one-file script run by the SAM 3 interpreter; destination the job intermediate | a probe in `fisheye.flow.probes`: row count and `source_row_signature` equal to the sealed crop run; returns the file's sha256 |
| `seed` | lsf | the Palette command above; destination `subject_mask_runs/<run>` | `validate_subject_mask_seed_run` (new, in Palette) |
| `editable_run` | lsf or local, needs `seed` | `fisheye.utils.prepare_refined_subject_mask_run`; destination `refined_subject_masks_runs/<run>` | `validate_refined_subject_mask_contract` (exists) |
| `keypoint_candidate` | lsf or local, needs `seed` | owned by `palette-training-data` (design PR #617): keypoint candidates derived from the seed masks | theirs |

`editable_run` and `keypoint_candidate` both need `seed` and not each other, so a failure in one cannot keep the other from the annotator.

The person comes after `editable_run`, as in the box chain. Importing tasks stays an operator action with the labeling owner.

No validator exists for a raw `subject_mask_runs` run, so this design adds `validate_subject_mask_seed_run` in Palette (not in the runner). It checks schema and channel availability, row identity against the crop run (`crop.frame_indices[source_crop_row_ids] == frame_indices`), dense masks present, per-row validity present, per-component provenance and the completion marker. It refuses a run whose model binding (run id, weights digest, status at sealing) does not match the sealed task, and it returns a 64-hex digest of what it checked, as the chain requires of every validator.

**Environment.** The `infer` step uses the chain's per-step environment (PR #615, merged as d804123ce): an `environment` block of kind `pinned_env_dir` whose interpreter, identity file, identity sha256 and `pythonpath` (the `sam3` clone) are sealed task keys. ws1 checks the identity file's digest before submitting and the node checks it again; the child runs without Palette's source, `LD_LIBRARY_PATH` or `LD_PRELOAD`, with `HOME` and the cache directory in job scratch. The environment is `/groups/johnson/johnsonlab/jeremy/envs/sam3/f6e51f59500a-torch270cu128`. **This is weaker than the per-step image the user asked for on 2026-12-20:** the pin proves which environment was named, not that its files are unchanged. A `.sif` pinned by its own sha256 is a second `kind` for the same block, to be added when an image exists; the chain definition changes in that block only.

### Re-seeding masks that have not been reviewed

This is the second use, after the stores built from Li and Xiao's recordings. It applies to stores that already hold mask runs whose components are still `pending`. Counted on 2026-12-20 from the recordings tree: about 5,350 RedScare rows with all four components pending, 789 GoodCopBadCop, 2,025 Danionella, 600 Batman, 200 sleepyfish rows (cams 94 and 95, eyes and swim bladder), and the January stores, where 3,153 rows have an approved body and pending `eyes_union` and swim bladder.

Rules:

- **Reviewed work is never replaced.** Re-seeding writes a new seed run and a new editable run. It does not write into, rename or delete an existing run.
- **Per component, not per run.** A component that is `approved` in the store's current editable run is kept; only components that are `pending` take the new seed. The January stores are the case: the approved body is kept, and the eyes arrive as separate left and right channels in place of `eyes_union`.
  - **Owner:** `fisheye.refinement.assemble_refined_subject_masks`, which already builds a refined run from components of different source runs (`--refined-component-source`), as it did for the RedScare run that joined a SAM 3 body with existing eye and swim bladder masks. For a re-seed, the chain's second step is this assembly, not `prepare_refined_subject_run`.
  - **Approval is carried only by the existing explicit option.** By default assembly refuses a source component that is not approved and does not carry its review. With `promote_source_review=True` it copies the source's review payload, with the original reviewer and timestamp, onto the new run's component and re-aggregates the run status with method "assembly". The re-seed uses that option for the kept components and records it.
  - **Carried pixels must be identical.** Carrying approval states that pixels reviewed in one run are approved in another. The step's validator asserts that each kept component's `masks_roi` is byte-identical to its source, row for row.
  - **Same crop run.** Assembly requires every source to share one `source_crop_run`, so the new seed is written against the crop run the approved component was reviewed on.
  - **Across schemas.** The target schema is inferred from the set of component names and the source's schema is recorded as `source_label_schema_id`, so a body from a union-schema run can sit in a `subject_v1_lr` run. This is from reading `assemble_refined_subject_masks.py` at `a07d063dd`; it has not been run on a January store and needs a test before use.
- **A pending component with human edits is not re-seeded without a decision.** If `edit_applied` is true on any row of a pending component, or the labeling store holds unapplied saves for it, the sealing command refuses that store and reports it. Someone has drawn there. The check reads the labeling store read-only, with a query agreed with the labeling owner.
- **Stores are never moved or replaced.** Unapplied keypoint saves bind a store's path, device and inode. The chain only adds runs.
- **The sealing command chooses nothing.** It lists, per store, which components are approved, which are pending and untouched, and which are pending with edits; the operator seals from that list.

The training stores being built from Li and Xiao's recordings are the first use. As understood by `palette-training-data` on 2026-12-20, these are 16 stores (four recordings of 2026-11-05 and 2026-11-06, four cameras each; Tg(gfap:PMCA2-mCherry-zf) crosses, 7 to 8 dpf, 384 px crops from the acquisition crop video). Nothing is built yet: the order is base, detector, box review, crops, candidate keypoints, and a seed chain can run only once a crop run exists. No reviewed mask set holds these fish; the nearest by pigmentation are the January fish, which are older and at 512 px. Seeds there should be checked by eye on one camera before a campaign.

## What must not change

- `run_sam_subject_masks`, its method strings and its tests.
- The keypoint eye-assignment method and every consumer of keypoints.
- Dense `masks_roi` as the edit and training surface; a seed is a candidate, never mask authority, and never selector-eligible by being written.
- Existing reviewed runs: the stage writes a new run and touches no other.

## Work this implies, in order

1. Registry task type and resolver (`cluster-training-workload`).
2. Eye-instance assignment method in `subject_eye_assignment`, with tests on reviewed rows.
3. The stage and `validate_subject_mask_seed_run`, with the writer census regenerated and the two contract documents extended.
4. The per-step environment in `fisheye.flow.chain`: done by `palette-training-data`, PR #615. The `infer` script and its probe.
5. The chain definition file under `workflows/chains/` and the sealing command, which resolves the model on ws1.
6. A training export for a promotable model: left/right schema passed explicitly, a split by recording in the builder, and the COCO conversion step.

## What gates the first seeds

No hand-labelled masks of the new fish are needed. In the order expected to bind: the stores themselves (base, detector, box review, crops); the stage, eye-side method, validator, chain definition and per-step image; and registration of the model, which needs the new task type. A retrain is not on that path.

## Open questions for the user

For the user, from 2026-12-22: whether the environment-folder pin is acceptable for seeds or seeding waits for an image; whether the job intermediate between `infer` and `seed` is acceptable; whether a row with no valid body should seed nothing, as built; and whether a merged export may stand as a promotable model's trained input. The keypoint cross-check exists in the `seed` command but the chain definition does not pass a keypoint run to it yet. Two things are unverified and are named where they arise: that assembly accepts a union-schema body in a `subject_v1_lr` run, and how the model behaves on Li and Xiao's fish.

## Decision log

- 2026-12-20: drafted. The user chose a new registered-model stage on the generic chain over extending `run_sam_subject_masks`, and asked whether the mask rule means keypoints are no longer used; the section "Left and right eye" answers that it does not.
- 2026-12-20: the user accepted the mask rule with the keypoint cross-check; accepted a new task type on condition that it records the relevant provenance; required a per-step image; and set the first use as re-seeding masks not yet reviewed, then the stores built from Li and Xiao's recordings.
- 2026-12-20: registration rules made enforceable after `cluster-training-workload` read the registry code: one atomic entry point, plain paths refuse the task type, inputs checked against the training set's dataset ids, no change after registration.
- 2026-12-20: the user agreed that the seed stage may run an explicitly named `awaiting_promotion` model, so seeding does not wait for a promotable retrain.
- 2026-12-20: the user chose registered per-recording stores as the only training inputs for a promotable model, and moved the first use to the stores built from Li and Xiao's recordings; re-seeding existing unreviewed masks waits.
- 2026-12-20: re-seeding rules corrected after `palette-training-data` read the assembly code: approval is carried only through `promote_source_review`, with a byte-identity check.
- 2026-12-20: revised after review by `palette-training-data`: seeding is its own two-step chain; the model is resolved at sealing on ws1 because no node step may open the registry; empty seeds are carried as per-row validity into the export; the per-step image is named as a dependency on the chain module; question 5 is put as two routes.
- 2026-12-22: the stage split into `infer` (SAM 3 environment, no Palette code, writes a job intermediate) and `seed` (Palette environment, the only writer to the store), because a chain step is one command with one environment; the per-step environment landed as PR #615 in its environment-folder form; `keypoint_candidate` (PR #617) added as a sibling of `editable_run`. The user ruled out a one-off writer with an unregistered model. A no-write dry run of the model on the November crops was run first.
- 2026-12-22: built on branch `agent/palette/sam3-mask-seeds-impl-20261222`. Added from the dry run and the build: the part-inside-body rule (seed method v2), the no-valid-body rule, a command for the editable-run step, and, from review by `cluster-training-workload`, training inputs identified by export-time selection digests verified against the export's receipt.
