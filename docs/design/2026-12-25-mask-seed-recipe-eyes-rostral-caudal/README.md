# A mask-seed recipe for adult Danionella: both eyes in one channel, rostral and caudal swim bladder

- **Status:** draft. Implemented on branch `agent/palette/seed-recipe-eyes-rostral-caudal-20261225`, on top of PR #695 (per-row mask seeding, `aaf33fa40`) merged with PR #680 (the mask schema, `88c599c22`). Not merged, not deployed. No store has been seeded with it and no Danionella store exists yet.
- **Owner:** the user. Drafted 2026-12-25. Last reviewed 2026-12-25.
- **Builds on:** `docs/design/2026-12-24-mask-schema-eyes-rostral-caudal/README.md` (the schema; this is its step 2), `docs/design/2026-12-24-seed-crop-compression/README.md` (the seed chain as PR #695 leaves it: sealer, 23 task keys, seed method v4, `seed_crop_source`), `docs/design/2026-12-20-sam3-mask-seeds/README.md` (PR #625, not yet on `main`), `docs/subject_mask_runs_contract.md` ("Promptable-model mask seed runs").

## Problem

Masks for adult Danionella are to be seeded with the existing fine-tuned SAM 3 model (registered model `subject_masks_promptable_sam3_mixed_v2_e6`, trained on larval zebrafish, prompt recipe `sam3_text_prompts_v1`: "fish", "eye", "swim bladder") and written in schema `subject_v1_eyes_rostral_caudal`: `subject_body`, `eyes_both`, `swim_bladder_rostral`, `swim_bladder_caudal`.

Three things stood in the way:

1. The seed writer and its validator were fixed to the left/right schema: four channels `subject_body`, `eye_left`, `eye_right`, `swim_bladder`, exactly two eyes named by heading, at most one swim bladder.
2. A registered model names one prompt recipe, and the sealing command took the seed's rules from it.
3. The sealing command refuses a crop run whose size or pixel contract name is not in the model's `trained_on_crops`. The Danionella crops will be 896 x 896 px at native scale, from a different camera recorder, with a pixel format name of its own (not yet named) and a compression that is very likely `not_recorded`.

## Decisions (the owner's, 2026-12-25)

- **One "swim bladder" prompt; two instances for Danionella; rostral and caudal are assigned by position afterwards.** ("I agree.")
- **Seeding a store whose crop size and pixel format are not in the model's `trained_on_crops` is acceptable provided the override is explicit and recorded.** ("So long as it is recorded, it should be okay.")
- The registry schema, the registration manifest schema and the registered model are not changed.

## Evidence, and its limits

A scratch trial of this model on one Danionella recording: 236 crops of 896 px, score threshold 0.5.

- One fish on all 236.
- Exactly two eyes on 233.
- Swim bladder instances: two on 73, one on 159, none on 4.
- In all 73 two-instance crops the two never overlap, both are inside the body, and they sit at two fixed places along the body. With d = distance from the midpoint of the two eye centroids to the instance centroid, in units of the distance between the two eye centroids: the nearer instance is at d 2.49 to 2.71 (5th to 95th percentile) and is the smaller; the farther is at 4.68 to 5.13 and is the larger.
- In the one-instance crops the instance is at the nearer place in 40, at the farther in 115, elsewhere in 1. (The counts as reported do not add up: 159 one-instance crops in the totals, 158 in this breakdown, and 40 + 115 + 1 = 156. The trial's own output should be re-read before these are quoted.)

**Limits.** One recording, one fish, no ground truth. Nothing here shows that the nearer instance is anatomically the rostral chamber on another fish, at another size or in another posture. The two rule parameters fitted to this trial, the split 3.7 and the gap 1.0, **must be re-measured on the first real store**; the seed run stores what is needed for that (`metrics/swim_bladder_instance_distance`, also for pairs refused as too close). A different value is a new recipe id, never an edit of this one. The trial was not run with this code: SAM 3 is never run in the tests, which use the fake predictor.

## The recipe

`sam3_text_prompts_eyes_rostral_caudal_v1` in `PROMPT_RECIPE_DEFINITIONS` (`fisheye.segmentation.promptable_mask_prompt_recipes`). It has the three prompts of `sam3_text_prompts_v1`, the same default score threshold (0.5) and outside-body fraction (0.2), and a `layout` that gives the output schema and labels and selects the rules. Its rule record (`PromptRecipe.seed_rules()`) is written into every seed run's model binding and compared with the recipe by the validator:

```json
{
  "layout": "eyes_both_swim_bladder_rostral_caudal",
  "label_schema_id": "subject_v1_eyes_rostral_caudal",
  "mask_labels": ["subject_body", "eyes_both", "swim_bladder_rostral", "swim_bladder_caudal"],
  "subject_body": "exactly_one_fish",
  "part_outside_body_rule": "drop_eye_and_swim_bladder_instances_with_outside_body_fraction_above_max",
  "eyes_both": "union_of_exactly_two_eye_instances_inside_the_body_with_iou_at_most_eyes_overlap_max_iou",
  "eyes_overlap_max_iou": 0.05,
  "eye_sides": "not_assigned",
  "swim_bladder_instances": "at_most_two_inside_the_body",
  "swim_bladders_overlap_max_iou": 0.05,
  "chamber_reference": "eyes_both_valid_midpoint_of_the_two_eye_instance_centroids",
  "chamber_distance": "distance_from_eye_midpoint_to_instance_centroid_over_distance_between_eye_centroids",
  "two_instances": "nearer_is_rostral_farther_is_caudal",
  "chamber_min_distance_gap": 1.0,
  "one_instance": "rostral_if_distance_below_split_else_caudal_other_chamber_empty_not_valid",
  "single_chamber_split_distance": 3.7,
  "without_valid_eyes_both": "no_chamber_seeded_no_body_centroid_fallback",
  "contours": "none",
  "eye_geometry": "none"
}
```

### The rules, per row, in this order (`fisheye.segmentation.seed_eyes_rostral_caudal.decide_rows`)

1. **Unnamed crop pixels win.** A row whose crop pixels have no named pixel format seeds nothing: reason 13 `crop_pixels_not_named` on all four components (PR #695's rule, unchanged).
2. **Body: exactly one fish instance**, by the left/right recipe's own function. More than one is `too_many_detections`; the highest-scoring one is not taken (see "Where the brief and the code disagreed"). Without a valid body nothing else is seeded: `body_unavailable` for a part that was detected, `no_detection` otherwise.
3. **Part-inside-body rule**, as today and before counting: an eye or swim bladder instance with more than the sealed fraction of its pixels outside the body is dropped.
4. **`eyes_both`:** exactly two eye instances left (`no_detection`, `one_eye_only`, `too_many_detections` otherwise), whose centroids are not the same point (`eyes_coincident`) and whose IoU is at most `eyes_overlap_max_iou` (`eyes_overlap`). The mask is the OR of the two; the probability is their per-pixel maximum; `metrics/model_score` is the lower of the two scores. No left/right, no heading rule, no keypoint cross-check (the seed command refuses a keypoint run with this recipe).
5. **Swim bladder:** none left is `no_detection` on both chambers; more than two is `too_many_detections` on both; two whose IoU exceeds `swim_bladders_overlap_max_iou` is `swim_bladders_overlap` on both.
6. **Rostral and caudal** need a valid `eyes_both`; without one both chambers are `eye_reference_unavailable` (the body centroid is never used instead). d is as defined above, in float64.
   - Two instances: the nearer is `swim_bladder_rostral`, the farther `swim_bladder_caudal`. If their d differ by less than `chamber_min_distance_gap` (1.0), both are refused, `chambers_too_close`.
   - One instance: rostral if d < `single_chamber_split_distance` (3.7), caudal otherwise. The other chamber is empty and not valid, `chamber_not_detected`: an empty seed the labeler draws or marks absent.
7. All four channels are written as available. Every empty is `seed_valid` false with its reason. No contours, no eye geometry and no eye-pair relation are written, and `component_contours_components` is not declared.

### Reason codes

Reused where the meaning fits: `no_detection` (1), `too_many_detections` (2), `one_eye_only` (3), `eyes_coincident` (4), `body_unavailable` (7), `eyes_overlap` (8), `crop_pixels_not_named` (13). Added to the one map (`SEED_REASON_LABELS`), on the chamber components only:

| code | name | meaning |
|---|---|---|
| 14 | `swim_bladders_overlap` | two instances overlap more than the recipe allows |
| 15 | `chambers_too_close` | two instances whose d differ by less than the minimum gap |
| 16 | `chamber_not_detected` | one instance was found and named as the other chamber |
| 17 | `eye_reference_unavailable` | instances were found, but the row has no valid `eyes_both` |

A run of the left/right layout lists codes 0 to 13 in `seed_validity_contract.reason_labels`, as before, and the validator refuses 14 to 17 in it.

### What a run of this recipe holds

- `method` `promptable_subject_mask_seed_v4`, `label_schema_id` `subject_v1_eyes_rostral_caudal`, the four labels, `(N, 4, H, W)` masks and probabilities, `(N, 4)` `seed_valid` and `seed_reason_code`.
- `seed_model_binding`: `prompt_recipe_id` (the model's recipe, the one the intermediate was made with), `seed_recipe_id` (this recipe), `prompts`, `eye_rule_limits` (`{"eyes_overlap_max_iou": 0.05}`), `seed_rules` (the record above).
- `seed_validity_contract.count_rules` for the four components; `chamber_assignment` (method, the rules, where the measurements are, row counts by outcome).
- `metrics`: the common arrays, and in place of `eye_assignment_reference`, `eye_assignment_body_fallback` and `eye_keypoint_check`: `eye_reference_midpoint_xy` `(N, 2)`, `eye_reference_separation_px` `(N,)` and `swim_bladder_instance_distance` `(N, 2)`, float64, NaN where not measured, nearer first.
- Per-component provenance with the prompt key; the chambers also name the assignment method.

## Which recipe a seed uses

The sealing command takes `--seed-recipe RECIPE`. Without it the seed recipe is the model's registered recipe. Another recipe is taken only when its prompts are exactly the registered recipe's (the same model inputs, different post-processing); an unknown recipe and a recipe with other prompts are refused.

- The `infer` step still runs with `prompt_recipe_id`, the model's recipe: the intermediate records the recipe the model was actually called with.
- The `seed` step gets both (`--prompt-recipe-id`, `--seed-recipe-id`), checks the intermediate against the first and applies the rules of the second.
- Both ids are sealed in the task and recorded in the run's model binding. The binding names `seed_recipe_id` only when it differs from `prompt_recipe_id`, so a run made with the model's own recipe records exactly what it did before.
- The score threshold and the outside-body fraction default to the seed recipe's values.

**The registry module is not changed.** `registry/promptable_mask_models.py` requires a manifest's `eye_assignment_method` to be the left/right constant. That check is on registration, and it does not stand in the way of sealing, seeding or validating a seed of this recipe with the already registered model: nothing in the seed chain reads `eye_assignment_method`. It would have to become recipe-aware only when a model is registered *for* a recipe of this layout (the joint fine-tune), which is not done here.

## The recorded trained-on override

`_require_trained_on` refuses a crop run whose `(roi_height, roi_width, pixel_contract)` is not in the model's `trained_on_crops`. Without the new option that refusal is unchanged, message included.

`--allow-crops-the-model-was-not-trained-on REASON` (the reason is required and may not be blank) seals such a store and records:

```json
{
  "used": true,
  "reason": "adult Danionella pilot: 896 px crops from the new recorder; seeds are reviewed by a person",
  "model_trained_on_crops": [{"pixel_contract": "orange_mono_pynvvc_luma_uint8_v1", "roi_height": 384, "roi_width": 384}],
  "store_crop": {"roi_height": 896, "roi_width": 896, "pixel_contract": "<the store's name>", "compression_status": "not_recorded"}
}
```

- in the sealed task (`trained_on_override`, canonical JSON);
- in the sealing report (`trained_on_override`, `trained_on_override_note`) and on stderr (`note: <task id>: OVERRIDE USED: ...`);
- on the seed run (`seed_trained_on_override`), in its `run_provenance.params.trained_on_override` and in the seed command's summary. The seed writer first checks that `store_crop` still describes the crop run (size, contract name, compression status) and refuses otherwise;
- in the validator's evidence digest. The validator requires the record to be well formed, `store_crop` to describe the crop run as it is and not to be one of the listed crops, and, given the sealed task, the record to be the sealed one.

A store whose crops the model *was* trained on seals with the fixed value `{"used":false}` whether or not the option was given (the override was not used), and its seed run carries no record. A crop run with **no pixel contract at all** is still refused: that refusal comes from the crop-source reader (`declares no pixel contract`), before the trained-on check, and the option does not reach it. The undecided pixel format name of the Danionella recorder therefore has to be declared on the crop run before a store can be sealed.

**What the validator cannot check.** It does not open the registry, so it cannot tell that a run *should* carry an override. A run whose record was removed validates when no sealed task is given; the chain always gives the sealed task, and then it is refused.

## Task keys: 23 to 25

Two keys were added to `workflows/chains/subject_mask_seed.json`, both always present so the chain has one definition:

| key | value when the option is not used | example when used |
|---|---|---|
| `seed_recipe_id` | the model's `prompt_recipe_id` (`sam3_text_prompts_v1`) | `sam3_text_prompts_eyes_rostral_caudal_v1` |
| `trained_on_override` | `{"used":false}` | the canonical JSON of the record above |

`seed_recipe_id` is a plain id, not a JSON record: with `prompt_recipe_id` beside it, both ids are sealed and nothing else needs to be said. The definition's digest is `39b1c4e9…c007` (25 keys); it was `38b1a285…5b67` with 23.

**Tasks of earlier definitions** are handled as before (`docs/design/2026-12-24-seed-crop-compression/README.md`, "What happens to what exists"): `chain.load_task` refuses a task whose keys are not exactly the definition's, `plan` lists it as skipped, and a step with a sentinel stays done without the task being read. An old task with an unfinished step cannot be finished under this definition. This now applies to 23-key tasks too. If this change is deployed before any store is sealed under PR #695's definition, no 23-key task will exist outside tests; that is expected, and nothing depends on it: a test covers the 20-, 22- and 23-key tasks.

## Version decisions

- **Seed method stays `promptable_subject_mask_seed_v4`.** The validator compares the method for equality (`subject_mask_seed_validation.py`: `method != SEED_METHOD and method not in SEED_METHODS_WITHOUT_CROP_SOURCE`, and `binding.get("seed_method") != method`); every other reader matches the prefix `promptable_subject_mask_seed_` (`shared/subject_mask_seed_validity.py`: `is_seed_run`). The method names the writer and what a run must record (v4: the crop source). The rules were already those of the recipe the binding names (`eye_rule_limits` is checked against the recipe). So a run says which rules made it through its recipe: `seed_recipe_id` when present, else `prompt_recipe_id`, and for a layout other than left/right also `seed_rules`, compared with the recipe. A new method id would have added a third accepted method string and a second way of saying the same thing.
- **No ambiguity.** A v4 run without `seed_recipe_id` whose prompt recipe is `sam3_text_prompts_v1` is a left/right run and is held to `subject_v1_lr`; removing `seed_recipe_id` from a run of this recipe makes it fail on its schema. A binding that names its own prompt recipe as the seed recipe is refused (one way to write each run). A v3 run can name no seed recipe.
- **No v4 run exists** (PR #695 is not deployed), so v4 gains this before it ships, as it gained the row rule.
- **v3 runs and v4 runs of `sam3_text_prompts_v1` validate exactly as before**, with the same evidence digest: the digest document gains `trained_on_override` only for a run that carries the record.
- **`seed_crop_source` stays schema v2**, unchanged. The override is its own attribute because that record is compared for equality with what the crop run gives.
- **An older deployment** (PR #695 alone) that met a run of this recipe would refuse it on `label_schema_id`.

## The infer script (not run here; reasoned from the code)

`workflows/chains/scripts/sam3_mask_seed_infer.py` cannot be run in the tests' environment with the real model; the following is read from the code, and the non-model part is exercised by the tests with a fake predictor on 64 x 64 and 80 x 96 crops.

- **No cap on detections per prompt.** `collect_detections` keeps every instance whose score is above the threshold and whose mask is not empty, sorted by score. Two swim bladder instances on a crop both reach the intermediate. The intermediate's reader (`promptable_mask_seed_intermediate`) holds any number of detections per row (`for_row`). What `Sam3Processor` itself returns is outside this code; the trial got two instances on 73 crops through the same processor call.
- **No 384 px assumption.** Height and width come from `roi_images.shape` everywhere; the header records them; the reader and the seed writer take them from the header and check them against the crop run. `Sam3Predictor.predict` passes the crop as an image of its own size.
- **Changed:** one entry added to the script's copy of the prompts (`PROMPT_RECIPES`), because a test holds that copy equal to Palette's recipes. The infer step of a task sealed with `--seed-recipe` is still called with the model's recipe id.
- **A size risk, not fixed here.** The script holds every detection's float16 probability map in memory and writes one `.npz`: about 1.6 MB per detection at 896 x 896 against 0.3 MB at 384 x 384. With about five detections per crop that is roughly 8 MB per crop row before compression, held once in lists and once more when stacked, and the seed step loads the file whole. 236 crops is about 2 GB; a store of 2,000 crops would be about 16 GB twice over. The memory request of the `infer` and `seed` jobs has to be set for it, or the intermediate needs a streamed form, before a large 896 px store is seeded.

## Editable run and downstream

`prepare_refined_subject_run` (PR #680) makes the editable run with `label_schema_id` `subject_v1_eyes_rostral_caudal` and the four components, and copies `seed_valid`. A test drives the chain's own commands from a sealed task (fake infer, seed, editable run) on two stores, 80 x 96 crops with a declared contract of another name, and constant-QP acquisition crops with an unnamed row, and then runs, on the result: the chain's validators, `validate_refined_subject_mask_contract`, `rows_without_named_crop_pixels`, and the task builder (`plan-masks --split-empty-seed`) for each of the four components. No labeling code was changed.

## Classification (AGENTS.md, "Preserve contracts before simplifying implementations")

- **Scientific/schema change:** a new seeding recipe with its own rules, writing a schema no seed wrote before. Added beside the existing recipe.
- **A refusal lifted, deliberately and only on request:** a store whose crops are not in the model's `trained_on_crops` is sealed when the override option is given, and the override is recorded.
- **Persisted-grammar changes:** two task keys (new definition digest; old tasks handled as above); reason codes 14 to 17; `seed_model_binding.seed_recipe_id` and `seed_rules`, `chamber_assignment`, three metrics and `seed_trained_on_override`, all only on runs that use the new recipe or the override. The seed method and the `seed_crop_source` schema are unchanged.
- **Identical** (pinned by the existing tests, which pass unchanged except for the task key count, and by a fingerprint of a `sam3_text_prompts_v1` run captured on `7f5204052` before this change: payload digest, every array, every metric, the attribute set, the binding, the component provenance): everything a run of `sam3_text_prompts_v1` holds; `PromptRecipe.as_record()` for that recipe (what a model registration records); v3 validation and the v3 and v4 evidence digests; the trained-on refusal without the option; the crop-source reader and every refusal of PR #695; the infer step's command for a task; the intermediate format; the editable-run step; the registry, the registration manifest and the registered model.
- **New reported fields:** `prompt_recipe_id`, `seed_recipe_id`, `seed_recipe` (the recipe record) in the sealing result; per store `prompt_recipe_id`, `seed_recipe_id`, `seed_label_schema_id`, `trained_on_override`, `trained_on_override_note`. For a run of the new recipe the seed command's summary adds `label_schema_id` and `seed_recipe_id`.

## What the validator checks on a run of this recipe, and what it cannot

Checked: the schema and labels; the binding's recipes, prompts, limits and rule record; shapes `(N, 4, ...)`; `seed_valid` against the reasons and against emptiness; the reasons each component may carry; containment in the body; a chamber valid only with a valid `eyes_both`; `eye_reference_unavailable` only without one; two chambers refused together with one reason, or one seeded with `chamber_not_detected` on the other; the stored eye reference present exactly on rows with a valid `eyes_both`; the two chambers not overlapping beyond the limit; and, with each seeded chamber's d recomputed from its mask and the stored reference: equal to the stored d, rostral nearer than caudal by at least the gap, a single chamber on its side of the split.

Not checkable from the output: that `eyes_both` is the union of two instances, and that the stored eye midpoint and separation are those of the two instances (the union does not determine them). The metrics are not in the payload digest. For `eyes_both` the containment check allows the fraction times `1 + eyes_overlap_max_iou`, because the union of two instances that each passed can exceed the fraction by at most that factor.

## Not done

- **Export and COCO conversion for the new schema** (step 3 of the schema design): `export_subject_mask_training_zarr` refuses the schema; `subject_mask_training_zarr_to_coco` and the U-Net config know only the v1 schemas.
- **The joint fine-tune** (a model trained for this layout), and with it registering a model for a recipe of this layout: the registration's `eye_assignment_method` check is left/right only.
- **Analysis consumers** that read left/right eyes and one swim bladder by name (listed in the schema design).
- **A Danionella store does not exist yet.** Nothing was sealed or seeded.
- **The crop run's pixel format name is undecided.** A crop run must declare a contract (or be named by the reader) to be sealed; the override covers a name the model was not trained on, not a missing one. The Danionella crop recorder's compression will most likely be `not_recorded`, which the crop-source reader accepts only beside a declared contract.
- **The split and the gap are not validated** beyond the one trial; re-measure on the first real store.
- **Labeling app** display, contours and tail refresh for the new components (labeling owner; listed in the schema design).
- The intermediate's memory use at 896 px (above).

## Where the brief and the code disagreed

- "Body: as today (highest score ...)": the code takes the body only when there is **exactly one** fish instance and refuses two (`too_many_detections`); it never picks the highest-scoring one. This recipe does what the code does.
- The existing tests could not all pass unchanged: six assertions pin the number of task keys (23) or pass a hand-built task to the seed validator. They were changed for the key count only; no assertion about a `sam3_text_prompts_v1` run changed.

## Decision log

- 2026-12-25: the owner decided one "swim bladder" prompt with rostral/caudal by position, and that crops outside the model's `trained_on_crops` may be seeded when the override is explicit and recorded.
- 2026-12-25: built. Seed recipe sealed as `seed_recipe_id` beside `prompt_recipe_id`; infer keeps the model's recipe; seed method stays v4 with the recipe in the binding; override as its own sealed key and run attribute; reason codes 14 to 17; registry untouched.
