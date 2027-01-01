# A mask-seed recipe for adult Danionella: both eyes in one channel, rostral and caudal swim bladder

- **Status:** draft. Implemented on branch `agent/palette/seed-recipe-eyes-rostral-caudal-20261225`, on top of PR #695 (per-row mask seeding, `aaf33fa40`) merged with PR #680 (the mask schema, `88c599c22`); PR #704, revised after its independent review. Not merged, not deployed. No store has been seeded with it and no Danionella store exists yet.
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

Measurements taken afterwards from the same trial output, to set the limits below (235 crops with two eyes and a body; 304 swim bladder instances):

- Eye area ratio, larger over smaller: at most 1.173 (99th percentile 1.166).
- Distance between the two eye centroids over sqrt(body area in pixels): 0.230 to 0.276.
- d of the swim bladder instances: 112 in 2.33 to 2.74, 188 in 4.44 to 5.29, 1 below 2.4 (still above 2.0), 3 at 6 or more, none between 3.0 and 4.4.

**Limits.** One recording, one fish, no ground truth. Nothing here shows that the nearer instance is anatomically the rostral chamber on another fish, at another size or in another posture. The rule parameters fitted to this trial, the two distance windows (2.0 to 3.1 and 4.1 to 5.7), the gap 1.0, the eye area ratio limit 1.5 and the eye separation range 0.18 to 0.34, **must be re-measured on the first real store**; the seed run stores what is needed for that: `metrics/swim_bladder_instance_distance` (also for instances and pairs that were refused), `metrics/eye_reference_separation_px` and `metrics/eye_instance_area_px` (for seeded eyes; `metrics/area_px` has the body). The windows are wider than what was seen (the rostral one by 0.33 below and 0.36 above, the caudal one by 0.34 and 0.41) and the eye limits wider still, so that another fish is not refused wholesale; how much wider is a guess. A different value is a new recipe id, never an edit of this one. The trial was not run with this code: SAM 3 is never run in the tests, which use the fake predictor.

## The recipe

`sam3_text_prompts_eyes_rostral_caudal_v1` in `PROMPT_RECIPE_DEFINITIONS` (`fisheye.segmentation.promptable_mask_prompt_recipes`). It has the three prompts of `sam3_text_prompts_v1`, the same default score threshold (0.5) and outside-body fraction (0.2), and a `layout` that gives the output schema and labels and selects the rules. Its rule record (`PromptRecipe.seed_rules()`) is written into every seed run's model binding and compared with the recipe by the validator:

```json
{
  "layout": "eyes_both_swim_bladder_rostral_caudal",
  "label_schema_id": "subject_v1_eyes_rostral_caudal",
  "mask_labels": [
    "subject_body",
    "eyes_both",
    "swim_bladder_rostral",
    "swim_bladder_caudal"
  ],
  "subject_body": "exactly_one_fish",
  "part_outside_body_rule": "drop_eye_and_swim_bladder_instances_with_outside_body_fraction_above_max",
  "eyes_both": "union_of_exactly_two_plausible_eye_instances_inside_the_body_with_iou_at_most_eyes_overlap_max_iou",
  "eyes_overlap_max_iou": 0.05,
  "eyes_plausibility": "larger_area_over_smaller_at_most_eyes_area_ratio_max_and_centroid_separation_over_sqrt_body_area_px_within_range_inclusive",
  "eye_sides": "not_assigned",
  "swim_bladder_instances": "at_most_two_inside_the_body",
  "swim_bladders_overlap_max_iou": 0.05,
  "chamber_reference": "eyes_both_valid_midpoint_of_the_two_eye_instance_centroids",
  "chamber_distance": "distance_from_eye_midpoint_to_instance_centroid_over_distance_between_eye_centroids",
  "distance_windows": "inclusive_at_both_ends",
  "two_instances": "nearer_is_rostral_farther_is_caudal_only_if_nearer_in_rostral_window_and_farther_in_caudal_window_else_neither_chamber",
  "one_instance": "rostral_if_distance_in_rostral_window_caudal_if_in_caudal_window_other_chamber_empty_not_valid_else_neither_chamber",
  "without_valid_eyes_both": "no_chamber_seeded_no_body_centroid_fallback",
  "contours": "none",
  "eye_geometry": "none",
  "parameters": "seed_rule_parameters_sealed_in_the_task_and_recorded_in_the_model_binding",
  "default_parameters": {
    "rostral_distance_min": 2.0,
    "rostral_distance_max": 3.1,
    "caudal_distance_min": 4.1,
    "caudal_distance_max": 5.7,
    "chamber_min_distance_gap": 1.0,
    "eyes_area_ratio_max": 1.5,
    "eye_separation_over_sqrt_body_area_min": 0.18,
    "eye_separation_over_sqrt_body_area_max": 0.34
  }
}
```

### The rule numbers are seeding parameters, not fixed values

The owner, on the windows and limits (2026-12-25): "this can't be hardcoded, we have different cameras and videos that we will be training on/seeding from." The quantities stay scale-free (eye separations; ratios), and their values are seeding parameters that work the way `score_threshold` and `part_outside_body_max_fraction` already do:

| parameter | default | meaning |
|---|---|---|
| `rostral_distance_min`, `rostral_distance_max` | 2.0, 3.1 | the rostral window of d, both ends inclusive |
| `caudal_distance_min`, `caudal_distance_max` | 4.1, 5.7 | the caudal window of d, both ends inclusive |
| `chamber_min_distance_gap` | 1.0 | two instances closer than this in d are refused |
| `eyes_area_ratio_max` | 1.5 | larger eye instance area over the smaller |
| `eye_separation_over_sqrt_body_area_min`, `..._max` | 0.18, 0.34 | eye centroid separation over sqrt(body area in pixels), inclusive |

- **Recipe default:** `PromptRecipe.seed_rule_parameters()`; in the recipe record as `seed_rules.default_parameters`.
- **Sealer option:** `--seed-rule-parameter NAME=VALUE`, repeatable. Refused: a name the recipe does not have, a value that is not a finite number, a name given twice, a window or range whose minimum is not below its maximum, rostral and caudal windows that overlap or touch, a negative distance or gap, an area ratio limit below 1, and any parameter at all for a recipe that has none (the left/right recipe).
- **Sealed:** one task key, `seed_rule_parameters`, the canonical JSON of the complete effective set (all eight, defaults included), or `{}` for the left/right recipe.
- **Seed step:** `--seed-rule-parameters JSON`; refused unless it is canonical JSON of exactly the recipe's parameters and consistent.
- **Recorded on the seed run:** `seed_model_binding.seed_rule_parameters` (effective) beside `seed_model_binding.seed_rules.default_parameters` (the recipe's), and `chamber_assignment.parameters`, `parameter_defaults` and `parameters_overridden` (name to default and effective), so a reader sees what was overridden. A left/right run records none of it.
- **Validated:** the run's rows are held to the run's own recorded parameters, and, given the task's values, the recorded set must be the sealed one. Nothing is compared with the recipe's defaults.
- **Reported:** the sealing result and each store's report carry `seed_rule_parameters`, `seed_rule_parameter_defaults` and `seed_rule_parameters_not_default`; one stderr note per parameter that differs from the default.
- The two IoU limits (`eyes_overlap_max_iou`, `swim_bladders_overlap_max_iou`) and the left/right recipe's eye-rule limits stay recipe constants, checked against the recipe as before. `sam3_text_prompts_v1.as_record()` is unchanged.

### Choosing the parameters for a campaign

The right values for another camera, species or age are not known before seeding. A seed run of this recipe stores what the rules measured, also where they refused:

- `metrics/swim_bladder_instance_distance`: d of every instance on rows with a valid `eyes_both` and one or two instances, named or refused;
- `metrics/eye_pair_area_ratio` and `metrics/eye_pair_separation_over_sqrt_body_area`: for every row with exactly two eye instances inside the body, accepted or refused.

`python -m fisheye.segmentation.measure_seed_rule_parameters STORE --seed-run RUN [--json]` (function `measure_seed_rule_parameters`; read-only, unconsolidated, writes nothing) prints, for those three quantities, the count, percentiles (0, 1, 5, 25, 50, 75, 95, 99, 100) and a coarse histogram; how many values lie inside the run's own parameters; the gap between the two instances of a row; and how many rows each rule refused per component. The intended use: seed a first store (the defaults, or wide values), read the distributions, seal the next campaign with values chosen from them.

What it cannot show: d on a row whose eyes were refused (no reference to measure from). Choose the eye parameters first, seed again, then read d. Rows with three or more instances, overlapping instances or no body store no d.

### The rules, per row, in this order (`fisheye.segmentation.seed_eyes_rostral_caudal.decide_rows`)

1. **Unnamed crop pixels win.** A row whose crop pixels have no named pixel format seeds nothing: reason 13 `crop_pixels_not_named` on all four components (PR #695's rule, unchanged).
2. **Body: exactly one fish instance**, by the left/right recipe's own function. More than one is `too_many_detections`; the highest-scoring one is not taken (see "Where the brief and the code disagreed"). Without a valid body nothing else is seeded: `body_unavailable` for a part that was detected, `no_detection` otherwise. The eye rule is therefore never reached without a valid body.
3. **Part-inside-body rule**, as today and before counting: an eye or swim bladder instance with more than the sealed fraction of its pixels outside the body is dropped.
4. **`eyes_both`:** exactly two eye instances left (`no_detection`, `one_eye_only`, `too_many_detections` otherwise), whose centroids are not the same point (`eyes_coincident`), whose IoU is at most `eyes_overlap_max_iou` (`eyes_overlap`), and which are **plausibly the two eyes** (`eyes_implausible` otherwise):
   - the larger area over the smaller is at most `eyes_area_ratio_max` (default 1.5; measured at most 1.173);
   - the distance between the two centroids over sqrt(body area in pixels) is within `eye_separation_over_sqrt_body_area_min` to `..._max` (default 0.18 to 0.34, both ends inclusive; measured 0.230 to 0.276).

   The mask is the OR of the two; the probability is their per-pixel maximum; `metrics/model_score` is the lower of the two scores. No left/right, no heading rule, no keypoint cross-check (the seed command refuses a keypoint run with this recipe). The case this is for: both real eyes fused into one instance plus a small false "eye" elsewhere would otherwise give a wrong reference, and a bladder truly at the caudal place could be named rostral. With it the eyes are not seeded and nothing is named.
5. **Swim bladder:** none left is `no_detection` on both chambers; more than two is `too_many_detections` on both; two whose IoU exceeds `swim_bladders_overlap_max_iou` is `swim_bladders_overlap` on both.
6. **Rostral and caudal** need a valid `eyes_both`; without one both chambers are `eye_reference_unavailable` (the body centroid is never used instead). d is as defined above, in float64. A chamber is named only when its d lies in its window: by default rostral `[2.0, 3.1]`, caudal `[4.1, 5.7]`, **both ends inclusive**. Between and outside the windows is "don't know".
   - Two instances: if their d differ by less than `chamber_min_distance_gap` (1.0), both are refused, `chambers_too_close`. Otherwise the nearer is `swim_bladder_rostral` and the farther `swim_bladder_caudal` only when the nearer lies in the rostral window **and** the farther in the caudal window; if not, neither chamber is seeded, `chamber_ambiguous` on both.
   - One instance: rostral inside the rostral window, caudal inside the caudal window; the other chamber is then empty and not valid, `chamber_not_detected` (an empty seed the labeler draws or marks absent). Outside both windows neither chamber is seeded, `chamber_ambiguous` on both. A curled fish whose only blob is at d 3.5, and one blob spanning both chambers at about 3.65 to 3.7, seed nothing.
   - With the default values the gap is implied by the windows (they are 1.0 apart); it is kept, recorded and checked, and with other windows it is a rule of its own. One consequence of floating point: 4.1 - 3.1 is 0.9999999999999996, so a pair exactly at the two facing ends is refused as too close. Nothing is named wrongly by it.
7. All four channels are written as available. Every empty is `seed_valid` false with its reason. No contours, no eye geometry and no eye-pair relation are written, and `component_contours_components` is not declared.

### Reason codes

Reused where the meaning fits: `no_detection` (1), `too_many_detections` (2), `one_eye_only` (3), `eyes_coincident` (4), `body_unavailable` (7), `eyes_overlap` (8), `crop_pixels_not_named` (13). Added to the one map (`SEED_REASON_LABELS`):

| code | name | on | meaning |
|---|---|---|---|
| 14 | `swim_bladders_overlap` | chambers | two instances overlap more than the recipe allows |
| 15 | `chambers_too_close` | chambers | two instances whose d differ by less than the minimum gap |
| 16 | `chamber_not_detected` | one chamber | one instance was found and named as the other chamber |
| 17 | `eye_reference_unavailable` | chambers | instances were found, but the row has no valid `eyes_both` |
| 18 | `chamber_ambiguous` | chambers | one or two instances whose d are not in the rostral and caudal windows |
| 19 | `eyes_implausible` | `eyes_both` | two eye instances too unequal in area, or too close or too far apart for the body |

A run of the left/right layout lists codes 0 to 13 in `seed_validity_contract.reason_labels`, as before, and the validator refuses 14 to 19 in it.

### What a run of this recipe holds

- `method` `promptable_subject_mask_seed_v4`, `label_schema_id` `subject_v1_eyes_rostral_caudal`, the four labels, `(N, 4, H, W)` masks and probabilities, `(N, 4)` `seed_valid` and `seed_reason_code`.
- `seed_model_binding`: `prompt_recipe_id` (the model's recipe, the one the intermediate was made with), `seed_recipe_id` (this recipe), `prompts`, `eye_rule_limits` (`{"eyes_overlap_max_iou": 0.05}`), `seed_rules` (the record above, with the default parameters), `seed_rule_parameters` (the effective parameters).
- `seed_validity_contract.count_rules` for the four components; `chamber_assignment` (method, the rules, where the measurements are, row counts by outcome).
- `metrics`: the common arrays, and in place of `eye_assignment_reference`, `eye_assignment_body_fallback` and `eye_keypoint_check`: `eye_reference_midpoint_xy` `(N, 2)`, `eye_reference_separation_px` `(N,)`, `eye_instance_area_px` `(N, 2)`, `eye_pair_area_ratio` `(N,)`, `eye_pair_separation_over_sqrt_body_area` `(N,)` and `swim_bladder_instance_distance` `(N, 2)`, float64, NaN where not measured. The two pair ratios are stored for refused pairs too. The distances are nearer first and are kept for refused instances too.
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

## Task keys: 23 to 26

Three keys were added to `workflows/chains/subject_mask_seed.json`, all always present so the chain has one definition:

| key | value when the option is not used | example when used |
|---|---|---|
| `seed_recipe_id` | the model's `prompt_recipe_id` (`sam3_text_prompts_v1`) | `sam3_text_prompts_eyes_rostral_caudal_v1` |
| `trained_on_override` | `{"used":false}` | the canonical JSON of the record above |
| `seed_rule_parameters` | `{}` for the left/right recipe; the eight defaults for this recipe | `{"caudal_distance_max":5.7,"caudal_distance_min":4.0,"chamber_min_distance_gap":1.0,"eye_separation_over_sqrt_body_area_max":0.34,"eye_separation_over_sqrt_body_area_min":0.18,"eyes_area_ratio_max":1.5,"rostral_distance_max":3.6,"rostral_distance_min":2.0}` |

`seed_recipe_id` is a plain id, not a JSON record: with `prompt_recipe_id` beside it, both ids are sealed and nothing else needs to be said. The definition's digest is `1c92a733…eedd` (26 keys); it was `38b1a285…5b67` with 23.

**Tasks of earlier definitions** are handled as before (`docs/design/2026-12-24-seed-crop-compression/README.md`, "What happens to what exists"): `chain.load_task` refuses a task whose keys are not exactly the definition's, `plan` lists it as skipped, and a step with a sentinel stays done without the task being read. An old task with an unfinished step cannot be finished under this definition. This now applies to 23-key and 25-key tasks too (25 keys: this change before the parameters were sealed; it existed only on this branch). If this change is deployed before any store is sealed under PR #695's definition, no 23-key task will exist outside tests; that is expected, and nothing depends on it: a test covers the 20-, 22-, 23- and 25-key tasks.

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

### The trained-on override on the editable run

A seed run that carries `seed_trained_on_override` with `used` true has that record copied onto the editable run made from it: `seed_trained_on_override` (the same record) and `seed_trained_on_override_source` (`{"source_stage": "subject_mask_runs", "source_run": "<seed run>"}`). A reader of the run a person reviews sees it without following `source_subject_mask_run`. It is written where the editable run's `seed_validity` is (`refined_subject_mask_review._open_or_create_refined_subject_run`, through the existing `extra_attrs` of the run writer; the record comes from `shared.subject_mask_seed_validity.editable_run_trained_on_override_attrs`), so every caller of `prepare_refined_subject_run` gets it, not only the chain's command. The chain's `editable_run` validator (`probes.refined_subject_mask_editable_run`) requires both attributes to equal what the seed gives when the seed has a used override, and both to be absent when it has none; its evidence digest gains the record only then. An editable run made from a seed without an override is written exactly as before. This holds for the left/right recipe too: that recipe with the override seals and seeds, and its editable run carries the record (a test drives it).

### Assembly refuses a source run of this schema

`assemble_refined_subject_masks` writes `subject_v1_lr` components only. PR #680 made it refuse per-component sources named for the new components; `--body-refined-run` on a run of this schema with `--allow-unapproved-components` still wrote a body-only `refined_subject_v1_body` run and moved `latest` (found in review of PR #704). Assembly now refuses any source run, whichever option named it (subject, body, eye, swim, their refined forms, or per-component), whose `label_schema_id` is `subject_v1_eyes_rostral_caudal` or whose labels include `eyes_both`, `swim_bladder_rostral` or `swim_bladder_caudal`, before anything is written and in a dry run too. This is an enforcement correction; one assertion of PR #680's test, that the body alone of such a run is assembled, was changed to the refusal. Assembly of v1 runs is unchanged.

## Classification (AGENTS.md, "Preserve contracts before simplifying implementations")

- **Scientific/schema change:** a new seeding recipe with its own rules, writing a schema no seed wrote before. Added beside the existing recipe.
- **A refusal lifted, deliberately and only on request:** a store whose crops are not in the model's `trained_on_crops` is sealed when the override option is given, and the override is recorded.
- **Persisted-grammar changes:** three task keys (new definition digest; old tasks handled as above); reason codes 14 to 19; `seed_model_binding.seed_recipe_id`, `seed_rules` and `seed_rule_parameters`, `chamber_assignment`, six metrics and `seed_trained_on_override` (on the seed run and, copied, on its editable run), all only on runs that use the new recipe or the override. The seed method and the `seed_crop_source` schema are unchanged.
- **Enforcement correction:** assembly refuses a source run of the new schema by every route.
- **Identical, with one exception** (the exception: `seed_intermediate.producer.script_sha256` changes for every left/right run seeded after this deploys, because the infer script's recipe table gained an entry and that attribute is the script file's hash; the script's behaviour for a left/right task is unchanged. The fingerprint leaves `seed_intermediate` out for this reason, with the timestamps, `run_provenance` and `seed_crop_source`, which hold paths, times and code versions). Pinned by the existing tests, which pass unchanged except for the task key count, and by a fingerprint of a `sam3_text_prompts_v1` run captured on `7f5204052` before this change: payload digest, every array, every metric, the attribute set, the binding, the component provenance): everything a run of `sam3_text_prompts_v1` holds; `PromptRecipe.as_record()` for that recipe (what a model registration records); v3 validation and the v3 and v4 evidence digests; the trained-on refusal without the option; the crop-source reader and every refusal of PR #695; the infer step's command for a task; the intermediate format; the editable-run step; the registry, the registration manifest and the registered model; an editable run made from a seed without an override.
- **New reported fields:** `prompt_recipe_id`, `seed_recipe_id`, `seed_recipe` (the recipe record) in the sealing result; per store `prompt_recipe_id`, `seed_recipe_id`, `seed_label_schema_id`, `trained_on_override`, `trained_on_override_note`, `seed_rule_parameters`, `seed_rule_parameter_defaults`, `seed_rule_parameters_not_default`. A new read-only command, `fisheye.segmentation.measure_seed_rule_parameters`. For a run of the new recipe the seed command's summary adds `label_schema_id` and `seed_recipe_id`.

## What the validator checks on a run of this recipe, and what it cannot

Checked: the schema and labels; the binding's recipes, prompts, limits and rule record; shapes `(N, 4, ...)`; `seed_valid` against the reasons and against emptiness; the reasons each component may carry; containment in the body; a chamber valid only with a valid `eyes_both`; `eye_reference_unavailable` only without one; two chambers refused together with one reason, or one seeded with `chamber_not_detected` on the other; the stored eye reference and the two stored eye areas present exactly on rows with a valid `eyes_both`; the two areas adding up to the pixel count of the stored `eyes_both` mask within the allowed overlap; the eye plausibility rule on the stored areas, the stored separation and the area of the stored body mask; the two chambers not overlapping beyond the limit; and, with each seeded chamber's d recomputed from its mask and the stored reference: equal to the stored d, and such that the rule (`name_chambers`: windows and gap) names exactly the seeded chambers; the stored pair ratios equal to what the stored areas, separation and body give. Every one of these uses the run's own recorded `seed_rule_parameters`, which must be a complete and consistent set for the recipe and, given the task's values, the sealed set. A row marked `chamber_ambiguous` or `chambers_too_close` must store distances the rule refuses in that way.

Not checkable from the output: that `eyes_both` is the union of two instances, and that the stored eye midpoint, separation and areas are those of the two instances (the union does not determine them; the areas are held to the union's pixel count only). The metrics are not in the payload digest. For `eyes_both` the containment check allows the fraction times `1 + eyes_overlap_max_iou`, because the union of two instances that each passed can exceed the fraction by at most that factor.

## Known limits

- **A blob cut by the crop border is seeded from its clipped centroid.** Its d is then smaller or larger than the whole blob's, and nothing marks the row.
- **"Trained on" is still decided by crop size and pixel contract name only.** Nothing records which layout a model was trained to produce; the left/right model is used for this layout because its prompts are the same.
- **Relabelling a finished run's override record** (another reason, another trained-on list) is accepted by the seed validator when it is called without the task's values. The chain always passes them, and then the record must be the sealed one. The same holds for removing the record.
- One eye plus one stray piece of similar size and distance passes the eye plausibility rule; the rule catches unequal or misplaced pairs, not every false pair.
- The parameters are one set per sealed campaign, not per recording or per fish: stores that need different values are sealed in separate sealing runs.
- A run relabelled with other `seed_rule_parameters` under which its rows still fit is accepted by the validator when it is called without the task's values (the chain always passes them).

## Not done

- **Export and COCO conversion for the new schema** (step 3 of the schema design): `export_subject_mask_training_zarr` refuses the schema; `subject_mask_training_zarr_to_coco` and the U-Net config know only the v1 schemas.
- **The joint fine-tune** (a model trained for this layout), and with it registering a model for a recipe of this layout: the registration's `eye_assignment_method` check is left/right only.
- **Analysis consumers** that read left/right eyes and one swim bladder by name (listed in the schema design).
- **A Danionella store does not exist yet.** Nothing was sealed or seeded.
- **The crop run's pixel format name is undecided.** A crop run must declare a contract (or be named by the reader) to be sealed; the override covers a name the model was not trained on, not a missing one. The Danionella crop recorder's compression will most likely be `not_recorded`, which the crop-source reader accepts only beside a declared contract.
- **The default parameters are not validated** beyond the one trial; measure on the first real store of each camera, species and age (`measure_seed_rule_parameters`) and seal the values chosen.
- **The merged mask export does not record the override.** The editable run carries it; recording it in the export is a later change by the export owner, and the export was not edited.
- **Labeling app** display, contours and tail refresh for the new components (labeling owner; listed in the schema design).
- The intermediate's memory use at 896 px (above).

## Where the brief and the code disagreed

- "Body: as today (highest score ...)": the code takes the body only when there is **exactly one** fish instance and refuses two (`too_many_detections`); it never picks the highest-scoring one. This recipe does what the code does.
- The existing tests could not all pass unchanged: six assertions pin the number of task keys (23) or pass a hand-built task to the seed validator. They were changed for the key count only; no assertion about a `sam3_text_prompts_v1` run changed.

- "The minimum gap is implied by the windows": in floating point 4.1 - 3.1 is just under 1.0, so the gap rule is not quite redundant: it refuses the pair exactly at the two facing ends. Kept as asked (recorded and checked, applied first).
- "Existing assembly tests pass unchanged" holds for the two assembly test files. PR #680's own test in `test_subject_mask_schema_eyes_rostral_caudal.py` asserted that the body alone of a run of this schema is still assembled, which is the route now refused; that one assertion became the refusal.
- "The validator must re-check both from the stored masks and metrics": the area ratio cannot be re-derived from the stored `eyes_both` mask (the union does not give two areas), so the two areas are stored as a metric and held to the union's pixel count.

## Decision log

- 2026-12-25: the owner decided one "swim bladder" prompt with rostral/caudal by position, and that crops outside the model's `trained_on_crops` may be seeded when the override is explicit and recorded.
- 2026-12-25: built. Seed recipe sealed as `seed_recipe_id` beside `prompt_recipe_id`; infer keeps the model's recipe; seed method stays v4 with the recipe in the binding; override as its own sealed key and run attribute; reason codes 14 to 17; registry untouched.
- 2026-12-25, after the independent review of PR #704 (no must-fix; the owner agreed with the recommendation on all three points): the single split 3.7 is replaced by two distance windows with a "don't know" zone, `chamber_ambiguous` (18); two eye instances must be plausible before `eyes_both` is seeded, `eyes_implausible` (19); the trained-on override is copied onto the editable run and the chain's editable-run check requires it; assembly refuses a source run of this schema by every route. The recipe id stays `..._v1`: nothing was sealed or seeded with the earlier rules.
- 2026-12-25: the owner: "this can't be hardcoded, we have different cameras and videos that we will be training on/seeding from." The windows, the gap and the eye limits became seeding parameters with recipe defaults: `--seed-rule-parameter NAME=VALUE`, one sealed key `seed_rule_parameters` (26 keys), recorded on the run beside the defaults, validated against the recorded and sealed values; the eye pair ratios are stored for refused pairs too; `measure_seed_rule_parameters` prints the distributions of a seed run.
