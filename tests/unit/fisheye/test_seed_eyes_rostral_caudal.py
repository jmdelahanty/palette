"""The seeding recipe ``sam3_text_prompts_eyes_rostral_caudal_v1``: rules, run and validator.

Design: docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md.

The model is the fake predictor of the seed fixtures: the tests give it
synthetic detections, one case per crop row, run the infer script's writer
and the real seed writer, and read what the run holds. The same three prompts
as ``sam3_text_prompts_v1``; the output is ``subject_v1_eyes_rostral_caudal``.
A last section pins that the left/right recipe writes what it wrote before
this recipe existed.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import zarr

from fisheye.segmentation import seed_eyes_rostral_caudal as erc
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.segmentation import measure_seed_rule_parameters as measure
from fisheye.segmentation.promptable_mask_prompt_recipes import (
    LAYOUT_EYES_ROSTRAL_CAUDAL,
    PROMPT_RECIPE_DEFINITIONS,
    SeedRuleParameterError,
    effective_seed_rule_parameters,
    parse_seed_rule_parameters_json,
    prompt_recipe,
    same_model_inputs,
    seed_rule_parameters_json,
)
from fisheye.segmentation.subject_mask_seed_validation import (
    LEFT_RIGHT_REASON_CODES,
    SEED_REASON_CODES,
    SEED_REASON_LABELS,
    SubjectMaskSeedValidationError,
    seed_payload_sha256,
    validate_subject_mask_seed_run,
)
from tests.unit.fisheye import _promptable_seed_fixtures as fx

NEW_RECIPE = "sam3_text_prompts_eyes_rostral_caudal_v1"
SCHEMA_ID = "subject_v1_eyes_rostral_caudal"
LABELS = ("subject_body", "eyes_both", "swim_bladder_rostral", "swim_bladder_caudal")
BODY, EYES, ROSTRAL, CAUDAL = range(4)
CODE = SEED_REASON_CODES
DEFAULT_PARAMETERS = {
    "rostral_distance_min": 2.0, "rostral_distance_max": 3.1, "caudal_distance_min": 4.1,
    "caudal_distance_max": 5.7, "chamber_min_distance_gap": 1.0, "eyes_area_ratio_max": 1.5,
    "eye_separation_over_sqrt_body_area_min": 0.18, "eye_separation_over_sqrt_body_area_max": 0.34,
}

# The fish of every row: heading +x, eye centroids 10 px apart at x = 52, so
# the eye midpoint is (52, 32) and d = (52 - x) / 10 for a bladder at (x, 32).
EYE_A, EYE_B = (52, 27), (52, 37)
NEAR_XY, FAR_XY = (26, 32), (4, 32)  # d = 2.6 and 4.8: the two measured places
D_NEAR, D_FAR = 2.6, 4.8


def _body() -> np.ndarray:
    body = np.zeros((fx.SIZE, fx.SIZE), dtype=bool)
    body[20:45, 0:60] = True
    return body


BODY_MASK = _body()
EYE_1, EYE_2 = fx.disk(EYE_A, 3), fx.disk(EYE_B, 3)
NEAR, FAR = fx.disk(NEAR_XY, 2), fx.disk(FAR_XY, 3)
FISH = [(BODY_MASK, 0.9)]
TWO_EYES = [(EYE_1, 0.8), (EYE_2, 0.7)]

# One case per row: (name, plan, expected reasons for eyes, rostral, caudal).
CASES = [
    ("two_eyes_two_bladders_far_first",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(FAR, 0.9), (NEAR, 0.8)]},
     ("seeded", "seeded", "seeded")),
    ("two_eyes_two_bladders_near_first",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(NEAR, 0.9), (FAR, 0.8)]},
     ("seeded", "seeded", "seeded")),
    ("one_eye",
     {"fish": FISH, "eye": [(EYE_1, 0.8)], "swim bladder": [(NEAR, 0.9), (FAR, 0.8)]},
     ("one_eye_only", "eye_reference_unavailable", "eye_reference_unavailable")),
    ("three_eyes",
     {"fish": FISH, "eye": [*TWO_EYES, (fx.disk((40, 32), 2), 0.6)], "swim bladder": [(NEAR, 0.9)]},
     ("too_many_detections", "eye_reference_unavailable", "eye_reference_unavailable")),
    ("overlapping_eyes",
     {"fish": FISH, "eye": [(fx.disk((52, 30), 3), 0.8), (fx.disk((52, 33), 3), 0.7)],
      "swim bladder": [(NEAR, 0.9), (FAR, 0.8)]},
     ("eyes_overlap", "eye_reference_unavailable", "eye_reference_unavailable")),
    ("two_bladders_too_close_in_d",  # d = 2.6 and 3.2: under the gap of 1.0
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(NEAR, 0.9), (fx.disk((20, 32), 2), 0.8)]},
     ("seeded", "chambers_too_close", "chambers_too_close")),
    ("overlapping_bladders",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(fx.disk((26, 32), 3), 0.9), (fx.disk((28, 32), 3), 0.8)]},
     ("seeded", "swim_bladders_overlap", "swim_bladders_overlap")),
    ("one_bladder_near",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(NEAR, 0.9)]},
     ("seeded", "seeded", "chamber_not_detected")),
    ("one_bladder_far",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(FAR, 0.9)]},
     ("seeded", "chamber_not_detected", "seeded")),
    ("three_bladders",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(NEAR, 0.9), (FAR, 0.8), (fx.disk((14, 32), 2), 0.7)]},
     ("seeded", "too_many_detections", "too_many_detections")),
    ("a_bladder_outside_the_body",  # dropped before counting: one instance is left
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(fx.disk((30, 54), 3), 0.95), (NEAR, 0.8)]},
     ("seeded", "seeded", "chamber_not_detected")),
    ("no_bladder",
     {"fish": FISH, "eye": TWO_EYES},
     ("seeded", "no_detection", "no_detection")),
    ("two_fish",
     {"fish": [(BODY_MASK, 0.9), (BODY_MASK, 0.8)], "eye": TWO_EYES},
     ("body_unavailable", "no_detection", "no_detection")),
    ("an_eye_outside_the_body",  # dropped before counting: one eye is left
     {"fish": FISH, "eye": [(EYE_1, 0.8), (fx.disk((52, 54), 3), 0.7)], "swim bladder": [(FAR, 0.9)]},
     ("one_eye_only", "eye_reference_unavailable", "eye_reference_unavailable")),
    ("no_eye_no_bladder",
     {"fish": FISH},
     ("no_detection", "no_detection", "no_detection")),
    # Both real eyes fused into one instance plus a small false "eye" elsewhere, and one
    # bladder truly at the caudal place: no eyes, so nothing may be named rostral or caudal.
    ("fused_eyes_and_a_small_false_eye",
     {"fish": FISH, "eye": [(EYE_1 | EYE_2 | fx.disk((52, 32), 3), 0.9), (fx.disk((40, 32), 1), 0.6)],
      "swim bladder": [(FAR, 0.9)]},
     ("eyes_implausible", "eye_reference_unavailable", "eye_reference_unavailable")),
    ("eyes_too_far_apart_for_the_body",  # 18 px apart: 0.46 of sqrt(body area), over 0.34
     {"fish": FISH, "eye": [(fx.disk((52, 23), 2), 0.8), (fx.disk((52, 41), 2), 0.7)],
      "swim bladder": [(NEAR, 0.9), (FAR, 0.8)]},
     ("eyes_implausible", "eye_reference_unavailable", "eye_reference_unavailable")),
    ("eyes_too_close_for_the_body",  # 4 px apart: 0.10 of sqrt(body area), under 0.18
     {"fish": FISH, "eye": [(fx.disk((52, 30), 1), 0.8), (fx.disk((52, 34), 1), 0.7)]},
     ("eyes_implausible", "no_detection", "no_detection")),
    # A curled fish whose only blob sits between the two places (d = 3.5).
    ("one_bladder_between_the_windows",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(fx.disk((17, 32), 2), 0.9)]},
     ("seeded", "chamber_ambiguous", "chamber_ambiguous")),
    # The nearer in the rostral window, the farther short of the caudal one (d = 2.6, 3.9).
    ("two_bladders_the_farther_outside_its_window",
     {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(NEAR, 0.9), (fx.disk((13, 32), 2), 0.8)]},
     ("seeded", "chamber_ambiguous", "chamber_ambiguous")),
]
ROW = {name: index for index, (name, _plan, _expected) in enumerate(CASES)}
ROWS = len(CASES)
PLAN = {index: plan for index, (_name, plan, _expected) in enumerate(CASES)}


def _seed(store, tmp_path, *, plan=PLAN, name="seed.npz", **overrides):
    intermediate = tmp_path / name
    if not intermediate.exists():
        fx.write_intermediate(store, intermediate, plan=plan)
    kwargs = fx.seed_kwargs(store, intermediate, seed_recipe_id=NEW_RECIPE)
    kwargs.update(overrides)
    return seed_mod.seed_subject_masks_promptable(store, **kwargs)


def _run(store, mode="r", name="seed_001"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)["subject_mask_runs"][name]


def _validate(store, **overrides):
    kwargs = dict(run="seed_001", crop_run=fx.CROP_RUN, model_run_id=fx.MODEL_RUN_ID,
                  weights_sha256=fx.WEIGHTS_SHA, model_status_at_seal="awaiting_promotion",
                  score_threshold=fx.THRESHOLD, part_outside_body_max_fraction=fx.OUTSIDE_MAX)
    kwargs.update(overrides)
    return validate_subject_mask_seed_run(store, **kwargs)


@pytest.fixture()
def seeded(tmp_path):
    store = fx.make_store(tmp_path / "rec_training.zarr", rows=ROWS)
    summary = _seed(store, tmp_path)
    return store, summary


def _reasons(run, row) -> tuple[str, ...]:
    return tuple(SEED_REASON_LABELS[int(code)] for code in run["seed_reason_code"][row])


# --- the recipe -----------------------------------------------------------------


def test_the_recipe_has_the_v1_prompts_and_states_its_rules() -> None:
    recipe, v1 = prompt_recipe(NEW_RECIPE), prompt_recipe(fx.RECIPE)
    assert recipe.prompts == v1.prompts and same_model_inputs(NEW_RECIPE, fx.RECIPE)
    assert recipe.layout == LAYOUT_EYES_ROSTRAL_CAUDAL
    assert (recipe.label_schema_id, recipe.mask_labels) == (SCHEMA_ID, LABELS)
    assert (v1.label_schema_id, v1.mask_labels) == (
        "subject_v1_lr", ("subject_body", "eye_left", "eye_right", "swim_bladder"))
    assert (recipe.default_score_threshold, recipe.default_part_outside_body_max_fraction) == (0.5, 0.2)
    assert recipe.eye_rule_limits() == {"eyes_overlap_max_iou": 0.05}
    rules = recipe.seed_rules()
    assert rules == recipe.as_record()["seed_rules"]
    assert {key: rules[key] for key in (
        "layout", "label_schema_id", "mask_labels", "eyes_overlap_max_iou", "swim_bladders_overlap_max_iou",
        "distance_windows", "without_valid_eyes_both", "contours", "eye_geometry", "eye_sides")} == {
        "layout": "eyes_both_swim_bladder_rostral_caudal", "label_schema_id": SCHEMA_ID,
        "mask_labels": list(LABELS), "eyes_overlap_max_iou": 0.05, "swim_bladders_overlap_max_iou": 0.05,
        "distance_windows": "inclusive_at_both_ends",
        "without_valid_eyes_both": "no_chamber_seeded_no_body_centroid_fallback",
        "contours": "none", "eye_geometry": "none", "eye_sides": "not_assigned"}
    # The rule numbers are seeding parameters: the recipe holds their defaults.
    assert rules["default_parameters"] == recipe.seed_rule_parameters() == DEFAULT_PARAMETERS
    assert effective_seed_rule_parameters(NEW_RECIPE) == DEFAULT_PARAMETERS
    for fixed in ("rostral_distance_window", "caudal_distance_window", "chamber_min_distance_gap",
                  "eyes_area_ratio_max", "eye_separation_over_sqrt_body_area_range",
                  "single_chamber_split_distance"):
        assert fixed not in rules
    # The left/right recipe has none, and its limits stay recipe constants.
    assert v1.seed_rule_parameters() == {} == effective_seed_rule_parameters(fx.RECIPE)
    # The left/right recipe's record is what the registry recorded for it.
    assert v1.seed_rules() is None
    assert v1.as_record() == {
        "recipe_id": "sam3_text_prompts_v1", "version": 1,
        "prompts": [["fish", "fish"], ["eye", "eye"], ["swim_bladder", "swim bladder"]],
        "default_score_threshold": 0.5, "default_part_outside_body_max_fraction": 0.2,
        "eye_rule_limits": {"eyes_overlap_max_iou": 0.05, "heading_min_separation_ratio": 1.4,
                            "eye_axis_max_deviation_deg": 20.0, "heading_min_body_lead": 0.3}}
    assert sorted(PROMPT_RECIPE_DEFINITIONS) == [NEW_RECIPE, fx.RECIPE]


def test_the_new_reason_codes_follow_the_existing_ones() -> None:
    assert {code: SEED_REASON_LABELS[code] for code in range(14, 20)} == {
        14: "swim_bladders_overlap", 15: "chambers_too_close", 16: "chamber_not_detected",
        17: "eye_reference_unavailable", 18: "chamber_ambiguous", 19: "eyes_implausible"}
    assert SEED_REASON_LABELS[13] == "crop_pixels_not_named" and LEFT_RIGHT_REASON_CODES == tuple(range(14))
    assert sorted(SEED_REASON_LABELS) == list(range(20))


# --- the rules, one case per row ---------------------------------------------------


@pytest.mark.parametrize("name, expected", [(name, expected) for name, _plan, expected in CASES])
def test_each_row_gets_the_reasons_of_its_rule(seeded, name, expected) -> None:
    run = _run(seeded[0])
    row = ROW[name]
    body = "too_many_detections" if name == "two_fish" else "seeded"
    assert _reasons(run, row) == (body, *expected)
    valid = np.asarray(run["seed_valid"][row])
    np.testing.assert_array_equal(valid, np.asarray(run["seed_reason_code"][row]) == 0)
    masks = np.asarray(run["masks_roi"][row]).astype(bool)
    np.testing.assert_array_equal(masks.any(axis=(1, 2)), valid)
    np.testing.assert_array_equal(np.asarray(run["mask_probs_roi"][row]).any(axis=(1, 2)), valid)


def test_two_eyes_are_written_as_their_union_with_no_side(seeded) -> None:
    run = _run(seeded[0])
    row = ROW["two_eyes_two_bladders_far_first"]
    np.testing.assert_array_equal(run["masks_roi"][row, EYES].astype(bool), EYE_1 | EYE_2)
    np.testing.assert_array_equal(run["masks_roi"][row, BODY].astype(bool), BODY_MASK)
    probs = np.asarray(run["mask_probs_roi"][row, EYES], dtype=np.float32)
    assert np.allclose(probs[EYE_1 | EYE_2], 0.95, atol=1e-3) and np.allclose(probs[~(EYE_1 | EYE_2)], 0.05, atol=1e-3)
    metrics = run["metrics"]
    # The score of the union is the lower of the two instances'.
    assert np.asarray(metrics["model_score"][row]).tolist() == pytest.approx([0.9, 0.7, 0.8, 0.9])
    np.testing.assert_array_equal(metrics[erc.EYE_MIDPOINT_METRIC][row], [52.0, 32.0])
    assert float(metrics[erc.EYE_SEPARATION_METRIC][row]) == 10.0
    for absent in ("eye_assignment_reference", "eye_assignment_body_fallback", "eye_keypoint_check"):
        assert absent not in metrics
    attrs = dict(run.attrs)
    assert "eye_assignment" not in attrs
    assert "component_contours_components" not in attrs and "eye_geometry" not in run
    assert "contours" not in run and not any("contour" in key for key in attrs)


def test_two_bladders_are_named_by_distance_whatever_order_the_model_gave(seeded) -> None:
    run = _run(seeded[0])
    for name in ("two_eyes_two_bladders_far_first", "two_eyes_two_bladders_near_first"):
        row = ROW[name]
        np.testing.assert_array_equal(run["masks_roi"][row, ROSTRAL].astype(bool), NEAR, err_msg=name)
        np.testing.assert_array_equal(run["masks_roi"][row, CAUDAL].astype(bool), FAR, err_msg=name)
        assert np.asarray(run["metrics"][erc.INSTANCE_DISTANCE_METRIC][row]).tolist() == pytest.approx(
            [D_NEAR, D_FAR]), name
    scores = np.asarray(run["metrics"]["model_score"][:])
    assert scores[ROW["two_eyes_two_bladders_far_first"], ROSTRAL:].tolist() == pytest.approx([0.8, 0.9])
    assert scores[ROW["two_eyes_two_bladders_near_first"], ROSTRAL:].tolist() == pytest.approx([0.9, 0.8])


def test_a_single_bladder_goes_to_its_side_of_the_split(seeded) -> None:
    run = _run(seeded[0])
    distance = np.asarray(run["metrics"][erc.INSTANCE_DISTANCE_METRIC][:])
    near, far = ROW["one_bladder_near"], ROW["one_bladder_far"]
    np.testing.assert_array_equal(run["masks_roi"][near, ROSTRAL].astype(bool), NEAR)
    np.testing.assert_array_equal(run["masks_roi"][far, CAUDAL].astype(bool), FAR)
    assert distance[near, 0] == pytest.approx(D_NEAR) and np.isnan(distance[near, 1])
    assert distance[far, 0] == pytest.approx(D_FAR) and np.isnan(distance[far, 1])
    recipe = prompt_recipe(NEW_RECIPE)
    assert erc.in_window(D_NEAR, recipe.rostral_distance_window)
    assert erc.in_window(D_FAR, recipe.caudal_distance_window)


def test_the_windows_are_inclusive_at_both_ends_and_nothing_is_named_outside_them() -> None:
    recipe = prompt_recipe(NEW_RECIPE)
    assert (recipe.rostral_distance_window, recipe.caudal_distance_window) == ((2.0, 3.1), (4.1, 5.7))
    assert recipe.chamber_min_distance_gap == 1.0
    below, above = (lambda v: float(np.nextafter(v, -np.inf))), (lambda v: float(np.nextafter(v, np.inf)))
    rostral, caudal, neither = ({erc.ROSTRAL: 0}, None), ({erc.CAUDAL: 0}, None), ({}, "chamber_ambiguous")
    # One instance: each end of each window is inside; the next float outside is not.
    for d, expected in ((2.0, rostral), (3.1, rostral), (4.1, caudal), (5.7, caudal), (2.6, rostral),
                        (4.8, caudal), (below(2.0), neither), (above(3.1), neither), (below(4.1), neither),
                        (above(5.7), neither), (3.5, neither), (3.65, neither), (3.7, neither), (0.5, neither),
                        (6.0, neither)):
        assert erc.name_chambers([d], recipe) == expected, d
    # Two instances: the nearer in the rostral window and the farther in the caudal one.
    both = ({erc.ROSTRAL: 0, erc.CAUDAL: 1}, None)
    for pair, expected in (((2.0, 4.1), both), ((3.1, 5.7), both), ((3.0, 4.1), both), ((2.6, 4.8), both),
                           ((below(2.0), 4.8), neither), ((2.6, above(5.7)), neither),
                           ((above(3.1), 4.8), neither), ((2.6, below(4.1)), neither),
                           ((4.2, 5.6), neither), ((2.2, 3.1), ({}, "chambers_too_close")),
                           # One blob read as two pieces across both chambers.
                           ((3.65, 3.7), ({}, "chambers_too_close")), ((2.6, 3.2), ({}, "chambers_too_close"))):
        assert erc.name_chambers(list(pair), recipe) == expected, pair
    # The gap is applied first. The windows are 1.0 apart, so it adds nothing except at
    # the two facing ends, where 4.1 - 3.1 is 0.9999999999999996 in floating point: that
    # one pair is refused as too close, not named.
    assert recipe.caudal_distance_window[0] - recipe.rostral_distance_window[1] == pytest.approx(1.0)
    assert erc.name_chambers([3.1, 4.1], recipe) == ({}, "chambers_too_close")


def test_an_instance_outside_the_windows_seeds_neither_chamber_and_keeps_its_distance(seeded) -> None:
    run = _run(seeded[0])
    distance = np.asarray(run["metrics"][erc.INSTANCE_DISTANCE_METRIC][:])
    single, pair = ROW["one_bladder_between_the_windows"], ROW["two_bladders_the_farther_outside_its_window"]
    for row in (single, pair, ROW["two_bladders_too_close_in_d"]):
        assert not np.asarray(run["seed_valid"][row, ROSTRAL:]).any()
        assert not np.asarray(run["masks_roi"][row, ROSTRAL:]).any()
        assert bool(run["seed_valid"][row, EYES])
    # The distances stay, so the windows can be re-measured on a real store.
    assert distance[single, 0] == pytest.approx(3.5) and np.isnan(distance[single, 1])
    assert distance[pair].tolist() == pytest.approx([2.6, 3.9])
    assert distance[ROW["two_bladders_too_close_in_d"]].tolist() == pytest.approx([2.6, 3.2])


def test_implausible_eyes_are_not_seeded_and_name_no_chamber(seeded) -> None:
    run = _run(seeded[0])
    row = ROW["fused_eyes_and_a_small_false_eye"]
    # The one bladder is truly at the caudal place; measured from the false eye
    # pair it would be anywhere. Nothing is named.
    assert _reasons(run, row) == ("seeded", "eyes_implausible", "eye_reference_unavailable",
                                  "eye_reference_unavailable")
    assert not np.asarray(run["masks_roi"][row, EYES:]).any()
    recipe = prompt_recipe(NEW_RECIPE)
    body = float(BODY_MASK.sum())
    assert (recipe.eyes_area_ratio_max, recipe.eye_separation_over_sqrt_body_area_range) == (1.5, (0.18, 0.34))
    # Both limits, each end inclusive (areas in pixels, separation in pixels).
    low, high = 0.18 * np.sqrt(body), 0.34 * np.sqrt(body)
    for areas, separation, expected in (
        ((20, 30), 10.0, True), ((30, 20), 10.0, True), ((20, 31), 10.0, False), ((0, 30), 10.0, False),
        ((29, 29), float(np.nextafter(low, np.inf)), True), ((29, 29), float(np.nextafter(low, -np.inf)), False),
        ((29, 29), float(np.nextafter(high, -np.inf)), True), ((29, 29), float(np.nextafter(high, np.inf)), False),
    ):
        assert erc.eyes_plausible(*areas, separation, body, recipe) is expected, (areas, separation)
    assert erc.eyes_plausible(29, 29, 0.18 * 10.0, 100.0, recipe) and erc.eyes_plausible(29, 29, 3.4, 100.0, recipe)
    # A seeded pair stores its two areas.
    assert np.asarray(run["metrics"][erc.EYE_AREA_METRIC][ROW["no_bladder"]]).tolist() == [
        float(EYE_1.sum()), float(EYE_2.sum())]


def test_no_chamber_is_seeded_without_valid_eyes_and_the_body_is_never_the_reference(seeded) -> None:
    run = _run(seeded[0])
    valid = np.asarray(run["seed_valid"][:])
    assert not (valid[:, ROSTRAL:].any(axis=1) & ~valid[:, EYES]).any()
    for name in ("one_eye", "three_eyes", "overlapping_eyes", "an_eye_outside_the_body",
                 "fused_eyes_and_a_small_false_eye", "eyes_too_far_apart_for_the_body",
                 "eyes_too_close_for_the_body"):
        row = ROW[name]
        assert valid[row, BODY] and not valid[row, EYES:].any(), name
        assert not np.asarray(run["masks_roi"][row, EYES:]).any(), name
        assert np.isnan(np.asarray(run["metrics"][erc.EYE_MIDPOINT_METRIC][row])).all(), name
        assert np.isnan(np.asarray(run["metrics"][erc.EYE_AREA_METRIC][row])).all(), name
        assert np.isnan(np.asarray(run["metrics"][erc.INSTANCE_DISTANCE_METRIC][row])).all(), name


def test_instances_outside_the_body_are_dropped_before_counting(seeded) -> None:
    run = _run(seeded[0])
    dropped = np.asarray(run["metrics"]["part_outside_body_dropped"][:])
    bladder_row, eye_row = ROW["a_bladder_outside_the_body"], ROW["an_eye_outside_the_body"]
    assert dropped[bladder_row].tolist() == [0, 1] and dropped[eye_row].tolist() == [1, 0]
    assert dropped.sum() == 2
    # The raw counts stay what the model returned.
    assert np.asarray(run["metrics"]["detection_count"][bladder_row]).tolist() == [1, 2, 2]
    np.testing.assert_array_equal(run["masks_roi"][bladder_row, ROSTRAL].astype(bool), NEAR)


def test_the_run_declares_the_schema_its_rules_and_both_recipes(seeded) -> None:
    store, summary = seeded
    run = _run(store)
    attrs = dict(run.attrs)
    assert attrs["method"] == "promptable_subject_mask_seed_v4"
    assert attrs["label_schema_id"] == SCHEMA_ID and attrs["mask_labels"] == list(LABELS)
    assert np.asarray(run["available_channels"][:]).tolist() == [True] * 4
    assert tuple(run["masks_roi"].shape) == (ROWS, 4, fx.SIZE, fx.SIZE)
    assert tuple(run["seed_valid"].shape) == (ROWS, 4)
    binding = attrs["seed_model_binding"]
    assert binding["prompt_recipe_id"] == fx.RECIPE and binding["seed_recipe_id"] == NEW_RECIPE
    assert binding["seed_rules"] == prompt_recipe(NEW_RECIPE).seed_rules()
    # Seeded with the defaults: the effective parameters are recorded beside them.
    assert binding["seed_rule_parameters"] == DEFAULT_PARAMETERS == binding["seed_rules"]["default_parameters"]
    assert summary["seed_rule_parameters"] == DEFAULT_PARAMETERS
    assert binding["eye_rule_limits"] == {"eyes_overlap_max_iou": 0.05}
    assert binding["seed_method"] == attrs["method"]
    contract = attrs["seed_validity_contract"]
    assert contract["count_rules"] == erc.COUNT_RULES and set(contract["count_rules"]) == set(LABELS)
    assert {contract["reason_labels"][str(code)] for code in range(14, 20)} == {
        "swim_bladders_overlap", "chambers_too_close", "chamber_not_detected", "eye_reference_unavailable",
        "chamber_ambiguous", "eyes_implausible"}
    chambers = attrs["chamber_assignment"]
    assert chambers["seed_recipe_id"] == NEW_RECIPE and chambers["rules"] == binding["seed_rules"]
    assert chambers["parameters"] == chambers["parameter_defaults"] == DEFAULT_PARAMETERS
    assert chambers["parameters_overridden"] == {}
    assert (chambers["both_chambers_rows"], chambers["rostral_only_rows"], chambers["caudal_only_rows"]) == (2, 2, 1)
    assert (chambers["chambers_too_close_rows"], chambers["swim_bladders_overlap_rows"],
            chambers["eye_reference_unavailable_rows"]) == (1, 1, 6)
    assert (chambers["chamber_ambiguous_rows"], chambers["eyes_implausible_rows"]) == (2, 3)
    assert summary["label_schema_id"] == SCHEMA_ID and summary["seed_recipe_id"] == NEW_RECIPE
    assert set(summary["seed_valid_counts"]) == set(LABELS)
    assert "trained_on_override" not in summary and "seed_trained_on_override" not in attrs
    for index, component in enumerate(LABELS):
        node = run["components"][component]["provenance"].attrs
        assert node["source_label_schema_id"] == SCHEMA_ID
        assert node["source_method"] == attrs["method"]
        assert node["prompt_key"] == ("fish", "eye", "swim_bladder", "swim_bladder")[index]
        assert ("assignment_method" in node) == (index >= ROSTRAL)


def test_a_seed_recipe_with_other_rules_takes_no_keypoint_run_and_must_share_the_prompts(
    tmp_path, monkeypatch
) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr", rows=ROWS)
    with pytest.raises(seed_mod.SeedRefused, match="takes no keypoint run"):
        _seed(store, tmp_path, keypoint_group="refined_keypoints_runs", keypoint_run="kp_001")
    with pytest.raises(seed_mod.SeedRefused, match="unknown seed recipe"):
        _seed(store, tmp_path, seed_recipe_id="sam3_text_prompts_v9")
    # A recipe with other prompts cannot be applied to this model's detections.
    monkeypatch.setitem(seed_mod.PROMPT_RECIPES, "other_prompts_v1", (("fish", "danionella"),))
    with pytest.raises(seed_mod.SeedRefused, match="other prompts than the model's recipe"):
        _seed(store, tmp_path, seed_recipe_id="other_prompts_v1")
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)
    # Naming the model's own recipe as the seed recipe is the default run.
    fx.write_intermediate(store, tmp_path / "v1.npz")
    seed_mod.seed_subject_masks_promptable(
        store, **fx.seed_kwargs(store, tmp_path / "v1.npz", seed_recipe_id=fx.RECIPE))
    assert "seed_recipe_id" not in _run(store).attrs["seed_model_binding"]
    assert _run(store).attrs["label_schema_id"] == "subject_v1_lr"


# --- the rule numbers are seeding parameters -----------------------------------------


def _json(parameters: dict) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"))


def test_the_sealed_value_is_canonical_json_of_exactly_the_recipes_parameters() -> None:
    text = seed_rule_parameters_json(DEFAULT_PARAMETERS)
    assert text == _json(DEFAULT_PARAMETERS) and parse_seed_rule_parameters_json(NEW_RECIPE, text) == DEFAULT_PARAMETERS
    assert parse_seed_rule_parameters_json(fx.RECIPE, "{}") == {} == json.loads(seed_rule_parameters_json({}))
    for recipe_id, bad in (
        (NEW_RECIPE, "{}"), (NEW_RECIPE, "windows"), (NEW_RECIPE, json.dumps(DEFAULT_PARAMETERS)),
        (NEW_RECIPE, _json({**DEFAULT_PARAMETERS, "split": 3.7})),
        (NEW_RECIPE, _json({key: value for key, value in DEFAULT_PARAMETERS.items() if key != "eyes_area_ratio_max"})),
        (NEW_RECIPE, _json({**DEFAULT_PARAMETERS, "rostral_distance_max": 4.2})),
        (NEW_RECIPE, _json([1, 2])),
        (fx.RECIPE, _json(DEFAULT_PARAMETERS)), (fx.RECIPE, _json({"rostral_distance_max": 3.0})),
    ):
        with pytest.raises(SeedRuleParameterError):
            parse_seed_rule_parameters_json(recipe_id, bad)
    assert effective_seed_rule_parameters(NEW_RECIPE, {"caudal_distance_max": 6}) == {
        **DEFAULT_PARAMETERS, "caudal_distance_max": 6.0}


def test_other_parameters_change_which_rows_are_seeded_and_the_run_is_held_to_them(tmp_path) -> None:
    # Wider windows and looser eye limits than the defaults.
    given = {**DEFAULT_PARAMETERS, "rostral_distance_max": 3.6, "caudal_distance_min": 3.8,
             "eyes_area_ratio_max": 20.0, "eye_separation_over_sqrt_body_area_min": 0.05,
             "eye_separation_over_sqrt_body_area_max": 0.5}
    store = fx.make_store(tmp_path / "rec_training.zarr", rows=ROWS)
    summary = _seed(store, tmp_path, seed_rule_parameters=_json(given))
    run = _run(store)
    assert summary["seed_rule_parameters"] == given
    # Refused under the defaults, seeded under these.
    assert _reasons(run, ROW["one_bladder_between_the_windows"])[ROSTRAL:] == ("seeded", "chamber_not_detected")
    assert _reasons(run, ROW["two_bladders_the_farther_outside_its_window"])[ROSTRAL:] == ("seeded", "seeded")
    # Eyes 18 px apart are now accepted; measured from them the two bladders sit at
    # d = 1.4 and 2.7, which no window names.
    assert _reasons(run, ROW["eyes_too_far_apart_for_the_body"]) == (
        "seeded", "seeded", "chamber_ambiguous", "chamber_ambiguous")
    assert _reasons(run, ROW["eyes_too_close_for_the_body"])[EYES] == "seeded"
    assert _reasons(run, ROW["fused_eyes_and_a_small_false_eye"])[EYES] == "seeded"
    # What the parameters do not touch stays as it was.
    assert _reasons(run, ROW["two_bladders_too_close_in_d"])[ROSTRAL:] == ("chambers_too_close",) * 2
    assert _reasons(run, ROW["overlapping_eyes"])[EYES] == "eyes_overlap"
    binding = run.attrs["seed_model_binding"]
    assert binding["seed_rule_parameters"] == given
    assert binding["seed_rules"] == prompt_recipe(NEW_RECIPE).seed_rules()  # the recipe, with its defaults
    assert binding["seed_rules"]["default_parameters"] == DEFAULT_PARAMETERS
    chambers = run.attrs["chamber_assignment"]
    assert chambers["parameters"] == given and chambers["parameter_defaults"] == DEFAULT_PARAMETERS
    assert chambers["parameters_overridden"] == {
        name: {"default": DEFAULT_PARAMETERS[name], "effective": value}
        for name, value in given.items() if value != DEFAULT_PARAMETERS[name]}
    assert len(chambers["parameters_overridden"]) == 5

    # Valid by its own parameters; held to the sealed ones when they are given.
    digest = _validate(store)
    assert _validate(store, seed_rule_parameters=_json(given)) == digest
    with pytest.raises(SubjectMaskSeedValidationError, match="seed rule parameters .* the task sealed"):
        _validate(store, seed_rule_parameters=_json(DEFAULT_PARAMETERS))
    # Relabelled as seeded with the defaults, its rows no longer fit.
    _tamper(store, attrs=_binding(seed_rule_parameters=DEFAULT_PARAMETERS))
    with pytest.raises(SubjectMaskSeedValidationError, match="not plausible|do not name that way"):
        _validate(store)


def test_the_seed_command_refuses_parameters_that_are_not_the_recipes(tmp_path) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr", rows=ROWS)
    for bad in ("{}", json.dumps(DEFAULT_PARAMETERS), _json({"rostral_distance_max": 3.0}),
                _json({**DEFAULT_PARAMETERS, "rostral_distance_min": 3.2})):
        with pytest.raises(seed_mod.SeedRefused, match="the sealed seed rule parameters"):
            _seed(store, tmp_path, seed_rule_parameters=bad)
    # The left/right recipe takes "{}" and nothing else.
    fx.write_intermediate(store, tmp_path / "v1.npz")
    kwargs = fx.seed_kwargs(store, tmp_path / "v1.npz")
    with pytest.raises(seed_mod.SeedRefused, match="has no seed rule parameters"):
        seed_mod.seed_subject_masks_promptable(store, **kwargs, seed_rule_parameters=_json(DEFAULT_PARAMETERS))
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)
    seed_mod.seed_subject_masks_promptable(store, **kwargs, seed_rule_parameters="{}")
    assert "seed_rule_parameters" not in _run(store).attrs["seed_model_binding"]
    assert len(_validate(store, seed_rule_parameters="{}")) == 64
    with pytest.raises(SubjectMaskSeedValidationError, match="the task sealed"):
        _validate(store, seed_rule_parameters=_json(DEFAULT_PARAMETERS))
    _tamper(store, attrs=_binding(seed_rule_parameters=DEFAULT_PARAMETERS))
    with pytest.raises(SubjectMaskSeedValidationError, match="does not have"):
        _validate(store)


def test_the_eye_pair_ratios_are_stored_for_accepted_and_refused_pairs(seeded) -> None:
    run = _run(seeded[0])
    area = np.asarray(run["metrics"][erc.EYE_PAIR_AREA_RATIO_METRIC][:])
    separation = np.asarray(run["metrics"][erc.EYE_PAIR_SEPARATION_RATIO_METRIC][:])
    body = np.sqrt(float(BODY_MASK.sum()))
    # An accepted pair.
    assert area[ROW["no_bladder"]] == 1.0 and separation[ROW["no_bladder"]] == pytest.approx(10.0 / body)
    # Refused pairs keep theirs, so the limits can be chosen from the data.
    assert area[ROW["fused_eyes_and_a_small_false_eye"]] > 1.5
    assert separation[ROW["eyes_too_far_apart_for_the_body"]] == pytest.approx(18.0 / body)
    assert separation[ROW["eyes_too_close_for_the_body"]] == pytest.approx(4.0 / body)
    assert np.isfinite(area[ROW["overlapping_eyes"]])
    # Not a pair: nothing to measure.
    for name in ("one_eye", "three_eyes", "an_eye_outside_the_body", "no_eye_no_bladder", "two_fish"):
        assert np.isnan(area[ROW[name]]) and np.isnan(separation[ROW[name]]), name


# --- measuring the parameters on a seed run -----------------------------------------------


def _files(store) -> dict:
    return {str(path.relative_to(store)): path.read_bytes() for path in sorted(store.rglob("*")) if path.is_file()}


def test_the_measurements_of_a_seed_run_are_read_without_writing(seeded, capsys) -> None:
    store, _ = seeded
    before = _files(store)
    report = measure.measure_seed_rule_parameters(store, seed_run="seed_001")
    assert _files(store) == before
    assert report["rows"] == ROWS and report["seed_recipe_id"] == NEW_RECIPE
    assert report["seed_rule_parameters"] == report["seed_rule_parameter_defaults"] == DEFAULT_PARAMETERS
    d = report["swim_bladder_instance_distance"]
    # Rows with valid eyes and one or two instances: 2 pairs named, 1 too close, 1 pair ambiguous,
    # near, far, the row whose other bladder was outside the body, and the one between the windows.
    assert d["count"] == 12 and d["rows_with_two_instances"] == 4
    assert (d["in_rostral_window"], d["in_caudal_window"], d["in_neither_window"]) == (6, 3, 3)
    assert d["percentiles"]["0"] == pytest.approx(2.6) and d["percentiles"]["100"] == pytest.approx(4.8)
    histogram = d["histogram"]
    assert histogram["bin_edges"][:3] == [0.0, 0.25, 0.5] and sum(histogram["counts"]) == 12
    assert histogram["counts"][histogram["bin_edges"].index(2.5)] == 6  # d = 2.6
    assert d["two_instance_gap"]["count"] == 4 and d["two_instance_gap"]["percentiles"]["0"] == pytest.approx(0.6)
    ratio, separation = report["eye_pair_area_ratio"], report["eye_pair_separation_over_sqrt_body_area"]
    pairs = sum(1 for _name, plan, _expected in CASES if len(plan.get("eye", [])) == 2 and len(plan["fish"]) == 1)
    assert ratio["count"] == separation["count"] == pairs - 1  # one pair lost an eye outside the body
    assert ratio["within_limit"] == ratio["count"] - 1 and ratio["histogram"]["above_last_edge"] == 1
    assert separation["within_range"] == separation["count"] - 3  # too far, too close, the fused pair
    assert report["eyes_both_valid_rows"] == int(np.asarray(_run(store)["seed_valid"][:, EYES]).sum())
    refused = report["rows_refused_by_reason"]
    assert list(refused) == list(LABELS)
    assert refused["eyes_both"]["eyes_implausible"] == 3
    assert refused["swim_bladder_caudal"]["chamber_ambiguous"] == 2
    assert refused["swim_bladder_caudal"]["chamber_not_detected"] == 2
    assert sum(refused["subject_body"].values()) == ROWS

    assert measure.main([str(store), "--seed-run", "seed_001"]) == 0
    text = capsys.readouterr().out
    for part in ("rostral_distance_max = 3.1  (default 3.1)", "swim_bladder_instance_distance", "p50=",
                 "in_neither_window 3", "eye_pair_area_ratio", "above 3: 1", "eyes_implausible 3",
                 "chamber_ambiguous 2", "[ 2.50,  2.75)"):
        assert part in text, part
    assert measure.main([str(store), "--seed-run", "seed_001", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(report))
    assert _files(store) == before


def test_the_measurements_show_the_parameters_a_run_was_seeded_with(tmp_path) -> None:
    given = {**DEFAULT_PARAMETERS, "rostral_distance_max": 3.6}
    store = fx.make_store(tmp_path / "rec_training.zarr", rows=ROWS)
    _seed(store, tmp_path, seed_rule_parameters=_json(given))
    report = measure.measure_seed_rule_parameters(store, seed_run="seed_001")
    assert report["seed_rule_parameters"] == given and report["seed_rule_parameter_defaults"] == DEFAULT_PARAMETERS
    # d = 3.5 and the 3.2 of the too-close pair are inside the wider window now.
    assert report["swim_bladder_instance_distance"]["in_rostral_window"] == 8


def test_the_measurement_refuses_what_it_cannot_measure(tmp_path, capsys) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr")
    fx.write_intermediate(store, tmp_path / "seed.npz")
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, tmp_path / "seed.npz"))
    with pytest.raises(measure.MeasureRefused, match="is not a seed run of layout"):
        measure.measure_seed_rule_parameters(store, seed_run="seed_001")  # a left/right run
    with pytest.raises(measure.MeasureRefused, match="seed run is absent"):
        measure.measure_seed_rule_parameters(store, seed_run="seed_009")
    assert measure.main([str(tmp_path / "nowhere.zarr"), "--seed-run", "seed_001"]) == 65
    assert "store is absent" in capsys.readouterr().err
    empty = measure.distribution(np.full((3, 2), np.nan), first=0.0, last=1.0, width=0.5)
    assert empty["count"] == 0 and empty["percentiles"]["50"] is None and empty["histogram"]["counts"] == [0, 0]


# --- rows without a named pixel format ----------------------------------------------


def test_rows_without_named_crop_pixels_win_on_all_four_components(tmp_path) -> None:
    unnamed = [ROW["two_eyes_two_bladders_far_first"], ROW["one_bladder_near"], ROW["two_fish"]]
    store = fx.make_store(tmp_path / "rec_training.zarr", rows=ROWS)
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, unnamed)
    sealed = {
        "crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_source_compression": fx.cqp_compression_json(29),
        "crop_row_naming": fx.row_naming_json(ROWS, unnamed_rows=unnamed, named_by="authoritative")}
    _seed(store, tmp_path, **sealed)
    run = _run(store)
    reasons = np.asarray(run["seed_reason_code"][:])
    assert (reasons[unnamed] == CODE["crop_pixels_not_named"]).all()
    assert not (np.delete(reasons, unnamed, axis=0) == CODE["crop_pixels_not_named"]).any()
    assert not np.asarray(run["masks_roi"][unnamed]).any() and not np.asarray(run["seed_valid"][unnamed]).any()
    assert np.isnan(np.asarray(run["metrics"][erc.EYE_MIDPOINT_METRIC][unnamed])).all()
    # A named row is seeded as on a store where every row is named.
    assert _reasons(run, ROW["two_eyes_two_bladders_near_first"]) == ("seeded",) * 4
    assert len(_validate(store, seed_recipe_id=NEW_RECIPE, **sealed)) == 64
    # The validator holds the unnamed rows to the reason on every component.
    writable = _run(store, "r+")
    reasons[unnamed[0], CAUDAL] = CODE["no_detection"]
    writable["seed_reason_code"][:] = reasons
    writable.attrs["seed_payload_sha256"] = seed_payload_sha256(writable)
    with pytest.raises(SubjectMaskSeedValidationError, match="no named pixel format"):
        _validate(store)


# --- the validator --------------------------------------------------------------------


def test_the_validator_accepts_the_run_and_holds_it_to_the_sealed_recipe(seeded) -> None:
    store, _ = seeded
    digest = _validate(store)
    assert len(digest) == 64 and _validate(store, seed_recipe_id=NEW_RECIPE, prompt_recipe_id=fx.RECIPE) == digest
    assert _validate(store, trained_on_override='{"used":false}') == digest
    with pytest.raises(SubjectMaskSeedValidationError, match="seed recipe .* the task sealed"):
        _validate(store, seed_recipe_id=fx.RECIPE)
    with pytest.raises(SubjectMaskSeedValidationError, match="prompt_recipe_id .* the task sealed"):
        _validate(store, prompt_recipe_id=NEW_RECIPE)


def _tamper(store, *, masks=None, valid=None, reasons=None, metrics=None, attrs=None):
    """Apply edits to the run and re-seal the payload digest, as a careful forger would."""

    run = _run(store, "r+")
    for name, edit in (("masks_roi", masks), ("seed_valid", valid), ("seed_reason_code", reasons)):
        if edit is not None:
            data = np.asarray(run[name][:])
            edit(data)
            run[name][:] = data
            if name == "masks_roi":
                probs = np.asarray(run["mask_probs_roi"][:])
                probs[...] = np.where(data.astype(bool), np.float16(0.95), np.float16(0.0))
                run["mask_probs_roi"][:] = probs
                run["metrics"]["mask_present"][:] = data.any(axis=(2, 3))
    for name, edit in (metrics or {}).items():
        data = np.asarray(run["metrics"][name][:])
        edit(data)
        run["metrics"][name][:] = data
    if attrs is not None:
        attrs(run.attrs)
    run.attrs["seed_payload_sha256"] = seed_payload_sha256(run)


def _swap_chambers(row):
    def edit(data):
        data[row, [ROSTRAL, CAUDAL]] = data[row, [CAUDAL, ROSTRAL]]
    return edit


def _set(row, column, value):
    def edit(data):
        data[row, column] = value
    return edit


BOTH, NEAR_ONLY, NO_BLADDER = ROW["two_eyes_two_bladders_near_first"], ROW["one_bladder_near"], ROW["no_bladder"]


def _binding(**changes):
    def edit(attrs):
        binding = dict(attrs["seed_model_binding"])
        for key, value in changes.items():
            if value is None:
                binding.pop(key, None)
            else:
                binding[key] = value
        attrs["seed_model_binding"] = binding
    return edit


TAMPERINGS = {
    # Rostral and caudal masks exchanged; the stored distances no longer fit the masks.
    "chambers_swapped": (dict(masks=_swap_chambers(BOTH)), "stores swim bladder distances"),
    # ... and with the stored distances exchanged too: the order rule itself.
    "chambers_swapped_with_their_distances": (
        dict(masks=_swap_chambers(BOTH), metrics={erc.INSTANCE_DISTANCE_METRIC: _set(BOTH, [0, 1], [D_FAR, D_NEAR])}),
        "which the run's windows .* do not name that way"),
    # The single near chamber moved to the caudal channel, everything else consistent.
    "single_chamber_on_the_wrong_side": (
        dict(masks=_swap_chambers(NEAR_ONLY), valid=_swap_chambers(NEAR_ONLY), reasons=_swap_chambers(NEAR_ONLY)),
        "which the run's windows .* do not name that way"),
    "chambers_overlap": (
        dict(masks=lambda data: data.__setitem__((BOTH, CAUDAL), data[BOTH, ROSTRAL])),
        "overlapping swim bladder chambers"),
    "chamber_without_valid_eyes": (
        dict(masks=_set(BOTH, EYES, 0), valid=_set(BOTH, EYES, False),
             reasons=_set(BOTH, EYES, CODE["one_eye_only"])),
        "without a valid eyes_both"),
    "valid_but_empty": (dict(valid=_set(NO_BLADDER, CAUDAL, True), reasons=_set(NO_BLADDER, CAUDAL, 0)),
                        "marks an empty mask as a valid seed"),
    "valid_disagrees_with_reason": (dict(valid=_set(NO_BLADDER, EYES, False)), "disagrees with seed_reason_code"),
    "a_reason_this_component_cannot_have": (
        dict(valid=_set(BOTH, slice(EYES, None), False), masks=_set(BOTH, slice(EYES, None), 0),
             reasons=_set(BOTH, slice(EYES, None), [CODE["heading_reference_fallback"],
                                                     CODE["eye_reference_unavailable"],
                                                     CODE["eye_reference_unavailable"]])),
        "reason code a 'eyes_both' seed of this recipe cannot have"),
    "single_chamber_without_its_pair_reason": (
        dict(reasons=_set(NEAR_ONLY, CAUDAL, CODE["no_detection"])), "does not pair one seeded chamber"),
    "chamber_not_detected_on_a_row_with_no_chamber": (
        dict(reasons=_set(NO_BLADDER, CAUDAL, CODE["chamber_not_detected"])), "does not pair one seeded chamber"),
    "chambers_refused_for_different_reasons": (
        dict(reasons=_set(NO_BLADDER, CAUDAL, CODE["too_many_detections"])), "different reasons"),
    "eye_reference_unavailable_beside_valid_eyes": (
        dict(reasons=_set(NO_BLADDER, [ROSTRAL, CAUDAL], CODE["eye_reference_unavailable"])),
        "'eye_reference_unavailable' on a row with a valid eyes_both"),
    # A single chamber moved between the windows (d = 3.5), its stored distance moved with it.
    "single_chamber_outside_its_window": (
        dict(masks=lambda data: data.__setitem__((NEAR_ONLY, ROSTRAL), fx.disk((17, 32), 2)),
             metrics={erc.INSTANCE_DISTANCE_METRIC: _set(NEAR_ONLY, 0, 3.5)}),
        "which the run's windows .* do not name that way"),
    "ambiguous_marked_where_the_rule_would_not": (
        dict(reasons=_set(NO_BLADDER, [ROSTRAL, CAUDAL], CODE["chamber_ambiguous"])),
        "'chamber_ambiguous' on row .* does not refuse that way"),
    "too_close_marked_on_a_pair_that_is_not": (
        dict(reasons=_set(ROW["two_bladders_the_farther_outside_its_window"], [ROSTRAL, CAUDAL],
                          CODE["chambers_too_close"])),
        "'chambers_too_close' on row .* does not refuse that way"),
    # The two disks have 29 pixels each; these areas still add up to the union.
    "eye_areas_too_unequal": (
        dict(metrics={erc.EYE_AREA_METRIC: _set(BOTH, [0, 1], [40.0, 18.0])}), "two eyes are not plausible"),
    "eye_areas_do_not_add_up_to_the_union": (
        dict(metrics={erc.EYE_AREA_METRIC: _set(BOTH, [0, 1], [29.0, 60.0])}), "stores eye instance areas"),
    "eye_separation_too_large_for_the_body": (
        dict(metrics={erc.EYE_SEPARATION_METRIC: _set(NO_BLADDER, ..., 14.0)}), "two eyes are not plausible"),
    "eye_areas_removed": (
        dict(metrics={erc.EYE_AREA_METRIC: _set(BOTH, [0, 1], np.nan)}), "does not store the eye reference"),
    "eye_reference_removed": (
        dict(metrics={erc.EYE_SEPARATION_METRIC: _set(BOTH, ..., np.nan)}), "does not store the eye reference"),
    "eye_reference_moved": (
        dict(metrics={erc.EYE_MIDPOINT_METRIC: _set(BOTH, 0, 40.0)}), "stores swim bladder distances"),
    "eye_reference_on_a_row_without_eyes": (
        dict(metrics={erc.EYE_SEPARATION_METRIC: _set(ROW["one_eye"], ..., 10.0),
                      erc.EYE_MIDPOINT_METRIC: _set(ROW["one_eye"], slice(None), 1.0)}),
        "does not store the eye reference"),
    "a_chamber_mostly_outside_the_body": (
        dict(masks=lambda data: data.__setitem__((NEAR_ONLY, ROSTRAL), fx.disk((30, 54), 3))),
        "pixels outside the body"),
    "seed_rules_changed": (
        dict(attrs=_binding(seed_rules={**prompt_recipe(NEW_RECIPE).seed_rules(),
                                        "default_parameters": {**DEFAULT_PARAMETERS, "rostral_distance_max": 4.0}})),
        "records seed rules"),
    "seed_rules_removed": (dict(attrs=_binding(seed_rules=None)), "records seed rules"),
    # The run's own parameters decide: narrowed after the fact, its seeded rows no longer fit.
    "parameters_narrowed_after_seeding": (
        dict(attrs=_binding(seed_rule_parameters={**DEFAULT_PARAMETERS, "rostral_distance_max": 2.5})),
        "which the run's windows .* do not name that way"),
    "eye_limit_narrowed_after_seeding": (
        dict(attrs=_binding(seed_rule_parameters={**DEFAULT_PARAMETERS,
                                                  "eye_separation_over_sqrt_body_area_max": 0.2})),
        "two eyes are not plausible by the run's seed rule parameters"),
    "parameters_removed": (dict(attrs=_binding(seed_rule_parameters=None)), "are not a set recipe"),
    "a_parameter_missing": (
        dict(attrs=_binding(seed_rule_parameters={
            key: value for key, value in DEFAULT_PARAMETERS.items() if key != "chamber_min_distance_gap"})),
        "must name exactly"),
    "a_parameter_the_recipe_does_not_have": (
        dict(attrs=_binding(seed_rule_parameters={**DEFAULT_PARAMETERS, "split": 3.7})), "are not a set recipe"),
    "overlapping_windows_recorded": (
        dict(attrs=_binding(seed_rule_parameters={**DEFAULT_PARAMETERS, "rostral_distance_max": 4.5})),
        "windows overlap"),
    "eye_pair_ratio_changed": (
        dict(metrics={erc.EYE_PAIR_AREA_RATIO_METRIC: _set(BOTH, ..., 1.2)}), "stores eye pair ratios"),
    "eye_rule_limits_of_the_other_recipe": (
        dict(attrs=_binding(eye_rule_limits=prompt_recipe(fx.RECIPE).eye_rule_limits())), "eye-rule limits"),
    # Without the seed recipe the run claims the model's own recipe, whose schema is left/right.
    "seed_recipe_removed": (dict(attrs=_binding(seed_recipe_id=None)), "label_schema_id is .* not 'subject_v1_lr'"),
    "seed_recipe_unknown": (dict(attrs=_binding(seed_recipe_id="sam3_text_prompts_v9")),
                            "label_schema_id is .* not 'subject_v1_lr'"),
    "seed_recipe_is_the_prompt_recipe": (
        dict(attrs=lambda attrs: (_binding(seed_recipe_id=fx.RECIPE, seed_rules=None,
                                           eye_rule_limits=prompt_recipe(fx.RECIPE).eye_rule_limits())(attrs),
                                  attrs.update(label_schema_id="subject_v1_lr",
                                               mask_labels=["subject_body", "eye_left", "eye_right", "swim_bladder"]))),
        "names no seed recipe"),
    "schema_relabelled_left_right": (
        dict(attrs=lambda attrs: attrs.update(label_schema_id="subject_v1_lr")), "label_schema_id is"),
    "labels_reordered": (
        dict(attrs=lambda attrs: attrs.update(mask_labels=[LABELS[0], LABELS[1], LABELS[3], LABELS[2]])),
        "mask_labels are"),
    "written_by_v3": (
        dict(attrs=lambda attrs: (attrs.update(method="promptable_subject_mask_seed_v3"),
                                  _binding(seed_method="promptable_subject_mask_seed_v3")(attrs))),
        "names no seed recipe"),
}


@pytest.mark.parametrize("name", sorted(TAMPERINGS))
def test_the_validator_refuses_each_tampering_it_can_detect(seeded, name) -> None:
    store, _ = seeded
    assert len(_validate(store)) == 64
    edits, message = TAMPERINGS[name]
    _tamper(store, **edits)
    with pytest.raises(SubjectMaskSeedValidationError, match=message):
        _validate(store)


def test_a_left_right_run_cannot_hold_the_new_reason_codes(tmp_path) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr")
    intermediate = tmp_path / "seed.npz"
    fx.write_intermediate(store, intermediate)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    assert len(_validate(store)) == 64
    run = _run(store)
    assert sorted(run.attrs["seed_validity_contract"]["reason_labels"], key=int) == [str(v) for v in range(14)]
    _tamper(store, reasons=_set(2, 3, CODE["chamber_not_detected"]))
    with pytest.raises(SubjectMaskSeedValidationError, match="holds unknown codes"):
        _validate(store)


# --- the left/right recipe writes what it wrote before -------------------------------


def _fingerprint(store) -> dict:
    """What a left/right seed of the default plan holds, without times, paths and code versions.

    Left out: the timestamps and duration, ``run_provenance`` (command, code
    version, paths), ``seed_crop_source`` (pinned by its own tests) and
    ``seed_intermediate``. The last holds the intermediate's path and time and
    ``producer.script_sha256``, the hash of the infer script file, which DOES
    differ from before: the script's recipe table gained an entry. So "the run
    it wrote before" means everything a left/right run holds except that hash.
    """

    def digest(array) -> str:
        data = np.ascontiguousarray(np.asarray(array))
        return hashlib.sha256(
            data.dtype.str.encode() + json.dumps(list(data.shape)).encode() + data.tobytes()).hexdigest()[:16]

    def canonical(value) -> str:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    run = _run(store)
    attrs = dict(run.attrs)
    volatile = {"created_at_utc", "duration_seconds", "run_provenance", "seed_intermediate", "seed_crop_source",
                "completed_at_utc", "started_at_utc"}
    stable = {key: value for key, value in attrs.items()
              if key not in volatile and "_at" not in key and "time" not in key}
    return {
        "payload": seed_payload_sha256(run),
        "arrays": {name: digest(run[name][:]) for name in sorted(run.array_keys())},
        "metrics": {name: digest(run["metrics"][name][:]) for name in sorted(run["metrics"].array_keys())},
        "attr_keys": sorted(attrs),
        "attrs": canonical(stable),
        "binding": canonical(attrs["seed_model_binding"]),
        "provenance": canonical({
            component: {key: value for key, value in dict(run["components"][component]["provenance"].attrs).items()
                        if "_at" not in key}
            for component in attrs["mask_labels"]}),
    }


# Captured on 7f5204052 (PR #695 merged with PR #680), before this recipe was
# added, with this same function on the same store and plan.
LEFT_RIGHT_GOLDEN: dict = {'arrays': {'available_channels': '4dc6645b5efd4d6e',
            'detection_indices': '1980f8179fe91ff6',
            'detection_source': 'bee7880ad94aee76',
            'frame_counts': '112a7aa354d8fe1f',
            'frame_indices': '32a632b2159e8391',
            'mask_probs_roi': 'efc879125caee622',
            'masks_roi': '9acc2540e21a9196',
            'seed_reason_code': '2417475fb4db0950',
            'seed_valid': '09380e09196e1ba4',
            'source_crop_row_ids': '6d4978bf15ac2259'},
 'attr_keys': ['created_at_utc',
               'detection_count_prompts',
               'duration_seconds',
               'eye_assignment',
               'input_format',
               'label_schema_id',
               'mask_labels',
               'mask_probability_threshold',
               'masks_roi_semantics',
               'method',
               'model_info',
               'output_semantics',
               'overlap_policy',
               'palette_run_completed_at_utc',
               'palette_run_completion_contract',
               'palette_run_completion_status',
               'palette_run_name',
               'palette_run_stage',
               'palette_run_started_at_utc',
               'part_outside_body_dropped_counts',
               'probabilities_dtype',
               'probabilities_encoding',
               'probability_semantics',
               'run_provenance',
               'run_semantics',
               'seed_crop_source',
               'seed_intermediate',
               'seed_model_binding',
               'seed_payload_sha256',
               'seed_reason_counts',
               'seed_validity_contract',
               'source_crop_binding_digest',
               'source_crop_revision',
               'source_crop_run',
               'source_crop_signature',
               'source_crop_storage_mode',
               'source_roi_pixel_contract',
               'source_roi_pixel_contract_name',
               'stage_selector_eligible',
               'thresholds_by_label'],
 'attrs': '57beb9e558cda26b',
 'binding': '45ab8502cf2bdd45',
 'metrics': {'area_px': '389b31d832aabfdb',
             'bbox_valid': '09380e09196e1ba4',
             'bbox_xyxy': '457dae5fe6d7ae70',
             'centroid_valid': '09380e09196e1ba4',
             'centroid_xy': '6b59c999c3ae81de',
             'detection_count': 'a219759add006aaa',
             'eye_assignment_body_fallback': 'a39ae77bd84193d1',
             'eye_assignment_reference': 'f25ff2c750d208f4',
             'eye_keypoint_check': 'f66ed7044e628069',
             'mask_present': '09380e09196e1ba4',
             'model_score': 'e834ba11f22e7a6b',
             'part_outside_body_dropped': 'b867a5091d69a4db',
             'prob_max': '3e72a5075f436ddd',
             'probability_present': '09380e09196e1ba4'},
 'payload': 'fcabee61fd69be14d2a34c3d2834b3f0d42883146f79e2fbeb0a094a6f46ff93',
 'provenance': '22fdfb98ee4b6347'}


def test_the_left_right_recipe_writes_the_run_it_wrote_before(tmp_path) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr")
    intermediate = tmp_path / "seed.npz"
    fx.write_intermediate(store, intermediate)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    assert _fingerprint(store) == LEFT_RIGHT_GOLDEN
