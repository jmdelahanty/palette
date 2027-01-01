"""Versioned prompt recipes for promptable mask seeding.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("The stage",
"Model identity").

A recipe names the text prompts a promptable model is called with and the
default values of the two inference parameters the seed applies: the score a
detection must exceed to be kept, and the largest fraction of an eye or swim
bladder instance that may lie outside the accepted body. Those two are
inference parameters, not model identity: a registered model names the recipe
it was trained for, the sealing command takes the recipe's defaults unless
the operator overrides them, and the effective values are sealed in the task
and recorded in every seed run's model binding.

The recipe also carries the four limits of the eye-side rule
(``subject_eye_instances_mask_heading_assignment_v2``): the largest IoU of the
two eye masks, the smallest heading-length to eye-separation ratio and the
largest eye-axis deviation from the perpendicular to the heading, and the
smallest lead of the eye midpoint ahead of the body centroid along the heading
(added the same day, before anything was written to a real store). They are
recipe constants, not sealed task keys: the sealed ``prompt_recipe_id``
fixes them, and every seed run records them in its model binding, which the
validator checks against the recipe.

A recipe never changes once used. Different prompts or defaults are a new
recipe id. The eye-rule limits were added to ``sam3_text_prompts_v1`` on
2026-12-23, before any registered model or published seed used it. The infer script (``workflows/chains/scripts/sam3_mask_seed_infer.py``)
cannot import Palette and keeps its own copy of the prompts;
``tests/unit/fisheye/test_promptable_mask_seed_intermediate.py`` holds the two
equal.

A recipe also names what a seed made with it is (2026-12-25, design:
docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md): its
``layout`` gives the output ``label_schema_id`` and ``mask_labels`` and
selects the count and assignment rules. ``sam3_text_prompts_v1`` has the
left/right layout it always had (``subject_v1_lr``); its record and its
eye-rule limits are unchanged. ``sam3_text_prompts_eyes_rostral_caudal_v1``
calls the model with the same three phrases and writes
``subject_v1_eyes_rostral_caudal``: both eyes in one channel and the swim
bladder instances named rostral and caudal by their distance from the eyes.
Its rule parameters are in ``seed_rules()``, which every seed run made with it
records in its model binding and the validator compares with the recipe.

The numbers of that recipe's rules (the two distance windows, the minimum
gap, the eye area ratio limit and the eye separation range) are seeding
parameters, like the score threshold: the recipe holds defaults, the sealing
command may be given other values for a campaign (other cameras, species or
ages need other values), the effective values are sealed in the task
(``seed_rule_parameters``), recorded in the seed run's model binding beside
the recipe's defaults, and the validator holds a run to its recorded and
sealed values, not to the defaults (``effective_seed_rule_parameters``). The
left/right recipe has no such parameters; its eye-rule limits stay recipe
constants.

Two recipes with the same prompts are the same model inputs with different
post-processing (``same_model_inputs``): a model registered for one may seed
with the other when the sealing command is told so, and both ids are sealed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping

from ..shared.zarr.subject_mask_schema import (
    SUBJECT_V1_EYES_ROSTRAL_CAUDAL_COMPONENT_SCHEMA,
    SUBJECT_V1_LR_COMPONENT_SCHEMA,
)

# What a seed made with a recipe is: its schema, labels and rule family.
LAYOUT_LEFT_RIGHT = "eyes_left_right_one_swim_bladder"
LAYOUT_EYES_ROSTRAL_CAUDAL = "eyes_both_swim_bladder_rostral_caudal"
_LAYOUT_SCHEMAS = {
    LAYOUT_LEFT_RIGHT: SUBJECT_V1_LR_COMPONENT_SCHEMA,
    LAYOUT_EYES_ROSTRAL_CAUDAL: SUBJECT_V1_EYES_ROSTRAL_CAUDAL_COMPONENT_SCHEMA,
}
PART_OUTSIDE_BODY_RULE = "drop_eye_and_swim_bladder_instances_with_outside_body_fraction_above_max"


class UnknownPromptRecipe(ValueError):
    """A prompt recipe id that no recipe here defines."""


@dataclass(frozen=True)
class PromptRecipe:
    recipe_id: str
    version: int
    # (prompt key, prompt text); the key names the intermediate's array group.
    prompts: tuple[tuple[str, str], ...]
    default_score_threshold: float
    default_part_outside_body_max_fraction: float
    eyes_overlap_max_iou: float
    # The three heading limits of the left/right eye rule; None for a layout
    # that names no eye side.
    heading_min_separation_ratio: float | None = None
    eye_axis_max_deviation_deg: float | None = None
    heading_min_body_lead: float | None = None
    layout: str = LAYOUT_LEFT_RIGHT
    # The rostral/caudal layout only (None otherwise). Two swim bladder
    # instances are refused when their IoU exceeds the first; d is the
    # distance from the midpoint of the two eye centroids to an instance's
    # centroid, in units of the distance between the two eye centroids; two
    # instances are refused when their d differ by less than the second. A
    # chamber is named only when its d lies in its window (both ends
    # inclusive): a single instance is rostral inside the rostral window,
    # caudal inside the caudal window and neither anywhere else; of two, the
    # nearer must lie in the rostral window and the farther in the caudal one.
    swim_bladders_overlap_max_iou: float | None = None
    chamber_min_distance_gap: float | None = None
    rostral_distance_window: tuple[float, float] | None = None
    caudal_distance_window: tuple[float, float] | None = None
    # The two eye instances must be plausible before ``eyes_both`` is seeded:
    # larger area over smaller at most the first; the distance between their
    # centroids over sqrt(body area in pixels) within the second (inclusive).
    eyes_area_ratio_max: float | None = None
    eye_separation_over_sqrt_body_area_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        heading = (self.heading_min_separation_ratio, self.eye_axis_max_deviation_deg,
                   self.heading_min_body_lead)
        chambers = (self.swim_bladders_overlap_max_iou, self.chamber_min_distance_gap,
                    self.rostral_distance_window, self.caudal_distance_window,
                    self.eyes_area_ratio_max, self.eye_separation_over_sqrt_body_area_range)
        if self.layout not in _LAYOUT_SCHEMAS:
            raise ValueError(f"recipe {self.recipe_id!r}: unknown layout {self.layout!r}")
        left_right = self.layout == LAYOUT_LEFT_RIGHT
        if any(value is None for value in (heading if left_right else chambers)) or any(
                value is not None for value in (chambers if left_right else heading)):
            raise ValueError(f"recipe {self.recipe_id!r}: rule parameters do not fit layout {self.layout!r}")

    @property
    def label_schema_id(self) -> str:
        return _LAYOUT_SCHEMAS[self.layout].schema_id

    @property
    def mask_labels(self) -> tuple[str, ...]:
        return tuple(_LAYOUT_SCHEMAS[self.layout].labels)

    def eye_rule_limits(self) -> dict[str, float]:
        if self.layout != LAYOUT_LEFT_RIGHT:
            return {"eyes_overlap_max_iou": float(self.eyes_overlap_max_iou)}
        return {
            "eyes_overlap_max_iou": float(self.eyes_overlap_max_iou),
            "heading_min_separation_ratio": float(self.heading_min_separation_ratio),
            "eye_axis_max_deviation_deg": float(self.eye_axis_max_deviation_deg),
            "heading_min_body_lead": float(self.heading_min_body_lead),
        }

    def seed_rule_parameters(self) -> dict[str, float]:
        """The recipe's values of its seeding rule parameters, by name; empty for left/right.

        For a recipe as defined these are the defaults; for one returned by
        ``with_seed_rule_parameters`` they are the effective values.
        """

        if self.layout == LAYOUT_LEFT_RIGHT:
            return {}
        return {
            "rostral_distance_min": float(self.rostral_distance_window[0]),
            "rostral_distance_max": float(self.rostral_distance_window[1]),
            "caudal_distance_min": float(self.caudal_distance_window[0]),
            "caudal_distance_max": float(self.caudal_distance_window[1]),
            "chamber_min_distance_gap": float(self.chamber_min_distance_gap),
            "eyes_area_ratio_max": float(self.eyes_area_ratio_max),
            "eye_separation_over_sqrt_body_area_min": float(self.eye_separation_over_sqrt_body_area_range[0]),
            "eye_separation_over_sqrt_body_area_max": float(self.eye_separation_over_sqrt_body_area_range[1]),
        }

    def with_seed_rule_parameters(self, parameters: Mapping[str, float]) -> "PromptRecipe":
        """This recipe with the given complete, checked parameter set in place of its defaults."""

        if self.layout == LAYOUT_LEFT_RIGHT:
            if parameters:
                raise SeedRuleParameterError(f"recipe {self.recipe_id!r} has no seed rule parameters")
            return self
        return replace(
            self,
            rostral_distance_window=(parameters["rostral_distance_min"], parameters["rostral_distance_max"]),
            caudal_distance_window=(parameters["caudal_distance_min"], parameters["caudal_distance_max"]),
            chamber_min_distance_gap=parameters["chamber_min_distance_gap"],
            eyes_area_ratio_max=parameters["eyes_area_ratio_max"],
            eye_separation_over_sqrt_body_area_range=(
                parameters["eye_separation_over_sqrt_body_area_min"],
                parameters["eye_separation_over_sqrt_body_area_max"]),
        )

    def seed_rules(self) -> dict[str, Any] | None:
        """The rules of a layout other than left/right, as every seed run records them.

        None for the left/right layout, whose runs record what they always
        did (``eye_rule_limits``, ``seed_validity_contract``,
        ``eye_assignment``).
        """

        if self.layout == LAYOUT_LEFT_RIGHT:
            return None
        return {
            "layout": self.layout,
            "label_schema_id": self.label_schema_id,
            "mask_labels": list(self.mask_labels),
            "subject_body": "exactly_one_fish",
            "part_outside_body_rule": PART_OUTSIDE_BODY_RULE,
            "eyes_both": (
                "union_of_exactly_two_plausible_eye_instances_inside_the_body_with_iou_at_most_"
                "eyes_overlap_max_iou"),
            "eyes_overlap_max_iou": float(self.eyes_overlap_max_iou),
            "eyes_plausibility": (
                "larger_area_over_smaller_at_most_eyes_area_ratio_max_and_centroid_separation_over_"
                "sqrt_body_area_px_within_range_inclusive"),
            "eye_sides": "not_assigned",
            "swim_bladder_instances": "at_most_two_inside_the_body",
            "swim_bladders_overlap_max_iou": float(self.swim_bladders_overlap_max_iou),
            "chamber_reference": "eyes_both_valid_midpoint_of_the_two_eye_instance_centroids",
            "chamber_distance": (
                "distance_from_eye_midpoint_to_instance_centroid_over_distance_between_eye_centroids"),
            "distance_windows": "inclusive_at_both_ends",
            "two_instances": (
                "nearer_is_rostral_farther_is_caudal_only_if_nearer_in_rostral_window_and_farther_in_"
                "caudal_window_else_neither_chamber"),
            "one_instance": (
                "rostral_if_distance_in_rostral_window_caudal_if_in_caudal_window_other_chamber_empty_"
                "not_valid_else_neither_chamber"),
            "without_valid_eyes_both": "no_chamber_seeded_no_body_centroid_fallback",
            "contours": "none",
            "eye_geometry": "none",
            # The numbers of the rules above are seeding parameters: sealed per
            # task and recorded per run as ``seed_rule_parameters``. These are
            # the values a task gets when the sealing command is given none.
            "parameters": "seed_rule_parameters_sealed_in_the_task_and_recorded_in_the_model_binding",
            "default_parameters": self.seed_rule_parameters(),
        }

    def as_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "recipe_id": self.recipe_id,
            "version": self.version,
            "prompts": [list(item) for item in self.prompts],
            "default_score_threshold": self.default_score_threshold,
            "default_part_outside_body_max_fraction": self.default_part_outside_body_max_fraction,
            "eye_rule_limits": self.eye_rule_limits(),
        }
        rules = self.seed_rules()
        if rules is not None:
            # Only for a layout other than left/right: the v1 record is unchanged.
            record["seed_rules"] = rules
        return record


PROMPT_RECIPE_DEFINITIONS: Mapping[str, PromptRecipe] = {
    "sam3_text_prompts_v1": PromptRecipe(
        recipe_id="sam3_text_prompts_v1",
        version=1,
        prompts=(
            ("fish", "fish"),
            ("eye", "eye"),
            ("swim_bladder", "swim bladder"),
        ),
        # Measured on 2026-12-20 at score 0.5 (design, "Problem"); the outside-body
        # fraction 0.2 is the value the research used for seed v2.
        default_score_threshold=0.5,
        default_part_outside_body_max_fraction=0.2,
        # Measured 2026-12-23 (see subject_eye_assignment's DEFAULT_* limits).
        eyes_overlap_max_iou=0.05,
        heading_min_separation_ratio=1.4,
        eye_axis_max_deviation_deg=20.0,
        heading_min_body_lead=0.3,
    ),
    # Adult Danionella (2026-12-25): the same three phrases, so the same model
    # inputs as sam3_text_prompts_v1; the output is subject_v1_eyes_rostral_caudal.
    "sam3_text_prompts_eyes_rostral_caudal_v1": PromptRecipe(
        recipe_id="sam3_text_prompts_eyes_rostral_caudal_v1",
        version=1,
        prompts=(
            ("fish", "fish"),
            ("eye", "eye"),
            ("swim_bladder", "swim bladder"),
        ),
        default_score_threshold=0.5,
        default_part_outside_body_max_fraction=0.2,
        eyes_overlap_max_iou=0.05,
        layout=LAYOUT_EYES_ROSTRAL_CAUDAL,
        # The two instances never overlapped in the trial; the eye limit is reused.
        swim_bladders_overlap_max_iou=0.05,
        # Fitted to ONE recording of ONE fish with no ground truth (2026-12-25:
        # 235 crops with two eyes and a body, 304 swim bladder instances):
        # 112 instances at d 2.33-2.74, 188 at 4.44-5.29, 1 below 2.4 (above
        # 2.0), 3 at 6 or more, none between 3.0 and 4.4. Outside the two
        # windows no chamber is named. Eye area ratio larger/smaller at most
        # 1.173; eye separation over sqrt(body area) 0.230-0.276. All of it
        # must be re-measured on the first real store. These five are defaults
        # of seeding parameters (``seed_rule_parameters``), not fixed values:
        # a campaign on another camera, species or age seals its own.
        chamber_min_distance_gap=1.0,
        rostral_distance_window=(2.0, 3.1),
        caudal_distance_window=(4.1, 5.7),
        eyes_area_ratio_max=1.5,
        eye_separation_over_sqrt_body_area_range=(0.18, 0.34),
    ),
}


def prompt_recipe(recipe_id: str) -> PromptRecipe:
    """The recipe named ``recipe_id``, or ``UnknownPromptRecipe``."""

    try:
        return PROMPT_RECIPE_DEFINITIONS[str(recipe_id)]
    except KeyError:
        raise UnknownPromptRecipe(
            f"unknown prompt recipe {recipe_id!r}; known: {sorted(PROMPT_RECIPE_DEFINITIONS)}"
        ) from None


def effective_inference_parameters(
    recipe_id: str,
    *,
    score_threshold: float | None = None,
    part_outside_body_max_fraction: float | None = None,
) -> dict[str, float]:
    """The recipe's defaults with any explicit value in their place."""

    recipe = prompt_recipe(recipe_id)
    return {
        "score_threshold": float(
            recipe.default_score_threshold if score_threshold is None else score_threshold
        ),
        "part_outside_body_max_fraction": float(
            recipe.default_part_outside_body_max_fraction
            if part_outside_body_max_fraction is None
            else part_outside_body_max_fraction
        ),
    }


class SeedRuleParameterError(ValueError):
    """Seed rule parameters that the recipe does not have or that contradict each other."""


def effective_seed_rule_parameters(
    recipe_id: str, overrides: Mapping[str, Any] | None = None
) -> dict[str, float]:
    """The recipe's default seed rule parameters with any given value in their place, checked.

    Empty for a recipe of the left/right layout, which has none (any override
    is refused). Refused: a name the recipe does not have, a value that is
    not a finite number, a window or range whose minimum is not below its
    maximum, rostral and caudal windows that overlap or touch, a negative
    distance or gap, an area ratio limit below 1, a separation minimum that
    is not positive.
    """

    recipe = prompt_recipe(recipe_id)
    parameters = recipe.seed_rule_parameters()
    overrides = dict(overrides or {})
    if not parameters:
        if overrides:
            raise SeedRuleParameterError(
                f"recipe {recipe.recipe_id!r} has no seed rule parameters; got {sorted(overrides)}")
        return {}
    unknown = sorted(set(overrides) - set(parameters))
    if unknown:
        raise SeedRuleParameterError(
            f"recipe {recipe.recipe_id!r} has no seed rule parameter {unknown}; it has {sorted(parameters)}")
    for name, value in overrides.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SeedRuleParameterError(f"seed rule parameter {name} must be a finite number; got {value!r}")
        parameters[name] = float(value)
    p = parameters
    problems = [message for wrong, message in (
        (p["rostral_distance_min"] < 0.0, "rostral_distance_min must not be negative"),
        (not p["rostral_distance_min"] < p["rostral_distance_max"],
         "the rostral window needs rostral_distance_min < rostral_distance_max"),
        (not p["caudal_distance_min"] < p["caudal_distance_max"],
         "the caudal window needs caudal_distance_min < caudal_distance_max"),
        (not p["rostral_distance_max"] < p["caudal_distance_min"],
         "the rostral and caudal windows overlap (rostral_distance_max must be below caudal_distance_min)"),
        (p["chamber_min_distance_gap"] < 0.0, "chamber_min_distance_gap must not be negative"),
        (p["eyes_area_ratio_max"] < 1.0, "eyes_area_ratio_max must be at least 1"),
        (not 0.0 < p["eye_separation_over_sqrt_body_area_min"] < p["eye_separation_over_sqrt_body_area_max"],
         "the eye separation range needs 0 < eye_separation_over_sqrt_body_area_min < "
         "eye_separation_over_sqrt_body_area_max"),
    ) if wrong]
    if problems:
        raise SeedRuleParameterError(f"seed rule parameters {parameters}: " + "; ".join(problems))
    return parameters


def seed_rule_parameters_json(parameters: Mapping[str, float]) -> str:
    """Canonical JSON of a parameter set (the sealed task value; ``{}`` for left/right)."""

    import json

    return json.dumps({str(key): float(value) for key, value in parameters.items()},
                      sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_seed_rule_parameters_json(recipe_id: str, text: str) -> dict[str, float]:
    """A sealed parameter set: canonical JSON of exactly the recipe's parameters, checked."""

    import json

    try:
        document = json.loads(str(text))
    except ValueError as exc:
        raise SeedRuleParameterError(f"seed rule parameters are not JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise SeedRuleParameterError("seed rule parameters must be a JSON object")
    parameters = effective_seed_rule_parameters(recipe_id, document)
    if set(document) != set(parameters):
        raise SeedRuleParameterError(
            f"seed rule parameters must name exactly {sorted(parameters)}; got {sorted(document)}")
    if seed_rule_parameters_json(parameters) != str(text):
        raise SeedRuleParameterError("seed rule parameters are not canonical JSON (sorted keys, no whitespace)")
    return parameters


def same_model_inputs(first_recipe_id: str, second_recipe_id: str) -> bool:
    """True when the two recipes call the model with exactly the same prompts."""

    return prompt_recipe(first_recipe_id).prompts == prompt_recipe(second_recipe_id).prompts


__all__ = [
    "LAYOUT_EYES_ROSTRAL_CAUDAL",
    "LAYOUT_LEFT_RIGHT",
    "PART_OUTSIDE_BODY_RULE",
    "PROMPT_RECIPE_DEFINITIONS",
    "PromptRecipe",
    "SeedRuleParameterError",
    "UnknownPromptRecipe",
    "effective_inference_parameters",
    "effective_seed_rule_parameters",
    "parse_seed_rule_parameters_json",
    "prompt_recipe",
    "same_model_inputs",
    "seed_rule_parameters_json",
]
