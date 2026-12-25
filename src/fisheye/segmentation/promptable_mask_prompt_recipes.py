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

Two recipes with the same prompts are the same model inputs with different
post-processing (``same_model_inputs``): a model registered for one may seed
with the other when the sealing command is told so, and both ids are sealed.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    # instances are refused when their d differ by less than the second; a
    # single instance is rostral when its d is below the third.
    swim_bladders_overlap_max_iou: float | None = None
    chamber_min_distance_gap: float | None = None
    single_chamber_split_distance: float | None = None

    def __post_init__(self) -> None:
        heading = (self.heading_min_separation_ratio, self.eye_axis_max_deviation_deg,
                   self.heading_min_body_lead)
        chambers = (self.swim_bladders_overlap_max_iou, self.chamber_min_distance_gap,
                    self.single_chamber_split_distance)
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
            "eyes_both": "union_of_exactly_two_eye_instances_inside_the_body_with_iou_at_most_eyes_overlap_max_iou",
            "eyes_overlap_max_iou": float(self.eyes_overlap_max_iou),
            "eye_sides": "not_assigned",
            "swim_bladder_instances": "at_most_two_inside_the_body",
            "swim_bladders_overlap_max_iou": float(self.swim_bladders_overlap_max_iou),
            "chamber_reference": "eyes_both_valid_midpoint_of_the_two_eye_instance_centroids",
            "chamber_distance": (
                "distance_from_eye_midpoint_to_instance_centroid_over_distance_between_eye_centroids"),
            "two_instances": "nearer_is_rostral_farther_is_caudal",
            "chamber_min_distance_gap": float(self.chamber_min_distance_gap),
            "one_instance": "rostral_if_distance_below_split_else_caudal_other_chamber_empty_not_valid",
            "single_chamber_split_distance": float(self.single_chamber_split_distance),
            "without_valid_eyes_both": "no_chamber_seeded_no_body_centroid_fallback",
            "contours": "none",
            "eye_geometry": "none",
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
        # Fitted to ONE recording of ONE fish with no ground truth (236 crops,
        # 2026-12-25): the nearer instance sat at d 2.49-2.71 and the farther
        # at 4.68-5.13 (5th-95th percentile). The split is between the two
        # ranges and the gap is well under their separation (about 2). Both
        # must be re-measured on the first real store; a change is a new recipe.
        chamber_min_distance_gap=1.0,
        single_chamber_split_distance=3.7,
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


def same_model_inputs(first_recipe_id: str, second_recipe_id: str) -> bool:
    """True when the two recipes call the model with exactly the same prompts."""

    return prompt_recipe(first_recipe_id).prompts == prompt_recipe(second_recipe_id).prompts


__all__ = [
    "LAYOUT_EYES_ROSTRAL_CAUDAL",
    "LAYOUT_LEFT_RIGHT",
    "PART_OUTSIDE_BODY_RULE",
    "PROMPT_RECIPE_DEFINITIONS",
    "PromptRecipe",
    "UnknownPromptRecipe",
    "effective_inference_parameters",
    "prompt_recipe",
    "same_model_inputs",
]
