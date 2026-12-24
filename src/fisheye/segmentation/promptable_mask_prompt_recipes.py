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
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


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
    heading_min_separation_ratio: float
    eye_axis_max_deviation_deg: float
    heading_min_body_lead: float

    def eye_rule_limits(self) -> dict[str, float]:
        return {
            "eyes_overlap_max_iou": float(self.eyes_overlap_max_iou),
            "heading_min_separation_ratio": float(self.heading_min_separation_ratio),
            "eye_axis_max_deviation_deg": float(self.eye_axis_max_deviation_deg),
            "heading_min_body_lead": float(self.heading_min_body_lead),
        }

    def as_record(self) -> dict[str, object]:
        return {
            "recipe_id": self.recipe_id,
            "version": self.version,
            "prompts": [list(item) for item in self.prompts],
            "default_score_threshold": self.default_score_threshold,
            "default_part_outside_body_max_fraction": self.default_part_outside_body_max_fraction,
            "eye_rule_limits": self.eye_rule_limits(),
        }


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


__all__ = [
    "PROMPT_RECIPE_DEFINITIONS",
    "PromptRecipe",
    "UnknownPromptRecipe",
    "effective_inference_parameters",
    "prompt_recipe",
]
