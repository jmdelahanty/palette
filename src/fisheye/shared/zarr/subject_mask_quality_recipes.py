"""Registry of subject-mask quality recipes keyed by profile identity.

A quality recipe is the digest-bound pair the quality stage already persists
(one :class:`SubjectMaskQualityProfile` plus its policy) together with the
pure block kernel that produces values for that profile.  The registry is
keyed by ``(profile_id, profile_version)`` so a second recipe can coexist with
``subject_v1_lr_observation_local`` version 1 without changing that recipe's
bytes.

Only recipes whose kernel needs nothing beyond the refined dense masks can be
used by the persisted partition, manifest and publication paths today.  A
recipe that declares ``required_extra_inputs`` (for example raw network
foreground) is refused there until the persisted grammar records that second
source under a new, explicitly versioned contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_V1_LR_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_QUALITY_PROFILE_VERSION,
    SubjectMaskQualityPayload,
    SubjectV1LrObservationQualityPolicy,
    compute_subject_mask_quality_block,
    quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    RAW_EYES_UNION_FOREGROUND_INPUT,
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_VERSION,
    SubjectV1LrRawAgreementQualityPolicy,
    compute_subject_mask_raw_agreement_quality_block,
    raw_agreement_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_schema import SubjectMaskQualityProfile

SubjectMaskQualityRecipeKey = tuple[str, int]


@dataclass(frozen=True)
class SubjectMaskQualityRecipe:
    """One registered profile/policy family and its pure block kernel."""

    profile_id: str
    profile_version: int
    policy_type: type
    profile_for_policy: Callable[[Any], SubjectMaskQualityProfile]
    compute_block: Callable[..., SubjectMaskQualityPayload]
    required_extra_inputs: tuple[str, ...] = ()

    @property
    def key(self) -> SubjectMaskQualityRecipeKey:
        return (self.profile_id, self.profile_version)

    @property
    def persisted_publication_supported(self) -> bool:
        """Whether today's persisted quality grammar can record this recipe."""

        return not self.required_extra_inputs

    def default_policy(self) -> Any:
        return self.policy_type()

    def profile(self, policy: Any) -> SubjectMaskQualityProfile:
        if type(policy) is not self.policy_type:
            raise ValueError(
                "Quality policy type does not belong to recipe "
                f"{self.profile_id!r} version {self.profile_version}."
            )
        profile = self.profile_for_policy(policy)
        if (profile.profile_id, profile.profile_version) != self.key:
            raise ValueError("Quality recipe built a profile with another identity.")
        return profile


SUBJECT_V1_LR_QUALITY_RECIPE = SubjectMaskQualityRecipe(
    profile_id=SUBJECT_V1_LR_QUALITY_PROFILE_ID,
    profile_version=SUBJECT_V1_LR_QUALITY_PROFILE_VERSION,
    policy_type=SubjectV1LrObservationQualityPolicy,
    profile_for_policy=quality_profile_for_policy,
    compute_block=compute_subject_mask_quality_block,
)

SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE = SubjectMaskQualityRecipe(
    profile_id=SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID,
    profile_version=SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_VERSION,
    policy_type=SubjectV1LrRawAgreementQualityPolicy,
    profile_for_policy=raw_agreement_quality_profile_for_policy,
    compute_block=compute_subject_mask_raw_agreement_quality_block,
    required_extra_inputs=(RAW_EYES_UNION_FOREGROUND_INPUT,),
)

# The recipe every persisted producer uses when none is selected.  Changing it
# would change the bytes of every default quality run.
SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY: SubjectMaskQualityRecipeKey = (
    SUBJECT_V1_LR_QUALITY_RECIPE.key
)

SUBJECT_MASK_QUALITY_RECIPES: Mapping[
    SubjectMaskQualityRecipeKey, SubjectMaskQualityRecipe
] = MappingProxyType(
    {
        recipe.key: recipe
        for recipe in (
            SUBJECT_V1_LR_QUALITY_RECIPE,
            SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE,
        )
    }
)


def resolve_subject_mask_quality_recipe(
    profile_id: object, profile_version: object
) -> SubjectMaskQualityRecipe:
    """Return the registered recipe for an exact profile identity."""

    if type(profile_id) is not str or type(profile_version) is not int:
        raise ValueError("Quality recipe identity must be (str, int).")
    recipe = SUBJECT_MASK_QUALITY_RECIPES.get((profile_id, profile_version))
    if recipe is None:
        raise ValueError(
            f"No subject-mask quality recipe is registered for {profile_id!r} "
            f"version {profile_version}."
        )
    return recipe


def subject_mask_quality_recipe_for_policy(policy: Any) -> SubjectMaskQualityRecipe:
    """Return the unique registered recipe whose policy type is ``type(policy)``."""

    matches = [
        recipe
        for recipe in SUBJECT_MASK_QUALITY_RECIPES.values()
        if type(policy) is recipe.policy_type
    ]
    if len(matches) != 1:
        raise ValueError("Quality policy does not belong to one registered recipe.")
    return matches[0]


def default_subject_mask_quality_recipe() -> SubjectMaskQualityRecipe:
    return SUBJECT_MASK_QUALITY_RECIPES[SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY]


def require_persisted_quality_recipe(
    recipe: SubjectMaskQualityRecipe,
) -> SubjectMaskQualityRecipe:
    """Refuse recipes the persisted quality grammar cannot yet record."""

    if not recipe.persisted_publication_supported:
        raise ValueError(
            f"Subject-mask quality recipe {recipe.profile_id!r} version "
            f"{recipe.profile_version} needs {list(recipe.required_extra_inputs)!r}, "
            "which the persisted quality manifest, partition receipt and "
            "publication do not yet bind."
        )
    return recipe


__all__ = [
    "SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY",
    "SUBJECT_MASK_QUALITY_RECIPES",
    "SUBJECT_V1_LR_QUALITY_RECIPE",
    "SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE",
    "SubjectMaskQualityRecipe",
    "SubjectMaskQualityRecipeKey",
    "default_subject_mask_quality_recipe",
    "require_persisted_quality_recipe",
    "resolve_subject_mask_quality_recipe",
    "subject_mask_quality_recipe_for_policy",
]
