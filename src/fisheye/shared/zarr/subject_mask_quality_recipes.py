"""Registry of subject-mask quality recipes keyed by profile identity.

A quality recipe is the digest-bound pair the quality stage already persists
(one :class:`SubjectMaskQualityProfile` plus its policy) together with the
pure block kernel that produces values for that profile.  The registry is
keyed by ``(profile_id, profile_version)`` so a second recipe can coexist with
``subject_v1_lr_observation_local`` version 1 without changing that recipe's
bytes.

A recipe that declares ``required_extra_inputs`` (for example raw network
foreground) is admitted by the persisted partition, manifest and publication
paths only when the caller binds exactly that extra source; each such source
is recorded under its own explicitly versioned grammar (quality run manifest
v4, partition receipt and assembly v3 for the raw ``eyes_union`` source).
Recipes needing nothing extra keep the existing grammar byte for byte.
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
from fisheye.shared.zarr.subject_mask_quality_body_containment import (
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION,
    SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION,
    SubjectV1LrBodyContainmentQualityPolicy,
    SubjectV1LrBodyContainmentV2QualityPolicy,
    body_containment_quality_profile_for_policy,
    body_containment_v2_quality_profile_for_policy,
    compute_subject_mask_body_containment_quality_block,
    compute_subject_mask_body_containment_v2_quality_block,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_VERSION,
    SubjectV1LrEyePairConnectivityQualityPolicy,
    compute_subject_mask_eye_pair_connectivity_quality_block,
    eye_pair_connectivity_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    RAW_EYES_UNION_CHANNEL,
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

# Reads only the stored refined masks, so it persists through the existing
# non-raw-bound grammar (quality manifest v2/v3, partition receipt v2).
SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE = SubjectMaskQualityRecipe(
    profile_id=SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID,
    profile_version=SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_VERSION,
    policy_type=SubjectV1LrEyePairConnectivityQualityPolicy,
    profile_for_policy=eye_pair_connectivity_quality_profile_for_policy,
    compute_block=compute_subject_mask_eye_pair_connectivity_quality_block,
)

# Wraps the eye-pair connectivity recipe and adds a subject_body verdict read
# from the stored masks alone; persists through the same non-raw-bound grammar.
SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_RECIPE = SubjectMaskQualityRecipe(
    profile_id=SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
    profile_version=SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION,
    policy_type=SubjectV1LrBodyContainmentQualityPolicy,
    profile_for_policy=body_containment_quality_profile_for_policy,
    compute_block=compute_subject_mask_body_containment_quality_block,
)

# Version 2 of the same profile id: the body is proposed unusable only when
# at least two present organs agree it misses them; the judged marker is the
# validity column of observation metric 9.  Same non-raw-bound grammar.
SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_RECIPE = SubjectMaskQualityRecipe(
    profile_id=SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
    profile_version=SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION,
    policy_type=SubjectV1LrBodyContainmentV2QualityPolicy,
    profile_for_policy=body_containment_v2_quality_profile_for_policy,
    compute_block=compute_subject_mask_body_containment_v2_quality_block,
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
            SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE,
            SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_RECIPE,
            SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_RECIPE,
        )
    }
)

# The version a recipe NAME (profile id) resolves to when no version is
# given, for profile ids with more than one registered version.  Before
# version 2 existed the body-containment name could only mean version 1, so
# it keeps meaning version 1: existing job scripts and planners that pass
# only the name are unchanged.  A later version is selected explicitly
# (``--quality-recipe-version``).  A profile id with several versions and no
# entry here is refused by name.
SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS: Mapping[str, int] = MappingProxyType(
    {
        SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID: (
            SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION
        ),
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


# Extra inputs the persisted quality grammar can bind, each under its own
# explicitly versioned manifest, partition-receipt and assembly grammar.
SUBJECT_MASK_QUALITY_PERSISTED_EXTRA_INPUTS = frozenset(
    {RAW_EYES_UNION_FOREGROUND_INPUT}
)
# The raw member channel each persisted raw extra input reads.  A persisted
# raw-source binding is valid only for the channel its recipe's input names.
SUBJECT_MASK_QUALITY_EXTRA_INPUT_RAW_CHANNELS: Mapping[str, str] = MappingProxyType(
    {RAW_EYES_UNION_FOREGROUND_INPUT: RAW_EYES_UNION_CHANNEL}
)


def subject_mask_quality_recipe_raw_channel(recipe: SubjectMaskQualityRecipe) -> str:
    """Return the one raw member channel a raw-reading recipe requires."""

    channels = {
        SUBJECT_MASK_QUALITY_EXTRA_INPUT_RAW_CHANNELS[name]
        for name in recipe.required_extra_inputs
        if name in SUBJECT_MASK_QUALITY_EXTRA_INPUT_RAW_CHANNELS
    }
    if len(channels) != 1:
        raise ValueError(
            f"Subject-mask quality recipe {recipe.profile_id!r} version "
            f"{recipe.profile_version} does not read exactly one raw channel."
        )
    return next(iter(channels))


def require_persisted_quality_recipe(
    recipe: SubjectMaskQualityRecipe,
    *,
    bound_extra_inputs: tuple[str, ...] = (),
) -> SubjectMaskQualityRecipe:
    """Refuse a recipe unless the caller binds exactly its extra inputs.

    ``bound_extra_inputs`` names the extra sources the calling persisted path
    has bound under a versioned grammar (for example the raw member's
    ``eyes_union`` foreground).  A recipe needing nothing extra is admitted
    only when nothing extra is bound, so the existing grammar never records a
    second source it does not declare.
    """

    bound = tuple(str(value) for value in bound_extra_inputs)
    unknown = sorted(set(bound) - SUBJECT_MASK_QUALITY_PERSISTED_EXTRA_INPUTS)
    if unknown:
        raise ValueError(
            f"Persisted subject-mask quality paths cannot bind extra inputs {unknown!r}."
        )
    if set(recipe.required_extra_inputs) != set(bound):
        missing = sorted(set(recipe.required_extra_inputs) - set(bound))
        if missing:
            raise ValueError(
                f"Subject-mask quality recipe {recipe.profile_id!r} version "
                f"{recipe.profile_version} needs {missing!r}; the persisted "
                "quality manifest, partition receipt and publication do not yet "
                "bind that input on this path."
            )
        raise ValueError(
            f"Subject-mask quality recipe {recipe.profile_id!r} version "
            f"{recipe.profile_version} does not use the bound extra inputs "
            f"{sorted(set(bound) - set(recipe.required_extra_inputs))!r}."
        )
    return recipe


def subject_mask_quality_recipe_names() -> tuple[str, ...]:
    """Selectable recipe names (each registered profile id), default first."""

    default = default_subject_mask_quality_recipe().profile_id
    others = sorted(
        {recipe.profile_id for recipe in SUBJECT_MASK_QUALITY_RECIPES.values()}
        - {default}
    )
    return (default, *others)


def subject_mask_quality_recipe_by_name(name: object) -> SubjectMaskQualityRecipe:
    """Resolve one selectable recipe name to its registered recipe.

    A name with one registered version resolves to it; a name with several
    resolves to its ``SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS`` entry
    (never silently to the latest).
    """

    resolved = str(name).strip()
    matches = [
        recipe
        for recipe in SUBJECT_MASK_QUALITY_RECIPES.values()
        if recipe.profile_id == resolved
    ]
    if len(matches) > 1 and resolved in SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS:
        matches = [
            recipe
            for recipe in matches
            if recipe.profile_version
            == SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS[resolved]
        ]
    if len(matches) != 1:
        raise ValueError(
            f"Unknown subject-mask quality recipe {resolved!r}; expected one of "
            f"{list(subject_mask_quality_recipe_names())!r}."
        )
    return matches[0]


def selected_subject_mask_quality_recipe_name(name: object) -> str | None:
    """Validate an optional recipe name; the default recipe means "not given".

    Naming the default recipe explicitly must behave exactly like omitting
    the option, so it normalises to ``None``; any other registered name is
    returned as its canonical profile id.  Unknown names are refused.
    """

    if name is None:
        return None
    recipe = subject_mask_quality_recipe_by_name(name)
    if recipe is default_subject_mask_quality_recipe():
        return None
    return recipe.profile_id


__all__ = [
    "SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY",
    "SUBJECT_MASK_QUALITY_EXTRA_INPUT_RAW_CHANNELS",
    "SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS",
    "SUBJECT_MASK_QUALITY_PERSISTED_EXTRA_INPUTS",
    "SUBJECT_MASK_QUALITY_RECIPES",
    "SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_RECIPE",
    "SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_RECIPE",
    "SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE",
    "SUBJECT_V1_LR_QUALITY_RECIPE",
    "SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE",
    "SubjectMaskQualityRecipe",
    "SubjectMaskQualityRecipeKey",
    "default_subject_mask_quality_recipe",
    "require_persisted_quality_recipe",
    "resolve_subject_mask_quality_recipe",
    "selected_subject_mask_quality_recipe_name",
    "subject_mask_quality_recipe_by_name",
    "subject_mask_quality_recipe_for_policy",
    "subject_mask_quality_recipe_names",
    "subject_mask_quality_recipe_raw_channel",
]
