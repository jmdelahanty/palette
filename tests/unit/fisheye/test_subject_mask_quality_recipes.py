"""Subject-mask quality recipe registry (profile identity lookup)."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from fisheye.shared.zarr import subject_mask_quality_recipes as recipes_mod
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    validate_subject_mask_quality_partition_assembly,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_V1_LR_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_QUALITY_PROFILE_VERSION,
    SubjectV1LrObservationQualityPolicy,
    compute_subject_mask_quality_block,
    quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY,
    SUBJECT_MASK_QUALITY_RECIPES,
    SUBJECT_V1_LR_QUALITY_RECIPE,
    default_subject_mask_quality_recipe,
    require_persisted_quality_recipe,
    resolve_subject_mask_quality_recipe,
    subject_mask_quality_recipe_for_policy,
)

FROZEN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "subject_mask_quality_preservation"
)


def test_default_recipe_is_the_existing_profile_unchanged() -> None:
    recipe = default_subject_mask_quality_recipe()
    policy = recipe.default_policy()

    assert SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY == (
        "subject_v1_lr_observation_local",
        1,
    )
    assert SUBJECT_V1_LR_QUALITY_PROFILE_VERSION == 1
    assert recipe is SUBJECT_V1_LR_QUALITY_RECIPE
    assert recipe.key == (SUBJECT_V1_LR_QUALITY_PROFILE_ID, 1)
    assert recipe.compute_block is compute_subject_mask_quality_block
    assert recipe.persisted_publication_supported
    assert recipe.required_extra_inputs == ()
    assert policy == SubjectV1LrObservationQualityPolicy()
    assert (
        recipe.profile(policy).as_manifest()
        == quality_profile_for_policy(policy).as_manifest()
    )


def test_registry_lookup_is_keyed_by_exact_profile_identity() -> None:
    assert (
        resolve_subject_mask_quality_recipe(SUBJECT_V1_LR_QUALITY_PROFILE_ID, 1)
        is SUBJECT_V1_LR_QUALITY_RECIPE
    )
    for profile_id, version in (
        (SUBJECT_V1_LR_QUALITY_PROFILE_ID, 2),
        ("subject_v1_lr_unknown", 1),
        (SUBJECT_V1_LR_QUALITY_PROFILE_ID, True),
        (SUBJECT_V1_LR_QUALITY_PROFILE_ID, "1"),
    ):
        with pytest.raises(ValueError):
            resolve_subject_mask_quality_recipe(profile_id, version)
    for key, recipe in SUBJECT_MASK_QUALITY_RECIPES.items():
        assert recipe.key == key
        assert recipe.profile(recipe.default_policy()).profile_id == key[0]
        assert recipe.profile(recipe.default_policy()).profile_version == key[1]
        assert subject_mask_quality_recipe_for_policy(recipe.default_policy()) is (
            recipe
        )


def test_recipe_refuses_a_policy_of_another_family() -> None:
    with pytest.raises(ValueError, match="one registered recipe"):
        subject_mask_quality_recipe_for_policy(object())
    with pytest.raises(ValueError, match="does not belong"):
        SUBJECT_V1_LR_QUALITY_RECIPE.profile(object())


def test_recipe_needing_an_extra_source_is_refused_by_persisted_paths() -> None:
    needs_raw = replace(
        SUBJECT_V1_LR_QUALITY_RECIPE, required_extra_inputs=("extra_source",)
    )

    assert not needs_raw.persisted_publication_supported
    with pytest.raises(ValueError, match="do not yet bind"):
        require_persisted_quality_recipe(needs_raw)


def test_unregistered_profile_identity_is_refused_with_existing_messages() -> None:
    manifest = json.loads(
        (FROZEN_DIR / "quality_run_manifest_v3.json").read_text(encoding="utf-8")
    )
    assembly = copy.deepcopy(manifest["payload"]["write_receipt"]["worker_assembly"])
    validate_subject_mask_quality_partition_assembly(assembly, n_rois=4)

    assembly["payload"]["quality_profile"]["profile_version"] = 2
    assembly["payload_digest"] = canonical_json_sha256(assembly["payload"])
    with pytest.raises(ValueError, match="Quality partition assembly is incomplete."):
        validate_subject_mask_quality_partition_assembly(assembly, n_rois=4)

    tampered = copy.deepcopy(manifest)
    profile = tampered["payload"]["logical_schema"]["profile"]
    profile["profile_version"] = 2
    profile["profile_digest"] = canonical_json_sha256(
        {key: value for key, value in profile.items() if key != "profile_digest"}
    )
    tampered["payload_digest"] = canonical_json_sha256(tampered["payload"])
    assert "subject-mask quality profile differs from policy builder" in (
        validate_subject_mask_quality_run_manifest(tampered)
    )


def test_registry_is_read_only() -> None:
    with pytest.raises(TypeError):
        recipes_mod.SUBJECT_MASK_QUALITY_RECIPES[("x", 1)] = (  # type: ignore[index]
            SUBJECT_V1_LR_QUALITY_RECIPE
        )
