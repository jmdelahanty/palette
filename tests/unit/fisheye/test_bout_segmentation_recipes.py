"""Named bout-segmentation recipes: identity, registry and drift guards."""

from __future__ import annotations

import dataclasses
import importlib
import os
from pathlib import Path
import sys

import pytest

from fisheye.analysis import bout_segmentation_recipes as recipes
from fisheye.analysis import detect_bouts_multi_level as bout_writer
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256


def test_registry_holds_both_families_under_their_own_ids() -> None:
    registered = recipes.REGISTERED_BOUT_SEGMENTATION_RECIPES
    assert sorted(registered) == [
        "megabouts_trajectory_prominence_0p1.v1",
        "megabouts_trajectory_segmentation.v1",
        "palette_speed_peak_event.v1",
    ]
    for recipe_id, recipe in registered.items():
        assert recipe.recipe_id == recipe_id
        assert recipes.registered_bout_segmentation_recipe(recipe_id) is recipe
        record = recipe.record()
        assert record["recipe_id"] == recipe_id
        assert record["family"] == recipe.family
        assert record["schema_id"] == recipes.BOUT_SEGMENTATION_RECIPE_SCHEMA_ID
        assert recipe.digest == canonical_json_sha256(record)
    assert len({recipe.digest for recipe in registered.values()}) == 3
    assert {recipe.family for recipe in registered.values()} == {
        recipes.SPEED_PEAK_EVENT_FAMILY,
        recipes.MEGABOUTS_TRAJECTORY_FAMILY,
    }


@pytest.mark.parametrize("recipe_id", ["latest", "", None, "peak_event", 3])
def test_unknown_recipe_ids_are_refused(recipe_id: object) -> None:
    with pytest.raises(ValueError, match="Unknown bout-segmentation recipe"):
        recipes.registered_bout_segmentation_recipe(recipe_id)  # type: ignore[arg-type]


def test_persisted_recipe_digests_are_pinned() -> None:
    # A run stores these digests.  A change here is a change of recipe and
    # needs a new recipe id, not an edit of v1.
    assert {
        recipe_id: recipe.digest
        for recipe_id, recipe in recipes.REGISTERED_BOUT_SEGMENTATION_RECIPES.items()
    } == {
        "palette_speed_peak_event.v1": _PINNED["palette_speed_peak_event.v1"],
        "megabouts_trajectory_segmentation.v1": _PINNED[
            "megabouts_trajectory_segmentation.v1"
        ],
        "megabouts_trajectory_prominence_0p1.v1": _PINNED[
            "megabouts_trajectory_prominence_0p1.v1"
        ],
    }


def _flat(record: dict[str, object], prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in record.items():
        if isinstance(value, dict):
            flat.update(_flat(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def test_prominence_0p1_recipe_is_v1_with_one_value_changed_and_says_so() -> None:
    base = recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1
    lowered = recipes.MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1
    assert lowered.family == base.family and lowered.method == base.method
    base_record, lowered_record = _flat(base.record()), _flat(lowered.record())
    assert base_record.keys() == lowered_record.keys()
    assert {
        key: (base_record[key], lowered_record[key])
        for key in base_record
        if base_record[key] != lowered_record[key]
    } == {
        "recipe_id": (
            "megabouts_trajectory_segmentation.v1",
            "megabouts_trajectory_prominence_0p1.v1",
        ),
        "segmentation.peak_prominence": (0.4, 0.1),
        "frame_rate_tuning": (
            "none_package_defaults",
            "peak_prominence_0p1_instead_of_package_default_0p4_"
            "chosen_on_one_30_fps_recording",
        ),
    }
    # Whole-frame windows do not depend on the prominence.
    for fps in (30, 100, 700):
        assert lowered.resolved_frames(fps) == base.resolved_frames(fps)
    # The recipe a Megabouts run uses when none is named is still v1.
    assert recipes.MEGABOUTS_TRAJECTORY_RECIPE_ID == base.recipe_id


def test_megabouts_recipes_name_the_megabouts_they_mean() -> None:
    for recipe in (
        recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1,
        recipes.MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1,
    ):
        upstream = recipe.record()["upstream"]
        assert upstream["package_version"] == "0.1.2" == recipe.megabouts_version
        assert upstream["source_sha256"] == recipe.megabouts_source_sha256
        assert upstream["source_files"] == list(recipes.MEGABOUTS_TRAJECTORY_SOURCE_FILES)
        # Another Megabouts under the same values is another recipe.
        assert dataclasses.replace(recipe, megabouts_version="0.3.0").digest != recipe.digest
        assert dataclasses.replace(recipe, megabouts_source_sha256="0" * 64).digest != recipe.digest
    for bad in ("", "0" * 63, "G" * 64, None):
        with pytest.raises(ValueError, match="megabouts_source_sha256"):
            dataclasses.replace(recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1, megabouts_source_sha256=bad)
    with pytest.raises(ValueError, match="megabouts_version"):
        dataclasses.replace(recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1, megabouts_version="")


def test_identity_block_names_the_recipe_and_carries_its_whole_record() -> None:
    recipe = recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1
    identity = recipes.bout_segmentation_recipe_identity(recipe)
    assert identity == {
        "recipe_id": recipe.recipe_id,
        "recipe_sha256": recipe.digest,
        "record": recipe.record(),
    }


def test_a_changed_value_changes_the_digest_and_keeps_the_registry_untouched() -> None:
    base = recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1
    changed = dataclasses.replace(base, peak_prominence=0.2)
    assert changed.digest != base.digest
    assert recipes.registered_bout_segmentation_recipe(base.recipe_id) is base
    speed = recipes.SPEED_PEAK_EVENT_RECIPE_V1
    assert dataclasses.replace(speed, exponential_tau_s=0.25).digest != speed.digest


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"recipe_id": ""}, "recipe_id"),
        ({"peak_percentage": 1.0}, "peak_percentage"),
        ({"peak_prominence": 0.0}, "peak_prominence"),
        ({"bout_duration_ms": -1.0}, "bout_duration_ms"),
        ({"lag_kinematic_activity_ms": True}, "lag_kinematic_activity_ms"),
        ({"frame_rate_tuning": ""}, "frame_rate_tuning"),
        ({"frame_rate_tuning": None}, "frame_rate_tuning"),
    ],
)
def test_megabouts_recipe_refuses_unusable_values(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1, **changes)


def test_speed_recipe_equals_the_detectors_own_maintained_settings() -> None:
    # The detector owns the values; this record must not drift from them.
    recorded = bout_writer.swim_bout_recorded_settings_for_arguments(
        bout_writer.swim_bout_recipe_arguments()
    )
    not_scientific = {"gap_merge_policy_active", "layout"}
    assert {
        name: value for name, value in recorded.items() if name not in not_scientific
    } == recipes.SPEED_PEAK_EVENT_RECIPE_V1.settings()
    assert recorded["gap_merge_policy_active"] is False
    assert recipes.SPEED_PEAK_EVENT_RECIPE_V1.method == bout_writer.DEFAULT_DETECTION_METHOD


def test_megabouts_recipe_resolves_whole_frames_as_megabouts_does() -> None:
    recipe = recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1
    assert recipe.resolved_frames(30) == {
        "limit_na_frames": 3,
        "robust_diff_frames": 3,
        "lag_kinematic_activity_frames": 2,
        "min_peak_distance_frames": 6,
    }
    assert recipe.resolved_frames(100) == {
        "limit_na_frames": 10,
        "robust_diff_frames": 3,
        "lag_kinematic_activity_frames": 8,
        "min_peak_distance_frames": 20,
    }
    assert recipe.resolved_frames(700)["robust_diff_frames"] == 15
    for bad in (0, -5, 30.0, True):
        with pytest.raises(ValueError, match="positive integer"):
            recipe.resolved_frames(bad)  # type: ignore[arg-type]


def test_megabouts_recipe_equals_the_package_defaults_when_megabouts_is_present() -> None:
    # A declared dependency: missing Megabouts fails unless explicitly allowed.
    if os.environ.get("PALETTE_ALLOW_MISSING_MEGABOUTS") == "1":
        preprocessing = pytest.importorskip("megabouts.config.preprocessing_config")
        segmentation = pytest.importorskip("megabouts.config.segmentation_config")
    else:
        preprocessing = importlib.import_module("megabouts.config.preprocessing_config")
        segmentation = importlib.import_module("megabouts.config.segmentation_config")
    recipe = recipes.MEGABOUTS_TRAJECTORY_RECIPE_V1
    for fps in (30, 100, 700):
        default_pre = preprocessing.TrajPreprocessingConfig(fps=fps)
        default_seg = segmentation.TrajSegmentationConfig(fps=fps)
        for name, value in recipe.preprocessing_config_kwargs().items():
            assert getattr(default_pre, name) == value, name
        for name, value in recipe.segmentation_config_kwargs().items():
            assert getattr(default_seg, name) == value, name
        assert recipe.resolved_frames(fps) == {
            "limit_na_frames": default_pre.limit_na,
            "robust_diff_frames": default_pre.robust_diff,
            "lag_kinematic_activity_frames": default_pre.lag_kinematic_activity,
            "min_peak_distance_frames": default_seg.bout_duration,
        }
    assert recipe.frame_rate_tuning == recipes.MEGABOUTS_PACKAGE_DEFAULTS_TUNING
    # The lowered-prominence recipe departs from the package in that value only.
    lowered = recipes.MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1
    default_pre = preprocessing.TrajPreprocessingConfig(fps=30)
    default_seg = segmentation.TrajSegmentationConfig(fps=30)
    for name, value in lowered.preprocessing_config_kwargs().items():
        assert getattr(default_pre, name) == value, name
    assert {
        name: (getattr(default_seg, name), value)
        for name, value in lowered.segmentation_config_kwargs().items()
        if getattr(default_seg, name) != value
    } == {"peak_prominence": (0.4, 0.1)}


_PINNED = {
    "palette_speed_peak_event.v1": "9fea8f03d372293af2fca759c0c10c36d0bb7fae346e4344079bf70f22b814ef",
    "megabouts_trajectory_segmentation.v1": "7e6f6c3ae7e1b3459f97e06c96ffc7aa6f9b0afd71768330d5ad70d14325c19c",
    "megabouts_trajectory_prominence_0p1.v1": "6814b4b7c5edf1ff13ebf8662dcdf076ea50978e648a056f74485c06912e07ad",
}
