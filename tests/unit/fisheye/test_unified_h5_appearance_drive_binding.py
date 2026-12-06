"""Chaser appearance-drive binding beside the authored appearance profile.

Citrus (a144868) writes ``drive_binding`` inside a chaser's trial-index
``appearance`` whenever the chaser has an appearance drive; the pinned trial
index v5 schema allows it ($defs/chaserAppearanceDriveBinding). It is outside
the profile and its digest. Admission validates it against the pinned schema
and sets it aside; any other extra key is still refused.
"""

from __future__ import annotations

import json

import h5py
import pytest

from fisheye.shared.unified_h5 import UnifiedH5ContractError
from fisheye.shared.unified_h5.appearance import (
    validate_appearance_component,
    validate_appearance_witness,
)
from tests.unit.fisheye.unified_h5_fixtures import emit_fixture

TRIAL_INDEX = "/protocol/authored/protocol_trial_index_json"

DISTANCE_BINDING = {
    "schema_id": "citrus.chaser_appearance_drive_binding",
    "schema_version": 1,
    "source": "distance_closed_v1",
    "approach_progress_policy": "monotonic_non_decreasing_v1",
    "held_target_policy": "hold_last_valid_drive_v1",
    "retreat_policy": "attained_drive_smoothstep_release_v1",
    "fallback_release_duration_s": 0.5,
    "near_distance_mm": 3.0,
}
VISUAL_ANGLE_BINDING = {
    key: value for key, value in DISTANCE_BINDING.items() if key != "near_distance_mm"
} | {"source": "visual_angle_progress_v1"}


def _with_appearance_extra(tmp_path, key, value):
    path = emit_fixture(tmp_path)
    with h5py.File(path, "r+") as source:
        trial = json.loads(source[TRIAL_INDEX][()])
        count = 0
        for step in trial["steps"]:
            for chaser in step.get("features", {}).get("chasers", []):
                if "appearance" in chaser:
                    chaser["appearance"][key] = value
                    count += 1
        assert count > 0
        source[TRIAL_INDEX][()] = json.dumps(trial, separators=(",", ":"))
    return path


def test_fixture_without_binding_still_admits(tmp_path):
    with h5py.File(emit_fixture(tmp_path), "r") as source:
        assert validate_appearance_witness(source).row_count > 0


@pytest.mark.parametrize("binding", [DISTANCE_BINDING, VISUAL_ANGLE_BINDING])
def test_valid_drive_binding_is_set_aside(tmp_path, binding):
    path = _with_appearance_extra(tmp_path, "drive_binding", binding)
    with h5py.File(emit_fixture(tmp_path / "plain"), "r") as plain:
        expected = validate_appearance_witness(plain)
    with h5py.File(path, "r") as source:
        assert validate_appearance_witness(source) == expected
        assert validate_appearance_component(source) == expected


@pytest.mark.parametrize(
    "binding",
    [
        "not-an-object",
        {**DISTANCE_BINDING, "schema_id": "citrus.other"},
        {**DISTANCE_BINDING, "schema_version": 2},
        {**DISTANCE_BINDING, "source": "unknown_v1"},
        {**DISTANCE_BINDING, "fallback_release_duration_s": 0.0},
        {**DISTANCE_BINDING, "near_distance_mm": -1.0},
        {**DISTANCE_BINDING, "extra": 1},
        {k: v for k, v in DISTANCE_BINDING.items() if k != "near_distance_mm"},
        {k: v for k, v in DISTANCE_BINDING.items() if k != "retreat_policy"},
        {**VISUAL_ANGLE_BINDING, "near_distance_mm": 3.0},
    ],
)
def test_malformed_drive_binding_refused(tmp_path, binding):
    path = _with_appearance_extra(tmp_path, "drive_binding", binding)
    with h5py.File(path, "r") as source, pytest.raises(
        UnifiedH5ContractError, match="appearance_drive_binding_schema"
    ):
        validate_appearance_witness(source)


def test_other_extra_appearance_key_still_refused(tmp_path):
    path = _with_appearance_extra(tmp_path, "unexpected_field", 1)
    with h5py.File(path, "r") as source, pytest.raises(
        UnifiedH5ContractError, match="closed_fields_mismatch:authored_appearance"
    ):
        validate_appearance_witness(source)
