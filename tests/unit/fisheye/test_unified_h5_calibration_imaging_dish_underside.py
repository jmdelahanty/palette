"""Calibration imaging v1, the dish case: a screen carried by the dish's own frosted underside.

agent-contracts #154 (merged ``2200fe28``) adds the z_eff formula case
``citrus.z_eff.paraxial_flat_layers.dish_underside.v1`` and the
imaging_configuration case ``screen_carried_by = dish`` (rules R2b, X3b), with
the Citrus ``0deb1c1`` fixture vendored byte for byte as
``tests/fixtures/citrus_calibration_imaging_v1_0deb1c1/``. The fixture is
synthetic and fish-free, written on the omnifin0 rig.yml rev 19 draft and the
palm2_frosted draft part; never for intake.

The dish_insert and rig-layer cases are unchanged; their tests, and the
helpers used here, are in ``test_unified_h5_calibration_imaging_v1.py``.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from fisheye.shared.unified_h5 import z_eff as z_eff_module
from fisheye.shared.unified_h5.imaging_configuration import GROUP as IC
from fisheye.shared.unified_h5.z_eff import DISH_INSERT, DISH_UNDERSIDE, GROUP as ZE, HUNG_DISH
from tests.unit.fisheye.test_unified_h5_calibration_imaging_v1 import (
    BOTH_FLAGS,
    CONTRACT,
    DISH,
    FROSTED,
    FROSTED_FIXTURES,
    GCUP,
    V5,
    _flags,
    _recording,
    _refuses,
    _release,
    _s,
    _sha256,
)

SPEC = CONTRACT["fixtures"]["dish_underside"]
P = "imaging_configuration"


def test_the_fixture_is_the_published_bytes():
    assert SPEC["directory"].endswith("/citrus_0deb1c1")
    for name, digest in SPEC["files"].items():
        assert _sha256(FROSTED_FIXTURES / name) == digest, name
    for line in (FROSTED_FIXTURES / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        assert SPEC["files"][name.removeprefix("./")] == "sha256:" + digest


def test_the_fixture_is_admitted_with_both_flags(tmp_path):
    expected = SPEC["expected"][FROSTED]
    assert expected == {"case": "dish_underside", "admitted": True, "admission_flags": BOTH_FLAGS}
    assert _flags(_recording(tmp_path, FROSTED)) == BOTH_FLAGS


def test_the_dish_underside_value_is_recomputed(tmp_path):
    path = _recording(tmp_path, FROSTED)
    with h5py.File(path, "r") as h5:
        record = z_eff_module.check_z_eff(h5, V5)
        ic = h5[IC].attrs
        assert ic["screen_carried_by"] == "dish" and ic["dish_screen_face"] == "underside"
    values = record.values
    assert record.formula_id == DISH_UNDERSIDE
    assert values["geometric_eye_to_image_mm"] == 3.0 + 1.4
    water, acrylic = values["refractive_index_water"], values["refractive_index_acrylic"]
    assert record.z_eff_mm == float(np.float32(1.4 + ((water / acrylic) * 3.0))) == 4.083892345428467


def test_the_other_cases_are_unchanged(tmp_path):
    assert _flags(_recording(tmp_path / "gcup", GCUP)) == []
    assert _flags(_recording(tmp_path / "dish", DISH)) == BOTH_FLAGS


def _z(z, name, value):
    z.create(name, value, dtype="<f8")


Z_EFF_REFUSALS = [
    ("z_eff_attribute_set_not_closed", lambda z, i, h: z.__delitem__("dish_part_id")),
    ("z_eff_attribute_set_not_closed", lambda z, i, h: _z(z, "insert_thickness_mm", 0.06)),
    ("z_eff_attribute_set_not_closed", lambda z, i, h: _z(z, "water_under_dish_mm", 1.0)),
    ("z_eff_fixed_string:formula_case", lambda z, i, h: _s(z, "formula_case", "dish_insert")),
    ("z_eff_fixed_string:screen_height_above_reference_mm_source",
     lambda z, i, h: _s(z, "screen_height_above_reference_mm_source",
                        "derived:seat+dish base_thickness+insert thickness")),
    ("z_eff_sha256_form:dish_part_file_sha256", lambda z, i, h: _s(z, "dish_part_file_sha256", "sha256:abc")),
    ("z_eff_attribute_value:rig_geometry_revision",
     lambda z, i, h: z.create("rig_geometry_revision", 0, dtype="<i4")),
    ("z_eff_dish_underside_inputs_invalid", lambda z, i, h: _z(z, "dish_base_thickness_mm", 0.0)),
    ("z_eff_dish_underside_inputs_invalid", lambda z, i, h: _z(z, "eye_height_above_floor_mm", -0.1)),
    ("z_eff_dish_underside_inputs_invalid", lambda z, i, h: _z(z, "refractive_index_acrylic", 0.0)),
    ("z_eff_dish_underside_geometric_not_derived", lambda z, i, h: _z(z, "geometric_eye_to_image_mm", 4.40001)),
    # The previous float32 below the recomputed value: one ulp is refused.
    ("z_eff_dish_underside_value_not_recomputed",
     lambda z, i, h: _z(z, "z_eff_mm", float(np.nextafter(np.float32(4.083892345428467), np.float32(0))))),
    # A dish_insert-style value (the float32 of the geometric distance) is refused.
    ("z_eff_dish_underside_value_not_recomputed", lambda z, i, h: _z(z, "z_eff_mm", float(np.float32(4.4)))),
    ("z_eff_formula_unknown", lambda z, i, h: _s(z, "formula_id", "citrus.z_eff.paraxial_flat_layers.dish_underside.v2")),
    (f"{P}_group_missing", lambda z, i, h: h.__delitem__(IC)),
]


@pytest.mark.parametrize("code,change", Z_EFF_REFUSALS, ids=[f"{c}-{n}" for n, (c, _) in enumerate(Z_EFF_REFUSALS)])
def test_z_eff_refusals(tmp_path, code, change):
    _refuses(_recording(tmp_path, FROSTED, change=change), code)


def test_the_recomputed_value_must_also_match_the_arena_config(tmp_path):
    """The pairing revision 4 equalities bind the dish case too."""

    path = _recording(tmp_path, FROSTED, config={"calculated_z_eff_mm": 4.4})
    _refuses(path, "z_eff_arena_config_mismatch:calculated_z_eff_mm")


IC_REFUSALS = [
    # Presence: dish, declared_screen and dish_borne.
    (FROSTED, f"{P}_attribute_set_not_closed", lambda z, i, h: i.__delitem__("dish_screen_face")),
    (FROSTED, f"{P}_attribute_set_not_closed", lambda z, i, h: i.__delitem__("screen_height_above_reference_mm")),
    (FROSTED, f"{P}_attribute_set_not_closed", lambda z, i, h: i.__delitem__("dish_instance_check")),
    (FROSTED, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "layers_from", "media_stack")),
    (FROSTED, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "screen_part_id", "x")),
    (FROSTED, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "screen_layer_id", "x")),
    (DISH, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "dish_screen_face", "underside")),
    (DISH, f"{P}_attribute_set_not_closed", lambda z, i, h: i.create("screen_height_above_reference_mm", 2.71)),
    (GCUP, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "dish_screen_face", "underside")),
    (FROSTED, f"{P}_attribute_type:dish_screen_face", lambda z, i, h: i.create("dish_screen_face", 1, dtype="<i4")),
    # R2b.
    (FROSTED, f"{P}_case_mismatch", lambda z, i, h: _s(i, "dish_screen_face", "top")),
    (FROSTED, f"{P}_case_mismatch", lambda z, i, h: _s(i, "screen_height_source", "derived")),
    (FROSTED, f"{P}_case_mismatch", lambda z, i, h: _s(i, "placement_check", "not_applicable_located_by_seat")),
    (FROSTED, f"{P}_case_mismatch", lambda z, i, h: _s(i, "dish_instance_check", "done")),
    (FROSTED, f"{P}_case_mismatch", lambda z, i, h: i.create("screen_height_above_reference_mm", -0.34)),
    # R3: matched only.
    (FROSTED, f"{P}_release_inconsistent", lambda z, i, h: i.create("release_screen_height_mm", 0.0)),
    (FROSTED, f"{P}_release_inconsistent", lambda z, i, h: i.create("release_configuration_inferred", 1, dtype="<i4")),
    # X1.
    (FROSTED, f"{P}_z_eff_mismatch:citrus_z_eff_formula", lambda z, i, h: _s(i, "citrus_z_eff_formula", DISH_INSERT)),
    (DISH, f"{P}_z_eff_mismatch:citrus_z_eff_formula", lambda z, i, h: _s(i, "citrus_z_eff_formula", DISH_UNDERSIDE)),
    # X2.
    (FROSTED, f"{P}_z_eff_mismatch:dish_part_id", lambda z, i, h: _s(i, "dish_part_id", "tank.fish_imaging.palm2")),
    (FROSTED, f"{P}_z_eff_mismatch:dish_part_file_sha256",
     lambda z, i, h: _s(i, "dish_part_file_sha256", "sha256:" + "0" * 64)),
    (FROSTED, f"{P}_z_eff_mismatch:screen_height_mm",
     lambda z, i, h: (i.create("screen_height_mm", -0.3), i.create("screen_height_above_reference_mm", -0.3))),
    # X3b: exact, no tolerance.
    (FROSTED, f"{P}_screen_height_mismatch",
     lambda z, i, h: i.create("seat_height_above_reference_mm", float(np.nextafter(-0.35, 0.0)))),
    (FROSTED, f"{P}_screen_height_mismatch", lambda z, i, h: i.create("seat_height_above_reference_mm", -3.35)),
]


@pytest.mark.parametrize(
    "fixture,code,change", IC_REFUSALS, ids=[f"{c}-{f[:4]}-{n}" for n, (f, c, _) in enumerate(IC_REFUSALS)]
)
def test_imaging_configuration_refusals(tmp_path, fixture, code, change):
    _refuses(_recording(tmp_path, fixture, change=change), code)


def test_a_hung_dish_record_cannot_carry_a_dish_configuration(tmp_path):
    """X1 binds both ways: the dish case goes only with the dish_underside formula."""

    def change(z, i, h):
        _s(i, "citrus_z_eff_formula", HUNG_DISH)

    _refuses(_recording(tmp_path, FROSTED, change=change), f"{P}_z_eff_mismatch:citrus_z_eff_formula")


@pytest.mark.parametrize(
    "match,present",
    [("no_release_rig_layer_allowed", 0), ("unkeyed_release_rig_layer_allowed", 1)],
)
def test_the_rig_layer_branches_are_refused_for_dish(tmp_path, match, present):
    _refuses(_recording(tmp_path, FROSTED, change=_release(match, present)), f"{P}_release_inconsistent")


def test_a_run_plan_selection_is_admitted(tmp_path):
    path = _recording(
        tmp_path,
        FROSTED,
        change=lambda z, i, h: _s(i, "selection_source", "run_plan_declaration"),
        config={"imaging_configuration_selection_source": "run_plan_declaration"},
    )
    assert _flags(path) == BOTH_FLAGS


def test_the_arena_config_must_name_the_frosted_configuration(tmp_path):
    path = _recording(tmp_path, FROSTED, config={"imaging_configuration_id": "gel_in_dish_on_solid_shelf"})
    _refuses(path, f"{P}_arena_config_mismatch:imaging_configuration_id")


def test_the_z_eff_group_is_required_beside_a_dish_configuration(tmp_path):
    _refuses(_recording(tmp_path, FROSTED, change=lambda z, i, h: h.__delitem__(ZE)), f"{P}_without_z_eff")
