"""Calibration imaging v1: z_eff formula cases and Citrus's imaging configuration record.

agent-contracts #150 + #151, merged ``090e2e47``; vendored as
``contracts/citrus_palette_calibration_imaging_v1.json`` with the Citrus
``8a22703`` fixtures (tree equal to ``3dbec7f``) under
``tests/fixtures/citrus_calibration_imaging_v1/``. The fixtures are synthetic
and fish-free; each holds only the two groups, in Citrus's
``/calibration_snapshot`` namespace.

The groups are grafted under ``/geometry/calibration`` beside the inputs the
pairing revision 4 equalities and rule X4 read (``arena_config_json``,
``/metadata/session``, the rig pin, chaser rows). Every refusal case of the
contract's reference checker is ported: copy, change one thing, expect one
code. The two release branches no Citrus fixture covers are built here.

The dish case (agent-contracts #154, Citrus ``0deb1c1`` fixture) is tested in
``test_unified_h5_calibration_imaging_dish_underside.py`` with these helpers.
"""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files as resource_files
from pathlib import Path
import re

import h5py
import numpy as np
import pytest

import fisheye.shared.unified_h5.admission as admission_module
from fisheye.shared.protocol_semantic_contract import (
    PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY,
    PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY,
)
from fisheye.shared.unified_h5 import UnifiedH5ContractError, validate_unified_h5_artifact
from fisheye.shared.unified_h5 import imaging_configuration as ic_module
from fisheye.shared.unified_h5 import z_eff as z_eff_module
from fisheye.shared.unified_h5.imaging_configuration import (
    ATTRIBUTES,
    FLAGS,
    GROUP as IC,
    validate_calibration_imaging,
)
from fisheye.shared.unified_h5.rig_provenance import GROUP as RIG_PIN
from fisheye.shared.unified_h5.z_eff import CASES, DISH_INSERT, DISH_UNDERSIDE, GROUP as ZE, HUNG_DISH
from tests.unit.fisheye.unified_h5_fixtures import (
    emit_fixture,
    receipt_for,
    synthetic_receipt_for_mutated_test_file,
)

CONTRACT_NAME = "citrus_palette_calibration_imaging_v1.json"
# agent-contracts #154 head 50ef6fed (DRAFT, not merged): main 6ea4561c plus the dish_underside
# case. Re-vendor from the merged commit before this branch merges.
CONTRACT_SHA256 = "83c4800fdf689eef718fd2178cba669040519c179ed49f77dcce2e350c77c613"
CONTRACT_BYTES = resource_files("fisheye.shared").joinpath("contracts", CONTRACT_NAME).read_bytes()
CONTRACT = json.loads(CONTRACT_BYTES)
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "citrus_calibration_imaging_v1"
FROSTED_FIXTURES = FIXTURES.with_name("citrus_calibration_imaging_v1_0deb1c1")
GCUP = "gel_cup_holder_palm2_unkeyed_release.h5"
DISH = "gel_in_dish_palm2_keyed_release.h5"
FROSTED = "frosted_dish_palm2_frosted_keyed_release.h5"
SOURCE_ROOT = "/calibration_snapshot"
V5 = PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY
BOTH_FLAGS = [
    "imaging_configuration_dish_instance_check_not_done",
    "imaging_configuration_placement_check_not_done",
]


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _put_str(attrs, name, value):
    attrs.create(name, value, dtype=h5py.string_dtype("utf-8"))


def _recording(
    tmp_path: Path,
    fixture: str,
    *,
    change=None,
    config: dict | None = None,
    chaser_rows: int = 2,
) -> Path:
    """A test H5: the fixture's two groups under /geometry/calibration and their context.

    The context agrees with the fixture's z_eff record: ``arena_config_json``
    (config_name, the three z_eff values, the configuration id and an empty
    selection source, read as gui), ``/metadata/session`` arena_id, the rig pin
    and float32 chaser rows. ``change(z_attrs, ic_attrs, h5)`` then applies one
    edit; ``config`` replaces fields of ``arena_config_json``.
    """

    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / fixture
    root = FROSTED_FIXTURES if fixture == FROSTED else FIXTURES
    with h5py.File(root / "attr_types" / fixture, "r") as source, h5py.File(path, "w") as h5:
        calibration = h5.create_group("/geometry/calibration")
        source.copy(source[f"{SOURCE_ROOT}/z_eff"], calibration, name="z_eff")
        source.copy(source[f"{SOURCE_ROOT}/imaging_configuration"], calibration, name="imaging_configuration")
        z_attrs = h5[ZE].attrs
        ic_attrs = h5[IC].attrs
        z = float(z_attrs["z_eff_mm"])
        arena = z_attrs["arena_id"]
        arena_config = {
            "config_name": arena,
            "calculated_z_eff_mm": z,
            "dish_config": {"optics": {"z_eff_current_mm": z, "z_eff_larvae_mm": z, "z_eff_adult_mm": 1.0}},
            "imaging_configuration_id": ic_attrs["imaging_configuration_id"],
            "imaging_configuration_selection_source": "",
        }
        arena_config.update(config or {})
        arena_config = {k: v for k, v in arena_config.items() if v is not _ABSENT}
        h5.create_dataset(
            "/geometry/calibration/arena_config_json",
            data=_json(arena_config),
            dtype=h5py.string_dtype("utf-8"),
        )
        session = h5.create_group("/metadata/session")
        _put_str(session.attrs, "arena_id", arena)
        pin = h5.create_group(RIG_PIN)
        _put_str(pin.attrs, "rig_id", z_attrs["rig_id"])
        _put_str(pin.attrs, "rig_file_sha256", z_attrs["rig_file_sha256"])
        pin.attrs.create("rig_geometry_revision", int(z_attrs["rig_geometry_revision"]), dtype="<i4")
        h5.create_dataset(
            "/components/chaser/states",
            data=np.array([(i, z) for i in range(chaser_rows)], dtype=[("i", "<i4"), ("z_eff_mm", "<f4")]),
        )
        if change is not None:
            change(h5[ZE].attrs if ZE in h5 else None, h5[IC].attrs if IC in h5 else None, h5)
    return path


_ABSENT = object()


def _flags(path: Path, policy=V5) -> list[str]:
    with h5py.File(path, "r") as h5:
        return validate_calibration_imaging(h5, policy)


def _refuses(path: Path, code: str, policy=V5) -> None:
    with pytest.raises(UnifiedH5ContractError) as caught:
        _flags(path, policy)
    assert str(caught.value) == code


# --- vendored bytes and conformance ------------------------------------------


def test_the_contract_is_the_merged_bytes():
    assert hashlib.sha256(CONTRACT_BYTES).hexdigest() == CONTRACT_SHA256
    assert CONTRACT["schema_id"] == "citrus_palette.calibration_imaging"
    assert CONTRACT["schema_version"] == 1


def test_the_fixtures_are_the_published_bytes():
    for name, digest in CONTRACT["fixtures"]["files"].items():
        assert _sha256(FIXTURES / name) == digest, name
    for line in (FIXTURES / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        assert CONTRACT["fixtures"]["files"][name.removeprefix("./")] == "sha256:" + digest


def test_the_formula_cases_are_the_contracts():
    cases = CONTRACT["z_eff"]["cases"]
    assert set(CASES) == set(cases) == {HUNG_DISH, DISH_INSERT, DISH_UNDERSIDE}
    for formula, case in CASES.items():
        spec = cases[formula]
        assert case.attributes == spec["attributes"], formula
        assert sorted(case.optional) == spec["optional"], formula
        assert case.fixed_strings == spec["fixed_strings"], formula
        assert case.case == spec["case"], formula
        assert len(case.attributes) == (23 if formula == DISH_UNDERSIDE else 25), formula
    # Pairing revision 4's names still describe the hung-dish case.
    assert z_eff_module.FORMULA_ID == HUNG_DISH
    assert z_eff_module.REQUIRED | {"rig_geometry_revision"} == set(cases[HUNG_DISH]["attributes"])


def test_the_imaging_configuration_record_is_the_contracts():
    spec = CONTRACT["imaging_configuration"]
    assert ic_module.SCHEMA_ID == spec["schema_id"]
    assert {name: (a["type"], a["presence"]) for name, a in spec["attributes"].items()} == ATTRIBUTES
    assert FLAGS == set(spec["flags"])
    assert CONTRACT["admission_result"]["field"] == "admission_flags"
    assert CONTRACT["paths"]["z_eff"] == ZE and CONTRACT["paths"]["imaging_configuration"] == IC


def test_every_contract_refusal_code_is_produced_by_palette():
    source = "\n".join(
        Path(module.__file__).read_text() for module in (z_eff_module, ic_module)
    )
    for code in CONTRACT["refusals"]:
        stem = code.split(":<name>")[0]
        if stem.startswith("imaging_configuration_"):
            stem = stem.removeprefix("imaging_configuration")
            assert re.search(r"\{(PREFIX|prefix)\}" + re.escape(stem), source), code
        else:
            assert stem in source, code


# --- the two Citrus fixtures --------------------------------------------------


@pytest.mark.parametrize("fixture", [GCUP, DISH])
def test_the_fixtures_are_admitted_with_the_expected_flags(tmp_path, fixture):
    expected = CONTRACT["fixtures"]["expected"][fixture]
    assert expected["admitted"] is True
    assert _flags(_recording(tmp_path, fixture)) == expected["admission_flags"]


def test_the_dish_insert_value_is_recomputed(tmp_path):
    path = _recording(tmp_path, DISH)
    with h5py.File(path, "r") as h5:
        record = z_eff_module.check_z_eff(h5, V5)
    assert record.formula_id == DISH_INSERT
    assert record.values["geometric_eye_to_image_mm"] == 1.4 - 0.06
    assert record.z_eff_mm == float(np.float32(1.4 - 0.06))


def test_a_hung_dish_record_without_the_group_is_unchanged(tmp_path):
    """Every recording before Citrus 3dbec7f: z_eff only, no flags."""

    path = _recording(tmp_path, GCUP, change=lambda z, i, h: h.__delitem__(IC))
    assert _flags(path) == []


def test_policies_without_z_eff_carry_neither_group(tmp_path):
    def strip(z, i, h):
        del h[ZE], h[IC]

    assert _flags(_recording(tmp_path, GCUP, change=strip), PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY) == []
    lone = _recording(tmp_path / "lone", GCUP, change=lambda z, i, h: h.__delitem__(ZE))
    _refuses(lone, "imaging_configuration_without_z_eff", PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY)
    both = _recording(tmp_path / "both", GCUP)
    _refuses(both, "z_eff_group_outside_recipe_v5", PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY)


# --- the reference checker's refusal cases, ported ---------------------------


def _s(attrs, name, value):
    _put_str(attrs, name, value)


Z_EFF_REFUSALS = [
    (DISH, "z_eff_formula_unknown", lambda z, i, h: _s(z, "formula_id", "x.v1")),
    (DISH, "z_eff_attribute_set_not_closed", lambda z, i, h: z.__delitem__("formula_id")),
    (DISH, "z_eff_attribute_type:formula_id", lambda z, i, h: z.create("formula_id", 1, dtype="i4")),
    (DISH, "z_eff_attribute_set_not_closed", lambda z, i, h: z.create("water_under_dish_mm", 1.0)),
    (DISH, "z_eff_attribute_set_not_closed", lambda z, i, h: z.__delitem__("formula_case")),
    (GCUP, "z_eff_attribute_set_not_closed", lambda z, i, h: _s(z, "formula_case", "hung_dish")),
    (DISH, "z_eff_fixed_string:formula_case", lambda z, i, h: _s(z, "formula_case", "x")),
    (DISH, "z_eff_attribute_type:insert_thickness_mm",
     lambda z, i, h: z.create("insert_thickness_mm", 0.06, dtype="f4")),
    (DISH, "z_eff_attribute_value:rig_geometry_revision",
     lambda z, i, h: z.create("rig_geometry_revision", -1, dtype="i4")),
    (DISH, "z_eff_sha256_form:insert_part_file_sha256",
     lambda z, i, h: _s(z, "insert_part_file_sha256", "sha256:abc")),
    (DISH, "z_eff_dish_insert_inputs_invalid", lambda z, i, h: z.create("insert_thickness_mm", 2.0)),
    (DISH, "z_eff_dish_insert_geometric_not_derived",
     lambda z, i, h: z.create("geometric_eye_to_image_mm", 1.34)),
    (DISH, "z_eff_dish_insert_value_not_float32_of_geometric",
     lambda z, i, h: z.create("z_eff_mm", float(np.float32(1.3)))),
    (DISH, "imaging_configuration_group_missing", lambda z, i, h: h.__delitem__(IC)),
    (GCUP, "imaging_configuration_without_z_eff", lambda z, i, h: h.__delitem__(ZE)),
    # Not in the reference set: the formula_id dispatch order and the pairing
    # revision 4 equalities, which now also bind the dish_insert case.
    (DISH, "z_eff_attribute_not_scalar:formula_id",
     lambda z, i, h: z.create("formula_id", [DISH_INSERT], dtype=h5py.string_dtype("utf-8"))),
    (DISH, "z_eff_attribute_value:formula_id", lambda z, i, h: _s(z, "formula_id", "")),
    (DISH, "z_eff_formula_unknown", lambda z, i, h: _s(z, "formula_id", "citrus.z_eff.hung_dish_paraxial.v2")),
    (GCUP, "z_eff_formula_unknown", lambda z, i, h: _s(z, "formula_id", "citrus.z_eff.other.v1")),
    (DISH, "z_eff_arena_config_mismatch:calculated_z_eff_mm",
     lambda z, i, h: _bump_config(h)),
    (DISH, "z_eff_chaser_rows_mismatch", lambda z, i, h: _bump_chaser_row(h)),
    (DISH, "z_eff_rig_pin_mismatch:rig_geometry_revision",
     lambda z, i, h: h[RIG_PIN].attrs.create("rig_geometry_revision", 17, dtype="<i4")),
    (DISH, "z_eff_session_arena_id_mismatch",
     lambda z, i, h: _s(h["/metadata/session"].attrs, "arena_id", "arena_2")),
    (DISH, "z_eff_attribute_type:rig_geometry_revision",
     lambda z, i, h: z.create("rig_geometry_revision", 18, dtype="<i8")),
]


def _bump_config(h5):
    path = "/geometry/calibration/arena_config_json"
    config = json.loads(h5[path][()])
    config["calculated_z_eff_mm"] = 1.0
    del h5[path]
    h5.create_dataset(path, data=_json(config), dtype=h5py.string_dtype("utf-8"))


def _bump_chaser_row(h5):
    rows = h5["/components/chaser/states"]
    data = rows[()]
    data["z_eff_mm"][1] = np.float32(9.2138929)
    rows[...] = data


@pytest.mark.parametrize(
    "fixture,code,change", Z_EFF_REFUSALS, ids=[f"{c}-{f[:4]}-{n}" for n, (f, c, _) in enumerate(Z_EFF_REFUSALS)]
)
def test_z_eff_refusals(tmp_path, fixture, code, change):
    _refuses(_recording(tmp_path, fixture, change=change), code)


P = "imaging_configuration"
IC_REFUSALS = [
    (GCUP, f"{P}_group_not_attributes_only", lambda z, i, h: h.create_dataset(IC + "/x", data=[1])),
    (GCUP, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "extra", "x")),
    (GCUP, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "dish_instance_check", "not_done")),
    # Known producer gap at 3dbec7f (Citrus #149 a2c954fb refuses it at rig-file load).
    (DISH, f"{P}_attribute_set_not_closed", lambda z, i, h: _s(i, "layers_from", "media_stack")),
    (GCUP, f"{P}_attribute_set_not_closed", lambda z, i, h: i.__delitem__("release_configuration_inferred")),
    (GCUP, f"{P}_attribute_type:release_configuration_inferred",
     lambda z, i, h: i.create("release_configuration_inferred", 1, dtype="i8")),
    (GCUP, f"{P}_attribute_type:release_present", lambda z, i, h: i.create("release_present", 1, dtype="u4")),
    (GCUP, f"{P}_attribute_not_scalar:seat_height_above_reference_mm",
     lambda z, i, h: i.create("seat_height_above_reference_mm", [8.19])),
    (GCUP, f"{P}_attribute_value:seat_type", lambda z, i, h: _s(i, "seat_type", "")),
    (GCUP, f"{P}_attribute_value:release_configuration_inferred",
     lambda z, i, h: i.create("release_configuration_inferred", 2, dtype="i4")),
    (GCUP, f"{P}_attribute_value:selection_source", lambda z, i, h: _s(i, "selection_source", "autorun")),
    # Known producer gap at 3dbec7f (Citrus #148 56fc111 omits the attr).
    (GCUP, f"{P}_attribute_value:rig_geometry_revision",
     lambda z, i, h: i.create("rig_geometry_revision", -1, dtype="i4")),
    (GCUP, f"{P}_attribute_value:dish_refractive_index_status",
     lambda z, i, h: _s(i, "dish_refractive_index_status", "draft")),
    # Known producer gap at 3dbec7f (Citrus #148 56fc111 omits an empty status).
    (DISH, f"{P}_attribute_value:dish_refractive_index_status",
     lambda z, i, h: _s(i, "dish_refractive_index_status", "")),
    (GCUP, f"{P}_attribute_value:support_layers_json", lambda z, i, h: _s(i, "support_layers_json", '[{"id":"a"}]')),
    (GCUP, f"{P}_attribute_value:support_layers_json", lambda z, i, h: _s(i, "support_layers_json", "[")),
    (GCUP, f"{P}_attribute_value:dish_checks_json", lambda z, i, h: _s(i, "dish_checks_json", "[1]")),
    (GCUP, f"{P}_attribute_value:dish_seat_types_json", lambda z, i, h: _s(i, "dish_seat_types_json", '["flat_rest"]')),
    (GCUP, f"{P}_attribute_value:dish_seat_types_json", lambda z, i, h: _s(i, "dish_seat_types_json", "[]")),
    (GCUP, f"{P}_attribute_value:schema_version", lambda z, i, h: i.create("schema_version", 2, dtype="i4")),
    (GCUP, f"{P}_attribute_value:screen_carried_by", lambda z, i, h: _s(i, "screen_carried_by", "lid")),
    (GCUP, f"{P}_attribute_value:release_match", lambda z, i, h: _s(i, "release_match", "close_enough")),
    (GCUP, f"{P}_case_mismatch", lambda z, i, h: _s(i, "placement_check", "not_done")),
    (GCUP, f"{P}_case_mismatch", lambda z, i, h: i.create("screen_height_above_reference_mm", 0.07)),
    (DISH, f"{P}_case_mismatch", lambda z, i, h: _s(i, "placement_check", "not_applicable_located_by_seat")),
    (DISH, f"{P}_case_mismatch", lambda z, i, h: _s(i, "screen_part_id", "other")),
    (GCUP, f"{P}_release_inconsistent",
     lambda z, i, h: _s(i, "release_configuration_id", "gel_in_dish_on_solid_shelf")),
    (GCUP, f"{P}_release_inconsistent", lambda z, i, h: i.create("release_screen_height_mm", 0.5)),
    (DISH, f"{P}_release_inconsistent", lambda z, i, h: i.create("release_present", 0, dtype="i4")),
    (DISH, f"{P}_release_inconsistent", lambda z, i, h: i.create("release_configuration_inferred", 1, dtype="i4")),
    (GCUP, f"{P}_z_eff_mismatch:citrus_z_eff_formula", lambda z, i, h: _s(i, "citrus_z_eff_formula", DISH_INSERT)),
    (GCUP, f"{P}_z_eff_mismatch:arena_id", lambda z, i, h: _s(i, "arena_id", "arena_2")),
    (GCUP, f"{P}_z_eff_mismatch:rig_file_sha256", lambda z, i, h: _s(i, "rig_file_sha256", "sha256:" + "0" * 64)),
    (GCUP, f"{P}_z_eff_mismatch:rig_geometry_revision", lambda z, i, h: i.__delitem__("rig_geometry_revision")),
    (DISH, f"{P}_z_eff_mismatch:insert_thickness_mm", lambda z, i, h: i.create("insert_thickness_mm", 0.07)),
    (DISH, f"{P}_z_eff_mismatch:insert_part_id",
     lambda z, i, h: (_s(i, "insert_part_id", "other"), _s(i, "screen_part_id", "other"))),
    (DISH, f"{P}_z_eff_mismatch:screen_height_mm", lambda z, i, h: i.create("screen_height_mm", 2.7)),
    (DISH, f"{P}_screen_height_mismatch", lambda z, i, h: i.create("seat_height_above_reference_mm", -0.34)),
    (DISH, f"{P}_screen_height_mismatch",
     lambda z, i, h: i.create("seat_height_above_reference_mm", -0.35 + 4e-6)),
    (GCUP, f"{P}_sha256_form:parts_sidecar_sha256", lambda z, i, h: _s(i, "parts_sidecar_sha256", "sha256:ABC")),
    (DISH, f"{P}_sha256_form:insert_part_file_sha256",
     lambda z, i, h: (_s(i, "insert_part_file_sha256", "ab"))),
]


@pytest.mark.parametrize(
    "fixture,code,change", IC_REFUSALS, ids=[f"{c}-{f[:4]}-{n}" for n, (f, c, _) in enumerate(IC_REFUSALS)]
)
def test_imaging_configuration_refusals(tmp_path, fixture, code, change):
    _refuses(_recording(tmp_path, fixture, change=change), code)


def test_the_screen_height_tolerance_admits_float_precision(tmp_path):
    """X3: a part base may differ from the tank design's in the last float bits."""

    path = _recording(
        tmp_path,
        DISH,
        change=lambda z, i, h: i.create("seat_height_above_reference_mm", -0.35 + 2.5e-6),
    )
    assert _flags(path) == BOTH_FLAGS


# --- R3: the two release branches no Citrus fixture covers -------------------


def _release(match: str, present: int, inferred: int = 0):
    def change(z, i, h):
        _s(i, "release_match", match)
        del i["release_configuration_id"], i["release_screen_height_mm"]
        i.create("release_present", present, dtype="<i4")
        i.create("release_configuration_inferred", inferred, dtype="<i4")

    return change


@pytest.mark.parametrize(
    "match,present",
    [("no_release_rig_layer_allowed", 0), ("unkeyed_release_rig_layer_allowed", 1)],
)
def test_rig_layer_release_branches_are_admitted_plainly(tmp_path, match, present):
    assert _flags(_recording(tmp_path, GCUP, change=_release(match, present))) == []


@pytest.mark.parametrize(
    "match,present",
    [("no_release_rig_layer_allowed", 0), ("unkeyed_release_rig_layer_allowed", 1)],
)
def test_an_inferred_configuration_needs_a_match(tmp_path, match, present):
    path = _recording(tmp_path, GCUP, change=_release(match, present, inferred=1))
    _refuses(path, "imaging_configuration_release_inconsistent")


@pytest.mark.parametrize(
    "match,present",
    [("no_release_rig_layer_allowed", 0), ("unkeyed_release_rig_layer_allowed", 1)],
)
def test_the_rig_layer_branches_are_refused_for_dish_insert(tmp_path, match, present):
    path = _recording(tmp_path, DISH, change=_release(match, present))
    _refuses(path, "imaging_configuration_release_inconsistent")


@pytest.mark.parametrize(
    "match,present",
    [("no_release_rig_layer_allowed", 1), ("unkeyed_release_rig_layer_allowed", 0)],
)
def test_the_rig_layer_branches_need_their_release_presence(tmp_path, match, present):
    path = _recording(tmp_path, GCUP, change=_release(match, present))
    _refuses(path, "imaging_configuration_release_inconsistent")


def test_matched_attrs_are_refused_without_a_match(tmp_path):
    def change(z, i, h):
        _release("unkeyed_release_rig_layer_allowed", 1)(z, i, h)
        _s(i, "release_configuration_id", "gel_cup_holder")

    _refuses(_recording(tmp_path, GCUP, change=change), "imaging_configuration_attribute_set_not_closed")


def test_the_inferred_gel_cup_holder_fixture_is_admitted_plainly(tmp_path):
    """release_configuration_inferred = 1 is a recorded fact, not a flag."""

    path = _recording(tmp_path, GCUP)
    with h5py.File(path, "r") as h5:
        assert int(h5[IC].attrs["release_configuration_inferred"]) == 1
    assert _flags(path) == []


# --- X4: arena_config_json ---------------------------------------------------


@pytest.mark.parametrize("source", ["", "gui"])
def test_an_empty_selection_source_reads_as_gui(tmp_path, source):
    path = _recording(tmp_path, GCUP, config={"imaging_configuration_selection_source": source})
    assert _flags(path) == []


@pytest.mark.parametrize(
    "config,code",
    [
        ({"imaging_configuration_id": "gel_in_dish_on_solid_shelf"}, "imaging_configuration_id"),
        ({"imaging_configuration_selection_source": "run_plan_declaration"}, "selection_source"),
        ({"imaging_configuration_selection_source": _ABSENT}, "selection_source"),
        ({"imaging_configuration_selection_source": None}, "selection_source"),
        ({"imaging_configuration_id": _ABSENT}, "imaging_configuration_id"),
        ({"imaging_configuration_id": 7}, "imaging_configuration_id"),
    ],
    ids=["other_id", "other_source", "no_source", "null_source", "no_id", "int_id"],
)
def test_the_arena_config_must_name_the_same_configuration(tmp_path, config, code):
    _refuses(
        _recording(tmp_path, GCUP, config=config),
        f"imaging_configuration_arena_config_mismatch:{code}",
    )


def test_a_run_plan_selection_must_agree(tmp_path):
    path = _recording(
        tmp_path,
        DISH,
        change=lambda z, i, h: _s(i, "selection_source", "run_plan_declaration"),
        config={"imaging_configuration_selection_source": "run_plan_declaration"},
    )
    assert _flags(path) == BOTH_FLAGS


# --- admission ---------------------------------------------------------------


def _admit(path: Path, receipt: dict):
    with h5py.File(path, "r") as h5:
        return validate_unified_h5_artifact(h5, source_h5=path, finalization_receipt=receipt)


def test_an_unflagged_admission_keeps_its_claims(tmp_path):
    path = emit_fixture(tmp_path, "base")
    result = _admit(path, receipt_for("base"))
    assert result.admission_flags == ()
    assert "admission_flags" not in result.manifest_claims()


def test_admission_carries_the_flags_into_its_claims(tmp_path, monkeypatch):
    seen = []

    def flagged(h5, policy):
        seen.append(policy)
        return list(BOTH_FLAGS)

    monkeypatch.setattr(admission_module, "validate_calibration_imaging", flagged)
    path = emit_fixture(tmp_path, "base")
    result = _admit(path, receipt_for("base"))
    assert len(seen) == 1
    assert result.admission_flags == tuple(BOTH_FLAGS)
    assert result.manifest_claims()["admission_flags"] == BOTH_FLAGS


def test_a_configuration_without_z_eff_is_refused_at_admission(tmp_path):
    """Enforcement correction: main admitted this attrs-only group unread."""

    path = emit_fixture(tmp_path, "base")
    with h5py.File(FIXTURES / "attr_types" / GCUP, "r") as source, h5py.File(path, "r+") as h5:
        source.copy(source[f"{SOURCE_ROOT}/imaging_configuration"], h5["/geometry/calibration"], name="imaging_configuration")
    with pytest.raises(UnifiedH5ContractError, match="^imaging_configuration_without_z_eff$"):
        _admit(path, synthetic_receipt_for_mutated_test_file(path, "base"))
