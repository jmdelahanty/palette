"""Per-arena z_eff under semantic recipes v5 and v6 (pairing revisions 4 and 5).

Citrus #114 (``be2cd47``) computes one float32 z_eff per arena at START from
the rig file's measured media stack and records it, with every input and its
source, in the attrs-only group ``/geometry/calibration/z_eff``. The group is
uncataloged (like ``tank`` and ``arena_geometry``) and its attributes are not
covered by the sealed dependency manifest, so this module checks it in full.
Required on every v5 and v6 recording (revision 5 adds no H5 group), refused
on any other.

Calibration imaging v1 (agent-contracts #150 + #151, merged ``090e2e47``;
amended by #154, merged ``2200fe28``) gives the record three formula cases,
dispatched on ``formula_id`` before the closed attribute set is checked:

- ``citrus.z_eff.hung_dish_paraxial.v1`` (rig-layer screen, and every
  recording before Citrus ``3dbec7f``): pairing revision 4's 25 attributes,
  unchanged, with no ``formula_case``;
- ``citrus.z_eff.paraxial_flat_layers.v1`` (``dish_insert``: a screen disc on
  the dish floor, only water above it): 25 attributes with
  ``formula_case = dish_insert``. Its formula is one subtraction and one
  float32 cast, so it is recomputed exactly;
- ``citrus.z_eff.paraxial_flat_layers.dish_underside.v1`` (``dish``: the
  dish's own frosted underside is the screen, so the acrylic base and the
  water lie between it and the fish): 23 attributes with
  ``formula_case = dish_underside``. Citrus evaluates its expression in a
  fixed order with ``-ffp-contract=off``, so it is recomputed exactly too.

Every case keeps revision 4's equalities against ``arena_config_json``, the
chaser rows, ``/metadata/session`` and the rig pin. Enforcement-code change:
a ``formula_id`` other than the case ids now refuses
``z_eff_formula_unknown`` (it refused ``z_eff_fixed_string:formula_id``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import h5py
import numpy as np

from fisheye.shared.protocol_semantic_contract import (
    PROTOCOL_SEMANTIC_Z_EFF_SOURCE_POLICIES,
)

from .common import require
from .rig_provenance import GROUP as RIG_PIN
from .schema import read_json

GROUP = "/geometry/calibration/z_eff"
ARENA_CONFIG = "/geometry/calibration/arena_config_json"
CHASER_STATES = "/components/chaser/states"
HUNG_DISH = "citrus.z_eff.hung_dish_paraxial.v1"
DISH_INSERT = "citrus.z_eff.paraxial_flat_layers.v1"
DISH_UNDERSIDE = "citrus.z_eff.paraxial_flat_layers.dish_underside.v1"
# Pairing revision 4's single formula; kept for its importers.
FORMULA_ID = HUNG_DISH
FILE_SHA256 = re.compile(r"sha256:[0-9a-f]{64}\Z")

# Attributes every case carries: the tank design, the rig pin and the arena.
_SHARED = {
    "formula_id": "str",
    "z_eff_mm": "f64",
    "geometric_eye_to_image_mm": "f64",
    "rig_id": "str",
    "rig_file_path": "str",
    "rig_file_sha256": "str",
    "rig_geometry_revision": "i32",
    "tank_design_id": "str",
    "tank_design_file_path": "str",
    "tank_design_file_sha256": "str",
    "dish_base_thickness_mm": "f64",
    "refractive_index_acrylic": "f64",
    "refractive_index_acrylic_source": "str",
    "refractive_index_water": "f64",
    "refractive_index_water_source": "str",
    "eye_height_above_floor_mm": "f64",
    "eye_height_above_floor_mm_source": "str",
    "arena_id": "str",
}
_SHARED_FIXED = {
    "refractive_index_acrylic_source": "tank_design_file:materials.tank_refractive_index",
    "refractive_index_water_source": "tank_design_file:materials.water_refractive_index",
    "eye_height_above_floor_mm_source": "tank_design_biological_assumption",
}


@dataclass(frozen=True)
class FormulaCase:
    formula_id: str
    case: str
    attributes: dict[str, str]
    fixed_strings: dict[str, str]
    optional: frozenset[str] = frozenset({"rig_geometry_revision"})

    @property
    def required(self) -> frozenset[str]:
        return frozenset(self.attributes) - self.optional


CASES = {
    HUNG_DISH: FormulaCase(
        HUNG_DISH,
        "hung_dish",
        {
            **_SHARED,
            "water_under_dish_mm": "f64",
            "holder_top_above_image_plane_mm": "f64",
            "holder_top_above_image_plane_mm_source": "str",
            "seat_to_floor_top_mm": "f64",
            "seat_to_floor_top_mm_source": "str",
            "dish_floor_above_image_plane_mm": "f64",
            "dish_floor_above_image_plane_mm_source": "str",
        },
        {
            "formula_id": HUNG_DISH,
            "holder_top_above_image_plane_mm_source": "rig_file:media_stack.support.holder_top_above_film_mm",
            "seat_to_floor_top_mm_source": "tank_design_file:dimensions.seat_to_floor_top_mm",
            "dish_floor_above_image_plane_mm_source": "derived:holder_top_above_image_plane_mm-seat_to_floor_top_mm",
            **_SHARED_FIXED,
        },
    ),
    DISH_INSERT: FormulaCase(
        DISH_INSERT,
        "dish_insert",
        {
            **_SHARED,
            "formula_case": "str",
            "insert_part_id": "str",
            "insert_part_file_sha256": "str",
            "insert_thickness_mm": "f64",
            "insert_thickness_mm_source": "str",
            "screen_height_above_reference_mm": "f64",
            "screen_height_above_reference_mm_source": "str",
        },
        {
            "formula_id": DISH_INSERT,
            "formula_case": "dish_insert",
            "insert_thickness_mm_source": "hardware_library_part:dimensions.thickness",
            "screen_height_above_reference_mm_source": "derived:seat+dish base_thickness+insert thickness",
            **_SHARED_FIXED,
        },
    ),
    DISH_UNDERSIDE: FormulaCase(
        DISH_UNDERSIDE,
        "dish_underside",
        {
            **_SHARED,
            "formula_case": "str",
            "dish_part_id": "str",
            "dish_part_file_sha256": "str",
            "screen_height_above_reference_mm": "f64",
            "screen_height_above_reference_mm_source": "str",
        },
        {
            "formula_id": DISH_UNDERSIDE,
            "formula_case": "dish_underside",
            "screen_height_above_reference_mm_source": "rig_file:imaging_configurations.screen",
            **_SHARED_FIXED,
        },
    ),
}

# Pairing revision 4's names for the hung-dish case; kept for their importers.
FIXED_STRINGS = CASES[HUNG_DISH].fixed_strings
FLOAT_ATTRIBUTES = frozenset(n for n, k in CASES[HUNG_DISH].attributes.items() if k == "f64")
STRING_ATTRIBUTES = frozenset(n for n, k in CASES[HUNG_DISH].attributes.items() if k == "str")
OPTIONAL_INT32 = "rig_geometry_revision"
REQUIRED = CASES[HUNG_DISH].required


@dataclass(frozen=True)
class ZEffRecord:
    """The admitted z_eff record: its formula case and every attribute value."""

    formula_id: str
    values: dict

    @property
    def z_eff_mm(self) -> float:
        return self.values["z_eff_mm"]


def read_scalar_attr(attrs, name: str, kind: str, prefix: str):
    """Return a scalar attr's value after checking its shape and declared type.

    ``kind`` is ``str`` (variable-length UTF-8, never empty), ``i32`` (signed,
    size 4; byte order is not checked) or ``f64`` (size 8, finite). Codes are
    ``<prefix>_attribute_not_scalar|type|value:<name>``. Shared with the
    imaging_configuration record, which uses the same attribute encoding.
    """

    raw = attrs.get_id(name)
    require(
        raw.get_space().get_simple_extent_type() == h5py.h5s.SCALAR,
        f"{prefix}_attribute_not_scalar:{name}",
    )
    stored = raw.get_type()
    if kind == "str":
        require(
            stored.get_class() == h5py.h5t.STRING
            and stored.is_variable_str()
            and stored.get_cset() == h5py.h5t.CSET_UTF8,
            f"{prefix}_attribute_type:{name}",
        )
        value = attrs[name]
        value = value.decode("utf-8") if isinstance(value, bytes) else value
        require(type(value) is str and value != "", f"{prefix}_attribute_value:{name}")
        return value
    if kind == "i32":
        require(
            stored.get_class() == h5py.h5t.INTEGER
            and stored.get_size() == 4
            and stored.get_sign() == h5py.h5t.SGN_2,
            f"{prefix}_attribute_type:{name}",
        )
        return int(attrs[name])
    if kind != "f64":
        raise ValueError(f"unknown attribute kind {kind!r}")
    require(
        stored.get_class() == h5py.h5t.FLOAT and stored.get_size() == 8,
        f"{prefix}_attribute_type:{name}",
    )
    value = float(np.float64(attrs[name]))
    require(math.isfinite(value), f"{prefix}_attribute_value:{name}")
    return value


def _rig_pin_text(attrs, name: str) -> str | None:
    if name not in attrs:
        return None
    value = attrs[name]
    value = value.decode("utf-8") if isinstance(value, bytes) else value
    return value if type(value) is str else None


def _check_record(group) -> ZEffRecord:
    """The record on its own: dispatch, closed set, types, fixed strings, formula."""

    require(len(group) == 0, "z_eff_group_not_attributes_only")
    attrs = group.attrs
    names = set(attrs)
    # Dispatch first, so a record never reports another case's set.
    require("formula_id" in names, "z_eff_attribute_set_not_closed")
    formula = read_scalar_attr(attrs, "formula_id", "str", "z_eff")
    require(formula in CASES, "z_eff_formula_unknown")
    case = CASES[formula]
    require(
        case.required <= names and names <= set(case.attributes),
        "z_eff_attribute_set_not_closed",
    )
    values = {
        name: read_scalar_attr(attrs, name, kind, "z_eff")
        for name, kind in case.attributes.items()
        if name in names
    }
    for name, expected in case.fixed_strings.items():
        require(values[name] == expected, f"z_eff_fixed_string:{name}")
    for name in (
        "rig_file_sha256",
        "tank_design_file_sha256",
        "insert_part_file_sha256",
        "dish_part_file_sha256",
    ):
        if name in case.attributes:
            require(FILE_SHA256.match(values[name]) is not None, f"z_eff_sha256_form:{name}")
    z = values["z_eff_mm"]
    require(z > 0 and float(np.float32(z)) == z, "z_eff_value_not_positive_float32")

    if formula == HUNG_DISH:
        # The paraxial formula is not recomputed: the producer's float
        # evaluation order is not pinned, so a bit-exact recheck could refuse
        # a correct file.
        floor = values["dish_floor_above_image_plane_mm"]
        require(
            floor == values["holder_top_above_image_plane_mm"] - values["seat_to_floor_top_mm"],
            "z_eff_dish_floor_not_derived",
        )
        require(
            values["water_under_dish_mm"] == floor - values["dish_base_thickness_mm"],
            "z_eff_water_under_dish_not_derived",
        )
        return ZEffRecord(formula, values)

    # The hung-dish case keeps no range check on the revision.
    if "rig_geometry_revision" in values:
        require(
            values["rig_geometry_revision"] >= 1,
            "z_eff_attribute_value:rig_geometry_revision",
        )
    eye = values["eye_height_above_floor_mm"]
    if formula == DISH_INSERT:
        insert = values["insert_thickness_mm"]
        require(insert > 0 and eye > insert, "z_eff_dish_insert_inputs_invalid")
        # One float64 subtraction and one cast (Citrus ComputeDishInsert):
        # the evaluation order is fixed, so this is recomputed bit for bit.
        require(
            values["geometric_eye_to_image_mm"] == eye - insert,
            "z_eff_dish_insert_geometric_not_derived",
        )
        require(
            z == float(np.float32(values["geometric_eye_to_image_mm"])),
            "z_eff_dish_insert_value_not_float32_of_geometric",
        )
        return ZEffRecord(formula, values)

    # dish_underside (Citrus ComputeDishFace): every step in float64, in the
    # contract's order, from the record's own attrs; then one float32 cast.
    base = values["dish_base_thickness_mm"]
    water = values["refractive_index_water"]
    acrylic = values["refractive_index_acrylic"]
    require(
        base > 0 and eye >= 0 and water > 0 and acrylic > 0,
        "z_eff_dish_underside_inputs_invalid",
    )
    require(
        values["geometric_eye_to_image_mm"] == base + eye,
        "z_eff_dish_underside_geometric_not_derived",
    )
    require(
        z == float(np.float32(eye + ((water / acrylic) * base))),
        "z_eff_dish_underside_value_not_recomputed",
    )
    return ZEffRecord(formula, values)


def check_z_eff(h5, semantic_normalization_policy: object) -> ZEffRecord | None:
    """Check ``/geometry/calibration/z_eff``; return the record under recipe v5 or v6.

    Every other policy must not carry the group: one hash never names both an
    authored and a measured z_eff. The refusal code keeps its revision-4 name.
    """

    group = h5.get(GROUP)
    if semantic_normalization_policy not in PROTOCOL_SEMANTIC_Z_EFF_SOURCE_POLICIES:
        require(group is None, "z_eff_group_outside_recipe_v5")
        return None
    require(isinstance(group, h5py.Group), "z_eff_group_missing")
    record = _check_record(group)
    values = record.values
    z = record.z_eff_mm

    # The renderer's value: digest-bound through the geometry receipt.
    config = read_json(h5, ARENA_CONFIG)
    optics = config.get("dish_config", {})
    optics = optics.get("optics") if isinstance(optics, dict) else None
    require(isinstance(optics, dict), "z_eff_arena_config_optics_missing")
    for label, value in (
        ("calculated_z_eff_mm", config.get("calculated_z_eff_mm")),
        ("dish_config.optics.z_eff_current_mm", optics.get("z_eff_current_mm")),
        ("dish_config.optics.z_eff_larvae_mm", optics.get("z_eff_larvae_mm")),
    ):
        require(
            type(value) in (int, float) and float(value) == z,
            f"z_eff_arena_config_mismatch:{label}",
        )
    require(values["arena_id"] == config.get("config_name"), "z_eff_arena_id_mismatch")
    session = h5.get("/metadata/session")
    require(isinstance(session, h5py.Group), "z_eff_session_missing")
    session_arena = session.attrs.get("arena_id")
    if session_arena is not None:
        session_arena = (
            session_arena.decode("utf-8") if isinstance(session_arena, bytes) else session_arena
        )
        require(session_arena == values["arena_id"], "z_eff_session_arena_id_mismatch")

    if CHASER_STATES in h5:
        states = h5[CHASER_STATES]
        if "z_eff_mm" in (states.dtype.names or ()) and states.shape[0]:
            rows = states.fields("z_eff_mm")[()].astype(np.float64)
            require(bool(np.all(rows == z)), "z_eff_chaser_rows_mismatch")

    # A mismatch means the rig file changed between START and logger open.
    pin = h5.get(RIG_PIN)
    require(isinstance(pin, h5py.Group), "z_eff_rig_pin_missing")
    for name in ("rig_id", "rig_file_sha256"):
        require(_rig_pin_text(pin.attrs, name) == values[name], f"z_eff_rig_pin_mismatch:{name}")
    revision = values.get("rig_geometry_revision")
    if revision is not None:
        require(
            "rig_geometry_revision" in pin.attrs
            and int(pin.attrs["rig_geometry_revision"]) == revision,
            "z_eff_rig_pin_mismatch:rig_geometry_revision",
        )
    return record


def validate_z_eff(h5, semantic_normalization_policy: object) -> float | None:
    """Check the z_eff group; return z_eff_mm under recipe v5 or v6, else None."""

    record = check_z_eff(h5, semantic_normalization_policy)
    return None if record is None else record.z_eff_mm


__all__ = [
    "CASES",
    "DISH_INSERT",
    "DISH_UNDERSIDE",
    "GROUP",
    "HUNG_DISH",
    "ZEffRecord",
    "check_z_eff",
    "read_scalar_attr",
    "validate_z_eff",
]
