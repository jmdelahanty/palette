"""Citrus's imaging configuration record (calibration imaging v1).

agent-contracts #150 + #151 (merged ``090e2e47``) and #154 (the dish case,
merged ``2200fe28``), vendored as
``contracts/citrus_palette_calibration_imaging_v1.json``. Citrus ``3dbec7f``
(rig.yml rev 18) records which imaging configuration each arena started in,
in the attrs-only group ``/geometry/calibration/imaging_configuration``
(``citrus.imaging_configuration_record`` v1). Like ``z_eff``, the group is
uncataloged and its attributes are outside the sealed dependency manifest, so
it is checked here in full: presence per case, types, values, rules R1-R4
(with R2b), its agreement with the z_eff record (X1-X3, X3b) and with
``arena_config_json`` (X4).

The screen is carried by a rig layer, by a ``dish_insert`` disc on the dish
floor, or (rig.yml rev 19) by the ``dish`` itself, whose frosted underside
rests on its seat. The group is required when the z_eff record is the
dish_insert or dish_underside case, and optional otherwise: recordings before
``3dbec7f`` have none. It is never present without the z_eff group.

Two values are admitted but flagged; the flags are returned as the
recording's ``admission_flags``:

- ``placement_check = not_done`` (the dish was placed by eye; no rim-fit
  check exists yet), for dish_insert and dish;
- ``dish_instance_check = not_done`` (no per-copy dish record; the part's
  nominal base thickness was used), for dish_insert and dish.
"""

from __future__ import annotations

import json

import h5py

from .common import require
from .schema import read_json
from .z_eff import (
    ARENA_CONFIG,
    DISH_INSERT,
    DISH_UNDERSIDE,
    FILE_SHA256,
    GROUP as Z_EFF_GROUP,
    HUNG_DISH,
    ZEffRecord,
    check_z_eff,
    read_scalar_attr,
)

GROUP = "/geometry/calibration/imaging_configuration"
SCHEMA_ID = "citrus.imaging_configuration_record"
PREFIX = "imaging_configuration"
PLACEMENT_FLAG = "imaging_configuration_placement_check_not_done"
DISH_INSTANCE_FLAG = "imaging_configuration_dish_instance_check_not_done"
FLAGS = frozenset({PLACEMENT_FLAG, DISH_INSTANCE_FLAG})
CASE_OF_FORMULA = {HUNG_DISH: "rig_layer", DISH_INSERT: "dish_insert", DISH_UNDERSIDE: "dish"}
CARRIERS = tuple(CASE_OF_FORMULA.values())
# Presences that name more than one case: which screen carriers they cover.
GROUPED_PRESENCES = {
    "declared_screen": frozenset({"rig_layer", "dish"}),
    "dish_borne": frozenset({"dish", "dish_insert"}),
}
RELEASE_MATCHES = (
    "matched",
    "no_release_rig_layer_allowed",
    "unkeyed_release_rig_layer_allowed",
)
VALUE_STATUSES = ("measured", "datasheet", "declared", "estimate", "unknown")

# name -> (type, presence). Presence: always; rig_layer / dish_insert / dish
# (exactly in that case); declared_screen (rig_layer or dish) and dish_borne
# (dish or dish_insert); matched (exactly when release_match == matched);
# optional.
ATTRIBUTES = {
    "schema_id": ("str", "always"),
    "schema_version": ("i32", "always"),
    "arena_id": ("str", "always"),
    "imaging_configuration_id": ("str", "always"),
    "selection_source": ("str", "always"),
    "reference_face_id": ("str", "always"),
    "refocus_tolerance_mm": ("f64", "always"),
    "seat_id": ("str", "always"),
    "seat_type": ("str", "always"),
    "seat_height_above_reference_mm": ("f64", "always"),
    "seat_max_body_diameter_mm": ("f64", "optional"),
    "seat_max_footprint_diameter_mm": ("f64", "optional"),
    "screen_carried_by": ("str", "always"),
    "screen_layer_id": ("str", "rig_layer"),
    "screen_part_id": ("str", "dish_insert"),
    "screen_height_above_reference_mm": ("f64", "declared_screen"),
    "support_layers_json": ("str", "always"),
    "under_screen_layers_json": ("str", "always"),
    "layers_from": ("str", "rig_layer"),
    "dish_seat_types_json": ("str", "always"),
    "placement_tolerance_mm": ("f64", "optional"),
    "rig_z_eff_formula": ("str", "always"),
    "citrus_z_eff_formula": ("str", "always"),
    "rig_file_sha256": ("str", "always"),
    "rig_geometry_revision": ("i32", "optional"),
    "dish_part_id": ("str", "always"),
    "dish_part_file_sha256": ("str", "always"),
    "dish_refractive_index_status": ("str", "optional"),
    "dish_checks_json": ("str", "always"),
    "dish_checks_skipped_json": ("str", "always"),
    "parts_sidecar_path": ("str", "always"),
    "parts_sidecar_sha256": ("str", "always"),
    "hardware_library_commit": ("str", "always"),
    "insert_part_id": ("str", "dish_insert"),
    "insert_part_file_sha256": ("str", "dish_insert"),
    "insert_thickness_mm": ("f64", "dish_insert"),
    "dish_instance_check": ("str", "dish_borne"),
    "release_present": ("i32", "always"),
    "release_configuration_inferred": ("i32", "always"),
    "release_configuration_id": ("str", "matched"),
    "release_screen_height_mm": ("f64", "matched"),
    "release_match": ("str", "always"),
    "screen_height_mm": ("f64", "always"),
    "screen_height_source": ("str", "always"),
    "placement_check": ("str", "always"),
    "dish_screen_face": ("str", "dish"),
}


def _attribute_sets(carried: str, match: str) -> tuple[set[str], set[str]]:
    required, allowed = set(), set()
    for name, (_, presence) in ATTRIBUTES.items():
        here = (
            presence == "always"
            or presence == carried
            or carried in GROUPED_PRESENCES.get(presence, ())
            or (presence == "matched" and match == "matched")
        )
        if here:
            required.add(name)
        if here or presence == "optional":
            allowed.add(name)
    return required, allowed


def _value(name: str, ok: bool) -> None:
    require(ok, f"{PREFIX}_attribute_value:{name}")


def _json_list(text: str, name: str, shape: str) -> list:
    """Parse a JSON-array attr: ``strings`` or ``layers`` ({id, part_id} strings)."""

    try:
        value = json.loads(text)
    except ValueError:
        value = None
    ok = isinstance(value, list)
    if ok and shape == "strings":
        ok = all(type(item) is str for item in value)
    if ok and shape == "layers":
        ok = all(
            isinstance(item, dict)
            and set(item) == {"id", "part_id"}
            and all(type(item[key]) is str for key in item)
            for item in value
        )
    _value(name, ok)
    return value


def _check_record(group, record: ZEffRecord) -> tuple[list[str], dict]:
    """Check the group against the z_eff record; return (sorted flags, values)."""

    require(len(group) == 0, f"{PREFIX}_group_not_attributes_only")
    attrs = group.attrs
    names = set(attrs)
    # The two attrs that decide the closed set are read first.
    require(
        "screen_carried_by" in names and "release_match" in names,
        f"{PREFIX}_attribute_set_not_closed",
    )
    carried = read_scalar_attr(attrs, "screen_carried_by", "str", PREFIX)
    _value("screen_carried_by", carried in CARRIERS)
    match = read_scalar_attr(attrs, "release_match", "str", PREFIX)
    _value("release_match", match in RELEASE_MATCHES)
    required, allowed = _attribute_sets(carried, match)
    require(required <= names <= allowed, f"{PREFIX}_attribute_set_not_closed")
    v = {
        name: read_scalar_attr(attrs, name, kind, PREFIX)
        for name, (kind, _) in ATTRIBUTES.items()
        if name in names
    }

    _value("schema_id", v["schema_id"] == SCHEMA_ID)
    _value("schema_version", v["schema_version"] == 1)
    _value("selection_source", v["selection_source"] in ("gui", "run_plan_declaration"))
    _value("screen_height_source", v["screen_height_source"] in ("declared", "derived"))
    _value(
        "placement_check",
        v["placement_check"] in ("not_applicable_located_by_seat", "not_done"),
    )
    for name in ("release_present", "release_configuration_inferred"):
        _value(name, v[name] in (0, 1))
    for name in (
        "refocus_tolerance_mm",
        "seat_max_body_diameter_mm",
        "seat_max_footprint_diameter_mm",
        "placement_tolerance_mm",
        "insert_thickness_mm",
    ):
        if name in v:
            _value(name, v[name] > 0)
    if "rig_geometry_revision" in v:
        # Citrus 3dbec7f writes -1 for a rig file without a revision (a known
        # producer gap; Citrus #148 omits the attr instead).
        _value("rig_geometry_revision", v["rig_geometry_revision"] >= 1)
    if "dish_refractive_index_status" in v:
        _value(
            "dish_refractive_index_status",
            v["dish_refractive_index_status"] in VALUE_STATUSES,
        )
    for name in (
        "rig_file_sha256",
        "dish_part_file_sha256",
        "parts_sidecar_sha256",
        "insert_part_file_sha256",
    ):
        if name in v:
            require(FILE_SHA256.match(v[name]) is not None, f"{PREFIX}_sha256_form:{name}")
    _json_list(v["support_layers_json"], "support_layers_json", "layers")
    _json_list(v["under_screen_layers_json"], "under_screen_layers_json", "strings")
    _json_list(v["dish_checks_json"], "dish_checks_json", "strings")
    _json_list(v["dish_checks_skipped_json"], "dish_checks_skipped_json", "strings")
    # R4: the seat type is one the dish fits.
    seat_types = _json_list(v["dish_seat_types_json"], "dish_seat_types_json", "strings")
    _value("dish_seat_types_json", len(seat_types) > 0 and v["seat_type"] in seat_types)

    # R1, R2, R2b: the case.
    if carried == "rig_layer":
        require(
            v["layers_from"] == "media_stack"
            and v["screen_height_source"] == "declared"
            and v["placement_check"] == "not_applicable_located_by_seat"
            and v["screen_height_mm"] == v["screen_height_above_reference_mm"],
            f"{PREFIX}_case_mismatch",
        )
    elif carried == "dish":
        require(
            v["screen_height_source"] == "declared"
            and v["placement_check"] == "not_done"
            and v["dish_instance_check"] == "not_done"
            and v["dish_screen_face"] == "underside"
            and v["screen_height_mm"] == v["screen_height_above_reference_mm"],
            f"{PREFIX}_case_mismatch",
        )
    else:
        require(
            v["screen_part_id"] == v["insert_part_id"]
            and v["screen_height_source"] == "derived"
            and v["placement_check"] == "not_done"
            and v["dish_instance_check"] == "not_done",
            f"{PREFIX}_case_mismatch",
        )

    # R3: the release. Citrus infers only a configuration with a declared
    # screen height (rig_layer), and a match needs it to be the selected one.
    # A dish case can only be matched: the no_release branches need rig_layer.
    present = v["release_present"]
    inferred = v["release_configuration_inferred"]
    if match == "matched":
        ok = (
            present == 1
            and v["release_configuration_id"] == v["imaging_configuration_id"]
            and abs(v["screen_height_mm"] - v["release_screen_height_mm"])
            <= v["refocus_tolerance_mm"] + 1e-9
        )
    elif match == "no_release_rig_layer_allowed":
        ok = present == 0 and inferred == 0 and carried == "rig_layer"
    else:
        ok = present == 1 and inferred == 0 and carried == "rig_layer"
    ok = ok and (inferred == 0 or carried == "rig_layer")
    require(ok, f"{PREFIX}_release_inconsistent")

    # X1, X2: agreement with the z_eff record.
    z = record.values

    def same(name: str, ok: bool) -> None:
        require(ok, f"{PREFIX}_z_eff_mismatch:{name}")

    same(
        "citrus_z_eff_formula",
        v["citrus_z_eff_formula"] == record.formula_id
        and CASE_OF_FORMULA[record.formula_id] == carried,
    )
    for name in ("arena_id", "rig_file_sha256"):
        same(name, v[name] == z[name])
    same("rig_geometry_revision", v.get("rig_geometry_revision") == z.get("rig_geometry_revision"))
    if carried == "dish_insert":
        for name in ("insert_part_id", "insert_part_file_sha256", "insert_thickness_mm"):
            same(name, v[name] == z[name])
        same("screen_height_mm", v["screen_height_mm"] == z["screen_height_above_reference_mm"])
        # X3: (seat + dish base) + insert, within Citrus's own allowance for a
        # part base that differs from the tank design's (1e-6 relative,
        # imaging_configuration.cpp:403-405) plus the two additions' rounding.
        base = z["dish_base_thickness_mm"]
        derived = (v["seat_height_above_reference_mm"] + base) + v["insert_thickness_mm"]
        tolerance = 1e-6 * max(1.0, abs(base)) + 1e-9 * max(1.0, abs(v["screen_height_mm"]))
        require(
            abs(v["screen_height_mm"] - derived) <= tolerance,
            f"{PREFIX}_screen_height_mismatch",
        )
    elif carried == "dish":
        for name in ("dish_part_id", "dish_part_file_sha256"):
            same(name, v[name] == z[name])
        same("screen_height_mm", v["screen_height_mm"] == z["screen_height_above_reference_mm"])
        # X3b: the dish rests on its frosted underside, so the screen is at
        # the seat. Both are the rig file's declared values, compared exactly.
        require(
            v["screen_height_mm"] == v["seat_height_above_reference_mm"],
            f"{PREFIX}_screen_height_mismatch",
        )

    flags = set()
    if v["placement_check"] == "not_done":
        flags.add(PLACEMENT_FLAG)
    if v.get("dish_instance_check") == "not_done":
        flags.add(DISH_INSTANCE_FLAG)
    return sorted(flags), v


def _check_arena_config(values: dict, config: dict) -> None:
    """X4: the configuration the renderer was given (digest-bound)."""

    configuration = config.get("imaging_configuration_id")
    require(
        type(configuration) is str and values["imaging_configuration_id"] == configuration,
        f"{PREFIX}_arena_config_mismatch:imaging_configuration_id",
    )
    source = config.get("imaging_configuration_selection_source")
    require(type(source) is str, f"{PREFIX}_arena_config_mismatch:selection_source")
    # Citrus imaging_start.cpp:127-128 reads an empty source as gui.
    require(
        values["selection_source"] == (source or "gui"),
        f"{PREFIX}_arena_config_mismatch:selection_source",
    )


def validate_calibration_imaging(h5, semantic_normalization_policy: object) -> list[str]:
    """Check the z_eff and imaging_configuration groups; return admission flags.

    The flags are a sorted list of distinct codes, empty when there are none.
    A flagged recording is admitted.
    """

    group = h5.get(GROUP)
    # Before the z_eff checks, so a lone configuration names its own cause.
    require(group is None or Z_EFF_GROUP in h5, f"{PREFIX}_without_z_eff")
    record = check_z_eff(h5, semantic_normalization_policy)
    if group is None:
        require(
            record is None or record.formula_id not in (DISH_INSERT, DISH_UNDERSIDE),
            f"{PREFIX}_group_missing",
        )
        return []
    require(isinstance(group, h5py.Group), f"{PREFIX}_group_not_attributes_only")
    flags, values = _check_record(group, record)
    _check_arena_config(values, read_json(h5, ARENA_CONFIG))
    return flags


__all__ = [
    "ATTRIBUTES",
    "DISH_INSTANCE_FLAG",
    "FLAGS",
    "GROUP",
    "PLACEMENT_FLAG",
    "validate_calibration_imaging",
]
