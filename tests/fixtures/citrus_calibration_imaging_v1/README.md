# Citrus rev 18 reader, 8a22703: imaging attribute test files for Palette (NOT for intake)

These are synthetic and fish-free. Never stage these, register them, or treat them as recordings.
Citrus agent/citrus/imaging-rev18-reader @ 8a22703 (pushed to origin), built on pancake0 2026-12-04:
Release, ctest 75/75.

`attr_types/` comes from the citrus_tests case ImagingStartRev18/H5AttributeTypes, run with
CITRUS_IMAGING_REV18_H5_OUT set. It ran START's per-arena imaging path for arena_1 with palm2, on
the real omnifin0 rig.yml rev 18 (pancakebatter 9de0232) and the hardware_library e203017 parts.
The session logger's own writer (src/logging/h5_json_attrs.cpp) wrote /calibration_snapshot/z_eff
and /calibration_snapshot/imaging_configuration. Each file holds only those two groups.

- `gel_cup_holder_palm2_unkeyed_release.*`: today's case, inferred; z_eff hung_dish_paraxial.v1,
  unchanged.
- `gel_in_dish_palm2_keyed_release.*`: z_eff paraxial_flat_layers.v1, formula_case dish_insert.

Changes since bb68962 (imaging_configuration only):
- unknown sizes and not-applicable strings are left out, never "unknown" or "";
- release_configuration_inferred is always written.

Types:
- strings: scalar, variable-length UTF-8;
- integers and booleans: NATIVE_INT (int32 LE, booleans 0/1);
- other numbers: NATIVE_DOUBLE;
- nulls are not written.

The whole-file harness recordings are in citrus-rev18-bb68962 and are unchanged.
