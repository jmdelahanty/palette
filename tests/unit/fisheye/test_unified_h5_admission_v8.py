"""Unified H5 admission revision 8: sham_ring_v1, semantic v7 runtime, chaser count cap.

agent-contracts PR 149 merge 8b91ea1b (policy 4e7d2512, Citrus commit B'
9bb02d75). Revision 8 admits catalog ``sham_ring_v1`` (overlay states v2 with
``sham_ring_mask``, settings v2) and semantic v7 only under it, adds eleven
runtime chaser-role rules and a cap of 16 chasers per step.

The Citrus witnesses (``tests/fixtures/citrus_semantic_v7_h5``) are synthetic,
fish-free 120 Hz slices without ``/metadata/admission``: they are rule-level
witnesses, so these tests run the revision 8 checks on them directly, never
whole-file admission. Every mutation is made on a copy in ``tmp_path``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from fisheye.shared.heading_convention import STIMULUS_ANGLE_CONVENTION
from fisheye.shared.protocol_semantic_contract import (
    CHASER_ROLE_INTAKE_CODES,
    PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY,
    PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY,
    PROTOCOL_TRIAL_INDEX_BY_ANGLE_V1_POLICY,
    PROTOCOL_SEMANTIC_Z_EFF_SOURCE_POLICIES,
    ProtocolSemanticContractError,
    chaser_role_intake_errors,
    validate_protocol_semantic_snapshot,
)
import fisheye.shared.unified_h5.admission as admission_module
from fisheye.shared.unified_h5 import UnifiedH5ContractError, validate_unified_h5_artifact
from fisheye.shared.unified_h5.chaser_role_v7 import (
    event_classes,
    semantic_policy,
    validate_chaser_count_cap,
    validate_chaser_runtime,
    validate_semantic_v7_catalog,
)
from fisheye.shared.unified_h5.protocol import validate_protocol
from fisheye.shared.unified_h5.schema import (
    ADMISSIONS_BY_PREFLIGHT_VERSION,
    CONTRACT_HASHES,
    admitted_binding,
    catalog_table_versions,
    contract,
    read_json,
    table_schema,
)
from fisheye.shared.unified_h5.video_overlay import (
    SETTINGS,
    validate_settings,
    validate_settings_v2_shape,
    validate_sham_ring_mask,
    validate_video_overlay_states,
)
from tests.unit.fisheye.unified_h5_fixtures import emit_fixture, receipt_for

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
V7_H5 = FIXTURES / "citrus_semantic_v7_h5"
VARIANTS = V7_H5 / "admitted_variants"
OVERLAY_V1 = FIXTURES / "citrus_unified_h5_video_overlay_v1"
V8 = ADMISSIONS_BY_PREFLIGHT_VERSION[6]
V7 = ADMISSIONS_BY_PREFLIGHT_VERSION[5]
CATALOG = "experimental_h5_core_sham_ring_v1.json"
OVERLAY_CATALOG = "experimental_h5_core_video_overlay_v1.json"
POLICY = "unified_h5_producer_policy_4e7d2512.json"
PREFLIGHT_V6 = "experimental_h5_capacity_preflight_v6.schema.json"
STATES = "/components/video_tracking_overlay/states"
CHASER_STATES = "/components/chaser/states"
EVENTS = "/events/records"
TRIALS = "/trials/trial_index"
EVENT_ENUM = "/definitions/enums/events"
TRIAL_INDEX = "/protocol/authored/protocol_trial_index_json"
SEMANTIC = "/protocol/authored/protocol_semantic_json"
PLANNED = "/protocol/planned/chaser/planned"
V6_POLICY = PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY
V7_POLICY = PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY
SHAM_RING = {"catalog": "sham_ring_v1", "admits_sham_ring": True, "admits_video_overlay": True}
VIDEO_OVERLAY = {"catalog": "video_overlay_v1", "admits_sham_ring": False, "admits_video_overlay": True}
ADMITTED = "v7_admitted_recording.h5.gz"
# The bytes agent-contracts 8b91ea1b vendors from Citrus B' 9bb02d75
# (rev 8 md "Witness fixtures").
FIXTURE_SHA256 = {
    ADMITTED: "33a82f1235c863141cb89992adc1cdc08ae028ababf43b725beefd985a62bf32",
    "manifest_derived_h5py.json": "6d3f9359e63e9c803632301d94ef95491d046e8b9e6c8b56a2ddd135943473c4",
    "v6_case.json": "71e4252d2f50778473018e074d3ffc585c7012c70e480e3401c86e1665f3023c",
    "README.md": "8ea60c3674c5e26af96fd6927c63d00b915ef1344c14365d65091646513ab45b",
    "generate_v7_h5_fixtures.py": "f04a1e44e4cceefe330d6af60a59723ba17774176d50ac8839b83a1fc37c5962",
    "admitted_variants/manifest.json": "5ec1d2f255c999bf8e8cec3aae5e20f0d87417dc5d6ed97ac20a6fa50d721962",
    "admitted_variants/README.md": "3bf3c2c852d1cf6ecc011654436d461f2869db7bf7bed7e5a725282b3ef41ce6",
}
ADMITTED_H5_SHA256 = "a950c49ee7d0fc5fa784787a2270cd18941f1cfabef6773663153fd3c2659538"
# Each derived refused file and the rule it targets (agent-contracts
# test_unified_h5_admission_v8.py TARGETS). Palette may name another code
# first; the second element lists those it does.
TARGETS = {
    "refused_trial_missing_chaser_role.h5": "v7_chaser_keys_missing",
    "refused_trial_role_disagrees_with_sealed.h5": "v7_chaser_role_differs_from_sealed",
    "refused_trial_end_role_disagrees.h5": "v7_trial_row_details_mismatch",
    "refused_trial_end_empty_non_stop.h5": "v7_trial_row_details_mismatch",
    "refused_trial_session_end_inexact.h5": "v7_trial_row_details_mismatch",
    "refused_trial_session_ended_role_disagrees.h5": "v7_trial_row_details_mismatch",
    "refused_trial_session_ended_reason_not_7.h5": "v7_trial_row_details_mismatch",
    "refused_event_missing_chaser_role.h5": "v7_chaser_keys_missing",
    "refused_event_role_disagrees_with_sealed.h5": "v7_chaser_role_differs_from_sealed",
    "refused_event_chaser_index_out_of_range.h5": "v7_chaser_index_out_of_range",
    "refused_step_level_event_with_role_keys.h5": "v7_step_level_event_has_chaser_keys",
    "refused_never_emitted_event_id.h5": "v7_chaser_event_unlisted",
    "refused_truncated_event_details.h5": "v7_chaser_details_unparseable",
    # n_chases 2 over a one-onset dataset breaks the group layout first.
    "refused_planned_n_chases_mismatch.h5": ("v7_schedule_planned_mismatch", "v7_planned_group_invalid"),
    "refused_planned_active_chaser_mismatch.h5": "v7_schedule_planned_mismatch",
    "refused_planned_onset_mismatch.h5": "v7_schedule_planned_mismatch",
    "refused_chaser_step_without_planned_group.h5": "v7_planned_group_invalid",
    "refused_mask_test_chaser_bit.h5": "overlay_sham_ring_mask_mismatch",
    "refused_mask_bit_16_or_higher.h5": "overlay_sham_ring_mask_mismatch",
    "refused_mask_missing_sham_bit.h5": "overlay_sham_ring_mask_mismatch",
    "refused_overlay_settings_without_sham_outline.h5": "overlay_settings_v2_invalid",
    "refused_overlay_video_px_per_canvas_px_2.h5": "overlay_settings_v2_invalid",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value) -> str:
    return "sha256:" + hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _unzip(source: Path, target: Path) -> Path:
    target.write_bytes(gzip.decompress(source.read_bytes()))
    return target


@pytest.fixture
def admitted(tmp_path) -> Path:
    return _unzip(V7_H5 / ADMITTED, tmp_path / "admitted.h5")


def _variant(tmp_path, name: str) -> Path:
    return _unzip(VARIANTS / f"{name}.h5.gz", tmp_path / f"{name}.h5")


def _rule_checks(h5) -> int:
    """Every revision 8 check the witnesses can carry; returns ringed rows."""

    validate_semantic_v7_catalog(h5, SHAM_RING)
    validate_chaser_count_cap(h5, SHAM_RING)
    validate_chaser_runtime(h5, semantic_policy(h5))
    validate_settings_v2_shape(read_json(h5, SETTINGS))
    return validate_sham_ring_mask(h5)


def _refusal(path: Path) -> str:
    with h5py.File(path, "r") as h5:
        with pytest.raises(UnifiedH5ContractError) as caught:
            _rule_checks(h5)
    return str(caught.value)


def _write_json(h5, path: str, value) -> None:
    dtype = h5[path].dtype
    del h5[path]
    h5.create_dataset(path, data=json.dumps(value, separators=(",", ":")), dtype=dtype)


def _edit_json(path: Path, dataset: str, change) -> None:
    with h5py.File(path, "r+") as h5:
        value = json.loads(h5[dataset][()])
        change(value)
        _write_json(h5, dataset, value)


def _edit_trial(path: Path, change, **fields) -> None:
    """Change the first chase trial row's details (and any other fields)."""

    with h5py.File(path, "r+") as h5:
        data = h5[TRIALS][()]
        for k, row in enumerate(data):
            if int(row["trial_kind_id"]) in (1, 2):
                details = json.loads(row["details_json"])
                change(details)
                data[k]["details_json"] = json.dumps(details, separators=(",", ":")).encode()
                for name, value in fields.items():
                    data[k][name] = value
                h5[TRIALS][k] = data[k]
                return
    raise AssertionError("no chase trial row")


def _edit_event(path: Path, event_type_id: int, change) -> None:
    with h5py.File(path, "r+") as h5:
        data = h5[EVENTS][()]
        for k, row in enumerate(data):
            if int(row["event_type_id"]) == event_type_id:
                details = json.loads(row["details_json"])
                change(details)
                data[k]["details_json"] = json.dumps(details, separators=(",", ":")).encode()
                h5[EVENTS][k] = data[k]
                return
    raise AssertionError(f"no event {event_type_id}")


def _rename_enum(path: Path, event_type_id: int, name: str) -> None:
    with h5py.File(path, "r+") as h5:
        data = h5[EVENT_ENUM][()]
        (k,) = np.flatnonzero(data["id"] == event_type_id)
        data[k]["name"] = name.encode()
        h5[EVENT_ENUM][k] = data[k]


def _refuses(path: Path, code: str, check=None) -> None:
    with h5py.File(path, "r") as h5, pytest.raises(UnifiedH5ContractError, match=code):
        (check or _rule_checks)(h5)


def _admits(path: Path) -> int:
    with h5py.File(path, "r") as h5:
        return _rule_checks(h5)


# --- pins ---------------------------------------------------------------------


def test_preflight_v6_selects_revision_8():
    assert V8 == "unified_h5_admission_v8.json"
    admission = contract(V8)
    assert admission["schema_version"] == 8
    assert admission["versions"]["capacity_preflight"]["schema_version"] == 6
    assert admission["core_definition_pins"]["selection"]["current_producer_catalog"] == "sham_ring_v1"


def test_packaged_contracts_match_the_revision_8_pins():
    admission = contract(V8)
    pins = admission["core_definition_pins"]
    pin = pins["sham_ring_v1"]
    assert "sham_ring_semantics" in pin and "video_overlay_semantics" in pin
    assert "sha256:" + CONTRACT_HASHES[CATALOG] == pin["catalog_file_sha256"]
    assert _canonical_sha256(contract(CATALOG)) == pin["catalog_canonical_json_sha256"]
    assert pin["table_version_map"] == {**catalog_table_versions(OVERLAY_CATALOG), STATES: 2}
    assert pin["table_version_map"] == catalog_table_versions(CATALOG)
    for path, expected in pin["table_definitions"].items():
        definition = table_schema(path, expected["schema_version"])
        definition["path"] = path
        assert _canonical_sha256(definition) == expected["definition_canonical_json_sha256"], path
    binding = admission["admitted_catalog_bindings"]["sham_ring_v1"]
    assert binding["citrus_commit"] == "9bb02d7574f73c2980c17f98c94941ca6634e968"
    assert "sha256:" + CONTRACT_HASHES[POLICY] == binding["producer_policy"]["file_sha256"]
    assert _canonical_sha256(contract(POLICY)) == binding["producer_policy"]["canonical_json_sha256"]
    for pinned in (binding["capacity_preflight_schema"], admission["capacity_preflight_definition_pin"]):
        assert "sha256:" + CONTRACT_HASHES[PREFLIGHT_V6] == pinned["file_sha256"]
        assert _canonical_sha256(contract(PREFLIGHT_V6)) == pinned["canonical_json_sha256"]
    # Every older pin and binding is revision 7's, byte for byte.
    v7 = contract(V7)
    for name, value in v7["core_definition_pins"].items():
        if name != "selection":
            assert pins[name] == value, name
    for name, value in v7["admitted_catalog_bindings"].items():
        if isinstance(value, dict) and "issued_by_revision" in value:
            assert admission["admitted_catalog_bindings"][name] == value, name
    for section in ("resource_profile", "table_storage", "required_operations", "delivery", "digest_encodings"):
        assert admission[section] == v7[section], section


def test_the_states_v2_contract_matches_the_catalog_table():
    states = contract("video_tracking_overlay_states_v2.json")
    definition = table_schema(STATES, 2)
    assert states["itemsize"] == definition["itemsize"] == 168
    assert [(f["name"], f["dtype"], f.get("count", 1)) for f in states["fields"]] == [
        (f["name"], f["dtype"], f.get("count", 1)) for f in definition["fields"]
    ]
    v1 = table_schema(STATES, 1)
    assert definition["fields"][:-1] == v1["fields"]
    assert (definition["fields"][-1]["name"], definition["fields"][-1]["offset"]) == ("sham_ring_mask", 160)


def test_the_event_table_is_pairing_revision_6s():
    table = event_classes()
    assert len(table) == 44
    assert {i for i, (_, kind) in table.items() if kind == "step_level"} == {
        24, 25, 26, 29, 30, 31, 32, 87, 88, 103, 104
    }
    assert {i for i, (_, kind) in table.items() if kind == "never_emitted"} == {37, 38, 41, 42, 46, 47}
    assert table[114] == ("CHASER_SCHEDULE_PLANNED", "per_chaser")


def test_vendored_witnesses_are_the_published_bytes(admitted):
    for name, digest in FIXTURE_SHA256.items():
        assert _sha(V7_H5 / name) == digest, name
    assert _sha(admitted) == ADMITTED_H5_SHA256
    manifest = json.loads((VARIANTS / "manifest.json").read_text())
    assert sorted(f["file"] for f in manifest["files"]) == sorted(
        p.name.removesuffix(".gz") for p in VARIANTS.glob("*.h5.gz")
    )
    for entry in manifest["files"]:
        gz = VARIANTS / (entry["file"] + ".gz")
        assert "sha256:" + _sha(gz) == entry["gz_sha256"]
        assert "sha256:" + hashlib.sha256(gzip.decompress(gz.read_bytes())).hexdigest() == entry["sha256"]


# --- the Citrus witnesses -----------------------------------------------------


def test_the_admitted_witnesses_pass_every_revision_8_check(tmp_path, admitted):
    assert _admits(admitted) > 0
    for entry in json.loads((VARIANTS / "manifest.json").read_text())["files"]:
        assert _admits(_variant(tmp_path, entry["file"].removesuffix(".h5"))) > 0, entry["file"]


def test_the_v7_witness_protocol_is_admitted_as_semantic_v7(admitted):
    with h5py.File(admitted, "r") as h5:
        snapshot, _ = validate_protocol(h5, STIMULUS_ANGLE_CONVENTION, True)
    assert snapshot.semantic_payload["normalization_policy"] == V7_POLICY
    assert snapshot.trial_index_schema_version == 5


@pytest.fixture(scope="module")
def derived(tmp_path_factory) -> Path:
    """The 23 refused files, re-derived with the vendored Citrus generator."""

    root = tmp_path_factory.mktemp("derived")
    source = _unzip(V7_H5 / ADMITTED, root / "admitted.h5")
    generator = str(V7_H5 / "generate_v7_h5_fixtures.py")
    subprocess.run([sys.executable, "-I", generator, "derive", str(source), str(root / "out")],
                   check=True, capture_output=True)
    return root / "out"


def test_derive_reproduces_the_manifest(derived):
    manifest = json.loads((derived / "manifest.json").read_text())
    vendored = json.loads((V7_H5 / "manifest_derived_h5py.json").read_text())
    if manifest != vendored:  # h5py/HDF5 byte layout may differ; the outcomes may not
        strip = lambda m: [{k: v for k, v in f.items() if k != "sha256"} for f in m["files"]]  # noqa: E731
        assert strip(manifest) == strip(vendored)
    refused = [f["file"] for f in vendored["files"] if f["expected"] == "refused"]
    assert sorted(refused) == sorted(TARGETS)


@pytest.mark.parametrize("name", sorted(TARGETS))
def test_every_derived_file_is_refused_for_its_rule(derived, name):
    target = TARGETS[name]
    allowed = target if isinstance(target, tuple) else (target,)
    message = _refusal(derived / name)
    assert message.split(":", 1)[0] in allowed, message


def test_the_derived_admitted_copy_is_admitted(derived):
    assert _admits(derived / "admitted_v7_test_and_moving_sham.h5") > 0


@pytest.mark.skipif("CITRUS_V6_PILOT_H5" not in os.environ, reason="the v6 case needs the real pilot H5")
def test_the_v6_pilot_case(tmp_path):
    """Real fish data: only on a reviewer's request, in tmp_path, never vendored."""

    case = json.loads((V7_H5 / "v6_case.json").read_text())
    pilot = Path(os.environ["CITRUS_V6_PILOT_H5"])
    out = tmp_path / "v6"
    subprocess.run([sys.executable, "-I", str(V7_H5 / "generate_v7_h5_fixtures.py"), "derive-v6",
                    str(pilot), case["source_sha256"], str(out)], check=True, capture_output=True)
    refused = out / "refused_v6_with_chaser_role.h5"
    assert "sha256:" + _sha(refused) == case["files"][0]["sha256"]
    with h5py.File(pilot, "r") as h5:
        validate_chaser_runtime(h5, semantic_policy(h5))
    with h5py.File(refused, "r") as h5, pytest.raises(UnifiedH5ContractError, match="chaser_role_before_v7"):
        validate_chaser_runtime(h5, semantic_policy(h5))


# --- the refusals Palette's own tests must construct (rev 8 md) ----------------


def test_semantic_v7_only_under_sham_ring_v1(admitted):
    with h5py.File(admitted, "r") as h5:
        assert validate_semantic_v7_catalog(h5, SHAM_RING) == V7_POLICY
        with pytest.raises(UnifiedH5ContractError, match="semantic_v7_catalog_mismatch"):
            validate_semantic_v7_catalog(h5, VIDEO_OVERLAY)


def test_sham_ring_v1_requires_semantic_v7(admitted):
    _edit_json(admitted, SEMANTIC, lambda s: s.update(normalization_policy=V6_POLICY))
    with h5py.File(admitted, "r") as h5:
        with pytest.raises(UnifiedH5ContractError, match="semantic_v7_catalog_mismatch"):
            validate_semantic_v7_catalog(h5, SHAM_RING)
        assert validate_semantic_v7_catalog(h5, VIDEO_OVERLAY) == V6_POLICY


def test_a_sham_ring_v1_file_without_a_semantic_identity_is_refused(admitted):
    with h5py.File(admitted, "r+") as h5:
        del h5[SEMANTIC]
    with h5py.File(admitted, "r") as h5:
        with pytest.raises(UnifiedH5ContractError, match="semantic_v7_catalog_mismatch"):
            validate_semantic_v7_catalog(h5, SHAM_RING)


def test_overlay_settings_version_follows_the_binding(admitted):
    with h5py.File(admitted, "r") as h5:
        settings = read_json(h5, SETTINGS)
        with pytest.raises(UnifiedH5ContractError, match="overlay_settings_version_mismatch"):
            validate_settings(h5, settings, camera_serial="harness-camera", pose_enabled=False, version=1)
        downgraded = {k: v for k, v in settings.items() if k not in ("video_px_per_canvas_px", "sham_outline")}
        with pytest.raises(UnifiedH5ContractError, match="overlay_settings_version_mismatch"):
            validate_settings(h5, {**downgraded, "schema_version": 1}, camera_serial="harness-camera",
                              pose_enabled=False, version=2)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["sham_outline"].update(width_px=3),
        lambda s: s["sham_outline"].update(color_rgba8=[0, 0, 0, 254]),
        lambda s: s["sham_outline"].update(extra=1),
        lambda s: s.update(video_px_per_canvas_px=1.0),
        lambda s: s.update(unexpected=True),
    ],
)
def test_settings_v2_constants_and_closed_keys(admitted, change):
    with h5py.File(admitted, "r") as h5:
        settings = read_json(h5, SETTINGS)
    change(settings)
    with pytest.raises(UnifiedH5ContractError, match="overlay_settings_v2_invalid"):
        validate_settings_v2_shape(settings)


def test_a_pinned_id_under_a_renamed_enum_name_is_unlisted(admitted):
    _rename_enum(admitted, 35, "APPROACHING_RENAMED")
    _refuses(admitted, "v7_chaser_event_unlisted:names_differ:id=35")


def test_a_chaser_name_whose_id_is_not_in_the_table_is_unlisted(admitted):
    # LOG_MESSAGE (22) rows exist; renaming its enum entry selects them.
    _rename_enum(admitted, 22, "CHASER_LOG_MESSAGE")
    _refuses(admitted, "v7_chaser_event_unlisted:id=22")


def test_chaser_keys_inside_a_non_chase_trial_row_are_refused(admitted):
    def strip_top(details):
        details.pop("chaser_index")
        details.pop("chaser_role")

    # Kind 0 (UNKNOWN) is not a chase row; its start/end keep the chaser keys.
    _edit_trial(admitted, strip_top, trial_kind_id=0)
    _refuses(admitted, "v7_trial_row_details_mismatch:non_chase_trial=1")


def test_a_clean_non_chase_trial_row_is_admitted(admitted):
    def strip_all(details):
        for part in (details, details["start"], details["end"]):
            part.pop("chaser_index")
            part.pop("chaser_role")

    _edit_trial(admitted, strip_all, trial_kind_id=0)
    assert _admits(admitted) > 0


def _set_onsets(path: Path, values) -> None:
    with h5py.File(path, "r+") as h5:
        group = h5[PLANNED + "/step_0"]
        for name in ("planned_onsets_s_training", "planned_onsets_s_step"):
            attrs = dict(group[name].attrs)
            del group[name]
            group.create_dataset(name, data=np.asarray(values, dtype="<f8"))
            group[name].attrs.update(attrs)
        group.attrs.modify("n_chases", np.int32(len(values)))


def test_training_onsets_must_be_strictly_ascending(admitted):
    _set_onsets(admitted, [0.9, 0.5])
    _refuses(admitted, "v7_planned_group_invalid:step_0:planned_onsets_s_training_not_ascending")


@pytest.mark.parametrize("name", ["step_7", "step_00", "extra"])
def test_a_planned_group_for_no_chaser_step_is_refused(admitted, name):
    with h5py.File(admitted, "r+") as h5:
        h5.copy(h5[PLANNED + "/step_0"], PLANNED + "/" + name)
    _refuses(admitted, f"v7_planned_group_invalid:unexpected:{name}")


@pytest.mark.parametrize(
    ("change", "detail"),
    [
        (lambda d: d.update(extra_key=1), "keys"),
        (lambda d: d.pop("effective_wander_rng_seed"), "keys"),
        (lambda d: d.update(planned_group_parent="/protocol/planned/chaser"), "planned_group_parent"),
        (lambda d: d.update(effective_wander_rng_seed=-1), "effective_wander_rng_seed"),
        (lambda d: d.update(schedule_mode="bernoulli_v1"), "schedule_equivalence"),
    ],
)
def test_the_schedule_planned_event_matches_the_planned_group(admitted, change, detail):
    _edit_event(admitted, 114, change)
    _refuses(admitted, f"v7_schedule_planned_mismatch:step=0:{detail}")


def test_a_trial_row_chaser_index_out_of_range_is_refused(admitted):
    def index_5(details):
        for part in (details, details["start"], details["end"]):
            part["chaser_index"] = 5

    _edit_trial(admitted, index_5)
    _refuses(admitted, "v7_chaser_index_out_of_range:trial=1:step=0:chaser_index=5")


def test_a_chaser_index_on_a_non_chaser_step_is_refused(tmp_path):
    path = _variant(tmp_path, "admitted_v7_two_chaser_steps")

    def step_1_not_chaser(index):
        index["steps"][1]["stimulus_family"] = "solid_color"

    _edit_json(path, TRIAL_INDEX, step_1_not_chaser)
    # The step-1 SCHEDULE_PLANNED event carries chaser_index 0 on a step that
    # is no longer a chaser step.
    _refuses(path, "v7_chaser_index_out_of_range:event=114:step=1", lambda h5: validate_chaser_runtime(h5, V7_POLICY))


def _chasers(index):
    return next(s for s in index["steps"] if s["stimulus_family"] == "chaser")["features"]["chasers"]


def test_the_three_count_codes_under_sham_ring_v1(tmp_path):
    many = _unzip(V7_H5 / ADMITTED, tmp_path / "many.h5")
    _edit_json(many, TRIAL_INDEX, lambda i: _chasers(i).extend([_chasers(i)[0]] * 15))
    _refuses(many, "protocol_chaser_count_exceeds_rendered_16:step=0:chasers=17",
             lambda h5: validate_chaser_count_cap(h5, SHAM_RING))

    unknown = _unzip(V7_H5 / ADMITTED, tmp_path / "unknown.h5")
    _edit_json(unknown, TRIAL_INDEX, lambda i: i["steps"][0]["features"].pop("chasers"))
    _refuses(unknown, "protocol_chaser_count_unknown:step=0:index_status='detailed'",
             lambda h5: validate_chaser_count_cap(h5, SHAM_RING))

    differs = _unzip(V7_H5 / ADMITTED, tmp_path / "differs.h5")
    _edit_json(differs, SEMANTIC, lambda s: s["identity"]["steps"][0]["parameters"]["chasers"].pop())
    _refuses(differs, "protocol_chaser_count_semantic_differs:step=0",
             lambda h5: validate_chaser_count_cap(h5, SHAM_RING))

    untyped = _unzip(V7_H5 / ADMITTED, tmp_path / "untyped.h5")
    _edit_json(untyped, SEMANTIC, lambda s: s["identity"]["steps"][0]["parameters"].update(type="none"))
    _refuses(untyped, "protocol_chaser_count_semantic_differs:step=0",
             lambda h5: validate_chaser_count_cap(h5, SHAM_RING))


def test_older_bindings_enforce_only_the_cap_of_16(tmp_path):
    """Jeremy (2026-12-01) decided more than 16 refuses; (2026-12-05) unknown
    is not refused on older bindings; (2026-12-08, agent-contracts #155)
    semantic_differs on older bindings is admitted and flagged."""

    many = _unzip(V7_H5 / ADMITTED, tmp_path / "many.h5")
    _edit_json(many, TRIAL_INDEX, lambda i: _chasers(i).extend([_chasers(i)[0]] * 15))
    _refuses(many, "protocol_chaser_count_exceeds_rendered_16",
             lambda h5: validate_chaser_count_cap(h5, VIDEO_OVERLAY))
    sixteen = _unzip(V7_H5 / ADMITTED, tmp_path / "sixteen.h5")
    _edit_json(sixteen, TRIAL_INDEX, lambda i: _chasers(i).extend([_chasers(i)[0]] * 14))
    unknown = _unzip(V7_H5 / ADMITTED, tmp_path / "unknown.h5")
    _edit_json(unknown, TRIAL_INDEX, lambda i: i["steps"][0]["features"].pop("chasers"))
    admitted = _unzip(V7_H5 / ADMITTED, tmp_path / "admitted.h5")
    # The 16-chaser step's semantic step still names 4: admitted, flagged.
    for path, flags in ((admitted, ()), (sixteen, (DIFFERS,)), (unknown, ())):
        with h5py.File(path, "r") as h5:
            assert validate_chaser_count_cap(h5, VIDEO_OVERLAY) == flags, path.name
    with h5py.File(admitted, "r") as h5:
        assert validate_chaser_count_cap(h5, SHAM_RING) == ()


DIFFERS = "protocol_chaser_count_semantic_differs"

SEMANTIC_DIFFERS_CHANGES = {
    "fewer": lambda s: s["identity"]["steps"][0]["parameters"]["chasers"].pop(),
    "untyped": lambda s: s["identity"]["steps"][0]["parameters"].update(type="none"),
    "no_parameters": lambda s: s["identity"]["steps"][0].pop("parameters"),
    "chasers_not_a_list": lambda s: s["identity"]["steps"][0]["parameters"].update(chasers=None),
    "no_identity_steps": lambda s: s["identity"].pop("steps"),
    "too_few_steps": lambda s: s["identity"].update(steps=[]),
}


@pytest.mark.parametrize("change", SEMANTIC_DIFFERS_CHANGES.values(), ids=SEMANTIC_DIFFERS_CHANGES)
def test_semantic_differs_is_a_flag_under_older_bindings(tmp_path, change):
    """The same test as under sham_ring_v1: refused there, flagged once here."""

    path = _unzip(V7_H5 / ADMITTED, tmp_path / "differs.h5")
    _edit_json(path, SEMANTIC, change)
    with h5py.File(path, "r") as h5:
        assert validate_chaser_count_cap(h5, VIDEO_OVERLAY) == (DIFFERS,)
    _refuses(path, DIFFERS, lambda h5: validate_chaser_count_cap(h5, SHAM_RING))


def test_semantic_differs_on_two_steps_is_flagged_once(tmp_path):
    path = _variant(tmp_path, "admitted_v7_two_chaser_steps")

    def both(semantic):
        for step in semantic["identity"]["steps"][:2]:
            step["parameters"]["chasers"].pop()

    _edit_json(path, SEMANTIC, both)
    with h5py.File(path, "r") as h5:
        assert validate_chaser_count_cap(h5, VIDEO_OVERLAY) == (DIFFERS,)
    _refuses(path, f"{DIFFERS}:step=0", lambda h5: validate_chaser_count_cap(h5, SHAM_RING))


def test_an_unknown_count_is_not_tested_against_the_semantic_step(tmp_path):
    path = _unzip(V7_H5 / ADMITTED, tmp_path / "unknown.h5")
    _edit_json(path, TRIAL_INDEX, lambda i: i["steps"][0]["features"].pop("chasers"))
    _edit_json(path, SEMANTIC, SEMANTIC_DIFFERS_CHANGES["fewer"])
    with h5py.File(path, "r") as h5:
        assert validate_chaser_count_cap(h5, VIDEO_OVERLAY) == ()


def test_more_than_16_still_refuses_before_any_flag_under_older_bindings(tmp_path):
    path = _unzip(V7_H5 / ADMITTED, tmp_path / "many.h5")
    _edit_json(path, TRIAL_INDEX, lambda i: _chasers(i).extend([_chasers(i)[0]] * 15))
    _refuses(path, "protocol_chaser_count_exceeds_rendered_16:step=0:chasers=17",
             lambda h5: validate_chaser_count_cap(h5, VIDEO_OVERLAY))


def test_without_the_semantic_dataset_older_bindings_raise_no_flag(tmp_path):
    """The protocol contract refuses that file; the count cap leaves it to it."""

    path = _unzip(V7_H5 / ADMITTED, tmp_path / "no_semantic.h5")
    with h5py.File(path, "r+") as h5:
        del h5[SEMANTIC]
        assert validate_chaser_count_cap(h5, VIDEO_OVERLAY) == ()
    _refuses(path, f"missing_json_dataset:{SEMANTIC}", lambda h5: validate_chaser_count_cap(h5, SHAM_RING))


def test_admission_merges_the_chaser_flag_with_the_calibration_flags(tmp_path, monkeypatch):
    """Sorted and distinct, in the claims only when non-empty (agent-contracts #155)."""

    calibration = ["imaging_configuration_dish_instance_check_not_done",
                   "imaging_configuration_placement_check_not_done"]
    monkeypatch.setattr(admission_module, "validate_chaser_count_cap", lambda h5, binding: (DIFFERS,))
    monkeypatch.setattr(admission_module, "validate_calibration_imaging", lambda h5, policy: list(calibration))
    path = emit_fixture(tmp_path, "base")
    with h5py.File(path, "r") as h5:
        result = validate_unified_h5_artifact(h5, source_h5=path, finalization_receipt=receipt_for("base"))
    expected = sorted([*calibration, DIFFERS])
    assert result.admission_flags == tuple(expected)
    assert result.manifest_claims()["admission_flags"] == expected


def test_the_base_fixture_admission_raises_no_chaser_flag(tmp_path):
    path = emit_fixture(tmp_path, "base")
    with h5py.File(path, "r") as h5:
        result = validate_unified_h5_artifact(h5, source_h5=path, finalization_receipt=receipt_for("base"))
    assert DIFFERS not in result.admission_flags


# --- protocol-identity-intake's two positives ---------------------------------


def test_a_chase_row_ended_by_the_logger_session_end_is_admitted(tmp_path, admitted):
    """CloseActiveRuntimeTrials writes exactly {"reason":"SESSION_END"} (id 7)."""

    _edit_trial(admitted, lambda d: d.update(end={"reason": "SESSION_END"}), end_reason_id=7)
    assert _admits(admitted) > 0
    stopped = _variant(tmp_path, "admitted_v7_chase_ended_by_session_end")
    _edit_trial(stopped, lambda d: d.update(end={"reason": "SESSION_END"}))
    assert _admits(stopped) > 0
    # Any other key, or the same end on a row not ended at 7, is refused.
    extra = _unzip(V7_H5 / ADMITTED, tmp_path / "extra.h5")
    _edit_trial(extra, lambda d: d.update(end={"reason": "SESSION_END", "completed": False}), end_reason_id=7)
    _refuses(extra, "v7_trial_row_details_mismatch:trial=1:session_end")
    not_7 = _unzip(V7_H5 / ADMITTED, tmp_path / "not7.h5")
    _edit_trial(not_7, lambda d: d.update(end={"reason": "SESSION_END"}))
    _refuses(not_7, "v7_trial_row_details_mismatch:trial=1:session_end_reason_not_7")


def test_a_chase_row_on_a_later_chaser_step_is_joined_to_that_step(tmp_path):
    """A chase row on step_index 1 is checked against step 1's chasers and roles."""

    later = _variant(tmp_path, "admitted_v7_two_chaser_steps")
    _edit_trial(later, lambda d: None, step_index=1)
    assert _admits(later) > 0

    swapped = tmp_path / "swapped.h5"
    shutil.copyfile(later, swapped)

    def swap_step_1_roles(index):
        chasers = index["steps"][1]["features"]["chasers"]
        chasers[0]["role"], chasers[1]["role"] = chasers[1]["role"], chasers[0]["role"]

    _edit_json(swapped, TRIAL_INDEX, swap_step_1_roles)
    # Step 0's sealed roles are unchanged, so only the join to step 1 refuses.
    _refuses(swapped, "v7_chaser_role_differs_from_sealed:trial=1",
             lambda h5: validate_chaser_runtime(h5, V7_POLICY))


# --- before v7 ----------------------------------------------------------------


def test_chaser_role_is_refused_under_v6(admitted):
    with h5py.File(admitted, "r") as h5, pytest.raises(UnifiedH5ContractError, match="chaser_role_before_v7"):
        validate_chaser_runtime(h5, V6_POLICY)


def test_v6_details_without_role_and_unparseable_details_are_admitted(admitted):
    with h5py.File(admitted, "r+") as h5:
        for path in (EVENTS, TRIALS):
            data = h5[path][()]
            for k, row in enumerate(data):
                text = bytes(row["details_json"]).split(b"\0", 1)[0]
                try:
                    details = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(details, dict):
                    continue
                for part in (details, details.get("start"), details.get("end")):
                    if isinstance(part, dict):
                        part.pop("chaser_role", None)
                data[k]["details_json"] = json.dumps(details).encode()
            # The truncated CHASER_SCHEDULE_PLANNED of v6 files stays admitted.
            if path == EVENTS:
                (k,) = np.flatnonzero(data["event_type_id"] == 114)
                data[k]["details_json"] = bytes(data[k]["details_json"])[:20]
            h5[path][...] = data
    with h5py.File(admitted, "r") as h5:
        validate_chaser_runtime(h5, V6_POLICY)


# --- binding selection --------------------------------------------------------


def _binding_file(tmp_path, *, overlay_version: int | None) -> Path:
    path = tmp_path / f"binding_{overlay_version}.h5"
    with h5py.File(path, "w") as h5:
        if overlay_version is not None:
            h5.create_dataset(STATES, shape=(0,), dtype="u1")
            h5[STATES].attrs["schema_version"] = np.uint64(overlay_version)
    return path


def _preflight(catalog_id: str, declared_overlay: bool) -> dict:
    tables = [{"path": STATES}] if declared_overlay else []
    return {"schema_version": 6, "catalog_id": catalog_id, "tables": tables}


SHAM_POLICY = CONTRACT_HASHES[POLICY]
OVERLAY_POLICY = CONTRACT_HASHES["unified_h5_producer_policy_543102f7.json"]


def test_sham_ring_v1_is_selected_by_map_and_catalog_id(tmp_path):
    with h5py.File(_binding_file(tmp_path, overlay_version=2), "r") as h5:
        binding = admitted_binding(h5, SHAM_POLICY, _preflight("sham_ring_v1", True))
    assert binding["catalog"] == "sham_ring_v1"
    assert binding["admission"] == V8
    assert binding["preflight_schema"] == PREFLIGHT_V6
    assert binding["admits_sham_ring"] is True
    assert binding["admits_video_overlay"] is True
    assert binding["admits_heading_split"] is True
    assert binding["stimulus_angle_convention"] == STIMULUS_ANGLE_CONVENTION


def test_video_overlay_v1_stays_admitted_under_revision_8(tmp_path):
    with h5py.File(_binding_file(tmp_path, overlay_version=1), "r") as h5:
        binding = admitted_binding(h5, OVERLAY_POLICY, _preflight("video_overlay_v1", True))
    assert binding["catalog"] == "video_overlay_v1"
    assert binding["admits_sham_ring"] is False


@pytest.mark.parametrize(
    ("overlay_version", "catalog_id", "policy", "reason"),
    [
        (2, "video_overlay_v1", OVERLAY_POLICY, "catalog_id_mismatch"),
        (1, "sham_ring_v1", SHAM_POLICY, "catalog_id_mismatch"),
        (None, "video_overlay_v1", SHAM_POLICY, "capacity_preflight_producer_policy"),
        (None, "sham_ring_v1", OVERLAY_POLICY, "capacity_preflight_producer_policy"),
    ],
)
def test_overlay_version_and_catalog_id_must_agree(tmp_path, overlay_version, catalog_id, policy, reason):
    path = _binding_file(tmp_path, overlay_version=overlay_version)
    with h5py.File(path, "r") as h5, pytest.raises(UnifiedH5ContractError, match=reason):
        admitted_binding(h5, policy, _preflight(catalog_id, overlay_version is not None))


def test_without_the_overlay_catalog_id_alone_tells_the_bindings_apart(tmp_path):
    with h5py.File(_binding_file(tmp_path, overlay_version=None), "r") as h5:
        assert admitted_binding(h5, SHAM_POLICY, _preflight("sham_ring_v1", False))["catalog"] == "sham_ring_v1"
        assert admitted_binding(h5, OVERLAY_POLICY, _preflight("video_overlay_v1", False))["catalog"] == (
            "video_overlay_v1"
        )


def test_the_preflight_v6_schema_names_the_sham_ring_binding():
    schema = json.dumps(contract(PREFLIGHT_V6))
    assert '"sham_ring_v1"' in schema
    assert SHAM_POLICY in schema


# --- the overlay states path on a sealed revision 7 witness -------------------


def _as_sham_ring(path: Path) -> None:
    """The video_overlay_v1 witness rewritten as states v2 + settings v2."""

    with h5py.File(path, "r+") as h5:
        states = h5[STATES]
        attrs = dict(states.attrs)
        rows = states[()]
        v2 = np.dtype({
            "names": list(rows.dtype.names) + ["sham_ring_mask"],
            "formats": [rows.dtype.fields[n][0] for n in rows.dtype.names] + ["<u8"],
            "offsets": [rows.dtype.fields[n][1] for n in rows.dtype.names] + [160],
            "itemsize": 168,
        })
        rewritten = np.zeros(rows.shape, dtype=v2)
        for name in rows.dtype.names:
            rewritten[name] = rows[name]
        del h5[STATES]
        h5.create_dataset(STATES, data=rewritten)
        h5[STATES].attrs.update({**attrs, "schema_version": np.uint64(2)})
        settings = json.loads(h5[SETTINGS][()])
        settings.update(
            schema_version=2,
            video_px_per_canvas_px=1,
            sham_outline={
                "color_rgba8": [0, 0, 0, 255],
                "width_px": 2,
                "radius_rule": "chaser_state_chaser_radius_px_outer_edge_v1",
                "drawn_when": "sham_chaser_state_row_present_v1",
            },
        )
        _write_json(h5, SETTINGS, settings)


def test_the_overlay_states_v2_path_runs_every_states_invariant(tmp_path):
    from fisheye.shared.unified_h5.correspondence import validate_component_correspondence

    path = tmp_path / "overlay.h5"
    shutil.copyfile(OVERLAY_V1 / "video_overlay_v1_complete.h5", path)
    _as_sham_ring(path)
    with h5py.File(path, "r") as h5:
        serial = validate_component_correspondence(h5).camera_serial
        # No chaser rows: every mask must be 0.
        assert validate_video_overlay_states(h5, SHAM_RING, camera_serial=serial) == {
            "rows": 4, "superseded_box_rows": 0,
        }
        # Revision 7 refuses settings v2.
        with pytest.raises(UnifiedH5ContractError, match="overlay_settings_version_mismatch"):
            validate_video_overlay_states(h5, VIDEO_OVERLAY, camera_serial=serial)
    with h5py.File(path, "r+") as h5:
        data = h5[STATES][()]
        data["sham_ring_mask"][0] = 2
        h5[STATES][...] = data
    with h5py.File(path, "r") as h5, pytest.raises(UnifiedH5ContractError, match="overlay_sham_ring_mask_mismatch"):
        validate_video_overlay_states(h5, SHAM_RING, camera_serial=serial)


# --- semantic v7 in the protocol contract (pairing revision 6) ----------------

CASES = json.loads(
    (Path(__file__).resolve().parents[3] / "src/fisheye/shared/contracts/citrus_palette_semantic_v7_cases.json")
    .read_text()
)["cases"]
PAIRING = json.loads(
    (Path(__file__).resolve().parents[3] / "src/fisheye/shared/contracts/citrus_palette_semantic_policy_pairing_v6.json")
    .read_text()
)


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _trial(value) -> dict:
    return json.loads(value) if isinstance(value, str) else json.loads(json.dumps(value))


def _validate(semantic_json: str, trial_index):
    trial = _trial(trial_index)
    trial = {**trial, "protocol_semantic_hash": _hash(semantic_json)}
    trial_json = json.dumps(trial, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return validate_protocol_semantic_snapshot(
        semantic_hash=_hash(semantic_json),
        semantic_json=semantic_json,
        trial_index_json=trial_json,
        trial_index_hash=_hash(trial_json),
        snapshot_schema_version=2,
        snapshot_policy_id="citrus.protocol.snapshot.v2",
        stimulus_angle_convention=STIMULUS_ANGLE_CONVENTION,
    )


def test_pairing_revision_6_pairs_v7_with_trial_index_v5():
    assert PAIRING["revision"] == 6
    assert PROTOCOL_TRIAL_INDEX_BY_ANGLE_V1_POLICY[V7_POLICY] == PROTOCOL_TRIAL_INDEX_BY_ANGLE_V1_POLICY[V6_POLICY]
    assert V7_POLICY in PROTOCOL_SEMANTIC_Z_EFF_SOURCE_POLICIES
    angle = [p for p in PAIRING["pairings"] if p["stimulus_angle_convention"] == STIMULUS_ANGLE_CONVENTION]
    assert angle[-1]["semantic_normalization_policies"] == [V6_POLICY, V7_POLICY]
    removed = {r["intake_rule"] for r in PAIRING["semantic_v7"]["role_rules"]["removed_from_v6"]}
    assert removed == {"S3", "T1"}
    assert "N16" in PAIRING["semantic_v7"]["role_rules"]["intake_recheck"]
    assert CHASER_ROLE_INTAKE_CODES["N16"] == "protocol_chaser_count_exceeds_rendered_16"


ADMITTED_V7 = [
    (case["case_id"], identity["render_rate_hz"])
    for case in CASES
    if case["v7"]["outcome"] == "admitted"
    for identity in case["v7"]["identities"]
]


@pytest.mark.parametrize(("case_id", "rate"), ADMITTED_V7)
def test_the_admitted_v7_cases_are_admitted(case_id, rate):
    case = next(c for c in CASES if c["case_id"] == case_id)
    identity = next(i for i in case["v7"]["identities"] if i["render_rate_hz"] == rate)
    assert _hash(identity["canonical_json"]) == identity["protocol_semantic_hash"]
    snapshot = _validate(identity["canonical_json"], identity["protocol_trial_index_json"])
    assert snapshot.semantic_payload["normalization_policy"] == V7_POLICY
    assert snapshot.stimulus_render_rate_hz == rate


@pytest.mark.parametrize(
    ("case_id", "v6_rule"),
    [(c["case_id"], c["v6"]["rule"]) for c in CASES if c["v7"]["outcome"] == "admitted" and c["v6"]["outcome"] == "refused"],
)
def test_v7_drops_s3_and_t1(case_id, v6_rule):
    case = next(c for c in CASES if c["case_id"] == case_id)
    trial = _trial(case["v7"]["identities"][0]["protocol_trial_index_json"])
    assert chaser_role_intake_errors(trial, recipe_v7=True) == []
    assert v6_rule in {e.split(" ")[0] for e in chaser_role_intake_errors(trial)}


def test_v7_refuses_more_than_16_chasers_at_intake():
    case = next(c for c in CASES if c["case_id"] == "admitted_moving_sham")
    trial = _trial(case["v7"]["identities"][0]["protocol_trial_index_json"])
    _chasers(trial).extend([dict(_chasers(trial)[0])] * 16)
    assert chaser_role_intake_errors(trial, recipe_v7=True)[0].startswith("N16 ")


@pytest.mark.parametrize("rule", ["S1", "S2", "S4", "S5", "S6"])
def test_v7_keeps_the_sham_rules(rule):
    case = next(c for c in CASES if c["case_id"] == "admitted_moving_sham")
    trial = _trial(case["v7"]["identities"][0]["protocol_trial_index_json"])
    step = next(s for s in trial["steps"] if s["stimulus_family"] == "chaser")
    features = step["features"]
    sham = next(c for c in features["chasers"] if c["role"] == "sham")
    elements = features["appearance"]["elements"]
    if rule == "S1":
        elements[f"chaser_{sham['chaser_index']}"]["resolved_color"]["rgba8"] = [1, 2, 3, 255]
    elif rule == "S2":
        features["background_edge_falloff"] = {"width_mm": 1.0}
    elif rule == "S4":
        sham["appearance"] = {}
    elif rule == "S5":
        features["proximity_feedback"] = {"enabled": True}
    else:
        features["danger_zone"] = {"enabled": True, "draw": True}
    assert rule in {e.split(" ")[0] for e in chaser_role_intake_errors(trial, recipe_v7=True)}
    identity = case["v7"]["identities"][0]
    with pytest.raises(ProtocolSemanticContractError, match=CHASER_ROLE_INTAKE_CODES[rule]):
        _validate(identity["canonical_json"], trial)
