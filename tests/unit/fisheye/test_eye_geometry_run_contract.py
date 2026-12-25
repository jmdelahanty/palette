"""Contract tests for ``analysis/eye_geometry_runs`` (schema, validator, authority)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import zarr

from fisheye.shared.coordinate_identity import (
    OBSERVATION_INSTANCE_DOMAIN,
    build_row_identity_contract,
)
from fisheye.shared.eye_geometry_run_contract import (
    EYE_GEOMETRY_ARRAY_PATHS,
    EYE_GEOMETRY_AUTHORITY_ARRAY_PATHS,
    EYE_GEOMETRY_CANDIDATE_STATUS_ATTR,
    EYE_GEOMETRY_ELLIPSE_DESCRIPTOR,
    EYE_GEOMETRY_MANIFEST_ATTR,
    EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_ISSUE,
    EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE,
    EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT,
    EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE,
    EYE_GEOMETRY_PIXELS_VERIFIED_CANDIDATE,
    EYE_GEOMETRY_ROWS_PER_SHARD,
    EYE_GEOMETRY_RUNS_PARENT,
    EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR,
    EyeGeometryRunContractError,
    build_eye_geometry_run_authority,
    build_pixel_provider_record,
    build_pixel_source_binding,
    encode_eye_geometry_reasons,
    eye_geometry_array_layout,
    eye_geometry_write_row_block,
    pre_release_descriptor_refusal,
    validate_eye_geometry_run,
    validate_eye_geometry_run_authority,
)
from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
    STORED_POINT_CONVENTION_KEY,
)
from fisheye.shared.zarr_run_completion import RUN_COMPLETION_STATUS_ATTR
from tests.unit.fisheye import eye_geometry_run_fixture as fixture_module
from tests.unit.fisheye.eye_geometry_run_fixture import (
    PRE_RELEASE_ELLIPSE_DESCRIPTOR,
    pre_release_descriptor_writer,
    reseal_manifest,
    restamp_record,
    write_eye_geometry_run_fixture,
)


@pytest.fixture
def fx(tmp_path):
    return write_eye_geometry_run_fixture(tmp_path / "archive.zarr")


def _codes(fx) -> set[str]:
    return {issue.code for issue in validate_eye_geometry_run(fx.root, fx.run_name)}


def _identity(fx) -> dict:
    return copy.deepcopy(dict(fx.run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR]))


def _restamp_identity(fx, identity: dict) -> None:
    restamp_record(fx.run, EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR, identity)
    reseal_manifest(fx)


# ---------------------------------------------------------------- valid runs


def test_fixture_validates_clean_and_is_selector_ineligible(fx) -> None:
    assert validate_eye_geometry_run(fx.root, fx.run_name) == ()
    attrs = fx.run.attrs
    assert attrs["stage_selector_eligible"] is False
    assert attrs[RUN_COMPLETION_STATUS_ATTR] == "complete"
    assert attrs[EYE_GEOMETRY_CANDIDATE_STATUS_ATTR] == EYE_GEOMETRY_PIXELS_VERIFIED_CANDIDATE
    parent = dict(fx.root[EYE_GEOMETRY_RUNS_PARENT].attrs)
    assert "latest" not in parent and "latest_complete" not in parent
    assert set(fx.run["components"].group_keys()) == {"eye_left", "eye_right"}


def test_unverified_pixel_fixture_is_a_valid_labelled_candidate(tmp_path) -> None:
    fx = write_eye_geometry_run_fixture(tmp_path / "a.zarr", record_pixel_digest=False)
    assert validate_eye_geometry_run(fx.root, fx.run_name) == ()
    assert fx.run.attrs[EYE_GEOMETRY_CANDIDATE_STATUS_ATTR] == EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE
    pixel = fx.run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR]["pixel_source"]
    assert pixel["pixels_verified"] is False
    assert pixel["unverified_reason"] == "mask_run_records_no_pixel_digest"


def test_sharded_fixture_uses_owner_layout(tmp_path) -> None:
    rows = 300
    fx = write_eye_geometry_run_fixture(tmp_path / "a.zarr", row_count=rows)
    assert validate_eye_geometry_run(fx.root, fx.run_name) == ()
    for path in EYE_GEOMETRY_ARRAY_PATHS:
        chunks, shards = eye_geometry_array_layout(path, rows)
        node = fx.run[path]
        assert tuple(node.chunks) == chunks and tuple(node.shards) == shards
    assert eye_geometry_array_layout("instance_key", 10) == ((10,), None)
    assert eye_geometry_array_layout("components/eye_left/ellipse_params", 10**6) == (
        (256, 5),
        (EYE_GEOMETRY_ROWS_PER_SHARD, 5),
    )
    assert eye_geometry_write_row_block(10**6) == EYE_GEOMETRY_ROWS_PER_SHARD


def test_written_values_round_trip(fx) -> None:
    for path, values in fx.arrays.items():
        np.testing.assert_array_equal(np.asarray(fx.run[path][...]), values)
    success = np.asarray(fx.run["components/eye_left/ellipse_success"][...])
    params = np.asarray(fx.run["components/eye_left/ellipse_params"][...])
    assert np.isnan(params[~success]).all() and np.isfinite(params[success]).all()


# ------------------------------------------------- grammar shared with others


def test_descriptor_shares_subject_shape_ellipse_layout(tmp_path) -> None:
    """The fields that make one numeric layout agree with subject shape's."""

    from fisheye.shared.subject_shape_coordinate_publication import _geometry_specs

    run = zarr.open_group(str(tmp_path / "s.zarr"), mode="w")
    run.require_group("components/eye_left").create_array("ellipse_params", shape=(1, 5), dtype="float32")
    spec = _geometry_specs(run, ("eye_left",))["components/eye_left/ellipse_params"]
    layout = EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT
    assert set(layout) == {
        "geometry_type",
        "components",
        "units",
        "pixel_convention",
        "profile_id",
        "angle_semantics",
    }
    assert layout["geometry_type"] == spec["geometry_type"]
    assert tuple(layout["components"]) == spec["components"]
    assert tuple(layout["units"]) == spec["units"]
    assert layout["pixel_convention"] == spec["pixel_convention"]
    # Subject shape's ellipse arrays take the publication's default profile.
    assert "profile_id" not in spec
    assert layout["profile_id"] == "source_camera_image_px.top_left_y_down.v1"
    # The angle convention is the recipe's (and v5/v6's): major axis, [0, 180), y down.
    moments = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.record()["moments"]
    assert layout["angle_semantics"] == moments["theta"]
    for key, value in layout.items():
        assert EYE_GEOMETRY_ELLIPSE_DESCRIPTOR[key] == value, key


def test_descriptor_is_pinned_and_says_moment_equivalent_not_fitted() -> None:
    assert EYE_GEOMETRY_ELLIPSE_DESCRIPTOR == {
        "geometry_type": "ellipse_cxcy_wh_angle",
        "components": ["center_x", "center_y", "width", "height", "angle"],
        "units": ["px", "px", "px", "px", "deg"],
        "pixel_convention": "continuous",
        "profile_id": "source_camera_image_px.top_left_y_down.v1",
        "ellipse_kind": "moment_equivalent_ellipse_same_weighted_second_moments_not_fitted",
        "estimator": "recipe_weighted_second_order_image_moments_of_eye_mask_pixels",
        "center_semantics": "weighted_centroid",
        "width_height_semantics": "4_sqrt_weighted_position_covariance_eigenvalues_major_then_minor",
        "width_height_meaning": (
            "spread_of_weighted_pixels_not_eye_extent_equal_to_full_axis_lengths_"
            "only_for_a_uniformly_filled_ellipse"
        ),
        "angle_semantics": "major_axis_degrees_0_to_180_y_down",
        "angle_axis": "principal_axis_largest_eigenvalue_of_weighted_position_covariance",
    }
    # It agrees with what the registered recipe computes.
    moments = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.record()["moments"]
    assert moments["axes"] == "4_sqrt_covariance_eigenvalues_full_length_px"
    assert EYE_GEOMETRY_ELLIPSE_DESCRIPTOR != PRE_RELEASE_ELLIPSE_DESCRIPTOR


def test_written_run_carries_the_descriptor_everywhere(fx) -> None:
    identity = fx.run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR]
    assert identity["coordinates"]["ellipse_descriptor"] == EYE_GEOMETRY_ELLIPSE_DESCRIPTOR
    for component in ("eye_left", "eye_right"):
        attrs = fx.run[f"components/{component}"].attrs
        assert attrs["ellipse_descriptor"] == EYE_GEOMETRY_ELLIPSE_DESCRIPTOR
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    assert authority["ellipse_descriptor"] == EYE_GEOMETRY_ELLIPSE_DESCRIPTOR


# ------------------------------------------- pre-release descriptor refusal


def _pre_release_fixture(tmp_path, monkeypatch):
    with pre_release_descriptor_writer(monkeypatch):
        fx = write_eye_geometry_run_fixture(tmp_path / "old.zarr")
        # The pre-release writer's own validator accepted it.
        assert validate_eye_geometry_run(fx.root, fx.run_name) == ()
        authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    return fx, authority


def _assert_pre_release_message(message: str) -> None:
    assert "pre-release eye-geometry descriptor" in message
    assert "must be re-made" in message


def test_pre_release_run_is_refused_at_validate_with_the_named_message(tmp_path, monkeypatch) -> None:
    fx, _authority = _pre_release_fixture(tmp_path, monkeypatch)
    identity = fx.run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR]
    assert identity["coordinates"]["ellipse_descriptor"] == PRE_RELEASE_ELLIPSE_DESCRIPTOR
    issues = validate_eye_geometry_run(fx.root, fx.run_name)
    assert [issue.code for issue in issues] == [EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE]
    _assert_pre_release_message(issues[0].message)
    with pytest.raises(EyeGeometryRunContractError, match="pre-release eye-geometry descriptor"):
        build_eye_geometry_run_authority(fx.root, fx.run_name)


def test_pre_release_descriptor_in_component_attrs_alone_is_refused(fx) -> None:
    fx.run["components/eye_right"].attrs["ellipse_descriptor"] = dict(PRE_RELEASE_ELLIPSE_DESCRIPTOR)
    issues = validate_eye_geometry_run(fx.root, fx.run_name)
    assert [(i.code, i.path) for i in issues] == [
        (EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE, "components/eye_right@ellipse_descriptor")
    ]


def test_pre_release_authority_record_is_refused(tmp_path, monkeypatch) -> None:
    fx, authority = _pre_release_fixture(tmp_path, monkeypatch)
    assert authority["ellipse_descriptor"] == PRE_RELEASE_ELLIPSE_DESCRIPTOR
    for issues in (
        validate_eye_geometry_run_authority(authority),
        validate_eye_geometry_run_authority(authority, root=fx.root),
    ):
        assert [i.code for i in issues] == [EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE]
        _assert_pre_release_message(issues[0].message)


# ------------------------------------------------------- pixel provider record


def test_pixel_provider_record_has_closed_forms() -> None:
    assert build_pixel_provider_record("verified_pixel_reader") == {
        "kind": "verified_pixel_reader",
        "factory": None,
    }
    assert build_pixel_provider_record("custom", "pkg.mod:make") == {"kind": "custom", "factory": "pkg.mod:make"}
    assert build_pixel_provider_record("custom", "python_callable_not_named")["factory"] == (
        "python_callable_not_named"
    )
    for kind, factory in (
        ("verified_pixel_reader", "pkg.mod:make"),
        ("custom", None),
        ("custom", "pkg.mod"),
        ("custom", "pkg.mod:make.attr"),
        ("custom", "pkg mod:make"),
        ("in_memory", None),
        (None, None),
    ):
        with pytest.raises(ValueError):
            build_pixel_provider_record(kind, factory)


def test_fixture_records_its_provider_in_identity_and_authority(fx) -> None:
    expected = {"kind": "custom", "factory": "python_callable_not_named"}
    assert fx.run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR]["pixel_provider"] == expected
    assert build_eye_geometry_run_authority(fx.root, fx.run_name)["pixel_provider"] == expected


def test_run_without_a_provider_record_is_refused_by_name(fx) -> None:
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    identity = _identity(fx)
    del identity["pixel_provider"]
    _restamp_identity(fx, identity)
    issues = validate_eye_geometry_run(fx.root, fx.run_name)
    assert [(i.code, i.path) for i in issues] == [
        (EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_ISSUE, "eye_geometry_scientific_identity.pixel_provider")
    ]
    assert "records no pixel provider" in issues[0].message and "must be re-made" in issues[0].message
    assert pre_release_descriptor_refusal(issues) == issues[0].message
    with pytest.raises(EyeGeometryRunContractError, match="records no pixel provider"):
        build_eye_geometry_run_authority(fx.root, fx.run_name)
    # An authority sealed from such a run (no pixel_provider field, resigned).
    from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

    body = {k: v for k, v in authority.items() if k not in {"pixel_provider", "record_sha256"}}
    old = {**body, "record_sha256": canonical_json_sha256(body)}
    for issues in (
        validate_eye_geometry_run_authority(old),
        validate_eye_geometry_run_authority(old, root=fx.root),
    ):
        assert [i.code for i in issues] == [EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_ISSUE]


@pytest.mark.parametrize(
    "forged",
    [
        {"kind": "verified_pixel_reader"},
        {"kind": "verified_pixel_reader", "factory": None, "decode_backend": "x"},
        {"kind": "reader", "factory": None},
        {"kind": "custom", "factory": "not a spec"},
        "verified_pixel_reader",
    ],
)
def test_edited_provider_record_is_refused(fx, forged) -> None:
    identity = _identity(fx)
    identity["pixel_provider"] = forged
    _restamp_identity(fx, identity)
    assert "pixel_provider_invalid" in _codes(fx)
    with pytest.raises(EyeGeometryRunContractError, match="pixel_provider_invalid"):
        build_eye_geometry_run_authority(fx.root, fx.run_name)


def test_provider_record_edit_is_caught_by_identity_digest_and_authority(fx) -> None:
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    identity = _identity(fx)
    identity["pixel_provider"] = {"kind": "verified_pixel_reader", "factory": None}
    # Without resealing: the identity digest no longer reproduces.
    fx.run.attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR] = identity
    assert "scientific_identity_digest_mismatch" in _codes(fx)
    # Resealed everywhere: the run validates, but an authority sealed before is stale.
    _restamp_identity(fx, identity)
    assert validate_eye_geometry_run(fx.root, fx.run_name) == ()
    assert "authority_stale" in {
        i.code for i in validate_eye_geometry_run_authority(authority, root=fx.root)
    }
    # An authority whose provider field is edited fails its own digest or vocabulary.
    assert "authority_digest_mismatch" in {
        i.code
        for i in validate_eye_geometry_run_authority(
            {**authority, "pixel_provider": {"kind": "verified_pixel_reader", "factory": None}}
        )
    }
    from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

    body = {k: v for k, v in authority.items() if k != "record_sha256"}
    body["pixel_provider"] = {"kind": "standard", "factory": None}
    assert ("authority_invalid", "pixel_provider") in {
        (i.code, i.path)
        for i in validate_eye_geometry_run_authority({**body, "record_sha256": canonical_json_sha256(body)})
    }


def test_authority_with_another_descriptor_is_refused(fx) -> None:
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    forged = copy.deepcopy(authority)
    forged["ellipse_descriptor"]["ellipse_kind"] = "fitted_to_outline"
    body = {k: v for k, v in forged.items() if k != "record_sha256"}
    from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

    forged["record_sha256"] = canonical_json_sha256(body)
    issues = validate_eye_geometry_run_authority(forged)
    assert ("authority_invalid", "ellipse_descriptor") in {(i.code, i.path) for i in issues}


def test_reason_codec_is_byte_identical_to_subject_shape() -> None:
    from fisheye.analysis.subject_shape_runs import _encode_reasons

    reasons = ["empty_mask", None, "insufficient_weighted_support", "pixels_unavailable"]
    expected = _encode_reasons([r or "" for r in reasons])
    np.testing.assert_array_equal(encode_eye_geometry_reasons(reasons), expected)
    with pytest.raises(ValueError):
        encode_eye_geometry_reasons(["contour_fallback"])


def test_row_identity_digest_equals_observation_instance_contract(fx) -> None:
    keys = np.asarray(fx.run["instance_key"][...])
    expected = build_row_identity_contract(domain=OBSERVATION_INSTANCE_DOMAIN, values=keys).digest()
    assert fx.run.attrs["row_identity_contract_sha256"] == expected
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    assert authority["row_identity"]["record_sha256"] == expected


# -------------------------------------------------------------- violations


def test_missing_array(fx) -> None:
    del fx.run["components/eye_left"]["weight_sum"]
    assert "array_missing" in _codes(fx)


def test_extra_array(fx) -> None:
    fx.run["components/eye_right"].create_array("contour_ellipse", shape=(fx.row_count,), dtype="float32")
    assert "array_unexpected" in _codes(fx)


def test_extra_group(fx) -> None:
    fx.run.require_group("debug")
    assert "group_unexpected" in _codes(fx)


def test_wrong_dtype(fx) -> None:
    group = fx.run["components/eye_left"]
    del group["reference_level"]
    group.create_array("reference_level", shape=(fx.row_count,), dtype="float64", fill_value=np.nan)
    assert "array_dtype" in _codes(fx)


def test_wrong_shape(fx) -> None:
    group = fx.run["components/eye_right"]
    del group["weight_sum"]
    group.create_array("weight_sum", shape=(fx.row_count + 1,), dtype="float32", fill_value=np.nan)
    assert "array_shape" in _codes(fx)


def test_wrong_layout(fx) -> None:
    group = fx.run["components/eye_right"]
    values = np.asarray(group["weight_sum"][...])
    del group["weight_sum"]
    group.create_array("weight_sum", data=values, chunks=(1,), fill_value=np.nan)
    assert "array_layout" in _codes(fx)


def _successful_row(fx, component: str) -> int:
    success = np.asarray(fx.run[f"components/{component}/ellipse_success"][...])
    return int(np.flatnonzero(success)[0])


def _failed_row(fx, component: str) -> int:
    success = np.asarray(fx.run[f"components/{component}/ellipse_success"][...])
    return int(np.flatnonzero(~success)[0])


def test_success_with_nan_params(fx) -> None:
    row = _successful_row(fx, "eye_left")
    fx.run["components/eye_left/ellipse_params"][row, 4] = np.nan
    assert "success_with_nonfinite_params" in _codes(fx)


def test_failure_with_finite_params(fx) -> None:
    row = _failed_row(fx, "eye_right")
    fx.run["components/eye_right/ellipse_params"][row] = np.asarray([1, 2, 5, 3, 10], np.float32)
    assert "failure_with_finite_params" in _codes(fx)


def test_failure_reason_must_be_registered(fx) -> None:
    row = _failed_row(fx, "eye_left")
    raw = np.zeros(64, np.uint8)
    raw[: len(b"contour_fallback")] = np.frombuffer(b"contour_fallback", np.uint8)
    fx.run["components/eye_left/failure_reason_bytes"][row] = raw
    assert "failure_reason_unregistered" in _codes(fx)


def test_success_row_must_have_no_reason(fx) -> None:
    row = _successful_row(fx, "eye_left")
    fx.run["components/eye_left/failure_reason_bytes"][row] = encode_eye_geometry_reasons(["empty_mask"])[0]
    assert "success_with_reason" in _codes(fx)


def test_tampered_recipe_digest(fx) -> None:
    identity = _identity(fx)
    identity["recipe"]["recipe_sha256"] = "0" * 64
    _restamp_identity(fx, identity)
    assert "recipe_digest_mismatch" in _codes(fx)


def test_unregistered_recipe_id(fx) -> None:
    identity = _identity(fx)
    identity["recipe"]["recipe_id"] = "darkness_weighted_second_moments_in_refined_mask_v0"
    _restamp_identity(fx, identity)
    assert "recipe_unregistered" in _codes(fx)


def test_v1_recipe_relabelled_as_v2_is_refused(fx) -> None:
    """A raster-index (v1) record cannot be sealed under the v2 id, nor v2's id
    and digest with the ruler declaration removed from its record."""

    v2 = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2
    identity = _identity(fx)
    identity["recipe"]["recipe_id"] = v2.recipe_id
    _restamp_identity(fx, identity)
    codes = _codes(fx)
    assert {"recipe_digest_mismatch", "recipe_record_mismatch"} <= codes

    identity = _identity(fx)
    record = v2.record()
    del record[STORED_POINT_CONVENTION_KEY]
    identity["recipe"] = {"recipe_id": v2.recipe_id, "recipe_sha256": v2.digest, "record": record}
    _restamp_identity(fx, identity)
    codes = _codes(fx)
    assert {"recipe_digest_mismatch", "recipe_record_mismatch"} <= codes


def test_wrong_refined_binding(fx) -> None:
    identity = _identity(fx)
    identity["refined_source"]["run_manifest"]["payload_digest"] = "0" * 64
    _restamp_identity(fx, identity)
    assert "refined_binding_mismatch" in _codes(fx)


def test_missing_refined_run(fx) -> None:
    identity = _identity(fx)
    identity["refined_source"]["run_name"] = "elsewhere"
    identity["refined_source"]["run_path"] = "refined_subject_masks_runs/elsewhere"
    _restamp_identity(fx, identity)
    codes = _codes(fx)
    assert "refined_run_missing" in codes and "refined_binding_mismatch" in codes


def test_tampered_manifest_digest(fx) -> None:
    manifest = copy.deepcopy(dict(fx.run.attrs[EYE_GEOMETRY_MANIFEST_ATTR]))
    manifest["owner_uuid"] = "f" * 32
    fx.run.attrs[EYE_GEOMETRY_MANIFEST_ATTR] = manifest
    assert "manifest_digest_mismatch" in _codes(fx)


def test_restamped_manifest_that_misstates_the_run(fx) -> None:
    manifest = copy.deepcopy(dict(fx.run.attrs[EYE_GEOMETRY_MANIFEST_ATTR]))
    manifest["arrays"]["components/eye_left/ellipse_params"]["content_sha256"] = "0" * 64
    restamp_record(fx.run, EYE_GEOMETRY_MANIFEST_ATTR, manifest)
    assert "manifest_stale" in _codes(fx)


def test_array_change_without_reseal_is_stale(fx) -> None:
    row = _successful_row(fx, "eye_right")
    fx.run["components/eye_right/ellipse_params"][row, 4] = 17.0
    assert _codes(fx) == {"manifest_stale"}


def test_pixels_verified_without_digests(fx) -> None:
    identity = _identity(fx)
    identity["pixel_source"]["comparisons"][0]["mask_run_recorded_pixels_sha256"] = None
    _restamp_identity(fx, identity)
    assert "pixels_verified_without_digests" in _codes(fx)


def test_pixel_digest_mismatch(fx) -> None:
    identity = _identity(fx)
    identity["pixel_source"]["comparisons"][0]["consumed_pixels_sha256"] = "1" * 64
    _restamp_identity(fx, identity)
    assert "pixel_digest_mismatch" in _codes(fx)


def test_unverified_label_cannot_hide_a_recorded_digest(fx) -> None:
    identity = _identity(fx)
    pixel = identity["pixel_source"]
    pixel["comparisons"][0]["mask_run_recorded_pixels_sha256"] = None
    pixel["pixels_verified"] = False
    pixel["unverified_reason"] = "mask_run_records_no_pixel_digest"
    _restamp_identity(fx, identity)
    fx.run.attrs[EYE_GEOMETRY_CANDIDATE_STATUS_ATTR] = EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE
    reseal_manifest(fx)
    assert "pixel_mask_digest_mismatch" in _codes(fx)


def _label_untraced(fx) -> None:
    identity = _identity(fx)
    pixel = identity["pixel_source"]
    pixel["comparisons"][0]["mask_run_recorded_pixels_sha256"] = None
    pixel["pixels_verified"] = False
    pixel["unverified_reason"] = "mask_run_pixel_digest_scope_not_traced"
    _restamp_identity(fx, identity)
    fx.run.attrs[EYE_GEOMETRY_CANDIDATE_STATUS_ATTR] = EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE
    reseal_manifest(fx)


def test_untraced_label_is_refused_when_the_scope_is_traceable(fx) -> None:
    # Enforcement correction: the validator re-traces the scope itself, so a
    # binding cannot drop a recorded digest by calling its scope untraced.
    _label_untraced(fx)
    assert {"pixel_mask_digest_mismatch", "unverified_reason_mismatch"} <= _codes(fx)


def test_untraced_digest_scope_is_a_valid_unverified_label(fx) -> None:
    # The raw run's rows no longer match the refined rows by instance key, so
    # the trace cannot prove the recorded digest covers them.
    raw = fx.root[fx.raw_run_path]
    keys = np.asarray(raw["instance_key"][:])
    raw["instance_key"][:] = keys[::-1]
    _label_untraced(fx)
    assert _codes(fx) == set()


def test_trace_requires_mask_crop_rows_to_equal_the_pixel_crop_rows(fx) -> None:
    """Same instance keys, other crop rows: the digest cannot be traced to these pixels."""

    from fisheye.shared.eye_geometry_run_contract import trace_pixel_digest_scopes

    raw = fx.root[fx.raw_run_path]
    rows = np.asarray(raw["source_crop_row_ids"][:])
    raw["source_crop_row_ids"][:] = rows[::-1]
    [scope] = trace_pixel_digest_scopes(fx.root, fx.refined_run_name).scopes
    assert scope.traced is False and scope.recorded_pixels_sha256 is None
    assert scope.trace_detail == "mask source_crop_row_ids differ from the pixel crop rows"
    # The sealed binding still names the recorded digest, which the re-trace refuses.
    assert "pixel_mask_digest_mismatch" in _codes(fx)
    _label_untraced(fx)
    assert _codes(fx) == set()


def test_candidate_status_must_match_pixel_binding(fx) -> None:
    fx.run.attrs[EYE_GEOMETRY_CANDIDATE_STATUS_ATTR] = EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE
    assert "candidate_status_mismatch" in _codes(fx)


def test_pixel_binding_builder_refuses_mismatch() -> None:
    with pytest.raises(ValueError, match="refusing"):
        build_pixel_source_binding(
            pixel_contract_name="orange_mono_pynvvc_luma_uint8_v1",
            crop_run_reference={},
            comparisons=[
                {
                    "row_start": 0,
                    "row_stop": 1,
                    "mask_run_path": "subject_mask_runs/x",
                    "mask_run_recorded_pixels_sha256": "a" * 64,
                    "consumed_pixels_sha256": "b" * 64,
                }
            ],
        )


def test_selector_eligibility_is_forbidden(fx) -> None:
    fx.run.attrs["stage_selector_eligible"] = True
    assert "selector_eligible_forbidden" in _codes(fx)
    fx.root[EYE_GEOMETRY_RUNS_PARENT].attrs["latest"] = fx.run_name
    assert "selector_points_at_candidate" in _codes(fx)


def test_incomplete_run_and_extra_attr(fx) -> None:
    fx.run.attrs[RUN_COMPLETION_STATUS_ATTR] = "running"
    fx.run.attrs["note"] = "x"
    codes = _codes(fx)
    assert {"run_incomplete", "run_attr_unexpected"} <= codes


def test_component_attr_tamper(fx) -> None:
    fx.run["components/eye_left"].attrs["ellipse_method"] = "cv2.fitEllipse_component_contour_min_13_foreground_pixels_v2"
    assert "component_attr_value" in _codes(fx)


def test_row_identity_change_is_refused(fx) -> None:
    keys = np.asarray(fx.run["instance_key"][...])
    keys[0] = keys[0] + np.uint64(99)
    fx.run["instance_key"][...] = keys
    codes = _codes(fx)
    assert "row_identity_invalid" in codes
    with pytest.raises(EyeGeometryRunContractError):
        build_eye_geometry_run_authority(fx.root, fx.run_name)


def test_seal_refuses_invalid_run_and_leaves_it_running(tmp_path, monkeypatch) -> None:
    original = fixture_module._synthetic_eye_rows

    def corrupted(row_count, component):
        values = original(row_count, component)
        values["ellipse_params"][0, 2] = np.nan  # a success row with NaN params
        return values

    monkeypatch.setattr(fixture_module, "_synthetic_eye_rows", corrupted)
    with pytest.raises(EyeGeometryRunContractError) as raised:
        write_eye_geometry_run_fixture(tmp_path / "a.zarr")
    assert "success_with_nonfinite_params" in {i.code for i in raised.value.issues}
    root = zarr.open_group(str(tmp_path / "a.zarr"), mode="r", use_consolidated=False)
    run = root[f"{EYE_GEOMETRY_RUNS_PARENT}/{fixture_module.FIXTURE_RUN_NAME}"]
    assert run.attrs[RUN_COMPLETION_STATUS_ATTR] == "running"


def test_run_name_rule(fx) -> None:
    assert validate_eye_geometry_run(fx.root, "latest")[0].code == "run_name_invalid"
    assert validate_eye_geometry_run(fx.root, "eye_geometry_2026-12-21_00-00-01")[0].code == "run_missing"


# ---------------------------------------------------------------- authority


def test_authority_seals_the_producing_commit_and_dirty_flag(fx) -> None:
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    execution = authority["source_contract_attrs"]["eye_geometry_execution"]
    assert execution["producing_commit"] == fixture_module.FIXTURE_COMMIT
    assert execution["producing_commit_dirty"] is False
    assert validate_eye_geometry_run_authority(authority, root=fx.root) == ()


def test_authority_builds_and_validates(fx) -> None:
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    assert validate_eye_geometry_run_authority(authority) == ()
    assert validate_eye_geometry_run_authority(authority, root=fx.root) == ()
    assert set(authority["allowed_arrays"]) == set(EYE_GEOMETRY_AUTHORITY_ARRAY_PATHS)
    assert authority["recipe"] == {
        "recipe_id": DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.recipe_id,
        "recipe_sha256": DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.digest,
    }
    assert authority["pixels_verified"] is True
    assert authority["normal_reader_authority"] is False
    tampered = dict(authority, pixels_verified=False)
    assert "authority_digest_mismatch" in {i.code for i in validate_eye_geometry_run_authority(tampered)}


@pytest.mark.parametrize("component", ["eye_left", "eye_right"])
@pytest.mark.parametrize("array", ["ellipse_params", "ellipse_success"])
def test_authority_digest_changes_when_a_bound_array_changes(fx, component, array) -> None:
    before = build_eye_geometry_run_authority(fx.root, fx.run_name)
    base = f"components/{component}"
    row = _successful_row(fx, component)
    if array == "ellipse_params":
        fx.run[f"{base}/ellipse_params"][row, 4] = (float(fx.run[f"{base}/ellipse_params"][row, 4]) + 1.0) % 180.0
    else:  # turn a success row into a stored failure
        fx.run[f"{base}/ellipse_success"][row] = False
        fx.run[f"{base}/ellipse_params"][row] = np.nan
        fx.run[f"{base}/failure_reason_bytes"][row] = encode_eye_geometry_reasons(["empty_mask"])[0]
    assert "manifest_stale" in _codes(fx)
    assert "authority_stale" in {
        i.code for i in validate_eye_geometry_run_authority(before, root=fx.root)
    } or "authority_source_invalid" in {
        i.code for i in validate_eye_geometry_run_authority(before, root=fx.root)
    }
    reseal_manifest(fx)
    assert validate_eye_geometry_run(fx.root, fx.run_name) == ()
    after = build_eye_geometry_run_authority(fx.root, fx.run_name)
    assert after["record_sha256"] != before["record_sha256"]
    path = f"{base}/{array}"
    assert after["allowed_arrays"][path]["content_sha256"] != before["allowed_arrays"][path]["content_sha256"]
    assert "authority_stale" in {i.code for i in validate_eye_geometry_run_authority(before, root=fx.root)}


# ------------------------------------------------- pixel trace and binding


def test_pixel_binding_names_the_traced_scope_only(fx) -> None:
    identity = _identity(fx)
    other = fx.root.require_group("subject_mask_runs/unrelated")
    other.attrs.update(dict(fx.root[fx.raw_run_path].attrs))
    identity["pixel_source"]["comparisons"][0]["mask_run_path"] = "subject_mask_runs/unrelated"
    _restamp_identity(fx, identity)
    assert "pixel_scope_mismatch" in _codes(fx)


def test_pixel_binding_needs_a_closed_decode_backend(fx) -> None:
    identity = _identity(fx)
    identity["pixel_source"]["decode_backend"] = "nvdec_somewhere"
    _restamp_identity(fx, identity)
    assert "pixel_binding_invalid" in _codes(fx)
    with pytest.raises(ValueError, match="decode_backend"):
        build_pixel_source_binding(
            pixel_contract_name="orange_mono_pynvvc_luma_uint8_v1",
            crop_run_reference={},
            comparisons=[],
            unverified_reason="mask_run_records_no_pixel_digest",
        )


def test_crop_run_reference_must_be_the_pixel_crop_runs(fx) -> None:
    identity = _identity(fx)
    identity["pixel_source"]["crop_run_reference"]["crop_revision"] = 2
    _restamp_identity(fx, identity)
    assert "pixel_crop_reference_mismatch" in _codes(fx)
    identity["pixel_source"]["crop_run_reference"]["crop_revision"] = 1
    _restamp_identity(fx, identity)
    assert _codes(fx) == set()
    # Re-signing the crop run afterwards is caught too.
    fx.root[f"crop_runs/{fixture_module.FIXTURE_CROP_RUN}"].attrs["crop_revision"] = 3
    assert "pixel_crop_reference_mismatch" in _codes(fx)


def test_standalone_store_validates_with_source_root(tmp_path) -> None:
    import shutil

    fx = write_eye_geometry_run_fixture(tmp_path / "archive.zarr")
    output = tmp_path / "output.zarr"
    out_root = zarr.open_group(str(output), mode="w")
    out_root.require_group(EYE_GEOMETRY_RUNS_PARENT)
    shutil.copytree(
        fx.path / EYE_GEOMETRY_RUNS_PARENT / fx.run_name,
        output / EYE_GEOMETRY_RUNS_PARENT / fx.run_name,
    )
    shutil.rmtree(fx.path / "analysis")
    out_root = zarr.open_group(str(output), mode="r", use_consolidated=False)
    source = zarr.open_group(str(fx.path), mode="r", use_consolidated=False)
    alone = {issue.code for issue in validate_eye_geometry_run(out_root, fx.run_name)}
    assert {"refined_run_missing", "pixel_trace_invalid"} & alone
    assert validate_eye_geometry_run(out_root, fx.run_name, source_root=source) == ()
    authority = build_eye_geometry_run_authority(out_root, fx.run_name, source_root=source)
    assert validate_eye_geometry_run_authority(authority, root=out_root, source_root=source) == ()


def test_component_attrs_are_sealed_in_the_authority(fx) -> None:
    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    for component in ("eye_left", "eye_right"):
        assert authority["component_attrs"][component] == dict(fx.run[f"components/{component}"].attrs)
        assert authority["component_attrs"][component]["ellipse_recipe_sha256"] == (
            DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.digest
        )
    forged = copy.deepcopy(authority)
    forged["component_attrs"]["eye_left"]["ellipse_method"] = "contour_fit"
    body = {k: v for k, v in forged.items() if k != "record_sha256"}
    from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

    forged["record_sha256"] = canonical_json_sha256(body)
    assert "authority_invalid" in {i.code for i in validate_eye_geometry_run_authority(forged)}


def test_authority_against_subset(fx) -> None:
    from fisheye.shared.eye_geometry_run_contract import (
        validate_eye_geometry_run_authority_against_subset as against,
    )

    authority = build_eye_geometry_run_authority(fx.root, fx.run_name)
    # The live run has more arrays than the closed consumer inventory.
    issues = against(authority, fx.run, run_name=fx.run_name, verify_payload=True)
    assert [i.code for i in issues] == ["subset_inventory_mismatch"]
    subset = zarr.open_group(store={}, mode="w")
    group = subset.require_group(f"{EYE_GEOMETRY_RUNS_PARENT}/{fx.run_name}")
    group.attrs.update(dict(fx.run.attrs))
    for component in ("eye_left", "eye_right"):
        group.require_group(f"components/{component}").attrs.update(dict(fx.run[f"components/{component}"].attrs))
    for path in EYE_GEOMETRY_AUTHORITY_ARRAY_PATHS:
        parent, _, name = path.rpartition("/")
        target = group[parent] if parent else group
        target.create_array(name, data=np.asarray(fx.run[path][...]))
    assert against(authority, group, run_name=fx.run_name, verify_payload=True) == ()
    group["components/eye_left"].attrs["ellipse_method"] = "contour_fit"
    assert [i.code for i in against(authority, group, run_name=fx.run_name, verify_payload=True)] == [
        "subset_attrs_mismatch"
    ]
    group["components/eye_left"].attrs["ellipse_method"] = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.recipe_id
    group["components/eye_right/ellipse_success"][0] = not bool(group["components/eye_right/ellipse_success"][0])
    assert against(authority, group, run_name=fx.run_name, verify_payload=False) == ()
    assert [i.code for i in against(authority, group, run_name=fx.run_name, verify_payload=True)] == [
        "subset_array_payload_mismatch"
    ]
    assert [i.code for i in against(authority, group, run_name="eye_geometry_2026-12-21_00-00-01", verify_payload=False)] == [
        "subset_run_mismatch"
    ]
