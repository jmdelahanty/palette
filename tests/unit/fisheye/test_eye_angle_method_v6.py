"""eye_angle_analysis.v6 (subject-shape body frame with keypoint fallback).

Section (a) pins the v5 output produced through the real ``run()`` entry point
to goldens captured at HEAD 3044e0262, before v6 existed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_angle_analysis as eye_angle_analysis
from tests.unit.fisheye import numeric_golden
from tests.unit.fisheye.test_eye_angle_lineage_attrs import (
    _add_eye_keypoint_sources,
    _add_subject_shape_eye_geometry,
    _install_synthetic_canonical_keypoint_publication,
)

# Attrs whose values are identity-bearing contracts (no clocks, hosts or git).
_CONTRACT_ATTRS = (
    "schema_id",
    "schema_version",
    "layout",
    "method",
    "method_version",
    "row_axis",
    "reason_code_map",
    "eye_angle_source_contracts",
    "eye_angle_algorithm_contract",
    "eye_angle_output_schema",
    "eye_angle_variant_schema",
    "eye_angle_array_schema",
    "resolved_head_keypoint_indices",
    "body_frame_schema_id",
    "body_frame_schema_version",
    "body_frame_estimator",
    "body_frame_estimator_version",
    "body_frame_coordinate_space",
    "body_frame_angle_convention",
    "body_frame_source_refs",
)
# Attrs that legitimately vary from run to run.
_VOLATILE_ATTRS = {
    "provenance",
    "eye_angle_timing_summary",
    "duration_seconds",
    "rows_per_second",
    "created_at_utc",
    "palette_run_started_at_utc",
    "palette_run_completed_at_utc",
    "dask_version",
}

# Captured from HEAD 3044e0262 (before eye_angle_analysis.v6 existed) by
# ``_v5_fingerprint`` on ``_build_eye_angle_store`` with each backend.  Its
# array part is a raw-bytes digest, so it is checked over the stored golden
# arrays (provenance); live floats are compared with tolerance (numeric_golden).
V5_GOLDEN = "05a81b41443d0c0e200d97daceb3c3499d0d4d7c3f602bdbe125c17e1a24a1c1"


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch):
    monkeypatch.setattr(
        eye_angle_analysis,
        "emit_eye_angle_stage_completion",
        lambda *args, **kwargs: False,
    )


def _build_eye_angle_store(tmp_path: Path, monkeypatch, *, name: str = "eye.zarr"):
    zarr_path = tmp_path / name
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    shape = _add_subject_shape_eye_geometry(root)
    shape.attrs.update(
        {
            "schema_id": "analysis.subject_shape_runs",
            "schema_version": 3,
            "method": "subject_shape",
            "method_version": "subject_shape.v3",
            "source_fingerprint": "shape-fingerprint",
        }
    )
    # Realistic ellipses: centres near the eyes, distinct orientations.
    shape["components/eye_left/ellipse_params"][:] = np.asarray(
        [[2.0, -1.0, 9.0, 5.0, 20.0], [2.0, -1.0, 9.0, 5.0, 35.0]], dtype=np.float32
    )
    shape["components/eye_right/ellipse_params"][:] = np.asarray(
        [[2.0, 1.0, 9.0, 5.0, 160.0], [2.0, 1.0, 9.0, 5.0, 150.0]], dtype=np.float32
    )
    for component in ("eye_left", "eye_right"):
        shape[f"components/{component}"].attrs["ellipse_method"] = (
            "cv2.fitEllipse_component_contour_v1"
        )
    _refined, base = _add_eye_keypoint_sources(root)
    _install_synthetic_canonical_keypoint_publication(monkeypatch, shape=shape, base=base)
    return zarr_path, root, shape


def _run(zarr_path: Path, run_name: str, *extra: str) -> zarr.Group:
    args = eye_angle_analysis.build_parser().parse_args(
        [
            str(zarr_path),
            "--subject-shape-run",
            "shape_001",
            "--keypoint-run",
            "kp_from_shape",
            "--run-name",
            run_name,
            "--fps",
            "200",
            "--chunk-size",
            "1",
            "--quiet",
            *extra,
        ]
    )
    eye_angle_analysis.run(args)
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    return root[f"analysis/eye_angle_runs/{run_name}"]


def _arrays(group: zarr.Group) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def walk(node: zarr.Group, prefix: str) -> None:
        for name in sorted(node.array_keys()):
            out[f"{prefix}{name}"] = np.asarray(node[name][:])
        for name in sorted(node.group_keys()):
            walk(node[name], f"{prefix}{name}/")

    walk(group, "")
    return out


def _arrays_digest(group: "zarr.Group | dict[str, np.ndarray]") -> str:
    """Raw-bytes digest: exact on one machine, NOT comparable across machines."""

    arrays = group if isinstance(group, dict) else _arrays(group)
    hasher = hashlib.sha256()
    for path, data in arrays.items():
        hasher.update(f"{path}|{data.dtype}|{data.shape}".encode())
        hasher.update(np.ascontiguousarray(data).tobytes())
    return hasher.hexdigest()


def _group_attrs_digest(group: zarr.Group) -> str:
    """Digest of every subgroup's attrs (body_frame contract attrs included)."""

    hasher = hashlib.sha256()

    def walk(node: zarr.Group, prefix: str) -> None:
        for name in sorted(node.group_keys()):
            child = node[name]
            hasher.update(prefix.encode() + name.encode())
            hasher.update(json.dumps(dict(child.attrs), sort_keys=True, default=str).encode())
            walk(child, f"{prefix}{name}/")

    walk(group, "")
    return hasher.hexdigest()


def _v5_fingerprint(
    run: zarr.Group, arrays: "dict[str, np.ndarray] | None" = None
) -> dict[str, object]:
    attrs = dict(run.attrs)
    return {
        "arrays": _arrays_digest(run if arrays is None else arrays),
        "subgroup_attrs": _group_attrs_digest(run),
        "contract_attrs": {
            name: hashlib.sha256(
                json.dumps(attrs.get(name), sort_keys=True, default=str).encode()
            ).hexdigest()
            for name in _CONTRACT_ATTRS
        },
        "attr_keys": sorted(set(attrs) - _VOLATILE_ATTRS),
    }


def _fingerprint_digest(fingerprint: dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()


_RUN_FPS = 200.0  # ``_run`` passes --fps 200


def _decode_rows(values: np.ndarray) -> list[str]:
    return [bytes(row).rstrip(b"\0").decode() for row in np.asarray(values, dtype=np.uint8)]


def _run_tolerance_policy(arrays: dict[str, np.ndarray]):
    """Per-channel tolerance for packed angle blocks, by declared unit.

    deg: ANGLE_OR_PIXEL_ATOL, compared modulo 360.  deg/s and deg/s2 are
    finite differences at --fps 200, so a deg-level change scales by at most
    2*fps and 4*fps**2 respectively (0.2 deg/s, 80 deg/s2).
    """

    units = _decode_rows(arrays["angle_channel_index/units"])
    base = numeric_golden.ANGLE_OR_PIXEL_ATOL
    scale = {"deg": 1.0, "deg/s": 2.0 * _RUN_FPS, "deg/s2": 4.0 * _RUN_FPS**2}
    unknown = sorted(set(units) - set(scale))
    assert not unknown, f"no tolerance declared for units {unknown}"
    column_atol = np.asarray([base * scale[unit] for unit in units])
    column_period = np.asarray([360.0 if unit == "deg" else np.inf for unit in units])

    def policy(name: str, array: np.ndarray):
        if name in {"frame_angles", "roi_angles"}:
            return column_atol, column_period
        return numeric_golden.default_policy(name, array)

    return policy


def _assert_v5_run_preserved(run: zarr.Group) -> None:
    arrays = _arrays(run)
    golden = numeric_golden.load_or_write("eye_angle_v5_run_3044e0262", arrays)
    fingerprint = _v5_fingerprint(run, numeric_golden.substitute(arrays, golden))
    fingerprint["attr_keys"] = [
        key for key in fingerprint["attr_keys"] if key not in {"execution_backend"}
    ]
    # Provenance (exact): stored arrays + live attrs reproduce the 3044e0262 digest.
    assert _fingerprint_digest(fingerprint) == V5_GOLDEN
    # Preservation: exact for ints/bools/bytes and NaN pattern, tolerance for floats.
    numeric_golden.assert_matches(arrays, golden, policy=_run_tolerance_policy(arrays))


@pytest.mark.parametrize("backend", ["serial_driver", "dask_worker_chunks"])
def test_v5_run_output_is_preserved(tmp_path, monkeypatch, backend: str) -> None:
    zarr_path, _root, _shape = _build_eye_angle_store(tmp_path, monkeypatch)
    run = _run(zarr_path, "eye_v5", "--execution-backend", backend)
    _assert_v5_run_preserved(run)
    assert run.attrs["method_version"] == "eye_angle_analysis.v5"
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(
        dict(run.attrs)
    ) == ()


# Captured at HEAD 3044e0262: the v1 staged-input receipt of the materializer
# fixture (11 rows, 3-row chunks) and its source-contract digest.
V1_RECEIPT_GOLDEN = (
    "8a62b802a045e5ed8f35c7d26a266d2d66bbd1f7e0c41cdae9e66053fb6d88f0",
    "9ba7c014ee195a919d30290533487ad32894cb1f8a86f7a783f8967d8a978ce7",
)


def _materializer_context(tmp_path: Path, monkeypatch, *, rows: int = 11, **kwargs):
    from tests.unit.fisheye import test_eye_angle_materializer as tm

    source = tmp_path / "source.zarr"
    tm._build_source(source, rows=rows)
    tm._accept_synthetic_subject_shape_publication(monkeypatch, source)
    context, *_rest = tm.mod._resolve_source_plan(
        source, subject_shape_run="shape_1", keypoint_run="kp_raw_1"
    )
    return source, context


def test_v1_staged_receipt_bytes_are_preserved_for_v5(tmp_path, monkeypatch) -> None:
    _source, context = _materializer_context(tmp_path, monkeypatch)
    receipt = eye_angle_analysis._build_staged_eye_angle_input_integrity_receipt(
        context, chunk_rows=3, fps=100.0, fps_source="cli_override"
    )
    assert (receipt["record_sha256"], receipt["source_contract_sha256"]) == V1_RECEIPT_GOLDEN
    assert receipt["schema_version"] == 1
    assert set(receipt["logical_inputs"]) == set(
        eye_angle_analysis._EYE_ANGLE_WORKER_LOGICAL_INPUTS
    )


# ---------------------------------------------------------------------------
# (b) eye_angle_analysis.v6 through the real run() entry point.
# ---------------------------------------------------------------------------

COMPONENT_METHOD = "subject_eyes_union_component_assignment_v1"
KEYPOINT_METHOD = "subject_eyes_union_keypoint_assignment_v1"
V6 = "eye_angle_analysis.v6"
FALLBACK_BIT = 1 << 6


def _roi_qa(run: zarr.Group, name: str) -> np.ndarray:
    from fisheye.shared.detect_reason_codec import decode_reason_bytes

    names = list(decode_reason_bytes(run["qa_channel_index/name"][:]))
    return np.asarray(run["roi_qa"][:])[:, names.index(name)]


def _roi_angle(run: zarr.Group, name: str) -> np.ndarray:
    from fisheye.shared.detect_reason_codec import decode_reason_bytes

    names = list(decode_reason_bytes(run["angle_channel_index/name"][:]))
    return np.asarray(run["roi_angles"][:])[:, names.index(name)]


def _rotated_frame(degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """Forward/left axes whose heading (math CCW after y flip) is ``degrees``."""

    theta = np.deg2rad(degrees)
    forward = np.asarray([np.cos(theta), -np.sin(theta)], dtype=np.float32)
    left = np.asarray([forward[1], -forward[0]], dtype=np.float32)
    return forward, left


def _add_subject_shape_body_frame(
    shape: zarr.Group,
    *,
    rows: int,
    valid: np.ndarray,
    heading_deg: float = 10.0,
    coordinate_space: str = "roi_pixels",
    use_axis_valid: bool = False,
) -> None:
    group = shape.create_group("body_frame")
    group.attrs.update(
        {
            "body_frame_schema_id": "fish_anatomical_body_frame",
            "body_frame_schema_version": 1,
            "body_frame_estimator": "mask_component_centroids",
            "body_frame_coordinate_space": coordinate_space,
            "body_frame_angle_convention": "math_ccw_degrees_after_y_flip",
            "forward_axis_definition": "swim_bladder_centroid_to_eye_pair_midpoint",
        }
    )
    forward, left = _rotated_frame(heading_deg)
    forward_rows = np.tile(forward, (rows, 1))
    left_rows = np.tile(left, (rows, 1))
    forward_rows[~valid] = np.nan
    left_rows[~valid] = np.nan
    group.create_array("forward_axis_xy", data=forward_rows)
    group.create_array("left_axis_xy", data=left_rows)
    group.create_array("origin_xy", data=np.full((rows, 2), 500.0, dtype=np.float32))
    group.create_array("valid", data=np.asarray(valid, dtype=bool))
    if use_axis_valid:
        group.create_array("axis_valid", data=np.asarray(valid, dtype=bool))


def _add_refined_run(
    root: zarr.Group,
    name: str,
    *,
    method: str | None,
    identity_method: str | None = "same",
) -> zarr.Group:
    parent = root.require_group("refined_subject_masks_runs")
    run = parent.create_group(name)
    if method is not None:
        run.attrs["eyes_union_assignment_summary"] = {
            "assignment_method": method,
            "assignment_parameters": {"minimum_pair_area_ratio": 0.3},
        }
    if identity_method is not None:
        component_method = method if identity_method == "same" else identity_method
        run.attrs["subject_mask_scientific_identity"] = {
            "digest": "d" * 64,
            "payload": {
                "inference_contract": {
                    "component_sources_and_policies": {
                        "eye_left": {"assignment_method": component_method},
                        "eye_right": {"assignment_method": component_method},
                    }
                }
            },
        }
    return run


def _build_v6_store(tmp_path: Path, monkeypatch, *, method=COMPONENT_METHOD, **kwargs):
    zarr_path, root, shape = _build_eye_angle_store(tmp_path, monkeypatch)
    _add_subject_shape_body_frame(
        shape, rows=2, valid=np.asarray([True, False]), **kwargs
    )
    _add_refined_run(root, "refined_001", method=method)
    return zarr_path, root, shape


@pytest.mark.parametrize("backend", ["serial_driver", "dask_worker_chunks"])
def test_v6_run_uses_supplied_frame_and_flags_fallback(
    tmp_path, monkeypatch, backend: str
) -> None:
    v5_path, _root, _shape = _build_eye_angle_store(tmp_path / "v5", monkeypatch)
    v5 = _run(v5_path, "eye_v5")
    zarr_path, _root, _shape = _build_v6_store(tmp_path / "v6", monkeypatch)
    v6 = _run(
        zarr_path,
        "eye_v6",
        "--eye-angle-method-version",
        V6,
        "--execution-backend",
        backend,
    )

    heading = np.asarray(v6["support/body_frame/heading_deg"][:])
    np.testing.assert_allclose(heading, [10.0, 0.0], atol=1e-4)
    v5_heading = np.asarray(v5["support/body_frame/heading_deg"][:])
    np.testing.assert_allclose(v5_heading, [0.0, 0.0], atol=1e-4)

    v5_arrays = _arrays(v5)
    v6_arrays = _arrays(v6)
    reason = _roi_qa(v6, "reason_codes")
    reason = np.asarray(reason).astype(np.int64)
    assert (reason[0] & FALLBACK_BIT) == 0
    assert (reason[1] & FALLBACK_BIT) == FALLBACK_BIT
    # Origin stays the keypoint eye midpoint in ROI pixels (never the 500 px
    # subject-shape origin).
    np.testing.assert_allclose(
        np.asarray(v6["support/body_frame/origin_xy"][:]), [[2.0, 0.0], [2.0, 0.0]]
    )
    np.testing.assert_array_equal(
        np.asarray(v6["support/body_frame/valid"][:]), [True, True]
    )
    # Fallback row equals v5 exactly; supplied row differs.
    for path in ("support/body_frame/forward_axis_xy", "support/body_frame/left_axis_xy"):
        np.testing.assert_array_equal(v6_arrays[path][1], v5_arrays[path][1])
        assert not np.array_equal(v6_arrays[path][0], v5_arrays[path][0])

    # Angles follow the supplied frame: a 10 degree heading rotation moves the
    # body-frame major-axis angle by -10 degrees on the supplied row only.
    for name in ("left_major_signed_deg", "right_major_signed_deg"):
        delta = _roi_angle(v6, name) - _roi_angle(v5, name)
        np.testing.assert_allclose(delta, [-10.0, 0.0], atol=1e-3)
    np.testing.assert_array_equal(_roi_qa(v6, "valid_frame"), _roi_qa(v5, "valid_frame"))
    assert (np.asarray(_roi_qa(v5, "reason_codes")).astype(np.int64) & FALLBACK_BIT == 0).all()

    attrs = dict(v6.attrs)
    assert attrs["method_version"] == V6
    # v6 is an accepted method version: a direct canonical run is eligible.
    assert attrs["stage_selector_eligible"] is True
    assert "publication_scope" not in attrs
    assert attrs["reason_code_map"][str(FALLBACK_BIT)] == "body_frame_keypoint_fallback"
    assert attrs["body_frame_estimator"] == eye_angle_analysis.EYE_ANGLE_V6_BODY_FRAME_ESTIMATOR
    assert attrs["body_frame_recipe"] == "subject_shape_body_frame_with_keypoint_fallback_v1"
    body_frame_attrs = dict(v6["support/body_frame"].attrs)
    assert body_frame_attrs["body_frame_estimator"] == attrs["body_frame_estimator"]
    assert body_frame_attrs["body_frame_coordinate_space"] == "roi_pixels"
    source = attrs["eye_angle_source_contracts"]["body_frame"]
    assert source["recipe"] == "subject_shape_body_frame_with_keypoint_fallback_v1"
    assert source["source_eye_assignment"]["eyes_union_assignment_method"] == COMPONENT_METHOD
    assert source["source_eye_assignment"]["refined_subject_masks_run_ref"] == (
        "/refined_subject_masks_runs/refined_001"
    )
    assert source["axis_validity_path"].endswith("body_frame/valid")
    algorithm = attrs["eye_angle_algorithm_contract"]
    assert algorithm["method_version"] == V6
    assert algorithm["body_frame"]["fallback"]["reason_bit"] == FALLBACK_BIT
    # Changed with the stored median variant: v6 declares extra arrays, so its
    # output schema is version 10; v5 stays 9.
    assert attrs["eye_angle_output_schema"]["schema_version"] == 10
    assert v5.attrs["eye_angle_output_schema"]["schema_version"] == 9
    assert attrs["schema_version"] == v5.attrs["schema_version"]
    assert attrs["eye_angle_output_schema"] != v5.attrs["eye_angle_output_schema"]
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    # v5 and v6 contracts are not interchangeable.
    swapped = dict(attrs, method_version="eye_angle_analysis.v5")
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(swapped)
    tampered_map = dict(attrs, reason_code_map=dict(v5.attrs["reason_code_map"]))
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(tampered_map)


def test_v6_backends_write_identical_arrays(tmp_path, monkeypatch) -> None:
    outputs = []
    for backend in ("serial_driver", "dask_worker_chunks"):
        zarr_path, _root, _shape = _build_v6_store(tmp_path / backend, monkeypatch)
        run = _run(
            zarr_path, "eye_v6", "--eye-angle-method-version", V6, "--execution-backend", backend
        )
        outputs.append((_arrays_digest(run), _group_attrs_digest(run)))
    assert outputs[0] == outputs[1]


def test_v6_prefers_axis_valid_and_accepts_camera_space_axes(tmp_path, monkeypatch) -> None:
    zarr_path, _root, _shape = _build_v6_store(
        tmp_path,
        monkeypatch,
        coordinate_space="source_camera_image_px",
        use_axis_valid=True,
    )
    run = _run(zarr_path, "eye_v6", "--eye-angle-method-version", V6)
    source = run.attrs["eye_angle_source_contracts"]["body_frame"]
    assert source["axis_validity_path"].endswith("body_frame/axis_valid")
    np.testing.assert_allclose(
        np.asarray(run["support/body_frame/heading_deg"][:]), [10.0, 0.0], atol=1e-4
    )


# ---------------------------------------------------------------------------
# (c) Refusals.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "identity_method", "match"),
    [
        (KEYPOINT_METHOD, "same", "assigned with 'subject_eyes_union_keypoint_assignment_v1'"),
        (None, None, "records no eyes_union assignment method"),
        (COMPONENT_METHOD, KEYPOINT_METHOD, "scientific identity names"),
    ],
)
def test_v6_refuses_refined_masks_not_made_by_component_method(
    tmp_path, monkeypatch, method, identity_method, match
) -> None:
    zarr_path, root, shape = _build_eye_angle_store(tmp_path, monkeypatch)
    _add_subject_shape_body_frame(shape, rows=2, valid=np.asarray([True, True]))
    _add_refined_run(root, "refined_001", method=method, identity_method=identity_method)
    with pytest.raises(ValueError, match=match):
        _run(zarr_path, "eye_v6", "--eye-angle-method-version", V6)
    reopened = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    assert "eye_angle_runs" not in reopened.get("analysis", {})


def test_v6_refuses_missing_refined_run_or_body_frame(tmp_path, monkeypatch) -> None:
    zarr_path, _root, shape = _build_eye_angle_store(tmp_path / "a", monkeypatch)
    _add_subject_shape_body_frame(shape, rows=2, valid=np.asarray([True, True]))
    with pytest.raises(ValueError, match="is not present in this archive"):
        _run(zarr_path, "eye_v6", "--eye-angle-method-version", V6)

    zarr_path, root, _shape = _build_eye_angle_store(tmp_path / "b", monkeypatch)
    _add_refined_run(root, "refined_001", method=COMPONENT_METHOD)
    with pytest.raises(ValueError, match="requires .*body_frame; it is absent"):
        _run(zarr_path, "eye_v6", "--eye-angle-method-version", V6)


def test_v5_default_ignores_body_frame_and_refined_assignment(tmp_path, monkeypatch) -> None:
    """Adding v6 inputs to an archive does not change a default (v5) run."""

    zarr_path, _root, _shape = _build_v6_store(tmp_path, monkeypatch, method=KEYPOINT_METHOD)
    run = _run(zarr_path, "eye_v5")
    _assert_v5_run_preserved(run)


# ---------------------------------------------------------------------------
# (d) Staged-input receipts: v1 for v5, v2 for v6.
# ---------------------------------------------------------------------------


def _receipt_contexts(tmp_path: Path, monkeypatch, *, rows: int = 11):
    from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6

    source = tmp_path / "source.zarr"
    tmv6.build_v6_source(monkeypatch, source, rows=rows)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)

    def resolve(method_version: str):
        return eye_angle_analysis._resolve_eye_angle_inputs(
            root,
            subject_shape_run="shape_1",
            refined_subject_run=None,
            keypoint_run="kp_raw_1",
            method_version=method_version,
        )

    return source, resolve("eye_angle_analysis.v5"), resolve(V6)


def _build_receipt(context):
    return eye_angle_analysis._build_staged_eye_angle_input_integrity_receipt(
        context, chunk_rows=3, fps=100.0, fps_source="cli_override"
    )


def test_v2_receipt_admits_v6_and_v1_receipt_is_refused(tmp_path, monkeypatch) -> None:
    _source, v5_context, v6_context = _receipt_contexts(tmp_path, monkeypatch)
    v1 = _build_receipt(v5_context)
    v2 = _build_receipt(v6_context)

    assert v1["schema_version"] == 1 and "eye_angle_method_version" not in v1
    assert v2["schema_version"] == 2 and v2["eye_angle_method_version"] == V6
    assert set(v2["logical_inputs"]) == set(
        eye_angle_analysis._EYE_ANGLE_WORKER_LOGICAL_INPUTS_V6
    )
    assert v2["logical_inputs"]["body_frame_axis_valid"]["source_array_refs"] == [
        "analysis/subject_shape_runs/shape_1/body_frame/axis_valid"
    ]
    assert all(chunk["schema_version"] == 2 for chunk in v2["chunks"])
    # Each receipt validates for its own method and only for it.
    eye_angle_analysis._validate_staged_eye_angle_input_integrity_receipt(
        v6_context, v2, verify_payload=True
    )
    eye_angle_analysis._validate_staged_eye_angle_input_integrity_receipt(
        v5_context, v1, verify_payload=True
    )
    with pytest.raises(ValueError, match="version 1 cannot drive eye_angle_analysis.v6"):
        eye_angle_analysis._validate_staged_eye_angle_input_integrity_receipt(
            v6_context, v1, verify_payload=False
        )
    with pytest.raises(ValueError, match="version 2 cannot drive eye_angle_analysis.v5"):
        eye_angle_analysis._validate_staged_eye_angle_input_integrity_receipt(
            v5_context, v2, verify_payload=False
        )
    # A v5 worker snapshot cannot satisfy a v2 chunk and vice versa.
    v5_snapshot = eye_angle_analysis._load_eye_angle_chunk_input_snapshot(
        v5_context, start_row=0, stop_row=3
    )
    with pytest.raises(ValueError, match="inventory differs"):
        eye_angle_analysis._validate_chunk_snapshot_against_receipt(
            v5_snapshot, v2["chunks"][0]
        )


def _resign(record: dict) -> dict:
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    return {**body, "record_sha256": eye_angle_analysis._canonical_json_sha256(body)}


def test_v2_receipt_refuses_tampered_or_missing_body_frame(tmp_path, monkeypatch) -> None:
    source, _v5_context, v6_context = _receipt_contexts(tmp_path, monkeypatch)
    v2 = _build_receipt(v6_context)

    # Tampered payload after sealing: the worker snapshot no longer matches.
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    forward = root["analysis/subject_shape_runs/shape_1/body_frame/forward_axis_xy"]
    values = np.asarray(forward[:])
    values[1] = [0.0, 1.0]
    forward[:] = values
    with pytest.raises(ValueError, match="body_frame_forward_axis_xy: payload changed"):
        eye_angle_analysis._validate_staged_eye_angle_input_integrity_receipt(
            v6_context, v2, verify_payload=True
        )

    # Receipt whose closed inventory drops a body-frame input is refused.
    dropped = dict(v2)
    dropped["logical_inputs"] = {
        key: value
        for key, value in v2["logical_inputs"].items()
        if key != "body_frame_left_axis_xy"
    }
    with pytest.raises(ValueError, match="not closed"):
        eye_angle_analysis._canonical_staged_input_integrity_receipt(_resign(dropped))

    # A v2 receipt cannot be relabelled as v1 (inventory no longer matches).
    relabelled = {k: v for k, v in v2.items() if k != "eye_angle_method_version"}
    relabelled["schema_version"] = 1
    with pytest.raises(ValueError):
        eye_angle_analysis._canonical_staged_input_integrity_receipt(_resign(relabelled))

    # Missing body-frame array: the v6 context cannot even be resolved.
    del root["analysis/subject_shape_runs/shape_1/body_frame/left_axis_xy"]
    reopened = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match="left_axis_xy"):
        eye_angle_analysis._resolve_eye_angle_inputs(
            reopened,
            subject_shape_run="shape_1",
            refined_subject_run=None,
            keypoint_run="kp_raw_1",
            method_version=V6,
        )


def test_exporter_binding_distinguishes_v5_and_v6(tmp_path, monkeypatch) -> None:
    from fisheye.analysis import eye_angle_io
    from fisheye.analytics_exports import eye_trace_samples

    zarr_path, _root, _shape = _build_v6_store(tmp_path, monkeypatch)
    _run(zarr_path, "eye_v5")
    _run(zarr_path, "eye_v6", "--eye-angle-method-version", V6)
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    v5 = eye_trace_samples.bind_eye_trace_source(
        root, zarr_path=zarr_path, eye_angle_run="eye_v5"
    )
    # v6 runs are selector-eligible like v5, so they bind through the default
    # (production) profile and are refused as canaries.
    v6 = eye_trace_samples.bind_eye_trace_source(
        root, zarr_path=zarr_path, eye_angle_run="eye_v6"
    )
    with pytest.raises(eye_angle_io.EyeAngleIOError, match="not selector-ineligible"):
        eye_trace_samples.bind_eye_trace_source(
            root,
            zarr_path=zarr_path,
            eye_angle_run="eye_v6",
            authority_profile_id=(
                eye_angle_io.EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
            ),
        )
    assert v5["source_method_version"] == "eye_angle_analysis.v5"
    assert v6["source_method_version"] == V6
    for digest in (
        "eye_angle_algorithm_contract_sha256",
        "eye_angle_output_schema_sha256",
        "eye_angle_source_contracts_sha256",
    ):
        assert v5["manifest_digests"][digest] != v6["manifest_digests"][digest]
    assert v5["source_schema_version"] == v6["source_schema_version"]
    projection = eye_trace_samples.eye_trace_projection_contract()
    constants = eye_trace_samples.eye_trace_constant_values(v6, projection)
    assert constants["source_eye_angle_method_version"] == V6
    assert (
        eye_trace_samples.eye_trace_constant_values(v5, projection)[
            "source_eye_angle_method_version"
        ]
        == "eye_angle_analysis.v5"
    )
