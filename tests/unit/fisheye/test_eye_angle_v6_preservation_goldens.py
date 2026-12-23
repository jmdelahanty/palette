"""Preservation goldens for eye_angle_analysis.v6, captured before v7 existed.

Captured at HEAD 4dc9c3c22 (unmodified source) so that adding
``eye_angle_analysis.v7`` provably leaves every v6 surface byte-identical:

* the direct ``run()`` output arrays (numeric golden, machine independent)
  and every identity-bearing run attribute (source contract, algorithm
  contract, output schema, reason map, body-frame and median attrs);
* the staged-input receipt (schema version 2) and its source-contract digest;
* the materializer plan payload, the staged subject-shape authority (v3) and
  the staged-input receipt sealed in that plan.

v5 is pinned by the existing goldens in ``test_eye_angle_method_v6`` and
``test_eye_angle_materializer_v6``.

Baseline: 4dc9c3c22 sits on top of commit 5840cf7ca ("v6 is
selector-eligible on the production path"), which is not on ``main``.  That
commit changes two v6 run attrs (``stage_selector_eligible`` becomes True and
``publication_scope`` is no longer written) and therefore the run
fingerprint.  These goldens pin v6 relative to that commit, not relative to
``main``: they are not expected to reproduce on ``main`` before 5840cf7ca
lands (on ``main`` the fingerprint tests fail while the arrays, the receipt
and the plan still match).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import fisheye.analysis.eye_angle_analysis as eye_angle_analysis
from fisheye.analysis_workflows.materializers import eye_angles as mod
from tests.unit.fisheye import numeric_golden
from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6
from tests.unit.fisheye import test_eye_angle_method_v6 as tv6

V6 = "eye_angle_analysis.v6"

# Identity-bearing v6 run attrs (no clocks, hosts or git).
_V6_CONTRACT_ATTRS = (
    *tv6._CONTRACT_ATTRS,
    "body_frame_recipe",
    "body_frame_fallback_estimator",
    "body_frame_fallback_reason_bit",
    "body_frame_origin_definition",
    "angle_median_window_ms",
    "angle_median_window_ms_source",
    "angle_median_window_frames",
    "angle_median_min_finite",
    "eye_angle_median_filter",
    "source_eye_geometry_authority_mode",
    "stage_selector_eligible",
    "circularity_reject_ratio",
    "fps",
    "fps_source",
)

# Raw-bytes digest over the stored golden arrays plus the live contract attrs
# (see ``tv6._v5_fingerprint``); captured at 4dc9c3c22.
V6_RUN_GOLDEN = "ef6814cf49c8c79f1ec55e5a647b9967eecb983946730728a7c00867f718de6e"
V6_RUN_NUMERIC_GOLDEN = "eye_angle_v6_run_4dc9c3c22"

# (record_sha256, source_contract_sha256) of the v2 receipt built by
# ``tv6._receipt_contexts`` (11 rows, 3-row chunks), captured at 4dc9c3c22.
V2_RECEIPT_GOLDEN = (
    "8d2daed6d09d2d963fd5a024374f46300fdb1e609498b9bcb6d3509dc0fe578c",
    "574a0e61d322fea9d152713a04ab3d78a2e555c70f59a87e53eb4784e1ad8c7a",
)

# The v6 materializer plan (``tmv6._v6_plan``), normalized like the v5 plan
# golden, plus its staged authority and receipt digests; captured at 4dc9c3c22.
V6_PLAN_PAYLOAD_FIXTURE = (
    numeric_golden.GOLDEN_DIR / "v6_materializer_plan_payload_4dc9c3c22.json"
)
V6_PLAN_PAYLOAD_GOLDEN = "3c750f7df0f165cf39715656a2ac6a099c0afb83b66cd3be7b06bc3059a46e29"
V6_AUTHORITY_GOLDEN = "50537bf9a921a08112c8fbfe292e1a230e71fda8c97b3f589445b408ea510868"
V6_PLAN_RECEIPT_GOLDEN = "8d2daed6d09d2d963fd5a024374f46300fdb1e609498b9bcb6d3509dc0fe578c"


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch):
    monkeypatch.setattr(
        eye_angle_analysis,
        "emit_eye_angle_stage_completion",
        lambda *args, **kwargs: False,
    )


def v6_run_fingerprint(run, arrays=None) -> dict[str, object]:
    attrs = dict(run.attrs)
    return {
        "arrays": tv6._arrays_digest(run if arrays is None else arrays),
        "subgroup_attrs": tv6._group_attrs_digest(run),
        "contract_attrs": {
            name: hashlib.sha256(
                json.dumps(attrs.get(name), sort_keys=True, default=str).encode()
            ).hexdigest()
            for name in _V6_CONTRACT_ATTRS
        },
        "attr_keys": sorted(
            set(attrs) - tv6._VOLATILE_ATTRS - {"execution_backend"}
        ),
    }


def v6_direct_run(tmp_path: Path, monkeypatch, backend: str = "serial_driver"):
    zarr_path, _root, _shape = tv6._build_v6_store(tmp_path, monkeypatch)
    return tv6._run(
        zarr_path,
        "eye_v6",
        "--eye-angle-method-version",
        V6,
        "--execution-backend",
        backend,
    )


def v2_receipt_digests(tmp_path: Path, monkeypatch) -> tuple[str, str]:
    _source, _v5_context, v6_context = tv6._receipt_contexts(tmp_path, monkeypatch)
    receipt = tv6._build_receipt(v6_context)
    return receipt["record_sha256"], receipt["source_contract_sha256"]


def v6_plan_fingerprint(tmp_path: Path, monkeypatch) -> dict[str, object]:
    source, plan = tmv6._v6_plan(tmp_path, monkeypatch)
    tmv6._assert_physical_fields_bind_the_source(plan, source)
    authority = plan.staged_input_integrity_receipt["subject_shape_authority"]
    return {
        "plan": tmv6._normalized_plan_payload(plan.to_receipt_payload(), tmp_path),
        "authority": authority["record_sha256"],
        "receipt": plan.staged_input_integrity_receipt["record_sha256"],
        "authority_version": authority["schema_version"],
    }


@pytest.mark.parametrize("backend", ["serial_driver", "dask_worker_chunks"])
def test_v6_direct_run_is_preserved(tmp_path, monkeypatch, backend: str) -> None:
    run = v6_direct_run(tmp_path, monkeypatch, backend)
    arrays = tv6._arrays(run)
    golden = numeric_golden.load_or_write(V6_RUN_NUMERIC_GOLDEN, arrays)
    fingerprint = v6_run_fingerprint(run, numeric_golden.substitute(arrays, golden))
    assert tv6._fingerprint_digest(fingerprint) == V6_RUN_GOLDEN
    numeric_golden.assert_matches(arrays, golden, policy=tv6._run_tolerance_policy(arrays))
    assert run.attrs["method_version"] == V6


def test_v2_staged_receipt_bytes_are_preserved_for_v6(tmp_path, monkeypatch) -> None:
    assert v2_receipt_digests(tmp_path, monkeypatch) == V2_RECEIPT_GOLDEN


def test_v6_plan_authority_and_receipt_are_preserved(tmp_path, monkeypatch) -> None:
    fingerprint = v6_plan_fingerprint(tmp_path, monkeypatch)
    stored = json.loads(V6_PLAN_PAYLOAD_FIXTURE.read_text())
    assert tmv6._payload_digest(stored) == V6_PLAN_PAYLOAD_GOLDEN
    assert fingerprint["plan"] == stored
    assert {key: value for key, value in fingerprint.items() if key != "plan"} == {
        "authority": V6_AUTHORITY_GOLDEN,
        "receipt": V6_PLAN_RECEIPT_GOLDEN,
        "authority_version": 3,
    }
    # The v6 plan serializes its method and no eye-geometry run.
    assert fingerprint["plan"]["eye_angle_method_version"] == V6
    assert "eye_geometry_run" not in fingerprint["plan"]
    assert mod.MATERIALIZATION_PLAN_SCHEMA_VERSION == stored["schema_version"]
