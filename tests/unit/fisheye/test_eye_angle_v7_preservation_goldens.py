"""Preservation goldens for an ungated eye_angle_analysis.v7 run.

Captured from #611's head bbe40d046 WITHOUT the opt-in eye-mask quality gate
(a scratch ``git archive`` export of that commit, with this file added), so
the gate branch's ungated v7 path is checked against an independent
reference:

* the direct ``run()`` output arrays (numeric golden, machine independent)
  and every identity-bearing run attribute, with both execution backends;
* the staged-input receipt (schema version 3) and its source-contract digest;
* the materializer plan payload and the staged-input receipt sealed in it.

Recaptured from the first capture (2de97455e) after #611's v7-only identity
changes 3c0ee2fb6 (moment-equivalent ellipse descriptor) and fe5f0a395
(moment-equivalent v7 array-schema text); every array is byte-identical
between the two captures.  The fixture is the v7 fixture of
``test_eye_angle_method_v7``.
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
from tests.unit.fisheye import test_eye_angle_method_v7 as tv7
from tests.unit.fisheye.test_eye_angle_v6_preservation_goldens import (
    _V6_CONTRACT_ATTRS,
)

V7 = "eye_angle_analysis.v7"

_V7_CONTRACT_ATTRS = (
    *_V6_CONTRACT_ATTRS,
    "source_eye_geometry_stage",
    "source_eye_geometry_run",
    "source_geometry_kind",
    "source_subject_shape_run",
    "source_refined_subject_masks_run",
)

# Raw-bytes digest over the stored golden arrays plus the live contract attrs;
# captured at bbe40d046.
V7_RUN_GOLDEN = "3669485349bcde4c301e66066e235824c2f4037a52e3ca437d1ea2801f8fe542"
V7_RUN_NUMERIC_GOLDEN = "eye_angle_v7_run_bbe40d046"

# (record_sha256, source_contract_sha256) of the v3 receipt (11 rows, 3-row
# chunks), captured at bbe40d046.
V3_RECEIPT_GOLDEN = (
    "6eab1f612828474f1f5138f003e381dc96b7aa646ef54858d7fa325407d72572",
    "e4bdcde2b5f04d5907e2df7ba2ebac2cfde040761dab5b5fa40ae67d733017c8",
)

# The v7 materializer plan (``tv7._plan``), normalized like the v6 plan
# golden, and its staged-input receipt digest; captured at bbe40d046.
V7_PLAN_PAYLOAD_GOLDEN = "84b02c0c669ecc814062816fe925df0cea3c598e183fe763d8358264160b1f5d"
V7_PLAN_RECEIPT_GOLDEN = "6eab1f612828474f1f5138f003e381dc96b7aa646ef54858d7fa325407d72572"


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch):
    monkeypatch.setattr(
        eye_angle_analysis,
        "emit_eye_angle_stage_completion",
        lambda *args, **kwargs: False,
    )


def v7_run_fingerprint(run, arrays=None) -> dict[str, object]:
    attrs = dict(run.attrs)
    return {
        "arrays": tv6._arrays_digest(run if arrays is None else arrays),
        "subgroup_attrs": tv6._group_attrs_digest(run),
        "contract_attrs": {
            name: hashlib.sha256(
                json.dumps(attrs.get(name), sort_keys=True, default=str).encode()
            ).hexdigest()
            for name in _V7_CONTRACT_ATTRS
        },
        "attr_keys": sorted(
            set(attrs) - tv6._VOLATILE_ATTRS - {"execution_backend"}
        ),
    }


def v7_direct_run(tmp_path: Path, monkeypatch, backend: str = "serial_driver"):
    source = tmp_path / "source.zarr"
    tv7.build_v7_source(monkeypatch, source)
    args = eye_angle_analysis.build_parser().parse_args(
        [
            str(source),
            "--subject-shape-run",
            "shape_1",
            "--keypoint-run",
            "kp_raw_1",
            "--run-name",
            "eye_v7",
            "--fps",
            "100",
            "--chunk-size",
            "3",
            "--smoothing-window",
            "3",
            "--quiet",
            "--eye-angle-method-version",
            V7,
            "--eye-geometry-run",
            tv7.GEOMETRY_RUN,
            "--execution-backend",
            backend,
            "--scheduler",
            "single-threaded",
        ]
    )
    eye_angle_analysis.run(args)
    return tv7._open(source)["analysis/eye_angle_runs/eye_v7"]


def v3_receipt_digests(tmp_path: Path, monkeypatch) -> tuple[str, str]:
    source = tmp_path / "source.zarr"
    tv7.build_v7_source(monkeypatch, source)
    context = tv7._resolve(tv7._open(source), V7, eye_geometry_run=tv7.GEOMETRY_RUN)
    receipt = eye_angle_analysis._build_staged_eye_angle_input_integrity_receipt(
        context, chunk_rows=3, fps=100.0, fps_source="cli_override"
    )
    assert receipt["schema_version"] == 3
    return receipt["record_sha256"], receipt["source_contract_sha256"]


def v7_plan_fingerprint(tmp_path: Path, monkeypatch) -> dict[str, object]:
    source = tmp_path / "source.zarr"
    tv7.build_v7_source(monkeypatch, source)
    plan = tv7._plan(source, tmp_path)
    tmv6._assert_physical_fields_bind_the_source(plan, source)
    payload = tmv6._normalized_plan_payload(plan.to_receipt_payload(), tmp_path)
    return {
        "plan": payload,
        "plan_digest": tmv6._payload_digest(payload),
        "receipt": plan.staged_input_integrity_receipt["record_sha256"],
    }


@pytest.mark.parametrize("backend", ["serial_driver", "dask_worker_chunks"])
def test_ungated_v7_direct_run_is_preserved(tmp_path, monkeypatch, backend: str) -> None:
    run = v7_direct_run(tmp_path, monkeypatch, backend)
    arrays = tv6._arrays(run)
    golden = numeric_golden.load_or_write(V7_RUN_NUMERIC_GOLDEN, arrays)
    fingerprint = v7_run_fingerprint(run, numeric_golden.substitute(arrays, golden))
    assert tv6._fingerprint_digest(fingerprint) == V7_RUN_GOLDEN
    numeric_golden.assert_matches(arrays, golden, policy=tv6._run_tolerance_policy(arrays))
    assert run.attrs["method_version"] == V7
    # Ungated: no gate grammar of any kind is written.
    assert "mask_quality" not in run.attrs["eye_angle_source_contracts"]
    assert "mask_quality_gate" not in run.attrs["eye_angle_algorithm_contract"]
    assert not any("mask_quality" in key for key in run.attrs)


def test_v3_staged_receipt_bytes_are_preserved_for_ungated_v7(tmp_path, monkeypatch) -> None:
    assert v3_receipt_digests(tmp_path, monkeypatch) == V3_RECEIPT_GOLDEN


def test_ungated_v7_plan_and_receipt_are_preserved(tmp_path, monkeypatch) -> None:
    fingerprint = v7_plan_fingerprint(tmp_path, monkeypatch)
    assert fingerprint["plan_digest"] == V7_PLAN_PAYLOAD_GOLDEN
    assert fingerprint["receipt"] == V7_PLAN_RECEIPT_GOLDEN
    assert fingerprint["plan"]["eye_angle_method_version"] == V7
    assert not any("mask_quality" in key for key in fingerprint["plan"])
    assert mod.MATERIALIZATION_PLAN_SCHEMA_VERSION == fingerprint["plan"]["schema_version"]
