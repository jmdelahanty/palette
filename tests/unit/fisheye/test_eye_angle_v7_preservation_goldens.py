"""Preservation goldens for an ungated eye_angle_analysis.v7 run.

Captured from code WITHOUT the opt-in eye-mask quality gate (a scratch
``git archive`` export of the base commit named in the golden record, with
this file added), so the gate branch's ungated v7 path is checked against an
independent reference:

* the direct ``run()`` output arrays (numeric golden, machine independent:
  exact for integer/boolean/byte arrays and NaN pattern, a stated absolute
  tolerance for finite floats) and every identity-bearing run attribute, with
  both execution backends;
* the staged-input receipt (schema version 3) and its source-contract digest;
* the materializer plan payload and the staged-input receipt sealed in it.

Machine independence.  The v7 fixture's eye-geometry run is written from
fixed synthetic ellipse arrays (no blur, percentile or moment arithmetic runs
upstream of any digest), but the eye-geometry scientific identity seals the
producing process's ``numerical_environment`` (OpenCV version and build
information digest, NumPy version).  Those values differ between this
workstation and the CI runner (for example OpenCV 4.12.0 here, 5.1.0.95 on
CI), and they reach every digest pinned here through the eye-geometry
authority, the ``ellipse_source`` contract, the receipt and the plan.  The
tests therefore pin the fixture's recorded environment to
``FIXTURE_NUMERICAL_ENVIRONMENT`` (capture and check alike).  This removes
only the producer-environment record from what is pinned; every contract,
schema, receipt grammar and array value is still pinned exactly.

Re-capture (one command, from the repository root; BASE is the commit
WITHOUT the gate whose ungated v7 output is the reference):

    scripts/py -m tests.unit.fisheye.test_eye_angle_v7_preservation_goldens --recapture BASE

It exports BASE with ``git archive`` into the scratch directory (no checkout
or worktree change), adds this file, runs these tests there in capture mode
with that tree's own ``scripts/py``, and copies the numeric golden and the
digest record back into ``tests/fixtures/eye_angle_numeric_goldens/``,
removing the previous ones.  The fixture is the v7 fixture of
``test_eye_angle_method_v7``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

import fisheye.analysis.eye_angle_analysis as eye_angle_analysis
from fisheye.analysis_workflows.materializers import eye_angles as mod
import fisheye.shared.eye_geometry_run_contract as eye_geometry_contract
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

# The producer-environment record the fixture's eye-geometry run carries
# (see the module docstring): fixed so no digest depends on the machine.
FIXTURE_NUMERICAL_ENVIRONMENT = {
    "opencv_version": "fixture-opencv",
    "opencv_build_information_sha256": "0" * 64,
    "numpy_version": "fixture-numpy",
}

# One digest record (base commit, numeric golden name and every pinned
# digest), rewritten only by ``--recapture``.
#
# Re-pinned 2026-12-24 by hand (no recapture; base_commit and the numeric
# golden are unchanged): v7 now admits the pixel-edge eye-geometry recipe v2,
# and the admitted list (ellipse_source.admission.admitted_recipe_ids) is part
# of the source contract, so every digest of it moved.  Nothing else in the
# hashed documents changed.  Previous values (captured from 4ee9d4d68):
#   plan            69c258c2ad8a126fedbb25d3934a463594cd75f7e1c55318d8728282ad0b74f8
#   plan_receipt    92886f91584c44524be3b9d63b00136f0d036cbf10da73161631a070f30373e2
#   receipt         [92886f91584c44524be3b9d63b00136f0d036cbf10da73161631a070f30373e2,
#                    de6575968595d9d1da286349959e675870d24a17a03c5751d2e979744d1e55e4]
#   run_serial_driver / run_dask_worker_chunks
#                   313cf3f96a547ccd481d5b4adb7d8ad503879658329136becfd4d5e3a44d9148
# ``--recapture`` from a base without the v2 admission reproduces the previous
# values, not these.
GOLDEN_RECORD = numeric_golden.GOLDEN_DIR / "eye_angle_v7_ungated_preservation.json"
CAPTURE_ENV = "PALETTE_CAPTURE_V7_GOLDEN"


def _capture_base() -> str | None:
    value = os.environ.get(CAPTURE_ENV)
    return value or None


def _golden() -> dict:
    return json.loads(GOLDEN_RECORD.read_text())


def _record(key: str, value) -> None:
    """Capture mode only: store one pinned value for the base commit."""

    base = _capture_base()
    record = json.loads(GOLDEN_RECORD.read_text()) if GOLDEN_RECORD.exists() else {}
    if record.get("base_commit") != base:
        record = {
            "base_commit": base,
            "numeric_golden": f"eye_angle_v7_run_{base}",
            "fixture_numerical_environment": FIXTURE_NUMERICAL_ENVIRONMENT,
        }
    record[key] = value
    GOLDEN_RECORD.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_RECORD.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _numeric_golden_name() -> str:
    base = _capture_base()
    return f"eye_angle_v7_run_{base}" if base else _golden()["numeric_golden"]


@pytest.fixture(autouse=True)
def _fixed_fixture_numerical_environment(monkeypatch):
    monkeypatch.setattr(
        eye_geometry_contract,
        "eye_geometry_numerical_environment",
        lambda: dict(FIXTURE_NUMERICAL_ENVIRONMENT),
    )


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
    golden = numeric_golden.load_or_write(_numeric_golden_name(), arrays)
    fingerprint = v7_run_fingerprint(run, numeric_golden.substitute(arrays, golden))
    digest = tv6._fingerprint_digest(fingerprint)
    if _capture_base():
        _record(f"run_{backend}", digest)
    else:
        # Moved with the v2 admission (see GOLDEN_RECORD); was 313cf3f9...d9148.
        assert digest == _golden()["run_serial_driver"]
    numeric_golden.assert_matches(arrays, golden, policy=tv6._run_tolerance_policy(arrays))
    assert run.attrs["method_version"] == V7
    # Ungated: no gate grammar of any kind is written.
    assert "mask_quality" not in run.attrs["eye_angle_source_contracts"]
    assert "mask_quality_gate" not in run.attrs["eye_angle_algorithm_contract"]
    assert not any("mask_quality" in key for key in run.attrs)


def test_v3_staged_receipt_bytes_are_preserved_for_ungated_v7(tmp_path, monkeypatch) -> None:
    digests = list(v3_receipt_digests(tmp_path, monkeypatch))
    if _capture_base():
        _record("receipt", digests)
    else:
        # Moved with the v2 admission (see GOLDEN_RECORD); was [92886f91...373e2, de657596...e55e4].
        assert digests == _golden()["receipt"]


def test_ungated_v7_plan_and_receipt_are_preserved(tmp_path, monkeypatch) -> None:
    fingerprint = v7_plan_fingerprint(tmp_path, monkeypatch)
    if _capture_base():
        _record("plan", fingerprint["plan_digest"])
        _record("plan_receipt", fingerprint["receipt"])
    else:
        # Moved with the v2 admission (see GOLDEN_RECORD); was plan 69c258c2...0b74f8,
        # plan_receipt 92886f91...373e2.
        assert fingerprint["plan_digest"] == _golden()["plan"]
        assert fingerprint["receipt"] == _golden()["plan_receipt"]
    assert fingerprint["plan"]["eye_angle_method_version"] == V7
    assert not any("mask_quality" in key for key in fingerprint["plan"])
    assert mod.MATERIALIZATION_PLAN_SCHEMA_VERSION == fingerprint["plan"]["schema_version"]


def test_fixture_environment_is_what_the_digests_depend_on(tmp_path, monkeypatch) -> None:
    """The pinned digests move with the recorded producer environment (so the
    pin is needed) and with nothing else machine-dependent (both backends and
    the receipt agree with the record under the pinned environment)."""

    pinned = v3_receipt_digests(tmp_path / "a", monkeypatch)
    monkeypatch.setattr(
        eye_geometry_contract,
        "eye_geometry_numerical_environment",
        lambda: {**FIXTURE_NUMERICAL_ENVIRONMENT, "opencv_version": "another-build"},
    )
    moved = v3_receipt_digests(tmp_path / "b", monkeypatch)
    assert pinned[0] != moved[0] and pinned[1] != moved[1]


def test_golden_record_is_complete_and_names_its_numeric_golden() -> None:
    if _capture_base():
        pytest.skip("capture mode")
    record = _golden()
    assert set(record) == {
        "base_commit",
        "numeric_golden",
        "fixture_numerical_environment",
        "run_serial_driver",
        "run_dask_worker_chunks",
        "receipt",
        "plan",
        "plan_receipt",
    }
    assert record["run_serial_driver"] == record["run_dask_worker_chunks"]
    assert record["receipt"][0] == record["plan_receipt"]
    assert record["fixture_numerical_environment"] == FIXTURE_NUMERICAL_ENVIRONMENT
    assert record["numeric_golden"] == f"eye_angle_v7_run_{record['base_commit']}"
    assert (numeric_golden.GOLDEN_DIR / f"{record['numeric_golden']}.npz").is_file()


def _recapture(base: str) -> int:
    """Export ``base`` (no checkout), capture there, copy the goldens back."""

    import shutil
    import subprocess

    repo = Path(__file__).resolve().parents[3]
    scratch_root = Path(os.environ.get("PALETTE_V7_GOLDEN_SCRATCH", "/tmp")) / (
        f"palette_v7_golden_{base}"
    )
    if scratch_root.exists():
        shutil.rmtree(scratch_root)
    scratch_root.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", base], check=True, capture_output=True
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(scratch_root)], input=archive, check=True)
    this = Path(__file__).resolve()
    shutil.copy2(this, scratch_root / this.relative_to(repo))
    golden_dir = scratch_root / numeric_golden.GOLDEN_DIR.relative_to(repo)
    for stale in golden_dir.glob("eye_angle_v7_*"):
        stale.unlink()
    # Run completion records a git identity: give the export a throwaway one.
    git = ["git", "-c", "user.name=capture", "-c", "user.email=capture@localhost"]
    subprocess.run([*git, "init", "-q"], cwd=scratch_root, check=True)
    subprocess.run([*git, "add", "-A"], cwd=scratch_root, check=True)
    subprocess.run([*git, "commit", "-qm", f"v7 golden capture of {base}"], cwd=scratch_root, check=True)
    env = dict(
        os.environ,
        **{CAPTURE_ENV: base, numeric_golden.WRITE_ENV: "1"},
    )
    env.setdefault("PALETTE_REGISTRY_PATH", str(scratch_root / "registry.sqlite"))
    env.setdefault("PALETTE_LABELING_STORE_PATH", str(scratch_root / "labeling.sqlite"))
    result = subprocess.run(
        [
            str(scratch_root / "scripts" / "py"),
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            str(this.relative_to(repo)),
        ],
        cwd=scratch_root,
        env=env,
    )
    if result.returncode != 0:
        return result.returncode
    target = numeric_golden.GOLDEN_DIR
    for stale in target.glob("eye_angle_v7_*"):
        stale.unlink()
    for produced in golden_dir.glob("eye_angle_v7_*"):
        shutil.copy2(produced, target / produced.name)
    print(f"Captured {sorted(p.name for p in golden_dir.glob('eye_angle_v7_*'))} from {base}.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    if len(sys.argv) != 3 or sys.argv[1] != "--recapture":
        raise SystemExit(
            "usage: scripts/py -m tests.unit.fisheye.test_eye_angle_v7_preservation_goldens "
            "--recapture <base-commit>"
        )
    raise SystemExit(_recapture(sys.argv[2]))
