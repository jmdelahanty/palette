"""Clipped pose preflight: the worker runtime must be approved by the contract.

Uses the real contract loader and `validate_pose_runtime_compatibility`
unchanged; only the reported Ultralytics version string is faked, as the
contract's own tests do.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fisheye.shared import pose_model_input_contract as contract_mod
from fisheye.shared.pose_model_input_contract import (
    PoseModelInputContractError,
    load_pose_model_input_contract,
)
from fisheye.utils import check_pose_runtime_contract as check
from tests.unit.fisheye.test_pose_model_input_contract import (
    RUN_ID,
    SET_ID,
    _document,
    _package,
)


@pytest.fixture()
def sealed(tmp_path: Path):
    root, weights = _package(tmp_path)
    document = _document(root)
    contract = tmp_path / "contracts" / "pose_model_input_contract.json"
    contract.parent.mkdir()
    contract.write_text(json.dumps(document), encoding="utf-8")
    model_sha256 = document["payload"]["model"]["weights"]["sha256"]
    binding = load_pose_model_input_contract(
        contract,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=model_sha256,
    )
    native = binding.training_source_shape_hw
    runtime = binding.plan_for_native_shape(native)
    args = [
        "--contract",
        str(contract),
        "--model-path",
        str(weights),
        "--set-id",
        SET_ID,
        "--run-id",
        RUN_ID,
        "--model-sha256",
        model_sha256,
        "--expected-payload-digest",
        binding.payload_digest,
        "--native-shape",
        str(native[0]),
        str(native[1]),
        "--imgsz",
        str(runtime.network_imgsz),
        "--model-input-size",
        str(runtime.transform.model_height),
        "--expected-model-stride",
        str(runtime.model_stride),
        "--input-mode",
        runtime.input_mode,
        "--model-input-transform",
        runtime.transform.name,
        "--result-json",
        str(tmp_path / "check.json"),
    ]
    approved = sorted(binding.runtime_ultralytics_versions)[0]
    return {"tmp": tmp_path, "contract": contract, "args": args, "approved": approved}


def test_approved_runtime_passes_and_writes_receipt(sealed, monkeypatch) -> None:
    monkeypatch.setattr(
        contract_mod.importlib.metadata, "version", lambda _name: sealed["approved"]
    )
    assert check.main(sealed["args"]) == 0
    receipt = json.loads((sealed["tmp"] / "check.json").read_text())
    assert receipt["status"] == "compatible"
    assert receipt["runtime_compatibility"]["runtime_ultralytics_version"] == (
        sealed["approved"]
    )


def test_unapproved_runtime_is_refused(sealed, monkeypatch) -> None:
    monkeypatch.setattr(contract_mod.importlib.metadata, "version", lambda _name: "8.3.1")
    with pytest.raises(PoseModelInputContractError, match="not an approved runtime"):
        check.main(sealed["args"])
    assert not (sealed["tmp"] / "check.json").exists()


def test_tampered_sealed_contract_is_refused(sealed, monkeypatch) -> None:
    monkeypatch.setattr(
        contract_mod.importlib.metadata, "version", lambda _name: sealed["approved"]
    )
    document = json.loads(sealed["contract"].read_text())
    document["payload"]["model"]["set_id"] = "another_set"
    sealed["contract"].write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(PoseModelInputContractError):
        check.main(sealed["args"])


def test_plan_digest_mismatch_and_flag_disagreement_are_refused(
    sealed, monkeypatch
) -> None:
    monkeypatch.setattr(
        contract_mod.importlib.metadata, "version", lambda _name: sealed["approved"]
    )
    args = list(sealed["args"])
    index = args.index("--expected-payload-digest") + 1
    args[index] = "0" * 64
    with pytest.raises(ValueError, match="payload digest differs"):
        check.main(args)
    args = list(sealed["args"])
    index = args.index("--imgsz") + 1
    args[index] = str(int(args[index]) + 32)
    with pytest.raises(ValueError, match="disagree"):
        check.main(args)


def test_option_on_plan_checks_runtime_before_the_pose_array(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.fisheye.test_planned_direct_hybrid_terminal import _hybrid_plan

    _layout, plan = _hybrid_plan(
        tmp_path,
        monkeypatch,
        canonical_keypoints_from_hybrid_provider=True,
        hybrid_crop_native_shape_hw=(384, 384),
    )
    t = "sleepyfish_cam2010093"
    upstream = {
        job.job_key: tuple(job.dependency.upstream_job_keys) if job.dependency else ()
        for job in plan.lsf_workflow.jobs
    }
    check_key = f"pose_runtime_contract_check:{t}"
    assert upstream[check_key] == (f"crop_snapshot_publish:{t}",)
    assert upstream[f"keypoints_array:{t}"] == (
        f"keypoint_finalize_preflight:{t}",
        check_key,
    )
    (target,) = plan.target_plans
    chain = target["canonical_keypoint_chain"]
    command = list(
        next(job for job in plan.lsf_workflow.jobs if job.job_key == check_key).command
    )
    assert "fisheye.utils.check_pose_runtime_contract" in command
    assert command[command.index("--contract") + 1] == str(
        plan.run_root / "contracts" / "pose_model_input_contract.json"
    )
    assert command[command.index("--expected-payload-digest") + 1] == "b" * 64
    assert command[command.index("--result-json") + 1] == (
        chain["receipts"]["pose_runtime_check"]
    )


def test_option_off_plan_has_no_runtime_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.fisheye.test_planned_direct_hybrid_terminal import _hybrid_plan

    _layout, plan = _hybrid_plan(tmp_path, monkeypatch)
    assert not any(
        job.job_key.startswith("pose_runtime_contract_check:")
        for job in plan.lsf_workflow.jobs
    )
