#!/usr/bin/env python3
"""Check the worker's pose runtime against a plan-sealed model-input contract.

Clipped pose shards run ``run_keypoints_with_registry_model``, which takes no
model-input contract.  When a plan sets the pose input from a contract, this
preflight runs in the worker environment before the pose array.  It loads the
sealed copy of the contract the plan wrote, requires the payload digest the
plan recorded, requires the rendered pose flags to equal the contract's runtime
plan for the planned native shape, and then applies
:func:`validate_pose_runtime_compatibility` unchanged: the same approved
Ultralytics version and preprocessing-probe check the whole-recording
terminal enforces.  Nothing is written except the receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from fisheye.shared.json_safety import write_json_atomic
from fisheye.shared.pose_model_input_contract import (
    load_pose_model_input_contract,
    validate_pose_runtime_compatibility,
)

RECEIPT_SCHEMA_ID = "palette.keypoint.pose_runtime_contract_check"
RECEIPT_SCHEMA_VERSION = 1


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_pose_runtime_contract(
    *,
    contract_path: Path,
    model_path: Path,
    set_id: str,
    run_id: str,
    model_sha256: str,
    expected_payload_digest: str,
    native_shape_hw: Sequence[int],
    imgsz: int,
    model_input_size: int,
    expected_model_stride: int,
    input_mode: str,
    model_input_transform: str,
) -> dict[str, Any]:
    path = contract_path.expanduser().resolve()
    binding = load_pose_model_input_contract(
        path,
        model_path=model_path,
        expected_set_id=set_id,
        expected_run_id=run_id,
        expected_model_sha256=model_sha256,
    )
    if binding.payload_digest != expected_payload_digest:
        raise ValueError(
            "Sealed pose model-input contract payload digest differs from the "
            f"plan: {binding.payload_digest!r} != {expected_payload_digest!r}."
        )
    native = (int(native_shape_hw[0]), int(native_shape_hw[1]))
    runtime_plan = binding.plan_for_native_shape(native)
    if (
        input_mode != runtime_plan.input_mode
        or model_input_transform != runtime_plan.transform.name
        or int(model_input_size) != runtime_plan.transform.model_height
        or int(imgsz) != runtime_plan.network_imgsz
        or int(expected_model_stride) != runtime_plan.model_stride
    ):
        raise ValueError(
            "Pose job arguments disagree with the digest-bound model-input "
            "runtime plan."
        )
    compatibility = validate_pose_runtime_compatibility(binding, runtime_plan)
    return {
        "schema_id": RECEIPT_SCHEMA_ID,
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "status": "compatible",
        "contract_path": str(path),
        "sealed_contract_file_sha256": _sha256_file(path),
        "contract_payload_digest": binding.payload_digest,
        "native_shape_hw": list(native),
        "runtime_plan": {
            "input_mode": runtime_plan.input_mode,
            "model_input_transform": runtime_plan.transform.name,
            "model_input_size": runtime_plan.transform.model_height,
            "imgsz": runtime_plan.network_imgsz,
            "model_stride": runtime_plan.model_stride,
        },
        "runtime_compatibility": compatibility,
        "production_state_changes": [],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--set-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--expected-payload-digest", required=True)
    parser.add_argument("--native-shape", type=int, nargs=2, required=True, metavar=("H", "W"))
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--model-input-size", type=int, required=True)
    parser.add_argument("--expected-model-stride", type=int, required=True)
    parser.add_argument("--input-mode", required=True)
    parser.add_argument("--model-input-transform", required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = check_pose_runtime_contract(
        contract_path=args.contract,
        model_path=args.model_path,
        set_id=args.set_id,
        run_id=args.run_id,
        model_sha256=args.model_sha256,
        expected_payload_digest=args.expected_payload_digest,
        native_shape_hw=args.native_shape,
        imgsz=args.imgsz,
        model_input_size=args.model_input_size,
        expected_model_stride=args.expected_model_stride,
        input_mode=args.input_mode,
        model_input_transform=args.model_input_transform,
    )
    write_json_atomic(args.result_json.expanduser().resolve(), receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
