from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from fisheye.shared import pose_model_input_contract as mod
from fisheye.shared.pose_model_input_contract import (
    PoseModelInputContractError,
    build_empirical_pose_runtime_profile,
    build_runtime_receipt_pose_model_input_contract,
    load_pose_model_input_contract,
    validate_pose_runtime_compatibility,
)


SET_ID = "pose_training_v1"
RUN_ID = "pose_run_v1"


def _package(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "model"
    (root / "weights").mkdir(parents=True)
    (root / "inputs").mkdir()
    weights = root / "weights" / "best.pt"
    weights.write_bytes(b"exact model bytes")
    (root / "inputs" / "training.manifest.json").write_text(
        json.dumps(
            {
                "task": "pose",
                "set_id": SET_ID,
                "input_format": "gray",
                "imgsz": [256, 256],
                "roi_pixel_contract_name": "mono_luma_v1",
                "pose_schema": {
                    "skeleton_id": "pose_skeleton_v1",
                    "kpt_shape": [2, 3],
                    "keypoint_labels": ["head", "tail"],
                    "skeleton": [[0, 1]],
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "training_report.yaml").write_text(
        """training_params:
  imgsz: 256
  rect: false
kpt_shape: [2, 3]
training_history:
  ultralytics_version: 8.3.214
  source_zarr_metadata:
    training.zarr:
      crop_info:
        roi_size: [512, 512]
""",
        encoding="utf-8",
    )
    (root / "args.yaml").write_text(
        "task: pose\nimgsz: 256\nrect: false\nmulti_scale: false\n",
        encoding="utf-8",
    )
    return root, weights


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "pose_model_input_contract"


def _document(root: Path) -> dict[str, object]:
    # Schema v1 can no longer be built.  This frozen document was produced by
    # the removed historical builder for the exact package bytes in
    # ``_package``; loading it guards compatibility for existing contracts.
    del root
    return json.loads((FIXTURES / "historical_v1.json").read_text(encoding="utf-8"))


def _v2_document(root: Path) -> dict[str, object]:
    # Frozen output of the removed v2 upgrade builder over ``_document``.
    del root
    return json.loads((FIXTURES / "empirical_v2.json").read_text(encoding="utf-8"))


def _runtime_receipt_package(tmp_path: Path) -> tuple[Path, Path]:
    root, weights = _package(tmp_path)
    manifest_path = root / "inputs" / "training.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("imgsz")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (root / "training_report.yaml").write_text(
        """training_params:
  imgsz: 256
  rect: false
kpt_shape: [2, 3]
training_history:
  ultralytics_version: 8.3.214
  source_zarr_metadata:
    training.zarr:
      crop_info:
        roi_size: [256, 256]
""",
        encoding="utf-8",
    )
    transform = {
        "name": "identity",
        "native_shape_hw": [256, 256],
        "model_shape_hw": [256, 256],
        "pad_top": 0,
        "pad_bottom": 0,
        "pad_left": 0,
        "pad_right": 0,
        "coordinate_mapping": "native_xy = model_xy - [pad_left, pad_top]",
    }
    split = {
        "schema_id": "palette.pose_training_preprocessing_runtime.v2",
        "augmentation_enabled": False,
        "channel_transform": "luma_repeat_three",
        "normalization": "uint8_div_255",
        "padding_value_uint8": 0,
        "model_input_shape_hw": [256, 256],
        "sources": {"training.zarr": transform},
    }
    payload = {
        "status": "verified",
        "training_manifest": {
            "path": "/durable/training.manifest.json",
            "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        },
        "model_input_shape_hw": [256, 256],
        "preprocessing_contract": {
            "spatial_transform": "auto",
            "padding_value_uint8": 0,
            "channel_transform": "luma_repeat_three",
            "normalization": "uint8_div_255",
            "interpolation": "none",
        },
        "effective_arguments": {
            "status": "exact_match",
            "effective": {
                "imgsz": 256,
                "rect": False,
                "multi_scale": False,
                "augment": False,
            },
        },
        "datasets": {"train": split, "val": split},
        "first_batch": {
            "status": "verified",
            "raw_dtype": "uint8",
            "normalized_dtype": "float32",
            "raw_shape_nchw": [8, 3, 256, 256],
            "normalized_shape_nchw": [8, 3, 256, 256],
        },
    }
    receipt = {
        "schema_id": "palette.pose_training_runtime_receipt.v2",
        "payload": payload,
        "payload_sha256": mod.canonical_json_sha256(payload),
    }
    (root / "pose_training_runtime_receipt.json").write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    return root, weights


def test_historical_contract_derives_scale_matched_runtime_plan(tmp_path: Path) -> None:
    root, weights = _package(tmp_path)
    document = _document(root)
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(document), encoding="utf-8")

    binding = load_pose_model_input_contract(
        contract,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
    )
    plan = binding.plan_for_native_shape((348, 348))

    assert binding.training_source_shape_hw == (512, 512)
    assert binding.network_shape_hw == (256, 256)
    assert plan.network_imgsz == 256
    assert plan.input_mode == "numpy-list"
    assert plan.model_stride == 32
    assert binding.runtime_ultralytics_versions == ("8.3.214",)
    assert (
        binding.preprocessing_probe["output_sha256"]
        == "d141f8e12a791d6b4b0c99ae3dfc24c6d6c11b63f9739df755d1d7bbe4b1d35a"
    )
    assert plan.classification == "scale_matched_diagnostic_not_training_context"
    assert plan.transform.to_attrs() == {
        "name": "pad_to_size",
        "native_shape_hw": [348, 348],
        "model_shape_hw": [512, 512],
        "pad_top": 82,
        "pad_bottom": 82,
        "pad_left": 82,
        "pad_right": 82,
        "coordinate_mapping": "native_xy = model_xy - [pad_left, pad_top]",
    }


def test_runtime_receipt_contract_accepts_manifest_without_imgsz(
    tmp_path: Path,
) -> None:
    root, weights = _runtime_receipt_package(tmp_path)
    with patch.object(mod.importlib.metadata, "version", return_value="8.3.214"):
        document = build_runtime_receipt_pose_model_input_contract(
            set_id=SET_ID,
            run_id=RUN_ID,
            model_package_root=root,
            weights_relative_path=Path("weights/best.pt"),
            training_manifest_relative_path=Path("inputs/training.manifest.json"),
            training_report_relative_path=Path("training_report.yaml"),
            training_args_relative_path=Path("args.yaml"),
            training_runtime_receipt_relative_path=Path(
                "pose_training_runtime_receipt.json"
            ),
            model_stride=32,
        )
    contract = root / "pose_model_input_contract.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    binding = load_pose_model_input_contract(
        contract,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
    )
    plan = binding.plan_for_native_shape((256, 256))

    assert binding.schema_version == 3
    assert binding.training_source_shape_hw == (256, 256)
    assert plan.input_mode == "tensor"
    assert plan.transform.is_identity
    assert plan.classification == (
        "training_runtime_receipt_verified_exact_native_identity"
    )


def test_runtime_receipt_contract_rejects_tampered_receipt(tmp_path: Path) -> None:
    root, weights = _runtime_receipt_package(tmp_path)
    with patch.object(mod.importlib.metadata, "version", return_value="8.3.214"):
        document = build_runtime_receipt_pose_model_input_contract(
            set_id=SET_ID,
            run_id=RUN_ID,
            model_package_root=root,
            weights_relative_path=Path("weights/best.pt"),
            training_manifest_relative_path=Path("inputs/training.manifest.json"),
            training_report_relative_path=Path("training_report.yaml"),
            training_args_relative_path=Path("args.yaml"),
            training_runtime_receipt_relative_path=Path(
                "pose_training_runtime_receipt.json"
            ),
            model_stride=32,
        )
    contract = root / "pose_model_input_contract.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    receipt = root / "pose_training_runtime_receipt.json"
    receipt.write_text(receipt.read_text(encoding="utf-8") + " ", encoding="utf-8")

    with pytest.raises(PoseModelInputContractError, match="digest changed"):
        load_pose_model_input_contract(
            contract,
            model_path=weights,
            expected_set_id=SET_ID,
            expected_run_id=RUN_ID,
            expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
        )


def test_contract_rejects_tampered_evidence_and_digest(tmp_path: Path) -> None:
    root, weights = _package(tmp_path)
    document = _document(root)
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    expected_sha = document["payload"]["model"]["weights"]["sha256"]

    (root / "args.yaml").write_text("task: pose\nimgsz: 512\n", encoding="utf-8")
    with pytest.raises(PoseModelInputContractError, match="digest changed"):
        load_pose_model_input_contract(
            contract,
            model_path=weights,
            expected_set_id=SET_ID,
            expected_run_id=RUN_ID,
            expected_model_sha256=expected_sha,
        )

    root, weights = _package(tmp_path / "second")
    document = _document(root)
    document["payload"]["training_input"]["network_shape_hw"] = [512, 512]
    contract = tmp_path / "tampered.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(PoseModelInputContractError, match="payload digest is stale"):
        load_pose_model_input_contract(
            contract,
            model_path=weights,
            expected_set_id=SET_ID,
            expected_run_id=RUN_ID,
            expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
        )


def test_scale_matched_plan_rejects_native_roi_larger_than_training_source(
    tmp_path: Path,
) -> None:
    root, weights = _package(tmp_path)
    document = _document(root)
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    binding = load_pose_model_input_contract(
        contract,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
    )

    with pytest.raises(PoseModelInputContractError, match="cannot shrink"):
        binding.plan_for_native_shape((640, 640))


def test_runtime_requires_approved_version_and_exact_preprocessing_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, weights = _package(tmp_path)
    document = _document(root)
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    binding = load_pose_model_input_contract(
        contract,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
    )
    assert binding.runtime_ultralytics_versions == ("8.3.214",)

    # Pin only the reported version string, so the test does not depend on the
    # installed Ultralytics release. The preprocessing probe still runs against
    # the installed library, and 8.3.169 and 8.3.214 both reproduce the frozen
    # probe digest.
    monkeypatch.setattr(mod.importlib.metadata, "version", lambda _name: "8.3.214")
    assert validate_pose_runtime_compatibility(binding)[
        "runtime_ultralytics_version"
    ] == "8.3.214"

    monkeypatch.setattr(mod.importlib.metadata, "version", lambda _name: "8.3.168")
    with pytest.raises(PoseModelInputContractError, match="not an approved runtime"):
        validate_pose_runtime_compatibility(binding)

    # An approved version string is not enough: the probe must still match.
    monkeypatch.setattr(mod.importlib.metadata, "version", lambda _name: "8.3.214")
    real_probe = mod.build_pose_preprocessing_equivalence_probe

    def drifted_probe(**kwargs):
        probe = dict(real_probe(**kwargs))
        probe["output_sha256"] = "0" * 64
        return probe

    monkeypatch.setattr(mod, "build_pose_preprocessing_equivalence_probe", drifted_probe)
    with pytest.raises(PoseModelInputContractError, match="equivalence probe"):
        validate_pose_runtime_compatibility(binding)


def test_v2_contract_selects_exact_empirical_tensor_profile(tmp_path: Path) -> None:
    root, weights = _package(tmp_path)
    document = _v2_document(root)
    contract = tmp_path / "contract_v2.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    binding = load_pose_model_input_contract(
        contract,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
    )

    plan = binding.plan_for_native_shape((348, 348))

    assert binding.schema_version == 2
    assert len(binding.runtime_profiles) == 2
    assert plan.profile_id == "batman_348_tensor_pad_352_v1"
    assert plan.classification == "empirically_accepted_native_scale_stride_pad"
    assert plan.input_mode == "tensor"
    assert plan.network_shape_hw == (352, 352)
    assert plan.transform.to_attrs() == {
        "name": "pad_to_size",
        "native_shape_hw": [348, 348],
        "model_shape_hw": [352, 352],
        "pad_top": 2,
        "pad_bottom": 2,
        "pad_left": 2,
        "pad_right": 2,
        "coordinate_mapping": "native_xy = model_xy - [pad_left, pad_top]",
    }
    assert (
        validate_pose_runtime_compatibility(binding, plan)["preprocessing_probe"]
        == plan.preprocessing_probe
    )


def test_v2_contract_fails_closed_without_exact_accepted_native_shape(
    tmp_path: Path,
) -> None:
    root, weights = _package(tmp_path)
    document = _v2_document(root)
    contract = tmp_path / "contract_v2.json"
    contract.write_text(json.dumps(document), encoding="utf-8")
    binding = load_pose_model_input_contract(
        contract,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
    )

    with pytest.raises(PoseModelInputContractError, match="no exact accepted profile"):
        binding.plan_for_native_shape((512, 512))


def test_v2_contract_rejects_recomputed_digest_profile_tampering(
    tmp_path: Path,
) -> None:
    root, weights = _package(tmp_path)
    document = _v2_document(root)
    document["payload"]["runtime_profiles"][1]["submitted_shape_hw"] = [384, 384]
    document["payload_digest"] = mod.canonical_json_sha256(document["payload"])
    contract = tmp_path / "tampered_v2.json"
    contract.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(PoseModelInputContractError, match="probe geometry"):
        load_pose_model_input_contract(
            contract,
            model_path=weights,
            expected_set_id=SET_ID,
            expected_run_id=RUN_ID,
            expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
        )


def test_checked_in_batman_contracts_keep_valid_digests() -> None:
    # The v1/v2 builders are removed; the checked-in historical documents stay
    # loadable evidence, so their digests must still verify.
    repository = Path(__file__).resolve().parents[3]
    directory = (
        repository / "docs" / "diagnostics" / "batman_keypoint_v2_candidate_20260805"
    )
    for name, version in (
        ("pose_model_input_contract.json", 1),
        ("pose_model_input_contract_v2.json", 2),
        ("pose_model_input_contract_v2_goodbatbadbat_384_v1.json", 2),
    ):
        document = json.loads((directory / name).read_text(encoding="utf-8"))
        assert document["schema_version"] == version
        assert document["payload_digest"] == mod.canonical_json_sha256(
            document["payload"]
        )
    successor = json.loads(
        (
            directory / "pose_model_input_contract_v2_goodbatbadbat_384_v1.json"
        ).read_text(encoding="utf-8")
    )
    assert successor["payload_digest"] == (
        "cd2b6050ef24cbcaf70cb5c73a4812225077739c5639ba202d701d6e4ca568ef"
    )


def test_historical_builders_are_removed() -> None:
    assert not hasattr(mod, "build_historical_pose_model_input_contract")
    assert not hasattr(mod, "build_pose_model_input_contract_v2")
