from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fisheye.shared import pose_model_input_contract as contract_mod
from fisheye.shared.pose_model_input_contract import (
    PoseModelInputContractError,
    build_measured_pose_model_input_contract,
    load_pose_model_input_contract,
)
from fisheye.shared.pose_network_geometry_measurement import (
    PoseNetworkGeometryError,
    build_measurement_receipt,
    measure_native_profile,
    measure_network_candidate,
    sha256_array_bytes,
    validate_measurement_receipt,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.utils import build_pose_model_input_contract as cli
from tests.unit.fisheye.test_pose_model_input_contract import RUN_ID, SET_ID, _package


SOURCE = 512
K = 3
MARKERS = (60, 120, 180)


def _rows(n: int = 50) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(3)
    images, labels = [], []
    for _ in range(n):
        image = np.zeros((SOURCE, SOURCE), np.uint8)
        centre = rng.integers(150, 360, size=2)
        label = np.array(
            [[centre[0] + 20 * k, centre[1] + 5 * k] for k in range(K)], np.float64
        )
        for (x, y), value in zip(label.astype(int), MARKERS):
            image[y, x] = value
        images.append(image)
        labels.append(label)
    return images, labels


def _stub_predict(images, network_hw, mode):
    """Mimic the 2026-05-20 pose model: blind at 256, best at 512."""

    out = []
    for image in images:
        submitted = image.shape[0]
        if network_hw[0] < SOURCE and submitted == SOURCE:
            out.append(None)  # resized below the trained scale: no fish
            continue
        found = []
        for value in MARKERS:
            ys, xs = np.nonzero(image == value)
            found.append([float(xs[0]), float(ys[0])])
        error = 2.0 if network_hw[0] == SOURCE else 4.0  # smaller canvas: worse
        out.append(np.asarray(found) + np.array([error, 0.0]))
    return out


def _receipt(weights_sha: str, hashes: dict[str, str]) -> dict:
    images, labels = _rows()
    candidates = [
        {
            "network_shape_hw": [size, size],
            "stats": measure_network_candidate(
                _stub_predict, images, labels, network_shape_hw=(size, size)
            ).to_json(),
        }
        for size in (256, 512)
    ]
    profiles = []
    for native, submitted in ((384, 384), (384, 512), (512, 512)):
        profiles.append(
            {
                "native_shape_hw": [native, native],
                "submitted_shape_hw": [submitted, submitted],
                "network_shape_hw": [submitted, submitted],
                "input_mode": "tensor",
                "stats": measure_native_profile(
                    _stub_predict,
                    images,
                    labels,
                    native_shape_hw=(native, native),
                    submitted_shape_hw=(submitted, submitted),
                    network_shape_hw=(submitted, submitted),
                    input_mode="tensor",
                ).to_json(),
            }
        )
    rows = list(range(len(images)))
    return build_measurement_receipt(
        model={"set_id": SET_ID, "run_id": RUN_ID, "weights_sha256": weights_sha},
        training_evidence_sha256=hashes,
        recorded_imgsz={"training_args": 256, "training_report": 256},
        training_source_shape_hw=(SOURCE, SOURCE),
        model_stride=32,
        dataset={
            "zarr_path": "/fixture/merged.zarr",
            "keypoints_array_path": "keypoints_runs/run/keypoints_roi",
            "roi_images_array_path": "crop_runs/run/roi_images",
            "split": "val",
            "split_row_count": len(rows),
            "seed": 0,
            "sampled_rows": rows,
            "sampled_rows_sha256": canonical_json_sha256(rows),
            "sampled_pixels_sha256": sha256_array_bytes(images),
            "sampled_labels_sha256": sha256_array_bytes(labels),
        },
        runtime={
            "ultralytics_version": contract_mod.importlib.metadata.version("ultralytics"),
            "torch_version": "fixture",
            "device": "cpu",
            "conf": 0.25,
            "iou": 0.5,
            "max_det": 1,
        },
        network_candidates=candidates,
        native_profiles=profiles,
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _measured_package(tmp_path: Path):
    root, weights = _package(tmp_path)
    hashes = {
        "training_manifest": _sha(root / "inputs" / "training.manifest.json"),
        "training_report": _sha(root / "training_report.yaml"),
        "training_args": _sha(root / "args.yaml"),
    }
    receipt = _receipt(_sha(weights), hashes)
    (root / "pose_network_geometry_measurement.json").write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    return root, weights, receipt


def _build(root: Path) -> dict:
    return build_measured_pose_model_input_contract(
        set_id=SET_ID,
        run_id=RUN_ID,
        model_package_root=root,
        weights_relative_path=Path("weights/best.pt"),
        training_manifest_relative_path=Path("inputs/training.manifest.json"),
        training_report_relative_path=Path("training_report.yaml"),
        training_args_relative_path=Path("args.yaml"),
        network_geometry_measurement_relative_path=Path(
            "pose_network_geometry_measurement.json"
        ),
    )


def _load(path: Path, weights: Path, document: dict):
    return load_pose_model_input_contract(
        path,
        model_path=weights,
        expected_set_id=SET_ID,
        expected_run_id=RUN_ID,
        expected_model_sha256=document["payload"]["model"]["weights"]["sha256"],
    )


def test_measurement_selects_trained_extent_over_recorded_imgsz(tmp_path: Path) -> None:
    _, _, receipt = _measured_package(tmp_path)
    payload = receipt["payload"]
    assert payload["recorded_imgsz"]["training_args"] == 256
    assert payload["selected_network_shape_hw"] == [512, 512]
    candidates = {c["network_shape_hw"][0]: c["stats"] for c in payload["network_candidates"]}
    assert candidates[256]["detected_rows"] == 0
    statuses = {
        (p["native_shape_hw"][0], p["submitted_shape_hw"][0]): p["status"]
        for p in payload["native_profiles"]
    }
    assert statuses == {
        (384, 384): "rejected",  # 4 px vs 2 px reference: over the 1.25 ratio
        (384, 512): "accepted",
        (512, 512): "accepted",
    }


def test_measurement_rejects_edited_status_even_with_recomputed_digest(
    tmp_path: Path,
) -> None:
    _, _, receipt = _measured_package(tmp_path)
    forged = copy.deepcopy(receipt)
    forged["payload"]["native_profiles"][0]["status"] = "accepted"
    forged["payload"]["native_profiles"][1]["status"] = "rejected"
    forged["payload_digest"] = canonical_json_sha256(forged["payload"])
    with pytest.raises(PoseNetworkGeometryError, match="statuses disagree"):
        validate_measurement_receipt(forged)

    stale = copy.deepcopy(receipt)
    stale["payload"]["selected_network_shape_hw"] = [256, 256]
    with pytest.raises(PoseNetworkGeometryError, match="digest is stale"):
        validate_measurement_receipt(stale)


def test_measurement_must_include_the_recorded_imgsz(tmp_path: Path) -> None:
    _, _, receipt = _measured_package(tmp_path)
    forged = copy.deepcopy(receipt)
    forged["payload"]["network_candidates"] = [
        c for c in forged["payload"]["network_candidates"] if c["network_shape_hw"] != [256, 256]
    ]
    forged["payload_digest"] = canonical_json_sha256(forged["payload"])
    with pytest.raises(PoseNetworkGeometryError, match="recorded args imgsz"):
        validate_measurement_receipt(forged)


def test_measured_contract_pads_smaller_roi_to_measured_network(tmp_path: Path) -> None:
    root, weights, _ = _measured_package(tmp_path)
    document = _build(root)
    assert document["schema_version"] == 4
    training = document["payload"]["training_input"]
    assert training["network_shape_hw"] == [512, 512]
    assert training["recorded_args_imgsz"] == 256
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    binding = _load(path, weights, document)

    plan = binding.plan_for_native_shape((384, 384))
    assert plan.transform.name == "pad_to_size"
    assert plan.transform.model_shape == (512, 512)
    assert (plan.transform.pad_left, plan.transform.pad_top) == (64, 64)
    assert plan.network_imgsz == 512
    assert binding.plan_for_native_shape((512, 512)).transform.is_identity
    with pytest.raises(PoseModelInputContractError, match="no exact accepted profile"):
        binding.plan_for_native_shape((320, 320))


def test_measured_contract_fails_closed_on_changed_evidence(tmp_path: Path) -> None:
    root, weights, _ = _measured_package(tmp_path)
    document = _build(root)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    forged = copy.deepcopy(document)
    forged["payload"]["training_input"]["recorded_args_imgsz"] = 512
    forged["payload_digest"] = canonical_json_sha256(forged["payload"])
    path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(PoseModelInputContractError, match="recorded_args_imgsz"):
        _load(path, weights, forged)

    forged = copy.deepcopy(document)
    profile = forged["payload"]["runtime_profiles"][0]
    profile["status"] = "accepted" if profile["status"] == "rejected" else "rejected"
    forged["payload_digest"] = canonical_json_sha256(forged["payload"])
    path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(PoseModelInputContractError):
        _load(path, weights, forged)

    path.write_text(json.dumps(document), encoding="utf-8")
    (root / "args.yaml").write_text(
        "task: pose\nimgsz: 512\nrect: false\nmulti_scale: false\n", encoding="utf-8"
    )
    with pytest.raises(PoseModelInputContractError, match="digest changed"):
        _load(path, weights, document)


def test_measurement_for_other_weights_is_refused(tmp_path: Path) -> None:
    root, _, _ = _measured_package(tmp_path)
    (root / "weights" / "best.pt").write_bytes(b"different model bytes")
    with pytest.raises(PoseModelInputContractError, match="different model"):
        _build(root)


def test_single_builder_cli_requires_one_evidence_source(tmp_path: Path) -> None:
    root, _, _ = _measured_package(tmp_path)
    common = [
        "--model-package-root", str(root),
        "--model-set-id", SET_ID,
        "--model-run-id", RUN_ID,
        "--training-manifest-relative-path", "inputs/training.manifest.json",
        "--training-report-relative-path", "training_report.yaml",
        "--output", str(tmp_path / "out.json"),
        "--dry-run",
    ]
    with pytest.raises(SystemExit):
        cli.main(common + ["--model-stride", "32"])  # no evidence: v1 mode is gone
    assert cli.main(
        common
        + ["--network-geometry-measurement-relative-path", "pose_network_geometry_measurement.json"]
    ) == 0
