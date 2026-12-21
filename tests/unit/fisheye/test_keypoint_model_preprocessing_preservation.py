"""Byte-preservation goldens for the Ultralytics keypoint model preprocessing.

The goldens in ``tests/fixtures/keypoint_model_preprocessing_v2_goldens`` were
captured on main ``6d2811d89`` before the external-program preprocessing
implementation was added.  Every existing profile must still persist exactly
the same ``model_preprocessing`` record, the same whole context record and the
same context digest (canonical JSON, so the comparison is machine independent).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fisheye.shared.keypoint_coordinate_publication import (
    KEYPOINT_COORDINATE_CONTEXT_ATTR,
    load_persisted_keypoint_coordinate_context,
    prepare_keypoint_coordinate_context,
)
from fisheye.shared.keypoint_preprocessing_runtime import (
    resolve_keypoint_preprocessing_runtime,
)
from fisheye.shared.keypoint_terminal_pixel_evidence import (
    DIRECT_HYBRID_TERMINAL_EVIDENCE_PROFILE,
)
from fisheye.shared.model_input_transform import ModelInputTransform
from fisheye.shared.zarr.keypoint_manifest import KeypointPreprocessingReference
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_run_completion import mark_run_complete
from tests.unit.fisheye.test_keypoint_coordinate_publication import (
    _artifact,
    _fixture,
)

GOLDEN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "keypoint_model_preprocessing_v2_goldens"
)
PROFILES = ("ordinary_numpy_list", "ordinary_tensor", "direct_hybrid")

_PADDED = ModelInputTransform(
    name="pad_to_size",
    native_height=40,
    native_width=40,
    model_height=48,
    model_width=52,
    pad_top=4,
    pad_bottom=4,
    pad_left=6,
    pad_right=6,
)
_IDENTITY = ModelInputTransform(
    name="identity",
    native_height=40,
    native_width=40,
    model_height=40,
    model_width=40,
)


def preservation_preprocessing_reference(name: str) -> KeypointPreprocessingReference:
    """Return one existing-profile preprocessing reference for the 40x40 fixture."""

    if name in {"ordinary_numpy_list", "ordinary_tensor"}:
        return KeypointPreprocessingReference(
            profile_id="yolo_pose_flat_cache_v1",
            profile_version=1,
            input_mode="flat_bin_node_scratch",
            document={
                "model_input_mode": (
                    "numpy-list" if name == "ordinary_numpy_list" else "tensor"
                ),
                "model_input_transform": _PADDED.to_attrs(),
                "coordinate_contract_mode": "legacy_noncanonical",
            },
        )
    if name == "direct_hybrid":
        return KeypointPreprocessingReference(
            profile_id=DIRECT_HYBRID_TERMINAL_EVIDENCE_PROFILE,
            profile_version=1,
            input_mode="numpy_list",
            document={
                "evidence_semantics": "observed_completed_inference_runtime_v1",
                "coordinate_contract_mode": "legacy_noncanonical",
                "observed_input_mode_effective": "numpy-list",
                "observed_runtime": {
                    "input_mode_effective": "numpy-list",
                    "model_input_transform": _IDENTITY.to_attrs(),
                    "model_input_shape_hw": [40, 40],
                    "model_network_input_shape_hw": [40, 40],
                    "native_roi_shape_hw": [40, 40],
                },
            },
        )
    raise AssertionError(name)


def load_golden(name: str) -> dict:
    return json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", PROFILES)
def test_existing_profile_context_record_is_byte_identical_to_golden(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    golden = load_golden(name)
    root, run, _crop, _roi_images = _fixture(monkeypatch)
    transform, submitted_input_mode = resolve_keypoint_preprocessing_runtime(
        preservation_preprocessing_reference(name)
    )
    assert submitted_input_mode == golden["submitted_input_mode"]

    context = prepare_keypoint_coordinate_context(
        root,
        "keypoints_runs/k1",
        crop_path="crop_runs/c1",
        model_input_transform=transform,
        preprocessing_input_mode=submitted_input_mode,
        model_artifact=_artifact(),
    )

    record = run.attrs[KEYPOINT_COORDINATE_CONTEXT_ATTR]
    assert record["model_preprocessing"] == golden["model_preprocessing"]
    assert record == golden["context"]
    assert canonical_json_sha256(record) == golden["context_sha256"]
    assert run.attrs[f"{KEYPOINT_COORDINATE_CONTEXT_ATTR}_sha256"] == (
        golden["context_sha256"]
    )
    assert context.context_record.record_sha256 == golden["context_sha256"]
    assert context.preprocessing_input_mode == golden["submitted_input_mode"]


@pytest.mark.parametrize("name", PROFILES)
def test_existing_profile_golden_context_reloads_after_completion(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """The persisted reader still accepts the exact historical record bytes."""

    golden = load_golden(name)
    root, run, _crop, _roi_images = _fixture(monkeypatch)
    transform, submitted_input_mode = resolve_keypoint_preprocessing_runtime(
        preservation_preprocessing_reference(name)
    )
    prepare_keypoint_coordinate_context(
        root,
        "keypoints_runs/k1",
        crop_path="crop_runs/c1",
        model_input_transform=transform,
        preprocessing_input_mode=submitted_input_mode,
        model_artifact=_artifact(),
    )
    run.attrs["coordinate_contract"] = "canonical_v2"
    run.attrs["stage_selector_eligible"] = True
    mark_run_complete(run)

    reloaded = load_persisted_keypoint_coordinate_context(root, "keypoints_runs/k1")
    assert reloaded.context_record.record == golden["context"]
    assert reloaded.context_record.record_sha256 == golden["context_sha256"]
    assert reloaded.preprocessing_input_mode == golden["submitted_input_mode"]
