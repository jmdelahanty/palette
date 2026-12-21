"""Pure in-memory binding of the live acquisition crop ledger to canonical arrays."""

from __future__ import annotations

import numpy as np
import pytest

from fisheye.detection.acquisition_live_binding import (
    ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_ID,
    AcquisitionCropLedgerRows,
    AcquisitionLiveDetectionRefusal,
    bind_acquisition_live_detections,
)
from fisheye.shared.instance_keys import mint_detection_instance_keys
from fisheye.shared.zarr.detection_schema import (
    CANONICAL_DETECTION_SCHEMA_V1,
    derive_canonical_detection_geometry,
)


RECORDING = "source_recording_live_binding_fixture"
CAMERA = "2010093"
WIDTH = 640
HEIGHT = 480

CODE_MAPS = {
    "crop_state": {"blank_no_detection": 0, "detected_crop": 1},
    "crop_rect_coordinate_space": {"full_frame_pixels": 0},
    "crop_rect_layout": {"xywh_top_left": 0},
    "crop_rect_semantics": {"actual_clamped_source_roi": 0},
    "detection_rect_coordinate_space": {"full_frame_pixels": 0},
    "detection_rect_layout": {"xywh_top_left": 0},
    "detection_rect_semantics": {"selected_postprocessed_model_detection": 0},
    "detection_source": {"model": 0, "none": 1},
    "selection_policy": {"largest_detection_by_confidence": 0},
}


def _ledger(
    boxes: list[tuple[float, float, float, float] | None],
    *,
    confidences: list[float] | None = None,
    code_maps=None,
    camera: str = CAMERA,
    record_sha256: str = "c" * 64,
    overrides: dict[str, np.ndarray] | None = None,
) -> AcquisitionCropLedgerRows:
    n = len(boxes)
    has = np.asarray([box is not None for box in boxes], dtype=bool)
    xywh = np.asarray(
        [box if box is not None else (0.0, 0.0, 0.0, 0.0) for box in boxes],
        dtype=np.float64,
    ).reshape(n, 4)
    if confidences is None:
        confidences = [0.9 if box is not None else 0.0 for box in boxes]
    arrays = {
        "source_recording_frame_ids": np.arange(1, n + 1, dtype=np.int64),
        "source_recording_frame_indices": np.arange(n, dtype=np.int64),
        "has_detection": has,
        "blank_frame": ~has,
        "detection_rect_valid": has.copy(),
        "source_detection_xywh": xywh,
        "source_detection_confidence": np.asarray(confidences, dtype=np.float64),
        "crop_state_codes": np.where(has, 1, 0).astype(np.int16),
        "detection_rect_coordinate_space_codes": np.zeros(n, dtype=np.int16),
        "detection_rect_layout_codes": np.zeros(n, dtype=np.int16),
        "detection_rect_semantics_codes": np.zeros(n, dtype=np.int16),
        "detection_source_codes": np.where(has, 0, 1).astype(np.int16),
        "selection_policy_codes": np.zeros(n, dtype=np.int16),
    }
    arrays.update(overrides or {})
    return AcquisitionCropLedgerRows(
        run_name="crop_ledger_fixture",
        record_sha256=record_sha256,
        schema_id="palette.acquisition_crop_stream_ledger.v1",
        schema_version=1,
        camera_serial=camera,
        row_count=n,
        detected_row_count=int(has.sum()),
        blank_row_count=int((~has).sum()),
        code_maps=code_maps or CODE_MAPS,
        arrays=arrays,
    )


def _bind(ledger, *, n_frames=None, camera=CAMERA, width=WIDTH, height=HEIGHT):
    return bind_acquisition_live_detections(
        ledger,
        recording_identity=RECORDING,
        camera_serial=camera,
        n_frames=ledger.row_count if n_frames is None else n_frames,
        source_width=width,
        source_height=height,
    )


BOXES = [
    (100.0, 120.0, 20.0, 30.0),
    (102.0, 121.0, 20.0, 30.0),
    None,
    (110.0, 125.0, 22.0, 28.0),
    (0.0, 0.0, 10.0, 10.0),
    (630.0, 470.0, 10.0, 10.0),
]


def test_one_row_per_detected_frame_and_blank_frames_are_empty_intervals() -> None:
    bound = _bind(_ledger(BOXES))
    arrays = bound.arrays
    assert tuple(arrays) == CANONICAL_DETECTION_SCHEMA_V1.binding_paths
    CANONICAL_DETECTION_SCHEMA_V1.require(dict(arrays), dimensions=bound.dimensions)
    np.testing.assert_array_equal(arrays["instances/frame_indices"], [0, 1, 3, 4, 5])
    np.testing.assert_array_equal(
        arrays["instances/source_acquisition_frame_index"], [0, 1, 3, 4, 5]
    )
    np.testing.assert_array_equal(
        arrays["instances/frame_row_offsets"], [0, 1, 2, 2, 3, 4, 5]
    )
    assert bound.dimensions.n_frames == 6
    assert bound.dimensions.n_instances == 5
    assert bound.failed_crop_frame_count == 1
    assert bound.detected_frame_count == 5
    np.testing.assert_array_equal(arrays["instances/class_ids"], np.zeros(5))
    np.testing.assert_allclose(
        arrays["instances/scores"], np.full(5, 0.9, dtype=np.float32)
    )


def test_frame_identity_is_recording_frame_id_minus_one() -> None:
    ledger = _ledger(BOXES)
    bound = _bind(ledger)
    ids = ledger.arrays["source_recording_frame_ids"][ledger.arrays["has_detection"]]
    np.testing.assert_array_equal(bound.arrays["instances/frame_indices"], ids - 1)


def test_geometry_is_the_declared_xywh_without_correction() -> None:
    bound = _bind(_ledger(BOXES))
    bbox_img = bound.arrays["instances/bbox_img_xyxy"]
    np.testing.assert_allclose(bbox_img[0], [100.0, 120.0, 120.0, 150.0], atol=1e-3)
    np.testing.assert_allclose(bbox_img[3], [0.0, 0.0, 10.0, 10.0], atol=1e-3)
    np.testing.assert_allclose(bbox_img[4], [630.0, 470.0, 640.0, 480.0], atol=1e-3)
    expected_bbox, expected_centers = derive_canonical_detection_geometry(
        bound.arrays["instances/bbox_norm_coords"],
        source_width=WIDTH,
        source_height=HEIGHT,
    )
    np.testing.assert_array_equal(bbox_img, expected_bbox)
    np.testing.assert_array_equal(bound.arrays["instances/centers_img_xy"], expected_centers)
    convention = bound.binding_evidence["document"]["coordinate_convention"]
    assert convention["declared_coordinate_space"] == "full_frame_pixels"
    assert convention["declared_layout"] == "xywh_top_left"
    assert convention["correction_applied"] == "none"


def test_instance_keys_are_the_default_detect_time_keys_and_deterministic() -> None:
    first = _bind(_ledger(BOXES))
    second = _bind(_ledger(BOXES))
    keys = first.arrays["instances/instance_key"]
    assert np.unique(keys).size == keys.size
    np.testing.assert_array_equal(keys, second.arrays["instances/instance_key"])
    expected = mint_detection_instance_keys(
        recording_identity=RECORDING,
        frame_indices=first.arrays["instances/frame_indices"],
        bbox_norm_coords=first.arrays["instances/bbox_norm_coords"],
        class_ids=first.arrays["instances/class_ids"],
    )
    np.testing.assert_array_equal(keys, expected)
    assert first.binding_evidence == second.binding_evidence


def test_binding_evidence_names_the_ledger_and_counts() -> None:
    bound = _bind(_ledger(BOXES))
    document = bound.binding_evidence["document"]
    assert document["schema_id"] == ACQUISITION_LIVE_DETECTION_BINDING_SCHEMA_ID
    assert document["ledger"]["record_sha256"] == "c" * 64
    assert document["ledger"]["row_count"] == 6
    assert document["failed_crop_frames"]["count"] == 1
    assert document["row_selection"]["ledger_selection_policies"] == [
        "largest_detection_by_confidence"
    ]


def test_all_blank_ledger_gives_a_valid_empty_run() -> None:
    bound = _bind(_ledger([None, None, None]))
    assert bound.dimensions.n_instances == 0
    assert bound.failed_crop_frame_count == 3
    np.testing.assert_array_equal(bound.arrays["instances/frame_row_offsets"], [0, 0, 0, 0])
    CANONICAL_DETECTION_SCHEMA_V1.require(dict(bound.arrays), dimensions=bound.dimensions)


@pytest.mark.parametrize(
    "mutate,code",
    [
        (
            lambda a: a["source_detection_xywh"].__setitem__((2, 0), 5.0),
            "blank_row_nonzero_box",
        ),
        (
            lambda a: a["source_detection_confidence"].__setitem__(2, 0.3),
            "blank_row_nonzero_box",
        ),
        (
            lambda a: a["detection_rect_valid"].__setitem__(2, True),
            "blank_row_valid_rect",
        ),
        (
            lambda a: a["detection_rect_coordinate_space_codes"].__setitem__(0, 1),
            "ledger_code_unmapped",
        ),
        (
            lambda a: a["source_recording_frame_ids"].__setitem__(4, 9),
            "frame_identity_not_dense",
        ),
        (
            lambda a: a["source_recording_frame_indices"].__setitem__(1, 7),
            "frame_index_not_id_minus_one",
        ),
        (
            lambda a: a["blank_frame"].__setitem__(0, True),
            "detection_blank_state_inconsistent",
        ),
        (
            lambda a: a["source_detection_xywh"].__setitem__((0, 2), 0.0),
            "box_nonfinite_or_nonpositive",
        ),
        (
            lambda a: a["source_detection_xywh"].__setitem__((5, 2), 11.0),
            "box_outside_native_extent",
        ),
        (
            lambda a: a["source_detection_xywh"].__setitem__((1, 0), -0.5),
            "box_outside_native_extent",
        ),
        (
            lambda a: a["source_detection_confidence"].__setitem__(0, 1.5),
            "confidence_invalid",
        ),
    ],
)
def test_row_level_refusals(mutate, code) -> None:
    ledger = _ledger(BOXES)
    mutate(ledger.arrays)
    with pytest.raises(AcquisitionLiveDetectionRefusal) as caught:
        _bind(ledger)
    assert caught.value.code == code


@pytest.mark.parametrize(
    "name,value,code",
    [
        ("detection_rect_coordinate_space", {"crop_frame_pixels": 0}, "coordinate_space_unsupported"),
        ("detection_rect_layout", {"xyxy": 0}, "layout_unsupported"),
        ("detection_rect_semantics", {"raw_model_detection": 0}, "semantics_unsupported"),
        ("detection_source", {"synthetic": 0, "none": 1}, "detection_source_unsupported"),
        ("selection_policy", {"nearest_previous": 0}, "selection_policy_unsupported"),
    ],
)
def test_declared_convention_refusals(name, value, code) -> None:
    code_maps = {**CODE_MAPS, name: value}
    with pytest.raises(AcquisitionLiveDetectionRefusal) as caught:
        _bind(_ledger(BOXES, code_maps=code_maps))
    assert caught.value.code == code


def test_extent_and_camera_refusals() -> None:
    ledger = _ledger(BOXES)
    with pytest.raises(AcquisitionLiveDetectionRefusal) as caught:
        _bind(ledger, n_frames=7)
    assert caught.value.code == "ledger_row_count_mismatch"
    with pytest.raises(AcquisitionLiveDetectionRefusal) as caught:
        _bind(ledger, camera="2010094")
    assert caught.value.code == "camera_mismatch"
    with pytest.raises(AcquisitionLiveDetectionRefusal) as caught:
        _bind(ledger, width=600)
    assert caught.value.code == "box_outside_native_extent"


def test_declared_ledger_counts_must_match_arrays() -> None:
    ledger = _ledger(BOXES)
    tampered = AcquisitionCropLedgerRows(
        **{**ledger.__dict__, "blank_row_count": 0, "detected_row_count": 6}
    )
    with pytest.raises(AcquisitionLiveDetectionRefusal) as caught:
        _bind(tampered)
    assert caught.value.code == "ledger_declared_counts_mismatch"
