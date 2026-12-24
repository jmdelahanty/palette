"""Eye-mask quality gate: a gated row takes the keypoint body frame (v6/v7).

The supplied subject-shape forward axis is built from both eye mask
centroids, so on a row where either eye's mask is gated the kernel must not
use it: the row goes through the supplied-versus-keypoint merge as a fallback
row (reason bit 64), and has no frame when the keypoint frame is invalid.
Synthetic in-memory arrays only.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from fisheye.analysis import eye_angle_analysis as writer
from fisheye.analysis import eye_angle_kernel as kernel
from fisheye.pose.body_frame import compute_keypoint_body_frame
from tests.unit.fisheye.test_eye_angle_supplied_body_frame import (
    KEYPOINT_INDICES,
    _synthetic_inputs,
)

ROWS = 96
FALLBACK = int(kernel.REASON_BODY_FRAME_KEYPOINT_FALLBACK)
LEFT_GATE = int(kernel.REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE)
RIGHT_GATE = int(kernel.REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE)
# Rows with a valid keypoint frame, valid ellipses and successful detection.
BOTH_GATED = (10, 30)
LEFT_GATED = (12, 50)
RIGHT_GATED = (14, 60)
# Row 9's swim-bladder keypoint is made NaN: no keypoint frame there, but the
# eye midpoint (the v6 origin) is finite, so its supplied frame is usable.
NO_KEYPOINT_FRAME = 9
# Rows whose supplied frame is unusable anyway.
SUPPLIED_INVALID = (20, 30, 70)


def _rotate(vectors: np.ndarray, degrees: float) -> np.ndarray:
    theta = np.deg2rad(degrees)
    c, s = np.cos(theta), np.sin(theta)
    return np.stack(
        [c * vectors[:, 0] - s * vectors[:, 1], s * vectors[:, 0] + c * vectors[:, 1]],
        axis=1,
    ).astype(np.float32)


def _inputs():
    ellipse, ellipse_success, keypoints, success = _synthetic_inputs(ROWS)
    keypoints[NO_KEYPOINT_FRAME, KEYPOINT_INDICES["swim_bladder"]] = np.nan
    keypoint_frame = compute_keypoint_body_frame(
        keypoints, keypoint_indices=KEYPOINT_INDICES, detection_success=success
    )
    # A supplied frame 30 degrees off the keypoint frame (finite everywhere),
    # so any row still on the supplied frame is visibly different.
    base_forward = np.where(
        np.isfinite(keypoint_frame.forward_axis_xy), keypoint_frame.forward_axis_xy, 0.0
    )
    base_forward[~np.isfinite(keypoint_frame.forward_axis_xy).all(axis=1)] = [1.0, 0.0]
    forward = _rotate(base_forward, 30.0)
    left = np.stack([forward[:, 1], -forward[:, 0]], axis=1).astype(np.float32)
    valid = np.ones(ROWS, dtype=bool)
    valid[list(SUPPLIED_INVALID)] = False
    usable = np.ones((ROWS, 2), dtype=bool)
    usable[list(BOTH_GATED), :] = False
    usable[list(LEFT_GATED), 0] = False
    usable[list(RIGHT_GATED), 1] = False
    usable[NO_KEYPOINT_FRAME, :] = False
    return {
        "ellipse": ellipse,
        "ellipse_success": ellipse_success,
        "keypoints": keypoints,
        "success": success,
        "forward": forward,
        "left": left,
        "valid": valid,
        "usable": usable,
        "keypoint_frame": keypoint_frame,
    }


def _v6(data, *, usable=None, forward=None, left=None, rows=slice(None)):
    return kernel._process_chunk_v6(
        data["ellipse"][rows],
        data["ellipse_success"][rows],
        data["keypoints"][rows],
        data["success"][rows],
        keypoint_indices=KEYPOINT_INDICES,
        body_frame_forward_axis_xy=(data["forward"] if forward is None else forward)[rows],
        body_frame_left_axis_xy=(data["left"] if left is None else left)[rows],
        body_frame_axis_valid=data["valid"][rows],
        eye_mask_usable=None if usable is None else usable[rows],
    )


def _arrays(result) -> dict[str, np.ndarray]:
    return {
        field.name: np.asarray(getattr(result, field.name))
        for field in dataclasses.fields(result)
    }


def _assert_identical(a, b, rows=slice(None)) -> None:
    for name, values in _arrays(a).items():
        other = _arrays(b)[name]
        assert values.dtype == other.dtype, name
        np.testing.assert_array_equal(values[rows], other[rows], err_msg=name)


def _keypoint_expectation(data):
    """Every row on the keypoint frame, with the same gate."""

    return kernel._process_chunk_with_body_frame(
        data["ellipse"],
        data["ellipse_success"],
        data["keypoints"],
        data["success"],
        keypoint_indices=KEYPOINT_INDICES,
        body_frame=data["keypoint_frame"],
        eye_mask_usable=data["usable"],
    )


def _gated_rows(data) -> np.ndarray:
    return ~data["usable"].all(axis=1)


def test_both_eyes_gated_row_takes_the_keypoint_frame() -> None:
    data = _inputs()
    result, source = _v6(data, usable=data["usable"])
    ungated, ungated_source = _v6(data)
    frame = data["keypoint_frame"]
    for row in BOTH_GATED:
        assert frame.valid[row]
        np.testing.assert_array_equal(result.heading_deg[row], frame.heading_deg[row])
        np.testing.assert_array_equal(result.body_frame_forward_axis_xy[row], frame.forward_axis_xy[row])
        np.testing.assert_array_equal(result.body_frame_left_axis_xy[row], frame.left_axis_xy[row])
        np.testing.assert_array_equal(result.body_frame_origin_xy[row], frame.origin_xy[row])
        assert result.body_frame_valid[row]
        assert source[row] == kernel.EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK
        assert result.reason_codes[row] & FALLBACK
        assert result.reason_codes[row] & LEFT_GATE and result.reason_codes[row] & RIGHT_GATE
    expected = _keypoint_expectation(data)
    for name in ("left_centroid_deg", "right_centroid_deg", "vergence_centroid_deg"):
        np.testing.assert_array_equal(
            getattr(result, name)[list(BOTH_GATED)],
            getattr(expected, name)[list(BOTH_GATED)],
            err_msg=name,
        )
    # Row 10 was on the supplied frame without the gate (row 30's supplied
    # frame is invalid anyway), and the frames really differ there.
    assert ungated_source[10] == kernel.EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED
    assert not ungated.reason_codes[10] & FALLBACK
    assert abs(float(ungated.heading_deg[10]) - float(result.heading_deg[10])) > 1.0
    assert ungated.left_centroid_deg[10] != result.left_centroid_deg[10]


def test_one_eye_gated_row_measures_the_surviving_eye_on_the_keypoint_frame() -> None:
    data = _inputs()
    result, source = _v6(data, usable=data["usable"])
    ungated, _ = _v6(data)
    expected = _keypoint_expectation(data)
    for rows, kept in ((LEFT_GATED, "right"), (RIGHT_GATED, "left")):
        rows = list(rows)
        assert (source[rows] == kernel.EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK).all()
        assert ((result.reason_codes[rows] & FALLBACK) != 0).all()
        for name in (
            f"{kept}_deg",
            f"{kept}_signed_deg",
            f"{kept}_major_signed_deg",
            f"{kept}_eye_angle_deg",
            f"{kept}_minor_signed_deg",
            f"{kept}_gaze_deg",
            f"{kept}_nasal_gaze_deg",
            f"{kept}_gaze_xy",
        ):
            observed = getattr(result, name)[rows]
            assert np.isfinite(observed).all(), name
            np.testing.assert_array_equal(observed, getattr(expected, name)[rows], err_msg=name)
            # Not the supplied-frame value the ungated run measured.
            assert not np.array_equal(observed, getattr(ungated, name)[rows]), name
        assert not result.valid_frame[rows].any()


def test_gated_row_without_a_keypoint_frame_has_no_frame() -> None:
    data = _inputs()
    row = NO_KEYPOINT_FRAME
    assert not data["keypoint_frame"].valid[row]
    assert data["valid"][row] and data["success"][row]  # supplied frame was usable
    ungated, ungated_source = _v6(data)
    assert ungated_source[row] == kernel.EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED
    assert np.isfinite(ungated.heading_deg[row])
    result, source = _v6(data, usable=data["usable"])
    assert source[row] == kernel.EYE_ANGLE_BODY_FRAME_SOURCE_NONE
    assert not result.body_frame_valid[row]
    assert np.isnan(result.heading_deg[row])
    assert np.isnan(result.body_frame_forward_axis_xy[row]).all()
    assert np.isnan(result.body_frame_left_axis_xy[row]).all()
    for name in ("left_centroid_deg", "right_centroid_deg", "vergence_centroid_deg"):
        assert np.isnan(getattr(result, name)[row]), name
    assert result.reason_codes[row] & FALLBACK
    assert result.reason_codes[row] & int(kernel.REASON_HEADING_INVALID)
    assert not result.valid_left[row] and not result.valid_right[row]


def test_supplied_axes_on_gated_rows_change_no_output() -> None:
    """The rejected mask's frame is invisible: rotating the supplied axes by 15
    degrees on gated rows only leaves every output of every row unchanged."""

    data = _inputs()
    gated = _gated_rows(data)
    forward = data["forward"].copy()
    left = data["left"].copy()
    forward[gated] = _rotate(forward[gated], 15.0)
    left[gated] = _rotate(left[gated], 15.0)
    reference, reference_source = _v6(data, usable=data["usable"])
    moved, moved_source = _v6(data, usable=data["usable"], forward=forward, left=left)
    _assert_identical(reference, moved)
    np.testing.assert_array_equal(reference_source, moved_source)
    # The same rotation on an ungated run does change the gated rows' output.
    plain, _ = _v6(data)
    plain_moved, _ = _v6(data, forward=forward, left=left)
    assert not np.array_equal(
        plain.heading_deg[gated], plain_moved.heading_deg[gated], equal_nan=True
    )


def test_rows_without_a_gated_eye_are_unchanged_and_an_all_usable_gate_is_inert() -> None:
    data = _inputs()
    gated = _gated_rows(data)
    plain, plain_source = _v6(data)
    result, source = _v6(data, usable=data["usable"])
    _assert_identical(plain, result, rows=~gated)
    np.testing.assert_array_equal(plain_source[~gated], source[~gated])
    inert, inert_source = _v6(data, usable=np.ones((ROWS, 2), dtype=bool))
    _assert_identical(plain, inert)
    np.testing.assert_array_equal(plain_source, inert_source)


@pytest.mark.parametrize("edges", [(10, 11), (12, 50), (9, 10, 30, 31), (3, 14, 15, 61)])
def test_gated_rows_at_chunk_edges_match_the_whole_array(edges) -> None:
    data = _inputs()
    whole, whole_source = _v6(data, usable=data["usable"])
    bounds = [0, *edges, ROWS]
    parts = [
        _v6(data, usable=data["usable"], rows=slice(start, stop))
        for start, stop in zip(bounds[:-1], bounds[1:])
    ]
    for name, values in _arrays(whole).items():
        joined = np.concatenate([_arrays(part)[name] for part, _ in parts], axis=0)
        np.testing.assert_array_equal(values, joined, err_msg=name)
    np.testing.assert_array_equal(
        whole_source, np.concatenate([source for _, source in parts])
    )


def test_body_frame_row_counts_separate_switched_from_ordinary_fallback_rows() -> None:
    data = _inputs()
    counts = kernel._mask_quality_body_frame_row_counts(
        data["keypoints"],
        keypoint_indices=KEYPOINT_INDICES,
        body_frame_forward_axis_xy=data["forward"],
        body_frame_left_axis_xy=data["left"],
        body_frame_axis_valid=data["valid"],
        eye_mask_usable=data["usable"],
    )
    gated = sorted({*BOTH_GATED, *LEFT_GATED, *RIGHT_GATED, NO_KEYPOINT_FRAME})
    # Row 30 is gated with an unusable supplied frame; row 9 (no keypoint
    # frame) is switched: its supplied frame was usable.
    origin_finite = np.isfinite(
        kernel._v6_supplied_origin_xy(data["keypoints"], keypoint_indices=KEYPOINT_INDICES)
    ).all(axis=1)
    already = [row for row in gated if not data["valid"][row] or not origin_finite[row]]
    assert counts == {
        "switched_from_supplied_frame": len(gated) - len(already),
        "supplied_frame_already_unusable": len(already),
    }
    # Ungated rows with an unusable supplied frame (20, 70) are not counted.
    assert counts["supplied_frame_already_unusable"] == len(already) < len(
        [*already, 20, 70]
    )
    # Every gated row carries the fallback bit, switched or not; ungated
    # fallback rows carry it as before.
    result, _ = _v6(data, usable=data["usable"])
    assert ((result.reason_codes[gated] & FALLBACK) != 0).all()
    assert ((result.reason_codes[[20, 70]] & FALLBACK) != 0).all()


def test_driver_check_of_counts_against_reason_codes_and_the_sealed_record() -> None:
    codes = np.zeros(6, dtype=np.uint16)
    codes[1] = LEFT_GATE | FALLBACK
    codes[2] = LEFT_GATE | RIGHT_GATE | FALLBACK
    codes[4] = FALLBACK  # ordinary fallback row, not gated
    record = {
        "eye_unusable_row_counts": {
            "eye_left": 2,
            "eye_right": 1,
            "either_eye": 2,
            "both_eyes": 1,
        }
    }
    results = [
        {"mask_quality_body_frame_row_counts": {
            "switched_from_supplied_frame": 1, "supplied_frame_already_unusable": 0}},
        {"mask_quality_body_frame_row_counts": {
            "switched_from_supplied_frame": 0, "supplied_frame_already_unusable": 1}},
    ]
    assert writer._checked_mask_quality_body_frame_row_counts(
        results, codes, sealed_record=record
    ) == {"switched_from_supplied_frame": 1, "supplied_frame_already_unusable": 1}
    missing_bit = codes.copy()
    missing_bit[1] = LEFT_GATE
    with pytest.raises(RuntimeError, match="keypoint-fallback bit"):
        writer._checked_mask_quality_body_frame_row_counts(
            results, missing_bit, sealed_record=record
        )
    with pytest.raises(RuntimeError, match="sealed quality record"):
        writer._checked_mask_quality_body_frame_row_counts(
            results, codes[:2], sealed_record=record
        )
    with pytest.raises(ValueError, match="sum to"):
        writer._checked_mask_quality_body_frame_row_counts(
            results[:1], codes, sealed_record=record
        )
    with pytest.raises(RuntimeError, match="lacks exact body-frame row counts"):
        writer._checked_mask_quality_body_frame_row_counts(
            [*results, {}], codes, sealed_record=record
        )


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {"switched_from_supplied_frame": 1},
        {"switched_from_supplied_frame": 1, "supplied_frame_already_unusable": 1, "x": 0},
        {"switched_from_supplied_frame": -1, "supplied_frame_already_unusable": 3},
        {"switched_from_supplied_frame": True, "supplied_frame_already_unusable": 1},
        {"switched_from_supplied_frame": 1.0, "supplied_frame_already_unusable": 1},
        {"switched_from_supplied_frame": 1, "supplied_frame_already_unusable": 2},
    ],
)
def test_persisted_body_frame_row_counts_are_validated(value) -> None:
    with pytest.raises(ValueError, match="body_frame_row_counts"):
        writer.validate_eye_angle_mask_quality_body_frame_row_counts(
            value, gated_row_count=2
        )
    assert writer.validate_eye_angle_mask_quality_body_frame_row_counts(
        {"supplied_frame_already_unusable": 0, "switched_from_supplied_frame": 2},
        gated_row_count=2,
    ) == {"switched_from_supplied_frame": 2, "supplied_frame_already_unusable": 0}


def test_gated_row_with_failed_detection_is_counted_switched_and_has_no_frame() -> None:
    """The switched count follows the bit-64 rule (supplied axes usable),
    not whether the row ends with a frame: a gated row whose detection failed
    has no frame with or without the gate, yet it is counted as switched."""

    data = _inputs()
    row = 3  # detection failed in the synthetic inputs
    assert not data["success"][row] and data["valid"][row]
    origin = kernel._v6_supplied_origin_xy(data["keypoints"], keypoint_indices=KEYPOINT_INDICES)
    assert np.isfinite(origin[row]).all()  # supplied axes usable under the v6 rule
    usable = data["usable"].copy()
    usable[row, 0] = False
    plain, plain_source = _v6(data)
    assert plain_source[row] == kernel.EYE_ANGLE_BODY_FRAME_SOURCE_NONE
    assert not plain.reason_codes[row] & FALLBACK
    result, source = _v6(data, usable=usable)
    assert source[row] == kernel.EYE_ANGLE_BODY_FRAME_SOURCE_NONE
    assert not result.body_frame_valid[row]
    assert np.isnan(result.heading_deg[row])
    assert result.reason_codes[row] & FALLBACK
    assert result.reason_codes[row] & LEFT_GATE

    def counts(gate):
        return kernel._mask_quality_body_frame_row_counts(
            data["keypoints"],
            keypoint_indices=KEYPOINT_INDICES,
            body_frame_forward_axis_xy=data["forward"],
            body_frame_left_axis_xy=data["left"],
            body_frame_axis_valid=data["valid"],
            eye_mask_usable=gate,
        )

    before, after = counts(data["usable"]), counts(usable)
    assert after["switched_from_supplied_frame"] == before["switched_from_supplied_frame"] + 1
    assert after["supplied_frame_already_unusable"] == before["supplied_frame_already_unusable"]
