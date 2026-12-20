"""Eye-angle computation with body-frame axes supplied by the caller.

Covers the computation-only path for mask-derived (subject-shape) body frames.
Nothing here is wired into ``eye_angle_analysis.run``.
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import pytest

from fisheye.analysis import eye_angle_analysis as mod
from fisheye.pose.body_frame import compute_keypoint_body_frame
from fisheye.shared.heading_convention import wrap_delta_degrees
from tests.unit.fisheye import numeric_golden

KEYPOINT_INDICES = {"swim_bladder": 0, "eye_left": 1, "eye_right": 2}

# Captured from ``_process_chunk`` at origin/main 16ff4433e on
# ``_synthetic_inputs()`` before the supplied-body-frame path existed.  It is a
# raw-bytes digest, so it is checked against the stored golden arrays
# (provenance), never against live float output (see numeric_golden).
PROCESS_CHUNK_GOLDEN = "626b7d27dff1d1d87fb5f8e0ed88438d329f2aefd88afc24adfce8699d82e682"


def _synthetic_inputs(rows: int = 96, seed: int = 20261219):
    rng = np.random.default_rng(seed)
    heading = rng.uniform(-np.pi, np.pi, rows)
    forward = np.stack([np.cos(heading), np.sin(heading)], axis=1)
    lateral = np.stack([forward[:, 1], -forward[:, 0]], axis=1)  # anatomical left, y-down
    midpoint = rng.uniform(40.0, 80.0, (rows, 2))
    keypoints = np.zeros((rows, 3, 2), dtype=np.float32)
    keypoints[:, 0] = midpoint - 46.0 * forward + rng.normal(0, 1.5, (rows, 2))
    keypoints[:, 1] = midpoint + 10.0 * lateral + rng.normal(0, 1.5, (rows, 2))
    keypoints[:, 2] = midpoint - 10.0 * lateral + rng.normal(0, 1.5, (rows, 2))
    keypoints[5, 1] = np.nan
    keypoints[9, 0] = keypoints[9, 1:].mean(axis=0)  # degenerate forward axis
    keypoints[11, 1] = keypoints[11, 2]  # coincident eyes
    success = np.ones(rows, dtype=bool)
    success[[3, 17, 40]] = False
    ellipse = np.zeros((rows, 2, 5), dtype=np.float32)
    ellipse[:, :, 0:2] = keypoints[:, 1:3, :]
    ellipse[:, :, 2] = rng.uniform(14.0, 20.0, (rows, 2))
    ellipse[:, :, 3] = ellipse[:, :, 2] * rng.uniform(0.4, 0.8, (rows, 2))
    ellipse[:, :, 4] = rng.uniform(0.0, 180.0, (rows, 2))
    ellipse[7, 0, 3] = ellipse[7, 0, 2] * 0.99  # nearly circular
    ellipse[13, 1, 4] = np.nan
    ellipse_success = np.ones((rows, 2), dtype=bool)
    ellipse_success[[21, 22], [0, 1]] = False
    return ellipse, ellipse_success, keypoints, success


def _result_arrays(result: mod.EyeAngleResults) -> dict[str, np.ndarray]:
    return {
        field.name: np.ascontiguousarray(np.asarray(getattr(result, field.name)))
        for field in dataclasses.fields(result)
    }


def _arrays_digest(arrays: dict[str, np.ndarray]) -> str:
    hasher = hashlib.sha256()
    for name, value in arrays.items():
        hasher.update(name.encode())
        hasher.update(str(value.dtype).encode())
        hasher.update(str(value.shape).encode())
        hasher.update(np.ascontiguousarray(value).tobytes())
    return hasher.hexdigest()


def results_digest(result: mod.EyeAngleResults) -> str:
    """Raw-bytes digest: exact on one machine, NOT comparable across machines."""

    return _arrays_digest(_result_arrays(result))


def _assert_preserved(result: mod.EyeAngleResults) -> None:
    arrays = _result_arrays(result)
    golden = numeric_golden.load_or_write("process_chunk_v5_main_16ff4433e", arrays)
    # Provenance: the stored arrays are byte-for-byte the outputs captured at main.
    assert _arrays_digest(numeric_golden.substitute(arrays, golden)) == PROCESS_CHUNK_GOLDEN
    # Preservation: exact for bool/int/bytes and NaN pattern, tolerance for floats.
    numeric_golden.assert_matches(arrays, golden)


def test_process_chunk_outputs_are_preserved() -> None:
    ellipse, ellipse_success, keypoints, success = _synthetic_inputs()
    result = mod._process_chunk(
        ellipse, ellipse_success, keypoints, success, keypoint_indices=KEYPOINT_INDICES
    )
    _assert_preserved(result)


def _keypoint_frame(keypoints, success):
    return compute_keypoint_body_frame(
        keypoints, keypoint_indices=KEYPOINT_INDICES, detection_success=success
    )


def test_supplied_keypoint_axes_reproduce_process_chunk_exactly() -> None:
    ellipse, ellipse_success, keypoints, success = _synthetic_inputs()
    frame = _keypoint_frame(keypoints, success)
    supplied, source = mod._process_chunk_with_supplied_body_frame(
        ellipse,
        ellipse_success,
        keypoints,
        success,
        keypoint_indices=KEYPOINT_INDICES,
        supplied_origin_xy=frame.origin_xy,
        supplied_forward_axis_xy=frame.forward_axis_xy,
        supplied_left_axis_xy=frame.left_axis_xy,
        supplied_valid=frame.valid,
    )
    # Same process, same arithmetic: bit-identical on any one machine.
    baseline = mod._process_chunk(
        ellipse, ellipse_success, keypoints, success, keypoint_indices=KEYPOINT_INDICES
    )
    assert results_digest(supplied) == results_digest(baseline)
    _assert_preserved(supplied)
    expected_source = np.where(
        frame.valid,
        mod.EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED,
        mod.EYE_ANGLE_BODY_FRAME_SOURCE_NONE,
    )
    np.testing.assert_array_equal(source, expected_source)


def _rotate(vectors: np.ndarray, degrees: float) -> np.ndarray:
    # Rotation in the math-CCW sense after the y flip (heading convention).
    theta = np.deg2rad(degrees)
    x, y = vectors[:, 0], vectors[:, 1]
    return np.stack(
        [x * np.cos(theta) + y * np.sin(theta), -x * np.sin(theta) + y * np.cos(theta)],
        axis=1,
    ).astype(np.float32)


def test_invalid_supplied_rows_fall_back_to_keypoint_frame() -> None:
    ellipse, ellipse_success, keypoints, success = _synthetic_inputs()
    frame = _keypoint_frame(keypoints, success)
    baseline = mod._process_chunk(
        ellipse, ellipse_success, keypoints, success, keypoint_indices=KEYPOINT_INDICES
    )
    rows = keypoints.shape[0]
    supplied_valid = np.ones(rows, dtype=bool)
    supplied_valid[::3] = False
    supplied_forward = _rotate(np.nan_to_num(frame.forward_axis_xy, nan=1.0), 4.0)
    supplied_left = _rotate(np.nan_to_num(frame.left_axis_xy, nan=0.0), 4.0)
    supplied_forward[1] = np.nan  # marked valid but unusable: falls back
    result, source = mod._process_chunk_with_supplied_body_frame(
        ellipse,
        ellipse_success,
        keypoints,
        success,
        keypoint_indices=KEYPOINT_INDICES,
        supplied_origin_xy=np.zeros((rows, 2), dtype=np.float32),
        supplied_forward_axis_xy=supplied_forward,
        supplied_left_axis_xy=supplied_left,
        supplied_valid=supplied_valid,
    )

    use_supplied = supplied_valid & success
    use_supplied[1] = False
    fallback = ~use_supplied & frame.valid
    np.testing.assert_array_equal(
        source == mod.EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED, use_supplied
    )
    np.testing.assert_array_equal(
        source == mod.EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK, fallback
    )
    # Fallback rows are exactly the keypoint computation.
    for name in ("left_major_signed_deg", "right_major_signed_deg", "heading_deg", "valid_frame"):
        np.testing.assert_array_equal(
            np.asarray(getattr(result, name))[fallback],
            np.asarray(getattr(baseline, name))[fallback],
        )
    # Supplied rows use the supplied axes: heading rotates by 4 degrees and a
    # major-axis angle away from the half-plane flip moves by -4 degrees.
    compared = use_supplied & frame.valid
    np.testing.assert_allclose(
        wrap_delta_degrees(result.heading_deg[compared] - baseline.heading_deg[compared]),
        4.0,
        atol=1e-3,
    )
    both = compared & baseline.valid_left & (np.abs(baseline.left_major_signed_deg) < 80.0)
    assert np.count_nonzero(both) > 10
    np.testing.assert_allclose(
        result.left_major_signed_deg[both] - baseline.left_major_signed_deg[both],
        -4.0,
        atol=1e-3,
    )
    np.testing.assert_array_equal(result.body_frame_origin_xy[use_supplied], 0.0)
    np.testing.assert_array_equal(result.body_frame_valid, use_supplied | fallback)
    # Detection failure stays a failure even with a valid supplied frame.
    assert not result.valid_frame[3] and source[3] == mod.EYE_ANGLE_BODY_FRAME_SOURCE_NONE


def test_supplied_body_frame_shapes_are_checked() -> None:
    ellipse, ellipse_success, keypoints, success = _synthetic_inputs()
    rows = keypoints.shape[0]
    good = np.zeros((rows, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="forward axis must have shape"):
        mod._process_chunk_with_supplied_body_frame(
            ellipse,
            ellipse_success,
            keypoints,
            success,
            keypoint_indices=KEYPOINT_INDICES,
            supplied_origin_xy=good,
            supplied_forward_axis_xy=np.zeros((rows - 1, 2), dtype=np.float32),
            supplied_left_axis_xy=good,
            supplied_valid=np.ones(rows, dtype=bool),
        )


def test_subject_shape_body_frames_share_the_keypoint_frame_convention() -> None:
    """Same anchors -> same forward/left/heading in all three estimators.

    The keypoint frame (``compute_keypoint_body_frame``), the legacy ROI
    subject-shape frame (``subject_shape_runs._compute_body_frame_batch``) and
    the canonical camera frame (``derive_canonical_subject_shape_body_frame``)
    agree on rows where eye_left lies on ``left_axis(forward)``.  On a mirrored
    row (eye_left on the other side) the keypoint and legacy frames flip the
    left axis, while the canonical frame refuses the row.
    """

    from fisheye.analysis import subject_shape_runs as shape_mod
    from fisheye.shared.subject_shape_coordinate_publication import (
        derive_canonical_subject_shape_body_frame,
    )

    _ellipse, _ellipse_success, keypoints, _success = _synthetic_inputs()
    rows = keypoints.shape[0]
    keypoints = np.nan_to_num(keypoints, nan=50.0)
    keypoints[9] = [[10.0, 50.0], [60.0, 40.0], [60.0, 60.0]]
    keypoints[11] = [[10.0, 50.0], [60.0, 40.0], [60.0, 60.0]]
    keypoints[5] = [[50.0, 90.0], [40.0, 40.0], [60.0, 40.0]]
    mirrored = 4
    keypoints[mirrored, [1, 2]] = keypoints[mirrored, [2, 1]]
    success = np.ones(rows, dtype=bool)
    kp_frame = _keypoint_frame(keypoints, success)

    def batch(index: int):
        return shape_mod.ComponentBatch(
            mask_present=np.ones(rows, dtype=bool),
            area_px=np.ones(rows, dtype=np.float32),
            centroid_xy=keypoints[:, index].astype(np.float32),
            centroid_valid=np.ones(rows, dtype=bool),
            bbox_xyxy=np.zeros((rows, 4), dtype=np.float32),
            bbox_valid=np.ones(rows, dtype=bool),
            principal_axis_xy=np.zeros((rows, 2), dtype=np.float32),
            principal_axis_valid=np.zeros(rows, dtype=bool),
            principal_axis_length_px=np.zeros(rows, dtype=np.float32),
            secondary_axis_length_px=np.zeros(rows, dtype=np.float32),
            ellipse_params=np.zeros((rows, 5), dtype=np.float32),
            ellipse_success=np.zeros(rows, dtype=bool),
        )

    legacy = shape_mod._compute_body_frame_batch(
        {"swim_bladder": batch(0), "eye_left": batch(1), "eye_right": batch(2)}
    )
    canonical = derive_canonical_subject_shape_body_frame(
        ("eye_left", "eye_right", "swim_bladder"),
        keypoints[:, [1, 2, 0]].astype(np.float32),
        np.ones((rows, 3), dtype=bool),
    )
    assert kp_frame.valid.all() and legacy.valid.all()
    normal = np.ones(rows, dtype=bool)
    normal[mirrored] = False
    np.testing.assert_array_equal(canonical["valid"], normal)
    for other in (legacy, canonical):
        forward = np.asarray(other.forward_axis_xy if hasattr(other, "forward_axis_xy") else other["forward_axis_xy"])
        left = np.asarray(other.left_axis_xy if hasattr(other, "left_axis_xy") else other["left_axis_xy"])
        heading = np.asarray(other.heading_deg if hasattr(other, "heading_deg") else other["heading_deg"])
        np.testing.assert_allclose(forward[normal], kp_frame.forward_axis_xy[normal], atol=1e-6)
        np.testing.assert_allclose(left[normal], kp_frame.left_axis_xy[normal], atol=1e-6)
        np.testing.assert_allclose(heading[normal], kp_frame.heading_deg[normal], atol=1e-4)
    # Mirrored row: keypoint and legacy frames both flip the left axis.
    np.testing.assert_allclose(legacy.left_axis_xy[mirrored], kp_frame.left_axis_xy[mirrored], atol=1e-6)
    fwd = kp_frame.forward_axis_xy[mirrored]
    np.testing.assert_allclose(kp_frame.left_axis_xy[mirrored], [-fwd[1], fwd[0]], atol=1e-6)
