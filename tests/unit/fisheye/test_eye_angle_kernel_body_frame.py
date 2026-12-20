from __future__ import annotations

import numpy as np
import pytest

from fisheye.analysis import eye_angle_kernel
from fisheye.pose.body_frame import (
    HEADING_SOURCE_KEYPOINT_FALLBACK,
    HEADING_SOURCE_MASK,
    HEADING_SOURCE_NONE,
    compute_keypoint_body_frame,
    compute_mask_centroid_body_frame,
    compute_mask_with_keypoint_fallback_body_frame,
)

INDICES = {"swim_bladder": 0, "eye_left": 1, "eye_right": 2}
NAN = float("nan")

MASK_CENTROIDS = np.array([[[170.0, 200.0], [200.0, 192.0], [200.0, 208.0]]])
KEYPOINTS = np.array([[[170.46, 205.21], [198.61, 192.12], [201.39, 207.88]]])
ELLIPSES = np.array([[[200.0, 192.0, 18.0, 11.0, 160.0], [200.0, 208.0, 18.0, 11.0, 20.0]]], dtype=np.float32)
SUCCESS = np.ones((1, 2), dtype=bool)
DETECTED = np.ones(1, dtype=bool)


def _run(keypoints, mask_centroids=None, ellipses=ELLIPSES, **kwargs):
    rows = keypoints.shape[0]
    body_frame = None
    if mask_centroids is not None:
        body_frame, _ = compute_mask_with_keypoint_fallback_body_frame(
            keypoints, mask_centroids, keypoint_indices=INDICES
        )
    return eye_angle_kernel._process_chunk(
        ellipses,
        np.ones((rows, 2), dtype=bool),
        keypoints.astype(np.float32),
        np.ones(rows, dtype=bool),
        keypoint_indices=INDICES,
        body_frame=body_frame,
        **kwargs,
    )


def test_eye_angles_under_mask_and_keypoint_frames() -> None:
    mask = _run(KEYPOINTS, MASK_CENTROIDS)
    keypoint = _run(KEYPOINTS)
    np.testing.assert_allclose(mask.left_eye_angle_deg, [-20.0], atol=0.05)
    np.testing.assert_allclose(mask.right_eye_angle_deg, [-20.0], atol=0.05)
    np.testing.assert_allclose(mask.vergence_eye_angle_deg, [-40.0], atol=0.05)
    np.testing.assert_allclose(keypoint.left_eye_angle_deg, [-10.0], atol=0.05)
    np.testing.assert_allclose(keypoint.right_eye_angle_deg, [-30.0], atol=0.05)
    np.testing.assert_allclose(keypoint.vergence_eye_angle_deg, [-40.0], atol=0.05)
    np.testing.assert_allclose(mask.heading_deg, [0.0], atol=1e-5)
    np.testing.assert_allclose(keypoint.heading_deg, [10.0], atol=0.05)


def test_identical_keypoints_and_centroids_give_identical_results() -> None:
    explicit = _run(MASK_CENTROIDS.astype(np.float32), MASK_CENTROIDS)
    default = _run(MASK_CENTROIDS.astype(np.float32))
    for name in eye_angle_kernel.EyeAngleResults.__dataclass_fields__:
        a, b = getattr(explicit, name), getattr(default, name)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name


def test_default_and_explicit_keypoint_body_frame_are_byte_identical() -> None:
    rng = np.random.default_rng(6)
    keypoints = rng.uniform(0, 384, size=(200, 3, 2)).astype(np.float32)
    keypoints[rng.random((200, 3)) < 0.05] = np.nan
    params = np.tile(ELLIPSES, (200, 1, 1))
    success = np.ones((200, 2), dtype=bool)
    detected = rng.random(200) < 0.9
    default = eye_angle_kernel._process_chunk(params, success, keypoints, detected, keypoint_indices=INDICES)
    frame = compute_keypoint_body_frame(keypoints, keypoint_indices=INDICES, detection_success=detected)
    explicit = eye_angle_kernel._process_chunk(
        params, success, keypoints, detected, keypoint_indices=INDICES, body_frame=frame
    )
    for name in eye_angle_kernel.EyeAngleResults.__dataclass_fields__:
        a, b = getattr(default, name), getattr(explicit, name)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name


def _jittered_keypoints(offset_px: float) -> np.ndarray:
    """Keypoints with the swim-bladder keypoint moved ``offset_px`` sideways (image y) of the fixed mask frame."""
    keypoints = MASK_CENTROIDS.copy()
    keypoints[0, 0, 1] += offset_px
    return keypoints


def test_sideways_keypoint_jitter_moves_default_angles_but_not_mask_angles() -> None:
    steady = _run(_jittered_keypoints(0.0))
    jittered_default = _run(_jittered_keypoints(8.0))
    steady_mask = _run(_jittered_keypoints(0.0), MASK_CENTROIDS)
    jittered_mask = _run(_jittered_keypoints(8.0), MASK_CENTROIDS)
    shift = abs(float(jittered_default.left_eye_angle_deg[0] - steady.left_eye_angle_deg[0]))
    assert shift > 10.0
    assert jittered_mask.left_eye_angle_deg.tobytes() == steady_mask.left_eye_angle_deg.tobytes()
    assert jittered_mask.right_eye_angle_deg.tobytes() == steady_mask.right_eye_angle_deg.tobytes()
    assert jittered_mask.vergence_eye_angle_deg.tobytes() == steady_mask.vergence_eye_angle_deg.tobytes()


def test_fallback_row_uses_keypoint_heading_and_invalid_row_flags_heading_invalid() -> None:
    mask = np.tile(MASK_CENTROIDS, (3, 1, 1))
    keypoints = np.tile(KEYPOINTS, (3, 1, 1))
    mask[1, 0] = NAN
    mask[2, 0] = NAN
    keypoints[2, 2] = NAN
    frame, source = compute_mask_with_keypoint_fallback_body_frame(keypoints, mask, keypoint_indices=INDICES)
    assert source.tolist() == [HEADING_SOURCE_MASK, HEADING_SOURCE_KEYPOINT_FALLBACK, HEADING_SOURCE_NONE]
    result = eye_angle_kernel._process_chunk(
        np.tile(ELLIPSES, (3, 1, 1)),
        np.ones((3, 2), dtype=bool),
        keypoints.astype(np.float32),
        np.ones(3, dtype=bool),
        keypoint_indices=INDICES,
        body_frame=frame,
    )
    np.testing.assert_allclose(result.left_eye_angle_deg[:2], [-20.0, -10.0], atol=0.05)
    np.testing.assert_allclose(result.heading_deg[:2], [0.0, 10.0], atol=0.05)
    assert np.isnan(result.left_eye_angle_deg[2])
    assert result.reason_codes[:2].tolist() == [0, 0]
    assert result.reason_codes[2] & eye_angle_kernel.REASON_HEADING_INVALID
    assert not result.valid_frame[2]


def test_body_frame_with_wrong_row_count_raises() -> None:
    frame = compute_mask_centroid_body_frame(
        np.zeros((2, 2)), np.ones((2, 2)) * [0.0, 5.0], np.ones((2, 2)) * [0.0, -5.0]
    )
    with pytest.raises(ValueError, match="body_frame has 2 rows"):
        eye_angle_kernel._process_chunk(
            ELLIPSES,
            SUCCESS,
            KEYPOINTS.astype(np.float32),
            DETECTED,
            keypoint_indices=INDICES,
            body_frame=frame,
        )


def test_centroid_angles_use_keypoint_positions_against_the_supplied_axes() -> None:
    mask = _run(KEYPOINTS, MASK_CENTROIDS)
    keypoint = _run(KEYPOINTS)
    keypoints = KEYPOINTS.astype(np.float32)[0]
    head_center = keypoints.mean(axis=0)
    mask_frame, _ = compute_mask_with_keypoint_fallback_body_frame(
        KEYPOINTS, MASK_CENTROIDS, keypoint_indices=INDICES
    )
    forward, left = mask_frame.forward_axis_xy[0], mask_frame.left_axis_xy[0]
    vector = keypoints[1] - head_center
    expected_left = np.degrees(np.arctan2(vector @ left, vector @ forward))
    np.testing.assert_allclose(mask.left_centroid_deg, [expected_left], atol=1e-4)
    assert abs(float(mask.left_centroid_deg[0] - keypoint.left_centroid_deg[0])) > 5.0
