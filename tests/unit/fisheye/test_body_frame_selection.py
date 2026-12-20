from __future__ import annotations

import numpy as np
import pytest

from fisheye.pose.body_frame import (
    HEADING_SOURCE_KEYPOINT_FALLBACK,
    HEADING_SOURCE_MASK,
    HEADING_SOURCE_NONE,
    BodyFrameResult,
    compute_keypoint_body_frame,
    compute_mask_centroid_body_frame,
    compute_mask_with_keypoint_fallback_body_frame,
    select_body_frame,
)
from fisheye.shared.detect_reason_codec import decode_reason_bytes
from fisheye.shared.heading_convention import wrap_delta_degrees

INDICES = {"swim_bladder": 0, "eye_left": 1, "eye_right": 2}
NAN = float("nan")


def _fish(heading_deg: float, centre=(200.0, 200.0), body_px=30.0, eye_half_px=8.0) -> np.ndarray:
    """(1, 3, 2) swim-bladder, left-eye, right-eye points of a fish heading at ``heading_deg``.

    Heading convention: degrees(atan2(-forward_y, forward_x)) on y-down pixels.
    """
    theta = np.deg2rad(heading_deg)
    forward = np.array([np.cos(theta), -np.sin(theta)])
    left = np.array([forward[1], -forward[0]])
    eye_mid = np.asarray(centre, dtype=float)
    return np.stack([eye_mid - body_px * forward, eye_mid + eye_half_px * left, eye_mid - eye_half_px * left])[None]


def _mask_frame(points: np.ndarray, **kwargs) -> BodyFrameResult:
    return compute_mask_centroid_body_frame(points[:, 0], points[:, 1], points[:, 2], **kwargs)


def _reasons(frame: BodyFrameResult) -> list[str]:
    return decode_reason_bytes(frame.failure_reason_bytes).tolist()


def test_heading_source_codes() -> None:
    assert (HEADING_SOURCE_MASK, HEADING_SOURCE_KEYPOINT_FALLBACK, HEADING_SOURCE_NONE) == (0, 1, -1)


@pytest.mark.parametrize("heading", [0.0, 10.0, 90.0, -90.0, 135.0, -170.0, 180.0])
def test_mask_frame_matches_keypoint_frame_when_points_coincide(heading: float) -> None:
    points = _fish(heading)
    mask = _mask_frame(points)
    keypoint = compute_keypoint_body_frame(points, keypoint_indices=INDICES)
    assert mask.valid.all() and keypoint.valid.all()
    assert abs(float(wrap_delta_degrees(float(mask.heading_deg[0]) - float(keypoint.heading_deg[0])))) < 1e-6
    np.testing.assert_array_equal(mask.forward_axis_xy, keypoint.forward_axis_xy)
    np.testing.assert_array_equal(mask.left_axis_xy, keypoint.left_axis_xy)
    np.testing.assert_array_equal(mask.origin_xy, keypoint.origin_xy)


def test_angle_convention_is_atan2_of_negated_y_on_image_coordinates() -> None:
    """Heading 0 = image right, +90 = image up (smaller y); left axis of a fish facing right is image up."""
    right = _mask_frame(_fish(0.0))
    up = _mask_frame(_fish(90.0))
    assert right.heading_deg[0] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(right.forward_axis_xy[0], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(right.left_axis_xy[0], [0.0, -1.0], atol=1e-6)
    assert up.heading_deg[0] == pytest.approx(90.0, abs=1e-5)
    np.testing.assert_allclose(up.forward_axis_xy[0], [0.0, -1.0], atol=1e-6)

    sb, left_eye, right_eye = (170.0, 200.0), (200.0, 192.0), (200.0, 208.0)
    forward = np.subtract(np.mean([left_eye, right_eye], axis=0), sb)
    expected = np.degrees(np.arctan2(-forward[1], forward[0]))
    frame = compute_mask_centroid_body_frame(
        np.array([sb]), np.array([left_eye]), np.array([right_eye])
    )
    assert frame.heading_deg[0] == pytest.approx(expected, abs=1e-6)


def test_left_axis_points_toward_the_labeled_left_eye_under_both_frames() -> None:
    rng = np.random.default_rng(3)
    headings = rng.uniform(-180, 180, 200)
    points = np.concatenate([_fish(h) for h in headings])
    swapped = points[:, [0, 2, 1]]
    for pts in (points, swapped):
        mask = _mask_frame(pts)
        keypoint = compute_keypoint_body_frame(pts, keypoint_indices=INDICES)
        lateral = pts[:, 1] - pts[:, 2]
        assert (np.einsum("ij,ij->i", mask.left_axis_xy, lateral) > 0).all()
        np.testing.assert_array_equal(mask.left_axis_xy, keypoint.left_axis_xy)


def test_left_right_sign_agrees_with_keypoint_frame_when_headings_agree_within_90_degrees() -> None:
    rng = np.random.default_rng(4)
    headings = rng.uniform(-180, 180, 500)
    mask_points = np.concatenate([_fish(h) for h in headings])
    keypoint_points = mask_points + rng.normal(0.0, 3.0, mask_points.shape)
    mask = _mask_frame(mask_points)
    keypoint = compute_keypoint_body_frame(keypoint_points, keypoint_indices=INDICES)
    both = mask.valid & keypoint.valid
    close = both & (np.abs(wrap_delta_degrees(mask.heading_deg - keypoint.heading_deg)) < 90.0)
    assert close.sum() > 400
    dots = np.einsum("ij,ij->i", mask.left_axis_xy[close], keypoint.left_axis_xy[close])
    assert (dots > 0).all()


def test_headings_across_the_plus_minus_180_seam_differ_by_the_wrapped_amount() -> None:
    mask = _mask_frame(_fish(179.5))
    keypoint = compute_keypoint_body_frame(_fish(-179.5), keypoint_indices=INDICES)
    raw = float(mask.heading_deg[0] - keypoint.heading_deg[0])
    wrapped = float(wrap_delta_degrees(raw))
    assert abs(raw) == pytest.approx(359.0, abs=1e-3)
    assert wrapped == pytest.approx(-1.0, abs=1e-3)


def test_seam_rows_keep_left_axis_sign_and_select_the_mask_frame() -> None:
    mask_points = np.concatenate([_fish(179.5), _fish(-179.5)])
    keypoint_points = np.concatenate([_fish(-179.5), _fish(179.5)])
    merged, source = compute_mask_with_keypoint_fallback_body_frame(
        keypoint_points, mask_points, keypoint_indices=INDICES
    )
    assert source.tolist() == [HEADING_SOURCE_MASK, HEADING_SOURCE_MASK]
    keypoint = compute_keypoint_body_frame(keypoint_points, keypoint_indices=INDICES)
    assert (np.einsum("ij,ij->i", merged.left_axis_xy, keypoint.left_axis_xy) > 0).all()
    assert np.abs(wrap_delta_degrees(merged.heading_deg - keypoint.heading_deg)).max() == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        (0, NAN, "missing_source_anchor"),
        (1, NAN, "missing_source_anchor"),
        (2, np.inf, "missing_source_anchor"),
    ],
)
def test_missing_or_non_finite_centroid_is_invalid(column: int, value: float, reason: str) -> None:
    points = _fish(30.0)
    points[0, column, 0] = value
    frame = _mask_frame(points)
    assert not frame.valid[0]
    assert np.isnan(frame.heading_deg[0]) and np.isnan(frame.forward_axis_xy[0]).all()
    assert _reasons(frame) == [reason]


def test_centroids_closer_than_the_minimum_distance_are_invalid() -> None:
    near_forward = _fish(30.0, body_px=0.5)
    near_eyes = _fish(30.0, eye_half_px=0.25)
    ok = _fish(30.0, body_px=1.5, eye_half_px=1.0)
    assert not _mask_frame(near_forward).valid[0]
    assert _reasons(_mask_frame(near_forward)) == ["degenerate_forward_axis"]
    assert not _mask_frame(near_eyes).valid[0]
    assert _reasons(_mask_frame(near_eyes)) == ["left_right_unresolved"]
    assert _mask_frame(ok).valid[0]
    assert _mask_frame(near_forward, min_distance_px=0.4).valid[0]
    assert not _mask_frame(ok, min_distance_px=2.0).valid[0]


def test_detection_failure_makes_the_mask_row_invalid() -> None:
    frame = _mask_frame(_fish(0.0), detection_success=np.array([False]))
    assert not frame.valid[0]
    assert _reasons(frame) == ["detection_failure"]


def test_mask_frame_rejects_mismatched_shapes_and_negative_distance() -> None:
    with pytest.raises(ValueError, match="share the shape"):
        compute_mask_centroid_body_frame(np.zeros((2, 2)), np.zeros((3, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="min_distance_px"):
        _mask_frame(_fish(0.0), min_distance_px=-1.0)


def test_selection_codes_per_row() -> None:
    mask_points = np.concatenate([_fish(0.0), _fish(0.0), _fish(0.0), _fish(0.0)])
    mask_points[1, 0] = NAN
    mask_points[2, 1] = NAN
    keypoint_points = np.concatenate([_fish(20.0), _fish(20.0), _fish(20.0), _fish(20.0)])
    keypoint_points[2, 2] = NAN
    keypoint_points[3, 0] = NAN
    merged, source = compute_mask_with_keypoint_fallback_body_frame(
        keypoint_points, mask_points, keypoint_indices=INDICES
    )
    assert source.dtype == np.int8
    assert source.tolist() == [HEADING_SOURCE_MASK, HEADING_SOURCE_KEYPOINT_FALLBACK, HEADING_SOURCE_NONE, HEADING_SOURCE_MASK]
    assert merged.valid.tolist() == [True, True, False, True]
    np.testing.assert_allclose(merged.heading_deg[[0, 3]], 0.0, atol=1e-5)
    assert merged.heading_deg[1] == pytest.approx(20.0, abs=1e-4)
    assert np.isnan(merged.heading_deg[2]) and np.isnan(merged.left_axis_xy[2]).all()
    assert _reasons(merged)[2] == "missing_source_anchor"
    assert _reasons(merged)[:2] == ["ok", "ok"]


def test_fields_are_never_mixed_within_a_row() -> None:
    mask_points = np.concatenate([_fish(0.0), _fish(0.0)])
    mask_points[1, 0] = NAN
    keypoint_points = np.concatenate([_fish(40.0), _fish(40.0)])
    mask = _mask_frame(mask_points)
    keypoint = compute_keypoint_body_frame(keypoint_points, keypoint_indices=INDICES)
    merged, _ = select_body_frame(mask, keypoint)
    for name in ("origin_xy", "forward_axis_xy", "left_axis_xy", "heading_deg"):
        np.testing.assert_array_equal(getattr(merged, name)[0], getattr(mask, name)[0])
        np.testing.assert_array_equal(getattr(merged, name)[1], getattr(keypoint, name)[1])


def test_selection_pads_reason_bytes_to_the_wider_width() -> None:
    mask = _mask_frame(_fish(0.0))
    keypoint = compute_keypoint_body_frame(_fish(0.0), keypoint_indices=INDICES)
    wide = BodyFrameResult(
        **{**keypoint.__dict__, "failure_reason_bytes": np.pad(keypoint.failure_reason_bytes, ((0, 0), (0, 40)))}
    )
    merged, _ = select_body_frame(mask, wide)
    assert merged.failure_reason_bytes.shape[1] == wide.failure_reason_bytes.shape[1]
    merged_narrow_first, _ = select_body_frame(wide, mask)
    assert merged_narrow_first.failure_reason_bytes.shape[1] == wide.failure_reason_bytes.shape[1]


def test_selection_raises_on_different_row_counts() -> None:
    one = _mask_frame(_fish(0.0))
    two = _mask_frame(np.concatenate([_fish(0.0), _fish(0.0)]))
    with pytest.raises(ValueError, match="row counts differ"):
        select_body_frame(one, two)


def test_missing_keypoint_index_raises() -> None:
    with pytest.raises(ValueError, match="Missing required body-frame keypoint index"):
        compute_mask_with_keypoint_fallback_body_frame(
            _fish(0.0), _fish(0.0), keypoint_indices={"swim_bladder": 0, "eye_left": 1}
        )


def test_mask_heading_is_steadier_than_keypoint_heading_on_a_still_fish() -> None:
    rng = np.random.default_rng(5)
    rows = 20000
    truth = np.tile(_fish(25.0), (rows, 1, 1))
    mask_points = truth + rng.normal(0.0, 0.1, truth.shape)
    keypoint_points = truth + rng.normal(0.0, 0.8, truth.shape)
    merged, source = compute_mask_with_keypoint_fallback_body_frame(
        keypoint_points, mask_points, keypoint_indices=INDICES
    )
    keypoint = compute_keypoint_body_frame(keypoint_points, keypoint_indices=INDICES)
    assert (source == HEADING_SOURCE_MASK).all()
    p99_mask = np.percentile(np.abs(wrap_delta_degrees(np.diff(merged.heading_deg))), 99)
    p99_keypoint = np.percentile(np.abs(wrap_delta_degrees(np.diff(keypoint.heading_deg))), 99)
    assert p99_mask < 0.25 * p99_keypoint


def test_distance_equal_to_the_minimum_is_invalid_and_just_above_is_valid() -> None:
    # Bladder (0,0), eyes (3,+-3.5): forward length is exactly 3.0 and the eye-pair length is 7.0.
    forward_exact = np.array([[[0.0, 0.0], [3.0, 3.5], [3.0, -3.5]]])
    assert not _mask_frame(forward_exact, min_distance_px=3.0).valid[0]
    assert _reasons(_mask_frame(forward_exact, min_distance_px=3.0)) == ["degenerate_forward_axis"]
    assert _mask_frame(forward_exact, min_distance_px=2.999).valid[0]
    # Bladder (-2,0), eyes (3,+-1.5): forward length 5.0, eye-pair length exactly 3.0.
    lateral_exact = np.array([[[-2.0, 0.0], [3.0, 1.5], [3.0, -1.5]]])
    assert not _mask_frame(lateral_exact, min_distance_px=3.0).valid[0]
    assert _reasons(_mask_frame(lateral_exact, min_distance_px=3.0)) == ["left_right_unresolved"]
    assert _mask_frame(lateral_exact, min_distance_px=2.999).valid[0]


def test_zero_dot_product_between_left_candidate_and_eye_pair_keeps_the_candidate() -> None:
    """Eyes on the forward axis: the eye-pair vector is perpendicular to the left candidate (0, -1)."""
    collinear = np.array([[[0.0, 0.0], [30.0, 0.0], [20.0, 0.0]]])
    frame = _mask_frame(collinear)
    assert frame.valid[0]
    np.testing.assert_array_equal(frame.forward_axis_xy[0], [1.0, 0.0])
    np.testing.assert_array_equal(frame.left_axis_xy[0], [0.0, -1.0])


def test_detection_failure_removes_the_mask_frame_and_selection_falls_back() -> None:
    points = np.concatenate([_fish(0.0), _fish(0.0)])
    _, source = compute_mask_with_keypoint_fallback_body_frame(
        points, points, keypoint_indices=INDICES, detection_success=np.array([True, False])
    )
    assert source.tolist() == [HEADING_SOURCE_MASK, HEADING_SOURCE_NONE]


def test_source_change_steps_the_selected_heading_by_the_offset() -> None:
    mask_points = np.concatenate([_fish(0.0)] * 4)
    keypoint_points = mask_points.copy()
    keypoint_points[:, 0, 1] += 2.0
    mask_points[2:, 0] = NAN
    merged, source = compute_mask_with_keypoint_fallback_body_frame(
        keypoint_points, mask_points, keypoint_indices=INDICES
    )
    mask_only = _mask_frame(np.concatenate([_fish(0.0)] * 4))
    keypoint_only = compute_keypoint_body_frame(keypoint_points, keypoint_indices=INDICES)
    offset = float(wrap_delta_degrees(mask_only.heading_deg[0] - keypoint_only.heading_deg[0]))
    assert abs(offset) > 3.0
    assert source.tolist() == [HEADING_SOURCE_MASK] * 2 + [HEADING_SOURCE_KEYPOINT_FALLBACK] * 2
    steps = wrap_delta_degrees(np.diff(merged.heading_deg))
    assert steps[0] == pytest.approx(0.0, abs=1e-5)
    assert steps[2] == pytest.approx(0.0, abs=1e-5)
    assert steps[1] == pytest.approx(-offset, abs=1e-4)
