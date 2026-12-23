"""Eye sides from two eye instance masks (subject_eye_instances_mask_heading_assignment_v2)."""

from __future__ import annotations

import numpy as np
import pytest

from fisheye.refinement import subject_eye_assignment as sea
from fisheye.shared.heading_convention import left_axis

SIZE = 96


def _disk(center_xy, radius: float = 3.0, size: int = SIZE) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    return ((xs - center_xy[0]) ** 2 + (ys - center_xy[1]) ** 2 <= radius**2).astype(np.uint8)


def _fish(theta_deg: float, *, mirror: bool = False):
    """A synthetic fish facing ``theta`` (image coords, y down).

    Returns (left_eye_mask, right_eye_mask, bladder_mask, body_mask) where the
    left/right names are the anatomical truth under ``left_axis``.
    """

    theta = np.radians(theta_deg)
    forward = np.array([np.cos(theta), np.sin(theta)])
    lx, ly = left_axis(forward[0], forward[1])
    left = np.array([float(lx), float(ly)])
    centre = np.array([SIZE / 2.0, SIZE / 2.0])
    # Reference to eye-midpoint distance / eye separation is 26/14 (bladder) and
    # 24/14 (body), inside v2's heading_min_separation_ratio of 1.4, as measured
    # on reviewed fish (>= 1.75 with a bladder).
    bladder = centre - 14.0 * forward
    midpoint = centre + 12.0 * forward
    eye_l = midpoint + 7.0 * left
    eye_r = midpoint - 7.0 * left
    body_centre = centre - 12.0 * forward
    masks = [_disk(eye_l), _disk(eye_r), _disk(bladder, 4.0), _disk(body_centre, 18.0)]
    if mirror:
        masks = [mask[:, ::-1].copy() for mask in masks]
    return tuple(masks)


@pytest.mark.parametrize("theta", list(range(0, 360, 30)) + [7, 93, 181, 271])
@pytest.mark.parametrize("swap_order", [False, True])
def test_left_eye_is_on_left_axis_of_bladder_heading_for_every_rotation(theta, swap_order):
    eye_l, eye_r, bladder, body = _fish(theta)
    eyes = [eye_r, eye_l] if swap_order else [eye_l, eye_r]
    result = sea.assign_eye_instances_by_mask_heading(
        eyes, swim_bladder_mask=bladder, body_mask=body
    )
    assert result.assigned and result.reason is None
    assert result.reference == sea.EYE_INSTANCE_REFERENCE_SWIM_BLADDER
    assert result.body_fallback_used is False
    assert result.source_channels == ("eye", "swim_bladder")
    assert np.array_equal(eyes[result.left_index], eye_l)
    assert np.array_equal(eyes[result.right_index], eye_r)


@pytest.mark.parametrize("theta", range(0, 360, 45))
def test_a_mirrored_image_swaps_the_anatomical_sides(theta):
    eye_l, eye_r, bladder, body = _fish(theta)
    m_eye_l, m_eye_r, m_bladder, m_body = _fish(theta, mirror=True)
    result = sea.assign_eye_instances_by_mask_heading(
        [m_eye_l, m_eye_r], swim_bladder_mask=m_bladder, body_mask=m_body
    )
    # The eye that was anatomical left is on the right in the mirror image.
    assert result.assigned
    assert result.left_index == 1 and result.right_index == 0


def test_the_rule_agrees_with_the_cross_product_sign_in_image_coordinates():
    # Fish heading +x (image right), y down: left_axis is (0, -1), i.e. up.
    eye_up = _disk((60, 40))
    eye_down = _disk((60, 56))
    bladder = _disk((30, 48), 4)
    result = sea.assign_eye_instances_by_mask_heading(
        [eye_down, eye_up], swim_bladder_mask=bladder
    )
    assert result.left_index == 1  # the upper eye
    heading = np.array([60.0, 48.0]) - np.array([30.0, 48.0])
    offset = np.array([60.0, 40.0]) - np.array([60.0, 48.0])
    assert heading[0] * offset[1] - heading[1] * offset[0] < 0


@pytest.mark.parametrize("theta", [0, 120, 250])
def test_body_centroid_is_the_reference_when_the_bladder_is_absent_or_empty(theta):
    eye_l, eye_r, _bladder, body = _fish(theta)
    for bladder in (None, np.zeros_like(body)):
        result = sea.assign_eye_instances_by_mask_heading(
            [eye_r, eye_l], swim_bladder_mask=bladder, body_mask=body
        )
        assert result.assigned
        assert result.reference == sea.EYE_INSTANCE_REFERENCE_SUBJECT_BODY
        assert result.body_fallback_used is True
        assert result.source_channels == ("eye", "subject_body")
        assert result.left_index == 1


@pytest.mark.parametrize(
    "count, reason",
    [(0, "no_detection"), (1, "one_eye_only"), (3, "too_many_detections")],
)
def test_a_wrong_eye_count_is_refused_with_its_reason(count, reason):
    eye_l, eye_r, bladder, body = _fish(30)
    eyes = [eye_l, eye_r, _disk((10, 10))][:count]
    result = sea.assign_eye_instances_by_mask_heading(
        eyes, swim_bladder_mask=bladder, body_mask=body
    )
    assert not result.assigned
    assert result.reason == reason
    assert result.left_index is None and result.right_index is None


def test_coincident_eyes_are_refused():
    _eye_l, eye_r, bladder, body = _fish(0)
    result = sea.assign_eye_instances_by_mask_heading(
        [eye_r, eye_r.copy()], swim_bladder_mask=bladder, body_mask=body
    )
    assert result.reason == sea.EYE_INSTANCE_REASON_COINCIDENT


def test_heading_is_undefined_without_a_reference_or_when_it_sits_at_the_eye_midpoint():
    eye_a = _disk((40, 48))
    eye_b = _disk((56, 48))
    assert (
        sea.assign_eye_instances_by_mask_heading([eye_a, eye_b]).reason
        == sea.EYE_INSTANCE_REASON_HEADING_UNDEFINED
    )
    assert (
        sea.assign_eye_instances_by_mask_heading(
            [eye_a, eye_b], swim_bladder_mask=np.zeros_like(eye_a), body_mask=np.zeros_like(eye_a)
        ).reason
        == sea.EYE_INSTANCE_REASON_HEADING_UNDEFINED
    )
    centred = sea.assign_eye_instances_by_mask_heading(
        [eye_a, eye_b], swim_bladder_mask=_disk((48, 48), 2)
    )
    assert centred.reason == sea.EYE_INSTANCE_REASON_HEADING_UNDEFINED
    assert centred.reference == sea.EYE_INSTANCE_REFERENCE_SWIM_BLADDER


def test_eyes_lying_on_the_heading_line_have_no_side():
    # Bladder, then one eye straight behind the other, all on y = 48.
    result = sea.assign_eye_instances_by_mask_heading(
        [_disk((50, 48)), _disk((70, 48))], swim_bladder_mask=_disk((20, 48), 4)
    )
    assert result.reason == sea.EYE_INSTANCE_REASON_ON_HEADING_AXIS


def test_keypoints_are_compared_and_never_override():
    eye_l, eye_r, bladder, body = _fish(0)
    # left_axis((1,0)) = (0,-1): anatomical left eye is at smaller y.
    left_xy = np.argwhere(eye_l).mean(axis=0)[::-1]
    right_xy = np.argwhere(eye_r).mean(axis=0)[::-1]
    agree = sea.assign_eye_instances_by_mask_heading(
        [eye_r, eye_l], swim_bladder_mask=bladder,
        eye_left_keypoint=left_xy, eye_right_keypoint=right_xy,
    )
    assert agree.keypoint_check == sea.KEYPOINT_CHECK_AGREE and agree.left_index == 1
    disagree = sea.assign_eye_instances_by_mask_heading(
        [eye_r, eye_l], swim_bladder_mask=bladder,
        eye_left_keypoint=right_xy, eye_right_keypoint=left_xy,
    )
    assert disagree.keypoint_check == sea.KEYPOINT_CHECK_DISAGREE
    assert disagree.left_index == 1  # unchanged by the keypoints
    missing = sea.assign_eye_instances_by_mask_heading(
        [eye_r, eye_l], swim_bladder_mask=bladder,
        eye_left_keypoint=[np.nan, np.nan], eye_right_keypoint=right_xy,
    )
    assert missing.keypoint_check == sea.KEYPOINT_CHECK_NOT_AVAILABLE
    same = sea.assign_eye_instances_by_mask_heading(
        [eye_r, eye_l], swim_bladder_mask=bladder,
        eye_left_keypoint=left_xy, eye_right_keypoint=left_xy,
    )
    assert same.keypoint_check == sea.KEYPOINT_CHECK_UNDEFINED
    none = sea.assign_eye_instances_by_mask_heading([eye_r, eye_l], swim_bladder_mask=bladder)
    assert none.keypoint_check == sea.KEYPOINT_CHECK_NOT_REQUESTED
    refused = sea.assign_eye_instances_by_mask_heading(
        [eye_r], swim_bladder_mask=bladder,
        eye_left_keypoint=left_xy, eye_right_keypoint=right_xy,
    )
    assert refused.keypoint_check == sea.KEYPOINT_CHECK_NOT_APPLICABLE


def test_empty_or_misshapen_masks_are_a_caller_error():
    eye_l, eye_r, bladder, _body = _fish(0)
    with pytest.raises(ValueError, match="non-empty"):
        sea.assign_eye_instances_by_mask_heading([eye_l, np.zeros_like(eye_r)])
    with pytest.raises(ValueError, match="shape"):
        sea.assign_eye_instances_by_mask_heading(
            [eye_l, eye_r], swim_bladder_mask=bladder[:10]
        )


def test_parameters_name_the_method_and_do_not_touch_the_keypoint_method():
    params = sea.eye_instance_assignment_parameters()
    assert params["assignment_method"] == "subject_eye_instances_mask_heading_assignment_v2"
    assert params["heading_reference_order"] == [
        "swim_bladder_mask_centroid", "subject_body_mask_centroid",
    ]
    assert sea.EYES_UNION_ASSIGNMENT_METHOD == "subject_eyes_union_keypoint_assignment_v1"
    with pytest.raises(ValueError):
        sea.eye_assignment_method_parameters(sea.EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD)


# --- v2: refusals for ambiguous geometry (review finding M4) -------------------------


def _rect(x0, y0, x1, y1):
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask


@pytest.mark.parametrize(
    ("eyes", "bladder_xy", "reason"),
    [
        # two detections of one eye
        ([_disk((60, 40)), _disk((61, 41))], (30, 48), sea.EYE_INSTANCE_REASON_OVERLAP),
        # one eye and one mask over both eyes
        ([_disk((60, 40)), _disk((60, 48), 12.0)], (30, 48), sea.EYE_INSTANCE_REASON_OVERLAP),
        # two eyes nearly along the heading
        ([_disk((60, 46)), _disk((72, 50))], (20, 48), sea.EYE_INSTANCE_REASON_NOT_ACROSS_HEADING),
        # the bladder centroid about 1 px ahead of the eye midpoint (v1 swapped the sides)
        ([_disk((60, 40)), _disk((60, 56))], (61, 48), sea.EYE_INSTANCE_REASON_HEADING_TOO_SHORT),
    ],
)
def test_the_reviewers_ambiguous_cases_are_refused_with_their_reason(eyes, bladder_xy, reason):
    result = sea.assign_eye_instances_by_mask_heading(eyes, swim_bladder_mask=_disk(bladder_xy, 4.0))
    assert not result.assigned
    assert result.reason == reason
    assert result.left_index is None and result.right_index is None
    assert result.reference == sea.EYE_INSTANCE_REFERENCE_SWIM_BLADDER


def test_the_v1_rule_would_have_assigned_the_ambiguous_cases():
    """With the three limits switched off the rule assigns, as v1 did."""

    off = dict(eyes_overlap_max_iou=1.0, heading_min_separation_ratio=0.0, eye_axis_max_deviation_deg=90.0,
               heading_min_body_lead=float("-inf"))
    result = sea.assign_eye_instances_by_mask_heading(
        [_disk((60, 40)), _disk((60, 56))], swim_bladder_mask=_disk((61, 48), 4.0), **off)
    assert result.assigned


def test_each_limit_is_a_named_parameter_with_the_measured_default():
    params = sea.eye_instance_assignment_parameters()
    assert (params["eyes_overlap_max_iou"], params["heading_min_separation_ratio"],
            params["eye_axis_max_deviation_deg"]) == (0.05, 1.4, 20.0)
    eyes = [_disk((60, 46)), _disk((72, 50))]
    bladder = _disk((20, 48), 4.0)
    assert not sea.assign_eye_instances_by_mask_heading(eyes, swim_bladder_mask=bladder).assigned
    assert sea.assign_eye_instances_by_mask_heading(
        eyes, swim_bladder_mask=bladder, eye_axis_max_deviation_deg=80.0).assigned
    from fisheye.segmentation.promptable_mask_prompt_recipes import prompt_recipe

    assert prompt_recipe("sam3_text_prompts_v1").eye_rule_limits() == {
        "eyes_overlap_max_iou": 0.05, "heading_min_separation_ratio": 1.4, "eye_axis_max_deviation_deg": 20.0,
        "heading_min_body_lead": 0.3}
    assert params["heading_min_body_lead"] == 0.3


# --- a false bladder ahead of the eyes (review finding N3) --------------------------

# Fish heading +x: body centroid at x=50 behind the eyes at x=60; the upper eye
# (y=40) is the anatomical left. A false "bladder" 1.5 eye separations AHEAD of
# the eyes, inside the body, points the heading tailward.
_EYES = [_disk((60, 40)), _disk((60, 56))]
_BODY = _disk((50, 48), 40.0)
_FALSE_BLADDER = _disk((84, 48), 3.0)


def test_a_false_bladder_ahead_of_the_eyes_is_refused_instead_of_swapping():
    assert _FALSE_BLADDER[_BODY.astype(bool)].any() and not (_FALSE_BLADDER & ~_BODY).any()
    result = sea.assign_eye_instances_by_mask_heading(_EYES, swim_bladder_mask=_FALSE_BLADDER, body_mask=_BODY)
    assert not result.assigned
    assert result.reason == sea.EYE_INSTANCE_REASON_NOT_AWAY_FROM_BODY


def test_with_the_body_lead_limit_off_the_false_bladder_swaps_the_sides():
    result = sea.assign_eye_instances_by_mask_heading(
        _EYES, swim_bladder_mask=_FALSE_BLADDER, body_mask=_BODY, heading_min_body_lead=float("-inf"))
    assert result.assigned and result.left_index == 1  # the lower eye: wrong side


def test_a_real_bladder_behind_the_eyes_still_assigns_and_without_a_body_the_lead_is_not_applied():
    real = _disk((30, 48), 4.0)
    result = sea.assign_eye_instances_by_mask_heading(_EYES, swim_bladder_mask=real, body_mask=_BODY)
    assert result.assigned and result.left_index == 0
    unchecked = sea.assign_eye_instances_by_mask_heading(_EYES, swim_bladder_mask=_FALSE_BLADDER)
    assert unchecked.assigned  # no body mask given: the lead rule does not apply
