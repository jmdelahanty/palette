"""Preservation tests for the keypoint-distance eye assignment and tests for the
component-based assignment method (``subject_eyes_union_component_assignment_v1``).
"""

from __future__ import annotations

import numpy as np
import pytest

from fisheye.refinement.subject_eye_assignment import (
    DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO,
    EYES_UNION_ASSIGNMENT_METHOD,
    EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
    MIDLINE_AXIS_EYE_KEYPOINT_PAIR,
    MIDLINE_AXIS_KEYPOINT_HEADING,
    MIDLINE_AXIS_SWIM_BLADDER_MASK,
    SPLIT_MODE_BODY_MIDLINE,
    SPLIT_MODE_EYE_COMPONENTS,
    assign_eyes_union_components_to_lr,
    assign_eyes_union_to_lr,
    eye_assignment_method_parameters,
)
from tests.unit.fisheye import eye_assignment_synthetic_fixtures as fx
from tests.unit.fisheye import numeric_golden


# ---------------------------------------------------------------------------
# (a) Preservation of the existing keypoint-distance method.
#
# Digests were captured from ``assign_eyes_union_to_lr`` at origin/main
# 16ff4433e before the component-based method was added.  They cover masks,
# reason labels, statuses, the summary, and every eye-geometry output
# (ellipses, centroids, contours) for the cases below.
# ---------------------------------------------------------------------------

PRESERVATION_DIGESTS = {
    "default": "b5a6e6e660b36a0db6ccc80c5d2d5959e66eafafa32ca95084d57bcfc600dc6f",
    "fast_path": "fa7aa0bbe77bb5ff622a35d500c63a50c4f9349d1aca808d2a671ce1ced28bc8",
    "support_minima": "a587dea254eabb00e94ba4d000082ae02de33f85293fa8751c364b8b101433c3",
    "no_ellipse": "457d57f7e0db36ba03c1f41c541acfffff21fca394d01269276a7fbd4cfba7c4",
}


def _preservation_cases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    two = fx.two_eye_union()
    merged = fx.merged_eye_union()
    debris = merged.copy()
    debris[10:12, 90:93] = True
    empty = np.zeros_like(two)
    nan_kp = fx.KEYPOINTS_NEAR.copy()
    nan_kp[fx.KP_EYE_RIGHT] = np.nan
    coincident = fx.KEYPOINTS_NEAR.copy()
    coincident[fx.KP_EYE_RIGHT] = coincident[fx.KP_EYE_LEFT]
    union = fx.stack(two, two, two, merged, debris, empty, two, two, two)
    keypoints = np.stack(
        [
            fx.KEYPOINTS_NEAR,
            fx.KEYPOINTS_JUMPED,
            fx.KEYPOINTS_SWAPPED,
            fx.KEYPOINTS_NEAR,
            fx.KEYPOINTS_NEAR,
            fx.KEYPOINTS_NEAR,
            nan_kp,
            coincident,
            fx.KEYPOINTS_NEAR,
        ]
    )
    success = np.asarray([1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
    return union, keypoints, success


@pytest.mark.parametrize(
    ("case", "kwargs"),
    [
        ("default", {}),
        ("fast_path", {"use_component_fast_path": True, "split_batch_size": 2}),
        (
            "support_minima",
            {"minimum_component_area_px_by_name": {"eye_left": 60, "eye_right": 60}},
        ),
        ("no_ellipse", {"measure_ellipses": False}),
    ],
)
def test_keypoint_distance_assignment_outputs_are_preserved(
    case: str, kwargs: dict
) -> None:
    union, keypoints, success = _preservation_cases()
    result = assign_eyes_union_to_lr(
        union,
        keypoints_roi=keypoints,
        keypoint_success=success,
        eye_keypoint_indices=fx.EYE_KEYPOINT_INDICES,
        **kwargs,
    )
    entries = fx.assignment_result_entries(result)
    arrays = numeric_golden.numeric_entries(entries)
    golden = numeric_golden.load_or_write(f"keypoint_assignment_{case}_16ff4433e", arrays)
    # Provenance (exact): stored arrays + live labels/statuses/summary reproduce main.
    assert (
        fx.entries_digest(numeric_golden.with_numeric(entries, numeric_golden.substitute(arrays, golden)))
        == PRESERVATION_DIGESTS[case]
    )
    # Preservation: masks, contours, flags exact; ellipse/centroid floats within tolerance.
    numeric_golden.assert_matches(arrays, golden)
    assert result.summary["assignment_method"] == EYES_UNION_ASSIGNMENT_METHOD


def test_keypoint_distance_assignment_cuts_still_masks_when_keypoints_jump() -> None:
    """Documents the bug: same masks, two keypoint placements, different eyes."""

    union = fx.stack(fx.two_eye_union(), fx.two_eye_union())
    keypoints = np.stack([fx.KEYPOINTS_NEAR, fx.KEYPOINTS_JUMPED])
    result = assign_eyes_union_to_lr(
        union,
        keypoints_roi=keypoints,
        keypoint_success=np.ones(2, dtype=bool),
        eye_keypoint_indices=fx.EYE_KEYPOINT_INDICES,
    )
    left = result.masks["eye_left"]
    right = result.masks["eye_right"]
    true_left = fx.ellipse_mask(fx.EYE_LEFT_CENTER, fx.EYE_SEMI_AXES_XY)
    true_right = fx.ellipse_mask(fx.EYE_RIGHT_CENTER, fx.EYE_SEMI_AXES_XY)
    np.testing.assert_array_equal(left[0].astype(bool), true_left)
    np.testing.assert_array_equal(right[0].astype(bool), true_right)
    assert not np.array_equal(left[0], left[1])
    assert not np.array_equal(right[0], right[1])
    # The "left eye" of the jumped row is a slice of the right eye.
    assert not np.any(left[1].astype(bool) & true_left)
    assert np.all(left[1].astype(bool) <= true_right)
    assert int(right[1].sum()) < int(true_right.sum())


# ---------------------------------------------------------------------------
# (b) Component-based assignment.
# ---------------------------------------------------------------------------

_TRUE_LEFT = fx.ellipse_mask(fx.EYE_LEFT_CENTER, fx.EYE_SEMI_AXES_XY)
_TRUE_RIGHT = fx.ellipse_mask(fx.EYE_RIGHT_CENTER, fx.EYE_SEMI_AXES_XY)


def _assign(union, keypoints, *, bladder=True, success=None, **kwargs):
    union = np.asarray(union, dtype=np.uint8)
    rows = int(union.shape[0])
    if bladder is True:
        bladder = fx.stack(*([fx.swim_bladder_mask()] * rows))
    return assign_eyes_union_components_to_lr(
        union,
        keypoints_roi=np.asarray(keypoints, dtype=np.float32),
        keypoint_success=(
            np.ones(rows, dtype=bool) if success is None else np.asarray(success)
        ),
        eye_keypoint_indices=fx.EYE_KEYPOINT_INDICES,
        swim_bladder_masks=bladder if bladder is not False else None,
        **kwargs,
    )


def _tags(result, row: int) -> list[str]:
    left = str(result.reason_labels["eye_left"][row])
    assert left == str(result.reason_labels["eye_right"][row])
    return left.split("|")


def test_component_assignment_is_invariant_to_keypoint_jump() -> None:
    union = fx.stack(fx.two_eye_union(), fx.two_eye_union())
    keypoints = np.stack([fx.KEYPOINTS_NEAR, fx.KEYPOINTS_JUMPED])
    result = _assign(union, keypoints, swim_bladder_keypoint_index=fx.KP_SWIM_BLADDER)

    for row in (0, 1):
        np.testing.assert_array_equal(result.masks["eye_left"][row].astype(bool), _TRUE_LEFT)
        np.testing.assert_array_equal(result.masks["eye_right"][row].astype(bool), _TRUE_RIGHT)
        assert result.assignment_status[row] == "assigned"
        tags = _tags(result, row)
        assert tags[:2] == ["assigned_from_eyes_union", "split_by_eye_components"]
        assert "split_by_keypoint" not in tags
        assert "eye_label_geometry_disagree" not in tags
    np.testing.assert_array_equal(
        result.eye_geometry["ellipse_params"][0], result.eye_geometry["ellipse_params"][1]
    )
    metrics = result.assignment_metrics
    assert metrics["split_mode"].tolist() == [SPLIT_MODE_EYE_COMPONENTS] * 2
    np.testing.assert_allclose(metrics["eye_pair_area_fraction_of_union"], [1.0, 1.0])
    # The jump is visible as a larger keypoint-to-component distance.
    near_left, jumped_left = metrics["eye_left_keypoint_to_component_centroid_px"]
    assert near_left < 1.0
    assert jumped_left == pytest.approx(np.hypot(7.0, 8.5), abs=0.1)
    assert result.summary["assignment_method"] == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    assert result.summary["split_mode_rows"] == {"eye_components": 2, "body_midline": 0}
    assert result.summary["assignment_parameters"] == eye_assignment_method_parameters(
        EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    )
    assert result.summary["assignment_parameters"]["minimum_pair_area_ratio"] == (
        DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO
    )


def test_component_assignment_splits_merged_blob_along_bladder_midline() -> None:
    merged = fx.merged_eye_union()
    union = fx.stack(merged, merged)
    keypoints = np.stack([fx.KEYPOINTS_NEAR, fx.KEYPOINTS_JUMPED])
    result = _assign(union, keypoints)

    for row in (0, 1):
        left = result.masks["eye_left"][row].astype(bool)
        right = result.masks["eye_right"][row].astype(bool)
        assert result.assignment_status[row] == "assigned"
        assert not np.any(left & right)
        np.testing.assert_array_equal(left | right, merged)
        # Bladder centroid (15, 48) -> blob centroid (60, 48): the midline is y = 48.
        ys_left = np.nonzero(left)[0]
        ys_right = np.nonzero(right)[0]
        assert ys_left.max() <= 48 and ys_right.min() >= 48
        assert "split_by_body_midline" in _tags(result, row)
        assert "midline_axis_swim_bladder_mask" in _tags(result, row)
    for component in ("eye_left", "eye_right"):
        np.testing.assert_array_equal(
            result.masks[component][0], result.masks[component][1]
        )
    metrics = result.assignment_metrics
    assert metrics["split_mode"].tolist() == [SPLIT_MODE_BODY_MIDLINE] * 2
    assert metrics["midline_axis_source"].tolist() == [MIDLINE_AXIS_SWIM_BLADDER_MASK] * 2
    assert result.summary["midline_axis_source_rows"]["midline_axis_swim_bladder_mask"] == 2


def test_component_assignment_keeps_small_second_component_whole() -> None:
    """Changed 2026-12-20 (#570 rule): a small second component is an eye.

    It used to be discarded as debris with the large blob split along the
    midline, which halves a real eye whenever the other eye is truly absent.
    Now both components stay whole, the row is tagged and counted, and the
    small eye is left to the minimum-supported-area rule.
    """

    merged = fx.merged_eye_union()
    fragment = np.zeros_like(merged)
    fragment[10:12, 90:93] = True  # 6 px: above the 4 px floor, under 30%.
    two_with_fragment = fx.two_eye_union() | fragment
    result = _assign(
        fx.stack(merged | fragment, two_with_fragment),
        np.stack([fx.KEYPOINTS_NEAR, fx.KEYPOINTS_NEAR]),
    )

    left = result.masks["eye_left"][0].astype(bool)
    right = result.masks["eye_right"][0].astype(bool)
    assert {int(left.sum()), int(right.sum())} == {int(merged.sum()), 6}
    np.testing.assert_array_equal(left | right, merged | fragment)
    tags = _tags(result, 0)
    assert "eye_pair_small_component_kept_whole" in tags
    assert "split_by_eye_components" in tags
    assert "split_by_body_midline" not in tags
    assert "eyes_union_debris_discarded" not in tags
    assert result.assignment_metrics["small_component_kept_whole"].tolist() == [True, False]
    assert result.summary["small_component_kept_whole_rows"] == 1
    # Three components: the two eyes stay whole, the third is ignored.
    np.testing.assert_array_equal(result.masks["eye_left"][1].astype(bool), _TRUE_LEFT)
    np.testing.assert_array_equal(result.masks["eye_right"][1].astype(bool), _TRUE_RIGHT)
    assert "eyes_union_extra_components_ignored" in _tags(result, 1)
    assert "split_by_eye_components" in _tags(result, 1)


def test_component_below_connectivity_floor_is_debris_and_blob_is_split() -> None:
    """A fragment under the finalizer's 4 px eyes_union floor never becomes an eye."""

    merged = fx.merged_eye_union()
    speck = np.zeros_like(merged)
    speck[10, 90:93] = True  # 3 px
    result = _assign(fx.stack(merged | speck), np.stack([fx.KEYPOINTS_NEAR]))
    left = result.masks["eye_left"][0].astype(bool)
    right = result.masks["eye_right"][0].astype(bool)
    np.testing.assert_array_equal(left | right, merged)
    tags = _tags(result, 0)
    assert "eyes_union_debris_discarded" in tags
    assert "split_by_body_midline" in tags
    fraction = result.assignment_metrics["eye_pair_area_fraction_of_union"][0]
    assert fraction == pytest.approx(merged.sum() / (merged | speck).sum())
    assert result.summary["assignment_parameters"]["minimum_component_area_px"] == 4


def test_pair_area_ratio_only_tags_the_small_pair() -> None:
    """Changed 2026-12-20: the ratio no longer selects the midline split."""

    small = fx.ellipse_mask((60.0, 38.0), (3.0, 4.0))  # about 37 px vs 155 px.
    union = small | _TRUE_RIGHT
    keypoints = np.stack([fx.KEYPOINTS_NEAR])
    default = _assign(fx.stack(union), keypoints)
    lenient = _assign(fx.stack(union), keypoints, minimum_pair_area_ratio=0.2)
    for result in (default, lenient):
        assert result.assignment_metrics["split_mode"].tolist() == [SPLIT_MODE_EYE_COMPONENTS]
        np.testing.assert_array_equal(result.masks["eye_left"][0].astype(bool), small)
        np.testing.assert_array_equal(result.masks["eye_right"][0].astype(bool), _TRUE_RIGHT)
    assert "eye_pair_small_component_kept_whole" in _tags(default, 0)
    assert "eye_pair_small_component_kept_whole" not in _tags(lenient, 0)
    assert lenient.summary["assignment_parameters"]["minimum_pair_area_ratio"] == 0.2
    with pytest.raises(ValueError, match="minimum_pair_area_ratio"):
        _assign(fx.stack(union), keypoints, minimum_pair_area_ratio=0.0)


def test_ambiguous_label_axis_fails_the_row_with_its_own_status() -> None:
    two = fx.two_eye_union()
    # Eye keypoints placed along the body axis, perpendicular to the eye pair.
    along = fx.KEYPOINTS_NEAR.copy()
    midpoint = 0.5 * (along[fx.KP_EYE_LEFT] + along[fx.KP_EYE_RIGHT])
    along[fx.KP_EYE_LEFT] = midpoint + np.asarray([5.0, 0.0], dtype=np.float32)
    along[fx.KP_EYE_RIGHT] = midpoint - np.asarray([5.0, 0.0], dtype=np.float32)
    result = _assign(fx.stack(two, two), np.stack([along, fx.KEYPOINTS_NEAR]))
    assert result.assignment_status.tolist() == [
        "failed_ambiguous_component_naming",
        "assigned",
    ]
    assert "ambiguous_component_naming" in _tags(result, 0)
    for component in ("eye_left", "eye_right"):
        assert int(result.masks[component][0].sum()) == 0
    assert not result.eye_geometry["ellipse_success"][0].any()
    assert result.assignment_metrics["label_ambiguous"].tolist() == [True, False]
    assert result.assignment_metrics["label_axis_abs_cosine"][0] < 0.2
    assert result.assignment_metrics["label_axis_abs_cosine"][1] > 0.9
    assert result.summary["ambiguous_component_naming_rows"] == 1
    assert result.summary["status_counts"]["failed_ambiguous_component_naming"] == 1
    assert result.summary["failed_rows"] == 1
    assert result.summary["assignment_parameters"][
        "left_right_label_minimum_abs_cosine"
    ] == 0.2
    # The threshold is a recorded parameter.
    permissive = _assign(
        fx.stack(two), np.stack([along]), label_minimum_abs_cosine=0.0
    )
    assert permissive.assignment_status.tolist() == ["assigned"]
    assert permissive.summary["assignment_parameters"][
        "left_right_label_minimum_abs_cosine"
    ] == 0.0


def test_component_assignment_keeps_keypoint_failure_statuses() -> None:
    two = fx.two_eye_union()
    nan_kp = fx.KEYPOINTS_NEAR.copy()
    nan_kp[fx.KP_EYE_LEFT] = np.nan
    coincident = fx.KEYPOINTS_NEAR.copy()
    coincident[fx.KP_EYE_RIGHT] = coincident[fx.KP_EYE_LEFT]
    union = fx.stack(two, two, two, np.zeros_like(two))
    keypoints = np.stack([nan_kp, coincident, fx.KEYPOINTS_NEAR, fx.KEYPOINTS_NEAR])
    success = np.asarray([True, True, False, True])
    component = _assign(union, keypoints, success=success)
    legacy = assign_eyes_union_to_lr(
        union,
        keypoints_roi=keypoints,
        keypoint_success=success,
        eye_keypoint_indices=fx.EYE_KEYPOINT_INDICES,
    )
    assert component.assignment_status.tolist() == legacy.assignment_status.tolist() == [
        "failed_missing_eye_keypoints",
        "failed_coincident_eye_keypoints",
        "failed_keypoint_status",
        "failed_empty_union",
    ]
    for component_name in ("eye_left", "eye_right"):
        assert component.reason_labels[component_name].tolist() == (
            legacy.reason_labels[component_name].tolist()
        )
        assert int(component.masks[component_name].sum()) == 0
    assert component.assignment_metrics["split_mode"].tolist() == [0, 0, 0, 0]
    assert np.isnan(
        component.assignment_metrics["eye_left_keypoint_to_component_centroid_px"]
    ).all()


def test_missing_swim_bladder_mask_falls_back_to_keypoint_axis_and_tags_row() -> None:
    merged = fx.merged_eye_union()
    union = fx.stack(merged, merged, merged)
    keypoints = np.stack([fx.KEYPOINTS_NEAR] * 3)
    bladder = fx.stack(fx.swim_bladder_mask(), np.zeros_like(merged), np.zeros_like(merged))
    with_heading = _assign(
        union, keypoints, bladder=bladder, swim_bladder_keypoint_index=fx.KP_SWIM_BLADDER
    )
    assert with_heading.assignment_metrics["midline_axis_source"].tolist() == [
        MIDLINE_AXIS_SWIM_BLADDER_MASK,
        MIDLINE_AXIS_KEYPOINT_HEADING,
        MIDLINE_AXIS_KEYPOINT_HEADING,
    ]
    assert "midline_axis_keypoint_heading" in _tags(with_heading, 1)
    assert with_heading.assignment_status.tolist() == ["assigned"] * 3

    no_masks = _assign(union, keypoints, bladder=False)
    assert no_masks.summary["swim_bladder_masks_supplied"] is False
    assert no_masks.assignment_metrics["midline_axis_source"].tolist() == [
        MIDLINE_AXIS_EYE_KEYPOINT_PAIR
    ] * 3
    assert "midline_axis_eye_keypoint_pair" in _tags(no_masks, 0)
    # Two separate eyes need no axis and no swim bladder.
    two = _assign(fx.stack(fx.two_eye_union()), keypoints[:1], bladder=False)
    np.testing.assert_array_equal(two.masks["eye_left"][0].astype(bool), _TRUE_LEFT)
    assert two.assignment_metrics["midline_axis_source"].tolist() == [0]


def test_swapped_keypoint_labels_follow_keypoints_and_flag_geometry() -> None:
    union = fx.stack(fx.two_eye_union())
    result = _assign(union, np.stack([fx.KEYPOINTS_SWAPPED]))
    # Decision: the keypoint labels choose left; the mask geometry only flags.
    np.testing.assert_array_equal(result.masks["eye_left"][0].astype(bool), _TRUE_RIGHT)
    np.testing.assert_array_equal(result.masks["eye_right"][0].astype(bool), _TRUE_LEFT)
    assert "eye_label_geometry_disagree" in _tags(result, 0)
    assert result.assignment_metrics["label_geometry_disagree"].tolist() == [True]
    assert result.summary["label_geometry_disagree_rows"] == 1
    # Without a swim-bladder mask there is no keypoint-free geometry to check.
    unchecked = _assign(union, np.stack([fx.KEYPOINTS_SWAPPED]), bladder=False)
    assert "eye_label_geometry_disagree" not in _tags(unchecked, 0)


def test_component_assignment_applies_model_supported_area_minimum() -> None:
    small = fx.ellipse_mask((60.0, 38.0), (4.0, 4.5))
    union = fx.stack(small | _TRUE_RIGHT)
    result = _assign(
        union,
        np.stack([fx.KEYPOINTS_NEAR]),
        minimum_component_area_px_by_name={"eye_left": 80, "eye_right": 80},
    )
    assert result.assignment_metrics["split_mode"].tolist() == [SPLIT_MODE_EYE_COMPONENTS]
    assert int(result.masks["eye_left"].sum()) == 0
    assert int(result.masks["eye_right"].sum()) == int(_TRUE_RIGHT.sum())
    assert result.assignment_status.tolist() == ["assigned_needs_review"]
    assert "needs_review_below_model_supported_area" in str(result.reason_labels["eye_left"][0])
    assert "needs_review_below_model_supported_area" not in str(
        result.reason_labels["eye_right"][0]
    )
    assert not bool(result.eye_geometry["ellipse_success"][0, 0])
    assert bool(result.eye_geometry["ellipse_success"][0, 1])


def test_component_assignment_rejects_mismatched_bladder_masks() -> None:
    with pytest.raises(ValueError, match="swim_bladder_masks must match"):
        _assign(
            fx.stack(fx.two_eye_union()),
            np.stack([fx.KEYPOINTS_NEAR]),
            bladder=np.zeros((2, *fx.ROI_HW), dtype=np.uint8),
        )
    with pytest.raises(ValueError, match="Unknown eyes_union assignment method"):
        eye_assignment_method_parameters("nope")
    assert eye_assignment_method_parameters(EYES_UNION_ASSIGNMENT_METHOD) == {}
