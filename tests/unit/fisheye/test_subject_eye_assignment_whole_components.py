from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.refinement.subject_eye_assignment import (
    EYES_UNION_ASSIGNMENT_METHOD,
    WHOLE_COMPONENT_ASSIGNMENT_METHOD,
    assign_eyes_union_to_lr,
)

WHOLE = "whole_components"
SIZE = 384


def _ellipse(center: tuple[int, int], angle: float) -> np.ndarray:
    image = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.ellipse(image, center, (9, 6), angle, 0, 360, 1, -1)
    return image.astype(bool)


def _square(x: int, y: int, side: int = 8) -> np.ndarray:
    image = np.zeros((SIZE, SIZE), dtype=bool)
    image[y : y + side, x : x + side] = True
    return image


def _keypoints(left: tuple[float, float], right: tuple[float, float]) -> np.ndarray:
    points = np.zeros((1, 5, 2), dtype=np.float32)
    points[0, 0] = (150, 181)
    points[0, 1] = left
    points[0, 2] = right
    points[0, 3] = (120, 181)
    points[0, 4] = (120, 181)
    return points


def _run(union: np.ndarray, keypoints: np.ndarray, **kwargs):
    return assign_eyes_union_to_lr(
        union[None].astype(np.uint8),
        keypoints_roi=keypoints,
        keypoint_success=np.ones((1,), dtype=bool),
        eye_keypoint_indices=(1, 2),
        **kwargs,
    )


UPPER = _ellipse((180, 170), 20)
LOWER = _ellipse((180, 192), 160)
TWO_BLOB_UNION = UPPER | LOWER


def _masks(result) -> tuple[np.ndarray, np.ndarray]:
    return (
        result.masks["eye_left"][0].astype(bool),
        result.masks["eye_right"][0].astype(bool),
    )


def test_fixture_union_has_two_disjoint_blobs() -> None:
    count, _labels = cv2.connectedComponents(TWO_BLOB_UNION.astype(np.uint8), connectivity=8)
    assert count - 1 == 2
    assert not np.any(UPPER & LOWER)


def test_two_blobs_with_offset_keypoints_stay_whole() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 177), (180, 199)), split_policy=WHOLE)
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert result.split_mode.tolist() == [1]
    assert result.assignment_status[0] == "assigned"
    assert result.summary["assignment_method"] == WHOLE_COMPONENT_ASSIGNMENT_METHOD
    assert result.summary["split_policy"] == WHOLE
    assert result.summary["split_mode_counts"] == {"0": 0, "1": 1, "2": 0}


def test_two_blobs_with_offset_keypoints_are_sliced_by_default() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 177), (180, 199)))
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert 0 < np.count_nonzero(right) < np.count_nonzero(LOWER)
    assert result.split_mode.tolist() == [2]
    assert result.summary["assignment_method"] == EYES_UNION_ASSIGNMENT_METHOD
    assert "split_policy" not in result.summary
    assert "split_mode_counts" not in result.summary


def test_explicit_bisector_policy_equals_default() -> None:
    keypoints = _keypoints((180, 177), (180, 199))
    default = _run(TWO_BLOB_UNION, keypoints)
    explicit = _run(TWO_BLOB_UNION, keypoints, split_policy="bisector")
    for name in ("eye_left", "eye_right"):
        assert np.array_equal(default.masks[name], explicit.masks[name])
    assert default.summary == explicit.summary
    assert default.assignment_status.tolist() == explicit.assignment_status.tolist()
    for name in ("eye_left", "eye_right"):
        assert default.reason_labels[name].tolist() == explicit.reason_labels[name].tolist()


def test_unknown_split_policy_raises() -> None:
    with pytest.raises(ValueError, match="split_policy must be one of.*'nearest'"):
        _run(TWO_BLOB_UNION, _keypoints((180, 177), (180, 199)), split_policy="nearest")


def test_keypoint_between_blobs_keeps_blobs_whole() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 183), (180, 205)), split_policy=WHOLE)
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert result.split_mode.tolist() == [1]


def test_swapped_labels_name_lower_blob_left() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 199), (180, 177)), split_policy=WHOLE)
    left, right = _masks(result)
    assert np.array_equal(left, LOWER)
    assert np.array_equal(right, UPPER)


def test_merged_blob_is_cut_identically_by_both_policies() -> None:
    union = _ellipse((180, 170), 0) | _ellipse((180, 180), 0)
    keypoints = _keypoints((180, 170), (180, 180))
    default = _run(union, keypoints)
    whole = _run(union, keypoints, split_policy=WHOLE)
    for name in ("eye_left", "eye_right"):
        assert np.array_equal(default.masks[name], whole.masks[name])
    assert np.count_nonzero(default.masks["eye_left"]) > 0
    assert np.count_nonzero(default.masks["eye_right"]) > 0
    assert default.split_mode.tolist() == [2]
    assert whole.split_mode.tolist() == [2]
    assert default.assignment_status[0] == whole.assignment_status[0]
    assert default.reason_labels["eye_left"][0] == whole.reason_labels["eye_left"][0]


def test_perpendicular_keypoints_fail_ambiguous_naming() -> None:
    union = _ellipse((180, 170), 0) | _ellipse((180, 192), 0)
    result = _run(union, _keypoints((170, 181), (190, 181)), split_policy=WHOLE)
    assert result.assignment_status[0] == "failed_ambiguous_component_naming"
    assert not np.any(result.masks["eye_left"])
    assert not np.any(result.masks["eye_right"])
    assert result.split_mode.tolist() == [0]
    assert "ambiguous_component_naming" in result.reason_labels["eye_left"][0]


def test_third_blob_is_dropped_with_reason() -> None:
    union = TWO_BLOB_UNION | _square(100, 100)
    result = _run(union, _keypoints((180, 177), (180, 199)), split_policy=WHOLE)
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert not np.any((left | right) & _square(100, 100))
    assert "extra_component_dropped" in result.reason_labels["eye_left"][0]
    assert result.split_mode.tolist() == [1]


def test_two_blobs_report_no_dropped_blob() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 177), (180, 199)), split_policy=WHOLE)
    assert "extra_component_dropped" not in result.reason_labels["eye_left"][0]


def test_blob_below_area_floor_is_rejected_and_needs_review() -> None:
    result = _run(
        TWO_BLOB_UNION,
        _keypoints((180, 177), (180, 199)),
        split_policy=WHOLE,
        minimum_component_area_px_by_name={"eye_left": 200},
    )
    left, right = _masks(result)
    assert not np.any(left)
    assert np.array_equal(right, LOWER)
    assert "needs_review_below_model_supported_area" in result.reason_labels["eye_left"][0]
    assert result.assignment_status[0] == "assigned_needs_review"


def test_single_blob_is_cut_by_bisector() -> None:
    union = _ellipse((180, 180), 0)
    keypoints = _keypoints((170, 180), (190, 180))
    default = _run(union, keypoints)
    whole = _run(union, keypoints, split_policy=WHOLE)
    for name in ("eye_left", "eye_right"):
        assert np.array_equal(default.masks[name], whole.masks[name])
    assert whole.split_mode.tolist() == [2]
    assert whole.summary["split_mode_counts"] == {"0": 0, "1": 0, "2": 1}


def test_row_failing_after_the_split_has_split_mode_two() -> None:
    result = _run(
        _ellipse((180, 180), 0),
        _keypoints((180, 180), (300, 180)),
        split_policy=WHOLE,
    )
    assert result.assignment_status[0] == "failed_empty_split_component"
    assert result.split_mode.tolist() == [2]


@pytest.mark.filterwarnings("error")
def test_blobs_with_equal_centroids_fail_ambiguous_naming() -> None:
    ring = np.zeros((SIZE, SIZE), dtype=bool)
    ring[170:191, 170:191] = True
    ring[174:187, 174:187] = False
    core = np.zeros((SIZE, SIZE), dtype=bool)
    core[178:183, 178:183] = True
    result = _run(ring | core, _keypoints((170, 180), (190, 180)), split_policy=WHOLE)
    assert result.assignment_status[0] == "failed_ambiguous_component_naming"
    assert result.split_mode.tolist() == [0]


def test_empty_union_fails_before_split() -> None:
    union = np.zeros((SIZE, SIZE), dtype=bool)
    result = _run(union, _keypoints((180, 177), (180, 199)), split_policy=WHOLE)
    assert result.assignment_status[0] == "failed_empty_union"
    assert result.split_mode.tolist() == [0]
    assert not np.any(result.masks["eye_left"])
    assert not np.any(result.masks["eye_right"])


def test_mixed_batch_assigns_each_row_by_its_own_blobs() -> None:
    single = _ellipse((180, 180), 0)
    unions = np.stack([TWO_BLOB_UNION, single, np.zeros_like(single)]).astype(np.uint8)
    keypoints = np.concatenate(
        [
            _keypoints((180, 177), (180, 199)),
            _keypoints((170, 180), (190, 180)),
            _keypoints((170, 180), (190, 180)),
        ]
    )
    kwargs = dict(
        keypoints_roi=keypoints,
        keypoint_success=np.ones((3,), dtype=bool),
        eye_keypoint_indices=(1, 2),
    )
    whole = assign_eyes_union_to_lr(unions, split_policy=WHOLE, **kwargs)
    default = assign_eyes_union_to_lr(unions, **kwargs)

    assert whole.split_mode.tolist() == [1, 2, 0]
    assert whole.assignment_status.tolist() == [
        "assigned",
        default.assignment_status[1],
        "failed_empty_union",
    ]
    assert np.array_equal(whole.masks["eye_left"][0].astype(bool), UPPER)
    assert np.array_equal(whole.masks["eye_right"][0].astype(bool), LOWER)
    for name in ("eye_left", "eye_right"):
        assert np.array_equal(whole.masks[name][1], default.masks[name][1])
        assert not np.any(whole.masks[name][2])
    assert whole.assignment_status[1] == "assigned"
    assert default.split_mode.tolist() == [2, 2, 0]


def _fixed_pixels(*pixels: tuple[int, int]) -> np.ndarray:
    image = np.zeros((SIZE, SIZE), dtype=bool)
    for x, y in pixels:
        image[y, x] = True
    return image


def test_single_pixel_speck_does_not_make_a_second_eye() -> None:
    blob = _ellipse((180, 180), 0)
    speck = _fixed_pixels((100, 100))
    keypoints = _keypoints((170, 180), (190, 180))
    alone = _run(blob, keypoints, split_policy=WHOLE)
    with_speck = _run(blob | speck, keypoints, split_policy=WHOLE)
    default_with_speck = _run(blob | speck, keypoints)
    assert with_speck.split_mode.tolist() == [2]
    assert with_speck.assignment_status[0] == alone.assignment_status[0] == "assigned"
    for name in ("eye_left", "eye_right"):
        assert np.array_equal(with_speck.masks[name], alone.masks[name])
        assert np.array_equal(with_speck.masks[name], default_with_speck.masks[name])
        assert np.count_nonzero(with_speck.masks[name]) > 20
    assert (
        with_speck.reason_labels["eye_left"][0] == alone.reason_labels["eye_left"][0]
    )


def test_three_pixel_speck_next_to_two_blobs_gives_two_whole_eyes() -> None:
    speck = _fixed_pixels((100, 100), (101, 100), (102, 100))
    result = _run(
        TWO_BLOB_UNION | speck, _keypoints((180, 177), (180, 199)), split_policy=WHOLE
    )
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert result.split_mode.tolist() == [1]
    assert "extra_component_dropped" not in result.reason_labels["eye_left"][0]


def test_blob_at_minimum_area_counts() -> None:
    four = _fixed_pixels((100, 100), (101, 100), (100, 101), (101, 101))
    result = _run(
        UPPER | four, _keypoints((180, 170), (100, 100)), split_policy=WHOLE
    )
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, four)
    assert result.split_mode.tolist() == [1]


def test_third_blob_larger_than_an_eye_replaces_an_eye() -> None:
    big = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.ellipse(big, (180, 130), (14, 10), 0, 0, 360, 1, -1)
    big = big.astype(bool)
    assert np.count_nonzero(big) > np.count_nonzero(LOWER)
    result = _run(
        TWO_BLOB_UNION | big, _keypoints((180, 125), (180, 177)), split_policy=WHOLE
    )
    left, right = _masks(result)
    assert np.array_equal(left, big)
    assert np.array_equal(right, UPPER)
    assert not np.any((left | right) & LOWER)
    assert "extra_component_dropped" in result.reason_labels["eye_left"][0]


def test_equal_size_blobs_tie_goes_to_lower_label() -> None:
    first = _ellipse((180, 150), 0)
    second = _ellipse((180, 170), 0)
    third = _ellipse((180, 192), 0)
    assert np.count_nonzero(first) == np.count_nonzero(second) == np.count_nonzero(third)
    result = _run(
        first | second | third, _keypoints((180, 150), (180, 170)), split_policy=WHOLE
    )
    left, right = _masks(result)
    assert np.array_equal(left, first)
    assert np.array_equal(right, second)
    assert not np.any((left | right) & third)


def _axis_keypoints(cosine: float) -> np.ndarray:
    """Keypoints whose left-minus-right axis has this cosine with (-1, 0)."""
    direction = np.array([-cosine, np.sqrt(1.0 - cosine**2)])
    midpoint = np.array([180.0, 170.0])
    return _keypoints(
        tuple(midpoint + 10.0 * direction), tuple(midpoint - 10.0 * direction)
    )


@pytest.mark.parametrize(
    ("cosine", "expected"),
    [
        (0.25, "first_left"),
        (0.15, "ambiguous"),
        (-0.15, "ambiguous"),
        (-0.25, "first_right"),
    ],
)
def test_naming_cutoff_on_both_sides(cosine: float, expected: str) -> None:
    first = _ellipse((160, 170), 0)
    second = _ellipse((200, 170), 0)
    result = _run(first | second, _axis_keypoints(cosine), split_policy=WHOLE)
    left, right = _masks(result)
    if expected == "ambiguous":
        assert result.assignment_status[0] == "failed_ambiguous_component_naming"
        assert result.split_mode.tolist() == [0]
        assert not np.any(left) and not np.any(right)
    elif expected == "first_left":
        assert np.array_equal(left, first) and np.array_equal(right, second)
    else:
        assert np.array_equal(left, second) and np.array_equal(right, first)
