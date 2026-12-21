"""Whole-component eye assignment cases, ported from PR #570.

Ported from ``tests/unit/fisheye/test_subject_eye_assignment_whole_components.py``
of PR #570 (head 95af80f77) to ``assign_eyes_union_components_to_lr``
(method ``subject_eyes_union_component_assignment_v1``), which adopted two of
its rules: a small second component is kept whole as the other eye, and the
left/right naming refuses a row when the component axis and the eye-keypoint
axis are nearly perpendicular (absolute cosine under 0.2).

Test names and fixtures are kept.  Differences from #570, by design:

* there is no ``split_policy`` argument and no ``split_mode`` result field;
  the per-row split mode is ``assignment_metrics["split_mode"]`` with this
  module's codes (1 = eye components, 2 = body midline), and a row refused for
  ambiguous naming keeps the split mode of the split it attempted;
* a single blob is split along the body midline (``split_by_body_midline``),
  not by the keypoint bisector, so #570's "cut identically to the default"
  cases become midline cases;
* a dropped third component is tagged ``eyes_union_extra_components_ignored``
  (#570: ``extra_component_dropped``) and a sub-floor speck
  ``eyes_union_debris_discarded``.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.refinement.subject_eye_assignment import (
    EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
    SPLIT_MODE_BODY_MIDLINE,
    SPLIT_MODE_EYE_COMPONENTS,
    assign_eyes_union_components_to_lr,
    assign_eyes_union_to_lr,
)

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
    return assign_eyes_union_components_to_lr(
        union[None].astype(np.uint8),
        keypoints_roi=keypoints,
        keypoint_success=np.ones((1,), dtype=bool),
        eye_keypoint_indices=(1, 2),
        **kwargs,
    )


def _split_mode(result) -> list[int]:
    return result.assignment_metrics["split_mode"].tolist()


def _tags(result) -> list[str]:
    return str(result.reason_labels["eye_left"][0]).split("|")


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
    result = _run(TWO_BLOB_UNION, _keypoints((180, 177), (180, 199)))
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert _split_mode(result) == [SPLIT_MODE_EYE_COMPONENTS]
    assert result.assignment_status[0] == "assigned"
    assert result.summary["assignment_method"] == EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
    assert result.summary["split_mode_rows"] == {"eye_components": 1, "body_midline": 0}


def test_two_blobs_with_offset_keypoints_are_sliced_by_default() -> None:
    """The default keypoint-distance method (unchanged) slices the lower blob."""

    result = assign_eyes_union_to_lr(
        TWO_BLOB_UNION[None].astype(np.uint8),
        keypoints_roi=_keypoints((180, 177), (180, 199)),
        keypoint_success=np.ones((1,), dtype=bool),
        eye_keypoint_indices=(1, 2),
    )
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert 0 < np.count_nonzero(right) < np.count_nonzero(LOWER)


def test_keypoint_between_blobs_keeps_blobs_whole() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 183), (180, 205)))
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert _split_mode(result) == [SPLIT_MODE_EYE_COMPONENTS]


def test_swapped_labels_name_lower_blob_left() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 199), (180, 177)))
    left, right = _masks(result)
    assert np.array_equal(left, LOWER)
    assert np.array_equal(right, UPPER)


def test_merged_blob_is_cut_along_the_body_midline() -> None:
    """#570: cut identically by both policies; here: the body-midline split."""

    union = _ellipse((180, 170), 0) | _ellipse((180, 180), 0)
    result = _run(union, _keypoints((180, 170), (180, 180)))
    left, right = _masks(result)
    assert np.count_nonzero(left) > 0 and np.count_nonzero(right) > 0
    assert not np.any(left & right)
    assert np.array_equal(left | right, union)
    assert _split_mode(result) == [SPLIT_MODE_BODY_MIDLINE]
    assert "split_by_body_midline" in _tags(result)
    assert result.assignment_status[0] == "assigned"


def test_perpendicular_keypoints_fail_ambiguous_naming() -> None:
    union = _ellipse((180, 170), 0) | _ellipse((180, 192), 0)
    result = _run(union, _keypoints((170, 181), (190, 181)))
    assert result.assignment_status[0] == "failed_ambiguous_component_naming"
    assert not np.any(result.masks["eye_left"])
    assert not np.any(result.masks["eye_right"])
    # The split was attempted (two whole components); the naming refused it.
    assert _split_mode(result) == [SPLIT_MODE_EYE_COMPONENTS]
    assert "ambiguous_component_naming" in result.reason_labels["eye_left"][0]


def test_third_blob_is_dropped_with_reason() -> None:
    union = TWO_BLOB_UNION | _square(100, 100)
    result = _run(union, _keypoints((180, 177), (180, 199)))
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert not np.any((left | right) & _square(100, 100))
    assert "eyes_union_extra_components_ignored" in result.reason_labels["eye_left"][0]
    assert _split_mode(result) == [SPLIT_MODE_EYE_COMPONENTS]


def test_two_blobs_report_no_dropped_blob() -> None:
    result = _run(TWO_BLOB_UNION, _keypoints((180, 177), (180, 199)))
    assert "eyes_union_extra_components_ignored" not in result.reason_labels["eye_left"][0]


def test_blob_below_area_floor_is_rejected_and_needs_review() -> None:
    result = _run(
        TWO_BLOB_UNION,
        _keypoints((180, 177), (180, 199)),
        minimum_component_area_px_by_name={"eye_left": 200},
    )
    left, right = _masks(result)
    assert not np.any(left)
    assert np.array_equal(right, LOWER)
    assert "needs_review_below_model_supported_area" in result.reason_labels["eye_left"][0]
    assert result.assignment_status[0] == "assigned_needs_review"


def test_single_blob_is_cut_along_the_body_midline() -> None:
    """#570: cut by the bisector; here: no swim bladder, so the midline is
    perpendicular to the eye-keypoint pair through the blob centroid."""

    union = _ellipse((180, 180), 0)
    result = _run(union, _keypoints((170, 180), (190, 180)))
    left, right = _masks(result)
    assert np.array_equal(left | right, union)
    assert not np.any(left & right)
    assert np.nonzero(left)[1].mean() < 180 < np.nonzero(right)[1].mean()
    assert _split_mode(result) == [SPLIT_MODE_BODY_MIDLINE]
    assert "midline_axis_eye_keypoint_pair" in _tags(result)


@pytest.mark.filterwarnings("error")
def test_blobs_with_equal_centroids_fail_ambiguous_naming() -> None:
    ring = np.zeros((SIZE, SIZE), dtype=bool)
    ring[170:191, 170:191] = True
    ring[174:187, 174:187] = False
    core = np.zeros((SIZE, SIZE), dtype=bool)
    core[178:183, 178:183] = True
    result = _run(ring | core, _keypoints((170, 180), (190, 180)))
    assert result.assignment_status[0] == "failed_ambiguous_component_naming"
    assert not np.any(result.masks["eye_left"]) and not np.any(result.masks["eye_right"])


def test_empty_union_fails_before_split() -> None:
    union = np.zeros((SIZE, SIZE), dtype=bool)
    result = _run(union, _keypoints((180, 177), (180, 199)))
    assert result.assignment_status[0] == "failed_empty_union"
    assert _split_mode(result) == [0]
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
    batch = assign_eyes_union_components_to_lr(
        unions,
        keypoints_roi=keypoints,
        keypoint_success=np.ones((3,), dtype=bool),
        eye_keypoint_indices=(1, 2),
    )
    assert batch.assignment_metrics["split_mode"].tolist() == [
        SPLIT_MODE_EYE_COMPONENTS,
        SPLIT_MODE_BODY_MIDLINE,
        0,
    ]
    assert batch.assignment_status.tolist() == ["assigned", "assigned", "failed_empty_union"]
    assert np.array_equal(batch.masks["eye_left"][0].astype(bool), UPPER)
    assert np.array_equal(batch.masks["eye_right"][0].astype(bool), LOWER)
    alone = _run(single, keypoints[1:2])
    for name in ("eye_left", "eye_right"):
        assert np.array_equal(batch.masks[name][1], alone.masks[name][0])
        assert not np.any(batch.masks[name][2])


def _fixed_pixels(*pixels: tuple[int, int]) -> np.ndarray:
    image = np.zeros((SIZE, SIZE), dtype=bool)
    for x, y in pixels:
        image[y, x] = True
    return image


def test_single_pixel_speck_does_not_make_a_second_eye() -> None:
    blob = _ellipse((180, 180), 0)
    speck = _fixed_pixels((100, 100))
    keypoints = _keypoints((170, 180), (190, 180))
    alone = _run(blob, keypoints)
    with_speck = _run(blob | speck, keypoints)
    assert _split_mode(with_speck) == [SPLIT_MODE_BODY_MIDLINE]
    assert with_speck.assignment_status[0] == alone.assignment_status[0] == "assigned"
    for name in ("eye_left", "eye_right"):
        assert np.array_equal(with_speck.masks[name], alone.masks[name])
        assert np.count_nonzero(with_speck.masks[name]) > 20
    # #570 asserted identical reasons; here the dropped speck is tagged.
    expected = _tags(alone)
    expected.insert(1, "eyes_union_debris_discarded")
    assert _tags(with_speck) == expected


def test_three_pixel_speck_next_to_two_blobs_gives_two_whole_eyes() -> None:
    speck = _fixed_pixels((100, 100), (101, 100), (102, 100))
    result = _run(TWO_BLOB_UNION | speck, _keypoints((180, 177), (180, 199)))
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, LOWER)
    assert _split_mode(result) == [SPLIT_MODE_EYE_COMPONENTS]
    assert "eyes_union_extra_components_ignored" not in result.reason_labels["eye_left"][0]
    assert "eyes_union_debris_discarded" in result.reason_labels["eye_left"][0]


def test_blob_at_minimum_area_counts() -> None:
    four = _fixed_pixels((100, 100), (101, 100), (100, 101), (101, 101))
    result = _run(UPPER | four, _keypoints((180, 170), (100, 100)))
    left, right = _masks(result)
    assert np.array_equal(left, UPPER)
    assert np.array_equal(right, four)
    assert _split_mode(result) == [SPLIT_MODE_EYE_COMPONENTS]
    # New rule (a): the small one is kept whole and the row is tagged.
    assert "eye_pair_small_component_kept_whole" in _tags(result)


def test_third_blob_larger_than_an_eye_replaces_an_eye() -> None:
    big = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.ellipse(big, (180, 130), (14, 10), 0, 0, 360, 1, -1)
    big = big.astype(bool)
    assert np.count_nonzero(big) > np.count_nonzero(LOWER)
    result = _run(TWO_BLOB_UNION | big, _keypoints((180, 125), (180, 177)))
    left, right = _masks(result)
    assert np.array_equal(left, big)
    assert np.array_equal(right, UPPER)
    assert not np.any((left | right) & LOWER)
    assert "eyes_union_extra_components_ignored" in result.reason_labels["eye_left"][0]


def test_equal_size_blobs_tie_goes_to_lower_label() -> None:
    first = _ellipse((180, 150), 0)
    second = _ellipse((180, 170), 0)
    third = _ellipse((180, 192), 0)
    assert np.count_nonzero(first) == np.count_nonzero(second) == np.count_nonzero(third)
    result = _run(first | second | third, _keypoints((180, 150), (180, 170)))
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
    result = _run(first | second, _axis_keypoints(cosine))
    left, right = _masks(result)
    if expected == "ambiguous":
        assert result.assignment_status[0] == "failed_ambiguous_component_naming"
        assert not np.any(left) and not np.any(right)
    elif expected == "first_left":
        assert np.array_equal(left, first) and np.array_equal(right, second)
    else:
        assert np.array_equal(left, second) and np.array_equal(right, first)
