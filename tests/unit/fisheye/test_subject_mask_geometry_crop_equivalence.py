"""Preservation: bounding-box cropped mask geometry equals the full-ROI result.

The frozen ``_reference_*`` functions are verbatim copies of the full-ROI
implementations at be0c16f1b. Quality metrics and sampled contours are
persisted, digest-bound values, so the optimized implementations must return
bit-identical arrays for every mask, including masks touching the ROI border,
masks with holes, several components, single pixels and empty masks.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fisheye.shared.mask_geometry import connected_component_labels, hole_stats
from fisheye.shared.refined_subject_component_contours import (
    canonicalize_closed_contour,
    extract_largest_external_contour,
)
from fisheye.shared.zarr import subject_mask_quality_producer as producer
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry


def _reference_extract_largest_external_contour(
    mask: np.ndarray, *, min_points: int = 2
) -> np.ndarray | None:
    mask_u8 = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8, copy=False)
    if int(np.count_nonzero(mask_u8)) == 0:
        return None
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    candidates = tuple(
        canonicalize_closed_contour(
            contour.reshape(-1, 2).astype(np.float32, copy=False)
        )
        for contour in contours
    )
    contour = min(
        candidates,
        key=lambda points: (
            -float(abs(cv2.contourArea(points.reshape(-1, 1, 2)))),
            tuple(float(value) for value in points.ravel()),
        ),
    )
    if int(contour.shape[0]) < int(min_points):
        return None
    return contour


def _reference_component_metric_row(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    binary = np.asarray(mask, dtype=bool)
    height, width = (int(binary.shape[0]), int(binary.shape[1]))
    area = int(np.count_nonzero(binary))
    values = np.full((8,), np.nan, dtype=np.float32)
    valid = np.zeros((8,), dtype=bool)

    values[0] = np.float32(area / float(height * width))
    valid[0] = True
    labels, component_count = connected_component_labels(binary)
    values[1] = np.float32(component_count)
    valid[1] = True
    hole_count, hole_fraction, _hole_area = hole_stats(binary)
    values[3] = np.float32(hole_count)
    valid[3] = True
    if area <= 0:
        return values, valid

    sizes = np.bincount(labels[binary].reshape(-1))
    largest_area = int(np.max(sizes[1:])) if sizes.size > 1 else 0
    values[2] = np.float32(largest_area / float(area))
    valid[2] = True
    values[4] = np.float32(hole_fraction)
    valid[4] = True

    border = np.zeros(binary.shape, dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    values[6] = np.float32(np.count_nonzero(binary & border) / float(area))
    valid[6] = True

    contour = _reference_extract_largest_external_contour(binary, min_points=3)
    if contour is None:
        return values, valid
    contour_cv = contour.reshape(-1, 1, 2)
    contour_area = float(abs(cv2.contourArea(contour_cv)))
    hull = cv2.convexHull(contour_cv)
    hull_area = float(abs(cv2.contourArea(hull)))
    perimeter = float(cv2.arcLength(contour_cv, True))
    if contour_area > 0.0 and hull_area > 0.0:
        values[5] = np.float32(contour_area / hull_area)
        valid[5] = True
    if contour_area > 0.0 and perimeter > 0.0:
        values[7] = np.float32(
            (perimeter * perimeter) / (4.0 * float(np.pi) * contour_area)
        )
        valid[7] = True
    return values, valid


def _reference_outside_fraction(component: np.ndarray, body: np.ndarray) -> float:
    area = int(np.count_nonzero(component))
    if area <= 0:
        return np.nan
    return float(np.count_nonzero(component & ~body) / float(area))


def _reference_intersection_over_smaller_area(
    left: np.ndarray, right: np.ndarray
) -> float:
    smaller = min(int(np.count_nonzero(left)), int(np.count_nonzero(right)))
    if smaller <= 0:
        return np.nan
    return float(np.count_nonzero(left & right) / float(smaller))


def _mask_corpus(seed: int = 20261219, size: int = 40) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    masks: list[np.ndarray] = [np.zeros((size, size), dtype=np.uint8)]
    full = np.ones((size, size), dtype=np.uint8)
    masks.append(full)
    ring = full.copy()
    ring[5:-5, 5:-5] = 0
    masks.append(ring)  # touches all borders, one large hole
    for y, x in ((0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1), (7, 9)):
        single = np.zeros((size, size), dtype=np.uint8)
        single[y, x] = 1
        masks.append(single)
    line = np.zeros((size, size), dtype=np.uint8)
    line[3, 2:30] = 1
    masks.append(line)
    diagonal = np.eye(size, dtype=np.uint8)
    masks.append(diagonal)
    for _ in range(400):
        mask = np.zeros((size, size), dtype=np.uint8)
        for _blob in range(int(rng.integers(1, 5))):
            cy, cx = rng.integers(-3, size + 3, size=2)
            ry, rx = rng.integers(1, 12, size=2)
            yy, xx = np.ogrid[:size, :size]
            mask[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0] = 1
        if rng.random() < 0.5:
            cy, cx = rng.integers(0, size, size=2)
            mask[max(0, cy - 2) : cy + 2, max(0, cx - 2) : cx + 2] = 0  # holes
        noise = rng.random((size, size)) < float(rng.choice([0.0, 0.01, 0.05]))
        mask[noise] ^= 1
        masks.append(mask)
    return masks


@pytest.mark.parametrize("min_points", [2, 3])
def test_cropped_largest_contour_equals_full_roi_reference(min_points: int) -> None:
    for mask in _mask_corpus():
        for value in (mask, mask.astype(bool)):
            expected = _reference_extract_largest_external_contour(
                value, min_points=min_points
            )
            observed = extract_largest_external_contour(value, min_points=min_points)
            if expected is None:
                assert observed is None
                continue
            assert observed is not None
            assert observed.dtype == expected.dtype
            assert observed.shape == expected.shape
            assert observed.tobytes() == expected.tobytes()


def test_largest_contour_keeps_non_binary_input_semantics() -> None:
    # Float inputs are cast to uint8 before thresholding, so 0.5 is background.
    mask = np.zeros((12, 12), dtype=np.float32)
    mask[2:6, 2:6] = 0.5
    mask[7:10, 7:10] = 2.0
    expected = _reference_extract_largest_external_contour(mask)
    observed = extract_largest_external_contour(mask)
    assert expected is not None and observed is not None
    assert observed.tobytes() == expected.tobytes()


def test_cropped_component_metric_row_equals_full_roi_reference() -> None:
    for mask in _mask_corpus():
        expected_values, expected_valid = _reference_component_metric_row(mask)
        observed_values, observed_valid = producer._component_metric_row(
            mask.astype(bool)
        )
        assert observed_valid.tobytes() == expected_valid.tobytes()
        assert observed_values.tobytes() == expected_values.tobytes()


def test_quality_block_equals_full_roi_reference_block() -> None:
    corpus = _mask_corpus(seed=7, size=24)
    rows = len(corpus) // 4
    masks = np.stack(corpus[: rows * 4]).reshape(rows, 4, 24, 24).astype(np.uint8)
    components = SubjectMaskComponentRegistry(producer.SUBJECT_V1_LR_COMPONENTS)
    for available in (
        np.ones(4, dtype=bool),
        np.array([True, False, True, True], dtype=bool),
    ):
        payload = producer.compute_subject_mask_quality_block(
            masks, available_channels=available, components=components
        )
        expected_values = np.full((rows, 4, 8), np.nan, dtype=np.float32)
        expected_valid = np.zeros((rows, 4, 8), dtype=bool)
        for row in range(rows):
            for channel in range(4):
                if not available[channel]:
                    continue
                values, valid = _reference_component_metric_row(
                    masks[row, channel].astype(bool)
                )
                expected_values[row, channel] = values
                expected_valid[row, channel] = valid
        assert payload.component_metric_values.tobytes() == expected_values.tobytes()
        assert payload.component_metric_valid.tobytes() == expected_valid.tobytes()
        index = {label: i for i, label in enumerate(producer.SUBJECT_V1_LR_COMPONENTS)}
        body, left, right, bladder = (
            index["subject_body"],
            index["eye_left"],
            index["eye_right"],
            index["swim_bladder"],
        )
        binary = masks.astype(bool)
        pairs = (
            (body, left),
            (body, right),
            (body, bladder),
            (left, right),
            (left, bladder),
            (right, bladder),
        )
        for row in range(rows):
            expected_relations = [
                _reference_outside_fraction(binary[row, left], binary[row, body]),
                _reference_outside_fraction(binary[row, right], binary[row, body]),
                _reference_outside_fraction(binary[row, bladder], binary[row, body]),
                _reference_intersection_over_smaller_area(
                    binary[row, left], binary[row, right]
                ),
                _reference_intersection_over_smaller_area(
                    binary[row, left], binary[row, bladder]
                ),
                _reference_intersection_over_smaller_area(
                    binary[row, right], binary[row, bladder]
                ),
            ]
            for offset, (value, (first, second)) in enumerate(
                zip(expected_relations, pairs, strict=True), start=1
            ):
                usable = bool(available[first] and available[second]) and np.isfinite(
                    value
                )
                assert bool(payload.observation_metric_valid[row, offset]) == usable
                if usable:
                    assert (
                        payload.observation_metric_values[row, offset].tobytes()
                        == np.float32(value).tobytes()
                    )


def test_quality_block_still_refuses_non_binary_masks() -> None:
    masks = np.zeros((2, 4, 8, 8), dtype=np.uint8)
    masks[1, 2, 3, 3] = 2
    components = SubjectMaskComponentRegistry(producer.SUBJECT_V1_LR_COMPONENTS)
    with pytest.raises(ValueError, match="exact binary uint8"):
        producer.compute_subject_mask_quality_block(
            masks, available_channels=np.ones(4, dtype=bool), components=components
        )
    with pytest.raises(ValueError, match="exact binary uint8"):
        producer.compute_subject_mask_quality_block(
            masks.astype(np.uint16),
            available_channels=np.ones(4, dtype=bool),
            components=components,
        )
