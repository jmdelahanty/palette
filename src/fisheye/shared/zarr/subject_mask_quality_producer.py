"""Deterministic observation-local producer for subject-mask quality v1.

The first profile is intentionally conservative.  It records stable local
geometry and topology, applies exact current-schema containment/exclusion
rules, and emits advisory findings.  It never changes source pixels or owns an
accepted review decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

import cv2
import numpy as np

from fisheye.shared.mask_geometry import connected_component_labels, hole_stats
from fisheye.shared.refined_subject_component_contours import (
    extract_largest_external_contour,
    largest_external_contour_in_crop,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
    SubjectMaskQualityDimensions,
    SubjectMaskQualityMetricDefinition,
    SubjectMaskQualityProfile,
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_mask_schema import (
    SubjectMaskComponentRegistry,
    derive_subject_mask_frame_row_offsets,
)

SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID = "palette.subject_mask_quality.policy"
SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION = 1
SUBJECT_V1_LR_QUALITY_PROFILE_ID = "subject_v1_lr_observation_local"
SUBJECT_V1_LR_QUALITY_PROFILE_VERSION = 1
SUBJECT_V1_LR_COMPONENTS = (
    "subject_body",
    "eye_left",
    "eye_right",
    "swim_bladder",
)

COMPONENT_FLAG_SOURCE_UNAVAILABLE = 1
COMPONENT_FLAG_MISSING = 2
COMPONENT_FLAG_MULTIPLE_COMPONENTS = 4
COMPONENT_FLAG_HOLES_PRESENT = 8
COMPONENT_FLAG_TOUCHES_ROI_BORDER = 16

OBSERVATION_FLAG_MISSING_REQUIRED_COMPONENT = 1
OBSERVATION_FLAG_EYE_LEFT_OUTSIDE_BODY = 2
OBSERVATION_FLAG_EYE_RIGHT_OUTSIDE_BODY = 4
OBSERVATION_FLAG_SWIM_BLADDER_OUTSIDE_BODY = 8
OBSERVATION_FLAG_EYE_PAIR_OVERLAP = 16
OBSERVATION_FLAG_EYE_LEFT_SWIM_BLADDER_OVERLAP = 32
OBSERVATION_FLAG_EYE_RIGHT_SWIM_BLADDER_OVERLAP = 64


@dataclass(frozen=True)
class SubjectV1LrObservationQualityPolicy:
    """Exact current-schema relation policy for four-component subject masks."""

    maximum_outside_body_fraction: float = 0.0
    maximum_exclusive_pair_overlap_fraction: float = 0.0
    policy_version: int = SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "maximum_outside_body_fraction",
            "maximum_exclusive_pair_overlap_fraction",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be finite in [0, 1].")
            object.__setattr__(self, name, value)
        if type(self.policy_version) is not int or self.policy_version <= 0:
            raise ValueError("policy_version must be a positive exact integer.")

    def payload(self) -> dict[str, object]:
        return {
            "schema_id": SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
            "schema_version": self.policy_version,
            "policy_id": SUBJECT_V1_LR_QUALITY_PROFILE_ID,
            "required_components": list(SUBJECT_V1_LR_COMPONENTS),
            "component_semantics": {
                "subject_body": "whole_subject_silhouette_including_organs",
                "eye_left": "contained_by_subject_body",
                "eye_right": "contained_by_subject_body",
                "swim_bladder": "contained_by_subject_body",
            },
            "allowed_overlap": [
                ["subject_body", "eye_left"],
                ["subject_body", "eye_right"],
                ["subject_body", "swim_bladder"],
            ],
            "exclusive_pairs": [
                ["eye_left", "eye_right"],
                ["eye_left", "swim_bladder"],
                ["eye_right", "swim_bladder"],
            ],
            "maximum_outside_body_fraction": self.maximum_outside_body_fraction,
            "maximum_exclusive_pair_overlap_fraction": (
                self.maximum_exclusive_pair_overlap_fraction
            ),
            "relation_fraction_denominators": {
                "outside_body": "organ_foreground_area",
                "exclusive_pair_overlap": "smaller_component_foreground_area",
            },
            "component_proposal_unusable_flags": [
                "source_component_unavailable",
                "missing_component",
            ],
            "observation_proposal_unusable_flags": [
                "missing_required_component",
                "eye_left_outside_subject_body",
                "eye_right_outside_subject_body",
                "swim_bladder_outside_subject_body",
                "eye_pair_overlap",
                "eye_left_swim_bladder_overlap",
                "eye_right_swim_bladder_overlap",
            ],
            "automatic_pixel_mutation": "forbidden",
            "accepted_review_state_ownership": "forbidden",
            "temporal_metrics": "forbidden",
        }

    @property
    def policy_digest(self) -> str:
        return canonical_json_sha256(self.payload())

    def as_manifest(self) -> dict[str, object]:
        return {**self.payload(), "policy_digest": self.policy_digest}


def quality_profile_for_policy(
    policy: SubjectV1LrObservationQualityPolicy,
) -> SubjectMaskQualityProfile:
    """Return the exact ordered metric axes and finding registries."""

    return SubjectMaskQualityProfile(
        profile_id=SUBJECT_V1_LR_QUALITY_PROFILE_ID,
        profile_version=SUBJECT_V1_LR_QUALITY_PROFILE_VERSION,
        policy_digest=policy.policy_digest,
        component_metrics=(
            SubjectMaskQualityMetricDefinition(
                metric_id="foreground_area_fraction_roi",
                metric_version=1,
                units="fraction",
                higher_is_worse=None,
                description="Foreground pixels divided by total ROI pixels.",
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="connected_component_count_8",
                metric_version=1,
                units="count",
                higher_is_worse=True,
                description="Count of 8-connected foreground components.",
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="largest_component_fraction_of_foreground",
                metric_version=1,
                units="fraction",
                higher_is_worse=False,
                description=(
                    "Largest 8-connected component area divided by all foreground area."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="hole_count_8",
                metric_version=1,
                units="count",
                higher_is_worse=True,
                description="Count of enclosed 8-connected background regions.",
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="hole_area_fraction_of_filled_area",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description=(
                    "Enclosed hole pixels divided by foreground plus enclosed-hole pixels."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="largest_external_contour_solidity",
                metric_version=1,
                units="fraction",
                higher_is_worse=False,
                description=(
                    "Largest canonical external-contour area divided by its convex-hull area."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="foreground_roi_border_fraction",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description=(
                    "Unique foreground pixels on the one-pixel ROI perimeter divided by foreground area."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="largest_external_contour_isoperimetric_ratio",
                metric_version=1,
                units="ratio",
                higher_is_worse=True,
                description=(
                    "Squared canonical contour perimeter divided by four pi times contour area."
                ),
            ),
        ),
        observation_metrics=(
            SubjectMaskQualityMetricDefinition(
                metric_id="required_component_present_fraction",
                metric_version=1,
                units="fraction",
                higher_is_worse=False,
                description=(
                    "Present required components divided by the four-component policy count."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="eye_left_outside_subject_body_fraction",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description="Left-eye pixels outside subject_body divided by left-eye area.",
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="eye_right_outside_subject_body_fraction",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description="Right-eye pixels outside subject_body divided by right-eye area.",
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="swim_bladder_outside_subject_body_fraction",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description=(
                    "Swim-bladder pixels outside subject_body divided by swim-bladder area."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="eye_pair_intersection_over_smaller_area",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description=(
                    "Left/right-eye intersection divided by the smaller eye area."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="eye_left_swim_bladder_intersection_over_smaller_area",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description=(
                    "Left-eye/swim-bladder intersection divided by the smaller component area."
                ),
            ),
            SubjectMaskQualityMetricDefinition(
                metric_id="eye_right_swim_bladder_intersection_over_smaller_area",
                metric_version=1,
                units="fraction",
                higher_is_worse=True,
                description=(
                    "Right-eye/swim-bladder intersection divided by the smaller component area."
                ),
            ),
        ),
        component_flag_map={
            COMPONENT_FLAG_SOURCE_UNAVAILABLE: "source_component_unavailable",
            COMPONENT_FLAG_MISSING: "missing_component",
            COMPONENT_FLAG_MULTIPLE_COMPONENTS: "multiple_components",
            COMPONENT_FLAG_HOLES_PRESENT: "holes_present",
            COMPONENT_FLAG_TOUCHES_ROI_BORDER: "touches_roi_border",
        },
        observation_flag_map={
            OBSERVATION_FLAG_MISSING_REQUIRED_COMPONENT: (
                "missing_required_component"
            ),
            OBSERVATION_FLAG_EYE_LEFT_OUTSIDE_BODY: (
                "eye_left_outside_subject_body"
            ),
            OBSERVATION_FLAG_EYE_RIGHT_OUTSIDE_BODY: (
                "eye_right_outside_subject_body"
            ),
            OBSERVATION_FLAG_SWIM_BLADDER_OUTSIDE_BODY: (
                "swim_bladder_outside_subject_body"
            ),
            OBSERVATION_FLAG_EYE_PAIR_OVERLAP: "eye_pair_overlap",
            OBSERVATION_FLAG_EYE_LEFT_SWIM_BLADDER_OVERLAP: (
                "eye_left_swim_bladder_overlap"
            ),
            OBSERVATION_FLAG_EYE_RIGHT_SWIM_BLADDER_OVERLAP: (
                "eye_right_swim_bladder_overlap"
            ),
        },
    )


@dataclass(frozen=True)
class PreparedSubjectMaskQualitySnapshot:
    dimensions: SubjectMaskQualityDimensions
    profile: SubjectMaskQualityProfile
    policy: SubjectV1LrObservationQualityPolicy
    source: SubjectMaskQualitySourceReference
    components: SubjectMaskComponentRegistry
    arrays: Mapping[str, np.ndarray]
    source_arrays: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class SubjectMaskQualityPayload:
    """QC payload for one contiguous source-row block."""

    component_metric_values: np.ndarray
    component_metric_valid: np.ndarray
    observation_metric_values: np.ndarray
    observation_metric_valid: np.ndarray
    component_quality_flags: np.ndarray
    observation_quality_flags: np.ndarray
    proposed_component_usable: np.ndarray
    proposed_observation_usable: np.ndarray

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "component_metric_values": self.component_metric_values,
            "component_metric_valid": self.component_metric_valid,
            "observation_metric_values": self.observation_metric_values,
            "observation_metric_valid": self.observation_metric_valid,
            "component_quality_flags": self.component_quality_flags,
            "observation_quality_flags": self.observation_quality_flags,
            "proposed_component_usable": self.proposed_component_usable,
            "proposed_observation_usable": self.proposed_observation_usable,
        }


def _array_values(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    try:
        return np.asarray(value[...])
    except (IndexError, KeyError, TypeError):
        return np.asarray(value)


@lru_cache(maxsize=8)
def _roi_border_mask(height: int, width: int) -> np.ndarray:
    border = np.zeros((int(height), int(width)), dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    border.setflags(write=False)
    return border


@dataclass(frozen=True)
class _ForegroundBox:
    """Tight foreground bounds and the one-pixel-margin crop for one mask."""

    area: int
    rows: tuple[int, int]
    columns: tuple[int, int]
    crop: tuple[int, int, int, int]

    @property
    def tight(self) -> tuple[slice, slice]:
        return (slice(*self.rows), slice(*self.columns))


def _foreground_box(
    row_any: np.ndarray, column_any: np.ndarray, area: int
) -> _ForegroundBox | None:
    if int(area) <= 0:
        return None
    rows = np.flatnonzero(row_any)
    columns = np.flatnonzero(column_any)
    height, width = (int(row_any.shape[0]), int(column_any.shape[0]))
    first_row, last_row = (int(rows[0]), int(rows[-1]))
    first_column, last_column = (int(columns[0]), int(columns[-1]))
    return _ForegroundBox(
        area=int(area),
        rows=(first_row, last_row + 1),
        columns=(first_column, last_column + 1),
        crop=(
            max(0, first_row - 1),
            min(height, last_row + 2),
            max(0, first_column - 1),
            min(width, last_column + 2),
        ),
    )


def _component_metric_row(
    mask: np.ndarray, *, box: _ForegroundBox | None = None, area: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    binary = np.asarray(mask, dtype=bool)
    height, width = (int(binary.shape[0]), int(binary.shape[1]))
    if area is None:
        area = int(np.count_nonzero(binary))
        box = _foreground_box(binary.any(axis=1), binary.any(axis=0), area)
    area = int(area)
    values = np.full((8,), np.nan, dtype=np.float32)
    valid = np.zeros((8,), dtype=bool)

    values[0] = np.float32(area / float(height * width))
    valid[0] = True
    if area <= 0:
        # An empty mask has no foreground components and no holes.
        values[1] = np.float32(0)
        valid[1] = True
        values[3] = np.float32(0)
        valid[3] = True
        return values, valid
    assert box is not None and box.area == area

    # Components, holes and the external contour all lie inside the
    # foreground bounding box. Every background pixel outside that box has a
    # straight background path to the ROI edge, so the box grown by one
    # background pixel (clipped at the ROI edge) gives identical component
    # counts and sizes, hole counts and areas, and contour points.
    row_start, row_stop, column_start, column_stop = box.crop
    local = binary[row_start:row_stop, column_start:column_stop]
    labels, component_count = connected_component_labels(local)
    values[1] = np.float32(component_count)
    valid[1] = True
    hole_count, hole_fraction, _hole_area = hole_stats(local)
    values[3] = np.float32(hole_count)
    valid[3] = True

    sizes = np.bincount(labels[local].reshape(-1))
    largest_area = int(np.max(sizes[1:])) if sizes.size > 1 else 0
    values[2] = np.float32(largest_area / float(area))
    valid[2] = True
    values[4] = np.float32(hole_fraction)
    valid[4] = True

    touches_border = (
        box.rows[0] == 0
        or box.columns[0] == 0
        or box.rows[1] == height
        or box.columns[1] == width
    )
    border_count = (
        int(np.count_nonzero(binary & _roi_border_mask(height, width)))
        if touches_border
        else 0
    )
    values[6] = np.float32(border_count / float(area))
    valid[6] = True

    contour = largest_external_contour_in_crop(binary, box.crop, min_points=3)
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


def _boxed_outside_fraction(
    component: np.ndarray, body: np.ndarray, box: _ForegroundBox | None
) -> float:
    """Fraction of the component outside the body, counted in its tight box."""

    if box is None:
        return np.nan
    tight = box.tight
    return float(
        np.count_nonzero(component[tight] & ~body[tight]) / float(box.area)
    )


def _boxed_intersection_over_smaller_area(
    left: np.ndarray,
    right: np.ndarray,
    left_box: _ForegroundBox | None,
    right_box: _ForegroundBox | None,
) -> float:
    """Pair intersection over the smaller area, counted in the left tight box."""

    if left_box is None or right_box is None:
        return np.nan
    smaller = min(left_box.area, right_box.area)
    tight = left_box.tight
    return float(np.count_nonzero(left[tight] & right[tight]) / float(smaller))


def compute_subject_mask_quality_block_reference(
    masks_roi: np.ndarray,
    *,
    available_channels: np.ndarray,
    components: SubjectMaskComponentRegistry,
    policy: SubjectV1LrObservationQualityPolicy = (
        SubjectV1LrObservationQualityPolicy()
    ),
) -> SubjectMaskQualityPayload:
    """Reference QC kernel for one block (kept for equality tests).

    :func:`compute_subject_mask_quality_block` must return a bitwise-identical
    payload for every C-contiguous binary block; this implementation is the
    definition it is tested against.
    """

    if tuple(components.labels) != SUBJECT_V1_LR_COMPONENTS:
        raise ValueError(
            "The first QC profile requires canonical subject_v1_lr component order."
        )
    masks = np.asarray(masks_roi)
    available = np.asarray(available_channels)
    if masks.ndim != 4 or int(masks.shape[1]) != len(components.labels):
        raise ValueError("masks_roi must have shape (N,4,H,W).")
    # For uint8, "every value is 0 or 1" is exactly "the maximum is at most 1".
    if masks.dtype != np.dtype(np.uint8) or (masks.size and int(masks.max()) > 1):
        raise ValueError("masks_roi must contain exact binary uint8 values.")
    n_rois, n_channels = (int(masks.shape[0]), int(masks.shape[1]))
    if available.shape != (n_channels,) or available.dtype != np.dtype(bool):
        raise ValueError("available_channels must be bool[C].")

    component_values = np.full((n_rois, n_channels, 8), np.nan, dtype=np.float32)
    component_valid = np.zeros(component_values.shape, dtype=bool)
    component_flags = np.zeros((n_rois, n_channels), dtype=np.uint16)
    proposed_component_usable = np.zeros((n_rois, n_channels), dtype=bool)

    # Values are exactly 0/1 uint8 (checked above), so a bool view is exact.
    binary = np.ascontiguousarray(masks).view(bool)
    present = np.any(binary, axis=(2, 3))
    # Block-level reductions replace per-mask full-ROI passes; the per-mask
    # geometry then runs inside each mask's foreground bounding box.
    areas = np.count_nonzero(
        binary.reshape(n_rois, n_channels, int(np.prod(binary.shape[2:]))), axis=2
    )
    row_any = binary.any(axis=3)
    column_any = binary.any(axis=2)
    boxes = [
        [
            _foreground_box(
                row_any[row, channel], column_any[row, channel], areas[row, channel]
            )
            for channel in range(n_channels)
        ]
        for row in range(n_rois)
    ]
    for channel in range(n_channels):
        if not bool(available[channel]):
            component_flags[:, channel] |= np.uint16(
                COMPONENT_FLAG_SOURCE_UNAVAILABLE
            )
            continue
        for row in range(n_rois):
            metric_values, metric_valid = _component_metric_row(
                binary[row, channel],
                box=boxes[row][channel],
                area=int(areas[row, channel]),
            )
            component_values[row, channel] = metric_values
            component_valid[row, channel] = metric_valid
            if not bool(present[row, channel]):
                component_flags[row, channel] |= np.uint16(COMPONENT_FLAG_MISSING)
                continue
            proposed_component_usable[row, channel] = True
            if metric_values[1] > 1.0:
                component_flags[row, channel] |= np.uint16(
                    COMPONENT_FLAG_MULTIPLE_COMPONENTS
                )
            if metric_values[3] > 0.0:
                component_flags[row, channel] |= np.uint16(
                    COMPONENT_FLAG_HOLES_PRESENT
                )
            if metric_values[6] > 0.0:
                component_flags[row, channel] |= np.uint16(
                    COMPONENT_FLAG_TOUCHES_ROI_BORDER
                )

    indexes = {label: index for index, label in enumerate(components.labels)}
    body_index = indexes["subject_body"]
    left_index = indexes["eye_left"]
    right_index = indexes["eye_right"]
    bladder_index = indexes["swim_bladder"]
    observation_values = np.full((n_rois, 7), np.nan, dtype=np.float32)
    observation_valid = np.zeros(observation_values.shape, dtype=bool)
    observation_flags = np.zeros((n_rois,), dtype=np.uint16)

    required_available = available[
        [body_index, left_index, right_index, bladder_index]
    ]
    for row in range(n_rois):
        required_present = present[
            row, [body_index, left_index, right_index, bladder_index]
        ] & required_available
        observation_values[row, 0] = np.float32(
            np.count_nonzero(required_present) / 4.0
        )
        observation_valid[row, 0] = True
        if not bool(np.all(required_present)):
            observation_flags[row] |= np.uint16(
                OBSERVATION_FLAG_MISSING_REQUIRED_COMPONENT
            )

        body = binary[row, body_index]
        left = binary[row, left_index]
        right = binary[row, right_index]
        bladder = binary[row, bladder_index]
        row_boxes = boxes[row]
        body_box = row_boxes[body_index]
        left_box = row_boxes[left_index]
        right_box = row_boxes[right_index]
        bladder_box = row_boxes[bladder_index]
        del body_box  # Body area is not a denominator of any relation.
        relation_values = (
            _boxed_outside_fraction(left, body, left_box),
            _boxed_outside_fraction(right, body, right_box),
            _boxed_outside_fraction(bladder, body, bladder_box),
            _boxed_intersection_over_smaller_area(left, right, left_box, right_box),
            _boxed_intersection_over_smaller_area(
                left, bladder, left_box, bladder_box
            ),
            _boxed_intersection_over_smaller_area(
                right, bladder, right_box, bladder_box
            ),
        )
        relation_availability = (
            available[body_index] and available[left_index],
            available[body_index] and available[right_index],
            available[body_index] and available[bladder_index],
            available[left_index] and available[right_index],
            available[left_index] and available[bladder_index],
            available[right_index] and available[bladder_index],
        )
        for metric_offset, (value, relation_available) in enumerate(
            zip(relation_values, relation_availability, strict=True), start=1
        ):
            if relation_available and np.isfinite(value):
                observation_values[row, metric_offset] = np.float32(value)
                observation_valid[row, metric_offset] = True

        outside_flags = (
            OBSERVATION_FLAG_EYE_LEFT_OUTSIDE_BODY,
            OBSERVATION_FLAG_EYE_RIGHT_OUTSIDE_BODY,
            OBSERVATION_FLAG_SWIM_BLADDER_OUTSIDE_BODY,
        )
        overlap_flags = (
            OBSERVATION_FLAG_EYE_PAIR_OVERLAP,
            OBSERVATION_FLAG_EYE_LEFT_SWIM_BLADDER_OVERLAP,
            OBSERVATION_FLAG_EYE_RIGHT_SWIM_BLADDER_OVERLAP,
        )
        for metric_offset, flag in enumerate(outside_flags, start=1):
            if (
                observation_valid[row, metric_offset]
                and observation_values[row, metric_offset]
                > policy.maximum_outside_body_fraction
            ):
                observation_flags[row] |= np.uint16(flag)
        for metric_offset, flag in enumerate(overlap_flags, start=4):
            if (
                observation_valid[row, metric_offset]
                and observation_values[row, metric_offset]
                > policy.maximum_exclusive_pair_overlap_fraction
            ):
                observation_flags[row] |= np.uint16(flag)

    return SubjectMaskQualityPayload(
        component_metric_values=component_values,
        component_metric_valid=component_valid,
        observation_metric_values=observation_values,
        observation_metric_valid=observation_valid,
        component_quality_flags=component_flags,
        observation_quality_flags=observation_flags,
        proposed_component_usable=proposed_component_usable,
        proposed_observation_usable=observation_flags == 0,
    )


_FAST_PI = float(np.pi)


_FAST_HIGH_BITS = np.uint64(0xFEFEFEFEFEFEFEFE)


def _fast_block_extent(masks: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Return (non_binary, present[N,C], y_min[N,C], y_max_excl[N,C]).

    One pass ORs the 8-byte words of every image row.  Byte lanes never mix in
    an OR, so a lane with any bit above bit 0 set exists iff some byte > 1: the
    exact binary check.  The same row ORs give presence and the row extent;
    the column extent is taken per mask from its row strip.
    """

    n, c, h, w = masks.shape
    if masks.flags.c_contiguous and w % 8 == 0 and n * c * h * w > 0:
        row_or = np.bitwise_or.reduce(masks.view(np.uint64), axis=3)  # (n, c, h)
        non_binary = bool(np.any(row_or & _FAST_HIGH_BITS))
    else:  # generic fallback, same result
        row_or = np.bitwise_or.reduce(masks, axis=3) if w else np.zeros((n, c, h), np.uint8)
        non_binary = bool(np.any(row_or > 1))
    row_any = row_or != 0
    present = row_any.any(axis=2)
    if h:
        y_min = np.argmax(row_any, axis=2)
        y_max = h - np.argmax(row_any[:, :, ::-1], axis=2)
    else:
        y_min = y_max = np.zeros((n, c), np.int64)
    return non_binary, present, y_min, y_max


def _fast_border_count(mask: np.ndarray) -> int:
    h, w = mask.shape
    if h <= 2 or w <= 2:
        border = np.zeros(mask.shape, dtype=bool)
        border[0, :] = True
        border[-1, :] = True
        border[:, 0] = True
        border[:, -1] = True
        return int(np.count_nonzero(mask.astype(bool, copy=False) & border))
    return int(
        np.count_nonzero(mask[0, :])
        + np.count_nonzero(mask[h - 1, :])
        + np.count_nonzero(mask[1 : h - 1, 0])
        + np.count_nonzero(mask[1 : h - 1, w - 1])
    )


def _fast_largest_external_contour_for_metrics(pad: np.ndarray) -> np.ndarray | None:
    """Contour (float32, Nx1x2) whose area/hull/perimeter equal the reference's.

    The reference canonicalizes every external contour, then picks the largest
    area with a lexicographic tie-break.  Area, convex-hull area and the
    CHAIN_APPROX_NONE perimeter do not depend on start vertex or winding:
    shoelace terms are exact integers in double, hull area is a property of the
    point set, and every arcLength term is 0, 1 or float32(sqrt 2), whose
    partial sums are exact in double (<= ~44 significant bits), so summation
    order cannot change the result.  The fast path is therefore used only when
    the largest area is unique and every step is an 8-neighbour step; any
    other case defers to the reference implementation.
    """

    contours, _ = cv2.findContours(pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    if len(contours) == 1:
        chosen = contours[0]
    else:
        areas = [abs(cv2.contourArea(c)) for c in contours]
        largest = max(areas)
        winners = [i for i, a in enumerate(areas) if a == largest]
        if len(winners) != 1:
            return _fast_reference_contour(pad)
        chosen = contours[winners[0]]
    points = chosen.reshape(-1, 2)
    if int(points.shape[0]) < 3:  # canonicalization can only remove points
        return None
    steps = np.abs(points[1:] - points[:-1])
    closing = np.abs(points[0] - points[-1])
    # Point count canonicalize_closed_contour keeps: drop consecutive repeats,
    # then a closing repeat of the first point.
    kept = 1 + int(np.count_nonzero(steps.any(axis=1)))
    if kept > 1 and not bool(closing.any()):
        kept -= 1
    if kept < 3:
        return None
    if int(steps.max()) > 1 or int(closing.max()) > 1:
        return _fast_reference_contour(pad)
    return points.astype(np.float32).reshape(-1, 1, 2)


def _fast_reference_contour(pad: np.ndarray) -> np.ndarray | None:
    contour = extract_largest_external_contour(pad, min_points=3)
    return None if contour is None else contour.reshape(-1, 1, 2)


def _fast_present_component_metrics(
    mask: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    values: np.ndarray,
    valid: np.ndarray,
) -> int:
    """Fill metric slots for one non-empty mask; return its foreground area."""

    height, width = int(mask.shape[0]), int(mask.shape[1])
    crop = mask[y0:y1, x0:x1]
    ch, cw = y1 - y0, x1 - x0
    pad = np.zeros((ch + 2, cw + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = crop
    area = int(np.count_nonzero(crop))

    values[0] = np.float32(area / float(height * width))
    valid[0] = True

    n_labels, labels = cv2.connectedComponents(pad, connectivity=8)
    component_count = int(n_labels - 1)
    values[1] = np.float32(component_count)
    valid[1] = True
    if component_count == 1:
        largest_area = area
    else:
        sizes = np.bincount(labels[pad != 0].reshape(-1))
        largest_area = int(np.max(sizes[1:])) if sizes.size > 1 else 0

    # Holes: 4-connected flood of the outside background (reference: hole_mask).
    flood = pad * np.uint8(2)
    filled = int(cv2.floodFill(flood, None, (0, 0), 1)[0])
    hole_area = (ch + 2) * (cw + 2) - area - filled
    if hole_area == 0:
        hole_count, hole_fraction = 0, 0.0
    else:
        holes = (flood == 0).astype(np.uint8)
        hole_count = int(cv2.connectedComponents(holes, connectivity=8)[0] - 1)
        denom = max(1, area + hole_area)
        hole_fraction = float(hole_area / denom)
    values[3] = np.float32(hole_count)
    valid[3] = True

    values[2] = np.float32(largest_area / float(area))
    valid[2] = True
    values[4] = np.float32(hole_fraction)
    valid[4] = True

    if y0 == 0 or x0 == 0 or y1 == height or x1 == width:
        border_count = _fast_border_count(mask)
    else:
        border_count = 0
    values[6] = np.float32(border_count / float(area))
    valid[6] = True

    contour_cv = _fast_largest_external_contour_for_metrics(pad)
    if contour_cv is not None:
        contour_area = float(abs(cv2.contourArea(contour_cv)))
        hull = cv2.convexHull(contour_cv)
        hull_area = float(abs(cv2.contourArea(hull)))
        perimeter = float(cv2.arcLength(contour_cv, True))
        if contour_area > 0.0 and hull_area > 0.0:
            values[5] = np.float32(contour_area / hull_area)
            valid[5] = True
        if contour_area > 0.0 and perimeter > 0.0:
            values[7] = np.float32((perimeter * perimeter) / (4.0 * _FAST_PI * contour_area))
            valid[7] = True
    return area


def _fast_overlap_count(a: np.ndarray, box_a, b: np.ndarray, box_b) -> int:
    y0 = max(box_a[0], box_b[0])
    y1 = min(box_a[1], box_b[1])
    x0 = max(box_a[2], box_b[2])
    x1 = min(box_a[3], box_b[3])
    if y0 >= y1 or x0 >= x1:
        return 0
    return int(np.count_nonzero(a[y0:y1, x0:x1] & b[y0:y1, x0:x1]))


def compute_subject_mask_quality_block(
    masks_roi: np.ndarray,
    *,
    available_channels: np.ndarray,
    components: SubjectMaskComponentRegistry,
    policy: SubjectV1LrObservationQualityPolicy = (
        SubjectV1LrObservationQualityPolicy()
    ),
) -> SubjectMaskQualityPayload:
    """Compute QC values for one bounded, contiguous source-row block.

    Mechanics only differ from :func:`compute_subject_mask_quality_block_reference`
    (performance optimization; every payload array is bitwise identical):

    * one OR-reduction over the block's 8-byte words gives the exact binary
      check (a byte lane has a bit above bit 0 iff some byte exceeds 1),
      per-mask presence and row extent;
    * empty masks are filled vectorially;
    * every OpenCV call runs on the mask's bounding box plus a one-pixel zero
      ring (the same outside background the reference pads in); all metrics
      are translation invariant;
    * hole area comes from floodFill's filled-pixel count; hole labelling runs
      only when a hole exists;
    * the ROI-border fraction is evaluated only when the box touches the ROI
      edge (otherwise it is exactly 0);
    * the contour fast path is used only when the largest area is unique and
      every step is an 8-neighbour step, otherwise it defers to
      ``extract_largest_external_contour`` exactly as the reference does;
    * relations count intersections only on the overlap of the two boxes.

    A Fortran-ordered block, which the reference refuses with ``cv2.error``,
    is accepted here; production passes C-contiguous decoded blocks.
    """

    if tuple(components.labels) != SUBJECT_V1_LR_COMPONENTS:
        raise ValueError(
            "The first QC profile requires canonical subject_v1_lr component order."
        )
    masks = np.asarray(masks_roi)
    available = np.asarray(available_channels)
    if masks.ndim != 4 or int(masks.shape[1]) != len(components.labels):
        raise ValueError("masks_roi must have shape (N,4,H,W).")
    if masks.dtype != np.dtype(np.uint8):
        raise ValueError("masks_roi must contain exact binary uint8 values.")
    non_binary, present, y_min, y_max = _fast_block_extent(masks)
    if non_binary:
        raise ValueError("masks_roi must contain exact binary uint8 values.")
    n_rois, n_channels = (int(masks.shape[0]), int(masks.shape[1]))
    if available.shape != (n_channels,) or available.dtype != np.dtype(bool):
        raise ValueError("available_channels must be bool[C].")

    component_values = np.full((n_rois, n_channels, 8), np.nan, dtype=np.float32)
    component_valid = np.zeros(component_values.shape, dtype=bool)
    component_flags = np.zeros((n_rois, n_channels), dtype=np.uint16)
    area = np.zeros((n_rois, n_channels), dtype=np.int64)
    boxes = np.zeros((n_rois, n_channels, 4), dtype=np.int64)  # y0, y1, x0, x1

    for channel in range(n_channels):
        if not bool(available[channel]):
            component_flags[:, channel] |= np.uint16(COMPONENT_FLAG_SOURCE_UNAVAILABLE)
            continue
        empty = ~present[:, channel]
        # Reference values for an empty mask: fraction 0, count 0, holes 0.
        component_values[empty, channel, 0] = np.float32(0.0)
        component_values[empty, channel, 1] = np.float32(0.0)
        component_values[empty, channel, 3] = np.float32(0.0)
        component_valid[empty, channel, 0] = True
        component_valid[empty, channel, 1] = True
        component_valid[empty, channel, 3] = True
        component_flags[empty, channel] |= np.uint16(COMPONENT_FLAG_MISSING)
        for row in np.flatnonzero(present[:, channel]):
            vals = component_values[row, channel]
            ok = component_valid[row, channel]
            mask = masks[row, channel]
            y0, y1 = int(y_min[row, channel]), int(y_max[row, channel])
            x0, _y, cw, _h = cv2.boundingRect(np.ascontiguousarray(mask[y0:y1]))
            x1 = x0 + cw
            area[row, channel] = _fast_present_component_metrics(
                mask, y0, y1, x0, x1, vals, ok
            )
            boxes[row, channel] = (y0, y1, x0, x1)
    usable_rows = present & available[np.newaxis, :]
    proposed_component_usable = usable_rows.copy()
    cv = component_values
    component_flags[usable_rows & (cv[:, :, 1] > 1.0)] |= np.uint16(COMPONENT_FLAG_MULTIPLE_COMPONENTS)
    component_flags[usable_rows & (cv[:, :, 3] > 0.0)] |= np.uint16(COMPONENT_FLAG_HOLES_PRESENT)
    component_flags[usable_rows & (cv[:, :, 6] > 0.0)] |= np.uint16(COMPONENT_FLAG_TOUCHES_ROI_BORDER)

    indexes = {label: index for index, label in enumerate(components.labels)}
    b_i = indexes["subject_body"]
    l_i = indexes["eye_left"]
    r_i = indexes["eye_right"]
    s_i = indexes["swim_bladder"]
    order = [b_i, l_i, r_i, s_i]
    observation_values = np.full((n_rois, 7), np.nan, dtype=np.float32)
    observation_valid = np.zeros(observation_values.shape, dtype=bool)
    observation_flags = np.zeros((n_rois,), dtype=np.uint16)

    required_present = present[:, order] & available[order][np.newaxis, :]
    observation_values[:, 0] = (
        np.count_nonzero(required_present, axis=1) / 4.0
    ).astype(np.float32)
    observation_valid[:, 0] = True
    observation_flags[~np.all(required_present, axis=1)] |= np.uint16(
        OBSERVATION_FLAG_MISSING_REQUIRED_COMPONENT
    )

    outside_pairs = (  # (metric offset, organ, flag)
        (1, l_i, OBSERVATION_FLAG_EYE_LEFT_OUTSIDE_BODY),
        (2, r_i, OBSERVATION_FLAG_EYE_RIGHT_OUTSIDE_BODY),
        (3, s_i, OBSERVATION_FLAG_SWIM_BLADDER_OUTSIDE_BODY),
    )
    overlap_pairs = (
        (4, l_i, r_i, OBSERVATION_FLAG_EYE_PAIR_OVERLAP),
        (5, l_i, s_i, OBSERVATION_FLAG_EYE_LEFT_SWIM_BLADDER_OVERLAP),
        (6, r_i, s_i, OBSERVATION_FLAG_EYE_RIGHT_SWIM_BLADDER_OVERLAP),
    )
    for offset, organ, flag in outside_pairs:
        if not (bool(available[b_i]) and bool(available[organ])):
            continue
        for row in np.flatnonzero(present[:, organ]):
            organ_area = int(area[row, organ])
            inside = (
                _fast_overlap_count(masks[row, organ], boxes[row, organ], masks[row, b_i], boxes[row, b_i])
                if present[row, b_i]
                else 0
            )
            value = float((organ_area - inside) / float(organ_area))
            observation_values[row, offset] = np.float32(value)
            observation_valid[row, offset] = True
            if np.float32(value) > policy.maximum_outside_body_fraction:
                observation_flags[row] |= np.uint16(flag)
    for offset, first, second, flag in overlap_pairs:
        if not (bool(available[first]) and bool(available[second])):
            continue
        for row in np.flatnonzero(present[:, first] & present[:, second]):
            smaller = min(int(area[row, first]), int(area[row, second]))
            both = _fast_overlap_count(
                masks[row, first], boxes[row, first], masks[row, second], boxes[row, second]
            )
            value = float(both / float(smaller))
            observation_values[row, offset] = np.float32(value)
            observation_valid[row, offset] = True
            if np.float32(value) > policy.maximum_exclusive_pair_overlap_fraction:
                observation_flags[row] |= np.uint16(flag)

    return SubjectMaskQualityPayload(
        component_metric_values=component_values,
        component_metric_valid=component_valid,
        observation_metric_values=observation_values,
        observation_metric_valid=observation_valid,
        component_quality_flags=component_flags,
        observation_quality_flags=observation_flags,
        proposed_component_usable=proposed_component_usable,
        proposed_observation_usable=observation_flags == 0,
    )


def prepare_in_memory_observation_local_subject_mask_quality(
    source_mask_arrays: Mapping[str, Any],
    *,
    n_frames: int,
    components: SubjectMaskComponentRegistry,
    source: SubjectMaskQualitySourceReference,
    policy: SubjectV1LrObservationQualityPolicy = (
        SubjectV1LrObservationQualityPolicy()
    ),
) -> PreparedSubjectMaskQualitySnapshot:
    """Derive one small complete QC snapshot from already materialized masks.

    This is the deterministic reference kernel and fixture path. It refuses a
    lazy/persisted dense array so callers cannot accidentally materialize a
    full-duration mask run. The future publication writer must invoke the same
    policy over bounded, whole-output-shard row blocks.
    """

    if tuple(components.labels) != SUBJECT_V1_LR_COMPONENTS:
        raise ValueError(
            "The first QC profile requires canonical subject_v1_lr component order."
        )
    required_paths = {
        "masks_roi",
        "instance_key",
        "source_acquisition_frame_index",
        "available_channels",
    }
    if not required_paths <= set(source_mask_arrays):
        missing = sorted(required_paths - set(source_mask_arrays))
        raise ValueError(f"Source mask evidence is missing arrays: {missing!r}.")

    if not isinstance(source_mask_arrays["masks_roi"], np.ndarray):
        raise TypeError(
            "The in-memory QC reference producer requires a NumPy masks_roi; "
            "the persisted writer must stream bounded row blocks."
        )
    masks = source_mask_arrays["masks_roi"]
    keys = _array_values(source_mask_arrays["instance_key"])
    frames = _array_values(source_mask_arrays["source_acquisition_frame_index"])
    available = _array_values(source_mask_arrays["available_channels"])
    if masks.ndim != 4 or int(masks.shape[1]) != len(components.labels):
        raise ValueError("masks_roi must have shape (N,4,H,W).")
    if masks.dtype != np.dtype(np.uint8) or np.any((masks != 0) & (masks != 1)):
        raise ValueError("masks_roi must contain exact binary uint8 values.")
    n_rois, n_channels, height, width = (int(value) for value in masks.shape)
    if keys.shape != (n_rois,) or keys.dtype != np.dtype(np.uint64):
        raise ValueError("instance_key must be uint64[N].")
    if frames.shape != (n_rois,) or frames.dtype != np.dtype(np.int64):
        raise ValueError("source_acquisition_frame_index must be int64[N].")
    if available.shape != (n_channels,) or available.dtype != np.dtype(bool):
        raise ValueError("available_channels must be bool[C].")
    if source.component_registry_digest != canonical_json_sha256(
        components.as_manifest()
    ):
        raise ValueError(
            "Source component-registry digest differs from the declared registry."
        )
    offsets = derive_subject_mask_frame_row_offsets(frames, n_frames=int(n_frames))

    profile = quality_profile_for_policy(policy)
    dimensions = SubjectMaskQualityDimensions(
        n_frames=int(n_frames),
        n_rois=n_rois,
        n_channels=n_channels,
        roi_height=height,
        roi_width=width,
        n_component_metrics=len(profile.component_metrics),
        n_observation_metrics=len(profile.observation_metrics),
    )
    payload = compute_subject_mask_quality_block(
        masks,
        available_channels=available,
        components=components,
        policy=policy,
    )

    arrays = {
        "instance_key": keys.copy(),
        "source_mask_row_ids": np.arange(n_rois, dtype=np.int64),
        "source_acquisition_frame_index": frames.copy(),
        "frame_row_offsets": offsets,
        **payload.as_arrays(),
    }
    source_evidence = {
        "instance_key": keys.copy(),
        "source_acquisition_frame_index": frames.copy(),
        "available_channels": available.copy(),
    }
    SUBJECT_MASK_QUALITY_SCHEMA_V1.require(
        arrays,
        dimensions=dimensions,
        components=components,
        profile=profile,
        source_mask_arrays=source_evidence,
    )
    return PreparedSubjectMaskQualitySnapshot(
        dimensions=dimensions,
        profile=profile,
        policy=policy,
        source=source,
        components=components,
        arrays=arrays,
        source_arrays=source_evidence,
    )


__all__ = [
    "COMPONENT_FLAG_HOLES_PRESENT",
    "COMPONENT_FLAG_MISSING",
    "COMPONENT_FLAG_MULTIPLE_COMPONENTS",
    "COMPONENT_FLAG_SOURCE_UNAVAILABLE",
    "COMPONENT_FLAG_TOUCHES_ROI_BORDER",
    "OBSERVATION_FLAG_EYE_LEFT_OUTSIDE_BODY",
    "OBSERVATION_FLAG_EYE_LEFT_SWIM_BLADDER_OVERLAP",
    "OBSERVATION_FLAG_EYE_PAIR_OVERLAP",
    "OBSERVATION_FLAG_EYE_RIGHT_OUTSIDE_BODY",
    "OBSERVATION_FLAG_EYE_RIGHT_SWIM_BLADDER_OVERLAP",
    "OBSERVATION_FLAG_MISSING_REQUIRED_COMPONENT",
    "OBSERVATION_FLAG_SWIM_BLADDER_OUTSIDE_BODY",
    "PreparedSubjectMaskQualitySnapshot",
    "SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID",
    "SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION",
    "SUBJECT_V1_LR_COMPONENTS",
    "SUBJECT_V1_LR_QUALITY_PROFILE_ID",
    "SUBJECT_V1_LR_QUALITY_PROFILE_VERSION",
    "SubjectV1LrObservationQualityPolicy",
    "SubjectMaskQualityPayload",
    "compute_subject_mask_quality_block",
    "compute_subject_mask_quality_block_reference",
    "prepare_in_memory_observation_local_subject_mask_quality",
    "quality_profile_for_policy",
]
