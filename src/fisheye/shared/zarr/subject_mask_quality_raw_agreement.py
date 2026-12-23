"""Raw-agreement quality recipe: compare stored eyes with raw network blobs.

The existing ``subject_v1_lr_observation_local`` profile inspects each stored
refined mask on its own.  It cannot see the defect where the network predicted
two eye blobs but the stored ``eye_left``/``eye_right`` pair is one blob cut in
two, with the other blob left unlabelled, nor the fused pair where the
network drew both eyes as one blob and the finalizer's midline split stored
its two halves as ``eye_left`` and ``eye_right``.  This recipe keeps every
existing metric and flag (it calls the existing kernel unchanged) and appends
same-row comparisons against the raw ``eyes_union`` foreground.  Both stored
eyes labelling one raw blob (``eye_pair_shares_raw_blob``) proposes both eyes
and the observation unusable, whether or not another raw blob is left
unlabelled.

The raw foreground is an explicit extra input: the decoded raw probability
binarised at the sealed threshold (``probability >= threshold``) with no
cleanup, so the comparison does not inherit the finalizer's own behaviour.
Nothing here reads a run; the persisted quality grammar does not yet bind a
raw source, so the persisted producers refuse this recipe.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from fisheye.shared.mask_geometry import connected_component_labels
from fisheye.shared.mask_probability_encoding import decode_probability_values
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
    SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION,
    SUBJECT_V1_LR_COMPONENTS,
    SubjectMaskQualityPayload,
    SubjectV1LrObservationQualityPolicy,
    compute_subject_mask_quality_block,
    quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SubjectMaskQualityMetricDefinition,
    SubjectMaskQualityProfile,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry

# Provisional name, not yet confirmed by the owner.  Rename here only.
SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID = (
    "subject_v1_lr_raw_agreement_observation_local"
)
SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_VERSION = 1
RAW_EYES_UNION_FOREGROUND_INPUT = "raw_eyes_union_foreground"
RAW_EYES_UNION_CHANNEL = "eyes_union"

# Borrowed, NOT calibrated for this use.  Equal to
# fisheye.shared.mask_geometry.DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS (the
# fewest pixels an eye ellipse is fitted to).
DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_AREA_PX = 13
# Borrowed, NOT calibrated for this use.  Equal to
# fisheye.refinement.subject_eye_assignment.DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO.
DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_FRACTION_OF_LARGEST = 0.30
# Borrowed, NOT calibrated: the same 0.30 pair-area ratio.
DEFAULT_MINIMUM_EYE_PAIR_AREA_RATIO = 0.30
# Designed here, NOT calibrated: a stored eye labels the raw blob holding at
# least this share of its pixels (unedited eyes are all-or-nothing).
DEFAULT_LABEL_PRIMARY_BLOB_MINIMUM_SHARE = 0.5
# Designed here, NOT calibrated: a disc cut in half gives about 0.60 and two
# separate discs at least 1.0; elongated eyes side by side about 0.7.
DEFAULT_MINIMUM_EYE_PAIR_SEPARATION_OVER_EQUIVALENT_DIAMETER = 0.70
# Exact, like the existing relation tolerances: unedited stored eyes are a
# subset of the raw foreground.
DEFAULT_MAXIMUM_STORED_OUTSIDE_RAW_SOURCE_FRACTION = 0.0
# Owner decision, NOT calibrated: a stored eye keeping less than this share of
# its primary raw blob is flagged (recorded only).  Old-split recordings put
# 7-13% of rows under it; the corrected split none.
DEFAULT_SHAVED_EYE_RECORDED_KEPT_FRACTION = 0.98
# Owner decision, NOT calibrated: keeping less than this share proposes the
# eye (and the observation) unusable.
DEFAULT_SHAVED_EYE_UNUSABLE_KEPT_FRACTION = 0.90

_N_BASE_COMPONENT_METRICS = 8
_N_BASE_OBSERVATION_METRICS = 7

# Component flags appended after the existing five bits (1..16).
COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE = 32
COMPONENT_FLAG_RAW_SOURCE_COMPONENT_UNAVAILABLE = 64
COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION = 128
COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION = 256

# Observation flags appended after the existing seven bits (1..64).
OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB = 128
OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB = 256
OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED = 512
OBSERVATION_FLAG_EYE_PAIR_SEPARATION_BELOW_MINIMUM = 1024
OBSERVATION_FLAG_EYE_PAIR_AREA_IMBALANCE = 2048
OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION = 4096

_APPENDED_COMPONENT_FLAGS = {
    COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE: "stored_outside_raw_source",
    COMPONENT_FLAG_RAW_SOURCE_COMPONENT_UNAVAILABLE: (
        "raw_source_component_unavailable"
    ),
    COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION: (
        "kept_primary_raw_blob_below_recorded_fraction"
    ),
    COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION: (
        "kept_primary_raw_blob_below_unusable_fraction"
    ),
}
_APPENDED_OBSERVATION_FLAGS = {
    OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB: (
        "eye_pair_on_one_raw_blob_with_unlabelled_raw_blob"
    ),
    OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB: "eye_pair_shares_raw_blob",
    OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED: (
        "sizeable_raw_eye_blob_unlabelled"
    ),
    OBSERVATION_FLAG_EYE_PAIR_SEPARATION_BELOW_MINIMUM: (
        "eye_pair_separation_below_minimum"
    ),
    OBSERVATION_FLAG_EYE_PAIR_AREA_IMBALANCE: "eye_pair_area_imbalance",
    OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION: (
        "eye_kept_primary_raw_blob_below_unusable_fraction"
    ),
}
_EXISTING_OBSERVATION_UNUSABLE_FLAGS = (
    "missing_required_component",
    "eye_left_outside_subject_body",
    "eye_right_outside_subject_body",
    "swim_bladder_outside_subject_body",
    "eye_pair_overlap",
    "eye_left_swim_bladder_overlap",
    "eye_right_swim_bladder_overlap",
)
_EXISTING_OBSERVATION_UNUSABLE_MASK = 1 | 2 | 4 | 8 | 16 | 32 | 64
_EYE_COMPONENTS = ("eye_left", "eye_right")


def _fraction(name: str, value: float) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or not (0.0 <= resolved <= 1.0):
        raise ValueError(f"{name} must be finite in [0, 1].")
    return resolved


@dataclass(frozen=True)
class SubjectV1LrRawAgreementQualityPolicy:
    """Digest-bound thresholds for the raw-agreement recipe.

    ``base_policy`` is the unchanged existing policy; its tolerances drive the
    existing eight component and seven observation metrics and flags.
    """

    base_policy: SubjectV1LrObservationQualityPolicy = (
        SubjectV1LrObservationQualityPolicy()
    )
    raw_eye_sizeable_blob_minimum_area_px: int = (
        DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_AREA_PX
    )
    raw_eye_sizeable_blob_minimum_fraction_of_largest: float = (
        DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_FRACTION_OF_LARGEST
    )
    label_primary_blob_minimum_share: float = DEFAULT_LABEL_PRIMARY_BLOB_MINIMUM_SHARE
    maximum_stored_outside_raw_source_fraction: float = (
        DEFAULT_MAXIMUM_STORED_OUTSIDE_RAW_SOURCE_FRACTION
    )
    minimum_eye_pair_separation_over_equivalent_diameter: float = (
        DEFAULT_MINIMUM_EYE_PAIR_SEPARATION_OVER_EQUIVALENT_DIAMETER
    )
    minimum_eye_pair_area_ratio: float = DEFAULT_MINIMUM_EYE_PAIR_AREA_RATIO
    shaved_eye_recorded_kept_fraction: float = (
        DEFAULT_SHAVED_EYE_RECORDED_KEPT_FRACTION
    )
    shaved_eye_unusable_kept_fraction: float = (
        DEFAULT_SHAVED_EYE_UNUSABLE_KEPT_FRACTION
    )
    policy_version: int = SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.base_policy) is not SubjectV1LrObservationQualityPolicy:
            raise TypeError("base_policy must be the existing subject_v1_lr policy.")
        area = self.raw_eye_sizeable_blob_minimum_area_px
        if type(area) is not int or area <= 0:
            raise ValueError(
                "raw_eye_sizeable_blob_minimum_area_px must be a positive integer."
            )
        for name in (
            "raw_eye_sizeable_blob_minimum_fraction_of_largest",
            "maximum_stored_outside_raw_source_fraction",
            "minimum_eye_pair_area_ratio",
        ):
            object.__setattr__(self, name, _fraction(name, getattr(self, name)))
        share = float(self.label_primary_blob_minimum_share)
        if not math.isfinite(share) or not (0.0 < share <= 1.0):
            raise ValueError("label_primary_blob_minimum_share must be in (0, 1].")
        object.__setattr__(self, "label_primary_blob_minimum_share", share)
        separation = float(self.minimum_eye_pair_separation_over_equivalent_diameter)
        if not math.isfinite(separation) or separation < 0.0:
            raise ValueError(
                "minimum_eye_pair_separation_over_equivalent_diameter must be "
                "finite and nonnegative."
            )
        object.__setattr__(
            self, "minimum_eye_pair_separation_over_equivalent_diameter", separation
        )
        recorded = float(self.shaved_eye_recorded_kept_fraction)
        unusable = float(self.shaved_eye_unusable_kept_fraction)
        if not (
            math.isfinite(recorded)
            and math.isfinite(unusable)
            and 0.0 < unusable <= recorded <= 1.0
        ):
            raise ValueError(
                "shaved-eye kept fractions must satisfy "
                "0 < shaved_eye_unusable_kept_fraction <= "
                "shaved_eye_recorded_kept_fraction <= 1."
            )
        object.__setattr__(self, "shaved_eye_recorded_kept_fraction", recorded)
        object.__setattr__(self, "shaved_eye_unusable_kept_fraction", unusable)
        if type(self.policy_version) is not int or self.policy_version <= 0:
            raise ValueError("policy_version must be a positive exact integer.")

    def payload(self) -> dict[str, object]:
        return {
            "schema_id": SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
            "schema_version": self.policy_version,
            "policy_id": SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID,
            "base_policy": self.base_policy.as_manifest(),
            "required_components": list(SUBJECT_V1_LR_COMPONENTS),
            "raw_eye_source": {
                "input": RAW_EYES_UNION_FOREGROUND_INPUT,
                "raw_channel": RAW_EYES_UNION_CHANNEL,
                "compared_components": list(_EYE_COMPONENTS),
                "decoding": "sealed_probability_encoding",
                "binarisation": "decoded_probability_greater_equal_sealed_threshold",
                "threshold_source": "sealed_raw_member_threshold",
                "cleanup": "none",
                "connectivity": 8,
                "row_alignment": "same_source_row",
            },
            "raw_eye_sizeable_blob_rule": (
                "area_px_ge_max_minimum_area_px_and_fraction_of_row_largest_blob"
            ),
            "raw_eye_sizeable_blob_minimum_area_px": (
                self.raw_eye_sizeable_blob_minimum_area_px
            ),
            "raw_eye_sizeable_blob_minimum_fraction_of_largest": (
                self.raw_eye_sizeable_blob_minimum_fraction_of_largest
            ),
            "label_rule": (
                "stored_eye_labels_raw_blob_holding_most_of_its_pixels_"
                "ties_to_lowest_label_when_share_ge_minimum"
            ),
            "label_primary_blob_minimum_share": self.label_primary_blob_minimum_share,
            "maximum_stored_outside_raw_source_fraction": (
                self.maximum_stored_outside_raw_source_fraction
            ),
            "minimum_eye_pair_separation_over_equivalent_diameter": (
                self.minimum_eye_pair_separation_over_equivalent_diameter
            ),
            "minimum_eye_pair_area_ratio": self.minimum_eye_pair_area_ratio,
            "shaved_eye_kept_fraction_rule": (
                "stored_eye_pixels_inside_primary_raw_blob_over_primary_raw_blob_"
                "area_flag_when_strictly_less_than_threshold_compared_in_float64"
            ),
            "shaved_eye_recorded_kept_fraction": (
                self.shaved_eye_recorded_kept_fraction
            ),
            "shaved_eye_unusable_kept_fraction": (
                self.shaved_eye_unusable_kept_fraction
            ),
            "shaved_eye_shared_primary_blob_rule": (
                "not_evaluated_for_either_eye_when_both_stored_eyes_label_the_"
                "same_primary_raw_blob_which_is_unusable_by_eye_pair_shares_raw_blob"
            ),
            "eye_pair_shares_raw_blob_rule": (
                "both_stored_eyes_label_the_same_raw_blob_under_label_rule_"
                "proposes_both_eyes_and_the_observation_unusable"
            ),
            "uncalibrated_thresholds": [
                "raw_eye_sizeable_blob_minimum_area_px",
                "raw_eye_sizeable_blob_minimum_fraction_of_largest",
                "label_primary_blob_minimum_share",
                "minimum_eye_pair_separation_over_equivalent_diameter",
                "minimum_eye_pair_area_ratio",
                "shaved_eye_recorded_kept_fraction",
                "shaved_eye_unusable_kept_fraction",
            ],
            "component_proposal_unusable_flags": [
                "source_component_unavailable",
                "missing_component",
                "kept_primary_raw_blob_below_unusable_fraction",
            ],
            "component_proposal_unusable_observation_flags": {
                eye: [
                    "eye_pair_on_one_raw_blob_with_unlabelled_raw_blob",
                    "eye_pair_shares_raw_blob",
                ]
                for eye in _EYE_COMPONENTS
            },
            "observation_proposal_unusable_flags": [
                *_EXISTING_OBSERVATION_UNUSABLE_FLAGS,
                "eye_pair_on_one_raw_blob_with_unlabelled_raw_blob",
                "eye_pair_shares_raw_blob",
                "eye_kept_primary_raw_blob_below_unusable_fraction",
            ],
            "recorded_only_flags": [
                "multiple_components",
                "holes_present",
                "touches_roi_border",
                "stored_outside_raw_source",
                "raw_source_component_unavailable",
                "kept_primary_raw_blob_below_recorded_fraction",
                "sizeable_raw_eye_blob_unlabelled",
                "eye_pair_separation_below_minimum",
                "eye_pair_area_imbalance",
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


_APPENDED_COMPONENT_METRICS = (
    SubjectMaskQualityMetricDefinition(
        metric_id="raw_source_sizeable_blob_count_8",
        metric_version=1,
        units="count",
        higher_is_worse=None,
        description=(
            "Sizeable 8-connected blobs in the row's raw source foreground for "
            "this component (raw eyes_union for eye_left and eye_right); "
            "invalid for components without a bound raw source."
        ),
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="stored_fraction_inside_raw_source",
        metric_version=1,
        units="fraction",
        higher_is_worse=False,
        description=(
            "Stored component pixels inside the raw source foreground divided "
            "by stored component area."
        ),
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="stored_area_over_primary_raw_blob_area",
        metric_version=1,
        units="ratio",
        higher_is_worse=None,
        description=(
            "Stored component area divided by the area of the raw blob holding "
            "most of its pixels; about 1 for a whole eye and 0.5 for a half."
        ),
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="primary_raw_blob_fraction_kept_by_stored",
        metric_version=1,
        units="fraction",
        higher_is_worse=False,
        description=(
            "Stored component pixels inside the raw blob holding most of its "
            "pixels, divided by that blob's area; never above 1, so stored "
            "pixels outside the raw foreground cannot hide a shaved eye."
        ),
    ),
)

_APPENDED_OBSERVATION_METRICS = (
    SubjectMaskQualityMetricDefinition(
        metric_id="raw_eye_sizeable_blob_count_8",
        metric_version=1,
        units="count",
        higher_is_worse=None,
        description="Sizeable 8-connected blobs in the row's raw eyes_union foreground.",
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="raw_eye_blobs_carrying_both_labels_count",
        metric_version=1,
        units="count",
        higher_is_worse=True,
        description=(
            "Raw eye blobs that are the primary blob of both stored eye_left "
            "and stored eye_right."
        ),
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="raw_eye_unlabelled_sizeable_blob_count",
        metric_version=1,
        units="count",
        higher_is_worse=True,
        description="Sizeable raw eye blobs that carry no stored eye label.",
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="raw_eye_unlabelled_sizeable_blob_area_fraction",
        metric_version=1,
        units="fraction",
        higher_is_worse=True,
        description=(
            "Area of sizeable unlabelled raw eye blobs divided by all raw "
            "eyes_union foreground area."
        ),
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="eye_pair_stored_area_over_raw_eye_area",
        metric_version=1,
        units="ratio",
        higher_is_worse=None,
        description=(
            "Union of stored eye_left and eye_right area divided by raw "
            "eyes_union foreground area."
        ),
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="eye_pair_centroid_separation_over_equivalent_diameter",
        metric_version=1,
        units="ratio",
        higher_is_worse=False,
        description=(
            "Distance between stored eye pixel centroids divided by the mean "
            "equivalent diameter 2*sqrt(area/pi) of the two stored eyes."
        ),
    ),
    SubjectMaskQualityMetricDefinition(
        metric_id="eye_pair_area_ratio_smaller_over_larger",
        metric_version=1,
        units="fraction",
        higher_is_worse=False,
        description="Smaller stored eye area divided by larger stored eye area.",
    ),
)


def raw_agreement_quality_profile_for_policy(
    policy: SubjectV1LrRawAgreementQualityPolicy,
) -> SubjectMaskQualityProfile:
    """Existing metric axes and flags, then the appended raw-agreement ones."""

    if type(policy) is not SubjectV1LrRawAgreementQualityPolicy:
        raise TypeError("policy must be a SubjectV1LrRawAgreementQualityPolicy.")
    base = quality_profile_for_policy(policy.base_policy)
    return SubjectMaskQualityProfile(
        profile_id=SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID,
        profile_version=SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_VERSION,
        policy_digest=policy.policy_digest,
        component_metrics=(*base.component_metrics, *_APPENDED_COMPONENT_METRICS),
        observation_metrics=(
            *base.observation_metrics,
            *_APPENDED_OBSERVATION_METRICS,
        ),
        component_flag_map={**base.component_flag_map, **_APPENDED_COMPONENT_FLAGS},
        observation_flag_map={
            **base.observation_flag_map,
            **_APPENDED_OBSERVATION_FLAGS,
        },
    )


def raw_eyes_union_foreground_from_probabilities(
    probabilities: Any,
    *,
    encoding: object,
    threshold: float,
    source_path: str,
) -> np.ndarray:
    """Plain raw foreground: decode with the sealed encoding, keep ``>= threshold``.

    Decoding uses the shared encoding helper; the comparison is the same
    ``probabilities >= float(threshold)`` the finalizer applies to its
    clipped float32 surface.  No closing, filling, area floor or component
    selection is applied.
    """

    value = float(threshold)
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError("threshold must be finite in [0, 1].")
    decoded = np.asarray(
        decode_probability_values(
            probabilities, encoding=encoding, source_path=source_path
        ),
        dtype=np.float32,
    )
    return np.asarray(decoded >= value, dtype=bool)


def _set_metric(
    values: np.ndarray, valid: np.ndarray, index: Any, value: float
) -> None:
    if math.isfinite(value):
        values[index] = np.float32(value)
        valid[index] = True


def compute_subject_mask_raw_agreement_quality_block(
    masks_roi: np.ndarray,
    *,
    available_channels: np.ndarray,
    components: SubjectMaskComponentRegistry,
    policy: SubjectV1LrRawAgreementQualityPolicy = (
        SubjectV1LrRawAgreementQualityPolicy()
    ),
    raw_eyes_union_foreground: np.ndarray | None,
) -> SubjectMaskQualityPayload:
    """Existing QC for one row block plus same-row raw eye agreement.

    ``raw_eyes_union_foreground`` is ``bool[N,H,W]`` for exactly the rows of
    ``masks_roi`` (see :func:`raw_eyes_union_foreground_from_probabilities`),
    or ``None`` when the raw ``eyes_union`` channel is unavailable.  The first
    eight component and seven observation metrics, and the existing flag bits,
    are exactly the existing kernel's output.
    """

    if type(policy) is not SubjectV1LrRawAgreementQualityPolicy:
        raise TypeError("policy must be a SubjectV1LrRawAgreementQualityPolicy.")
    base = compute_subject_mask_quality_block(
        masks_roi,
        available_channels=available_channels,
        components=components,
        policy=policy.base_policy,
    )
    masks = np.asarray(masks_roi)
    available = np.asarray(available_channels)
    n_rois, n_channels, height, width = (int(value) for value in masks.shape)
    raw = None
    if raw_eyes_union_foreground is not None:
        raw = np.asarray(raw_eyes_union_foreground)
        if raw.dtype != np.dtype(bool) or raw.shape != (n_rois, height, width):
            raise ValueError(
                "raw_eyes_union_foreground must be bool[N,H,W] matching masks_roi rows."
            )

    n_component = _N_BASE_COMPONENT_METRICS + len(_APPENDED_COMPONENT_METRICS)
    n_observation = _N_BASE_OBSERVATION_METRICS + len(_APPENDED_OBSERVATION_METRICS)
    component_values = np.full((n_rois, n_channels, n_component), np.nan, np.float32)
    component_valid = np.zeros(component_values.shape, dtype=bool)
    component_values[:, :, :_N_BASE_COMPONENT_METRICS] = base.component_metric_values
    component_valid[:, :, :_N_BASE_COMPONENT_METRICS] = base.component_metric_valid
    observation_values = np.full((n_rois, n_observation), np.nan, np.float32)
    observation_valid = np.zeros(observation_values.shape, dtype=bool)
    observation_values[:, :_N_BASE_OBSERVATION_METRICS] = base.observation_metric_values
    observation_valid[:, :_N_BASE_OBSERVATION_METRICS] = base.observation_metric_valid
    component_flags = base.component_quality_flags.copy()
    observation_flags = base.observation_quality_flags.copy()
    component_usable = base.proposed_component_usable.copy()

    indexes = {label: index for index, label in enumerate(components.labels)}
    eye_indexes = tuple(indexes[name] for name in _EYE_COMPONENTS)
    left_index, right_index = eye_indexes
    eyes_available = bool(available[left_index]) and bool(available[right_index])
    binary = np.ascontiguousarray(masks).view(bool)
    c_raw_count = _N_BASE_COMPONENT_METRICS
    c_inside = _N_BASE_COMPONENT_METRICS + 1
    c_primary = _N_BASE_COMPONENT_METRICS + 2
    c_kept = _N_BASE_COMPONENT_METRICS + 3
    o_count = _N_BASE_OBSERVATION_METRICS
    o_both = o_count + 1
    o_unlabelled = o_count + 2
    o_unlabelled_area = o_count + 3
    o_stored_over_raw = o_count + 4
    o_separation = o_count + 5
    o_area_ratio = o_count + 6

    if raw is None:
        for eye in eye_indexes:
            component_flags[:, eye] |= np.uint16(
                COMPONENT_FLAG_RAW_SOURCE_COMPONENT_UNAVAILABLE
            )

    for row in range(n_rois):
        eye_masks = {eye: binary[row, eye] for eye in eye_indexes}
        eye_areas = {
            eye: int(np.count_nonzero(eye_masks[eye])) if bool(available[eye]) else 0
            for eye in eye_indexes
        }

        # Geometry of the stored pair: needs no raw source.
        if eyes_available and eye_areas[left_index] > 0 and eye_areas[right_index] > 0:
            centroids = []
            diameters = []
            for eye in eye_indexes:
                ys, xs = np.nonzero(eye_masks[eye])
                centroids.append((float(np.mean(ys)), float(np.mean(xs))))
                diameters.append(2.0 * math.sqrt(eye_areas[eye] / math.pi))
            separation = math.hypot(
                centroids[0][0] - centroids[1][0], centroids[0][1] - centroids[1][1]
            ) / (0.5 * (diameters[0] + diameters[1]))
            ratio = min(eye_areas.values()) / float(max(eye_areas.values()))
            _set_metric(
                observation_values[row],
                observation_valid[row],
                o_separation,
                separation,
            )
            _set_metric(
                observation_values[row], observation_valid[row], o_area_ratio, ratio
            )
            if (
                np.float32(separation)
                < policy.minimum_eye_pair_separation_over_equivalent_diameter
            ):
                observation_flags[row] |= np.uint16(
                    OBSERVATION_FLAG_EYE_PAIR_SEPARATION_BELOW_MINIMUM
                )
            if np.float32(ratio) < policy.minimum_eye_pair_area_ratio:
                observation_flags[row] |= np.uint16(
                    OBSERVATION_FLAG_EYE_PAIR_AREA_IMBALANCE
                )

        if raw is None:
            continue
        foreground = raw[row]
        labels, blob_count = connected_component_labels(foreground)
        blob_areas = np.bincount(labels.reshape(-1), minlength=blob_count + 1)[1:]
        raw_area = int(blob_areas.sum())
        largest = int(blob_areas.max()) if blob_count else 0
        sizeable_floor = max(
            float(policy.raw_eye_sizeable_blob_minimum_area_px),
            policy.raw_eye_sizeable_blob_minimum_fraction_of_largest * float(largest),
        )
        sizeable = blob_areas >= sizeable_floor
        sizeable_count = int(np.count_nonzero(sizeable))
        _set_metric(
            observation_values[row],
            observation_valid[row],
            o_count,
            float(sizeable_count),
        )

        primary_label: dict[int, int | None] = {}
        kept_fraction: dict[int, float] = {}
        for eye in eye_indexes:
            primary_label[eye] = None
            if not bool(available[eye]):
                continue
            _set_metric(
                component_values[row, eye],
                component_valid[row, eye],
                c_raw_count,
                float(sizeable_count),
            )
            area = eye_areas[eye]
            if area <= 0:
                continue
            shares = np.bincount(
                labels[eye_masks[eye]].reshape(-1), minlength=blob_count + 1
            )[1:]
            inside = int(shares.sum())
            inside_fraction = inside / float(area)
            _set_metric(
                component_values[row, eye],
                component_valid[row, eye],
                c_inside,
                inside_fraction,
            )
            if (
                np.float32(1.0 - inside_fraction)
                > policy.maximum_stored_outside_raw_source_fraction
            ):
                component_flags[row, eye] |= np.uint16(
                    COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE
                )
            if inside <= 0:
                continue
            primary = int(np.argmax(shares))  # lowest label wins a tie
            _set_metric(
                component_values[row, eye],
                component_valid[row, eye],
                c_primary,
                area / float(blob_areas[primary]),
            )
            kept = int(shares[primary]) / float(blob_areas[primary])
            _set_metric(
                component_values[row, eye], component_valid[row, eye], c_kept, kept
            )
            kept_fraction[eye] = kept
            if shares[primary] / float(area) >= policy.label_primary_blob_minimum_share:
                primary_label[eye] = primary

        # Fused pair: both stored eyes label the SAME raw blob, i.e. the
        # network drew one blob and the stored eyes are pieces of it.  The
        # pair is proposed unusable below (eye_pair_shares_raw_blob).
        left_label = primary_label[left_index]
        right_label = primary_label[right_index]
        shared_label = left_label is not None and left_label == right_label

        # Shaved eye: the stored eye keeps only part of its primary raw blob.
        # On a fused pair each stored eye holds only part of the one blob by
        # construction, so neither eye's per-eye ratio is evaluated; the pair
        # is already unusable by the fused-pair rule and the pair-level
        # coverage stays recorded in eye_pair_stored_area_over_raw_eye_area.
        # The skip uses the same labelled predicate as the fused-pair rule,
        # so every row it skips is unusable.  Thresholds are strict
        # (< threshold) and compared in float64, so a ratio exactly equal to
        # a threshold is not flagged.
        if not shared_label:
            for eye, kept in kept_fraction.items():
                if kept < policy.shaved_eye_recorded_kept_fraction:
                    component_flags[row, eye] |= np.uint16(
                        COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION
                    )
                if kept < policy.shaved_eye_unusable_kept_fraction:
                    component_flags[row, eye] |= np.uint16(
                        COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
                    )
                    component_usable[row, eye] = False
                    observation_flags[row] |= np.uint16(
                        OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
                    )

        if not eyes_available:
            continue
        both_count = int(shared_label)
        labelled = np.zeros((blob_count,), dtype=bool)
        for value in (left_label, right_label):
            if value is not None:
                labelled[value] = True
        unlabelled = sizeable & ~labelled
        unlabelled_count = int(np.count_nonzero(unlabelled))
        _set_metric(
            observation_values[row], observation_valid[row], o_both, float(both_count)
        )
        _set_metric(
            observation_values[row],
            observation_valid[row],
            o_unlabelled,
            float(unlabelled_count),
        )
        if raw_area > 0:
            _set_metric(
                observation_values[row],
                observation_valid[row],
                o_unlabelled_area,
                int(blob_areas[unlabelled].sum()) / float(raw_area),
            )
            stored_union = int(
                np.count_nonzero(eye_masks[left_index] | eye_masks[right_index])
            )
            _set_metric(
                observation_values[row],
                observation_valid[row],
                o_stored_over_raw,
                stored_union / float(raw_area),
            )
        if both_count:
            observation_flags[row] |= np.uint16(
                OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
            )
            for eye in eye_indexes:
                component_usable[row, eye] = False
        if unlabelled_count:
            observation_flags[row] |= np.uint16(
                OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED
            )
        if both_count and unlabelled_count:
            observation_flags[row] |= np.uint16(
                OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
            )
            for eye in eye_indexes:
                component_usable[row, eye] = False

    unusable_observation_mask = np.uint16(
        _EXISTING_OBSERVATION_UNUSABLE_MASK
        | OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
        | OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
        | OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
    )
    return SubjectMaskQualityPayload(
        component_metric_values=component_values,
        component_metric_valid=component_valid,
        observation_metric_values=observation_values,
        observation_metric_valid=observation_valid,
        component_quality_flags=component_flags,
        observation_quality_flags=observation_flags,
        proposed_component_usable=component_usable,
        proposed_observation_usable=(observation_flags & unusable_observation_mask)
        == 0,
    )


__all__ = [
    "COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION",
    "COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION",
    "COMPONENT_FLAG_RAW_SOURCE_COMPONENT_UNAVAILABLE",
    "COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE",
    "DEFAULT_LABEL_PRIMARY_BLOB_MINIMUM_SHARE",
    "DEFAULT_MAXIMUM_STORED_OUTSIDE_RAW_SOURCE_FRACTION",
    "DEFAULT_MINIMUM_EYE_PAIR_AREA_RATIO",
    "DEFAULT_MINIMUM_EYE_PAIR_SEPARATION_OVER_EQUIVALENT_DIAMETER",
    "DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_AREA_PX",
    "DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_FRACTION_OF_LARGEST",
    "DEFAULT_SHAVED_EYE_RECORDED_KEPT_FRACTION",
    "DEFAULT_SHAVED_EYE_UNUSABLE_KEPT_FRACTION",
    "OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION",
    "OBSERVATION_FLAG_EYE_PAIR_AREA_IMBALANCE",
    "OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB",
    "OBSERVATION_FLAG_EYE_PAIR_SEPARATION_BELOW_MINIMUM",
    "OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB",
    "OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED",
    "RAW_EYES_UNION_CHANNEL",
    "RAW_EYES_UNION_FOREGROUND_INPUT",
    "SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID",
    "SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_VERSION",
    "SubjectV1LrRawAgreementQualityPolicy",
    "compute_subject_mask_raw_agreement_quality_block",
    "raw_agreement_quality_profile_for_policy",
    "raw_eyes_union_foreground_from_probabilities",
]
