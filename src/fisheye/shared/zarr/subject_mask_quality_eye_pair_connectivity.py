"""Eye-pair connectivity quality recipe: stored refined masks only.

The existing ``subject_v1_lr_observation_local`` profile inspects each stored
refined mask on its own, so it calls a fused eye pair clean: when the network
drew both eyes as one blob, the component eye split
(``fisheye.refinement.subject_eye_assignment``, body-midline mode) cuts that
one 8-connected component in two and stores the halves as ``eye_left`` and
``eye_right``.  Their union is then exactly one 8-connected component, while
a pair split as two eye components is two components that never touch (they
were two distinct 8-connected labels of the same union).

This recipe keeps every existing metric and flag (it calls the existing
kernel unchanged) and adds one rule that reads nothing but the stored
``masks_roi``: when both stored eyes are non-empty and their union is a
single 8-connected component, the row is flagged
``eye_pair_union_single_component`` and both eyes and the observation are
proposed unusable.  The rule has no threshold.

The rule is equivalent to "this row was split along the body midline" only
for unedited rows of a component-split refined run whose two halves both
survived the model-supported-area rule.  It misses a midline row whose half
was dropped below that area (one stored eye empty), and it cannot speak for
edited rows or for runs split by the older keypoint-distance method.  Two
eyes touching only diagonally are one 8-connected component here, exactly
as they were one component (hence midline-split) in the eye split.  Unlike ``subject_v1_lr_raw_agreement_observation_local`` it
needs no raw source, so it persists through the existing (non-raw-bound)
quality grammar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fisheye.shared.mask_geometry import connected_component_labels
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

SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID = (
    "subject_v1_lr_eye_pair_connectivity_observation_local"
)
SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_VERSION = 1

_N_BASE_COMPONENT_METRICS = 8
_N_BASE_OBSERVATION_METRICS = 7

# Observation flag appended after the existing seven bits (1..64).  Bits
# 128..4096 belong to the raw-agreement recipe; this recipe takes the next
# free bit so one bit never carries two meanings across registered recipes.
OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT = 8192

_APPENDED_OBSERVATION_FLAGS = {
    OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT: (
        "eye_pair_union_single_component"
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


@dataclass(frozen=True)
class SubjectV1LrEyePairConnectivityQualityPolicy:
    """Digest-bound policy of the eye-pair connectivity recipe.

    ``base_policy`` is the unchanged existing policy; its tolerances drive the
    existing eight component and seven observation metrics and flags.  The
    appended rule is pure 8-connectivity and has no threshold.
    """

    base_policy: SubjectV1LrObservationQualityPolicy = (
        SubjectV1LrObservationQualityPolicy()
    )
    policy_version: int = SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.base_policy) is not SubjectV1LrObservationQualityPolicy:
            raise TypeError("base_policy must be the existing subject_v1_lr policy.")
        if type(self.policy_version) is not int or self.policy_version <= 0:
            raise ValueError("policy_version must be a positive exact integer.")

    def payload(self) -> dict[str, object]:
        return {
            "schema_id": SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
            "schema_version": self.policy_version,
            "policy_id": SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID,
            "base_policy": self.base_policy.as_manifest(),
            "required_components": list(SUBJECT_V1_LR_COMPONENTS),
            "eye_pair_connectivity_source": {
                "input": "stored_refined_masks_roi_only",
                "compared_components": list(_EYE_COMPONENTS),
                "union": "eye_left_or_eye_right",
                "connectivity": 8,
                "row_alignment": "same_source_row",
            },
            "eye_pair_union_single_component_rule": (
                "both_stored_eyes_nonempty_and_their_union_is_exactly_one_8_"
                "connected_component_proposes_both_eyes_and_the_observation_unusable"
            ),
            "eye_pair_union_single_component_not_evaluated_when": [
                "either_eye_channel_unavailable",
                "either_stored_eye_empty",
            ],
            "uncalibrated_thresholds": [],
            "component_proposal_unusable_flags": [
                "source_component_unavailable",
                "missing_component",
            ],
            "component_proposal_unusable_observation_flags": {
                eye: ["eye_pair_union_single_component"] for eye in _EYE_COMPONENTS
            },
            "observation_proposal_unusable_flags": [
                *_EXISTING_OBSERVATION_UNUSABLE_FLAGS,
                "eye_pair_union_single_component",
            ],
            "recorded_only_flags": [
                "multiple_components",
                "holes_present",
                "touches_roi_border",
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


_APPENDED_OBSERVATION_METRICS = (
    SubjectMaskQualityMetricDefinition(
        metric_id="eye_pair_union_component_count_8",
        metric_version=1,
        units="count",
        higher_is_worse=None,
        description=(
            "8-connected components of the union of stored eye_left and "
            "eye_right; 0 when both are empty; invalid when either eye "
            "channel is unavailable."
        ),
    ),
)


def eye_pair_connectivity_quality_profile_for_policy(
    policy: SubjectV1LrEyePairConnectivityQualityPolicy,
) -> SubjectMaskQualityProfile:
    """Existing metric axes and flags, then the appended connectivity ones."""

    if type(policy) is not SubjectV1LrEyePairConnectivityQualityPolicy:
        raise TypeError(
            "policy must be a SubjectV1LrEyePairConnectivityQualityPolicy."
        )
    base = quality_profile_for_policy(policy.base_policy)
    return SubjectMaskQualityProfile(
        profile_id=SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID,
        profile_version=SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_VERSION,
        policy_digest=policy.policy_digest,
        component_metrics=base.component_metrics,
        observation_metrics=(
            *base.observation_metrics,
            *_APPENDED_OBSERVATION_METRICS,
        ),
        component_flag_map=dict(base.component_flag_map),
        observation_flag_map={
            **base.observation_flag_map,
            **_APPENDED_OBSERVATION_FLAGS,
        },
    )


def eye_pair_union_component_count_8(left: np.ndarray, right: np.ndarray) -> int:
    """8-connected component count of ``left | right`` (2D binary planes).

    Labelling uses ``fisheye.shared.mask_geometry.connected_component_labels``
    (OpenCV, connectivity 8), the same labelling the component eye split
    uses.  The count is taken on the union's bounding box, which cannot
    change connectivity.
    """

    union = np.asarray(left, dtype=bool) | np.asarray(right, dtype=bool)
    rows = np.flatnonzero(np.any(union, axis=1))
    if rows.size == 0:
        return 0
    cols = np.flatnonzero(np.any(union, axis=0))
    box = union[int(rows[0]) : int(rows[-1]) + 1, int(cols[0]) : int(cols[-1]) + 1]
    _labels, count = connected_component_labels(box)
    return int(count)


def compute_subject_mask_eye_pair_connectivity_quality_block(
    masks_roi: np.ndarray,
    *,
    available_channels: np.ndarray,
    components: SubjectMaskComponentRegistry,
    policy: SubjectV1LrEyePairConnectivityQualityPolicy = (
        SubjectV1LrEyePairConnectivityQualityPolicy()
    ),
) -> SubjectMaskQualityPayload:
    """Existing QC for one row block plus the stored eye-pair union rule.

    The eight component metrics, the first seven observation metrics and the
    existing flag bits are exactly the existing kernel's output; rows the
    rule does not flag keep the existing proposals unchanged.
    """

    if type(policy) is not SubjectV1LrEyePairConnectivityQualityPolicy:
        raise TypeError(
            "policy must be a SubjectV1LrEyePairConnectivityQualityPolicy."
        )
    base = compute_subject_mask_quality_block(
        masks_roi,
        available_channels=available_channels,
        components=components,
        policy=policy.base_policy,
    )
    masks = np.asarray(masks_roi)
    available = np.asarray(available_channels)
    n_rois = int(masks.shape[0])

    n_observation = _N_BASE_OBSERVATION_METRICS + len(_APPENDED_OBSERVATION_METRICS)
    observation_values = np.full((n_rois, n_observation), np.nan, np.float32)
    observation_valid = np.zeros(observation_values.shape, dtype=bool)
    observation_values[:, :_N_BASE_OBSERVATION_METRICS] = base.observation_metric_values
    observation_valid[:, :_N_BASE_OBSERVATION_METRICS] = base.observation_metric_valid
    observation_flags = base.observation_quality_flags.copy()
    component_usable = base.proposed_component_usable.copy()

    indexes = {label: index for index, label in enumerate(components.labels)}
    left_index, right_index = (indexes[name] for name in _EYE_COMPONENTS)
    o_count = _N_BASE_OBSERVATION_METRICS
    if bool(available[left_index]) and bool(available[right_index]):
        binary = np.ascontiguousarray(masks).view(bool)
        for row in range(n_rois):
            left = binary[row, left_index]
            right = binary[row, right_index]
            count = eye_pair_union_component_count_8(left, right)
            observation_values[row, o_count] = np.float32(count)
            observation_valid[row, o_count] = True
            if count == 1 and bool(np.any(left)) and bool(np.any(right)):
                observation_flags[row] |= np.uint16(
                    OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT
                )
                component_usable[row, left_index] = False
                component_usable[row, right_index] = False

    unusable_observation_mask = np.uint16(
        _EXISTING_OBSERVATION_UNUSABLE_MASK
        | OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT
    )
    return SubjectMaskQualityPayload(
        component_metric_values=base.component_metric_values,
        component_metric_valid=base.component_metric_valid,
        observation_metric_values=observation_values,
        observation_metric_valid=observation_valid,
        component_quality_flags=base.component_quality_flags,
        observation_quality_flags=observation_flags,
        proposed_component_usable=component_usable,
        proposed_observation_usable=(observation_flags & unusable_observation_mask)
        == 0,
    )


__all__ = [
    "OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT",
    "SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID",
    "SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_VERSION",
    "SubjectV1LrEyePairConnectivityQualityPolicy",
    "compute_subject_mask_eye_pair_connectivity_quality_block",
    "eye_pair_connectivity_quality_profile_for_policy",
    "eye_pair_union_component_count_8",
]
