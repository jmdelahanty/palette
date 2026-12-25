"""Body-containment quality recipe: a body verdict from stored refined masks.

The existing kernel already measures how much of each organ lies outside the
stored ``subject_body`` mask (observation metrics
``eye_left_outside_subject_body_fraction``,
``eye_right_outside_subject_body_fraction`` and
``swim_bladder_outside_subject_body_fraction``: organ pixels outside the body
divided by organ area) and flags any outside pixel, which makes the
observation unusable.  It never proposes ``subject_body`` itself unusable, so
a consumer of the body alone (a midline or tail measured from the body mask)
cannot tell a body mask that is not the fish.

That failure is real: beside the dish wall the stored body mask can be the
wall line, with the eyes and swim bladder entirely outside it.  On the three
2026-08-06 sleepyfish recordings (2.87 to 2.94 million rows each) the largest
organ fraction per row is bimodal: exactly 1.0 on the wall rows, and below
0.5 on every row with a partial fraction (99th percentiles 0.04 / 0.22 /
0.08); no row on any camera lies between 0.5 and 1.0.

This recipe wraps ``subject_v1_lr_eye_pair_connectivity_observation_local``
unchanged (every existing metric, flag and proposal is that recipe's output)
and adds one rule: the largest outside-body fraction among the PRESENT organs
of the row (``eye_left``, ``eye_right``, ``swim_bladder``; an organ is present
when its fraction is valid, i.e. its stored mask is non-empty and its and the
body's channels are available) is appended as an observation metric; when it
is strictly greater than ``organ_outside_body_unusable_fraction`` the row is
flagged ``present_organ_mostly_outside_subject_body`` and ``subject_body`` and
the observation are proposed unusable.  The organs' own proposals are not
changed by this rule.

A row whose stored body is empty while an organ is present has fraction 1.0
for that organ, so it is flagged too; its body is already proposed unusable
by the existing ``missing_component`` flag, so the body verdict does not
change.  A row with no present organ, or an unavailable body channel, has an
invalid metric and is never flagged by this rule.  Like the connectivity
recipe it needs no raw source, so it persists through the existing
(non-raw-bound) quality grammar.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT,
    SubjectV1LrEyePairConnectivityQualityPolicy,
    compute_subject_mask_eye_pair_connectivity_quality_block,
    eye_pair_connectivity_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
    SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION,
    SUBJECT_V1_LR_COMPONENTS,
    SubjectMaskQualityPayload,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SubjectMaskQualityMetricDefinition,
    SubjectMaskQualityProfile,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry

SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID = (
    "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local"
)
SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION = 1

DEFAULT_ORGAN_OUTSIDE_BODY_UNUSABLE_FRACTION = 0.5

# The wrapped recipe's observation metrics: the base kernel's seven, then
# eye_pair_union_component_count_8.
_N_WRAPPED_OBSERVATION_METRICS = 8
# Base observation metric offsets of the three organ outside-body fractions.
_ORGAN_OUTSIDE_BODY_METRIC_OFFSETS = (1, 2, 3)
_ORGAN_COMPONENTS = ("eye_left", "eye_right", "swim_bladder")
_EYE_COMPONENTS = ("eye_left", "eye_right")

# Observation flag appended after the connectivity recipe's bit.  Bits 1..64
# belong to the base kernel, 128..4096 to the raw-agreement recipe and 8192
# to the eye-pair connectivity recipe; this recipe takes the next free bit so
# one bit never carries two meanings across registered recipes.
OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY = 16384

_APPENDED_OBSERVATION_FLAGS = {
    OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY: (
        "present_organ_mostly_outside_subject_body"
    ),
}
_WRAPPED_OBSERVATION_UNUSABLE_FLAGS = (
    "missing_required_component",
    "eye_left_outside_subject_body",
    "eye_right_outside_subject_body",
    "swim_bladder_outside_subject_body",
    "eye_pair_overlap",
    "eye_left_swim_bladder_overlap",
    "eye_right_swim_bladder_overlap",
    "eye_pair_union_single_component",
)
_WRAPPED_OBSERVATION_UNUSABLE_MASK = (
    1 | 2 | 4 | 8 | 16 | 32 | 64 | OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT
)


@dataclass(frozen=True)
class SubjectV1LrBodyContainmentQualityPolicy:
    """Digest-bound policy of the body-containment recipe.

    ``base_policy`` is the unchanged eye-pair connectivity policy (which in
    turn holds the unchanged base policy).  ``organ_outside_body_unusable_fraction``
    is the one appended threshold, finite in [0, 1).
    """

    base_policy: SubjectV1LrEyePairConnectivityQualityPolicy = (
        SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    organ_outside_body_unusable_fraction: float = (
        DEFAULT_ORGAN_OUTSIDE_BODY_UNUSABLE_FRACTION
    )
    policy_version: int = SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.base_policy) is not SubjectV1LrEyePairConnectivityQualityPolicy:
            raise TypeError(
                "base_policy must be the existing eye-pair connectivity policy."
            )
        value = self.organ_outside_body_unusable_fraction
        if type(value) not in (int, float):
            raise ValueError(
                "organ_outside_body_unusable_fraction must be a real number."
            )
        value = float(value)
        if not math.isfinite(value) or not (0.0 <= value < 1.0):
            raise ValueError(
                "organ_outside_body_unusable_fraction must be finite in [0, 1)."
            )
        object.__setattr__(self, "organ_outside_body_unusable_fraction", value)
        if type(self.policy_version) is not int or self.policy_version <= 0:
            raise ValueError("policy_version must be a positive exact integer.")

    def payload(self) -> dict[str, object]:
        return {
            "schema_id": SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
            "schema_version": self.policy_version,
            "policy_id": SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
            "base_policy": self.base_policy.as_manifest(),
            "required_components": list(SUBJECT_V1_LR_COMPONENTS),
            "body_containment_source": {
                "input": "stored_refined_masks_roi_only",
                "organs": list(_ORGAN_COMPONENTS),
                "organ_metrics": [
                    f"{organ}_outside_subject_body_fraction"
                    for organ in _ORGAN_COMPONENTS
                ],
                "fraction_denominator": "organ_foreground_area",
                "organs_considered": "present_organs_only",
                "present_organ": (
                    "organ_and_subject_body_channels_available_and_stored_organ_"
                    "mask_nonempty"
                ),
                "reduction": "maximum_over_present_organs",
                "row_alignment": "same_source_row",
            },
            "organ_outside_body_unusable_fraction": (
                self.organ_outside_body_unusable_fraction
            ),
            "organ_outside_body_unusable_fraction_source": (
                "chosen_from_the_2026_08_06_sleepyfish_recordings_where_no_row_has_"
                "a_largest_present_organ_outside_body_fraction_between_0_5_and_1_0"
            ),
            "present_organ_mostly_outside_subject_body_rule": (
                "largest_outside_subject_body_fraction_among_present_organs_"
                "strictly_greater_than_organ_outside_body_unusable_fraction_"
                "proposes_subject_body_and_the_observation_unusable_organ_"
                "proposals_unchanged"
            ),
            "threshold_comparison": (
                "stored_float32_metric_widened_to_float64_strictly_greater_than_"
                "float64_threshold"
            ),
            "present_organ_mostly_outside_subject_body_not_evaluated_when": [
                "subject_body_channel_unavailable",
                "no_present_organ",
            ],
            "uncalibrated_thresholds": ["organ_outside_body_unusable_fraction"],
            "component_proposal_unusable_flags": [
                "source_component_unavailable",
                "missing_component",
            ],
            "component_proposal_unusable_observation_flags": {
                "subject_body": ["present_organ_mostly_outside_subject_body"],
                **{
                    eye: ["eye_pair_union_single_component"]
                    for eye in _EYE_COMPONENTS
                },
            },
            "observation_proposal_unusable_flags": [
                *_WRAPPED_OBSERVATION_UNUSABLE_FLAGS,
                "present_organ_mostly_outside_subject_body",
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
        metric_id="max_present_organ_outside_subject_body_fraction",
        metric_version=1,
        units="fraction",
        higher_is_worse=True,
        description=(
            "Largest of the eye_left, eye_right and swim_bladder outside-"
            "subject_body fractions among the organs present in the row; "
            "invalid when no organ fraction is valid."
        ),
    ),
)


def body_containment_quality_profile_for_policy(
    policy: SubjectV1LrBodyContainmentQualityPolicy,
) -> SubjectMaskQualityProfile:
    """The connectivity recipe's axes and flags, then the appended ones."""

    if type(policy) is not SubjectV1LrBodyContainmentQualityPolicy:
        raise TypeError("policy must be a SubjectV1LrBodyContainmentQualityPolicy.")
    wrapped = eye_pair_connectivity_quality_profile_for_policy(policy.base_policy)
    return SubjectMaskQualityProfile(
        profile_id=SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
        profile_version=SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION,
        policy_digest=policy.policy_digest,
        component_metrics=wrapped.component_metrics,
        observation_metrics=(
            *wrapped.observation_metrics,
            *_APPENDED_OBSERVATION_METRICS,
        ),
        component_flag_map=dict(wrapped.component_flag_map),
        observation_flag_map={
            **wrapped.observation_flag_map,
            **_APPENDED_OBSERVATION_FLAGS,
        },
    )


def compute_subject_mask_body_containment_quality_block(
    masks_roi: np.ndarray,
    *,
    available_channels: np.ndarray,
    components: SubjectMaskComponentRegistry,
    policy: SubjectV1LrBodyContainmentQualityPolicy = (
        SubjectV1LrBodyContainmentQualityPolicy()
    ),
) -> SubjectMaskQualityPayload:
    """The connectivity recipe's QC for one row block plus the body rule.

    Every component metric, the first eight observation metrics, every
    pre-existing flag bit and the eye and swim-bladder proposals are exactly
    the connectivity kernel's output; only ``subject_body``'s proposal, the
    appended metric, the appended flag and the observation proposal of rows
    the rule flags can differ.
    """

    if type(policy) is not SubjectV1LrBodyContainmentQualityPolicy:
        raise TypeError("policy must be a SubjectV1LrBodyContainmentQualityPolicy.")
    wrapped = compute_subject_mask_eye_pair_connectivity_quality_block(
        masks_roi,
        available_channels=available_channels,
        components=components,
        policy=policy.base_policy,
    )
    n_rois = int(wrapped.observation_metric_values.shape[0])
    n_observation = _N_WRAPPED_OBSERVATION_METRICS + len(_APPENDED_OBSERVATION_METRICS)
    observation_values = np.full((n_rois, n_observation), np.nan, np.float32)
    observation_valid = np.zeros(observation_values.shape, dtype=bool)
    observation_values[:, :_N_WRAPPED_OBSERVATION_METRICS] = (
        wrapped.observation_metric_values
    )
    observation_valid[:, :_N_WRAPPED_OBSERVATION_METRICS] = (
        wrapped.observation_metric_valid
    )
    observation_flags = wrapped.observation_quality_flags.copy()
    component_usable = wrapped.proposed_component_usable.copy()

    offsets = list(_ORGAN_OUTSIDE_BODY_METRIC_OFFSETS)
    organ_values = wrapped.observation_metric_values[:, offsets]
    organ_valid = wrapped.observation_metric_valid[:, offsets]
    any_present = np.any(organ_valid, axis=1)
    largest = np.max(
        np.where(organ_valid, organ_values, np.float32(-np.inf)), axis=1
    ).astype(np.float32)
    o_max = _N_WRAPPED_OBSERVATION_METRICS
    observation_values[any_present, o_max] = largest[any_present]
    observation_valid[any_present, o_max] = True
    flagged = any_present & (
        largest.astype(np.float64)
        > np.float64(policy.organ_outside_body_unusable_fraction)
    )
    observation_flags[flagged] |= np.uint16(
        OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
    )
    body_index = list(components.labels).index("subject_body")
    component_usable[flagged, body_index] = False

    unusable_observation_mask = np.uint16(
        _WRAPPED_OBSERVATION_UNUSABLE_MASK
        | OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
    )
    return SubjectMaskQualityPayload(
        component_metric_values=wrapped.component_metric_values,
        component_metric_valid=wrapped.component_metric_valid,
        observation_metric_values=observation_values,
        observation_metric_valid=observation_valid,
        component_quality_flags=wrapped.component_quality_flags,
        observation_quality_flags=observation_flags,
        proposed_component_usable=component_usable,
        proposed_observation_usable=(observation_flags & unusable_observation_mask)
        == 0,
    )


__all__ = [
    "DEFAULT_ORGAN_OUTSIDE_BODY_UNUSABLE_FRACTION",
    "OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY",
    "SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID",
    "SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION",
    "SubjectV1LrBodyContainmentQualityPolicy",
    "body_containment_quality_profile_for_policy",
    "compute_subject_mask_body_containment_quality_block",
]
