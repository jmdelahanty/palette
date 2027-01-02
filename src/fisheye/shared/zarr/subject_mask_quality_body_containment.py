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

Version 2 (same profile id, profile_version 2, its own policy type
:class:`SubjectV1LrBodyContainmentV2QualityPolicy`) keeps every version 1
output except the ``subject_body`` proposal and appends one observation
metric.  Version 1 proposes the body unusable when ANY single present organ
is mostly outside it, so it cannot tell a wrong body from one wrong organ,
and a row with no present organ silently keeps a "usable" body.  Version 2
requires agreement: with ``n`` present organs (same definition as version 1)
and ``k`` of them mostly outside (fraction strictly greater than
``organ_outside_body_unusable_fraction``, same float32-to-float64
comparison), the row is JUDGED when ``n == 3``, or ``n == 2`` and
``k != 1``; it is NOT JUDGED when ``n <= 1`` (including an unavailable body
channel, which invalidates every organ fraction) or when ``n == 2`` and
``k == 1``.  A judged row with ``k >= 2`` proposes ``subject_body`` and the
observation unusable; every other row leaves the body proposal as the
wrapped connectivity recipe gave it (which already proposes an absent,
unavailable or empty body unusable).  Organ proposals are never changed.

Version 2 records this within the existing array grammar: observation
metric 8 is version 1's unchanged, and observation metric 9
``present_organs_mostly_outside_subject_body_count`` holds ``k`` on judged
rows and is invalid (NaN) on not-judged rows, so its
``observation_metric_valid`` column is the recipe's per-row JUDGED marker.
Flag bit 16384 keeps version 1's name and meaning (largest present-organ
fraction above the threshold; observation unusable) but no longer drives the
body proposal.  Because ``k >= 2`` implies that largest fraction is above the
threshold, every row the agreement rule marks already carries bit 16384, so
version 2's observation proposal equals version 1's on every input.  A
usable body in version 2 means "not proposed unusable by any rule", not a
positive verification that the body mask is the fish: a consumer needing
that distinction reads the judged column.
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
# Version 2 of the same profile id: the agreement rule (see module docstring).
SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION = 2
# Present organs that must be mostly outside the body before version 2
# proposes the body unusable.
BODY_CONTAINMENT_V2_MINIMUM_AGREEING_ORGANS = 2
# Version 2's appended observation metric; its validity column is the
# per-row "judged" marker.
BODY_CONTAINMENT_V2_JUDGED_METRIC_ID = (
    "present_organs_mostly_outside_subject_body_count"
)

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


@dataclass(frozen=True)
class _ContainmentParts:
    """The wrapped connectivity output plus the containment measurements."""

    wrapped: SubjectMaskQualityPayload
    observation_values: np.ndarray
    observation_valid: np.ndarray
    observation_flags: np.ndarray
    organ_valid: np.ndarray
    organ_mostly_outside: np.ndarray
    flagged: np.ndarray
    body_index: int


def _containment_parts(
    masks_roi: np.ndarray,
    *,
    available_channels: np.ndarray,
    components: SubjectMaskComponentRegistry,
    base_policy: SubjectV1LrEyePairConnectivityQualityPolicy,
    threshold: float,
    n_appended_metrics: int,
) -> _ContainmentParts:
    """Version 1's measurements, shared by both versions.

    Observation metrics 0..7 are the wrapped kernel's, metric 8 is the
    largest present-organ fraction (valid when any organ is present) and any
    further appended metric starts invalid (NaN).  Flag 16384 is set where
    that largest fraction is strictly above ``threshold``.
    """

    wrapped = compute_subject_mask_eye_pair_connectivity_quality_block(
        masks_roi,
        available_channels=available_channels,
        components=components,
        policy=base_policy,
    )
    n_rois = int(wrapped.observation_metric_values.shape[0])
    n_observation = _N_WRAPPED_OBSERVATION_METRICS + int(n_appended_metrics)
    observation_values = np.full((n_rois, n_observation), np.nan, np.float32)
    observation_valid = np.zeros(observation_values.shape, dtype=bool)
    observation_values[:, :_N_WRAPPED_OBSERVATION_METRICS] = (
        wrapped.observation_metric_values
    )
    observation_valid[:, :_N_WRAPPED_OBSERVATION_METRICS] = (
        wrapped.observation_metric_valid
    )
    observation_flags = wrapped.observation_quality_flags.copy()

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
    threshold64 = np.float64(threshold)
    flagged = any_present & (largest.astype(np.float64) > threshold64)
    observation_flags[flagged] |= np.uint16(
        OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
    )
    organ_mostly_outside = organ_valid & (
        np.where(organ_valid, organ_values, np.float32(0.0)).astype(np.float64)
        > threshold64
    )
    return _ContainmentParts(
        wrapped=wrapped,
        observation_values=observation_values,
        observation_valid=observation_valid,
        observation_flags=observation_flags,
        organ_valid=organ_valid,
        organ_mostly_outside=organ_mostly_outside,
        flagged=flagged,
        body_index=list(components.labels).index("subject_body"),
    )


_OBSERVATION_UNUSABLE_MASK = np.uint16(
    _WRAPPED_OBSERVATION_UNUSABLE_MASK
    | OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
)


def _payload(
    parts: _ContainmentParts, component_usable: np.ndarray
) -> SubjectMaskQualityPayload:
    wrapped = parts.wrapped
    return SubjectMaskQualityPayload(
        component_metric_values=wrapped.component_metric_values,
        component_metric_valid=wrapped.component_metric_valid,
        observation_metric_values=parts.observation_values,
        observation_metric_valid=parts.observation_valid,
        component_quality_flags=wrapped.component_quality_flags,
        observation_quality_flags=parts.observation_flags,
        proposed_component_usable=component_usable,
        proposed_observation_usable=(
            parts.observation_flags & _OBSERVATION_UNUSABLE_MASK
        )
        == 0,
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
    parts = _containment_parts(
        masks_roi,
        available_channels=available_channels,
        components=components,
        base_policy=policy.base_policy,
        threshold=policy.organ_outside_body_unusable_fraction,
        n_appended_metrics=len(_APPENDED_OBSERVATION_METRICS),
    )
    component_usable = parts.wrapped.proposed_component_usable.copy()
    component_usable[parts.flagged, parts.body_index] = False
    return _payload(parts, component_usable)


# --- Version 2: the agreement rule -------------------------------------------


@dataclass(frozen=True)
class SubjectV1LrBodyContainmentV2QualityPolicy:
    """Digest-bound policy of body-containment version 2 (agreement rule).

    Same fields and validation as version 1; a distinct type so the recipe
    registry maps each policy to exactly one recipe version.
    """

    base_policy: SubjectV1LrEyePairConnectivityQualityPolicy = (
        SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    organ_outside_body_unusable_fraction: float = (
        DEFAULT_ORGAN_OUTSIDE_BODY_UNUSABLE_FRACTION
    )
    policy_version: int = SUBJECT_MASK_QUALITY_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        # Reuse version 1's exact field validation and normalisation.
        checked = SubjectV1LrBodyContainmentQualityPolicy(
            base_policy=self.base_policy,
            organ_outside_body_unusable_fraction=(
                self.organ_outside_body_unusable_fraction
            ),
            policy_version=self.policy_version,
        )
        object.__setattr__(
            self,
            "organ_outside_body_unusable_fraction",
            checked.organ_outside_body_unusable_fraction,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema_id": SUBJECT_MASK_QUALITY_POLICY_SCHEMA_ID,
            "schema_version": self.policy_version,
            "policy_id": SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
            "profile_version": (
                SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION
            ),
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
            "organ_mostly_outside_subject_body": (
                "present_organ_whose_outside_subject_body_fraction_is_strictly_"
                "greater_than_organ_outside_body_unusable_fraction"
            ),
            "threshold_comparison": (
                "stored_float32_metric_widened_to_float64_strictly_greater_than_"
                "float64_threshold"
            ),
            "subject_body_agreement_rule": {
                "minimum_agreeing_present_organs": (
                    BODY_CONTAINMENT_V2_MINIMUM_AGREEING_ORGANS
                ),
                "rule": (
                    "judged_row_with_at_least_minimum_agreeing_present_organs_"
                    "mostly_outside_subject_body_proposes_subject_body_and_the_"
                    "observation_unusable_organ_proposals_unchanged"
                ),
                "judged_when": [
                    "three_present_organs",
                    "two_present_organs_both_or_neither_mostly_outside",
                ],
                "not_judged_when": [
                    "at_most_one_present_organ_including_subject_body_channel_"
                    "unavailable",
                    "two_present_organs_exactly_one_mostly_outside",
                ],
                "judged_and_fewer_than_minimum_agreeing": (
                    "subject_body_proposal_left_as_the_wrapped_recipe_gave_it"
                ),
                "not_judged": (
                    "subject_body_proposal_left_as_the_wrapped_recipe_gave_it"
                ),
                "judged_recorded_by": {
                    "array": "observation_metric_valid",
                    "metric_id": BODY_CONTAINMENT_V2_JUDGED_METRIC_ID,
                    "valid_exactly_on": "judged_rows",
                },
            },
            "subject_body_usable_meaning": (
                "not_proposed_unusable_by_any_rule_not_a_positive_verification"
            ),
            "present_organ_mostly_outside_subject_body_flag_rule": (
                "largest_outside_subject_body_fraction_among_present_organs_"
                "strictly_greater_than_organ_outside_body_unusable_fraction_"
                "sets_the_flag_and_proposes_the_observation_unusable_it_does_not_"
                "by_itself_propose_subject_body_unusable"
            ),
            "uncalibrated_thresholds": ["organ_outside_body_unusable_fraction"],
            "component_proposal_unusable_flags": [
                "source_component_unavailable",
                "missing_component",
            ],
            "component_proposal_unusable_observation_flags": {
                eye: ["eye_pair_union_single_component"] for eye in _EYE_COMPONENTS
            },
            "component_proposal_unusable_observation_rules": {
                "subject_body": ["subject_body_agreement_rule"],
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


_V2_APPENDED_OBSERVATION_METRICS = (
    *_APPENDED_OBSERVATION_METRICS,
    SubjectMaskQualityMetricDefinition(
        metric_id=BODY_CONTAINMENT_V2_JUDGED_METRIC_ID,
        metric_version=1,
        units="count",
        higher_is_worse=True,
        description=(
            "Number of present organs (eye_left, eye_right, swim_bladder) "
            "whose outside-subject_body fraction is strictly greater than "
            "organ_outside_body_unusable_fraction.  Valid exactly on rows the "
            "recipe judges (three present organs, or two that agree), so its "
            "validity column is the per-row judged marker; invalid when at "
            "most one organ is present or two present organs disagree."
        ),
    ),
)


def body_containment_v2_quality_profile_for_policy(
    policy: SubjectV1LrBodyContainmentV2QualityPolicy,
) -> SubjectMaskQualityProfile:
    """Version 1's axes and flags, plus the judged-count metric (index 9)."""

    if type(policy) is not SubjectV1LrBodyContainmentV2QualityPolicy:
        raise TypeError(
            "policy must be a SubjectV1LrBodyContainmentV2QualityPolicy."
        )
    wrapped = eye_pair_connectivity_quality_profile_for_policy(policy.base_policy)
    return SubjectMaskQualityProfile(
        profile_id=SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
        profile_version=SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION,
        policy_digest=policy.policy_digest,
        component_metrics=wrapped.component_metrics,
        observation_metrics=(
            *wrapped.observation_metrics,
            *_V2_APPENDED_OBSERVATION_METRICS,
        ),
        component_flag_map=dict(wrapped.component_flag_map),
        observation_flag_map={
            **wrapped.observation_flag_map,
            **_APPENDED_OBSERVATION_FLAGS,
        },
    )


def compute_subject_mask_body_containment_v2_quality_block(
    masks_roi: np.ndarray,
    *,
    available_channels: np.ndarray,
    components: SubjectMaskComponentRegistry,
    policy: SubjectV1LrBodyContainmentV2QualityPolicy = (
        SubjectV1LrBodyContainmentV2QualityPolicy()
    ),
) -> SubjectMaskQualityPayload:
    """Version 1's outputs with the agreement rule for ``subject_body``.

    Component metrics, observation metrics 0..8 (values and validity), every
    flag bit, the organ proposals and the observation proposal equal version
    1's for the same threshold; ``subject_body``'s proposal and observation
    metric 9 (the judged count) are version 2's own.
    """

    if type(policy) is not SubjectV1LrBodyContainmentV2QualityPolicy:
        raise TypeError(
            "policy must be a SubjectV1LrBodyContainmentV2QualityPolicy."
        )
    parts = _containment_parts(
        masks_roi,
        available_channels=available_channels,
        components=components,
        base_policy=policy.base_policy,
        threshold=policy.organ_outside_body_unusable_fraction,
        n_appended_metrics=len(_V2_APPENDED_OBSERVATION_METRICS),
    )
    present = np.count_nonzero(parts.organ_valid, axis=1)
    outside = np.count_nonzero(parts.organ_mostly_outside, axis=1)
    judged = (present == 3) | ((present == 2) & (outside != 1))
    o_count = _N_WRAPPED_OBSERVATION_METRICS + 1
    parts.observation_values[judged, o_count] = outside[judged].astype(np.float32)
    parts.observation_valid[judged, o_count] = True
    body_unusable = judged & (outside >= BODY_CONTAINMENT_V2_MINIMUM_AGREEING_ORGANS)
    component_usable = parts.wrapped.proposed_component_usable.copy()
    component_usable[body_unusable, parts.body_index] = False
    return _payload(parts, component_usable)


__all__ = [
    "BODY_CONTAINMENT_V2_JUDGED_METRIC_ID",
    "BODY_CONTAINMENT_V2_MINIMUM_AGREEING_ORGANS",
    "DEFAULT_ORGAN_OUTSIDE_BODY_UNUSABLE_FRACTION",
    "OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY",
    "SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID",
    "SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION",
    "SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION",
    "SubjectV1LrBodyContainmentQualityPolicy",
    "SubjectV1LrBodyContainmentV2QualityPolicy",
    "body_containment_quality_profile_for_policy",
    "body_containment_v2_quality_profile_for_policy",
    "compute_subject_mask_body_containment_quality_block",
    "compute_subject_mask_body_containment_v2_quality_block",
]
