"""Eye-pair connectivity subject-mask quality recipe (stored masks only)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.cluster.subject_masks import activate_recording_bundle as command
from fisheye.refinement.subject_eye_assignment import (
    SPLIT_MODE_BODY_MIDLINE,
    SPLIT_MODE_EYE_COMPONENTS,
    assign_eyes_union_components_to_lr,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_FAMILY,
    validate_subject_mask_bundle_admission,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT,
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_VERSION,
    SubjectV1LrEyePairConnectivityQualityPolicy,
    compute_subject_mask_eye_pair_connectivity_quality_block,
    eye_pair_connectivity_quality_profile_for_policy,
    eye_pair_union_component_count_8,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    eye_pair_connectivity_quality_policy_from_manifest,
    quality_policy_from_manifest,
    validate_subject_mask_quality_publication,
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    build_subject_mask_quality_partition_assembly,
    load_subject_mask_quality_partition_arrays,
    validate_subject_mask_quality_partition,
    validate_subject_mask_quality_partition_assembly,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_V1_LR_COMPONENTS,
    SubjectV1LrObservationQualityPolicy,
    compute_subject_mask_quality_block,
    quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    publish_selector_ineligible_subject_mask_quality_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    SubjectV1LrRawAgreementQualityPolicy,
    raw_agreement_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY,
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE,
    default_subject_mask_quality_recipe,
    require_persisted_quality_recipe,
    resolve_subject_mask_quality_recipe,
    selected_subject_mask_quality_recipe_name,
    subject_mask_quality_recipe_by_name,
    subject_mask_quality_recipe_for_policy,
    subject_mask_quality_recipe_names,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    _FORBIDDEN_METRIC_TOKENS,
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
    SubjectMaskQualityDimensions,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

CONN_ID = SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID
CONN_RECIPE = SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE
RAW_ID = rb.RAW_ID
DEFAULT_ID = "subject_v1_lr_observation_local"
FLAG = OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT
H = W = 24
BODY, LEFT, RIGHT, BLADDER = range(4)
BASE_COMPONENT_METRICS = 8
BASE_OBSERVATION_METRICS = 7
COUNT = BASE_OBSERVATION_METRICS  # eye_pair_union_component_count_8
FROZEN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "subject_mask_quality_preservation"
)

# First values of the provisional recipe.  Not yet persisted anywhere; a
# change before any production run must update these deliberately.
GOLDEN_CONNECTIVITY_POLICY_DIGEST = (
    "00f38496bb11f31ec84eb2df45781c260ef0a698459332abf12f279c5bffc345"
)
GOLDEN_CONNECTIVITY_PROFILE_DIGEST = (
    "ef1cd4a74d12d89875202435fe1609a37ddf8597c95d1917f01b2a7c39c43397"
)
# The raw-agreement recipe's pinned digests, repeated so this file proves
# that registering a second recipe left them alone.
GOLDEN_RAW_AGREEMENT_POLICY_DIGEST = (
    "55fac4469ee194b4e5a74ae93e6c795637f9306e81fac4887eb07465be4d6384"
)
GOLDEN_RAW_AGREEMENT_PROFILE_DIGEST = (
    "e41bae6d06ed4f9c3fe81daae0ab4051f39d6c61bbac6b5096fc6ccd869410fc"
)

BLOB_A = (slice(4, 10), slice(4, 10))
BLOB_B = (slice(4, 10), slice(14, 20))
A_LEFT_HALF = (slice(4, 10), slice(4, 7))
A_RIGHT_HALF = (slice(4, 10), slice(7, 10))


def _components() -> SubjectMaskComponentRegistry:
    return SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS)


def _plane(*regions: tuple[slice, slice]) -> np.ndarray:
    plane = np.zeros((H, W), dtype=np.uint8)
    for region in regions:
        plane[region] = 1
    return plane


def _row(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    masks = np.zeros((4, H, W), dtype=np.uint8)
    masks[BODY, 2:22, 2:22] = 1
    masks[LEFT] = left
    masks[RIGHT] = right
    masks[BLADDER, 19:21, 10:12] = 1
    return masks


def _block(*rows: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.stack(rows).astype(np.uint8))


def _compute(masks: np.ndarray, available: np.ndarray | None = None):
    return compute_subject_mask_eye_pair_connectivity_quality_block(
        masks,
        available_channels=(
            np.ones((4,), dtype=bool) if available is None else available
        ),
        components=_components(),
    )


def _base(masks: np.ndarray, available: np.ndarray | None = None):
    return compute_subject_mask_quality_block(
        masks,
        available_channels=(
            np.ones((4,), dtype=bool) if available is None else available
        ),
        components=_components(),
    )


def _assert_schema_valid(payload, n_rois: int, available=None) -> None:
    profile = eye_pair_connectivity_quality_profile_for_policy(
        SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    keys = np.arange(1, n_rois + 1, dtype=np.uint64)
    frames = np.arange(n_rois, dtype=np.int64)
    available = np.ones((4,), dtype=bool) if available is None else available
    SUBJECT_MASK_QUALITY_SCHEMA_V1.require(
        {
            "instance_key": keys,
            "source_mask_row_ids": np.arange(n_rois, dtype=np.int64),
            "source_acquisition_frame_index": frames,
            "frame_row_offsets": np.arange(n_rois + 1, dtype=np.int64),
            **payload.as_arrays(),
        },
        dimensions=SubjectMaskQualityDimensions(
            n_frames=n_rois,
            n_rois=n_rois,
            n_channels=4,
            roi_height=H,
            roi_width=W,
            n_component_metrics=len(profile.component_metrics),
            n_observation_metrics=len(profile.observation_metrics),
        ),
        components=_components(),
        profile=profile,
        source_mask_arrays={
            "instance_key": keys,
            "source_acquisition_frame_index": frames,
            "available_channels": available,
        },
    )


def _assert_existing_values_identical(masks, payload, available=None) -> None:
    """Every existing metric and flag bit equals the existing kernel's."""

    base = _base(masks, available)
    np.testing.assert_array_equal(
        payload.component_metric_values, base.component_metric_values
    )
    np.testing.assert_array_equal(
        payload.component_metric_valid, base.component_metric_valid
    )
    np.testing.assert_array_equal(
        payload.component_quality_flags, base.component_quality_flags
    )
    for path in ("observation_metric_values", "observation_metric_valid"):
        np.testing.assert_array_equal(
            getattr(payload, path)[:, :BASE_OBSERVATION_METRICS], getattr(base, path)
        )
    np.testing.assert_array_equal(
        payload.observation_quality_flags & np.uint16(0x7F),
        base.observation_quality_flags,
    )


# --- Kernel -----------------------------------------------------------------


def test_fused_pair_cut_by_a_line_is_unusable() -> None:
    masks = _block(_row(_plane(A_LEFT_HALF), _plane(A_RIGHT_HALF)))
    payload = _compute(masks)

    assert int(payload.observation_quality_flags[0]) == FLAG
    assert not bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].tolist() == [True, False, False, True]
    assert float(payload.observation_metric_values[0, COUNT]) == 1.0
    assert bool(payload.observation_metric_valid[0, COUNT])
    # The existing profile alone calls this row clean.
    base = _base(masks)
    assert bool(base.proposed_observation_usable[0])
    assert base.proposed_component_usable[0].all()
    _assert_existing_values_identical(masks, payload)
    _assert_schema_valid(payload, 1)


def test_fused_pair_cut_by_a_diagonal_line_is_unusable() -> None:
    disc = np.zeros((H, W), dtype=bool)
    yy, xx = np.mgrid[0:H, 0:W]
    disc[(yy - 10) ** 2 + (xx - 10) ** 2 <= 16] = True
    upper = disc & (yy - xx > 0)
    lower = disc & ~(yy - xx > 0)
    masks = _block(_row(upper.astype(np.uint8), lower.astype(np.uint8)))
    payload = _compute(masks)
    assert int(payload.observation_quality_flags[0]) & FLAG
    assert payload.proposed_component_usable[0].tolist() == [True, False, False, True]
    _assert_existing_values_identical(masks, payload)


def test_two_eyes_one_background_pixel_apart_are_usable() -> None:
    left = _plane((slice(4, 10), slice(4, 9)))
    right = _plane((slice(4, 10), slice(10, 15)))  # column 9 is background
    masks = _block(_row(left, right))
    payload = _compute(masks)

    assert int(payload.observation_quality_flags[0]) == 0
    assert bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].all()
    assert float(payload.observation_metric_values[0, COUNT]) == 2.0
    _assert_existing_values_identical(masks, payload)
    _assert_schema_valid(payload, 1)


def test_eyes_touching_only_diagonally_are_one_component() -> None:
    # 8-connectivity: a single corner contact joins the two eyes, exactly as
    # the component eye split would have labelled them one blob (and split
    # it along the midline).
    left = _plane((slice(4, 8), slice(4, 8)))
    right = _plane((slice(8, 12), slice(8, 12)))
    assert not np.any(left & right)
    masks = _block(_row(left, right))
    payload = _compute(masks)

    assert float(payload.observation_metric_values[0, COUNT]) == 1.0
    assert int(payload.observation_quality_flags[0]) == FLAG
    assert not bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].tolist() == [True, False, False, True]
    _assert_existing_values_identical(masks, payload)


def test_one_eye_empty_leaves_the_existing_flags_to_decide() -> None:
    masks = _block(
        _row(_plane(BLOB_A), np.zeros((H, W), dtype=np.uint8)),
        _row(np.zeros((H, W), dtype=np.uint8), _plane(BLOB_B)),
        _row(np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.uint8)),
    )
    payload = _compute(masks)
    base = _base(masks)

    assert not np.any(payload.observation_quality_flags & np.uint16(FLAG))
    np.testing.assert_array_equal(
        payload.observation_quality_flags, base.observation_quality_flags
    )
    np.testing.assert_array_equal(
        payload.proposed_observation_usable, base.proposed_observation_usable
    )
    np.testing.assert_array_equal(
        payload.proposed_component_usable, base.proposed_component_usable
    )
    assert not payload.proposed_observation_usable.any()  # missing component
    assert payload.observation_metric_values[:, COUNT].tolist() == [1.0, 1.0, 0.0]
    _assert_schema_valid(payload, 3)


def test_eye_made_of_pieces_counts_the_union() -> None:
    left_pieces = _plane((slice(4, 7), slice(4, 7)), (slice(12, 15), slice(4, 7)))
    separate_right = _plane(BLOB_B)
    bridging_right = _plane((slice(7, 12), slice(4, 7)))  # joins both pieces
    masks = _block(_row(left_pieces, separate_right), _row(left_pieces, bridging_right))
    payload = _compute(masks)

    assert payload.observation_metric_values[:, COUNT].tolist() == [3.0, 1.0]
    assert not int(payload.observation_quality_flags[0]) & FLAG
    assert int(payload.observation_quality_flags[1]) & FLAG
    _assert_existing_values_identical(masks, payload)


def test_unavailable_eye_channel_invalidates_the_metric_and_skips_the_rule() -> None:
    available = np.asarray([True, True, False, True])
    masks = _block(_row(_plane(A_LEFT_HALF), np.zeros((H, W), dtype=np.uint8)))
    payload = _compute(masks, available)

    assert not bool(payload.observation_metric_valid[0, COUNT])
    assert np.isnan(payload.observation_metric_values[0, COUNT])
    assert not int(payload.observation_quality_flags[0]) & FLAG
    _assert_existing_values_identical(masks, payload, available)
    _assert_schema_valid(payload, 1, available)


def test_kernel_equals_the_existing_kernel_on_rows_the_rule_does_not_touch() -> None:
    rng = np.random.default_rng(20261221)
    rows = []
    for _ in range(300):
        row = np.zeros((4, H, W), dtype=np.uint8)
        row[BODY, 1:23, 1:23] = 1
        for channel in (LEFT, RIGHT, BLADDER):
            for _blob in range(int(rng.integers(0, 3))):
                y, x = (int(value) for value in rng.integers(0, 20, size=2))
                h, w = (int(value) for value in rng.integers(1, 6, size=2))
                row[channel, y : y + h, x : x + w] = 1
        rows.append(row)
    masks = _block(*rows)
    payload = _compute(masks)
    base = _base(masks)
    flagged = (payload.observation_quality_flags & np.uint16(FLAG)) != 0

    assert 0 < int(flagged.sum()) < len(rows)
    _assert_existing_values_identical(masks, payload)
    untouched = ~flagged
    np.testing.assert_array_equal(
        payload.observation_quality_flags[untouched],
        base.observation_quality_flags[untouched],
    )
    np.testing.assert_array_equal(
        payload.proposed_component_usable[untouched],
        base.proposed_component_usable[untouched],
    )
    np.testing.assert_array_equal(
        payload.proposed_observation_usable[untouched],
        base.proposed_observation_usable[untouched],
    )
    # Flagged rows: only the eye proposals and the observation change.
    assert not payload.proposed_observation_usable[flagged].any()
    assert not payload.proposed_component_usable[flagged][:, [LEFT, RIGHT]].any()
    np.testing.assert_array_equal(
        payload.proposed_component_usable[flagged][:, [BODY, BLADDER]],
        base.proposed_component_usable[flagged][:, [BODY, BLADDER]],
    )
    # The metric is the plain union count for every row.
    for index in range(len(rows)):
        expected = eye_pair_union_component_count_8(
            masks[index, LEFT], masks[index, RIGHT]
        )
        assert float(payload.observation_metric_values[index, COUNT]) == expected
        both = bool(masks[index, LEFT].any()) and bool(masks[index, RIGHT].any())
        assert bool(flagged[index]) == (both and expected == 1)
    _assert_schema_valid(payload, len(rows))


# --- Equivalence with the component eye split -------------------------------


def _split(union: np.ndarray, *, left_kp, right_kp, **kwargs):
    keypoints = np.asarray([[left_kp, right_kp]], dtype=np.float32)
    return assign_eyes_union_components_to_lr(
        union[np.newaxis].astype(np.uint8),
        keypoints_roi=keypoints,
        keypoint_success=np.asarray([True]),
        eye_keypoint_indices=(0, 1),
        measure_ellipses=False,
        **kwargs,
    )


def _split_row(result) -> np.ndarray:
    return _block(_row(result.masks["eye_left"][0], result.masks["eye_right"][0]))


@pytest.mark.parametrize(
    ("union_regions", "left_kp", "right_kp", "expected_mode"),
    [
        # One blob: split along the body midline.
        ([(slice(4, 10), slice(4, 14))], (6.0, 7.0), (12.0, 7.0), "midline"),
        # One blob, keypoints on a diagonal: oblique midline.
        ([(slice(4, 12), slice(4, 12))], (5.0, 5.0), (11.0, 11.0), "midline"),
        # Two blobs one background pixel apart: two eye components.
        (
            [(slice(4, 10), slice(4, 9)), (slice(4, 10), slice(10, 15))],
            (6.0, 7.0),
            (12.0, 7.0),
            "components",
        ),
        # Two blobs touching only at a corner: ONE 8-connected blob, so the
        # split treats it as fused and cuts it along the midline.
        (
            [(slice(4, 8), slice(4, 8)), (slice(8, 12), slice(8, 12))],
            (6.0, 6.0),
            (10.0, 10.0),
            "midline",
        ),
        # Small second component kept whole (below the 0.30 area ratio but
        # above the 4 px debris floor): two components, never flagged.
        (
            [(slice(4, 12), slice(4, 12)), (slice(4, 6), slice(16, 19))],
            (8.0, 8.0),
            (17.0, 5.0),
            "components",
        ),
        # Sub-floor debris beside one blob: debris is dropped, the blob is
        # split along the midline.
        (
            [(slice(4, 10), slice(4, 14)), (slice(16, 17), slice(16, 18))],
            (6.0, 7.0),
            (12.0, 7.0),
            "midline",
        ),
    ],
)
def test_rule_matches_the_component_split_mode_on_unedited_rows(
    union_regions, left_kp, right_kp, expected_mode
) -> None:
    union = _plane(*union_regions)
    result = _split(union, left_kp=left_kp, right_kp=right_kp)
    mode = int(result.assignment_metrics["split_mode"][0])
    assert str(result.assignment_status[0]) == "assigned"
    assert mode == (
        SPLIT_MODE_BODY_MIDLINE if expected_mode == "midline" else SPLIT_MODE_EYE_COMPONENTS
    )
    payload = _compute(_split_row(result))
    flagged = bool(int(payload.observation_quality_flags[0]) & FLAG)
    assert flagged == (mode == SPLIT_MODE_BODY_MIDLINE)


def test_midline_half_dropped_below_supported_area_is_not_flagged() -> None:
    # The known gap: the area rule zeroes one half, so one stored eye is
    # empty and the rule (like any stored-mask rule) cannot see the fused
    # pair; the existing missing_component flags decide instead.
    union = _plane((slice(4, 10), slice(4, 14)))
    result = _split(
        union,
        left_kp=(6.0, 7.0),
        right_kp=(12.0, 7.0),
        minimum_component_area_px_by_name={"eye_left": 1000},
    )
    assert int(result.assignment_metrics["split_mode"][0]) == SPLIT_MODE_BODY_MIDLINE
    assert not result.masks["eye_left"][0].any()
    payload = _compute(_split_row(result))
    assert not int(payload.observation_quality_flags[0]) & FLAG
    assert not bool(payload.proposed_observation_usable[0])  # missing component


# --- Policy, profile, registry ----------------------------------------------


def test_policy_and_profile_digests_are_pinned_and_extend_the_existing_profile() -> (
    None
):
    policy = SubjectV1LrEyePairConnectivityQualityPolicy()
    profile = eye_pair_connectivity_quality_profile_for_policy(policy)
    base = quality_profile_for_policy(SubjectV1LrObservationQualityPolicy())

    assert CONN_ID == "subject_v1_lr_eye_pair_connectivity_observation_local"
    assert SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_VERSION == 1
    assert policy.policy_digest == GOLDEN_CONNECTIVITY_POLICY_DIGEST
    assert profile.policy_digest == policy.policy_digest
    assert profile.profile_digest == GOLDEN_CONNECTIVITY_PROFILE_DIGEST
    raw = SubjectV1LrRawAgreementQualityPolicy()
    assert raw.policy_digest == GOLDEN_RAW_AGREEMENT_POLICY_DIGEST
    assert raw_agreement_quality_profile_for_policy(raw).profile_digest == (
        GOLDEN_RAW_AGREEMENT_PROFILE_DIGEST
    )
    assert profile.component_metrics == base.component_metrics
    assert profile.observation_metrics[:BASE_OBSERVATION_METRICS] == (
        base.observation_metrics
    )
    assert [m.metric_id for m in profile.observation_metrics[COUNT:]] == [
        "eye_pair_union_component_count_8"
    ]
    for metric in profile.observation_metrics:
        assert not set(metric.metric_id.split("_")) & _FORBIDDEN_METRIC_TOKENS
    assert dict(profile.component_flag_map) == dict(base.component_flag_map)
    assert dict(profile.observation_flag_map) == {
        **base.observation_flag_map,
        8192: "eye_pair_union_single_component",
    }
    # No bit collides with the raw-agreement recipe's appended bits.
    raw_profile = raw_agreement_quality_profile_for_policy(raw)
    assert FLAG not in raw_profile.observation_flag_map
    payload = policy.payload()
    assert payload["base_policy"] == SubjectV1LrObservationQualityPolicy().as_manifest()
    assert payload["uncalibrated_thresholds"] == []
    assert payload["eye_pair_connectivity_source"]["connectivity"] == 8
    assert payload["eye_pair_connectivity_source"]["input"] == (
        "stored_refined_masks_roi_only"
    )
    assert payload["observation_proposal_unusable_flags"][-1] == (
        "eye_pair_union_single_component"
    )
    assert payload["component_proposal_unusable_observation_flags"] == {
        "eye_left": ["eye_pair_union_single_component"],
        "eye_right": ["eye_pair_union_single_component"],
    }
    assert "eye_pair_union_single_component" not in payload["recorded_only_flags"]
    changed = SubjectV1LrEyePairConnectivityQualityPolicy(
        base_policy=SubjectV1LrObservationQualityPolicy(
            maximum_outside_body_fraction=0.01
        )
    )
    assert changed.policy_digest != policy.policy_digest
    with pytest.raises(TypeError):
        SubjectV1LrEyePairConnectivityQualityPolicy(base_policy=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="policy_version"):
        SubjectV1LrEyePairConnectivityQualityPolicy(policy_version=0)


def test_registry_round_trip_and_default_unchanged() -> None:
    recipe = resolve_subject_mask_quality_recipe(CONN_ID, 1)
    assert recipe is SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE
    assert recipe.compute_block is (
        compute_subject_mask_eye_pair_connectivity_quality_block
    )
    assert recipe.required_extra_inputs == ()
    assert recipe.persisted_publication_supported
    assert require_persisted_quality_recipe(recipe) is recipe
    with pytest.raises(ValueError, match="does not use the bound extra inputs"):
        require_persisted_quality_recipe(
            recipe, bound_extra_inputs=("raw_eyes_union_foreground",)
        )
    policy = recipe.default_policy()
    assert subject_mask_quality_recipe_for_policy(policy) is recipe
    assert subject_mask_quality_recipe_by_name(CONN_ID) is recipe
    assert selected_subject_mask_quality_recipe_name(CONN_ID) == CONN_ID
    assert selected_subject_mask_quality_recipe_name(DEFAULT_ID) is None
    assert selected_subject_mask_quality_recipe_name(None) is None
    assert subject_mask_quality_recipe_names() == (
        DEFAULT_ID,
        "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local",
        CONN_ID,
        RAW_ID,
    )
    assert SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY == (DEFAULT_ID, 1)
    assert default_subject_mask_quality_recipe().compute_block is (
        compute_subject_mask_quality_block
    )
    with pytest.raises(ValueError, match="No subject-mask quality recipe"):
        resolve_subject_mask_quality_recipe(CONN_ID, 2)
    with pytest.raises(ValueError, match="does not belong"):
        recipe.profile(SubjectV1LrObservationQualityPolicy())


def test_policy_round_trips_through_the_persisted_parser_and_refuses_tampering() -> (
    None
):
    policy = SubjectV1LrEyePairConnectivityQualityPolicy()
    assert quality_policy_from_manifest(policy.as_manifest()) == policy
    assert eye_pair_connectivity_quality_policy_from_manifest(
        policy.as_manifest()
    ) == policy
    default = SubjectV1LrObservationQualityPolicy()
    assert quality_policy_from_manifest(default.as_manifest()) == default
    raw = SubjectV1LrRawAgreementQualityPolicy()
    assert quality_policy_from_manifest(raw.as_manifest()) == raw

    tampered = policy.as_manifest()
    tampered["eye_pair_union_single_component_rule"] = "something_else"
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(tampered)
    extra = {**policy.as_manifest(), "threshold": 0.5}
    with pytest.raises(ValueError, match="unexpected field set"):
        quality_policy_from_manifest(extra)
    redigested = policy.as_manifest()
    redigested["base_policy"] = SubjectV1LrObservationQualityPolicy(
        maximum_outside_body_fraction=0.01
    ).as_manifest()
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(redigested)
    # Relabelled as the default recipe it falls to the default parser, which
    # refuses the foreign field set.
    renamed = {**policy.as_manifest(), "policy_id": DEFAULT_ID}
    with pytest.raises(ValueError, match="unexpected field set"):
        quality_policy_from_manifest(renamed)


# --- Persisted grammar: partition, assembly, publication, bundle ------------


def test_partition_records_the_recipe_under_the_existing_grammar(
    tmp_path: Path,
) -> None:
    fixture = rb._worker_fixture()  # noqa: SLF001
    receipt = rb._partition(fixture, tmp_path / "partition", recipe=CONN_ID)  # noqa: SLF001

    assert receipt["schema_version"] == 2
    assert "source_raw_worker" not in receipt["payload"]
    assert receipt["payload"]["quality_profile"]["profile_id"] == CONN_ID
    assert receipt["payload"]["quality_policy"] == (
        SubjectV1LrEyePairConnectivityQualityPolicy().as_manifest()
    )
    validate_subject_mask_quality_partition(
        tmp_path / "partition",
        source_worker_receipt=fixture["refined_receipt"],
        quality_recipe=CONN_RECIPE,
    )
    arrays = load_subject_mask_quality_partition_arrays(tmp_path / "partition")
    flags = np.asarray(arrays["observation_quality_flags"])
    usable = np.asarray(arrays["proposed_observation_usable"])
    assert flags[rb.CUT] & FLAG
    assert not usable[rb.CUT]
    assert usable[rb.CLEAN] and usable[rb.SHAVED] and usable[3]
    assert not np.asarray(arrays["proposed_component_usable"])[rb.CUT, [LEFT, RIGHT]].any()

    with pytest.raises(ValueError, match="does not read the raw member"):
        rb._partition(  # noqa: SLF001
            fixture, tmp_path / "refused", recipe=CONN_ID, raw_run=fixture["raw"]
        )
    with pytest.raises(ValueError, match="does not bind a raw worker"):
        validate_subject_mask_quality_partition(
            tmp_path / "partition",
            raw_worker_receipt=fixture["raw_receipt"],
            quality_recipe=CONN_RECIPE,
        )


def test_assembly_joins_recipe_partitions_and_refuses_mixed_recipes(
    tmp_path: Path,
) -> None:
    first = rb._worker_fixture(rows=slice(0, 2), refined_name="ref_a")  # noqa: SLF001
    second = rb._worker_fixture(rows=slice(2, 4), refined_name="ref_b")  # noqa: SLF001
    receipts = [
        rb._partition(first, tmp_path / "p0", recipe=CONN_ID),  # noqa: SLF001
        rb._partition(second, tmp_path / "p1", recipe=CONN_ID),  # noqa: SLF001
    ]
    evidence = rb._evidence([first, second], raw=False)  # noqa: SLF001
    assembly = build_subject_mask_quality_partition_assembly(
        receipts, n_rois=4, producer_commit="c" * 40, source_producer_evidence=evidence
    )
    assert assembly["schema_version"] == 2
    assert assembly["payload"]["quality_profile"]["profile_id"] == CONN_ID
    validate_subject_mask_quality_partition_assembly(
        assembly,
        n_rois=4,
        quality_recipe=CONN_RECIPE,
    )

    mixed = [
        receipts[0],
        rb._partition(second, tmp_path / "p1_default", recipe=None),  # noqa: SLF001
    ]
    with pytest.raises(ValueError, match="contracts or producer commits differ"):
        build_subject_mask_quality_partition_assembly(
            mixed, n_rois=4, producer_commit="c" * 40, source_producer_evidence=evidence
        )
    # An adopted assembly whose profile names another recipe is refused.
    for profile_id, version in ((DEFAULT_ID, 1), (CONN_ID, 2), (RAW_ID, 1)):
        tampered = copy.deepcopy(assembly)
        tampered["payload"]["quality_profile"]["profile_id"] = profile_id
        tampered["payload"]["quality_profile"]["profile_version"] = version
        tampered["payload_digest"] = canonical_json_sha256(tampered["payload"])
        with pytest.raises(ValueError, match="assembly is incomplete"):
            validate_subject_mask_quality_partition_assembly(
                tampered,
                n_rois=4,
                quality_recipe=CONN_RECIPE,
            )
    with pytest.raises(ValueError, match="Raw producer evidence"):
        build_subject_mask_quality_partition_assembly(
            receipts,
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=evidence,
            raw_source_producer_evidence=rb._evidence([first, second], raw=True),  # noqa: SLF001
        )


def _publish_connectivity_quality(tmp_path: Path, refined, **kwargs):
    refined_run = rb._open_run(refined, "refined_subject_masks_runs")  # noqa: SLF001
    root = tmp_path / "quality"
    return publish_selector_ineligible_subject_mask_quality_snapshot(
        {path: refined_run[path] for path in rb._SOURCE_PATHS},  # noqa: SLF001
        n_frames=4,
        components=_components(),
        source=rb._refined_quality_source(refined),  # noqa: SLF001
        source_manifest=refined.manifest,
        destination=root / "quality_conn_001.zarr",
        run_id="quality_conn_001",
        shadow_root=root,
        policy=SubjectV1LrEyePairConnectivityQualityPolicy(),
        source_compute_block_bytes=4 * H * W,
        created_by="pytest",
        **kwargs,
    )


def test_publisher_adopts_only_partitions_made_with_its_connectivity_policy(
    tmp_path: Path,
) -> None:
    """The publisher's own non-default policy-equality check (not the assembly
    validator, which accepts this recipe's default-policy assembly) refuses a
    publication whose connectivity policy differs from the partitions'."""

    fixture = rb._worker_fixture()  # noqa: SLF001
    receipt = rb._partition(fixture, tmp_path / "partition", recipe=CONN_ID)  # noqa: SLF001
    assembly = build_subject_mask_quality_partition_assembly(
        [receipt],
        n_rois=4,
        producer_commit="c" * 40,
        source_producer_evidence=rb._evidence([fixture], raw=False),  # noqa: SLF001
    )
    # The assembly passes the validator the publisher calls first.
    validate_subject_mask_quality_partition_assembly(
        assembly, n_rois=4, quality_recipe=CONN_RECIPE
    )
    arrays = dict(load_subject_mask_quality_partition_arrays(tmp_path / "partition"))
    refined = rb._publish_refined(tmp_path / "recordings")  # noqa: SLF001
    refined_run = rb._open_run(refined, "refined_subject_masks_runs")  # noqa: SLF001
    changed = SubjectV1LrEyePairConnectivityQualityPolicy(
        base_policy=SubjectV1LrObservationQualityPolicy(
            maximum_outside_body_fraction=0.01
        )
    )
    assert subject_mask_quality_recipe_for_policy(changed) is CONN_RECIPE

    def publish(policy: Any, name: str):
        root = tmp_path / name
        return publish_selector_ineligible_subject_mask_quality_snapshot(
            {path: refined_run[path] for path in rb._SOURCE_PATHS},  # noqa: SLF001
            n_frames=4,
            components=_components(),
            source=rb._refined_quality_source(refined),  # noqa: SLF001
            source_manifest=refined.manifest,
            destination=root / f"{name}.zarr",
            run_id=name,
            shadow_root=root,
            policy=policy,
            source_compute_block_bytes=4 * H * W,
            created_by="pytest",
            precomputed_arrays=arrays,
            worker_assembly=assembly,
        )

    with pytest.raises(
        ValueError,
        match=(
            "^Quality partitions were not made with this publication's recipe "
            "policy: subject-mask quality worker assembly policy differs from the "
            "publication policy$"
        ),
    ):
        publish(changed, "quality_changed")
    assert not (tmp_path / "quality_changed").exists()
    published = publish(SubjectV1LrEyePairConnectivityQualityPolicy(), "quality_same")
    assert validate_subject_mask_quality_run_manifest(published.manifest) == ()


def test_inline_publication_round_trips_through_manifest_v2(tmp_path: Path) -> None:
    refined = rb._publish_refined(tmp_path)  # noqa: SLF001
    quality = _publish_connectivity_quality(tmp_path, refined)
    manifest = quality.manifest

    assert manifest["schema_version"] == 2
    assert "source_raw_subject_mask_snapshot" not in manifest["payload"]
    assert manifest["payload"]["policy"]["policy_id"] == CONN_ID
    assert manifest["payload"]["logical_schema"]["profile"]["profile_id"] == CONN_ID
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    run = rb._open_run(quality, "subject_mask_quality_runs")  # noqa: SLF001
    flags = np.asarray(run["observation_quality_flags"][...])
    usable = np.asarray(run["proposed_observation_usable"][...])
    assert flags[rb.CUT] & FLAG and not usable[rb.CUT]
    assert usable[rb.CLEAN] and usable[rb.SHAVED]
    assert run["observation_metric_values"].shape == (4, BASE_OBSERVATION_METRICS + 1)
    assert run["component_metric_values"].shape == (4, 4, BASE_COMPONENT_METRICS)

    from fisheye.shared.zarr.subject_mask_quality_publication import (
        subject_mask_quality_metadata_declaration_maps,
    )

    direct, consolidated = subject_mask_quality_metadata_declaration_maps(
        quality.output_path, run_id=quality.run_id, plans=quality.plans
    )
    arrays = {entry.rule.path: run[entry.rule.path] for entry in quality.plans.entries}
    assert (
        validate_subject_mask_quality_publication(
            manifest,
            direct_metadata_declarations=direct,
            consolidated_metadata_declarations=consolidated,
            arrays=arrays,
            source_manifest=refined.manifest,
        )
        == ()
    )

    # Swapping the policy to another recipe without its profile is refused.
    for policy in (
        SubjectV1LrObservationQualityPolicy(),
        SubjectV1LrRawAgreementQualityPolicy(),
    ):
        swapped = copy.deepcopy(manifest)
        swapped["payload"]["policy"] = policy.as_manifest()
        errors = validate_subject_mask_quality_run_manifest(rb._redigest(swapped))  # noqa: SLF001
        assert "subject-mask quality policy/profile digests differ" in errors
    # A version-4 envelope cannot carry this recipe (it binds no raw source).
    upgraded = copy.deepcopy(manifest)
    upgraded["schema_version"] = 4
    assert "subject-mask quality raw-bound manifest lacks its raw source" in (
        validate_subject_mask_quality_run_manifest(upgraded)
    )


def test_frozen_default_manifest_with_this_recipe_swapped_in_is_refused() -> None:
    manifest = json.loads(
        (FROZEN_DIR / "quality_run_manifest_v2.json").read_text(encoding="utf-8")
    )
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    policy = SubjectV1LrEyePairConnectivityQualityPolicy()
    manifest["payload"]["policy"] = policy.as_manifest()
    manifest["payload"]["logical_schema"]["profile"] = (
        eye_pair_connectivity_quality_profile_for_policy(policy).as_manifest()
    )
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    errors = validate_subject_mask_quality_run_manifest(manifest)
    # The policy now parses, but the frozen logical content, dimensions and
    # arrays were produced by the default recipe, so the manifest is refused.
    assert errors
    assert "subject-mask quality policy/profile digests differ" not in errors


def test_inline_publication_refuses_raw_inputs_for_this_recipe(tmp_path: Path) -> None:
    raw = rb._publish_raw(tmp_path, "raw_001")  # noqa: SLF001
    refined = rb._publish_refined(tmp_path)  # noqa: SLF001
    raw_run = rb._open_run(raw, "subject_mask_runs")  # noqa: SLF001
    with pytest.raises(ValueError, match="does not use the bound extra inputs"):
        _publish_connectivity_quality(
            tmp_path,
            refined,
            raw_source_arrays={
                path: raw_run[path] for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
            },
            raw_source_manifest=raw.manifest,
        )
    assert not (tmp_path / "quality" / "quality_conn_001.zarr").exists()


def test_bundle_v3_admits_and_activates_a_connectivity_quality_member(
    tmp_path: Path,
) -> None:
    raw = rb._publish_raw(tmp_path, "raw_001")  # noqa: SLF001
    refined = rb._publish_refined(tmp_path)  # noqa: SLF001
    quality = _publish_connectivity_quality(tmp_path, refined)
    cache = rb._cache(tmp_path, refined)  # noqa: SLF001
    archive = rb._archive(tmp_path)  # noqa: SLF001
    with pytest.raises(ValueError, match="Bundle v5 requires a raw-bound quality"):
        from fisheye.shared.zarr import subject_mask_bundle_publication as bundle_mod

        manifests = {
            role: zarr.open_group(
                str(publication.output_path / family / publication.run_id),
                mode="r",
                use_consolidated=False,
            ).attrs["run_manifest"]
            for role, family, publication in (
                ("raw", "subject_mask_runs", raw),
                ("refined", "refined_subject_masks_runs", refined),
            )
        }
        bundle_mod._bundle_cross_binding(  # noqa: SLF001
            raw_manifest=manifests["raw"],
            refined_manifest=manifests["refined"],
            quality_manifest=quality.manifest,
            refined_run_id="refined_001",
            schema_version=5,
            cache_manifest={},
        )
    receipt = rb._bundle(  # noqa: SLF001
        archive, raw=raw, refined=refined, quality=quality, cache=cache
    )
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    manifest = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_005"].attrs["run_manifest"]
    # A whole-array (manifest v2) quality member with a cache: bundle v3, the
    # same version a default-recipe member gets; never the raw-bound v5.
    assert manifest["schema_version"] == 3
    assert "quality_raw_source" not in manifest["payload"]["cross_binding"]
    assert receipt["selector_eligible"] is False
    imported = root["subject_mask_quality_runs/quality_conn_001"].attrs["run_manifest"]
    assert imported["payload"]["policy"]["policy_id"] == CONN_ID
    admission = validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_005"
    )
    assert admission["status"] == "admitted"
    applied = command.activate_recording_bundle(
        analysis_zarr=archive, bundle_id="bundle_005", apply=True
    )
    assert applied["status"] == "activated"


# --- Producer wiring (recording publisher, clip package, planners) ----------


def _install_connectivity_partitions(draft: Path, *, recipe: str | None) -> tuple[Path, ...]:
    from fisheye.shared.zarr.subject_mask_quality_partition import (
        compute_subject_mask_quality_partition,
    )

    root = zarr.open_group(str(draft), mode="r", use_consolidated=False)
    crop = root["crop_runs/crop_001"]
    destination_root = draft.parent / f"quality_partitions_{recipe or 'default'}"
    destination_root.mkdir()
    paths: list[Path] = []
    for index, refined_name in enumerate(("refined_clip_a", "refined_clip_b")):
        run = root[f"refined_subject_masks_runs/{refined_name}"]
        binding = run.attrs["subject_mask_worker_semantic_receipt_binding"]
        receipt = json.loads(
            (draft / binding["relative_path"]).read_text(encoding="utf-8")
        )
        crop_rows = np.asarray(run["source_crop_row_ids"][:], dtype=np.int64)
        frames = np.asarray(
            crop["source_acquisition_frame_index"][crop_rows], dtype=np.int64
        )
        quality_run = rb._Run(  # noqa: SLF001
            {
                "masks_roi": run["masks_roi"],
                "available_channels": run["available_channels"],
                "instance_key": crop["instance_key"][crop_rows],
            },
            path=run.path,
            attrs=run.attrs,
        )
        destination = destination_root / refined_name
        compute_subject_mask_quality_partition(
            quality_run,
            source_acquisition_frame_index=frames,
            global_start_row=int(crop_rows[0]),
            global_frame_start=int(frames.min()),
            global_frame_stop=int(frames.max()) + 1,
            work_unit_id=f"pytest_collection:clip_{int(frames.min())}",
            work_unit_index=index,
            source_worker_receipt=receipt,
            producer_commit="b" * 40,
            destination=destination,
            compute_workers=1,
            source_compute_block_bytes=512,
            receipt_unit_rows=2,
            **({} if recipe is None else {"quality_recipe": recipe}),
        )
        paths.append(destination)
    return tuple(paths)


def _recording_publisher_fixture(tmp_path: Path) -> dict[str, Any]:
    from fisheye.shared.zarr.subject_mask_core_publication import (
        SubjectMaskCoreValidationMode,
    )
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

    raw_runs = ("raw_clip_a", "raw_clip_b")
    refined_runs = ("refined_clip_a", "refined_clip_b")
    draft = rec._draft(  # noqa: SLF001
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
        split_eye_registry=True,
    )
    rb._rewrite_draft_surfaces(draft)  # noqa: SLF001
    rec._install_crop_v2(draft)  # noqa: SLF001
    rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    contour_receipts = rec._install_worker_sampled_contours(  # noqa: SLF001
        draft, refined_runs=refined_runs
    )
    connectivity = _install_connectivity_partitions(draft, recipe=CONN_ID)
    default = _install_connectivity_partitions(draft, recipe=None)
    raw_packages, refined_packages = (
        rec._install_composable_final_layout_packages(  # noqa: SLF001
            draft, raw_runs=raw_runs, refined_runs=refined_runs
        )
    )
    analysis = tmp_path / "analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "crop_manifest_test"
    rec._install_source_camera_authorities(root, archive_path=analysis)  # noqa: SLF001
    rec._install_crop_v2(analysis)  # noqa: SLF001
    work_units = tuple(
        {
            "work_unit_id": f"pytest_collection:clip_{2 * index}",
            "work_unit_index": index,
            "source_clip_id": f"clip_{2 * index}",
            "source_clip_index": index,
            "frame_start": 2 * index,
            "frame_stop": 2 * index + 2,
            "row_start": 2 * index,
            "row_stop": 2 * index + 2,
        }
        for index in range(2)
    )
    common = dict(
        analysis_zarr=analysis,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run=raw_runs[0],
        raw_draft_runs=raw_runs,
        refined_draft_run=refined_runs[0],
        refined_draft_runs=refined_runs,
        expected_work_units=work_units,
        core_validation_mode=SubjectMaskCoreValidationMode.PRODUCTION_COMPOSABLE,
        raw_final_layout_unit_packages=raw_packages,
        refined_final_layout_unit_packages=refined_packages,
        require_complete_final_layout_units=True,
        sampled_contour_worker_receipts=contour_receipts,
        require_worker_sampled_contours=True,
        sampled_contour_producer_commit="a" * 40,
        require_worker_quality=True,
        quality_partition_producer_commit="b" * 40,
    )
    return {
        "analysis": analysis,
        "common": common,
        "connectivity": connectivity,
        "default": default,
    }


def test_recording_publisher_opt_in_recipe_publishes_bundle_v4_and_refuses_mixups(
    tmp_path: Path,
) -> None:
    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )

    fixture = _recording_publisher_fixture(tmp_path)
    common = fixture["common"]

    # Every adopted partition must declare the publication's recipe: default
    # partitions are refused by a publication naming this recipe, and this
    # recipe's partitions by the default publication (the pre-recipe check).
    for label, roots, recipe in (
        ("b", fixture["default"], CONN_ID),
        ("a", fixture["connectivity"], None),
    ):
        message = "^Quality partition component or quality contract differs"
        with pytest.raises(ValueError, match=message):
            publish_recording_subject_mask_bundle(
                raw_run=f"raw_refused_{label}",
                refined_run=f"refined_refused_{label}",
                quality_run=f"quality_refused_{label}",
                cache_run=f"cache_refused_{label}",
                bundle_id=f"bundle_refused_{label}",
                local_output_root=tmp_path / f"refused_outputs_{label}",
                quality_scratch_root=tmp_path / f"refused_scratch_{label}",
                quality_partition_roots=roots,
                **({} if recipe is None else {"quality_recipe": recipe}),
                **common,
            )
    published = zarr.open_group(str(fixture["analysis"]), mode="r", use_consolidated=False)
    assert "subject_mask_quality_runs" not in published

    result = publish_recording_subject_mask_bundle(
        raw_run="raw_conn",
        refined_run="refined_conn",
        quality_run="quality_conn",
        cache_run="cache_conn",
        bundle_id="bundle_conn",
        local_output_root=tmp_path / "outputs",
        quality_scratch_root=tmp_path / "scratch",
        quality_partition_roots=fixture["connectivity"],
        quality_recipe=CONN_ID,
        **common,
    )
    assert result["publication_execution"]["quality_source_mode"] == (
        "receipt_bound_worker_partitions"
    )
    published = zarr.open_group(str(fixture["analysis"]), mode="r", use_consolidated=False)
    quality = published["subject_mask_quality_runs/quality_conn"]
    manifest = quality.attrs["run_manifest"]
    assert manifest["schema_version"] == 3
    assert "source_raw_subject_mask_snapshot" not in manifest["payload"]
    assert manifest["payload"]["policy"]["policy_id"] == CONN_ID
    assembly = manifest["payload"]["write_receipt"]["worker_assembly"]
    assert assembly["schema_version"] == 2
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    # The adopted partitions were made with the default connectivity policy;
    # a manifest declaring any other policy is refused by the validator.
    changed = SubjectV1LrEyePairConnectivityQualityPolicy(
        base_policy=SubjectV1LrObservationQualityPolicy(
            maximum_outside_body_fraction=0.01
        )
    )
    forged = copy.deepcopy(dict(manifest))
    forged["payload"]["policy"] = changed.as_manifest()
    changed_profile = eye_pair_connectivity_quality_profile_for_policy(changed)
    forged["payload"]["logical_schema"]["profile"] = changed_profile.as_manifest()
    document = forged["payload"]["logical_content"]["document"]
    document["profile_digest"] = changed_profile.profile_digest
    document["policy_digest"] = changed_profile.policy_digest
    forged["payload"]["logical_content"]["digest"] = canonical_json_sha256(document)
    forged["payload_digest"] = canonical_json_sha256(forged["payload"])
    assert validate_subject_mask_quality_run_manifest(forged) == (
        "subject-mask quality worker assembly policy differs from the publication "
        "policy",
    )
    flags = np.asarray(quality["observation_quality_flags"][...])
    usable = np.asarray(quality["proposed_observation_usable"][...])
    assert flags[rb.CUT] & FLAG and not usable[rb.CUT]
    assert usable[rb.CLEAN] and usable[rb.SHAVED] and usable[3]
    bundle = published[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_conn"].attrs[
        "run_manifest"
    ]
    assert bundle["schema_version"] == 4
    activated = command.activate_recording_bundle(
        analysis_zarr=fixture["analysis"], bundle_id="bundle_conn", apply=True
    )
    assert activated["status"] == "activated"


def test_clip_package_evidence_builds_a_connectivity_partition(tmp_path: Path) -> None:
    from fisheye.utils import finalize_subject_mask_clip_package as clip
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

    draft = rec._draft(  # noqa: SLF001
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
        split_eye_registry=True,
    )
    rb._rewrite_draft_surfaces(draft)  # noqa: SLF001
    rec._install_crop_v2(draft)  # noqa: SLF001
    rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    rec._install_worker_sampled_contours(  # noqa: SLF001
        draft, refined_runs=("refined_clip_a", "refined_clip_b")
    )
    root = zarr.open_group(str(draft), mode="r", use_consolidated=False)
    clip._build_publication_evidence(  # noqa: SLF001
        root=root,
        staged_zarr=draft,
        raw_run=root["subject_mask_shard_runs/raw_clip_a"],
        refined_run=root["refined_subject_masks_runs/refined_clip_a"],
        crop_run=root["crop_runs/crop_001"],
        producer_commit="c" * 40,
        work_unit_id="unit_0",
        work_unit_index=0,
        source_clip_id="clip_0",
        source_clip_index=0,
        global_frame_start=0,
        global_frame_stop=1,
        quality_compute_workers=1,
        destination=tmp_path / "evidence_conn",
        quality_recipe=CONN_ID,
    )
    receipt = json.loads(
        (tmp_path / "evidence_conn/quality_partition/receipt.json").read_text()
    )
    assert receipt["schema_version"] == 2
    assert "source_raw_worker" not in receipt["payload"]
    assert receipt["payload"]["quality_profile"]["profile_id"] == CONN_ID
    arrays = load_subject_mask_quality_partition_arrays(
        tmp_path / "evidence_conn/quality_partition"
    )
    assert np.asarray(arrays["observation_quality_flags"])[rb.CUT] & FLAG


def test_cli_options_offer_the_recipe_and_keep_the_default(tmp_path: Path) -> None:
    from fisheye.cluster.subject_masks import (
        publish_receipt_composed_bundle as composed,
    )
    from fisheye.cluster.subject_masks import publish_recording_bundle as recording
    from fisheye.utils import finalize_subject_mask_clip_package as clip

    for parser in (
        recording._build_parser(),  # noqa: SLF001
        composed._parser(),  # noqa: SLF001
        clip.build_arg_parser(),
    ):
        action = next(
            item
            for item in parser._actions  # noqa: SLF001
            if item.dest == "quality_recipe"
        )
        assert action.default is None
        assert CONN_ID in tuple(action.choices)
    # Unlike the raw-agreement recipe, this one needs no --cache-run; it is
    # still refused before any work when the draft does not exist.
    with pytest.raises(ValueError, match="receipt-composed publication evidence"):
        clip.finalize_subject_mask_clip_package(
            source_zarr=tmp_path / "missing.zarr",
            subject_shard_run="r",
            target_crop_run="c",
            refined_run="f",
            package_path=tmp_path / "p.tar.gz",
            quality_recipe=CONN_ID,
        )


@pytest.mark.parametrize("scope", ["full", "downstream"])
def test_clipped_planner_renders_this_recipe_only_when_selected(
    tmp_path: Path, monkeypatch, scope: str
) -> None:
    plan = rb._clipped_plan_with_recipe(  # noqa: SLF001
        tmp_path / "conn", monkeypatch, CONN_ID, workflow_scope=scope
    )
    assert plan.to_json()["subject_mask_quality_recipe"] == CONN_ID
    workflow = plan.lsf_workflow.to_json()
    packages = rb._commands(  # noqa: SLF001
        workflow, "fisheye.utils.finalize_subject_mask_clip_package"
    )
    publishers = rb._commands(  # noqa: SLF001
        workflow, "fisheye.cluster.subject_masks.publish_receipt_composed_bundle"
    )
    assert packages and publishers
    for command_line in (*packages, *publishers):
        assert rb._recipe_args(command_line) == [CONN_ID]  # noqa: SLF001
    with pytest.raises(ValueError, match="applies only to workflow scopes"):
        rb._clipped_plan_with_recipe(  # noqa: SLF001
            tmp_path / "kp", monkeypatch, CONN_ID, workflow_scope="keypoints"
        )


def test_whole_recording_planner_renders_this_recipe_only_when_selected(
    tmp_path: Path, monkeypatch
) -> None:
    from tests.unit.fisheye.test_eye_assignment_method_planners import (
        _whole_recording_plan,
    )

    plan = _whole_recording_plan(
        tmp_path / "conn", monkeypatch, mask_quality_recipe=CONN_ID
    )
    publishers = rb._commands(  # noqa: SLF001
        plan.to_json(), "fisheye.cluster.subject_masks.publish_recording_bundle"
    )
    assert publishers
    for command_line in publishers:
        assert rb._recipe_args(command_line) == [CONN_ID]  # noqa: SLF001


# --- Frozen bytes and kernel output (later recipes wrap this one) ------------

# sha256 of the canonical JSON of the full persisted policy record.
GOLDEN_CONNECTIVITY_POLICY_MANIFEST_DIGEST = (
    "21e90eb8f65a65b67b5d712557d3b09d72d7aa17c877a60aef5b5c325ee9d8b1"
)
# sha256 over dtype string, shape and C-order bytes of each kernel output on
# ``_frozen_block()``.
GOLDEN_CONNECTIVITY_KERNEL_ARRAY_DIGESTS = {
    "component_metric_values": (
        "3d23f8a7be4bd5df79913a902335ddc66165ee37a63f36a74d0a0a17de1dfc1d"
    ),
    "component_metric_valid": (
        "bd6b62428773905cb06dcc2a8e2d5dc27b59fcb862be0974aa2657ac6ae6f537"
    ),
    "observation_metric_values": (
        "d0355de641b0716f3eff4e18a035c40e5adb8710ad25e3178442928077f32b5f"
    ),
    "observation_metric_valid": (
        "3b34b08dde0bb74502196265b46ad437acb346864ee5fc39962a2a6ac9643b09"
    ),
    "component_quality_flags": (
        "a5830b518be6cdc94afda066345974fd329a6a0d8cbd8b9bcb2bf3a832deb712"
    ),
    "observation_quality_flags": (
        "2d729ce4d6d708eb4d20f97e2adf15da2dfb69341a0ac70406bac66b6876662d"
    ),
    "proposed_component_usable": (
        "1f42cf78e905f7752f13e7453c2c67de601e3dc5b055219d6834d7fd6f96b7af"
    ),
    "proposed_observation_usable": (
        "be5302163b7b246075c347fe7f17124a04f29a89cafb46d5b61f311d86aef8a4"
    ),
}


def _frozen_block() -> np.ndarray:
    """A fixed block: clean, fused, one eye empty, eye over the body edge,
    body a wall line beside the organs, swim bladder absent, all organs
    absent, body absent."""

    empty = np.zeros((H, W), dtype=np.uint8)
    clean = _row(_plane(BLOB_A), _plane(BLOB_B))
    fused = _row(_plane(A_LEFT_HALF), _plane(A_RIGHT_HALF))
    one_eye = _row(_plane(BLOB_A), empty)
    over_edge = _row(_plane(BLOB_A), _plane(BLOB_B))
    over_edge[BODY] = 0
    over_edge[BODY, 2:22, 5:22] = 1  # left eye's first column is outside
    wall = _row(_plane(BLOB_A), _plane(BLOB_B))
    wall[BODY] = 0
    wall[BODY, 22, 0:W] = 1
    no_bladder = _row(_plane(BLOB_A), _plane(BLOB_B))
    no_bladder[BLADDER] = 0
    no_organs = _row(empty, empty)
    no_organs[BLADDER] = 0
    no_body = _row(_plane(BLOB_A), _plane(BLOB_B))
    no_body[BODY] = 0
    return _block(
        clean, fused, one_eye, over_edge, wall, no_bladder, no_organs, no_body
    )


def _kernel_array_digests(payload) -> dict[str, str]:  # noqa: ANN001
    import hashlib

    digests = {}
    for path, values in payload.as_arrays().items():
        array = np.ascontiguousarray(values)
        digest = hashlib.sha256()
        digest.update(f"{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.view(np.uint8).tobytes())
        digests[path] = digest.hexdigest()
    return digests


def test_connectivity_policy_record_and_kernel_output_are_frozen() -> None:
    policy = SubjectV1LrEyePairConnectivityQualityPolicy()
    assert policy.policy_digest == GOLDEN_CONNECTIVITY_POLICY_DIGEST
    assert canonical_json_sha256(policy.as_manifest()) == (
        GOLDEN_CONNECTIVITY_POLICY_MANIFEST_DIGEST
    )
    assert eye_pair_connectivity_quality_profile_for_policy(policy).profile_digest == (
        GOLDEN_CONNECTIVITY_PROFILE_DIGEST
    )
    payload = _compute(_frozen_block())
    assert _kernel_array_digests(payload) == GOLDEN_CONNECTIVITY_KERNEL_ARRAY_DIGESTS
