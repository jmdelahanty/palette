"""Raw-agreement subject-mask quality recipe (in-memory arrays only)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fisheye.refinement.subject_eye_assignment import (
    DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO,
)
from fisheye.refinement.subject_mask_finalization import (
    default_eyes_union_policy,
    finalize_component_mask,
)
from fisheye.shared.mask_geometry import DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS
from fisheye.shared.mask_probability_encoding import (
    PROBABILITY_ENCODING_LINEAR_UINT8,
    decode_probability_values,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    validate_subject_mask_quality_run_manifest,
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
    COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION,
    COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION,
    COMPONENT_FLAG_RAW_SOURCE_COMPONENT_UNAVAILABLE,
    COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE,
    DEFAULT_MINIMUM_EYE_PAIR_AREA_RATIO,
    DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_AREA_PX,
    DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_FRACTION_OF_LARGEST,
    DEFAULT_SHAVED_EYE_RECORDED_KEPT_FRACTION,
    DEFAULT_SHAVED_EYE_UNUSABLE_KEPT_FRACTION,
    OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION,
    OBSERVATION_FLAG_EYE_PAIR_AREA_IMBALANCE,
    OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB,
    OBSERVATION_FLAG_EYE_PAIR_SEPARATION_BELOW_MINIMUM,
    OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB,
    OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED,
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID,
    SubjectV1LrRawAgreementQualityPolicy,
    compute_subject_mask_raw_agreement_quality_block,
    raw_agreement_quality_profile_for_policy,
    raw_eyes_union_foreground_from_probabilities,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY,
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE,
    default_subject_mask_quality_recipe,
    require_persisted_quality_recipe,
    resolve_subject_mask_quality_recipe,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    _FORBIDDEN_METRIC_TOKENS,
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
    SubjectMaskQualityDimensions,
    SubjectMaskQualityMetricDefinition,
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry

H = W = 24
BODY, LEFT, RIGHT, BLADDER = range(4)
BASE_COMPONENT_METRICS = 8
BASE_OBSERVATION_METRICS = 7
FROZEN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "subject_mask_quality_preservation"
)

# First values of the provisional recipe.  Not yet persisted anywhere; a
# change before stage 3 must update these deliberately.
GOLDEN_RAW_AGREEMENT_POLICY_DIGEST = (
    "55fac4469ee194b4e5a74ae93e6c795637f9306e81fac4887eb07465be4d6384"
)
GOLDEN_RAW_AGREEMENT_PROFILE_DIGEST = (
    "e41bae6d06ed4f9c3fe81daae0ab4051f39d6c61bbac6b5096fc6ccd869410fc"
)

# 6x6 raw eye blobs (36 px each) inside a body that covers rows 2..21.
BLOB_A = (slice(4, 10), slice(4, 10))
BLOB_B = (slice(4, 10), slice(14, 20))
BLOB_C = (slice(12, 18), slice(14, 20))
A_LEFT_HALF = (slice(4, 10), slice(4, 7))
A_RIGHT_HALF = (slice(4, 10), slice(7, 10))


def _components() -> SubjectMaskComponentRegistry:
    return SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS)


def _plane(*regions: tuple[slice, slice]) -> np.ndarray:
    plane = np.zeros((H, W), dtype=bool)
    for region in regions:
        plane[region] = True
    return plane


def _row(
    *, left: np.ndarray, right: np.ndarray, raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    masks = np.zeros((4, H, W), dtype=np.uint8)
    masks[BODY, 2:22, 2:22] = 1
    masks[LEFT] = left
    masks[RIGHT] = right
    masks[BLADDER, 19:21, 10:12] = 1
    return masks, raw


def _block(
    rows: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    masks = np.stack([row[0] for row in rows]).astype(np.uint8)
    raw = np.stack([row[1] for row in rows]).astype(bool)
    return np.ascontiguousarray(masks), raw


def _compute(masks: np.ndarray, raw: np.ndarray | None, **policy_kwargs):
    return compute_subject_mask_raw_agreement_quality_block(
        masks,
        available_channels=np.ones((4,), dtype=bool),
        components=_components(),
        policy=SubjectV1LrRawAgreementQualityPolicy(**policy_kwargs),
        raw_eyes_union_foreground=raw,
    )


def _obs(payload, row: int, offset: int) -> float:
    return float(
        payload.observation_metric_values[row, BASE_OBSERVATION_METRICS + offset]
    )


def _comp(payload, row: int, channel: int, offset: int) -> float:
    return float(
        payload.component_metric_values[row, channel, BASE_COMPONENT_METRICS + offset]
    )


def _assert_schema_valid(payload, n_rois: int) -> None:
    components = _components()
    profile = raw_agreement_quality_profile_for_policy(
        SubjectV1LrRawAgreementQualityPolicy()
    )
    keys = np.arange(1, n_rois + 1, dtype=np.uint64)
    frames = np.arange(n_rois, dtype=np.int64)
    arrays = {
        "instance_key": keys,
        "source_mask_row_ids": np.arange(n_rois, dtype=np.int64),
        "source_acquisition_frame_index": frames,
        "frame_row_offsets": np.arange(n_rois + 1, dtype=np.int64),
        **payload.as_arrays(),
    }
    SUBJECT_MASK_QUALITY_SCHEMA_V1.require(
        arrays,
        dimensions=SubjectMaskQualityDimensions(
            n_frames=n_rois,
            n_rois=n_rois,
            n_channels=4,
            roi_height=H,
            roi_width=W,
            n_component_metrics=len(profile.component_metrics),
            n_observation_metrics=len(profile.observation_metrics),
        ),
        components=components,
        profile=profile,
        source_mask_arrays={
            "instance_key": keys,
            "source_acquisition_frame_index": frames,
            "available_channels": np.ones((4,), dtype=bool),
        },
    )


def _assert_base_prefix_identical(masks: np.ndarray, payload) -> None:
    base = compute_subject_mask_quality_block(
        masks,
        available_channels=np.ones((4,), dtype=bool),
        components=_components(),
    )
    for path in (
        "component_metric_values",
        "component_metric_valid",
    ):
        observed = getattr(payload, path)[:, :, :BASE_COMPONENT_METRICS]
        np.testing.assert_array_equal(observed, getattr(base, path))
    for path in ("observation_metric_values", "observation_metric_valid"):
        observed = getattr(payload, path)[:, :BASE_OBSERVATION_METRICS]
        np.testing.assert_array_equal(observed, getattr(base, path))
    np.testing.assert_array_equal(
        payload.component_quality_flags & np.uint16(0x1F),
        base.component_quality_flags,
    )
    np.testing.assert_array_equal(
        payload.observation_quality_flags & np.uint16(0x7F),
        base.observation_quality_flags,
    )


def test_halves_of_one_blob_with_an_unlabelled_blob_are_unusable() -> None:
    masks, raw = _block(
        [
            _row(
                left=_plane(A_LEFT_HALF),
                right=_plane(A_RIGHT_HALF),
                raw=_plane(BLOB_A, BLOB_B),
            )
        ]
    )
    payload = _compute(masks, raw)
    flags = int(payload.observation_quality_flags[0])

    assert flags & OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
    assert flags & OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
    assert flags & OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED
    assert not bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].tolist() == [True, False, False, True]
    assert _obs(payload, 0, 0) == 2.0  # sizeable raw blobs
    assert _obs(payload, 0, 1) == 1.0  # blobs carrying both labels
    assert _obs(payload, 0, 2) == 1.0  # unlabelled sizeable blobs
    assert _obs(payload, 0, 3) == pytest.approx(0.5)
    assert _obs(payload, 0, 4) == pytest.approx(0.5)
    assert _obs(payload, 0, 5) == pytest.approx(3.0 / (2.0 * np.sqrt(18.0 / np.pi)))
    assert _obs(payload, 0, 6) == 1.0
    for eye in (LEFT, RIGHT):
        assert _comp(payload, 0, eye, 0) == 2.0
        assert _comp(payload, 0, eye, 1) == 1.0
        assert _comp(payload, 0, eye, 2) == pytest.approx(0.5)
        assert _comp(payload, 0, eye, 3) == pytest.approx(0.5)
        # Both eyes share one primary blob: the shaved rule is not evaluated;
        # this row is unusable through the cut-eye and fused-pair rules.
        assert not int(payload.component_quality_flags[0, eye]) & (
            COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION
            | COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
        )
    assert not flags & OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
    # The existing profile alone calls this row clean.
    base = compute_subject_mask_quality_block(
        masks, available_channels=np.ones((4,), dtype=bool), components=_components()
    )
    assert bool(base.proposed_observation_usable[0])
    assert base.proposed_component_usable[0].all()
    _assert_base_prefix_identical(masks, payload)
    _assert_schema_valid(payload, 1)


def test_two_blobs_with_one_label_each_are_clean() -> None:
    masks, raw = _block(
        [_row(left=_plane(BLOB_A), right=_plane(BLOB_B), raw=_plane(BLOB_A, BLOB_B))]
    )
    payload = _compute(masks, raw)

    assert int(payload.observation_quality_flags[0]) == 0
    assert int(np.bitwise_or.reduce(payload.component_quality_flags[0])) == 0
    assert bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].all()
    assert _obs(payload, 0, 1) == 0.0
    assert _obs(payload, 0, 2) == 0.0
    assert _obs(payload, 0, 3) == 0.0
    assert _obs(payload, 0, 4) == pytest.approx(1.0)
    assert _obs(payload, 0, 5) == pytest.approx(10.0 / (2.0 * np.sqrt(36.0 / np.pi)))
    for eye in (LEFT, RIGHT):
        assert _comp(payload, 0, eye, 1) == 1.0
        assert _comp(payload, 0, eye, 2) == 1.0
    _assert_schema_valid(payload, 1)


def test_one_fused_blob_split_along_a_midline_is_unusable() -> None:
    masks, raw = _block(
        [
            _row(
                left=_plane(A_LEFT_HALF),
                right=_plane(A_RIGHT_HALF),
                raw=_plane(BLOB_A),
            )
        ]
    )
    payload = _compute(masks, raw)
    flags = int(payload.observation_quality_flags[0])

    # The fused pair fails on its own reason; the cut-eye reason (another
    # sizeable raw blob left unlabelled) does not apply.
    assert flags & OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
    assert flags & OBSERVATION_FLAG_EYE_PAIR_SEPARATION_BELOW_MINIMUM
    assert not flags & (
        OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
        | OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED
        | OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
    )
    assert not bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].tolist() == [True, False, False, True]
    assert _obs(payload, 0, 1) == 1.0  # blobs carrying both labels
    profile = raw_agreement_quality_profile_for_policy(
        SubjectV1LrRawAgreementQualityPolicy()
    )
    assert profile.observation_flag_map[OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB] == (
        "eye_pair_shares_raw_blob"
    )
    # The existing profile alone calls this row clean.
    base = compute_subject_mask_quality_block(
        masks, available_channels=np.ones((4,), dtype=bool), components=_components()
    )
    assert bool(base.proposed_observation_usable[0])
    assert base.proposed_component_usable[0].all()
    _assert_base_prefix_identical(masks, payload)
    _assert_schema_valid(payload, 1)


def test_touching_eyes_on_separate_raw_blobs_are_not_a_fused_pair() -> None:
    # Diagonal neighbours are 8-connected, so the raw blobs stay apart only
    # with a full background gap; a one-pixel gap keeps two blobs.
    left_blob = (slice(4, 10), slice(4, 9))
    right_blob = (slice(4, 10), slice(10, 15))
    masks, raw = _block(
        [
            _row(
                left=_plane(left_blob),
                right=_plane(right_blob),
                raw=_plane(left_blob, right_blob),
            )
        ]
    )
    payload = _compute(masks, raw)
    flags = int(payload.observation_quality_flags[0])

    assert not flags & (
        OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
        | OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
    )
    assert _obs(payload, 0, 0) == 2.0
    assert _obs(payload, 0, 1) == 0.0
    assert bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].all()
    _assert_schema_valid(payload, 1)


def test_fused_pair_reason_needs_both_eyes_to_label_the_blob() -> None:
    """The shaved-eye skip and the fused-pair rule share one predicate.

    The right eye's largest raw share is BLOB_A, but most of its pixels lie
    outside the raw foreground, so it labels no blob.  The pair is not a
    fused pair; each eye's kept fraction of BLOB_A is then evaluated, so
    the row cannot escape both rules.
    """

    right = _plane(A_RIGHT_HALF)  # 18 px inside BLOB_A
    right[12:16, 4:10] = True  # 24 px outside the raw foreground
    masks, raw = _block(
        [_row(left=_plane(A_LEFT_HALF), right=right, raw=_plane(BLOB_A))]
    )
    payload = _compute(masks, raw)
    flags = int(payload.observation_quality_flags[0])

    assert _comp(payload, 0, RIGHT, 1) == pytest.approx(18.0 / 42.0)
    assert _obs(payload, 0, 1) == 0.0
    assert not flags & OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
    assert flags & OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
    for eye in (LEFT, RIGHT):
        assert int(payload.component_quality_flags[0, eye]) & (
            COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
        )
    assert not bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].tolist() == [True, False, False, True]
    _assert_schema_valid(payload, 1)


def test_three_blobs_with_a_labelled_pair_are_recorded_only() -> None:
    masks, raw = _block(
        [
            _row(
                left=_plane(BLOB_A),
                right=_plane(BLOB_B),
                raw=_plane(BLOB_A, BLOB_B, BLOB_C),
            )
        ]
    )
    payload = _compute(masks, raw)
    flags = int(payload.observation_quality_flags[0])

    assert flags == OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED
    assert bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].all()
    assert _obs(payload, 0, 0) == 3.0
    assert _obs(payload, 0, 2) == 1.0
    assert _obs(payload, 0, 3) == pytest.approx(1.0 / 3.0)
    _assert_schema_valid(payload, 1)


def test_blob_below_the_size_floor_is_ignored() -> None:
    tiny = (slice(14, 16), slice(4, 10))  # 12 px < 13 px floor
    small_relative = (slice(12, 15), slice(14, 19))  # 15 px < 0.30 * 64 px
    big_a = (slice(3, 11), slice(3, 11))  # 64 px
    big_a_left = (slice(3, 11), slice(3, 7))
    big_a_right = (slice(3, 11), slice(7, 11))
    big_b = (slice(3, 11), slice(13, 21))
    masks, raw = _block(
        [
            _row(
                left=_plane(A_LEFT_HALF),
                right=_plane(A_RIGHT_HALF),
                raw=_plane(BLOB_A, tiny),
            ),
            _row(
                left=_plane(big_a_left),
                right=_plane(big_a_right),
                raw=_plane(big_a, small_relative),
            ),
            _row(
                left=_plane(big_a),
                right=_plane(big_b),
                raw=_plane(big_a, big_b, small_relative),
            ),
        ]
    )
    payload = _compute(masks, raw)

    for row in range(3):
        flags = int(payload.observation_quality_flags[row])
        assert not flags & OBSERVATION_FLAG_SIZEABLE_RAW_EYE_BLOB_UNLABELLED
        assert not flags & (
            OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
        )
        assert _obs(payload, row, 2) == 0.0
    # Rows 0 and 1 are fused pairs (halves of one raw blob): unusable for that
    # reason alone; the ignored small blob does not add the cut-eye reason.
    for row in (0, 1):
        assert int(payload.observation_quality_flags[row]) & (
            OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
        )
    assert payload.proposed_observation_usable.tolist() == [False, False, True]
    assert [_obs(payload, row, 0) for row in range(3)] == [1.0, 1.0, 2.0]
    assert DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_AREA_PX == 13
    assert DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_FRACTION_OF_LARGEST == 0.30

    # The floor is a digest-bound policy input: lowering it exposes the blob.
    lowered = _compute(
        masks,
        raw,
        raw_eye_sizeable_blob_minimum_area_px=4,
        raw_eye_sizeable_blob_minimum_fraction_of_largest=0.0,
    )
    assert not bool(lowered.proposed_observation_usable[0])
    assert int(lowered.observation_quality_flags[0]) & (
        OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
    )
    # Two labelled blobs plus an exposed third blob stay recorded only.
    assert bool(lowered.proposed_observation_usable[2])
    _assert_schema_valid(payload, 3)


def test_stored_pixels_outside_the_raw_foreground_are_recorded() -> None:
    left = _plane(BLOB_A)
    left[11, 5] = True  # one stored pixel outside the raw foreground
    masks, raw = _block(
        [_row(left=left, right=_plane(BLOB_B), raw=_plane(BLOB_A, BLOB_B))]
    )
    payload = _compute(masks, raw)

    assert int(payload.component_quality_flags[0, LEFT]) & (
        COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE
    )
    assert not int(payload.component_quality_flags[0, RIGHT]) & (
        COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE
    )
    assert _comp(payload, 0, LEFT, 1) == pytest.approx(36.0 / 37.0)
    assert _comp(payload, 0, LEFT, 2) == pytest.approx(37.0 / 36.0)
    # Kept fraction counts only stored pixels inside the blob: capped at 1.
    assert _comp(payload, 0, LEFT, 3) == 1.0
    assert bool(payload.proposed_observation_usable[0])
    assert payload.proposed_component_usable[0].all()
    _assert_schema_valid(payload, 1)


def test_raw_channel_unavailable_records_and_leaves_existing_proposals() -> None:
    masks, _raw = _block(
        [
            _row(
                left=_plane(A_LEFT_HALF),
                right=_plane(A_RIGHT_HALF),
                raw=_plane(BLOB_A, BLOB_B),
            )
        ]
    )
    payload = _compute(masks, None)
    base = compute_subject_mask_quality_block(
        masks, available_channels=np.ones((4,), dtype=bool), components=_components()
    )

    for eye in (LEFT, RIGHT):
        assert int(payload.component_quality_flags[0, eye]) & (
            COMPONENT_FLAG_RAW_SOURCE_COMPONENT_UNAVAILABLE
        )
        assert not int(payload.component_quality_flags[0, eye]) & (
            COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION
            | COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
        )
        for offset in range(4):
            assert np.isnan(_comp(payload, 0, eye, offset))
            assert not payload.component_metric_valid[
                0, eye, BASE_COMPONENT_METRICS + offset
            ]
    for channel in (BODY, BLADDER):
        assert int(payload.component_quality_flags[0, channel]) == int(
            base.component_quality_flags[0, channel]
        )
    for offset in range(5):
        assert np.isnan(_obs(payload, 0, offset))
    # Stored-pair geometry needs no raw source and is still measured.
    assert np.isfinite(_obs(payload, 0, 5)) and np.isfinite(_obs(payload, 0, 6))
    np.testing.assert_array_equal(
        payload.proposed_component_usable, base.proposed_component_usable
    )
    np.testing.assert_array_equal(
        payload.proposed_observation_usable, base.proposed_observation_usable
    )
    _assert_base_prefix_identical(masks, payload)
    _assert_schema_valid(payload, 1)

    with pytest.raises(ValueError, match="bool\\[N,H,W\\]"):
        _compute(masks, np.zeros((1, H, W), dtype=np.uint8))
    with pytest.raises(ValueError, match="bool\\[N,H,W\\]"):
        _compute(masks, np.zeros((2, H, W), dtype=bool))


def test_area_imbalance_is_recorded_only() -> None:
    small_b = (slice(4, 7), slice(14, 17))  # 9 px vs 36 px
    masks, raw = _block(
        [_row(left=_plane(BLOB_A), right=_plane(small_b), raw=_plane(BLOB_A, small_b))]
    )
    payload = _compute(masks, raw)

    assert int(payload.observation_quality_flags[0]) & (
        OBSERVATION_FLAG_EYE_PAIR_AREA_IMBALANCE
    )
    assert _obs(payload, 0, 6) == pytest.approx(0.25)
    assert bool(payload.proposed_observation_usable[0])


SHAVED_RECORDED = COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_RECORDED_FRACTION
SHAVED_UNUSABLE = COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
SHAVED_OBSERVATION = OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION


def _shaved_left_row(blob: tuple[slice, slice], *drop: tuple[int, int]):
    """Stored left eye = raw blob minus ``drop`` pixels; right eye = BLOB_C whole."""

    left = _plane(blob)
    for y, x in drop:
        assert left[y, x]
        left[y, x] = False
    return _row(left=left, right=_plane(BLOB_C), raw=_plane(blob, BLOB_C))


def test_shaved_eye_kept_fraction_flags_and_proposals() -> None:
    blob40 = (slice(4, 8), slice(4, 14))  # 40 px
    column_12 = [(y, 12) for y in range(4, 8)]
    column_13 = [(y, 13) for y in range(4, 8)]
    masks, raw = _block(
        [
            _shaved_left_row(blob40),  # 100%
            _shaved_left_row(blob40, (7, 12), (7, 13)),  # 38/40 = 95%
            _shaved_left_row(blob40, *column_12, *column_13),  # 32/40 = 80%
        ]
    )
    payload = _compute(masks, raw)

    assert [_comp(payload, row, LEFT, 3) for row in range(3)] == pytest.approx(
        [1.0, 0.95, 0.80]
    )
    for row in range(3):
        assert _comp(payload, row, RIGHT, 3) == 1.0
        assert not int(payload.component_quality_flags[row, RIGHT]) & (
            SHAVED_RECORDED | SHAVED_UNUSABLE
        )
        assert bool(payload.proposed_component_usable[row, RIGHT])

    # 100%: nothing.
    assert int(payload.component_quality_flags[0, LEFT]) == 0
    assert int(payload.observation_quality_flags[0]) == 0
    assert bool(payload.proposed_observation_usable[0])
    # 95%: recorded only; eye and observation stay usable.
    assert int(payload.component_quality_flags[1, LEFT]) == SHAVED_RECORDED
    assert not int(payload.observation_quality_flags[1]) & SHAVED_OBSERVATION
    assert bool(payload.proposed_component_usable[1, LEFT])
    assert bool(payload.proposed_observation_usable[1])
    # 80%: both flags; only the shaved eye unusable; observation unusable.
    assert int(payload.component_quality_flags[2, LEFT]) == (
        SHAVED_RECORDED | SHAVED_UNUSABLE
    )
    assert int(payload.observation_quality_flags[2]) & SHAVED_OBSERVATION
    assert payload.proposed_component_usable[2].tolist() == [True, False, True, True]
    assert not bool(payload.proposed_observation_usable[2])

    # The existing profile alone calls all three rows clean.
    base = compute_subject_mask_quality_block(
        masks, available_channels=np.ones((4,), dtype=bool), components=_components()
    )
    assert base.proposed_observation_usable.all()
    assert base.proposed_component_usable.all()
    _assert_base_prefix_identical(masks, payload)
    _assert_schema_valid(payload, 3)

    # Thresholds are digest-bound policy inputs.
    relaxed = _compute(
        masks,
        raw,
        shaved_eye_recorded_kept_fraction=0.79,
        shaved_eye_unusable_kept_fraction=0.79,
    )
    assert int(relaxed.component_quality_flags[2, LEFT]) == 0
    assert relaxed.proposed_observation_usable.all()


def test_shaved_eye_thresholds_are_strict_at_the_boundary() -> None:
    blob50 = (slice(4, 9), slice(4, 14))  # 50 px
    column_13 = [(y, 13) for y in range(4, 9)]
    masks, raw = _block(
        [
            _shaved_left_row(blob50, (8, 13)),  # 49/50 = 0.98 exactly
            _shaved_left_row(blob50, (8, 13), (8, 12)),  # 48/50 = 0.96
            _shaved_left_row(blob50, *column_13),  # 45/50 = 0.90 exactly
            _shaved_left_row(blob50, *column_13, (8, 12)),  # 44/50 = 0.88
        ]
    )
    payload = _compute(masks, raw)
    left_flags = [int(payload.component_quality_flags[row, LEFT]) for row in range(4)]

    assert DEFAULT_SHAVED_EYE_RECORDED_KEPT_FRACTION == 0.98
    assert DEFAULT_SHAVED_EYE_UNUSABLE_KEPT_FRACTION == 0.90
    # A ratio exactly equal to a threshold is NOT below it.
    assert left_flags == [
        0,
        SHAVED_RECORDED,
        SHAVED_RECORDED,
        SHAVED_RECORDED | SHAVED_UNUSABLE,
    ]
    assert payload.proposed_observation_usable.tolist() == [True, True, True, False]
    assert payload.proposed_component_usable[:, LEFT].tolist() == [
        True,
        True,
        True,
        False,
    ]
    _assert_schema_valid(payload, 4)


def test_kept_fraction_ignores_stored_pixels_outside_the_raw_blob() -> None:
    blob40 = (slice(4, 8), slice(4, 14))
    left = _plane((slice(4, 8), slice(4, 12)))  # 32 px of the 40 px blob
    left[8, 4:12] = True  # 8 stored pixels outside the raw foreground
    masks, raw = _block(
        [_row(left=left, right=_plane(BLOB_C), raw=_plane(blob40, BLOB_C))]
    )
    payload = _compute(masks, raw)

    # Area over blob area reads a whole eye; the kept fraction does not.
    assert _comp(payload, 0, LEFT, 2) == pytest.approx(1.0)
    assert _comp(payload, 0, LEFT, 3) == pytest.approx(0.8)
    flags = int(payload.component_quality_flags[0, LEFT])
    assert flags & SHAVED_RECORDED and flags & SHAVED_UNUSABLE
    assert flags & COMPONENT_FLAG_STORED_OUTSIDE_RAW_SOURCE
    assert not bool(payload.proposed_observation_usable[0])


def test_fused_blob_split_in_half_is_unusable_but_not_a_shaved_eye() -> None:
    masks, raw = _block(
        [
            _row(
                left=_plane(A_LEFT_HALF),
                right=_plane(A_RIGHT_HALF),
                raw=_plane(BLOB_A),
            ),
            # Unequal split of one fused blob: 12/36 and 24/36.
            _row(
                left=_plane((slice(4, 10), slice(4, 6))),
                right=_plane((slice(4, 10), slice(6, 10))),
                raw=_plane(BLOB_A),
            ),
        ]
    )
    payload = _compute(masks, raw)

    for row in range(2):
        assert int(payload.observation_quality_flags[row]) & (
            OBSERVATION_FLAG_EYE_PAIR_SHARES_RAW_BLOB
        )
        assert not int(payload.observation_quality_flags[row]) & SHAVED_OBSERVATION
        for eye in (LEFT, RIGHT):
            assert _comp(payload, row, eye, 3) < 0.9  # recorded, not evaluated
            assert not int(payload.component_quality_flags[row, eye]) & (
                SHAVED_RECORDED | SHAVED_UNUSABLE
            )
            assert not bool(payload.proposed_component_usable[row, eye])
        assert not bool(payload.proposed_observation_usable[row])
    assert _obs(payload, 0, 4) == pytest.approx(1.0)  # pair-level coverage


def test_thresholding_matches_the_encoding_helper_and_finalizer_at_every_uint8() -> (
    None
):
    values = np.arange(256, dtype=np.uint8).reshape(16, 16)
    threshold = default_eyes_union_policy().threshold
    observed = raw_eyes_union_foreground_from_probabilities(
        values,
        encoding=PROBABILITY_ENCODING_LINEAR_UINT8,
        threshold=threshold,
        source_path="test/mask_probs_roi",
    )
    decoded = decode_probability_values(
        values,
        encoding=PROBABILITY_ENCODING_LINEAR_UINT8,
        source_path="test/mask_probs_roi",
    )
    finalizer_source = finalize_component_mask(
        "eyes_union", decoded, policy=default_eyes_union_policy()
    ).source_mask

    assert observed.dtype == np.dtype(bool)
    np.testing.assert_array_equal(observed, decoded >= threshold)
    np.testing.assert_array_equal(observed, finalizer_source.astype(bool))
    # Plain thresholding: the finalizer's cleanup never runs here.
    assert int(np.count_nonzero(observed)) == 128
    assert not observed.reshape(-1)[127] and observed.reshape(-1)[128]
    for value in range(256):
        single = raw_eyes_union_foreground_from_probabilities(
            np.full((1, 1), value, dtype=np.uint8),
            encoding=PROBABILITY_ENCODING_LINEAR_UINT8,
            threshold=threshold,
            source_path="test/mask_probs_roi",
        )
        assert bool(single[0, 0]) == bool(observed.reshape(-1)[value])
    with pytest.raises(ValueError):
        raw_eyes_union_foreground_from_probabilities(
            values.astype(np.float32),
            encoding=PROBABILITY_ENCODING_LINEAR_UINT8,
            threshold=threshold,
            source_path="test/mask_probs_roi",
        )


def test_new_metric_ids_respect_the_forbidden_token_rule() -> None:
    profile = raw_agreement_quality_profile_for_policy(
        SubjectV1LrRawAgreementQualityPolicy()
    )
    for metric in (*profile.component_metrics, *profile.observation_metrics):
        assert not set(metric.metric_id.split("_")) & _FORBIDDEN_METRIC_TOKENS
    for forbidden in ("eye_pair_track_separation", "raw_eye_temporal_blob_count"):
        with pytest.raises(ValueError, match="observation-local"):
            SubjectMaskQualityMetricDefinition(
                metric_id=forbidden,
                metric_version=1,
                units="count",
                higher_is_worse=True,
                description="forbidden",
            )


def test_new_profile_extends_the_existing_profile_without_changing_it() -> None:
    policy = SubjectV1LrRawAgreementQualityPolicy()
    profile = raw_agreement_quality_profile_for_policy(policy)
    base = quality_profile_for_policy(SubjectV1LrObservationQualityPolicy())

    assert SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID == (
        "subject_v1_lr_raw_agreement_observation_local"
    )
    assert profile.profile_id == SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID
    assert profile.profile_version == 1
    assert profile.policy_digest == policy.policy_digest
    assert policy.policy_digest == GOLDEN_RAW_AGREEMENT_POLICY_DIGEST
    assert profile.profile_digest == GOLDEN_RAW_AGREEMENT_PROFILE_DIGEST
    assert profile.component_metrics[:BASE_COMPONENT_METRICS] == (
        base.component_metrics
    )
    assert profile.observation_metrics[:BASE_OBSERVATION_METRICS] == (
        base.observation_metrics
    )
    assert [
        m.metric_id for m in profile.component_metrics[BASE_COMPONENT_METRICS:]
    ] == [
        "raw_source_sizeable_blob_count_8",
        "stored_fraction_inside_raw_source",
        "stored_area_over_primary_raw_blob_area",
        "primary_raw_blob_fraction_kept_by_stored",
    ]
    assert [
        m.metric_id for m in profile.observation_metrics[BASE_OBSERVATION_METRICS:]
    ] == [
        "raw_eye_sizeable_blob_count_8",
        "raw_eye_blobs_carrying_both_labels_count",
        "raw_eye_unlabelled_sizeable_blob_count",
        "raw_eye_unlabelled_sizeable_blob_area_fraction",
        "eye_pair_stored_area_over_raw_eye_area",
        "eye_pair_centroid_separation_over_equivalent_diameter",
        "eye_pair_area_ratio_smaller_over_larger",
    ]
    for bit, label in base.component_flag_map.items():
        assert profile.component_flag_map[bit] == label
    for bit, label in base.observation_flag_map.items():
        assert profile.observation_flag_map[bit] == label
    assert policy.payload()["base_policy"] == (
        SubjectV1LrObservationQualityPolicy().as_manifest()
    )
    assert policy.payload()["observation_proposal_unusable_flags"][-3:] == [
        "eye_pair_on_one_raw_blob_with_unlabelled_raw_blob",
        "eye_pair_shares_raw_blob",
        "eye_kept_primary_raw_blob_below_unusable_fraction",
    ]
    assert policy.payload()["component_proposal_unusable_observation_flags"] == {
        eye: [
            "eye_pair_on_one_raw_blob_with_unlabelled_raw_blob",
            "eye_pair_shares_raw_blob",
        ]
        for eye in ("eye_left", "eye_right")
    }
    assert "eye_pair_shares_raw_blob" not in policy.payload()["recorded_only_flags"]
    assert "proposes_both_eyes_and_the_observation_unusable" in (
        policy.payload()["eye_pair_shares_raw_blob_rule"]
    )
    assert profile.component_flag_map[128] == (
        "kept_primary_raw_blob_below_recorded_fraction"
    )
    assert profile.component_flag_map[256] == (
        "kept_primary_raw_blob_below_unusable_fraction"
    )
    assert profile.observation_flag_map[4096] == (
        "eye_kept_primary_raw_blob_below_unusable_fraction"
    )
    assert sorted(profile.component_flag_map) == [1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert sorted(profile.observation_flag_map) == [2**bit for bit in range(13)]
    payload = policy.payload()
    assert payload["shaved_eye_recorded_kept_fraction"] == 0.98
    assert payload["shaved_eye_unusable_kept_fraction"] == 0.90
    assert payload["uncalibrated_thresholds"][-2:] == [
        "shaved_eye_recorded_kept_fraction",
        "shaved_eye_unusable_kept_fraction",
    ]
    assert "same_primary_raw_blob" in payload["shaved_eye_shared_primary_blob_rule"]


def test_policy_thresholds_are_digest_bound_and_borrowed_values_match() -> None:
    default = SubjectV1LrRawAgreementQualityPolicy()

    assert DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_AREA_PX == (
        DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS
    )
    assert DEFAULT_RAW_EYE_SIZEABLE_BLOB_MINIMUM_FRACTION_OF_LARGEST == (
        DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO
    )
    assert DEFAULT_MINIMUM_EYE_PAIR_AREA_RATIO == DEFAULT_EYE_PAIR_MINIMUM_AREA_RATIO
    for change in (
        {"raw_eye_sizeable_blob_minimum_area_px": 14},
        {"raw_eye_sizeable_blob_minimum_fraction_of_largest": 0.31},
        {"label_primary_blob_minimum_share": 0.6},
        {"maximum_stored_outside_raw_source_fraction": 0.01},
        {"minimum_eye_pair_separation_over_equivalent_diameter": 0.8},
        {"minimum_eye_pair_area_ratio": 0.2},
        {"shaved_eye_recorded_kept_fraction": 0.97},
        {"shaved_eye_unusable_kept_fraction": 0.85},
        {
            "base_policy": SubjectV1LrObservationQualityPolicy(
                maximum_outside_body_fraction=0.01
            )
        },
    ):
        changed = replace(default, **change)
        assert changed.policy_digest != default.policy_digest
        assert (
            raw_agreement_quality_profile_for_policy(changed).policy_digest
            == changed.policy_digest
        )
    for bad in (
        {"raw_eye_sizeable_blob_minimum_area_px": 0},
        {"raw_eye_sizeable_blob_minimum_fraction_of_largest": 1.5},
        {"label_primary_blob_minimum_share": 0.0},
        {"minimum_eye_pair_separation_over_equivalent_diameter": float("nan")},
    ):
        with pytest.raises(ValueError):
            SubjectV1LrRawAgreementQualityPolicy(**bad)
    for bad in (
        {"shaved_eye_unusable_kept_fraction": 0.0},
        {"shaved_eye_unusable_kept_fraction": -0.1},
        {"shaved_eye_unusable_kept_fraction": 0.99},  # above recorded 0.98
        {"shaved_eye_recorded_kept_fraction": 1.01},
        {"shaved_eye_recorded_kept_fraction": float("nan")},
        {"shaved_eye_unusable_kept_fraction": float("inf")},
    ):
        with pytest.raises(ValueError, match="shaved-eye kept fractions"):
            SubjectV1LrRawAgreementQualityPolicy(**bad)
    # Equal thresholds and the closed upper end are allowed.
    SubjectV1LrRawAgreementQualityPolicy(
        shaved_eye_recorded_kept_fraction=1.0, shaved_eye_unusable_kept_fraction=1.0
    )
    SubjectV1LrRawAgreementQualityPolicy(
        shaved_eye_recorded_kept_fraction=0.9, shaved_eye_unusable_kept_fraction=0.9
    )


def test_existing_profile_is_still_selected_by_default() -> None:
    recipe = resolve_subject_mask_quality_recipe(
        SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID, 1
    )

    assert recipe is SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE
    assert recipe.compute_block is compute_subject_mask_raw_agreement_quality_block
    assert SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY == (
        "subject_v1_lr_observation_local",
        1,
    )
    assert default_subject_mask_quality_recipe().compute_block is (
        compute_subject_mask_quality_block
    )
    assert not recipe.persisted_publication_supported
    with pytest.raises(ValueError, match="do not yet bind"):
        require_persisted_quality_recipe(recipe)


def test_persisted_paths_refuse_the_raw_agreement_recipe(tmp_path: Path) -> None:
    masks, _raw = _block(
        [_row(left=_plane(BLOB_A), right=_plane(BLOB_B), raw=_plane(BLOB_A, BLOB_B))]
    )
    arrays = {
        "masks_roi": masks,
        "instance_key": np.asarray([1], dtype=np.uint64),
        "source_crop_row_ids": np.asarray([0], dtype=np.int64),
        "source_acquisition_frame_index": np.asarray([0], dtype=np.int64),
        "frame_row_offsets": np.asarray([0, 1], dtype=np.int64),
        "available_channels": np.ones((4,), dtype=bool),
    }
    source_manifest = {"schema_id": "palette.refined_subject_mask.test", "v": 1}
    source = SubjectMaskQualitySourceReference(
        run_name="refined_subject_masks_001",
        manifest_digest=canonical_json_sha256(source_manifest),
        dense_array_values_sha256="22" * 32,
        component_registry_digest=canonical_json_sha256(_components().as_manifest()),
        source_array_values_sha256={
            "masks_roi": "22" * 32,
            "instance_key": "23" * 32,
            "source_crop_row_ids": "24" * 32,
            "source_acquisition_frame_index": "25" * 32,
            "frame_row_offsets": "26" * 32,
            "available_channels": "27" * 32,
        },
    )
    shadow_root = tmp_path / "quality"
    with pytest.raises(ValueError, match="do not yet bind"):
        publish_selector_ineligible_subject_mask_quality_snapshot(
            arrays,
            n_frames=1,
            components=_components(),
            source=source,
            source_manifest=source_manifest,
            destination=shadow_root / "refused.zarr",
            run_id="quality_refused",
            shadow_root=shadow_root,
            policy=SubjectV1LrRawAgreementQualityPolicy(),
            created_by="pytest",
        )
    assert not (shadow_root / "refused.zarr").exists()

    manifest = json.loads(
        (FROZEN_DIR / "quality_run_manifest_v2.json").read_text(encoding="utf-8")
    )
    policy = SubjectV1LrRawAgreementQualityPolicy()
    manifest["payload"]["policy"] = policy.as_manifest()
    manifest["payload"]["logical_schema"]["profile"] = (
        raw_agreement_quality_profile_for_policy(policy).as_manifest()
    )
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    # The raw-agreement policy now has its own persisted parser, but a v2
    # manifest binds no raw source, so the recipe is refused there.
    assert "subject-mask quality profile differs from policy builder" in (
        validate_subject_mask_quality_run_manifest(manifest)
    )
