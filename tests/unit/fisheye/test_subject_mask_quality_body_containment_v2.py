"""Body-containment quality recipe: version 1 preservation and version 2.

Version 1 of ``subject_v1_lr_eye_pair_connectivity_body_containment_observation_local``
is frozen here (policy record, profile and kernel bytes on a systematic block)
so that registering version 2 of the same profile id cannot move it.
"""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import numpy as np
import pytest

from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
from fisheye.shared.zarr import subject_mask_quality_body_containment as body_module
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_body_containment import (
    BODY_CONTAINMENT_V2_JUDGED_METRIC_ID,
    BODY_CONTAINMENT_V2_MINIMUM_AGREEING_ORGANS,
    OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY,
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION,
    SubjectV1LrBodyContainmentQualityPolicy,
    SubjectV1LrBodyContainmentV2QualityPolicy,
    body_containment_quality_profile_for_policy,
    body_containment_v2_quality_profile_for_policy,
    compute_subject_mask_body_containment_quality_block,
    compute_subject_mask_body_containment_v2_quality_block,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    SubjectV1LrEyePairConnectivityQualityPolicy,
    compute_subject_mask_eye_pair_connectivity_quality_block,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    body_containment_quality_policy_from_manifest,
    body_containment_v2_quality_policy_from_manifest,
    quality_policy_from_manifest,
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_V1_LR_COMPONENTS,
    SubjectV1LrObservationQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY,
    SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS,
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_RECIPE,
    SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_RECIPE,
    require_persisted_quality_recipe,
    resolve_subject_mask_quality_recipe,
    selected_subject_mask_quality_recipe_name,
    subject_mask_quality_recipe_by_name,
    subject_mask_quality_recipe_for_policy,
    subject_mask_quality_recipe_names,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from tests.unit.fisheye import test_subject_mask_quality_eye_pair_connectivity as conn
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

H = W = conn.H
BODY, LEFT, RIGHT, BLADDER = range(4)
ORGANS = (LEFT, RIGHT, BLADDER)
FLAG = OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
MAX = 8  # max_present_organ_outside_subject_body_fraction

# Organ states of the systematic block: absent, or a 4-pixel organ with
# 0..4 of its pixels outside the stored body (fractions 0, .25, .5, .75, 1).
ABSENT = None
ORGAN_STATES = (ABSENT, 0, 1, 2, 3, 4)
_ORGAN_ROWS = {LEFT: 5, RIGHT: 10, BLADDER: 16}
_ORGAN_COLUMNS = slice(6, 10)


def _components() -> SubjectMaskComponentRegistry:
    return SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS)


def _available(*unavailable: int) -> np.ndarray:
    available = np.ones((4,), dtype=bool)
    for channel in unavailable:
        available[channel] = False
    return available


def organ_row(states: tuple, *, body_empty: bool = False) -> np.ndarray:
    """One row: body the 2..21 square (or empty); each organ a 4-px strip on
    its own row whose first ``state`` pixels are carved out of the body."""

    masks = np.zeros((4, H, W), dtype=np.uint8)
    if not body_empty:
        masks[BODY, 2:22, 2:22] = 1
    for organ, state in zip(ORGANS, states):
        if state is ABSENT:
            continue
        y = _ORGAN_ROWS[organ]
        masks[organ, y, _ORGAN_COLUMNS] = 1
        columns = range(_ORGAN_COLUMNS.start, _ORGAN_COLUMNS.start + int(state))
        for x in columns:
            masks[BODY, y, x] = 0
    return masks


def systematic_rows() -> list[tuple[tuple, bool]]:
    """Every organ-state triple with a body, then every presence triple
    without one."""

    rows = [(states, False) for states in itertools.product(ORGAN_STATES, repeat=3)]
    rows += [
        (states, True) for states in itertools.product((ABSENT, 0), repeat=3)
    ]
    return rows


def systematic_block() -> np.ndarray:
    return conn._block(  # noqa: SLF001
        *(organ_row(states, body_empty=empty) for states, empty in systematic_rows())
    )


def random_block(seed: int = 20261225, n: int = 400) -> np.ndarray:
    """The varied random rows the version 1 kernel test draws."""

    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        row = np.zeros((4, H, W), dtype=np.uint8)
        kind = int(rng.integers(0, 4))
        if kind == 0:
            row[BODY, 1:23, 1:23] = 1
        elif kind == 1:
            row[BODY, int(rng.integers(0, H)), :] = 1
        elif kind == 2:
            y, x = (int(v) for v in rng.integers(0, 16, size=2))
            row[BODY, y : y + 8, x : x + 8] = 1
        for channel in ORGANS:
            for _blob in range(int(rng.integers(0, 3))):
                y, x = (int(value) for value in rng.integers(0, 20, size=2))
                h, w = (int(value) for value in rng.integers(1, 6, size=2))
                row[channel, y : y + h, x : x + w] = 1
        rows.append(row)
    return conn._block(*rows)  # noqa: SLF001


def varied_block() -> np.ndarray:
    return np.concatenate([systematic_block(), random_block(), conn._frozen_block()])  # noqa: SLF001


AVAILABILITIES = {
    "all": (),
    "no_body": (BODY,),
    "no_left": (LEFT,),
    "no_bladder": (BLADDER,),
    "no_organs": (LEFT, RIGHT, BLADDER),
}


def _v1(masks: np.ndarray, available: np.ndarray, policy=None):  # noqa: ANN001
    return compute_subject_mask_body_containment_quality_block(
        masks,
        available_channels=available,
        components=_components(),
        **({} if policy is None else {"policy": policy}),
    )


def _digest(payload) -> str:  # noqa: ANN001
    digest = hashlib.sha256()
    for path, values in sorted(payload.as_arrays().items()):
        array = np.ascontiguousarray(values)
        digest.update(f"{path}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.view(np.uint8).tobytes())
    return digest.hexdigest()


# --- Version 1 is frozen -----------------------------------------------------

GOLDEN_V1_POLICY_DIGEST = (
    "03a71a15048b83168422feaeb6372e8d970ea2b661060ddb6931c4f7f139d155"
)
GOLDEN_V1_PROFILE_DIGEST = (
    "5bf4440263312b67f9fa37abb28215ef6b8300173fa72a00868051736b1bff4a"
)
GOLDEN_V1_POLICY_MANIFEST_DIGEST = (
    "2eb2566c59c91eb97772dbc3f74fbb26b75118882b14ed75b68b8bd607b35335"
)
# sha256 over every kernel output (name, dtype, shape, C-order bytes) of the
# version 1 kernel on ``varied_block()`` per channel availability.
GOLDEN_V1_VARIED_BLOCK_DIGESTS = {
    "all": "8cb0d92e33016106a2eba266397cd726b070323a37520d1047e21ecc577341d9",
    "no_body": "6e61259fa60a11a31c45afaf35a3eb79c8e9181522a45008ce30aee1a5b69a91",
    "no_left": "3496dacc705ed71e344ea046846ae136a715607ec634a345f48d61a1f1590fba",
    "no_bladder": "3ce2d3a611be08e110be3e07e19fc0ff82f7f9711c7c6bfbcfdbd728c78003e7",
    "no_organs": "614038025f0406e8b83dd5511c3b30604ab9ed393537f5a5831958341eb079de",
}


def test_v1_policy_profile_and_kernel_bytes_are_frozen() -> None:
    policy = SubjectV1LrBodyContainmentQualityPolicy()
    profile = body_containment_quality_profile_for_policy(policy)
    assert profile.profile_version == 1
    assert policy.policy_digest == GOLDEN_V1_POLICY_DIGEST
    assert profile.profile_digest == GOLDEN_V1_PROFILE_DIGEST
    assert canonical_json_sha256(policy.as_manifest()) == GOLDEN_V1_POLICY_MANIFEST_DIGEST
    masks = varied_block()
    observed = {
        name: _digest(_v1(masks, _available(*unavailable)))
        for name, unavailable in AVAILABILITIES.items()
    }
    assert observed == GOLDEN_V1_VARIED_BLOCK_DIGESTS


def test_v1_flag_keeps_the_observation_unusable_when_the_base_tolerates_the_organ() -> None:
    """With a base that tolerates up to 0.9 of an organ outside the body, a
    row whose largest present-organ fraction is 0.75 is left clean by the
    base outside flags; only ``present_organ_mostly_outside_subject_body``
    (threshold 0.5) makes its observation unusable.  Deleting that bit from
    the observation-unusable mask would leave the row usable."""

    policy = SubjectV1LrBodyContainmentQualityPolicy(
        base_policy=SubjectV1LrEyePairConnectivityQualityPolicy(
            base_policy=SubjectV1LrObservationQualityPolicy(
                maximum_outside_body_fraction=0.9
            )
        ),
        organ_outside_body_unusable_fraction=0.5,
    )
    masks = conn._block(  # noqa: SLF001
        organ_row((3, 0, 0)),  # 0.75: flagged by this recipe only
        organ_row((2, 0, 0)),  # 0.5: not flagged, usable
        organ_row((0, 0, 0)),  # clean
    )
    payload = _v1(masks, _available(), policy)
    flags = payload.observation_quality_flags.astype(np.int64)
    assert (flags[0] & (2 | 4 | 8)) == 0  # the base outside flags are silent
    # No wrapped observation-unusable bit is set: only FLAG explains it.
    assert (flags[0] & body_module._WRAPPED_OBSERVATION_UNUSABLE_MASK) == 0  # noqa: SLF001
    assert flags[0] & FLAG
    assert not bool(payload.proposed_observation_usable[0])
    assert not bool(payload.proposed_component_usable[0, BODY])
    assert payload.proposed_observation_usable[1:].all()
    assert not (flags[1:] & FLAG).any()


# --- Version 2: the agreement rule -------------------------------------------

BODY_ID = SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID
JUDGED = 9  # present_organs_mostly_outside_subject_body_count


def _v2(masks: np.ndarray, available: np.ndarray, policy=None):  # noqa: ANN001
    return compute_subject_mask_body_containment_v2_quality_block(
        masks,
        available_channels=available,
        components=_components(),
        **({} if policy is None else {"policy": policy}),
    )


def _pair(threshold: float, base_maximum: float = 0.0):
    """Equal-threshold version 1 and version 2 policies."""

    base = SubjectV1LrEyePairConnectivityQualityPolicy(
        base_policy=SubjectV1LrObservationQualityPolicy(
            maximum_outside_body_fraction=base_maximum
        )
    )
    return (
        SubjectV1LrBodyContainmentQualityPolicy(
            base_policy=base, organ_outside_body_unusable_fraction=threshold
        ),
        SubjectV1LrBodyContainmentV2QualityPolicy(
            base_policy=base, organ_outside_body_unusable_fraction=threshold
        ),
    )


def _expected_row(states: tuple, body_empty: bool, body_available: bool, threshold: float):
    """Expected (n, k, judged, largest) for one systematic row."""

    if not body_available:
        return 0, 0, False, None
    fractions = [
        (1.0 if body_empty else state / 4.0)
        for state in states
        if state is not ABSENT
    ]
    n = len(fractions)
    k = sum(1 for value in fractions if np.float64(np.float32(value)) > threshold)
    judged = n == 3 or (n == 2 and k != 1)
    return n, k, judged, (max(fractions) if fractions else None)


@pytest.mark.parametrize("threshold", [0.5, 0.2, 0.0, 0.75])
@pytest.mark.parametrize("body_available", [True, False])
def test_v2_truth_table_over_every_organ_pattern(
    threshold: float, body_available: bool
) -> None:
    rows = systematic_rows()
    masks = systematic_block()
    available = _available() if body_available else _available(BODY)
    v1_policy, v2_policy = _pair(threshold)
    payload = _v2(masks, available, v2_policy)
    seen = set()
    for index, (states, body_empty) in enumerate(rows):
        n, k, judged, largest = _expected_row(states, body_empty, body_available, threshold)
        seen.add((n, k, judged))
        flagged = largest is not None and largest > threshold
        wrapped_body = body_available and not body_empty
        message = f"row {index} states={states} body_empty={body_empty}"
        assert bool(payload.proposed_component_usable[index, BODY]) == (
            wrapped_body and not (judged and k >= 2)
        ), message
        assert bool(payload.observation_metric_valid[index, MAX]) == (n >= 1), message
        if largest is not None:
            assert float(payload.observation_metric_values[index, MAX]) == largest, message
        assert bool(payload.observation_metric_valid[index, JUDGED]) == judged, message
        if judged:
            assert float(payload.observation_metric_values[index, JUDGED]) == float(k)
        else:
            assert np.isnan(payload.observation_metric_values[index, JUDGED]), message
        assert bool(int(payload.observation_quality_flags[index]) & FLAG) == flagged
        if flagged or (judged and k >= 2):
            assert not bool(payload.proposed_observation_usable[index]), message
    # The observation proposal is version 1's, row for row.
    v1 = _v1(masks, available, v1_policy)
    np.testing.assert_array_equal(
        payload.proposed_observation_usable, v1.proposed_observation_usable
    )
    if body_available:
        # Every n in 0..3 and every k in 0..n occurs.
        assert {(n, k) for n, k, _ in seen} == {
            (n, k) for n in range(4) for k in range(n + 1)
        }


def test_v2_named_cases() -> None:
    masks = conn._block(  # noqa: SLF001
        organ_row((4, 4, 4)),  # 0 wall-like: all three outside -> unusable
        organ_row((4, 4, 0)),  # 1 two of three outside -> unusable
        organ_row((4, 0, 0)),  # 2 one of three outside -> judged, usable
        organ_row((4, 4, ABSENT)),  # 3 two present, both outside -> unusable
        organ_row((4, 0, ABSENT)),  # 4 two present, disagree -> not judged
        organ_row((0, 0, ABSENT)),  # 5 two present, both inside -> judged, usable
        organ_row((4, ABSENT, ABSENT)),  # 6 one present outside -> not judged
        organ_row((ABSENT, ABSENT, ABSENT)),  # 7 none present -> not judged
        organ_row((0, 0, 0), body_empty=True),  # 8 empty body -> unusable (wrapped)
        organ_row((0, ABSENT, ABSENT), body_empty=True),  # 9 empty body, 1 organ
        organ_row((2, 2, 2)),  # 10 exactly 0.5 each -> judged, k = 0, usable
        organ_row((3, 3, 2)),  # 11 0.75, 0.75, 0.5 -> k = 2, unusable
    )
    payload = _v2(masks, _available())
    v1 = _v1(masks, _available())
    assert payload.proposed_component_usable[:, BODY].tolist() == [
        False, False, True, False, True, True, True, True, False, False, True, False
    ]
    assert v1.proposed_component_usable[:, BODY].tolist() == [
        False, False, False, False, False, True, False, True, False, False, True, False
    ]
    assert payload.observation_metric_valid[:, JUDGED].tolist() == [
        True, True, True, True, False, True, False, False, True, False, True, True
    ]
    counts = payload.observation_metric_values[:, JUDGED]
    assert counts[payload.observation_metric_valid[:, JUDGED]].tolist() == [
        3.0, 2.0, 1.0, 2.0, 0.0, 3.0, 0.0, 2.0
    ]
    assert ((payload.observation_quality_flags & np.uint16(FLAG)) != 0).tolist() == [
        True, True, True, True, True, False, True, False, True, True, False, True
    ]
    # Organ proposals never change.
    np.testing.assert_array_equal(
        payload.proposed_component_usable[:, list(ORGANS)],
        v1.proposed_component_usable[:, list(ORGANS)],
    )
    # Body channel unavailable: nothing judged, body unusable from the wrapped
    # recipe (source_component_unavailable).
    no_body = _v2(masks, _available(BODY))
    assert not no_body.observation_metric_valid[:, JUDGED].any()
    assert not no_body.proposed_component_usable[:, BODY].any()


@pytest.mark.parametrize(
    "threshold, base_maximum",
    [(0.5, 0.0), (0.2, 0.0), (0.0, 0.0), (0.74, 0.0), (0.5, 0.9), (0.3, 1.0)],
)
def test_v2_equals_v1_except_the_body_proposal_and_metric_9(
    threshold: float, base_maximum: float
) -> None:
    masks = varied_block()
    v1_policy, v2_policy = _pair(threshold, base_maximum)
    for name, unavailable in AVAILABILITIES.items():
        available = _available(*unavailable)
        one = _v1(masks, available, v1_policy)
        two = _v2(masks, available, v2_policy)
        for path in (
            "component_metric_values",
            "component_metric_valid",
            "component_quality_flags",
            "observation_quality_flags",
            "proposed_observation_usable",
        ):
            np.testing.assert_array_equal(
                getattr(two, path), getattr(one, path), err_msg=f"{name} {path}"
            )
        for path in ("observation_metric_values", "observation_metric_valid"):
            assert getattr(one, path).shape[1] == 9
            assert getattr(two, path).shape[1] == 10
            np.testing.assert_array_equal(
                getattr(two, path)[:, :9], getattr(one, path), err_msg=f"{name} {path}"
            )
        np.testing.assert_array_equal(
            two.proposed_component_usable[:, list(ORGANS)],
            one.proposed_component_usable[:, list(ORGANS)],
        )
        # Version 2 never proposes the body unusable where version 1 keeps
        # it usable: agreement (k >= 2) implies version 1's flag.
        assert not (~two.proposed_component_usable[:, BODY] & one.proposed_component_usable[:, BODY]).any()
        # Recompute version 2's body column and metric 9 from version 1's
        # organ metrics.
        organ = one.observation_metric_values[:, 1:4].astype(np.float64)
        present = one.observation_metric_valid[:, 1:4]
        n = present.sum(axis=1)
        k = (present & (np.where(present, organ, 0.0) > threshold)).sum(axis=1)
        judged = (n == 3) | ((n == 2) & (k != 1))
        wrapped = compute_subject_mask_eye_pair_connectivity_quality_block(
            masks,
            available_channels=available,
            components=_components(),
            policy=v2_policy.base_policy,
        )
        np.testing.assert_array_equal(
            two.proposed_component_usable[:, BODY],
            wrapped.proposed_component_usable[:, BODY] & ~(judged & (k >= 2)),
        )
        np.testing.assert_array_equal(two.observation_metric_valid[:, JUDGED], judged)
        np.testing.assert_array_equal(
            two.observation_metric_values[judged, JUDGED], k[judged].astype(np.float32)
        )
        assert np.isnan(two.observation_metric_values[~judged, JUDGED]).all()
        if name == "all" and threshold == 0.5:
            differs = two.proposed_component_usable[:, BODY] != one.proposed_component_usable[:, BODY]
            assert differs.any()


def test_v2_flag_keeps_the_observation_unusable_when_the_base_tolerates_the_organ() -> None:
    """Same case as the version 1 test above: only bit 16384 makes row 0's
    observation unusable.  Version 2 also leaves its body usable (one organ
    of three mostly outside)."""

    _v1_policy, policy = _pair(0.5, base_maximum=0.9)
    masks = conn._block(  # noqa: SLF001
        organ_row((3, 0, 0)),
        organ_row((3, 3, 0)),
        organ_row((2, 0, 0)),
    )
    payload = _v2(masks, _available(), policy)
    flags = payload.observation_quality_flags.astype(np.int64)
    assert (flags[:2] & body_module._WRAPPED_OBSERVATION_UNUSABLE_MASK == 0).all()  # noqa: SLF001
    assert (flags[:2] & FLAG).all()
    assert not payload.proposed_observation_usable[:2].any()
    assert payload.proposed_component_usable[:, BODY].tolist() == [True, False, True]
    assert bool(payload.proposed_observation_usable[2])
    # A non-default threshold moves exactly the rows between the two.
    _one, lower = _pair(0.4, base_maximum=0.9)
    lowered = _v2(masks, _available(), lower)
    assert lowered.proposed_component_usable[:, BODY].tolist() == [True, False, True]
    assert bool(lowered.observation_quality_flags[2] & FLAG)
    assert not bool(lowered.proposed_observation_usable[2])
    _one, lowest = _pair(0.2, base_maximum=0.9)
    three = conn._block(organ_row((1, 1, 0)), organ_row((1, 0, 0)))  # noqa: SLF001
    assert _v2(three, _available(), lowest).proposed_component_usable[:, BODY].tolist() == [
        False, True
    ]
    assert _v2(three, _available(), policy).proposed_component_usable[:, BODY].tolist() == [
        True, True
    ]


# --- Version 2 policy, profile, registry ------------------------------------

# First values of version 2.  Not yet persisted anywhere; a change before any
# production run must update these deliberately.
GOLDEN_V2_POLICY_DIGEST = (
    "d707b645c54e3cc28788c95ca3adf0c5e95b36f3298f74fe120a995eab68b1c6"
)
GOLDEN_V2_PROFILE_DIGEST = (
    "15c29f972757e2fb9cf19d5b836e79452003f2155797e9d61998d11243230c57"
)


def test_v2_policy_and_profile_digests_are_pinned() -> None:
    policy = SubjectV1LrBodyContainmentV2QualityPolicy()
    profile = body_containment_v2_quality_profile_for_policy(policy)
    v1_profile = body_containment_quality_profile_for_policy(
        SubjectV1LrBodyContainmentQualityPolicy()
    )
    assert SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_PROFILE_VERSION == 2
    assert profile.profile_id == BODY_ID and profile.profile_version == 2
    assert policy.policy_digest == GOLDEN_V2_POLICY_DIGEST
    assert profile.policy_digest == policy.policy_digest
    assert profile.profile_digest == GOLDEN_V2_PROFILE_DIGEST
    assert policy.policy_digest != GOLDEN_V1_POLICY_DIGEST
    # Version 1's pins did not move.
    assert SubjectV1LrBodyContainmentQualityPolicy().policy_digest == GOLDEN_V1_POLICY_DIGEST
    assert v1_profile.profile_digest == GOLDEN_V1_PROFILE_DIGEST
    # Axes: version 1's, plus metric 9; flags identical.
    assert profile.component_metrics == v1_profile.component_metrics
    assert profile.observation_metrics[:9] == v1_profile.observation_metrics
    assert len(profile.observation_metrics) == 10
    judged = profile.observation_metrics[JUDGED]
    assert judged.metric_id == BODY_CONTAINMENT_V2_JUDGED_METRIC_ID
    assert judged.metric_id == "present_organs_mostly_outside_subject_body_count"
    assert judged.units == "count"
    assert "judged" in judged.description
    assert dict(profile.observation_flag_map) == dict(v1_profile.observation_flag_map)
    assert profile.observation_flag_map[16384] == "present_organ_mostly_outside_subject_body"
    assert 32768 not in profile.observation_flag_map
    assert dict(profile.component_flag_map) == dict(v1_profile.component_flag_map)

    payload = policy.payload()
    assert payload["profile_version"] == 2
    assert payload["base_policy"] == SubjectV1LrEyePairConnectivityQualityPolicy().as_manifest()
    assert payload["organ_outside_body_unusable_fraction"] == 0.5
    assert payload["uncalibrated_thresholds"] == ["organ_outside_body_unusable_fraction"]
    source_text = payload["organ_outside_body_unusable_fraction_source"]
    assert "2026_08_06_sleepyfish" in source_text and "between_0_5_and_1_0" in source_text
    rule = payload["subject_body_agreement_rule"]
    assert rule["minimum_agreeing_present_organs"] == BODY_CONTAINMENT_V2_MINIMUM_AGREEING_ORGANS == 2
    assert rule["judged_recorded_by"] == {
        "array": "observation_metric_valid",
        "metric_id": "present_organs_mostly_outside_subject_body_count",
        "valid_exactly_on": "judged_rows",
    }
    assert "three_present_organs" in rule["judged_when"]
    assert any("exactly_one" in text for text in rule["not_judged_when"])
    assert payload["subject_body_usable_meaning"] == (
        "not_proposed_unusable_by_any_rule_not_a_positive_verification"
    )
    assert "subject_body" not in payload["component_proposal_unusable_observation_flags"]
    assert "present_organ_mostly_outside_subject_body" in payload[
        "observation_proposal_unusable_flags"
    ]
    changed = SubjectV1LrBodyContainmentV2QualityPolicy(
        organ_outside_body_unusable_fraction=0.25
    )
    assert changed.policy_digest != policy.policy_digest


def test_v2_policy_validation_and_types() -> None:
    for value in (1.0, -0.01, float("nan"), "0.5", None, True):
        with pytest.raises(ValueError, match="organ_outside_body_unusable_fraction"):
            SubjectV1LrBodyContainmentV2QualityPolicy(
                organ_outside_body_unusable_fraction=value
            )
    with pytest.raises(TypeError):
        SubjectV1LrBodyContainmentV2QualityPolicy(
            base_policy=SubjectV1LrObservationQualityPolicy()  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="policy_version"):
        SubjectV1LrBodyContainmentV2QualityPolicy(policy_version=0)
    with pytest.raises(TypeError):
        body_containment_v2_quality_profile_for_policy(
            SubjectV1LrBodyContainmentQualityPolicy()  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        _v2(conn._block(organ_row((0, 0, 0))), _available(), SubjectV1LrBodyContainmentQualityPolicy())  # noqa: SLF001
    with pytest.raises(TypeError):
        _v1(conn._block(organ_row((0, 0, 0))), _available(), SubjectV1LrBodyContainmentV2QualityPolicy())  # noqa: SLF001


def test_registry_resolves_each_version_and_the_name_keeps_version_1() -> None:
    v1 = resolve_subject_mask_quality_recipe(BODY_ID, 1)
    v2 = resolve_subject_mask_quality_recipe(BODY_ID, 2)
    assert v1 is SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_RECIPE
    assert v2 is SUBJECT_V1_LR_BODY_CONTAINMENT_V2_QUALITY_RECIPE
    assert v2.compute_block is compute_subject_mask_body_containment_v2_quality_block
    assert v2.required_extra_inputs == () and v2.persisted_publication_supported
    assert require_persisted_quality_recipe(v2) is v2
    assert subject_mask_quality_recipe_for_policy(v2.default_policy()) is v2
    assert subject_mask_quality_recipe_for_policy(v1.default_policy()) is v1
    assert v2.profile(v2.default_policy()).policy_digest == GOLDEN_V2_POLICY_DIGEST
    with pytest.raises(ValueError, match="does not belong"):
        v2.profile(SubjectV1LrBodyContainmentQualityPolicy())
    # A name alone still means version 1 (unchanged job scripts).
    assert SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS == {BODY_ID: 1}
    assert subject_mask_quality_recipe_by_name(BODY_ID) is v1
    assert selected_subject_mask_quality_recipe_name(BODY_ID) == BODY_ID
    assert subject_mask_quality_recipe_names().count(BODY_ID) == 1
    assert SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY == ("subject_v1_lr_observation_local", 1)
    # The driver's --quality-recipe / --quality-recipe-version resolution.
    assert driver.resolve_driver_recipe(BODY_ID) is v1
    assert driver.resolve_driver_recipe(BODY_ID, None) is v1
    assert driver.resolve_driver_recipe(BODY_ID, 1) is v1
    assert driver.resolve_driver_recipe(BODY_ID, 2) is v2
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="No subject-mask quality recipe"):
        driver.resolve_driver_recipe(BODY_ID, 3)
    args = driver.build_parser().parse_args(
        [
            "plan",
            "--analysis-zarr", "/x",
            "--refined-run", "refined_001",
            "--quality-recipe", BODY_ID,
            "--quality-recipe-version", "2",
            "--output-run", "quality_body_v2",
            "--output-root", "/y",
            "--scratch-root", "/z",
        ]
    )
    assert driver.resolve_driver_recipe(args.quality_recipe, args.quality_recipe_version) is v2


def test_name_resolution_refuses_a_multi_version_name_without_a_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fisheye.shared.zarr import subject_mask_quality_recipes as recipes_module

    monkeypatch.setattr(recipes_module, "SUBJECT_MASK_QUALITY_NAME_DEFAULT_VERSIONS", {})
    with pytest.raises(ValueError, match="Unknown subject-mask quality recipe"):
        recipes_module.subject_mask_quality_recipe_by_name(BODY_ID)


def test_v2_policy_round_trips_and_versions_do_not_cross() -> None:
    policy = SubjectV1LrBodyContainmentV2QualityPolicy()
    v1_policy = SubjectV1LrBodyContainmentQualityPolicy()
    assert quality_policy_from_manifest(policy.as_manifest()) == policy
    assert body_containment_v2_quality_policy_from_manifest(policy.as_manifest()) == policy
    assert type(quality_policy_from_manifest(v1_policy.as_manifest())) is (
        SubjectV1LrBodyContainmentQualityPolicy
    )
    other = SubjectV1LrBodyContainmentV2QualityPolicy(organ_outside_body_unusable_fraction=0.25)
    assert quality_policy_from_manifest(other.as_manifest()) == other
    # A v1 record is not a v2 record and vice versa.
    with pytest.raises(ValueError, match="unexpected field set"):
        body_containment_v2_quality_policy_from_manifest(v1_policy.as_manifest())
    with pytest.raises(ValueError, match="unexpected field set"):
        body_containment_quality_policy_from_manifest(policy.as_manifest())
    v1_with_version = {**v1_policy.as_manifest(), "profile_version": 2}
    with pytest.raises(ValueError, match="unexpected field set"):
        quality_policy_from_manifest(v1_with_version)
    for bad_version in (1, 3, "2", 2.0, True):
        with pytest.raises(ValueError):
            quality_policy_from_manifest({**policy.as_manifest(), "profile_version": bad_version})
    tampered = policy.as_manifest()
    tampered["subject_body_agreement_rule"] = {
        **tampered["subject_body_agreement_rule"],
        "minimum_agreeing_present_organs": 1,
    }
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(tampered)
    moved = {**policy.as_manifest(), "organ_outside_body_unusable_fraction": 0.25}
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(moved)
    for bad in ("0.5", None, True, 1.0):
        with pytest.raises(ValueError):
            quality_policy_from_manifest(
                {**policy.as_manifest(), "organ_outside_body_unusable_fraction": bad}
            )
    missing = policy.as_manifest()
    del missing["subject_body_usable_meaning"]
    with pytest.raises(ValueError, match="unexpected field set"):
        quality_policy_from_manifest(missing)


# --- Version 2 through the real driver --------------------------------------

_ORIGINAL_SURFACES = rb._surfaces  # noqa: SLF001
E2E_CLEAN, E2E_WALL, E2E_ONE_OF_THREE, E2E_ONLY_ONE = range(4)


def _v2_surfaces() -> tuple[np.ndarray, np.ndarray]:
    """Row 0 clean; row 1 body a wall line (all organs outside); row 2 only
    the left eye outside (judged, one of three); row 3 only a left eye,
    outside (not judged)."""

    masks, probabilities = _ORIGINAL_SURFACES()
    masks[E2E_WALL, BODY] = 0
    masks[E2E_WALL, BODY, 23, :] = 1
    masks[E2E_ONE_OF_THREE, LEFT] = conn._plane(conn.BLOB_A)  # noqa: SLF001
    masks[E2E_ONE_OF_THREE, BODY][conn.BLOB_A] = 0
    masks[E2E_ONLY_ONE, RIGHT] = 0
    masks[E2E_ONLY_ONE, BLADDER] = 0
    masks[E2E_ONLY_ONE, BODY][conn.BLOB_A] = 0
    return masks, probabilities


def test_real_driver_plan_apply_validate_with_body_containment_v2(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.shared import run_provenance
    from tests.unit.fisheye import test_publish_refined_member_quality as tdriver

    commit = "c0ffee" + "0" * 34

    def identity(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        return {
            "git_sha": commit,
            "git_short_sha": commit[:7],
            "git_dirty": False,
            "code_identity_source": "git",
        }

    monkeypatch.setattr(driver, "git_identity", identity)
    monkeypatch.setattr(run_provenance, "git_identity", identity)
    monkeypatch.setattr(rb, "_surfaces", _v2_surfaces)
    recording = rb._publish_refined(tmp_path / "recordings").output_path  # noqa: SLF001
    masks, _ = _v2_surfaces()
    options = tdriver._options(  # noqa: SLF001
        recording,
        tmp_path,
        quality_recipe=BODY_ID,
        quality_recipe_version=2,
        output_run="quality_body_v2_001",
    )
    report = driver.plan_refined_member_quality(**options).as_report()
    assert report["recipe"]["profile_id"] == BODY_ID
    assert report["recipe"]["profile_version"] == 2
    assert report["recipe"]["policy_digest"] == GOLDEN_V2_POLICY_DIGEST
    assert report["recipe"]["profile_digest"] == GOLDEN_V2_PROFILE_DIGEST

    result = driver.apply_refined_member_quality(**options)
    assert result["status"] == "sealed"
    assert result["manifest"]["schema_version"] == 2
    store = Path(result["destination"]["store"])
    import zarr

    manifest = dict(
        zarr.open_group(
            str(store / "subject_mask_quality_runs" / "quality_body_v2_001"),
            mode="r",
            use_consolidated=False,
        ).attrs["run_manifest"]
    )
    assert manifest["schema_version"] == 2
    assert manifest["payload"]["policy"] == SubjectV1LrBodyContainmentV2QualityPolicy().as_manifest()
    profile = manifest["payload"]["logical_schema"]["profile"]
    assert (profile["profile_id"], profile["profile_version"]) == (BODY_ID, 2)
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    arrays = tdriver._quality_arrays(store, "quality_body_v2_001")  # noqa: SLF001
    expected = _v2(masks, _available())
    for path, values in expected.as_arrays().items():
        np.testing.assert_array_equal(arrays[path], values, err_msg=path)
    assert arrays["proposed_component_usable"][:, BODY].tolist() == [True, False, True, True]
    assert arrays["observation_metric_valid"][:, JUDGED].tolist() == [True, True, True, False]
    flags = arrays["observation_quality_flags"].astype(np.int64)
    assert [bool(value & FLAG) for value in flags] == [False, True, True, True]
    # Version 1 on the same masks proposes rows 2 and 3's body unusable.
    v1 = _v1(masks, _available())
    assert v1.proposed_component_usable[:, BODY].tolist() == [True, False, False, False]

    validated = driver.validate_refined_member_quality(
        **tdriver._validate_options(options)  # noqa: SLF001
    )
    assert validated["status"] == "valid"
    assert validated["summary"] == result["summary"]
    # The same run is not version 1.
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="was made with"):
        driver.validate_refined_member_quality(
            **dict(tdriver._validate_options(options), quality_recipe_version=1)  # noqa: SLF001
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="was made with"):
        driver.validate_refined_member_quality(
            **dict(tdriver._validate_options(options), quality_recipe_version=None)  # noqa: SLF001
        )
