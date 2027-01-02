"""Body-containment subject-mask quality recipe (stored masks only).

The recipe wraps the eye-pair connectivity recipe unchanged and adds a
``subject_body`` verdict: when the largest outside-body fraction among the
present organs is strictly greater than the policy threshold.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
from fisheye.shared.zarr.subject_mask_quality_body_containment import (
    DEFAULT_ORGAN_OUTSIDE_BODY_UNUSABLE_FRACTION,
    OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY,
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION,
    SubjectV1LrBodyContainmentQualityPolicy,
    body_containment_quality_profile_for_policy,
    compute_subject_mask_body_containment_quality_block,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT,
    SubjectV1LrEyePairConnectivityQualityPolicy,
    compute_subject_mask_eye_pair_connectivity_quality_block,
    eye_pair_connectivity_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    body_containment_quality_policy_from_manifest,
    quality_policy_from_manifest,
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
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    publish_selector_ineligible_subject_mask_quality_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY,
    SUBJECT_MASK_QUALITY_RECIPES,
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_RECIPE,
    require_persisted_quality_recipe,
    resolve_subject_mask_quality_recipe,
    selected_subject_mask_quality_recipe_name,
    subject_mask_quality_recipe_by_name,
    subject_mask_quality_recipe_for_policy,
    subject_mask_quality_recipe_names,
)
from fisheye.shared.zarr.subject_mask_quality_schema import _FORBIDDEN_METRIC_TOKENS
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from tests.unit.fisheye import test_subject_mask_quality_eye_pair_connectivity as conn
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

BODY_ID = SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID
BODY_RECIPE = SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_RECIPE
CONN_ID = conn.CONN_ID
DEFAULT_ID = conn.DEFAULT_ID
RAW_ID = conn.RAW_ID
FLAG = OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
CONN_FLAG = OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT
H = W = conn.H
BODY, LEFT, RIGHT, BLADDER = range(4)
N_CONN_OBSERVATION = 8
MAX = N_CONN_OBSERVATION  # max_present_organ_outside_subject_body_fraction
PRE_EXISTING_BITS = np.uint16(0x7F | CONN_FLAG)

# First values of the new recipe.  Not yet persisted anywhere; a change
# before any production run must update these deliberately.
GOLDEN_BODY_POLICY_DIGEST = (
    "03a71a15048b83168422feaeb6372e8d970ea2b661060ddb6931c4f7f139d155"
)
GOLDEN_BODY_PROFILE_DIGEST = (
    "5bf4440263312b67f9fa37abb28215ef6b8300173fa72a00868051736b1bff4a"
)

EMPTY = np.zeros((H, W), dtype=np.uint8)
CLEAN_COMMIT = "c0ffee" + "0" * 34
_ORIGINAL_SURFACES = rb._surfaces  # noqa: SLF001


@pytest.fixture(autouse=True)
def clean_producer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the producing-code identity, as the driver tests do."""

    from fisheye.shared import run_provenance

    def identity(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "git_sha": CLEAN_COMMIT,
            "git_short_sha": CLEAN_COMMIT[:7],
            "git_dirty": False,
            "code_identity_source": "git",
        }

    monkeypatch.setattr(driver, "git_identity", identity)
    monkeypatch.setattr(run_provenance, "git_identity", identity)


def _components() -> SubjectMaskComponentRegistry:
    return SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS)


def _available(*unavailable: int) -> np.ndarray:
    available = np.ones((4,), dtype=bool)
    for channel in unavailable:
        available[channel] = False
    return available


def _compute(masks: np.ndarray, available: np.ndarray | None = None, policy=None):  # noqa: ANN001
    return compute_subject_mask_body_containment_quality_block(
        masks,
        available_channels=_available() if available is None else available,
        components=_components(),
        **({} if policy is None else {"policy": policy}),
    )


def _wrapped(masks: np.ndarray, available: np.ndarray | None = None):
    return compute_subject_mask_eye_pair_connectivity_quality_block(
        masks,
        available_channels=_available() if available is None else available,
        components=_components(),
    )


def _row(
    *,
    body: np.ndarray | None = None,
    left: np.ndarray | None = None,
    right: np.ndarray | None = None,
    bladder: np.ndarray | None = None,
) -> np.ndarray:
    """A clean fish unless a plane is given (EMPTY removes it)."""

    masks = np.zeros((4, H, W), dtype=np.uint8)
    masks[BODY, 2:22, 2:22] = 1
    masks[LEFT] = conn._plane(conn.BLOB_A)  # noqa: SLF001
    masks[RIGHT] = conn._plane(conn.BLOB_B)  # noqa: SLF001
    masks[BLADDER, 19:21, 10:12] = 1
    for channel, plane in ((BODY, body), (LEFT, left), (RIGHT, right), (BLADDER, bladder)):
        if plane is not None:
            masks[channel] = plane
    return masks


def _wall_body() -> np.ndarray:
    body = np.zeros((H, W), dtype=np.uint8)
    body[22, :] = 1  # the dish wall: a line away from every organ
    return body


def _assert_wrapped_values_identical(masks, payload, available=None) -> None:  # noqa: ANN001
    """Everything but subject_body's proposal, the appended metric/flag and
    the observation proposal equals the connectivity kernel's output."""

    wrapped = _wrapped(masks, available)
    for path in (
        "component_metric_values",
        "component_metric_valid",
        "component_quality_flags",
    ):
        np.testing.assert_array_equal(getattr(payload, path), getattr(wrapped, path))
    for path in ("observation_metric_values", "observation_metric_valid"):
        np.testing.assert_array_equal(
            getattr(payload, path)[:, :N_CONN_OBSERVATION], getattr(wrapped, path)
        )
    np.testing.assert_array_equal(
        payload.observation_quality_flags & PRE_EXISTING_BITS,
        wrapped.observation_quality_flags,
    )
    np.testing.assert_array_equal(
        payload.proposed_component_usable[:, [LEFT, RIGHT, BLADDER]],
        wrapped.proposed_component_usable[:, [LEFT, RIGHT, BLADDER]],
    )


def _flagged(payload, row: int = 0) -> bool:  # noqa: ANN001
    return bool(int(payload.observation_quality_flags[row]) & FLAG)


# --- Kernel: the rule --------------------------------------------------------


def test_wall_row_organs_entirely_outside_make_the_body_unusable() -> None:
    masks = conn._block(_row(body=_wall_body()))  # noqa: SLF001
    payload = _compute(masks)
    wrapped = _wrapped(masks)

    assert _flagged(payload)
    assert float(payload.observation_metric_values[0, MAX]) == 1.0
    assert bool(payload.observation_metric_valid[0, MAX])
    assert payload.proposed_component_usable[0].tolist() == [False, True, True, True]
    assert not bool(payload.proposed_observation_usable[0])
    # The wrapped recipe flags the organs outside but keeps the body usable.
    assert wrapped.proposed_component_usable[0].all()
    assert int(wrapped.observation_quality_flags[0]) & (2 | 4 | 8) == 2 | 4 | 8
    _assert_wrapped_values_identical(masks, payload)


def test_organ_a_few_pixels_over_the_body_edge_keeps_the_body_usable() -> None:
    left = np.zeros((H, W), dtype=np.uint8)
    left[4:8, 4:9] = 1  # 20 px
    body = _row()[BODY]
    body[4, 4] = 0  # one left-eye pixel outside: fraction 1/20 = 0.05
    masks = conn._block(_row(body=body, left=left))  # noqa: SLF001
    payload = _compute(masks)

    value = float(payload.observation_metric_values[0, MAX])
    assert math.isclose(value, 0.05, rel_tol=1e-6)
    # The base outside-body flag fires exactly as today ...
    assert int(payload.observation_quality_flags[0]) & 2
    assert not bool(payload.proposed_observation_usable[0])
    # ... the new flag does not, and the body stays usable.
    assert not _flagged(payload)
    assert payload.proposed_component_usable[0].all()
    _assert_wrapped_values_identical(masks, payload)


def _half_outside_row(outside: int, area: int = 8) -> np.ndarray:
    """A left eye of ``area`` px of which ``outside`` lie outside the body."""

    left = np.zeros((H, W), dtype=np.uint8)
    pixels = [(12, 4 + column) for column in range(area)]
    for y, x in pixels:
        left[y, x] = 1
    body = _row()[BODY]
    for y, x in pixels[:outside]:
        body[y, x] = 0
    return _row(body=body, left=left)


def test_threshold_is_strict() -> None:
    masks = conn._block(  # noqa: SLF001
        _half_outside_row(4, 8),  # exactly 0.5
        _half_outside_row(5, 8),  # 0.625
        _half_outside_row(6, 11),  # 0.545...
    )
    payload = _compute(masks)
    assert float(payload.observation_metric_values[0, MAX]) == 0.5
    assert not _flagged(payload, 0)
    assert payload.proposed_component_usable[0, BODY]
    assert _flagged(payload, 1) and _flagged(payload, 2)
    assert not payload.proposed_component_usable[1:, BODY].any()
    assert payload.proposed_component_usable[:, [LEFT, RIGHT, BLADDER]].all()
    _assert_wrapped_values_identical(masks, payload)
    # A lower threshold flags the exact-0.5 row; the comparison stays strict.
    lower = SubjectV1LrBodyContainmentQualityPolicy(
        organ_outside_body_unusable_fraction=0.49
    )
    assert _flagged(_compute(masks, policy=lower), 0)
    zero = SubjectV1LrBodyContainmentQualityPolicy(
        organ_outside_body_unusable_fraction=0.0
    )
    clean = conn._block(_row())  # noqa: SLF001
    assert float(_compute(clean, policy=zero).observation_metric_values[0, MAX]) == 0.0
    assert not _flagged(_compute(clean, policy=zero))


def test_present_organs_only() -> None:
    masks = conn._block(  # noqa: SLF001
        _row(body=_wall_body(), bladder=EMPTY),  # bladder absent, eyes outside
        _row(left=EMPTY, right=EMPTY, bladder=EMPTY),  # no organ at all
        _row(body=_wall_body(), left=EMPTY, right=EMPTY, bladder=EMPTY),
        _row(right=EMPTY, bladder=EMPTY),  # one inside eye present
    )
    payload = _compute(masks)
    assert _flagged(payload, 0)
    assert float(payload.observation_metric_values[0, MAX]) == 1.0
    assert payload.proposed_component_usable[0].tolist() == [False, True, True, False]
    for row in (1, 2):
        assert not bool(payload.observation_metric_valid[row, MAX])
        assert np.isnan(payload.observation_metric_values[row, MAX])
        assert not _flagged(payload, row)
        assert payload.proposed_component_usable[row, BODY]
    assert float(payload.observation_metric_values[3, MAX]) == 0.0
    assert not _flagged(payload, 3)
    _assert_wrapped_values_identical(masks, payload)


def test_body_absent_is_flagged_but_its_verdict_is_already_unusable() -> None:
    """An empty stored body makes every present organ's fraction 1.0.  The
    base already proposes the body unusable (missing_component) and the
    observation unusable (missing_required_component plus the three outside
    flags); this recipe adds its flag and leaves those verdicts as they are."""

    masks = conn._block(  # noqa: SLF001
        _row(body=EMPTY),
        _row(body=EMPTY, left=EMPTY, right=EMPTY, bladder=EMPTY),
    )
    payload = _compute(masks)
    wrapped = _wrapped(masks)
    np.testing.assert_array_equal(
        payload.proposed_component_usable, wrapped.proposed_component_usable
    )
    np.testing.assert_array_equal(
        payload.proposed_observation_usable, wrapped.proposed_observation_usable
    )
    assert not payload.proposed_component_usable[:, BODY].any()
    assert int(wrapped.observation_quality_flags[0]) == 1 | 2 | 4 | 8
    assert _flagged(payload, 0)
    assert float(payload.observation_metric_values[0, MAX]) == 1.0
    assert not _flagged(payload, 1)
    assert not bool(payload.observation_metric_valid[1, MAX])
    _assert_wrapped_values_identical(masks, payload)


def test_unavailable_channels() -> None:
    wall = conn._block(_row(body=_wall_body()))  # noqa: SLF001
    # Body channel unavailable: no organ fraction is valid, nothing flagged;
    # the body is already unusable (source_component_unavailable).
    available = _available(BODY)
    payload = _compute(wall, available)
    assert not bool(payload.observation_metric_valid[0, MAX])
    assert np.isnan(payload.observation_metric_values[0, MAX])
    assert not _flagged(payload)
    assert not payload.proposed_component_usable[0, BODY]
    _assert_wrapped_values_identical(wall, payload, available)
    # One eye channel unavailable: the other organs still decide.
    for channel in (LEFT, RIGHT, BLADDER):
        available = _available(channel)
        payload = _compute(wall, available)
        assert bool(payload.observation_metric_valid[0, MAX])
        assert float(payload.observation_metric_values[0, MAX]) == 1.0
        assert _flagged(payload)
        assert not payload.proposed_component_usable[0, BODY]
        assert not payload.proposed_component_usable[0, channel]
        _assert_wrapped_values_identical(wall, payload, available)
    # Every organ channel unavailable: invalid, not flagged.
    available = _available(LEFT, RIGHT, BLADDER)
    payload = _compute(wall, available)
    assert not bool(payload.observation_metric_valid[0, MAX])
    assert not _flagged(payload)
    assert payload.proposed_component_usable[0, BODY]


def test_fused_pair_beside_the_wall_carries_both_verdicts() -> None:
    masks = conn._block(  # noqa: SLF001
        _row(
            body=_wall_body(),
            left=conn._plane(conn.A_LEFT_HALF),  # noqa: SLF001
            right=conn._plane(conn.A_RIGHT_HALF),  # noqa: SLF001
        )
    )
    payload = _compute(masks)
    assert int(payload.observation_quality_flags[0]) & CONN_FLAG
    assert _flagged(payload)
    assert payload.proposed_component_usable[0].tolist() == [False, False, False, True]
    _assert_wrapped_values_identical(masks, payload)


def test_kernel_equals_the_connectivity_kernel_except_the_body_rule() -> None:
    rng = np.random.default_rng(20261225)
    rows = []
    for _ in range(400):
        row = np.zeros((4, H, W), dtype=np.uint8)
        kind = int(rng.integers(0, 4))
        if kind == 0:
            row[BODY, 1:23, 1:23] = 1
        elif kind == 1:
            row[BODY, int(rng.integers(0, H)), :] = 1  # wall line
        elif kind == 2:
            y, x = (int(v) for v in rng.integers(0, 16, size=2))
            row[BODY, y : y + 8, x : x + 8] = 1  # partial body
        for channel in (LEFT, RIGHT, BLADDER):
            for _blob in range(int(rng.integers(0, 3))):
                y, x = (int(value) for value in rng.integers(0, 20, size=2))
                h, w = (int(value) for value in rng.integers(1, 6, size=2))
                row[channel, y : y + h, x : x + w] = 1
        rows.append(row)
    masks = conn._block(*rows)  # noqa: SLF001
    for available in (_available(), _available(BLADDER), _available(BODY)):
        payload = _compute(masks, available)
        wrapped = _wrapped(masks, available)
        _assert_wrapped_values_identical(masks, payload, available)
        organ = wrapped.observation_metric_values[:, 1:4].astype(np.float64)
        valid = wrapped.observation_metric_valid[:, 1:4]
        any_valid = valid.any(axis=1)
        expected = np.where(valid, organ, -np.inf).max(axis=1)
        np.testing.assert_array_equal(payload.observation_metric_valid[:, MAX], any_valid)
        np.testing.assert_array_equal(
            payload.observation_metric_values[any_valid, MAX].astype(np.float64),
            expected[any_valid],
        )
        assert np.isnan(payload.observation_metric_values[~any_valid, MAX]).all()
        flagged = (payload.observation_quality_flags & np.uint16(FLAG)) != 0
        np.testing.assert_array_equal(flagged, any_valid & (expected > 0.5))
        np.testing.assert_array_equal(
            payload.proposed_component_usable[:, BODY],
            wrapped.proposed_component_usable[:, BODY] & ~flagged,
        )
        np.testing.assert_array_equal(
            payload.proposed_observation_usable,
            wrapped.proposed_observation_usable & ~flagged,
        )
        if available.all():
            assert 0 < int(flagged.sum()) < len(rows)
            # The new flag never fires on a row the base outside flags left
            # clean: it is observation-unusable already.
            assert not payload.proposed_observation_usable[flagged].any()
            assert not wrapped.proposed_observation_usable[flagged].any()


def test_frozen_connectivity_block_columns_match() -> None:
    masks = conn._frozen_block()  # noqa: SLF001
    payload = _compute(masks)
    _assert_wrapped_values_identical(masks, payload)
    # Rows: clean, fused, one eye, over edge, wall, no bladder, no organs, no body.
    assert ((payload.observation_quality_flags & np.uint16(FLAG)) != 0).tolist() == [
        False, False, False, False, True, False, False, True
    ]
    assert payload.proposed_component_usable[:, BODY].tolist() == [
        True, True, True, True, False, True, True, False
    ]


# --- Policy, profile, registry ----------------------------------------------


def test_policy_and_profile_digests_are_pinned_and_extend_the_connectivity_profile() -> None:
    policy = SubjectV1LrBodyContainmentQualityPolicy()
    profile = body_containment_quality_profile_for_policy(policy)
    wrapped = eye_pair_connectivity_quality_profile_for_policy(
        SubjectV1LrEyePairConnectivityQualityPolicy()
    )

    assert BODY_ID == (
        "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local"
    )
    assert SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_VERSION == 1
    assert DEFAULT_ORGAN_OUTSIDE_BODY_UNUSABLE_FRACTION == 0.5
    assert policy.policy_digest == GOLDEN_BODY_POLICY_DIGEST
    assert profile.policy_digest == policy.policy_digest
    assert profile.profile_digest == GOLDEN_BODY_PROFILE_DIGEST
    # The wrapped recipe's pins are unmoved.
    assert wrapped.policy_digest == conn.GOLDEN_CONNECTIVITY_POLICY_DIGEST
    assert wrapped.profile_digest == conn.GOLDEN_CONNECTIVITY_PROFILE_DIGEST
    assert profile.component_metrics == wrapped.component_metrics
    assert profile.observation_metrics[:N_CONN_OBSERVATION] == wrapped.observation_metrics
    assert [m.metric_id for m in profile.observation_metrics[MAX:]] == [
        "max_present_organ_outside_subject_body_fraction"
    ]
    for metric in profile.observation_metrics:
        assert not set(metric.metric_id.split("_")) & _FORBIDDEN_METRIC_TOKENS
    assert dict(profile.component_flag_map) == dict(wrapped.component_flag_map)
    assert dict(profile.observation_flag_map) == {
        **wrapped.observation_flag_map,
        16384: "present_organ_mostly_outside_subject_body",
    }
    payload = policy.payload()
    assert payload["base_policy"] == SubjectV1LrEyePairConnectivityQualityPolicy().as_manifest()
    assert payload["organ_outside_body_unusable_fraction"] == 0.5
    assert payload["uncalibrated_thresholds"] == ["organ_outside_body_unusable_fraction"]
    assert payload["body_containment_source"]["organs"] == [
        "eye_left",
        "eye_right",
        "swim_bladder",
    ]
    assert payload["body_containment_source"]["organs_considered"] == (
        "present_organs_only"
    )
    assert "strictly_greater_than" in payload["present_organ_mostly_outside_subject_body_rule"]
    assert "sleepyfish" in payload["organ_outside_body_unusable_fraction_source"]
    assert payload["component_proposal_unusable_observation_flags"] == {
        "subject_body": ["present_organ_mostly_outside_subject_body"],
        "eye_left": ["eye_pair_union_single_component"],
        "eye_right": ["eye_pair_union_single_component"],
    }
    assert payload["observation_proposal_unusable_flags"][-2:] == [
        "eye_pair_union_single_component",
        "present_organ_mostly_outside_subject_body",
    ]
    assert "present_organ_mostly_outside_subject_body" not in payload["recorded_only_flags"]
    changed = SubjectV1LrBodyContainmentQualityPolicy(
        organ_outside_body_unusable_fraction=0.25
    )
    assert changed.policy_digest != policy.policy_digest


def test_flag_bit_is_disjoint_across_registered_recipes() -> None:
    owners: dict[int, set[str]] = {}
    for recipe in SUBJECT_MASK_QUALITY_RECIPES.values():
        profile = recipe.profile(recipe.default_policy())
        for bit, name in profile.observation_flag_map.items():
            assert int(bit) & (int(bit) - 1) == 0 and 0 < int(bit) <= 0xFFFF
            owners.setdefault(int(bit), set()).add(str(name))
    # One bit never carries two meanings across registered recipes.
    assert all(len(names) == 1 for names in owners.values()), owners
    assert owners[FLAG] == {"present_organ_mostly_outside_subject_body"}
    assert FLAG == 16384
    # Both versions of the body-containment recipe carry the bit (same name).
    others = [
        recipe
        for recipe in SUBJECT_MASK_QUALITY_RECIPES.values()
        if recipe.profile_id != BODY_ID
    ]
    for recipe in others:
        assert FLAG not in recipe.profile(recipe.default_policy()).observation_flag_map


@pytest.mark.parametrize(
    "value", [1.0, 1.5, -0.01, float("nan"), float("inf"), "0.5", None, True]
)
def test_threshold_validation_refuses(value: Any) -> None:
    with pytest.raises(ValueError, match="organ_outside_body_unusable_fraction"):
        SubjectV1LrBodyContainmentQualityPolicy(
            organ_outside_body_unusable_fraction=value
        )


def test_policy_type_checks() -> None:
    with pytest.raises(TypeError):
        SubjectV1LrBodyContainmentQualityPolicy(
            base_policy=SubjectV1LrObservationQualityPolicy()  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="policy_version"):
        SubjectV1LrBodyContainmentQualityPolicy(policy_version=0)
    assert SubjectV1LrBodyContainmentQualityPolicy(
        organ_outside_body_unusable_fraction=0
    ).organ_outside_body_unusable_fraction == 0.0
    with pytest.raises(TypeError):
        body_containment_quality_profile_for_policy(
            SubjectV1LrEyePairConnectivityQualityPolicy()  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        _compute(conn._block(_row()), policy=SubjectV1LrEyePairConnectivityQualityPolicy())  # noqa: SLF001


def test_registry_round_trip_and_default_unchanged() -> None:
    recipe = resolve_subject_mask_quality_recipe(BODY_ID, 1)
    assert recipe is BODY_RECIPE
    assert recipe.compute_block is compute_subject_mask_body_containment_quality_block
    assert recipe.required_extra_inputs == ()
    assert recipe.persisted_publication_supported
    assert require_persisted_quality_recipe(recipe) is recipe
    with pytest.raises(ValueError, match="does not use the bound extra inputs"):
        require_persisted_quality_recipe(
            recipe, bound_extra_inputs=("raw_eyes_union_foreground",)
        )
    assert subject_mask_quality_recipe_for_policy(recipe.default_policy()) is recipe
    assert subject_mask_quality_recipe_by_name(BODY_ID) is recipe
    assert selected_subject_mask_quality_recipe_name(BODY_ID) == BODY_ID
    assert subject_mask_quality_recipe_names() == (DEFAULT_ID, BODY_ID, CONN_ID, RAW_ID)
    assert SUBJECT_MASK_QUALITY_DEFAULT_RECIPE_KEY == (DEFAULT_ID, 1)
    # Version 2 is registered too (test_subject_mask_quality_body_containment_v2).
    with pytest.raises(ValueError, match="No subject-mask quality recipe"):
        resolve_subject_mask_quality_recipe(BODY_ID, 3)
    with pytest.raises(ValueError, match="does not belong"):
        recipe.profile(SubjectV1LrEyePairConnectivityQualityPolicy())


def test_policy_round_trips_through_the_persisted_parser_and_refuses_tampering() -> None:
    policy = SubjectV1LrBodyContainmentQualityPolicy()
    assert quality_policy_from_manifest(policy.as_manifest()) == policy
    assert body_containment_quality_policy_from_manifest(policy.as_manifest()) == policy
    other = SubjectV1LrBodyContainmentQualityPolicy(
        organ_outside_body_unusable_fraction=0.25
    )
    assert quality_policy_from_manifest(other.as_manifest()) == other
    # The other recipes still parse to themselves.
    for existing in (
        SubjectV1LrObservationQualityPolicy(),
        SubjectV1LrEyePairConnectivityQualityPolicy(),
    ):
        assert quality_policy_from_manifest(existing.as_manifest()) == existing

    tampered = policy.as_manifest()
    tampered["present_organ_mostly_outside_subject_body_rule"] = "something_else"
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(tampered)
    moved = {**policy.as_manifest(), "organ_outside_body_unusable_fraction": 0.25}
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(moved)
    for bad in ("0.5", None, True, 1.0):
        refused = {**policy.as_manifest(), "organ_outside_body_unusable_fraction": bad}
        with pytest.raises(ValueError):
            quality_policy_from_manifest(refused)
    extra = {**policy.as_manifest(), "threshold": 0.5}
    with pytest.raises(ValueError, match="unexpected field set"):
        quality_policy_from_manifest(extra)
    rebased = policy.as_manifest()
    rebased["base_policy"] = SubjectV1LrEyePairConnectivityQualityPolicy(
        base_policy=SubjectV1LrObservationQualityPolicy(maximum_outside_body_fraction=0.01)
    ).as_manifest()
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(rebased)
    wrong_base = policy.as_manifest()
    wrong_base["base_policy"] = SubjectV1LrObservationQualityPolicy().as_manifest()
    with pytest.raises(ValueError, match="unexpected field set"):
        quality_policy_from_manifest(wrong_base)
    renamed = {**policy.as_manifest(), "policy_id": CONN_ID}
    with pytest.raises(ValueError, match="unexpected field set"):
        quality_policy_from_manifest(renamed)


# --- Persisted grammar: partition, assembly, publication --------------------


def test_partition_and_assembly_record_the_recipe_under_the_existing_grammar(
    tmp_path: Path,
) -> None:
    first = rb._worker_fixture(rows=slice(0, 2), refined_name="ref_a")  # noqa: SLF001
    second = rb._worker_fixture(rows=slice(2, 4), refined_name="ref_b")  # noqa: SLF001
    receipts = [
        rb._partition(first, tmp_path / "p0", recipe=BODY_ID),  # noqa: SLF001
        rb._partition(second, tmp_path / "p1", recipe=BODY_ID),  # noqa: SLF001
    ]
    assert receipts[0]["schema_version"] == 2
    assert "source_raw_worker" not in receipts[0]["payload"]
    assert receipts[0]["payload"]["quality_profile"]["profile_id"] == BODY_ID
    assert receipts[0]["payload"]["quality_policy"] == (
        SubjectV1LrBodyContainmentQualityPolicy().as_manifest()
    )
    validate_subject_mask_quality_partition(
        tmp_path / "p0",
        source_worker_receipt=first["refined_receipt"],
        quality_recipe=BODY_RECIPE,
    )
    arrays = load_subject_mask_quality_partition_arrays(tmp_path / "p0")
    assert np.asarray(arrays["observation_metric_values"]).shape[1] == N_CONN_OBSERVATION + 1
    evidence = rb._evidence([first, second], raw=False)  # noqa: SLF001
    assembly = build_subject_mask_quality_partition_assembly(
        receipts, n_rois=4, producer_commit="c" * 40, source_producer_evidence=evidence
    )
    assert assembly["schema_version"] == 2
    validate_subject_mask_quality_partition_assembly(
        assembly, n_rois=4, quality_recipe=BODY_RECIPE
    )
    mixed = [receipts[0], rb._partition(second, tmp_path / "p1c", recipe=CONN_ID)]  # noqa: SLF001
    with pytest.raises(ValueError, match="contracts or producer commits differ"):
        build_subject_mask_quality_partition_assembly(
            mixed, n_rois=4, producer_commit="c" * 40, source_producer_evidence=evidence
        )


def _publish(tmp_path: Path, refined, name: str, policy, **kwargs):  # noqa: ANN001
    refined_run = rb._open_run(refined, "refined_subject_masks_runs")  # noqa: SLF001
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
        **kwargs,
    )


def test_inline_publication_and_adoption_use_the_existing_grammar(tmp_path: Path) -> None:
    refined = rb._publish_refined(tmp_path / "recordings")  # noqa: SLF001
    quality = _publish(tmp_path, refined, "quality_body", SubjectV1LrBodyContainmentQualityPolicy())
    manifest = quality.manifest
    assert manifest["schema_version"] == 2
    assert "source_raw_subject_mask_snapshot" not in manifest["payload"]
    assert manifest["payload"]["policy"]["policy_id"] == BODY_ID
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    run = rb._open_run(quality, "subject_mask_quality_runs")  # noqa: SLF001
    assert run["observation_metric_values"].shape == (4, N_CONN_OBSERVATION + 1)
    # Swapping the policy to another recipe without its profile is refused.
    swapped = copy.deepcopy(manifest)
    swapped["payload"]["policy"] = SubjectV1LrEyePairConnectivityQualityPolicy().as_manifest()
    errors = validate_subject_mask_quality_run_manifest(rb._redigest(swapped))  # noqa: SLF001
    assert "subject-mask quality policy/profile digests differ" in errors

    # Adoption: partitions made with the default body policy are refused by a
    # publication with another threshold (the non-default policy check).
    fixture = rb._worker_fixture()  # noqa: SLF001
    receipt = rb._partition(fixture, tmp_path / "partition", recipe=BODY_ID)  # noqa: SLF001
    assembly = build_subject_mask_quality_partition_assembly(
        [receipt],
        n_rois=4,
        producer_commit="c" * 40,
        source_producer_evidence=rb._evidence([fixture], raw=False),  # noqa: SLF001
    )
    arrays = dict(load_subject_mask_quality_partition_arrays(tmp_path / "partition"))
    changed = SubjectV1LrBodyContainmentQualityPolicy(
        organ_outside_body_unusable_fraction=0.25
    )
    with pytest.raises(ValueError, match="not made with this publication's recipe policy"):
        _publish(
            tmp_path,
            refined,
            "quality_changed",
            changed,
            precomputed_arrays=arrays,
            worker_assembly=assembly,
        )
    adopted = _publish(
        tmp_path,
        refined,
        "quality_same",
        SubjectV1LrBodyContainmentQualityPolicy(),
        precomputed_arrays=arrays,
        worker_assembly=assembly,
    )
    assert validate_subject_mask_quality_run_manifest(adopted.manifest) == ()


# --- End to end through the real driver -------------------------------------

E2E_CLEAN, E2E_WALL, E2E_FUSED, E2E_EDGE = range(4)


def _e2e_surfaces() -> tuple[np.ndarray, np.ndarray]:
    masks, probabilities = _ORIGINAL_SURFACES()
    masks[E2E_WALL, LEFT] = conn._plane(conn.BLOB_A)  # noqa: SLF001
    masks[E2E_WALL, RIGHT] = conn._plane(conn.BLOB_B)  # noqa: SLF001
    masks[E2E_WALL, BODY] = 0
    masks[E2E_WALL, BODY, 23, :] = 1
    masks[E2E_FUSED, LEFT] = conn._plane(conn.A_LEFT_HALF)  # noqa: SLF001
    masks[E2E_FUSED, RIGHT] = conn._plane(conn.A_RIGHT_HALF)  # noqa: SLF001
    masks[E2E_EDGE, LEFT] = 0
    masks[E2E_EDGE, LEFT, 4:8, 4:9] = 1
    masks[E2E_EDGE, BODY, 4, 4] = 0  # 1/20 of the left eye outside
    return masks, probabilities


def test_real_driver_plan_apply_validate_import_with_the_body_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.fisheye import test_publish_refined_member_quality as tdriver

    monkeypatch.setattr(rb, "_surfaces", _e2e_surfaces)
    recording = rb._publish_refined(tmp_path / "recordings").output_path  # noqa: SLF001
    masks, _ = _e2e_surfaces()
    options = tdriver._options(  # noqa: SLF001
        recording, tmp_path, quality_recipe=BODY_ID, output_run="quality_body_001"
    )
    plan = driver.plan_refined_member_quality(**options)
    report = plan.as_report()
    profile = body_containment_quality_profile_for_policy(
        SubjectV1LrBodyContainmentQualityPolicy()
    )
    assert report["recipe"]["profile_id"] == BODY_ID
    assert report["recipe"]["policy_digest"] == GOLDEN_BODY_POLICY_DIGEST
    assert report["recipe"]["profile_digest"] == profile.profile_digest
    assert not (tmp_path / "shadow").exists()

    result = driver.apply_refined_member_quality(**options)
    assert result["status"] == "sealed"
    assert result["manifest"]["schema_version"] == 2
    store = Path(result["destination"]["store"])
    arrays = tdriver._quality_arrays(store, "quality_body_001")  # noqa: SLF001
    expected = _compute(masks)
    for path, values in expected.as_arrays().items():
        np.testing.assert_array_equal(arrays[path], values, err_msg=path)
    body_usable = arrays["proposed_component_usable"][:, BODY]
    assert body_usable.tolist() == [True, False, True, True]
    flags = arrays["observation_quality_flags"]
    assert [bool(int(value) & FLAG) for value in flags] == [False, True, False, False]
    assert int(flags[E2E_FUSED]) & CONN_FLAG
    assert int(flags[E2E_EDGE]) & 2 and not int(flags[E2E_EDGE]) & FLAG
    summary = result["summary"]
    assert summary["rows_proposed_unusable_all_components"]["subject_body"] == 1
    counts = {item["bit"]: item for item in summary["observation_flag_counts"]}
    assert counts[FLAG] == {
        "bit": FLAG,
        "name": "present_organ_mostly_outside_subject_body",
        "rows": 1,
    }
    assert summary["observation_flag_rows_with_undeclared_bits"] == 0

    validated = driver.validate_refined_member_quality(
        **tdriver._validate_options(options)  # noqa: SLF001
    )
    assert validated["status"] == "valid"
    assert validated["summary"] == summary
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="was made with"):
        driver.validate_refined_member_quality(
            **dict(tdriver._validate_options(options), quality_recipe=CONN_ID)  # noqa: SLF001
        )

    imported = driver.import_refined_member_quality(
        analysis_zarr=recording,
        refined_run="refined_001",
        output_run="quality_body_001",
        output_root=tmp_path / "shadow",
    )
    assert imported["status"] == "imported" and imported["selector_eligible"] is False
    in_place = driver.validate_refined_member_quality(
        analysis_zarr=recording,
        refined_run="refined_001",
        output_run="quality_body_001",
        output_root=None,
        quality_recipe=BODY_ID,
    )
    assert in_place["status"] == "valid"
    assert in_place["summary"] == summary
    run = zarr.open_group(
        str(Path(recording) / "subject_mask_quality_runs/quality_body_001"),
        mode="r",
        use_consolidated=False,
    )
    np.testing.assert_array_equal(
        np.asarray(run["proposed_component_usable"][:, BODY]), body_usable
    )


# --- Hard-coded metric positions are the named metrics ----------------------


def test_metric_positions_are_the_named_profile_metrics() -> None:
    wrapped = eye_pair_connectivity_quality_profile_for_policy(
        SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    policy = SubjectV1LrBodyContainmentQualityPolicy()
    profile = body_containment_quality_profile_for_policy(policy)
    wrapped_ids = [metric.metric_id for metric in wrapped.observation_metrics]
    source = policy.payload()["body_containment_source"]

    assert len(wrapped_ids) == 8
    assert wrapped_ids[1:4] == [
        "eye_left_outside_subject_body_fraction",
        "eye_right_outside_subject_body_fraction",
        "swim_bladder_outside_subject_body_fraction",
    ]
    assert wrapped_ids[1:4] == source["organ_metrics"]
    assert [f"{organ}_outside_subject_body_fraction" for organ in source["organs"]] == (
        wrapped_ids[1:4]
    )
    assert [metric.metric_id for metric in profile.observation_metrics] == [
        *wrapped_ids,
        "max_present_organ_outside_subject_body_fraction",
    ]
    assert profile.observation_metrics[:8] == wrapped.observation_metrics


# --- Other persisted paths that offer the recipe ----------------------------

WALL_ROW_8X8 = 0
_ORIGINAL_DEFECT_SURFACES_8X8 = rb._defect_surfaces_8x8  # noqa: SLF001


def _defect_surfaces_8x8_with_a_wall_row() -> tuple[np.ndarray, np.ndarray]:
    """The 8x8 draft rows (clean, cut, shaved, clean) with row 0's body a
    wall line (row 4, columns 1..7) away from both eyes and the bladder."""

    masks, probabilities = _ORIGINAL_DEFECT_SURFACES_8X8()
    masks[WALL_ROW_8X8, BODY] = 0
    masks[WALL_ROW_8X8, BODY, 4, 1:8] = 1
    probabilities[WALL_ROW_8X8, 0] = masks[WALL_ROW_8X8, BODY] * np.uint8(255)
    return masks, probabilities


def test_recording_publisher_publishes_a_body_recipe_member_from_partitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster.subject_masks import activate_recording_bundle as activation
    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )
    from fisheye.shared.zarr.subject_mask_bundle_publication import (
        SUBJECT_MASK_BUNDLE_FAMILY,
    )

    monkeypatch.setattr(rb, "_defect_surfaces_8x8", _defect_surfaces_8x8_with_a_wall_row)
    fixture = conn._recording_publisher_fixture(tmp_path)  # noqa: SLF001
    common = fixture["common"]
    body_partitions = conn._install_connectivity_partitions(  # noqa: SLF001
        common["draft_zarr"], recipe=BODY_ID
    )
    # Partitions of another recipe are refused by a body-recipe publication.
    with pytest.raises(ValueError, match="^Quality partition component or quality contract differs"):
        publish_recording_subject_mask_bundle(
            raw_run="raw_refused",
            refined_run="refined_refused",
            quality_run="quality_refused",
            cache_run="cache_refused",
            bundle_id="bundle_refused",
            local_output_root=tmp_path / "refused_outputs",
            quality_scratch_root=tmp_path / "refused_scratch",
            quality_partition_roots=fixture["connectivity"],
            quality_recipe=BODY_ID,
            **common,
        )
    result = publish_recording_subject_mask_bundle(
        raw_run="raw_body",
        refined_run="refined_body",
        quality_run="quality_body",
        cache_run="cache_body",
        bundle_id="bundle_body",
        local_output_root=tmp_path / "outputs",
        quality_scratch_root=tmp_path / "scratch",
        quality_partition_roots=body_partitions,
        quality_recipe=BODY_ID,
        **common,
    )
    assert result["publication_execution"]["quality_source_mode"] == (
        "receipt_bound_worker_partitions"
    )
    published = zarr.open_group(str(fixture["analysis"]), mode="r", use_consolidated=False)
    quality = published["subject_mask_quality_runs/quality_body"]
    manifest = quality.attrs["run_manifest"]
    assert manifest["schema_version"] == 3
    assert manifest["payload"]["policy"]["policy_id"] == BODY_ID
    assert manifest["payload"]["policy"]["policy_digest"] == GOLDEN_BODY_POLICY_DIGEST
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    masks, _ = _defect_surfaces_8x8_with_a_wall_row()
    expected = _compute(masks)
    usable = np.asarray(quality["proposed_component_usable"][...], dtype=bool)
    np.testing.assert_array_equal(usable, expected.proposed_component_usable)
    assert usable[:, BODY].tolist() == [False, True, True, True]
    flags = np.asarray(quality["observation_quality_flags"][...]).astype(np.uint16)
    assert ((flags & np.uint16(FLAG)) != 0).tolist() == [True, False, False, False]
    bundle = published[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_body"].attrs["run_manifest"]
    assert bundle["schema_version"] == 4
    activated = activation.activate_recording_bundle(
        analysis_zarr=fixture["analysis"], bundle_id="bundle_body", apply=True
    )
    assert activated["status"] == "activated"


def test_clip_package_evidence_builds_a_body_recipe_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.utils import finalize_subject_mask_clip_package as clip
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

    monkeypatch.setattr(rb, "_defect_surfaces_8x8", _defect_surfaces_8x8_with_a_wall_row)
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
        destination=tmp_path / "evidence_body",
        quality_recipe=BODY_ID,
    )
    partition = tmp_path / "evidence_body/quality_partition"
    import json

    receipt = json.loads((partition / "receipt.json").read_text())
    assert receipt["schema_version"] == 2
    assert receipt["payload"]["quality_profile"]["profile_id"] == BODY_ID
    assert receipt["payload"]["quality_policy"]["policy_digest"] == GOLDEN_BODY_POLICY_DIGEST
    binding = root["refined_subject_masks_runs/refined_clip_a"].attrs[
        "subject_mask_worker_semantic_receipt_binding"
    ]
    refined_receipt = json.loads((draft / binding["relative_path"]).read_text())
    validate_subject_mask_quality_partition(
        partition, source_worker_receipt=refined_receipt, quality_recipe=BODY_RECIPE
    )
    arrays = load_subject_mask_quality_partition_arrays(partition)
    usable = np.asarray(arrays["proposed_component_usable"], dtype=bool)
    assert usable[:, BODY].tolist() == [False, True]
    flags = np.asarray(arrays["observation_quality_flags"]).astype(np.uint16)
    assert ((flags & np.uint16(FLAG)) != 0).tolist() == [True, False]


def test_cli_parsers_offer_the_body_recipe_and_keep_the_default() -> None:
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
            item for item in parser._actions if item.dest == "quality_recipe"  # noqa: SLF001
        )
        assert action.default is None
        assert BODY_ID in tuple(action.choices)


@pytest.mark.parametrize("scope", ["full", "downstream"])
def test_clipped_planner_renders_the_body_recipe_only_when_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    plan = rb._clipped_plan_with_recipe(  # noqa: SLF001
        tmp_path / "body", monkeypatch, BODY_ID, workflow_scope=scope
    )
    assert plan.to_json()["subject_mask_quality_recipe"] == BODY_ID
    workflow = plan.lsf_workflow.to_json()
    packages = rb._commands(workflow, "fisheye.utils.finalize_subject_mask_clip_package")  # noqa: SLF001
    publishers = rb._commands(  # noqa: SLF001
        workflow, "fisheye.cluster.subject_masks.publish_receipt_composed_bundle"
    )
    assert packages and publishers
    for command_line in (*packages, *publishers):
        assert rb._recipe_args(command_line) == [BODY_ID]  # noqa: SLF001


def test_whole_recording_planner_renders_the_body_recipe_only_when_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.fisheye.test_eye_assignment_method_planners import (
        _whole_recording_plan,
    )

    plan = _whole_recording_plan(tmp_path / "body", monkeypatch, mask_quality_recipe=BODY_ID)
    publishers = rb._commands(  # noqa: SLF001
        plan.to_json(), "fisheye.cluster.subject_masks.publish_recording_bundle"
    )
    assert publishers
    for command_line in publishers:
        assert rb._recipe_args(command_line) == [BODY_ID]  # noqa: SLF001
