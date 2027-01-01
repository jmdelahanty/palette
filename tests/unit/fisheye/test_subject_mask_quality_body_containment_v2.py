"""Body-containment quality recipe: version 1 preservation and version 2.

Version 1 of ``subject_v1_lr_eye_pair_connectivity_body_containment_observation_local``
is frozen here (policy record, profile and kernel bytes on a systematic block)
so that registering version 2 of the same profile id cannot move it.
"""

from __future__ import annotations

import hashlib
import itertools

import numpy as np

from fisheye.shared.zarr import subject_mask_quality_body_containment as body_module
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_body_containment import (
    OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY,
    SubjectV1LrBodyContainmentQualityPolicy,
    body_containment_quality_profile_for_policy,
    compute_subject_mask_body_containment_quality_block,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    SubjectV1LrEyePairConnectivityQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_V1_LR_COMPONENTS,
    SubjectV1LrObservationQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from tests.unit.fisheye import test_subject_mask_quality_eye_pair_connectivity as conn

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
