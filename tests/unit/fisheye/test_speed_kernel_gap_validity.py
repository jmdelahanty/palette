"""Preservation and correction tests for the track speed kernel.

Two scientific defects are corrected by ``track_kinematics.v2``:

1. hysteresis state used to be carried across invalid transitions (frame
   gaps, non-finite positions, teleports);
2. the per-sample linear validity mask was ignored, so a finite position on
   an unobserved / source-unobserved / position-invalid sample still
   contributed to speed.

The legacy behaviour must stay reachable bit-for-bit (historical
``track_kinematics.v1`` runs are revalidated by recomputation), so the first
half of this module pins the legacy arguments against a frozen verbatim copy
of the pre-change kernel and against golden digests captured from the
unmodified code.
"""

from __future__ import annotations

import hashlib
import itertools
from typing import Any, Mapping

import numpy as np
import pytest

from fisheye.analysis import compute_speed as speed_mod
from fisheye.analysis import track_kinematics as mod
from fisheye.analysis.compute_speed import compute_track_speed
from tests.unit.fisheye.speed_kernel_v1_reference import (
    LEGACY_TRACK_SPEED_ARRAY_FIELDS,
    LEGACY_TRACK_SPEED_SCALAR_FIELDS,
    legacy_compute_track_speed,
)

# Arguments that select the historical ``track_kinematics.v1`` behaviour.
# The raw kernel keeps them as its defaults (the legacy ``compute_speed`` CLI
# and every direct caller are unchanged), so both spellings are pinned.  The
# maintained builder defaults to the corrected behaviour, so the legacy path
# must be requested explicitly there.
LEGACY_KERNEL_KWARG_SPELLINGS: dict[str, dict[str, Any]] = {
    "defaults": {},
    "explicit": {"hysteresis_gap_policy": "carry", "sample_valid": None},
}
LEGACY_KERNEL_KWARGS: dict[str, Any] = LEGACY_KERNEL_KWARG_SPELLINGS["explicit"]
LEGACY_BUILDER_KWARGS: dict[str, Any] = {
    "hysteresis_gap_policy": "carry",
    "transition_sample_validity_policy": "ignore",
}
CORRECTED_BUILDER_KWARGS: dict[str, Any] = {
    "hysteresis_gap_policy": "reset",
    "transition_sample_validity_policy": "require_linear_sample_valid",
}


# ---------------------------------------------------------------------------
# Deterministic inputs (exact binary fractions only, so every platform sees
# the same float64 values and the golden digests are reproducible).
# ---------------------------------------------------------------------------


def _lcg(count: int, seed: int) -> np.ndarray:
    """Return ``count`` deterministic integers in ``[0, 2**16)``."""

    state = int(seed) & 0xFFFFFFFF
    out = np.empty(count, dtype=np.int64)
    for index in range(count):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        out[index] = state >> 16
    return out


def _path_from_steps(steps_x: np.ndarray, steps_y: np.ndarray | None = None) -> np.ndarray:
    steps_x = np.asarray(steps_x, dtype=np.float64)
    steps_y = (
        np.zeros_like(steps_x)
        if steps_y is None
        else np.asarray(steps_y, dtype=np.float64)
    )
    x = np.concatenate([[0.0], np.cumsum(steps_x)])
    y = np.concatenate([[0.0], np.cumsum(steps_y)])
    return np.column_stack([x, y])


def _scenario_gap_while_moving() -> tuple[np.ndarray, np.ndarray]:
    positions = _path_from_steps([5, 5, 5, 3, 1, 1, 1, 1, 5, 1, 1, 1, 1, 3, 3])
    frames = np.arange(positions.shape[0], dtype=np.int64)
    frames[4:] += 3  # the step of 3 px spans a 4-frame gap
    return frames, positions


def _scenario_nan_run_while_moving() -> tuple[np.ndarray, np.ndarray]:
    positions = _path_from_steps([5, 5, 5, 1, 1, 1, 1, 1, 1, 5, 1, 1, 1, 1, 3])
    positions[4:6] = np.nan
    frames = np.arange(positions.shape[0], dtype=np.int64)
    return frames, positions


def _scenario_teleport_while_moving() -> tuple[np.ndarray, np.ndarray]:
    positions = _path_from_steps([5, 5, 5, 700, 1, 1, 1, 1, 5, 1, 1, 1, 1, 3, 3])
    frames = np.arange(positions.shape[0], dtype=np.int64)
    return frames, positions


def _scenario_in_band_sequences() -> tuple[np.ndarray, np.ndarray]:
    positions = _path_from_steps(
        [5, 1, 3, 1, 1, 1, 3, 3, 3, 5, 3, 1, 3, 1, 1, 3, 1, 1, 1, 1, 3, 5, 2, 4, 2]
    )
    frames = np.arange(positions.shape[0], dtype=np.int64)
    return frames, positions


def _scenario_mixed_long() -> tuple[np.ndarray, np.ndarray]:
    count = 400
    raw_x = _lcg(count, seed=11)
    raw_y = _lcg(count, seed=29)
    # Steps are multiples of 1/8 px in [-6, 6); most are sub-threshold jitter.
    steps_x = ((raw_x % 97) - 48) / 8.0
    steps_y = ((raw_y % 97) - 48) / 8.0
    quiet = (_lcg(count, seed=5) % 5) != 0
    steps_x[quiet] /= 8.0
    steps_y[quiet] /= 8.0
    positions = _path_from_steps(steps_x, steps_y)
    frames = np.arange(positions.shape[0], dtype=np.int64)
    # Frame gaps of varying length.
    for start, gap in ((40, 1), (90, 7), (91, 2), (200, 120), (333, 3)):
        frames[start:] += gap
    # Non-finite runs (single, multi-sample, one coordinate only).
    positions[60] = np.nan
    positions[150:154] = np.nan
    positions[250, 1] = np.inf
    # Teleports out and back, and a permanent relocation.
    positions[120] += 900.0
    positions[300:] += np.array([-650.0, 20.0])
    return frames, positions


def _scenario_unsorted_frames() -> tuple[np.ndarray, np.ndarray]:
    frames, positions = _scenario_gap_while_moving()
    order = np.argsort(_lcg(frames.size, seed=3), kind="stable")
    return frames[order], positions[order]


def _scenario_duplicate_frame() -> tuple[np.ndarray, np.ndarray]:
    positions = _path_from_steps([5, 5, 5, 1, 1, 1, 5, 5])
    frames = np.array([0, 1, 2, 3, 3, 4, 5, 6, 7], dtype=np.int64)
    return frames, positions


def _scenario_empty() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(0, dtype=np.int64), np.zeros((0, 2), dtype=np.float64)


def _scenario_single_sample() -> tuple[np.ndarray, np.ndarray]:
    return np.array([7], dtype=np.int64), np.array([[1.0, 2.0]])


def _scenario_two_samples() -> tuple[np.ndarray, np.ndarray]:
    return np.array([7, 8], dtype=np.int64), np.array([[1.0, 2.0], [6.0, 2.0]])


def _scenario_clean() -> tuple[np.ndarray, np.ndarray]:
    """Gap-free, finite, teleport-free track with moving and resting phases."""

    count = 300
    raw_x = _lcg(count, seed=101)
    raw_y = _lcg(count, seed=202)
    steps_x = ((raw_x % 97) - 48) / 8.0
    steps_y = ((raw_y % 97) - 48) / 8.0
    quiet = (_lcg(count, seed=303) % 4) != 0
    steps_x[quiet] /= 16.0
    steps_y[quiet] /= 16.0
    positions = _path_from_steps(steps_x, steps_y)
    frames = np.arange(positions.shape[0], dtype=np.int64) + 1000
    return frames, positions


SCENARIOS = {
    "gap_while_moving": _scenario_gap_while_moving,
    "nan_run_while_moving": _scenario_nan_run_while_moving,
    "teleport_while_moving": _scenario_teleport_while_moving,
    "in_band_sequences": _scenario_in_band_sequences,
    "mixed_long": _scenario_mixed_long,
    "unsorted_frames": _scenario_unsorted_frames,
    "duplicate_frame": _scenario_duplicate_frame,
    "empty": _scenario_empty,
    "single_sample": _scenario_single_sample,
    "two_samples": _scenario_two_samples,
    "clean": _scenario_clean,
}

_HYSTERESIS_CONFIGS: tuple[dict[str, Any], ...] = (
    {},
    {
        "hysteresis_high_px": 4.0,
        "hysteresis_low_px": 2.0,
        "hysteresis_min_frames": 3,
        "hysteresis_band_policy": "reset",
    },
    {
        "hysteresis_high_px": 4.0,
        "hysteresis_low_px": 2.0,
        "hysteresis_min_frames": 3,
        "hysteresis_band_policy": "latch",
    },
    {
        "hysteresis_high_px": 4.0,
        "hysteresis_low_px": 2.0,
        "hysteresis_min_frames": None,
        "hysteresis_band_policy": "latch",
    },
    {
        "hysteresis_high_px": 1.0,
        "hysteresis_low_px": 0.5,
        "hysteresis_min_frames": 1,
        "hysteresis_band_policy": "reset",
    },
)
_SMOOTHING_CONFIGS: tuple[dict[str, Any], ...] = (
    {"smoothing_method": "moving_average", "smoothing_alignment": "centered"},
    {"smoothing_method": "moving_average", "smoothing_alignment": "causal"},
    {
        "smoothing_method": "savitzky_golay",
        "smoothing_alignment": "centered",
        "savgol_polyorder": 3,
    },
)
_TIMING_CONFIGS: tuple[dict[str, Any], ...] = (
    {"fps": 60.0, "smooth_seconds": 0.05},
    {"fps": 1.0, "smooth_seconds": 3.0, "distance_smooth_seconds": 3.0},
    {"fps": 120.0, "smooth_seconds": 0.05, "distance_smooth_seconds": 0.1},
    {"fps": 60.0, "smooth_seconds": 0.0},
)


def _kernel_configs(*, include_savgol: bool = True) -> list[dict[str, Any]]:
    configs = []
    for hysteresis, smoothing, timing in itertools.product(
        _HYSTERESIS_CONFIGS, _SMOOTHING_CONFIGS, _TIMING_CONFIGS
    ):
        if not include_savgol and smoothing["smoothing_method"] != "moving_average":
            continue
        configs.append({**timing, **hysteresis, **smoothing})
    return configs


def _speeds_as_mapping(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    return {
        name: getattr(result, name)
        for name in LEGACY_TRACK_SPEED_ARRAY_FIELDS + LEGACY_TRACK_SPEED_SCALAR_FIELDS
    }


def _assert_bit_identical(left: Any, right: Any, *, label: str) -> None:
    left_map = _speeds_as_mapping(left)
    right_map = _speeds_as_mapping(right)
    for name in LEGACY_TRACK_SPEED_ARRAY_FIELDS:
        a = np.asarray(left_map[name])
        b = np.asarray(right_map[name])
        assert a.dtype == b.dtype, f"{label}: {name} dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{label}: {name} shape {a.shape} != {b.shape}"
        assert a.tobytes() == b.tobytes(), f"{label}: {name} bytes differ"
    for name in LEGACY_TRACK_SPEED_SCALAR_FIELDS:
        assert left_map[name] == right_map[name], f"{label}: {name} differs"


def _update_digest(digest: Any, value: Any, *, label: str) -> None:
    if isinstance(value, Mapping):
        for key in sorted(value, key=str):
            _update_digest(digest, value[key], label=f"{label}/{key}")
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(
            f"{label}|{array.dtype.str}|{array.shape}|".encode("utf-8")
        )
        digest.update(array.tobytes())
        digest.update(b"\n")
        return
    if isinstance(value, (bool, np.bool_, int, np.integer, str)) or value is None:
        digest.update(f"{label}|{value!r}\n".encode("utf-8"))
        return
    if isinstance(value, (float, np.floating)):
        digest.update(f"{label}|{float(value).hex()}\n".encode("utf-8"))
        return
    raise TypeError(f"{label}: unsupported golden leaf type {type(value)!r}")


def _kernel_digest(result: Any) -> str:
    digest = hashlib.sha256()
    mapping = _speeds_as_mapping(result)
    for name in LEGACY_TRACK_SPEED_ARRAY_FIELDS:
        _update_digest(digest, np.asarray(mapping[name]), label=name)
    for name in LEGACY_TRACK_SPEED_SCALAR_FIELDS:
        _update_digest(digest, int(mapping[name]), label=name)
    return digest.hexdigest()


def _scenario_digest(name: str, **extra: Any) -> str:
    """Digest every moving-average configuration of one scenario."""

    frames, positions = SCENARIOS[name]()
    digest = hashlib.sha256()
    for config in _kernel_configs(include_savgol=False):
        result = compute_track_speed(
            frames.copy(), positions.copy(), **config, **extra
        )
        digest.update(_kernel_digest(result).encode("ascii"))
    return digest.hexdigest()


# Captured from the unmodified kernel at origin/main db51627a1.
GOLDEN_V1_KERNEL_DIGESTS = {
    "gap_while_moving": (
        "974d0e17958f9008e22bc592df6e23ce61668c705ce7e9df61aad9b29d5419a0"
    ),
    "nan_run_while_moving": (
        "34155e09947c0593e4caaff379deb80e5a08627f10a3b4282c2f8ceed77ef434"
    ),
    "teleport_while_moving": (
        "e179df53fb767861e63f1beb057246c52c7debf554885b735fdd617d6fdb37b2"
    ),
    "in_band_sequences": (
        "b1554209180f598f55688d02bb8f6469001c41d5589a5ffaa3b39feab7f96226"
    ),
    "mixed_long": (
        "e3fd482c30d835811e624fb9799373d61cdc3a8298a22756400f69034945972c"
    ),
    "unsorted_frames": (
        "974d0e17958f9008e22bc592df6e23ce61668c705ce7e9df61aad9b29d5419a0"
    ),
    "duplicate_frame": (
        "b761ea88c6c04d1463138917eaf5bd44ae4cb5bbcbcc61cc3ceb983f1f5f7018"
    ),
    "empty": (
        "2f479de8e5371f993dd2ba4f14d36b990ebcf98000f992acfda798666c95dbf7"
    ),
    "single_sample": (
        "6236d96fe71b074317f7e703314e1af2f56de8317ef8d4bb40f2534e8cac46ae"
    ),
    "two_samples": (
        "aa8961a0b219321b47b8fe1417aa08c2ccbac1fdcca278b679c15c43f244bf1d"
    ),
    "clean": (
        "1e866bc115265d5c8eff556c1cf346b78ac947bf99aa6827c737c5c9d4d70eb2"
    ),
}


# ---------------------------------------------------------------------------
# Preservation: the raw kernel with legacy arguments.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", sorted(LEGACY_KERNEL_KWARG_SPELLINGS))
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_legacy_kernel_arguments_match_frozen_v1_reference(
    scenario: str,
    spelling: str,
) -> None:
    frames, positions = SCENARIOS[scenario]()
    legacy_kwargs = LEGACY_KERNEL_KWARG_SPELLINGS[spelling]
    for config in _kernel_configs():
        expected = legacy_compute_track_speed(
            frames.copy(), positions.copy(), **config
        )
        actual = compute_track_speed(
            frames.copy(), positions.copy(), **config, **legacy_kwargs
        )
        _assert_bit_identical(actual, expected, label=f"{scenario} {config}")


@pytest.mark.parametrize("spelling", sorted(LEGACY_KERNEL_KWARG_SPELLINGS))
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_legacy_kernel_arguments_match_golden_v1_digests(
    scenario: str,
    spelling: str,
) -> None:
    assert (
        _scenario_digest(scenario, **LEGACY_KERNEL_KWARG_SPELLINGS[spelling])
        == GOLDEN_V1_KERNEL_DIGESTS[scenario]
    )


def _legacy_hysteresis_filtered(positions: np.ndarray, frames: np.ndarray) -> list[float]:
    speeds = compute_track_speed(
        frames,
        positions,
        fps=1.0,
        smooth_seconds=1.0,
        hysteresis_high_px=4.0,
        hysteresis_low_px=2.0,
        hysteresis_min_frames=3,
        hysteresis_band_policy="latch",
        **LEGACY_KERNEL_KWARGS,
    )
    return speeds.frame_path_distance_filtered.tolist()


def test_legacy_carry_keeps_moving_state_across_frame_gap() -> None:
    # Historical defect, pinned on purpose: the fish is "moving" before the
    # gap, so sub-threshold 1 px jitter after the gap is still passed through
    # until the exit debounce (3 low frames) finally fires.
    frames, positions = _scenario_gap_while_moving()
    assert _legacy_hysteresis_filtered(positions, frames) == [
        0.0, 5.0, 5.0, 5.0,  # moving
        0.0,  # frame gap: invalid transition
        1.0, 1.0,  # carried "moving" state leaks jitter after the gap
        0.0, 0.0,  # debounce reached
        5.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    ]


def test_legacy_carry_keeps_moving_state_across_nan_run() -> None:
    frames, positions = _scenario_nan_run_while_moving()
    assert _legacy_hysteresis_filtered(positions, frames) == [
        0.0, 5.0, 5.0, 5.0,
        0.0, 0.0, 0.0,  # transitions touching the two NaN samples
        1.0, 1.0,  # carried state
        0.0,
        5.0, 1.0, 1.0, 0.0, 0.0, 0.0,
    ]


def test_legacy_carry_keeps_moving_state_across_teleport() -> None:
    frames, positions = _scenario_teleport_while_moving()
    assert _legacy_hysteresis_filtered(positions, frames) == [
        0.0, 5.0, 5.0, 5.0,
        0.0,  # 700 px teleport: invalid transition
        1.0, 1.0,  # carried state
        0.0, 0.0,
        5.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    ]


# ---------------------------------------------------------------------------
# Preservation: build_track_datasets with legacy arguments.
# ---------------------------------------------------------------------------


def _builder_inputs() -> dict[str, Any]:
    """Two interleaved tracks with gaps, NaNs, teleports and unobserved rows."""

    per_track = 160
    blocks = []
    for track_id, seed in ((3, 17), (8, 71)):
        raw_x = _lcg(per_track - 1, seed=seed)
        raw_y = _lcg(per_track - 1, seed=seed + 1)
        steps_x = ((raw_x % 97) - 48) / 8.0
        steps_y = ((raw_y % 97) - 48) / 8.0
        quiet = (_lcg(per_track - 1, seed=seed + 2) % 4) != 0
        steps_x[quiet] /= 8.0
        steps_y[quiet] /= 8.0
        positions = _path_from_steps(steps_x, steps_y) + 100.0 * track_id
        frames = np.arange(per_track, dtype=np.int64) + 10 * track_id
        for start, gap in ((30, 2), (70, 40), (120, 1)):
            frames[start:] += gap
        positions[45] = np.nan
        positions[100:103] = np.nan
        positions[140:] += np.array([600.0, -30.0])
        headings = ((_lcg(per_track, seed=seed + 3) % 720) - 360) / 2.0
        keypoint_success = (_lcg(per_track, seed=seed + 4) % 11) != 0
        headings = headings.astype(np.float32)
        headings[~keypoint_success] = np.nan
        # 0 = observed detection, 1 = interpolated/unobserved source row.  The
        # interpolated rows keep finite positions, which is exactly the case
        # the legacy kernel does not gate.
        detection_source = ((_lcg(per_track, seed=seed + 5) % 9) == 0).astype(np.int8)
        detection_source[[10, 11, 12, 55, 130]] = 1
        blocks.append(
            {
                "track_ids": np.full(per_track, track_id, dtype=np.int64),
                "frames": frames,
                "positions_px": positions,
                "headings_deg": headings,
                "keypoint_success": keypoint_success,
                "detection_source": detection_source,
            }
        )
    merged = {
        name: np.concatenate([block[name] for block in blocks])
        for name in blocks[0]
    }
    order = np.argsort(_lcg(2 * per_track, seed=1234), kind="stable")
    return {name: values[order] for name, values in merged.items()}


_BUILDER_CONFIGS: dict[str, dict[str, Any]] = {
    "maintained_defaults": {
        "fps": 60.0,
        "smooth_seconds": 0.05,
        "pixel_to_mm": 0.03125,
        "hysteresis_high_px": 4.0,
        "hysteresis_low_px": 2.0,
        "hysteresis_min_frames": 3,
    },
    "legacy_reset_centered": {
        "fps": 60.0,
        "smooth_seconds": 0.05,
        "pixel_to_mm": 0.03125,
        "hysteresis_high_px": 4.0,
        "hysteresis_low_px": 2.0,
        "hysteresis_min_frames": 3,
        "hysteresis_band_policy": "reset",
        "smoothing_alignment": "centered",
    },
    "no_hysteresis_pixel_only": {
        "fps": 120.0,
        "smooth_seconds": 0.05,
        "pixel_to_mm": None,
    },
}


def _builder_array_digest(tracks: Mapping[int, Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for track_id in sorted(tracks):
        _update_digest(digest, tracks[track_id], label=f"track_{track_id}")
    return digest.hexdigest()


def _independent_validity(inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    count = inputs["frames"].shape[0]
    position_valid = (_lcg(count, seed=901) % 7) != 0
    position_valid &= np.all(np.isfinite(inputs["positions_px"]), axis=1)
    heading_valid = np.asarray(inputs["keypoint_success"], dtype=bool).copy()
    return {"position_valid": position_valid, "heading_valid": heading_valid}


# Captured from the unmodified builder at origin/main db51627a1.
GOLDEN_V1_BUILDER_DIGESTS = {
    "maintained_defaults": (
        "c746b93ec07d4905861eef24236bf915c5bb7c17d02e42cd256e65e09a32df6c"
    ),
    "legacy_reset_centered": (
        "a3596f3066b368c6011c8db011a798947cdb10951381f964694b5cefdc1f9245"
    ),
    "no_hysteresis_pixel_only": (
        "8903a55ba438abb1c6c13ab43303afc38869feb92c1618dbcfe7e6d05f81e538"
    ),
    "independent_profile": (
        "719ee44875c27f143118594a9ea0c1d706e2518796f9a3bbe9f9e34af7af58b9"
    ),
}


@pytest.mark.parametrize("config_name", sorted(_BUILDER_CONFIGS))
def test_legacy_builder_arguments_match_golden_v1_digests(config_name: str) -> None:
    tracks, _summaries = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
        **LEGACY_BUILDER_KWARGS,
    )
    assert _builder_array_digest(tracks) == GOLDEN_V1_BUILDER_DIGESTS[config_name]


def test_legacy_builder_arguments_match_golden_v1_digest_independent_profile() -> None:
    inputs = _builder_inputs()
    inputs["detection_source"] = None
    tracks, _summaries = mod.build_track_datasets(
        **inputs,
        **_BUILDER_CONFIGS["maintained_defaults"],
        **_independent_validity(inputs),
        validity_profile=mod.TRACK_SAMPLE_VALIDITY_INDEPENDENT_PROFILE,
        **LEGACY_BUILDER_KWARGS,
    )
    assert (
        _builder_array_digest(tracks)
        == GOLDEN_V1_BUILDER_DIGESTS["independent_profile"]
    )


@pytest.mark.parametrize("config_name", sorted(_BUILDER_CONFIGS))
def test_legacy_builder_arguments_route_through_frozen_v1_kernel(
    config_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The legacy builder path is exactly the frozen v1 kernel, per track."""

    expected_tracks, expected_summaries = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
        **LEGACY_BUILDER_KWARGS,
    )

    calls: list[dict[str, Any]] = []

    def frozen_kernel(frames: np.ndarray, positions: np.ndarray, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        legacy_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in {"sample_valid", "hysteresis_gap_policy"}
        }
        return speed_mod.TrackSpeeds(
            **legacy_compute_track_speed(frames, positions, **legacy_kwargs)
        )

    monkeypatch.setattr(mod, "compute_track_speed", frozen_kernel)
    actual_tracks, actual_summaries = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
        **LEGACY_BUILDER_KWARGS,
    )

    assert len(calls) == 2
    for call in calls:
        assert call.get("sample_valid") is None
        assert call.get("hysteresis_gap_policy", "carry") == "carry"
    assert _builder_array_digest(actual_tracks) == _builder_array_digest(
        expected_tracks
    )
    assert repr(actual_summaries) == repr(expected_summaries)


# ---------------------------------------------------------------------------
# Identity: on clean data the correction changes nothing.
# ---------------------------------------------------------------------------


def test_clean_track_is_bit_identical_under_legacy_and_corrected_kernel() -> None:
    frames, positions = _scenario_clean()
    all_valid = np.ones(frames.shape[0], dtype=bool)
    for config in _kernel_configs():
        legacy = compute_track_speed(
            frames.copy(),
            positions.copy(),
            **config,
            hysteresis_gap_policy="carry",
            sample_valid=None,
        )
        corrected = compute_track_speed(
            frames.copy(),
            positions.copy(),
            **config,
            hysteresis_gap_policy="reset",
            sample_valid=all_valid.copy(),
        )
        # Guard the fixture itself: every transition after the first is valid.
        assert legacy.transition_valid[1:].all()
        _assert_bit_identical(corrected, legacy, label=f"clean {config}")


def _clean_builder_inputs() -> dict[str, Any]:
    blocks = []
    for track_id, seed in ((2, 41), (5, 43)):
        frames, positions = _scenario_clean()
        count = frames.shape[0]
        headings = (((_lcg(count, seed=seed) % 720) - 360) / 2.0).astype(np.float32)
        blocks.append(
            {
                "track_ids": np.full(count, track_id, dtype=np.int64),
                "frames": frames + track_id,
                "positions_px": positions + 50.0 * track_id,
                "headings_deg": headings,
                "keypoint_success": np.ones(count, dtype=bool),
                "detection_source": np.zeros(count, dtype=np.int8),
            }
        )
    merged = {
        name: np.concatenate([block[name] for block in blocks])
        for name in blocks[0]
    }
    order = np.argsort(_lcg(merged["frames"].shape[0], seed=77), kind="stable")
    return {name: values[order] for name, values in merged.items()}


@pytest.mark.parametrize("config_name", sorted(_BUILDER_CONFIGS))
def test_clean_tracks_are_bit_identical_under_legacy_and_corrected_builder(
    config_name: str,
) -> None:
    legacy_tracks, legacy_summaries = mod.build_track_datasets(
        **_clean_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
        **LEGACY_BUILDER_KWARGS,
    )
    corrected_tracks, corrected_summaries = mod.build_track_datasets(
        **_clean_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
        **CORRECTED_BUILDER_KWARGS,
    )
    default_tracks, default_summaries = mod.build_track_datasets(
        **_clean_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
    )

    for track in legacy_tracks.values():
        assert track["linear_sample_valid"].all()
        assert track["transition_valid"][1:].all()
    assert _builder_array_digest(corrected_tracks) == _builder_array_digest(
        legacy_tracks
    )
    assert _builder_array_digest(default_tracks) == _builder_array_digest(
        legacy_tracks
    )
    assert repr(corrected_summaries) == repr(legacy_summaries)
    assert repr(default_summaries) == repr(legacy_summaries)


# ---------------------------------------------------------------------------
# Correction 1: hysteresis state resets on every invalid transition.
# ---------------------------------------------------------------------------


def _filtered(
    frames: np.ndarray,
    positions: np.ndarray,
    *,
    gap_policy: str,
    band_policy: str = "latch",
    sample_valid: np.ndarray | None = None,
) -> list[float]:
    speeds = compute_track_speed(
        frames,
        positions,
        fps=1.0,
        smooth_seconds=1.0,
        hysteresis_high_px=4.0,
        hysteresis_low_px=2.0,
        hysteresis_min_frames=3,
        hysteresis_band_policy=band_policy,
        hysteresis_gap_policy=gap_policy,
        sample_valid=sample_valid,
    )
    return speeds.frame_path_distance_filtered.tolist()


def test_reset_clears_moving_state_after_frame_gap() -> None:
    frames, positions = _scenario_gap_while_moving()
    assert _filtered(frames, positions, gap_policy="reset") == [
        0.0, 5.0, 5.0, 5.0,  # moving
        0.0,  # frame gap: invalid transition, state reset
        0.0, 0.0, 0.0, 0.0,  # 1 px jitter after the gap stays suppressed
        5.0,  # re-crosses the high threshold
        1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    ]


def test_reset_clears_moving_state_after_nan_run() -> None:
    frames, positions = _scenario_nan_run_while_moving()
    assert _filtered(frames, positions, gap_policy="reset") == [
        0.0, 5.0, 5.0, 5.0,
        0.0, 0.0, 0.0,  # transitions touching the two NaN samples
        0.0, 0.0, 0.0,  # jitter after the NaN run stays suppressed
        5.0, 1.0, 1.0, 0.0, 0.0, 0.0,
    ]


def test_reset_clears_moving_state_after_teleport() -> None:
    frames, positions = _scenario_teleport_while_moving()
    assert _filtered(frames, positions, gap_policy="reset") == [
        0.0, 5.0, 5.0, 5.0,
        0.0,  # teleport: invalid transition, state reset
        0.0, 0.0, 0.0, 0.0,
        5.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    ]


@pytest.mark.parametrize("band_policy", ("latch", "reset"))
def test_reset_requires_recrossing_high_threshold_after_gap(band_policy: str) -> None:
    # In-band motion (3 px, between low=2 and high=4) keeps a moving fish
    # moving.  After a gap it is no longer evidence of movement on its own.
    positions = _path_from_steps([5, 5, 9, 3, 3, 3, 5, 3])
    frames = np.arange(positions.shape[0], dtype=np.int64)
    frames[3:] += 10

    carried = _filtered(
        frames, positions, gap_policy="carry", band_policy=band_policy
    )
    reset = _filtered(frames, positions, gap_policy="reset", band_policy=band_policy)

    assert carried == [0.0, 5.0, 5.0, 0.0, 3.0, 3.0, 3.0, 5.0, 3.0]
    assert reset == [0.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 5.0, 3.0]


def test_reset_applies_to_every_gap_length() -> None:
    for gap_frames in (1, 2, 30, 100_000):
        positions = _path_from_steps([5, 5, 3, 3, 3])
        frames = np.arange(positions.shape[0], dtype=np.int64)
        frames[3:] += gap_frames
        assert _filtered(frames, positions, gap_policy="reset") == [
            0.0, 5.0, 5.0, 0.0, 0.0, 0.0,
        ], gap_frames
        assert _filtered(frames, positions, gap_policy="carry") == [
            0.0, 5.0, 5.0, 0.0, 3.0, 3.0,
        ], gap_frames


def test_reset_only_changes_hysteresis_filtered_and_downstream_surfaces() -> None:
    frames, positions = _scenario_mixed_long()
    for config in _kernel_configs():
        carried = compute_track_speed(
            frames.copy(), positions.copy(), **config, hysteresis_gap_policy="carry"
        )
        reset = compute_track_speed(
            frames.copy(), positions.copy(), **config, hysteresis_gap_policy="reset"
        )
        for name in (
            "frames",
            "delta_frames",
            "delta_seconds",
            "transition_valid",
            "transition_reason_code",
            "speed_raw",
            "frame_path_distance_raw",
            "seconds",
        ):
            assert (
                getattr(carried, name).tobytes() == getattr(reset, name).tobytes()
            ), (name, config)
        if config.get("hysteresis_high_px") is None:
            # Without hysteresis there is no state to reset.
            _assert_bit_identical(reset, carried, label=f"no hysteresis {config}")
        else:
            # Resetting can only remove passed-through motion, never add it.
            assert np.all(
                reset.frame_path_distance_filtered
                <= carried.frame_path_distance_filtered
            )


def test_reset_is_observable_on_the_mixed_track() -> None:
    frames, positions = _scenario_mixed_long()
    kwargs = dict(
        fps=60.0,
        smooth_seconds=0.05,
        hysteresis_high_px=4.0,
        hysteresis_low_px=2.0,
        hysteresis_min_frames=3,
        hysteresis_band_policy="latch",
        smoothing_alignment="causal",
    )
    carried = compute_track_speed(
        frames.copy(), positions.copy(), **kwargs, hysteresis_gap_policy="carry"
    )
    reset = compute_track_speed(
        frames.copy(), positions.copy(), **kwargs, hysteresis_gap_policy="reset"
    )
    assert (
        carried.frame_path_distance_filtered.tobytes()
        != reset.frame_path_distance_filtered.tobytes()
    )


def test_known_residual_smoothing_windows_still_span_invalid_transitions() -> None:
    """Characterization, not endorsement: the correction is scoped to state.

    ``reset`` stops the hysteresis *state* from crossing an invalid transition.
    The smoothing windows are still index-based: they skip invalid transitions
    but average the valid ones on both sides, and ``speed_averaged`` is defined
    wherever its window holds any finite ``speed_smoothed``.  So after a gap a
    stationary fish still inherits pre-gap motion in ``speed_smoothed`` (causal
    alignment) and ``speed_averaged`` (both alignments), exactly as in v1.
    Changing that is a separate, versioned scientific decision.
    """

    positions = _path_from_steps([6, 6, 6, 3, 0, 0, 0, 0])
    frames = np.arange(positions.shape[0], dtype=np.int64)
    frames[4:] += 50  # stationary after a 51-frame gap
    nan = float("nan")
    expected = {
        "causal": {
            "speed_smoothed": [nan, 6.0, 6.0, 6.0, nan, 3.0, 0.0, 0.0, 0.0],
            "speed_averaged": [nan, 6.0, 6.0, 6.0, 6.0, 4.5, 1.5, 1.0, 0.0],
        },
        "centered": {
            "speed_smoothed": [nan, 6.0, 6.0, 6.0, nan, 0.0, 0.0, 0.0, 0.0],
            "speed_averaged": [6.0, 6.0, 6.0, 6.0, 3.0, 0.0, 0.0, 0.0, 0.0],
        },
    }
    for alignment, surfaces in expected.items():
        results = {
            gap_policy: compute_track_speed(
                frames,
                positions,
                fps=1.0,
                smooth_seconds=3.0,
                distance_smooth_seconds=3.0,
                hysteresis_high_px=4.0,
                hysteresis_low_px=2.0,
                hysteresis_min_frames=3,
                hysteresis_band_policy="latch",
                smoothing_alignment=alignment,
                hysteresis_gap_policy=gap_policy,
            )
            for gap_policy in ("carry", "reset")
        }
        # The fish does not move after the gap, so both policies agree here.
        _assert_bit_identical(results["reset"], results["carry"], label=alignment)
        assert results["reset"].frame_path_distance_filtered.tolist() == [
            0.0, 6.0, 6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        for name, values in surfaces.items():
            np.testing.assert_array_equal(
                getattr(results["reset"], name),
                np.asarray(values, dtype=np.float32),
            )


# ---------------------------------------------------------------------------
# Correction 2: per-sample validity gates transitions.
# ---------------------------------------------------------------------------


def test_sample_invalid_finite_position_invalidates_both_adjacent_transitions() -> None:
    positions = _path_from_steps([1, 1, 1, 1, 1, 1])
    frames = np.arange(positions.shape[0], dtype=np.int64)
    sample_valid = np.ones(frames.shape[0], dtype=bool)
    sample_valid[3] = False

    legacy = compute_track_speed(frames, positions, fps=1.0, smooth_seconds=1.0)
    gated = compute_track_speed(
        frames, positions, fps=1.0, smooth_seconds=1.0, sample_valid=sample_valid
    )

    assert legacy.transition_valid.tolist() == [False] + [True] * 6
    assert gated.transition_valid.tolist() == [
        False, True, True, False, False, True, True,
    ]
    assert gated.transition_reason_code.tolist() == [
        speed_mod.TRANSITION_REASON_FIRST_SAMPLE,
        speed_mod.TRANSITION_REASON_OK,
        speed_mod.TRANSITION_REASON_OK,
        speed_mod.TRANSITION_REASON_SAMPLE_INVALID,
        speed_mod.TRANSITION_REASON_SAMPLE_INVALID,
        speed_mod.TRANSITION_REASON_OK,
        speed_mod.TRANSITION_REASON_OK,
    ]
    assert speed_mod.TRANSITION_REASON_SAMPLE_INVALID == 6
    for name in ("speed_raw", "speed_filtered", "speed_smoothed"):
        np.testing.assert_array_equal(
            getattr(gated, name),
            np.array([np.nan, 1.0, 1.0, np.nan, np.nan, 1.0, 1.0], dtype=np.float32),
        )
    for name in (
        "frame_path_distance_raw",
        "frame_path_distance_filtered",
        "frame_path_distance_smoothed",
    ):
        np.testing.assert_array_equal(
            getattr(gated, name),
            np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        )
    np.testing.assert_array_equal(
        gated.cumulative_path_distance,
        np.array([0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0], dtype=np.float32),
    )
    # Deltas describe the frame clock, not validity; they do not change.
    assert gated.delta_frames.tobytes() == legacy.delta_frames.tobytes()
    assert gated.delta_seconds.tobytes() == legacy.delta_seconds.tobytes()


@pytest.mark.parametrize("gap_policy", ("carry", "reset"))
def test_sample_invalid_finite_position_equals_nonfinite_position_in_every_speed_surface(
    gap_policy: str,
) -> None:
    """A gated sample contributes exactly as much as a missing position: nothing.

    The invalid sample sits 100 px away (below the 500 px teleport bound, so
    the legacy kernel treats the excursion as real, fast movement).  With the
    mask, every float surface -- including the smoothing windows and
    ``speed_averaged`` -- must equal the result for the same track with that
    position replaced by NaN.  Only the reason code differs.
    """

    frames, positions = _scenario_clean()
    invalid_rows = np.array([20, 21, 22, 90, 200])
    outlier = positions.copy()
    outlier[invalid_rows] += np.array([100.0, -60.0])
    sample_valid = np.ones(frames.shape[0], dtype=bool)
    sample_valid[invalid_rows] = False
    missing = positions.copy()
    missing[invalid_rows] = np.nan

    float_fields = (
        "speed_raw",
        "speed_filtered",
        "speed_smoothed",
        "speed_averaged",
        "frame_path_distance_raw",
        "frame_path_distance_filtered",
        "frame_path_distance_smoothed",
        "cumulative_path_distance",
        "speed_per_second",
    )
    # Savitzky-Golay does not take a validity mask (historical behaviour), so
    # the equivalence is stated for the mask-aware moving-average smoother.
    for config in _kernel_configs(include_savgol=False):
        gated = compute_track_speed(
            frames.copy(),
            outlier.copy(),
            **config,
            sample_valid=sample_valid.copy(),
            hysteresis_gap_policy=gap_policy,
        )
        reference = compute_track_speed(
            frames.copy(),
            missing.copy(),
            **config,
            hysteresis_gap_policy=gap_policy,
        )
        ungated = compute_track_speed(
            frames.copy(),
            outlier.copy(),
            **config,
            hysteresis_gap_policy=gap_policy,
        )
        for name in float_fields:
            assert (
                getattr(gated, name).tobytes() == getattr(reference, name).tobytes()
            ), (name, config)
        assert gated.transition_valid.tobytes() == reference.transition_valid.tobytes()
        assert np.array_equal(
            gated.transition_reason_code
            == speed_mod.TRANSITION_REASON_SAMPLE_INVALID,
            reference.transition_reason_code
            == speed_mod.TRANSITION_REASON_POSITION_NAN,
        )
        # The legacy kernel really did let the excursion leak into speed.
        assert np.nanmax(ungated.speed_raw) > np.nanmax(gated.speed_raw)
        assert np.nanmax(ungated.speed_averaged) > np.nanmax(gated.speed_averaged)


def test_sample_invalid_excursion_does_not_leak_into_smoothing_or_averaging() -> None:
    # Unit steps everywhere; sample 4 is invalid and sits 90 px off the path.
    positions = _path_from_steps([1] * 10)
    positions[4, 1] = 90.0
    frames = np.arange(positions.shape[0], dtype=np.int64)
    sample_valid = np.ones(frames.shape[0], dtype=bool)
    sample_valid[4] = False

    for alignment in ("centered", "causal"):
        gated = compute_track_speed(
            frames,
            positions,
            fps=1.0,
            smooth_seconds=3.0,
            distance_smooth_seconds=3.0,
            smoothing_alignment=alignment,
            sample_valid=sample_valid,
        )
        legacy = compute_track_speed(
            frames,
            positions,
            fps=1.0,
            smooth_seconds=3.0,
            distance_smooth_seconds=3.0,
            smoothing_alignment=alignment,
        )
        expected = np.ones(frames.shape[0], dtype=np.float32)
        expected[[0, 4, 5]] = np.nan
        np.testing.assert_array_equal(gated.speed_raw, expected)
        np.testing.assert_array_equal(gated.speed_smoothed, expected)
        finite_averaged = gated.speed_averaged[np.isfinite(gated.speed_averaged)]
        np.testing.assert_array_equal(
            finite_averaged, np.ones(finite_averaged.shape, dtype=np.float32)
        )
        assert float(gated.cumulative_path_distance[-1]) == 8.0
        # Legacy: the two ~90 px transitions contaminate every window they touch.
        assert np.nanmax(legacy.speed_smoothed) > 30.0
        assert np.nanmax(legacy.speed_averaged) > 20.0
        assert float(legacy.cumulative_path_distance[-1]) > 180.0


def test_sample_invalid_reason_has_lowest_precedence() -> None:
    #        idx: 0  1  2  3  4    5  6  7    8  9
    frames = np.array([0, 1, 2, 3, 9, 10, 11, 12, 13, 14], dtype=np.int64)
    positions = _path_from_steps([1] * 9)
    positions[6] = np.nan  # non-finite sample
    positions[8:] += 700.0  # teleport between 7 and 8
    sample_valid = np.ones(frames.shape[0], dtype=bool)
    sample_valid[[2, 4, 6, 8]] = False

    legacy = compute_track_speed(frames, positions, fps=1.0, smooth_seconds=1.0)
    gated = compute_track_speed(
        frames, positions, fps=1.0, smooth_seconds=1.0, sample_valid=sample_valid
    )

    ok = speed_mod.TRANSITION_REASON_OK
    gap = speed_mod.TRANSITION_REASON_FRAME_GAP
    nan = speed_mod.TRANSITION_REASON_POSITION_NAN
    teleport = speed_mod.TRANSITION_REASON_TELEPORT
    invalid = speed_mod.TRANSITION_REASON_SAMPLE_INVALID
    first = speed_mod.TRANSITION_REASON_FIRST_SAMPLE
    assert legacy.transition_reason_code.tolist() == [
        first, ok, ok, ok, gap, ok, nan, nan, teleport, ok,
    ]
    assert gated.transition_reason_code.tolist() == [
        first,
        ok,
        invalid,  # destination sample 2 invalid
        invalid,  # source sample 2 invalid
        gap,  # frame gap outranks the invalid destination sample 4
        invalid,  # source sample 4 invalid
        nan,  # non-finite position outranks the invalid sample 6
        nan,
        teleport,  # teleport outranks the invalid destination sample 8
        invalid,  # source sample 8 invalid
    ]
    # Code 6 marks exactly the transitions whose validity the mask changed,
    # and every legacy invalid reason is preserved verbatim.
    changed = legacy.transition_valid & ~gated.transition_valid
    assert np.array_equal(gated.transition_reason_code == invalid, changed)
    assert not np.any(gated.transition_valid & ~legacy.transition_valid)
    unchanged = ~changed
    assert np.array_equal(
        gated.transition_reason_code[unchanged],
        legacy.transition_reason_code[unchanged],
    )


def test_sample_invalid_transition_resets_hysteresis_under_reset_policy() -> None:
    positions = _path_from_steps([5, 5, 3, 3, 3, 3])
    frames = np.arange(positions.shape[0], dtype=np.int64)
    sample_valid = np.ones(frames.shape[0], dtype=bool)
    sample_valid[3] = False

    assert _filtered(
        frames, positions, gap_policy="carry", sample_valid=sample_valid
    ) == [0.0, 5.0, 5.0, 0.0, 0.0, 3.0, 3.0]
    assert _filtered(
        frames, positions, gap_policy="reset", sample_valid=sample_valid
    ) == [0.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0]


def test_sample_valid_mask_follows_the_frame_sort() -> None:
    frames, positions = _scenario_mixed_long()
    sample_valid = (_lcg(frames.shape[0], seed=909) % 6) != 0
    kwargs = dict(
        fps=60.0,
        smooth_seconds=0.05,
        hysteresis_high_px=4.0,
        hysteresis_low_px=2.0,
        hysteresis_min_frames=3,
        hysteresis_gap_policy="reset",
    )
    ordered = compute_track_speed(
        frames.copy(), positions.copy(), sample_valid=sample_valid.copy(), **kwargs
    )
    order = np.argsort(_lcg(frames.shape[0], seed=4242), kind="stable")
    shuffled = compute_track_speed(
        frames[order], positions[order], sample_valid=sample_valid[order], **kwargs
    )
    _assert_bit_identical(shuffled, ordered, label="shuffled rows")
    assert np.any(
        ordered.transition_reason_code == speed_mod.TRANSITION_REASON_SAMPLE_INVALID
    )


def test_all_true_sample_mask_equals_no_mask() -> None:
    for scenario in sorted(SCENARIOS):
        frames, positions = SCENARIOS[scenario]()
        for config in _kernel_configs():
            for gap_policy in speed_mod.HYSTERESIS_GAP_POLICIES:
                unmasked = compute_track_speed(
                    frames.copy(),
                    positions.copy(),
                    **config,
                    hysteresis_gap_policy=gap_policy,
                )
                masked = compute_track_speed(
                    frames.copy(),
                    positions.copy(),
                    **config,
                    hysteresis_gap_policy=gap_policy,
                    sample_valid=np.ones(frames.shape[0], dtype=bool),
                )
                _assert_bit_identical(
                    masked, unmasked, label=f"{scenario} {gap_policy} {config}"
                )


@pytest.mark.parametrize(
    "bad_mask",
    (
        np.ones(3, dtype=bool),
        np.ones((4, 1), dtype=bool),
        np.ones(4, dtype=np.int8),
        np.ones(4, dtype=np.float64),
    ),
)
def test_sample_valid_must_be_exact_row_aligned_bool(bad_mask: np.ndarray) -> None:
    positions = _path_from_steps([1, 1, 1])
    with pytest.raises(ValueError, match="sample_valid"):
        compute_track_speed(
            np.arange(4, dtype=np.int64),
            positions,
            fps=1.0,
            smooth_seconds=1.0,
            sample_valid=bad_mask,
        )


def test_hysteresis_gap_policy_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="hysteresis gap policy"):
        compute_track_speed(
            np.arange(3, dtype=np.int64),
            _path_from_steps([1, 1]),
            fps=1.0,
            smooth_seconds=1.0,
            hysteresis_gap_policy="latch",
        )


def test_transition_reason_catalogs_are_versioned_without_renumbering() -> None:
    assert speed_mod.TRANSITION_REASON_CODES_V1 == {
        "0": "ok",
        "1": "first_sample",
        "2": "frame_gap",
        "3": "nonpositive_dt",
        "4": "position_nan",
        "5": "teleport",
    }
    assert speed_mod.TRANSITION_REASON_CODES == {
        **speed_mod.TRANSITION_REASON_CODES_V1,
        "6": "sample_invalid",
    }
    assert mod.TRANSITION_REASON_CODES is speed_mod.TRANSITION_REASON_CODES
    assert speed_mod.TRANSITION_VALIDITY_SCHEMA_ID_V1 == (
        "palette.track_transition_validity.v1"
    )
    assert speed_mod.TRANSITION_VALIDITY_SCHEMA_ID_V2 == (
        "palette.track_transition_validity.v2"
    )


def test_legacy_compute_speed_writer_keeps_v1_transition_grammar() -> None:
    import zarr

    frames, positions = _scenario_gap_while_moving()
    speeds = compute_track_speed(frames, positions, fps=60.0, smooth_seconds=0.05)
    run = zarr.open_group("memory://speed-kernel-legacy-writer", mode="w")
    speed_mod.save_tracks(run, {4: speeds}, speed_mod.summarize_tracks({4: speeds}))

    attrs = dict(run["tracks/id_4"].attrs)
    assert attrs["transition_validity_schema_id"] == (
        "palette.track_transition_validity.v1"
    )
    assert attrs["transition_reason_codes"] == speed_mod.TRANSITION_REASON_CODES_V1
    assert run["tracks/id_4/transition_reason_code"][:].max() <= 5


# ---------------------------------------------------------------------------
# Correction at the maintained builder.
# ---------------------------------------------------------------------------


def test_builder_defaults_are_the_corrected_policies() -> None:
    default_tracks, default_summaries = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS["maintained_defaults"],
    )
    corrected_tracks, corrected_summaries = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS["maintained_defaults"],
        **CORRECTED_BUILDER_KWARGS,
    )
    legacy_tracks, _legacy_summaries = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS["maintained_defaults"],
        **LEGACY_BUILDER_KWARGS,
    )

    assert _builder_array_digest(default_tracks) == _builder_array_digest(
        corrected_tracks
    )
    assert repr(default_summaries) == repr(corrected_summaries)
    assert _builder_array_digest(default_tracks) != _builder_array_digest(
        legacy_tracks
    )


@pytest.mark.parametrize("config_name", sorted(_BUILDER_CONFIGS))
def test_builder_gates_transitions_on_linear_sample_validity(config_name: str) -> None:
    corrected, _ = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
        **CORRECTED_BUILDER_KWARGS,
    )
    legacy, _ = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS[config_name],
        **LEGACY_BUILDER_KWARGS,
    )
    invalid_code = speed_mod.TRANSITION_REASON_SAMPLE_INVALID
    for track_id in sorted(corrected):
        new = corrected[track_id]
        old = legacy[track_id]
        linear = new["linear_sample_valid"]
        endpoint_valid = np.zeros(linear.shape, dtype=bool)
        endpoint_valid[1:] = linear[1:] & linear[:-1]

        # The fixture must exercise the defect: finite positions on samples
        # that are not linearly valid, which the legacy kernel accepted.
        leaked = old["transition_valid"] & ~endpoint_valid
        assert int(leaked.sum()) >= 10
        assert np.isfinite(old["speed_raw_px"][leaked]).all()

        # No valid transition touches a linearly invalid sample.
        assert not np.any(new["transition_valid"] & ~endpoint_valid)
        assert np.array_equal(new["transition_valid"], old["transition_valid"] & endpoint_valid)
        assert np.array_equal(new["transition_reason_code"] == invalid_code, leaked)
        assert np.array_equal(
            new["transition_reason_code"][~leaked],
            old["transition_reason_code"][~leaked],
        )
        for name in (
            "speed_raw_px",
            "speed_filtered_px",
            "speed_smoothed_px",
            "speed_raw_mm",
            "speed_filtered_mm",
            "speed_smoothed_mm",
        ):
            assert np.isnan(new[name][leaked]).all(), name
        for name in (
            "frame_path_distance_raw_px",
            "frame_path_distance_filtered_px",
            "frame_path_distance_smoothed_px",
        ):
            assert not new[name][leaked].any(), name

        # Inputs, identity, sample validity and the frame clock are untouched.
        for name in (
            "frame_indices",
            "track_sample_key",
            "source_acquisition_frame_index",
            "time_seconds",
            "positions_px",
            "positions_mm",
            "heading_degrees",
            "heading_radians",
            "smoothed_heading_degrees",
            "smoothed_heading_radians",
            "keypoint_success",
            "detection_source",
            "sample_observed",
            "sample_valid",
            "linear_sample_valid",
            "angular_sample_valid",
            "source_observed",
            "keypoint_usable",
            "position_finite",
            "heading_usable",
            "sample_reason_code",
            "linear_sample_reason_code",
            "angular_sample_reason_code",
            "delta_frames",
            "delta_seconds",
            "second_indices",
            "heading_per_second_degrees",
            "heading_per_second_resultant",
        ):
            assert new[name].tobytes() == old[name].tobytes(), name
        assert new["motion_smoothing_windows"] == old["motion_smoothing_windows"]


def test_builder_gates_position_invalid_samples_in_independent_profile() -> None:
    inputs = _builder_inputs()
    inputs["detection_source"] = None
    validity = _independent_validity(inputs)
    common = dict(
        **inputs,
        **_BUILDER_CONFIGS["maintained_defaults"],
        **validity,
        validity_profile=mod.TRACK_SAMPLE_VALIDITY_INDEPENDENT_PROFILE,
    )
    corrected, _ = mod.build_track_datasets(**common)
    legacy, _ = mod.build_track_datasets(**common, **LEGACY_BUILDER_KWARGS)

    gated_total = 0
    for track_id in sorted(corrected):
        new = corrected[track_id]
        old = legacy[track_id]
        # position_valid=False with a finite position: linearly invalid.
        rejected = new["position_finite"] & ~new["linear_sample_valid"]
        assert rejected.any()
        endpoint_valid = np.zeros(rejected.shape, dtype=bool)
        endpoint_valid[1:] = (
            new["linear_sample_valid"][1:] & new["linear_sample_valid"][:-1]
        )
        leaked = old["transition_valid"] & ~endpoint_valid
        gated_total += int(leaked.sum())
        assert np.array_equal(
            new["transition_reason_code"]
            == speed_mod.TRANSITION_REASON_SAMPLE_INVALID,
            leaked,
        )
        assert np.isnan(new["speed_smoothed_px"][leaked]).all()
        # Turning is defined on valid transitions, so it is gated as well.
        assert np.isnan(new["angular_velocity_raw_deg_s"][leaked]).all()
    assert gated_total >= 10


def test_online_shaped_input_is_invariant_to_both_policies() -> None:
    """The online writer path: no hysteresis and no unobserved source rows.

    With hysteresis disabled there is no state to reset, and with every row
    observed the linear mask is just position finiteness, which the historical
    rules already require.  So the corrected defaults change no array there,
    even on a track with gaps, non-finite positions and teleports.
    """

    inputs = _builder_inputs()
    inputs["detection_source"] = None
    inputs["keypoint_success"] = np.ones(inputs["frames"].shape[0], dtype=bool)
    config = dict(fps=120.0, smooth_seconds=0.05, pixel_to_mm=0.03125)

    legacy, legacy_summaries = mod.build_track_datasets(
        **inputs, **config, **LEGACY_BUILDER_KWARGS
    )
    corrected, corrected_summaries = mod.build_track_datasets(**inputs, **config)

    for track in legacy.values():
        assert not track["transition_valid"][1:].all()  # the track is not clean
        assert np.array_equal(track["linear_sample_valid"], track["position_finite"])
    assert _builder_array_digest(corrected) == _builder_array_digest(legacy)
    assert repr(corrected_summaries) == repr(legacy_summaries)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        ({"hysteresis_gap_policy": "latch"}, "hysteresis gap policy"),
        (
            {"transition_sample_validity_policy": "sample_valid"},
            "transition sample validity policy",
        ),
    ),
)
def test_builder_rejects_unknown_policies(kwargs: dict[str, str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        mod.build_track_datasets(
            **_builder_inputs(),
            **_BUILDER_CONFIGS["maintained_defaults"],
            **kwargs,
        )


def test_corrected_builder_hands_the_sorted_linear_mask_to_the_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    real_kernel = mod.compute_track_speed

    def spy(frames: np.ndarray, positions: np.ndarray, **kwargs: Any) -> Any:
        calls.append((frames.copy(), positions.copy(), dict(kwargs)))
        return real_kernel(frames, positions, **kwargs)

    monkeypatch.setattr(mod, "compute_track_speed", spy)
    tracks, _ = mod.build_track_datasets(
        **_builder_inputs(),
        **_BUILDER_CONFIGS["maintained_defaults"],
    )

    assert len(calls) == len(tracks) == 2
    for (frames, positions, kwargs), track_id in zip(calls, sorted(tracks)):
        track = tracks[track_id]
        assert kwargs["hysteresis_gap_policy"] == "reset"
        # Row-for-row the persisted, frame-sorted linear validity of the rows
        # the kernel was given.
        assert np.array_equal(frames, track["source_acquisition_frame_index"])
        assert np.all(np.diff(frames) > 0)
        assert kwargs["sample_valid"].dtype == np.dtype(bool)
        assert np.array_equal(kwargs["sample_valid"], track["linear_sample_valid"])
        expected = (
            track["sample_observed"]
            & track["source_observed"]
            & np.all(np.isfinite(positions), axis=1)
        )
        assert np.array_equal(kwargs["sample_valid"], expected)


# ---------------------------------------------------------------------------
# Schema / lifecycle: versioned parameters, historical runs keep validating.
# ---------------------------------------------------------------------------

_V1_PARAMETERS: dict[str, Any] = {
    "fps": 60.0,
    "smoothing_seconds": 0.05,
    "smoothing_method": "moving_average",
    "smoothing_alignment": "causal",
    "savgol_polyorder": None,
    "distance_interpolation_seconds": 0.0,
    "coordinate_space": "source_camera_image_px",
    "hysteresis_enabled": True,
    "hysteresis_high_px": 4.0,
    "hysteresis_low_px": 2.0,
    "hysteresis_min_frames": 3,
    "hysteresis_band_policy": "latch",
}
_V2_POLICY_PARAMETERS: dict[str, Any] = {
    "hysteresis_gap_policy": "reset",
    "transition_sample_validity_policy": "require_linear_sample_valid",
}


def test_reviewed_speed_kernel_defaults_and_versions() -> None:
    import inspect

    builder = inspect.signature(mod.build_track_datasets).parameters
    kernel = inspect.signature(compute_track_speed).parameters

    assert mod.DEFAULT_HYSTERESIS_GAP_POLICY == "reset"
    assert mod.DEFAULT_TRANSITION_SAMPLE_VALIDITY_POLICY == (
        "require_linear_sample_valid"
    )
    assert builder["hysteresis_gap_policy"].default == "reset"
    assert builder["transition_sample_validity_policy"].default == (
        "require_linear_sample_valid"
    )
    # The raw kernel (and therefore the legacy compute_speed CLI) stays v1.
    assert kernel["hysteresis_gap_policy"].default == "carry"
    assert kernel["sample_valid"].default is None
    assert kernel["sample_valid"].kind is inspect.Parameter.KEYWORD_ONLY
    assert kernel["hysteresis_gap_policy"].kind is inspect.Parameter.KEYWORD_ONLY

    assert mod.TRACK_KINEMATICS_LEGACY_METHOD_VERSION == "track_kinematics.v1"
    assert mod.TRACK_KINEMATICS_METHOD_VERSION == "track_kinematics.v2"
    assert mod.SUPPORTED_TRACK_KINEMATICS_METHOD_VERSIONS == (
        "track_kinematics.v1",
        "track_kinematics.v2",
    )
    assert mod.HYSTERESIS_GAP_POLICIES == ("carry", "reset")
    assert mod.TRANSITION_SAMPLE_VALIDITY_POLICIES == (
        "ignore",
        "require_linear_sample_valid",
    )


def test_v1_parameter_inventory_is_frozen() -> None:
    assert mod._CANONICAL_ONLINE_PARAMETER_KEYS == frozenset(
        {
            "fps",
            "smoothing_seconds",
            "smoothing_method",
            "smoothing_alignment",
            "savgol_polyorder",
            "coordinate_space",
            "hysteresis_enabled",
            "hysteresis_high_px",
            "hysteresis_low_px",
            "hysteresis_min_frames",
            "hysteresis_band_policy",
        }
    )
    assert mod._CANONICAL_OFFLINE_PARAMETER_KEYS == (
        mod._CANONICAL_ONLINE_PARAMETER_KEYS | {"distance_interpolation_seconds"}
    )
    by_version = mod._CANONICAL_TRACK_PARAMETER_KEYS_BY_METHOD_VERSION
    assert set(by_version) == {"track_kinematics.v1", "track_kinematics.v2"}
    assert by_version["track_kinematics.v1"] == {
        "offline": mod._CANONICAL_OFFLINE_PARAMETER_KEYS,
        "online": mod._CANONICAL_ONLINE_PARAMETER_KEYS,
    }
    for run_type in ("offline", "online"):
        assert (
            by_version["track_kinematics.v2"][run_type]
            - by_version["track_kinematics.v1"][run_type]
        ) == {"hysteresis_gap_policy", "transition_sample_validity_policy"}


def test_policy_resolution_treats_absent_v1_keys_as_legacy() -> None:
    for method_version in ("track_kinematics.v1", None):
        policy = mod.resolve_track_speed_kernel_policy(
            method_version=method_version,
            parameters=_V1_PARAMETERS,
        )
        assert policy.method_version == "track_kinematics.v1"
        assert policy.hysteresis_gap_policy == "carry"
        assert policy.transition_sample_validity_policy == "ignore"
        assert policy.requires_linear_sample_validity is False
        assert policy.transition_validity_schema_id == (
            "palette.track_transition_validity.v1"
        )
        assert policy.transition_reason_codes == speed_mod.TRANSITION_REASON_CODES_V1


@pytest.mark.parametrize(
    ("gap_policy", "validity_policy"),
    tuple(
        itertools.product(
            ("carry", "reset"), ("ignore", "require_linear_sample_valid")
        )
    ),
)
def test_policy_resolution_reads_declared_v2_policies(
    gap_policy: str,
    validity_policy: str,
) -> None:
    policy = mod.resolve_track_speed_kernel_policy(
        method_version="track_kinematics.v2",
        parameters={
            **_V1_PARAMETERS,
            "hysteresis_gap_policy": gap_policy,
            "transition_sample_validity_policy": validity_policy,
        },
    )
    assert policy.method_version == "track_kinematics.v2"
    assert policy.hysteresis_gap_policy == gap_policy
    assert policy.transition_sample_validity_policy == validity_policy
    assert policy.requires_linear_sample_validity is (
        validity_policy == "require_linear_sample_valid"
    )
    assert policy.transition_validity_schema_id == (
        "palette.track_transition_validity.v2"
    )
    assert policy.transition_reason_codes == speed_mod.TRANSITION_REASON_CODES


@pytest.mark.parametrize(
    ("method_version", "extra", "match"),
    (
        # A v1 run cannot carry v2 policy keys, whatever their value.
        ("track_kinematics.v1", {"hysteresis_gap_policy": "carry"}, "v1 run cannot"),
        (
            "track_kinematics.v1",
            {"transition_sample_validity_policy": "ignore"},
            "v1 run cannot",
        ),
        (None, dict(_V2_POLICY_PARAMETERS), "v1 run cannot"),
        # A v2 run must declare both; nothing is defaulted.
        ("track_kinematics.v2", {}, "must declare"),
        ("track_kinematics.v2", {"hysteresis_gap_policy": "reset"}, "must declare"),
        (
            "track_kinematics.v2",
            {"transition_sample_validity_policy": "ignore"},
            "must declare",
        ),
        (
            "track_kinematics.v2",
            {**_V2_POLICY_PARAMETERS, "hysteresis_gap_policy": "latch"},
            "hysteresis_gap_policy",
        ),
        (
            "track_kinematics.v2",
            {**_V2_POLICY_PARAMETERS, "hysteresis_gap_policy": None},
            "hysteresis_gap_policy",
        ),
        (
            "track_kinematics.v2",
            {**_V2_POLICY_PARAMETERS, "transition_sample_validity_policy": True},
            "transition_sample_validity_policy",
        ),
        ("track_kinematics.v3", dict(_V2_POLICY_PARAMETERS), "Unsupported"),
        ("track_kinematics.v3", {}, "Unsupported"),
        (2, dict(_V2_POLICY_PARAMETERS), "Unsupported"),
    ),
)
def test_policy_resolution_fails_closed(
    method_version: Any,
    extra: dict[str, Any],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        mod.resolve_track_speed_kernel_policy(
            method_version=method_version,
            parameters={**_V1_PARAMETERS, **extra},
        )


@pytest.mark.parametrize("run_type", ("offline", "online"))
def test_parameter_inventory_is_closed_per_method_version(run_type: str) -> None:
    v1 = dict(_V1_PARAMETERS)
    if run_type == "online":
        del v1["distance_interpolation_seconds"]
    v2 = {**v1, **_V2_POLICY_PARAMETERS}

    mod._validate_track_parameter_inventory(
        run_type=run_type, parameters=v1, method_version="track_kinematics.v1"
    )
    mod._validate_track_parameter_inventory(
        run_type=run_type, parameters=v2, method_version="track_kinematics.v2"
    )
    with pytest.raises(ValueError, match="unsupported=.*hysteresis_gap_policy"):
        mod._validate_track_parameter_inventory(
            run_type=run_type, parameters=v2, method_version="track_kinematics.v1"
        )
    with pytest.raises(ValueError, match="missing=.*hysteresis_gap_policy"):
        mod._validate_track_parameter_inventory(
            run_type=run_type, parameters=v1, method_version="track_kinematics.v2"
        )
    for bad_version in ("track_kinematics.v3", None, 1):
        with pytest.raises(ValueError, match="Unsupported track-kinematics"):
            mod._validate_track_parameter_inventory(
                run_type=run_type, parameters=v2, method_version=bad_version
            )


def test_contract_attrs_stamp_v2_and_require_declared_policies() -> None:
    inputs = {
        "refined_online_run": "refined_a",
        "stimulus_run": "stim_a",
        "chaser_index": 1,
    }
    attrs = mod._track_kinematics_contract_attrs(
        run_type="online",
        method="track_kinematics_online_refined",
        parameters={"fps": 30.0, **_V2_POLICY_PARAMETERS},
        inputs=inputs,
    )
    assert attrs["method_version"] == "track_kinematics.v2"
    assert attrs["schema_version"] == 1
    assert attrs["parameters"]["hysteresis_gap_policy"] == "reset"
    assert attrs["parameters"]["transition_sample_validity_policy"] == (
        "require_linear_sample_valid"
    )
    with pytest.raises(ValueError, match="must declare speed-kernel policy"):
        mod._track_kinematics_contract_attrs(
            run_type="online",
            method="track_kinematics_online_refined",
            parameters={"fps": 30.0},
            inputs=inputs,
        )


# -- numeric revalidation on a track where the policies matter ---------------


class _MemoryNode:
    """Minimal read-only group stand-in for the numeric validator."""

    def __init__(self, path: str, attrs: Mapping[str, Any] | None = None) -> None:
        self.path = path
        self.attrs = dict(attrs or {})
        self._children: dict[str, Any] = {}

    def __getitem__(self, name: str) -> Any:
        return self._children[name]

    def __setitem__(self, name: str, value: Any) -> None:
        self._children[name] = value


_NUMERIC_BUILDER_CONFIG: dict[str, Any] = {
    "fps": 60.0,
    "smooth_seconds": 0.05,
    "pixel_to_mm": None,
    "hysteresis_high_px": 4.0,
    "hysteresis_low_px": 2.0,
    "hysteresis_min_frames": 3,
    "hysteresis_band_policy": "latch",
    "smoothing_alignment": "causal",
}


def _memory_run(
    *,
    computed_with: Mapping[str, Any],
    method_version: Any,
    parameters: Mapping[str, Any],
) -> tuple[_MemoryNode, list[tuple[int, _MemoryNode]]]:
    """Lay out builder output the way the track writer persists it."""

    tracks, summaries = mod.build_track_datasets(
        **_builder_inputs(),
        **_NUMERIC_BUILDER_CONFIG,
        **computed_with,
    )
    run_attrs: dict[str, Any] = {"parameters": dict(parameters)}
    if method_version is not None:
        run_attrs["method_version"] = method_version
    run = _MemoryNode("analysis/track_kinematics_runs/offline/unit", run_attrs)
    summary_by_id = {int(item["track_id"]): item for item in summaries}
    groups = []
    for track_id in sorted(tracks):
        data = tracks[track_id]
        group = _MemoryNode(f"{run.path}/tracks/id_{track_id}")
        for name, value in data.items():
            if isinstance(value, np.ndarray):
                group[name] = value
        derivatives = _MemoryNode(f"{group.path}/speed_derivatives")
        for level, record in data["speed_derivatives"].items():
            child = _MemoryNode(f"{derivatives.path}/{level}")
            for leaf in ("acceleration_px", "smoothed_acceleration_px"):
                child[leaf] = np.asarray(record[leaf], dtype=np.float32)
            derivatives[level] = child
        group["speed_derivatives"] = derivatives
        group.attrs["summary"] = mod._persisted_track_summary(
            summary_by_id[track_id],
            include_physical=False,
        )
        groups.append((track_id, group))
    return run, groups


def _validate_memory_run(run: _MemoryNode, groups: list[tuple[int, _MemoryNode]]) -> None:
    for track_id, group in groups:
        mod._validate_motion_core_numeric_invariants(run, group, track_id=track_id)


@pytest.mark.parametrize("method_version", ("track_kinematics.v1", None))
def test_historical_v1_run_revalidates_with_the_legacy_kernel(
    method_version: Any,
) -> None:
    run, groups = _memory_run(
        computed_with=LEGACY_BUILDER_KWARGS,
        method_version=method_version,
        parameters=_V1_PARAMETERS,
    )
    _validate_memory_run(run, groups)


def test_historical_v1_run_is_not_reinterpreted_with_current_defaults() -> None:
    # Arrays computed with the corrected kernel but declared as v1 are exactly
    # what a silent default change would have produced; the validator must
    # reject them rather than accept current-code output under an old label.
    run, groups = _memory_run(
        computed_with=CORRECTED_BUILDER_KWARGS,
        method_version="track_kinematics.v1",
        parameters=_V1_PARAMETERS,
    )
    with pytest.raises(ValueError, match="exact controlled numeric derivation"):
        _validate_memory_run(run, groups)


@pytest.mark.parametrize(
    ("gap_policy", "validity_policy"),
    tuple(
        itertools.product(
            ("carry", "reset"), ("ignore", "require_linear_sample_valid")
        )
    ),
)
def test_v2_run_revalidates_with_exactly_its_declared_policies(
    gap_policy: str,
    validity_policy: str,
) -> None:
    declared = {
        "hysteresis_gap_policy": gap_policy,
        "transition_sample_validity_policy": validity_policy,
    }
    run, groups = _memory_run(
        computed_with=declared,
        method_version="track_kinematics.v2",
        parameters={**_V1_PARAMETERS, **declared},
    )
    _validate_memory_run(run, groups)

    # Each other policy combination describes different arrays on this track.
    for other_gap, other_validity in itertools.product(
        ("carry", "reset"), ("ignore", "require_linear_sample_valid")
    ):
        if (other_gap, other_validity) == (gap_policy, validity_policy):
            continue
        run.attrs["parameters"] = {
            **_V1_PARAMETERS,
            "hysteresis_gap_policy": other_gap,
            "transition_sample_validity_policy": other_validity,
        }
        with pytest.raises(ValueError, match="exact controlled numeric derivation"):
            _validate_memory_run(run, groups)


def test_numeric_revalidation_never_defaults_missing_or_contradictory_policies() -> None:
    run, groups = _memory_run(
        computed_with=CORRECTED_BUILDER_KWARGS,
        method_version="track_kinematics.v2",
        parameters={**_V1_PARAMETERS, **_V2_POLICY_PARAMETERS},
    )
    _validate_memory_run(run, groups)

    run.attrs["parameters"] = dict(_V1_PARAMETERS)
    with pytest.raises(ValueError, match="must declare speed-kernel policy"):
        _validate_memory_run(run, groups)

    run.attrs["parameters"] = {**_V1_PARAMETERS, **_V2_POLICY_PARAMETERS}
    run.attrs["method_version"] = "track_kinematics.v1"
    with pytest.raises(ValueError, match="v1 run cannot declare"):
        _validate_memory_run(run, groups)

    run.attrs["method_version"] = "track_kinematics.v3"
    with pytest.raises(ValueError, match="Unsupported track-kinematics"):
        _validate_memory_run(run, groups)


# -- full publication lifecycle on the real writer / sealer / reader --------


def _reparameterize_run(run: Any, parameters: Mapping[str, Any]) -> None:
    """Coherently replace run parameters in every bound provenance copy."""

    parameters = dict(parameters)
    run.attrs["parameters"] = dict(parameters)
    stage_provenance = dict(run.attrs["provenance"])
    stage_provenance["parameters"] = dict(parameters)
    run.attrs["provenance"] = stage_provenance
    run_provenance = dict(run.attrs["run_provenance"])
    run_provenance["params"] = dict(parameters)
    run_provenance["config_hash"] = mod.sha256_payload(parameters)
    run.attrs["run_provenance"] = run_provenance


_TRANSITION_V1_INPUT_LEAVES = ["delta_frames", "delta_seconds", "positions_px"]
_TRANSITION_V2_INPUT_LEAVES = _TRANSITION_V1_INPUT_LEAVES + [
    "sample_observed",
    "source_observed",
    "position_finite",
]


def _input_leaves(record: Mapping[str, Any]) -> list[str]:
    return [str(item["ref"]).rsplit("/", 1)[-1] for item in record["input_refs"]]


def test_new_run_publishes_v2_method_policies_and_transition_grammar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.fisheye.test_track_motion_publication import (
        _fresh_full_motion_run,
    )

    root, run, track, sealed, _physical = _fresh_full_motion_run(
        monkeypatch,
        hysteresis_enabled=True,
    )

    assert run.attrs["method_version"] == "track_kinematics.v2"
    assert run.attrs["schema_version"] == 1
    for owner in (
        run.attrs["parameters"],
        run.attrs["provenance"]["parameters"],
        run.attrs["run_provenance"]["params"],
        sealed.manifest["run_derivation"]["record"]["parameters"],
    ):
        assert owner["hysteresis_gap_policy"] == "reset"
        assert owner["transition_sample_validity_policy"] == (
            "require_linear_sample_valid"
        )
    assert sealed.manifest["run_derivation"]["record"]["method_version"] == (
        "track_kinematics.v2"
    )
    assert track.attrs["transition_validity_schema_id"] == (
        "palette.track_transition_validity.v2"
    )
    assert track.attrs["transition_reason_codes"] == speed_mod.TRANSITION_REASON_CODES
    surfaces = sealed.manifest["tracks"]["id_7"]["surfaces"]
    assert surfaces["transition_valid"]["operation_id"] == (
        "track_transition_validity_v2"
    )
    assert surfaces["transition_valid"]["semantic_profile"] == (
        "palette.track_motion.transition_valid.v2"
    )
    assert _input_leaves(surfaces["transition_valid"]) == _TRANSITION_V2_INPUT_LEAVES
    assert surfaces["transition_reason_code"]["operation_id"] == (
        "track_transition_validity_reason_v2"
    )
    assert _input_leaves(surfaces["transition_reason_code"]) == [
        "transition_valid",
        *_TRANSITION_V2_INPUT_LEAVES,
    ]

    run.attrs["stage_selector_eligible"] = True
    mod.load_bound_track_motion_run(root, run)


@pytest.mark.parametrize("hysteresis_enabled", (False, True))
def test_historical_v1_run_still_seals_validates_and_reads(
    monkeypatch: pytest.MonkeyPatch,
    hysteresis_enabled: bool,
) -> None:
    from fisheye.analysis.track_kinematics_io import load_track_kinematics_track
    from tests.unit.fisheye.test_track_motion_publication import (
        _fresh_full_motion_run,
    )

    root, run, track, sealed, _physical = _fresh_full_motion_run(
        monkeypatch,
        hysteresis_enabled=hysteresis_enabled,
        historical_v1_speed_kernel=True,
    )

    # Exactly the persisted v1 evidence: no policy keys anywhere, v1 grammar.
    assert run.attrs["method_version"] == "track_kinematics.v1"
    for owner in (
        run.attrs["parameters"],
        run.attrs["provenance"]["parameters"],
        run.attrs["run_provenance"]["params"],
        sealed.manifest["run_derivation"]["record"]["parameters"],
    ):
        assert set(owner) == set(mod._CANONICAL_OFFLINE_PARAMETER_KEYS)
        assert "hysteresis_gap_policy" not in owner
        assert "transition_sample_validity_policy" not in owner
    assert track.attrs["transition_validity_schema_id"] == (
        "palette.track_transition_validity.v1"
    )
    assert track.attrs["transition_reason_codes"] == (
        speed_mod.TRANSITION_REASON_CODES_V1
    )
    # The sealed surface contract is the frozen v1 one.
    surfaces = sealed.manifest["tracks"]["id_7"]["surfaces"]
    assert surfaces["transition_valid"]["operation_id"] == (
        "track_transition_validity_v1"
    )
    assert surfaces["transition_valid"]["semantic_profile"] == (
        "palette.track_motion.transition_valid.v1"
    )
    assert _input_leaves(surfaces["transition_valid"]) == _TRANSITION_V1_INPUT_LEAVES
    assert surfaces["transition_reason_code"]["operation_id"] == (
        "track_transition_validity_reason_v1"
    )
    assert _input_leaves(surfaces["transition_reason_code"]) == [
        "transition_valid",
        *_TRANSITION_V1_INPUT_LEAVES,
    ]

    run.attrs["stage_selector_eligible"] = True
    reloaded = mod.load_bound_track_motion_run(root, run)
    assert reloaded.manifest_sha256 == sealed.manifest_sha256
    tables = load_track_kinematics_track(
        root,
        run_name="motion_pixel",
        scope="offline",
        track_id=7,
    )
    assert tables.transition_valid.tolist() == [False, True]
    assert tables.transition_reason_code.tolist() == [1, 0]


def test_v1_and_v2_runs_cannot_borrow_each_others_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.fisheye.test_track_motion_publication import (
        _fresh_full_motion_run,
    )

    # --- a v1 run that grows policy keys, or a newer grammar ---------------
    root, run, track, sealed, _physical = _fresh_full_motion_run(
        monkeypatch,
        historical_v1_speed_kernel=True,
    )
    positions = sealed.position_bindings
    v1_parameters = dict(run.attrs["parameters"])
    mod._motion_run_derivation_record(run, positions)

    _reparameterize_run(run, {**v1_parameters, **_V2_POLICY_PARAMETERS})
    with pytest.raises(ValueError, match="unsupported=.*hysteresis_gap_policy"):
        mod._motion_run_derivation_record(run, positions)
    run.attrs["stage_selector_eligible"] = True
    with pytest.raises(ValueError):
        mod.load_bound_track_motion_run(root, run)
    run.attrs["stage_selector_eligible"] = False
    _reparameterize_run(run, v1_parameters)
    mod._motion_run_derivation_record(run, positions)

    v1_track_attrs = dict(track.attrs)
    track.attrs["transition_reason_codes"] = dict(speed_mod.TRANSITION_REASON_CODES)
    with pytest.raises(ValueError, match="transition_reason_codes"):
        mod._validate_motion_group_semantic_attrs(
            run, track, "", track, track_id=7, include_physical=False
        )
    track.attrs["transition_reason_codes"] = v1_track_attrs["transition_reason_codes"]
    track.attrs["transition_validity_schema_id"] = (
        "palette.track_transition_validity.v2"
    )
    with pytest.raises(ValueError, match="transition_validity_schema_id"):
        mod._validate_motion_group_semantic_attrs(
            run, track, "", track, track_id=7, include_physical=False
        )
    track.attrs["transition_validity_schema_id"] = v1_track_attrs[
        "transition_validity_schema_id"
    ]
    mod._validate_motion_group_semantic_attrs(
        run, track, "", track, track_id=7, include_physical=False
    )

    run.attrs["method_version"] = "track_kinematics.v3"
    with pytest.raises(ValueError, match="Unsupported track-kinematics"):
        mod._motion_run_derivation_record(run, positions)

    # --- a v2 run that drops its policy keys, or keeps the old grammar -----
    root, run, track, sealed, _physical = _fresh_full_motion_run(monkeypatch)
    positions = sealed.position_bindings
    v2_parameters = dict(run.attrs["parameters"])
    mod._motion_run_derivation_record(run, positions)

    for dropped in sorted(_V2_POLICY_PARAMETERS):
        _reparameterize_run(
            run,
            {key: value for key, value in v2_parameters.items() if key != dropped},
        )
        with pytest.raises(ValueError, match=f"missing=.*{dropped}"):
            mod._motion_run_derivation_record(run, positions)
    _reparameterize_run(run, {**v2_parameters, "hysteresis_gap_policy": "latch"})
    with pytest.raises(ValueError, match="hysteresis_gap_policy"):
        mod._motion_run_derivation_record(run, positions)
    _reparameterize_run(run, v2_parameters)
    mod._motion_run_derivation_record(run, positions)

    track.attrs["transition_reason_codes"] = dict(
        speed_mod.TRANSITION_REASON_CODES_V1
    )
    with pytest.raises(ValueError, match="transition_reason_codes"):
        mod._validate_motion_group_semantic_attrs(
            run, track, "", track, track_id=7, include_physical=False
        )

    # Relabelling a sealed v2 run as v1 is not a way to shed the new keys.
    track.attrs["transition_reason_codes"] = dict(speed_mod.TRANSITION_REASON_CODES)
    run.attrs["method_version"] = "track_kinematics.v1"
    with pytest.raises(ValueError, match="unsupported=.*hysteresis_gap_policy"):
        mod._motion_run_derivation_record(run, positions)
    run.attrs["stage_selector_eligible"] = True
    with pytest.raises(ValueError):
        mod.load_bound_track_motion_run(root, run)


def test_sealed_run_revalidation_uses_declared_policies_not_current_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.fisheye.test_track_motion_publication import (
        _fresh_full_motion_run,
    )

    observed: dict[str, list[dict[str, Any]]] = {"v1": [], "v2": []}
    real_kernel = mod.compute_track_speed

    for label, options in (
        ("v1", {"historical_v1_speed_kernel": True}),
        ("v2", {}),
    ):
        root, run, track, _sealed, _physical = _fresh_full_motion_run(
            monkeypatch,
            hysteresis_enabled=True,
            **options,
        )

        def spy(
            frames: np.ndarray,
            positions: np.ndarray,
            *,
            _label: str = label,
            **kwargs: Any,
        ) -> Any:
            observed[_label].append(dict(kwargs))
            return real_kernel(frames, positions, **kwargs)

        monkeypatch.setattr(mod, "compute_track_speed", spy)
        mod._validate_motion_core_numeric_invariants(run, track, track_id=7)
        monkeypatch.setattr(mod, "compute_track_speed", real_kernel)

    assert len(observed["v1"]) == len(observed["v2"]) == 1
    assert observed["v1"][0]["hysteresis_gap_policy"] == "carry"
    assert observed["v1"][0]["sample_valid"] is None
    assert observed["v2"][0]["hysteresis_gap_policy"] == "reset"
    assert observed["v2"][0]["sample_valid"].tolist() == [True, True]


# -- the writer CLI records what it computes with ---------------------------


def test_writer_cli_passes_and_records_both_policies() -> None:
    """Static guard: ``main`` has no unrecorded or defaulted speed-kernel policy.

    The CLI needs a full recording archive to execute, so this pins the three
    places that must agree: the flags, both ``build_track_datasets`` calls, and
    both persisted parameter mappings.
    """

    import ast
    import inspect

    tree = ast.parse(inspect.getsource(mod))
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    expected = {
        "hysteresis_gap_policy": "args.hysteresis_gap_policy",
        "transition_sample_validity_policy": (
            "args.transition_sample_validity_policy"
        ),
    }

    flags: dict[str, dict[str, str]] = {}
    for node in ast.walk(main):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            flags[str(node.args[0].value)] = {
                keyword.arg: ast.unparse(keyword.value)
                for keyword in node.keywords
                if keyword.arg in {"choices", "default"}
            }
    assert flags["--hysteresis-gap-policy"] == {
        "choices": "HYSTERESIS_GAP_POLICIES",
        "default": "DEFAULT_HYSTERESIS_GAP_POLICY",
    }
    assert flags["--transition-sample-validity-policy"] == {
        "choices": "TRANSITION_SAMPLE_VALIDITY_POLICIES",
        "default": "DEFAULT_TRANSITION_SAMPLE_VALIDITY_POLICY",
    }

    build_calls = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_track_datasets"
    ]
    assert len(build_calls) == 2  # online and offline
    for call in build_calls:
        keywords = {
            keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords
        }
        for name, source in expected.items():
            assert keywords[name] == source

    parameter_mappings = {
        target.id: node.value
        for node in ast.walk(main)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
        for target in node.targets
        if isinstance(target, ast.Name)
        and target.id in {"online_params", "offline_params"}
    }
    assert set(parameter_mappings) == {"online_params", "offline_params"}
    for mapping in parameter_mappings.values():
        recorded = {
            key.value: ast.unparse(value)
            for key, value in zip(mapping.keys, mapping.values)
            if isinstance(key, ast.Constant)
        }
        for name, source in expected.items():
            assert recorded[name] == source
