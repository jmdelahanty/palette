"""Provenance of the hysteresis band policy on provider-motion successors.

New runs record the effective ``hysteresis_band_policy`` and pass it to the
speed kernel explicitly.  Runs written before the key existed carry no such
parameter; they must keep validating byte-for-byte and are read as the frozen
legacy value ``latch``.
"""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pytest

import fisheye.analysis.track_kinematics as track_kinematics
import fisheye.analysis_workflows.materializers.provider_track_motion as provider_mod
import fisheye.analysis_workflows.position_body_frame_motion as provider_input_mod
from fisheye.analysis_workflows.materializers.provider_track_motion import (
    PROVIDER_TRACK_MOTION_LEGACY_HYSTERESIS_BAND_POLICY,
    ProviderTrackMotionError,
    plan_provider_track_motion_run,
    prepare_provider_track_motion,
    provider_track_motion_hysteresis_band_policy,
    publish_provider_track_motion_run,
    validate_provider_track_motion_run,
)
from fisheye.analysis_workflows.provider_track_motion_source_handle import (
    load_provider_track_motion_source_handle,
    load_receipt_bound_provider_track_motion_source_handle,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from tests.unit.fisheye.test_provider_track_motion_publication import (
    _timed_tracked,
    _tracked,
)

# Computation digest produced by the materializer at origin/main db51627a1
# (before the band policy was recorded) for the timing-less pixel-only fixture
# call ``fps=10.0, smooth_seconds=0.0`` with its then-default centered
# alignment.  The record holds no path or timestamp, so the digest is stable.
_HISTORICAL_FIXTURE_COMPUTATION_SHA256 = (
    "9bf08c448dc07574d6b9947471cd6116fc0f1b9da3347964b05916e8b66654c6"
)


def _as_written_before_band_policy(prepared):  # type: ignore[no-untyped-def]
    """Return the prepared run with the computation record old writers sealed."""

    record = provider_mod._thaw(prepared.computation_record)  # noqa: SLF001
    del record["parameters"]["hysteresis_band_policy"]
    return dataclasses.replace(
        prepared,
        computation_record=provider_mod._freeze(record),  # noqa: SLF001
        computation_sha256=canonical_json_sha256(record),
    )


def test_default_band_policy_is_the_core_constant_and_is_recorded(
    tmp_path,
    monkeypatch,
) -> None:
    builder_kwargs: list[dict[str, object]] = []
    real_builder = provider_input_mod.build_track_datasets

    def _spy(**kwargs):  # type: ignore[no-untyped-def]
        builder_kwargs.append(dict(kwargs))
        return real_builder(**kwargs)

    monkeypatch.setattr(provider_input_mod, "build_track_datasets", _spy)

    prepared = prepare_provider_track_motion(
        _tracked(tmp_path),
        fps=10.0,
        smooth_seconds=0.0,
        allow_pixel_only=True,
    )

    default = inspect.signature(prepare_provider_track_motion).parameters[
        "hysteresis_band_policy"
    ].default
    assert default == track_kinematics.DEFAULT_HYSTERESIS_BAND_POLICY
    parameters = prepared.computation_record["parameters"]
    assert parameters["hysteresis_band_policy"] == default
    # The policy is passed, not left to the numerical builder's own default.
    assert [call["hysteresis_band_policy"] for call in builder_kwargs] == [default]
    assert provider_track_motion_hysteresis_band_policy(
        prepared.computation_record
    ) == default


def test_recorded_band_policy_reaches_the_speed_kernel(tmp_path, monkeypatch) -> None:
    kernel_kwargs: list[dict[str, object]] = []
    real_kernel = track_kinematics.compute_track_speed

    def _spy(frames, positions, **kwargs):  # type: ignore[no-untyped-def]
        kernel_kwargs.append(dict(kwargs))
        return real_kernel(frames, positions, **kwargs)

    monkeypatch.setattr(track_kinematics, "compute_track_speed", _spy)
    tracked = _tracked(tmp_path)
    # Displacements 5, 1, 3, 1, 3 px against low=2, high=4, min_frames=2: the
    # in-band 3 px step either resets the exit debounce or leaves it latched.
    frames = np.arange(6, dtype=np.int64)
    positions = np.column_stack(
        (
            np.cumsum([0.0, 5.0, 1.0, 3.0, 1.0, 3.0]),
            np.zeros(6, dtype=np.float64),
        )
    )
    filtered: dict[str, list[float]] = {}
    digests: dict[str, str] = {}

    for policy in ("reset", "latch"):
        kernel_kwargs.clear()
        prepared = prepare_provider_track_motion(
            tracked,
            fps=10.0,
            smooth_seconds=0.0,
            hysteresis_high_px=4.0,
            hysteresis_low_px=2.0,
            hysteresis_min_frames=2,
            hysteresis_band_policy=policy,
            allow_pixel_only=True,
        )

        parameters = prepared.computation_record["parameters"]
        assert parameters["hysteresis_band_policy"] == policy
        assert provider_track_motion_hysteresis_band_policy(
            prepared.computation_record
        ) == policy
        assert kernel_kwargs
        assert {call["hysteresis_band_policy"] for call in kernel_kwargs} == {policy}
        # Replay exactly the kernel arguments the provider path issued.
        # The sample-validity mask belongs to the fixture's rows; this series
        # is all valid.
        replay = dict(kernel_kwargs[0])
        if replay.get("sample_valid") is not None:
            replay["sample_valid"] = np.ones(frames.shape[0], dtype=bool)
        speeds = real_kernel(frames.copy(), positions.copy(), **replay)
        filtered[policy] = speeds.speed_filtered.tolist()
        digests[policy] = prepared.computation_sha256

    assert filtered["reset"][1:] == [50.0, 10.0, 30.0, 10.0, 30.0]
    assert filtered["latch"][1:] == [50.0, 10.0, 30.0, 0.0, 0.0]
    assert digests["reset"] != digests["latch"]


@pytest.mark.parametrize("policy", ["schmitt", "", None, 1])
def test_prepare_rejects_unknown_band_policy(tmp_path, policy) -> None:
    with pytest.raises(ProviderTrackMotionError, match="hysteresis_band_policy"):
        prepare_provider_track_motion(
            _tracked(tmp_path),
            fps=10.0,
            smooth_seconds=0.0,
            hysteresis_band_policy=policy,
            allow_pixel_only=True,
        )


def test_legacy_band_policy_is_frozen_latch() -> None:
    # A historical fact about old writers, not an alias of the live default.
    assert PROVIDER_TRACK_MOTION_LEGACY_HYSTERESIS_BAND_POLICY == "latch"
    record = {"parameters": {"fps": 10.0}}
    assert provider_track_motion_hysteresis_band_policy(record) == "latch"
    with pytest.raises(ProviderTrackMotionError, match="hysteresis_band_policy"):
        provider_track_motion_hysteresis_band_policy(
            {"parameters": {"fps": 10.0, "hysteresis_band_policy": "schmitt"}}
        )
    with pytest.raises(ProviderTrackMotionError, match="hysteresis_band_policy"):
        provider_track_motion_hysteresis_band_policy(
            {"parameters": {"fps": 10.0, "hysteresis_band_policy": None}}
        )


def test_historical_run_without_band_policy_still_validates_unchanged(
    tmp_path,
) -> None:
    tracked = _tracked(tmp_path)
    current = prepare_provider_track_motion(
        tracked,
        fps=10.0,
        smooth_seconds=0.0,
        smoothing_alignment="centered",
        hysteresis_band_policy=PROVIDER_TRACK_MOTION_LEGACY_HYSTERESIS_BAND_POLICY,
        # Runs of that time also predate the speed-kernel gap and
        # sample-validity policies: the legacy pair, recorded by absence.
        hysteresis_gap_policy="carry",
        transition_sample_validity_policy="ignore",
        allow_pixel_only=True,
    )
    historical = _as_written_before_band_policy(current)

    # Dropping the new key reproduces the pre-change record byte for byte.
    assert historical.computation_sha256 == _HISTORICAL_FIXTURE_COMPUTATION_SHA256
    assert current.computation_sha256 != historical.computation_sha256
    archive = tracked.source_authority.analysis_zarr_path
    plan = plan_provider_track_motion_run(
        archive,
        historical,
        run_name="provider_motion_historical_no_band_policy",
        scratch_root=tmp_path / "provider_motion_historical_scratch",
    )
    publish_provider_track_motion_run(plan, keep_scratch=True)

    validated = validate_provider_track_motion_run(
        archive,
        plan.run_path,
        use_consolidated=True,
        expected_manifest_sha256=plan.manifest_sha256,
    )
    assert validated["row_count"] == 3
    handle = load_provider_track_motion_source_handle(archive, plan.run_path)
    handle.assert_verified()
    assert handle.computation_sha256 == _HISTORICAL_FIXTURE_COMPUTATION_SHA256
    assert "hysteresis_band_policy" not in handle.computation_record["parameters"]
    assert provider_track_motion_hysteresis_band_policy(
        handle.computation_record
    ) == "latch"
    assert handle.temporal_authority_status == "compatibility_caller_fps_only"
    for name, values in current.arrays.items():
        np.testing.assert_array_equal(handle.array(name), values)


def test_historical_timed_run_without_band_policy_still_loads_receipt_bound(
    tmp_path,
) -> None:
    tracked, timing = _timed_tracked(tmp_path)
    historical = _as_written_before_band_policy(
        prepare_provider_track_motion(
            tracked,
            fps=10.0,
            smooth_seconds=0.0,
            smoothing_alignment="centered",
            hysteresis_gap_policy="carry",
            transition_sample_validity_policy="ignore",
            allow_pixel_only=True,
            temporal_authority=timing,
        )
    )
    assert historical.computation_record["schema_version"] == 2
    archive = tracked.source_authority.analysis_zarr_path
    plan = plan_provider_track_motion_run(
        archive,
        historical,
        run_name="provider_motion_historical_timed_no_band_policy",
        scratch_root=tmp_path / "provider_motion_historical_timed_scratch",
    )
    publish_provider_track_motion_run(plan, keep_scratch=True)

    eager = load_provider_track_motion_source_handle(
        archive,
        plan.run_path,
        require_authoritative_timing=True,
    )
    receipt_bound = load_receipt_bound_provider_track_motion_source_handle(
        archive,
        plan.run_path,
        expected_manifest_sha256=plan.manifest_sha256,
        require_authoritative_timing=True,
    )

    assert eager.computation_sha256 == historical.computation_sha256
    assert receipt_bound.computation_sha256 == historical.computation_sha256
    assert "hysteresis_band_policy" not in eager.computation_record["parameters"]
    assert provider_track_motion_hysteresis_band_policy(
        receipt_bound.computation_record
    ) == "latch"
    assert eager.timing_is_authoritative is True


def test_validation_rejects_unknown_recorded_band_policy(tmp_path) -> None:
    tracked = _tracked(tmp_path)
    prepared = prepare_provider_track_motion(
        tracked,
        fps=10.0,
        smooth_seconds=0.0,
        allow_pixel_only=True,
    )
    record = provider_mod._thaw(prepared.computation_record)  # noqa: SLF001
    record["parameters"]["hysteresis_band_policy"] = "schmitt"
    tampered = dataclasses.replace(
        prepared,
        computation_record=provider_mod._freeze(record),  # noqa: SLF001
        computation_sha256=canonical_json_sha256(record),
    )

    plan = plan_provider_track_motion_run(
        tracked.source_authority.analysis_zarr_path,
        tampered,
        run_name="provider_motion_unknown_band_policy",
        scratch_root=tmp_path / "provider_motion_unknown_band_policy_scratch",
    )

    with pytest.raises(ProviderTrackMotionError, match="hysteresis_band_policy"):
        publish_provider_track_motion_run(plan, keep_scratch=True)

    assert not plan.target_run_path.exists()
