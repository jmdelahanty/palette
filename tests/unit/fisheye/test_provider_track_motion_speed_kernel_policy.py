"""Speed-kernel gap and sample-validity policies on provider-motion successors.

The provider motion step hands ``hysteresis_gap_policy`` and
``transition_sample_validity_policy`` to the numerical builder explicitly and
records them.  The legacy pair (``carry``, ``ignore``) is the behaviour every
run had before the policies existed; it is still written as those runs were
(neither key, six transition codes) so its output stays byte-identical.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect

import numpy as np
import pytest

import fisheye.analysis.track_kinematics as track_kinematics
import fisheye.analysis_workflows.materializers.provider_track_motion as provider_mod
import fisheye.analysis_workflows.position_body_frame_motion as provider_input_mod
from fisheye.analysis.compute_speed import (
    TRANSITION_REASON_CODES,
    TRANSITION_REASON_CODES_V1,
)
from fisheye.analysis_workflows.materializers.provider_track_motion import (
    PROVIDER_TRACK_MOTION_LEGACY_HYSTERESIS_GAP_POLICY,
    PROVIDER_TRACK_MOTION_LEGACY_TRANSITION_SAMPLE_VALIDITY_POLICY,
    ProviderTrackMotionError,
    plan_provider_track_motion_run,
    prepare_provider_track_motion,
    provider_track_motion_speed_kernel_policy,
    publish_provider_track_motion_run,
    validate_provider_track_motion_run,
)
from fisheye.analysis_workflows.provider_track_motion_source_handle import (
    load_provider_track_motion_source_handle,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from tests.unit.fisheye.test_provider_track_motion_publication import _tracked

LEGACY = {
    "hysteresis_gap_policy": "carry",
    "transition_sample_validity_policy": "ignore",
}
MAINTAINED = {
    "hysteresis_gap_policy": "reset",
    "transition_sample_validity_policy": "require_linear_sample_valid",
}

# Produced by the materializer at origin/main 47c62f008, before the policies
# existed, for the pixel-only fixture: (computation digest, digest of every
# prepared array).  Neither holds a path or a timestamp.
_MAIN_47C62F008_FIXTURE_DIGESTS = {
    "plain": (
        {"fps": 10.0, "smooth_seconds": 0.0},
        "51d20d2f08491efccbd3fe87456d9445770ecf19e0c394e569c54b4fa9387dfa",
        "7d9f085584c142c77bad2ae976cff35ef3ebd7f8b72041187b8e41c234032353",
    ),
    "hysteresis": (
        {
            "fps": 10.0,
            "smooth_seconds": 0.2,
            "hysteresis_high_px": 4.0,
            "hysteresis_low_px": 2.0,
            "hysteresis_min_frames": 2,
        },
        "2a4989cc38c19346f237cd9b5eac7a7608ff76fcfdd95b9801b6673948b52c93",
        "44804b82b56d23f9e89bb6213fd898845b976a9d2b820ea9193815d6ab82e6df",
    ),
}


def _arrays_sha256(arrays) -> str:  # type: ignore[no-untyped-def]
    digest = hashlib.sha256()
    for name in sorted(arrays):
        values = np.ascontiguousarray(arrays[name])
        digest.update(name.encode())
        digest.update(str(values.dtype).encode())
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _with_record(prepared, record):  # type: ignore[no-untyped-def]
    return dataclasses.replace(
        prepared,
        computation_record=provider_mod._freeze(record),  # noqa: SLF001
        computation_sha256=canonical_json_sha256(record),
    )


def test_legacy_literals_are_frozen() -> None:
    # Historical facts about old writers, not aliases of the live defaults.
    assert PROVIDER_TRACK_MOTION_LEGACY_HYSTERESIS_GAP_POLICY == "carry"
    assert PROVIDER_TRACK_MOTION_LEGACY_TRANSITION_SAMPLE_VALIDITY_POLICY == "ignore"


@pytest.mark.parametrize("fixture_call", sorted(_MAIN_47C62F008_FIXTURE_DIGESTS))
def test_legacy_pair_reproduces_the_pre_change_run_byte_for_byte(
    tmp_path, fixture_call
) -> None:
    kwargs, computation_sha256, arrays_sha256 = _MAIN_47C62F008_FIXTURE_DIGESTS[
        fixture_call
    ]
    prepared = prepare_provider_track_motion(
        _tracked(tmp_path), allow_pixel_only=True, **kwargs, **LEGACY
    )

    assert prepared.computation_sha256 == computation_sha256
    assert _arrays_sha256(prepared.arrays) == arrays_sha256
    record = prepared.computation_record
    assert "hysteresis_gap_policy" not in record["parameters"]
    assert "transition_sample_validity_policy" not in record["parameters"]
    assert dict(record["transition_reason_codes"]) == TRANSITION_REASON_CODES_V1
    assert provider_track_motion_speed_kernel_policy(record) == ("carry", "ignore")


def test_default_policies_are_the_core_constants_recorded_and_passed(
    tmp_path, monkeypatch
) -> None:
    builder_kwargs: list[dict[str, object]] = []
    real_builder = provider_input_mod.build_track_datasets

    def _spy(**kwargs):  # type: ignore[no-untyped-def]
        builder_kwargs.append(dict(kwargs))
        return real_builder(**kwargs)

    monkeypatch.setattr(provider_input_mod, "build_track_datasets", _spy)

    prepared = prepare_provider_track_motion(
        _tracked(tmp_path), fps=10.0, smooth_seconds=0.0, allow_pixel_only=True
    )

    signature = inspect.signature(prepare_provider_track_motion).parameters
    defaults = {name: signature[name].default for name in MAINTAINED}
    assert defaults == {
        "hysteresis_gap_policy": track_kinematics.DEFAULT_HYSTERESIS_GAP_POLICY,
        "transition_sample_validity_policy": (
            track_kinematics.DEFAULT_TRANSITION_SAMPLE_VALIDITY_POLICY
        ),
    }
    assert defaults == MAINTAINED
    record = prepared.computation_record
    assert {name: record["parameters"][name] for name in MAINTAINED} == MAINTAINED
    assert dict(record["transition_reason_codes"]) == TRANSITION_REASON_CODES
    assert provider_track_motion_speed_kernel_policy(record) == (
        "reset",
        "require_linear_sample_valid",
    )
    # Passed, never left to the numerical builder's own defaults.
    assert [
        {name: call[name] for name in MAINTAINED} for call in builder_kwargs
    ] == [MAINTAINED]


def test_legacy_pair_is_also_passed_to_the_builder_explicitly(
    tmp_path, monkeypatch
) -> None:
    builder_kwargs: list[dict[str, object]] = []
    real_builder = provider_input_mod.build_track_datasets

    def _spy(**kwargs):  # type: ignore[no-untyped-def]
        builder_kwargs.append(dict(kwargs))
        return real_builder(**kwargs)

    monkeypatch.setattr(provider_input_mod, "build_track_datasets", _spy)
    prepare_provider_track_motion(
        _tracked(tmp_path),
        fps=10.0,
        smooth_seconds=0.0,
        allow_pixel_only=True,
        **LEGACY,
    )
    assert [{name: call[name] for name in LEGACY} for call in builder_kwargs] == [
        LEGACY
    ]


def test_recorded_policies_reach_the_speed_kernel(tmp_path, monkeypatch) -> None:
    kernel_kwargs: list[dict[str, object]] = []
    real_kernel = track_kinematics.compute_track_speed

    def _spy(frames, positions, **kwargs):  # type: ignore[no-untyped-def]
        kernel_kwargs.append(dict(kwargs))
        return real_kernel(frames, positions, **kwargs)

    monkeypatch.setattr(track_kinematics, "compute_track_speed", _spy)
    tracked = _tracked(tmp_path)
    # Steps of 5, 3, 3 px, a seven-frame gap, then 3 and 3 px against low=2,
    # high=4: the fish is moving before the gap and never re-crosses 4 px after.
    frames = np.array([0, 1, 2, 3, 10, 11, 12], dtype=np.int64)
    positions = np.column_stack(
        (
            np.cumsum([0.0, 5.0, 3.0, 3.0, 3.0, 3.0, 3.0]),
            np.zeros(7, dtype=np.float64),
        )
    )
    after_gap: dict[str, list[float]] = {}
    digests: dict[str, str] = {}

    for label, policies in (("legacy", LEGACY), ("maintained", MAINTAINED)):
        kernel_kwargs.clear()
        prepared = prepare_provider_track_motion(
            tracked,
            fps=10.0,
            smooth_seconds=0.0,
            hysteresis_high_px=4.0,
            hysteresis_low_px=2.0,
            hysteresis_min_frames=2,
            allow_pixel_only=True,
            **policies,
        )
        assert kernel_kwargs
        for call in kernel_kwargs:
            assert call["hysteresis_gap_policy"] == policies["hysteresis_gap_policy"]
            if label == "legacy":
                assert call["sample_valid"] is None
            else:
                assert np.asarray(call["sample_valid"]).dtype == np.bool_
        # Replay the kernel arguments the provider path issued on this series.
        replay = dict(kernel_kwargs[0])
        if replay["sample_valid"] is not None:
            replay["sample_valid"] = np.ones(frames.shape[0], dtype=bool)
        speeds = real_kernel(frames.copy(), positions.copy(), **replay)
        after_gap[label] = speeds.speed_filtered[5:].tolist()
        digests[label] = prepared.computation_sha256

    assert after_gap["legacy"] == [30.0, 30.0]
    assert after_gap["maintained"] == [0.0, 0.0]
    assert digests["legacy"] != digests["maintained"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("hysteresis_gap_policy", "hold"),
        ("hysteresis_gap_policy", None),
        ("hysteresis_gap_policy", 1),
        ("transition_sample_validity_policy", "require"),
        ("transition_sample_validity_policy", None),
        ("transition_sample_validity_policy", True),
    ],
)
def test_prepare_rejects_unknown_policy_values(tmp_path, name, value) -> None:
    with pytest.raises(ProviderTrackMotionError, match=name):
        prepare_provider_track_motion(
            _tracked(tmp_path),
            fps=10.0,
            smooth_seconds=0.0,
            allow_pixel_only=True,
            **{name: value},
        )


def test_recorded_policy_reading_is_exact() -> None:
    read = provider_track_motion_speed_kernel_policy
    assert read({"parameters": {"fps": 10.0}}) == ("carry", "ignore")
    assert read({"parameters": {"fps": 10.0, **MAINTAINED}}) == (
        "reset",
        "require_linear_sample_valid",
    )
    # Each mixed pair is a declared, non-legacy computation.
    assert read(
        {
            "parameters": {
                "hysteresis_gap_policy": "reset",
                "transition_sample_validity_policy": "ignore",
            }
        }
    ) == ("reset", "ignore")
    for parameters, message in (
        ({"hysteresis_gap_policy": "reset"}, "together or not at all"),
        (
            {"transition_sample_validity_policy": "require_linear_sample_valid"},
            "together or not at all",
        ),
        ({**MAINTAINED, "hysteresis_gap_policy": "hold"}, "hysteresis_gap_policy"),
        (
            {**MAINTAINED, "transition_sample_validity_policy": None},
            "transition_sample_validity_policy",
        ),
        (dict(LEGACY), "omitting both keys"),
    ):
        with pytest.raises(ProviderTrackMotionError, match=message):
            read({"parameters": parameters})
    with pytest.raises(ProviderTrackMotionError, match="parameters object"):
        read({})


def test_run_with_maintained_policies_publishes_and_loads(tmp_path) -> None:
    tracked = _tracked(tmp_path)
    prepared = prepare_provider_track_motion(
        tracked, fps=10.0, smooth_seconds=0.0, allow_pixel_only=True
    )
    archive = tracked.source_authority.analysis_zarr_path
    plan = plan_provider_track_motion_run(
        archive,
        prepared,
        run_name="provider_motion_maintained_policies",
        scratch_root=tmp_path / "provider_motion_maintained_scratch",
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
    assert provider_track_motion_speed_kernel_policy(handle.computation_record) == (
        "reset",
        "require_linear_sample_valid",
    )
    assert (
        dict(handle.computation_record["transition_reason_codes"])
        == TRANSITION_REASON_CODES
    )


def test_run_with_the_legacy_pair_publishes_and_loads_as_before(tmp_path) -> None:
    tracked = _tracked(tmp_path)
    prepared = prepare_provider_track_motion(
        tracked, fps=10.0, smooth_seconds=0.0, allow_pixel_only=True, **LEGACY
    )
    archive = tracked.source_authority.analysis_zarr_path
    plan = plan_provider_track_motion_run(
        archive,
        prepared,
        run_name="provider_motion_legacy_pair",
        scratch_root=tmp_path / "provider_motion_legacy_scratch",
    )
    publish_provider_track_motion_run(plan, keep_scratch=True)

    handle = load_provider_track_motion_source_handle(archive, plan.run_path)
    handle.assert_verified()
    assert handle.computation_sha256 == _MAIN_47C62F008_FIXTURE_DIGESTS["plain"][1]
    assert provider_track_motion_speed_kernel_policy(handle.computation_record) == (
        "carry",
        "ignore",
    )


@pytest.mark.parametrize(
    "tamper",
    [
        "seven_codes_without_policies",
        "six_codes_with_policies",
        "one_policy_only",
        "legacy_pair_written_out",
    ],
)
def test_publication_refuses_a_record_whose_catalogue_and_policies_disagree(
    tmp_path, tamper
) -> None:
    tracked = _tracked(tmp_path)
    prepared = prepare_provider_track_motion(
        tracked, fps=10.0, smooth_seconds=0.0, allow_pixel_only=True
    )
    record = provider_mod._thaw(prepared.computation_record)  # noqa: SLF001
    if tamper == "seven_codes_without_policies":
        for name in MAINTAINED:
            del record["parameters"][name]
    elif tamper == "six_codes_with_policies":
        record["transition_reason_codes"] = dict(TRANSITION_REASON_CODES_V1)
    elif tamper == "one_policy_only":
        del record["parameters"]["hysteresis_gap_policy"]
    else:
        record["parameters"].update(LEGACY)
        record["transition_reason_codes"] = dict(TRANSITION_REASON_CODES_V1)

    plan = plan_provider_track_motion_run(
        tracked.source_authority.analysis_zarr_path,
        _with_record(prepared, record),
        run_name=f"provider_motion_{tamper}",
        scratch_root=tmp_path / f"provider_motion_{tamper}_scratch",
    )
    with pytest.raises(ProviderTrackMotionError):
        publish_provider_track_motion_run(plan, keep_scratch=True)
    assert not plan.target_run_path.exists()
