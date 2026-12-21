"""One swim-bout recipe and one track-motion recipe across all orchestrators.

The core analysis workflow, the provider behavior chain, and the movement/bout
batch pipeline must run the same detector and track-motion settings.  The
golden command lines below were captured from the core workflow at
``origin/main`` db51627a1, before its literals were replaced by the shared
recipes, and pin that the replacement left its command text unchanged.  The
only later differences are the removal of the gap-merge arguments that the
``peak_event`` method never applied, and the two speed-kernel policies
(``track_kinematics.v2``) that every orchestrator now passes explicitly.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from fisheye.analysis import detect_bouts_multi_level as bout_writer
from fisheye.analysis_workflows.dag import NodePlan
from fisheye.analysis_workflows.execution import (
    STAGE_COMMAND_BUILDERS,
    StageCommandContext,
    track_motion_recipe_arguments,
    track_motion_recipe_parameters,
)
from fisheye.analysis_workflows.execution_profiles import (
    SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    resolve_workflow_execution_profile,
)
from fisheye.utils import run_movement_bout_batch_pipeline as batch
from tests.unit.fisheye.test_materialize_provider_behavior_chain import (
    _capture_chain_motion_parameters,
    _capture_chain_swim_bout_writer_arguments,
)

_ZARR = "/recordings/recording_analysis.zarr"
_GOLDEN_TRACK_MOTION = (
    "--hysteresis-high-px 4.0 --hysteresis-low-px 2.0 --hysteresis-min-frames 3 "
    "--hysteresis-band-policy latch --smooth-seconds 0.05 "
    "--smoothing-alignment causal"
)
# Added with ``track_kinematics.v2``, directly after the band policy.
_ADDED_SPEED_KERNEL_POLICY_ARGUMENTS = (
    "--hysteresis-gap-policy reset "
    "--transition-sample-validity-policy require_linear_sample_valid "
)
_BAND_POLICY_ARGUMENT = "--hysteresis-band-policy latch "
_CURRENT_TRACK_MOTION = _GOLDEN_TRACK_MOTION.replace(
    _BAND_POLICY_ARGUMENT,
    _BAND_POLICY_ARGUMENT + _ADDED_SPEED_KERNEL_POLICY_ARGUMENTS,
)
_GOLDEN_SWIM_BOUT_DETECTION = (
    "--track-id 0 --method peak_event --layout compact_v2 "
    "--default-level exponential --exponential-source-level filtered "
    "--exponential-tau-s 0.025 --min-peak-prominence-mm-s 4.0 "
    "--min-peak-distance-s 0.10 --peak-width-rel-height 0.98 "
    "--peak-event-boundary-mode relative_prominence_width "
    "--shape-split-policy none --min-bout-duration 0.05 "
    "--min-gap-duration 0.1 --gap-merge-policy sampled_frame_gap"
)
# origin/main passed these to peak_event, which ignored them.  The writer now
# refuses them, and omitting them records the identical parameters.
_REMOVED_PEAK_EVENT_GAP_ARGUMENTS = (
    " --min-gap-duration 0.1 --gap-merge-policy sampled_frame_gap"
)
_GOLDEN_CORE_COMMANDS = {
    ("swim_bouts", "tk_a", False): (
        "/palette/python -m fisheye.analysis_workflows.materializers.swim_bouts "
        f"{_ZARR} --run-name swim_bouts_candidate --copy-backend rsync --apply "
        "--json -- --track-kinematics-run tk_a " + _GOLDEN_SWIM_BOUT_DETECTION
    ),
    ("swim_bouts", "tk_a", True): (
        "/palette/python -m fisheye.analysis_workflows.materializers.swim_bouts "
        f"{_ZARR} --selector-ineligible --run-name swim_bouts_candidate "
        "--copy-backend rsync --apply --json -- --track-kinematics-run tk_a "
        + _GOLDEN_SWIM_BOUT_DETECTION
        + " --track-kinematics-publication-profile "
        "track_kinematics_selector_ineligible_canary_v1"
    ),
    ("swim_bouts", "provider/motion_v2", True): (
        "/palette/python -m fisheye.analysis_workflows.materializers.swim_bouts "
        f"{_ZARR} --selector-ineligible --run-name swim_bouts_candidate "
        "--copy-backend rsync --apply --json -- --track-kinematics-scope provider "
        "--track-kinematics-run motion_v2 "
        + _GOLDEN_SWIM_BOUT_DETECTION
        + " --track-kinematics-publication-profile "
        "track_kinematics_selector_ineligible_canary_v1"
    ),
    ("track_kinematics", None, False): (
        "/palette/python -m "
        "fisheye.analysis_workflows.materializers.track_kinematics "
        f"{_ZARR} --keypoint-run refined/refined_kp_a --tracking-run tracking_a "
        "--run-name track_kinematics_candidate --output-shard-rows 262144 "
        "--shard-workers 8 --apply -- " + _GOLDEN_TRACK_MOTION
    ),
    ("track_kinematics", None, True): (
        "/palette/python -m "
        "fisheye.analysis_workflows.materializers.track_kinematics "
        f"{_ZARR} --execution-profile selector_ineligible_canary_v1 "
        "--keypoint-run refined/refined_kp_a --tracking-run tracking_a "
        "--run-name track_kinematics_candidate --output-shard-rows 262144 "
        "--shard-workers 8 --apply -- " + _GOLDEN_TRACK_MOTION
    ),
}


def _core_command(
    stage_id: str,
    motion_run: str | None,
    canary: bool,
) -> tuple[str, ...]:
    dependencies = (
        {"track_kinematics": motion_run}
        if stage_id == "swim_bouts"
        else {"refined_keypoints": "refined/refined_kp_a", "tracks": "tracking_a"}
    )
    context = StageCommandContext(
        zarr_path=Path(_ZARR),
        node=NodePlan(
            node_id=stage_id,
            kind="analysis",
            stage_id=stage_id,
            action="run",
            depends_on=tuple(dependencies),
            output_run_from=None,
            artifact_path=None,
            selected_run=None,
            reason="unit test",
            execution_policy="unit_test",
            temporal_policy={},
        ),
        output_run=f"{stage_id}_candidate",
        dependency_runs=dependencies,
        python_executable="/palette/python",
        num_workers=8,
    )
    if canary:
        context = replace(
            context,
            execution_profile=resolve_workflow_execution_profile(
                SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID
            ),
        )
    return STAGE_COMMAND_BUILDERS[stage_id](context)


def _batch_commands(argv: list[str]) -> tuple[list[str], list[str]]:
    args = batch._build_parser().parse_args(argv)  # noqa: SLF001
    plan = batch.ArchivePlan(
        zarr_path=_ZARR,
        crop_run="crop_a",
        refined_keypoint_run="refined_kp_a",
        refined_subject_run=None,
        track_run=args.track_run,
        eye_angle_run=args.eye_angle_run,
        swim_bout_run=args.swim_bout_run,
        bout_kinematics_run=args.bout_kinematics_run,
        run_arena_assignment=False,
        run_track_kinematics=True,
        run_track_visualization=False,
        run_eye_angles=False,
        run_swim_bouts=True,
        run_bout_kinematics=False,
        include_eye_gaze=False,
    )
    return (
        batch._track_kinematics_command(plan, args),  # noqa: SLF001
        batch._swim_bout_command(plan, args),  # noqa: SLF001
    )


def _contains_run(sequence: tuple[str, ...], run: tuple[str, ...]) -> bool:
    return any(
        sequence[start : start + len(run)] == run
        for start in range(len(sequence) - len(run) + 1)
    )


def _writer_arguments(command: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(command[command.index("--") + 1 :])


def _parsed_recipe_values(writer_arguments: tuple[str, ...]) -> dict[str, object]:
    """What the detector itself resolves for every recipe argument."""

    parsed = vars(
        bout_writer._build_parser().parse_args(  # noqa: SLF001
            ["recording_analysis.zarr", *writer_arguments]
        )
    )
    return {
        dest: parsed[dest]
        for _flag, dest, _value, _token in bout_writer._SWIM_BOUT_RECIPE  # noqa: SLF001
    }


@pytest.mark.parametrize("key", sorted(_GOLDEN_CORE_COMMANDS, key=repr))
def test_core_workflow_command_lines_match_main_minus_ignored_gap_arguments(
    key: tuple[str, str | None, bool],
) -> None:
    golden = _GOLDEN_CORE_COMMANDS[key]
    is_swim_bouts = key[0] == "swim_bouts"

    assert golden.count(_REMOVED_PEAK_EVENT_GAP_ARGUMENTS) == int(is_swim_bouts)
    assert golden.count(_GOLDEN_TRACK_MOTION) == int(key[0] == "track_kinematics")
    assert " ".join(_core_command(*key)) == golden.replace(
        _REMOVED_PEAK_EVENT_GAP_ARGUMENTS,
        "",
    ).replace(_GOLDEN_TRACK_MOTION, _CURRENT_TRACK_MOTION)


def test_no_orchestrator_passes_gap_merge_arguments_to_peak_event(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _batch_motion, batch_bouts = _batch_commands([])
    commands = {
        "core workflow": _core_command("swim_bouts", "tk_a", False),
        "core workflow (canary)": _core_command("swim_bouts", "tk_a", True),
        "core workflow (provider motion)": _core_command(
            "swim_bouts", "provider/motion_v2", True
        ),
        "provider behavior chain": _capture_chain_swim_bout_writer_arguments(
            monkeypatch, tmp_path
        ),
        "movement/bout batch pipeline": tuple(batch_bouts),
    }

    for name, command in commands.items():
        assert command[command.index("--method") + 1] == "peak_event", name
        for flag in ("--min-gap-duration", "--min-gap-frames", "--gap-merge-policy"):
            assert flag not in command, (name, flag)
        # The writer accepts exactly what each orchestrator now passes.
        writer_arguments = (
            _writer_arguments(command) if "--" in command else command
        )
        parsed = bout_writer._build_parser().parse_args(  # noqa: SLF001
            ["recording_analysis.zarr", *writer_arguments]
        )
        bout_writer._require_no_gap_merge_request_for_peak_event(  # noqa: SLF001
            parsed.method,
            min_gap_duration_s=parsed.min_gap_duration,
            min_gap_frames=parsed.min_gap_frames,
            gap_merge_policy=parsed.gap_merge_policy,
        )


def test_batch_pipeline_refuses_the_gap_option_it_used_to_ignore(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        batch.main(["--min-gap-duration-s", "0.1", "/definitely/missing/root"])

    assert error.value.code == 2
    assert "never merges bouts across gaps" in capsys.readouterr().err


def test_three_orchestrators_pass_identical_swim_bout_recipe_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    recipe = bout_writer.swim_bout_recipe_arguments()
    core = _writer_arguments(_core_command("swim_bouts", "tk_a", False))
    core_provider = _writer_arguments(
        _core_command("swim_bouts", "provider/motion_v2", True)
    )
    chain = _capture_chain_swim_bout_writer_arguments(monkeypatch, tmp_path)
    _batch_motion, batch_bouts = _batch_commands([])
    batch_writer = _writer_arguments(tuple(batch_bouts))

    for name, arguments in {
        "core workflow": core,
        "core workflow (provider motion)": core_provider,
        "provider behavior chain": chain,
        "movement/bout batch pipeline": batch_writer,
    }.items():
        assert _contains_run(arguments, recipe), name
        assert _parsed_recipe_values(arguments) == _parsed_recipe_values(recipe), name
    # Every recipe flag appears exactly once per orchestrator: no caller keeps
    # a private copy that could shadow the shared value.
    for flag, _dest, _value, _token in bout_writer._SWIM_BOUT_RECIPE:  # noqa: SLF001
        assert core.count(flag) == chain.count(flag) == batch_writer.count(flag) == 1


def test_three_orchestrators_pass_identical_track_motion_recipe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    recipe_arguments = track_motion_recipe_arguments()
    recipe = track_motion_recipe_parameters()
    core = _writer_arguments(_core_command("track_kinematics", None, False))
    batch_motion, _batch_bouts = _batch_commands([])
    chain = _capture_chain_motion_parameters(monkeypatch, tmp_path)

    assert " ".join(recipe_arguments) == _CURRENT_TRACK_MOTION
    assert _CURRENT_TRACK_MOTION.replace(
        _ADDED_SPEED_KERNEL_POLICY_ARGUMENTS, ""
    ) == _GOLDEN_TRACK_MOTION
    assert core == recipe_arguments
    assert _contains_run(tuple(batch_motion), recipe_arguments)
    # The chain states the whole shared recipe explicitly.
    assert chain == recipe


def test_track_motion_recipe_values_are_owned_by_track_kinematics() -> None:
    from fisheye.analysis import track_kinematics

    assert track_motion_recipe_parameters() == {
        "hysteresis_high_px": track_kinematics.DEFAULT_HYSTERESIS_HIGH_PX,
        "hysteresis_low_px": track_kinematics.DEFAULT_HYSTERESIS_LOW_PX,
        "hysteresis_min_frames": track_kinematics.DEFAULT_HYSTERESIS_MIN_FRAMES,
        "hysteresis_band_policy": track_kinematics.DEFAULT_HYSTERESIS_BAND_POLICY,
        "hysteresis_gap_policy": track_kinematics.DEFAULT_HYSTERESIS_GAP_POLICY,
        "transition_sample_validity_policy": (
            track_kinematics.DEFAULT_TRANSITION_SAMPLE_VALIDITY_POLICY
        ),
        "smooth_seconds": track_kinematics.DEFAULT_SMOOTH_SECONDS,
        "smoothing_alignment": track_kinematics.DEFAULT_SMOOTHING_ALIGNMENT,
    }
    assert track_motion_recipe_parameters()["smoothing_alignment"] == "causal"


def test_batch_operator_overrides_still_reach_the_writers() -> None:
    motion, bouts = _batch_commands(
        [
            "--smoothing-alignment",
            "centered",
            "--hysteresis-high-px",
            "8",
            "--exponential-tau-s",
            "0.05",
            "--min-peak-distance-s",
            "0.2",
        ]
    )

    assert motion[motion.index("--smoothing-alignment") + 1] == "centered"
    assert motion[motion.index("--hysteresis-high-px") + 1] == "8.0"
    assert motion[motion.index("--hysteresis-low-px") + 1] == "2.0"
    assert bouts[bouts.index("--exponential-tau-s") + 1] == "0.05"
    assert bouts[bouts.index("--min-peak-distance-s") + 1] == "0.2"
    assert bouts[bouts.index("--min-peak-prominence-mm-s") + 1] == "4.0"


def test_track_motion_recipe_rejects_unknown_overrides() -> None:
    from fisheye.analysis_workflows.execution import WorkflowExecutionError

    with pytest.raises(WorkflowExecutionError, match="unknown track-motion recipe"):
        track_motion_recipe_arguments(smoothing_method="savgol")
