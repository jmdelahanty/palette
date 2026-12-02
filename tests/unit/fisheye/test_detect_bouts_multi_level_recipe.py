"""The maintained swim-bout recipe and its recorded-settings comparison."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import zarr

from fisheye.analysis import detect_bouts_multi_level as mod
from tests.unit.fisheye.test_detect_bouts_multi_level import (
    _make_track_kinematics_archive,
)


def _write_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer_arguments: tuple[str, ...],
) -> dict[str, object]:
    """Run the real writer CLI and return the run attrs as stored JSON."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    zarr_path = _make_track_kinematics_archive(tmp_path, monkeypatch)
    assert (
        mod.main(
            [
                str(zarr_path),
                "--run-name",
                "bouts",
                "--track-kinematics-run",
                "tk_1",
                *writer_arguments,
            ]
        )
        == 0
    )
    run = zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs/bouts"]
    return json.loads(json.dumps(dict(run.attrs)))


def test_recipe_arguments_are_the_reviewed_production_recipe() -> None:
    assert mod.swim_bout_recipe_arguments() == (
        "--method",
        "peak_event",
        "--layout",
        "compact_v2",
        "--default-level",
        "exponential",
        "--exponential-source-level",
        "filtered",
        "--exponential-tau-s",
        "0.025",
        "--min-peak-prominence-mm-s",
        "4.0",
        "--min-peak-distance-s",
        "0.10",
        "--peak-width-rel-height",
        "0.98",
        "--peak-event-boundary-mode",
        "relative_prominence_width",
        "--shape-split-policy",
        "none",
        "--min-bout-duration",
        "0.05",
    )


def test_recipe_arguments_parse_to_the_writer_defaults() -> None:
    """The recipe is the writer's own default configuration, stated explicitly."""

    parser = mod._build_parser()  # noqa: SLF001
    explicit = vars(parser.parse_args(["x.zarr", *mod.swim_bout_recipe_arguments()]))
    default = vars(parser.parse_args(["x.zarr"]))
    for name in ("default_level", "exponential_source_level"):
        explicit[name] = mod.normalize_speed_level(explicit[name])
        default[name] = mod.normalize_speed_level(default[name])

    assert explicit == default
    assert explicit["method"] == mod.DEFAULT_DETECTION_METHOD
    assert explicit["exponential_tau_s"] == mod.DEFAULT_EXPONENTIAL_TAU_S
    assert explicit["min_peak_prominence_mm_s"] == (
        mod.DEFAULT_MIN_PEAK_PROMINENCE_MM_S
    )
    assert explicit["min_peak_distance_s"] == mod.DEFAULT_MIN_PEAK_DISTANCE_S
    assert explicit["peak_width_rel_height"] == mod.DEFAULT_PEAK_WIDTH_REL_HEIGHT
    assert explicit["min_bout_duration"] == mod.DEFAULT_MIN_BOUT_DURATION_S
    assert explicit["layout"] == mod.SWIM_BOUT_LAYOUT_DEFAULT


def test_recipe_overrides_render_only_changed_values() -> None:
    assert mod.swim_bout_recipe_arguments(
        exponential_tau_s=mod.DEFAULT_EXPONENTIAL_TAU_S,
        min_peak_distance_s=mod.DEFAULT_MIN_PEAK_DISTANCE_S,
    ) == mod.swim_bout_recipe_arguments()

    overridden = mod.swim_bout_recipe_arguments(exponential_tau_s=0.25)
    assert overridden[overridden.index("--exponential-tau-s") + 1] == "0.25"
    assert len(overridden) == len(mod.swim_bout_recipe_arguments())

    with pytest.raises(ValueError, match="Unknown swim-bout recipe override"):
        mod.swim_bout_recipe_arguments(threshold_mm=1.0)
    with pytest.raises(ValueError, match="must be an explicit value"):
        mod.swim_bout_recipe_arguments(exponential_tau_s=None)


def test_recorded_settings_are_defined_for_the_peak_event_recipe_only() -> None:
    with pytest.raises(ValueError, match="peak_event recipe only"):
        mod.swim_bout_recorded_settings_for_arguments(("--method", "threshold"))


def test_real_run_records_exactly_the_settings_the_recipe_predicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = mod.swim_bout_recipe_arguments()
    attrs = _write_run(tmp_path, monkeypatch, arguments)
    expected = mod.swim_bout_recorded_settings_for_arguments(arguments)

    assert expected == {
        "method": "peak_event",
        "default_level": "speed_exponential",
        "exponential_source_level": "speed_filtered",
        "exponential_tau_s": 0.025,
        "min_peak_height_mm_s": None,
        "min_peak_prominence_mm_s": 4.0,
        "min_peak_distance_s": 0.1,
        "peak_width_rel_height": 0.98,
        "peak_event_boundary_mode": "relative_prominence_width",
        "shape_split_policy": "none",
        "min_bout_duration_s": 0.05,
        "gap_merge_policy_active": False,
        "layout": "compact_v2",
    }
    assert {name: attrs["parameters"][name] for name in expected} == expected
    assert mod.swim_bout_recorded_settings_mismatches(attrs, arguments) == []


def test_run_made_with_the_025_typo_is_reported_as_a_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored tau of 0.25 s must never satisfy the 0.025 s recipe."""

    historical = _write_run(
        tmp_path,
        monkeypatch,
        mod.swim_bout_recipe_arguments(exponential_tau_s=0.25),
    )

    problems = mod.swim_bout_recorded_settings_mismatches(
        historical,
        mod.swim_bout_recipe_arguments(),
    )

    assert problems == [
        "parameters.exponential_tau_s is 0.25 (expected 0.025)",
        "swim_bout_algorithm_contract.causal_exponential_transform.tau_s is "
        "0.25 (expected 0.025)",
    ]
    assert (
        mod.swim_bout_recorded_settings_mismatches(
            historical,
            mod.swim_bout_recipe_arguments(exponential_tau_s=0.25),
        )
        == []
    )


def test_missing_or_stale_recorded_fields_are_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = mod.swim_bout_recipe_arguments()
    attrs = _write_run(tmp_path, monkeypatch, arguments)

    missing_field = copy.deepcopy(attrs)
    del missing_field["parameters"]["exponential_source_level"]
    assert mod.swim_bout_recorded_settings_mismatches(missing_field, arguments) == [
        "parameters.exponential_source_level is missing (expected 'speed_filtered')"
    ]

    missing_parameters = copy.deepcopy(attrs)
    del missing_parameters["parameters"]
    assert mod.swim_bout_recorded_settings_mismatches(
        missing_parameters, arguments
    ) == ["parameters record is missing"]

    missing_contract = copy.deepcopy(attrs)
    del missing_contract["swim_bout_algorithm_contract"]
    assert mod.swim_bout_recorded_settings_mismatches(missing_contract, arguments) == [
        "swim_bout_algorithm_contract is missing"
    ]

    missing_digest = copy.deepcopy(attrs)
    del missing_digest["swim_bout_algorithm_contract_sha256"]
    assert mod.swim_bout_recorded_settings_mismatches(missing_digest, arguments) == [
        "swim_bout_algorithm_contract_sha256 is missing"
    ]

    edited_contract = copy.deepcopy(attrs)
    edited_contract["swim_bout_algorithm_contract"]["active_detection"][
        "peak_parameters"
    ]["minimum_prominence_mm_s"] = 1.0
    assert mod.swim_bout_recorded_settings_mismatches(edited_contract, arguments) == [
        "swim_bout_algorithm_contract_sha256 does not match the stored contract",
        "swim_bout_algorithm_contract.active_detection.peak_parameters."
        "minimum_prominence_mm_s is 1.0 (expected 4.0)",
    ]

    stale_contract_path = copy.deepcopy(attrs)
    del stale_contract_path["swim_bout_algorithm_contract"]["boundaries"]
    assert (
        "swim_bout_algorithm_contract.boundaries.minimum_bout_duration_s is "
        "missing (expected 0.05)"
    ) in mod.swim_bout_recorded_settings_mismatches(stale_contract_path, arguments)


def test_recorded_setting_comparison_is_type_strict() -> None:
    same = mod._same_recorded_setting  # noqa: SLF001

    assert same(4, 4.0)
    assert same(0.025, 0.025)
    assert not same(0.25, 0.025)
    assert not same(True, 1.0)
    assert not same("4.0", 4.0)
    assert not same(0, False)
    assert same(False, False)
    assert same(None, None)
    assert not same(0.0, None)
    assert not same(float("nan"), 4.0)


# --- peak_event refuses gap-merge arguments it would otherwise ignore --------


@pytest.mark.parametrize(
    ("gap_arguments", "named"),
    [
        ({"min_gap_duration_s": 0.1}, "--min-gap-duration"),
        ({"min_gap_duration_s": 0.0}, "--min-gap-duration"),
        ({"min_gap_frames": 3}, "--min-gap-frames"),
        ({"gap_merge_policy": "sampled_frame_gap"}, "--gap-merge-policy"),
        ({"gap_merge_policy": "interpolated_core_gap"}, "--gap-merge-policy"),
    ],
)
def test_peak_event_writer_refuses_supplied_gap_merge_arguments(
    tmp_path: Path,
    gap_arguments: dict[str, object],
    named: str,
) -> None:
    missing_archive = tmp_path / "never_opened_analysis.zarr"

    with pytest.raises(ValueError, match="never merges bouts across gaps") as error:
        mod.detect_and_save_bouts(
            zarr_path=missing_archive,
            run_name="bouts",
            method="peak_event",
            **gap_arguments,
        )

    assert named in str(error.value)
    assert not missing_archive.exists()


@pytest.mark.parametrize(
    "gap_argv",
    [
        ("--min-gap-duration", "0.1"),
        ("--min-gap-frames", "6"),
        ("--gap-merge-policy", "sampled_frame_gap"),
        ("--min-gap-duration", "0.1", "--gap-merge-policy", "sampled_frame_gap"),
    ],
)
def test_peak_event_cli_refuses_supplied_gap_merge_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gap_argv: tuple[str, ...],
) -> None:
    zarr_path = _make_track_kinematics_archive(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="never merges bouts across gaps"):
        mod.main(
            [
                str(zarr_path),
                "--run-name",
                "bouts",
                "--track-kinematics-run",
                "tk_1",
                *mod.swim_bout_recipe_arguments(),
                *gap_argv,
            ]
        )

    root = zarr.open_group(str(zarr_path), mode="r")
    assert "swim_bout_runs" not in root["analysis"]


def test_recorded_settings_refuse_arguments_the_writer_would_refuse() -> None:
    with pytest.raises(ValueError, match="never merges bouts across gaps"):
        mod.swim_bout_recorded_settings_for_arguments(
            (*mod.swim_bout_recipe_arguments(), "--min-gap-duration", "0.1")
        )


def test_cli_passes_unsupplied_gap_merge_arguments_as_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    zarr_path = tmp_path / "recording_analysis.zarr"
    zarr_path.mkdir()
    monkeypatch.setattr(
        mod,
        "detect_and_save_bouts",
        lambda **kwargs: captured.update(kwargs) or "bouts",
    )

    assert mod.main([str(zarr_path)]) == 0

    assert captured["method"] == "peak_event"
    assert captured["min_gap_duration_s"] is None
    assert captured["min_gap_frames"] is None
    assert captured["gap_merge_policy"] is None


def test_default_peak_event_run_still_records_inactive_gap_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting the arguments records exactly what passing 0.1 used to record."""

    attrs = _write_run(tmp_path, monkeypatch, mod.swim_bout_recipe_arguments())

    for record in (attrs, attrs["parameters"], attrs["provenance"]["parameters"]):
        assert record["min_gap_duration_s"] == 0.1
        assert record["min_gap_frames"] is None
        assert record["resolved_min_gap_frames"] == 10
        assert record["gap_merge_policy"] == "sampled_frame_gap"
        assert record["gap_merge_policy_active"] is False
        assert record["gap_merge_min_gap_duration_s"] == 0.1
    assert (
        attrs["swim_bout_algorithm_contract"]["active_detection"]["gap_merge"]
        == "not_applied"
    )


@pytest.mark.parametrize("method", ["threshold", "peak"])
def test_gap_merging_methods_keep_their_defaults_and_explicit_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    defaulted = _write_run(
        tmp_path / "defaulted",
        monkeypatch,
        ("--method", method, "--default-level", "filtered"),
    )
    explicit = _write_run(
        tmp_path / "explicit",
        monkeypatch,
        (
            "--method",
            method,
            "--default-level",
            "filtered",
            "--min-gap-duration",
            "0.03",
            "--gap-merge-policy",
            "sampled_frame_gap",
        ),
    )

    assert defaulted["parameters"]["min_gap_duration_s"] == 0.1
    assert defaulted["parameters"]["gap_merge_policy"] == "sampled_frame_gap"
    assert defaulted["parameters"]["gap_merge_policy_active"] is True
    assert explicit["parameters"]["min_gap_duration_s"] == 0.03
    assert explicit["parameters"]["resolved_min_gap_frames"] == 3
    assert explicit["parameters"]["gap_merge_policy_active"] is True


def test_historical_peak_event_gap_values_do_not_affect_the_settings_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older runs recorded whatever gap value the caller passed; it was never applied."""

    arguments = mod.swim_bout_recipe_arguments()
    historical = _write_run(tmp_path, monkeypatch, arguments)
    historical["min_gap_duration_s"] = 0.3
    historical["parameters"]["min_gap_duration_s"] = 0.3
    historical["parameters"]["resolved_min_gap_frames"] = 30

    assert mod.swim_bout_recorded_settings_mismatches(historical, arguments) == []
