"""The bout writer's ``megabouts_trajectory`` method: one named recipe, one run."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.analysis import detect_bouts_multi_level as mod
from fisheye.analysis import megabouts_bout_segmentation as megabouts_mod
from fisheye.analysis.bout_segmentation_recipes import (
    MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1,
    MEGABOUTS_TRAJECTORY_RECIPE_V1,
    SPEED_PEAK_EVENT_RECIPE_ID,
    bout_segmentation_recipe_identity,
)
from fisheye.analysis.swim_bout_io import (
    SwimBoutIOError,
    list_swim_bout_run_versions,
    load_exact_selector_ineligible_swim_bout_tables,
    load_swim_bout_events,
    resolve_swim_bout_candidate,
)
from fisheye.analysis.swim_bout_schema import validate_swim_bout_array_manifest
from fisheye.analysis_workflows.materializers import swim_bouts as materializer
from fisheye.analysis.track_kinematics_io import (
    TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_ACTIVATED_V1,
)

RECIPE = MEGABOUTS_TRAJECTORY_RECIPE_V1
FPS = 100
# Unequal gaps: the writer's interval histogram needs a non-zero data range.
STARTS_S = (1.0, 2.3, 4.1)
TRACK_PATH = "analysis/track_kinematics_runs/offline/tk_1/tracks/id_0"


def _real_runtime() -> megabouts_mod.MegaboutsSegmentationRuntime:
    """The installed Megabouts (requirements-megabouts.txt).

    Megabouts is a declared dependency: without it these tests fail.  Set
    PALETTE_ALLOW_MISSING_MEGABOUTS=1 to skip them instead.  Whatever is
    imported must hash to the source the recipe names, or the run is refused.
    """

    try:
        return megabouts_mod.load_megabouts_segmentation_runtime(None)
    except RuntimeError as exc:
        if os.environ.get("PALETTE_ALLOW_MISSING_MEGABOUTS") == "1":
            pytest.skip(f"Megabouts is not importable here: {exc}")
        raise


def _swim_track(
    *,
    missing_rows: slice | None = None,
    with_heading: bool = True,
    glide_scales: tuple[float, float, float] = (1.0, 1.0, 1.0),
):
    """A fish at rest that makes three 150 ms glides with a left turn each.

    Positions are image millimetres (y down); the heading is Palette's (y up),
    so the fish moves along (cos h, -sin h).  ``glide_scales`` scales the speed
    and the turn of each glide.
    """

    n = 6 * FPS
    t = np.arange(n) / FPS
    speed = np.zeros(n)
    turn = np.zeros(n)
    for start, scale in zip(STARTS_S, glide_scales):
        inside = (t >= start) & (t < start + 0.15)
        phase = (t[inside] - start) / 0.15
        speed[inside] = scale * 20.0 * np.sin(np.pi * phase) ** 2
        turn[inside] = scale * 6.0 * np.sin(np.pi * phase) ** 2
    heading = np.cumsum(turn) / FPS
    step = speed / FPS
    positions_mm = np.column_stack(
        [10.0 + np.cumsum(step * np.cos(heading)), 10.0 + np.cumsum(-step * np.sin(heading))]
    )
    frames = np.arange(n, dtype=np.int64)
    keep = np.ones(n, dtype=bool)
    if missing_rows is not None:
        keep[missing_rows] = False
    frames, positions_mm, heading, speed = frames[keep], positions_mm[keep], heading[keep], speed[keep]
    path_mm = np.zeros(frames.size)
    path_mm[1:] = np.linalg.norm(np.diff(positions_mm, axis=0), axis=1)
    delta_seconds = np.zeros(frames.size)
    delta_seconds[1:] = np.diff(frames) / FPS
    transition_valid = np.zeros(frames.size, dtype=bool)
    transition_valid[1:] = np.diff(frames) == 1
    speeds = {
        "frames": frames,
        **{f"speed_{level}_mm": speed.astype(np.float32) for level in ("raw", "filtered", "smoothed", "averaged")},
        **{
            f"frame_path_distance_{level}_{unit}": (path_mm if unit == "mm" else path_mm / 0.1).astype(np.float32)
            for level in ("raw", "filtered", "smoothed")
            for unit in ("mm", "px")
        },
        "delta_seconds": delta_seconds.astype(np.float32),
        "transition_valid": transition_valid,
        "sample_valid": np.ones(frames.size, dtype=bool),
    }
    metadata = {
        "fps": float(FPS),
        "pixel_to_mm": 0.1,
        "n_frames": int(frames.size),
        "track_kinematics_run": "tk_1",
        "track_kinematics_scope": "offline",
        "track_kinematics_publication_profile_id": (
            TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_ACTIVATED_V1
        ),
        "source_track_path": TRACK_PATH,
        "track_id": 0,
        "positions_mm": positions_mm,
        "positions_px": positions_mm / 0.1,
        "source_array_paths": {
            "frame_indices": f"{TRACK_PATH}/frame_indices",
            "source_acquisition_frame_index": f"{TRACK_PATH}/source_acquisition_frame_index",
            "positions_mm": f"{TRACK_PATH}/positions_mm",
            "sample_valid": f"{TRACK_PATH}/sample_valid",
        },
        "source_frame_indices_dtype": "int64",
        "source_frame_indices_shape": [int(frames.size)],
        "track_motion_authority": {
            "schema_id": "palette.track_motion_read_authority",
            "schema_version": 1,
            "motion_manifest_sha256": "a" * 64,
        },
    }
    if with_heading:
        metadata["megabouts_heading_sources"] = {
            "heading_radians": heading.astype(np.float32),
            "smoothed_heading_radians": heading.astype(np.float32),
        }
    return speeds, metadata


def _archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **track_kwargs) -> Path:
    zarr_path = tmp_path / "recording_analysis.zarr"
    root = zarr.open_group(str(zarr_path), mode="w")
    root.create_group("analysis")
    speeds, metadata = _swim_track(**track_kwargs)
    # The frame axis a published run is validated against.
    track = root.create_group(TRACK_PATH)
    for name in ("frame_indices", "source_acquisition_frame_index"):
        track.create_array(name, data=np.asarray(speeds["frames"], dtype=np.int64))

    def _load(_zarr_path, _run_name, track_id=0, **_kwargs):
        return {key: np.array(value) for key, value in speeds.items()}, dict(metadata)

    monkeypatch.setattr(mod, "_load_track_kinematics_track_speeds", _load)
    return zarr_path


def _write(zarr_path: Path, runtime, **kwargs) -> zarr.Group:
    mod.detect_and_save_bouts(
        zarr_path,
        "megabouts_bouts",
        track_kinematics_run="tk_1",
        method="megabouts_trajectory",
        min_gap_duration_s=None,
        megabouts_runtime=runtime,
        **kwargs,
    )
    return zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs/megabouts_bouts"]


def test_megabouts_run_names_its_recipe_and_fills_the_common_bout_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    run = _write(zarr_path, runtime)
    attrs = json.loads(json.dumps(dict(run.attrs)))

    # The run names the recipe, its whole record and where Megabouts came from.
    assert attrs["method"] == attrs["detection_method"] == "megabouts_trajectory"
    assert attrs["bout_segmentation_recipe"] == bout_segmentation_recipe_identity(RECIPE)
    assert attrs["megabouts_execution"] == runtime.execution_record()
    assert attrs["megabouts_trajectory_source"]["heading_source"] == "heading_radians"
    assert attrs["megabouts_trajectory_source"]["heading_path"] == f"{TRACK_PATH}/heading_radians"
    assert attrs["parameters"]["bout_segmentation_recipe_id"] == RECIPE.recipe_id
    assert attrs["parameters"]["bout_segmentation_recipe_sha256"] == RECIPE.digest
    assert attrs["parameters"]["megabouts_resolved_frames"] == RECIPE.resolved_frames(FPS)
    assert attrs["gap_merge_policy_active"] is False
    contract = attrs["swim_bout_algorithm_contract"]
    assert contract["active_detection_method"] == "megabouts_trajectory"
    assert contract["active_detection"]["bout_segmentation_recipe"]["recipe_id"] == RECIPE.recipe_id
    assert "same intervals" in contract["detection_scope"]
    summary = attrs["megabouts_segmentation_summary"]
    assert summary["n_megabouts_segments"] == summary["n_segments_written"] == 3
    assert summary["n_segments_without_track_rows"] == 0

    # The exact array manifest accepts the run and names the optional arrays.
    assert validate_swim_bout_array_manifest(run) == ()
    assert attrs["array_schema_manifest"]["payload"]["enabled_optional_bundles"] == [
        "megabouts_trajectory_segmentation"
    ]

    # One table, five speed levels, the same three intervals in each.
    bouts = run["tables/bouts"]
    signal_id = bouts["signal_id"][:]
    start = bouts["start_frame"][:]
    end = bouts["end_frame"][:]
    assert sorted(np.unique(signal_id).tolist()) == [0, 1, 2, 3, 4]
    reference = (start[signal_id == 0], end[signal_id == 0])
    assert reference[0].shape == (3,)
    for signal in range(5):
        np.testing.assert_array_equal(start[signal_id == signal], reference[0])
        np.testing.assert_array_equal(end[signal_id == signal], reference[1])
        np.testing.assert_array_equal(bouts["bout_id"][:][signal_id == signal], [1, 2, 3])
    for start_s, first, last in zip(STARTS_S, *reference):
        assert first <= int((start_s + 0.075) * FPS) <= last
    # Speed-peak fields are empty, as for every method without peak events.
    assert (bouts["peak_frame"][:] == -1).all()
    assert np.isnan(bouts["peak_time_s"][:]).all()
    assert run["tables/peak_events"]["bout_id"].shape == (0,)
    # Interval metrics are measured, not copied.
    assert (bouts["net_displacement_mm"][:] > 0.5).all()
    assert not bouts["gap_censored"][:].any()

    segments = run["megabouts_segments"]
    np.testing.assert_array_equal(segments["bout_id"][:], [1, 2, 3])
    np.testing.assert_array_equal(segments["onset_frame"][:], reference[0])
    np.testing.assert_array_equal(segments["offset_frame"][:], reference[1])
    peak = segments["peak_frame"][:]
    assert ((reference[0] <= peak) & (peak <= reference[1])).all()
    assert not segments["touches_untracked_input"][:].any()
    activity = run["signals/megabouts_kinematic_activity"][:]
    assert activity.dtype == np.float32 and activity.shape == (6 * FPS,)
    np.testing.assert_allclose(segments["peak_kinematic_activity"][:], activity[peak], rtol=1e-6)

    # Sound against its own frame axis, and never the selected run.
    assert megabouts_mod.megabouts_stored_run_errors(run, frame_axis=np.arange(6 * FPS)) == []
    assert attrs["stage_selector_eligible"] is False
    root = zarr.open_group(str(zarr_path), mode="r")
    assert "latest" not in root["analysis/swim_bout_runs"].attrs
    assert "latest_complete" not in root["analysis/swim_bout_runs"].attrs
    # As written, the maintained reader will not hand it out, even by name:
    # nothing selects a Megabouts run until a consumer can ask for one.
    with pytest.raises(SwimBoutIOError, match="not selector-eligible"):
        resolve_swim_bout_candidate(root, run_name="megabouts_bouts")
    # The stored grammar itself is one the maintained reader reads: with the
    # eligibility marker flipped in this throwaway store, it loads by name.
    zarr.open_group(str(zarr_path), mode="a")["analysis/swim_bout_runs/megabouts_bouts"].attrs[
        "stage_selector_eligible"
    ] = True
    root = zarr.open_group(str(zarr_path), mode="r")
    candidate = resolve_swim_bout_candidate(root, run_name="megabouts_bouts")
    signal = next(s for s in candidate.signals if s.signal_id == candidate.default_signal_id)
    events = load_swim_bout_events(root, candidate=candidate, signal=signal)
    np.testing.assert_array_equal(np.asarray(events.bouts)["start_frame"], reference[0])


def test_a_small_glide_is_written_only_under_the_lowered_prominence_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    lowered = MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1
    # The second glide peaks at 3 mm/s; its kinematic activity peaks near 0.24,
    # between the two recipes' minimum prominences.
    scales = (1.0, 0.15, 1.0)

    def _run(folder: str, **kwargs) -> zarr.Group:
        target = tmp_path / folder
        target.mkdir()
        return _write(_archive(target, monkeypatch, glide_scales=scales), runtime, **kwargs)

    default_run = _run("default")
    lowered_run = _run("lowered", bout_segmentation_recipe_id=lowered.recipe_id)

    # No recipe named: v1, and the small glide is left out.
    assert default_run.attrs["bout_segmentation_recipe"] == bout_segmentation_recipe_identity(RECIPE)
    assert default_run["megabouts_segments/bout_id"][:].tolist() == [1, 2]
    # Named: the run records the lowered recipe whole and keeps all three.
    attrs = json.loads(json.dumps(dict(lowered_run.attrs)))
    assert attrs["bout_segmentation_recipe"] == bout_segmentation_recipe_identity(lowered)
    assert attrs["parameters"]["bout_segmentation_recipe_id"] == lowered.recipe_id
    assert attrs["parameters"]["bout_segmentation_recipe_sha256"] == lowered.digest
    assert attrs["bout_segmentation_recipe"]["record"]["segmentation"]["peak_prominence"] == 0.1
    assert lowered_run["megabouts_segments/bout_id"][:].tolist() == [1, 2, 3]
    assert validate_swim_bout_array_manifest(lowered_run) == ()

    small_peak = lowered_run["megabouts_segments/peak_kinematic_activity"][:][1]
    assert lowered.peak_prominence < small_peak < RECIPE.peak_prominence
    # The two large glides get the same intervals under either recipe.
    for name in ("onset_frame", "offset_frame"):
        np.testing.assert_array_equal(
            default_run[f"megabouts_segments/{name}"][:],
            lowered_run[f"megabouts_segments/{name}"][:][[0, 2]],
        )
    # Activity itself does not depend on the recipe's prominence.
    np.testing.assert_array_equal(
        default_run["signals/megabouts_kinematic_activity"][:],
        lowered_run["signals/megabouts_kinematic_activity"][:],
    )


def test_direct_writer_leaves_the_selected_run_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    parent = zarr.open_group(str(zarr_path), mode="a")["analysis"].require_group("swim_bout_runs")
    selectors = {"latest": "speed_bouts", "latest_complete": "speed_bouts"}
    parent.attrs.update(selectors)
    run = _write(zarr_path, runtime)
    assert run.attrs["palette_run_completion_status"] == "complete"
    assert run.attrs["stage_selector_eligible"] is False
    parent = zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs"]
    assert {name: parent.attrs[name] for name in selectors} == selectors
    assert "latest_pending" not in parent.attrs or parent.attrs["latest_pending"] is None


def test_a_megabouts_run_is_listed_with_its_recipe_and_read_as_a_named_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    lowered = MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1
    zarr_path = _archive(tmp_path, monkeypatch)
    assert list_swim_bout_run_versions(zarr_path) == []
    _write(zarr_path, runtime)
    mod.detect_and_save_bouts(
        zarr_path, "megabouts_lowered", track_kinematics_run="tk_1", method="megabouts_trajectory",
        min_gap_duration_s=None, megabouts_runtime=runtime,
        bout_segmentation_recipe_id=lowered.recipe_id,
    )
    # A speed-peak run on the same track: the writer selects it, as before.
    mod.detect_and_save_bouts(zarr_path, "speed_bouts", track_kinematics_run="tk_1", method="peak_event")
    root = zarr.open_group(str(zarr_path), mode="r")

    versions = list_swim_bout_run_versions(zarr_path)
    assert [(v.run_name, v.detection_method, v.bout_segmentation_recipe_id) for v in versions] == [
        ("speed_bouts", "peak_event", None),
        ("megabouts_bouts", "megabouts_trajectory", RECIPE.recipe_id),
        ("megabouts_lowered", "megabouts_trajectory", lowered.recipe_id),
    ]
    assert [(v.is_selected, v.selector_eligible, v.complete) for v in versions] == [
        (True, True, True),
        (False, False, True),
        (False, False, True),
    ]
    assert versions[1].bout_segmentation_recipe_sha256 == RECIPE.digest
    assert versions[2].bout_segmentation_recipe_sha256 == lowered.digest
    assert {v.source_track_kinematics_run for v in versions} == {"tk_1"}
    assert {(v.schema_version, v.layout, v.track_id) for v in versions} == {(8, "compact_tabular_v2", 0)}
    # Ordinary readers still get the speed-peak run.
    assert resolve_swim_bout_candidate(root).run_name == "speed_bouts"

    # The candidate reader hands out a Megabouts run by its exact name only
    # to a caller that names the method: its speed-peak fields are empty.
    with pytest.raises(SwimBoutIOError, match="was made by detection method 'megabouts_trajectory'"):
        load_exact_selector_ineligible_swim_bout_tables(root, run_name="megabouts_bouts")
    tables = load_exact_selector_ineligible_swim_bout_tables(
        root, run_name="megabouts_bouts", accepted_detection_methods=("megabouts_trajectory",)
    )
    assert tables.run_name == "megabouts_bouts"
    np.testing.assert_array_equal(
        np.asarray(tables.bouts)["start_frame"],
        root["analysis/swim_bout_runs/megabouts_bouts/megabouts_segments/onset_frame"][:],
    )
    assert np.asarray(tables.peak_events).shape == (0,)
    with pytest.raises(SwimBoutIOError):
        load_exact_selector_ineligible_swim_bout_tables(root, run_name="speed_bouts")

    # A consolidated view can be a generation old; the listing never uses one.
    zarr.consolidate_metadata(str(zarr_path))
    mod.detect_and_save_bouts(
        zarr_path, "megabouts_after_consolidation", track_kinematics_run="tk_1",
        method="megabouts_trajectory", min_gap_duration_s=None, megabouts_runtime=runtime,
    )
    stale = zarr.open_group(str(zarr_path), mode="r", use_consolidated=True)
    assert "megabouts_after_consolidation" not in stale["analysis/swim_bout_runs"]
    assert [v.run_name for v in list_swim_bout_run_versions(zarr_path)] == [
        "speed_bouts", "megabouts_after_consolidation", "megabouts_bouts", "megabouts_lowered",
    ]
    with pytest.raises(TypeError, match="takes the archive path"):
        list_swim_bout_run_versions(stale)  # type: ignore[arg-type]


def test_megabouts_overwrite_never_replaces_a_selected_run_or_a_run_of_another_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    mod.detect_and_save_bouts(zarr_path, "speed", track_kinematics_run="tk_1", method="peak_event")
    before = zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs"]
    selectors = {name: before.attrs[name] for name in ("latest", "latest_complete")}
    assert selectors == {"latest": "speed", "latest_complete": "speed"}

    def _megabouts(run_name: str) -> None:
        mod.detect_and_save_bouts(
            zarr_path, run_name, track_kinematics_run="tk_1", method="megabouts_trajectory",
            min_gap_duration_s=None, megabouts_runtime=runtime, overwrite=True,
        )

    with pytest.raises(ValueError, match="named by the parent selector"):
        _megabouts("speed")
    # Not selected any more, but still a run of another method.
    parent = zarr.open_group(str(zarr_path), mode="a")["analysis/swim_bout_runs"]
    parent.attrs.update({"latest": "other", "latest_complete": "other"})
    with pytest.raises(ValueError, match="a 'peak_event' run"):
        _megabouts("speed")
    parent.attrs.update(selectors)
    after = zarr.open_group(str(zarr_path), mode="r")
    assert after["analysis/swim_bout_runs/speed"].attrs["method"] == "peak_event"
    assert resolve_swim_bout_candidate(after).run_name == "speed"
    # Its own earlier Megabouts run it may replace.
    _megabouts("megabouts_bouts")
    _megabouts("megabouts_bouts")
    final = zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs"]
    assert {name: final.attrs[name] for name in selectors} == selectors
    assert final["megabouts_bouts"].attrs["palette_run_completion_status"] == "complete"


def test_cli_writes_the_same_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    arguments = [
        str(zarr_path),
        "--run-name",
        "megabouts_bouts",
        "--track-kinematics-run",
        "tk_1",
        "--method",
        "megabouts_trajectory",
        "--bout-segmentation-recipe-id",
        RECIPE.recipe_id,
    ]
    if runtime.source_repo is not None:
        arguments += ["--megabouts-repo", runtime.source_repo]
    assert mod.main(arguments) == 0
    run = zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs/megabouts_bouts"]
    assert run.attrs["bout_segmentation_recipe"]["recipe_sha256"] == RECIPE.digest
    assert run["megabouts_segments/bout_id"].shape == (3,)


def test_missing_track_rows_are_missing_samples_and_flag_their_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    # Four frames inside the second glide have no track row.
    zarr_path = _archive(tmp_path, monkeypatch, missing_rows=slice(235, 239))
    run = _write(zarr_path, runtime)
    segments = run["megabouts_segments"]
    assert segments["touches_untracked_input"][:].tolist() == [False, True, False]
    assert segments["touches_no_tracking"][:].tolist() == [False, False, False]
    bouts = run["tables/bouts"]
    default = bouts["signal_id"][:] == run.attrs["default_signal_id"]
    # Palette's own gap flag agrees: the second bout spans an invalid transition.
    assert bouts["gap_censored"][:][default].tolist() == [False, True, False]
    assert run.attrs["megabouts_segmentation_summary"]["n_track_rows"] == 6 * FPS - 4
    assert run["signals/megabouts_kinematic_activity"].shape == (6 * FPS - 4,)
    assert validate_swim_bout_array_manifest(run) == ()


def test_unusable_megabouts_requests_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr_path = _archive(tmp_path, monkeypatch)
    sentinel = object()  # never reached: every request below is refused first

    with pytest.raises(ValueError, match="not a Megabouts trajectory recipe"):
        _write(zarr_path, sentinel, bout_segmentation_recipe_id=SPEED_PEAK_EVENT_RECIPE_ID)
    with pytest.raises(ValueError, match="Unknown bout-segmentation recipe"):
        _write(zarr_path, sentinel, bout_segmentation_recipe_id="megabouts_trajectory_segmentation.v9")
    with pytest.raises(ValueError, match="megabouts_heading_source"):
        _write(zarr_path, sentinel, megabouts_heading_source="heading_degrees")
    with pytest.raises(ValueError, match="compact_v2 layout only"):
        _write(zarr_path, sentinel, layout=mod.SWIM_BOUT_LAYOUT_HIERARCHICAL_V1)
    with pytest.raises(ValueError, match="never merges bouts across gaps"):
        mod.detect_and_save_bouts(
            zarr_path, "x", track_kinematics_run="tk_1", method="megabouts_trajectory",
            min_gap_duration_s=0.1, megabouts_runtime=sentinel,
        )
    with pytest.raises(ValueError, match="applies to method 'megabouts_trajectory' only"):
        mod.detect_and_save_bouts(
            zarr_path, "x", track_kinematics_run="tk_1", method="peak_event",
            min_gap_duration_s=None, bout_segmentation_recipe_id=RECIPE.recipe_id,
        )
    assert "analysis/swim_bout_runs" not in zarr.open_group(str(zarr_path), mode="r")


def test_a_track_without_heading_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr_path = _archive(tmp_path, monkeypatch, with_heading=False)
    with pytest.raises(ValueError, match="does not provide them"):
        _write(zarr_path, object())
    assert "analysis/swim_bout_runs" not in zarr.open_group(str(zarr_path), mode="r")


def _materialize(zarr_path: Path, scratch: Path, runtime, recipe_id: str, **kwargs) -> dict:
    writer_arguments = [
        "--track-kinematics-run", "tk_1", "--track-id", "0",
        "--method", "megabouts_trajectory", "--bout-segmentation-recipe-id", recipe_id,
    ]
    if runtime.source_repo is not None:
        writer_arguments += ["--megabouts-repo", runtime.source_repo]
    return materializer.materialize_swim_bouts(
        zarr_path, scratch_root=scratch, run_name="megabouts_canary",
        writer_arguments=writer_arguments, copy_backend="python", apply=True, **kwargs,
    )


def test_workflow_materializer_publishes_a_megabouts_run_beside_the_selected_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    lowered = MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1
    zarr_path = _archive(tmp_path, monkeypatch, glide_scales=(1.0, 0.15, 1.0))
    parent = zarr.open_group(str(zarr_path), mode="a")["analysis"].require_group("swim_bout_runs")
    selectors = {"latest": "speed_bouts", "latest_complete": "speed_bouts"}
    parent.attrs.update(selectors)

    result = _materialize(
        zarr_path, tmp_path / "scratch", runtime, lowered.recipe_id, promote=False
    )

    assert result["status"] == "complete"
    validation = result["local_materialization"]["local_validation"]
    assert validation["valid"] is True and validation["errors"] == []
    assert validation["bout_segmentation_recipe_id"] == lowered.recipe_id
    assert result["publish"]["selector_eligible"] is False
    # Published complete, selector-ineligible, and the selected run is still selected.
    published_parent = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)[
        "analysis/swim_bout_runs"
    ]
    assert {name: published_parent.attrs[name] for name in selectors} == selectors
    run = published_parent["megabouts_canary"]
    assert run.attrs["palette_run_completion_status"] == "complete"
    assert run.attrs["stage_selector_eligible"] is False
    assert run.attrs["bout_segmentation_recipe"]["recipe_sha256"] == lowered.digest
    assert run["megabouts_segments/bout_id"][:].tolist() == [1, 2, 3]
    assert megabouts_mod.megabouts_stored_run_errors(run) == []
    assert validate_swim_bout_array_manifest(run) == ()
    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize(
    "method_arguments",
    [
        ["--method", "megabouts_trajectory"],
        ["--method=megabouts_trajectory"],
        # Abbreviations the writer's parser accepts.
        ["--meth", "megabouts_trajectory"],
        ["--met=megabouts_trajectory"],
    ],
)
def test_workflow_materializer_never_promotes_a_megabouts_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method_arguments: list[str]
) -> None:
    zarr_path = _archive(tmp_path, monkeypatch)
    parent = zarr.open_group(str(zarr_path), mode="a")["analysis"].require_group("swim_bout_runs")
    selectors = {"latest": "speed_bouts", "latest_complete": "speed_bouts"}
    parent.attrs.update(selectors)
    scratch = tmp_path / "scratch"
    writer_arguments = ["--track-kinematics-run", "tk_1", *method_arguments]

    # The materializer's default is to promote: refused before anything runs,
    # as a plan, as an applied call and from the command line.
    for apply in (False, True):
        with pytest.raises(ValueError, match="cannot become the selected run"):
            materializer.materialize_swim_bouts(
                zarr_path, scratch_root=scratch, run_name="megabouts_default",
                writer_arguments=writer_arguments, copy_backend="python", apply=apply,
            )
    with pytest.raises(ValueError, match="cannot become the selected run"):
        materializer.main(
            [str(zarr_path), "--run-name", "megabouts_default_cli", "--scratch-root", str(scratch),
             "--copy-backend", "python", "--apply", "--", *writer_arguments]
        )
    assert not scratch.exists()
    after = zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs"]
    assert {name: after.attrs[name] for name in selectors} == selectors
    assert sorted(after.group_keys()) == []
    # Selector-ineligible, the same request is a valid plan.
    plan = materializer.materialize_swim_bouts(
        zarr_path, scratch_root=scratch, run_name="megabouts_canary",
        writer_arguments=writer_arguments, promote=False, apply=False,
    )
    assert plan["status"] == "planned" and plan["plan"]["selector_eligible"] is False


def test_workflow_materializer_refuses_promotion_of_a_megabouts_run_however_it_was_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    real_main = mod.main

    # The writer arguments do not say Megabouts, but the run that comes back is one.
    def _megabouts_anyway(argv) -> int:
        extra = ["--method", "megabouts_trajectory"]
        if runtime.source_repo is not None:
            extra += ["--megabouts-repo", runtime.source_repo]
        return real_main([*argv, *extra])

    monkeypatch.setattr(materializer.bout_writer, "main", _megabouts_anyway)
    with pytest.raises(RuntimeError, match="cannot become the selected run"):
        materializer.materialize_swim_bouts(
            zarr_path, scratch_root=tmp_path / "scratch", run_name="megabouts_canary",
            writer_arguments=["--track-kinematics-run", "tk_1"], copy_backend="python", apply=True,
        )
    assert "analysis/swim_bout_runs" not in zarr.open_group(str(zarr_path), mode="r")


def test_workflow_materializer_refuses_megabouts_arrays_in_a_run_of_another_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    real_main = mod.main

    def _relabelling_main(argv) -> int:
        code = real_main(argv)
        output = Path(argv[argv.index("--output-zarr-path") + 1])
        run = zarr.open_group(str(output), mode="a")["analysis/swim_bout_runs/megabouts_canary"]
        run.attrs.update({"method": "peak_event", "detection_method": "peak_event"})
        return code

    monkeypatch.setattr(materializer.bout_writer, "main", _relabelling_main)
    with pytest.raises(RuntimeError, match="carries Megabouts arrays or attributes"):
        _materialize(zarr_path, tmp_path / "scratch", runtime, RECIPE.recipe_id, promote=False)
    assert "analysis/swim_bout_runs" not in zarr.open_group(str(zarr_path), mode="r")


def test_workflow_materializer_refuses_a_megabouts_run_whose_recipe_is_not_the_registered_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    real_main = mod.main

    def _tampering_main(argv) -> int:
        code = real_main(argv)
        output = Path(argv[argv.index("--output-zarr-path") + 1])
        run = zarr.open_group(str(output), mode="a")["analysis/swim_bout_runs/megabouts_canary"]
        identity = json.loads(json.dumps(run.attrs["bout_segmentation_recipe"]))
        identity["record"]["segmentation"]["peak_prominence"] = 0.05
        run.attrs["bout_segmentation_recipe"] = identity
        return code

    monkeypatch.setattr(materializer.bout_writer, "main", _tampering_main)
    with pytest.raises(RuntimeError, match="differs from the registered recipe"):
        _materialize(zarr_path, tmp_path / "scratch", runtime, RECIPE.recipe_id, promote=False)
    assert "analysis/swim_bout_runs" not in zarr.open_group(str(zarr_path), mode="r")


def test_stored_megabouts_run_validator_names_each_defect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    _write(zarr_path, runtime)
    run = zarr.open_group(str(zarr_path), mode="a")["analysis/swim_bout_runs/megabouts_bouts"]
    assert megabouts_mod.megabouts_stored_run_errors(run) == []
    sound = json.loads(json.dumps(dict(run.attrs)))

    axis = np.arange(6 * FPS)

    def _errors() -> str:
        return " | ".join(megabouts_mod.megabouts_stored_run_errors(run, frame_axis=axis))

    def _errors_with(**changes: object) -> str:
        run.attrs.update(changes)
        try:
            return _errors()
        finally:
            run.attrs.update({name: sound[name] for name in changes})

    def _errors_with_array(path: str, values: np.ndarray) -> str:
        array = run[path]
        original = array[:]
        array[:] = values.astype(original.dtype)
        try:
            return _errors()
        finally:
            array[:] = original

    assert _errors() == ""

    identity = sound["bout_segmentation_recipe"]
    assert "does not name a registered Megabouts" in _errors_with(
        bout_segmentation_recipe={**identity, "recipe_id": "megabouts_trajectory_segmentation.v9"}
    )
    assert "does not name a registered Megabouts" in _errors_with(
        bout_segmentation_recipe={**identity, "recipe_id": SPEED_PEAK_EVENT_RECIPE_ID}
    )
    # The registered id with another recipe's digest, or with an edited record.
    lowered = bout_segmentation_recipe_identity(MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1)
    assert "differs from the registered recipe" in _errors_with(
        bout_segmentation_recipe={**identity, "recipe_sha256": lowered["recipe_sha256"]}
    )
    assert "differs from the registered recipe" in _errors_with(
        bout_segmentation_recipe={**identity, "record": lowered["record"]}
    )
    assert "parameters.bout_segmentation_recipe_id disagrees" in _errors_with(
        parameters={**sound["parameters"], "bout_segmentation_recipe_id": lowered["recipe_id"]}
    )
    assert "megabouts_execution" in _errors_with(megabouts_execution={})
    execution = sound["megabouts_execution"]
    assert "names Megabouts '0.3.0'" in _errors_with(
        megabouts_execution={**execution, "megabouts_package_version": "0.3.0"}
    )
    assert "source digest is not the one recipe" in _errors_with(
        megabouts_execution={**execution, "megabouts_source_sha256": "0" * 64}
    )
    assert "per-file hashes do not hash to its source digest" in _errors_with(
        megabouts_execution={
            **execution,
            "megabouts_source_file_sha256": {
                name: "junk" for name in execution["megabouts_source_file_sha256"]
            },
        }
    )
    # A frame rate with consistent windows of its own, on a run at another rate.
    doubled = RECIPE.resolved_frames(2 * FPS)
    run.attrs.update(
        {
            "megabouts_segmentation_summary": {
                **sound["megabouts_segmentation_summary"], "fps": 2 * FPS, "resolved_frames": doubled,
            },
            "parameters": {**sound["parameters"], "megabouts_resolved_frames": doubled},
        }
    )
    assert megabouts_mod.megabouts_stored_run_errors(run, frame_axis=axis) == []
    assert "ran at 200 frames/s but the run's frame rate is 100.0" in " | ".join(
        megabouts_mod.megabouts_stored_run_errors(
            run, frame_axis=axis, authoritative_frame_rate=float(FPS)
        )
    )
    run.attrs.update(
        {name: sound[name] for name in ("megabouts_segmentation_summary", "parameters")}
    )
    assert megabouts_mod.megabouts_stored_run_errors(
        run, frame_axis=axis, authoritative_frame_rate=float(FPS)
    ) == []
    assert "parameters.megabouts_heading_source disagrees" in _errors_with(
        megabouts_trajectory_source={
            **sound["megabouts_trajectory_source"], "heading_source": "smoothed_heading_radians"
        }
    )
    summary = sound["megabouts_segmentation_summary"]
    # Another frame rate in the summary: the recorded windows are not that rate's.
    assert "frame windows are not those recipe" in _errors_with(
        megabouts_segmentation_summary={**summary, "fps": 30}
    )
    assert "no positive integer frame rate" in _errors_with(
        megabouts_segmentation_summary={**summary, "fps": 0}
    )
    assert "frame windows are not those recipe" in _errors_with(
        megabouts_segmentation_summary={
            **summary, "resolved_frames": {**summary["resolved_frames"], "limit_na_frames": 99}
        }
    )
    assert "heading_source" in _errors_with(
        megabouts_trajectory_source={**sound["megabouts_trajectory_source"], "heading_source": "x"}
    )
    assert "method is not" in _errors_with(method="peak_event")
    assert "n_segments_written disagrees" in _errors_with(
        megabouts_segmentation_summary={**sound["megabouts_segmentation_summary"], "n_segments_written": 2}
    )
    assert megabouts_mod.megabouts_stored_run_errors(run) == []

    # Arrays that no longer agree with the bout table, the signal or each other.
    onset = run["megabouts_segments/onset_frame"][:]
    offset = run["megabouts_segments/offset_frame"][:]
    peak = run["megabouts_segments/peak_frame"][:]
    activity = run["signals/megabouts_kinematic_activity"][:]
    assert "interval outside its Megabouts segment" in _errors_with_array(
        "megabouts_segments/onset_frame", onset + 5
    )
    # Widened outwards: still contains the table interval, but is no longer
    # the segment whose first and last rows the table holds.
    assert "not the first and last track row" in _errors_with_array(
        "megabouts_segments/onset_frame", onset - 100
    )
    assert "not the first and last track row" in _errors_with_array(
        "megabouts_segments/offset_frame", offset + 100
    )
    assert "peak lies outside its segment" in _errors_with_array(
        "megabouts_segments/peak_frame", offset + 1
    )
    assert "not the activity signal at its peak frame" in _errors_with_array(
        "megabouts_segments/peak_frame", onset
    )
    assert "not the activity signal at its peak frame" in _errors_with_array(
        "megabouts_segments/peak_kinematic_activity", np.full(3, 7.5)
    )
    assert "below the recipe's minimum peak prominence" in _errors_with_array(
        "megabouts_segments/peak_kinematic_activity", np.full(3, 0.01)
    )
    for emptied in (np.zeros_like(activity), np.full_like(activity, np.nan)):
        assert "no positive finite sample" in _errors_with_array(
            "signals/megabouts_kinematic_activity", emptied
        )
    assert "one sample per track row" in " | ".join(
        megabouts_mod.megabouts_stored_run_errors(run, frame_axis=axis[:-1])
    )
    assert _errors() == ""

    # A run of another method must not carry them at all.
    assert megabouts_mod.megabouts_arrays_without_method_errors(run) == []
    run.attrs.update({"method": "peak_event", "detection_method": "peak_event"})
    assert "method is 'peak_event'" in " | ".join(
        megabouts_mod.megabouts_arrays_without_method_errors(run)
    )
    run.attrs.update({"method": sound["method"], "detection_method": sound["detection_method"]})


def test_stored_run_validator_ties_the_untracked_flag_to_frames_without_a_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch, missing_rows=slice(235, 239))
    _write(zarr_path, runtime)
    run = zarr.open_group(str(zarr_path), mode="a")["analysis/swim_bout_runs/megabouts_bouts"]
    axis = np.delete(np.arange(6 * FPS), np.arange(235, 239))
    assert megabouts_mod.megabouts_stored_run_errors(run, frame_axis=axis) == []
    flag = run["megabouts_segments/touches_untracked_input"]
    assert flag[:].tolist() == [False, True, False]
    flag[:] = np.zeros(3, dtype=bool)
    assert "not flagged touches_untracked_input" in " | ".join(
        megabouts_mod.megabouts_stored_run_errors(run, frame_axis=axis)
    )
