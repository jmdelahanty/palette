"""Megabouts' trajectory segmentation run under a named recipe."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fisheye.analysis import megabouts_bout_segmentation as mod
from fisheye.analysis.bout_segmentation_recipes import (
    MEGABOUTS_TRAJECTORY_RECIPE_V1,
    MEGABOUTS_TRAJECTORY_SOURCE_FILES,
    SPEED_PEAK_EVENT_RECIPE_V1,
)

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

RECIPE = MEGABOUTS_TRAJECTORY_RECIPE_V1


def _frames(milliseconds: float, fps: int) -> int:
    return int(milliseconds / 1000 * fps)


class _FakePreprocessingConfig:
    def __init__(self, *, fps: int, **kwargs: float) -> None:
        self.fps = fps
        self.kwargs = dict(kwargs)
        self.limit_na = _frames(kwargs["limit_na_ms"], fps)
        robust = _frames(kwargs["robust_diff_filt_ms"], fps)
        self.robust_diff = max(robust + 1 if robust % 2 == 0 else robust, 3)
        self.lag_kinematic_activity = _frames(kwargs["lag_kinematic_activity_ms"], fps)


class _FakeSegmentationConfig:
    def __init__(self, *, fps: int, **kwargs: float) -> None:
        self.fps = fps
        self.kwargs = dict(kwargs)
        self.bout_duration = _frames(kwargs["bout_duration_ms"], fps)
        self.peak_prominence = kwargs["peak_prominence"]
        self.peak_percentage = kwargs["peak_percentage"]


def _fake_runtime(
    activity: np.ndarray,
    onset: list[int],
    offset: list[int],
    *,
    no_tracking: np.ndarray | None = None,
    seen: dict[str, object] | None = None,
) -> mod.MegaboutsSegmentationRuntime:
    seen = {} if seen is None else seen

    class _Preprocessing:
        def __init__(self, config: _FakePreprocessingConfig) -> None:
            seen["preprocessing_config"] = config

        def preprocess_traj_df(self, traj_df):
            seen["traj_df"] = traj_df.copy()
            missing = np.zeros(len(traj_df), dtype=bool) if no_tracking is None else no_tracking
            return SimpleNamespace(vigor=activity, no_tracking=missing)

    class _Segmentation:
        def __init__(self, config: _FakeSegmentationConfig) -> None:
            seen["segmentation_config"] = config

        def segment(self, kinematic_activity):
            seen["segmented"] = np.asarray(kinematic_activity)
            return SimpleNamespace(
                onset=np.asarray(onset, dtype=float), offset=np.asarray(offset, dtype=float)
            )

    return mod.MegaboutsSegmentationRuntime(
        traj_preprocessing_class=_Preprocessing,
        traj_preprocessing_config_class=_FakePreprocessingConfig,
        traj_segmentation_class=_Segmentation,
        traj_segmentation_config_class=_FakeSegmentationConfig,
        package_version=RECIPE.megabouts_version,
        package_path="/fake/megabouts/__init__.py",
        source_repo=None,
        git_commit=None,
        source_sha256=RECIPE.megabouts_source_sha256,
        source_file_sha256={},
    )


def _two_humps(n: int = 300) -> np.ndarray:
    activity = np.zeros(n)
    for centre in (80, 200):
        activity += 2.0 * np.exp(-0.5 * ((np.arange(n) - centre) / 6.0) ** 2)
    return activity


def test_recipe_values_reach_megabouts_and_its_indices_come_back_unchanged() -> None:
    seen: dict[str, object] = {}
    activity = _two_humps()
    runtime = _fake_runtime(activity, [70, 190], [95, 214], seen=seen)
    n = activity.shape[0]
    result = mod.segment_trajectory(
        np.linspace(0, 5, n), np.zeros(n), np.zeros(n), fps=100.0, recipe=RECIPE, runtime=runtime
    )

    assert seen["preprocessing_config"].fps == 100
    assert seen["preprocessing_config"].kwargs == RECIPE.preprocessing_config_kwargs()
    assert seen["segmentation_config"].kwargs == RECIPE.segmentation_config_kwargs()
    assert list(seen["traj_df"].columns) == ["x", "y", "yaw"]
    np.testing.assert_array_equal(seen["segmented"], activity)

    assert result.n_segments == 2 and result.fps == 100
    assert result.onset_sample.tolist() == [70, 190]
    assert result.offset_sample.tolist() == [95, 214]
    assert result.peak_sample.tolist() == [80, 200]
    assert result.onset_sample.dtype == np.int64
    assert result.touches_no_tracking.tolist() == [False, False]
    assert result.resolved_frames == RECIPE.resolved_frames(100)
    np.testing.assert_array_equal(result.kinematic_activity, activity)


def test_untracked_samples_are_nan_in_every_series_and_flag_their_segment() -> None:
    seen: dict[str, object] = {}
    activity = _two_humps()
    n = activity.shape[0]
    no_tracking = np.zeros(n, dtype=bool)
    no_tracking[195:199] = True
    x = np.linspace(0, 5, n)
    y = np.zeros(n)
    yaw = np.zeros(n)
    y[10] = np.nan  # only one series missing at this sample
    result = mod.segment_trajectory(
        x,
        y,
        yaw,
        fps=100,
        recipe=RECIPE,
        runtime=_fake_runtime(activity, [70, 190], [95, 214], no_tracking=no_tracking, seen=seen),
    )
    fed = seen["traj_df"]
    assert np.isnan(fed.loc[10, ["x", "y", "yaw"]].to_numpy(dtype=float)).all()
    assert np.isfinite(fed.drop(index=10).to_numpy(dtype=float)).all()
    assert result.touches_no_tracking.tolist() == [False, True]
    assert result.touches_untracked_input.tolist() == [False, False]
    np.testing.assert_array_equal(result.no_tracking, no_tracking)


def test_no_segments_is_a_valid_result() -> None:
    n = 200
    result = mod.segment_trajectory(
        np.zeros(n), np.zeros(n), np.zeros(n), fps=30, recipe=RECIPE,
        runtime=_fake_runtime(np.zeros(n), [], []),
    )
    assert result.n_segments == 0
    assert result.onset_sample.shape == result.peak_sample.shape == (0,)


@pytest.mark.parametrize(
    ("onset", "offset", "message"),
    [
        ([70], [95], "2 kinematic-activity peaks"),  # one peak has no segment
        ([70, 201], [95, 214], "does not contain its peak"),
        ([70, 190], [95, 300], "does not contain its peak"),  # runs past the series
        ([70, 190], [95], "unequal numbers"),
    ],
)
def test_segments_that_disagree_with_the_activity_peaks_are_refused(
    onset: list[int], offset: list[int], message: str
) -> None:
    activity = _two_humps()
    n = activity.shape[0]
    with pytest.raises(RuntimeError, match=message):
        mod.segment_trajectory(
            np.zeros(n), np.zeros(n), np.zeros(n), fps=100, recipe=RECIPE,
            runtime=_fake_runtime(activity, onset, offset),
        )


def test_a_megabouts_that_resolves_other_frame_windows_is_refused() -> None:
    activity = _two_humps()
    n = activity.shape[0]
    runtime = _fake_runtime(activity, [70, 190], [95, 214])

    class _OtherRounding(_FakeSegmentationConfig):
        def __init__(self, *, fps: int, **kwargs: float) -> None:
            super().__init__(fps=fps, **kwargs)
            self.bout_duration += 1

    runtime = dataclasses.replace(runtime, traj_segmentation_config_class=_OtherRounding)
    with pytest.raises(RuntimeError, match="resolves different frame windows"):
        mod.segment_trajectory(
            np.zeros(n), np.zeros(n), np.zeros(n), fps=100, recipe=RECIPE, runtime=runtime
        )


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"fps": 29.97}, ValueError, "positive integer fps"),
        ({"fps": 0}, ValueError, "positive integer fps"),
        ({"fps": float("nan")}, ValueError, "positive integer fps"),
        ({"fps": 10}, ValueError, "too low"),
        ({"recipe": SPEED_PEAK_EVENT_RECIPE_V1}, TypeError, "MegaboutsTrajectoryBoutRecipe"),
    ],
)
def test_unusable_requests_are_refused(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    n = 100
    call = {"fps": 100, "recipe": RECIPE, **kwargs}
    with pytest.raises(error, match=message):
        mod.segment_trajectory(
            np.zeros(n), np.zeros(n), np.zeros(n),
            runtime=_fake_runtime(np.zeros(n), [], []), **call,
        )


def test_unusable_series_are_refused() -> None:
    n = 100
    runtime = _fake_runtime(np.zeros(n), [], [])
    zeros = np.zeros(n)
    with pytest.raises(ValueError, match="expected 100"):
        mod.segment_trajectory(zeros, np.zeros(n - 1), zeros, fps=100, recipe=RECIPE, runtime=runtime)
    with pytest.raises(ValueError, match="one-dimensional"):
        mod.segment_trajectory(np.zeros((n, 2)), zeros, zeros, fps=100, recipe=RECIPE, runtime=runtime)
    with pytest.raises(ValueError, match="infinite"):
        mod.segment_trajectory(np.full(n, np.inf), zeros, zeros, fps=100, recipe=RECIPE, runtime=runtime)
    with pytest.raises(ValueError, match="no sample with finite"):
        mod.segment_trajectory(np.full(n, np.nan), zeros, zeros, fps=100, recipe=RECIPE, runtime=runtime)


def test_a_megabouts_other_than_the_one_the_recipe_names_is_refused() -> None:
    activity = _two_humps()
    n = activity.shape[0]
    series = (np.linspace(0, 5, n), np.zeros(n), np.zeros(n))
    sound = _fake_runtime(activity, [70, 190], [95, 214])
    mod.segment_trajectory(*series, fps=100.0, recipe=RECIPE, runtime=sound)

    other_version = dataclasses.replace(sound, package_version="0.3.0")
    with pytest.raises(RuntimeError, match=r"means Megabouts 0\.1\.2.*is 0\.3\.0"):
        mod.segment_trajectory(*series, fps=100.0, recipe=RECIPE, runtime=other_version)
    # Same version string, other code: an edited checkout.
    other_code = dataclasses.replace(sound, source_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="another recipe"):
        mod.segment_trajectory(*series, fps=100.0, recipe=RECIPE, runtime=other_code)
    with pytest.raises(RuntimeError, match="another recipe"):
        mod.segment_trajectory(
            *series, fps=100.0, recipe=RECIPE, runtime=dataclasses.replace(sound, source_sha256=None)
        )


def test_source_digest_changes_with_any_listed_file_and_a_missing_file_matches_nothing(
    tmp_path: Path,
) -> None:
    for relative in MEGABOUTS_TRAJECTORY_SOURCE_FILES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(relative.encode())
    base = mod.megabouts_source_file_sha256(tmp_path)
    assert sorted(base) == sorted(MEGABOUTS_TRAJECTORY_SOURCE_FILES)
    (tmp_path / "megabouts/utils/math_utils.py").write_bytes(b"onset fraction changed")
    edited = mod.megabouts_source_file_sha256(tmp_path)
    assert [name for name in base if base[name] != edited[name]] == ["megabouts/utils/math_utils.py"]
    assert canonical_json_sha256(base) != canonical_json_sha256(edited)
    (tmp_path / "megabouts/segmentation/segmentation.py").unlink()
    assert mod.megabouts_source_file_sha256(tmp_path)["megabouts/segmentation/segmentation.py"] == ""


def test_source_digest_follows_the_files_the_modules_were_loaded_from(tmp_path: Path) -> None:
    for relative in MEGABOUTS_TRAJECTORY_SOURCE_FILES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(relative.encode())

    def _loaded(**replaced: str) -> dict[str, SimpleNamespace]:
        modules = {}
        for relative in MEGABOUTS_TRAJECTORY_SOURCE_FILES:
            name = relative[:-3].replace("/", ".").removesuffix(".__init__")
            modules[name] = SimpleNamespace(__file__=str(tmp_path / relative))
        for name, path in replaced.items():
            modules[name.replace("__", ".")] = SimpleNamespace(__file__=path)
        return modules

    on_disk = mod.megabouts_source_file_sha256(tmp_path)
    assert mod.megabouts_source_file_sha256(tmp_path, loaded_modules=_loaded()) == on_disk
    # A package directory beside an unchanged math_utils.py is imported in its
    # place: the listed file still hashes the same, the loaded module does not.
    shadow = tmp_path / "megabouts/utils/math_utils/__init__.py"
    shadow.parent.mkdir()
    shadow.write_bytes(b"other onset rule")
    shadowed = mod.megabouts_source_file_sha256(
        tmp_path, loaded_modules=_loaded(megabouts__utils__math_utils=str(shadow))
    )
    assert shadowed["megabouts/utils/math_utils.py"] == ""
    assert canonical_json_sha256(shadowed) != canonical_json_sha256(on_disk)
    # A listed module that was never loaded matches nothing either.
    partial = _loaded()
    del partial["megabouts.segmentation.segmentation"]
    assert mod.megabouts_source_file_sha256(tmp_path, loaded_modules=partial)[
        "megabouts/segmentation/segmentation.py"
    ] == ""


def test_track_rows_reach_megabouts_as_negated_yaw_on_the_dense_frame_grid() -> None:
    # Frames start at 1000 and skip 1010..1014; rows 20..22 are not valid.
    frames = np.concatenate([np.arange(1000, 1010), np.arange(1015, 1300)]).astype(np.int64)
    n_rows = frames.shape[0]
    positions = np.column_stack([np.linspace(5, 9, n_rows), np.linspace(2, 3, n_rows)])
    heading = np.linspace(0.3, 2.9, n_rows)
    sample_valid = np.ones(n_rows, dtype=bool)
    sample_valid[20:23] = False
    seen: dict[str, object] = {}
    n_dense = 300
    activity = np.zeros(n_dense)
    activity[100:121] = 1.0 + np.sin(np.linspace(0, np.pi, 21))
    runtime = _fake_runtime(activity, [100], [120], seen=seen)

    result = mod.segment_track(
        frames, positions, heading, sample_valid, fps=100.0, recipe=RECIPE, runtime=runtime
    )

    fed = seen["traj_df"]
    assert len(fed) == n_dense  # one sample per frame, first to last
    dense = frames - 1000
    usable = sample_valid.copy()
    # Yaw is the negated Palette heading (image y is down), not the heading.
    np.testing.assert_array_equal(fed["yaw"].to_numpy()[dense[usable]], -heading[usable])
    np.testing.assert_array_equal(fed["x"].to_numpy()[dense[usable]], positions[usable, 0])
    np.testing.assert_array_equal(fed["y"].to_numpy()[dense[usable]], positions[usable, 1])
    # Frames with no row, and rows that are not valid, are missing samples.
    missing = np.ones(n_dense, dtype=bool)
    missing[dense[usable]] = False
    assert missing.sum() == 5 + 3
    for column in ("x", "y", "yaw"):
        assert np.isnan(fed[column].to_numpy()[missing]).all()
        assert np.isfinite(fed[column].to_numpy()[~missing]).all()
    # Megabouts' sample indices come back as acquisition frames.
    assert result.onset_frame.tolist() == [1100]
    assert result.offset_frame.tolist() == [1120]
    assert result.peak_frame.tolist() == [1000 + int(np.argmax(activity))]
    # Row interval of the segment in the track (five frames have no row).
    assert frames[result.starts[0]] == 1100 and frames[result.ends_exclusive[0] - 1] == 1120
    assert result.summary["first_frame"] == 1000 and result.summary["n_dense_samples"] == n_dense
    assert result.summary["n_valid_track_rows"] == n_rows - 3
    assert result.kinematic_activity_at_rows.shape == (n_rows,)
    np.testing.assert_array_equal(result.kinematic_activity_at_rows, activity[dense].astype(np.float32))


# --- the real package, when a checkout or an install is present ---------------


def _real_runtime() -> mod.MegaboutsSegmentationRuntime:
    """The installed Megabouts (requirements-megabouts.txt).

    Megabouts is a declared dependency: without it these tests fail.  Set
    PALETTE_ALLOW_MISSING_MEGABOUTS=1 to skip them instead.  Whatever is
    imported must hash to the source the recipe names, or the run is refused.
    """

    try:
        return mod.load_megabouts_segmentation_runtime(None)
    except RuntimeError as exc:
        if os.environ.get("PALETTE_ALLOW_MISSING_MEGABOUTS") == "1":
            pytest.skip(f"Megabouts is not importable here: {exc}")
        raise


def _swim(fps: int, starts_s: tuple[float, ...], *, seconds: float = 6.0) -> tuple[np.ndarray, ...]:
    """A fish at rest that makes one 150 ms forward glide with a turn per start."""

    n = int(seconds * fps)
    t = np.arange(n) / fps
    speed = np.zeros(n)
    turn = np.zeros(n)
    for start in starts_s:
        inside = (t >= start) & (t < start + 0.15)
        phase = (t[inside] - start) / 0.15
        speed[inside] = 20.0 * np.sin(np.pi * phase) ** 2  # mm/s
        turn[inside] = 6.0 * np.sin(np.pi * phase) ** 2  # rad/s
    yaw = np.cumsum(turn) / fps
    x = np.cumsum(speed * np.cos(yaw)) / fps
    y = np.cumsum(speed * np.sin(yaw)) / fps
    return x, y, yaw


@pytest.mark.parametrize("fps", [30, 100])
def test_real_megabouts_finds_each_swim_and_equals_a_direct_upstream_call(fps: int) -> None:
    runtime = _real_runtime()
    starts = (1.0, 2.5, 4.0)
    x, y, yaw = _swim(fps, starts)
    result = mod.segment_trajectory(x, y, yaw, fps=fps, recipe=RECIPE, runtime=runtime)

    assert result.n_segments == len(starts)
    for start_s, onset, peak, offset in zip(
        starts, result.onset_sample, result.peak_sample, result.offset_sample
    ):
        assert onset <= peak <= offset
        # The segment covers the middle of the movement.
        assert onset <= int((start_s + 0.075) * fps) <= offset
    assert not result.touches_no_tracking.any()
    assert not result.touches_untracked_input.any()

    # The same numbers as calling Megabouts by hand with its own defaults.
    import pandas as pd

    pre = runtime.traj_preprocessing_class(
        runtime.traj_preprocessing_config_class(fps=fps)
    ).preprocess_traj_df(pd.DataFrame({"x": x, "y": y, "yaw": yaw}))
    direct = runtime.traj_segmentation_class(
        runtime.traj_segmentation_config_class(fps=fps)
    ).segment(pre.vigor)
    np.testing.assert_array_equal(result.onset_sample, direct.onset)
    np.testing.assert_array_equal(result.offset_sample, direct.offset)
    np.testing.assert_array_equal(result.kinematic_activity, pre.vigor)


def test_real_megabouts_gap_marking_and_the_two_segment_flags() -> None:
    runtime = _real_runtime()
    fps = 100
    x, y, yaw = _swim(fps, (1.0, 2.5, 4.0))
    missing = np.zeros(x.shape[0], dtype=bool)
    missing[255:259] = True  # 40 ms inside the second swim: under the 100 ms limit
    missing[320:360] = True  # 400 ms at rest: over the limit
    for series in (x, y, yaw):
        series[missing] = np.nan
    result = mod.segment_trajectory(x, y, yaw, fps=fps, recipe=RECIPE, runtime=runtime)

    # Megabouts interpolates a short gap without marking it, and for a long
    # gap interpolates the first limit_na (10) samples and marks only the rest.
    expected_no_tracking = np.zeros(x.shape[0], dtype=bool)
    expected_no_tracking[330:360] = True
    np.testing.assert_array_equal(result.no_tracking, expected_no_tracking)

    assert result.n_segments == 3
    for onset, offset, upstream_flag, input_flag in zip(
        result.onset_sample,
        result.offset_sample,
        result.touches_no_tracking,
        result.touches_untracked_input,
    ):
        assert bool(upstream_flag) == bool(result.no_tracking[onset : offset + 1].any())
        assert bool(input_flag) == bool(missing[onset : offset + 1].any())
    # The second swim contains missing input that Megabouts did not mark.
    assert result.touches_untracked_input.tolist() == [False, True, False]
    assert result.touches_no_tracking.tolist() == [False, False, False]


def test_runtime_execution_record_names_where_megabouts_came_from() -> None:
    runtime = _real_runtime()
    record = runtime.execution_record()
    assert set(record) == {
        "megabouts_package_version",
        "megabouts_package_path",
        "megabouts_source_repo",
        "megabouts_git_commit",
        "megabouts_source_sha256",
        "megabouts_source_file_sha256",
    }
    # The imported package is the one both registered Megabouts recipes name.
    assert record["megabouts_package_version"] == RECIPE.megabouts_version
    assert record["megabouts_source_sha256"] == RECIPE.megabouts_source_sha256
    assert sorted(record["megabouts_source_file_sha256"]) == sorted(
        MEGABOUTS_TRAJECTORY_SOURCE_FILES
    )
    assert canonical_json_sha256(record["megabouts_source_file_sha256"]) == (
        record["megabouts_source_sha256"]
    )
    # A checkout and its commit are named only when that checkout was imported.
    package_parent = Path(record["megabouts_package_path"]).parent.parent
    if record["megabouts_source_repo"] is not None:
        assert Path(record["megabouts_source_repo"]).resolve() == package_parent
    else:
        assert record["megabouts_git_commit"] is None
    assert record["megabouts_package_version"] == runtime.package_version
