"""Megabouts' own trajectory segmentation, run on a Palette trajectory.

This is the computation behind the ``megabouts_trajectory_segmentation``
recipe family: Megabouts' trajectory preprocessing (to its kinematic activity)
followed by its peak-based onset/offset rule.  Every value comes from the
recipe; nothing here re-implements a Megabouts step.  The classifier is not
called, so the first-half-beat onset refinement that Megabouts' full pipeline
applies after classification is not part of the result.

Megabouts is optional: it is imported only when a runtime is loaded, from an
installed package or from a checkout named by ``megabouts_repo`` or the
``MEGABOUTS_REPO`` environment variable.  Neither needs ``sporco``.

Inputs are one sample per frame on a dense, regular grid: x and y in
millimetres and yaw in radians, in one frame (``megabouts_trajectory_yaw_radians``
of a Palette heading goes with image positions), with NaN where the fish was
not tracked.  Outputs are sample indices into that grid.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

import numpy as np

from fisheye.analysis.bout_segmentation_recipes import (
    REGISTERED_BOUT_SEGMENTATION_RECIPES,
    MegaboutsTrajectoryBoutRecipe,
    bout_segmentation_recipe_identity,
)
from fisheye.shared.heading_convention import megabouts_trajectory_yaw_radians
from fisheye.shared.zarr.columnar import store_array

# The detection-method name a swim-bout run records for this recipe family.
MEGABOUTS_TRAJECTORY_METHOD = "megabouts_trajectory"
# Track heading arrays (Palette headings in radians) the segmentation may read.
MEGABOUTS_HEADING_SOURCES = ("heading_radians", "smoothed_heading_radians")
# Megabouts smooths the trajectory itself, so the unsmoothed heading is fed.
DEFAULT_MEGABOUTS_HEADING_SOURCE = "heading_radians"
MEGABOUTS_SEGMENT_GROUP = "megabouts_segments"


@dataclass(frozen=True)
class MegaboutsSegmentationRuntime:
    """The Megabouts objects the trajectory segmentation uses, and where from."""

    traj_preprocessing_class: Any
    traj_preprocessing_config_class: Any
    traj_segmentation_class: Any
    traj_segmentation_config_class: Any
    package_version: str
    package_path: str
    source_repo: Optional[str]
    git_commit: Optional[str]

    def execution_record(self) -> dict[str, Any]:
        """Execution facts a run stores beside the recipe (not part of it)."""

        return {
            "megabouts_package_version": self.package_version,
            "megabouts_package_path": self.package_path,
            "megabouts_source_repo": self.source_repo,
            "megabouts_git_commit": self.git_commit,
        }


def load_megabouts_segmentation_runtime(
    megabouts_repo: Optional[str | Path] = None,
) -> MegaboutsSegmentationRuntime:
    """Import Megabouts' trajectory preprocessing and segmentation classes."""

    # One owner for locating a Megabouts checkout and reading its commit.
    from fisheye.analysis.megabouts_classifier import (
        _git_commit_for_repo,
        _resolve_megabouts_repo,
    )

    repo_path = _resolve_megabouts_repo(megabouts_repo)
    if repo_path is not None and str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    try:
        import megabouts
        from megabouts.config.preprocessing_config import TrajPreprocessingConfig
        from megabouts.config.segmentation_config import TrajSegmentationConfig
        from megabouts.preprocessing import TrajPreprocessing
        from megabouts.segmentation import TrajSegmentation
    except Exception as exc:  # pragma: no cover - depends on optional external package
        raise RuntimeError(
            "Megabouts is required for the megabouts_trajectory_segmentation recipe "
            "but is not importable. Install it, or pass --megabouts-repo / set "
            f"MEGABOUTS_REPO to a checkout. Import failed with: {exc}"
        ) from exc
    return MegaboutsSegmentationRuntime(
        traj_preprocessing_class=TrajPreprocessing,
        traj_preprocessing_config_class=TrajPreprocessingConfig,
        traj_segmentation_class=TrajSegmentation,
        traj_segmentation_config_class=TrajSegmentationConfig,
        package_version=str(getattr(megabouts, "__version__", "unknown")),
        package_path=str(Path(getattr(megabouts, "__file__", "") or "").resolve()),
        source_repo=None if repo_path is None else str(repo_path),
        git_commit=_git_commit_for_repo(repo_path),
    )


@dataclass(frozen=True)
class MegaboutsTrajectorySegmentation:
    """Segments found by Megabouts on one dense trajectory.

    ``onset_sample`` and ``offset_sample`` are Megabouts' own indices, unchanged.
    ``peak_sample`` is the kinematic-activity peak each segment was grown from.
    ``touches_no_tracking`` marks segments that contain a sample Megabouts
    itself marked as not tracked.  Megabouts interpolates the first
    ``limit_na`` samples of every gap, however long, and marks only the rest,
    so ``touches_untracked_input`` separately marks segments that contain any
    input sample that was missing.
    """

    onset_sample: np.ndarray
    offset_sample: np.ndarray
    peak_sample: np.ndarray
    touches_no_tracking: np.ndarray
    touches_untracked_input: np.ndarray
    kinematic_activity: np.ndarray
    no_tracking: np.ndarray
    fps: int
    resolved_frames: dict[str, int]

    @property
    def n_segments(self) -> int:
        return int(self.onset_sample.shape[0])


def integer_fps(fps: float) -> int:
    """Megabouts converts milliseconds to frames with an integer frame rate."""

    value = float(fps)
    rounded = int(round(value)) if math.isfinite(value) else 0
    if rounded <= 0 or not math.isclose(
        value, float(rounded), rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError(
            f"Megabouts segmentation requires a positive integer fps, got {fps!r}."
        )
    return rounded


def _dense_series(name: str, values: Any, n_samples: Optional[int]) -> np.ndarray:
    series = np.asarray(values, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {series.shape}.")
    if n_samples is not None and series.shape[0] != n_samples:
        raise ValueError(
            f"{name} has {series.shape[0]} samples; expected {n_samples} (one per frame)."
        )
    if np.any(np.isinf(series)):
        raise ValueError(f"{name} contains infinite values; use NaN for missing samples.")
    return series


def _check_resolved_frames(
    recipe: MegaboutsTrajectoryBoutRecipe,
    fps: int,
    preprocessing_config: Any,
    segmentation_config: Any,
) -> dict[str, int]:
    """Refuse a Megabouts whose frame windows differ from the recipe's."""

    expected = recipe.resolved_frames(fps)
    observed = {
        "limit_na_frames": int(preprocessing_config.limit_na),
        "robust_diff_frames": int(preprocessing_config.robust_diff),
        "lag_kinematic_activity_frames": int(
            preprocessing_config.lag_kinematic_activity
        ),
        "min_peak_distance_frames": int(segmentation_config.bout_duration),
    }
    if observed != expected:
        raise RuntimeError(
            "The loaded Megabouts resolves different frame windows than recipe "
            f"{recipe.recipe_id!r} states at fps={fps}: {observed!r} != {expected!r}."
        )
    if expected["lag_kinematic_activity_frames"] < 1:
        raise ValueError(
            f"fps={fps} is too low for recipe {recipe.recipe_id!r}: the kinematic "
            "activity lag is under one frame."
        )
    if expected["min_peak_distance_frames"] < 1:
        raise ValueError(
            f"fps={fps} is too low for recipe {recipe.recipe_id!r}: the minimum peak "
            "distance is under one frame."
        )
    return expected


def segment_trajectory(
    x_mm: Any,
    y_mm: Any,
    yaw_rad: Any,
    *,
    fps: float,
    recipe: MegaboutsTrajectoryBoutRecipe,
    runtime: MegaboutsSegmentationRuntime,
) -> MegaboutsTrajectorySegmentation:
    """Run Megabouts' trajectory preprocessing and segmentation under ``recipe``."""

    if not isinstance(recipe, MegaboutsTrajectoryBoutRecipe):
        raise TypeError("recipe must be a MegaboutsTrajectoryBoutRecipe.")
    rate = integer_fps(fps)
    x = _dense_series("x_mm", x_mm, None)
    y = _dense_series("y_mm", y_mm, x.shape[0])
    yaw = _dense_series("yaw_rad", yaw_rad, x.shape[0])
    tracked = np.isfinite(x) & np.isfinite(y) & np.isfinite(yaw)
    if not np.any(tracked):
        raise ValueError("The trajectory has no sample with finite x, y and yaw.")
    # A sample is tracked or missing as a whole: Megabouts interpolates each
    # series on its own, so a partly finite sample would be half invented.
    x = np.where(tracked, x, np.nan)
    y = np.where(tracked, y, np.nan)
    yaw = np.where(tracked, yaw, np.nan)

    preprocessing_config = runtime.traj_preprocessing_config_class(
        fps=rate, **recipe.preprocessing_config_kwargs()
    )
    segmentation_config = runtime.traj_segmentation_config_class(
        fps=rate, **recipe.segmentation_config_kwargs()
    )
    resolved = _check_resolved_frames(
        recipe, rate, preprocessing_config, segmentation_config
    )

    import pandas as pd

    preprocessed = runtime.traj_preprocessing_class(
        preprocessing_config
    ).preprocess_traj_df(pd.DataFrame({"x": x, "y": y, "yaw": yaw}))
    activity = np.asarray(preprocessed.vigor, dtype=np.float64)
    no_tracking = np.asarray(preprocessed.no_tracking, dtype=bool)
    if activity.shape != x.shape or no_tracking.shape != x.shape:
        raise RuntimeError(
            "Megabouts preprocessing returned series of a different length than its input."
        )
    if not np.all(np.isfinite(activity)):
        raise RuntimeError("Megabouts kinematic activity contains non-finite values.")

    segments = runtime.traj_segmentation_class(segmentation_config).segment(activity)
    onset = np.asarray(segments.onset, dtype=np.int64).reshape(-1)
    offset = np.asarray(segments.offset, dtype=np.int64).reshape(-1)
    if onset.shape != offset.shape:
        raise RuntimeError("Megabouts returned unequal numbers of onsets and offsets.")

    # Megabouts grows each segment from a kinematic-activity peak but does not
    # return the peaks.  They are found again with the call Megabouts makes
    # (``TrajSegmentation.segment``) and must pair one-to-one with its segments.
    from scipy.signal import find_peaks

    peak, _properties = find_peaks(
        activity,
        distance=int(segmentation_config.bout_duration),
        prominence=float(segmentation_config.peak_prominence),
    )
    peak = np.asarray(peak, dtype=np.int64)
    if peak.shape != onset.shape:
        raise RuntimeError(
            f"Megabouts returned {onset.shape[0]} segments for {peak.shape[0]} "
            "kinematic-activity peaks; the loaded version does not segment as "
            f"recipe {recipe.recipe_id!r} states."
        )
    n_samples = int(x.shape[0])
    touches = np.zeros(onset.shape, dtype=bool)
    touches_input = np.zeros(onset.shape, dtype=bool)
    for index, (start, top, stop) in enumerate(
        zip(onset.tolist(), peak.tolist(), offset.tolist())
    ):
        if not 0 <= start <= top <= stop < n_samples:
            raise RuntimeError(
                f"Megabouts segment {index} [{start}, {stop}] does not contain its "
                f"peak {top} inside the {n_samples}-sample series."
            )
        touches[index] = bool(np.any(no_tracking[start : stop + 1]))
        touches_input[index] = not bool(np.all(tracked[start : stop + 1]))
    if onset.size > 1 and np.any(np.diff(onset) <= 0):
        raise RuntimeError("Megabouts onsets are not strictly increasing.")

    return MegaboutsTrajectorySegmentation(
        onset_sample=onset,
        offset_sample=offset,
        peak_sample=peak,
        touches_no_tracking=touches,
        touches_untracked_input=touches_input,
        kinematic_activity=activity,
        no_tracking=no_tracking,
        fps=rate,
        resolved_frames=resolved,
    )


@dataclass(frozen=True)
class MegaboutsTrackSegments:
    """Megabouts segments of one track, as row intervals of that track.

    ``starts`` and ``ends_exclusive`` index the track's rows (half-open), which
    is what the swim-bout writer measures its bout metrics over.  The frame
    fields are acquisition frames as Megabouts reported them on the dense frame
    grid; a segment's first track row can lie after ``onset_frame`` when rows
    are missing there.  Segments with no track row are dropped and counted.
    """

    starts: np.ndarray
    ends_exclusive: np.ndarray
    onset_frame: np.ndarray
    peak_frame: np.ndarray
    offset_frame: np.ndarray
    peak_kinematic_activity: np.ndarray
    touches_no_tracking: np.ndarray
    touches_untracked_input: np.ndarray
    kinematic_activity_at_rows: np.ndarray
    summary: dict[str, Any]

    @property
    def n_segments(self) -> int:
        return int(self.starts.shape[0])


def segment_track(
    frames: Any,
    positions_mm: Any,
    heading_radians: Any,
    sample_valid: Any,
    *,
    fps: float,
    recipe: MegaboutsTrajectoryBoutRecipe,
    runtime: MegaboutsSegmentationRuntime,
) -> MegaboutsTrackSegments:
    """Segment one track with Megabouts and map the segments onto its rows.

    ``frames`` are the track's acquisition frames, strictly increasing, one per
    row.  ``positions_mm`` are image-frame millimetres (y down) and
    ``heading_radians`` is the Palette heading; yaw is converted with
    ``megabouts_trajectory_yaw_radians`` so both are in one frame.  Rows that
    are not ``sample_valid`` or not finite, and frames with no row, are missing
    samples (NaN) on the dense one-sample-per-frame grid Megabouts reads.
    """

    frame_axis = np.asarray(frames, dtype=np.int64).reshape(-1)
    if frame_axis.size == 0:
        raise ValueError("The track has no rows.")
    if np.any(frame_axis < 0) or np.any(np.diff(frame_axis) <= 0):
        raise ValueError(
            "Megabouts segmentation needs strictly increasing, non-negative track frames."
        )
    positions = np.asarray(positions_mm, dtype=np.float64)
    if positions.shape != (frame_axis.size, 2):
        raise ValueError(
            f"positions_mm shape {positions.shape} does not match {frame_axis.size} track rows."
        )
    heading = np.asarray(heading_radians, dtype=np.float64).reshape(-1)
    if heading.shape[0] != frame_axis.size:
        raise ValueError(
            f"heading has {heading.shape[0]} values for {frame_axis.size} track rows."
        )
    valid = np.all(np.isfinite(positions), axis=1) & np.isfinite(heading)
    if sample_valid is not None:
        sample_ok = np.asarray(sample_valid, dtype=bool).reshape(-1)
        if sample_ok.shape[0] != frame_axis.size:
            raise ValueError(
                f"sample_valid has {sample_ok.shape[0]} values for {frame_axis.size} track rows."
            )
        valid &= sample_ok

    first_frame = int(frame_axis[0])
    dense_index = frame_axis - first_frame
    n_dense = int(dense_index[-1]) + 1
    x = np.full(n_dense, np.nan, dtype=np.float64)
    y = np.full(n_dense, np.nan, dtype=np.float64)
    yaw = np.full(n_dense, np.nan, dtype=np.float64)
    x[dense_index[valid]] = positions[valid, 0]
    y[dense_index[valid]] = positions[valid, 1]
    yaw[dense_index[valid]] = megabouts_trajectory_yaw_radians(heading[valid])

    dense = segment_trajectory(x, y, yaw, fps=fps, recipe=recipe, runtime=runtime)
    onset_frame = dense.onset_sample + first_frame
    peak_frame = dense.peak_sample + first_frame
    offset_frame = dense.offset_sample + first_frame
    starts = np.searchsorted(frame_axis, onset_frame, side="left").astype(np.int64)
    ends_exclusive = np.searchsorted(frame_axis, offset_frame, side="right").astype(
        np.int64
    )
    keep = ends_exclusive > starts
    summary = {
        "fps": int(dense.fps),
        "resolved_frames": dict(dense.resolved_frames),
        "n_track_rows": int(frame_axis.size),
        "n_valid_track_rows": int(np.count_nonzero(valid)),
        "n_dense_samples": n_dense,
        "first_frame": first_frame,
        "last_frame": int(frame_axis[-1]),
        "n_megabouts_segments": int(dense.n_segments),
        "n_segments_without_track_rows": int(np.count_nonzero(~keep)),
        "n_segments_written": int(np.count_nonzero(keep)),
        "n_segments_touching_megabouts_no_tracking": int(
            np.count_nonzero(dense.touches_no_tracking[keep])
        ),
        "n_segments_touching_untracked_input": int(
            np.count_nonzero(dense.touches_untracked_input[keep])
        ),
    }
    return MegaboutsTrackSegments(
        starts=starts[keep],
        ends_exclusive=ends_exclusive[keep],
        onset_frame=onset_frame[keep].astype(np.int64),
        peak_frame=peak_frame[keep].astype(np.int64),
        offset_frame=offset_frame[keep].astype(np.int64),
        peak_kinematic_activity=dense.kinematic_activity[dense.peak_sample[keep]],
        touches_no_tracking=dense.touches_no_tracking[keep],
        touches_untracked_input=dense.touches_untracked_input[keep],
        kinematic_activity_at_rows=dense.kinematic_activity[dense_index].astype(
            np.float32
        ),
        summary=summary,
    )


def megabouts_source_record(
    *,
    heading_source: str,
    source_track_path: str,
    source_array_paths: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Where the trajectory came from and in which frame it was fed."""

    paths = dict(source_array_paths or {})
    return {
        "positions": "track positions_mm (image frame, y down, millimetres)",
        "positions_mm_path": paths.get("positions_mm", f"{source_track_path}/positions_mm"),
        "heading_source": str(heading_source),
        "heading_path": f"{source_track_path}/{heading_source}",
        "sample_valid_path": paths.get("sample_valid"),
        "yaw_conversion": (
            "fisheye.shared.heading_convention.megabouts_trajectory_yaw_radians"
        ),
        "dense_grid": (
            "one sample per acquisition frame from the first to the last track frame; "
            "frames with no valid track row are missing samples"
        ),
    }


def megabouts_active_detection_contract(
    recipe: MegaboutsTrajectoryBoutRecipe,
    *,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """The ``active_detection`` block of the swim-bout algorithm contract."""

    return {
        "method": MEGABOUTS_TRAJECTORY_METHOD,
        "bout_segmentation_recipe": bout_segmentation_recipe_identity(recipe),
        "trajectory_source": dict(source),
        "row_mapping": (
            "start=first track row at or after the Megabouts onset frame; "
            "end_exclusive=one past the last track row at or before the Megabouts "
            "offset frame; a segment with no track row is dropped and counted"
        ),
        "adjacent_segments": "may share one boundary frame, as Megabouts reports them",
        "peak_events": "none; the Megabouts activity peak is stored per segment",
        "minimum_bout_duration": "not_applied",
        "gap_merge": "not_applied",
    }


def megabouts_run_attrs(
    recipe: MegaboutsTrajectoryBoutRecipe,
    runtime: MegaboutsSegmentationRuntime,
    segments: MegaboutsTrackSegments,
    *,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """Run attributes that name the recipe, its execution and its source."""

    return {
        "bout_segmentation_recipe": bout_segmentation_recipe_identity(recipe),
        "megabouts_execution": runtime.execution_record(),
        "megabouts_trajectory_source": dict(source),
        "megabouts_segmentation_summary": dict(segments.summary),
    }


def write_megabouts_arrays(run_group: Any, segments: MegaboutsTrackSegments) -> None:
    """Store the recipe's own arrays in a compact swim-bout run.

    ``signals/megabouts_kinematic_activity`` is Megabouts' detection signal at
    every track row; ``megabouts_segments/*`` hold one row per stored segment in
    ``bout_id`` order (the same ids as ``tables/bouts`` in every speed level).
    """

    n = segments.n_segments
    store_array(
        run_group["signals"],
        "megabouts_kinematic_activity",
        np.asarray(segments.kinematic_activity_at_rows, dtype=np.float32),
    )
    group = run_group.create_group(MEGABOUTS_SEGMENT_GROUP)
    store_array(group, "bout_id", np.arange(1, n + 1, dtype=np.int32))
    store_array(group, "onset_frame", np.asarray(segments.onset_frame, dtype=np.int64))
    store_array(group, "peak_frame", np.asarray(segments.peak_frame, dtype=np.int64))
    store_array(group, "offset_frame", np.asarray(segments.offset_frame, dtype=np.int64))
    store_array(
        group,
        "peak_kinematic_activity",
        np.asarray(segments.peak_kinematic_activity, dtype=np.float64),
    )
    store_array(
        group, "touches_no_tracking", np.asarray(segments.touches_no_tracking, dtype=bool)
    )
    store_array(
        group,
        "touches_untracked_input",
        np.asarray(segments.touches_untracked_input, dtype=bool),
    )


_SEGMENT_ARRAYS = (
    "bout_id",
    "onset_frame",
    "peak_frame",
    "offset_frame",
    "peak_kinematic_activity",
    "touches_no_tracking",
    "touches_untracked_input",
)


def megabouts_stored_run_errors(run_group: Any) -> list[str]:
    """What is wrong with a stored ``megabouts_trajectory`` swim-bout run.

    Checks what the array manifest cannot: that the run names a registered
    Megabouts trajectory recipe and stores exactly that recipe's record and
    digest, that it says where Megabouts came from, and that its segment
    arrays agree with each other and with the bout table of every speed
    level.  Returns an empty list for a sound run.
    """

    errors: list[str] = []
    attrs = json.loads(json.dumps(dict(run_group.attrs)))
    for name in ("method", "detection_method"):
        if attrs.get(name) != MEGABOUTS_TRAJECTORY_METHOD:
            errors.append(f"{name} is not {MEGABOUTS_TRAJECTORY_METHOD!r}")

    identity = attrs.get("bout_segmentation_recipe")
    parameters = attrs.get("parameters") if isinstance(attrs.get("parameters"), dict) else {}
    if not isinstance(identity, dict):
        errors.append("missing bout_segmentation_recipe")
    else:
        recipe = REGISTERED_BOUT_SEGMENTATION_RECIPES.get(identity.get("recipe_id"))
        if not isinstance(recipe, MegaboutsTrajectoryBoutRecipe):
            errors.append(
                "bout_segmentation_recipe does not name a registered Megabouts "
                f"trajectory recipe: {identity.get('recipe_id')!r}"
            )
        elif identity != json.loads(json.dumps(bout_segmentation_recipe_identity(recipe))):
            errors.append(
                f"stored record or digest of recipe {recipe.recipe_id!r} differs "
                "from the registered recipe"
            )
        for stored, key in (
            ("bout_segmentation_recipe_id", "recipe_id"),
            ("bout_segmentation_recipe_sha256", "recipe_sha256"),
        ):
            if parameters.get(stored) != identity.get(key):
                errors.append(f"parameters.{stored} disagrees with bout_segmentation_recipe")

    execution = attrs.get("megabouts_execution")
    if not isinstance(execution, dict) or not execution.get("megabouts_package_version"):
        errors.append("missing megabouts_execution.megabouts_package_version")
    source = attrs.get("megabouts_trajectory_source")
    if not isinstance(source, dict) or source.get("heading_source") not in MEGABOUTS_HEADING_SOURCES:
        errors.append("missing or unknown megabouts_trajectory_source.heading_source")

    def _array(path: str) -> Optional[np.ndarray]:
        try:
            node = run_group[path]
        except KeyError:
            node = None
        if node is None or not hasattr(node, "shape") or len(node.shape) != 1:
            errors.append(f"missing or not one-dimensional: {path}")
            return None
        return np.asarray(node[:])

    _array("signals/megabouts_kinematic_activity")
    segments = {name: _array(f"{MEGABOUTS_SEGMENT_GROUP}/{name}") for name in _SEGMENT_ARRAYS}
    table = {
        name: _array(f"tables/bouts/{name}")
        for name in ("signal_id", "bout_id", "start_frame", "end_frame")
    }
    if any(value is None for value in (*segments.values(), *table.values())):
        return errors

    n = int(segments["bout_id"].shape[0])
    if any(int(value.shape[0]) != n for value in segments.values()):
        errors.append("megabouts_segments arrays differ in length")
        return errors
    if not np.array_equal(segments["bout_id"], np.arange(1, n + 1)):
        errors.append("megabouts_segments/bout_id is not 1..n")
    onset, peak, offset = (segments[name] for name in ("onset_frame", "peak_frame", "offset_frame"))
    if not ((onset <= peak) & (peak <= offset)).all():
        errors.append("a Megabouts activity peak lies outside its segment")
    summary = attrs.get("megabouts_segmentation_summary")
    if not isinstance(summary, dict) or summary.get("n_segments_written") != n:
        errors.append("megabouts_segmentation_summary.n_segments_written disagrees with the arrays")

    signal_ids = np.unique(table["signal_id"])
    if signal_ids.size == 0 and n:
        errors.append("tables/bouts is empty but megabouts_segments is not")
    for signal_id in signal_ids.tolist():
        rows = table["signal_id"] == signal_id
        if int(rows.sum()) != n or not np.array_equal(table["bout_id"][rows], segments["bout_id"]):
            errors.append(f"tables/bouts signal {signal_id} does not hold the Megabouts segments")
            continue
        start, end = table["start_frame"][rows], table["end_frame"][rows]
        if not ((onset <= start) & (start <= end) & (end <= offset)).all():
            errors.append(
                f"tables/bouts signal {signal_id} has an interval outside its Megabouts segment"
            )
    return errors


__all__ = [
    "DEFAULT_MEGABOUTS_HEADING_SOURCE",
    "MEGABOUTS_HEADING_SOURCES",
    "MEGABOUTS_SEGMENT_GROUP",
    "MEGABOUTS_TRAJECTORY_METHOD",
    "MegaboutsSegmentationRuntime",
    "MegaboutsTrackSegments",
    "megabouts_active_detection_contract",
    "megabouts_run_attrs",
    "megabouts_source_record",
    "megabouts_stored_run_errors",
    "segment_track",
    "write_megabouts_arrays",
    "MegaboutsTrajectorySegmentation",
    "integer_fps",
    "load_megabouts_segmentation_runtime",
    "segment_trajectory",
]
