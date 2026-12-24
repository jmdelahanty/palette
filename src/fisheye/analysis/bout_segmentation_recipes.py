"""Named, versioned recipes for swim-bout segmentation.

Bout segmentation is one method with several recipes.  A recipe is a frozen
object that names itself (``recipe_id``, which carries its version), states
every value and mechanical choice it fixes (``record()``), and has a digest of
that record.  A run that applies a recipe stores the id, the record and the
digest, so two runs can be told apart by name and compared value by value.

Two recipe families are registered, three recipes in all:

``palette_speed_peak_event.v1``
    Palette's maintained detector: peaks of the causal exponential body-speed
    response.  Its values are the detector's own defaults; a conformance test
    keeps this record and ``detect_bouts_multi_level`` from drifting apart.

``megabouts_trajectory_segmentation.v1``
    Megabouts' own trajectory segmentation (preprocessing to its kinematic
    activity, then its peak-based onset/offset rule), with the package
    defaults written out.  The classifier is not part of it.

``megabouts_trajectory_prominence_0p1.v1``
    The same family and the same values except the minimum peak prominence,
    0.1 instead of the package default 0.4.  At 30 frames/s the default leaves
    out most small swims; the record states the departure.  It is a second
    recipe beside v1, not a replacement, and is used only when named.

This module holds values only.  It imports neither the detector nor
Megabouts, so either may import it.

A Megabouts recipe names the Megabouts it means: the package version and a
digest of the source files its trajectory path imports.  The algorithm lives
in that package, so the same values run by other code are another recipe.
The producer refuses a Megabouts that is not the one named.  Versions of
general libraries (numpy, scipy) stay execution facts recorded beside the
recipe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Union

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

BOUT_SEGMENTATION_RECIPE_SCHEMA_ID = "palette.bout_segmentation_recipe"
BOUT_SEGMENTATION_RECIPE_SCHEMA_VERSION = 1

SPEED_PEAK_EVENT_FAMILY = "palette_speed_peak_event"
MEGABOUTS_TRAJECTORY_FAMILY = "megabouts_trajectory_segmentation"

SPEED_PEAK_EVENT_RECIPE_ID = "palette_speed_peak_event.v1"
MEGABOUTS_TRAJECTORY_RECIPE_ID = "megabouts_trajectory_segmentation.v1"
MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_ID = "megabouts_trajectory_prominence_0p1.v1"

MEGABOUTS_PACKAGE_DEFAULTS_TUNING = "none_package_defaults"

# Megabouts 0.1.2: every package file imported by its trajectory
# preprocessing and segmentation (``megabouts.preprocessing``,
# ``megabouts.segmentation`` and the two configuration modules), relative to
# the directory that holds the package.
MEGABOUTS_0_1_2_VERSION = "0.1.2"
MEGABOUTS_TRAJECTORY_SOURCE_FILES = (
    "megabouts/__init__.py",
    "megabouts/config/__init__.py",
    "megabouts/config/base_config.py",
    "megabouts/config/preprocessing_config.py",
    "megabouts/config/segmentation_config.py",
    "megabouts/config/sparse_coding_config.py",
    "megabouts/preprocessing/__init__.py",
    "megabouts/preprocessing/tail_baseline.py",
    "megabouts/preprocessing/tail_preprocessing.py",
    "megabouts/preprocessing/traj_preprocessing.py",
    "megabouts/segmentation/__init__.py",
    "megabouts/segmentation/segmentation.py",
    "megabouts/utils/__init__.py",
    "megabouts/utils/data_utils.py",
    "megabouts/utils/math_utils.py",
    "megabouts/utils/plots_utils.py",
    "megabouts/utils/smallestenclosingcircle.py",
    "megabouts/utils/time_utils.py",
)
# canonical_json_sha256 of {file: sha256 of its bytes} over those files, as
# published in the megabouts 0.1.2 wheel (requirements-megabouts.txt).
MEGABOUTS_0_1_2_TRAJECTORY_SOURCE_SHA256 = "344521d566bdd86d32970c69e1cff4d989744d939f7003c2d85b93d6a3ed5de5"


def _require_recipe_id(recipe_id: object) -> None:
    if not isinstance(recipe_id, str) or not recipe_id:
        raise ValueError("recipe_id must be a non-empty string.")


def _require_positive(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{name} must be a number > 0, got {value!r}.")


@dataclass(frozen=True)
class SpeedPeakEventBoutRecipe:
    """Peaks of the causal exponential speed response (the maintained detector).

    The field names are the detector's recorded setting names
    (``swim_bout_recorded_settings_for_arguments``), so a run's recorded
    settings can be compared with ``settings()`` directly.
    """

    recipe_id: str
    default_level: str
    exponential_source_level: str
    exponential_tau_s: float
    min_peak_height_mm_s: float | None
    min_peak_prominence_mm_s: float
    min_peak_distance_s: float
    peak_width_rel_height: float
    peak_event_boundary_mode: str
    shape_split_policy: str
    min_bout_duration_s: float

    family = SPEED_PEAK_EVENT_FAMILY
    method = "peak_event"

    def __post_init__(self) -> None:
        _require_recipe_id(self.recipe_id)
        for name in (
            "exponential_tau_s",
            "min_peak_prominence_mm_s",
            "min_peak_distance_s",
            "min_bout_duration_s",
        ):
            _require_positive(name, getattr(self, name))
        if not 0.0 < float(self.peak_width_rel_height) <= 1.0:
            raise ValueError("peak_width_rel_height must be in (0, 1].")
        if self.min_peak_height_mm_s is not None:
            _require_positive("min_peak_height_mm_s", self.min_peak_height_mm_s)

    def settings(self) -> dict[str, Any]:
        """The detector settings this recipe fixes, by recorded setting name."""

        return {
            "method": self.method,
            "default_level": self.default_level,
            "exponential_source_level": self.exponential_source_level,
            "exponential_tau_s": float(self.exponential_tau_s),
            "min_peak_height_mm_s": (
                None
                if self.min_peak_height_mm_s is None
                else float(self.min_peak_height_mm_s)
            ),
            "min_peak_prominence_mm_s": float(self.min_peak_prominence_mm_s),
            "min_peak_distance_s": float(self.min_peak_distance_s),
            "peak_width_rel_height": float(self.peak_width_rel_height),
            "peak_event_boundary_mode": self.peak_event_boundary_mode,
            "shape_split_policy": self.shape_split_policy,
            "min_bout_duration_s": float(self.min_bout_duration_s),
        }

    def record(self) -> dict[str, Any]:
        return {
            "schema_id": BOUT_SEGMENTATION_RECIPE_SCHEMA_ID,
            "schema_version": BOUT_SEGMENTATION_RECIPE_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "family": self.family,
            "producer": "fisheye.analysis.detect_bouts_multi_level",
            "detection_signal": {
                "quantity": "body_speed",
                "units": "mm/s",
                "level": self.default_level,
                "transform": "causal_exponential_response",
                "source_level": self.exponential_source_level,
                "tau_s": float(self.exponential_tau_s),
            },
            "inputs": ["track_kinematics_speed_levels", "track_frame_axis"],
            "uses_heading": False,
            "uses_tail": False,
            "settings": self.settings(),
            "interval_rule": "peak_width_at_relative_prominence_height",
            "gap_merge": "not_used",
        }

    @property
    def digest(self) -> str:
        return canonical_json_sha256(self.record())


@dataclass(frozen=True)
class MegaboutsTrajectoryBoutRecipe:
    """Megabouts' trajectory preprocessing and segmentation, values written out.

    Times are milliseconds, as in Megabouts' own configuration classes, and are
    turned into whole frames by Megabouts (truncation; see
    ``resolved_frames``).  Positions are millimetres and yaw is radians.
    """

    recipe_id: str
    # megabouts.config.preprocessing_config.TrajPreprocessingConfig
    limit_na_ms: float
    freq_cutoff_min_hz: float
    beta: float
    robust_diff_filt_ms: float
    lag_kinematic_activity_ms: float
    # megabouts.config.segmentation_config.TrajSegmentationConfig
    bout_duration_ms: float
    peak_prominence: float
    peak_percentage: float
    # How the values depart from the package defaults, in words; a recipe that
    # departs from them says which value and on what evidence.
    frame_rate_tuning: str
    # The Megabouts this recipe means; the producer refuses any other.
    megabouts_version: str = MEGABOUTS_0_1_2_VERSION
    megabouts_source_sha256: str = MEGABOUTS_0_1_2_TRAJECTORY_SOURCE_SHA256

    family = MEGABOUTS_TRAJECTORY_FAMILY
    # The detection-method name a swim-bout run records (32 bytes at most).
    method = "megabouts_trajectory"
    # Written into ``find_onset_offset_around_peak`` upstream; not configurable.
    upstream_onset_fraction_of_peak = 0.25

    def __post_init__(self) -> None:
        _require_recipe_id(self.recipe_id)
        for name in (
            "limit_na_ms",
            "freq_cutoff_min_hz",
            "beta",
            "robust_diff_filt_ms",
            "lag_kinematic_activity_ms",
            "bout_duration_ms",
            "peak_prominence",
        ):
            _require_positive(name, getattr(self, name))
        if not 0.0 < float(self.peak_percentage) < 1.0:
            raise ValueError("peak_percentage must be in (0, 1).")
        if not isinstance(self.frame_rate_tuning, str) or not self.frame_rate_tuning:
            raise ValueError("frame_rate_tuning must be a non-empty string.")
        if not isinstance(self.megabouts_version, str) or not self.megabouts_version:
            raise ValueError("megabouts_version must be a non-empty string.")
        digest = self.megabouts_source_sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("megabouts_source_sha256 must be 64 lowercase hex characters.")

    def preprocessing_config_kwargs(self) -> dict[str, float]:
        """Keyword arguments for ``TrajPreprocessingConfig`` (besides ``fps``)."""

        return {
            "limit_na_ms": float(self.limit_na_ms),
            "freq_cutoff_min": float(self.freq_cutoff_min_hz),
            "beta": float(self.beta),
            "robust_diff_filt_ms": float(self.robust_diff_filt_ms),
            "lag_kinematic_activity_ms": float(self.lag_kinematic_activity_ms),
        }

    def segmentation_config_kwargs(self) -> dict[str, float]:
        """Keyword arguments for ``TrajSegmentationConfig`` (besides ``fps``)."""

        return {
            "bout_duration_ms": float(self.bout_duration_ms),
            "peak_prominence": float(self.peak_prominence),
            "peak_percentage": float(self.peak_percentage),
        }

    def resolved_frames(self, fps: int) -> dict[str, int]:
        """The whole-frame windows Megabouts derives at ``fps``.

        Mirrors ``BaseConfig.convert_ms_to_frames`` (``int(ms / 1000 * fps)``)
        and the odd, at-least-three rule of ``robust_diff``.  The producer
        checks these against the live configuration objects.
        """

        if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
            raise ValueError(f"fps must be a positive integer, got {fps!r}.")

        def frames(milliseconds: float) -> int:
            return int(float(milliseconds) / 1000 * fps)

        robust_diff = frames(self.robust_diff_filt_ms)
        if robust_diff % 2 == 0:
            robust_diff += 1
        return {
            "limit_na_frames": frames(self.limit_na_ms),
            "robust_diff_frames": max(robust_diff, 3),
            "lag_kinematic_activity_frames": frames(self.lag_kinematic_activity_ms),
            "min_peak_distance_frames": frames(self.bout_duration_ms),
        }

    def record(self) -> dict[str, Any]:
        return {
            "schema_id": BOUT_SEGMENTATION_RECIPE_SCHEMA_ID,
            "schema_version": BOUT_SEGMENTATION_RECIPE_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "family": self.family,
            "producer": "fisheye.analysis.megabouts_bout_segmentation",
            "upstream": {
                "package": "megabouts",
                "package_version": self.megabouts_version,
                "source_files": list(MEGABOUTS_TRAJECTORY_SOURCE_FILES),
                "source_sha256": self.megabouts_source_sha256,
                "source_sha256_rule": (
                    "canonical_json_sha256_of_file_to_sha256_of_bytes_over_source_files"
                ),
                "preprocessing": "megabouts.preprocessing.TrajPreprocessing.preprocess_traj_df",
                "segmentation": "megabouts.segmentation.TrajSegmentation.segment",
                "classifier_applied": False,
                "first_half_beat_onset_refinement_applied": False,
            },
            "detection_signal": {
                "quantity": "megabouts_kinematic_activity",
                "units": "megabouts_arbitrary_units",
                "definition": (
                    "norm of mean absolute axial, lateral and yaw speed over the "
                    "following lag window; zero within one lag of either end"
                ),
            },
            "inputs": {
                "x": "millimetres",
                "y": "millimetres",
                "yaw": "radians_megabouts_trajectory_yaw_in_the_frame_of_x_and_y",
                "sampling": "one_sample_per_frame_on_a_dense_regular_grid",
                "missing_samples": "nan",
                "fps": "positive_integer",
            },
            "uses_heading": True,
            "uses_tail": False,
            "preprocessing": {
                "missing_sample_interpolation": {
                    "method": "linear",
                    "limit_na_ms": float(self.limit_na_ms),
                    "gap_longer_than_limit": (
                        "first_limit_samples_interpolated_and_not_marked_"
                        "rest_marked_no_tracking_then_filled_linear_forward_backward"
                    ),
                },
                "smoothing": {
                    "filter": "one_euro",
                    "freq_cutoff_min_hz": float(self.freq_cutoff_min_hz),
                    "beta": float(self.beta),
                },
                "speed": {"robust_diff_filt_ms": float(self.robust_diff_filt_ms)},
                "kinematic_activity": {
                    "lag_kinematic_activity_ms": float(self.lag_kinematic_activity_ms)
                },
            },
            "segmentation": {
                "peak_finder": "scipy.signal.find_peaks",
                "min_peak_distance_ms": float(self.bout_duration_ms),
                "peak_prominence": float(self.peak_prominence),
                "onset_rule": {
                    "walk": "back_from_peak_while_activity_at_least_fraction_of_peak",
                    "fraction_of_peak": float(self.upstream_onset_fraction_of_peak),
                    "fraction_source": "upstream_constant_not_configurable",
                    "bounded_by": "minimum_between_this_peak_and_the_previous",
                },
                "offset_rule": {
                    "walk": "forward_from_peak_while_activity_at_least_fraction_of_peak",
                    "fraction_of_peak": float(self.peak_percentage),
                    "bounded_by": "minimum_between_this_peak_and_the_next",
                },
            },
            "interval_mapping": (
                "start_sample=upstream_onset end_sample=upstream_offset both_unchanged"
            ),
            "ms_to_frames": "int_of_ms_over_1000_times_fps_truncation",
            "missing_data_policy": (
                "segments_are_kept_and_flagged_when_they_contain_a_megabouts_"
                "no_tracking_sample_and_separately_when_they_contain_any_"
                "untracked_input_sample"
            ),
            "frame_rate_tuning": self.frame_rate_tuning,
        }

    @property
    def digest(self) -> str:
        return canonical_json_sha256(self.record())


BoutSegmentationRecipe = Union[SpeedPeakEventBoutRecipe, MegaboutsTrajectoryBoutRecipe]


# The maintained detector's defaults (``detect_bouts_multi_level``), written out.
SPEED_PEAK_EVENT_RECIPE_V1 = SpeedPeakEventBoutRecipe(
    recipe_id=SPEED_PEAK_EVENT_RECIPE_ID,
    default_level="speed_exponential",
    exponential_source_level="speed_filtered",
    exponential_tau_s=0.025,
    min_peak_height_mm_s=None,
    min_peak_prominence_mm_s=4.0,
    min_peak_distance_s=0.10,
    peak_width_rel_height=0.98,
    peak_event_boundary_mode="relative_prominence_width",
    shape_split_policy="none",
    min_bout_duration_s=0.05,
)

# Megabouts v0.1.2 configuration defaults, written out.
MEGABOUTS_TRAJECTORY_RECIPE_V1 = MegaboutsTrajectoryBoutRecipe(
    recipe_id=MEGABOUTS_TRAJECTORY_RECIPE_ID,
    limit_na_ms=100.0,
    freq_cutoff_min_hz=20.0,
    beta=1.0,
    robust_diff_filt_ms=21.0,
    lag_kinematic_activity_ms=85.0,
    bout_duration_ms=200.0,
    peak_prominence=0.4,
    peak_percentage=0.2,
    frame_rate_tuning=MEGABOUTS_PACKAGE_DEFAULTS_TUNING,
)

# v1 with the minimum peak prominence lowered from 0.4 to 0.1.  On one
# 30 frames/s recording (sleepyfish 2026-08-06, camera 2010093) the default
# gave a Megabouts bout on 31.8% of speed-peak bouts and 0.1 on 98.2%, with
# 1.6% of its bouts on no speed-peak bout; 0.05 picked up jitter.  Other
# recordings and frame rates are not measured.
MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1 = MegaboutsTrajectoryBoutRecipe(
    recipe_id=MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_ID,
    limit_na_ms=100.0,
    freq_cutoff_min_hz=20.0,
    beta=1.0,
    robust_diff_filt_ms=21.0,
    lag_kinematic_activity_ms=85.0,
    bout_duration_ms=200.0,
    peak_prominence=0.1,
    peak_percentage=0.2,
    frame_rate_tuning=(
        "peak_prominence_0p1_instead_of_package_default_0p4_"
        "chosen_on_one_30_fps_recording"
    ),
)

REGISTERED_BOUT_SEGMENTATION_RECIPES: Mapping[str, BoutSegmentationRecipe] = {
    SPEED_PEAK_EVENT_RECIPE_V1.recipe_id: SPEED_PEAK_EVENT_RECIPE_V1,
    MEGABOUTS_TRAJECTORY_RECIPE_V1.recipe_id: MEGABOUTS_TRAJECTORY_RECIPE_V1,
    MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1.recipe_id: (
        MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1
    ),
}


def registered_bout_segmentation_recipe(recipe_id: str) -> BoutSegmentationRecipe:
    """Return the registered recipe named ``recipe_id``; refuse unknown ids."""

    recipe = (
        REGISTERED_BOUT_SEGMENTATION_RECIPES.get(recipe_id)
        if isinstance(recipe_id, str)
        else None
    )
    if recipe is None:
        raise ValueError(
            f"Unknown bout-segmentation recipe {recipe_id!r}; registered: "
            + ", ".join(sorted(REGISTERED_BOUT_SEGMENTATION_RECIPES))
        )
    return recipe


def bout_segmentation_recipe_identity(recipe: BoutSegmentationRecipe) -> dict[str, Any]:
    """The block a run stores to name the recipe it applied."""

    return {
        "recipe_id": recipe.recipe_id,
        "recipe_sha256": recipe.digest,
        "record": recipe.record(),
    }


__all__ = [
    "BOUT_SEGMENTATION_RECIPE_SCHEMA_ID",
    "BOUT_SEGMENTATION_RECIPE_SCHEMA_VERSION",
    "BoutSegmentationRecipe",
    "MEGABOUTS_0_1_2_TRAJECTORY_SOURCE_SHA256",
    "MEGABOUTS_0_1_2_VERSION",
    "MEGABOUTS_PACKAGE_DEFAULTS_TUNING",
    "MEGABOUTS_TRAJECTORY_SOURCE_FILES",
    "MEGABOUTS_TRAJECTORY_FAMILY",
    "MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_ID",
    "MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1",
    "MEGABOUTS_TRAJECTORY_RECIPE_ID",
    "MEGABOUTS_TRAJECTORY_RECIPE_V1",
    "MegaboutsTrajectoryBoutRecipe",
    "REGISTERED_BOUT_SEGMENTATION_RECIPES",
    "SPEED_PEAK_EVENT_FAMILY",
    "SPEED_PEAK_EVENT_RECIPE_ID",
    "SPEED_PEAK_EVENT_RECIPE_V1",
    "SpeedPeakEventBoutRecipe",
    "bout_segmentation_recipe_identity",
    "registered_bout_segmentation_recipe",
]
