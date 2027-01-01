"""Logical readers for Palette swim-bout runs.

This module provides a compatibility layer over historical hierarchical and
current compact-tabular layouts. Compact detector traces may use a versioned
same-Zarr reference to the authoritative track-kinematics frame axis; callers
do not need to depend on that physical storage choice.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import zarr

from fisheye.shared.zarr.columnar import load_structured_dataset
from fisheye.analysis.swim_bout_frame_axis import (
    SwimBoutFrameAxisError,
    canonical_frame_axis_sha256,
    resolve_swim_bout_frame_axis,
)
from fisheye.shared.json_safety import decode_null_terminated_text
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    is_run_selector_eligible,
    resolve_latest_complete_run_name,
)
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.shared.zarr_helpers import (
    normalize_zarr_path as _normalize_path,
    zarr_group_keys,
)
from fisheye.analysis.swim_bout_schema import (
    SWIM_BOUT_RECIPE_SELECTION_ATTR,
    SWIM_BOUT_LAYOUT,
    SWIM_BOUT_RUN_SCHEMA_ID,
    SWIM_BOUT_RUN_SCHEMA_VERSION,
    validate_swim_bout_array_manifest,
)


COMPACT_V2_LAYOUT = "compact_tabular_v2"
SPEED_LEVEL_ORDER: tuple[str, ...] = (
    "speed_filtered",
    "speed_exponential",
    "speed_smoothed",
    "speed_raw",
    "speed_averaged",
)

SPEED_LEVEL_ALIASES: Mapping[str, str] = {
    "raw": "speed_raw",
    "speed_raw": "speed_raw",
    "filtered": "speed_filtered",
    "speed_filtered": "speed_filtered",
    "smoothed": "speed_smoothed",
    "speed_smoothed": "speed_smoothed",
    "averaged": "speed_averaged",
    "average": "speed_averaged",
    "speed_averaged": "speed_averaged",
    "exp": "speed_exponential",
    "exponential": "speed_exponential",
    "speed_exp": "speed_exponential",
    "speed_exponential": "speed_exponential",
}


# Detection methods whose bouts are speed-defined: every row has the speed
# fields consumers of the exact candidate readers were written for.  A run of
# another method (``megabouts_trajectory`` has no speed peak: ``peak_frame`` is
# -1 and ``peak_time_s`` NaN) is handed out only to a caller that names it.
SPEED_DETECTION_METHODS = ("threshold", "peak", "peak_event")


class SwimBoutIOError(ValueError):
    """Raised when a swim-bout run cannot be resolved or loaded."""


@dataclass(frozen=True)
class SwimBoutSignalVariant:
    """One selectable speed/detector signal variant inside a swim-bout run."""

    run_name: str
    signal_id: int
    speed_level: str
    signal_name: str
    role: str
    source_level: Optional[str]
    is_default: bool
    n_bouts: int
    attrs: Mapping[str, Any]


@dataclass(frozen=True)
class SwimBoutCandidate:
    """One logical swim-bout candidate.

    In the current v1 layout this maps to one run group. In compact v2 this can
    map to a row in ``indexes/candidates``.
    """

    run_name: str
    candidate_id: int
    candidate_name: str
    run_path: str
    is_latest: bool
    source_track_kinematics_run: Optional[str]
    track_id: Optional[int]
    detection_method: str
    default_signal_id: Optional[int]
    default_speed_level: Optional[str]
    signals: tuple[SwimBoutSignalVariant, ...]
    attrs: Mapping[str, Any]


@dataclass(frozen=True)
class SwimBoutTables:
    """Normalized table payload for one candidate/signal selection."""

    run_name: str
    run_path: str
    level_path: str
    candidate: SwimBoutCandidate
    signal: SwimBoutSignalVariant
    bouts: np.ndarray
    peak_events: np.ndarray
    inter_bout_intervals: np.ndarray
    inter_bout_interval_histogram: np.ndarray
    global_metrics: np.ndarray
    trials: np.ndarray
    bout_points: np.ndarray
    series: Mapping[str, np.ndarray]
    run_attrs: Mapping[str, Any]
    signal_attrs: Mapping[str, Any]


@dataclass(frozen=True)
class SwimBoutEvents:
    """Projected event-only payload for interactive timelines."""

    run_name: str
    run_path: str
    level_path: str
    candidate: SwimBoutCandidate
    signal: SwimBoutSignalVariant
    bouts: np.ndarray
    run_attrs: Mapping[str, Any]
    signal_attrs: Mapping[str, Any]


@dataclass(frozen=True)
class SwimBoutOverlayTables:
    """Event, boundary, interval, and signal surfaces needed by time overlays."""

    run_name: str
    run_path: str
    level_path: str
    candidate: SwimBoutCandidate
    signal: SwimBoutSignalVariant
    bouts: np.ndarray
    peak_events: np.ndarray
    inter_bout_intervals: np.ndarray
    series: Mapping[str, np.ndarray]
    run_attrs: Mapping[str, Any]
    signal_attrs: Mapping[str, Any]


def normalize_speed_level(value: object, default: str | None = None) -> str:
    """Return a canonical ``speed_*`` level name."""

    if value is None:
        if default is None:
            raise SwimBoutIOError("No speed level specified.")
        return normalize_speed_level(default)
    text = str(value).strip()
    if not text:
        if default is None:
            raise SwimBoutIOError("Empty speed level specified.")
        return normalize_speed_level(default)
    key = text.lower()
    return SPEED_LEVEL_ALIASES.get(key, f"speed_{key}" if not key.startswith("speed_") else key)


def structured_records_to_dicts(records: np.ndarray) -> list[dict[str, Any]]:
    """Convert a structured array to row dictionaries with JSON/Parquet-safe scalars."""

    if records.dtype.names is None:
        return []
    rows: list[dict[str, Any]] = []
    for record in records:
        rows.append({name: _scalar_value(record[name]) for name in records.dtype.names})
    return rows


def discover_swim_bout_candidates(
    root: zarr.Group,
    *,
    track_run_name: object | None = None,
    track_id: int | None = None,
    include_bout_counts: bool = True,
    legacy_compatibility: bool = False,
) -> list[SwimBoutCandidate]:
    """Discover logical swim-bout candidates under ``analysis/swim_bout_runs``.

    This first implementation supports the current v1 hierarchical layout. The
    returned dataclasses are intentionally shaped so compact v2 can be added
    without changing callers.
    """

    parent = _get_child(root, "analysis/swim_bout_runs")
    if parent is None:
        return []

    latest_name = resolve_latest_complete_run_name(
        parent,
        legacy_default=legacy_compatibility,
    )
    group_names = _group_names(parent)
    candidates: list[SwimBoutCandidate] = []
    for run_name in group_names:
        run_group = parent[run_name]
        if not is_run_selector_eligible(run_group) or not is_run_complete_in_parent(
            parent,
            run_group,
            legacy_default=legacy_compatibility,
        ):
            continue
        attrs = _attrs_dict(run_group)
        try:
            _require_read_contract(
                run_group, legacy_compatibility=legacy_compatibility
            )
        except SwimBoutIOError:
            continue
        if not _matches_track(attrs, track_run_name=track_run_name, track_id=track_id):
            continue
        for candidate in _candidates_from_run_group(
            run_group,
            run_name=str(run_name),
            is_latest=str(latest_name) == str(run_name),
            include_bout_counts=include_bout_counts,
        ):
            if candidate.signals:
                candidates.append(candidate)

    return sorted(candidates, key=lambda item: (not item.is_latest, item.run_name))


@dataclass(frozen=True)
class SwimBoutRunVersion:
    """One swim-bout run of a recording and the detector that made it.

    ``bout_segmentation_recipe_id`` and its digest come from the run's
    ``bout_segmentation_recipe`` attribute and are ``None`` for a run that does
    not carry one (speed-method runs written so far).  ``is_selected`` is true
    for the one run ordinary readers hand out.  ``selector_eligible`` is false
    only for a run stamped ineligible; it is true for a run that carries no
    stamp, including an incomplete one, so read it together with ``complete``.
    A complete run that is not selector-eligible is a named candidate, read
    with ``load_exact_selector_ineligible_swim_bout_tables`` and its siblings.

    A ``megabouts_trajectory`` run has no speed peak: in its bout table
    ``peak_frame`` is -1 and ``peak_time_s`` is NaN on every row and it has no
    peak events.  The frame of the Megabouts activity peak each bout was grown
    from is in ``megabouts_segments/peak_frame``.
    """

    run_name: str
    run_path: str
    detection_method: str
    bout_segmentation_recipe_id: Optional[str]
    bout_segmentation_recipe_sha256: Optional[str]
    complete: bool
    selector_eligible: bool
    is_selected: bool
    # The recipe id whose selection names this run, as the parent attribute
    # states it; ``resolve_swim_bout_run_for_recipe`` is what validates it.
    selected_for_recipe: Optional[str]
    source_track_kinematics_run: Optional[str]
    track_id: Optional[int]
    schema_version: Optional[int]
    layout: Optional[str]


def list_swim_bout_run_versions(
    zarr_path: str | Path,
    *,
    legacy_compatibility: bool = False,
) -> list[SwimBoutRunVersion]:
    """List every swim-bout run of a recording with its method and recipe.

    Unlike ``discover_swim_bout_candidates`` this hides nothing: incomplete
    runs and selector-ineligible candidates are listed and marked, so a
    consumer can see which segmentations exist before asking for one.  It
    reads run attributes only.  The selected run sorts first, then by name.

    It takes the archive path, not an open group: listing candidates and
    incomplete runs is inspecting a store that may still be changing, so the
    store is opened here with ``use_consolidated=False``.  A consolidated view
    opened by a caller can be a generation old and would miss runs.
    """

    if isinstance(zarr_path, zarr.Group):
        raise TypeError(
            "list_swim_bout_run_versions takes the archive path; it opens the store "
            "itself without consolidated metadata."
        )
    root = open_zarr_root(Path(zarr_path), mode="r", use_consolidated=False)
    parent = _get_child(root, "analysis/swim_bout_runs")
    if parent is None:
        return []
    selected_name = resolve_latest_complete_run_name(
        parent,
        legacy_default=legacy_compatibility,
    )
    selection = _attrs_dict(parent).get(SWIM_BOUT_RECIPE_SELECTION_ATTR)
    selections = selection.get("selections") if isinstance(selection, Mapping) else None
    recipe_by_run = {
        str(entry.get("run_name")): str(recipe_id)
        for recipe_id, entry in (selections.items() if isinstance(selections, Mapping) else ())
        if isinstance(entry, Mapping)
    }
    versions: list[SwimBoutRunVersion] = []
    for run_name in _group_names(parent):
        run_group = parent[run_name]
        attrs = _attrs_dict(run_group)
        recipe = attrs.get("bout_segmentation_recipe")
        recipe = recipe if isinstance(recipe, Mapping) else {}
        track_id = attrs.get("track_id")
        schema_version = attrs.get("schema_version")
        versions.append(
            SwimBoutRunVersion(
                run_name=str(run_name),
                run_path=f"analysis/swim_bout_runs/{run_name}",
                detection_method=str(
                    attrs.get("detection_method") or attrs.get("method") or "unknown"
                ),
                bout_segmentation_recipe_id=(
                    str(recipe["recipe_id"]) if recipe.get("recipe_id") else None
                ),
                bout_segmentation_recipe_sha256=(
                    str(recipe["recipe_sha256"]) if recipe.get("recipe_sha256") else None
                ),
                complete=is_run_complete_in_parent(
                    parent,
                    run_group,
                    legacy_default=legacy_compatibility,
                ),
                selector_eligible=is_run_selector_eligible(run_group),
                is_selected=selected_name is not None and str(selected_name) == str(run_name),
                selected_for_recipe=recipe_by_run.get(str(run_name)),
                source_track_kinematics_run=(
                    str(attrs["source_track_kinematics_run"])
                    if attrs.get("source_track_kinematics_run") is not None
                    else None
                ),
                track_id=int(track_id) if isinstance(track_id, (int, np.integer)) else None,
                schema_version=(
                    int(schema_version)
                    if isinstance(schema_version, (int, np.integer))
                    else None
                ),
                layout=str(attrs["layout"]) if attrs.get("layout") is not None else None,
            )
        )
    return sorted(versions, key=lambda item: (not item.is_selected, item.run_name))


def load_default_swim_bout_tables(
    root: zarr.Group,
    *,
    run_name: str | None = "latest",
    legacy_compatibility: bool = False,
) -> SwimBoutTables:
    """Load the default signal tables for a swim-bout run."""

    candidate = resolve_swim_bout_candidate(
        root,
        run_name=run_name,
        legacy_compatibility=legacy_compatibility,
    )
    default_signal = _default_signal(candidate)
    return load_swim_bout_tables(
        root,
        run_name=candidate.run_name,
        candidate_id=candidate.candidate_id,
        signal_id=default_signal.signal_id,
        legacy_compatibility=legacy_compatibility,
    )


def load_exact_selector_ineligible_swim_bout_tables(
    root: zarr.Group,
    *,
    run_name: str,
    candidate_id: int | None = None,
    signal_id: int | None = None,
    speed_level: str | None = None,
    accepted_detection_methods: tuple[str, ...] = SPEED_DETECTION_METHODS,
) -> SwimBoutTables:
    """Load one signal from an exact complete selector-ineligible v8 run.

    Ordinary readers intentionally reject selector-ineligible runs, including
    when a caller happens to know the child name.  Phase-4 canaries need a
    separate fail-closed boundary so they can evaluate an immutable candidate
    without promoting it or weakening selector-backed production reads.

    This boundary accepts only the maintained compact schema and never accepts
    a selector alias, path, historical layout, or implicit compatibility mode.

    The run's detection method must be one of ``accepted_detection_methods``,
    by default the speed methods.  A ``megabouts_trajectory`` run is refused
    unless the caller names that method: it has no speed peak
    (``bouts.peak_frame`` is -1, ``bouts.peak_time_s`` is NaN, ``peak_events``
    is empty; the Megabouts activity peak of each bout is in the run's
    ``megabouts_segments/peak_frame`` array), so a consumer written for speed
    bouts must not receive one by run name alone.
    """

    requested, run_group, selected_candidate, selected_signal = (
        _resolve_exact_selector_ineligible_selection(
            root,
            run_name=run_name,
            candidate_id=candidate_id,
            signal_id=signal_id,
            speed_level=speed_level,
            accepted_detection_methods=accepted_detection_methods,
        )
    )
    selected = _load_compact_v2_tables(
        root,
        run_group,
        run_name=requested,
        is_latest=False,
        candidate_id=selected_candidate.candidate_id,
        signal_id=selected_signal.signal_id,
        speed_level=None,
    )
    return selected


def _resolve_exact_selector_ineligible_selection(
    root: zarr.Group | None,
    *,
    run_name: str,
    candidate_id: int | None,
    signal_id: int | None,
    speed_level: str | None,
    swim_bout_parent: zarr.Group | None = None,
    accepted_detection_methods: tuple[str, ...] = SPEED_DETECTION_METHODS,
) -> tuple[str, zarr.Group, SwimBoutCandidate, SwimBoutSignalVariant]:
    if type(run_name) is not str:
        raise TypeError("run_name must be one exact string.")
    if (
        type(accepted_detection_methods) is not tuple
        or not accepted_detection_methods
        or any(type(method) is not str or not method for method in accepted_detection_methods)
    ):
        raise TypeError(
            "accepted_detection_methods must be a non-empty tuple of method names."
        )
    for field_name, value in (
        ("candidate_id", candidate_id),
        ("signal_id", signal_id),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
        ):
            raise TypeError(f"{field_name} must be one exact integer when supplied.")
    requested = run_name.strip()
    if (
        not requested
        or requested != run_name
        or requested in {".", "..", "latest", "latest_complete"}
        or "/" in requested
        or "\\" in requested
        or any(character.isspace() for character in requested)
    ):
        raise SwimBoutIOError(
            "Selector-ineligible swim-bout reads require one exact bare run name."
        )
    if swim_bout_parent is None:
        if root is None:
            raise SwimBoutIOError(
                "A recording root or exact swim-bout parent is required."
            )
        parent = _require_child(root, "analysis/swim_bout_runs")
    else:
        if root is not None:
            raise SwimBoutIOError(
                "Supply either the recording root or exact swim-bout parent, not both."
            )
        parent = swim_bout_parent
    if requested not in parent:
        raise SwimBoutIOError(f"Swim-bout run {requested!r} not found.")
    run_group = parent[requested]
    if not is_run_complete_in_parent(parent, run_group, legacy_default=False):
        raise SwimBoutIOError(f"Swim-bout run {requested!r} is not complete.")
    if _attrs_dict(run_group).get("stage_selector_eligible") is not False:
        raise SwimBoutIOError(
            f"Swim-bout run {requested!r} is not an exact selector-ineligible candidate."
        )
    _require_read_contract(run_group, legacy_compatibility=False)
    if not _is_compact_v2_group(run_group):
        raise SwimBoutIOError(
            "Selector-ineligible swim-bout canaries require the maintained compact v8 layout."
        )
    default_candidate = _default_candidate_from_run_group(
        run_group,
        run_name=requested,
        is_latest=False,
    )
    if not default_candidate.signals:
        raise SwimBoutIOError(
            f"Swim-bout run {requested!r} has no readable speed levels."
        )
    selected_candidate = _resolve_compact_candidate(
        run_group,
        run_name=requested,
        is_latest=False,
        candidate_id=(
            default_candidate.candidate_id
            if candidate_id is None
            else int(candidate_id)
        ),
    )
    # The method as the reader itself resolves it for this candidate (its
    # candidate row, else the run attribute); "unknown" is accepted by nobody.
    detection_method = selected_candidate.detection_method
    if detection_method not in accepted_detection_methods:
        raise SwimBoutIOError(
            f"Swim-bout run {requested!r} was made by detection method "
            f"{detection_method!r}; this read accepts "
            f"{', '.join(accepted_detection_methods)}. A caller that can use such "
            "bouts names the method in accepted_detection_methods."
        )
    selected_signal = _resolve_signal(
        selected_candidate,
        signal_id=None if signal_id is None else int(signal_id),
        speed_level=speed_level,
    )
    if signal_id is not None and speed_level is not None:
        expected_level = normalize_speed_level(speed_level)
        if selected_signal.speed_level != expected_level:
            raise SwimBoutIOError(
                "Exact selector-ineligible swim-bout signal_id and speed_level "
                "identify different signals."
            )
    return requested, run_group, selected_candidate, selected_signal


def load_exact_selector_ineligible_default_swim_bout_tables(
    root: zarr.Group,
    *,
    run_name: str,
    accepted_detection_methods: tuple[str, ...] = SPEED_DETECTION_METHODS,
) -> SwimBoutTables:
    """Load the default signal from one exact selector-ineligible v8 run."""

    return load_exact_selector_ineligible_swim_bout_tables(
        root,
        run_name=run_name,
        accepted_detection_methods=accepted_detection_methods,
    )


def load_exact_selector_ineligible_swim_bout_events(
    root: zarr.Group | None,
    *,
    run_name: str,
    candidate_id: int | None = None,
    signal_id: int | None = None,
    speed_level: str | None = None,
    swim_bout_parent: zarr.Group | None = None,
    accepted_detection_methods: tuple[str, ...] = SPEED_DETECTION_METHODS,
) -> SwimBoutEvents:
    """Load only exact selector-ineligible bout rows for discovery/timelines.

    ``swim_bout_parent`` is the direct-subtree path for an explicitly named
    selector-ineligible canary.  It never resolves parent selectors and cannot
    be combined with a recording root.
    """

    requested, run_group, candidate, signal = (
        _resolve_exact_selector_ineligible_selection(
            root,
            run_name=run_name,
            candidate_id=candidate_id,
            signal_id=signal_id,
            speed_level=speed_level,
            swim_bout_parent=swim_bout_parent,
            accepted_detection_methods=accepted_detection_methods,
        )
    )
    tables = _require_child(run_group, "tables")
    bouts = _filter_records(
        _load_structured_or_empty(tables, "bouts", required=True),
        candidate_id=candidate.candidate_id,
        signal_id=signal.signal_id,
    )
    indexes = _require_child(run_group, "indexes")
    signal_rows = _load_structured_or_empty(indexes, "signal_variants")
    signal_row = _row_by_int_field(signal_rows, "signal_id", signal.signal_id)
    return SwimBoutEvents(
        run_name=requested,
        run_path=f"analysis/swim_bout_runs/{requested}",
        level_path=(
            f"analysis/swim_bout_runs/{requested}/tables/bouts"
            f"?candidate_id={candidate.candidate_id}&signal_id={signal.signal_id}"
        ),
        candidate=candidate,
        signal=signal,
        bouts=bouts,
        run_attrs=_attrs_dict(run_group),
        signal_attrs=(
            _record_to_dict(signal_row) if signal_row is not None else signal.attrs
        ),
    )


def load_exact_selector_ineligible_swim_bout_overlay_tables(
    root: zarr.Group | None,
    *,
    run_name: str,
    candidate_id: int | None = None,
    signal_id: int | None = None,
    speed_level: str | None = None,
    swim_bout_parent: zarr.Group | None = None,
    authoritative_frame_indices: np.ndarray | None = None,
    accepted_detection_methods: tuple[str, ...] = SPEED_DETECTION_METHODS,
) -> SwimBoutOverlayTables:
    """Load the bounded persisted surfaces used by interactive bout overlays.

    This deliberately omits point tables, histograms, summary tables, and
    trials.  It is the selector-ineligible counterpart to the event projection
    already used by the reusable core-behavior Marimo component.  A direct
    parent read must supply the already-admitted authoritative frame axis when
    the compact signal stores it by reference outside the subtree.
    """

    requested, run_group, candidate, signal = (
        _resolve_exact_selector_ineligible_selection(
            root,
            run_name=run_name,
            candidate_id=candidate_id,
            signal_id=signal_id,
            speed_level=speed_level,
            swim_bout_parent=swim_bout_parent,
            accepted_detection_methods=accepted_detection_methods,
        )
    )
    tables = _require_child(run_group, "tables")

    def _selected(name: str, *, required: bool = False) -> np.ndarray:
        return _filter_records(
            _load_structured_or_empty(tables, name, required=required),
            candidate_id=candidate.candidate_id,
            signal_id=signal.signal_id,
        )

    indexes = _require_child(run_group, "indexes")
    signal_rows = _load_structured_or_empty(indexes, "signal_variants")
    signal_row = _row_by_int_field(signal_rows, "signal_id", signal.signal_id)
    return SwimBoutOverlayTables(
        run_name=requested,
        run_path=f"analysis/swim_bout_runs/{requested}",
        level_path=(
            f"analysis/swim_bout_runs/{requested}/tables/bouts"
            f"?candidate_id={candidate.candidate_id}&signal_id={signal.signal_id}"
        ),
        candidate=candidate,
        signal=signal,
        bouts=_selected("bouts", required=True),
        peak_events=_selected("peak_events"),
        inter_bout_intervals=_selected("inter_bout_intervals"),
        series=_load_compact_signal_series(
            root,
            run_group,
            signal=signal,
            authoritative_frame_indices=authoritative_frame_indices,
        ),
        run_attrs=_attrs_dict(run_group),
        signal_attrs=(
            _record_to_dict(signal_row) if signal_row is not None else signal.attrs
        ),
    )


def resolve_swim_bout_run_name(
    root: zarr.Group,
    *,
    run_name: str | None = "latest",
    legacy_compatibility: bool = False,
) -> str:
    """Resolve one exact complete selector-eligible swim-bout child name."""

    parent = _require_child(root, "analysis/swim_bout_runs")
    resolved = _resolve_run_name(
        parent,
        run_name,
        legacy_compatibility=legacy_compatibility,
    )
    _require_read_contract(
        parent[resolved], legacy_compatibility=legacy_compatibility
    )
    return resolved


def resolve_swim_bout_candidate(
    root: zarr.Group,
    *,
    run_name: str | None = "latest",
    legacy_compatibility: bool = False,
) -> SwimBoutCandidate:
    """Resolve one logical swim-bout candidate by run selector."""

    parent = _require_child(root, "analysis/swim_bout_runs")
    resolved_name = _resolve_run_name(
        parent,
        run_name,
        legacy_compatibility=legacy_compatibility,
    )
    _require_read_contract(
        parent[resolved_name], legacy_compatibility=legacy_compatibility
    )
    candidate = _default_candidate_from_run_group(
        parent[resolved_name],
        run_name=resolved_name,
        is_latest=(
            resolve_latest_complete_run_name(
                parent,
                legacy_default=legacy_compatibility,
            )
            == resolved_name
        ),
    )
    if not candidate.signals:
        raise SwimBoutIOError(f"Swim-bout run {resolved_name!r} has no readable speed levels.")
    return candidate


def load_swim_bout_tables(
    root: zarr.Group,
    *,
    run_name: str | None = "latest",
    candidate_id: int | None = None,
    signal_id: int | None = None,
    speed_level: str | None = None,
    legacy_compatibility: bool = False,
) -> SwimBoutTables:
    """Load normalized tables for one candidate/signal selection."""

    parent = _require_child(root, "analysis/swim_bout_runs")
    resolved_name = _resolve_run_name(
        parent,
        run_name,
        legacy_compatibility=legacy_compatibility,
    )
    run_group = parent[resolved_name]
    _require_read_contract(
        run_group, legacy_compatibility=legacy_compatibility
    )
    is_latest = (
        resolve_latest_complete_run_name(
            parent,
            legacy_default=legacy_compatibility,
        )
        == resolved_name
    )
    if _is_compact_v2_group(run_group):
        return _load_compact_v2_tables(
            root,
            run_group,
            run_name=resolved_name,
            is_latest=is_latest,
            candidate_id=candidate_id,
            signal_id=signal_id,
            speed_level=speed_level,
        )
    candidate = _candidate_from_v1_group(run_group, run_name=resolved_name, is_latest=is_latest)
    if candidate_id is not None and int(candidate_id) != candidate.candidate_id:
        raise SwimBoutIOError(
            f"Candidate id {candidate_id!r} not found in v1 swim-bout run {resolved_name!r}."
        )
    signal = _resolve_signal(candidate, signal_id=signal_id, speed_level=speed_level)
    level_group = _require_child(run_group, signal.speed_level) if signal.speed_level else run_group

    bouts = _load_structured_or_empty(level_group, "bouts", required=True)
    peak_events = _load_structured_or_empty(level_group, "peak_events")
    intervals = _load_structured_or_empty(level_group, "inter_bout_intervals")
    interval_histogram = _load_structured_or_empty(level_group, "inter_bout_interval_histogram")
    global_metrics = _load_structured_or_empty(level_group, "global_metrics")
    trials = _load_structured_or_empty(level_group, "trials")
    bout_points = _load_structured_or_empty(level_group, "bout_points")
    series = _load_signal_series(level_group)
    run_path = f"analysis/swim_bout_runs/{resolved_name}"
    level_path = f"{run_path}/{signal.speed_level}" if signal.speed_level else run_path
    return SwimBoutTables(
        run_name=resolved_name,
        run_path=run_path,
        level_path=level_path,
        candidate=candidate,
        signal=signal,
        bouts=bouts,
        peak_events=peak_events,
        inter_bout_intervals=intervals,
        inter_bout_interval_histogram=interval_histogram,
        global_metrics=global_metrics,
        trials=trials,
        bout_points=bout_points,
        series=series,
        run_attrs=_attrs_dict(run_group),
        signal_attrs=_attrs_dict(level_group),
    )


def load_swim_bout_events(
    root: zarr.Group,
    *,
    candidate: SwimBoutCandidate,
    signal: SwimBoutSignalVariant,
    legacy_compatibility: bool = False,
) -> SwimBoutEvents:
    """Load only the selected persisted bout-event rows.

    Unlike :func:`load_swim_bout_tables`, this projection does not read peak
    events, intervals, histograms, summary metrics, point tables, trials, or
    detector-signal arrays.
    """

    parent = _require_child(root, "analysis/swim_bout_runs")
    resolved_name = _resolve_run_name(
        parent,
        candidate.run_name,
        legacy_compatibility=legacy_compatibility,
    )
    run_group = _require_child(parent, resolved_name)
    _require_read_contract(
        run_group, legacy_compatibility=legacy_compatibility
    )
    if _is_compact_v2_group(run_group):
        tables = _require_child(run_group, "tables")
        bouts = _filter_records(
            _load_structured_or_empty(tables, "bouts", required=True),
            candidate_id=candidate.candidate_id,
            signal_id=signal.signal_id,
        )
        indexes = _require_child(run_group, "indexes")
        signal_rows = _load_structured_or_empty(indexes, "signal_variants")
        signal_row = _row_by_int_field(signal_rows, "signal_id", signal.signal_id)
        level_path = (
            f"analysis/swim_bout_runs/{candidate.run_name}/tables/bouts"
            f"?candidate_id={candidate.candidate_id}&signal_id={signal.signal_id}"
        )
        signal_attrs = _record_to_dict(signal_row) if signal_row is not None else signal.attrs
    else:
        level_group = _require_child(run_group, signal.speed_level) if signal.speed_level else run_group
        bouts = _load_structured_or_empty(level_group, "bouts", required=True)
        level_path = (
            f"analysis/swim_bout_runs/{candidate.run_name}/{signal.speed_level}"
            if signal.speed_level
            else f"analysis/swim_bout_runs/{candidate.run_name}"
        )
        signal_attrs = _attrs_dict(level_group)
    return SwimBoutEvents(
        run_name=candidate.run_name,
        run_path=f"analysis/swim_bout_runs/{candidate.run_name}",
        level_path=level_path,
        candidate=candidate,
        signal=signal,
        bouts=bouts,
        run_attrs=_attrs_dict(run_group),
        signal_attrs=signal_attrs,
    )


def _is_compact_v2_group(run_group: zarr.Group) -> bool:
    attrs = _attrs_dict(run_group)
    return attrs.get("layout") == COMPACT_V2_LAYOUT or _get_child(run_group, "indexes/candidates") is not None


def _require_read_contract(
    run_group: zarr.Group,
    *,
    legacy_compatibility: bool,
) -> None:
    attrs = _attrs_dict(run_group)
    is_current = (
        attrs.get("schema_id") == SWIM_BOUT_RUN_SCHEMA_ID
        and type(attrs.get("schema_version")) is int
        and attrs.get("schema_version") == SWIM_BOUT_RUN_SCHEMA_VERSION
        and attrs.get("layout") == SWIM_BOUT_LAYOUT
    )
    if is_current:
        if "array_schema_manifest" not in attrs:
            if legacy_compatibility:
                return
            raise SwimBoutIOError(
                "Unmanifested compact swim-bout v8 runs require "
                "legacy_compatibility=True."
            )
        errors = validate_swim_bout_array_manifest(run_group)
        if errors:
            raise SwimBoutIOError(
                "Current swim-bout run violates its exact array contract: "
                + "; ".join(errors)
            )
        return
    if not legacy_compatibility:
        raise SwimBoutIOError(
            "Historical swim-bout schemas/layouts require "
            "legacy_compatibility=True."
        )


def _candidates_from_run_group(
    run_group: zarr.Group,
    *,
    run_name: str,
    is_latest: bool,
    include_bout_counts: bool = True,
) -> list[SwimBoutCandidate]:
    if _is_compact_v2_group(run_group):
        return _candidates_from_compact_v2_group(
            run_group,
            run_name=run_name,
            is_latest=is_latest,
            include_bout_counts=include_bout_counts,
        )
    return [_candidate_from_v1_group(run_group, run_name=run_name, is_latest=is_latest)]


def _default_candidate_from_run_group(
    run_group: zarr.Group,
    *,
    run_name: str,
    is_latest: bool,
) -> SwimBoutCandidate:
    candidates = _candidates_from_run_group(run_group, run_name=run_name, is_latest=is_latest)
    if not candidates:
        raise SwimBoutIOError(f"Swim-bout run {run_name!r} has no candidates.")
    default_candidate_id = _safe_int(_attrs_dict(run_group).get("default_candidate_id"))
    if default_candidate_id is not None:
        for candidate in candidates:
            if candidate.candidate_id == default_candidate_id:
                return candidate
    for candidate in candidates:
        if candidate.attrs.get("is_default") is True:
            return candidate
    return candidates[0]


def _candidate_from_v1_group(
    run_group: zarr.Group,
    *,
    run_name: str,
    is_latest: bool,
) -> SwimBoutCandidate:
    attrs = _attrs_dict(run_group)
    default_level = _default_level_for_run(run_group)
    signals = _signals_from_v1_group(run_group, run_name=run_name, default_level=default_level)
    default_signal_id = None
    if default_level is not None:
        for signal in signals:
            if signal.speed_level == default_level:
                default_signal_id = signal.signal_id
                break
    if default_signal_id is None and len(signals) == 1 and signals[0].speed_level == "":
        default_signal_id = signals[0].signal_id
    return SwimBoutCandidate(
        run_name=run_name,
        candidate_id=0,
        candidate_name=run_name,
        run_path=f"analysis/swim_bout_runs/{run_name}",
        is_latest=is_latest,
        source_track_kinematics_run=_optional_str(attrs.get("source_track_kinematics_run")),
        track_id=_safe_int(attrs.get("track_id")),
        detection_method=str(attrs.get("detection_method", "unknown")),
        default_signal_id=default_signal_id,
        default_speed_level=default_level,
        signals=signals,
        attrs=attrs,
    )


def _signals_from_v1_group(
    run_group: zarr.Group,
    *,
    run_name: str,
    default_level: str | None,
) -> tuple[SwimBoutSignalVariant, ...]:
    signals: list[SwimBoutSignalVariant] = []
    for level in SPEED_LEVEL_ORDER:
        child = _get_child(run_group, level)
        if child is None:
            continue
        attrs = _attrs_dict(child)
        signal_id = len(signals)
        transform_type = str(attrs.get("detection_signal_transform_type", "identity"))
        role = "detector_response" if level == "speed_exponential" or transform_type != "identity" else "physical_estimator"
        source_level = _optional_str(
            attrs.get("detection_signal_source_level")
            or attrs.get("path_distance_source_level")
            or attrs.get("movement_metric_source_level")
        )
        signals.append(
            SwimBoutSignalVariant(
                run_name=run_name,
                signal_id=signal_id,
                speed_level=level,
                signal_name=level.replace("speed_", "", 1),
                role=role,
                source_level=source_level,
                is_default=level == default_level,
                n_bouts=_bout_count(child),
                attrs=attrs,
            )
        )
    if not signals and "bouts" in run_group:
        attrs = _attrs_dict(run_group)
        signals.append(
            SwimBoutSignalVariant(
                run_name=run_name,
                signal_id=0,
                speed_level="",
                signal_name="legacy",
                role="physical_estimator",
                source_level=None,
                is_default=True,
                n_bouts=_bout_count(run_group),
                attrs=attrs,
            )
        )
    return tuple(signals)


def _candidates_from_compact_v2_group(
    run_group: zarr.Group,
    *,
    run_name: str,
    is_latest: bool,
    include_bout_counts: bool = True,
) -> list[SwimBoutCandidate]:
    candidate_rows = _load_structured_or_empty(_require_child(run_group, "indexes"), "candidates")
    if candidate_rows.size == 0:
        return []
    signal_rows = _load_structured_or_empty(_require_child(run_group, "indexes"), "signal_variants")
    bouts = (
        _load_structured_or_empty(_require_child(run_group, "tables"), "bouts")
        if include_bout_counts
        else np.zeros(0, dtype=[])
    )
    run_attrs = _attrs_dict(run_group)
    default_signal_id = _safe_int(run_attrs.get("default_signal_id"))
    default_speed_level = _signal_row_speed_level(
        _row_by_int_field(signal_rows, "signal_id", default_signal_id)
    ) if default_signal_id is not None else None
    candidates: list[SwimBoutCandidate] = []
    for row in candidate_rows:
        row_attrs = _record_to_dict(row)
        candidate_id = _safe_int(row_attrs.get("candidate_id"))
        if candidate_id is None:
            continue
        signals = _signals_from_compact_v2_rows(
            signal_rows,
            run_name=run_name,
            default_signal_id=default_signal_id,
            n_bouts_by_signal=_count_records_by_signal(bouts, candidate_id=candidate_id),
        )
        detection_method = str(row_attrs.get("detection_method") or run_attrs.get("detection_method", "unknown"))
        candidates.append(
            SwimBoutCandidate(
                run_name=run_name,
                candidate_id=candidate_id,
                candidate_name=str(row_attrs.get("candidate_name") or f"candidate_{candidate_id}"),
                run_path=f"analysis/swim_bout_runs/{run_name}",
                is_latest=is_latest,
                source_track_kinematics_run=_optional_str(run_attrs.get("source_track_kinematics_run")),
                track_id=_safe_int(run_attrs.get("track_id")),
                detection_method=detection_method,
                default_signal_id=default_signal_id,
                default_speed_level=default_speed_level,
                signals=signals,
                attrs={**run_attrs, **row_attrs},
            )
        )
    return candidates


def _signals_from_compact_v2_rows(
    signal_rows: np.ndarray,
    *,
    run_name: str,
    default_signal_id: int | None,
    n_bouts_by_signal: Mapping[int, int] | None = None,
) -> tuple[SwimBoutSignalVariant, ...]:
    signals: list[SwimBoutSignalVariant] = []
    for row in signal_rows:
        attrs = _record_to_dict(row)
        signal_id = _safe_int(attrs.get("signal_id"))
        if signal_id is None:
            continue
        speed_level = _signal_row_speed_level(row)
        signal_name = str(attrs.get("signal_name") or speed_level.replace("speed_", "", 1))
        signals.append(
            SwimBoutSignalVariant(
                run_name=run_name,
                signal_id=signal_id,
                speed_level=speed_level,
                signal_name=signal_name,
                role=str(attrs.get("role") or "physical_estimator"),
                source_level=_optional_str(attrs.get("source_level")),
                is_default=default_signal_id == signal_id,
                n_bouts=int((n_bouts_by_signal or {}).get(signal_id, 0)),
                attrs=attrs,
            )
        )
    return tuple(signals)


def _load_compact_v2_tables(
    root: zarr.Group,
    run_group: zarr.Group,
    *,
    run_name: str,
    is_latest: bool,
    candidate_id: int | None,
    signal_id: int | None,
    speed_level: str | None,
) -> SwimBoutTables:
    candidate = _resolve_compact_candidate(
        run_group,
        run_name=run_name,
        is_latest=is_latest,
        candidate_id=candidate_id,
    )
    signal = _resolve_signal(candidate, signal_id=signal_id, speed_level=speed_level)
    indexes = _require_child(run_group, "indexes")
    tables = _require_child(run_group, "tables")
    raw_bouts = _load_structured_or_empty(tables, "bouts", required=True)
    bouts = _filter_records(raw_bouts, candidate_id=candidate.candidate_id, signal_id=signal.signal_id)
    peak_events = _filter_records(
        _load_structured_or_empty(tables, "peak_events"),
        candidate_id=candidate.candidate_id,
        signal_id=signal.signal_id,
    )
    intervals = _filter_records(
        _load_structured_or_empty(tables, "inter_bout_intervals"),
        candidate_id=candidate.candidate_id,
        signal_id=signal.signal_id,
    )
    summary_metrics = _filter_records(
        _load_structured_or_empty(tables, "summary_metrics"),
        candidate_id=candidate.candidate_id,
        signal_id=signal.signal_id,
    )
    histograms = _filter_records(
        _load_structured_or_empty(tables, "histograms"),
        candidate_id=candidate.candidate_id,
        signal_id=signal.signal_id,
    )
    bout_points = _filter_records(
        _load_structured_or_empty(tables, "bout_points"),
        candidate_id=candidate.candidate_id,
        signal_id=signal.signal_id,
    )
    signal_rows = _load_structured_or_empty(indexes, "signal_variants")
    signal_row = _row_by_int_field(signal_rows, "signal_id", signal.signal_id)
    return SwimBoutTables(
        run_name=run_name,
        run_path=f"analysis/swim_bout_runs/{run_name}",
        level_path=f"analysis/swim_bout_runs/{run_name}/tables/bouts?candidate_id={candidate.candidate_id}&signal_id={signal.signal_id}",
        candidate=candidate,
        signal=signal,
        bouts=bouts,
        peak_events=peak_events,
        inter_bout_intervals=intervals,
        inter_bout_interval_histogram=_histogram_rows_to_legacy(histograms),
        global_metrics=_summary_metrics_to_legacy(summary_metrics),
        trials=np.zeros(0, dtype=[]),
        bout_points=bout_points,
        series=_load_compact_signal_series(root, run_group, signal=signal),
        run_attrs=_attrs_dict(run_group),
        signal_attrs=_record_to_dict(signal_row) if signal_row is not None else signal.attrs,
    )


def _resolve_compact_candidate(
    run_group: zarr.Group,
    *,
    run_name: str,
    is_latest: bool,
    candidate_id: int | None,
) -> SwimBoutCandidate:
    candidates = _candidates_from_compact_v2_group(run_group, run_name=run_name, is_latest=is_latest)
    if not candidates:
        raise SwimBoutIOError(f"Swim-bout run {run_name!r} has no compact candidates.")
    if candidate_id is not None:
        for candidate in candidates:
            if candidate.candidate_id == int(candidate_id):
                return candidate
        raise SwimBoutIOError(f"Candidate id {candidate_id!r} not found in compact swim-bout run {run_name!r}.")
    return _default_candidate_from_run_group(run_group, run_name=run_name, is_latest=is_latest)


def _signal_row_speed_level(row: np.void | None) -> str:
    if row is None:
        return ""
    attrs = _record_to_dict(row)
    raw = attrs.get("speed_level") or attrs.get("signal_name")
    if raw is None:
        return ""
    try:
        return normalize_speed_level(raw)
    except SwimBoutIOError:
        text = str(raw)
        return text if text.startswith("speed_") else f"speed_{text}"


def _row_by_int_field(records: np.ndarray, field: str, value: int | None) -> np.void | None:
    if value is None or records.dtype.names is None or field not in records.dtype.names:
        return None
    for row in records:
        if _safe_int(row[field]) == int(value):
            return row
    return None


def _record_to_dict(record: np.void | None) -> dict[str, Any]:
    if record is None or getattr(record, "dtype", None) is None or record.dtype.names is None:
        return {}
    return {name: _scalar_value(record[name]) for name in record.dtype.names}


def _filter_records(
    records: np.ndarray,
    *,
    candidate_id: int | None = None,
    signal_id: int | None = None,
) -> np.ndarray:
    if records.dtype.names is None or records.size == 0:
        return records
    mask = np.ones(records.shape[0], dtype=bool)
    if candidate_id is not None and "candidate_id" in records.dtype.names:
        mask &= np.asarray(records["candidate_id"], dtype=np.int64) == int(candidate_id)
    if signal_id is not None and "signal_id" in records.dtype.names:
        mask &= np.asarray(records["signal_id"], dtype=np.int64) == int(signal_id)
    return records[mask]


def _count_records_by_signal(records: np.ndarray, *, candidate_id: int | None = None) -> dict[int, int]:
    if records.dtype.names is None or "signal_id" not in records.dtype.names:
        return {}
    filtered = _filter_records(records, candidate_id=candidate_id)
    counts: dict[int, int] = {}
    for value in filtered["signal_id"]:
        signal_id = _safe_int(value)
        if signal_id is None:
            continue
        counts[signal_id] = counts.get(signal_id, 0) + 1
    return counts


def _summary_metrics_to_legacy(records: np.ndarray) -> np.ndarray:
    if records.dtype.names is None or records.size == 0:
        return np.zeros(0, dtype=[])
    required = {"metric_name", "value"}
    if not required.issubset(set(records.dtype.names)):
        return records
    metric_names = [_scalar_value(value) for value in records["metric_name"]]
    dtype = [(str(name), "f8") for name in metric_names]
    result = np.zeros(1, dtype=dtype)
    for name, value in zip(metric_names, records["value"]):
        result[str(name)][0] = float(value)
    return result


def _histogram_rows_to_legacy(records: np.ndarray) -> np.ndarray:
    if records.dtype.names is None or records.size == 0:
        return np.zeros(0, dtype=[])
    names = set(records.dtype.names)
    if {"bin_left_edge_s", "bin_right_edge_s", "count"}.issubset(names):
        return records
    if not {"bin_left", "bin_right", "count"}.issubset(names):
        return records
    result = np.zeros(
        records.shape[0],
        dtype=[
            ("bin_left_edge_s", "f8"),
            ("bin_right_edge_s", "f8"),
            ("count", "i8"),
        ],
    )
    result["bin_left_edge_s"] = np.asarray(records["bin_left"], dtype=np.float64)
    result["bin_right_edge_s"] = np.asarray(records["bin_right"], dtype=np.float64)
    result["count"] = np.asarray(records["count"], dtype=np.int64)
    return result


def _load_compact_signal_series(
    root: zarr.Group | None,
    run_group: zarr.Group,
    *,
    signal: SwimBoutSignalVariant,
    authoritative_frame_indices: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    series: dict[str, np.ndarray] = {}
    signals_group = _get_child(run_group, "signals")
    if signals_group is None:
        return series
    detector_signal = _get_child(signals_group, "detector_signal_mm_s")
    if detector_signal is not None:
        signal_ids_node = _get_child(signals_group, "detector_signal_signal_ids")
        if signal_ids_node is not None:
            try:
                signal_ids = np.asarray(signal_ids_node[:], dtype=np.int64)
            except Exception:
                signal_ids = np.zeros(0, dtype=np.int64)
        else:
            signal_ids = np.asarray([signal.signal_id], dtype=np.int64)
        matches = np.flatnonzero(signal_ids == int(signal.signal_id))
        if matches.size:
            try:
                if int(detector_signal.ndim) >= 2:
                    # Compact v2 is signal-major. Select the logical row before
                    # reading so time-axis-sharded arrays only fetch the chosen
                    # detector signal.
                    values = np.asarray(detector_signal[int(matches[0]), :])
                else:
                    values = np.asarray(detector_signal[:])
            except Exception:
                values = np.zeros(0, dtype=np.float32)
            if values.size:
                series["detection_signal_mm_s"] = values
                if signal.speed_level == "speed_exponential":
                    series["speed_exponential_mm"] = values
    expected_length = None
    if "detection_signal_mm_s" in series:
        expected_length = int(series["detection_signal_mm_s"].size)
    if authoritative_frame_indices is not None:
        frame_indices = np.asarray(authoritative_frame_indices, dtype=np.int64)
        if frame_indices.ndim != 1 or (
            expected_length is not None and frame_indices.shape != (expected_length,)
        ):
            raise SwimBoutIOError(
                "The bound authoritative frame axis disagrees with the selected "
                "detector signal."
            )
        frame_contract = _attrs_dict(run_group).get("frame_axis_contract")
        if (
            not isinstance(frame_contract, Mapping)
            or frame_contract.get("content_sha256")
            != canonical_frame_axis_sha256(frame_indices)
        ):
            raise SwimBoutIOError(
                "The bound authoritative frame axis differs from the swim-bout "
                "frame axis contract."
            )
        frame_indices = np.array(frame_indices, copy=True)
        frame_indices.setflags(write=False)
    else:
        if root is None:
            raise SwimBoutIOError(
                "A direct swim-bout subtree read requires its bound authoritative "
                "frame axis."
            )
        try:
            frame_indices = resolve_swim_bout_frame_axis(
                root,
                run_group,
                expected_length=expected_length,
            )
        except SwimBoutFrameAxisError as exc:
            raise SwimBoutIOError(
                f"Cannot resolve frame axis for swim-bout run {signal.run_name!r}: {exc}"
            ) from exc
    if frame_indices is not None:
        series["frame_indices"] = frame_indices
    return series


def _resolve_signal(
    candidate: SwimBoutCandidate,
    *,
    signal_id: int | None,
    speed_level: str | None,
) -> SwimBoutSignalVariant:
    if signal_id is not None:
        for signal in candidate.signals:
            if signal.signal_id == int(signal_id):
                return signal
        raise SwimBoutIOError(
            f"Signal id {signal_id!r} not found in swim-bout run {candidate.run_name!r}."
        )
    if speed_level is not None:
        level = normalize_speed_level(speed_level)
        for signal in candidate.signals:
            if signal.speed_level == level:
                return signal
        if len(candidate.signals) == 1 and candidate.signals[0].speed_level == "":
            return candidate.signals[0]
        raise SwimBoutIOError(
            f"Speed level {level!r} not found in swim-bout run {candidate.run_name!r}."
        )
    return _default_signal(candidate)


def _default_signal(candidate: SwimBoutCandidate) -> SwimBoutSignalVariant:
    if candidate.default_signal_id is not None:
        for signal in candidate.signals:
            if signal.signal_id == candidate.default_signal_id:
                return signal
    if candidate.signals:
        return candidate.signals[0]
    raise SwimBoutIOError(f"Swim-bout run {candidate.run_name!r} has no signals.")


def _default_level_for_run(run_group: zarr.Group) -> str | None:
    raw = run_group.attrs.get("default_level", "speed_smoothed")
    try:
        default = normalize_speed_level(raw)
    except SwimBoutIOError:
        default = "speed_smoothed"
    if default in run_group:
        return default
    for level in SPEED_LEVEL_ORDER:
        if level in run_group:
            return level
    if "bouts" in run_group:
        return ""
    return None


def _load_structured_or_empty(
    group: zarr.Group,
    name: str,
    *,
    required: bool = False,
) -> np.ndarray:
    node = _get_child(group, name)
    if node is None:
        if required:
            raise SwimBoutIOError(f"Missing required swim-bout table {name!r}.")
        return np.zeros(0, dtype=[])
    try:
        return load_structured_dataset(group, name)[0]
    except Exception as exc:
        records = _read_simple_column_group_or_empty(node)
        if records.dtype.names:
            return records
        if required:
            raise SwimBoutIOError(f"Unable to read required swim-bout table {name!r}.") from exc
        return np.zeros(0, dtype=[])


def _read_simple_column_group_or_empty(group: Any) -> np.ndarray:
    """Read a legacy group of aligned 1D arrays into a structured array."""

    arrays: dict[str, np.ndarray] = {}
    n_rows: int | None = None
    try:
        names = sorted(str(name) for name in group.keys())
    except Exception:
        return np.zeros(0, dtype=[])
    for name in names:
        try:
            child = group[name]
            if hasattr(child, "keys"):
                continue
            arr = np.asarray(child[:])
        except Exception:
            continue
        if arr.ndim != 1:
            continue
        if n_rows is None:
            n_rows = int(arr.shape[0])
        if int(arr.shape[0]) != n_rows:
            continue
        arrays[name] = arr
    if not arrays or n_rows is None:
        return np.zeros(0, dtype=[])

    dtype = [(name, arr.dtype) for name, arr in arrays.items()]
    records = np.empty(n_rows, dtype=dtype)
    for name, arr in arrays.items():
        records[name] = arr
    return records


def _load_signal_series(group: zarr.Group) -> dict[str, np.ndarray]:
    series: dict[str, np.ndarray] = {}
    for name in ("detection_signal_mm_s", "speed_exponential_mm", "frame_indices"):
        if name not in group:
            continue
        try:
            series[name] = np.asarray(group[name][:])
        except Exception:
            continue
    return series


def _bout_count(level_group: zarr.Group) -> int:
    attr_count = _safe_int(level_group.attrs.get("n_bouts"))
    if attr_count is not None:
        return attr_count
    bouts = _get_child(level_group, "bouts")
    if bouts is None:
        return 0
    shape = getattr(bouts, "shape", None)
    if shape is not None:
        try:
            return int(shape[0])
        except Exception:
            pass
    field_names = list(getattr(bouts, "attrs", {}).get("field_names", []))
    for name in field_names:
        if name not in bouts:
            continue
        try:
            return int(bouts[name].shape[0])
        except Exception:
            continue
    return 0


def _get_child(group: Any, path: str) -> Any | None:
    current = group
    for part in str(path).strip("/").split("/"):
        if not part:
            continue
        try:
            if part not in current:
                return None
            current = current[part]
        except Exception:
            return None
    return current


def _require_child(group: Any, path: str) -> Any:
    child = _get_child(group, path)
    if child is None:
        raise SwimBoutIOError(f"Missing Zarr group: {path}")
    return child


def _resolve_run_name(
    parent: zarr.Group,
    run_name: str | None,
    *,
    legacy_compatibility: bool = False,
) -> str:
    requested = "latest" if run_name is None else str(run_name).strip().strip("/")
    if requested.startswith("analysis/swim_bout_runs/"):
        requested = requested.split("/", 2)[2].split("/", 1)[0]
    if requested in ("", "latest"):
        selected = resolve_latest_complete_run_name(
            parent,
            legacy_default=legacy_compatibility,
        )
        if selected is None:
            raise SwimBoutIOError(
                "No stable complete selector-eligible swim-bout run is selected; "
                "selector activation may be in progress."
            )
        requested = selected
    if requested not in parent:
        raise SwimBoutIOError(f"Swim-bout run {requested!r} not found.")
    run_group = parent[requested]
    if not is_run_complete_in_parent(
        parent,
        run_group,
        legacy_default=legacy_compatibility,
    ):
        raise SwimBoutIOError(f"Swim-bout run {requested!r} is not complete.")
    if not is_run_selector_eligible(run_group):
        raise SwimBoutIOError(
            f"Swim-bout run {requested!r} is not selector-eligible."
        )
    return requested


def _group_names(group: Any) -> list[str]:
    return zarr_group_keys(group)


def _attrs_dict(group: Any) -> dict[str, Any]:
    try:
        return {str(key): _scalar_value(value) for key, value in dict(group.attrs).items()}
    except Exception:
        return {}


def _matches_track(
    attrs: Mapping[str, Any],
    *,
    track_run_name: object | None,
    track_id: int | None,
) -> bool:
    if track_run_name is not None:
        source_run = attrs.get("source_track_kinematics_run")
        if source_run is None or not _run_names_match(source_run, track_run_name):
            return False
    if track_id is not None:
        source_track_id = _safe_int(attrs.get("track_id"))
        if source_track_id is None or source_track_id != int(track_id):
            return False
    return True


def _run_names_match(source_run: object, requested_run: object) -> bool:
    source = _normalize_path(str(source_run))
    requested = _normalize_path(str(requested_run))
    return source == requested or source.endswith(f"/{requested}") or requested.endswith(f"/{source}")


def _optional_str(value: object) -> Optional[str]:
    if value is None:
        return None
    return str(value)


def _safe_int(value: object) -> Optional[int]:
    if value is None:
        return None
    try:
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _scalar_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _scalar_value(value.item())
    if isinstance(value, (bytes, np.bytes_)):
        return decode_null_terminated_text(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _scalar_value(value.item())
        return [_scalar_value(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _scalar_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scalar_value(item) for item in value]
    return value
